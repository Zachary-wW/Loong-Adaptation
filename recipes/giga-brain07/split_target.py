"""Observe the supported LoongForge split Trainer from the trusted rank entry."""

from __future__ import annotations

import importlib
import json
import math
import os
import re
import runpy
import sys
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import fields, is_dataclass
from functools import wraps
from pathlib import Path

from native_roots import NATIVE_ROOT_ASSETS
from target_capture import (OBSERVATION_ENV, TargetCapture, TargetCaptureError,
                            _env_integer, _integer, batch_sample_ids)

REFERENCE_ASSETS_ENV = "MODELADAPTER_GIGA07_REFERENCE_ASSETS"
REFERENCE_ASSETS = frozenset({"approved_config", "config", "probe"}) | NATIVE_ROOT_ASSETS


def _require(condition, message):
    if not condition:
        raise TargetCaptureError(message)


@contextmanager
def _replace(owner, name, replacement):
    original = getattr(owner, name)
    setattr(owner, name, replacement)
    try:
        yield
    finally:
        setattr(owner, name, original)


def _rank_identity(torch):
    rank = _env_integer("RANK", "")
    world_size = _env_integer("WORLD_SIZE", "")
    local_rank = _env_integer("LOCAL_RANK", "")
    local_world = _env_integer("LOCAL_WORLD_SIZE", "")
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    _require(world_size > 0 and rank < world_size and local_rank == rank and local_world == world_size
             and len(devices) == world_size and len(set(devices)) == world_size
             and all(re.fullmatch(r"0|[1-9][0-9]*", device) for device in devices)
             and torch.cuda.device_count() == world_size,
             "split TARGET requires torchrun ranks on the inherited single-node CUDA allocation")
    return rank, world_size, local_rank


def _runtime_training(trainer, torch, lr_decay_style, fresh_checkpoint_path):
    args = trainer.training_args
    optimizer, scheduler = trainer.optimizer, trainer.lr_scheduler
    _require(args.dtype == "float32" and args.distributed_strategy == "fsdp" and args.resume is False,
             "split TARGET capture requires fresh FP32 FSDP")
    if fresh_checkpoint_path is None:
        _require(not args.pretrained_checkpoint, "split TARGET requires the model-config checkpoint")
    else:
        _require(args.pretrained_checkpoint == fresh_checkpoint_path
                 and not getattr(trainer.model_cfg, "pretrained", None),
                 "split TARGET fresh checkpoint argument differs from its reviewed binding")
    _require(args.optimizer == "AdamW" and type(optimizer) is torch.optim.AdamW
             and args.lr_decay_style == lr_decay_style
             and isinstance(scheduler, torch.optim.lr_scheduler.LambdaLR)
             and scheduler.optimizer is optimizer and scheduler.last_epoch == 0,
             f"split TARGET capture requires native AdamW and fresh {lr_decay_style} LambdaLR")

    groups = optimizer.param_groups
    lrs = scheduler.base_lrs
    _require(bool(groups) and len(groups) == len(lrs) == len(scheduler.lr_lambdas),
             "optimizer groups do not match scheduler base learning rates")
    first = groups[0]
    opt = {key: first[key] for key in ("betas", "eps", "weight_decay")}
    opt["lr"] = lrs[0]
    _require(opt["lr"] > 0 and all(
        base == group["initial_lr"] == opt["lr"]
        and all(group[key] == opt[key] for key in ("betas", "eps", "weight_decay"))
        for group, base in zip(groups, lrs, strict=True)
    ), "optimizer groups do not have a single effective configuration")

    warmup = _integer(args.lr_warmup_iters, "lr_warmup_iters", minimum=0)
    decay = _integer(args.lr_decay_iters, "lr_decay_iters", minimum=warmup + 1)
    ratio = args.min_lr / opt["lr"]
    end = scheduler.lr_lambdas[0](decay)
    _require(0 <= ratio <= 1 and all(
        math.isclose(fn(0), 1 / (warmup + 1), rel_tol=1e-12)
        and math.isclose(fn(warmup), 1, rel_tol=1e-12)
        and fn(decay) == end and math.isclose(end, ratio, rel_tol=1e-12)
        for fn in scheduler.lr_lambdas
    ), "active scheduler disagrees with parsed warmup, decay, or minimum LR")
    return {
        "seed": args.seed,
        "precision": "fp32",
        "micro_batch_size": trainer.dataloaders["vla"].batch_size,
        "world_size": trainer.ctx.world_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "optimizer": {"name": type(optimizer).__name__, "config": opt},
        "scheduler": {"name": "WarmupCosineScheduler", "config": {
            "decay_steps": decay, "end_value": end, "warmup_steps": warmup,
        }},
        "step_unit": "global_optimizer_step",
        "start_step": trainer.completed_steps,
        "steps": trainer.train_iters - trainer.completed_steps,
    }


def _runtime_assets(trainer, references, fresh_checkpoint_path):
    data = trainer.data_cfg
    loader = trainer.dataloaders["vla"]
    data_path = getattr(data, "data_path", None) or getattr(data, "dataset_path", None)
    _require(data_path and Path(loader.dataset.root) == Path(data_path),
             "native dataset root differs from the parsed data configuration")
    return {
        **references,
        "dataset": loader.dataset.root,
        "checkpoint": (trainer.model_cfg.pretrained if fresh_checkpoint_path is None
                       else trainer.training_args.pretrained_checkpoint),
        "tokenizer": data.tokenizer_model_path,
        "fast_tokenizer": data.fast_tokenizer_path,
        "norm_stats": data.norm_stats_path,
    }


def _batch_mapping(batch):
    if isinstance(batch, Mapping):
        return batch
    if is_dataclass(batch):
        values = {field.name: getattr(batch, field.name) for field in fields(batch)}
        if values.keys() == {"data"} and isinstance(values["data"], Mapping):
            return values["data"]
        return values
    raise TargetCaptureError("split Trainer delivered an unsupported batch type")


class _TrainerCapture:
    def __init__(self, trainer, torch, ranks, references, output, lr_decay_style, observe_update,
                 fresh_checkpoint_path):
        self.trainer = trainer
        self.torch = torch
        self.ranks = ranks
        self.references = references
        self.output = output
        self.lr_decay_style = lr_decay_style
        self.observe_update = observe_update
        self.fresh_checkpoint_path = fresh_checkpoint_path
        self.capture = None
        self.trained = False
        self._entered = False
        self._batches = 0
        self._backwards = 0
        self._sync = None

    def train(self, native_train, *args, **kwargs):
        _require(not self._entered, "native Trainer.train can run only once")
        self._entered = True
        trainer = self.trainer
        native_setup = trainer._setup
        native_forward = trainer._train_forward
        native_sync = trainer._grad_sync_ctx
        native_backward_loss = trainer._backward_loss

        with ExitStack() as hooks:
            @wraps(native_setup)
            def setup(*args, **kwargs):
                result = native_setup(*args, **kwargs)
                _require(self.capture is None, "native Trainer setup ran twice")
                rank, world, local = self.ranks
                ctx = trainer.ctx
                _require((ctx.rank, ctx.world_size, ctx.local_rank) == self.ranks
                         and ctx.device.type == "cuda" and ctx.device.index == local
                         and self.torch.cuda.current_device() == local,
                         "native Trainer rank or device differs from torchrun")
                training = _runtime_training(trainer, self.torch, self.lr_decay_style,
                                             self.fresh_checkpoint_path)
                _require(training["start_step"] == 0
                         and training["micro_batch_size"] == trainer.training_args.per_device_batch_size,
                         "native Trainer started outside the fresh window or changed its batch size")
                self.capture = TargetCapture(self.output, training,
                                             _runtime_assets(trainer, self.references,
                                                             self.fresh_checkpoint_path),
                                             rank=rank, world_size=world)
                optimizer = trainer.optimizer
                native_step = optimizer.step

                @wraps(native_step)
                def step(*args, **kwargs):
                    capture = self.capture
                    _require(self._batches == self._backwards == capture.grad_accum
                             and self._sync is None,
                             "optimizer called without a complete native forward/backward cycle")
                    position = self._step()
                    scheduler = trainer.lr_scheduler
                    _require(scheduler.last_epoch == position and all(
                        group["lr"] == base * factor(position)
                        for group, base, factor in zip(
                            optimizer.param_groups, scheduler.base_lrs, scheduler.lr_lambdas, strict=True
                        )
                    ), "live scheduler or optimizer learning rate drifted at the native update")
                    if self.observe_update is not None:
                        self.observe_update(trainer, position)
                    result = native_step(*args, **kwargs)
                    capture.complete_step(step=position)
                    self._batches = self._backwards = 0
                    return result

                hooks.enter_context(_replace(optimizer, "step", step))
                return result

            @wraps(native_forward)
            def forward(batch, *args, **kwargs):
                capture = self.capture
                _require(self._batches == self._backwards and self._batches < capture.grad_accum,
                         "native forward/backward order differs from gradient accumulation")
                delivered = _batch_mapping(batch)
                _require(len(batch_sample_ids(delivered)) == capture.micro_batch,
                         "native forward batch size differs from the loader")
                capture.record_batch(delivered, step=self._step())
                self._batches += 1
                return native_forward(batch, *args, **kwargs)

            @contextmanager
            @wraps(native_sync)
            def sync(sync_grads):
                _require(type(sync_grads) is bool and self._sync is None,
                         "unexpected native gradient synchronization context")
                with native_sync(sync_grads) as value:
                    self._sync = sync_grads
                    try:
                        yield value
                    finally:
                        self._sync = None

            @wraps(native_backward_loss)
            def backward_loss(*args, **kwargs):
                capture = self.capture
                _require(self._batches == self._backwards + 1
                         and self._sync is (self._batches == capture.grad_accum),
                         "native backward ran outside the expected accumulation boundary")
                native_backward = self.torch.Tensor.backward
                called = False

                @wraps(native_backward)
                def backward(scalar, *args, **kwargs):
                    nonlocal called
                    _require(not called, "native trainer called backward twice for one batch")
                    called = True
                    if self._sync:
                        capture.observe_loss(scalar, step=self._step())
                    return native_backward(scalar, *args, **kwargs)

                with _replace(self.torch.Tensor, "backward", backward):
                    result = native_backward_loss(*args, **kwargs)
                _require(called, "native trainer did not call Tensor.backward")
                self._backwards += 1
                return result

            for name, hook in (("_setup", setup), ("_train_forward", forward),
                               ("_grad_sync_ctx", sync), ("_backward_loss", backward_loss)):
                hooks.enter_context(_replace(trainer, name, hook))
            result = native_train(*args, **kwargs)
        self.trained = True
        return result

    def _step(self):
        step = _integer(self.trainer.completed_steps, "native completed_steps", minimum=0)
        _require(step == self.capture.start_step + len(self.capture.records),
                 "native step counter drifted from completed optimizer updates")
        return step

    def finalize(self):
        _require(self.trained and self.capture is not None and not self._batches
                 and self.trainer.completed_steps == self.capture.start_step + self.capture.steps,
                 "native training did not return after completing its full optimizer window")
        return self.capture.finalize()


def _run_native(entry, argv, torch, ranks, references, output, lr_decay_style, observe_update,
                fresh_checkpoint_path):
    snapshot = entry.parent.parent
    sys.path.insert(0, str(snapshot))
    old_argv = sys.argv
    try:
        builder = importlib.import_module("loongforge.training.trainer_builder")
        _require(Path(builder.__file__).resolve().is_relative_to(snapshot),
                 "native trainer builder was imported outside the candidate")
        native_build = builder.build_model_trainer
        observed = None
        with ExitStack() as hooks:
            @wraps(native_build)
            def build(engine):
                nonlocal observed
                _require(observed is None, "native entry constructed multiple trainers")
                trainer = native_build(engine)
                _require(type(trainer).__name__ == "FinetuneTrainer"
                         and type(trainer).__module__ == "loongforge.training.embodied.sft",
                         "native entry did not build the supported split FinetuneTrainer")
                observed = _TrainerCapture(trainer, torch, ranks, references, output,
                                           lr_decay_style, observe_update, fresh_checkpoint_path)
                native_train = trainer.train

                @wraps(native_train)
                def train(*args, **kwargs):
                    return observed.train(native_train, *args, **kwargs)

                hooks.enter_context(_replace(trainer, "train", train))
                return trainer

            hooks.enter_context(_replace(builder, "build_model_trainer", build))
            sys.argv = [str(entry), *argv]
            try:
                runpy.run_path(str(entry), run_name="__main__")
            except SystemExit as exc:
                if exc.code is not None and not (isinstance(exc.code, int) and exc.code == 0):
                    raise
            _require(observed is not None, "native entry did not construct a trainer")
            observed.finalize()
    finally:
        sys.argv = old_argv
        sys.path.remove(str(snapshot))


def main(argv=None, *, lr_decay_style="giga_warmup_cosine", observe_update=None,
         fresh_checkpoint_path=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--warmup-cosine"]:
        lr_decay_style = "warmup_cosine"
        argv = argv[1:]
    if argv[:1] == ["--fresh-checkpoint"]:
        _require(len(argv) >= 3 and fresh_checkpoint_path is None and Path(argv[1]).is_absolute(),
                 "split TARGET requires an absolute reviewed checkpoint path")
        fresh_checkpoint_path = argv[1]
        argv = argv[2:]
    snapshot = Path(os.environ.get("LOONGFORGE_PATH", ""))
    entry = snapshot / "loongforge/train.py"
    _require(snapshot.is_absolute() and snapshot.resolve() == snapshot
             and argv and Path(argv[0]) == entry and entry.resolve() == entry and entry.is_file(),
             "split TARGET requires the native entry under the bound candidate snapshot")
    output = os.environ.get(OBSERVATION_ENV, "")
    _require(bool(output) and Path(output).is_absolute() and Path(output).is_dir(),
             "split TARGET requires a prepared observation directory")
    references = json.loads(os.environ.get(REFERENCE_ASSETS_ENV, "{}"))
    _require(isinstance(references, dict) and references.keys() <= REFERENCE_ASSETS,
             "unexpected TARGET reference assets")
    native = NATIVE_ROOT_ASSETS & references.keys()
    _require(not native or native == NATIVE_ROOT_ASSETS, "incomplete TARGET native roots")
    sys.path[:0] = [references[key] for key in sorted(native)]

    import torch

    _run_native(entry, argv[1:], torch, _rank_identity(torch), references, output,
                lr_decay_style, observe_update, fresh_checkpoint_path)
    return 0
