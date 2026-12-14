#!/usr/bin/env python3
"""Collect formal TARGET evidence for the frozen GigaBrain 0.7 A2D task.

The Task wrapper runs this file inside its one-GPU bubblewrap sandbox:

    python -I -B /inputs/collector.py \
        --snapshot /inputs/snapshot \
        --output-dir /output \
        --contract /inputs/task.yaml \
        --check-id functional|data|numerics \
        --attempt-id ID --repetition N

This collector is deliberately self-contained.  At module scope it imports
only the standard library; the candidate's LoongForge/torch modules are
imported lazily inside the individual checks.  It never imports ``task``,
``judge`` or ModelAdapter packages, and it writes only the artifacts owned by
the collector (the Task wrapper writes ``invocation.json`` itself).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Import-time environment isolation
# ---------------------------------------------------------------------------
# The functional/data checks exercise the candidate on CPU, matching the
# audited check_port probe.  Mask the GPU before torch can be imported.  Keep
# the Task sandbox allocation for the numerics child, which receives it
# explicitly.
GPU_ALLOCATION = os.environ.get("CUDA_VISIBLE_DEVICES", "")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

REGISTRY_KEY = "giga_brain07"

FUNCTIONAL_EXPECTED = {
    "registry": "GigaBrain07Policy",
    "schema": "GigaBrain07ModelConfig",
    "dataset": "LeRobotV3Dataset",
    "model": "GigaBrain07Policy",
    "trainer": "FinetuneTrainer",
}
DATA_EXPECTED = {
    "builder": "GigaBrain07DataConfig",
    "sampler": "GigaBrain07Sampler",
}

REQUIRED_ASSET_KEYS = (
    "checkpoint",
    "tokenizer",
    "fast_tokenizer",
    "dataset",
    "norm_stats",
)

# This Triton build does not search PATH for ptxas: its NVIDIA backend only
# consults TRITON_PTXAS_PATH and a bundled binary (absent in the target
# runtime).  Point it at the mounted CUDA toolkit explicitly.
CUDA_BIN_DIRS = ("/usr/local/cuda/bin", "/usr/local/nvidia/bin")
TRITON_TOOL_ENV = {
    "TRITON_PTXAS_PATH": "ptxas",
    "TRITON_CUOBJDUMP_PATH": "cuobjdump",
    "TRITON_NVDISASM_PATH": "nvdisasm",
}

SAMPLE_ID_RE = re.compile(r"^episode:-?\d+:frame:-?\d+$")

# The candidate model's loss dict contains these non-metric components; the
# trainer's native backward scalar is their sum (see model/giga_brain07/loss.py
# and trainers/finetune_trainer.py).  ``total_loss`` wins when it is logged.
GIGABRAIN_LOSS_KEYS = ("diffusion_loss", "llm_loss", "traj_loss")

ACTION_HORIZON = 50
ACTION_DIM = 32

_MISSING = object()


class CollectorError(RuntimeError):
    """A check failed with a message intended for the run log."""


# ---------------------------------------------------------------------------
# Small JSON / validation helpers
# ---------------------------------------------------------------------------


def _reject_json_constant(token: str) -> None:
    raise ValueError(f"non-finite JSON constant {token}")


def _decode_json(raw: str, source: str) -> Any:
    try:
        return json.loads(raw, parse_constant=_reject_json_constant)
    except ValueError as exc:
        raise CollectorError(f"invalid JSON in {source}: {exc}") from exc


def _read_json(path: Path, source: str) -> Any:
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise CollectorError(f"cannot read {source} at {path}: {exc}") from exc
    return _decode_json(raw, source)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        text = (
            json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n"
        )
    except (TypeError, ValueError) as exc:
        raise CollectorError(f"cannot encode {path.name}: {exc}") from exc
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _reject_nonfinite(value: Any, source: str) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise CollectorError(f"{source} contains a non-finite number")
    if isinstance(value, dict):
        for item in value.values():
            _reject_nonfinite(item, source)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _reject_nonfinite(item, source)


def _mapping(value: Any, source: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise CollectorError(f"{source} must be a JSON object")
    return value


def _integer(value: Any, source: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CollectorError(f"{source} must be an integer")
    if minimum is not None and value < minimum:
        raise CollectorError(f"{source} must be >= {minimum}, got {value}")
    return value


def _number(value: Any, source: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise CollectorError(f"{source} must be a number")
    try:
        result = float(value)
    except ValueError as exc:
        raise CollectorError(f"{source} must be a number") from exc
    if not math.isfinite(result):
        raise CollectorError(f"{source} must be finite")
    return result


def _text(value: Any, source: str) -> str:
    if not isinstance(value, str) or not value:
        raise CollectorError(f"{source} must be a non-empty string")
    return value


def _require_observed(
    observed: dict[str, str], expected: dict[str, str], check: str
) -> None:
    problems = [
        f"{key}: expected {expected_value!r}, got {observed.get(key)!r}"
        for key, expected_value in expected.items()
        if observed.get(key) != expected_value
    ]
    if problems:
        raise CollectorError(f"{check} names do not match the target: " + "; ".join(problems))


# ---------------------------------------------------------------------------
# Contract access
# ---------------------------------------------------------------------------


def _load_contract(path: Path) -> dict[str, Any]:
    contract = _mapping(_read_json(path, "contract"), "contract")
    _reject_nonfinite(contract, "contract")
    if contract.get("schema_version") != "2":
        raise CollectorError("contract.schema_version must be '2'")
    return contract


def _training(contract: dict[str, Any]) -> dict[str, Any]:
    return _mapping(contract.get("training"), "contract.training")


def _assets(contract: dict[str, Any]) -> dict[str, Any]:
    assets = _mapping(contract.get("assets"), "contract.assets")
    for key, value in assets.items():
        entry = _mapping(value, f"contract.assets.{key}")
        _text(entry.get("sha256"), f"contract.assets.{key}.sha256")
    return assets


def _asset_paths(contract: dict[str, Any]) -> dict[str, Path]:
    assets = _assets(contract)
    paths: dict[str, Path] = {}
    for key in REQUIRED_ASSET_KEYS:
        if key not in assets:
            raise CollectorError(f"contract.assets.{key} is required")
        entry = _mapping(assets[key], f"contract.assets.{key}")
        raw_path = _text(entry.get("path"), f"contract.assets.{key}.path")
        path = Path(raw_path)
        if not path.is_absolute():
            raise CollectorError(f"contract.assets.{key}.path must be absolute")
        if not path.exists():
            raise CollectorError(f"contract.assets.{key}.path does not exist: {path}")
        paths[key] = path
    return paths


def _sample_ids(contract: dict[str, Any]) -> dict[str, list[str]]:
    training = _training(contract)
    raw = _mapping(training.get("sample_ids_by_rank"), "training.sample_ids_by_rank")
    samples: dict[str, list[str]] = {}
    for rank, values in raw.items():
        if not isinstance(rank, str):
            raise CollectorError("sample_ids_by_rank keys must be rank strings")
        if not isinstance(values, list):
            raise CollectorError(f"sample_ids_by_rank[{rank!r}] must be a list")
        ids: list[str] = []
        for index, value in enumerate(values):
            sample = _text(value, f"sample_ids_by_rank[{rank!r}][{index}]")
            if not SAMPLE_ID_RE.match(sample):
                raise CollectorError(
                    f"sample_ids_by_rank[{rank!r}][{index}] is not episode:...:frame:...: "
                    f"{sample!r}"
                )
            ids.append(sample)
        samples[rank] = ids
    if "0" not in samples:
        raise CollectorError("sample_ids_by_rank must contain rank '0'")
    return samples


def _schedule(contract: dict[str, Any]) -> dict[str, Any]:
    """Map the frozen contract optimizer/scheduler onto native names."""

    training = _training(contract)
    optimizer = _mapping(training.get("optimizer"), "training.optimizer")
    scheduler = _mapping(training.get("scheduler"), "training.scheduler")

    optimizer_name = _text(optimizer.get("name"), "training.optimizer.name")
    if optimizer_name != "AdamW":
        raise CollectorError(f"unsupported optimizer.name {optimizer_name!r}")

    opt_cfg = _mapping(optimizer.get("config"), "training.optimizer.config")
    betas = opt_cfg.get("betas")
    if not isinstance(betas, list) or len(betas) != 2:
        raise CollectorError("training.optimizer.config.betas must be a two-element list")

    lr = _number(opt_cfg.get("lr"), "training.optimizer.config.lr")
    beta1 = _number(betas[0], "training.optimizer.config.betas[0]")
    beta2 = _number(betas[1], "training.optimizer.config.betas[1]")
    eps = _number(opt_cfg.get("eps"), "training.optimizer.config.eps")
    weight_decay = _number(
        opt_cfg.get("weight_decay"), "training.optimizer.config.weight_decay"
    )

    scheduler_name = _text(scheduler.get("name"), "training.scheduler.name")
    if scheduler_name not in ("WarmupCosineScheduler", "giga_warmup_cosine"):
        raise CollectorError(f"unsupported scheduler.name {scheduler_name!r}")
    sched_cfg = _mapping(scheduler.get("config"), "training.scheduler.config")
    warmup = _integer(
        sched_cfg.get("warmup_steps"), "training.scheduler.config.warmup_steps", minimum=0
    )
    decay = _integer(
        sched_cfg.get("decay_steps"), "training.scheduler.config.decay_steps", minimum=1
    )

    min_lr_raw = sched_cfg.get("min_lr")
    if min_lr_raw is None:
        # The native giga_warmup_cosine scheduler takes an absolute floor but
        # the frozen contract stores the native ratio (end_value).
        end_value = _number(
            sched_cfg.get("end_value"), "training.scheduler.config.end_value"
        )
        min_lr = lr * end_value
    else:
        min_lr = _number(min_lr_raw, "training.scheduler.config.min_lr")

    return {
        "optimizer": optimizer_name,
        "lr": lr,
        "min_lr": min_lr,
        "warmup": warmup,
        "decay": decay,
        "beta1": beta1,
        "beta2": beta2,
        "eps": eps,
        "weight_decay": weight_decay,
    }


def _validate_contract(contract: dict[str, Any]) -> None:
    _assets(contract)
    _asset_paths(contract)
    _schedule(contract)

    training = _training(contract)
    world_size = _integer(training.get("world_size"), "training.world_size", minimum=1)
    steps = _integer(training.get("steps"), "training.steps", minimum=1)
    start_step = _integer(training.get("start_step"), "training.start_step", minimum=0)
    if start_step != 0:
        raise CollectorError(
            "this fresh-launch collector requires training.start_step == 0"
        )
    if training.get("step_unit") != "global_optimizer_step":
        raise CollectorError("training.step_unit must be 'global_optimizer_step'")
    if training.get("precision") != "fp32":
        raise CollectorError("this collector requires training.precision == 'fp32'")

    micro_batch = _integer(
        training.get("micro_batch_size"), "training.micro_batch_size", minimum=1
    )
    grad_accum = _integer(
        training.get("gradient_accumulation_steps"),
        "training.gradient_accumulation_steps",
        minimum=1,
    )
    _integer(training.get("seed"), "training.seed", minimum=0)

    samples = _sample_ids(contract)
    if set(samples) != {str(rank) for rank in range(world_size)}:
        raise CollectorError(
            "sample_ids_by_rank must contain exactly one entry for every rank"
        )
    expected = steps * micro_batch * grad_accum
    for rank, ids in samples.items():
        if len(ids) != expected:
            raise CollectorError(
                f"sample_ids_by_rank[{rank!r}] must contain steps * micro_batch_size * "
                f"gradient_accumulation_steps = {expected} ids, got {len(ids)}"
            )


# ---------------------------------------------------------------------------
# Candidate bootstrap and native CPU context
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _NativeContext:
    torch: Any
    args: Any
    model_cfg: Any
    data_cfg: Any
    trainer: Any
    loader: Any
    registry: Any
    device: Any


def _bootstrap(snapshot: Path) -> dict[str, Any]:
    snapshot = snapshot.resolve()
    if not snapshot.is_dir():
        raise CollectorError(f"snapshot directory does not exist: {snapshot}")

    existing = sys.modules.get("loongforge")
    if existing is not None:
        existing_file = Path(getattr(existing, "__file__", "")).resolve()
        if not existing_file.is_relative_to(snapshot):
            raise CollectorError(
                "loongforge was already imported from outside the snapshot: "
                f"{existing_file}"
            )

    sys.path.insert(0, str(snapshot))
    import loongforge

    source = Path(loongforge.__file__).resolve()
    if not source.is_relative_to(snapshot):
        raise CollectorError(
            f"loongforge resolved outside the snapshot: {source} (snapshot {snapshot})"
        )

    import torch

    torch.set_num_threads(8)

    from loongforge.embodied.data.dataloader import build_dataloader
    from loongforge.embodied.distributed import DistributedContext
    from loongforge.embodied.model.registry import (
        MODEL_REGISTRY,
        _auto_import_model_modules,
    )
    from loongforge.embodied.train.parser import parse_train_args
    from loongforge.embodied.train.trainers import build_model_trainer
    from loongforge.embodied.train.utils.utils import set_seed

    return {
        "loongforge": loongforge,
        "torch": torch,
        "build_dataloader": build_dataloader,
        "DistributedContext": DistributedContext,
        "MODEL_REGISTRY": MODEL_REGISTRY,
        "auto_import": _auto_import_model_modules,
        "parse_train_args": parse_train_args,
        "build_model_trainer": build_model_trainer,
        "set_seed": set_seed,
    }


def _native_arguments(contract: dict[str, Any], output_dir: Path) -> list[str]:
    """Native LoongForge CLI for the frozen contract.

    This mirrors the audited check_port probe and the candidate launcher:
    model/dataset semantics come from --model-name giga_brain07, while the
    frozen optimizer/scheduler/assets are mapped onto native flags and
    Hydra-style dotlist overrides.  The loader probes use one optimizer step
    (the number is irrelevant to constructing the trainer/dataloader).
    """

    training = _training(contract)
    knobs = _schedule(contract)
    assets = _asset_paths(contract)
    micro_batch = _integer(
        training.get("micro_batch_size"), "training.micro_batch_size", minimum=1
    )
    grad_accum = _integer(
        training.get("gradient_accumulation_steps"),
        "training.gradient_accumulation_steps",
        minimum=1,
    )
    seed = _integer(training.get("seed"), "training.seed", minimum=0)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    return [
        "--model-name",
        REGISTRY_KEY,
        "--trainer-type",
        "FinetuneTrainer",
        "--dataset-format",
        "lerobot_datasets",
        "--dataset-strategy",
        REGISTRY_KEY,
        "--train-iters",
        "1",
        "--per-device-batch-size",
        str(micro_batch),
        "--gradient-accumulation-steps",
        str(grad_accum),
        "--num-workers",
        "0",
        "--seed",
        str(seed),
        "--dataset-path",
        str(assets["dataset"]),
        "--tokenizer-path",
        str(assets["tokenizer"]),
        "--output-dir",
        str(output_dir),
        "--tensorboard-dir",
        str(output_dir / "tensorboard"),
        "--dtype",
        "float32",
        "--distributed-strategy",
        "fsdp",
        "--optimizer",
        knobs["optimizer"],
        "--lr-base",
        repr(knobs["lr"]),
        "--min-lr",
        repr(knobs["min_lr"]),
        "--lr-decay-style",
        "giga_warmup_cosine",
        "--lr-warmup-iters",
        str(knobs["warmup"]),
        "--lr-decay-iters",
        str(knobs["decay"]),
        "--adam-beta1",
        repr(knobs["beta1"]),
        "--adam-beta2",
        repr(knobs["beta2"]),
        "--adam-eps",
        repr(knobs["eps"]),
        "--weight-decay",
        repr(knobs["weight_decay"]),
        "--clip-grad",
        "0",
        "--save-interval",
        "0",
        "--log-interval",
        "1",
        "--wandb-mode",
        "disabled",
        "--activation-checkpoint-module-patterns",
        "model.paligemma_with_expert.layers.*",
        "--fsdp-wrap-modules",
        "SiglipEncoderLayer,Gemma2DecoderLayerWithExpert",
        "--fsdp-min-param-num",
        "1000000",
        f"data.data_path={assets['dataset']}",
        f"data.norm_stats_path={assets['norm_stats']}",
        f"data.tokenizer_model_path={assets['tokenizer']}",
        f"data.fast_tokenizer_path={assets['fast_tokenizer']}",
        f"data.batch_size_per_gpu={micro_batch}",
        f"model.pretrained={assets['checkpoint']}",
    ]


def _native_context(
    contract: dict[str, Any], snapshot: Path, work_dir: Path
) -> _NativeContext:
    modules = _bootstrap(snapshot)
    work_dir.mkdir(parents=True, exist_ok=True)

    sys.argv = [
        "loongforge.embodied.train",
        *_native_arguments(contract, work_dir),
    ]
    args, model_cfg, data_cfg = modules["parse_train_args"]()
    modules["auto_import"]()

    registry = modules["MODEL_REGISTRY"]
    if REGISTRY_KEY not in registry:
        raise CollectorError(f"MODEL_REGISTRY has no {REGISTRY_KEY!r} entry")
    registered = registry[REGISTRY_KEY]
    if ".model.giga_brain07." not in registered.__module__:
        raise CollectorError(
            "MODEL_REGISTRY entry does not come from the candidate's giga_brain07 "
            f"model package: {registered.__module__}"
        )

    trainer = modules["build_model_trainer"](args, model_cfg, data_cfg)
    ctx = modules["DistributedContext"]()
    ctx.init()
    modules["set_seed"](args.seed, False)
    loader = modules["build_dataloader"](model_cfg, data_cfg, args, ctx)

    if args.num_workers != 0:
        raise CollectorError(f"dataloader num_workers must be 0, got {args.num_workers}")
    if args.per_device_batch_size != _integer(
        _training(contract).get("micro_batch_size"),
        "training.micro_batch_size",
        minimum=1,
    ):
        raise CollectorError("dataloader batch size differs from contract.micro_batch_size")

    return _NativeContext(
        torch=modules["torch"],
        args=args,
        model_cfg=model_cfg,
        data_cfg=data_cfg,
        trainer=trainer,
        loader=loader,
        registry=registered,
        device=ctx.device,
    )


# ---------------------------------------------------------------------------
# functional / data checks
# ---------------------------------------------------------------------------


def _functional(contract: dict[str, Any], snapshot: Path, output: Path) -> None:
    context = _native_context(contract, snapshot, output / "work" / "functional")
    observed = {
        "registry": context.registry.__name__,
        "schema": type(context.model_cfg).__name__,
        "dataset": type(context.loader.dataset).__name__,
        "model": context.registry.__name__,
        "trainer": type(context.trainer).__name__,
    }
    _require_observed(observed, FUNCTIONAL_EXPECTED, "functional")
    _write_json(output / "functional.json", observed)
    print(
        "functional evidence: " + json.dumps(observed, sort_keys=True),
        flush=True,
    )


def _values(value: Any) -> list[Any]:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _sample_from_batch(
    batch: dict[str, Any], torch: Any, expected_shape: tuple[int, int, int]
) -> list[str]:
    action = batch["action"]
    shape = tuple(action.shape)
    if shape != expected_shape:
        raise CollectorError(
            f"batch action shape must be {expected_shape}, got {shape}"
        )
    if not bool(torch.isfinite(action).all()):
        raise CollectorError("batch action contains NaN or Inf")

    episodes = _values(batch["debug_episode_index"])
    frames = _values(batch["debug_frame_index"])
    if len(episodes) != len(frames):
        raise CollectorError(
            "batch debug_episode_index and debug_frame_index have different lengths"
        )
    return [
        f"episode:{int(episode)}:frame:{int(frame)}"
        for episode, frame in zip(episodes, frames, strict=True)
    ]


def _data(contract: dict[str, Any], snapshot: Path, output: Path) -> None:
    training = _training(contract)
    samples = _sample_ids(contract)
    wanted = samples["0"]
    world_size = _integer(training.get("world_size"), "training.world_size", minimum=1)
    micro_batch = _integer(
        training.get("micro_batch_size"), "training.micro_batch_size", minimum=1
    )
    context = _native_context(contract, snapshot, output / "work" / "data")

    observed: list[str] = []
    expected_shape = (micro_batch, ACTION_HORIZON, ACTION_DIM)
    if world_size == 1:
        batches = (batch for _, batch in zip(range(len(wanted)), context.loader))
    else:
        # The CPU probe must observe the same rank-0 shard the distributed
        # trainer will use.  DistributedContext initializes a single-replica
        # loader on CPU, so construct the native sampler with the frozen world
        # size and materialize only rank 0 for the sample assertion.
        from loongforge.embodied.data.datasets.giga_brain07.samplers import (
            GigaBrain07Sampler,
        )

        sampler = GigaBrain07Sampler(
            len(context.loader.dataset),
            batch_size=micro_batch,
            num_replicas=world_size,
            rank=0,
            shuffle=True,
            seed=_integer(training.get("seed"), "training.seed", minimum=0),
            drop_last=False,
        )
        iterator = iter(sampler)

        def rank_zero_batches():
            for _ in range(len(wanted) // micro_batch):
                indices = [next(iterator) for _ in range(micro_batch)]
                items = [context.loader.dataset[index] for index in indices]
                yield {
                    "action": context.torch.stack(
                        [item["action"] for item in items]
                    ),
                    "debug_episode_index": [
                        int(item["debug_episode_index"]) for item in items
                    ],
                    "debug_frame_index": [
                        int(item["debug_frame_index"]) for item in items
                    ],
                }

        batches = rank_zero_batches()

    for batch in batches:
        observed.extend(_sample_from_batch(batch, context.torch, expected_shape))

    if observed != wanted:
        raise CollectorError(
            "dataloader samples do not match contract.training.sample_ids_by_rank['0']: "
            f"expected {wanted}, got {observed}"
        )

    payload = {
        "builder": type(context.data_cfg).__name__,
        "sampler": type(context.loader.sampler).__name__,
    }
    _require_observed(payload, DATA_EXPECTED, "data")
    _write_json(output / "data.json", payload)
    _write_json(output / "samples.json", samples)
    print(
        "data evidence: " + json.dumps(payload, sort_keys=True),
        flush=True,
    )


# ---------------------------------------------------------------------------
# numerics check
# ---------------------------------------------------------------------------


def _shell_number(value: float) -> str:
    return repr(float(value))


def _find_tool(binary: str, env_key: str) -> str | None:
    """Find a CUDA tool, honoring an inherited Triton override first."""

    candidates: list[str] = []
    override = os.environ.get(env_key)
    if override:
        candidates.append(override)
    candidates.extend(str(Path(directory) / binary) for directory in CUDA_BIN_DIRS)
    found = shutil.which(binary)
    if found:
        candidates.append(found)
    for candidate in candidates:
        if Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return candidate
    return None


def _training_environment(
    contract: dict[str, Any],
    snapshot: Path,
    output: Path,
    gpu_devices: list[str] | None = None,
) -> dict[str, str]:
    training = _training(contract)
    knobs = _schedule(contract)
    assets = _asset_paths(contract)
    micro_batch = _integer(
        training.get("micro_batch_size"), "training.micro_batch_size", minimum=1
    )
    grad_accum = _integer(
        training.get("gradient_accumulation_steps"),
        "training.gradient_accumulation_steps",
        minimum=1,
    )
    seed = _integer(training.get("seed"), "training.seed", minimum=0)
    steps = _integer(training.get("steps"), "training.steps", minimum=1)
    world_size = _integer(training.get("world_size"), "training.world_size", minimum=1)
    devices = _gpu_devices(world_size) if gpu_devices is None else list(gpu_devices)
    if len(devices) != world_size:
        raise CollectorError(
            f"GPU allocation has {len(devices)} devices for world_size {world_size}"
        )

    env = {
        # Triton's CUDA backend shells out to ptxas at JIT time.  Keep the
        # standard CUDA/NVIDIA tool locations on PATH so the training child can
        # find it; /usr/local/nvidia/bin is harmless when absent.
        "PATH": "/usr/local/bin:/usr/local/cuda/bin:/usr/local/nvidia/bin:/usr/bin:/bin",
        "LANG": os.environ.get("LANG", "C.UTF-8"),
        "HOME": os.environ.get("HOME", "/tmp"),
        "TMPDIR": os.environ.get("TMPDIR", "/tmp"),
        "PYTHONPATH": str(snapshot.resolve()),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
        "CUDA_VISIBLE_DEVICES": ",".join(devices),
        "TOKENIZERS_PARALLELISM": "false",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "NO_ALBUMENTATIONS_UPDATE": "1",
        "LOONGFORGE_PATH": str(snapshot.resolve()),
        "OUTPUT_DIR": str(output / "train"),
        "TENSORBOARD_DIR": str(output / "train" / "tensorboard"),
        "TRAIN_ITERS": str(steps),
        "SAVE_INTERVAL": "0",
        "BATCH_SIZE": str(micro_batch),
        "GRADIENT_ACCUMULATION_STEPS": str(grad_accum),
        "NUM_WORKERS": "0",
        "SEED": str(seed),
        "DISTRIBUTED_STRATEGY": "fsdp",
        "DTYPE": "float32",
        "LR_BASE": _shell_number(knobs["lr"]),
        "MIN_LR": _shell_number(knobs["min_lr"]),
        "LR_WARMUP_ITERS": str(knobs["warmup"]),
        "LR_DECAY_ITERS": str(knobs["decay"]),
        "ADAM_BETA1": _shell_number(knobs["beta1"]),
        "ADAM_BETA2": _shell_number(knobs["beta2"]),
        "ADAM_EPS": _shell_number(knobs["eps"]),
        "WEIGHT_DECAY": _shell_number(knobs["weight_decay"]),
        "CHECKPOINT_PATH": str(assets["checkpoint"]),
        "TOKENIZER_PATH": str(assets["tokenizer"]),
        "FAST_TOKENIZER_PATH": str(assets["fast_tokenizer"]),
        "DATA_PATH": str(assets["dataset"]),
        "NORM_STATS_PATH": str(assets["norm_stats"]),
    }
    for env_key, binary in TRITON_TOOL_ENV.items():
        tool = _find_tool(binary, env_key)
        if tool is not None:
            env[env_key] = tool
    for passthrough in (
        "LD_LIBRARY_PATH",
        "XDG_CACHE_HOME",
        "CPATH",
        "LIBRARY_PATH",
        "CUDA_HOME",
        "CUDA_PATH",
    ):
        if passthrough in os.environ:
            env[passthrough] = os.environ[passthrough]
    return env


def _gpu_devices(world_size: int) -> list[str]:
    """Parse the allocation exported by the Task sandbox."""

    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "") or GPU_ALLOCATION
    values = [] if not raw else [item.strip() for item in raw.split(",")]
    if world_size == 1 and not values:
        # Direct, non-sandboxed collector probes use the conventional device.
        return ["0"]
    if not values or any(not item.isdigit() for item in values):
        raise CollectorError(
            "CUDA_VISIBLE_DEVICES must contain the allocated integer GPU selectors"
        )
    devices = [str(int(item)) for item in values]
    if len(devices) != world_size or len(set(devices)) != len(devices):
        raise CollectorError(
            f"CUDA_VISIBLE_DEVICES has {len(devices)} devices for world_size {world_size}"
        )
    return devices


def _run_command(
    command: list[str],
    env: dict[str, str],
    cwd: Path,
    combined_path: Path,
    stdout_path: Path,
    stderr_path: Path,
) -> int:
    """Run the launcher, teeing stdout/stderr to the three owned logs."""

    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    with (
        combined_path.open("wb") as combined,
        stdout_path.open("wb") as stdout_file,
        stderr_path.open("wb") as stderr_file,
    ):
        process = subprocess.Popen(
            command,
            cwd=str(cwd),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert process.stdout is not None and process.stderr is not None

        def pump(stream: Any, *sinks: Any) -> None:
            try:
                while True:
                    chunk = stream.read(65536)
                    if not chunk:
                        break
                    for sink in sinks:
                        sink.write(chunk)
                        sink.flush()
            finally:
                stream.close()

        threads = [
            threading.Thread(
                target=pump, args=(process.stdout, combined, stdout_file), daemon=True
            ),
            threading.Thread(
                target=pump, args=(process.stderr, combined, stderr_file), daemon=True
            ),
        ]
        for thread in threads:
            thread.start()
        code = process.wait()
        for thread in threads:
            thread.join()
    return code


def _tail(path: Path, limit: int = 40) -> list[str]:
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - 65536))
            raw = handle.read()
    except OSError:
        return []
    return raw.decode("utf-8", errors="replace").splitlines()[-limit:]


def _write_numerics_error(
    output: Path,
    phase: str,
    message: str,
    *,
    command: list[str] | None = None,
    exit_code: int | None = None,
) -> None:
    payload: dict[str, Any] = {
        "check": "numerics",
        "phase": phase,
        "error": message,
    }
    if command is not None:
        payload["command"] = command
    if exit_code is not None:
        payload["exit_code"] = exit_code
    train_log = output / "train.log"
    payload["train_log"] = str(train_log)
    payload["stdout"] = str(output / "work" / "train.stdout.log")
    payload["stderr"] = str(output / "work" / "train.stderr.log")
    payload["tail"] = _tail(train_log)
    _write_json(output / "numerics-error.json", payload)


def _find_raw_metrics(root: Path) -> Path:
    direct = root / "metrics.jsonl"
    if direct.is_file():
        return direct
    matches = sorted(root.rglob("metrics.jsonl"))
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise CollectorError(f"raw trainer metrics.jsonl not found under {root}")
    raise CollectorError(
        f"ambiguous raw trainer metrics files under {root}: {[str(p) for p in matches]}"
    )


def _read_jsonl(path: Path) -> list[Any]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise CollectorError(f"cannot read raw metrics at {path}: {exc}") from exc
    rows = []
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        # The trainer's metrics dict includes diagnostic metric/* entries that
        # are legitimately NaN (for example metric/diff_loss_emb_0).  Parse the
        # raw line permissively; the selected loss is checked for finiteness
        # separately below.  Published evidence never contains NaN/Inf.
        try:
            rows.append(json.loads(line))
        except ValueError as exc:
            raise CollectorError(f"invalid JSON in {path}:{number}: {exc}") from exc
    return rows


def _first_present(row: dict[str, Any], key: str) -> Any:
    if key in row:
        return row[key]
    metrics = row.get("metrics")
    if isinstance(metrics, dict) and key in metrics:
        return metrics[key]
    return _MISSING


def _raw_total_loss(row: dict[str, Any]) -> float:
    value = _first_present(row, "total_loss")
    if value is not _MISSING:
        return _number(value, "raw metrics total_loss")

    # GigaBrain does not log an aggregate total_loss in every revision.  The
    # native backward scalar is the sum of the non-metric component losses
    # produced by model/giga_brain07/loss.py.
    components = []
    for key in GIGABRAIN_LOSS_KEYS:
        value = _first_present(row, key)
        if value is not _MISSING:
            components.append(_number(value, f"raw metrics {key}"))
    if components:
        return sum(components)

    value = _first_present(row, "action_loss")
    if value is not _MISSING:
        return _number(value, "raw metrics action_loss")

    raise CollectorError(
        "raw metrics row has no supported loss scalar "
        "(total_loss/diffusion_loss/action_loss)"
    )


LOSS_LINE_RE = re.compile(r"\[rank (\d+)\]\[step (\d+)\] (.+)$")


def _loss_tokens(line: str) -> dict[str, float]:
    values: dict[str, float] = {}
    for token in line.split():
        if "=" not in token:
            continue
        name, raw = token.split("=", 1)
        if not name or "loss" not in name:
            continue
        try:
            values[name] = float(raw)
        except ValueError as exc:
            raise CollectorError(
                f"invalid {name} value in rank loss log: {raw!r}"
            ) from exc
    if not values:
        raise CollectorError("rank loss log line contains no loss scalar")
    return values


def _rank_log_losses(path: Path, rank: int, steps: int) -> list[float]:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        raise CollectorError(f"cannot read rank loss log at {path}: {exc}") from exc
    found: dict[int, float] = {}
    for line in lines:
        # The trainer prefixes its warning-level rank lines with a timestamp
        # and "[WARNING]", so match the stable suffix rather than line start.
        match = LOSS_LINE_RE.search(line)
        if match is None or int(match.group(1)) != rank:
            continue
        raw_step = int(match.group(2))
        if not 1 <= raw_step <= steps:
            raise CollectorError(
                f"rank {rank} loss log step {raw_step} is outside 1..{steps}"
            )
        if raw_step in found:
            raise CollectorError(
                f"rank {rank} loss log contains duplicate step {raw_step}"
            )
        found[raw_step] = _raw_total_loss(_loss_tokens(match.group(3)))
    if sorted(found) != list(range(1, steps + 1)):
        raise CollectorError(
            f"rank {rank} loss log must contain exactly steps 1..{steps}, "
            f"got {sorted(found)}"
        )
    return [found[step] for step in range(1, steps + 1)]


def _convert_metrics(
    raw_path: Path,
    output_path: Path,
    training: dict[str, Any],
    *,
    rank_logs: dict[int, Path] | None = None,
) -> None:
    steps = _integer(training.get("steps"), "training.steps", minimum=1)
    start_step = _integer(training.get("start_step"), "training.start_step", minimum=0)
    world_size = _integer(training.get("world_size"), "training.world_size", minimum=1)
    rows = _read_jsonl(raw_path)
    if len(rows) != steps:
        raise CollectorError(
            f"raw rank-0 trainer metrics must contain exactly {steps} rows, got {len(rows)}"
        )

    rank_values: dict[int, list[float]] = {0: []}
    for index, raw_row in enumerate(rows):
        row = _mapping(raw_row, f"raw metrics row {index + 1}")
        raw_step = row.get("step", row.get("iteration"))
        raw_step = _integer(raw_step, f"raw metrics row {index + 1} step")
        if raw_step != index + 1:
            raise CollectorError(
                "raw trainer steps must be 1-based and consecutive: "
                f"expected {index + 1}, got {raw_step}"
            )
        rank_values[0].append(_raw_total_loss(row))

    for rank in range(1, world_size):
        if rank_logs is None or rank not in rank_logs:
            raise CollectorError(
                f"raw metrics for rank {rank} are missing; the rank loss log is required"
            )
        rank_values[rank] = _rank_log_losses(rank_logs[rank], rank, steps)

    converted: list[dict[str, Any]] = []
    for step in range(steps):
        for rank in range(world_size):
            converted.append(
                {
                    # The logger emits one-based completed optimizer steps; the
                    # contract window is zero-based.
                    "step": start_step + step,
                    "rank": rank,
                    "metrics": {"total_loss": rank_values[rank][step]},
                }
            )

    text = "".join(
        json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
        for row in converted
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_name(f".{output_path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, output_path)


def _numerics(contract: dict[str, Any], snapshot: Path, output: Path) -> None:
    training = _training(contract)
    samples = _sample_ids(contract)
    assets = _assets(contract)
    world_size = _integer(training.get("world_size"), "training.world_size", minimum=1)
    devices = _gpu_devices(world_size)
    script = (
        snapshot.resolve()
        / "examples"
        / "embodied"
        / "giga_brain07"
        / "run_giga_brain07_a2d_finetune.sh"
    )
    if not script.is_file():
        raise CollectorError(f"candidate training launcher does not exist: {script}")

    command = [
        "bash",
        str(script),
        "--gpus",
        ",".join(devices),
        "--",
        "--loss-log-rank",
        *[str(rank) for rank in range(world_size)],
    ]
    env = _training_environment(contract, snapshot, output, devices)
    output_train = output / "train"
    output_train.mkdir(parents=True, exist_ok=True)
    work = output / "work"
    work.mkdir(parents=True, exist_ok=True)

    code = _run_command(
        command,
        env,
        work,
        output / "train.log",
        work / "train.stdout.log",
        work / "train.stderr.log",
    )
    if code != 0:
        _write_numerics_error(
            output,
            "train",
            f"native GigaBrain training exited with status {code}",
            command=command,
            exit_code=code,
        )
        raise CollectorError(f"native GigaBrain training exited with status {code}")

    raw_metrics = _find_raw_metrics(output_train)
    # Rank 0 writes the only trainer JSONL.  The remaining ranks emit their
    # local loss lines through --loss-log-rank; the combined train.log is the
    # protected source for those ranks.
    _convert_metrics(
        raw_metrics,
        output / "metrics.jsonl",
        training,
        rank_logs={rank: output / "train.log" for rank in range(1, world_size)},
    )
    _write_json(output / "samples.json", samples)
    effective = {
        "training": contract["training"],
        "assets": {key: value["sha256"] for key, value in assets.items()},
    }
    _write_json(output / "effective.json", effective)
    print(
        f"numerics evidence: {len(samples['0'])} samples, "
        f"steps {training['start_step']}..{training['start_step'] + training['steps'] - 1}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect formal GigaBrain 0.7 TARGET evidence."
    )
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--contract", required=True, type=Path)
    parser.add_argument(
        "--check-id", required=True, choices=("functional", "data", "numerics")
    )
    parser.add_argument("--attempt-id", required=True)
    parser.add_argument("--repetition", required=True, type=int)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    output = args.output_dir
    try:
        output.mkdir(parents=True, exist_ok=True)
        contract = _load_contract(args.contract)
        _validate_contract(contract)
        print(
            json.dumps(
                {
                    "check": args.check_id,
                    "attempt_id": args.attempt_id,
                    "repetition": args.repetition,
                },
                sort_keys=True,
            ),
            flush=True,
        )
        if args.check_id == "functional":
            _functional(contract, args.snapshot, output)
        elif args.check_id == "data":
            _data(contract, args.snapshot, output)
        else:
            _numerics(contract, args.snapshot, output)
    except Exception as exc:  # noqa: BLE001 - report every failure to the task log
        traceback.print_exc()
        if args.check_id == "numerics" and not (output / "numerics-error.json").exists():
            try:
                _write_numerics_error(
                    output, "collector", f"{type(exc).__name__}: {exc}"
                )
            except Exception:  # pragma: no cover - best-effort error artifact
                traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
