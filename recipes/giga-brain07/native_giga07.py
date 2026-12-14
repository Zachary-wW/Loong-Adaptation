"""Audited native GigaBrain 0.7 collection hooks.

This module is deliberately a collector, not a replacement trainer.  It wraps
GigaTrain's dataset transform and the optimizer/scheduler methods used by
``GigaBrain07Trainer.backward_step``.  The native entrypoint still owns model
construction, data loading, forward/loss, backward, optimizer, scheduler and
checkpointing.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import runpy
import stat
import sys
import time
from pathlib import Path
from typing import Any

from task import TaskError
from task.schema import canonical, require


class CaptureError(TaskError):
    """The native run did not produce auditable PR-01 observations."""


def _unwrap(value: Any) -> Any:
    return value.item() if hasattr(value, "item") else value


def _finite(value: Any, name: str) -> float:
    value = _unwrap(value)
    if type(value) not in (int, float) or not math.isfinite(value):
        raise CaptureError(f"native {name} is not a finite scalar")
    return float(value)


def _raw_loss(loss: Any) -> int | float:
    if hasattr(loss, "detach"):
        loss = loss.detach()
        if getattr(loss, "ndim", None) != 0:
            raise CaptureError("native total_loss must be a scalar tensor")
        loss = loss.item()
    try:
        valid = type(loss) in (int, float) and math.isfinite(loss)
    except OverflowError:
        valid = False
    if not valid:
        raise CaptureError("native total_loss is not a finite numeric scalar")
    return loss


def _integer(value: Any, name: str) -> int:
    value = _unwrap(value)
    if type(value) is not int:
        raise CaptureError(f"native {name} is not an integer")
    return value


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    try:
        return dict(value)
    except (TypeError, ValueError) as exc:
        raise CaptureError(f"native {name} is not a mapping") from exc


def _same(left: Any, right: Any, name: str) -> None:
    if isinstance(left, tuple):
        left = list(left)
    if isinstance(right, tuple):
        right = list(right)
    if left != right:
        raise CaptureError(f"native effective {name} differs: observed {left!r}, contract {right!r}")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reject_symlink_components(path: Path) -> None:
    for candidate in reversed((path, *path.parents)):
        try:
            mode = candidate.lstat().st_mode
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise CaptureError(f"cannot inspect native output path {candidate}: {exc}") from exc
        if stat.S_ISLNK(mode):
            raise CaptureError(f"native output path contains a symlink alias: {candidate}")


def _tree_digest(path: Path) -> str:
    """Use the same immutable-binding fingerprint as task preflight."""
    try:
        from task.preflight import fingerprint
        return fingerprint(path)
    except Exception as exc:
        if isinstance(exc, CaptureError):
            raise
        raise CaptureError(f"cannot fingerprint native asset {path}: {exc}") from exc


def _path(value: Any) -> Path | None:
    if value is None:
        return None
    if isinstance(value, Path):
        return value
    if isinstance(value, str) and value.strip():
        return Path(value)
    return None


def _asset_paths(config: Any, *, v2: bool = False) -> dict[str, str]:
    """Read paths from the loaded native config, not from requested CLI args."""
    data = _mapping(_mapping(config, "config").get("dataloaders"), "config.dataloaders")
    train = _mapping(data.get("train"), "config.dataloaders.train")
    values: dict[str, str] = {}
    sources = train.get("data_or_config") or []
    if isinstance(sources, (list, tuple)) and sources:
        first = _mapping(sources[0], "config.dataloaders.train.data_or_config[0]")
        if first.get("data_path"):
            values["dataset"] = str(first["data_path"])
    transform = _mapping(train.get("transform"), "config.dataloaders.train.transform")
    prompt = _mapping(transform.get("prompt_cfg"), "transform.prompt_cfg")
    norm = _mapping(transform.get("norm_cfg"), "transform.norm_cfg")
    tokenizer = prompt.get("tokenizer_model_path")
    if tokenizer:
        values["tokenizer"] = str(tokenizer)
    if v2 and prompt.get("fast_tokenizer_path"):
        values["fast_tokenizer"] = str(prompt["fast_tokenizer_path"])
    stats = norm.get("norm_stats_path")
    if isinstance(stats, dict):
        if v2 and len(set(map(str, stats.values()))) != 1:
            raise CaptureError("native V2 norm stats slots do not bind one file")
        values["norm_stats"] = str(next(iter(stats.values()))) if stats else ""
    if v2 and (not isinstance(sources, (list, tuple)) or len(sources) != 1):
        raise CaptureError("native V2 config must use exactly one dataset source")
    model = _mapping(config.get("models"), "config.models")
    pretrained = model.get("pretrained")
    if pretrained:
        values["checkpoint"] = str(pretrained)
    return values


def validate_config(config: Any, contract: dict[str, Any], config_path: str | Path) -> dict[str, Any]:
    """Validate settings actually loaded by the native framework."""
    config = _mapping(config, "config")
    train = _mapping(config.get("train"), "config.train")
    data = _mapping(_mapping(config.get("dataloaders"), "config.dataloaders").get("train"),
                    "config.dataloaders.train")
    launch = _mapping(config.get("launch"), "config.launch")
    frozen = contract["training"]
    v2 = contract.get("schema_version") == "2"
    gpu_ids = launch.get("gpu_ids")
    if not isinstance(gpu_ids, (list, tuple)) or len(gpu_ids) != frozen["world_size"]:
        raise CaptureError("native launch gpu_ids does not match frozen world_size")
    observed_gpu_ids = [_integer(gpu, "GPU ordinal") for gpu in gpu_ids]
    if len(set(observed_gpu_ids)) != len(observed_gpu_ids):
        raise CaptureError("native launch gpu_ids contains duplicate ordinals")
    checks = {
        "micro_batch_size": data.get("batch_size_per_gpu", 1),
        "world_size": len(gpu_ids),
        "gradient_accumulation_steps": train.get("gradient_accumulation_steps", 1),
        "steps": train.get("max_steps"),
        "seed": train.get("seed", 6666),
    }
    for name, value in checks.items():
        _same(_integer(value, name), frozen[name], name)
    _same(_integer(data.get("num_workers", 0), "num_workers"), 0, "num_workers")
    _same(bool(data.get("persistent_workers", False)), False, "persistent_workers")
    precision = {"no": "fp32", "fp16": "fp16", "bf16": "bf16"}.get(train.get("mixed_precision"))
    if precision is None:
        raise CaptureError("native mixed_precision is not accepted")
    _same(precision, frozen["precision"], "precision")
    # GigaTrain starts at zero; a non-zero frozen start is only valid for resume,
    # which is intentionally outside this bounded BASE run.
    _same(0, frozen["start_step"], "start_step")
    if v2:
        launch_env = _mapping(
            _mapping(contract.get("base_launch"), "contract.base_launch").get("env"),
            "contract.base_launch.env",
        )
        raw_allocation = launch_env.get("CUDA_VISIBLE_DEVICES")
        if raw_allocation is None and contract.get("evidence_kind") == "local_fixture":
            # CPU fixtures deliberately remove the CUDA allocation. They still
            # exercise the same per-rank plan and never launch a GPU.
            allocation = observed_gpu_ids
        else:
            if not isinstance(raw_allocation, str) or not raw_allocation.strip():
                raise CaptureError("contract.base_launch.env.CUDA_VISIBLE_DEVICES is required")
            try:
                allocation = [int(item) for item in raw_allocation.split(",")]
            except ValueError as exc:
                raise CaptureError("contract GPU allocation must contain integer ordinals") from exc
        if len(allocation) != frozen["world_size"] or len(set(allocation)) != len(allocation):
            raise CaptureError("contract GPU allocation does not match frozen world_size")
        _same(observed_gpu_ids, allocation, "GPU ordinals")
        _same(frozen["world_size"], len(observed_gpu_ids), "V2 world_size")
        for name in ("start_step", "max_epochs"):
            _same(_integer(train.get(name, 0), name), 0, name)
        if train.get("resume", False) not in (False, None):
            raise CaptureError("native V2 config cannot resume")
    _same(_mapping(config.get("optimizers"), "config.optimizers").get("type"),
          frozen["optimizer"]["name"], "optimizer name")
    _same(_mapping(config.get("schedulers"), "config.schedulers").get("type"),
          frozen["scheduler"]["name"], "scheduler name")
    optimizer = _mapping(config.get("optimizers"), "config.optimizers")
    scheduler = _mapping(config.get("schedulers"), "config.schedulers")
    for key, expected in frozen["optimizer"]["config"].items():
        if key != "name":
            _same(optimizer.get(key), expected, f"optimizer.{key}")
    for key, expected in frozen["scheduler"]["config"].items():
        if key != "name":
            _same(scheduler.get(key), expected, f"scheduler.{key}")
    paths = _asset_paths(config, v2=v2)
    paths["config"] = str(Path(config_path).resolve())
    paths["probe"] = str(Path(__file__).resolve())
    observed_assets: dict[str, dict[str, str]] = {}
    for name, binding in contract["assets"].items():
        if v2 and name == "approved_config":
            # Provenance input, not a file the native entrypoint loads. Audit
            # it separately against the exact copy in the bound probe stage.
            approved = Path(binding["path"]).resolve()
            snapshot = Path(config_path).resolve().with_name("approved-config.json")
            for label, path in (("original", approved), ("snapshot", snapshot)):
                _same(_tree_digest(path), binding["sha256"], f"approved config {label} digest")
            observed_assets[name] = {"path": str(approved), "sha256": binding["sha256"],
                                     "kind": "provenance", "snapshot": str(snapshot)}
            continue
        configured = _path(paths.get(name))
        if configured is None:
            raise CaptureError(f"native config did not expose asset path for {name}")
        configured = configured.resolve()
        _same(str(configured), str(Path(binding["path"]).resolve()), f"asset {name} path")
        observed_digest = _tree_digest(configured)
        _same(observed_digest, binding["sha256"], f"asset {name} digest")
        observed_assets[name] = {"path": str(configured), "sha256": observed_digest}
    observed = {
        "launch": launch,
        "train": train,
        "data": data,
        "assets": observed_assets,
        "training": {
            "seed": checks["seed"],
            "precision": precision,
            "micro_batch_size": checks["micro_batch_size"],
            "world_size": checks["world_size"],
            "gradient_accumulation_steps": checks["gradient_accumulation_steps"],
            "steps": checks["steps"],
            "start_step": frozen["start_step"],
            "optimizer": optimizer,
            "scheduler": scheduler,
        },
    }
    if v2:
        stage = Path(config_path).resolve().parent
        plan_path = stage / "sample-plan.json"
        raw = plan_path.read_bytes()
        plan = _mapping(json.loads(raw), "staged V2 sample plan")
        _same(plan.get("schema_version"), "2", "sample plan schema_version")
        for key in ("start_step", "steps", "sample_ids_by_rank"):
            _same(plan.get(key), frozen[key], f"sample plan {key}")
        approved = observed_assets.get("approved_config")
        if approved is None:
            raise CaptureError("native V2 requires the approved config provenance binding")
        _same(plan.get("provenance", {}).get("config"),
              {key: approved[key] for key in ("path", "sha256")}, "sample plan approved config provenance")
        observed["sample_plan"] = {"path": str(plan_path), "sha256": hashlib.sha256(raw).hexdigest()}
    return observed


def sample_identity(sample: Any) -> str:
    """Return an identity from the consumed native row, never batch position."""
    if not isinstance(sample, dict):
        raise CaptureError("native transform did not receive a decoded sample mapping")
    for key in ("index", "__modeladapter_index"):
        if key in sample:
            return str(_integer(sample[key], key))
    # LeRobot always carries these fields; retaining both makes evidence useful
    # when a dataset implementation omits its global index.
    if "episode_index" in sample and "frame_index" in sample:
        return f"episode:{_integer(sample['episode_index'], 'episode_index')}:frame:{_integer(sample['frame_index'], 'frame_index')}"
    raise CaptureError("native transform sample has no decoded dataset identity")


def _gradient_norm(trainer: Any) -> float:
    total = 0.0
    observed = 0
    for model in getattr(trainer, "models", ()):
        for parameter in model.parameters():
            if not getattr(parameter, "requires_grad", True):
                continue
            gradient = getattr(parameter, "grad", None)
            if gradient is None:
                raise CaptureError("native parameter has no gradient after backward")
            gradient = gradient.detach().float()
            total += _finite((gradient * gradient).sum(), "gradient square")
            observed += 1
    if observed == 0:
        raise CaptureError("native trainer exposed no trainable parameter gradients")
    return math.sqrt(total)


class Capture:
    def __init__(self, output: str | Path, contract: dict[str, Any], observed: dict[str, Any]):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.contract = contract
        self.training = contract["training"]
        self.v2 = contract.get("schema_version") == "2"
        self.rank = int(os.environ.get("RANK", "0"))
        self.local_rank = int(os.environ.get("LOCAL_RANK", str(self.rank)))
        self.world_size = int(os.environ.get("WORLD_SIZE", "1"))
        if not 0 <= self.rank < self.world_size:
            raise CaptureError(
                f"native rank {self.rank} is outside WORLD_SIZE {self.world_size}"
            )
        self.observed = observed
        self.samples: list[str] = []
        self.sample_events: list[dict[str, Any]] = []
        self.records: list[dict[str, Any]] = []
        self._pending_records: dict[int, dict[str, Any]] = {}
        self.steps: set[int] = set()
        self.optimizer_steps: list[int] = []
        self.scheduler_steps: list[int] = []
        self.zero_grad_steps: list[int] = []
        self.wrapped: set[int] = set()
        self._optimizer_wrapped: set[int] = set()
        self._scheduler_wrapped: set[int] = set()
        self._zero_wrapped: set[int] = set()
        self._last_observed_step: int | None = None
        self._accelerator: Any | None = None
        self._trainer: Any | None = None
        self._configured_optimizer_lr: float | None = None
        self._batch_samples: list[str] = []
        self._step_events: list[tuple[str, int]] = []
        self._write_samples()

    def _write_samples(self) -> None:
        (self.output / "samples.json").write_bytes(
            canonical({str(self.rank): self.samples})
        )

    def record_sample(self, sample: Any) -> None:
        # Transform hooks are intentionally not evidence: native loaders may
        # prefetch or reorder transformed rows.  Batch-boundary observation is
        # installed by attach() below.
        return None

    def wrap_dataset(self, dataset: Any) -> None:
        children = getattr(dataset, "datasets", None)
        if isinstance(children, (list, tuple)):
            for child in children:
                self.wrap_dataset(child)
            return
        if id(dataset) in self.wrapped or not hasattr(dataset, "transform"):
            return
        original = dataset.transform
        capture = self

        def observed(sample: Any) -> Any:
            capture.record_sample(sample)
            return sample if original is None else original(sample)

        dataset.transform = observed
        self.wrapped.add(id(dataset))

    def _wrap_method(self, owner: Any, name: str, events: list[int], label: str) -> None:
        original = getattr(owner, name, None)
        if original is None:
            raise CaptureError(f"native trainer has no {label} method")
        marker = (id(owner), id(original))
        seen = self._optimizer_wrapped if label == "optimizer.step" else self._scheduler_wrapped if label == "scheduler.step" else self._zero_wrapped
        if marker in seen:
            return
        seen.add(marker)
        capture = self

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            current = capture._last_observed_step
            if current is None:
                raise CaptureError(f"native {label} completed before an observed step")
            if label == "optimizer.step":
                if not capture.v2:
                    capture._check_optimizer_skip(owner, current)
                if current in events:
                    raise CaptureError(f"native duplicate optimizer completion at step {current}")
                if capture.v2 and current not in capture._pending_records:
                    raise CaptureError(f"native optimizer called without backward at step {current}")
                if not capture.v2:
                    capture._capture_lr(current, owner, "before_optimizer_step")
                result = original(*args, **kwargs)
                if capture.v2:
                    capture._check_optimizer_skip(owner, current)
                events.append(current)
                capture._step_events.append(("optimizer", current))
                if not capture.v2:
                    capture._capture_lr(current, owner, "post_optimizer_step")
            elif label == "scheduler.step":
                if current not in capture.optimizer_steps:
                    raise CaptureError(f"native scheduler completed before optimizer at step {current}")
                if current in events:
                    raise CaptureError(f"native duplicate scheduler completion at step {current}")
                counter_owner = getattr(owner, "scheduler", None)
                if counter_owner is None or getattr(counter_owner, "last_epoch", None) is None:
                    counter_owner = owner
                before = getattr(counter_owner, "last_epoch", None)
                if before is None:
                    raise CaptureError(f"native scheduler counter is unavailable at step {current}")
                result = original(*args, **kwargs)
                after = getattr(counter_owner, "last_epoch", None)
                if after is None:
                    raise CaptureError(f"native scheduler counter is unavailable at step {current}")
                try:
                    before_count = _finite(before, "scheduler counter")
                    after_count = _finite(after, "scheduler counter")
                except CaptureError as exc:
                    raise CaptureError(f"native scheduler counter is malformed at step {current}") from exc
                if not after_count > before_count:
                    raise CaptureError(f"native scheduler did not progress at step {current}")
                events.append(current)
                capture._step_events.append(("scheduler", current))
                if not capture.v2:
                    capture._capture_lr(current, owner, "post_scheduler_step")
                    capture._publish_record(current)
                return result
            elif label == "optimizer.zero_grad":
                if current not in capture.scheduler_steps:
                    raise CaptureError(f"native zero_grad completed before scheduler at step {current}")
                if current in events:
                    raise CaptureError(f"native duplicate zero_grad completion at step {current}")
                result = original(*args, **kwargs)
                events.append(current)
                capture._step_events.append(("zero_grad", current))
                if capture.v2:
                    capture._publish_record(current)
            return result

        setattr(owner, name, wrapped)

    def _check_optimizer_skip(self, owner: Any, step: int) -> None:
        skipped = getattr(owner, "step_was_skipped", None)
        if skipped is None and self._accelerator is not None:
            skipped = getattr(self._accelerator, "optimizer_step_was_skipped", None)
        if skipped is None or (self.v2 and type(skipped) is not bool):
            raise CaptureError("native optimizer completion did not expose skipped-step state")
        if bool(skipped):
            raise CaptureError(f"native optimizer step {step} was skipped")

    def write_effective(self) -> None:
        # The exact protocol remains stable for the runner. Native observations
        # are kept separately so effective.json cannot be manufactured by echoing
        # the request without the hook having seen a real config and assets.
        value = {"training": copy.deepcopy(self.training),
                 "assets": {key: item["sha256"] for key, item in self.contract["assets"].items()}}
        (self.output / "effective.json").write_bytes(canonical(value))
        observed = {
            "backend": self.observed.get("backend"),
            "training": self.observed.get("training"),
            "assets": self.observed.get("assets"),
            "sample_events": self.sample_events,
            "optimizer_steps": self.optimizer_steps,
            "scheduler_steps": self.scheduler_steps,
            "zero_grad_steps": self.zero_grad_steps,
        }
        if self.v2:
            observed["sample_plan"] = self.observed.get("sample_plan")
        (self.output / "native-observation.json").write_bytes(canonical(observed))

    def attach(self, trainer: Any) -> None:
        self._trainer = trainer
        require(int(trainer.num_processes) == self.training["world_size"],
                "native trainer process count differs from frozen world_size")
        require(int(trainer.gradient_accumulation_steps) == self.training["gradient_accumulation_steps"],
                "native trainer gradient accumulation differs from frozen contract")
        backend = str(getattr(trainer, "distributed_type", "unknown"))
        is_fsdp2 = bool(getattr(trainer.accelerator, "is_fsdp2", False))
        self.observed["backend"] = {"distributed_type": backend, "is_fsdp2": is_fsdp2,
                                     "num_processes": int(trainer.num_processes)}
        # This collector audits the native GigaBrain FSDP2 BASE; the unrelated
        # pending TARGET label must never weaken its runtime requirement.
        require(backend.rsplit(".", 1)[-1] == "FSDP", f"native backend is {backend}, expected FSDP")
        require(is_fsdp2, "native backend did not report FSDP2")
        device = str(getattr(trainer.accelerator, "device", "unknown"))
        require(device.split(":", 1)[0] == "cuda", f"native device is {device}, expected CUDA")
        precision = {"no": "fp32", "fp16": "fp16", "bf16": "bf16"}.get(
            getattr(trainer.accelerator, "mixed_precision", None))
        _same(precision, self.training["precision"], "runtime precision")
        self.observed["backend"].update(device=device, precision=precision)
        self._accelerator = accelerator = trainer.accelerator
        if self.v2:
            _same(_integer(trainer.process_index, "process_index"), self.rank, "rank")
            if device.startswith("cuda:"):
                _same(int(device.split(":", 1)[1]), self.local_rank, "GPU device ordinal")
        configured_lr = self.training["optimizer"]["config"].get("lr")
        if configured_lr is None:
            raise CaptureError("native frozen optimizer configuration has no lr")
        self._configured_optimizer_lr = _finite(configured_lr, "configured optimizer lr")
        optimizer = getattr(trainer, "optimizer", None)
        groups = getattr(optimizer, "param_groups", None)
        if not groups:
            raise CaptureError("native optimizer param_groups are unavailable")
        for index, group in enumerate(groups):
            if not isinstance(group, dict):
                raise CaptureError(f"native optimizer param group {index} is invalid")
            initial = group.get("initial_lr", group.get("lr"))
            if initial is None:
                raise CaptureError(f"native optimizer param group {index} has no lr")
            _same(_finite(initial, f"optimizer param group {index} initial lr"),
                  self._configured_optimizer_lr,
                  f"optimizer param group {index} initial lr")
        self.observed["training"] = {
            **self.observed.get("training", {}),
            "runtime_device": device,
            "runtime_precision": precision,
        }
        for optimizer in getattr(trainer, "optimizers", [trainer.optimizer]):
            self._wrap_method(optimizer, "step", self.optimizer_steps, "optimizer.step")
            self._wrap_method(optimizer, "zero_grad", self.zero_grad_steps, "optimizer.zero_grad")
        for scheduler in getattr(trainer, "schedulers", [trainer.scheduler]):
            self._wrap_method(scheduler, "step", self.scheduler_steps, "scheduler.step")
        original_backward = accelerator.backward
        capture = self

        def backward(loss: Any, *args: Any, **kwargs: Any) -> Any:
            if capture.v2:
                if not accelerator.sync_gradients:
                    raise CaptureError("native V2 backward did not synchronize gradients")
                record = capture._v2_record(trainer, loss)
                result = original_backward(loss, *args, **kwargs)
                capture._last_observed_step = step = record["step"]
                capture._pending_records[step] = record
                return result
            result = original_backward(loss, *args, **kwargs)
            if getattr(accelerator, "sync_gradients", True):
                capture.observe(trainer, loss)
            return result

        accelerator.backward = backward
        original_forward = trainer.forward_step

        def forward_step(batch: Any, *args: Any, **kwargs: Any) -> Any:
            capture.record_batch(batch)
            return original_forward(batch, *args, **kwargs)

        trainer.forward_step = forward_step
        self.write_effective()

    @staticmethod
    def _as_values(value: Any) -> list[Any]:
        if hasattr(value, "detach"):
            value = value.detach()
        if hasattr(value, "cpu"):
            value = value.cpu()
        if hasattr(value, "tolist"):
            value = value.tolist()
        if isinstance(value, (list, tuple)):
            return list(value)
        return [value]

    @classmethod
    def batch_identities(cls, batch: Any) -> list[str]:
        if not isinstance(batch, dict):
            raise CaptureError("native training batch is not a mapping")
        if "sample_id" in batch:
            return [str(_unwrap(item)) for item in cls._as_values(batch["sample_id"])]
        if "debug_episode_index" in batch and "debug_frame_index" in batch:
            episodes = cls._as_values(batch["debug_episode_index"])
            frames = cls._as_values(batch["debug_frame_index"])
            if len(episodes) != len(frames):
                raise CaptureError("native batch sample provenance lengths differ")
            return [
                f"episode:{_integer(_unwrap(episode), 'episode_index')}:frame:{_integer(_unwrap(frame), 'frame_index')}"
                for episode, frame in zip(episodes, frames)
            ]
        if "index" in batch:
            return [str(_integer(_unwrap(item), "index")) for item in cls._as_values(batch["index"])]
        raise CaptureError("native consumed batch has no sample identity fields")

    def record_batch(self, batch: Any) -> None:
        identities = self.batch_identities(batch)
        if self.v2:
            step = len(self.records)
            if step >= self.training["steps"]:
                raise CaptureError("native forward delivered an extra batch outside the V2 step window")
            if len(self.samples) != step:
                raise CaptureError(f"native delivered multiple forward batches for step {step}")
            if len(identities) != 1 or not identities[0].strip():
                raise CaptureError(f"native V2 forward step {step} must deliver one sample identity")
            self.sample_events.append({"ordinal": step + 1, "step": step, "rank": self.rank,
                                       "identity": identities[0]})
        else:
            self.sample_events.extend(
                {"ordinal": len(self.sample_events) + i + 1, "identity": identity}
                for i, identity in enumerate(identities)
            )
        self._batch_samples.extend(identities)
        self.samples[:] = self._batch_samples
        self._write_samples()

    def _capture_lr(self, step: int, owner: Any, position: str) -> None:
        if self.training["lr_capture"] != position:
            return
        if step not in self._pending_records:
            raise CaptureError(f"native LR captured before metric record at step {step}")
        if position in ("before_optimizer_step", "post_optimizer_step"):
            optimizer = owner
        else:
            scheduler = getattr(owner, "scheduler", None)
            optimizer = getattr(scheduler, "optimizer", None)
            if optimizer is None:
                optimizer = getattr(owner, "optimizer", None)
        groups = getattr(optimizer, "param_groups", None)
        if not groups:
            raise CaptureError(f"native {position} LR source is unavailable")
        values = []
        for index, group in enumerate(groups):
            if not isinstance(group, dict) or "lr" not in group:
                raise CaptureError(f"native {position} LR is missing for param group {index}")
            values.append(_finite(group["lr"], "lr"))
        self._pending_records[step]["lr"] = values[0]

    def _publish_record(self, step: int) -> None:
        record = self._pending_records.pop(step, None)
        if record is None:
            raise CaptureError(f"native metric record missing at scheduler completion {step}")
        if not self.v2 and record.get("lr") is None:
            raise CaptureError(f"native LR capture position {self.training['lr_capture']} was not observed")
        with (self.output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")
        self.records.append(record)
        self.steps.add(step)

    def _window_step(self, trainer: Any) -> int:
        step = _integer(trainer.cur_step, "cur_step") - 1
        start = self.training["start_step"]
        if not start <= step < start + self.training["steps"]:
            raise CaptureError(f"native observed step {step} outside frozen window")
        if step in self.steps:
            raise CaptureError(f"native observed duplicate step {step}")
        return step

    def _v2_record(self, trainer: Any, loss: Any) -> dict[str, Any]:
        step = self._window_step(trainer)
        if step != len(self.records):
            raise CaptureError(f"native V2 backward step {step} is out of order; expected {len(self.records)}")
        if step in self._pending_records:
            raise CaptureError(f"native duplicate pending step {step}")
        if len(self.samples) != step + 1:
            raise CaptureError(f"native V2 backward needs exactly one delivered forward batch at step {step}")
        expected = self.training["sample_ids_by_rank"][str(self.rank)][step]
        if self.samples[step] != expected:
            raise CaptureError(f"native sample differs from frozen plan at step {step}: "
                               f"observed {self.samples[step]!r}, expected {expected!r}")
        return {"step": step, "rank": self.rank, "metrics": {"total_loss": _raw_loss(loss)}}

    def observe(self, trainer: Any, loss: Any) -> None:
        step = self._window_step(trainer)
        start = self.training["start_step"]
        self._last_observed_step = step
        expected_count = (step - start + 1) * self.training["micro_batch_size"] * self.training["gradient_accumulation_steps"]
        if len(self.samples) != expected_count:
            raise CaptureError("native backward did not consume the exact cumulative sample count")
        if step in self._pending_records:
            raise CaptureError(f"native duplicate pending step {step}")
        record = {
            "step": step,
            "rank": int(getattr(trainer, "process_index", 0)),
            "loss": _finite(loss.detach().float().mean(), "loss"),
            "grad_norm": _gradient_norm(trainer),
            "lr": None,
            "gradients": {"post_sync_pre_clip": _gradient_norm(trainer)},
        }
        self._pending_records[step] = record

    def finalize(self) -> None:
        expected = self.training["sample_ids_by_rank"][str(self.rank)]
        if self.samples != expected:
            raise CaptureError(f"native sample sequence differs from frozen plan: observed {self.samples[:20]!r}, contract {expected[:20]!r}")
        expected_steps = list(range(self.training["start_step"], self.training["start_step"] + self.training["steps"]))
        if sorted(self.steps) != expected_steps:
            raise CaptureError(f"native metric steps differ: observed {sorted(self.steps)!r}")
        if self.optimizer_steps != expected_steps:
            raise CaptureError(f"native optimizer steps differ: observed {self.optimizer_steps!r}")
        if self.scheduler_steps != expected_steps:
            raise CaptureError(f"native scheduler steps differ: observed {self.scheduler_steps!r}")
        if self.zero_grad_steps != expected_steps:
            raise CaptureError(f"native zero_grad steps differ: observed {self.zero_grad_steps!r}")
        if self._pending_records:
            raise CaptureError(f"native metrics were not published after scheduler completion: {sorted(self._pending_records)}")
        expected_events = [
            event
            for step in expected_steps
            for event in (("optimizer", step), ("scheduler", step), ("zero_grad", step))
        ]
        if self._step_events != expected_events:
            raise CaptureError(f"native optimizer/scheduler event order differs: observed {self._step_events!r}")
        self.write_effective()


_ACTIVE: Capture | None = None


def install_hooks(capture: Capture) -> None:
    from giga_train.trainers import trainer as trainer_module
    try:
        from giga_brain_0.giga_brain_0_trainer import GigaBrain07Trainer
    except ImportError:
        GigaBrain07Trainer = None

    global _ACTIVE
    _ACTIVE = capture
    base = trainer_module.Trainer
    original_load = base.load.__func__
    original_get = base.get_dataloaders

    def get_dataloaders(self: Any, data_config: Any) -> Any:
        loader = original_get(self, data_config)
        if _ACTIVE is not None:
            _ACTIVE.wrap_dataset(loader.dataset)
        return loader

    def load(cls: Any, config: Any) -> Any:
        trainer = original_load(cls, config)
        if _ACTIVE is not None:
            _ACTIVE.attach(trainer)
        return trainer

    base.get_dataloaders = get_dataloaders
    base.load = classmethod(load)
    if GigaBrain07Trainer is not None:
        native_get_dataloaders = GigaBrain07Trainer.get_dataloaders

        def native_get_dataloaders_wrapped(self: Any, data_config: Any) -> Any:
            loader = native_get_dataloaders(self, data_config)
            if _ACTIVE is not None:
                _ACTIVE.wrap_dataset(loader.dataset)
            return loader

        GigaBrain07Trainer.get_dataloaders = native_get_dataloaders_wrapped
        GigaBrain07Trainer.load = classmethod(load)


def _rank_root(output_root: Path, rank: int) -> Path:
    return output_root / ".ranks" / f"rank-{rank}"


def _rank_done(rank_root: Path) -> None:
    (rank_root / "done.json").write_bytes(canonical({"rank": rank_root.name}))


def _wait_for_ranks(output_root: Path, world_size: int, timeout: float = 600.0) -> None:
    deadline = time.monotonic() + timeout
    while True:
        missing = [
            rank for rank in range(world_size)
            if not (_rank_root(output_root, rank) / "done.json").is_file()
        ]
        if not missing:
            return
        if time.monotonic() >= deadline:
            raise CaptureError(
                f"native ranks did not finish within {timeout:.0f}s: {missing}"
            )
        time.sleep(0.2)


def _aggregate_ranks(output_root: Path, contract: dict[str, Any], world_size: int) -> None:
    samples: dict[str, Any] = {}
    metrics: list[dict[str, Any]] = []
    for rank in range(world_size):
        rank_root = _rank_root(output_root, rank)
        try:
            rank_samples = json.loads((rank_root / "samples.json").read_text())
            rank_metrics = [
                json.loads(line)
                for line in (rank_root / "metrics.jsonl").read_text().splitlines()
                if line.strip()
            ]
        except (OSError, ValueError) as exc:
            raise CaptureError(f"cannot read native rank {rank} evidence: {exc}") from exc
        if not isinstance(rank_samples, dict) or set(rank_samples) != {str(rank)}:
            raise CaptureError(f"native rank {rank} samples are not rank-scoped")
        samples.update(rank_samples)
        metrics.extend(rank_metrics)
        (output_root / "effective.json").write_bytes(
            (rank_root / "effective.json").read_bytes()
        )
        (output_root / "native-observation.json").write_bytes(
            (rank_root / "native-observation.json").read_bytes()
        )
    expected = {
        (step, rank)
        for step in range(contract["training"]["start_step"],
                          contract["training"]["start_step"] + contract["training"]["steps"])
        for rank in range(world_size)
    }
    observed = {(row.get("step"), row.get("rank")) for row in metrics}
    if observed != expected:
        raise CaptureError(
            f"native aggregated step/rank evidence differs: observed {sorted(observed)}, "
            f"expected {sorted(expected)}"
        )
    (output_root / "samples.json").write_bytes(canonical(samples))
    metrics.sort(key=lambda row: (row["step"], row["rank"]))
    (output_root / "metrics.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
                for row in metrics),
        encoding="utf-8",
    )


def run_native(config_path: str, entrypoint: str, output: str) -> None:
    output_root = Path(output)
    _reject_symlink_components(output_root)
    runner_owned = {"runtime", "invocation.json", "stdout.log", "stderr.log",
                    "gpu-guard.json", ".ranks"}
    if output_root.exists():
        if output_root.is_symlink() or not output_root.is_dir():
            raise CaptureError(f"native output must be a regular attempt directory: {output_root}")
        for entry in output_root.iterdir():
            if entry.name not in runner_owned:
                raise CaptureError(f"native output contains stale or unauthorized path: {entry}")
            if entry.is_symlink():
                raise CaptureError(f"native output contains a symlink alias: {entry}")
            if entry.name == "runtime":
                if not entry.is_dir():
                    raise CaptureError(f"native runner path is not a directory: {entry}")
                for nested in entry.rglob("*"):
                    if nested.is_symlink():
                        raise CaptureError(f"native runtime contains a symlink alias: {nested}")
            elif not entry.is_file() or entry.stat().st_nlink != 1:
                raise CaptureError(f"native runner path is not a regular file: {entry}")
    else:
        output_root.mkdir(parents=True)
    contract = json.loads(Path(os.environ["MODELADAPTER_CONTRACT"]).read_text())
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if not 0 <= rank < world_size:
        raise CaptureError(f"native rank {rank} is outside WORLD_SIZE {world_size}")
    if world_size != contract["training"]["world_size"]:
        raise CaptureError("native process world size differs from frozen world_size")
    from giga_train import load_config

    config = load_config(config_path)
    observed = validate_config(config, contract, config_path)
    rank_root = _rank_root(output_root, rank)
    capture = Capture(rank_root, contract, observed)
    # Checkpointing must be attempt-local.  The source config remains immutable;
    # this copy is the only config handed to the official native entrypoint.
    config.project_dir = str(Path(output).resolve())
    config_path_local = rank_root / "native-effective-config.json"
    config.save(str(config_path_local))
    install_hooks(capture)
    entrypoint = str(Path(entrypoint).resolve())
    if world_size == 1:
        sys.argv = [entrypoint, "--config", str(config_path_local)]
        runpy.run_path(entrypoint, run_name="__main__")
    else:
        # accelerate already launched one process per rank.  Calling the
        # native entrypoint here would invoke GigaTrain's launcher again and
        # create a second, colliding process group.  Run the native task
        # directly in the current distributed worker instead.
        from giga_train import setup_environment
        from giga_train.distributed.run_task import run_tasks

        setup_environment()
        run_tasks(str(config_path_local))
    capture.finalize()
    _rank_done(rank_root)
    if rank != 0:
        return
    _wait_for_ranks(output_root, world_size)
    checkpoint_root = Path(output) / "models"
    checkpoints = sorted(checkpoint_root.glob("checkpoint*") if checkpoint_root.is_dir() else [])
    if not checkpoints:
        raise CaptureError("native trainer did not emit an attempt-local checkpoint")
    checkpoint_files = []
    for checkpoint in checkpoints:
        if not checkpoint.is_dir() or checkpoint.is_symlink():
            raise CaptureError(f"native checkpoint is not a regular directory: {checkpoint}")
        files = []
        for file in sorted(checkpoint.rglob("*")):
            if file.is_symlink():
                raise CaptureError(f"native checkpoint contains a symlink: {file}")
            if file.is_file():
                if file.stat().st_size == 0:
                    raise CaptureError(f"native checkpoint contains an empty file: {file}")
                files.append({"path": str(file.relative_to(Path(output))), "sha256": _sha256_file(file), "size": file.stat().st_size})
        if not files:
            raise CaptureError(f"native checkpoint contains no files: {checkpoint}")
        checkpoint_files.extend(files)
    (Path(output) / "checkpoint.json").write_bytes(canonical({"checkpoints": [str(p.relative_to(Path(output))) for p in checkpoints], "files": checkpoint_files}))
    _aggregate_ranks(output_root, contract, world_size)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--entrypoint", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    run_native(args.config, args.entrypoint, args.output)


if __name__ == "__main__":
    main()
