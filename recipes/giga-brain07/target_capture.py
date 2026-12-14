"""Record actual per-rank GigaBrain TARGET training observations.

Candidate training must vendor this file, or equivalent code, and call it from
the native training process.  This module deliberately imports only the Python
standard library so it cannot replace or bypass the candidate's trainer.

The formal collector reads the files written here.  It never derives TARGET
samples or training settings from the frozen task after a run.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

OBSERVATION_ENV = "MODELADAPTER_TARGET_OBSERVATION_DIR"
SCHEMA_VERSION = 1


class TargetCaptureError(RuntimeError):
    """The native run could not produce a complete rank observation."""


def _unwrap(value: Any) -> Any:
    return value.item() if hasattr(value, "item") else value


def _integer(value: Any, source: str, *, minimum: int | None = None) -> int:
    value = _unwrap(value)
    if type(value) is not int:
        raise TargetCaptureError(f"{source} must be an integer")
    if minimum is not None and value < minimum:
        raise TargetCaptureError(f"{source} must be >= {minimum}, got {value}")
    return value


def _env_integer(name: str, default: str) -> int:
    raw = os.environ.get(name, default)
    if not raw.isascii() or not raw.isdecimal() or len(raw) > 20:
        raise TargetCaptureError(f"{name} must be a decimal integer")
    return int(raw)


def _raw_loss(value: Any) -> int | float:
    if hasattr(value, "detach"):
        value = value.detach()
        if getattr(value, "ndim", None) != 0:
            raise TargetCaptureError("total_loss passed to native backward must be scalar")
        value = value.item()
    if type(value) not in (int, float):
        raise TargetCaptureError("total_loss passed to native backward must be numeric")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise TargetCaptureError("total_loss passed to native backward must be finite")
    return value


def _json_value(value: Any, source: str) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {
            str(key): _json_value(item, f"{source}.{key}")
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [
            _json_value(item, f"{source}[{index}]")
            for index, item in enumerate(value)
        ]
    if value is None or type(value) in (bool, int, float, str):
        return value
    raise TargetCaptureError(f"{source} is not JSON-compatible: {type(value).__name__}")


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


def batch_sample_ids(batch: Any) -> list[str]:
    """Return the sample identities consumed by one native forward batch."""

    if not isinstance(batch, Mapping):
        raise TargetCaptureError("native training batch is not a mapping")
    if "sample_id" in batch:
        values = [str(_unwrap(item)) for item in _values(batch["sample_id"])]
    elif "debug_episode_index" in batch and "debug_frame_index" in batch:
        episodes = _values(batch["debug_episode_index"])
        frames = _values(batch["debug_frame_index"])
        if len(episodes) != len(frames):
            raise TargetCaptureError("batch episode/frame provenance lengths differ")
        values = [
            f"episode:{_integer(episode, 'episode_index')}:"
            f"frame:{_integer(frame, 'frame_index')}"
            for episode, frame in zip(episodes, frames, strict=True)
        ]
    elif "index" in batch:
        values = [
            str(_integer(item, "sample index")) for item in _values(batch["index"])
        ]
    else:
        raise TargetCaptureError("consumed batch has no sample identity fields")
    if not values or any(not value for value in values):
        raise TargetCaptureError("consumed batch sample identities must be non-empty")
    return values


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint(path: Path) -> str:
    """Match ``task.preflight.fingerprint`` for a file or immutable tree."""

    if path.is_symlink():
        raise TargetCaptureError(f"asset path is a symlink: {path}")
    if path.is_file():
        return _sha256_file(path)
    if not path.is_dir():
        raise TargetCaptureError(f"asset path is not a file or directory: {path}")
    entries: list[list[str]] = []
    for root, dirs, files in os.walk(path, followlinks=False):
        dirs[:] = sorted(name for name in dirs if name.casefold() != ".git")
        for name in dirs + sorted(files):
            item = Path(root) / name
            if item.is_symlink():
                raise TargetCaptureError(f"symlink in asset tree: {item}")
            relative = item.relative_to(path).as_posix()
            if item.is_dir():
                entries.append([relative, "directory"])
            elif item.is_file():
                entries.append([relative, "file", _sha256_file(item)])
            else:
                raise TargetCaptureError(f"non-regular asset entry: {item}")
    if not any(len(entry) == 3 for entry in entries):
        raise TargetCaptureError(f"asset directory has no files: {path}")
    canonical = json.dumps(
        sorted(entries), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8") + b"\n"
    return hashlib.sha256(canonical).hexdigest()


def _asset_observation(value: Any, source: str) -> dict[str, str]:
    if isinstance(value, (str, os.PathLike)):
        raw_path = os.fspath(value)
        recorded_sha = None
    elif isinstance(value, Mapping):
        raw_path = value.get("path")
        recorded_sha = value.get("sha256")
    else:
        raise TargetCaptureError(
            f"{source} must be an actual path or a mapping with path/sha256"
        )
    if not isinstance(raw_path, str) or not raw_path:
        raise TargetCaptureError(f"{source}.path must be a non-empty string")
    path = Path(raw_path)
    if not path.is_absolute():
        raise TargetCaptureError(f"{source}.path must be absolute")
    if path.is_symlink():
        raise TargetCaptureError(f"{source}.path must not be a symlink: {path}")
    path = path.resolve()
    actual_sha = _fingerprint(path)
    if recorded_sha is not None:
        if (
            not isinstance(recorded_sha, str)
            or len(recorded_sha) != 64
            or any(char not in "0123456789abcdef" for char in recorded_sha)
        ):
            raise TargetCaptureError(f"{source}.sha256 must be lowercase SHA-256")
        if actual_sha != recorded_sha:
            raise TargetCaptureError(
                f"{source} changed after its recorded fingerprint: {path}"
            )
    return {"path": str(path), "sha256": actual_sha}


class TargetCapture:
    """Collect one rank's actual optimizer-step observations.

    ``training`` and ``assets`` describe the *runtime* configuration and
    mounted inputs.  They must not be copied from the frozen task without
    checking that the candidate trainer actually consumed those values.
    """

    def __init__(
        self,
        output_dir: str | os.PathLike[str],
        training: Mapping[str, Any],
        assets: Mapping[str, Any],
        *,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> None:
        self.output = Path(output_dir)
        self.rank = _integer(
            _env_integer("RANK", "0") if rank is None else rank,
            "rank",
            minimum=0,
        )
        self.world_size = _integer(
            _env_integer("WORLD_SIZE", "1") if world_size is None else world_size,
            "world_size",
            minimum=1,
        )
        if _integer(training.get("world_size"), "training.world_size", minimum=1) != self.world_size:
            raise TargetCaptureError("training.world_size differs from launcher world_size")
        if self.rank >= self.world_size:
            raise TargetCaptureError(
                f"rank {self.rank} is outside world_size {self.world_size}"
            )
        if "sample_ids_by_rank" in training:
            raise TargetCaptureError(
                "training must describe runtime settings; sample_ids_by_rank is observed separately"
            )
        self.training = _json_value(training, "training")
        self.assets = {
            str(key): _asset_observation(value, f"assets.{key}")
            for key, value in assets.items()
        }
        if not self.assets:
            raise TargetCaptureError("assets observation must not be empty")
        self.steps = _integer(training.get("steps"), "training.steps", minimum=1)
        self.start_step = _integer(
            training.get("start_step"), "training.start_step", minimum=0
        )
        self.micro_batch = _integer(
            training.get("micro_batch_size"),
            "training.micro_batch_size",
            minimum=1,
        )
        self.grad_accum = _integer(
            training.get("gradient_accumulation_steps"),
            "training.gradient_accumulation_steps",
            minimum=1,
        )
        if self.output.is_symlink():
            raise TargetCaptureError(
                f"observation output must not be a symlink: {self.output}"
            )
        self.output.mkdir(parents=True, exist_ok=True)
        if not self.output.is_dir():
            raise TargetCaptureError(
                f"observation output must be a regular directory: {self.output}"
            )
        self.records: dict[int, dict[str, Any]] = {}
        self._batches: dict[int, list[str]] = {}
        self._losses: dict[int, int | float] = {}
        self._completed: set[int] = set()
        self._trainer: Any | None = None
        self._wrapped: set[tuple[int, str]] = set()
        self._finished = False

    @classmethod
    def from_environment(
        cls,
        training: Mapping[str, Any],
        assets: Mapping[str, Any],
    ) -> "TargetCapture":
        output = os.environ.get(OBSERVATION_ENV)
        if not output:
            raise TargetCaptureError(f"{OBSERVATION_ENV} is not set")
        return cls(output, training, assets)

    def _step_window(self) -> range:
        return range(self.start_step, self.start_step + self.steps)

    def _require_active(self) -> None:
        if self._finished:
            raise TargetCaptureError("target capture is already finalized")

    def _step_from_trainer(self) -> int:
        if self._trainer is None:
            raise TargetCaptureError("trainer step is unavailable before attach")
        # GigaBrain increments ``cur_step`` before forwarding optimizer step 0.
        step = _integer(self._trainer.cur_step, "trainer.cur_step") - 1
        if step not in self._step_window():
            raise TargetCaptureError(
                f"native observed step {step} is outside "
                f"{self.start_step}..{self.start_step + self.steps - 1}"
            )
        return step

    def record_batch(self, batch: Any, *, step: int | None = None) -> None:
        """Record one batch delivered to the native forward function."""

        self._require_active()
        step = self._step_from_trainer() if step is None else step
        if step not in self._step_window():
            raise TargetCaptureError(f"batch step {step} is outside the observed window")
        if step in self._completed:
            raise TargetCaptureError(f"batch arrived after completed optimizer step {step}")
        identities = batch_sample_ids(batch)
        self._batches.setdefault(step, []).extend(identities)
        expected = self.micro_batch * self.grad_accum
        if len(self._batches[step]) > expected:
            raise TargetCaptureError(
                f"step {step} consumed more than {expected} samples"
            )

    def observe_loss(self, loss: Any, *, step: int | None = None) -> None:
        """Record the unrounded scalar passed to the native backward function."""

        self._require_active()
        step = self._step_from_trainer() if step is None else step
        if step not in self._step_window():
            raise TargetCaptureError(f"loss step {step} is outside the observed window")
        if step in self._completed:
            raise TargetCaptureError(f"loss arrived after completed optimizer step {step}")
        if step in self._losses:
            raise TargetCaptureError(f"duplicate backward scalar at step {step}")
        self._losses[step] = _raw_loss(loss)

    def complete_step(self, *, step: int | None = None) -> None:
        """Publish an observation only after the native optimizer step returned."""

        self._require_active()
        step = self._step_from_trainer() if step is None else step
        if step not in self._step_window():
            raise TargetCaptureError(f"step {step} is outside the observed window")
        if step in self._completed:
            raise TargetCaptureError(f"duplicate completed optimizer step {step}")
        expected = self.micro_batch * self.grad_accum
        identities = self._batches.get(step, [])
        if len(identities) != expected:
            raise TargetCaptureError(
                f"step {step} must consume {expected} samples, got {len(identities)}"
            )
        if step not in self._losses:
            raise TargetCaptureError(
                f"step {step} has no scalar passed to native backward"
            )
        self.records[step] = {
            "step": step,
            "sample_ids": list(identities),
            "total_loss": self._losses[step],
            "optimizer_step_completed": True,
        }
        self._completed.add(step)

    def record_step(
        self,
        step: int,
        sample_ids: list[str] | tuple[str, ...],
        total_loss: Any,
    ) -> None:
        """Explicit path for integrations that expose these three observations."""

        self._require_active()
        step = _integer(step, "step", minimum=0)
        if step != self.start_step + len(self._completed):
            raise TargetCaptureError(
                f"recorded steps must be consecutive; expected "
                f"{self.start_step + len(self._completed)}, got {step}"
            )
        identities = [str(item) for item in sample_ids]
        if len(identities) != self.micro_batch * self.grad_accum:
            raise TargetCaptureError(
                f"step {step} needs {self.micro_batch * self.grad_accum} sample ids"
            )
        self._batches[step] = identities
        self._losses[step] = _raw_loss(total_loss)
        self.complete_step(step=step)

    def _wrap(self, owner: Any, name: str, wrapped: Any) -> None:
        marker = (id(owner), name)
        if marker in self._wrapped:
            return
        original = getattr(owner, name, None)
        if original is None:
            raise TargetCaptureError(f"native trainer has no {name} method")
        setattr(owner, name, wrapped(original))
        self._wrapped.add(marker)

    def attach_giga_brain(self, trainer: Any) -> None:
        """Hook the native GigaBrain forward/backward/optimizer boundary."""

        self._require_active()
        if self._trainer is not None:
            raise TargetCaptureError("target capture is already attached")
        process_index = _integer(
            getattr(trainer, "process_index", self.rank),
            "trainer.process_index",
            minimum=0,
        )
        num_processes = _integer(
            getattr(trainer, "num_processes", self.world_size),
            "trainer.num_processes",
            minimum=1,
        )
        if process_index != self.rank or num_processes != self.world_size:
            raise TargetCaptureError(
                "native trainer rank/world_size differs from the observation "
                f"({process_index}/{num_processes} vs {self.rank}/{self.world_size})"
            )
        if hasattr(trainer, "gradient_accumulation_steps"):
            native_accum = _integer(
                trainer.gradient_accumulation_steps,
                "trainer.gradient_accumulation_steps",
                minimum=1,
            )
            if native_accum != self.grad_accum:
                raise TargetCaptureError(
                    "native trainer gradient_accumulation_steps differs from observation"
                )
        optimizer = getattr(trainer, "optimizer", None)
        accelerator = getattr(trainer, "accelerator", None)
        if optimizer is None or accelerator is None:
            raise TargetCaptureError(
                "native trainer must expose optimizer and accelerator"
            )
        self._trainer = trainer

        def forward_wrapper(original: Any) -> Any:
            def wrapped(batch: Any, *args: Any, **kwargs: Any) -> Any:
                self.record_batch(batch)
                return original(batch, *args, **kwargs)

            return wrapped

        def backward_wrapper(original: Any) -> Any:
            def wrapped(loss: Any, *args: Any, **kwargs: Any) -> Any:
                step = self._step_from_trainer()
                raw = _raw_loss(loss)
                sync_gradients = getattr(accelerator, "sync_gradients", True)
                if type(sync_gradients) is not bool:
                    raise TargetCaptureError(
                        "native accelerator must expose bool sync_gradients"
                    )
                if sync_gradients and (
                    step in self._completed or step in self._losses
                ):
                    raise TargetCaptureError("multiple synchronized backward calls at "
                                             f"optimizer step {step}")
                result = original(loss, *args, **kwargs)
                if sync_gradients:
                    self._losses[step] = raw
                return result

            return wrapped

        def optimizer_wrapper(original: Any) -> Any:
            def wrapped(*args: Any, **kwargs: Any) -> Any:
                step = self._step_from_trainer()
                result = original(*args, **kwargs)
                skipped = getattr(optimizer, "step_was_skipped", None)
                if skipped is None:
                    skipped = getattr(accelerator, "optimizer_step_was_skipped", None)
                if skipped is None or type(skipped) is not bool:
                    raise TargetCaptureError(
                        "native optimizer did not expose whether its step was skipped"
                    )
                if skipped:
                    raise TargetCaptureError(f"native optimizer step {step} was skipped")
                self.complete_step(step=step)
                return result

            return wrapped

        self._wrap(trainer, "forward_step", forward_wrapper)
        self._wrap(accelerator, "backward", backward_wrapper)
        self._wrap(optimizer, "step", optimizer_wrapper)

    def finalize(self) -> Path:
        """Validate every expected step and atomically write one rank file."""

        self._require_active()
        if self._trainer is not None and self._losses.keys() - self._completed:
            pending = sorted(self._losses.keys() - self._completed)
            raise TargetCaptureError(
                f"native backward loss was not followed by optimizer completion: {pending}"
            )
        expected = list(self._step_window())
        if sorted(self.records) != expected:
            raise TargetCaptureError(
                f"completed optimizer steps differ: observed {sorted(self.records)}, "
                f"expected {expected}"
            )
        payload = {
            "schema_version": SCHEMA_VERSION,
            "rank": self.rank,
            "world_size": self.world_size,
            "training": self.training,
            "assets": self.assets,
            "steps": [self.records[step] for step in expected],
        }
        path = self.output / f"rank-{self.rank:04d}.json"
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        try:
            text = (
                json.dumps(
                    payload,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
                + "\n"
            )
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, path)
        except (OSError, TypeError, ValueError) as exc:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise TargetCaptureError(
                f"cannot write rank {self.rank} target observation: {exc}"
            ) from exc
        self._finished = True
        return path
