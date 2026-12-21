#!/usr/bin/env python3
"""Collect per-rank sample windows from GigaBrain 0.7's native loader on CPU.

This command builds the native ``GigaBrain07Trainer`` loader, transforms, and
collator, then consumes the approved optimizer step window. It does not
load or construct a model, call ``prepare``, launch training, or use a
distributed runner.
"""
from __future__ import annotations

import os

from launch_fsdp2 import CPU_THREAD_ENV

# These assignments must precede imports of torch, accelerate, giga_train,
# gigabrain07, or any transform/dataset code.  Force CPU even when the caller
# inherited a CUDA-capable environment.
os.environ.update(CPU_THREAD_ENV)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["ACCELERATE_USE_CPU"] = "true"
os.environ["ACCELERATE_MIXED_PRECISION"] = "no"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
import json
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any


EXPECTED_RUNNER = "gigabrain07.GigaBrain07Trainer"
_ALLOWED_DEFAULT_SAMPLER_KEYS = frozenset(
    {"type", "shuffle", "infinite", "seed"}
)
_REPO_ROOT = Path(__file__).resolve().parents[2]


class SamplePlanError(RuntimeError):
    """The native sample plan cannot be asserted safely."""


@dataclass(frozen=True)
class ValidatedConfig:
    train: dict[str, Any]
    data: Any
    models: Any


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    try:
        return dict(value)
    except (TypeError, ValueError) as exc:
        raise SamplePlanError(f"{name} must be a mapping") from exc


def _exact_int(value: Any, name: str) -> int:
    if type(value) is not int:
        raise SamplePlanError(f"{name} must be an integer, got {value!r}")
    return value


def _one(value: Any, name: str) -> None:
    observed = _exact_int(value, name)
    if observed != 1:
        raise SamplePlanError(f"{name} must be 1, got {observed}")


def _zero(value: Any, name: str) -> None:
    observed = _exact_int(value, name)
    if observed != 0:
        raise SamplePlanError(f"{name} must be 0, got {observed}")


def _env_int(environ: Mapping[str, str], name: str, expected: int) -> None:
    raw = environ.get(name)
    if raw is None or raw == "":
        return
    try:
        observed = int(raw)
    except (TypeError, ValueError) as exc:
        raise SamplePlanError(f"environment {name} must be {expected}, got {raw!r}") from exc
    if observed != expected:
        raise SamplePlanError(f"environment {name} must be {expected}, got {observed}")


def _env_true(environ: Mapping[str, str], name: str) -> bool:
    value = environ.get(name, "").strip().lower()
    return value in {"1", "true", "yes", "on"}


def validate_cpu_environment(environ: Mapping[str, str] | None = None) -> None:
    """Reject a launcher/rank context and verify the CPU-only guard."""
    environ = os.environ if environ is None else environ
    if environ.get("CUDA_VISIBLE_DEVICES", "") != "":
        raise SamplePlanError("CUDA_VISIBLE_DEVICES must be empty for CPU-only collection")
    if environ.get("ACCELERATE_USE_CPU", "").strip().lower() not in {"1", "true"}:
        raise SamplePlanError("ACCELERATE_USE_CPU must be true for CPU-only collection")
    _env_int(environ, "WORLD_SIZE", 1)
    _env_int(environ, "LOCAL_WORLD_SIZE", 1)
    _env_int(environ, "NPROC_PER_NODE", 1)
    _env_int(environ, "RANK", 0)
    _env_int(environ, "LOCAL_RANK", 0)


def _pipeline_profile_enabled(value: Any, environ: Mapping[str, str]) -> bool:
    if _env_true(environ, "GIGA_PIPELINE_PROFILE"):
        return True
    if value is None or value is False:
        return False
    if value is True:
        return True
    if isinstance(value, Mapping):
        enabled = value.get("enabled", True)
        if type(enabled) is not bool:
            raise SamplePlanError("train.pipeline_profile.enabled must be a boolean")
        return enabled
    raise SamplePlanError("train.pipeline_profile must be a boolean or mapping")


def _validate_sampler(data: dict[str, Any]) -> None:
    if "batch_sampler" in data:
        raise SamplePlanError(
            "dataloaders.train.batch_sampler is unsupported; use native DefaultSampler"
        )
    if "sampler" not in data:
        return
    sampler = _mapping(data["sampler"], "dataloaders.train.sampler")
    if sampler.get("type") != "DefaultSampler":
        raise SamplePlanError(
            "dataloaders.train.sampler.type must be 'DefaultSampler', "
            f"got {sampler.get('type')!r}"
        )
    unsupported = set(sampler) - _ALLOWED_DEFAULT_SAMPLER_KEYS
    if unsupported:
        raise SamplePlanError(
            "unsupported DefaultSampler settings: " + ", ".join(sorted(unsupported))
        )
    for key in ("shuffle", "infinite"):
        if key in sampler and type(sampler[key]) is not bool:
            raise SamplePlanError(f"dataloaders.train.sampler.{key} must be a boolean")
    if "seed" in sampler:
        seed = _exact_int(sampler["seed"], "dataloaders.train.sampler.seed")
        if seed <= 0:
            raise SamplePlanError("dataloaders.train.sampler.seed must be positive")


def validate_config(
    config: Any,
    environ: Mapping[str, str] | None = None,
    *,
    steps: int = 1,
) -> ValidatedConfig:
    """Fail closed unless this config describes the supported CPU sample window."""
    environ = os.environ if environ is None else environ
    validate_cpu_environment(environ)
    top = _mapping(config, "config")

    runners = top.get("runners")
    if isinstance(runners, str):
        runners = [runners]
    if not isinstance(runners, (list, tuple)) or list(runners) != [EXPECTED_RUNNER]:
        raise SamplePlanError(
            f"config.runners must be exactly [{EXPECTED_RUNNER!r}], got {runners!r}"
        )

    launch = _mapping(top.get("launch"), "config.launch")
    gpu_ids = launch.get("gpu_ids")
    if not isinstance(gpu_ids, (list, tuple)) or not gpu_ids or any(
        type(i) is not int or i < 0 for i in gpu_ids
    ) or len(set(gpu_ids)) != len(gpu_ids):
        raise SamplePlanError("config.launch.gpu_ids requires distinct GPU ordinals")
    _one(launch.get("num_machines", 1), "config.launch.num_machines")
    if "world_size" in launch and _exact_int(launch["world_size"], "world_size") != len(gpu_ids):
        raise SamplePlanError("world size differs from gpu_ids")

    train_raw = _mapping(top.get("train"), "config.train")
    if _exact_int(steps, "steps") <= 0 or _exact_int(
        train_raw.get("max_steps"), "config.train.max_steps"
    ) != steps:
        raise SamplePlanError("config.train.max_steps must equal the positive window length")
    _zero(train_raw.get("max_epochs", 0), "config.train.max_epochs")
    _one(
        train_raw.get("gradient_accumulation_steps", 1),
        "config.train.gradient_accumulation_steps",
    )
    _one(train_raw.get("data_parallel_size", 1), "config.train.data_parallel_size")
    if "world_size" in train_raw and _exact_int(train_raw["world_size"], "world_size") != len(gpu_ids):
        raise SamplePlanError("world size differs from gpu_ids")
    if "rank" in train_raw:
        _zero(train_raw["rank"], "config.train.rank")
    if "start_step" in train_raw:
        _zero(train_raw["start_step"], "config.train.start_step")
    if train_raw.get("resume", False) not in (False, None):
        raise SamplePlanError("config.train.resume must be false")
    if train_raw.get("worker_profile", False) not in (False, None):
        raise SamplePlanError("config.train.worker_profile must be false")
    mixed_precision = train_raw.get("mixed_precision", "no") or "no"
    if mixed_precision != "no":
        raise SamplePlanError(
            "config.train.mixed_precision must be 'no' for CPU sample collection"
        )
    if _pipeline_profile_enabled(train_raw.get("pipeline_profile"), environ):
        raise SamplePlanError("pipeline profiling must be disabled for sample collection")
    seed = _exact_int(train_raw.get("seed"), "config.train.seed")
    if seed <= 0:
        raise SamplePlanError("config.train.seed must be positive")
    train = dict(train_raw)
    train.update(
        {
            "max_epochs": 0,
            "max_steps": steps,
            "gradient_accumulation_steps": 1,
            "data_parallel_size": 1,
            "mixed_precision": "no",
            "seed": seed,
            "log_with": None,
            "allow_tf32": False,
        }
    )

    dataloaders = _mapping(top.get("dataloaders"), "config.dataloaders")
    data_raw = dataloaders.get("train")
    data = _mapping(data_raw, "config.dataloaders.train")
    if _exact_int(data.get("batch_size_per_gpu", 1), "batch_size_per_gpu") <= 0:
        raise SamplePlanError("batch_size_per_gpu must be positive")
    if "num_workers" not in data:
        raise SamplePlanError("config.dataloaders.train.num_workers is required")
    _zero(data["num_workers"], "config.dataloaders.train.num_workers")
    if data.get("persistent_workers", False) not in (False, None):
        raise SamplePlanError("config.dataloaders.train.persistent_workers must be false")
    if data.get("prefetch_factor") is not None:
        raise SamplePlanError(
            "config.dataloaders.train.prefetch_factor is unsupported with zero workers"
        )
    for key in ("cache", "filter", "materialized_shard_reader", "worker_range"):
        if data.get(key) not in (None, False):
            raise SamplePlanError(
                f"config.dataloaders.train.{key} is unsupported for minimal collection"
            )
    if "pin_memory" in data and type(data["pin_memory"]) is not bool:
        raise SamplePlanError("config.dataloaders.train.pin_memory must be a boolean")
    if "collator" in data:
        _mapping(data["collator"], "config.dataloaders.train.collator")
    if data.get("transform") is not None:
        _mapping(data["transform"], "config.dataloaders.train.transform")
    if data.get("data_or_config") in (None, "", [], ()):
        raise SamplePlanError("config.dataloaders.train.data_or_config is required")
    _validate_sampler(data)

    if top.get("models") is None:
        raise SamplePlanError("config.models is required")
    models_raw = top["models"]
    _mapping(models_raw, "config.models")

    return ValidatedConfig(train=train, data=data_raw, models=models_raw)


def _model_config(models: Any) -> Any:
    if hasattr(models, "train"):
        return models.train
    if isinstance(models, Mapping) and "train" in models:
        return models["train"]
    return models


def _device_type(value: Any) -> str | None:
    device = getattr(value, "device", None)
    if device is None:
        return None
    kind = getattr(device, "type", device)
    return str(kind).split(":", 1)[0].lower()


def assert_batch_cpu(batch: Any) -> None:
    """Reject any tensor-like batch value whose device is not CPU."""
    if isinstance(batch, Mapping):
        values = batch.values()
    elif isinstance(batch, (list, tuple)):
        values = batch
    else:
        values = (batch,)
    for value in values:
        kind = _device_type(value)
        if kind is not None and kind != "cpu":
            raise SamplePlanError(f"native batch contains a non-CPU value: {kind}")
        if isinstance(value, Mapping):
            assert_batch_cpu(value)
        elif isinstance(value, (list, tuple)):
            assert_batch_cpu(value)


def _assert_cpu_accelerator(accelerator: Any) -> None:
    device = getattr(accelerator, "device", None)
    kind = getattr(device, "type", device)
    if str(kind).lower() != "cpu":
        raise SamplePlanError(f"native Accelerator device is not CPU: {kind!r}")
    if _exact_int(getattr(accelerator, "num_processes", None), "Accelerator.num_processes") != 1:
        raise SamplePlanError("native Accelerator must use exactly one process")
    if _exact_int(getattr(accelerator, "process_index", None), "Accelerator.process_index") != 0:
        raise SamplePlanError("native Accelerator must be rank 0")
    distributed = getattr(accelerator, "distributed_type", None)
    name = getattr(distributed, "name", str(distributed))
    if str(name).rsplit(".", 1)[-1].upper() not in {"NO", "NONE"}:
        raise SamplePlanError(f"native Accelerator is distributed: {distributed!r}")


def capture_sample_id(batch: Any) -> str:
    return batch_ids(batch, 1)[0]


def batch_ids(batch: Any, size: int) -> list[str]:
    """Apply the same identity precedence as the native forward hook."""
    for path in (_REPO_ROOT, Path(__file__).resolve().parent):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    try:
        from native_giga07 import Capture

        identities = Capture.batch_identities(batch)
    except Exception as exc:
        raise SamplePlanError(f"native batch identity extraction failed: {exc}") from exc
    if len(identities) != size or not all(item.strip() for item in identities):
        raise SamplePlanError(
            f"native first batch must contain exactly {size} sample identities, "
            f"got {len(identities)}"
        )
    return identities


def collect_sample_ids(
    config_path: Path, *, steps: int, scratch: Path, bound_roots: tuple[Path, ...],
) -> dict[str, list[str]]:
    """Build the native loader and consume the first N delivered CPU batches."""
    try:
        from giga_train import load_config
    except ImportError as exc:
        raise SamplePlanError(
            "cannot import giga_train; check owner base_paths"
        ) from exc

    _require_bound_module("giga_train", bound_roots)
    _require_bound_module(load_config.__module__, bound_roots)
    config = load_config(str(config_path))
    validated = validate_config(config, steps=steps)
    try:
        from gigabrain07 import GigaBrain07Trainer
    except ImportError as exc:
        raise SamplePlanError(
            "cannot import gigabrain07.GigaBrain07Trainer; "
            "check owner base_paths"
        ) from exc
    _require_bound_module("gigabrain07", bound_roots)
    _require_bound_module(GigaBrain07Trainer.__module__, bound_roots)

    with tempfile.TemporaryDirectory(prefix="giga07-sample-plan-", dir=scratch) as project_dir:
        train_kwargs = dict(validated.train)
        train_kwargs.pop("project_dir", None)
        train_kwargs.pop("logging_dir", None)
        trainer = GigaBrain07Trainer(
            project_dir=project_dir,
            logging_dir=os.path.join(project_dir, "logs"),
            **train_kwargs,
        )
        accelerator = trainer.accelerator
        _assert_cpu_accelerator(accelerator)

        trainer_module = sys.modules[GigaBrain07Trainer.__module__]
        sync_state_input_config = getattr(
            trainer_module, "_sync_state_input_config", None
        )
        if sync_state_input_config is None:
            raise SamplePlanError(
                "native module does not expose _sync_state_input_config"
            )
        sync_state_input_config(validated.data, _model_config(validated.models))
        raw_loader = trainer.get_dataloaders(validated.data)
        sampler = getattr(getattr(raw_loader, "batch_sampler", None), "sampler", None)
        if sampler is None or type(sampler).__name__ != "DefaultSampler":
            raise SamplePlanError(
                "native loader did not use DefaultSampler: "
                f"{type(sampler).__name__ if sampler is not None else None}"
            )
        if getattr(sampler, "epoch", 0) != 0:
            raise SamplePlanError("native DefaultSampler is not at epoch 0")
        world = len(config["launch"]["gpu_ids"])
        size = validated.data.get("batch_size_per_gpu", 1)
        if world > 1:
            # Accelerate split_batches=False distributes whole consecutive batches.
            # Reproduce the native sampler's global-batch padding before epoch 0.
            if getattr(accelerator, "split_batches", False) or getattr(accelerator, "dispatch_batches", False):
                raise SamplePlanError("unsupported Accelerate batch sharding")
            global_size = size * world
            sampler.total_size = ((sampler.data_size + global_size - 1) // global_size) * global_size
        loader = accelerator.prepare_data_loader(raw_loader)
        iterator = iter(loader)
        identities = {str(rank): [] for rank in range(world)}
        try:
            for index in range(steps * world):
                step, rank = divmod(index, world)
                try:
                    batch = next(iterator)
                except StopIteration as exc:
                    raise SamplePlanError(f"native DataLoader ended before step {step}") from exc
                assert_batch_cpu(batch)
                identities[str(rank)].extend(batch_ids(batch, size))
        finally:
            close = getattr(iterator, "close", None)
            if close is not None:
                close()

        try:
            import torch

            if torch.cuda.is_available():
                raise SamplePlanError("CUDA became visible during native loading")
        except ImportError as exc:
            raise SamplePlanError("native loading did not provide torch") from exc
        return identities


def _require_bound_module(name: str, roots: tuple[Path, ...]) -> None:
    source = getattr(sys.modules.get(name), "__file__", None)
    if source is None or not any(Path(source).resolve().is_relative_to(root) for root in roots):
        raise SamplePlanError(f"native module {name} was not imported from a source binding: {source}")


def _write_plan(path: Path, payload: dict[str, Any]) -> Path:
    output = path.expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"sample-plan output already exists: {output}")
    if output.parent.exists() and not output.parent.is_dir():
        raise SamplePlanError(f"sample-plan parent is not a directory: {output.parent}")
    output.parent.mkdir(parents=True, exist_ok=True)
    created = False
    try:
        fd = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        created = True
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, separators=(",", ":"))
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        if created:
            try:
                output.unlink()
            except FileNotFoundError:
                pass
        raise
    return output


def collect_sample_plan(config: Path, output: Path, task: Path, steps: int) -> Path:
    for path in (_REPO_ROOT, Path(__file__).resolve().parent):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    from provenance import SAMPLE_PLAN_SCHEMA_VERSION, output_path, provenance
    from stage_binding import load_task_input, read_approved_config, plan_inputs_for
    from task.preflight import overlaps
    from task.schema import integer

    integer(steps, "steps", 1)
    output = output_path(output)
    sources = load_task_input(task)
    inputs = plan_inputs_for(sources)
    protected = [config, task, _REPO_ROOT, sources.recipe_root, sources.transplant_path,
                 sources.base_env.parent.parent, sources.target_env.parent.parent,
                 sources.checkpoint, *inputs.values()]
    if any(overlaps(output, path.resolve()) for path in protected):
        raise SamplePlanError(f"sample plan output overlaps an immutable input: {output}")
    raw, _ = read_approved_config(config, sources, steps)
    before = provenance(config, raw, inputs)
    native_roots = tuple(path.resolve() for path in (inputs["shims"], *sources.base_paths))
    output.parent.mkdir(parents=True, exist_ok=True)
    saved_path = sys.path[:]
    saved_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(path) for path in native_roots]
    try:
        with tempfile.TemporaryDirectory(prefix="giga07-cpu-runtime-", dir=output.parent) as temporary:
            root = Path(temporary)
            for name in ("home", "cache", "tmp"):
                (root / name).mkdir()
            runtime_env = {key: str(root / subdir) for key, subdir in {
                "HOME": "home", "TMPDIR": "tmp", "XDG_CACHE_HOME": "cache",
                "HF_HOME": "cache", "TORCH_HOME": "cache",
            }.items()}
            inherited = {key: os.environ.get(key) for key in runtime_env}
            os.environ.update(runtime_env)
            try:
                samples = collect_sample_ids(
                    config, steps=steps,
                    scratch=root, bound_roots=native_roots,
                )
            finally:
                for key, value in inherited.items():
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value
    finally:
        sys.path[:] = saved_path
        sys.dont_write_bytecode = saved_bytecode
    if before != provenance(config, config.read_bytes(), inputs):
        raise SamplePlanError("approved config or native inputs changed during CPU collection")
    return _write_plan(output, {
        "schema_version": SAMPLE_PLAN_SCHEMA_VERSION, "start_step": 0, "steps": steps,
        "sample_ids_by_rank": samples, "provenance": before,
    })


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--schema-version", choices=("2",), help=argparse.SUPPRESS)
    parser.add_argument("--task", type=Path, required=True, help="ten-key owner input")
    parser.add_argument("--steps", type=int, required=True, help="optimizer steps per rank starting at zero")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        config_path = args.config.expanduser().resolve()
        if not config_path.is_file():
            raise SamplePlanError(f"--config is not a file: {config_path}")
        output = args.output.expanduser()
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"sample-plan output already exists: {output}")
        written = collect_sample_plan(config_path, output, args.task, args.steps)
        print(
            json.dumps(
                {"marker": "SAMPLE_PLAN_WRITTEN", "path": os.fspath(written)},
                separators=(",", ":"),
            )
        )
        return 0
    except Exception as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
