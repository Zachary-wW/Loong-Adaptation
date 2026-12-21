#!/usr/bin/env python3
"""Collect formal TARGET evidence for the frozen GigaBrain 0.7 A2D task.

Task runs this file on the bound GPU allocation. Example paths for Bubblewrap:

    python -I -B /inputs/collector.py \
        --snapshot /inputs/snapshot \
        --output-dir /output \
        --contract /inputs/task.yaml \
        --check-id functional|data|numerics \
        --attempt-id ID --repetition N

The split Trainer collector is packaged as a zipapp for Task's single-file
mount. At module scope this collector imports only the standard library.
It imports the candidate's LoongForge/torch modules inside the checks.  It never imports ``task``,
``judge`` or Loong-Adaptation packages, and it writes only the artifacts owned by
the collector (the Task wrapper writes ``invocation.json`` itself).
"""

from __future__ import annotations

import argparse
import ast
import copy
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
from zipimport import zipimporter

from native_roots import NATIVE_ROOT_ASSETS, bound_native_roots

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
NATIVE_A2D_CAPABILITY = Path("examples/giga_brain07/finetuning/native-a2d-cli-v1")
NATIVE_A2D_OVERRIDES = (
    "data.enable_image_aug=false",
    "model.enable_next_token_prediction=true",
    "model.llm_loss_weight=0.0",
)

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

TARGET_OBSERVATION_ENV = "MODELADAPTER_TARGET_OBSERVATION_DIR"
TARGET_OBSERVATION_DIRNAME = "target-observations"
SPLIT_REFERENCE_ASSETS_ENV = "MODELADAPTER_GIGA07_REFERENCE_ASSETS"
SPLIT_REFERENCE_ASSETS = frozenset({"approved_config", "config", "probe"}) | NATIVE_ROOT_ASSETS

ACTION_HORIZON = 50
ACTION_DIM = 32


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


def _native_import_paths(contract: dict[str, Any]) -> list[str]:
    from target_capture import _fingerprint

    paths = []
    for name, binding in bound_native_roots(contract).items():
        path = Path(binding["path"])
        if (not path.is_absolute() or path.resolve() != path or not path.is_dir()
                or _fingerprint(path) != binding["sha256"]):
            raise CollectorError(f"invalid native source binding for {name}: {path}")
        paths.append(str(path))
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


def _cpu_thread_environment(contract: dict[str, Any]) -> dict[str, str]:
    launch = _mapping(contract.get("base_launch"), "base_launch")
    env = _mapping(launch.get("env"), "base_launch.env")
    threads = env.get("OMP_NUM_THREADS")
    if (not isinstance(threads, str) or not re.fullmatch(r"[1-9][0-9]*", threads)
            or env.get("MKL_NUM_THREADS") != threads):
        raise CollectorError(
            "base_launch.env must bind matching positive OMP_NUM_THREADS and MKL_NUM_THREADS"
        )
    return {"OMP_NUM_THREADS": threads, "MKL_NUM_THREADS": threads}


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
    split_layout: bool = False


def _split_layout(snapshot: Path) -> bool:
    return (snapshot / "loongforge/models/embodied/registry.py").is_file()


def _bootstrap(snapshot: Path, thread_env: dict[str, str]) -> dict[str, Any]:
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

    os.environ.update(thread_env)
    import torch

    torch.set_num_threads(int(thread_env["OMP_NUM_THREADS"]))

    sys.path.insert(0, str(snapshot))
    import loongforge

    source = Path(loongforge.__file__).resolve()
    if not source.is_relative_to(snapshot):
        raise CollectorError(
            f"loongforge resolved outside the snapshot: {source} (snapshot {snapshot})"
        )

    if _split_layout(snapshot):
        from loongforge.engines.torch.distributed import DistributedContext
        from loongforge.engines.torch.utils.runtime import set_seed
        from loongforge.models.catalog import get_model_spec
        from loongforge.models.embodied.registry import MODEL_REGISTRY, _auto_import_model_modules
        from loongforge.training.trainer_builder import build_model_trainer

        return {
            "torch": torch,
            "MODEL_REGISTRY": MODEL_REGISTRY,
            "auto_import": _auto_import_model_modules,
            "get_model_spec": get_model_spec,
            "DistributedContext": DistributedContext,
            "build_model_trainer": build_model_trainer,
            "set_seed": set_seed,
        }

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


def _checkpoint_args(
    contract: dict[str, Any], split_layout: bool, *, native_a2d: bool = False
) -> list[str]:
    prefix = ("policy." if native_a2d else "" if split_layout else "model.") + "paligemma_with_expert.layers."
    if "approved_config" not in contract["assets"]:
        patterns = ",".join(prefix + str(i) for i in range(26)) if native_a2d else prefix + "*"
        return ["--activation-checkpoint-module-patterns", patterns]
    config = json.loads(Path(contract["assets"]["approved_config"]["path"]).read_text())
    train = config["train"]
    if not train.get("activation_checkpointing", False):
        return []
    names = train.get("activation_class_names")
    if not isinstance(names, list) or len(names) != 1 or not isinstance(names[0], str):
        raise CollectorError("expected one native activation checkpoint pattern")
    cls, _, n = names[0].partition("__##__")
    if cls != "Gemma2DecoderLayerWithExpert" or not n.isdigit() or not 1 <= int(n) <= 26:
        raise CollectorError("unsupported native activation checkpoint pattern")
    return ["--activation-checkpoint-module-patterns", ",".join(prefix + str(i) for i in range(int(n)))]


def _native_arguments(
    contract: dict[str, Any], output_dir: Path, *, split_layout: bool = False, steps: int = 1,
    lr_decay_style: str = "giga_warmup_cosine", data_path_field: str = "data_path",
    fresh_checkpoint_flag: bool = False, native_a2d: bool = False,
) -> list[str]:
    """Native LoongForge CLI for the frozen contract.

    The model and dataset are selected by --model-name giga_brain07. The
    collector maps the frozen optimizer, scheduler and assets onto native
    flags and Hydra-style dotlist overrides.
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
    data_runtime = []
    if data_path_field == "data_path":
        if split_layout:
            data_runtime.extend(("data.num_workers=0", "data.enable_image_aug=false"))
        data_runtime.append(f"data.batch_size_per_gpu={micro_batch}")
    elif split_layout and data_path_field == "dataset_path":
        # The split schema reads batch size and workers from TrainingArgs.
        data_runtime.append("data.enable_image_aug=false")
    else:
        raise CollectorError("unsupported native dataset config path field")

    return [
        "--model-name",
        REGISTRY_KEY,
        *(["--training-phase", "sft"] if split_layout else ["--trainer-type", "FinetuneTrainer"]),
        "--dataset-format",
        "lerobot_datasets",
        "--dataset-strategy",
        REGISTRY_KEY,
        "--train-iters",
        str(steps),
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
        lr_decay_style,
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
        *_checkpoint_args(contract, split_layout, native_a2d=native_a2d),
        "--fsdp-wrap-modules",
        "SiglipEncoderLayer,Gemma2DecoderLayerWithExpert",
        "--fsdp-min-param-num",
        "1000000",
        *(
            [
                "--fsdp-original-param-dtype", "float32",
                "--fsdp-unshard-param-dtype", "float32",
                "--fsdp-reduce-dtype", "fp32",
                "--no-fsdp-cast-forward-inputs",
                "--lerobotdataset-version", "v3.0",
                "--video-backend", "torchcodec",
                "--pretrained-checkpoint", str(assets["checkpoint"]),
                f"data.norm_stats_path={assets['norm_stats']}",
                f"data.fast_tokenizer_path={assets['fast_tokenizer']}",
                *NATIVE_A2D_OVERRIDES,
            ] if native_a2d else [
                f"data.{data_path_field}={assets['dataset']}",
                f"data.norm_stats_path={assets['norm_stats']}",
                f"data.tokenizer_model_path={assets['tokenizer']}",
                f"data.fast_tokenizer_path={assets['fast_tokenizer']}",
                *data_runtime,
                *(["--pretrained-checkpoint", str(assets["checkpoint"])] if fresh_checkpoint_flag
                  else [f"model.pretrained={assets['checkpoint']}"]),
            ]
        ),
    ]


def _uses_native_a2d(contract: dict[str, Any], snapshot: Path) -> bool:
    # Both the dataset module and launcher predate the typed CLI bindings.
    marker = snapshot.resolve() / NATIVE_A2D_CAPABILITY
    enabled = marker.is_file() and marker.resolve() == marker and _split_layout(snapshot)
    if enabled and _training(contract)["world_size"] != 1:
        raise CollectorError("native A2D CLI v1 supports exactly one rank")
    return enabled


def _frozen_typed_a2d(snapshot: Path) -> bool:
    # The frozen pre-marker candidate provides typed paths without CLI bindings.
    schema = snapshot / "loongforge/data/embodied/giga_brain07/data_configuration_giga_brain07.py"
    if not schema.is_file():
        return False
    return any(
        isinstance(node, ast.ClassDef) and node.name == "GigaBrain07DataConfig"
        and any(isinstance(field, ast.AnnAssign) and isinstance(field.target, ast.Name)
                and field.target.id == "dataset_path" for field in node.body)
        for node in ast.parse(schema.read_bytes(), filename=str(schema)).body
    )


def _split_launch_options(contract: dict[str, Any], snapshot: Path) -> dict[str, Any]:
    if _uses_native_a2d(contract, snapshot):
        return {"native_a2d": True}
    if _frozen_typed_a2d(snapshot):
        return {"native_a2d": True, "lr_decay_style": "warmup_cosine"}
    return {}


def _split_native_arguments(
    contract: dict[str, Any], output: Path, options: dict[str, Any],
) -> list[str]:
    arguments = _native_arguments(contract, output, split_layout=True, **options)
    if options.get("native_a2d") and options.get("lr_decay_style") == "warmup_cosine":
        assets = _asset_paths(contract)
        arguments.extend((f"data.dataset_path={assets['dataset']}",
                          f"data.tokenizer_model_path={assets['tokenizer']}"))
    return arguments


def _split_thread_environment(contract: dict[str, Any]) -> dict[str, str]:
    env = _cpu_thread_environment(contract)
    return {**env, "OPENBLAS_NUM_THREADS": env["OMP_NUM_THREADS"],
            "NUMEXPR_NUM_THREADS": env["OMP_NUM_THREADS"]}


def _native_context(
    contract: dict[str, Any], snapshot: Path, work_dir: Path, **native_options: Any
) -> _NativeContext:
    split = _split_layout(snapshot)
    options = _split_launch_options(contract, snapshot) if split else {}
    thread_env = _split_thread_environment(contract) if split else _cpu_thread_environment(contract)
    if split:
        sys.path[:0] = [path for path in _native_import_paths(contract) if path not in sys.path]
        if options:
            options["steps"] = _training(contract)["steps"]
        arguments = _split_native_arguments(contract, work_dir, {**options, **native_options})
    else:
        arguments = _native_arguments(contract, work_dir, **native_options)
    modules = _bootstrap(snapshot, thread_env)
    work_dir.mkdir(parents=True, exist_ok=True)

    previous = sys.argv
    try:
        sys.argv = ["loongforge.train" if split else "loongforge.embodied.train", *arguments]
        if split:
            # The engine builder parses argv itself and loads its registered trainers.
            engine = modules["get_model_spec"](REGISTRY_KEY).engine
            trainer = modules["build_model_trainer"](engine)
            args, model_cfg, data_cfg = trainer.training_args, trainer.model_cfg, trainer.data_cfg
        else:
            args, model_cfg, data_cfg = modules["parse_train_args"]()
    finally:
        sys.argv = previous
    modules["auto_import"]()

    registry = modules["MODEL_REGISTRY"]
    if REGISTRY_KEY not in registry:
        raise CollectorError(f"MODEL_REGISTRY has no {REGISTRY_KEY!r} entry")
    registered = registry[REGISTRY_KEY]
    package = "loongforge.models.embodied" if split else "loongforge.embodied.model"
    if not registered.__module__.startswith(f"{package}.{REGISTRY_KEY}."):
        raise CollectorError(
            "MODEL_REGISTRY entry does not come from the candidate's giga_brain07 "
            f"model package: {registered.__module__}"
        )

    if split:
        # The split trainer constructs these during _setup in a training run.
        # Initialize its native data path on CPU without loading the model.
        if trainer.ctx is None:
            trainer.ctx = modules["DistributedContext"]()
            trainer.ctx.init()
            modules["set_seed"](args.seed, args.set_seed_by_rank)
        if "vla" not in trainer.dataloaders:
            trainer.dataloaders = trainer._build_dataloaders()
        ctx, loader = trainer.ctx, trainer.dataloaders["vla"]
    else:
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
        split_layout=split,
    )


# ---------------------------------------------------------------------------
# functional / data checks
# ---------------------------------------------------------------------------


def _split_model_identity(contract: dict[str, Any], snapshot: Path, context: _NativeContext) -> str:
    package = snapshot.resolve() / "loongforge/models/embodied" / REGISTRY_KEY
    adapter = context.registry
    module = sys.modules.get(adapter.__module__)
    source = getattr(module, "__file__", None)
    adapter_path = Path(source).resolve() if source else None
    if (not isinstance(adapter, type) or not issubclass(adapter, context.torch.nn.Module)
            or adapter_path is None or not adapter_path.is_file()
            or not adapter_path.is_relative_to(package)):
        raise CollectorError("registered split TARGET adapter is outside the candidate model package")

    # This is the same builder called by the native Trainer before wrapping.
    model = context.trainer._build_model()
    if type(model) is not adapter:
        raise CollectorError("split TARGET Trainer did not build the registered adapter")
    instance = getattr(model, "policy", model)
    if not isinstance(instance, context.torch.nn.Module):
        raise CollectorError("split TARGET adapter did not build a torch policy")
    policy = type(instance)
    resolve_policy = getattr(module, "_import_native_policy", None)
    expected = resolve_policy() if callable(resolve_policy) else getattr(module, "GigaBrain07Policy", None)
    if policy is not expected:
        raise CollectorError("split TARGET adapter built a different policy from its declared class")

    policy_module = sys.modules.get(policy.__module__)
    source = getattr(policy_module, "__file__", None)
    if not source:
        raise CollectorError("split TARGET policy has no verifiable module source")
    path = Path(source).resolve()
    if not callable(resolve_policy) and path.is_file() and path.is_relative_to(package):
        return policy.__name__

    native_module = "giga_models.models.vla.giga_brain_0.modeling_giga_brain_0"
    if (policy.__module__ != native_module
            or getattr(policy_module, "GigaBrain07Policy", None) is not policy):
        raise CollectorError("split TARGET adapter did not resolve the native GigaBrain policy")
    relative = Path(*native_module.split(".")).with_suffix(".py")
    for binding in contract.get("base_paths", []):
        root = Path(binding["path"]).resolve()
        if root / relative == path:
            from target_capture import _fingerprint

            if _fingerprint(root) != binding["sha256"]:
                raise CollectorError("native split TARGET policy source fingerprint differs from the contract")
            return policy.__name__
    raise CollectorError("native split TARGET policy source is outside the bound BASE paths")


def _functional(contract: dict[str, Any], snapshot: Path, output: Path, **native_options: Any) -> _NativeContext:
    context = _native_context(contract, snapshot, output / "work" / "functional", **native_options)
    observed = {
        "registry": context.registry.__name__,
        "schema": type(context.model_cfg).__name__,
        "dataset": type(context.loader.dataset).__name__,
        "model": context.registry.__name__,
        "trainer": type(context.trainer).__name__,
    }
    expected = FUNCTIONAL_EXPECTED
    if context.split_layout:
        observed["model"] = _split_model_identity(contract, snapshot, context)
        # Judge still compares these observed class names to its run-bound expectations.
        expected = {key: name for key, name in expected.items() if key not in ("registry", "model")}
    _require_observed(observed, expected, "functional")
    _write_json(output / "functional.json", observed)
    print(
        "functional evidence: " + json.dumps(observed, sort_keys=True),
        flush=True,
    )
    return context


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


def _sampler_index(value: Any) -> int:
    if hasattr(value, "item"):
        value = value.item()
    if type(value) is not int or value < 0:
        raise CollectorError(f"sampler index must be a non-negative integer, got {value!r}")
    return value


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


def _data(contract: dict[str, Any], snapshot: Path, output: Path, **native_options: Any) -> None:
    training = _training(contract)
    samples = _sample_ids(contract)
    world_size = _integer(training.get("world_size"), "training.world_size", minimum=1)
    micro_batch = _integer(
        training.get("micro_batch_size"), "training.micro_batch_size", minimum=1
    )
    seed = _integer(training.get("seed"), "training.seed", minimum=0)
    context = _native_context(contract, snapshot, output / "work" / "data", **native_options)

    expected_shape = (micro_batch, ACTION_HORIZON, ACTION_DIM)
    if getattr(context, "split_layout", False) and world_size == 1:
        # Observe the real builder's sampler, transform and collator together.
        from split_target import _batch_mapping

        iterator = iter(context.loader)
        rank_samples = []
        for _ in range(training["steps"] * training["gradient_accumulation_steps"]):
            try:
                batch = next(iterator)
            except StopIteration as exc:
                raise CollectorError("rank 0 dataloader ended before the frozen sample window") from exc
            rank_samples.extend(_sample_from_batch(_batch_mapping(batch), context.torch, expected_shape))
        if rank_samples != samples["0"]:
            raise CollectorError("rank 0 dataloader samples do not match the frozen sample order")
        _publish_data(context, output, {"0": rank_samples})
        return

    observed: dict[str, list[str]] = {}
    # DistributedContext initializes a single-replica loader on CPU. Construct
    # each native sampler shard explicitly so every rank in the frozen plan is
    # observed, not inferred from rank 0.
    dataset = context.loader.dataset
    if getattr(context, "split_layout", False):
        from loongforge.data.embodied.giga_brain07.samplers import GigaBrain07Sampler

        source = dataset
        options = {"gradient_accumulation_steps": training["gradient_accumulation_steps"]}
    else:
        from loongforge.embodied.data.datasets.giga_brain07.samplers import GigaBrain07Sampler

        source = len(dataset)
        options = {"drop_last": False}

    for rank in range(world_size):
        wanted = samples[str(rank)]
        sampler = GigaBrain07Sampler(
            source,
            batch_size=micro_batch,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=seed,
            **options,
        )
        iterator = iter(sampler)

        rank_observed: list[str] = []
        for _ in range(len(wanted) // micro_batch):
            try:
                indices = [next(iterator) for _ in range(micro_batch)]
            except StopIteration as exc:
                raise CollectorError(
                    f"rank {rank} sampler ended before the frozen sample window"
                ) from exc
            items = [
                context.loader.dataset[_sampler_index(index)]
                for index in indices
            ]
            batch = {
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
            rank_observed.extend(
                _sample_from_batch(batch, context.torch, expected_shape)
            )

        if rank_observed != wanted:
            raise CollectorError(
                f"rank {rank} dataloader samples do not match "
                f"contract.training.sample_ids_by_rank[{str(rank)!r}]: "
                f"expected {wanted}, got {rank_observed}"
            )
        observed[str(rank)] = rank_observed

    _publish_data(context, output, observed)


def _publish_data(context: _NativeContext, output: Path, observed: dict[str, list[str]]) -> None:
    payload = {
        "builder": type(context.data_cfg).__name__,
        "sampler": type(context.loader.sampler).__name__,
    }
    _require_observed(payload, DATA_EXPECTED, "data")
    _write_json(output / "data.json", payload)
    _write_json(output / "samples.json", observed)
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

    split = _split_layout(snapshot)
    thread_env = _split_thread_environment(contract) if split else _cpu_thread_environment(contract)
    env = {
        **thread_env,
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
        TARGET_OBSERVATION_ENV: str(
            output / "work" / TARGET_OBSERVATION_DIRNAME
        ),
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
    if split:
        allocator = contract.get("base_launch", {}).get("env", {}).get("PYTORCH_CUDA_ALLOC_CONF")
        if allocator is not None:
            if allocator != "expandable_segments:True":
                raise CollectorError("unsupported frozen GigaBrain CUDA allocator")
            env["PYTORCH_CUDA_ALLOC_CONF"] = allocator
        # These are BASE reference artifacts, separate from the assets resolved
        # by the live TARGET model and data builders. The rank hashes the mounts.
        _native_import_paths(contract)
        env[SPLIT_REFERENCE_ASSETS_ENV] = json.dumps({
            key: entry["path"] for key, entry in _assets(contract).items()
            if key in SPLIT_REFERENCE_ASSETS
        }, sort_keys=True)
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


def _observed_loss(value: Any, source: str) -> int | float:
    if type(value) not in (int, float):
        raise CollectorError(
            f"{source} must be the numeric scalar passed to native backward"
        )
    result = float(value)
    if not math.isfinite(result):
        raise CollectorError(f"{source} must be finite")
    return value


def _first_mismatch(observed: Any, expected: Any, path: str = "training") -> str:
    if isinstance(observed, dict) and isinstance(expected, dict):
        if observed.keys() != expected.keys():
            missing = sorted(expected.keys() - observed.keys())
            extra = sorted(observed.keys() - expected.keys())
            return f"{path} keys (missing={missing}, extra={extra})"
        for key in sorted(expected):
            mismatch = _first_mismatch(observed[key], expected[key], f"{path}.{key}")
            if mismatch:
                return mismatch
        return ""
    if observed != expected:
        return f"{path} (observed={observed!r}, expected={expected!r})"
    return ""


def _observed_asset(
    value: Any,
    source: str,
    contract_asset: dict[str, Any],
) -> tuple[str, str]:
    if not isinstance(value, dict) or set(value) != {"path", "sha256"}:
        raise CollectorError(
            f"{source} must contain exactly the observed path and sha256"
        )
    raw_path = value["path"]
    recorded_sha = _text(value["sha256"], f"{source}.sha256")
    observed_path = Path(_text(raw_path, f"{source}.path")).resolve()
    expected_path = Path(
        _text(contract_asset.get("path"), f"{source}.contract_path")
    ).resolve()
    if observed_path != expected_path:
        raise CollectorError(
            f"{source} path drift: observed {observed_path}, expected {expected_path}"
        )
    expected_sha = _text(contract_asset.get("sha256"), f"{source}.contract_sha256")
    if recorded_sha != expected_sha:
        raise CollectorError(
            f"{source} fingerprint drift: observed {recorded_sha}, "
            f"expected {expected_sha}"
        )
    return str(observed_path), expected_sha


def _observation_paths(directory: Path, world_size: int) -> dict[int, Path]:
    if directory.is_symlink() or not directory.is_dir():
        raise CollectorError(
            f"target observation directory is missing or not a regular directory: "
            f"{directory}"
        )
    expected = {
        rank: directory / f"rank-{rank:04d}.json" for rank in range(world_size)
    }
    actual = {entry.name for entry in directory.iterdir()}
    expected_names = {path.name for path in expected.values()}
    if actual != expected_names:
        missing = sorted(expected_names - actual)
        extra = sorted(actual - expected_names)
        raise CollectorError(
            "target rank observation set differs from the frozen world: "
            f"missing={missing}, extra={extra}"
        )
    for rank, path in expected.items():
        if path.is_symlink() or not path.is_file():
            raise CollectorError(f"target rank {rank} observation is not a regular file")
    return expected


def _observed_artifacts(
    contract: dict[str, Any], directory: Path
) -> tuple[
    dict[str, list[str]],
    dict[str, Any],
    dict[str, str],
    list[dict[str, Any]],
]:
    training = _training(contract)
    world_size = _integer(training.get("world_size"), "training.world_size", minimum=1)
    steps = _integer(training.get("steps"), "training.steps", minimum=1)
    start_step = _integer(training.get("start_step"), "training.start_step", minimum=0)
    micro_batch = _integer(
        training.get("micro_batch_size"), "training.micro_batch_size", minimum=1
    )
    grad_accum = _integer(
        training.get("gradient_accumulation_steps"),
        "training.gradient_accumulation_steps",
        minimum=1,
    )
    contract_samples = _sample_ids(contract)
    contract_assets = _assets(contract)
    expected_training = copy.deepcopy(training)
    del expected_training["sample_ids_by_rank"]
    expected_steps = list(range(start_step, start_step + steps))
    per_step_samples = micro_batch * grad_accum

    observed_samples: dict[str, list[str]] = {}
    observed_training: dict[str, Any] | None = None
    observed_asset_hashes: dict[str, str] | None = None
    metric_rows: list[dict[str, Any]] = []
    for rank, path in _observation_paths(directory, world_size).items():
        observation = _mapping(
            _read_json(path, f"target rank {rank} observation"),
            f"target rank {rank} observation",
        )
        _reject_nonfinite(observation, f"target rank {rank} observation")
        expected_fields = {
            "schema_version",
            "rank",
            "world_size",
            "training",
            "assets",
            "steps",
        }
        if set(observation) != expected_fields:
            raise CollectorError(
                f"target rank {rank} observation fields differ: "
                f"observed {sorted(observation)}, expected {sorted(expected_fields)}"
            )
        if observation["schema_version"] != 1:
            raise CollectorError(
                f"target rank {rank} schema_version must be 1"
            )
        observed_rank = _integer(
            observation["rank"], f"target rank {rank}.rank", minimum=0
        )
        observed_world = _integer(
            observation["world_size"],
            f"target rank {rank}.world_size",
            minimum=1,
        )
        if observed_rank != rank or observed_world != world_size:
            raise CollectorError(
                f"target rank {rank} identity drift: "
                f"observed rank/world={observed_rank}/{observed_world}"
            )

        rank_training = _mapping(
            observation["training"], f"target rank {rank}.training"
        )
        mismatch = _first_mismatch(rank_training, expected_training)
        if mismatch:
            raise CollectorError(
                f"target rank {rank} training drift at {mismatch}"
            )
        if observed_training is None:
            observed_training = rank_training
        elif rank_training != observed_training:
            mismatch = _first_mismatch(rank_training, observed_training, "rank_training")
            raise CollectorError(
                f"target rank {rank} training differs from rank 0 at {mismatch}"
            )

        rank_assets = _mapping(observation["assets"], f"target rank {rank}.assets")
        if rank_assets.keys() != contract_assets.keys():
            raise CollectorError(
                f"target rank {rank} asset identities differ from the contract: "
                f"observed {sorted(rank_assets)}, expected {sorted(contract_assets)}"
            )
        rank_asset_hashes = {
            name: _observed_asset(
                rank_assets[name],
                f"target rank {rank}.assets.{name}",
                _mapping(contract_assets[name], f"contract.assets.{name}"),
            )[1]
            for name in contract_assets
        }
        if observed_asset_hashes is None:
            observed_asset_hashes = rank_asset_hashes
        elif rank_asset_hashes != observed_asset_hashes:
            raise CollectorError(
                f"target rank {rank} asset fingerprints differ from rank 0"
            )

        raw_steps = observation["steps"]
        if not isinstance(raw_steps, list):
            raise CollectorError(f"target rank {rank}.steps must be a list")
        if len(raw_steps) != steps:
            raise CollectorError(
                f"target rank {rank} must report exactly {steps} completed steps, "
                f"got {len(raw_steps)}"
            )
        rank_samples: list[str] = []
        seen_steps: set[int] = set()
        for index, raw_step in enumerate(raw_steps):
            record = _mapping(
                raw_step, f"target rank {rank}.steps[{index}]"
            )
            record_fields = {
                "step",
                "sample_ids",
                "total_loss",
                "optimizer_step_completed",
            }
            if set(record) != record_fields:
                raise CollectorError(
                    f"target rank {rank} step {index} fields differ: "
                    f"observed {sorted(record)}, expected {sorted(record_fields)}"
                )
            step = _integer(
                record["step"],
                f"target rank {rank}.steps[{index}].step",
                minimum=0,
            )
            if step != expected_steps[index]:
                raise CollectorError(
                    f"target rank {rank} step drift: observed {step}, "
                    f"expected {expected_steps[index]}"
                )
            if step in seen_steps:
                raise CollectorError(f"target rank {rank} duplicate step {step}")
            seen_steps.add(step)
            if record["optimizer_step_completed"] is not True:
                raise CollectorError(
                    f"target rank {rank} step {step} did not complete optimizer.step"
                )
            identities = record["sample_ids"]
            if not isinstance(identities, list):
                raise CollectorError(
                    f"target rank {rank} step {step} sample_ids must be a list"
                )
            if len(identities) != per_step_samples:
                raise CollectorError(
                    f"target rank {rank} step {step} must consume "
                    f"{per_step_samples} samples, got {len(identities)}"
                )
            for item_index, item in enumerate(identities):
                identity = _text(
                    item,
                    f"target rank {rank} step {step} sample_ids[{item_index}]",
                )
                if not SAMPLE_ID_RE.match(identity):
                    raise CollectorError(
                        f"target rank {rank} step {step} has invalid sample id "
                        f"{identity!r}"
                    )
                rank_samples.append(identity)
            loss = _observed_loss(
                record["total_loss"],
                f"target rank {rank} step {step} total_loss",
            )
            metric_rows.append(
                {
                    "step": step,
                    "rank": rank,
                    "metrics": {"total_loss": loss},
                }
            )
        if rank_samples != contract_samples[str(rank)]:
            raise CollectorError(
                f"target rank {rank} consumed-sample drift: observed "
                f"{rank_samples}, expected {contract_samples[str(rank)]}"
            )
        observed_samples[str(rank)] = rank_samples

    if observed_training is None or observed_asset_hashes is None:
        raise CollectorError("target rank observations are empty")
    metric_rows.sort(key=lambda row: (row["step"], row["rank"]))
    return observed_samples, observed_training, observed_asset_hashes, metric_rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    try:
        text = "".join(
            json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n"
            for row in rows
        )
    except (TypeError, ValueError) as exc:
        raise CollectorError(f"cannot encode {path.name}: {exc}") from exc
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _publish_observations(
    contract: dict[str, Any], observation_dir: Path, output: Path
) -> tuple[int, int]:
    samples, observed_training, assets, metric_rows = _observed_artifacts(
        contract, observation_dir
    )
    training = copy.deepcopy(observed_training)
    training["sample_ids_by_rank"] = samples
    effective = {"training": training, "assets": assets}

    # Re-check the complete Judge-facing payload before creating any artifact.
    expected_training = copy.deepcopy(_training(contract))
    expected_training["sample_ids_by_rank"] = samples
    expected_effective = {
        "training": expected_training,
        "assets": {key: value["sha256"] for key, value in _assets(contract).items()},
    }
    if effective != expected_effective:
        mismatch = _first_mismatch(effective, expected_effective, "effective")
        raise CollectorError(f"observed TARGET effective payload drift at {mismatch}")
    if samples != _sample_ids(contract):
        raise CollectorError("observed TARGET samples differ after validation")

    _write_json(output / "samples.json", samples)
    _write_json(output / "effective.json", effective)
    _write_jsonl(output / "metrics.jsonl", metric_rows)
    return len(metric_rows), sum(len(ids) for ids in samples.values())


def _training_command(
    contract: dict[str, Any], snapshot: Path, output: Path, devices: list[str]
) -> list[str]:
    if _split_layout(snapshot):
        entry = snapshot.resolve() / "loongforge/train.py"
        if not entry.is_file() or entry.resolve() != entry:
            raise CollectorError(f"candidate training entry is missing or non-canonical: {entry}")
        extra_assets = _assets(contract).keys() - set(REQUIRED_ASSET_KEYS) - SPLIT_REFERENCE_ASSETS
        if extra_assets:
            raise CollectorError(f"unsupported split TARGET assets: {sorted(extra_assets)}")

        # Task mounts only the pinned collector file. A zipapp keeps the rank
        # entry and its capture dependency under that same protected digest.
        if not isinstance(__loader__, zipimporter):
            raise CollectorError("split TARGET requires a collector built by package_target_collector.py")
        options = _split_launch_options(contract, snapshot)
        native = _split_native_arguments(
            contract, output / "train", {"steps": _training(contract)["steps"], **options},
        )
        checkpoint = (["--fresh-checkpoint", str(_asset_paths(contract)["checkpoint"])]
                      if options else [])
        scheduler = ["--warmup-cosine"] if options.get("lr_decay_style") == "warmup_cosine" else []
        return [
            sys.executable, "-I", "-B", "-m", "torch.distributed.run",
            "--rdzv-backend", "static", "--master-addr", "127.0.0.1",
            "--nproc-per-node", str(len(devices)), "--no-python",
            sys.executable, "-I", "-B", str(Path(__loader__.archive).resolve()), "--split-worker",
            *scheduler, *checkpoint, str(entry), *native,
        ]
    script = snapshot.resolve() / "examples/embodied/giga_brain07/run_giga_brain07_a2d_finetune.sh"
    if not script.is_file():
        raise CollectorError(f"candidate training launcher does not exist: {script}")
    return ["bash", str(script), "--gpus", ",".join(devices)]


def _numerics(contract: dict[str, Any], snapshot: Path, output: Path) -> None:
    training = _training(contract)
    world_size = _integer(training.get("world_size"), "training.world_size", minimum=1)
    _uses_native_a2d(contract, snapshot)
    devices = _gpu_devices(world_size)
    (output / "train").mkdir(parents=True, exist_ok=True)
    command = _training_command(contract, snapshot, output, devices)
    env = _training_environment(contract, snapshot, output, devices)
    work = output / "work"
    work.mkdir(parents=True, exist_ok=True)
    observation_dir = Path(env[TARGET_OBSERVATION_ENV])
    try:
        observation_dir.mkdir()
    except OSError as exc:
        raise CollectorError(
            f"cannot create fresh target observation directory {observation_dir}: {exc}"
        ) from exc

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

    try:
        metric_count, sample_count = _publish_observations(
            contract, observation_dir, output
        )
    except CollectorError as exc:
        _write_numerics_error(
            output,
            "observations",
            str(exc),
            command=command,
        )
        raise
    print(
        f"numerics evidence: {sample_count} consumed samples and "
        f"{metric_count} rank/step losses over world_size {world_size}, "
        f"steps {training['start_step']}.."
        f"{training['start_step'] + training['steps'] - 1}",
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
