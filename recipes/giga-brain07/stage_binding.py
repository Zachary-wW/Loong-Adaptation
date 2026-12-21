#!/usr/bin/env python3
"""Generate an owner-bound GigaBrain 0.7 train task.

Bind the approved configuration and sample plan against the ten-key owner
input. The command preserves the source files and does not execute training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import re
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

# Allow this file to run directly from the repository root as well as via
# ``python -m`` without requiring callers to set PYTHONPATH first.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from task import SCHEMA_VERSION, TaskError
from task.preflight import cuda_include_path, cuda_ptxas_path, fingerprint, overlaps
from task.resources import validate_allocation
from task.schema import validate
from framework_layout import placement_for
from launch_fsdp2 import CPU_THREAD_ENV, FSDP_SETTINGS
from native_roots import NATIVE_ROOT_NAMES, native_root_bindings
from provenance import (MAX_BASE_RUNS, SAMPLE_PLAN_SCHEMA_VERSION, Window, output_path,
                        provenance, strict_json)


TEMPLATE_PATH = Path(__file__).with_name("task.template.yaml")
FSDP2_LAUNCHER = Path(__file__).with_name("launch_fsdp2.py")
CUDA_INCLUDE = Path("/usr/local/cuda/include")
# The repository probe is the safe default.  A caller may still provide an
# owner-controlled probe explicitly (the tests use a temporary one).
PROBE = Path(__file__).resolve().with_name("native_giga07.py")
OWNER_KEYS = frozenset({
    "model",
    "base_paths",
    "transplant_path",
    "landing_dir",
    "scope",
    "base_env",
    "target_env",
    "tokenizer",
    "ckpt",
    "datasets",
})
RECIPE_BASE_NAMES = NATIVE_ROOT_NAMES


@dataclass(frozen=True)
class TaskSources:
    """Owner-supplied paths retained lexically in the train contract."""

    base_paths: tuple[Path, ...]
    transplant_path: Path
    landing_dir: str
    base_env: Path
    target_env: Path
    tokenizer: Path
    checkpoint: Path
    dataset: Path
    recipe_root: Path
    extra_write_paths: tuple[str, ...] = ()


class _UniqueSafeLoader(yaml.SafeLoader):
    """Safe YAML loader that rejects duplicate mapping keys at every depth."""


def _unique_mapping(
    loader: _UniqueSafeLoader, node: yaml.nodes.MappingNode, deep: bool = False
) -> dict[Any, Any]:
    result: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, str):
            raise ValueError("owner mapping keys must be strings")
        try:
            duplicate = key in result
        except TypeError as exc:
            raise ValueError("owner mapping key is not hashable") from exc
        if duplicate:
            raise ValueError(f"duplicate owner key: {key}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_UniqueSafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping
)


def _git_version(path: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "docker-stage-unversioned"


def _binding(path: Path, version: str | None = None, *, digest: bool = True) -> dict[str, str]:
    if not path.exists():
        raise FileNotFoundError(path)
    result = {
        "path": str(path),
        "version": version or _git_version(path),
    }
    if digest:
        # Reuse Preflight's immutable-input fingerprint so the generated
        # binding and the preflight check agree byte for byte.
        result["sha256"] = fingerprint(path)
    return result


def _python_version(executable: Path) -> str:
    value = subprocess.check_output(
        [str(executable), "-I", "-B", "-c", "import sys; print('.'.join(map(str, sys.version_info[:3])))"],
        text=True,
    ).strip()
    return value


def _lexical_absolute(value: Any, name: str) -> Path:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ValueError(f"owner {name} must be a non-empty path string")
    path = Path(value)
    if not path.is_absolute() or str(path) != value:
        raise ValueError(f"owner {name} must be an absolute normalized path: {value}")
    return path


def _lexical_relative(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ValueError(f"owner {name} must be a non-empty relative path")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or not path.parts or str(path) != value:
        raise ValueError(f"owner {name} must be a normalized relative path: {value}")
    return value


def _existing_directory(path: Path, name: str) -> Path:
    if not path.is_dir():
        raise ValueError(f"owner {name} is not an existing directory: {path}")
    return path


def _existing_executable(path: Path, name: str) -> Path:
    # Do not resolve the venv executable: its lexical path determines sys.prefix.
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError(f"owner {name} is not an executable file: {path}")
    return path


def load_task_input(path: Path) -> TaskSources:
    """Strictly parse the ten-key owner input without changing that file."""
    source = Path(path)
    if not source.is_file():
        raise ValueError(f"owner input is not a file: {source}")
    try:
        value = yaml.load(source.read_text(), Loader=_UniqueSafeLoader)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise ValueError(f"invalid owner input {source}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError("owner input must be a mapping")
    keys = set(value)
    missing = OWNER_KEYS - keys
    extra = keys - OWNER_KEYS - {"extra_write_paths"}
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"missing: {', '.join(sorted(missing))}")
        if extra:
            parts.append(f"unknown: {', '.join(sorted(extra))}")
        raise ValueError(f"invalid owner keys ({'; '.join(parts)})")
    if value["model"] != "giga-brain0.7":
        raise ValueError(f"unsupported owner model: {value['model']!r}")
    if value["scope"] != "all":
        raise ValueError(f"owner input scope must remain 'all', got {value['scope']!r}")

    raw_paths = value["base_paths"]
    if not isinstance(raw_paths, list) or not raw_paths:
        raise ValueError("owner base_paths must be a non-empty list")
    base_paths = tuple(_lexical_absolute(item, f"base_paths[{index}]")
                       for index, item in enumerate(raw_paths))
    if len(set(base_paths)) != len(base_paths):
        raise ValueError("owner base_paths must be unique")
    by_name: dict[str, Path] = {}
    for item in base_paths:
        if item.name in by_name:
            raise ValueError(f"owner base_paths duplicate directory name: {item.name}")
        by_name[item.name] = item
        _existing_directory(item, f"base_paths[{item.name}]")
    if set(by_name) != set(RECIPE_BASE_NAMES):
        raise ValueError(
            "owner base_paths must contain exactly "
            + ", ".join(RECIPE_BASE_NAMES)
        )
    recipe_roots = {item.parent for item in by_name.values()}
    if len(recipe_roots) != 1:
        raise ValueError("owner GigaBrain base_paths must share one artifacts root")

    transplant = _existing_directory(
        _lexical_absolute(value["transplant_path"], "transplant_path"),
        "transplant_path",
    )
    landing = _lexical_relative(value["landing_dir"], "landing_dir")
    additional = value.get("extra_write_paths", [])
    if not isinstance(additional, list):
        raise ValueError("owner extra_write_paths must be a list")
    extra_paths = tuple(_lexical_relative(item, "extra_write_paths") for item in additional)
    if len(set((landing, *extra_paths, "WORK_LOG.md"))) != len(extra_paths) + 2:
        raise ValueError("duplicate owner write path")
    base_env = _existing_executable(
        _lexical_absolute(value["base_env"], "base_env"), "base_env"
    )
    target_env = _existing_executable(
        _lexical_absolute(value["target_env"], "target_env"), "target_env"
    )
    tokenizer = _existing_directory(
        _lexical_absolute(value["tokenizer"], "tokenizer"), "tokenizer"
    )
    checkpoint = _existing_directory(
        _lexical_absolute(value["ckpt"], "ckpt"), "ckpt"
    )
    dataset = _existing_directory(
        _lexical_absolute(value["datasets"], "datasets"), "datasets"
    )
    return TaskSources(
        base_paths=base_paths,
        transplant_path=transplant,
        landing_dir=landing,
        extra_write_paths=extra_paths,
        base_env=base_env,
        target_env=target_env,
        tokenizer=tokenizer,
        checkpoint=checkpoint,
        dataset=dataset,
        recipe_root=next(iter(recipe_roots)),
    )


def _validate_published_stage(stage_root: Path, files: dict[str, bytes]) -> None:
    if not stage_root.is_dir() or stage_root.is_symlink():
        raise ValueError(f"immutable stage is not a directory: {stage_root}")
    expected_files = {Path(relative).as_posix() for relative in files}
    actual_files: set[str] = set()
    actual_dirs: set[str] = set()
    for item in stage_root.rglob("*"):
        relative = item.relative_to(stage_root).as_posix()
        if item.is_symlink():
            raise ValueError(f"symlink in immutable stage: {item}")
        if item.is_dir():
            actual_dirs.add(relative)
        elif item.is_file():
            actual_files.add(relative)
        else:
            raise ValueError(f"non-regular item in immutable stage: {item}")
    expected_dirs = {
        parent.as_posix()
        for relative in expected_files
        for parent in Path(relative).parents
        if parent != Path(".")
    }
    if actual_files != expected_files or actual_dirs != expected_dirs:
        raise ValueError(f"immutable stage tree changed: {stage_root}")
    for relative, expected in files.items():
        item = stage_root / relative
        if not item.is_file() or item.is_symlink() or item.read_bytes() != expected:
            raise ValueError(f"immutable stage does not match its content digest: {item}")


def _publish_stage(stage_root: Path, files: dict[str, bytes]) -> Path:
    """Publish a content-addressed stage without deleting previous stages."""
    stages_root = stage_root.parent
    stages_root.mkdir(parents=True, exist_ok=True)
    if stage_root.exists():
        _validate_published_stage(stage_root, files)
        return stage_root
    temporary = stages_root / f".{stage_root.name}.preparing-{os.getpid()}"
    if temporary.exists():
        raise ValueError(f"stage preparation already exists: {temporary}")
    for relative, data in files.items():
        item = temporary / relative
        item.parent.mkdir(parents=True, exist_ok=True)
        item.write_bytes(data)
    try:
        temporary.rename(stage_root)
    except OSError:
        if not stage_root.is_dir():
            raise
        shutil.rmtree(temporary)
        _validate_published_stage(stage_root, files)
    return stage_root


def _stage_native_assets(
    fast: Path, norm: Path, docker_root: Path
) -> tuple[Path, Path, Path]:
    """Stage FAST and norm stats as one immutable, content-addressed bundle."""
    for path in (fast, norm):
        if not path.exists():
            raise FileNotFoundError(path)
    fast_digest = fingerprint(fast)
    norm_digest = fingerprint(norm)
    digest = hashlib.sha256(f"{fast_digest}\0{norm_digest}".encode()).hexdigest()[:16]
    bundle_root = docker_root / "asset-stages" / f"native-giga07-{digest}"
    stages_root = bundle_root.parent
    stages_root.mkdir(parents=True, exist_ok=True)
    staged_fast = bundle_root / "fast"
    staged_norm = bundle_root / "agibot_a2d_norm_stats.json"

    def validate_bundle(root: Path) -> tuple[Path, Path]:
        if not root.is_dir() or root.is_symlink():
            raise ValueError(f"immutable asset stage is not a directory: {root}")
        entries = {item.name: item for item in root.iterdir()}
        if set(entries) != {"fast", "agibot_a2d_norm_stats.json"}:
            raise ValueError(f"immutable asset stage tree changed: {root}")
        fast_item = entries["fast"]
        norm_item = entries["agibot_a2d_norm_stats.json"]
        if not fast_item.is_dir() or fast_item.is_symlink():
            raise ValueError(f"immutable asset stage FAST is not a directory: {fast_item}")
        if not norm_item.is_file() or norm_item.is_symlink():
            raise ValueError(f"immutable asset stage norm is not a file: {norm_item}")
        # Directly reuse Preflight's fingerprints, including empty directories.
        if fingerprint(fast_item) != fast_digest:
            raise ValueError(f"immutable asset stage FAST digest changed: {fast_item}")
        if fingerprint(norm_item) != norm_digest:
            raise ValueError(f"immutable asset stage norm digest changed: {norm_item}")
        return fast_item, norm_item

    if bundle_root.exists():
        staged_fast, staged_norm = validate_bundle(bundle_root)
        return bundle_root, staged_fast, staged_norm
    temporary = stages_root / f".{bundle_root.name}.preparing-{os.getpid()}"
    if temporary.exists():
        raise ValueError(f"asset stage preparation already exists: {temporary}")
    shutil.copytree(fast, temporary / "fast", symlinks=False)
    shutil.copy2(norm, temporary / "agibot_a2d_norm_stats.json")
    # The source can change while copying.  Re-fingerprint the complete
    # temporary bundle against the digests observed before the copy started.
    validate_bundle(temporary)
    try:
        temporary.rename(bundle_root)
    except OSError:
        if not bundle_root.is_dir():
            raise
        # A concurrent publisher won the content-addressed name.  Reuse it
        # only after proving its children still match the original digests.
        validate_bundle(bundle_root)
        shutil.rmtree(temporary)
    return bundle_root, bundle_root / "fast", bundle_root / "agibot_a2d_norm_stats.json"


def _stage_probe_package(
    probe: Path, docker_root: Path, config: dict[str, Any], *,
    evidence: dict[str, bytes],
) -> tuple[Path, Path, Path]:
    """Copy inputs into a fresh, content-addressed immutable Docker stage.

    Never remove a previous stage: a failed or superseded stage is evidence and
    must remain available for inspection.
    """
    if not probe.is_file():
        raise FileNotFoundError(probe)
    source_package = PROJECT_ROOT / "task"
    package_files = ("__init__.py", "schema.py", "preflight.py", "placement.py")
    for name in package_files:
        source = source_package / name
        if not source.is_file():
            raise FileNotFoundError(f"probe package file: {source}")
    config_bytes = json.dumps(config, sort_keys=True, indent=2).encode() + b"\n"
    config_name = "native_a2d.json"
    files = {"native_giga07.py": probe.read_bytes(), config_name: config_bytes,
             "native_roots.py": Path(__file__).with_name("native_roots.py").read_bytes(),
             "provenance.py": Path(__file__).with_name("provenance.py").read_bytes(),
             FSDP2_LAUNCHER.name: FSDP2_LAUNCHER.read_bytes(), **evidence}
    for name in package_files:
        files[f"task/{name}"] = (source_package / name).read_bytes()
    digest = hashlib.sha256()
    for relative in sorted(files):
        digest.update(relative.encode() + b"\0" + hashlib.sha256(files[relative]).digest())
    probe_root = docker_root / "task-stages" / f"native-giga07-{digest.hexdigest()[:16]}"
    _publish_stage(probe_root, files)
    return probe_root, probe_root / "native_giga07.py", probe_root / config_name


def _same_lexical_path(left: Path, right: Path) -> bool:
    return os.path.normpath(str(left)) == os.path.normpath(str(right))


def validate_launch(config):
    """Only accept native settings the staged launcher can actually honor."""
    launch = config["launch"]
    train = config["train"]
    if not isinstance(launch, dict) or not isinstance(train, dict):
        raise ValueError("launch and train must be mappings")
    devices = launch.get("gpu_ids")
    if not isinstance(devices, list) or not devices or any(
        type(i) is not int or i < 0 for i in devices
    ) or len(set(devices)) != len(devices):
        raise ValueError("A2D config requires unique non-negative GPU ordinals")
    world = len(devices)
    for section, key, expected in (
        (launch, "world_size", world), (train, "world_size", world),
        (launch, "num_processes", world), (launch, "num_machines", 1),
        (launch, "distributed_type", "FSDP"), (launch, "mixed_precision", "no"),
    ):
        actual = section.get(key, expected)
        if type(actual) is not type(expected) or actual != expected:
            raise ValueError(f"explicit {key} differs from FSDP2 launcher, expected {expected}")
    fsdp = launch.get("fsdp_config", {})
    if not isinstance(fsdp, dict):
        raise ValueError("launch.fsdp_config must be a mapping")
    for key, value in fsdp.items():
        if key not in FSDP_SETTINGS or str(value).lower() != FSDP_SETTINGS[key].lower():
            raise ValueError(f"unsupported launch.fsdp_config.{key}")


def _validate_config(
    path: Path,
    *,
    checkpoint: Path,
    dataset: Path,
    tokenizer: Path,
    fast_tokenizer: Path,
    norm_stats: Path,
    steps: int,
    raw: bytes,
) -> dict[str, Any]:
    try:
        value = strict_json(raw)
    except (OSError, ValueError) as exc:
        raise ValueError(f"invalid A2D config JSON: {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError("A2D config must be a JSON object")

    def get(*keys: str) -> Any:
        current: Any = value
        for key in keys:
            if isinstance(current, list):
                current = current[int(key)]
            elif isinstance(current, dict) and key in current:
                current = current[key]
            else:
                raise ValueError(f"A2D config missing {'/'.join(keys)}")
        return current

    checks = {
        ("train", "max_steps"): steps,
        ("train", "mixed_precision"): "no",
        ("train", "gradient_accumulation_steps"): 1,
        ("dataloaders", "train", "num_workers"): 0,
        ("dataloaders", "train", "persistent_workers"): False,
        ("optimizers", "type"): "AdamW",
        ("schedulers", "type"): "WarmupCosineScheduler",
    }
    for keys, expected in checks.items():
        actual = get(*keys)
        if actual != expected or type(actual) is not type(expected):
            raise ValueError(f"A2D config {'/'.join(keys)} differs: {actual!r} != {expected!r}")
    validate_launch(value)
    if get("dataloaders", "train").get("prefetch_factor") is not None:
        raise ValueError("precision plan with zero workers requires no prefetch_factor")
    sampler = get("dataloaders", "train").get("sampler", {})
    if not isinstance(sampler, dict) or sampler.get("type", "DefaultSampler") != "DefaultSampler":
        raise ValueError("expected the native DefaultSampler")
    if sampler.get("shuffle", True) is not True:
        raise ValueError("TARGET requires the native shuffled sampler")
    if "seed" in sampler and (type(sampler["seed"]) is not int or sampler["seed"] != get("train", "seed")):
        raise ValueError("sampler seed must match the training seed used by TARGET")
    checkpointing = get("train").get("activation_checkpointing", False)
    patterns = get("train").get("activation_class_names")
    if type(checkpointing) is not bool or (checkpointing and not (
        isinstance(patterns, list) and len(patterns) == 1 and isinstance(patterns[0], str)
        and re.fullmatch(r"Gemma2DecoderLayerWithExpert__##__(?:[1-9]|1[0-9]|2[0-6])", patterns[0])
    )):
        raise ValueError("unsupported activation checkpoint configuration")
    batch = get("dataloaders", "train", "batch_size_per_gpu")
    if type(batch) is not int or batch < 1:
        raise ValueError("batch_size_per_gpu must be a positive integer")
    if get("dataloaders", "train", "transform").get("image_cfg", {}).get("enable_image_aug", False):
        raise ValueError("precision plan requires disabled image augmentation")

    def numeric(x):
        return type(x) in (float, int) and math.isfinite(x)

    betas = get("optimizers", "betas")
    if not isinstance(betas, list) or len(betas) != 3 or betas[0] != "__tuple__" or not all(
        numeric(x) and 0 <= x < 1 for x in betas[1:]
    ):
        raise ValueError("invalid optimizer betas")
    for key in ("lr", "eps", "weight_decay"):
        x = get("optimizers", key)
        if not numeric(x) or x < 0 or (key != "weight_decay" and x == 0):
            raise ValueError(f"invalid optimizer {key}")
    warmup, decay, end = (get("schedulers", k) for k in ("warmup_steps", "decay_steps", "end_value"))
    if not (type(warmup) is type(decay) is int and 0 <= warmup < decay and numeric(end) and 0 <= end <= 1):
        raise ValueError("invalid WarmupCosineScheduler parameters")
    dataset_sources = get("dataloaders", "train", "data_or_config")
    if not isinstance(dataset_sources, list) or len(dataset_sources) != 1:
        raise ValueError("A2D config requires exactly one dataset source")
    train = get("train")
    for name in ("start_step", "max_epochs"):
        if type(train.get(name, 0)) is not int or train.get(name, 0) != 0:
            raise ValueError(f"A2D config train/{name} must be integer 0")
    if train.get("resume") is not None and train.get("resume") is not False:
        raise ValueError("A2D config cannot resume")
    if type(train.get("seed")) is not int or train.get("seed") <= 0:
        raise ValueError("A2D config requires a positive seed")
    expected_paths = {
        ("models", "pretrained"): checkpoint,
        ("dataloaders", "train", "data_or_config", "0", "data_path"): dataset,
        ("dataloaders", "train", "transform", "prompt_cfg", "tokenizer_model_path"):
            tokenizer,
        ("dataloaders", "train", "transform", "prompt_cfg", "fast_tokenizer_path"):
            fast_tokenizer,
    }
    for keys, expected in expected_paths.items():
        actual = Path(str(get(*keys)))
        if not _same_lexical_path(actual, expected):
            raise ValueError(f"A2D config {'/'.join(keys)} points to {actual}, expected {expected}")
    norm_paths = get("dataloaders", "train", "transform", "norm_cfg", "norm_stats_path")
    if not isinstance(norm_paths, dict) or not norm_paths:
        raise ValueError("A2D config norm_cfg/norm_stats_path must be a non-empty mapping")
    for slot, configured in norm_paths.items():
        actual = Path(str(configured))
        if not _same_lexical_path(actual, norm_stats):
            raise ValueError(
                f"A2D config norm_cfg/norm_stats_path/{slot} points to {actual}, "
                f"expected {norm_stats}"
            )
    return value


def plan_inputs_for(sources: TaskSources) -> dict[str, Path]:
    artifacts = sources.recipe_root
    return {
        **{path.name: path for path in sources.base_paths},
        "shims": artifacts / "envs/gb0_shims",
        "dataset": sources.dataset,
        "tokenizer": sources.tokenizer,
        "fast_tokenizer": artifacts / "ckpt/physical-intelligence/fast",
        "norm_stats": artifacts / "data/agibot-world/AgiBotWorldLerobot/agibot_a2d_norm_stats.json",
    }


def validate_config_bytes(config: Path, sources: TaskSources, steps: int, raw: bytes) -> dict[str, Any]:
    inputs = plan_inputs_for(sources)
    return _validate_config(
        config, checkpoint=sources.checkpoint, dataset=sources.dataset,
        tokenizer=sources.tokenizer, fast_tokenizer=inputs["fast_tokenizer"],
        norm_stats=inputs["norm_stats"], steps=steps, raw=raw,
    )


def read_approved_config(config: Path, sources: TaskSources, steps: int) -> tuple[bytes, dict[str, Any]]:
    raw = config.read_bytes()
    return raw, validate_config_bytes(config, sources, steps, raw)


def _load_sample_plan(
    raw: bytes, steps: int, observed: dict[str, Any], world: int, batch: int,
) -> dict[str, list[str]]:
    plan = strict_json(raw)
    if not isinstance(plan, dict) or set(plan) != {
        "schema_version", "start_step", "steps", "sample_ids_by_rank", "provenance",
    } or plan["schema_version"] != SAMPLE_PLAN_SCHEMA_VERSION:
        raise ValueError("sample plan must be a current plan with provenance")
    if type(plan["start_step"]) is not int or plan["start_step"] != 0 or (
        type(plan["steps"]) is not int or plan["steps"] != steps
    ):
        raise ValueError("sample plan does not match the requested step window")
    if plan["provenance"] != observed:
        raise ValueError("sample plan provenance differs from the approved config or native input digests")
    samples = plan["sample_ids_by_rank"]
    if not isinstance(samples, dict) or set(samples) != {str(i) for i in range(world)}:
        raise ValueError("sample plan must contain every allocated rank exactly once")
    for rank, values in samples.items():
        if not isinstance(values, list) or len(values) != steps * batch or not all(
            isinstance(value, str) and value.strip() for value in values
        ):
            raise ValueError(f"sample plan must contain exactly {steps * batch} non-empty sample IDs for rank {rank}")
    return samples


def _environment_manifest(executable: Path, role: str) -> dict[str, Any]:
    code = textwrap.dedent(
        """
        import importlib.metadata as metadata
        import json, platform, sys
        packages = sorted(
            f"{dist.metadata.get('Name', dist.name)}=={dist.version}"
            for dist in metadata.distributions()
            if dist.metadata.get('Name') or dist.name
        )
        native = {"python": platform.python_version(), "platform": platform.platform(),
                  "libc": platform.libc_ver()}
        try:
            import torch
            native["torch"] = torch.__version__
            native["cuda"] = torch.version.cuda
        except Exception as exc:
            native["torch_error"] = type(exc).__name__ + ": " + str(exc)
        print(json.dumps({"packages": packages, "native_libraries": native},
                         sort_keys=True, separators=(",", ":")))
        """
    ).strip()
    observed = json.loads(subprocess.check_output(
        [str(executable), "-I", "-B", "-c", code], text=True, timeout=30
    ))
    return {"schema_version": "1", "role": role, "python": _python_version(executable),
            "packages": observed["packages"], "native_libraries": observed["native_libraries"]}


def build_task(
    sample_plan: Path,
    *,
    docker_root: Path,
    probe: Path,
    cuda_include: Path,
    sources: TaskSources,
    window: Window,
    approved_config: Path,
    devices: list[int],
    minimum: int,
    uuids: list[str] | None,
) -> dict[str, Any]:
    cuda_include = cuda_include_path(cuda_include)
    ptxas = cuda_ptxas_path(cuda_include)
    artifacts = sources.recipe_root
    base_python = sources.base_env
    target_python = sources.target_env
    config = approved_config
    probe = probe.resolve()
    by_name = {path.name: path for path in sources.base_paths}
    required_directories = [
        *sources.base_paths,
        sources.transplant_path,
        sources.tokenizer,
        sources.checkpoint,
        sources.dataset,
        artifacts / "envs/gb0_shims",
        artifacts / "ckpt/physical-intelligence/fast",
    ]
    required_files = [
        artifacts / "data/agibot-world/AgiBotWorldLerobot/agibot_a2d_norm_stats.json",
        by_name["giga-brain-0"] / "scripts/train.py",
        by_name["giga-brain-0"] / "configs/giga_brain_0_07_a2d_finetune.py",
        config,
        probe,
        base_python,
        target_python,
    ]
    for path in [*required_directories, *required_files]:
        if not path.exists():
            raise FileNotFoundError(path)
    for path in required_directories:
        if not path.is_dir():
            raise ValueError(f"required input is not a directory: {path}")
    for path in required_files:
        if not path.is_file():
            raise ValueError(f"required input is not a file: {path}")

    placement = placement_for(sources)
    approved_bytes, config_value = read_approved_config(config, sources, window.steps)
    world = len(devices)
    if len(config_value["launch"]["gpu_ids"]) != world:
        raise ValueError("allocation must match the approved world size")
    batch = config_value["dataloaders"]["train"]["batch_size_per_gpu"]
    optimizer = dict(config_value["optimizers"])
    scheduler = dict(config_value["schedulers"])
    optimizer["betas"] = optimizer["betas"][1:]
    observed = provenance(config, approved_bytes, plan_inputs_for(sources))
    plan_bytes = sample_plan.read_bytes()
    samples = _load_sample_plan(plan_bytes, window.steps, observed, world, batch)
    plan_inputs = observed["inputs"]
    evidence = {"approved-config.json": approved_bytes, "sample-plan.json": plan_bytes}
    config_fast = Path(
        str(config_value["dataloaders"]["train"]["transform"]["prompt_cfg"]["fast_tokenizer_path"])
    )
    configured_norm = config_value["dataloaders"]["train"]["transform"]["norm_cfg"][
        "norm_stats_path"
    ]
    config_norm = Path(str(next(iter(configured_norm.values()))))
    asset_bundle, staged_fast, staged_norm = _stage_native_assets(
        config_fast, config_norm, docker_root
    )
    if (
        fingerprint(staged_fast) != plan_inputs["fast_tokenizer"]["sha256"]
        or fingerprint(staged_norm) != plan_inputs["norm_stats"]["sha256"]
    ):
        raise ValueError("staged FAST or norm stats do not match sample plan provenance")
    # The native config must consume the immutable staged copies, not mutable
    # artifact paths that Preflight would otherwise never fingerprint.
    config_value = json.loads(json.dumps(config_value))
    config_value["launch"]["gpu_ids"] = devices
    transform = config_value["dataloaders"]["train"]["transform"]
    norm_paths = transform["norm_cfg"].get("norm_stats_path")
    for key in norm_paths:
        norm_paths[key] = str(staged_norm)
    transform["prompt_cfg"]["fast_tokenizer_path"] = str(staged_fast)
    stage_root, staged_probe, staged_config = _stage_probe_package(
        probe, docker_root, config_value, evidence=evidence,
    )

    base_revision = _git_version(by_name["giga-brain-0"])
    py_version = _python_version(base_python)
    target_version = _python_version(target_python)
    env_dir = docker_root / "manifests"
    env_dir.mkdir(parents=True, exist_ok=True)
    source_revisions = {
        "giga-brain-0": base_revision,
        "giga-train": _git_version(by_name["giga-train"]),
        "giga-datasets": _git_version(by_name["giga-datasets"]),
        "giga-models": _git_version(by_name["giga-models"]),
    }
    base_manifest = env_dir / "base.json"
    target_manifest = env_dir / "target.json"
    for manifest, executable, role in (
        (base_manifest, base_python, "base"),
        (target_manifest, target_python, "target"),
    ):
        manifest_value = {
            **_environment_manifest(executable, role),
            "source_revisions": source_revisions,
            "shim_root": str(artifacts / "envs/gb0_shims"),
        }
        manifest.write_text(json.dumps(manifest_value, sort_keys=True, indent=2) + "\n")

    assets = {
        "dataset": _binding(sources.dataset, sources.dataset.name, digest=False),
        "checkpoint": _binding(sources.checkpoint, sources.checkpoint.name, digest=False),
        "tokenizer": _binding(sources.tokenizer, sources.tokenizer.name, digest=False),
        "config": _binding(staged_config, "native_a2d_v2-bound", digest=False),
        "approved_config": {**observed["config"], "version": "native_a2d_v2-approved"},
        "fast_tokenizer": _binding(staged_fast, "native-a2d-bound-fast"),
        "norm_stats": _binding(staged_norm, "native-a2d-bound-norm"),
        "probe": _binding(staged_probe, "native-giga07-probe-bound", digest=False),
    }
    for name in ("dataset", "tokenizer"):
        assets[name]["sha256"] = plan_inputs[name]["sha256"]
    native_base_paths = [
        {**plan_inputs[name], "version": source_revisions.get(name, "docker-stage-unversioned")}
        for name in (*(path.name for path in sources.base_paths), "shims")
    ]
    assets.update(native_root_bindings(native_base_paths))
    # Keep the official native script separate from the collector.  The probe
    # receives exactly --config/--entrypoint/--output and invokes this script.
    entrypoint = by_name["giga-brain-0"] / "scripts/train.py"
    task = {
        "schema_version": SCHEMA_VERSION,
        "task_id": "giga-brain07-train",
        "model": "giga-brain0.7",
        "scope": "train",
        "evidence_kind": "official_base",
        "base_paths": native_base_paths + [
            _binding(asset_bundle, "native-giga07-bound-assets"),
            _binding(stage_root, "bound-probe-root"),
        ],
        "transplant_path": str(sources.transplant_path),
        "landing_dir": sources.landing_dir,
        "write_paths": list(placement["paths"]),
        "placement": placement,
        "base_env": {
            "python": str(base_python),
            "python_version": py_version,
            "version": "docker-stage-base-v1",
            "manifest": _binding(base_manifest, "docker-stage-base-manifest-v1", digest=False),
        },
        "target_env": {
            "python": str(target_python),
            "python_version": target_version,
            "version": "docker-stage-target-v1",
            "manifest": _binding(target_manifest, "docker-stage-target-manifest-v1", digest=False),
        },
        "assets": assets,
        "base_launch": {
            "entrypoint": str(stage_root / FSDP2_LAUNCHER.name),
            "cwd": str(by_name["giga-brain-0"]),
            "args": [
                "{probe}", "--config", "{config}",
                "--entrypoint", str(entrypoint),
                "--output", "{output_dir}",
            ],
            "env": {
                **CPU_THREAD_ENV,
                "PATH": f"{base_python.parent}:/usr/bin:/bin:/usr/sbin",
                "CPATH": str(cuda_include),
                "TRITON_PTXAS_PATH": str(ptxas),
                "PYTHONPATH": os.pathsep.join(str(path) for path in (
                    artifacts / "envs/gb0_shims",
                    *sources.base_paths,
                    stage_root,
                )),
                "CUDA_VISIBLE_DEVICES": ",".join(map(str, devices)),
                "TOKENIZERS_PARALLELISM": "false",
            },
            **({"gpu_uuids": uuids} if uuids is not None else {}),
            "timeout_seconds": min(3600, 7200 // (world * window.base_repetitions)),
            "artifacts": ["checkpoint.json", "native-observation.json"],
        },
        "target_launch": {
            "status": "pending_candidate",
            "framework": "LoongForge",
            "entrypoint_constraint": "Bind an owner-reviewed native LoongForge training entrypoint inside the immutable candidate. Use this contract's training and asset semantics. Runtime must reject an entrypoint or effective configuration replacement.",
            "bind_before": "formal_acceptance",
        },
        "training": {
            "seed": config_value["train"]["seed"],
            "precision": "fp32",
            "micro_batch_size": batch,
            "world_size": world,
            "gradient_accumulation_steps": 1,
            "optimizer": {"name": optimizer.pop("type"), "config": optimizer},
            "scheduler": {"name": scheduler.pop("type"), "config": scheduler},
            "step_unit": "global_optimizer_step",
            "start_step": 0,
            "steps": window.steps,
            "sample_ids_by_rank": samples,
        },
        "metrics": {"total_loss": {"required": True, "semantics": (
            "Unrounded synchronized scalar passed to native backward for every completed "
            "optimizer step on every rank"
        )}},
        "comparison": {
            "base_repetitions": window.base_repetitions,
            "target_repetitions": window.target_repetitions,
            "rule": {"kind": "absolute_difference", "metric": "total_loss", "atol": 0.01, "inclusive": False},
        },
        "budget": {
            "gpus": world,
            "min_free_memory_mib": minimum,
            "max_base_runs": MAX_BASE_RUNS,
            "max_gpu_hours": 2,
            "max_wall_seconds": 7200,
            "max_repair_rounds": 1,
        },
    }
    validate(task)
    return task


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, required=True, help="strict ten-key owner input")
    parser.add_argument("--sample-plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--artifacts-root", type=Path)
    parser.add_argument("--docker-root", type=Path, required=True)
    parser.add_argument("--probe", type=Path, default=PROBE)
    parser.add_argument("--cuda-include", type=Path, default=CUDA_INCLUDE, help="CUDA toolkit include directory with cuda.h")
    parser.add_argument("--schema-version", choices=(SCHEMA_VERSION,), help=argparse.SUPPRESS)
    parser.add_argument("--config", type=Path, required=True, help="approved native config JSON")
    parser.add_argument("--steps", type=int, required=True, help="number of optimizer steps starting at zero")
    parser.add_argument("--base-repetitions", type=int, required=True, help="approved BASE run count")
    parser.add_argument("--target-repetitions", type=int, required=True, help="approved TARGET run count")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--devices", help="allocated GPU indices in rank order")
    group.add_argument("--allocation", type=Path, help="task.resources result")
    parser.add_argument("--min-free-memory-mib", type=int)
    args = parser.parse_args(argv)
    try:
        minimum = args.min_free_memory_mib
        uuids = None
        if args.allocation:
            if minimum is not None:
                raise ValueError("use the memory floor from discovery")
            devices, uuids, minimum = validate_allocation(strict_json(args.allocation.read_bytes()))
        else:
            devices = [int(i) for i in args.devices.split(",")]
        if not isinstance(devices, list) or not devices or any(
            type(i) is not int or i < 0 for i in devices
        ) or len(devices) != len(set(devices)):
            raise ValueError("expected unique non-negative GPU indices")
        if type(minimum) is not int or minimum <= 0:
            raise ValueError("supply a positive --min-free-memory-mib or a sized allocation")
        window = Window(args.steps, args.base_repetitions, args.target_repetitions)
        sources = load_task_input(args.task)
        if args.artifacts_root is not None and not _same_lexical_path(args.artifacts_root, sources.recipe_root):
            raise ValueError("--artifacts-root conflicts with owner base_paths")
        docker_root = output_path(args.docker_root)
        destination = output_path(args.output)
        cuda_include = cuda_include_path(args.cuda_include)
        if docker_root.exists() or docker_root.is_symlink():
            raise ValueError(f"--docker-root must be a fresh staging directory: {docker_root}")
        protected = [args.config, sources.recipe_root, PROJECT_ROOT, args.task, args.sample_plan,
                     sources.transplant_path, sources.base_env.parent.parent,
                     sources.target_env.parent.parent, *plan_inputs_for(sources).values(),
                     sources.checkpoint, args.probe, cuda_include, cuda_ptxas_path(cuda_include),
                     sources.base_env, sources.target_env, FSDP2_LAUNCHER, TEMPLATE_PATH]
        if args.allocation:
            protected.append(args.allocation)
        if any(overlaps(docker_root, path.resolve()) for path in protected):
            raise ValueError(f"stage overlaps an immutable input: {docker_root}")
        if any(overlaps(destination, path.resolve()) for path in [*protected, docker_root]):
            raise ValueError(f"output overlaps an immutable input: {args.output}")
        if destination.exists() or destination.is_symlink():
            raise ValueError(f"output already exists: {args.output}")
        task = build_task(
            args.sample_plan,
            docker_root=docker_root,
            probe=args.probe,
            cuda_include=cuda_include,
            sources=sources,
            window=window,
            approved_config=args.config,
            devices=devices, minimum=minimum, uuids=uuids,
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        text = yaml.safe_dump(task, sort_keys=False)
        with destination.open("x", encoding="utf-8") as output:
            output.write(text)
        result = {
            "status": "BOUND_TASK_WRITTEN",
            "task": str(destination),
            "sample_plan": str(args.sample_plan.resolve()),
            "scope": task["scope"],
        }
        result["input_task"] = str(args.task)
        print(json.dumps(result))
        return 0
    except (OSError, RuntimeError, ValueError, TaskError, subprocess.SubprocessError) as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
