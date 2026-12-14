#!/usr/bin/env python3
"""Generate an owner-bound GigaBrain 0.7 train task.

``--task`` reads the strict ten-key V3.1 owner input while preserving that file
and its ``scope: all`` intent; the generated contract is the narrower
``scope: train`` task.  Without ``--task``, the legacy artifact-root CLI remains
available.  The command does not execute training.  A caller-supplied sample
plan is mandatory: staging must never invent an expected dataset sample identity.
The legacy defaults are portable: ``MODELADAPTER_ARTIFACTS`` and
``MODELADAPTER_DOCKER_ROOT`` override the repository-relative ``artifacts`` and
``workspace`` roots, and the explicit CLI flags still take precedence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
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

from task import TaskError
from task.preflight import cuda_include_path, cuda_ptxas_path, fingerprint, overlaps
from task.schema import validate
from recipe_v2 import MAX_BASE_RUNS, Window, provenance, strict_json


TEMPLATE_PATH = Path(__file__).with_name("task.template.yaml")
FSDP2_LAUNCHER = Path(__file__).with_name("launch_fsdp2.py")
CUDA_INCLUDE = Path("/usr/local/cuda/include")
ARTIFACTS = Path(os.environ.get("MODELADAPTER_ARTIFACTS", "artifacts"))
DOCKER_ROOT = Path(os.environ.get("MODELADAPTER_DOCKER_ROOT", "workspace"))
MODEL_ROOT = ARTIFACTS / "giga-brain-0"
TRAIN_ROOT = ARTIFACTS / "giga-train"
DATASETS_ROOT = ARTIFACTS / "giga-datasets"
MODELS_ROOT = ARTIFACTS / "giga-models"
SHIMS_ROOT = ARTIFACTS / "envs" / "gb0_shims"
BASE_PYTHON = DOCKER_ROOT / "envs" / "base" / "bin" / "python"
TARGET_PYTHON = DOCKER_ROOT / "envs" / "target" / "bin" / "python"
DATASET = ARTIFACTS / "data/agibot-world/AgiBotWorldLerobot_v30/agibotworld/task_327"
NORM_STATS = ARTIFACTS / "data/agibot-world/AgiBotWorldLerobot/agibot_a2d_norm_stats.json"
CHECKPOINT = ARTIFACTS / "ckpt/open-gigaai/GigaBrain-0.7-3.5B-Base"
TOKENIZER = ARTIFACTS / "ckpt/paligemma-3b-pt-224"
FAST_TOKENIZER = ARTIFACTS / "ckpt/physical-intelligence/fast"
CONFIG = DOCKER_ROOT / "configs/native_a2d_one_step/config.json"
# The repository probe is the safe default.  A caller may still provide an
# owner-controlled probe explicitly (the tests use a temporary one).
PROBE = Path(__file__).resolve().with_name("native_giga07.py")
OFFICIAL_ENTRYPOINT = MODEL_ROOT / "scripts/train.py"
TARGET_ROOT = DOCKER_ROOT / "target"
V31_KEYS = frozenset({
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
RECIPE_BASE_NAMES = ("giga-brain-0", "giga-train", "giga-datasets", "giga-models")


@dataclass(frozen=True)
class TaskSources:
    """Owner-supplied V3.1 paths retained lexically in the train contract."""

    base_paths: tuple[Path, ...]
    transplant_path: Path
    landing_dir: str
    base_env: Path
    target_env: Path
    tokenizer: Path
    checkpoint: Path
    dataset: Path
    recipe_root: Path


class _UniqueSafeLoader(yaml.SafeLoader):
    """Safe YAML loader that rejects duplicate mapping keys at every depth."""


def _unique_mapping(
    loader: _UniqueSafeLoader, node: yaml.nodes.MappingNode, deep: bool = False
) -> dict[Any, Any]:
    result: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, str):
            raise ValueError("V3.1 mapping keys must be strings")
        try:
            duplicate = key in result
        except TypeError as exc:
            raise ValueError("V3.1 mapping key is not hashable") from exc
        if duplicate:
            raise ValueError(f"duplicate V3.1 key: {key}")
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


def _ensure_venv(docker_root: Path, role: str) -> Path:
    """Create the stage venv lazily, preserving an existing owner binding."""
    venv = docker_root / "envs" / role
    executable = venv / "bin" / "python"
    if not executable.exists():
        venv.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [sys.executable, "-m", "venv", "--system-site-packages", str(venv)],
            check=True,
            capture_output=True,
            text=True,
        )
    if not executable.exists():
        raise FileNotFoundError(executable)
    return executable


def _inside_source_root(path: Path, roots: list[Path]) -> bool:
    resolved = path.resolve()
    return any(resolved == root.resolve() or root.resolve() in resolved.parents for root in roots)


def _overlaps(left: Path, right: Path) -> bool:
    left = left.resolve(strict=False)
    right = right.resolve(strict=False)
    return left == right or left in right.parents or right in left.parents


def _lexical_absolute(value: Any, name: str) -> Path:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ValueError(f"V3.1 {name} must be a non-empty path string")
    path = Path(value)
    if not path.is_absolute() or str(path) != value:
        raise ValueError(f"V3.1 {name} must be an absolute normalized path: {value}")
    return path


def _lexical_relative(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ValueError(f"V3.1 {name} must be a non-empty relative path")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or not path.parts or str(path) != value:
        raise ValueError(f"V3.1 {name} must be a normalized relative path: {value}")
    return value


def _existing_directory(path: Path, name: str) -> Path:
    if not path.is_dir():
        raise ValueError(f"V3.1 {name} is not an existing directory: {path}")
    return path


def _existing_executable(path: Path, name: str) -> Path:
    # Do not resolve the venv executable: its lexical path determines sys.prefix.
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError(f"V3.1 {name} is not an executable file: {path}")
    return path


def load_task_input(path: Path) -> TaskSources:
    """Strictly parse the ten-key V3.1 input without changing that file."""
    source = Path(path)
    if not source.is_file():
        raise ValueError(f"V3.1 task input is not a file: {source}")
    try:
        value = yaml.load(source.read_text(), Loader=_UniqueSafeLoader)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise ValueError(f"invalid V3.1 task input {source}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError("V3.1 task input must be a mapping")
    keys = set(value)
    missing = V31_KEYS - keys
    extra = keys - V31_KEYS
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"missing: {', '.join(sorted(missing))}")
        if extra:
            parts.append(f"unknown: {', '.join(sorted(extra))}")
        raise ValueError(f"V3.1 task input must have exactly ten keys ({'; '.join(parts)})")
    if value["model"] != "giga-brain0.7":
        raise ValueError(f"unsupported V3.1 model: {value['model']!r}")
    if value["scope"] != "all":
        raise ValueError(f"V3.1 input scope must remain 'all', got {value['scope']!r}")

    raw_paths = value["base_paths"]
    if not isinstance(raw_paths, list) or not raw_paths:
        raise ValueError("V3.1 base_paths must be a non-empty list")
    base_paths = tuple(_lexical_absolute(item, f"base_paths[{index}]")
                       for index, item in enumerate(raw_paths))
    if len(set(base_paths)) != len(base_paths):
        raise ValueError("V3.1 base_paths must be unique")
    by_name: dict[str, Path] = {}
    for item in base_paths:
        if item.name in by_name:
            raise ValueError(f"V3.1 base_paths duplicate directory name: {item.name}")
        by_name[item.name] = item
        _existing_directory(item, f"base_paths[{item.name}]")
    if set(by_name) != set(RECIPE_BASE_NAMES):
        raise ValueError(
            "V3.1 base_paths must contain exactly "
            + ", ".join(RECIPE_BASE_NAMES)
        )
    recipe_roots = {item.parent for item in by_name.values()}
    if len(recipe_roots) != 1:
        raise ValueError("V3.1 GigaBrain base_paths must share one artifacts root")

    transplant = _existing_directory(
        _lexical_absolute(value["transplant_path"], "transplant_path"),
        "transplant_path",
    )
    landing = _lexical_relative(value["landing_dir"], "landing_dir")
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
    v2_evidence: dict[str, bytes] | None = None,
) -> tuple[Path, Path, Path]:
    """Copy inputs into a fresh, content-addressed immutable Docker stage.

    Never remove a previous stage: a failed or superseded stage is evidence and
    must remain available for inspection.
    """
    if not probe.is_file():
        raise FileNotFoundError(probe)
    source_package = PROJECT_ROOT / "task"
    package_files = ("__init__.py", "schema.py", "preflight.py")
    for name in package_files:
        source = source_package / name
        if not source.is_file():
            raise FileNotFoundError(f"probe package file: {source}")
    config_bytes = json.dumps(config, sort_keys=True, indent=2).encode() + b"\n"
    config_name = "native_a2d_one_step.json" if v2_evidence is None else "native_a2d_v2.json"
    files = {"native_giga07.py": probe.read_bytes(), config_name: config_bytes,
             FSDP2_LAUNCHER.name: FSDP2_LAUNCHER.read_bytes(), **(v2_evidence or {})}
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


def _validate_config(
    path: Path,
    *,
    checkpoint: Path,
    dataset: Path,
    tokenizer: Path,
    fast_tokenizer: Path,
    norm_stats: Path,
    steps: int = 1,
    v2_bytes: bytes | None = None,
) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text()) if v2_bytes is None else strict_json(v2_bytes)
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
        ("launch", "gpu_ids"): [0],
        ("dataloaders", "train", "batch_size_per_gpu"): 1,
        ("dataloaders", "train", "num_workers"): 0,
        ("dataloaders", "train", "persistent_workers"): False,
        ("optimizers", "type"): "AdamW",
        ("optimizers", "betas"): ["__tuple__", 0.9, 0.95],
        ("optimizers", "lr"): 2.5e-5,
        ("optimizers", "eps"): 1e-8,
        ("optimizers", "weight_decay"): 1e-10,
        ("schedulers", "type"): "WarmupCosineScheduler",
        ("schedulers", "warmup_steps"): 10,
        ("schedulers", "decay_steps"): 300,
        ("schedulers", "end_value"): 0.1,
    }
    for keys, expected in checks.items():
        actual = get(*keys)
        if actual != expected or (v2_bytes is not None and type(actual) is not type(expected)):
            raise ValueError(f"A2D config {'/'.join(keys)} differs: {actual!r} != {expected!r}")
    if v2_bytes is not None:
        if any(type(gpu) is not int for gpu in get("launch", "gpu_ids")):
            raise ValueError("V2 A2D config GPU ordinal must be integer 0")
        dataset_sources = get("dataloaders", "train", "data_or_config")
        if not isinstance(dataset_sources, list) or len(dataset_sources) != 1:
            raise ValueError("V2 A2D config requires exactly one dataset source")
        train = get("train")
        for name in ("start_step", "max_epochs"):
            if type(train.get(name, 0)) is not int or train.get(name, 0) != 0:
                raise ValueError(f"V2 A2D config train/{name} must be integer 0")
        if train.get("resume") is not None and train.get("resume") is not False:
            raise ValueError("V2 A2D config cannot resume")
        if type(train.get("seed", 6666)) is not int or train.get("seed", 6666) != 6666:
            raise ValueError("V2 A2D config requires seed 6666")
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


def v2_inputs(sources: TaskSources) -> dict[str, Path]:
    artifacts = sources.recipe_root
    return {
        **{path.name: path for path in sources.base_paths},
        "shims": artifacts / "envs/gb0_shims",
        "dataset": sources.dataset,
        "tokenizer": sources.tokenizer,
        "fast_tokenizer": artifacts / "ckpt/physical-intelligence/fast",
        "norm_stats": artifacts / "data/agibot-world/AgiBotWorldLerobot/agibot_a2d_norm_stats.json",
    }


def read_v2_config(config: Path, sources: TaskSources, steps: int) -> tuple[bytes, dict[str, Any]]:
    inputs = v2_inputs(sources)
    raw = config.read_bytes()
    value = _validate_config(
        config, checkpoint=sources.checkpoint, dataset=sources.dataset,
        tokenizer=sources.tokenizer, fast_tokenizer=inputs["fast_tokenizer"],
        norm_stats=inputs["norm_stats"], steps=steps, v2_bytes=raw,
    )
    return raw, value


def _load_v2_plan(
    raw: bytes, steps: int, observed: dict[str, Any],
) -> dict[str, list[str]]:
    plan = strict_json(raw)
    if not isinstance(plan, dict) or set(plan) != {
        "schema_version", "start_step", "steps", "sample_ids_by_rank", "provenance",
    } or plan["schema_version"] != "2":
        raise ValueError("V2 sample plan must be an explicit version 2 plan with provenance")
    if type(plan["start_step"]) is not int or plan["start_step"] != 0 or (
        type(plan["steps"]) is not int or plan["steps"] != steps
    ):
        raise ValueError("V2 sample plan does not match the requested step window")
    if plan["provenance"] != observed:
        raise ValueError("V2 sample plan provenance differs from the approved config or native input digests")
    samples = plan["sample_ids_by_rank"]
    if not isinstance(samples, dict) or set(samples) != {"0"}:
        raise ValueError("V2 sample plan must contain only rank 0")
    values = samples["0"]
    if not isinstance(values, list) or len(values) != steps or not all(
        isinstance(value, str) and value.strip() for value in values
    ):
        raise ValueError(f"V2 sample plan must contain exactly {steps} non-empty sample IDs for rank 0")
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


def _load_samples(path: Path) -> dict[str, list[str]]:
    raw: Any = json.loads(path.read_text())
    samples = raw.get("sample_ids_by_rank", raw) if isinstance(raw, dict) else raw
    if not isinstance(samples, dict) or set(samples) != {"0"}:
        raise ValueError("sample plan must map exactly rank '0' to one ordered list")
    values = samples["0"]
    if not isinstance(values, list) or len(values) != 1 or not all(
        isinstance(item, str) and item.strip() for item in values
    ):
        raise ValueError("sample plan must provide exactly one non-empty sample ID for rank 0")
    return {"0": values}


def _legacy_sources(artifacts: Path, docker_root: Path) -> TaskSources:
    return TaskSources(
        base_paths=tuple(artifacts / name for name in RECIPE_BASE_NAMES),
        transplant_path=docker_root / "target",
        landing_dir="loongforge/embodied",
        base_env=_ensure_venv(docker_root, "base"),
        target_env=_ensure_venv(docker_root, "target"),
        tokenizer=artifacts / "ckpt/paligemma-3b-pt-224",
        checkpoint=artifacts / "ckpt/open-gigaai/GigaBrain-0.7-3.5B-Base",
        dataset=artifacts
        / "data/agibot-world/AgiBotWorldLerobot_v30/agibotworld/task_327",
        recipe_root=artifacts,
    )


def build_task(
    sample_plan: Path,
    *,
    artifacts: Path | None = None,
    docker_root: Path,
    probe: Path,
    cuda_include: Path,
    sources: TaskSources | None = None,
    window: Window | None = None,
    approved_config: Path | None = None,
) -> dict[str, Any]:
    cuda_include = cuda_include_path(cuda_include)
    ptxas = cuda_ptxas_path(cuda_include)
    if window is not None and (sources is None or approved_config is None):
        raise ValueError("V2 requires the explicit owner input and approved config")
    samples = _load_samples(sample_plan) if window is None else None
    sources = sources or _legacy_sources(artifacts or ARTIFACTS, docker_root)
    artifacts = sources.recipe_root
    base_python = sources.base_env
    target_python = sources.target_env
    config = approved_config if window is not None else docker_root / "configs/native_a2d_one_step/config.json"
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

    norm_stats = artifacts / "data/agibot-world/AgiBotWorldLerobot/agibot_a2d_norm_stats.json"
    fast_tokenizer = artifacts / "ckpt/physical-intelligence/fast"
    v2_evidence = None
    plan_inputs = {}
    if window is None:
        config_value = _validate_config(
            config, checkpoint=sources.checkpoint, dataset=sources.dataset,
            tokenizer=sources.tokenizer, fast_tokenizer=fast_tokenizer, norm_stats=norm_stats,
        )
    else:
        approved_bytes, config_value = read_v2_config(config, sources, window.steps)
        observed = provenance(config, approved_bytes, v2_inputs(sources))
        plan_bytes = sample_plan.read_bytes()
        samples = _load_v2_plan(plan_bytes, window.steps, observed)
        plan_inputs = observed["inputs"]
        v2_evidence = {"approved-config.json": approved_bytes, "sample-plan.json": plan_bytes}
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
    if window is not None and (
        fingerprint(staged_fast) != plan_inputs["fast_tokenizer"]["sha256"]
        or fingerprint(staged_norm) != plan_inputs["norm_stats"]["sha256"]
    ):
        raise ValueError("staged FAST or norm stats do not match V2 sample plan provenance")
    # The native config must consume the immutable staged copies, not mutable
    # artifact paths that Preflight would otherwise never fingerprint.
    config_value = json.loads(json.dumps(config_value))
    transform = config_value["dataloaders"]["train"]["transform"]
    norm_paths = transform["norm_cfg"].get("norm_stats_path")
    for key in norm_paths:
        norm_paths[key] = str(staged_norm)
    transform["prompt_cfg"]["fast_tokenizer_path"] = str(staged_fast)
    stage_root, staged_probe, staged_config = _stage_probe_package(
        probe, docker_root, config_value, v2_evidence=v2_evidence,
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
        "config": _binding(staged_config, "native_a2d_one_step-bound", digest=False),
        "probe": _binding(staged_probe, "native-giga07-probe-bound", digest=False),
    }
    # Keep the official native script separate from the collector.  The probe
    # receives exactly --config/--entrypoint/--output and invokes this script.
    entrypoint = by_name["giga-brain-0"] / "scripts/train.py"
    task = {
        "schema_version": "1",
        "task_id": "giga-brain07-train",
        "model": "giga-brain0.7",
        "scope": "train",
        "evidence_kind": "official_base",
        "base_paths": [_binding(path, digest=False) for path in sources.base_paths] + [
            _binding(artifacts / "envs/gb0_shims", digest=False),
            _binding(asset_bundle, "native-giga07-bound-assets"),
            _binding(stage_root, "bound-probe-root"),
        ],
        "transplant_path": str(sources.transplant_path),
        "landing_dir": sources.landing_dir,
        "write_paths": [sources.landing_dir, "WORK_LOG.md"],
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
                "PATH": f"{base_python.parent}:/usr/bin:/bin:/usr/sbin",
                "CPATH": str(cuda_include),
                "TRITON_PTXAS_PATH": str(ptxas),
                "PYTHONPATH": os.pathsep.join(str(path) for path in (
                    artifacts / "envs/gb0_shims",
                    *sources.base_paths,
                    stage_root,
                )),
                "CUDA_VISIBLE_DEVICES": "0",
                "TOKENIZERS_PARALLELISM": "false",
            },
            "timeout_seconds": 3600,
            "artifacts": ["checkpoint.json"],
        },
        "target_launch": {
            "status": "pending_candidate",
            "framework": "LoongForge",
            "entrypoint_constraint": "Bind an owner-reviewed native LoongForge training entrypoint inside the immutable candidate. Use this contract's training and asset semantics. Runtime must reject an entrypoint or effective configuration replacement.",
            "bind_before": "formal_acceptance",
        },
        "training": {
            "seed": 6666,
            "precision": "fp32",
            "micro_batch_size": 1,
            "world_size": 1,
            "gradient_accumulation_steps": 1,
            "optimizer": {
                "name": "AdamW",
                "config": {"betas": [0.9, 0.95], "lr": 2.5e-5, "eps": 1e-8, "weight_decay": 1e-10},
            },
            "scheduler": {
                "name": "WarmupCosineScheduler",
                "config": {"warmup_steps": 10, "decay_steps": 300, "end_value": 0.1},
            },
            "step_unit": "global_optimizer_step",
            "start_step": 0,
            "steps": 1,
            "gradient_capture": ["post_sync_pre_clip"],
            "lr_capture": "before_optimizer_step",
            "sample_ids_by_rank": samples,
        },
        "comparison": {"mode": "deterministic", "base_repetitions": 2, "rule": {"kind": "fp32_bits"}},
        "budget": {
            "gpus": 1,
            "min_free_memory_mib": 81920,
            "max_base_runs": 2,
            "max_gpu_hours": 2,
            "max_wall_seconds": 7200,
            "max_repair_rounds": 1,
        },
    }
    if window is not None:
        task["schema_version"] = "2"
        task["budget"]["max_base_runs"] = MAX_BASE_RUNS
        task["assets"]["config"]["version"] = "native_a2d_v2-bound"
        task["assets"]["approved_config"] = {**observed["config"], "version": "native_a2d_v2-approved"}
        task["assets"]["fast_tokenizer"] = _binding(staged_fast, "native-a2d-bound-fast")
        task["assets"]["norm_stats"] = _binding(staged_norm, "native-a2d-bound-norm")
        task["base_paths"][:len(sources.base_paths) + 1] = [
            {**plan_inputs[name], "version": source_revisions.get(name, "docker-stage-unversioned")}
            for name in (*(path.name for path in sources.base_paths), "shims")
        ]
        for name in ("dataset", "tokenizer"):
            task["assets"][name]["sha256"] = plan_inputs[name]["sha256"]
        task["training"]["steps"] = window.steps
        del task["training"]["gradient_capture"], task["training"]["lr_capture"]
        task["metrics"] = {"total_loss": {"required": True, "semantics": (
            "Unrounded synchronized scalar passed to native backward for every completed "
            "optimizer step on every rank"
        )}}
        task["comparison"] = {
            "base_repetitions": window.base_repetitions,
            "target_repetitions": window.target_repetitions,
            "rule": {"kind": "absolute_difference", "metric": "total_loss", "atol": 0.01, "inclusive": False},
        }
        task["base_launch"]["artifacts"].append("native-observation.json")
    validate(task)
    return task


def _infer_docker_root(sources: TaskSources) -> Path:
    roots: set[Path] = set()
    for executable in (sources.base_env, sources.target_env):
        parents = executable.parents
        if len(parents) >= 4 and parents[2].name == "envs":
            roots.add(parents[3])
    if len(roots) != 1:
        raise ValueError(
            "cannot infer one Docker staging root from base_env/target_env; "
            "pass --docker-root"
        )
    return next(iter(roots))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, help="strict ten-key V3.1 owner input")
    parser.add_argument("--sample-plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--artifacts-root", type=Path)
    parser.add_argument("--docker-root", type=Path)
    parser.add_argument("--probe", type=Path, default=PROBE)
    parser.add_argument("--cuda-include", type=Path, default=CUDA_INCLUDE, help="CUDA toolkit include directory with cuda.h")
    parser.add_argument("--force", action="store_true", help="replace an existing generated task")
    parser.add_argument("--schema-version", choices=("1", "2"), default="1")
    parser.add_argument("--config", type=Path, help="approved native config JSON (V2 only)")
    parser.add_argument("--steps", type=int, help="number of optimizer steps starting at zero (V2 only)")
    parser.add_argument("--base-repetitions", type=int, help="approved BASE run count (V2 only)")
    parser.add_argument("--target-repetitions", type=int, help="approved TARGET run count (V2 only)")
    args = parser.parse_args(argv)
    try:
        v2_options = (args.config, args.steps, args.base_repetitions, args.target_repetitions)
        window = None
        if args.schema_version == "2":
            if any(value is None for value in (*v2_options, args.task, args.docker_root)) or args.force:
                raise ValueError("V2 requires --task, --config, --docker-root, --steps, --base-repetitions, "
                                 "and --target-repetitions and does not allow --force")
            window = Window(args.steps, args.base_repetitions, args.target_repetitions)
        elif any(value is not None for value in v2_options):
            raise ValueError("--config and window options require --schema-version 2")
        sources = load_task_input(args.task) if args.task else None
        if sources:
            artifacts = sources.recipe_root
            if args.artifacts_root is not None and not _same_lexical_path(
                args.artifacts_root, artifacts
            ):
                raise ValueError(
                    "--artifacts-root conflicts with V3.1 base_paths: "
                    f"{args.artifacts_root} != {artifacts}"
                )
            docker_root = args.docker_root or _infer_docker_root(sources)
            protected = [
                args.sample_plan,
                TEMPLATE_PATH,
                FSDP2_LAUNCHER,
                args.probe,
                args.task,
                *sources.base_paths,
                sources.base_env,
                sources.target_env,
                sources.tokenizer,
                sources.checkpoint,
                sources.dataset,
                sources.transplant_path,
                artifacts / "envs/gb0_shims",
                artifacts / "ckpt/physical-intelligence/fast",
                artifacts / "data/agibot-world/AgiBotWorldLerobot"
                / "agibot_a2d_norm_stats.json",
                docker_root / "configs",
                docker_root / "envs",
                docker_root / "manifests",
                docker_root / "task",
                docker_root / "task-stages",
                docker_root / "asset-stages",
                docker_root / "configs/native_a2d_one_step/config.json",
            ]
        else:
            artifacts = args.artifacts_root or ARTIFACTS
            docker_root = args.docker_root or DOCKER_ROOT
            protected = [
                args.sample_plan,
                TEMPLATE_PATH,
                FSDP2_LAUNCHER,
                artifacts,
                docker_root / "configs",
                docker_root / "envs",
                docker_root / "manifests",
                docker_root / "target",
                docker_root / "task",
                docker_root / "task-stages",
                docker_root / "asset-stages",
                args.probe,
                docker_root / "configs/native_a2d_one_step/config.json",
            ]
        cuda_include = cuda_include_path(args.cuda_include)
        if window is not None:
            if docker_root.exists() or docker_root.is_symlink():
                raise ValueError(f"V2 --docker-root must be a fresh staging directory: {docker_root}")
            v2_protected = [args.config, artifacts, PROJECT_ROOT, args.task, args.sample_plan,
                            sources.transplant_path, sources.base_env.parent.parent,
                            sources.target_env.parent.parent, *v2_inputs(sources).values(),
                            sources.checkpoint, args.probe, cuda_include, cuda_ptxas_path(cuda_include)]
            if any(overlaps(docker_root.resolve(), path.resolve()) for path in v2_protected):
                raise ValueError(f"V2 stage overlaps an immutable input: {docker_root}")
            protected.extend([*v2_protected, docker_root])
            if any(overlaps(args.output.resolve(), path.resolve()) for path in protected):
                raise ValueError(f"output overlaps an immutable input: {args.output}")
        if any(_overlaps(args.output, path) for path in [*protected, cuda_include, cuda_ptxas_path(cuda_include)]):
            raise ValueError(f"output overlaps an immutable input: {args.output}")
        if (args.output.exists() or (window is not None and args.output.is_symlink())) and not args.force:
            raise ValueError(f"output already exists (use --force to replace): {args.output}")
        task = build_task(
            args.sample_plan,
            artifacts=artifacts,
            docker_root=docker_root,
            probe=args.probe,
            cuda_include=cuda_include,
            sources=sources,
            window=window,
            approved_config=args.config,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        text = yaml.safe_dump(task, sort_keys=False)
        if window is None:
            args.output.write_text(text)
        else:
            with args.output.open("x", encoding="utf-8") as output:
                output.write(text)
        result = {
            "status": "BOUND_TASK_WRITTEN",
            "task": str(args.output.resolve()),
            "sample_plan": str(args.sample_plan.resolve()),
            "scope": task["scope"],
        }
        if args.task:
            result["input_task"] = str(args.task)
        print(json.dumps(result))
        return 0
    except (OSError, RuntimeError, ValueError, TaskError, subprocess.SubprocessError) as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
