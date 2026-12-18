"""Read-only source inspection for agent-first model onboarding."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path

import yaml

from goal import GoalError, SCHEMA_VERSION
from goal.common import (
    absolute_path,
    lexical_path,
    load_mapping,
    output_path,
    publish,
    read_template,
    require,
    sha256_file,
    string,
)
from task import SCHEMA_VERSION as TASK_SCHEMA_VERSION, TaskError
from task.preflight import fingerprint, observe_environment
from task.schema import canonical


INPUT_FIELDS = {
    "model", "base_paths", "transplant_path", "ckpt", "datasets", "tokenizer",
    "base_env", "target_env", "landing_dir", "scope", "gpu_count", "gpus",
    "agent_model", "training_config", "config", "training", "budget", "write_paths",
    "task_id", "evidence_kind", "placement",
}
SUPPORTED_SCOPES = {"train", "training"}
CONFIG_SUFFIXES = {".yaml", ".yml", ".json", ".toml"}
ENTRY_SUFFIXES = {".py", ".sh", ".bash"}
SKIP_DIRECTORIES = {
    ".git", ".hg", ".svn", ".venv", "venv", "__pycache__", "node_modules",
    "site-packages", ".mypy_cache", ".pytest_cache", ".ruff_cache",
}
SKIP_DIRECTORY_NAMES = {"checkpoints", "checkpoint", "logs", "runs", "outputs"}
ENTRY_NAMES = {
    "train", "finetune", "pretrain", "pretrainer", "trainer", "training",
    "main", "run", "launch", "run_train", "train_model",
}
CONFIG_TOKENS = (
    "train", "finetune", "finetuning", "recipe", "config", "deepspeed", "fsdp",
    "accelerate", "launch", "task",
)
MAX_SCAN_FILES = 20_000
MAX_SCAN_DEPTH = 12
MAX_READ_BYTES = 512 * 1024


def _question(question_id: str, field: str, blocking: bool, prompt: str, evidence=None):
    item = {"id": question_id, "field": field, "blocking": blocking, "prompt": prompt}
    if evidence is not None:
        item["evidence"] = evidence
    return item


def _checked_binding(value, name: str, origin: Path, *, directory: bool):
    path = absolute_path(value, origin, name)
    require(not path.is_symlink(), f"{name} must not be a symlink: {path}")
    require(path.is_dir() if directory else (path.is_file() or path.is_dir()),
            f"{name} has the wrong file type: {path}")
    try:
        digest = fingerprint(path)
    except (TaskError, OSError) as exc:
        raise GoalError(f"cannot fingerprint {name} {path}: {exc}") from exc
    return {
        "path": str(path),
        "kind": "directory" if path.is_dir() else "file",
        "version": f"sha256:{digest}",
        "sha256": digest,
    }


def _environment(value, name: str, origin: Path):
    executable = lexical_path(value, origin, name)
    require(executable.is_file(), f"{name} must name a Python executable: {executable}")
    try:
        observed = observe_environment(executable, name)
    except (TaskError, OSError) as exc:
        raise GoalError(f"cannot inspect {name} {executable}: {exc}") from exc
    runtime = observed["observed"]
    return {
        "python": str(executable),
        "python_version": runtime["version"],
        "runtime_version": runtime["runtime_version"],
        "prefix": runtime["prefix"],
        "base_prefix": runtime["base_prefix"],
        "executable_sha256": observed["executable_sha256"],
        "resolved_executable": observed["resolved_executable"],
    }


def _read_text(path: Path) -> str | None:
    try:
        if path.stat().st_size > MAX_READ_BYTES:
            return None
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return None


def _python_signals(path: Path, content: str):
    signals = set()
    try:
        tree = ast.parse(content, filename=str(path))
    except (SyntaxError, ValueError):
        tree = None
    if tree is not None:
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                name = node.name.casefold()
                if name in {"main", "train", "run", "fit"} or "train" in name:
                    signals.add(f"def {node.name}")
            elif isinstance(node, ast.ClassDef):
                name = node.name.casefold()
                if "trainer" in name or "dataset" in name or "config" in name:
                    signals.add(f"class {node.name}")
    lower = content.casefold()
    for token in ("argumentparser", "torchrun", "deepspeed", "fsdp", "optimizer",
                  "scheduler", "dataloader", "modeladapter_contract"):
        if token in lower:
            signals.add(token)
    return sorted(signals)[:16]


def _structured_keys(path: Path, content: str):
    try:
        if path.suffix.casefold() == ".json":
            value = json.loads(content)
        elif path.suffix.casefold() in {".yaml", ".yml"}:
            value = yaml.safe_load(content)
        elif path.suffix.casefold() == ".toml":
            try:
                import tomllib
            except ModuleNotFoundError:
                return [], None
            value = tomllib.loads(content)
        else:
            return [], None
    except (ValueError, TypeError, yaml.YAMLError) as exc:
        return [], str(exc)
    if not isinstance(value, dict):
        return [], None
    return sorted(str(key) for key in value)[:30], None


def _candidate(path: Path, root: Path, role: str):
    stem = path.stem.casefold()
    name = path.name.casefold()
    suffix = path.suffix.casefold()
    content = _read_text(path)
    score = 0
    kind = None
    signals = []
    structured_keys = []
    parse_error = None

    if suffix in ENTRY_SUFFIXES and (stem in ENTRY_NAMES or "train" in stem or
                                      "finetune" in stem or "pretrain" in stem):
        kind = "training_entry"
        score = 100 if stem in {"train", "finetune", "pretrain", "run_train"} else 60
        if name in {"main.py", "run.py", "launch.py"}:
            score += 5
        if path.parent.name in {"scripts", "tools", "bin"}:
            score += 5
        if content is not None:
            if suffix == ".py":
                signals = _python_signals(path, content)
            else:
                lower = content.casefold()
                signals = sorted(token for token in ("torchrun", "train", "deepspeed", "fsdp")
                                 if token in lower)
    elif suffix in CONFIG_SUFFIXES:
        lowered_parts = [part.casefold() for part in path.relative_to(root).parts]
        if any(token in name for token in CONFIG_TOKENS) or any(
                token in {"configs", "conf", "recipes", "examples"} for token in lowered_parts[:-1]):
            kind = "training_config"
            score = 90 if "train" in name or "recipe" in name else 55
            if content is not None:
                structured_keys, parse_error = _structured_keys(path, content)
    if kind is None:
        return None
    return {
        "path": str(path),
        "root": str(root),
        "role": role,
        "kind": kind,
        "score": score,
        "signals": signals,
        "top_level_keys": structured_keys,
        "parse_error": parse_error,
    }


def _discover(roots: list[tuple[Path, str]], explicit_configs: list[Path]):
    candidates = []
    truncated = []
    scanned = 0
    for root, role in roots:
        root_depth = len(root.parts)
        for current_raw, dirs, files in os.walk(root, followlinks=False):
            current = Path(current_raw)
            depth = len(current.parts) - root_depth
            dirs[:] = sorted(
                name for name in dirs
                if name.casefold() not in SKIP_DIRECTORIES
                and name.casefold() not in SKIP_DIRECTORY_NAMES
                and depth < MAX_SCAN_DEPTH
            )
            for name in sorted(files):
                scanned += 1
                if scanned > MAX_SCAN_FILES:
                    truncated.append(str(root))
                    break
                path = current / name
                if path.is_symlink() or not path.is_file():
                    continue
                try:
                    item = _candidate(path, root, role)
                except OSError:
                    continue
                if item is not None:
                    candidates.append(item)
            if scanned > MAX_SCAN_FILES:
                break

    by_path = {item["path"]: item for item in candidates}
    for path in explicit_configs:
        item = by_path.get(str(path))
        if item is None:
            content = _read_text(path)
            keys, error = ([], None)
            if content is not None:
                keys, error = _structured_keys(path, content)
            item = {
                "path": str(path),
                "root": str(path.parent),
                "role": "owner_input",
                "kind": "training_config",
                "score": 120,
                "signals": ["explicitly supplied"],
                "top_level_keys": keys,
                "parse_error": error,
            }
            by_path[item["path"]] = item
        else:
            item["score"] = max(item["score"], 120)
            if "explicitly supplied" not in item["signals"]:
                item["signals"].append("explicitly supplied")

    entries = sorted((item for item in by_path.values() if item["kind"] == "training_entry"),
                     key=lambda item: (-item["score"], item["path"]))[:80]
    configs = sorted((item for item in by_path.values() if item["kind"] == "training_config"),
                     key=lambda item: (-item["score"], item["path"]))[:80]
    return entries, configs, sorted(set(truncated))


def _asset_key(index: int, total: int) -> str:
    return "dataset" if total == 1 else f"dataset_{index + 1}"


def _analysis_template(input_facts, assets, environments, entries, configs):
    top_entry = entries[0]["path"] if len(entries) == 1 else None
    cwd = None
    if top_entry:
        cwd = str(Path(top_entry).parent)
    config_asset = next((path for path in input_facts["config_paths"] if path), None)
    analysis_assets = {
        key: {
            "path": binding["path"],
            "version": binding.get("version"),
            "sha256": binding.get("sha256"),
        }
        for key, binding in assets.items()
    }
    if config_asset:
        analysis_assets["config"] = {"path": config_asset, "version": None}
    scope = input_facts["scope"] if input_facts["scope"] in SUPPORTED_SCOPES else "train"
    return {
        "schema_version": "1",
        "task": {
            "schema_version": TASK_SCHEMA_VERSION,
            "task_id": input_facts.get("task_id"),
            "model": input_facts.get("model"),
            "scope": scope,
            "evidence_kind": input_facts.get("evidence_kind"),
            "landing_dir": input_facts.get("landing_dir"),
            "write_paths": input_facts.get("write_paths"),
            "base_env": {
                "python": environments.get("base_env", {}).get("python"),
                "version": None,
                "manifest": {"path": None, "version": None},
            },
            "target_env": {
                "python": environments.get("target_env", {}).get("python"),
                "version": None,
                "manifest": {"path": None, "version": None},
            },
            "assets": analysis_assets,
            "base_launch": {
                "entrypoint": top_entry,
                "cwd": cwd,
                "args": None,
                "env": {},
                "timeout_seconds": None,
                "artifacts": [],
            },
            "target_launch": {
                "status": "pending_candidate",
                "framework": None,
                "entrypoint_constraint": (
                    "Bind an owner-reviewed native entrypoint inside the immutable TARGET candidate"
                ),
                "bind_before": "formal_acceptance",
            },
            "training": input_facts.get("training"),
            "metrics": {},
            "comparison": None,
            "budget": input_facts.get("budget"),
        },
        "answers": {},
        "approvals": {"budget": False, "contract": False},
    }


def inspect(input_path: Path, output: Path):
    try:
        source = input_path.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise GoalError(f"input YAML is missing or invalid: {input_path}: {exc}") from exc
    require(source.is_file(), f"input must be a YAML file: {source}")
    value = load_mapping(source, "basic model input")
    unknown = set(value) - INPUT_FIELDS
    require(not unknown, f"basic model input has unknown fields: {', '.join(sorted(unknown))}")
    origin = source.parent

    gpus = value.get("gpus", value.get("gpu_count"))
    if "gpus" in value and "gpu_count" in value and value["gpus"] != value["gpu_count"]:
        raise GoalError("gpus and gpu_count disagree")
    if gpus is not None:
        require(type(gpus) is int and gpus >= 0, "gpus must be a non-negative integer")
    if "training_config" in value and "config" in value and value["training_config"] != value["config"]:
        raise GoalError("training_config and config disagree")

    scope = value.get("scope", "train")
    string(scope, "scope")
    questions = []
    facts = {
        "schema_version": SCHEMA_VERSION,
        "kind": "model_adapter_inspection",
        "read_only": True,
        "input": {"path": str(source), "sha256": sha256_file(source)},
        "model": None,
        "scope": scope,
        "task_id": value.get("task_id"),
        "evidence_kind": value.get("evidence_kind"),
        "base_paths": [],
        "transplant_path": None,
        "ckpt": None,
        "datasets": [],
        "tokenizer": None,
        "environments": {},
        "training_entries": [],
        "training_configs": [],
        "owner_inputs": {
            "gpus": gpus,
            "agent_model": value.get("agent_model"),
            "training": value.get("training"),
            "budget": value.get("budget"),
            "training_config": value.get("training_config", value.get("config")),
            "landing_dir": value.get("landing_dir"),
            "write_paths": value.get("write_paths"),
            "placement": value.get("placement"),
        },
    }

    writes = value.get("write_paths")
    if not isinstance(writes, list) or not writes or not all(isinstance(p, str) and p.strip() for p in writes):
        questions.append(_question("missing_write_paths", "write_paths", True,
                                   "Provide the authorized TARGET paths in the owner input and repeat inspection."))
    if value.get("model") is None:
        questions.append(_question("missing_model", "model", True, "Provide the model identity."))
    else:
        facts["model"] = string(value["model"], "model")

    if scope not in SUPPORTED_SCOPES:
        questions.append(_question(
            "unsupported_scope", "scope", True,
            f"The current Task schema supports train/training, not {scope!r}. "
            "Choose train or stop until the requested scope is implemented.",
        ))

    raw_bases = value.get("base_paths")
    if raw_bases is None:
        questions.append(_question(
            "missing_base_paths", "base_paths", True,
            "Provide one or more existing BASE source directories.",
        ))
    elif not isinstance(raw_bases, list) or not raw_bases:
        raise GoalError("base_paths must be a nonempty list of directory paths")
    else:
        for index, raw in enumerate(raw_bases):
            try:
                facts["base_paths"].append(
                    _checked_binding(raw, f"base_paths[{index}]", origin, directory=True))
            except GoalError as exc:
                questions.append(_question(
                    f"invalid_base_path_{index}", f"base_paths[{index}]", True, str(exc)))

    for key, label, prompt in (
        ("transplant_path", "transplant_path", "Provide the existing TARGET source directory."),
        ("ckpt", "ckpt", "Provide the checkpoint path."),
        ("datasets", "datasets", "Provide at least one dataset path."),
    ):
        if value.get(key) is None:
            questions.append(_question(f"missing_{key}", key, True, prompt))

    if value.get("transplant_path") is not None:
        try:
            transplant = absolute_path(value["transplant_path"], origin, "transplant_path")
            require(transplant.is_dir() and not transplant.is_symlink(),
                    f"transplant_path must be a directory and not a symlink: {transplant}")
            facts["transplant_path"] = str(transplant)
        except GoalError as exc:
            questions.append(_question("invalid_transplant_path", "transplant_path", True, str(exc)))
    else:
        transplant = None

    if value.get("ckpt") is not None:
        try:
            facts["ckpt"] = _checked_binding(value["ckpt"], "ckpt", origin, directory=False)
        except GoalError as exc:
            questions.append(_question("invalid_ckpt", "ckpt", True, str(exc)))

    dataset_values = value.get("datasets")
    if dataset_values is not None:
        if isinstance(dataset_values, (str, Path)):
            dataset_values = [dataset_values]
        if not isinstance(dataset_values, list) or not dataset_values:
            raise GoalError("datasets must be a path or nonempty list of paths")
        for index, raw in enumerate(dataset_values):
            try:
                facts["datasets"].append(_checked_binding(
                    raw, f"datasets[{index}]", origin, directory=False))
            except GoalError as exc:
                questions.append(_question(
                    f"invalid_dataset_{index}", f"datasets[{index}]", True, str(exc)))

    if value.get("tokenizer") is not None:
        try:
            facts["tokenizer"] = _checked_binding(value["tokenizer"], "tokenizer", origin,
                                                  directory=False)
        except GoalError as exc:
            questions.append(_question("invalid_tokenizer", "tokenizer", True, str(exc)))
    else:
        questions.append(_question(
            "missing_tokenizer", "tokenizer", False,
            "Tokenizer was not supplied. Provide it if the model's native entrypoint requires one.",
        ))

    for key in ("base_env", "target_env"):
        if value.get(key) is None:
            questions.append(_question(
                f"missing_{key}", key, True,
                f"Provide the Python executable for {key}.",
            ))
            continue
        try:
            facts["environments"][key] = _environment(value[key], key, origin)
        except GoalError as exc:
            questions.append(_question(f"invalid_{key}", key, True, str(exc)))
    facts["base_env"] = facts["environments"].get("base_env")
    facts["target_env"] = facts["environments"].get("target_env")

    explicit_config = value.get("training_config", value.get("config"))
    config_paths = []
    if explicit_config is not None:
        try:
            config_paths.append(absolute_path(explicit_config, origin, "training_config"))
        except GoalError as exc:
            questions.append(_question("invalid_training_config", "training_config", True, str(exc)))

    scan_roots = [(Path(item["path"]), "base") for item in facts["base_paths"]]
    if facts["transplant_path"]:
        scan_roots.append((Path(facts["transplant_path"]), "target"))
    entries, configs, truncated = _discover(scan_roots, config_paths)
    facts["training_entries"] = entries
    facts["training_configs"] = configs
    facts["scan"] = {
        "roots": [{"path": str(root), "role": role} for root, role in scan_roots],
        "truncated_roots": truncated,
        "max_files": MAX_SCAN_FILES,
        "max_depth": MAX_SCAN_DEPTH,
    }
    if truncated:
        questions.append(_question(
            "source_scan_truncated", "training_entries", True,
            "Source discovery reached its file limit. Narrow base_paths or identify the exact entry/config.",
            {"roots": truncated},
        ))

    high_confidence = [item for item in entries if item["score"] >= 60]
    if not entries:
        questions.append(_question(
            "missing_training_entry", "training_entries", True,
            "No likely training entry was found. Identify the real native entrypoint in analysis.",
        ))
    elif len(high_confidence) > 1:
        questions.append(_question(
            "select_training_entry", "training_entries", True,
            "Several training-entry candidates were found. Select and justify the real entry.",
            {"candidates": [item["path"] for item in high_confidence[:12]]},
        ))
    if not configs:
        questions.append(_question(
            "missing_training_config", "training_configs", False,
            "No training configuration candidate was found. Record the native training semantics in analysis.",
        ))
    elif len(configs) > 1:
        questions.append(_question(
            "select_training_config", "training_configs", True,
            "Several configuration candidates were found. Select the configuration or record equivalent semantics.",
            {"candidates": [item["path"] for item in configs[:12]]},
        ))

    assets = {}
    if facts["ckpt"]:
        assets["checkpoint"] = dict(facts["ckpt"])
    total = len(facts["datasets"])
    for index, binding in enumerate(facts["datasets"]):
        assets[_asset_key(index, total)] = dict(binding)
    if facts["tokenizer"]:
        assets["tokenizer"] = dict(facts["tokenizer"])

    input_facts = {
        "model": facts["model"],
        "scope": scope,
        "task_id": value.get("task_id"),
        "evidence_kind": value.get("evidence_kind"),
        "landing_dir": value.get("landing_dir"),
        "write_paths": value.get("write_paths"),
        "training": value.get("training"),
        "budget": value.get("budget"),
        "config_paths": [str(path) for path in config_paths],
    }
    analysis = _analysis_template(input_facts, assets, facts["environments"], entries, configs)

    facts["questions"] = questions
    facts["blocking_questions"] = sum(1 for item in questions if item["blocking"])
    facts["status"] = "NEEDS_INPUT" if facts["blocking_questions"] else "READY_FOR_ANALYSIS"
    facts["analysis_template"] = "analysis.template.yaml"
    facts["brief"] = "FORMULATOR_BRIEF.md"

    input_paths = [source, *[Path(item["path"]) for item in facts["base_paths"]]]
    if facts["transplant_path"]:
        input_paths.append(Path(facts["transplant_path"]))
    for binding in [facts["ckpt"], facts["tokenizer"], *facts["datasets"]]:
        if binding:
            input_paths.append(Path(binding["path"]))
    input_paths.extend(config_paths)
    for environment in facts["environments"].values():
        input_paths.append(Path(environment["python"]).parent)
    destination = output_path(output, input_paths)
    files = {
        "inspection.json": canonical(facts),
        "questions.yaml": yaml.safe_dump(questions, sort_keys=False, allow_unicode=True).encode(),
        "analysis.template.yaml": yaml.safe_dump(
            analysis, sort_keys=False, allow_unicode=True).encode(),
        "FORMULATOR_BRIEF.md": read_template("FORMULATOR_BRIEF.md"),
    }
    publish(destination, files)
    return {
        "status": facts["status"],
        "model": facts["model"],
        "output": str(destination),
        "questions": len(questions),
        "blocking_questions": facts["blocking_questions"],
    }
