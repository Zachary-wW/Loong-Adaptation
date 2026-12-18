"""Compose inspected facts and reviewed analysis into the existing Task schema."""

from __future__ import annotations

import copy
import json
import os
import re
from pathlib import Path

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
from task.schema import canonical, digest, validate


ANALYSIS_FIELDS = {"schema_version", "task", "answers", "approvals", "notes"}
TASK_FIELDS = {
    "schema_version", "task_id", "model", "scope", "evidence_kind", "base_paths",
    "transplant_path", "landing_dir", "write_paths", "base_env", "target_env",
    "assets", "base_launch", "target_launch", "training", "metrics", "comparison",
    "budget",
}
ENV_FIELDS = {"python", "python_version", "version", "manifest"}
BINDING_FIELDS = {"path", "version", "sha256"}
def _inspection_file(value: Path) -> Path:
    try:
        path = value.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise GoalError(f"inspection is missing or invalid: {value}: {exc}") from exc
    if path.is_dir():
        path = path / "inspection.json"
    require(path.is_file(), f"inspection.json is missing: {path}")
    return path


def _checked_fingerprint(path: Path, expected: str, name: str) -> None:
    require(path.is_absolute(), f"inspected {name} path is not absolute: {path}")
    try:
        actual = fingerprint(path)
    except (TaskError, OSError) as exc:
        raise GoalError(f"inspected {name} cannot be revalidated: {path}: {exc}") from exc
    require(actual == expected, f"inspected {name} changed since inspection: {path}")


def _revalidate_inspection(inspection: dict) -> list[Path]:
    require(inspection.get("schema_version") == SCHEMA_VERSION,
            f"unsupported inspection schema_version: {inspection.get('schema_version')!r}")
    require(inspection.get("kind") == "model_adapter_inspection",
            "expected a Loong-Adaptation inspection artifact")
    source = inspection.get("input")
    require(isinstance(source, dict), "inspection.input is missing")
    source_path = absolute_path(source.get("path"), Path("/"), "inspection.input.path")
    require(sha256_file(source_path) == source.get("sha256"),
            f"basic model input changed since inspection: {source_path}")
    original = load_mapping(source_path, "basic model input")
    owner = inspection.get("owner_inputs")
    require(isinstance(owner, dict), "missing inspected owner inputs")
    for field in ("landing_dir", "write_paths", "placement"):
        require(owner.get(field) == original.get(field),
                f"inspected {field} differs from the owner input")
    if original.get("transplant_path"):
        target = absolute_path(original["transplant_path"], source_path.parent, "transplant_path")
        require(str(target) == inspection.get("transplant_path"),
                "inspected transplant_path differs from the owner input")
    inputs = [source_path]

    bases = inspection.get("base_paths")
    require(isinstance(bases, list) and bases, "inspection cannot formulate: base_paths is missing")
    for index, binding in enumerate(bases):
        require(isinstance(binding, dict), f"inspection.base_paths[{index}] is invalid")
        path = absolute_path(binding.get("path"), Path("/"), f"base_paths[{index}]")
        require(path.is_dir(), f"inspected base path is not a directory: {path}")
        _checked_fingerprint(path, binding.get("sha256"), f"base_paths[{index}]")
        inputs.append(path)

    transplant = inspection.get("transplant_path")
    require(isinstance(transplant, str) and transplant,
            "inspection cannot formulate: transplant_path is missing")
    transplant_path = Path(transplant)
    require(transplant_path.is_absolute() and transplant_path.is_dir()
            and not transplant_path.is_symlink(),
            f"inspected transplant_path is invalid: {transplant_path}")
    inputs.append(transplant_path)

    for key in ("ckpt", "tokenizer"):
        binding = inspection.get(key)
        if binding is not None:
            require(isinstance(binding, dict), f"inspection.{key} is invalid")
            path = absolute_path(binding.get("path"), Path("/"), key)
            _checked_fingerprint(path, binding.get("sha256"), key)
            inputs.append(path)
    datasets = inspection.get("datasets")
    require(isinstance(datasets, list), "inspection.datasets must be a list")
    for index, binding in enumerate(datasets):
        require(isinstance(binding, dict), f"inspection.datasets[{index}] is invalid")
        path = absolute_path(binding.get("path"), Path("/"), f"datasets[{index}]")
        _checked_fingerprint(path, binding.get("sha256"), f"datasets[{index}]")
        inputs.append(path)

    environments = inspection.get("environments")
    require(isinstance(environments, dict), "inspection.environments must be a mapping")
    for key, value in environments.items():
        require(isinstance(value, dict), f"inspection.environments.{key} is invalid")
        path = lexical_path(value.get("python"), Path("/"), f"{key}.python")
        require(path.is_file(), f"inspected {key}.python is not a file: {path}")
        try:
            observed = observe_environment(path, key)
        except (TaskError, OSError) as exc:
            raise GoalError(f"inspected {key}.python cannot be revalidated: {exc}") from exc
        runtime = observed["observed"]
        require(runtime["version"] == value.get("python_version"),
                f"inspected {key} Python version changed")
        require(observed["executable_sha256"] == value.get("executable_sha256"),
                f"inspected {key} executable changed")
        inputs.extend([path, path.parent])
    return inputs


def _derive_task_id(model: str) -> str:
    stem = re.sub(r"[^a-zA-Z0-9_.-]+", "-", model).strip("-.")
    stem = stem[:72].strip("-.") or "model"
    if not stem[0].isalnum():
        stem = "model-" + stem
    return stem[:79].rstrip("-.") + "-train"


def _normalize_binding(value, origin: Path, name: str):
    require(isinstance(value, dict), f"{name} must be a binding mapping")
    unknown = set(value) - BINDING_FIELDS
    require(not unknown, f"{name} has unknown fields: {', '.join(sorted(unknown))}")
    path = absolute_path(value.get("path"), origin, f"{name}.path")
    try:
        actual = fingerprint(path)
    except (TaskError, OSError) as exc:
        raise GoalError(f"cannot bind {name} {path}: {exc}") from exc
    supplied = value.get("sha256")
    if supplied is not None:
        require(isinstance(supplied, str) and re.fullmatch(r"[a-f0-9]{64}", supplied),
                f"{name}.sha256 must be 64 lowercase hexadecimal characters")
        require(supplied == actual, f"{name} digest does not match {path}")
    version = value.get("version")
    if version is None:
        version = f"sha256:{actual}"
    string(version, f"{name}.version")
    return {"path": str(path), "version": version, "sha256": actual}


def _inspected_binding(value, name: str) -> dict:
    require(isinstance(value, dict), f"inspected {name} is invalid")
    path = Path(value["path"])
    return {
        "path": str(path),
        "version": value.get("version") or f"sha256:{value['sha256']}",
        "sha256": value["sha256"],
    }


def _merge_assets(inspection: dict, analysis_assets, origin: Path):
    inspected = {}
    if inspection.get("ckpt") is not None:
        inspected["checkpoint"] = _inspected_binding(inspection["ckpt"], "ckpt")
    datasets = inspection.get("datasets") or []
    for index, binding in enumerate(datasets):
        key = "dataset" if len(datasets) == 1 else f"dataset_{index + 1}"
        inspected[key] = _inspected_binding(binding, key)
    if inspection.get("tokenizer") is not None:
        inspected["tokenizer"] = _inspected_binding(inspection["tokenizer"], "tokenizer")

    if analysis_assets is None:
        return inspected
    require(isinstance(analysis_assets, dict), "task.assets must be a mapping")
    result = {key: dict(value) for key, value in inspected.items()}
    for key, value in analysis_assets.items():
        string(key, "asset name")
        normalized = _normalize_binding(value, origin, f"assets.{key}")
        if key in inspected and (normalized["path"] != inspected[key]["path"] or
                                 normalized["sha256"] != inspected[key]["sha256"]):
            raise GoalError(
                f"analysis may not replace inspected asset {key}; "
                f"found {normalized['path']}")
        result[key] = normalized
    return result


def _normalize_environment(value, inspection: dict, key: str, origin: Path):
    require(isinstance(value, dict), f"task.{key} must be a mapping")
    unknown = set(value) - ENV_FIELDS
    require(not unknown, f"task.{key} has unknown fields: {', '.join(sorted(unknown))}")
    observed = inspection.get("environments", {}).get(key)
    if value.get("python") is None:
        require(observed is not None, f"task.{key}.python is required")
        python = Path(observed["python"])
    else:
        python = lexical_path(value["python"], origin, f"{key}.python")
    if observed is not None:
        require(str(python) == observed["python"],
                f"analysis may not replace inspected {key}.python: {python}")
    require(python.is_file(), f"{key}.python must be a file: {python}")
    try:
        runtime = observe_environment(python, key)
    except (TaskError, OSError) as exc:
        raise GoalError(f"cannot inspect {key}.python {python}: {exc}") from exc
    observed_value = runtime["observed"]
    python_version = observed_value["version"]
    if value.get("python_version") is not None:
        require(value["python_version"] == python_version,
                f"{key}.python_version does not match the executable")
    version = value.get("version")
    if version is None:
        version = f"python:{runtime['executable_sha256']}"
    string(version, f"{key}.version")
    manifest = _normalize_binding(value.get("manifest"), origin, f"{key}.manifest")
    return {
        "python": str(python),
        "python_version": python_version,
        "version": version,
        "manifest": manifest,
    }


def _normalize_launch(value, origin: Path):
    require(isinstance(value, dict), "task.base_launch must be a mapping")
    result = copy.deepcopy(value)
    result["entrypoint"] = str(absolute_path(result.get("entrypoint"), origin,
                                             "base_launch.entrypoint"))
    result["cwd"] = str(absolute_path(result.get("cwd"), origin, "base_launch.cwd"))
    require(Path(result["entrypoint"]).is_file(), "base_launch.entrypoint must be a file")
    require(Path(result["cwd"]).is_dir(), "base_launch.cwd must be a directory")
    env_value = result.get("env")
    require(isinstance(env_value, dict), "base_launch.env must be a mapping")
    if env_value.get("PYTHONPATH") is not None:
        entries = []
        for raw in string(env_value["PYTHONPATH"], "base_launch.env.PYTHONPATH").split(os.pathsep):
            require(raw, "base_launch.env.PYTHONPATH contains an empty entry")
            entries.append(str(absolute_path(raw, origin, "base_launch.env.PYTHONPATH entry")))
        env_value["PYTHONPATH"] = os.pathsep.join(entries)
    return result


def _answers(analysis: dict) -> dict:
    value = analysis.get("answers", {})
    require(isinstance(value, dict), "analysis.answers must be a mapping")
    for key, answer in value.items():
        string(key, "answer id")
        require(answer is not None and answer != "" and answer != [],
                f"answer for {key} is empty")
    return value


def _question_resolved(question: dict, answers: dict, task: dict) -> bool:
    question_id = question.get("id")
    if question_id in answers:
        return True
    if question_id == "missing_model":
        return bool(task.get("model"))
    if question_id == "missing_tokenizer":
        return "tokenizer" in task.get("assets", {})
    if question_id in {"missing_base_env", "missing_target_env"}:
        key = question_id.removeprefix("missing_")
        return isinstance(task.get(key), dict) and bool(task[key].get("python"))
    if question_id in {"missing_training_entry", "select_training_entry"}:
        entry = task.get("base_launch", {}).get("entrypoint")
        candidates = question.get("evidence", {}).get("candidates", [])
        return bool(entry) and (question_id == "missing_training_entry"
                                or not candidates or entry in candidates)
    if question_id == "select_training_config":
        args = task.get("base_launch", {}).get("args") or []
        return "config" in task.get("assets", {}) or any("{config}" in str(arg) for arg in args)
    return False


def _compose(inspection: dict, analysis: dict) -> tuple[dict, list[str]]:
    task_input = analysis.get("task")
    require(isinstance(task_input, dict), "analysis.task must be a mapping")
    unknown = set(task_input) - TASK_FIELDS
    require(not unknown, f"analysis.task has unknown fields: {', '.join(sorted(unknown))}")
    task = copy.deepcopy(task_input)
    origin_hint = analysis.get("_path")
    origin = Path(origin_hint) if origin_hint else Path.cwd()

    inspected_model = inspection.get("model")
    if inspected_model is not None:
        if task.get("model") is not None:
            require(task["model"] == inspected_model,
                    "analysis model disagrees with inspected model")
        task["model"] = inspected_model
    require(task.get("model"), "analysis must provide or preserve the model")
    task["model"] = string(task["model"], "model")

    task.setdefault("schema_version", TASK_SCHEMA_VERSION)
    if task.get("task_id") is None:
        task["task_id"] = _derive_task_id(task["model"])
    string(task["task_id"], "task_id")

    scope = task.get("scope", inspection.get("scope", "train"))
    require(scope in {"train", "training"},
            f"the current Task schema cannot formulate scope {scope!r}")
    task["scope"] = "train"

    inspected_bases = [
        _inspected_binding(item, f"base_paths[{index}]")
        for index, item in enumerate(inspection.get("base_paths") or [])
    ]
    require(inspected_bases, "inspection has no usable base_paths")
    if task.get("base_paths") is not None:
        supplied = task["base_paths"]
        require(isinstance(supplied, list) and len(supplied) == len(inspected_bases),
                "analysis base_paths do not match the inspection")
        for index, value in enumerate(supplied):
            require(isinstance(value, dict)
                    and not (set(value) - BINDING_FIELDS)
                    and value.get("path") == inspected_bases[index]["path"],
                    f"analysis may not replace inspected base_paths[{index}]")
            if value.get("sha256") is not None:
                require(value["sha256"] == inspected_bases[index]["sha256"],
                        f"analysis base_paths[{index}].sha256 does not match inspection")
    task["base_paths"] = inspected_bases

    transplant = inspection.get("transplant_path")
    require(isinstance(transplant, str) and transplant, "inspected transplant_path is missing")
    if task.get("transplant_path") is not None:
        require(task["transplant_path"] == transplant,
                "analysis may not replace inspected transplant_path")
    task["transplant_path"] = transplant

    owner_inputs = inspection.get("owner_inputs") or {}
    landing = task.get("landing_dir", owner_inputs.get("landing_dir"))
    string(landing, "landing_dir")
    task["landing_dir"] = landing
    writes = task.get("write_paths", owner_inputs.get("write_paths"))
    require(isinstance(writes, list) and writes, "analysis must provide write_paths")
    task["write_paths"] = writes

    task["assets"] = _merge_assets(inspection, task.get("assets"), origin)
    task["base_env"] = _normalize_environment(task.get("base_env"), inspection, "base_env", origin)
    task["target_env"] = _normalize_environment(task.get("target_env"), inspection, "target_env", origin)
    task["base_launch"] = _normalize_launch(task.get("base_launch"), origin)

    if owner_inputs.get("gpus") is not None:
        budget = task.get("budget")
        require(isinstance(budget, dict) and budget.get("gpus") == owner_inputs["gpus"],
                "analysis budget.gpus disagrees with the inspected gpu_count")
    if inspection.get("evidence_kind") is not None:
        require(task.get("evidence_kind") == inspection["evidence_kind"],
                "analysis evidence_kind disagrees with the inspected value")
    if owner_inputs.get("landing_dir") is not None:
        require(task["landing_dir"] == owner_inputs["landing_dir"],
                "analysis landing_dir disagrees with the inspected value")
    authorized = owner_inputs.get("write_paths")
    require(isinstance(authorized, list) and authorized and
            all(isinstance(path, str) for path in authorized + writes),
            "provide explicit owner write_paths and repeat inspection")
    require(len(set(authorized)) == len(authorized) and sorted(writes) == sorted(authorized),
            "analysis write_paths must exactly match inspected owner write_paths")
    task["write_paths"] = authorized
    if owner_inputs.get("placement") is not None:
        task["placement"] = owner_inputs["placement"]

    answers = _answers(analysis)
    unresolved = []
    for question in inspection.get("questions") or []:
        if question.get("blocking") and not _question_resolved(question, answers, task):
            unresolved.append(question.get("id"))
    if unresolved:
        raise GoalError(
            "blocking inspection questions remain unresolved: "
            + ", ".join(str(item) for item in unresolved)
            + "; fix the basic input and reinspect, or add explicit answers")

    try:
        validated = validate(task)
    except (TaskError, OSError, ValueError, TypeError, KeyError) as exc:
        raise GoalError(f"formulated task does not satisfy the Task schema: {exc}") from exc
    # Task.schema adds these derived fields for execution. They are not input fields.
    validated.pop("stages", None)
    validated.pop("required_checks", None)
    approvals = analysis.get("approvals", {})
    require(isinstance(approvals, dict), "analysis.approvals must be a mapping")
    unknown_approvals = set(approvals) - {"budget", "contract"}
    require(not unknown_approvals,
            f"analysis.approvals has unknown fields: {', '.join(sorted(unknown_approvals))}")
    for key, value in approvals.items():
        require(type(value) is bool, f"analysis.approvals.{key} must be a boolean")
    return validated, sorted({q.get("id") for q in inspection.get("questions") or [] if q.get("id")}),


def _compose_metadata(analysis: dict) -> dict:
    approvals = analysis.get("approvals", {})
    return {
        "budget": approvals.get("budget", False),
        "contract": approvals.get("contract", False),
    }


def formulate(inspection_value: Path, analysis_value: Path, output: Path):
    inspection_path = _inspection_file(inspection_value)
    inspection = load_mapping(inspection_path, "inspection")
    try:
        analysis_path = analysis_value.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise GoalError(f"analysis is missing or invalid: {analysis_value}: {exc}") from exc
    require(analysis_path.is_file(), f"analysis must be a YAML file: {analysis_path}")
    analysis = load_mapping(analysis_path, "analysis")
    unknown = set(analysis) - ANALYSIS_FIELDS
    require(not unknown, f"analysis has unknown fields: {', '.join(sorted(unknown))}")
    require(analysis.get("schema_version") == SCHEMA_VERSION,
            f"unsupported analysis schema_version: {analysis.get('schema_version')!r}")
    analysis["_path"] = str(analysis_path.parent)

    inputs = _revalidate_inspection(inspection)
    task, resolved_questions = _compose(inspection, analysis)
    task_bytes = canonical(task)
    task_digest = digest(task)
    destination = output_path(output, [*inputs, inspection_path, analysis_path])
    approvals = _compose_metadata(analysis)
    record = {
        "schema_version": SCHEMA_VERSION,
        "status": "READY_FOR_OWNER_REVIEW",
        "task_id": task["task_id"],
        "model": task["model"],
        "scope": task["scope"],
        "contract_digest": task_digest,
        "inspection": {
            "path": str(inspection_path),
            "sha256": sha256_file(inspection_path),
        },
        "analysis": {
            "path": str(analysis_path),
            "sha256": sha256_file(analysis_path),
        },
        "resolved_questions": resolved_questions,
        "approvals_recorded": approvals,
        "owner_review_required": True,
        "formal_acceptance": False,
        "execution_performed": False,
        "limitations": [
            "Inspection and formulation are read-only preparation steps.",
            "No BASE or TARGET training was executed.",
            "Task preflight/freeze and any real GPU contract approval remain owner actions.",
        ],
    }
    files = {
        "task.yaml": task_bytes,
        "task.sha256": (task_digest + "\n").encode("ascii"),
        "formulation.json": canonical(record),
        "ADAPTATION_BRIEF.md": read_template("ADAPTATION_BRIEF.md"),
    }
    publish(destination, files)
    return {
        "status": "FORMULATED",
        "task_id": task["task_id"],
        "output": str(destination),
        "task_digest": task_digest,
        "formal_acceptance": False,
    }
