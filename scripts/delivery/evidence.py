"""Read and cross-check frozen, TARGET, comparison and Judge evidence."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

from .errors import DeliveryError
from .io import (
    canonical,
    decimal_text,
    digest,
    identity,
    integer,
    load_json_bytes,
    number,
    parse_iso,
    read_bytes,
    read_json,
    relative_path,
    require,
    sha256,
    text,
)


CHECKS = ("functional", "data", "numerics", "integrity")
FINAL = "final_contract"
CHECK_ARTIFACTS = {
    "functional": ("functional.json",),
    "data": ("data.json", "samples.json"),
    "numerics": ("effective.json", "samples.json", "metrics.jsonl"),
}
TARGET_FIELDS = (
    "schema_version",
    "task_id",
    "frozen",
    "freeze_digest",
    "contract_digest",
    "candidate_id",
    "candidate_fingerprint",
    "collector",
    "sandbox",
    "gpu",
    "gpu_guard",
    "repetitions",
    "artifacts",
    "invocations",
)
RUN_FIELDS = (
    "schema_version",
    "task_id",
    "run_id",
    "mode",
    "frozen",
    "freeze_digest",
    "judge_digest",
    "workflow_digest",
    "collector",
    "expected",
    "current_candidate",
    "target",
    "attempts",
)
RECEIPT_FIELDS = (
    "artifacts",
    "attempt_id",
    "base_assets_digest",
    "candidate_digest",
    "candidate_id",
    "check_id",
    "checks",
    "contract_digest",
    "env_launch_digest",
    "evidence_kind",
    "formal_acceptance",
    "freeze_digest",
    "job_ids",
    "judge_digest",
    "metrics",
    "reason",
    "run_binding_digest",
    "run_id",
    "schema_version",
    "scope",
    "status",
    "task_id",
    "valid_until",
)


def _fields(value: Any, name: str, required: tuple[str, ...] | set[str], optional: tuple[str, ...] = ()) -> dict:
    require(isinstance(value, dict), f"{name} must be an object")
    required = set(required)
    optional = set(optional)
    missing = required - value.keys()
    extra = value.keys() - required - optional
    require(not missing, f"{name} is missing fields: {', '.join(sorted(missing))}")
    require(not extra, f"{name} has unknown fields: {', '.join(sorted(extra))}")
    return value


def _task_from_bytes(data: bytes, source: str) -> dict[str, Any]:
    stripped = data.lstrip()
    if stripped.startswith(b"{"):
        value = load_json_bytes(data, source)
    else:
        try:
            import yaml
        except ImportError as exc:
            raise DeliveryError("PyYAML is required to read a non-JSON frozen task") from exc

        class UniqueLoader(yaml.SafeLoader):
            pass

        def mapping(loader, node, deep=False):
            result = {}
            for key_node, value_node in node.value:
                key = loader.construct_object(key_node, deep=deep)
                require(isinstance(key, str), "task mapping keys must be strings")
                require(key not in result, f"duplicate task key: {key}")
                result[key] = loader.construct_object(value_node, deep=deep)
            return result

        UniqueLoader.add_constructor(
            yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
            mapping,
        )
        try:
            value = yaml.load(data.decode("utf-8"), Loader=UniqueLoader)
        except (UnicodeDecodeError, yaml.YAMLError) as exc:
            raise DeliveryError(f"cannot parse frozen task: {exc}") from exc
    require(isinstance(value, dict), "frozen task must be an object")
    return value


def _task_contract(task: dict[str, Any]) -> dict[str, Any]:
    require(task.get("schema_version") in ("1", "2"), "unsupported task schema_version")
    text(task.get("task_id"), "task.task_id", maximum=200)
    require(task.get("scope") == "train", "delivery requires train scope")
    require(task.get("evidence_kind") in ("official_base", "local_fixture"), "invalid task evidence_kind")
    required = task.get("required_checks")
    require(
        isinstance(required, list) and required == [*CHECKS, FINAL],
        "delivery requires the canonical five-check set",
    )
    training = _fields(
        task.get("training"),
        "task.training",
        {
            "world_size",
            "steps",
            "start_step",
            "micro_batch_size",
            "gradient_accumulation_steps",
            "precision",
            "sample_ids_by_rank",
            "seed",
            "optimizer",
            "scheduler",
            "step_unit",
        },
    )
    world_size = integer(training["world_size"], "task.training.world_size", 1)
    steps = integer(training["steps"], "task.training.steps", 1)
    start = integer(training["start_step"], "task.training.start_step")
    sample_ids = training["sample_ids_by_rank"]
    require(
        isinstance(sample_ids, dict) and set(sample_ids) == {str(rank) for rank in range(world_size)},
        "task.training.sample_ids_by_rank must cover every rank",
    )
    count = (steps * integer(training["micro_batch_size"], "task.training.micro_batch_size", 1)
             * integer(training["gradient_accumulation_steps"], "task.training.gradient_accumulation_steps", 1))
    for rank, values in sample_ids.items():
        require(
            isinstance(values, list) and len(values) == count and all(isinstance(item, str) and item for item in values),
            f"task.training.sample_ids_by_rank.{rank} must contain {count} ordered sample IDs",
        )
    require(start >= 0, "task.training.start_step must be non-negative")
    comparison = _comparison(task.get("comparison"), task.get("metrics"))
    return {
        "schema_version": task["schema_version"],
        "task_id": task["task_id"],
        "scope": task["scope"],
        "evidence_kind": task["evidence_kind"],
        "required_checks": list(required),
        "world_size": world_size,
        "steps": steps,
        "start_step": start,
        "expected_pairs": {
            (step, rank)
            for step in range(start, start + steps)
            for rank in range(world_size)
        },
        "training": training,
        "comparison": comparison,
        "write_paths": _write_paths(task.get("write_paths")),
    }


def _comparison(value: Any, metrics: Any) -> dict[str, Any]:
    value = _fields(value, "task.comparison", {"base_repetitions", "target_repetitions", "rule"})
    base = integer(value["base_repetitions"], "task.comparison.base_repetitions", 1)
    target = integer(value["target_repetitions"], "task.comparison.target_repetitions", 1)
    rule = _fields(value["rule"], "task.comparison.rule", {"kind", "metric", "atol", "inclusive"})
    require(rule["kind"] == "absolute_difference", "unsupported comparison rule")
    require(isinstance(rule["inclusive"], bool), "comparison inclusive must be boolean")
    amount = number(rule["atol"], "comparison.atol")
    require(amount >= 0, "comparison.atol must be non-negative")
    metric = text(rule["metric"], "comparison.metric", maximum=200)
    require(isinstance(metrics, dict) and metric in metrics, f"comparison metric is not declared: {metric}")
    declaration = metrics[metric]
    require(
        isinstance(declaration, dict) and declaration.get("required") is True,
        f"comparison metric is not required: {metric}",
    )
    return {
        "base_repetitions": base,
        "target_repetitions": target,
        "rule": {
            "kind": "absolute_difference",
            "metric": metric,
            "atol": rule["atol"],
            "inclusive": rule["inclusive"],
        },
    }


def _write_paths(value: Any) -> list[str]:
    require(isinstance(value, list), "task.write_paths must be a list")
    result = []
    for index, item in enumerate(value):
        path = relative_path(item, f"task.write_paths[{index}]")
        if path not in result:
            result.append(path)
    require(bool(result), "task.write_paths must not be empty")
    return result


@dataclass
class FrozenEvidence:
    root: Path
    record: dict[str, Any]
    record_sha256: str
    task: dict[str, Any]
    task_sha256: str
    contract: dict[str, Any]
    missing_artifacts: list[str]
    unexpected_artifacts: list[str]
    baseline_runs: list[dict[str, Any]]
    touched: list[Path]


def _artifact_entry(value: Any, source: str) -> dict[str, Any]:
    value = _fields(value, source, {"sha256", "size"})
    sha256(value["sha256"], f"{source}.sha256")
    integer(value["size"], f"{source}.size")
    return value


def load_frozen(root: Path) -> FrozenEvidence:
    root = root.resolve(strict=True)
    require(root.is_dir(), f"frozen path is not a directory: {root}")
    freeze_path = root / "freeze.json"
    freeze_bytes = read_bytes(freeze_path)
    freeze_sha = hashlib.sha256(freeze_bytes).hexdigest()
    checksum_text = read_bytes(root / "freeze.sha256", maximum=1024).decode("utf-8").strip()
    require(checksum_text == freeze_sha, "freeze.json digest does not match freeze.sha256")
    record = load_json_bytes(freeze_bytes, str(freeze_path))
    _fields(
        record,
        "freeze.json",
        {
            "schema_version",
            "task_id",
            "scope",
            "contract_digest",
            "base_assets_digest",
            "env_launch_digest",
            "tools",
            "workflow",
            "staged_inputs_digest",
            "goal_digest",
            "artifacts",
        },
    )
    require(record.get("schema_version") in ("1", "2"), "unsupported freeze schema_version")
    task_bytes = read_bytes(root / "task.yaml")
    task = _task_from_bytes(task_bytes, str(root / "task.yaml"))
    contract = _task_contract(task)
    require(contract["schema_version"] == record["schema_version"], "frozen schema version mismatch")
    require(contract["task_id"] == record.get("task_id"), "frozen task identity mismatch")
    require(contract["scope"] == record.get("scope"), "frozen scope mismatch")
    require(digest(task) == record.get("contract_digest"), "contract digest mismatch")
    if "base_paths" in task and "assets" in task:
        require(
            digest({"base_paths": task["base_paths"], "assets": task["assets"]})
            == record.get("base_assets_digest"),
            "base assets digest mismatch",
        )
    launch_names = ("base_env", "target_env", "base_launch", "target_launch")
    if all(name in task for name in launch_names):
        require(
            digest({name: task[name] for name in launch_names}) == record.get("env_launch_digest"),
            "environment/launch digest mismatch",
        )
    artifacts = record.get("artifacts")
    require(isinstance(artifacts, dict), "freeze.json artifacts must be an object")
    for relative, value in artifacts.items():
        relative_path(relative, f"freeze artifact {relative}")
        _artifact_entry(value, f"freeze artifact {relative}")
    require(
        {"task.yaml", "GOAL.md", "staged-inputs.json", "baseline/summary.json"} <= artifacts.keys(),
        "frozen artifact set is incomplete",
    )
    require(
        artifacts["task.yaml"] == identity(task_bytes),
        "frozen task artifact identity mismatch",
    )
    for relative, digest_key in (
        ("GOAL.md", "goal_digest"),
        ("staged-inputs.json", "staged_inputs_digest"),
    ):
        path = root / relative
        require(path.exists(), f"frozen artifact is missing: {relative}")
        data = read_bytes(path)
        require(identity(data) == artifacts[relative], f"frozen artifact digest changed: {relative}")
        require(hashlib.sha256(data).hexdigest() == record.get(digest_key), f"{relative} binding digest mismatch")

    touched = [freeze_path, root / "freeze.sha256", root / "task.yaml"]
    missing: list[str] = []
    unexpected: list[str] = []
    for relative in sorted(artifacts):
        path = root / Path(relative)
        if not path.exists():
            missing.append(relative)
            continue
        require(not path.is_symlink(), f"frozen artifact is a symlink: {relative}")
        require(path.is_file(), f"frozen artifact is not a regular file: {relative}")
        data = read_bytes(path)
        require(identity(data) == artifacts[relative], f"frozen artifact digest changed: {relative}")
        touched.append(path)

    for current, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = sorted(name for name in dirs if name != ".git")
        for name in sorted(files):
            path = Path(current) / name
            relative = path.relative_to(root).as_posix()
            if relative in {"freeze.json", "freeze.sha256"} or relative in artifacts:
                continue
            unexpected.append(relative)
    return FrozenEvidence(
        root=root,
        record=record,
        record_sha256=freeze_sha,
        task=task,
        task_sha256=hashlib.sha256(task_bytes).hexdigest(),
        contract=contract,
        missing_artifacts=missing,
        unexpected_artifacts=unexpected,
        baseline_runs=[],
        touched=touched,
    )


def _effective_expected(contract: dict[str, Any]) -> dict[str, Any]:
    assets = contract["task"]["assets"] if "task" in contract else None
    if assets is None:
        assets = contract.get("_assets")
    require(isinstance(assets, dict), "frozen contract has no assets mapping")
    return {
        "training": contract["training"],
        "assets": {key: value["sha256"] for key, value in assets.items()},
    }


def _load_effective(path: Path, contract: dict[str, Any], task: dict[str, Any]) -> dict[str, Any]:
    data = read_bytes(path)
    value = load_json_bytes(data, str(path))
    require(isinstance(value, dict), f"effective configuration must be an object: {path}")
    expected = {
        "training": task["training"],
        "assets": {
            key: binding["sha256"]
            for key, binding in task["assets"].items()
        },
    }
    require(canonical(value) == canonical(expected), f"effective configuration differs from freeze: {path}")
    return value


def _sample_ids(path: Path, task: dict[str, Any]) -> dict[str, Any]:
    value = load_json_bytes(read_bytes(path), str(path))
    require(value == task["training"]["sample_ids_by_rank"], f"samples differ from freeze: {path}")
    return value


def _metric_rows(
    path: Path,
    contract: dict[str, Any],
) -> dict[tuple[int, int], Decimal]:
    data = read_bytes(path)
    lines = data.splitlines()
    require(bool(lines), f"metrics file is empty: {path}")
    result: dict[tuple[int, int], Decimal] = {}
    metric = contract["comparison"]["rule"]["metric"]
    for index, line in enumerate(lines, 1):
        require(bool(line.strip()), f"blank metric line at {path}:{index}")
        row = load_json_bytes(line, f"{path}:{index}", exact=True)
        _fields(row, f"metric row {path}:{index}", {"step", "rank", "metrics"})
        step = integer(row["step"], f"{path}:{index}.step")
        rank = integer(row["rank"], f"{path}:{index}.rank")
        key = (step, rank)
        require(key in contract["expected_pairs"], f"unexpected step/rank in {path}: {key}")
        require(key not in result, f"duplicate step/rank in {path}: {key}")
        metrics = row["metrics"]
        require(isinstance(metrics, dict), f"metrics must be an object at {key}")
        require(metric in metrics, f"missing comparison metric at {key}")
        result[key] = number(metrics[metric], f"{path}:{key}.{metric}")
    missing = contract["expected_pairs"] - result.keys()
    require(not missing, f"metrics are missing step/rank pairs: {sorted(missing)}")
    return result


def load_baseline(frozen: FrozenEvidence) -> FrozenEvidence:
    root = frozen.root
    task = frozen.task
    contract = frozen.contract
    summary_path = root / "baseline" / "summary.json"
    summary = read_json(summary_path)
    _fields(
        summary,
        "baseline summary",
        {"schema_version", "evidence_kind", "base_invocations", "runs"},
        optional={
            "allocated_gpu_hours",
            "determinism_confirmed",
            "gpu_time_measurement",
            "performance_may_be_affected",
            "wall_seconds",
        },
    )
    require(summary["schema_version"] == task["schema_version"], "baseline summary schema mismatch")
    require(summary["evidence_kind"] == task["evidence_kind"], "baseline evidence kind mismatch")
    require(
        integer(summary["base_invocations"], "baseline.base_invocations", 1)
        == contract["comparison"]["base_repetitions"],
        "baseline run count differs from comparison.base_repetitions",
    )
    runs = summary["runs"]
    require(
        isinstance(runs, list) and len(runs) == summary["base_invocations"],
        "baseline summary run list is incomplete",
    )
    loaded = []
    for index, item in enumerate(runs, 1):
        _fields(
            item,
            f"baseline.runs[{index - 1}]",
            {"path", "exit_code", "wall_seconds"},
            optional={
                "allocated_gpu_hours",
                "attempt_wall_seconds",
                "performance_may_be_affected",
            },
        )
        path = Path(item["path"])
        require(not path.is_absolute() and path.as_posix() == f"run-{index:03d}", "baseline run path is invalid")
        require(integer(item["exit_code"], f"baseline run {index} exit_code") == 0, f"baseline run {index} failed")
        run = root / "baseline" / path
        effective = _load_effective(run / "effective.json", contract, task)
        _sample_ids(run / "samples.json", task)
        metrics = _metric_rows(run / "metrics.jsonl", contract)
        loaded.append(
            {
                "ordinal": index,
                "path": path.as_posix(),
                "metrics": metrics,
                "effective": effective,
                "touched": [
                    run / "metrics.jsonl",
                    run / "samples.json",
                    run / "effective.json",
                ],
            }
        )
        frozen.touched.extend(loaded[-1]["touched"])
    frozen.touched.append(summary_path)
    frozen.baseline_runs = loaded
    return frozen


@dataclass
class TargetEvidence:
    root: Path
    record: dict[str, Any]
    record_sha256: str
    metrics: list[dict[tuple[int, int], Decimal]]
    external_missing: list[str]
    touched: list[Path]


def _guard_semantics(guard: dict[str, Any], gpu: dict[str, Any]) -> None:
    require(guard.get("status") == "idle", "TARGET GPU guard did not prove an idle device")
    require(guard.get("requested_devices") == gpu["visible_devices"], "GPU guard selectors mismatch")
    require(guard.get("selected_uuids") == gpu["selected_uuids"], "GPU guard UUIDs mismatch")
    require(guard.get("min_free_memory_mib") == gpu["min_free_memory_mib"], "GPU guard memory floor mismatch")
    require(guard.get("selected_compute_apps") == [], "TARGET GPU guard saw a compute process")
    rows = guard.get("selected_rows")
    require(
        isinstance(rows, list)
        and len(rows) == len(gpu["selected_uuids"])
        and [row.get("uuid") for row in rows] == gpu["selected_uuids"]
        and all(
            row.get("memory_free_mib", -1) >= gpu["min_free_memory_mib"]
            and row.get("utilization_gpu_percent") == 0
            for row in rows
        ),
        "TARGET GPU guard rows do not meet the memory and utilization policy",
    )


def _pinned_external(value: dict[str, Any], name: str, *, sandbox: bool = False) -> str | None:
    _fields(value, name, {"path", "sha256"}, ("protocol",) if sandbox else ())
    if sandbox and "protocol" in value:
        require(value["protocol"] == "launcher-v1", "unsupported GPU sandbox protocol")
    path_text = text(value["path"], f"{name}.path", maximum=4096)
    require(os.path.isabs(path_text), f"{name}.path must be absolute")
    sha256(value["sha256"], f"{name}.sha256")
    path = Path(path_text)
    if not path.exists():
        return path_text
    require(path.is_file(), f"{name} is not a regular file")
    actual = hashlib.sha256(read_bytes(path)).hexdigest()
    require(actual == value["sha256"], f"{name} digest changed")
    return None


def load_target(root: Path, frozen: FrozenEvidence) -> TargetEvidence:
    root = root.resolve(strict=True)
    record_path = root / "target-record.json"
    data = read_bytes(record_path)
    record_sha = hashlib.sha256(data).hexdigest()
    record = load_json_bytes(data, str(record_path))
    _fields(record, "TARGET record", TARGET_FIELDS)
    require(record["schema_version"] == "1", "unsupported TARGET schema_version")
    task = frozen.task
    require(record["task_id"] == task["task_id"], "TARGET task identity mismatch")
    require(record["freeze_digest"] == frozen.record_sha256, "TARGET freeze digest mismatch")
    require(record["contract_digest"] == frozen.record["contract_digest"], "TARGET contract digest mismatch")
    text(record["frozen"], "TARGET frozen", maximum=4096)
    require(os.path.isabs(record["frozen"]), "TARGET frozen binding must be absolute")
    require(record["candidate_id"] == text(record["candidate_id"], "TARGET candidate_id"), "invalid TARGET candidate id")
    sha256(record["candidate_fingerprint"], "TARGET candidate_fingerprint")
    collector_missing = _pinned_external(record["collector"], "TARGET collector")
    sandbox = record["sandbox"]
    sandbox_missing = _pinned_external(sandbox, "TARGET sandbox", sandbox=True)

    gpu = _fields(record["gpu"], "TARGET gpu", {"visible_devices", "selected_uuids", "min_free_memory_mib"})
    visible = gpu["visible_devices"]
    require(
        isinstance(visible, list)
        and all(isinstance(item, str) and item.isdigit() for item in visible)
        and len(visible) == len(set(visible)),
        "TARGET GPU selectors must be unique integer strings",
    )
    selected = gpu["selected_uuids"]
    require(
        isinstance(selected, list)
        and all(isinstance(item, str) and bool(item) for item in selected)
        and len(selected) == len(set(selected))
        and len(selected) == len(visible),
        "TARGET GPU UUID set is invalid",
    )
    budget_gpus = task.get("budget", {}).get("gpus") if isinstance(task.get("budget"), dict) else None
    if budget_gpus is not None:
        require(len(visible) == integer(budget_gpus, "task.budget.gpus"), "TARGET GPU count differs from budget")
    require(len(visible) == frozen.contract["world_size"], "TARGET GPU count differs from training.world_size")
    min_memory = integer(gpu["min_free_memory_mib"], "TARGET gpu.min_free_memory_mib", 1)
    if isinstance(task.get("budget"), dict) and "min_free_memory_mib" in task["budget"]:
        require(
            min_memory == integer(task["budget"]["min_free_memory_mib"], "task.budget.min_free_memory_mib", 1),
            "TARGET memory floor differs from budget",
        )

    guard = _fields(record["gpu_guard"], "TARGET gpu_guard", {"path", "sha256", "size"})
    require(guard["path"] == "gpu-guard.json", "TARGET gpu_guard path must be gpu-guard.json")
    sha256(guard["sha256"], "TARGET gpu_guard.sha256")
    require(integer(guard["size"], "TARGET gpu_guard.size", 1) <= 1024 * 1024, "GPU guard is too large")
    guard_bytes = read_bytes(root / "gpu-guard.json")
    require(identity(guard_bytes) == {"sha256": guard["sha256"], "size": guard["size"]}, "GPU guard digest mismatch")
    _guard_semantics(load_json_bytes(guard_bytes, str(root / "gpu-guard.json")), {**gpu, "visible_devices": visible})

    repetitions = _fields(record["repetitions"], "TARGET repetitions", set(CHECK_ARTIFACTS))
    for check in CHECK_ARTIFACTS:
        integer(repetitions[check], f"TARGET repetitions.{check}", 1)
    require(repetitions["functional"] == 1 and repetitions["data"] == 1, "TARGET functional/data repetitions must be 1")
    require(
        repetitions["numerics"] == frozen.contract["comparison"]["target_repetitions"],
        "TARGET numerics repetitions differ from freeze",
    )

    artifacts = record["artifacts"]
    invocations = record["invocations"]
    require(isinstance(artifacts, dict), "TARGET artifacts must be an object")
    expected_artifacts = set()
    expected_invocations: dict[str, set[str]] = {}
    for check, names in CHECK_ARTIFACTS.items():
        for ordinal in range(1, repetitions[check] + 1):
            folder = f"{check}/run-{ordinal:03d}"
            expected_artifacts.update(f"{folder}/{name}" for name in names)
            expected_invocations.setdefault(check, set()).add(f"run-{ordinal:03d}")
    require(set(artifacts) == expected_artifacts, "TARGET artifact set is incomplete or unexpected")
    require(
        isinstance(invocations, dict) and set(invocations) == set(CHECK_ARTIFACTS),
        "TARGET invocation mapping is incomplete",
    )
    for relative, entry in artifacts.items():
        relative_path(relative, f"TARGET artifact {relative}")
        _artifact_entry(entry, f"TARGET artifact {relative}")
    for check, keys in expected_invocations.items():
        values = invocations[check]
        require(isinstance(values, dict) and set(values) == keys, f"TARGET invocations.{check} is incomplete")
        for key, entry in values.items():
            _artifact_entry(entry, f"TARGET invocations.{check}.{key}")

    touched = [record_path, root / "gpu-guard.json"]
    for relative, expected in sorted(artifacts.items()):
        data = read_bytes(root / relative)
        require(identity(data) == expected, f"TARGET artifact digest changed: {relative}")
        touched.append(root / relative)
    for check, keys in expected_invocations.items():
        for key in sorted(keys):
            relative = f"{check}/{key}/invocation.json"
            data = read_bytes(root / relative)
            require(identity(data) == invocations[check][key], f"TARGET invocation digest changed: {relative}")
            if "protocol" in sandbox:
                invocation = load_json_bytes(data, relative)
                require(isinstance(invocation, dict) and isinstance(invocation.get("argv"), list)
                        and invocation["argv"][:3] == [sandbox["path"], "--protocol", sandbox["protocol"]]
                        and invocation.get("exit_code") == 0 and invocation.get("error") is None,
                        f"TARGET launcher mismatch or failure: {relative}")
            touched.append(root / relative)

    metrics = [
        _metric_rows(
            root / "numerics" / f"run-{ordinal:03d}" / "metrics.jsonl",
            frozen.contract,
        )
        for ordinal in range(1, repetitions["numerics"] + 1)
    ]
    for ordinal in range(1, repetitions["numerics"] + 1):
        run = root / "numerics" / f"run-{ordinal:03d}"
        _load_effective(run / "effective.json", frozen.contract, task)
        _sample_ids(run / "samples.json", task)
    external = [value for value in (collector_missing, sandbox_missing) if value]
    return TargetEvidence(root, record, record_sha, metrics, external, touched)


@dataclass
class ComparisonRow:
    step: int
    rank: int
    base: tuple[Decimal, ...]
    target: tuple[Decimal, ...]
    base_min: Decimal
    base_max: Decimal
    target_min: Decimal
    target_max: Decimal
    difference: Decimal


@dataclass
class Comparison:
    rows: list[ComparisonRow]
    worst: Decimal
    worst_step_rank: tuple[int, int]
    passed: bool
    atol: Decimal
    inclusive: bool
    metric: str


def compare_losses(base_runs: list[dict[str, Any]], target_metrics: list[list[dict]], contract: dict[str, Any]) -> Comparison:
    require(base_runs, "BASE metrics are unavailable")
    require(target_metrics, "TARGET metrics are unavailable")
    comparison = contract["comparison"]
    require(
        len(base_runs) == comparison["base_repetitions"],
        "BASE repetition count differs from freeze",
    )
    require(
        len(target_metrics) == comparison["target_repetitions"],
        "TARGET repetition count differs from freeze",
    )
    base_maps = [run["metrics"] for run in base_runs]
    keys = set(base_maps[0])
    require(
        all(set(item) == keys for item in [*base_maps, *target_metrics]),
        "BASE and TARGET step/rank sets differ",
    )
    require(keys == contract["expected_pairs"], "BASE and TARGET step/rank set differs from contract")
    atol = Decimal(str(comparison["rule"]["atol"]))
    inclusive = comparison["rule"]["inclusive"]
    metric = comparison["rule"]["metric"]
    rows: list[ComparisonRow] = []
    for step, rank in sorted(keys):
        base_values = tuple(item[(step, rank)] for item in base_maps)
        target_values = tuple(item[(step, rank)] for item in target_metrics)
        base_min, base_max = min(base_values), max(base_values)
        target_min, target_max = min(target_values), max(target_values)
        difference = max(base_max - target_min, target_max - base_min)
        rows.append(
            ComparisonRow(
                step,
                rank,
                base_values,
                target_values,
                base_min,
                base_max,
                target_min,
                target_max,
                difference,
            )
        )
    worst = max(row.difference for row in rows)
    worst_pair = min((row.step, row.rank) for row in rows if row.difference == worst)
    passed = worst <= atol if inclusive else worst < atol
    return Comparison(rows, worst, worst_pair, passed, atol, inclusive, metric)


@dataclass
class Receipt:
    check: str
    path: Path
    relative: str
    envelope: dict[str, Any]
    body: dict[str, Any]
    body_sha256: str


@dataclass
class JudgeEvidence:
    root: Path
    record: dict[str, Any]
    record_sha256: str
    run_binding_digest: str
    receipts: dict[str, Receipt]
    final: Receipt
    valid_until: int
    external_missing: list[str]
    touched: list[Path]

    def stale(self, now: datetime) -> bool:
        return now.timestamp() >= self.valid_until


def _fraction(value: Any, source: str) -> Fraction:
    value = text(value, source, maximum=200)
    try:
        return Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise DeliveryError(f"{source} is not a rational number") from exc


def _receipt(
    path: Path,
    root: Path,
    check: str,
    attempt: dict[str, Any],
    common: dict[str, Any],
    candidate_digest: str,
) -> Receipt:
    relative = path.relative_to(root).as_posix()
    data = read_bytes(path, maximum=2 * 1024 * 1024)
    envelope = load_json_bytes(data, str(path))
    _fields(envelope, f"receipt {check}", {"body", "body_sha256"})
    body = _fields(envelope["body"], f"receipt {check} body", RECEIPT_FIELDS)
    expected_body_sha = digest(body)
    require(envelope["body_sha256"] == expected_body_sha, f"receipt body digest mismatch: {check}")
    require(body["schema_version"] == "1", f"unsupported receipt schema: {check}")
    require(body["check_id"] == check, f"receipt check identity mismatch: {check}")
    for key, expected in common.items():
        require(body.get(key) == expected, f"receipt {check} has mismatched {key}")
    require(body["candidate_id"] == common["candidate_id"], f"receipt candidate mismatch: {check}")
    require(body["candidate_digest"] == candidate_digest, f"receipt candidate digest mismatch: {check}")
    require(body["attempt_id"] == attempt["attempt_id"], f"receipt attempt is not active: {check}")
    require(body["valid_until"] == attempt["valid_until"], f"receipt validity does not match active attempt: {check}")
    require(body["status"] == "PASS", f"archived receipt is not PASS: {check}")
    require(isinstance(body["job_ids"], list) and all(isinstance(item, str) for item in body["job_ids"]), "invalid job_ids")
    require(isinstance(body["artifacts"], dict), "receipt artifacts must be an object")
    if check == FINAL:
        require(body["metrics"] is None, "Final Contract metrics must be null")
        require(body["checks"], "Final Contract has no check references")
    else:
        require(body["checks"] == {}, f"non-final receipt unexpectedly references checks: {check}")
    return Receipt(check, path, relative, envelope, body, expected_body_sha)


def load_judge(
    root: Path,
    frozen: FrozenEvidence,
    target: TargetEvidence,
    comparison: Comparison,
    now: datetime,
) -> JudgeEvidence:
    root = root.resolve(strict=True)
    run_path = root / "run.json"
    run_bytes = read_bytes(run_path)
    run_sha = hashlib.sha256(run_bytes).hexdigest()
    record = load_json_bytes(run_bytes, str(run_path))
    _fields(record, "Judge run", RUN_FIELDS, optional=("cpu_sandbox", "baseline_snapshot_digest"))
    require(record["schema_version"] == "1", "unsupported Judge run schema_version")
    require(record["mode"] == "official_target", "delivery replay requires official_target Judge evidence")
    task = frozen.task
    require(record["task_id"] == task["task_id"], "Judge task identity mismatch")
    text(record["run_id"], "Judge run_id", maximum=200)
    require(record["freeze_digest"] == frozen.record_sha256, "Judge freeze digest mismatch")
    sha256(record["judge_digest"], "Judge judge_digest")
    sha256(record["workflow_digest"], "Judge workflow_digest")
    stable = {
        "schema_version",
        "task_id",
        "run_id",
        "mode",
        "frozen",
        "freeze_digest",
        "judge_digest",
        "workflow_digest",
        "collector",
        "expected",
        "target",
    }
    if "baseline_snapshot_digest" in record:
        sha256(record["baseline_snapshot_digest"], "Judge baseline_snapshot_digest")
        stable.add("baseline_snapshot_digest")
    require(set(record) - stable <= {"current_candidate", "attempts", "target"}, "unexpected Judge run layout")
    run_binding_digest = digest({key: record[key] for key in (*stable, "target") if key in record})
    candidate = _fields(record["current_candidate"], "Judge current_candidate", {"candidate_id", "snapshot_digest"})
    require(candidate["candidate_id"] == target.record["candidate_id"], "Judge candidate does not match TARGET")
    sha256(candidate["snapshot_digest"], "Judge current_candidate.snapshot_digest")
    target_ref = _fields(
        record["target"],
        "Judge target",
        {"path", "record_sha256", "candidate_id", "candidate_fingerprint"},
    )
    require(target_ref["record_sha256"] == target.record_sha256, "Judge TARGET record digest mismatch")
    require(target_ref["candidate_id"] == target.record["candidate_id"], "Judge TARGET candidate id mismatch")
    require(
        target_ref["candidate_fingerprint"] == target.record["candidate_fingerprint"],
        "Judge TARGET candidate fingerprint mismatch",
    )
    collector = _fields(record["collector"], "Judge collector", {"sha256", "timeout_seconds"})
    require(collector["sha256"] == target.record["collector"]["sha256"], "Judge collector differs from TARGET")
    expected = _fields(
        record["expected"],
        "Judge expected",
        {"registry", "schema", "dataset", "model", "trainer", "builder", "sampler"},
    )
    for key, value in expected.items():
        text(value, f"Judge expected.{key}", maximum=500)

    attempts = record["attempts"]
    require(isinstance(attempts, dict), "Judge attempts must be an object")
    expected_checks = set(CHECKS) | {FINAL}
    require(set(attempts) == expected_checks, "Judge attempt set is incomplete")
    parsed_attempts = {}
    for check, value in attempts.items():
        item = _fields(value, f"Judge attempts.{check}", {"attempt_id", "valid_until"})
        text(item["attempt_id"], f"Judge attempts.{check}.attempt_id", maximum=200)
        integer(item["valid_until"], f"Judge attempts.{check}.valid_until", 1)
        parsed_attempts[check] = item

    # The Judge run pins the collector digest but does not name another source
    # path. The corresponding source is already checked through the TARGET
    # record, so do not report the same missing file twice.
    external_missing: list[str] = []
    frozen_env = frozen.record["env_launch_digest"]
    base_assets = frozen.record["base_assets_digest"]
    contract_digest = frozen.record["contract_digest"]
    common = {
        "schema_version": "1",
        "task_id": task["task_id"],
        "run_id": record["run_id"],
        "scope": task["scope"],
        "freeze_digest": frozen.record_sha256,
        "base_assets_digest": base_assets,
        "env_launch_digest": frozen_env,
        "judge_digest": record["judge_digest"],
        "contract_digest": contract_digest,
        "evidence_kind": "official_target",
        "candidate_id": candidate["candidate_id"],
        "run_binding_digest": run_binding_digest,
    }
    # The receipt's env-launch digest is broader than the freeze's launch digest.
    # Bind it from the receipts themselves after checking cross-receipt equality.
    receipt_dir = root / "receipts" / candidate["candidate_id"]
    receipts: dict[str, Receipt] = {}
    raw_bodies: list[dict[str, Any]] = []
    candidate_digest = None
    for check in (*CHECKS, FINAL):
        attempt = parsed_attempts[check]
        path = receipt_dir / check / attempt["attempt_id"] / "receipt.json"
        require(path.exists(), f"active receipt is missing: {check}")
        data = read_bytes(path)
        envelope = load_json_bytes(data, str(path))
        require(isinstance(envelope, dict) and isinstance(envelope.get("body"), dict), f"invalid receipt envelope: {check}")
        body = envelope["body"]
        _fields(body, f"receipt {check} body", RECEIPT_FIELDS)
        current_candidate_digest = digest({**candidate, "env_launch_digest": body["env_launch_digest"]})
        if candidate_digest is None:
            candidate_digest = current_candidate_digest
        require(current_candidate_digest == candidate_digest, "receipt env-launch/candidate binding mismatch")
        common["env_launch_digest"] = body["env_launch_digest"]
        receipt = _receipt(
            path,
            root,
            check,
            attempt,
            common,
            candidate_digest,
        )
        require(receipt.body["formal_acceptance"] is (check == FINAL), f"formal flag is incorrect: {check}")
        if check == "numerics":
            metrics = receipt.body["metrics"]
            require(isinstance(metrics, dict), "numerics receipt metrics are missing")
            require(metrics.get("rule") == task["comparison"]["rule"], "numerics receipt rule differs from freeze")
            require(
                metrics.get("base_repetitions") == task["comparison"]["base_repetitions"]
                and metrics.get("target_repetitions") == task["comparison"]["target_repetitions"],
                "numerics receipt repetitions differ from freeze",
            )
            require(metrics.get("step_rank_pairs") == len(comparison.rows), "numerics receipt pair count mismatch")
            require(
                _fraction(metrics.get("max_absolute_difference"), "numerics receipt maximum")
                == Fraction(comparison.worst),
                "numerics receipt maximum differs from replay",
            )
            require(
                metrics.get("worst_step_rank") == list(comparison.worst_step_rank),
                "numerics receipt worst pair differs from replay",
            )
        receipts[check] = receipt
        raw_bodies.append(body)
    final = receipts[FINAL]
    checks = final.body["checks"]
    require(isinstance(checks, dict) and set(checks) == set(CHECKS), "Final Contract check set is incomplete")
    for check in CHECKS:
        ref = _fields(checks[check], f"Final Contract checks.{check}", {"path", "body_sha256", "attempt_id", "status"})
        receipt = receipts[check]
        require(ref["path"] == receipt.relative, f"Final Contract path mismatch: {check}")
        require(ref["body_sha256"] == receipt.body_sha256, f"Final Contract body digest mismatch: {check}")
        require(ref["attempt_id"] == parsed_attempts[check]["attempt_id"], f"Final Contract attempt mismatch: {check}")
        require(ref["status"] == "PASS", f"Final Contract referenced a non-PASS check: {check}")
    require(comparison.passed, "replayed strict numeric comparison failed")
    valid_until = min(int(value["valid_until"]) for value in parsed_attempts.values())
    touched = [run_path]
    for receipt in receipts.values():
        touched.append(receipt.path)
    return JudgeEvidence(root, record, run_sha, run_binding_digest, receipts, final, valid_until, external_missing, touched)


def parse_now(value: str | None) -> datetime:
    if value is None:
        return datetime.now(timezone.utc)
    parsed = parse_iso(value, "--now")
    return parsed.astimezone(timezone.utc)


def comparison_payload(comparison: Comparison) -> dict[str, Any]:
    return {
        "metric": comparison.metric,
        "base_repetitions": len(comparison.rows[0].base) if comparison.rows else 0,
        "target_repetitions": len(comparison.rows[0].target) if comparison.rows else 0,
        "pairs": len(comparison.rows),
        "max_absolute_difference": str(Fraction(comparison.worst)),
        "max_absolute_difference_decimal": decimal_text(comparison.worst),
        "atol": str(comparison.atol),
        "inclusive": comparison.inclusive,
        "worst_step_rank": list(comparison.worst_step_rank),
        "passed": comparison.passed,
    }
