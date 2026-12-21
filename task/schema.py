"""Versioned train contract and deterministic serialization."""

import copy
import hashlib
import json
import math
import re
import string
from pathlib import Path

import yaml

from task import SCHEMA_VERSION, TaskError

LAUNCH_PLACEHOLDERS = frozenset({"output_dir", "seed", "start_step", "steps"})


def canonical(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                       separators=(",", ":")) + "\n").encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"non-finite JSON constant: {value}")


def decode_json(text):
    value = json.loads(text, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
    canonical(value)  # Reject overflowing JSON exponents as well as NaN/Infinity.
    return value


class UniqueLoader(yaml.SafeLoader):
    pass


def _mapping(loader, node, deep=False):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, str):
            raise TaskError("task mapping keys must be strings")
        if key in result:
            raise TaskError(f"duplicate task key: {key}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def decode_document(text):
    try:
        return decode_json(text)
    except json.JSONDecodeError:
        pass
    except ValueError:
        # Strict hooks can fail before the parser reaches YAML-only syntax.
        try:
            json.loads(text)
        except json.JSONDecodeError:
            pass
        else:
            raise
    value = yaml.load(text, Loader=UniqueLoader)
    canonical(value)
    return value


def load(path):
    try:
        value = decode_document(Path(path).read_text())
    except (OSError, ValueError, TypeError, yaml.YAMLError) as exc:
        raise TaskError(f"cannot read task {path}: {exc}") from exc
    return validate(value)


def require(condition, message):
    if not condition:
        raise TaskError(message)


def text(value, name):
    require(isinstance(value, str) and bool(value.strip()) and "\x00" not in value,
            f"unbound or invalid {name}: provide a non-empty string")
    require(not any(token in value for token in ("<BIND", "REPLACE_ME", "${")),
            f"unbound {name}: replace the template binding")
    return value


def integer(value, name, minimum=0):
    require(type(value) is int and value >= minimum, f"{name} must be an integer >= {minimum}")
    return value


def number(value, name, minimum=0):
    require(type(value) in (int, float) and math.isfinite(value) and value >= minimum,
            f"{name} must be finite and >= {minimum}")
    return value


def fields(value, name, required, optional=()):
    require(isinstance(value, dict), f"unbound or invalid {name}: expected a mapping")
    missing = set(required) - value.keys()
    extra = value.keys() - set(required) - set(optional)
    require(not missing, f"{name} missing fields: {', '.join(sorted(missing))}")
    require(not extra, f"{name} unknown fields: {', '.join(sorted(extra))}")


def binding(value, name):
    fields(value, name, ("path", "version"), ("sha256",))
    text(value["path"], f"{name}.path")
    text(value["version"], f"{name}.version")
    if value.get("sha256") is not None:
        require(isinstance(value["sha256"], str) and
                re.fullmatch(r"[a-f0-9]{64}", value["sha256"]), f"invalid {name}.sha256")


def argument_fields(args):
    result = set()
    for arg in args:
        try:
            parts = list(string.Formatter().parse(arg))
        except ValueError as exc:
            raise TaskError(f"invalid BASE argument template: {arg}") from exc
        for _, field, spec, conversion in parts:
            if field is not None:
                require(not spec and not conversion and not any(char in field for char in ".[]")
                        and not field.isdecimal(), f"unknown/unsafe BASE argument placeholder: {arg}")
                result.add(field)
    require("output_dir" in result, "base_launch.args must bind {output_dir}")
    return result


def finite_scalar(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def validate_metrics(metrics):
    require(isinstance(metrics, dict), "metrics must be a mapping")
    for name, spec in metrics.items():
        text(name, "metric name")
        fields(spec, f"metrics.{name}", ("required", "semantics"))
        require(type(spec["required"]) is bool, f"metrics.{name}.required must be a boolean")
        text(spec["semantics"], f"metrics.{name}.semantics")
    require(any(spec["required"] for spec in metrics.values()), "metrics must declare at least one required metric")


def validate_comparison(comparison, metrics):
    fields(comparison, "comparison", ("base_repetitions", "target_repetitions", "rule"))
    for key in ("base_repetitions", "target_repetitions"):
        integer(comparison[key], f"comparison.{key}", 1)
    rule = comparison["rule"]
    fields(rule, "comparison.rule", ("kind", "metric", "atol", "inclusive"))
    require(rule["kind"] == "absolute_difference", "comparison.rule.kind must be absolute_difference")
    metric = text(rule["metric"], "comparison.rule.metric")
    require(metric in metrics and metrics[metric]["required"], "comparison.rule.metric must name a required metric")
    require(finite_scalar(rule["atol"]) and rule["atol"] >= 0,
            "comparison.rule.atol must be finite and >= 0")
    require(type(rule["inclusive"]) is bool, "comparison.rule.inclusive must be a boolean")


def validate(value):
    require(isinstance(value, dict), "unbound or invalid task: expected a mapping")
    require(value.get("schema_version") == SCHEMA_VERSION,
            f"unsupported schema_version (expected '{SCHEMA_VERSION}'). "
            "Regenerate the task with declared metrics and comparison rules. "
            "Use the original checkout to verify old freezes.")
    task_fields = ("schema_version", "task_id", "model", "scope", "evidence_kind", "base_paths",
                   "transplant_path", "landing_dir", "write_paths", "base_env", "target_env",
                   "assets", "base_launch", "target_launch", "training", "metrics", "comparison", "budget")
    fields(value, "task", task_fields, ("placement",))
    task = copy.deepcopy(value)
    require(isinstance(task["task_id"], str) and
            re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}", task["task_id"]), "invalid task_id")
    text(task["model"], "model")
    require(task["scope"] in ("train", "training"), "scope must be train or training")
    task["scope"] = "train"
    require(task["evidence_kind"] in ("official_base", "local_fixture"), "invalid evidence_kind")
    require(isinstance(task["base_paths"], list) and task["base_paths"], "base_paths must not be empty")
    for i, item in enumerate(task["base_paths"]):
        binding(item, f"base_paths[{i}]")
    for key in ("transplant_path", "landing_dir"):
        text(task[key], key)
    require(isinstance(task["write_paths"], list) and task["write_paths"], "write_paths must not be empty")
    for i, item in enumerate(task["write_paths"]):
        text(item, f"write_paths[{i}]")
    if "placement" in task:
        from task.placement import validate_plan
        validate_plan(task)
    for key in ("base_env", "target_env"):
        env = task[key]
        fields(env, key, ("python", "python_version", "version", "manifest"))
        for field in ("python", "python_version", "version"):
            text(env[field], f"{key}.{field}")
        binding(env["manifest"], f"{key}.manifest")
    require(isinstance(task["assets"], dict), "assets must be a mapping")
    for name in task["assets"]:
        text(name, "asset name")
        require(name not in LAUNCH_PLACEHOLDERS, f"asset name collides with built-in launch placeholder: {name}")
    for key, item in task["assets"].items():
        binding(item, f"assets.{key}")
    launch = task["base_launch"]
    fields(launch, "base_launch", ("entrypoint", "cwd", "args", "env", "timeout_seconds", "artifacts"), ("gpu_uuids",))
    for key in ("entrypoint", "cwd"):
        text(launch[key], f"base_launch.{key}")
    require(isinstance(launch["args"], list), "base_launch.args must be an argument array")
    for i, item in enumerate(launch["args"]):
        text(item, f"base_launch.args[{i}]")
    argument_fields(launch["args"])
    fields(launch["env"], "base_launch.env", (),
           ("PATH", "PYTHONPATH", "CPATH", "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "TOKENIZERS_PARALLELISM", "NCCL_DEBUG", "CUBLAS_WORKSPACE_CONFIG", "TRITON_PTXAS_PATH"))
    for key, item in launch["env"].items():
        text(item, f"base_launch.env.{key}")
    number(launch["timeout_seconds"], "base_launch.timeout_seconds", 0.001)
    require(isinstance(launch["artifacts"], list), "base_launch.artifacts must be an array")
    for i, item in enumerate(launch["artifacts"]):
        text(item, f"base_launch.artifacts[{i}]")
    require(len(set(launch["artifacts"])) == len(launch["artifacts"]), "duplicate baseline artifact")
    target = task["target_launch"]
    fields(target, "target_launch", ("status", "framework", "entrypoint_constraint", "bind_before"))
    require(target["status"] == "pending_candidate", "TARGET status must remain pending_candidate")
    require(target["bind_before"] == "formal_acceptance", "TARGET must bind before formal_acceptance")
    for key in ("framework", "entrypoint_constraint"):
        text(target[key], f"target_launch.{key}")
    train = task["training"]
    training_fields = ("seed", "precision", "micro_batch_size", "world_size",
                       "gradient_accumulation_steps", "optimizer", "scheduler", "step_unit",
                       "start_step", "steps", "sample_ids_by_rank")
    fields(train, "training", training_fields)
    integer(train["seed"], "training.seed")
    require(train["precision"] in ("fp32", "bf16", "fp16"), "invalid training.precision")
    require(train["step_unit"] == "global_optimizer_step", "step_unit must be global_optimizer_step")
    for key in ("micro_batch_size", "world_size", "gradient_accumulation_steps", "steps"):
        integer(train[key], f"training.{key}", 1)
    integer(train["start_step"], "training.start_step")
    for key in ("optimizer", "scheduler"):
        fields(train[key], f"training.{key}", ("name", "config"))
        text(train[key]["name"], f"training.{key}.name")
        require(isinstance(train[key]["config"], dict), f"training.{key}.config must be a mapping")
    validate_metrics(task["metrics"])
    samples = train["sample_ids_by_rank"]
    require(isinstance(samples, dict) and set(samples) == {str(i) for i in range(train["world_size"])},
            "sample_ids_by_rank must contain every rank as a string key")
    count = train["steps"] * train["micro_batch_size"] * train["gradient_accumulation_steps"]
    for rank, ids in samples.items():
        require(isinstance(ids, list) and len(ids) == count,
                f"sample_ids_by_rank[{rank}] must contain {count} ordered sample IDs")
        for item in ids:
            text(item, f"sample_ids_by_rank[{rank}]")
    validate_comparison(task["comparison"], task["metrics"])
    validate_budget(task)
    task["stages"] = ["adaptation", "precision"]
    task["required_checks"] = ["functional", "data", "numerics", "integrity", "final_contract"]
    return task


def validate_budget(task):
    budget = task["budget"]
    repetitions = task["comparison"]["base_repetitions"]
    fields(budget, "budget", ("gpus", "max_base_runs", "max_gpu_hours", "max_wall_seconds", "max_repair_rounds"),
           ("min_free_memory_mib",))
    integer(budget["gpus"], "budget.gpus")
    launch = task["base_launch"]
    if "gpu_uuids" in launch:
        ids = launch["gpu_uuids"]
        require(isinstance(ids, list) and len(ids) == budget["gpus"] > 0 and
                all(isinstance(uid, str) and uid.startswith("GPU-") for uid in ids)
                and len(set(ids)) == len(ids), "base_launch.gpu_uuids must identify each GPU once")
    if budget["gpus"] or "min_free_memory_mib" in budget:
        integer(budget.get("min_free_memory_mib"), "budget.min_free_memory_mib", 1 if budget["gpus"] else 0)
    integer(budget["max_base_runs"], "budget.max_base_runs", repetitions)
    integer(budget["max_repair_rounds"], "budget.max_repair_rounds")
    number(budget["max_gpu_hours"], "budget.max_gpu_hours")
    number(budget["max_wall_seconds"], "budget.max_wall_seconds", 0.001)
    worst_wall = repetitions * task["base_launch"]["timeout_seconds"]
    require(worst_wall <= budget["max_wall_seconds"], "BASE timeouts exceed max_wall_seconds")
    require(worst_wall * budget["gpus"] / 3600 <= budget["max_gpu_hours"],
            "BASE timeouts and GPU allocation exceed max_gpu_hours")
    if task["evidence_kind"] == "official_base":
        require(budget["gpus"] > 0, "official_base training requires a positive GPU allocation")
