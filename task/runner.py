"""Invoke the bound BASE Python entrypoint and collect short-run evidence.

The entrypoint (or an audited probe integrated into it) writes the collection
protocol described in task/README.md. The runner never substitutes synthetic
metrics for a failed official command.
"""

import json
import math
import os
import signal
import shutil
import struct
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from task import TaskError
from task.preflight import check_identities
from task.schema import canonical, finite_scalar, integer, require


def effective_configuration(contract):
    return {"training": contract["training"],
            "assets": {key: value["sha256"] for key, value in contract["assets"].items()}}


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


def read_json(path):
    try:
        return decode_json(path.read_text())
    except (OSError, ValueError) as exc:
        raise TaskError(f"missing or invalid BASE artifact {path}: {exc}") from exc


def validate_metric_values(values, declared, required, key):
    require(isinstance(values, dict), f"BASE metrics must be a mapping at {key}")
    require(required <= values.keys() <= declared.keys(),
            f"BASE missing required or unknown metrics at {key}")
    for name, value in values.items():
        require(finite_scalar(value), f"non-finite/invalid BASE metric {name} at {key}")


def collect(attempt, contract):
    expected = ["metrics.jsonl", "samples.json", "effective.json", "stdout.log", "stderr.log", "invocation.json",
                *(["gpu-guard.json"] if contract["budget"]["gpus"] else []),
                *contract["base_launch"]["artifacts"]]
    for relative in expected:
        path = attempt / relative
        require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1,
                f"missing or unsafe BASE artifact: {path}")
    require(canonical(read_json(attempt / "effective.json")) == canonical(effective_configuration(contract)),
            "BASE effective configuration does not match frozen training/assets")
    require(canonical(read_json(attempt / "samples.json")) == canonical(contract["training"]["sample_ids_by_rank"]),
            "BASE sample sequence does not match the frozen per-rank plan")
    if contract["budget"]["gpus"]:
        guard = read_json(attempt / "gpu-guard.json")
        require(guard.get("status") == "idle", "BASE GPU launch guard did not prove an idle device")
        require(guard.get("requested_devices") == contract["gpu_inventory"]["visible_devices"],
                "BASE GPU launch guard device selectors do not match the frozen contract")
        require(guard.get("selected_uuids") == contract["gpu_inventory"]["selected_uuids"],
                "BASE GPU launch guard physical devices do not match the frozen contract")
        require(guard.get("selected_compute_apps") == [],
                "BASE GPU launch guard observed a compute process on a selected device")
        floor = contract["budget"]["min_free_memory_mib"]
        require(guard.get("min_free_memory_mib") == floor and
                [row["uuid"] for row in guard["selected_rows"]] == guard["selected_uuids"] and
                all(row["memory_free_mib"] >= floor and row["utilization_gpu_percent"] == 0
                    for row in guard["selected_rows"]),
                "BASE GPU launch guard snapshot does not meet the frozen memory and utilization policy")
    try:
        lines = (attempt / "metrics.jsonl").read_text().splitlines()
        records = [decode_json(line) for line in lines]
    except (OSError, ValueError) as exc:
        raise TaskError(f"invalid BASE metrics.jsonl: {exc}") from exc
    train = contract["training"]
    expected_keys = {(step, rank) for step in range(train["start_step"], train["start_step"] + train["steps"])
                     for rank in range(train["world_size"])}
    observed = {}
    v2 = contract["schema_version"] == "2"
    declared = contract["metrics"] if v2 else {}
    required = {name for name, spec in declared.items() if spec["required"]}
    record_fields = {"step", "rank", "metrics"} if v2 else {"step", "rank", "loss", "grad_norm", "lr", "gradients"}
    for record in records:
        require(isinstance(record, dict) and set(record) == record_fields,
                "BASE metrics record must contain step, rank, metrics" if v2 else
                "BASE metrics record must contain step, rank, loss, grad_norm, lr, gradients")
        require(type(record["step"]) is int and type(record["rank"]) is int,
                "BASE metric step/rank must be integers")
        key = record["step"], record["rank"]
        require(key in expected_keys and key not in observed, f"unexpected or duplicate BASE step/rank: {key}")
        if v2:
            validate_metric_values(record["metrics"], declared, required, key)
            observed[key] = record
            continue
        require(isinstance(record["gradients"], dict) and
                set(record["gradients"]) == set(train["gradient_capture"]),
                f"BASE missing or unexpected gradient channels at {key}")
        for name, value in [(name, record[name]) for name in ("loss", "grad_norm", "lr")] + list(record["gradients"].items()):
            require(type(value) in (int, float) and math.isfinite(value), f"non-finite/missing BASE metric {name} at {key}")
            try:
                require(math.isfinite(struct.unpack("!f", struct.pack("!f", value))[0]),
                        f"BASE metric is not a finite FP32 scalar: {name}")
            except OverflowError as exc:
                raise TaskError(f"BASE metric overflows FP32: {name}") from exc
        observed[key] = record
    require(set(observed) == expected_keys, "BASE metrics are missing required steps/ranks")
    return [observed[key] for key in sorted(observed)]


def fp32_signature(records):
    return [[record["step"], record["rank"],
             *[struct.pack("!f", record[key]).hex() for key in ("loss", "grad_norm", "lr")],
             {key: struct.pack("!f", value).hex() for key, value in sorted(record["gradients"].items())}]
            for record in records]


def check_gpu_launch(gpu_inventory, min_free_memory_mib, attempt):
    """Record a prelaunch snapshot and reject busy, mismapped, or undersized GPUs.

    The check intentionally uses container-local CUDA_VISIBLE_DEVICES selectors
    for the forthcoming process. NVML UUIDs are only an observation used to
    reject aliasing and record which physical device was checked; they are not
    substituted into the launch environment. Every outcome, including a failed
    check, is persisted in the attempt before the error is raised.
    """
    requested = gpu_inventory["visible_devices"]
    selected = gpu_inventory["selected_uuids"]
    query_env = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"}
    started_at = datetime.now(timezone.utc)
    evidence = {"schema_version": "2", "status": "checking", "requested_devices": requested,
                "selected_uuids": selected, "selected_rows": [], "inventory": [],
                "compute_apps": [], "selected_compute_apps": [],
                "min_free_memory_mib": min_free_memory_mib, "performance_may_be_affected": None,
                "inventory_command": None, "apps_command": None,
                "failure": None, "checked_at": started_at.isoformat()}

    def finish():
        evidence["guard_elapsed_seconds"] = (time.monotonic() - guard_started)
        evidence["checked_at"] = datetime.now(timezone.utc).isoformat()
        (attempt / "gpu-guard.json").write_bytes(canonical(evidence))

    def command(argv):
        command_started = time.monotonic()
        try:
            result = subprocess.run(argv, env=query_env, capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.SubprocessError) as exc:
            observation = {"argv": argv, "elapsed_seconds": time.monotonic() - command_started,
                           "error": f"{type(exc).__name__}: {exc}"}
            partial_stdout = getattr(exc, "stdout", None)
            partial_stderr = getattr(exc, "stderr", None)
            if partial_stdout is not None:
                observation["partial_stdout"] = (
                    partial_stdout.decode("utf-8", errors="replace")
                    if isinstance(partial_stdout, bytes) else str(partial_stdout))
            if partial_stderr is not None:
                observation["partial_stderr"] = (
                    partial_stderr.decode("utf-8", errors="replace")
                    if isinstance(partial_stderr, bytes) else str(partial_stderr))
            return observation, None
        observation = {"argv": argv, "elapsed_seconds": time.monotonic() - command_started,
                       "returncode": result.returncode, "stdout": result.stdout,
                       "stderr": result.stderr}
        if result.returncode != 0:
            # Keep the raw failed command in gpu-guard.json before the caller
            # raises.  A failed inventory is evidence of a blocked launch, not
            # a reason to lose the diagnostic record.
            return observation, None
        return observation, result.stdout

    def command_failure(name, observation):
        if observation.get("error"):
            return f"GPU launch guard blocked: {name} failed: {observation['error']}"
        if "returncode" in observation:
            return f"GPU launch guard blocked: {name} exited {observation['returncode']}"
        return f"GPU launch guard blocked: {name} produced no output"

    guard_started = time.monotonic()
    try:
        integer(min_free_memory_mib, "min_free_memory_mib", 1)
        executable = shutil.which("nvidia-smi")
        require(executable is not None, "GPU launch guard blocked: nvidia-smi is unavailable")
        evidence["executable"] = executable
        inventory_observation, inventory_stdout = command(
            [executable, "--query-gpu=index,uuid,memory.used,memory.free,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"])
        evidence["inventory_command"] = inventory_observation
        require(inventory_stdout is not None,
                command_failure("inventory", inventory_observation))
        apps_observation, apps_stdout = command(
            [executable, "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
             "--format=csv,noheader,nounits"])
        evidence["apps_command"] = apps_observation
        require(apps_stdout is not None, command_failure("compute-app inventory", apps_observation))

        rows = []
        by_uuid = {}
        by_index = {}
        for raw in inventory_stdout.splitlines():
            fields = [item.strip() for item in raw.split(",")]
            require(len(fields) == 6 and fields[0].isascii() and fields[0].isdigit() and fields[1],
                    "GPU launch guard blocked: invalid nvidia-smi inventory")
            index, uuid, used, free, total, utilization = fields
            require(all(value.isascii() and value.isdigit() for value in fields[2:]),
                    "GPU launch guard blocked: invalid memory or utilization inventory")
            used, free, total, utilization = map(int, (used, free, total, utilization))
            require(total > 0 and used <= total and free <= total and utilization <= 100,
                    "GPU launch guard blocked: invalid memory or utilization inventory")
            row = {"index": index, "uuid": uuid, "memory_used_mib": used, "memory_free_mib": free,
                   "memory_total_mib": total, "utilization_gpu_percent": utilization}
            rows.append(row)
            evidence["inventory"] = rows
            by_uuid[row["uuid"]] = row
            by_index[row["index"]] = row
        compute_apps = []
        for raw in apps_stdout.splitlines():
            if not raw.strip() or raw.strip().lower().startswith("no running processes"):
                continue
            fields = [item.strip() for item in raw.split(",")]
            require(len(fields) >= 2 and fields[0],
                    "GPU launch guard blocked: invalid compute-app inventory")
            compute_apps.append({"gpu_uuid": fields[0], "pid": fields[1],
                                 "process_name": fields[2] if len(fields) > 2 else "",
                                 "used_memory": fields[3] if len(fields) > 3 else ""})
            evidence["compute_apps"] = compute_apps
        selected_compute_apps = [app for app in compute_apps if app["gpu_uuid"] in selected]
        evidence["selected_compute_apps"] = selected_compute_apps
        evidence["performance_may_be_affected"] = bool(compute_apps) or any(
            row["memory_used_mib"] or row["utilization_gpu_percent"] for row in rows)

        require(rows and len(by_uuid) == len(by_index) == len(rows),
                "GPU launch guard blocked: invalid or duplicate device inventory")
        require(len(requested) == len(selected) == len(set(selected)) and selected,
                "GPU launch guard blocked: invalid frozen GPU mapping")
        for token, expected_uuid in zip(requested, selected):
            row = by_uuid.get(token) or by_index.get(token)
            require(row is not None and row["uuid"] == expected_uuid,
                    f"GPU launch guard blocked: device mapping changed for {token}")
            evidence["selected_rows"].append(row)
        require(not selected_compute_apps,
                "GPU launch guard blocked: selected device has a compute process")
        for row in evidence["selected_rows"]:
            require(row["utilization_gpu_percent"] == 0,
                    f"GPU launch guard blocked: selected device is busy ({row['uuid']})")
            require(row["memory_free_mib"] >= min_free_memory_mib,
                    f"GPU launch guard blocked: insufficient free memory on {row['uuid']}: "
                    f"{row['memory_free_mib']} MiB available, {min_free_memory_mib} MiB required")
        evidence["status"] = "idle"
        finish()
        return evidence
    except BaseException as exc:
        evidence["status"] = "blocked"
        evidence["failure"] = {"type": type(exc).__name__, "message": str(exc)}
        try:
            finish()
        except OSError as write_exc:
            raise TaskError(f"GPU launch guard blocked and evidence could not be saved: {write_exc}") from exc
        raise


def _stop_group(process):
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def run_base(contract, baseline, contract_path):
    baseline.mkdir()
    started = time.monotonic()
    repetitions = contract["comparison"]["base_repetitions"]
    legacy = contract["schema_version"] == "1"
    deterministic = legacy and contract["comparison"]["mode"] == "deterministic"
    signatures = []
    runs = []
    for index in range(repetitions):
        check_identities(contract)
        attempt = baseline / f"run-{index + 1:03d}"
        attempt.mkdir()
        cache = attempt / "runtime"
        cache.mkdir()
        substitutions = {"output_dir": str(attempt), **{name: str(contract["training"][name])
                         for name in ("seed", "start_step", "steps")},
                         **{name: value["path"] for name, value in contract["assets"].items()}}
        launch = contract["base_launch"]
        argv = [contract["base_env"]["python"], "-B", launch["entrypoint"],
                *[arg.format_map(substitutions) for arg in launch["args"]]]
        env = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "PYTHONNOUSERSITE": "1",
               "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": "",
               **launch["env"], "HOME": str(cache), "TMPDIR": str(cache),
               "XDG_CACHE_HOME": str(cache), "HF_HOME": str(cache), "TORCH_HOME": str(cache),
               "MODELADAPTER_CONTRACT": str(contract_path)}
        timeout = launch["timeout_seconds"]
        invocation = {"argv": argv, "cwd": launch["cwd"], "env": env,
                      "timeout_seconds": timeout, "side": "BASE", "ordinal": index + 1,
                      "evidence_kind": contract["evidence_kind"]}
        (attempt / "invocation.json").write_bytes(canonical(invocation))
        run_started = time.monotonic()
        process = None
        spawned_at = None
        guard_elapsed = 0.0
        guard_status = None
        performance_may_be_affected = False
        try:
            if contract["budget"]["gpus"]:
                # Deliberately the last operation before Popen: no BASE
                # Python/Torch code has loaded CUDA when the guard runs.
                guard_started = time.monotonic()
                try:
                    guard = check_gpu_launch(contract["gpu_inventory"],
                                            contract["budget"]["min_free_memory_mib"], attempt)
                except BaseException:
                    guard_elapsed = time.monotonic() - guard_started
                    guard_status = "blocked"
                    raise
                guard_elapsed = time.monotonic() - guard_started
                guard_status = guard["status"]
                performance_may_be_affected = guard["performance_may_be_affected"]
            # Recheck the whole-preparation deadline after the guard. Slow
            # inspection or hashing must consume the wall budget, not be
            # treated as free time outside it.
            remaining = contract["budget"]["max_wall_seconds"] - (time.monotonic() - started)
            require(remaining > 0, "BASE wall-time budget exhausted before invocation")
            timeout = min(launch["timeout_seconds"], remaining)
            invocation["timeout_seconds"] = timeout
            (attempt / "invocation.json").write_bytes(canonical(invocation))
            with (attempt / "stdout.log").open("wb") as stdout, (attempt / "stderr.log").open("wb") as stderr:
                spawned_at = time.monotonic()
                process = subprocess.Popen(argv, cwd=launch["cwd"], env=env,
                                           stdout=stdout, stderr=stderr, start_new_session=True)
                try:
                    exit_code = process.wait(timeout=timeout)
                except subprocess.TimeoutExpired as exc:
                    _stop_group(process)
                    invocation["status"] = "timeout"
                    raise TaskError(f"BASE timed out after {timeout:.3f}s; process group killed; evidence: {attempt}") from exc
                try:
                    os.killpg(process.pid, 0)
                except ProcessLookupError:
                    pass
                else:
                    _stop_group(process)
                    invocation["status"] = "orphaned_descendants"
                    raise TaskError(f"BASE left child processes running; process group killed; evidence: {attempt}")
        except OSError as exc:
            raise TaskError(f"cannot invoke BASE: {exc}; evidence: {attempt}") from exc
        except BaseException:
            if process is not None:
                _stop_group(process)
            raise
        finally:
            # Guard/inspection time is not GPU subprocess time. If no child
            # was spawned, allocated GPU-hours are zero.
            elapsed = 0.0 if process is None else time.monotonic() - spawned_at
            outcome = None if process is None else process.returncode
            if "status" not in invocation:
                if process is None:
                    invocation["status"] = "blocked_before_launch"
                else:
                    invocation["status"] = "exit_0" if outcome == 0 else "failed"
            invocation.update(exit_code=outcome, wall_seconds=elapsed,
                              allocated_gpu_hours=elapsed * contract["budget"]["gpus"] / 3600,
                              guard_elapsed_seconds=guard_elapsed, guard_status=guard_status)
            (attempt / "invocation.json").write_bytes(canonical(invocation))
        check_identities(contract)
        require(exit_code == 0, f"BASE failed with exit {exit_code}; evidence: {attempt}")
        records = collect(attempt, contract)
        if legacy:
            signatures.append(fp32_signature(records))
        runs.append({"path": attempt.name, "exit_code": exit_code,
                     "performance_may_be_affected": performance_may_be_affected,
                     "wall_seconds": invocation["wall_seconds"],
                     "attempt_wall_seconds": time.monotonic() - run_started,
                     "allocated_gpu_hours": invocation["allocated_gpu_hours"]})
    if deterministic:
        require(all(value == signatures[0] for value in signatures[1:]),
                "BASE is not reproducible in FP32 bits; freeze blocked (do not invent tolerances)")
    elapsed = time.monotonic() - started
    require(elapsed <= contract["budget"]["max_wall_seconds"], "BASE exceeded max_wall_seconds")
    allocated = sum(run["allocated_gpu_hours"] for run in runs)
    require(allocated <= contract["budget"]["max_gpu_hours"], "BASE exceeded max_gpu_hours")
    summary = {"schema_version": contract["schema_version"], "evidence_kind": contract["evidence_kind"], "runs": runs,
               "base_invocations": len(runs), "wall_seconds": elapsed, "allocated_gpu_hours": allocated,
               "performance_may_be_affected": any(run["performance_may_be_affected"] for run in runs),
               "gpu_time_measurement": "allocated GPUs × subprocess wall time; not scheduler-measured GPU busy time",
               "determinism_confirmed": deterministic}
    (baseline / "summary.json").write_bytes(canonical(summary))
    return summary
