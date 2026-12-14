"""Runnable operator adapter for the Workflow TARGET bridge protocol.

Deploy this module behind the operator's externally provisioned launch-role
wrapper. It delegates execution to the existing ``python -m task target`` path.
It does not create Linux roles, enter the candidate sandbox, or qualify the
cluster's GPU isolation.
"""

import argparse
import fcntl
import json
import math
import os
import signal
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from task import TaskError
from task.schema import canonical, fields, integer, number, require, text

from workflow.provisioning.execution import (
    ISOLATION,
    ExecutionNotReady,
    check_readiness,
    load_manifest,
)


PROTOCOL = "1"
TEMPLATE_VERSION = "1"
RUNNING = "running"
TERMINAL = {"succeeded", "failed", "cancelled"}
TASK_LAUNCHER = (
    "import runpy,sys;"
    "root=sys.argv.pop(1);"
    "sys.path.insert(0,root);"
    "runpy.run_module('task',run_name='__main__',alter_sys=True)"
)


def _canonical(value, name, *, directory=None):
    path = Path(text(value, name))
    require(path.is_absolute(), f"{name} must be absolute")
    try:
        resolved = path.resolve(strict=True)
    except OSError as exc:
        raise ExecutionNotReady(f"missing {name}: {path}") from exc
    require(resolved == path, f"{name} must be canonical: {path}")
    if directory is True:
        require(path.is_dir(), f"{name} must be a directory")
    elif directory is False:
        require(path.is_file(), f"{name} must be a file")
    return path


def _executable(value, name):
    """Keep the lexical venv path; resolving it changes the selected runtime."""
    path = Path(text(value, name))
    require(path.is_absolute() and ".." not in path.parts,
            f"{name} must be an absolute lexical path")
    require(path.is_file() and os.access(path, os.X_OK),
            f"{name} must name an executable file")
    return path


def _within(path, roots, name):
    require(any(path == root or root in path.parents for root in roots),
            f"{name} is outside the operator's allowed roots")


def _environment(value):
    require(isinstance(value, dict), "TARGET template env must be an object")
    for name, item in value.items():
        text(name, "TARGET template env name")
        text(item, f"TARGET template env.{name}")
        require("=" not in name and "\x00" not in name + item,
                "TARGET template env contains an unsafe value")
    return dict(value)


def _roots(value):
    fields(value, "TARGET template allowed_roots", ("candidate", "collector", "frozen"))
    result = {}
    for name in ("candidate", "collector", "frozen"):
        items = value[name]
        require(isinstance(items, list) and bool(items),
                f"TARGET template allowed_roots.{name} must be nonempty")
        result[name] = [
            _canonical(item, f"allowed_roots.{name}", directory=True) for item in items
        ]
    return result


def _template(path):
    template = json.loads(_canonical(path, "--template", directory=False).read_text())
    fields(template, "TARGET template",
           ("schema_version", "isolation", "repository", "python", "env", "sandbox",
            "gpu", "evidence_root", "allowed_roots", "provisioning"))
    require(template["schema_version"] == TEMPLATE_VERSION,
            "unsupported TARGET template schema_version")
    require(template["isolation"] == ISOLATION, f"TARGET template isolation must be {ISOLATION}")
    repository = _canonical(template["repository"], "TARGET template repository", directory=True)
    python = _executable(template["python"], "TARGET template python")
    sandbox = template["sandbox"]
    fields(sandbox, "TARGET template sandbox", ("path", "sha256"))
    sandbox_path = _canonical(sandbox["path"], "TARGET template sandbox.path", directory=False)
    require(os.access(sandbox_path, os.X_OK), "TARGET template sandbox is not executable")
    text(sandbox["sha256"], "TARGET template sandbox.sha256")
    gpu = template["gpu"]
    fields(gpu, "TARGET template gpu",
           ("visible_devices", "selected_uuids", "min_free_memory_mib"))
    require(isinstance(gpu["visible_devices"], list) and bool(gpu["visible_devices"])
            and all(isinstance(item, str) and item.isdigit() for item in gpu["visible_devices"]),
            "TARGET template gpu.visible_devices must be integer selectors")
    require(isinstance(gpu["selected_uuids"], list) and bool(gpu["selected_uuids"])
            and all(isinstance(item, str) and bool(item) for item in gpu["selected_uuids"]),
            "TARGET template gpu.selected_uuids must be nonempty strings")
    integer(gpu["min_free_memory_mib"], "TARGET template gpu.min_free_memory_mib", 1)
    evidence_root = _canonical(
        template["evidence_root"], "TARGET template evidence_root", directory=True)
    provisioning = load_manifest(
        _canonical(template["provisioning"], "TARGET template provisioning", directory=False))
    check_readiness(provisioning, process_role="launch")
    return {
        **template,
        "repository": repository,
        "python": python,
        "env": _environment(template["env"]),
        "sandbox": {"path": sandbox_path, "sha256": sandbox["sha256"]},
        "gpu": gpu,
        "evidence_root": evidence_root,
        "allowed_roots": _roots(template["allowed_roots"]),
    }


def _request(path, template):
    value = json.loads(_canonical(path, "--request", directory=False).read_text())
    fields(value, "TARGET bridge request",
           ("schema_version", "key", "task_id", "run_id", "attempt_id", "candidate",
            "frozen", "freeze_digest", "collector", "expected", "repetitions",
            "evidence", "budget"))
    require(value["schema_version"] == PROTOCOL, "unsupported TARGET request schema_version")
    key = text(value["key"], "TARGET request key")
    require(len(key) == 64 and set(key) <= set("0123456789abcdef"),
            "TARGET request key must be a lowercase SHA-256")
    for name in ("task_id", "run_id", "attempt_id"):
        text(value[name], f"TARGET request {name}")
    candidate = value["candidate"]
    fields(candidate, "TARGET request candidate",
           ("id", "path", "snapshot_digest", "fingerprint"))
    candidate_path = _canonical(candidate["path"], "TARGET request candidate.path", directory=True)
    _within(candidate_path, template["allowed_roots"]["candidate"],
            "TARGET request candidate.path")
    for name in ("id", "snapshot_digest", "fingerprint"):
        text(candidate[name], f"TARGET request candidate.{name}")
    frozen = _canonical(value["frozen"], "TARGET request frozen", directory=True)
    _within(frozen, template["allowed_roots"]["frozen"], "TARGET request frozen")
    text(value["freeze_digest"], "TARGET request freeze_digest")
    collector = value["collector"]
    fields(collector, "TARGET request collector", ("path", "sha256", "timeout_seconds"))
    collector_path = _canonical(collector["path"], "TARGET request collector.path", directory=False)
    _within(collector_path, template["allowed_roots"]["collector"],
            "TARGET request collector.path")
    text(collector["sha256"], "TARGET request collector.sha256")
    integer(collector["timeout_seconds"], "TARGET request collector.timeout_seconds", 1)
    expected = value["expected"]
    require(isinstance(expected, dict) and expected, "TARGET request expected must be nonempty")
    for name, item in expected.items():
        text(name, "TARGET request expected name")
        text(item, f"TARGET request expected.{name}")
    repetitions = value["repetitions"]
    fields(repetitions, "TARGET request repetitions", ("functional", "data", "numerics"))
    for name in ("functional", "data", "numerics"):
        integer(repetitions[name], f"TARGET request repetitions.{name}", 1)
    evidence = Path(text(value["evidence"], "TARGET request evidence"))
    require(evidence.is_absolute() and evidence.name == key
            and evidence.resolve(strict=False) == evidence,
            "TARGET request evidence must be canonical and named by key")
    _within(evidence, [template["evidence_root"]], "TARGET request evidence")
    budget = value["budget"]
    fields(budget, "TARGET request budget",
           ("gpus", "max_gpu_hours", "max_wall_seconds",
            "remaining_gpu_seconds", "remaining_wall_seconds", "deadline_unix"))
    integer(budget["gpus"], "TARGET request budget.gpus", 1)
    for name in ("max_gpu_hours", "max_wall_seconds",
                 "remaining_gpu_seconds", "remaining_wall_seconds"):
        number(budget[name], f"TARGET request budget.{name}", 0)
    number(budget["deadline_unix"], "TARGET request budget.deadline_unix")
    require(len(template["gpu"]["visible_devices"]) == budget["gpus"],
            "TARGET template GPU count differs from the request")
    require(len(template["gpu"]["selected_uuids"]) == budget["gpus"],
            "TARGET template GPU UUID count differs from the request")
    return value


def _binding(request, template):
    return {
        "schema_version": "1",
        "task_id": request["task_id"],
        "frozen": request["frozen"],
        "freeze_digest": request["freeze_digest"],
        "candidate": {
            "path": request["candidate"]["path"],
            "sha256": request["candidate"]["fingerprint"],
        },
        "candidate_id": request["candidate"]["id"],
        "collector": {
            "path": request["collector"]["path"],
            "sha256": request["collector"]["sha256"],
        },
        "sandbox": {
            "path": str(template["sandbox"]["path"]),
            "sha256": template["sandbox"]["sha256"],
        },
        "gpu": template["gpu"],
        "expected": request["expected"],
        "repetitions": request["repetitions"],
    }


def _publish(path, value):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + ".new")
    temporary.write_bytes(canonical(value))
    temporary.chmod(0o600)
    os.replace(temporary, path)


def _read_state(path):
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise ExecutionNotReady(f"cannot read TARGET bridge state: {exc}") from exc
    require(isinstance(value, dict) and value.get("key") and value.get("status")
            and value.get("job_id"), "TARGET bridge state is incomplete")
    return value


def _saved_request(job, request):
    saved = json.loads((job / "request.json").read_text())
    require(saved == request, "TARGET bridge saved request changed")
    return saved


def _check_live(request):
    budget = request["budget"]
    require(time.time() < budget["deadline_unix"]
            and budget["remaining_wall_seconds"] > 0
            and budget["remaining_gpu_seconds"] > 0,
            "TARGET request expired before submission")


def _reply(state):
    value = {
        "schema_version": PROTOCOL,
        "key": state["key"],
        "result": "found",
        "job_id": state["job_id"],
        "status": state["status"],
        "cleaned": state["cleaned"],
        "budget": {
            "gpu_seconds": state.get("budget", {}).get("gpu_seconds", 0),
            "wall_seconds": state.get("budget", {}).get("wall_seconds", 0),
        },
    }
    return value


def _start_ticks(pid):
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="ascii")
        tail = raw.rsplit(")", 1)[1].split()
        return tail[19]
    except (OSError, UnicodeError, IndexError):
        return None


def _alive(pid, ticks):
    return isinstance(pid, int) and pid > 0 and isinstance(ticks, str) \
        and _start_ticks(pid) == ticks


def _stop(pid, ticks):
    if _alive(pid, ticks):
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 2
    while _alive(pid, ticks) and time.monotonic() < deadline:
        time.sleep(0.02)
    return not _alive(pid, ticks)


def _budget(state):
    started = state.get("started_unix")
    wall = 0 if not isinstance(started, (int, float)) else max(0, math.ceil(time.time() - started))
    gpus = state.get("gpus", 0)
    return {"gpu_seconds": wall * gpus, "wall_seconds": wall}


def _reconcile(state, request, *, stop_over_budget=True):
    if state["status"] in TERMINAL:
        return state
    pid, ticks = state.get("pid"), state.get("start_ticks")
    running = _alive(pid, ticks)
    if running and stop_over_budget:
        budget = _budget(state)
        limits = request["budget"]
        expired = time.time() >= limits["deadline_unix"] \
            or budget["wall_seconds"] > limits["remaining_wall_seconds"] \
            or budget["gpu_seconds"] > limits["remaining_gpu_seconds"]
        if expired:
            cleaned = _stop(pid, ticks)
            state.update(status="failed", cleaned=cleaned, budget=_budget(state),
                         error="TARGET bridge budget expired; process group stopped")
            return state
    evidence = Path(request["evidence"])
    record = evidence / "target-record.json"
    if running:
        state.update(status=RUNNING, cleaned=False, budget=_budget(state))
        return state
    if record.is_file() and not record.is_symlink():
        state.update(status="succeeded", cleaned=True, budget=_budget(state), error=None)
        return state
    stderr = Path(state.get("stderr", ""))
    detail = ""
    if stderr.is_file():
        try:
            detail = stderr.read_text(errors="replace")[-2000:].strip()
        except OSError:
            pass
    state.update(status="failed", cleaned=True, budget=_budget(state),
                 error=f"TARGET process exited without protected evidence"
                       + (f": {detail}" if detail else ""))
    return state


def _root(path):
    root = _canonical(path, "--state", directory=True)
    info = root.stat()
    require(stat.S_IMODE(info.st_mode) == 0o700 and info.st_uid == os.getuid()
            and info.st_gid == os.getgid(),
            "TARGET bridge state root must be private and owned by the launch role")
    return root


def _lock(root):
    handle = (root / ".bridge.lock").open("a+b")
    fcntl.flock(handle, fcntl.LOCK_EX)
    return handle


def _submit(request, template, root):
    key = request["key"]
    job = root / key
    state_path = job / "state.json"
    if state_path.exists():
        _saved_request(job, request)
        return _reconcile(_read_state(state_path), request)
    _check_live(request)
    evidence = Path(request["evidence"])
    require(not os.path.lexists(evidence), "TARGET evidence already exists before submission")
    temporary = Path(tempfile.mkdtemp(prefix=f".{key}.", dir=root))
    try:
        job_evidence = Path(request["evidence"])
        state = {
            "schema_version": PROTOCOL,
            "key": key,
            "job_id": "targetbridge-" + key[:32],
            "status": RUNNING,
            "cleaned": False,
            "budget": {"gpu_seconds": 0, "wall_seconds": 0},
            "gpus": request["budget"]["gpus"],
            "started_unix": time.time(),
            "pid": None,
            "start_ticks": None,
            "stdout": str(job / "stdout.log"),
            "stderr": str(job / "stderr.log"),
            "error": None,
        }
        _publish(temporary / "request.json", request)
        _publish(temporary / "binding.json", _binding(request, template))
        _publish(temporary / "state.json", state)
        os.rename(temporary, job)
    finally:
        if temporary.exists():
            temporary.rmdir() if not any(temporary.iterdir()) else None
    stdout = (job / "stdout.log").open("xb")
    stderr = (job / "stderr.log").open("xb")
    argv = [str(template["python"]), "-I", "-B", "-c", TASK_LAUNCHER,
            str(template["repository"]), "target",
            "--frozen", request["frozen"], "--binding", str(job / "binding.json"),
            "--output", str(job_evidence)]
    try:
        child = subprocess.Popen(
            argv, cwd=template["repository"], env=template["env"],
            stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
            start_new_session=True)
    except OSError as exc:
        state.update(status="failed", cleaned=True,
                     error=f"cannot start TARGET task: {exc}")
        _publish(job / "state.json", state)
        return state
    finally:
        stdout.close()
        stderr.close()
    ticks = _start_ticks(child.pid)
    state.update(pid=child.pid, start_ticks=ticks)
    _publish(job / "state.json", state)
    return _reconcile(state, request)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", required=True)
    parser.add_argument("--template", required=True)
    parser.add_argument("operation", choices=("query", "submit"))
    parser.add_argument("--request", required=True)
    args = parser.parse_args(argv)
    try:
        template = _template(args.template)
        request = _request(args.request, template)
        root = _root(args.state)
        lock = _lock(root)
        try:
            job = root / request["key"]
            state_path = job / "state.json"
            if not state_path.exists():
                if args.operation == "query":
                    print(canonical({
                        "schema_version": PROTOCOL,
                        "key": request["key"],
                        "result": "absent",
                    }).decode(), end="", flush=True)
                    return 0
                state = _submit(request, template, root)
            else:
                _saved_request(job, request)
                state = _reconcile(_read_state(state_path), request)
                if args.operation == "query" or args.operation == "submit":
                    _publish(state_path, state)
            print(canonical(_reply(state)).decode(), end="", flush=True)
            return 0
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
            lock.close()
    except (ExecutionNotReady, TaskError, OSError, ValueError, KeyError, TypeError) as exc:
        print(f"TARGET bridge blocked: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
