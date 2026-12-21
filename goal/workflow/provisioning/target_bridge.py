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
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from task import TaskError
from task.runner import decode_json
from task.preflight import sha256_file
from goal.workflow.transfer import receive_snapshot, send_evidence
from goal.workflow.io import Blocked, save, sync_dir
from task.schema import canonical, fields, integer, number, require, text

from goal.workflow.provisioning.execution import (
    ISOLATION,
    ExecutionNotReady,
    check_readiness,
    load_manifest,
)


PROTOCOLS = ("1", "2")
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
    require(evidence_root.stat().st_uid == os.geteuid() and not evidence_root.stat().st_mode & 0o077,
            "TARGET launch evidence root must be private")
    manifest_digest = sha256_file(Path(template["provisioning"]))
    return {
        **template,
        "provisioning_digest": manifest_digest,
        "repository": repository,
        "python": python,
        "env": _environment(template["env"]),
        "sandbox": {"path": sandbox_path, "sha256": sandbox["sha256"]},
        "gpu": gpu,
        "evidence_root": evidence_root,
        "allowed_roots": _roots(template["allowed_roots"]),
    }


def _request(path, template, root):
    value = (decode_json(sys.stdin.buffer.readline(1024 * 1024)) if path == "-"
             else decode_json(_canonical(path, "--request", directory=False).read_text()))
    if path == "-":
        require(isinstance(value, dict) and value.get("provisioning_digest") == template["provisioning_digest"],
                "TARGET provisioning digest differs from Workflow")
    fields(value, "TARGET bridge request",
           ("schema_version", "key", "task_id", "run_id", "attempt_id", "candidate",
            "frozen", "freeze_digest", "collector", "expected", "repetitions",
            "evidence", "budget"), ("provisioning_digest",))
    require(value["schema_version"] in PROTOCOLS, "unsupported TARGET request schema_version")
    key = text(value["key"], "TARGET request key")
    require(len(key) == 64 and set(key) <= set("0123456789abcdef"),
            "TARGET request key must be a lowercase SHA-256")
    for name in ("task_id", "run_id", "attempt_id"):
        text(value[name], f"TARGET request {name}")
    candidate = value["candidate"]
    fields(candidate, "TARGET request candidate",
           ("id", "path", "snapshot_digest", "fingerprint"))
    if path == "-":
        # Private Judge paths are opaque here. Only use launch-owned destinations.
        candidate_path = root / key / "snapshot"
        candidate["path"] = str(candidate_path)
        value["evidence"] = str(template["evidence_root"] / key)
    else:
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
    budget = state["budget"]
    if state["schema_version"] == "1":
        wall = math.ceil(budget["wall_seconds"])
        budget = {"wall_seconds": wall, "gpu_seconds": wall * state["gpus"]}
    value = {
        "schema_version": state["schema_version"],
        "key": state["key"],
        "result": "found",
        "job_id": state["job_id"],
        "status": state["status"],
        "cleaned": state["cleaned"],
        "budget": budget,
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


def _deadline(start, limits):
    return min(limits["deadline_unix"],
               start + min(limits["remaining_wall_seconds"], limits["max_wall_seconds"]),
               start + min(limits["remaining_gpu_seconds"], limits["max_gpu_hours"] * 3600)
               / limits["gpus"])


def _group_empty(pid):
    try:
        os.killpg(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    return False


def _budget(state, end=None):
    started = state["started_unix"]
    elapsed = (time.time() if end is None else end) - started
    wall = max(state["budget"]["wall_seconds"], elapsed)
    return {"gpu_seconds": wall * state["gpus"], "wall_seconds": wall}


def _supervise(job, argv, deadline):
    """Detached launcher. Only this parent can attest wait status for Task."""
    result = {"status": "failed", "cleaned": False, "error": None}
    try:
        remaining = deadline - time.time()
        if remaining <= 0:
            result.update(cleaned=True, error="TARGET budget expired before Task launch")
            return
        limit = time.monotonic() + remaining
        try:
            task = subprocess.Popen(argv, stdin=subprocess.DEVNULL, start_new_session=True,
                                    env={**os.environ, "MODELADAPTER_TARGET_DEADLINE": str(deadline)})
        except OSError as exc:
            result.update(cleaned=True, error=f"cannot start TARGET task: {exc}")
            return
        try:
            code = task.wait(timeout=max(0, limit - time.monotonic()))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(task.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            task.wait()
            result["error"] = "TARGET budget expired, cleanup requires operator confirmation"
            return
        # A signal or nonzero exit cannot attest the nested sandbox's cleanup.
        if code == 0 and _group_empty(task.pid):
            result["cleaned"] = True
            if time.monotonic() <= limit and time.time() <= deadline:
                result["status"] = "succeeded"
            else:
                result["error"] = "TARGET task exceeded its budget"
        else:
            result["error"] = f"TARGET task exited {code}, cleanup unconfirmed"
    finally:
        save(job / "completion.json", {**result, "finished_unix": time.time()})


def _reconcile(state, request):
    if state["status"] in TERMINAL:
        return state
    pid, ticks = state.get("pid"), state.get("start_ticks")
    if not (type(pid) is int and pid > 0 and isinstance(ticks, str) and ticks.isdigit()
            and state.get("completion")):
        state.update(status="failed", cleaned=False, error="TARGET supervisor identity unknown")
        return state
    completion = Path(state["completion"])
    running = _alive(pid, ticks)
    if completion.is_file():
        result = decode_json(completion.read_bytes())
        end = result["finished_unix"]
        state.update(status=result["status"], cleaned=result["cleaned"],
                     error=result["error"], budget=_budget(state, end))
        record = Path(request["evidence"]) / "target-record.json"
        if state["status"] == "succeeded" and (
                not record.is_file() or record.is_symlink() or not result["cleaned"]
                or end > _deadline(state["started_unix"], request["budget"])):
            state.update(status="failed", error="missing evidence or expired TARGET")
    elif running:
        state.update(status=RUNNING, cleaned=False, budget=_budget(state))
    else:
        state.update(status="failed", cleaned=False, budget=_budget(state),
                     error="TARGET supervisor lost without cleanup confirmation")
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


def _submit(request, template, root, snapshot_stream=None):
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
        if snapshot_stream is not None:
            receive_snapshot(snapshot_stream, temporary / "snapshot", request["candidate"]["snapshot_digest"])
        _check_live(request)
        job_evidence = Path(request["evidence"])
        state = {
            "schema_version": request["schema_version"],
            "key": key,
            "job_id": "targetbridge-" + key[:32],
            "status": RUNNING,
            "cleaned": False,
            "budget": {"gpu_seconds": 0, "wall_seconds": 0},
            "gpus": request["budget"]["gpus"],
            "started_unix": time.time(),
            "completion": str(job / "completion.json"),
            "pid": None,
            "start_ticks": None,
            "stdout": str(job / "stdout.log"),
            "stderr": str(job / "stderr.log"),
            "error": None,
        }
        save(temporary / "request.json", request)
        save(temporary / "binding.json", _binding(request, template))
        save(temporary / "state.json", state)
        os.rename(temporary, job)
        sync_dir(root)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    stdout = (job / "stdout.log").open("xb")
    stderr = (job / "stderr.log").open("xb")
    argv = [str(template["python"]), "-I", "-B", "-c", TASK_LAUNCHER,
            str(template["repository"]), "target",
            "--frozen", request["frozen"], "--binding", str(job / "binding.json"),
            "--output", str(job_evidence)]
    try:
        deadline = _deadline(state["started_unix"], request["budget"])
        bootstrap = ("import sys;sys.path.insert(0,sys.argv[1]);"
                     "from goal.workflow.provisioning.target_bridge import _supervise,Path;"
                     "_supervise(Path(sys.argv[2]),sys.argv[4:],float(sys.argv[3]))")
        child = subprocess.Popen(
            [str(template["python"]), "-I", "-B", "-c", bootstrap,
             str(template["repository"]), str(job), str(deadline), *argv],
            cwd=template["repository"], env=template["env"],
            stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
            start_new_session=True)
    except OSError as exc:
        state.update(status="failed", cleaned=True,
                     error=f"cannot start TARGET task: {exc}")
        save(job / "state.json", state)
        return state
    finally:
        stdout.close()
        stderr.close()
    ticks = _start_ticks(child.pid)
    state.update(pid=child.pid, start_ticks=ticks)
    if ticks is None:
        state = _reconcile(state, request)
    save(job / "state.json", state)
    return state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", required=True)
    parser.add_argument("--template", required=True)
    parser.add_argument("operation", choices=("query", "submit", "fetch"))
    parser.add_argument("--request", required=True)
    args = parser.parse_args(argv)
    try:
        template = _template(args.template)
        root = _root(args.state)
        request = _request(args.request, template, root)
        lock = _lock(root)
        try:
            job = root / request["key"]
            state_path = job / "state.json"
            if not state_path.exists():
                require(not os.path.lexists(job), "TARGET job directory lost its state")
                if args.operation == "query":
                    print(canonical({
                        "schema_version": request["schema_version"],
                        "key": request["key"],
                        "result": "absent",
                    }).decode(), end="", flush=True)
                    return 0
                require(args.operation == "submit", "cannot fetch an unknown job")
                state = _submit(request, template, root,
                                sys.stdin.buffer if args.request == "-" else None)
            else:
                _saved_request(job, request)
                state = _reconcile(_read_state(state_path), request)
                save(state_path, state)
            if args.operation == "fetch":
                require(args.request == "-" and state["status"] == "succeeded" and state["cleaned"],
                        "TARGET evidence is unavailable")
                send_evidence(sys.stdout.buffer, Path(request["evidence"]), request)
                return 0
            print(canonical(_reply(state)).decode(), end="", flush=True)
            return 0
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
            lock.close()
    except (Blocked, ExecutionNotReady, TaskError, OSError, ValueError, KeyError, TypeError) as exc:
        print(f"TARGET bridge blocked: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
