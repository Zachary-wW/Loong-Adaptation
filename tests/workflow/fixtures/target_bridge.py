"""CPU-only bridge fixture. It exercises the protocol with real Task evidence."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[3]
if str(REPOSITORY) not in sys.path:
    sys.path.insert(0, str(REPOSITORY))

from task.schema import canonical, fields, require
from goal.workflow.transfer import receive_snapshot, send_evidence
from tests.target_fixture import portable_target_command


def publish(path, value):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    temporary = path.with_suffix(".new")
    temporary.write_bytes(canonical(value))
    temporary.chmod(0o600)
    os.replace(temporary, path)


def read(path):
    return json.loads(Path(path).read_text())


def state_for(request, template, scenario):
    key = request["key"]
    job_id = "bridge-" + key[:32]
    evidence = Path(request["evidence"])
    base = {"schema_version": "1", "key": key, "result": "found",
            "job_id": job_id, "status": "succeeded", "cleaned": True,
            "budget": {"gpu_seconds": template.get("gpu_seconds", 1),
                       "wall_seconds": template.get("wall_seconds", 1)}}
    if scenario == "failed":
        base.update(status="failed")
    if scenario == "cancelled":
        base.update(status="cancelled")
    if scenario == "unclean":
        base["cleaned"] = False
    if scenario == "budget":
        base["budget"]["gpu_seconds"] = template["gpu_seconds"]
    return base


def binding(request, template):
    return {
        "schema_version": "1",
        "task_id": request["task_id"],
        "frozen": request["frozen"],
        "freeze_digest": request["freeze_digest"],
        "candidate": {"path": request["candidate"]["path"],
                      "sha256": request["candidate"]["fingerprint"]},
        "candidate_id": request["candidate"]["id"],
        "collector": {"path": request["collector"]["path"],
                      "sha256": request["collector"]["sha256"]},
        "sandbox": template["sandbox"],
        "gpu": template["gpu"],
        "expected": request["expected"],
        "repetitions": request["repetitions"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", required=True)
    parser.add_argument("--template", required=True)
    parser.add_argument("operation", choices=("query", "submit", "fetch"))
    parser.add_argument("--request", required=True)
    args = parser.parse_args()
    request = json.loads(sys.stdin.buffer.readline()) if args.request == "-" else read(args.request)
    template = read(args.template)
    state_root = Path(args.state)
    require(state_root.is_absolute() and state_root.is_dir(), "bridge state root is missing")
    state_path = state_root / request["key"] / "state.json"
    scenario = template.get("scenario", "normal")
    if args.request == "-":
        request["evidence"] = str(state_path.parent / "evidence")
        request["candidate"]["path"] = str(state_path.parent / "snapshot")
    if args.operation == "fetch":
        if scenario == "truncated":
            sys.stdout.buffer.write(canonical(request["key"]) + b"10\nshort")
            return 0
        send_evidence(sys.stdout.buffer, Path(request["evidence"]), request)
        return 0
    if args.operation == "query":
        if not state_path.exists():
            print(canonical({"schema_version": "1", "key": request["key"],
                             "result": "absent"}).decode(), end="")
            return 0
        print(canonical(read(state_path)).decode(), end="")
        return 0

    if state_path.exists():
        print(canonical(read(state_path)).decode(), end="")
        return 0
    evidence = Path(request["evidence"])
    require(not os.path.lexists(evidence), "fixture evidence already exists")
    running = {"schema_version": "1", "key": request["key"], "result": "found",
               "job_id": "bridge-" + request["key"][:32], "status": "running",
               "cleaned": False, "budget": {"gpu_seconds": 0, "wall_seconds": 0}}
    publish(state_path, running)
    job_root = state_path.parent
    if args.request == "-":
        receive_snapshot(sys.stdin.buffer, job_root / "snapshot", request["candidate"]["snapshot_digest"])
    binding_path = job_root / "binding.json"
    publish(binding_path, binding(request, template))
    evidence.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    environment = {**os.environ, **template["env"]}
    argv = portable_target_command(
        ["target", "--frozen", request["frozen"], "--binding", str(binding_path),
         "--output", str(evidence)],
        job_root / "devices")
    started = time.monotonic()
    child = subprocess.run(argv, cwd=template["repository"], env=environment,
                           capture_output=True, text=True, timeout=60)
    elapsed = max(0.001, time.monotonic() - started)
    completed = state_for(request, template, scenario)
    completed["budget"]["wall_seconds"] = max(1, int(elapsed))
    if scenario not in ("failed", "cancelled") and child.returncode != 0:
        completed.update(status="failed", cleaned=True)
    publish(state_path, completed)
    if child.returncode != 0 and scenario == "normal":
        sys.stderr.write(child.stdout + child.stderr)
    if scenario == "lost_submit":
        return 2
    print(canonical(completed).decode(), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
