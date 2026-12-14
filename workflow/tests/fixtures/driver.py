"""Trusted CPU scheduler fixture, candidate binder, and crash-test instrumentation."""

import json
import os
import signal
import sys
from pathlib import Path


def publish(path, value):
    tmp = path.with_name(f".{path.name}-{os.getpid()}")
    with tmp.open("x") as stream:
        json.dump(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def checkpoint(directory, marker, pid):
    publish(directory / marker, {"pid": pid})
    # Stop before returning to the real Clawo verifier. The test kills the stopped process.
    os.kill(pid, signal.SIGSTOP)


def scheduler(op, key):
    root = Path(os.environ["MODELADAPTER_JUDGE_ROOT"])
    directory = root / "runs" / os.environ["MODELADAPTER_RUN_ID"]
    plan = json.loads((directory / "plan.json").read_text()).get("scheduler")
    path = directory / f"job-{key}.json"
    if op == "query":
        if plan == "ambiguous":
            return 2
        if not path.exists():
            print(json.dumps({"result": "absent", "key": key}))
            return 0
    else:
        assert key in json.loads((directory / "attempts.json").read_text())["jobs"]
        assert not path.exists(), "duplicate scheduler submission"
        publish(path, {"result": "found", "key": key, "job_id": "job-" + key[:10],
                       "status": "failed" if plan == "failed" else "succeeded", "cleaned": plan != "unclean"})
        with (directory / "scheduler.jsonl").open("a") as stream:
            stream.write(json.dumps(key) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        if plan == "interrupt":
            checkpoint(directory, "submitted", os.getppid())
        if plan in ("lost-reply", "interrupt"):
            return 2
    print(path.read_text())
    return 0


def select(directory, candidate):
    from judge.bindings import snapshot_digest
    from judge.receipts import lock

    with lock(directory / ".runtime.lock"):
        record = json.loads((directory / "run.json").read_text())
        record["current_candidate"] = {"candidate_id": candidate, "snapshot_digest": snapshot_digest(
            directory / "snapshots" / candidate)}
        record["attempts"] = {}
        publish(directory / "run.json", record)


def dispatch(entry, *args):
    import runpy
    import subprocess

    directory = Path(args[1]) / "runs" / args[2]
    expected = json.loads((directory / "plan.json").read_text()).get("interrupt_receipt")
    run_command = subprocess.run

    def pause_after_real_judge(argv, *positional, **options):
        result = run_command(argv, *positional, **options)
        if expected == args[-1] and argv[1:5] == ["-s", "-B", "-m", "judge"]:
            record = json.loads((directory / "run.json").read_text())
            receipt = (directory / "receipts" / record["current_candidate"]["candidate_id"] / expected /
                       record["attempts"][expected]["attempt_id"] / "receipt.json")
            assert result.returncode == 0 and receipt.is_file(), result.stdout + result.stderr
            checkpoint(directory, "published", os.getpid())
        return result

    subprocess.run = pause_after_real_judge
    sys.argv = [entry, *args]
    runpy.run_path(entry, run_name="__main__")


if __name__ == "__main__":
    operation, *args = sys.argv[1:]
    if operation == "dispatch":
        dispatch(*args)
    elif operation == "select":
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
        select(Path(args[0]), args[1])
    elif operation in ("query", "submit") and len(args) == 2 and args[0] == "--key":
        raise SystemExit(scheduler(operation, args[1]))
    else:
        raise SystemExit(2)
