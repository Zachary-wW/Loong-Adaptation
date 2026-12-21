"""Pause a real Workflow dispatch after Judge publishes a receipt."""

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


def dispatch(entry, *args):
    import runpy
    import subprocess

    directory = Path(args[1]) / "runs" / args[2]
    check = args[-1]
    run_command = subprocess.run

    def pause_after_real_judge(argv, *positional, **options):
        result = run_command(argv, *positional, **options)
        if argv[1:5] == ["-s", "-B", "-m", "judge"]:
            record = json.loads((directory / "run.json").read_text())
            receipt = (directory / "receipts" / record["current_candidate"]["candidate_id"] / check /
                       record["attempts"][check]["attempt_id"] / "receipt.json")
            assert result.returncode == 0 and receipt.is_file(), result.stdout + result.stderr
            checkpoint(directory, "published", os.getpid())
        return result

    subprocess.run = pause_after_real_judge
    sys.argv = [entry, *args]
    runpy.run_path(entry, run_name="__main__")


if __name__ == "__main__":
    dispatch(*sys.argv[1:])
