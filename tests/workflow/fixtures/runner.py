"""Run the actual CLI with a CPU-only Goal executor in its Node child."""

import os
import shlex
import shutil
from pathlib import Path

from goal.workflow.io import Clawo, read


def runner_env(root, scenario):
    fixture = Path(__file__).with_name("clawo-cpu.mjs").resolve()
    wrapper = root / "node"
    if not wrapper.exists():
        node = shlex.quote(shutil.which("node"))
        wrapper.write_text(f'#!/bin/sh\nif [ "$1" = --version ]; then exec {node} --version; fi\n'
                           f'exec {node} --import={shlex.quote(fixture.as_uri())} "$@"\n')
        wrapper.chmod(0o700)
    return {**os.environ, "HOME": str(root), "PATH": str(root) + os.pathsep + os.environ["PATH"],
            "MODELADAPTER_TEST_MANAGED": scenario}


def runner_logs(root):
    return "\n".join(p.read_text() for p in root.glob("runs/*/runner.log"))[-12000:]


def owner(root, run):
    return Clawo(read(root / "runs" / run / "binding.json"))


def finished_run(root, run, pid=None):
    """Clawo can update HOME after terminal state publication. Wait for its owner to exit."""
    if pid is None:
        pid = int((root / "runs" / run / "owner.pid").read_text())
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        state, _ = owner(root, run).state()
        return state if state.get("state") in ("completed", "failed", "cancelled") else None
    return None
