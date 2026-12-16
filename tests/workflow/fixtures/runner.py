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
