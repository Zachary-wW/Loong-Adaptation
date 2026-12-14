"""Prove that patching the initial TARGET workspace yields the verified snapshot."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from .errors import DeliveryError
from .io import require
from .snapshot import judge_snapshot_digest, task_fingerprint


def tree_files(root: Path, label: str) -> list[Path]:
    root = root.resolve(strict=True)
    require(root.is_dir() and not root.is_symlink(), f"{label} must be a regular directory")
    paths = sorted(root.rglob("*"))
    require(paths, f"{label} is empty")
    for path in paths:
        relative = path.relative_to(root)
        require(".git" not in relative.parts, f"{label} contains .git: {relative}")
        require(not path.is_symlink(), f"{label} contains a symlink: {relative}")
        require(path.is_dir() or path.is_file(), f"{label} contains a special file: {relative}")
    return paths


def apply_and_fingerprint(baseline: Path, patch: bytes, baseline_digest: str) -> tuple[str, str]:
    """Apply with no repository/user config, hooks, filters or candidate execution."""
    tree_files(baseline, "baseline")
    git = shutil.which("git")
    require(git is not None, "git is unavailable for patch linkage")
    with tempfile.TemporaryDirectory(prefix="delivery-linkage-") as temporary:
        work = Path(temporary) / "tree"
        shutil.copytree(baseline, work, symlinks=False)
        require(judge_snapshot_digest(work, normalize=True) == baseline_digest,
                "initial workspace differs from the Judge baseline")
        home = Path(temporary) / "home"
        home.mkdir()
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(home),
            "XDG_CONFIG_HOME": str(home),
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_ATTR_NOSYSTEM": "1",
            "GIT_TERMINAL_PROMPT": "0",
            "LC_ALL": "C",
        }
        command = [
            git,
            "-c",
            f"core.hooksPath={os.devnull}",
            "apply",
            "--no-reverse",
            "--whitespace=nowarn",
            "-",
        ]
        try:
            completed = subprocess.run(
                command,
                cwd=work,
                env=env,
                input=patch,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=60,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise DeliveryError(f"candidate patch application failed: {exc}") from exc
        if completed.returncode:
            detail = completed.stderr.decode("utf-8", "replace").strip().replace("\n", " ")
            raise DeliveryError(f"candidate patch does not apply to baseline: {detail[:240]}")
        tree_files(work, "patched baseline")
        return task_fingerprint(work), judge_snapshot_digest(work, normalize=True)
