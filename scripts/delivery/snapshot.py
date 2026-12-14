"""Content digests for current candidate snapshots."""

from __future__ import annotations

import hashlib
import os
import stat
from pathlib import Path
from typing import Any

from .errors import DeliveryError
from .io import digest, read_bytes, require


def _files(root: Path) -> list[Path]:
    root = root.resolve(strict=True)
    require(root.is_dir() and not root.is_symlink(), "candidate snapshot must be a regular directory")
    paths = sorted(path for path in root.rglob("*") if ".git" not in path.relative_to(root).parts)
    require(paths, "candidate snapshot is empty")
    for path in paths:
        require(not path.is_symlink(), f"candidate snapshot contains a symlink: {path.relative_to(root)}")
        require(path.is_dir() or path.is_file(), f"candidate snapshot contains a special file: {path.relative_to(root)}")
    require(any(path.is_file() for path in paths), "candidate snapshot contains no files")
    return paths


def task_fingerprint(root: Path) -> str:
    root = root.resolve(strict=True)
    entries: list[list[Any]] = []
    for path in _files(root):
        relative = path.relative_to(root).as_posix()
        if path.is_dir():
            entries.append([relative, "directory"])
        else:
            entries.append([relative, "file", hashlib.sha256(read_bytes(path)).hexdigest()])
    return digest(sorted(entries))


def judge_snapshot_digest(root: Path, *, normalize: bool = False) -> str:
    root = root.resolve(strict=True)
    manifest: dict[str, Any] = {}
    for path in _files(root):
        info = path.lstat()
        relative = path.relative_to(root).as_posix()
        if stat.S_ISDIR(info.st_mode):
            manifest[relative] = {"kind": "directory", "mode": stat.S_IMODE(info.st_mode)}
        else:
            data = read_bytes(path)
            manifest[relative] = {
                "kind": "file",
                "sha256": hashlib.sha256(data).hexdigest(),
                "size": len(data),
                "mode": stat.S_IMODE(info.st_mode),
            }
    if normalize:
        # Match the protected modes assigned by goal.workflow.candidate.snapshot_manifest.
        for entry in manifest.values():
            entry["mode"] = (0o700 if entry["kind"] == "directory" else
                             0o500 if entry["mode"] & 0o111 else 0o400)
    return digest(manifest)


def verify_snapshot(root: Path, *, target_fingerprint: str, judge_snapshot: str) -> dict[str, str]:
    fingerprint = task_fingerprint(root)
    snapshot_digest = judge_snapshot_digest(root)
    require(fingerprint == target_fingerprint, "candidate snapshot fingerprint differs from TARGET")
    require(snapshot_digest == judge_snapshot, "candidate snapshot digest differs from Judge run")
    return {"fingerprint": fingerprint, "snapshot_digest": snapshot_digest,
            "normalized_digest": judge_snapshot_digest(root, normalize=True)}
