"""Bind the completed Goal's workspace, not the Agent's claimed submission."""

import os
import shutil
import stat
import tempfile
from pathlib import Path

from judge.bindings import snapshot_digest
from task.preflight import sha256_file
from task.schema import digest

from goal.workflow.io import require, sync_dir


def inventory(root: Path) -> dict:
    """Inventory a quiescent workspace. Git administration is not training input."""
    require(root.is_dir() and root.resolve(strict=True) == root, "unsafe candidate directory")
    entries = {}

    def raise_error(error):
        raise error

    for directory, dirs, files in os.walk(root, onerror=raise_error):
        for name in dirs + files:
            path = Path(directory) / name
            relative = path.relative_to(root).as_posix()
            if name == ".git" and directory == str(root):
                if name in dirs:
                    dirs.remove(name)
                continue
            info = path.lstat()
            require(name.casefold() != ".git", f"unsafe candidate entry: {relative}")
            mode = stat.S_IMODE(info.st_mode)
            if stat.S_ISDIR(info.st_mode):
                entries[relative] = {"kind": "directory", "mode": mode}
            else:
                require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1,
                        f"unsafe candidate entry: {relative}")
                entries[relative] = {"kind": "file", "mode": mode, "size": info.st_size,
                                     "sha256": sha256_file(path)}
    return entries


def snapshot_manifest(entries: dict) -> dict:
    return {name: {**entry, "mode": 0o700 if entry["kind"] == "directory" else
                   0o500 if entry["mode"] & 0o111 else 0o400} for name, entry in entries.items()}


def capture(workspace: Path, snapshots: Path, baseline: dict, write_paths: list[str]) -> dict[str, str]:
    live = inventory(workspace)
    for name in sorted(baseline.keys() | live.keys()):
        if baseline.get(name) == live.get(name):
            continue
        require(any(Path(name).is_relative_to(path) for path in write_paths),
                f"unauthorized candidate change: {name}")

    manifest = snapshot_manifest(live)
    expected = digest(manifest)
    candidate_id = "c-" + expected
    snapshot = snapshots / candidate_id
    if not os.path.lexists(snapshot):
        with tempfile.TemporaryDirectory(prefix=".capturing-", dir=snapshots) as tmp:
            staged = Path(tmp) / "tree"
            staged.mkdir(mode=0o700)
            for name, entry in sorted(manifest.items()):
                path = staged / name
                if entry["kind"] == "directory":
                    path.mkdir(mode=0o700)
                else:
                    shutil.copyfile(workspace / name, path)
                    path.chmod(entry["mode"])
                    with path.open("rb") as stream:
                        os.fsync(stream.fileno())
            require(snapshot_digest(staged) == expected and inventory(workspace) == live,
                    "candidate changed during capture")
            for name, entry in sorted(manifest.items(), reverse=True):
                if entry["kind"] == "directory":
                    sync_dir(staged / name)
            sync_dir(staged)
            staged.rename(snapshot)
            sync_dir(snapshots)
    require(snapshot_digest(snapshot) == expected, "candidate snapshot changed")
    return {"candidate_id": candidate_id, "snapshot_digest": expected}
