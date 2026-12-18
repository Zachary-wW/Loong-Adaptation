"""Bind the completed Goal's workspace, not the Agent's claimed submission."""

import os
import shutil
import tempfile
from pathlib import Path

from judge.bindings import snapshot_digest
from task import TaskError, placement
from task.schema import digest

from goal.workflow.io import Blocked, require, sync_dir


class DraftViolation(Blocked):
    def __init__(self, violation, draft_digest):
        super().__init__(str(violation))
        self.diagnostic = {**violation.diagnostic, "draft_digest": draft_digest}


def inventory(root: Path) -> dict:
    try:
        return placement.inventory(root)
    except TaskError as exc:
        raise Blocked(str(exc)) from exc


def snapshot_manifest(entries: dict) -> dict:
    return {name: {**entry, "mode": 0o700 if entry["kind"] == "directory" else
                   0o500 if entry["mode"] & 0o111 else 0o400} for name, entry in entries.items()}


def capture(workspace: Path, snapshots: Path, baseline: dict, write_paths: list[str],
            *, contract: dict | None = None) -> dict[str, str]:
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

    def check_placement(tree):
        if contract and "placement" in contract:
            try:
                placement.verify(tree, contract, manifest)
            except placement.PlacementViolation as exc:
                raise DraftViolation(exc, expected) from exc
            except TaskError as exc:
                raise Blocked(str(exc)) from exc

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
            check_placement(staged)
            for name, entry in sorted(manifest.items(), reverse=True):
                if entry["kind"] == "directory":
                    sync_dir(staged / name)
            sync_dir(staged)
            staged.rename(snapshot)
            sync_dir(snapshots)
            require(snapshot_digest(snapshot) == expected, "candidate snapshot changed")
    else:
        require(snapshot_digest(snapshot) == expected, "candidate snapshot changed")
        check_placement(snapshot)
    return {"candidate_id": candidate_id, "snapshot_digest": expected}
