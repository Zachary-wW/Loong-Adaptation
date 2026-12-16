"""Locate explicit or bundled evidence without importing bundle code."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .errors import DeliveryError
from .io import (
    DEFAULT_MAX_BYTES,
    digest,
    load_json_bytes,
    read_bytes,
    read_json,
    relative_path,
    require,
    sha256,
    sha256_bytes,
    text,
)


DESCRIPTOR = "delivery-bundle.json"
METADATA_NAMES = ("delivery-metadata.json", "metadata.json")
SKIP_DIRS = {".git", ".hg", ".svn", "__pycache__", "node_modules", ".venv", "venv"}


@dataclass(frozen=True)
class EvidenceSources:
    frozen: Path
    target: Path
    judge_run: Path
    patch: Path
    metadata: Path | None = None
    snapshot: Path | None = None
    baseline: Path | None = None
    bundle: Path | None = None

    def roots(self) -> list[Path]:
        roots = [self.frozen, self.target, self.judge_run]
        roots.extend(path for path in (self.snapshot, self.baseline) if path is not None)
        if self.bundle is not None:
            roots.append(self.bundle)
        return roots


def _bounded_json(path: Path, source: str) -> Any:
    return load_json_bytes(read_bytes(path, maximum=4 * 1024 * 1024), source)


def _walk_files(root: Path, names: set[str], *, depth: int = 9) -> list[Path]:
    found: list[Path] = []
    root = root.resolve(strict=True)
    for current, dirs, files in os.walk(root, followlinks=False):
        current_path = Path(current)
        try:
            current_depth = len(current_path.relative_to(root).parts)
        except ValueError:
            continue
        dirs[:] = sorted(
            name
            for name in dirs
            if name not in SKIP_DIRS and not (current_path / name).is_symlink()
        )
        if current_depth >= depth:
            dirs[:] = []
        for name in sorted(files):
            if name in names:
                path = current_path / name
                if path.is_file() and not path.is_symlink():
                    found.append(path)
    return found


def _descriptor(root: Path) -> dict[str, Any] | None:
    path = root / DESCRIPTOR
    if not path.exists():
        return None
    value = _bounded_json(path, str(path))
    require(isinstance(value, dict), f"{DESCRIPTOR} must contain an object")
    allowed = {"schema_version", "frozen", "target", "judge_run", "patch", "metadata", "snapshot"}
    require(set(value) <= allowed, f"{DESCRIPTOR} contains unknown fields: {sorted(set(value) - allowed)}")
    require(value.get("schema_version") == "1", f"{DESCRIPTOR} schema_version must be '1'")
    result: dict[str, Any] = {}
    for key in allowed - {"schema_version"}:
        if key in value and value[key] is not None:
            result[key] = relative_path(value[key], f"{DESCRIPTOR}.{key}")
    for key in ("frozen", "target", "judge_run", "patch"):
        require(key in result, f"{DESCRIPTOR} is missing {key}")
    return result


def _descriptor_sources(root: Path, value: dict[str, Any]) -> EvidenceSources:
    result: dict[str, Path] = {}
    for key in ("frozen", "target", "judge_run", "patch", "metadata", "snapshot"):
        if key not in value:
            continue
        path = root / value[key]
        require(path.exists(), f"{DESCRIPTOR} {key} does not exist")
        result[key] = path.resolve(strict=True)
    return EvidenceSources(bundle=root, **result)


def _read_run(path: Path) -> dict[str, Any]:
    value = _bounded_json(path, str(path))
    require(isinstance(value, dict), f"Judge run record must be an object: {path}")
    return value


def _discover(bundle: Path) -> EvidenceSources:
    bundle = bundle.resolve(strict=True)
    require(bundle.is_dir(), f"bundle is not a directory: {bundle}")
    descriptor = _descriptor(bundle)
    if descriptor is not None:
        return _descriptor_sources(bundle, descriptor)

    runs: list[tuple[Path, dict[str, Any]]] = []
    run_errors: list[str] = []
    for path in _walk_files(bundle, {"run.json"}):
        try:
            value = _read_run(path)
            if value.get("mode") == "official_target" and value.get("schema_version") == "1":
                runs.append((path, value))
        except DeliveryError as exc:
            run_errors.append(str(exc))

    targets: list[tuple[Path, dict[str, Any], str]] = []
    for path in _walk_files(bundle, {"target-record.json"}):
        try:
            data = read_bytes(path)
            value = load_json_bytes(data, str(path))
            require(isinstance(value, dict), f"target record must be an object: {path}")
            targets.append((path, value, sha256_bytes(data)))
        except DeliveryError:
            continue

    freezes: list[tuple[Path, dict[str, Any], str]] = []
    for path in _walk_files(bundle, {"freeze.json"}):
        try:
            data = read_bytes(path)
            value = load_json_bytes(data, str(path))
            require(isinstance(value, dict), f"freeze record must be an object: {path}")
            freezes.append((path, value, sha256_bytes(data)))
        except DeliveryError:
            continue

    triples: list[tuple[tuple[int, int, int], Path, Path, Path]] = []
    for run_path, run in runs:
        target_ref = run.get("target")
        if not isinstance(target_ref, dict):
            continue
        record_sha = target_ref.get("record_sha256")
        for target_path, target, target_sha in targets:
            if target_sha != record_sha:
                continue
            freeze_digest = target.get("freeze_digest")
            if run.get("freeze_digest") != freeze_digest:
                continue
            for freeze_path, _freeze, freeze_sha in freezes:
                if freeze_sha == freeze_digest:
                    attempts = run.get("attempts")
                    if not isinstance(attempts, dict):
                        continue
                    expiries = [
                        item.get("valid_until")
                        for item in attempts.values()
                        if isinstance(item, dict) and isinstance(item.get("valid_until"), int)
                    ]
                    recency = min(expiries) if expiries else 0
                    formal = 1 if any(
                        "final_contract" == key and isinstance(item, dict)
                        for key, item in attempts.items()
                    ) else 0
                    triples.append(
                        (
                            (recency, formal, int(target.get("repetitions", {}).get("numerics", 0))),
                            freeze_path.parent,
                            target_path.parent,
                            run_path.parent,
                        )
                    )

    # The same files may be reached through multiple lexical paths on case-insensitive
    # systems. Deduplicate by device/inode where possible.
    unique: list[tuple[Path, Path, Path]] = []
    seen: set[tuple[str, str, str]] = set()
    for _score, frozen_path, target_path, run_path in triples:
        key = tuple(str(path.resolve(strict=True)) for path in (frozen_path, target_path, run_path))
        if key not in seen:
            seen.add(key)
            unique.append((frozen_path, target_path, run_path))
    if not unique:
        detail = f" ({'; '.join(run_errors[:2])})" if run_errors else ""
        raise DeliveryError("bundle has no run/target/freeze triple with matching bound digests" + detail)
    if len(unique) != 1:
        best_score = max(score for score, *_triple in triples)
        unique = [
            (frozen_path, target_path, run_path)
            for score, frozen_path, target_path, run_path in triples
            if score == best_score
        ]
        unique = list(dict.fromkeys(tuple(str(path.resolve(strict=True)) for path in triple) for triple in unique))
        unique = [tuple(Path(item) for item in triple) for triple in unique]
    if len(unique) != 1:
        choices = ", ".join(" / ".join(str(item) for item in triple) for triple in unique[:4])
        raise DeliveryError(f"bundle evidence is ambiguous; add {DESCRIPTOR}. Candidates: {choices}")
    frozen, target, judge_run = unique[0]

    patches = _walk_files(bundle, {"candidate.patch", "adaptation.patch", "diff.patch", "changes.patch"})
    ranked: list[tuple[int, Path]] = []
    for path in patches:
        if path.name == "candidate.patch":
            priority = 0
        elif path.name == "adaptation.patch":
            priority = 1
        elif path.name == "changes.patch":
            priority = 2
        else:
            priority = 3
        if path.parent.name == "agent" and path.name == "candidate.patch":
            priority = -1
        ranked.append((priority, path))
    ranked.sort(key=lambda item: (item[0], len(item[1].parts), str(item[1])))
    if not ranked:
        raise DeliveryError("bundle has no candidate patch")
    best = ranked[0][0]
    tied = [path for priority, path in ranked if priority == best]
    if len(tied) != 1:
        raise DeliveryError(f"bundle has ambiguous candidate patches: {', '.join(map(str, tied[:4]))}")
    patch = tied[0]

    metadata = next((bundle / name for name in METADATA_NAMES if (bundle / name).is_file()), None)
    return EvidenceSources(
        frozen=frozen.resolve(strict=True),
        target=target.resolve(strict=True),
        judge_run=judge_run.resolve(strict=True),
        patch=patch.resolve(strict=True),
        metadata=metadata.resolve(strict=True) if metadata else None,
        bundle=bundle,
    )


def from_bundle(path: Path) -> EvidenceSources:
    return _discover(path)


def _directory(path: Path, source: str) -> Path:
    try:
        resolved = path.expanduser().resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise DeliveryError(f"missing {source}: {path}") from exc
    require(resolved.is_dir(), f"{source} is not a directory: {path}")
    return resolved


def _file(path: Path, source: str) -> Path:
    try:
        resolved = path.expanduser().resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise DeliveryError(f"missing {source}: {path}") from exc
    require(resolved.is_file(), f"{source} is not a file: {path}")
    return resolved


def from_explicit(
    frozen: Path,
    target: Path,
    judge_run: Path,
    patch: Path,
    *,
    metadata: Path | None = None,
    snapshot: Path | None = None,
    baseline: Path | None = None,
) -> EvidenceSources:
    return EvidenceSources(
        frozen=_directory(frozen, "frozen directory"),
        target=_directory(target, "TARGET directory"),
        judge_run=_directory(judge_run, "Judge run directory"),
        patch=_file(patch, "candidate patch"),
        metadata=_file(metadata, "metadata") if metadata else None,
        snapshot=_directory(snapshot, "candidate snapshot") if snapshot else None,
        baseline=_directory(baseline, "baseline tree") if baseline else None,
    )


def load_metadata(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    data = read_bytes(path, maximum=2 * 1024 * 1024)
    value = load_json_bytes(data, str(path))
    require(isinstance(value, dict), "metadata must be a JSON object")
    allowed = {
        "schema_version",
        "title",
        "summary",
        "migration",
        "history",
        "limitations",
        "references",
        "reproduction",
        "verification",
        "performance",
    }
    require(set(value) <= allowed, f"metadata contains unknown fields: {sorted(set(value) - allowed)}")
    require(value.get("schema_version") == "1", "metadata schema_version must be '1'")

    if "title" in value:
        value["title"] = text(value["title"], "metadata.title", maximum=200)
    if "summary" in value:
        value["summary"] = text(value["summary"], "metadata.summary", maximum=4000)
    _migration(value.get("migration"))
    _history(value.get("history"))
    _strings(value.get("limitations"), "metadata.limitations", maximum=4000)
    _references(value.get("references"))
    _reproduction(value.get("reproduction"))
    _verification(value.get("verification"))
    value["_sha256"] = sha256_bytes(data)
    value["_size"] = len(data)
    return value


def _migration(value: Any) -> None:
    if value is None:
        return
    require(isinstance(value, dict), "metadata.migration must be an object")
    require(set(value) <= {"status", "notes", "changes"}, "metadata.migration has unknown fields")
    if "status" in value:
        text(value["status"], "metadata.migration.status", maximum=100)
    _strings(value.get("notes"), "metadata.migration.notes", maximum=4000)
    changes = value.get("changes", [])
    require(isinstance(changes, list) and len(changes) <= 100, "invalid migration changes")
    for row in changes:
        required = {"source", "target", "change"}
        require(isinstance(row, dict) and required <= set(row) <= required | {"component", "related_files"},
                "migration changes require source, target and change")
        if "component" in row:
            text(row["component"], "migration component", maximum=100)
        related = row.get("related_files", [])
        require(isinstance(related, list) and len(related) <= 100, "invalid related files")
        for path in related:
            relative_path(path, "migration related file")
        text(row["source"], "migration source")
        relative_path(row["target"], "migration target")
        text(row["change"], "migration change", maximum=4000)


def snapshot_changes(snapshot: Path, touched: list[Path]) -> list[dict]:
    """Only read the designated JSON block in an already verified candidate."""
    path = snapshot / "WORK_LOG.md"
    if not path.is_file():
        return []
    data = read_bytes(path)
    blocks = re.findall(rb"^```adaptation-changes[ \t]*\r?\n(.*?)^```[ \t]*\r?$",
                        data, flags=re.MULTILINE | re.DOTALL)
    if not blocks:
        return []
    require(len(blocks) == 1, "ambiguous adaptation-changes blocks in WORK_LOG.md")
    rows = load_json_bytes(blocks[0], "WORK_LOG.md adaptation-changes")
    _migration({"changes": rows})
    touched.append(path)
    return rows


def _history(value: Any) -> None:
    if value is None:
        return
    require(isinstance(value, list) and len(value) <= 100, "metadata.history must be a list")
    for index, item in enumerate(value):
        source = f"metadata.history[{index}]"
        require(isinstance(item, dict), f"{source} must be an object")
        require(set(item) <= {"date", "title", "status", "details"}, f"{source} has unknown fields")
        for key, maximum in (("date", 100), ("title", 200), ("status", 100), ("details", 4000)):
            if key in item:
                text(item[key], f"{source}.{key}", maximum=maximum)


def _strings(value: Any, source: str, *, maximum: int) -> None:
    if value is None:
        return
    require(isinstance(value, list) and len(value) <= 100, f"{source} must be a list")
    for index, item in enumerate(value):
        text(item, f"{source}[{index}]", maximum=maximum)


def _references(value: Any) -> None:
    if value is None:
        return
    require(isinstance(value, list) and len(value) <= 100, "metadata.references must be a list")
    for index, item in enumerate(value):
        source = f"metadata.references[{index}]"
        require(isinstance(item, dict), f"{source} must be an object")
        require(set(item) <= {"label", "path", "url", "sha256"}, f"{source} has unknown fields")
        text(item.get("label"), f"{source}.label", maximum=200)
        require(("path" in item) != ("url" in item), f"{source} needs exactly one of path or url")
        if "path" in item:
            relative_path(item["path"], f"{source}.path")
        else:
            text(item["url"], f"{source}.url", maximum=2000)
            require(
                item["url"].startswith(("https://", "http://")),
                f"{source}.url must be HTTP(S)",
            )
        if "sha256" in item:
            sha256(item["sha256"], f"{source}.sha256")


def _reproduction(value: Any) -> None:
    if value is None:
        return
    require(isinstance(value, dict), "metadata.reproduction must be an object")
    allowed = {"prerequisites", "steps", "commands", "warnings"}
    require(set(value) <= allowed, "metadata.reproduction has unknown fields")
    for key in allowed:
        _strings(value.get(key), f"metadata.reproduction.{key}", maximum=4000)


def _verification(value: Any) -> None:
    if value is None:
        return
    require(isinstance(value, dict), "metadata.verification must be an object")
    require(set(value) <= {"tests"}, "metadata.verification has unknown fields")
    tests = value.get("tests")
    if tests is None:
        return
    require(isinstance(tests, list) and len(tests) <= 100, "metadata.verification.tests must be a list")
    for index, item in enumerate(tests):
        source = f"metadata.verification.tests[{index}]"
        require(isinstance(item, dict), f"{source} must be an object")
        require(set(item) <= {"name", "command", "status", "evidence"}, f"{source} has unknown fields")
        text(item.get("name"), f"{source}.name", maximum=200)
        if "command" in item:
            text(item["command"], f"{source}.command", maximum=4000)
        if "status" in item:
            text(item["status"], f"{source}.status", maximum=100)
        if "evidence" in item:
            relative_path(item["evidence"], f"{source}.evidence")
