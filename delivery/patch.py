"""Inspect a unified diff without applying or executing it."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from .errors import DeliveryError
from .io import read_bytes, require


DIFF_HEADER = re.compile(r"^diff --git a/(\S+) b/(\S+)$")
HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@(?: .*)?$")
MODE = re.compile(r"^(?:new file mode|deleted file mode|old mode|new mode) ([0-7]{6})$")
ABSOLUTE_PATH = re.compile(
    r"(?<![A-Za-z0-9._-])(?:"
    r"/(?:Users|home|ssd\d*|mnt|workspace|opt|var|tmp)/[^\s\"'`]+"
    r"|[A-Za-z]:\\[^\s\"'`]+"
    r"|file://[^\s\"'`]+"
    r")"
)
PRIVATE_KEY = re.compile(r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----")
SECRET_PATTERNS = (
    ("AWS access key", re.compile(r"(?<![A-Z0-9])AKIA[0-9A-Z]{16}(?![A-Z0-9])")),
    ("GitHub token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})\b")),
    ("Slack token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
    ("credential URL", re.compile(r"https?://[^/\s:@]+:[^/\s@]{6,}@[^/\s]+")),
)
ASSIGNMENT = re.compile(
    r"(?i)\b(password|passwd|secret|api[_-]?key|access[_-]?token|auth[_-]?token)"
    r"\s*[:=]\s*[\"']([^\"'\s]{8,})[\"']"
)
PLACEHOLDER = re.compile(r"(?i)(change[_-]?me|example|placeholder|replace|redacted|dummy|your[_-]|<[^>]+>|\$\{)")


@dataclass(frozen=True)
class PatchFile:
    path: str
    new_file: bool
    deleted_file: bool
    added: int
    removed: int


@dataclass
class PatchReport:
    data: bytes
    sha256: str
    files: list[PatchFile]
    blockers: list[str]
    warnings: list[str]
    absolute_paths: list[str]
    secrets: list[str]
    insertions: int
    deletions: int


def _safe_path(value: str, source: str) -> str:
    require(value and not value.startswith(("a/", "b/", "c/", "i/", "w/")), f"{source} has an invalid path")
    require(not value.startswith('"'), f"{source} uses a quoted/escaped path, which is unsupported")
    parsed = PurePosixPath(value)
    require(not parsed.is_absolute(), f"{source} contains an absolute path")
    require("\\" not in value, f"{source} contains a Windows separator")
    require(all(part not in ("", ".", "..") for part in parsed.parts), f"{source} contains an unsafe segment")
    require(parsed.parts[0].casefold() != ".git", f"{source} touches Git metadata")
    return parsed.as_posix()


def _allowed(path: str, roots: list[str]) -> bool:
    for root in roots:
        if path == root or path.startswith(root.rstrip("/") + "/"):
            return True
    return False


def _quality_path(path: str) -> str | None:
    lower = path.casefold()
    if "/tests/" in f"/{lower}/" or lower.startswith("tests/"):
        return "candidate patch changes tests"
    if any(part in lower for part in ("/.github/workflows/", "requirements", "pyproject.toml", "poetry.lock")):
        return "candidate patch changes delivery dependencies or automation"
    return None


def inspect_patch(path: Path, allowed_paths: list[str]) -> PatchReport:
    data = read_bytes(path, maximum=32 * 1024 * 1024)
    require(not data.startswith(b"GIT binary patch"), "binary Git patches are not supported")
    require(b"\x00" not in data, "patch contains NUL bytes")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise DeliveryError(f"candidate patch is not UTF-8: {exc}") from exc
    lines = text.splitlines()
    require(any(line.startswith("diff --git ") for line in lines), "candidate patch has no diff headers")
    files: list[PatchFile] = []
    blockers: list[str] = []
    warnings: list[str] = []
    absolute_paths: list[str] = []
    secrets: list[str] = []
    current: dict[str, Any] | None = None
    in_hunk = False
    for number, line in enumerate(lines, 1):
        if line.startswith("diff --git "):
            if current is not None:
                files.append(
                    PatchFile(
                        current["path"],
                        current["new_file"],
                        current["deleted_file"],
                        current["added"],
                        current["removed"],
                    )
                )
            match = DIFF_HEADER.match(line)
            require(match is not None, f"unsupported diff header at line {number}")
            left = _safe_path(match.group(1), f"patch line {number}")
            right = _safe_path(match.group(2), f"patch line {number}")
            require(left == right, f"rename patches require explicit inspection at line {number}")
            current = {
                "path": right,
                "new_file": False,
                "deleted_file": False,
                "added": 0,
                "removed": 0,
            }
            in_hunk = False
            continue
        require(current is not None, f"patch content appears before a diff header at line {number}")
        if line.startswith("--- "):
            if line == "--- /dev/null":
                current["new_file"] = True
            in_hunk = False
            continue
        if line.startswith("+++ "):
            if line == "+++ /dev/null":
                current["deleted_file"] = True
            in_hunk = False
            continue
        if line.startswith("Binary files ") and line.endswith(" differ"):
            blockers.append(f"binary diff is not reviewable: {current['path']}")
            continue
        mode = MODE.match(line)
        if mode:
            if mode.group(1) not in {"100644", "100755"}:
                blockers.append(f"unsupported patch file mode {mode.group(1)}: {current['path']}")
            continue
        if line.startswith("GIT binary patch"):
            blockers.append(f"binary patch is not reviewable: {current['path']}")
            continue
        if HUNK.match(line):
            in_hunk = True
            continue
        if in_hunk and line.startswith("+"):
            current["added"] += 1
            added = line[1:]
            for match in ABSOLUTE_PATH.finditer(added):
                absolute_paths.append(f"{current['path']}:{match.group(0)}")
            if PRIVATE_KEY.search(added):
                secrets.append(f"{current['path']}: private key material")
            for label, pattern in SECRET_PATTERNS:
                if pattern.search(added):
                    secrets.append(f"{current['path']}: {label}")
            for match in ASSIGNMENT.finditer(added):
                if not PLACEHOLDER.search(match.group(2)):
                    secrets.append(f"{current['path']}: possible {match.group(1)} value")
            continue
        if in_hunk and line.startswith("-"):
            current["removed"] += 1
            continue
        if in_hunk and line.startswith(" "):
            continue
        if in_hunk and line == "":
            # splitlines loses only the final newline; an empty context line in a
            # hunk normally has a leading space, so this is suspicious.
            warnings.append(f"empty unmarked line in patch hunk at line {number}")
            continue
        if in_hunk and not line.startswith("\\ No newline at end of file"):
            blockers.append(f"unexpected patch line {number}: {line[:80]}")
    if current is not None:
        files.append(
            PatchFile(
                current["path"],
                current["new_file"],
                current["deleted_file"],
                current["added"],
                current["removed"],
            )
        )
    require(files, "candidate patch contains no files")
    paths = [item.path for item in files]
    require(len(paths) == len(set(paths)), "candidate patch contains duplicate paths")
    for item in files:
        if item.new_file and item.deleted_file:
            blockers.append(f"patch marks both new and deleted: {item.path}")
        if not _allowed(item.path, allowed_paths):
            blockers.append(f"patch path is outside frozen write_paths: {item.path}")
        quality = _quality_path(item.path)
        if quality:
            blockers.append(f"{quality}: {item.path}")
    if data and not data.endswith(b"\n"):
        blockers.append("patch is missing its final newline")
    if absolute_paths:
        blockers.append(f"patch adds {len(absolute_paths)} machine-specific absolute path(s)")
    if secrets:
        blockers.append(f"secret scan found {len(secrets)} issue(s)")
    if not any(item.added or item.removed or item.new_file or item.deleted_file for item in files):
        blockers.append("patch contains no effective source change")
    return PatchReport(
        data=data,
        sha256=hashlib.sha256(data).hexdigest(),
        files=files,
        blockers=sorted(set(blockers)),
        warnings=sorted(set(warnings)),
        absolute_paths=sorted(set(absolute_paths)),
        secrets=sorted(set(secrets)),
        insertions=sum(item.added for item in files),
        deletions=sum(item.removed for item in files),
    )
