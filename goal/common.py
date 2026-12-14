"""Shared deterministic I/O helpers for task formulation."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import yaml

from goal import GoalError
from task import TaskError
from task.preflight import sha256_file as _task_sha256_file
from task.schema import UniqueLoader, canonical


def require(condition: bool, message: str) -> None:
    if not condition:
        raise GoalError(message)


def sha256_file(path: Path) -> str:
    try:
        return _task_sha256_file(path)
    except (TaskError, OSError) as exc:
        raise GoalError(f"cannot hash {path}: {exc}") from exc


def load_mapping(path: Path, label: str) -> dict:
    try:
        raw = path.read_text(encoding="utf-8")
        value = yaml.load(raw, Loader=UniqueLoader)
        canonical(value)
    except (OSError, UnicodeError, ValueError, TypeError, yaml.YAMLError, TaskError) as exc:
        raise GoalError(f"cannot read {label} {path}: {exc}") from exc
    require(isinstance(value, dict), f"{label} must be a mapping")
    return value


def string(value, name: str) -> str:
    require(isinstance(value, str) and value.strip() and "\x00" not in value,
            f"{name} must be a non-empty string")
    return value


def absolute_path(value, origin: Path, name: str) -> Path:
    raw = Path(string(value, name))
    if not raw.is_absolute():
        raw = origin / raw
    try:
        return raw.resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise GoalError(f"{name} is missing or invalid: {raw}: {exc}") from exc


def lexical_path(value, origin: Path, name: str) -> Path:
    """Make a path absolute without resolving symlinks.

    A virtualenv executable is commonly a symlink. Resolving it changes
    ``sys.prefix`` when the interpreter is observed, so Task retains the
    lexical spelling. Inspection and formulation must do the same.
    """
    raw = Path(string(value, name))
    path = Path(os.path.abspath(raw if raw.is_absolute() else origin / raw))
    require(path.exists(), f"{name} is missing: {path}")
    return path


def output_path(value, inputs: list[Path]) -> Path:
    raw = Path(value)
    require(not raw.is_symlink(), f"output is a symlink: {raw}")
    try:
        output = raw.resolve(strict=False)
    except (OSError, RuntimeError) as exc:
        raise GoalError(f"invalid output path {raw}: {exc}") from exc
    require(not output.exists(), f"output already exists: {output}; choose a new directory")
    for item in inputs:
        try:
            resolved = item.resolve(strict=False)
        except (OSError, RuntimeError):
            resolved = item
        require(output != resolved and resolved not in output.parents,
                f"output overlaps an input: {output} and {resolved}")
    return output


def publish(output: Path, files: dict[str, bytes]) -> None:
    """Publish a complete directory with an atomic rename and no overwrite."""
    output.parent.mkdir(parents=True, exist_ok=True)
    require(not output.exists(), f"output appeared before publication: {output}")
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}.preparing-", dir=output.parent))
    try:
        for relative, content in files.items():
            target = stage / relative
            require(stage in target.parents, f"unsafe output member: {relative}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            with target.open("rb") as stream:
                os.fsync(stream.fileno())
        for directory in [stage, *(path for path in stage.rglob("*") if path.is_dir())]:
            fd = os.open(directory, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        require(not output.exists(), f"output appeared during publication: {output}")
        os.rename(stage, output)
        fd = os.open(output.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except BaseException:
        if stage.exists():
            # Leave the unpublished stage for diagnosis, as Task freeze does.
            pass
        raise


def read_template(name: str) -> bytes:
    path = Path(__file__).with_name("templates") / name
    try:
        return path.read_bytes()
    except OSError as exc:
        raise GoalError(f"cannot read bundled template {path}: {exc}") from exc


