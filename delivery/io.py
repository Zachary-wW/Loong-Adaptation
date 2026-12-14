"""Strict, bounded file and JSON helpers."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from decimal import Decimal
from pathlib import Path, PurePosixPath
from typing import Any

from .errors import DeliveryError


DEFAULT_MAX_BYTES = 16 * 1024 * 1024
SHA256 = re.compile(r"^[0-9a-f]{64}$")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise DeliveryError(message)


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON object key: {key!r}")
        result[key] = value
    return result


def _constant(value: str) -> None:
    raise DeliveryError(f"non-finite JSON number is not allowed: {value}")


def load_json_bytes(data: bytes, source: str, *, exact: bool = False) -> Any:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise DeliveryError(f"{source} is not UTF-8: {exc}") from exc
    try:
        if exact:
            return json.loads(
                text,
                object_pairs_hook=_object,
                parse_float=Decimal,
                parse_int=int,
                parse_constant=_constant,
            )
        return json.loads(
            text,
            object_pairs_hook=_object,
            parse_constant=_constant,
        )
    except (json.JSONDecodeError, DeliveryError) as exc:
        if isinstance(exc, DeliveryError):
            raise
        raise DeliveryError(f"invalid JSON in {source}: {exc}") from exc


def read_bytes(path: Path, *, maximum: int = DEFAULT_MAX_BYTES) -> bytes:
    """Read one regular file while checking that it did not change in place."""
    try:
        before = path.lstat()
    except OSError as exc:
        raise DeliveryError(f"missing evidence file: {path}") from exc
    require(not path.is_symlink(), f"symlink evidence is not allowed: {path}")
    require(path.is_file(), f"evidence is not a regular file: {path}")
    require(before.st_size <= maximum, f"evidence file is too large: {path}")
    try:
        with path.open("rb") as stream:
            data = stream.read(maximum + 1)
        after = path.lstat()
    except OSError as exc:
        raise DeliveryError(f"cannot read evidence file: {path}: {exc}") from exc
    require(len(data) <= maximum, f"evidence file is too large: {path}")
    require(
        (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
        == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns),
        f"evidence changed while being read: {path}",
    )
    return data


def read_json(path: Path, *, maximum: int = DEFAULT_MAX_BYTES, exact: bool = False) -> Any:
    return load_json_bytes(read_bytes(path, maximum=maximum), str(path), exact=exact)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    value = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                value.update(chunk)
    except OSError as exc:
        raise DeliveryError(f"cannot hash evidence file: {path}: {exc}") from exc
    return value.hexdigest()


def canonical(value: Any) -> bytes:
    try:
        text = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise DeliveryError(f"cannot encode canonical JSON: {exc}") from exc
    return (text + "\n").encode("utf-8")


def digest(value: Any) -> str:
    return sha256_bytes(canonical(value))


def identity(data: bytes) -> dict[str, Any]:
    return {"sha256": sha256_bytes(data), "size": len(data)}


def identify(path: Path) -> dict[str, Any]:
    data = read_bytes(path)
    return {"sha256": sha256_bytes(data), "size": len(data)}


def text(value: Any, source: str, *, maximum: int = 512) -> str:
    require(isinstance(value, str) and bool(value.strip()), f"{source} must be a non-empty string")
    require(len(value) <= maximum, f"{source} exceeds {maximum} characters")
    return value


def integer(value: Any, source: str, minimum: int = 0) -> int:
    require(isinstance(value, int) and not isinstance(value, bool), f"{source} must be an integer")
    require(value >= minimum, f"{source} must be at least {minimum}")
    return value


def number(value: Any, source: str) -> Decimal:
    if isinstance(value, Decimal):
        result = value
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        result = Decimal(str(value))
    else:
        raise DeliveryError(f"{source} must be a finite number")
    require(result.is_finite(), f"{source} must be a finite number")
    return result


def sha256(value: Any, source: str) -> str:
    require(isinstance(value, str) and bool(SHA256.fullmatch(value)), f"{source} is not a SHA-256 digest")
    return value


def relative_path(value: Any, source: str) -> str:
    value = text(value, source, maximum=4096)
    parsed = PurePosixPath(value)
    require(not parsed.is_absolute(), f"{source} must be relative")
    require("\\" not in value, f"{source} must use POSIX separators")
    require(all(part not in ("", ".", "..") for part in parsed.parts), f"{source} contains an unsafe segment")
    return parsed.as_posix()


def ensure_absent(path: Path) -> None:
    require(not path.exists() and not path.is_symlink(), f"output already exists: {path}")


def ensure_outside(path: Path, roots: list[Path]) -> None:
    candidate = path.resolve(strict=False)
    for root in roots:
        current = root.resolve(strict=True)
        if candidate == current or current in candidate.parents:
            raise DeliveryError(f"output must be outside evidence sources: {path}")


def same_identity(left: dict[str, Any], right: dict[str, Any], source: str) -> None:
    require(left == right, f"{source} identity mismatch")


def require_digest(value: str, expected: str, source: str) -> None:
    require(value == expected, f"{source} digest mismatch: expected {expected}, got {value}")


def parse_iso(value: str, source: str):
    from datetime import datetime

    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise DeliveryError(f"{source} is not an ISO-8601 timestamp: {value!r}") from exc
    require(parsed.tzinfo is not None, f"{source} must include a timezone")
    return parsed


def decimal_text(value: Decimal) -> str:
    if value == 0:
        return "0"
    return format(value.normalize(), "f")


def finite_float(value: float, source: str) -> float:
    require(isinstance(value, (int, float)) and not isinstance(value, bool), f"{source} must be numeric")
    result = float(value)
    require(math.isfinite(result), f"{source} must be finite")
    return result


def portable_relative(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.name


def lstat_mode(path: Path) -> int:
    try:
        return path.lstat().st_mode & 0o777
    except OSError as exc:
        raise DeliveryError(f"cannot inspect evidence mode: {path}: {exc}") from exc


def read_bytes_no_follow(path: Path, *, maximum: int = DEFAULT_MAX_BYTES) -> bytes:
    """Alias used by callers that want the no-symlink invariant made explicit."""
    return read_bytes(path, maximum=maximum)


def file_name(path: Path) -> str:
    return os.path.basename(str(path))
