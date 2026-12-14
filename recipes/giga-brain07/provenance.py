"""Inputs shared by the CPU sample planner and the official binder."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from task.preflight import fingerprint
from task.schema import integer


SAMPLE_PLAN_SCHEMA_VERSION = "2"
MAX_BASE_RUNS = 2


def output_path(path: Path) -> Path:
    """Resolve the parent before creating directories, preserving a symlink at the leaf."""
    return path.parent.resolve() / path.name


@dataclass(frozen=True)
class Window:
    steps: int
    base_repetitions: int
    target_repetitions: int

    def __post_init__(self) -> None:
        integer(self.steps, "steps", 1)
        integer(self.base_repetitions, "base_repetitions", 1)
        integer(self.target_repetitions, "target_repetitions", 1)
        if self.base_repetitions > MAX_BASE_RUNS:
            raise ValueError(f"base_repetitions exceeds the recipe budget cap of {MAX_BASE_RUNS}")


def strict_json(raw: bytes) -> Any:
    def object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def reject_constant(value: str) -> Any:
        raise ValueError(f"non-finite JSON constant: {value}")

    return json.loads(raw, object_pairs_hook=object_pairs, parse_constant=reject_constant)


def provenance(config: Path, config_bytes: bytes, inputs: dict[str, Path]) -> dict[str, Any]:
    return {
        "config": {"path": str(config.resolve()), "sha256": hashlib.sha256(config_bytes).hexdigest()},
        "inputs": {
            name: {"path": str(path.resolve()), "sha256": fingerprint(path.resolve())}
            for name, path in inputs.items()
        },
    }
