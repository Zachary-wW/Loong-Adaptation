"""Identities shared by the CLI, collector, and receipt store."""

import re
from dataclasses import dataclass
from enum import Enum

from task.schema import require


class Status(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    ERROR = "ERROR"
    INCONCLUSIVE = "INCONCLUSIVE"
    NOT_RUN = "NOT_RUN"


# Insertion order is Final Contract precedence, independent of CLI exit codes.
VERDICTS = {Status.ERROR: 2, Status.FAIL: 1, Status.INCONCLUSIVE: 3,
            Status.NOT_RUN: 4, Status.PASS: 0}
CHECKS = ("functional", "data", "numerics", "integrity")
FINAL = "final_contract"
RECEIPT_VERSION = "1"


def identifier(value: object, name: str) -> str:
    require(isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", value),
            f"invalid {name}")
    return value


def sha256(value: object, name: str) -> str:
    require(isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value), f"invalid {name}")
    return value


@dataclass(frozen=True)
class Request:
    task_id: str
    run_id: str
    candidate_id: str
    check_id: str


@dataclass(frozen=True)
class Attempt:
    attempt_id: str
    valid_until: int


@dataclass(frozen=True)
class Identity:
    task_id: str
    run_id: str
    scope: str
    candidate_id: str
    candidate_digest: str
    freeze_digest: str
    base_assets_digest: str
    env_launch_digest: str
    judge_digest: str
    contract_digest: str
    run_binding_digest: str


@dataclass(frozen=True)
class Verdict:
    status: Status
    reason: str
    metrics: dict | None = None
