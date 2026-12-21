"""Publish and replay immutable, content-bound file receipts."""

import fcntl
import os
import tempfile
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

from task.runner import decode_json
from task.schema import canonical, digest, fields, require

from .bindings import MAX_RAW_BYTES, TARGET, Run, file_info, read_bytes, subdir
from .model import FINAL, RECEIPT_VERSION, Attempt, Status, Verdict


@contextmanager
def lock(path: Path) -> Iterator[None]:
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        file_info(path, protected=True)
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def sync(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def active(attempt: Attempt) -> None:
    require(time.time() < attempt.valid_until, f"active attempt expired: {attempt.attempt_id}")


@dataclass(frozen=True)
class Slot:
    directory: Path
    attempt: Attempt

    @classmethod
    def for_check(cls, run: Run, check: str, attempt: Attempt, *, create: bool = False) -> "Slot":
        if create:
            directory = subdir(run.directory, "receipts", run.identity.candidate_id, check, attempt.attempt_id,
                               create=True)
        else:
            directory = run.directory
            for part in ("receipts", run.identity.candidate_id, check, attempt.attempt_id):
                directory /= part
                if os.path.lexists(directory):
                    subdir(directory.parent, part)
        return cls(directory, attempt)

    @property
    def receipt(self) -> Path:
        return self.directory / "receipt.json"


@dataclass(frozen=True)
class Receipt:
    path: Path
    body_sha256: str
    status: Status
    reason: str
    attempt_id: str
    formal_acceptance: bool

    def reference(self, run: Run) -> dict:
        return {"path": self.path.relative_to(run.directory).as_posix(), "body_sha256": self.body_sha256,
                "attempt_id": self.attempt_id, "status": self.status.value}


def binding(run: Run, check: str, slot: Slot) -> dict:
    require(run.mode == TARGET, "unsupported execution mode")
    return {"schema_version": RECEIPT_VERSION, **asdict(run.identity), "check_id": check,
            **asdict(slot.attempt), "job_ids": [], "evidence_kind": TARGET,
            "formal_acceptance": check == FINAL}


def replay(run: Run, check: str, slot: Slot, *, checks: dict | None = None) -> Receipt | None:
    active(slot.attempt)
    if not os.path.lexists(slot.receipt):
        return None
    envelope = decode_json(read_bytes(slot.receipt, protected=True))
    fields(envelope, "receipt envelope", ("body", "body_sha256"))
    body = envelope["body"]
    expected = binding(run, check, slot)
    fields(body, "receipt", (*expected, "status", "reason", "metrics", "artifacts", "checks"))
    require(digest(body) == envelope["body_sha256"], "receipt body digest mismatch")
    require(canonical({key: body[key] for key in expected}) == canonical(expected), "receipt binding conflict")
    require(body["checks"] == (checks or {}), "Final Contract receipt conflicts with the active check receipts")
    status = Status(body["status"])
    require(check != FINAL or status is Status.PASS, "invalid Final Contract receipt status")
    require(isinstance(body["reason"], str) and body["reason"] and len(body["reason"]) <= 2048,
            "invalid receipt reason")
    require(body["metrics"] is None or isinstance(body["metrics"], dict), "invalid receipt metrics")
    require(body["artifacts"] == {}, "receipt contains unexpected artifacts")
    return Receipt(slot.receipt, envelope["body_sha256"], status, body["reason"],
                   slot.attempt.attempt_id, body["formal_acceptance"])


def publish(run: Run, check: str, slot: Slot, verdict: Verdict, *, checks: dict | None = None) -> Receipt:
    active(slot.attempt)
    require(not os.path.lexists(slot.receipt), "receipt already exists; refusing to replace it")
    body = {**binding(run, check, slot), "status": verdict.status.value, "reason": verdict.reason[:2048],
            "metrics": verdict.metrics, "artifacts": {}, "checks": checks or {}}
    sha = digest(body)
    payload = canonical({"body": body, "body_sha256": sha})
    require(len(payload) <= MAX_RAW_BYTES, "receipt exceeds the size limit")
    for directory in slot.directory.parents:
        sync(directory)
        if directory == run.directory:
            break
    with tempfile.NamedTemporaryFile(dir=slot.directory, prefix=".publishing-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(payload)
            stream.flush()
            os.fchmod(stream.fileno(), 0o400)
            os.fsync(stream.fileno())
            active(slot.attempt)
            for check_id in checks or {}:
                active(run.attempts[check_id])
            os.replace(temporary, slot.receipt)  # Both publication and receipt lookup hold the Runtime lock.
            sync(slot.directory)
        finally:
            temporary.unlink(missing_ok=True)
    return Receipt(slot.receipt, sha, verdict.status, body["reason"],
                   slot.attempt.attempt_id, body["formal_acceptance"])
