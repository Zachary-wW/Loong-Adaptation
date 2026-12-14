"""Evaluate one active attempt, or accept using existing receipts only."""

import os
from dataclasses import dataclass
from pathlib import Path

from task import TaskError
from task.schema import require

from .bindings import TARGET, Run, load_run, subdir
from .checks import Evidence, evaluate
from .model import FINAL, VERDICTS, Attempt, Request, Status, Verdict
from .receipts import Receipt, Slot, active, lock, publish, replay, sync


@dataclass(frozen=True)
class Result:
    status: Status
    reason: str
    receipt: dict | None = None
    checks: dict | None = None
    formal_acceptance: bool = False


def _context(run: Run, request: Request, slot: Slot) -> Attempt:
    attempt = run.attempts.get(request.check_id)
    require(attempt == slot.attempt, "active attempt changed during verification")
    active(attempt)
    return attempt


def verify(directory: Path, request: Request) -> Result:
    runtime_lock = directory / ".runtime.lock"
    with lock(runtime_lock):
        run = load_run(directory, request)
        attempt = run.attempts.get(request.check_id)
        if attempt is None:
            return Result(Status.NOT_RUN, "no active attempt for this check")
        active(attempt)
        slot = Slot.for_check(run, request.check_id, attempt, create=True)
    with lock(slot.directory / ".attempt.lock"):
        with lock(runtime_lock):
            run = load_run(directory, request)
            _context(run, request, slot)
            receipt = replay(run, request.check_id, slot)
            if receipt is not None:
                return _result(run, receipt)
            require(not os.path.lexists(slot.evidence), "interrupted attempt has no receipt; use a new active attempt")
            subdir(slot.directory, "raw", create=True)
            for parent in (slot.directory, *slot.directory.parents):
                sync(parent)
                if parent == directory:
                    break
        evidence = Evidence(slot.evidence)
        verdict = evaluate(run, request.check_id, attempt, evidence)
        with lock(runtime_lock):
            current = load_run(directory, request)
            _context(current, request, slot)
            require(current.identity == run.identity, "candidate or effective run binding changed during verification")
            return _result(current, publish(current, request.check_id, slot, verdict, evidence.artifacts))


def accept(directory: Path, request: Request) -> Result:
    with lock(directory / ".runtime.lock"):
        run = load_run(directory, request)
        checks = {}
        for check in run.contract["required_checks"]:
            if check == FINAL:
                continue
            attempt = run.attempts.get(check)
            try:
                receipt = replay(run, check, Slot.for_check(run, check, attempt)) if attempt else None
                checks[check] = (receipt.reference(run) if receipt else
                                 {"status": Status.NOT_RUN.value, "reason": "missing active receipt"})
            except (TaskError, OSError, ValueError) as exc:
                checks[check] = {"status": Status.ERROR.value, "reason": str(exc)[:2048]}
        statuses = {Status(item["status"]) for item in checks.values()}
        status = next(verdict for verdict in VERDICTS if verdict in statuses)
        if status is not Status.PASS:
            return Result(status, "required checks do not authorize acceptance", checks=checks)
        if run.mode == TARGET:
            # Acceptance re-reads the protected TARGET evidence before the
            # formal receipt is published, not merely when Integrity was run.
            require(run.target is not None, "protected TARGET evidence is unavailable")
            run.target.verify(run.snapshot)
        attempt = run.attempts.get(FINAL)
        if attempt is None:
            return Result(Status.NOT_RUN, "no active Final Contract attempt", checks=checks)
        active(attempt)
        slot = Slot.for_check(run, FINAL, attempt, create=True)
        receipt = replay(run, FINAL, slot, checks=checks)
        # Under the same Runtime lock, check expiry again after reading all files.
        for check in checks:
            active(run.attempts[check])
        if receipt is None:
            reason = ("all current protected TARGET checks passed" if run.mode == TARGET
                      else "all current fixture checks passed")
            receipt = publish(run, FINAL, slot, Verdict(Status.PASS, reason), {}, checks=checks)
        return _result(run, receipt, checks=checks)


def _result(run: Run, receipt: Receipt, *, checks: dict | None = None) -> Result:
    return Result(receipt.status, receipt.reason, receipt.reference(run), checks,
                  receipt.formal_acceptance)
