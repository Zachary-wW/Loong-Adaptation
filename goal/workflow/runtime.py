"""Use the Judge Runtime record and replay rules without running a collector."""

import os
from contextlib import contextmanager
from dataclasses import asdict

from judge.bindings import load_run, read_bytes
from judge.model import Request, identifier
from judge.receipts import Slot, lock, replay
from task.runner import decode_json

from goal.workflow.io import require, save
from goal.workflow.spec import FINAL


@contextmanager
def record(directory, binding):
    path = directory / "run.json"
    with lock(directory / ".runtime.lock"):
        value = decode_json(read_bytes(path, protected=True))
        require(value["workflow_digest"] == binding["workflow_digest"],
                "Judge Runtime Workflow digest differs")
        require(value["frozen"] == binding["frozen"], "Judge Runtime freeze differs")
        yield value


@contextmanager
def runtime(directory, binding):
    with record(directory, binding) as value:
        candidate = identifier(value["current_candidate"]["candidate_id"], "candidate_id")
        run = load_run(directory, Request(binding["task_id"], binding["run_id"], candidate, ""))
        require("run_binding_digest" not in binding or run.identity.run_binding_digest == binding["run_binding_digest"],
                "Judge Runtime binding changed")
        if "evidence_kind" in binding:
            require(binding["evidence_kind"] == run.mode
                    and binding["checks"] == [c for c in run.contract["required_checks"] if c != FINAL],
                    "Workflow evidence mode or checks differ from the frozen task")
        yield run, value


def bind_target(directory, binding, candidate, relation):
    """Publish a validated protected TARGET record for the current candidate."""
    path = directory / "run.json"
    with record(directory, binding) as value:
        require(value["current_candidate"] == candidate,
                "candidate changed before TARGET evidence was bound")
        value["target"] = relation
        save(path, value)
        return value


def set_attempt(run, record, check, attempt):
    record["attempts"][check] = asdict(attempt)
    save(run.directory / "run.json", record)


def receipt(run, check, *, checks=None, required=False):
    attempt = run.attempts.get(check)
    result = replay(run, check, Slot.for_check(run, check, attempt), checks=checks) if attempt else None
    require(not required or result is not None, f"missing active Judge receipt: {check}")
    return result


def fresh(run):
    require(not run.attempts and not os.path.lexists(run.directory / "receipts"),
            "Workflow start requires a fresh Judge Runtime without attempts or receipts")
