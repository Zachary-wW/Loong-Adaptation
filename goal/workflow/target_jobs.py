"""Durable reconciliation for externally provisioned formal TARGET jobs."""

import copy
import os
import subprocess
import time
import tempfile
from decimal import Decimal
from pathlib import Path

from judge.bindings import read_bytes as read_protected, snapshot_digest
from judge.target import load as load_target
from task.preflight import fingerprint
from task.runner import decode_json
from task.schema import canonical, fields, number

from goal.workflow.transfer import receive_evidence, send_snapshot
from goal.workflow.io import Blocked, ident, read, require, safe, save, sha
from goal.workflow.runtime import bind_target, record
from goal.workflow.target_bridge import verify as verify_bridge


NONTERMINAL = {"queued", "running"}
TERMINAL = {"succeeded", "failed", "cancelled"}
RANK = {"queued": 0, "running": 1, "succeeded": 2, "failed": 2, "cancelled": 2}


class TargetJobs:
    """Keep the immutable request and external job identity ahead of each side effect."""

    def __init__(self, workflow):
        self.workflow = workflow
        self.b = workflow.b
        self.directory = workflow.directory
        self.state = workflow.state
        self.bridge = verify_bridge(self.b)

    def _transfer(self, operation, request, output=subprocess.PIPE):
        with tempfile.TemporaryFile(dir=self.directory) as stream:
            stream.write(canonical(request))
            if operation == "submit":
                send_snapshot(stream, Path(request["candidate"]["path"]))
            stream.seek(0)
            reply = self.workflow._command(
                [*self.bridge["argv"], operation, "--request", "-"],
                scheduler=True, timeout=self.bridge["timeout_seconds"], stdin=stream, stdout=output)
        require(reply.returncode == 0, f"TARGET bridge {operation} outcome is unknown")
        return reply

    def _bridge(self, operation, request):
        path = Path(request)
        if self.bridge["transport"] == "stdio":
            reply = self._transfer(operation, read(path))
        else:
            reply = self.workflow._command(
                [*self.bridge["argv"], operation, "--request", str(path)],
                scheduler=True, timeout=self.bridge["timeout_seconds"])
        require(reply.returncode == 0, f"TARGET bridge {operation} outcome is unknown")
        result = decode_json(reply.stdout)
        require(isinstance(result, dict) and result.get("schema_version") == self.bridge["protocol"]
                and result.get("key") == read(path)["key"],
                "TARGET bridge protocol or key mismatch")
        return result

    @staticmethod
    def _row(result):
        require(result.get("result") in ("absent", "found"), "unknown TARGET bridge result")
        if result["result"] == "absent":
            require(set(result) == {"schema_version", "key", "result"},
                    "invalid absent TARGET bridge reply")
            return None
        fields(result, "TARGET bridge result",
               ("schema_version", "key", "result", "job_id", "status", "cleaned", "budget"))
        require(result["status"] in NONTERMINAL | TERMINAL, "unknown TARGET bridge job state")
        require(type(result["cleaned"]) is bool, "invalid TARGET bridge cleanup state")
        budget = result["budget"]
        fields(budget, "TARGET bridge budget", ("gpu_seconds",), ("wall_seconds",))
        row = {
            "job_id": ident(result["job_id"]),
            "status": result["status"],
            "cleaned": result["cleaned"],
            "budget": {
                "gpu_seconds": number(budget["gpu_seconds"], "TARGET bridge gpu_seconds"),
            },
        }
        if "wall_seconds" in budget:
            row["budget"]["wall_seconds"] = number(
                budget["wall_seconds"], "TARGET bridge wall_seconds")
        return row

    @staticmethod
    def _merge(job, row):
        require(job.get("job_id", row["job_id"]) == row["job_id"],
                "conflicting TARGET job IDs")
        if "status" in job:
            require(RANK[row["status"]] >= RANK[job["status"]]
                    and (job["status"] not in TERMINAL
                         or row["status"] == job["status"]),
                    "stale TARGET job reply regressed job state")
        if job.get("cleaned") is True:
            require(row["cleaned"], "stale TARGET job reply revoked cleanup")
        old = job.get("budget", {})
        for name, value in row["budget"].items():
            require(value >= old.get(name, 0),
                    f"stale TARGET job reply lowered {name}")
        job.update(job_id=row["job_id"], status=row["status"],
                   cleaned=row["cleaned"], budget={**old, **row["budget"]})

    @staticmethod
    def _static_request(request):
        value = copy.deepcopy(request)
        for name in ("remaining_gpu_seconds", "remaining_wall_seconds"):
            value["budget"].pop(name, None)
        return value

    def _paths(self, key):
        root = Path(self.bridge["evidence_root"]) / self.b["run_id"]
        if not root.exists():
            root.mkdir(mode=0o700)
        safe(root)
        requests = self.directory / "targets" / key
        if not requests.exists():
            requests.mkdir(mode=0o700, parents=True)
        safe(requests)
        return requests / "request.json", root / key

    def _limits(self):
        frozen = Path(self.b["frozen"])
        contract = read(frozen / "task.yaml")
        baseline = read(frozen / "baseline" / "summary.json")
        jobs = [
            job for job in self.state["jobs"].values()
            if job.get("side") == "target"
            and (job.get("submitted") is True or "job_id" in job)
        ]
        base_hours = number(baseline["allocated_gpu_hours"], "BASE allocated_gpu_hours")
        gpu_used = Decimal(str(base_hours)) * 3600 + sum(
            Decimal(str(job.get("budget", {}).get("gpu_seconds", 0))) for job in jobs
        )
        wall_used = sum(job.get("budget", {}).get("wall_seconds", 0) for job in jobs)
        max_hours = number(contract["budget"]["max_gpu_hours"], "budget.max_gpu_hours")
        gpu_max = Decimal(str(max_hours)) * 3600
        wall_max = number(contract["budget"]["max_wall_seconds"], "budget.max_wall_seconds")
        return gpu_used, gpu_max, wall_used, wall_max

    def _remaining(self, *, submitting=False):
        gpu_used, gpu_max, wall_used, wall_max = self._limits()
        gpu_remaining = gpu_max - gpu_used
        wall_remaining = min(wall_max - wall_used, self.workflow._remaining())
        require(gpu_remaining >= 0, "TARGET GPU budget exceeded")
        require(wall_remaining > 0, "TARGET wall budget exhausted")
        if submitting:
            require(gpu_remaining > 0, "TARGET GPU budget exhausted before submit")
        return {"gpu_seconds": float(gpu_remaining), "wall_seconds": wall_remaining}

    def _request(self, current, remaining):
        candidate = current["current_candidate"]
        candidate_id = ident(candidate["candidate_id"])
        snapshot = self.directory / "snapshots" / candidate_id
        snapshot_digest_value = candidate["snapshot_digest"]
        require(snapshot_digest(snapshot) == snapshot_digest_value,
                "candidate snapshot changed")
        attempt_id = "target-" + sha(canonical({
            "run_id": self.b["run_id"],
            "candidate_id": candidate_id,
            "snapshot_digest": snapshot_digest_value,
        }))[:40]
        key = sha(canonical({
            "run_id": self.b["run_id"],
            "candidate_id": candidate_id,
            "snapshot_digest": snapshot_digest_value,
            "attempt_id": attempt_id,
            "side": "target",
        }))
        request_path, evidence = self._paths(key)
        contract = read(Path(self.b["frozen"]) / "task.yaml")
        request = {
            "schema_version": self.bridge["protocol"],
            "key": key,
            "task_id": self.b["task_id"],
            "run_id": self.b["run_id"],
            "attempt_id": attempt_id,
            "candidate": {
                "id": candidate_id,
                "path": str(snapshot),
                "snapshot_digest": snapshot_digest_value,
                "fingerprint": fingerprint(snapshot),
            },
            "frozen": self.b["frozen"],
            "freeze_digest": current["freeze_digest"],
            "collector": {
                "path": self.b.get("shared_collector", str(self.directory / "collector.py")),
                **current["collector"],
            },
            "expected": current["expected"],
            "repetitions": {
                "functional": 1,
                "data": 1,
                "numerics": contract["comparison"]["target_repetitions"],
            },
            "evidence": str(evidence),
            "budget": {
                "gpus": contract["budget"]["gpus"],
                "max_gpu_hours": contract["budget"]["max_gpu_hours"],
                "max_wall_seconds": contract["budget"]["max_wall_seconds"],
                "remaining_gpu_seconds": remaining["gpu_seconds"],
                "remaining_wall_seconds": remaining["wall_seconds"],
                "deadline_unix": self.b["deadline"],
            },
        }
        if self.bridge["transport"] == "stdio":
            request["provisioning_digest"] = self.bridge["provisioning_digest"]
        return key, attempt_id, candidate_id, snapshot_digest_value, request_path, evidence, request

    def _job(self, current):
        remaining = self._remaining()
        key, attempt_id, candidate_id, snapshot, request_path, evidence, request = \
            self._request(current, remaining)
        jobs = self.state["jobs"]
        job = jobs.get(key)
        if job is None:
            remaining = self._remaining(submitting=True)
            request["budget"].update(
                remaining_gpu_seconds=remaining["gpu_seconds"],
                remaining_wall_seconds=remaining["wall_seconds"],
            )
            require(not os.path.lexists(evidence),
                    "unbound TARGET evidence already exists")
            if request_path.exists():
                require(read(request_path)["key"] == key, "TARGET request path collision")
            save(request_path, request)
            job = {
                "key": key,
                "side": "target",
                "attempt_id": attempt_id,
                "candidate_id": candidate_id,
                "snapshot_digest": snapshot,
                "request": str(request_path),
                "evidence": str(evidence),
                "status": "queued",
                "cleaned": False,
                "submitted": False,
                "request_sha256": sha(canonical(request)),
                "budget": {"gpu_seconds": 0, "wall_seconds": 0},
            }
            jobs[key] = job
            self.workflow.persist()
        else:
            require(job.get("request") == str(request_path)
                    and job.get("evidence") == str(evidence)
                    and job.get("attempt_id") == attempt_id
                    and job.get("candidate_id") == candidate_id
                    and job.get("snapshot_digest") == snapshot,
                    "TARGET job binding changed")
            if not job.get("submitted") and "job_id" not in job:
                remaining = self._remaining(submitting=True)
                request["budget"].update(
                    remaining_gpu_seconds=remaining["gpu_seconds"],
                    remaining_wall_seconds=remaining["wall_seconds"],
                )
                save(request_path, request)
            elif read(request_path) != request:
                saved = read(request_path)
                require(job.get("request_sha256") == sha(canonical(saved))
                        and self._static_request(saved) == self._static_request(request),
                        "submitted TARGET request binding changed")
            else:
                saved = read(request_path)
                require(job.get("request_sha256") == sha(canonical(saved)),
                        "submitted TARGET request digest changed")
        return job, request

    def ensure(self):
        with record(self.directory, self.b) as current:
            target = current.get("target")
            candidate = current["current_candidate"]
            snapshot = self.directory / "snapshots" / candidate["candidate_id"]
            if (target
                    and target.get("candidate_id") == candidate["candidate_id"]
                    and target.get("candidate_fingerprint")
                    == fingerprint(snapshot)):
                return
        self._target(current)

    def _target(self, current):
        job, request = self._job(current)
        may_submit = "job_id" not in job and (not job.get("submitted") or self.bridge["protocol"] == "2")
        while True:
            row = self._row(self._bridge("query", job["request"]))
            if row is None:
                require(may_submit,
                        "TARGET bridge lost a known or previously submitted job")
                remaining = self._remaining(submitting=True)
                require(not os.path.lexists(job["evidence"]),
                        "unbound TARGET evidence appeared before submit")
                may_submit = False
                if not job.get("submitted"):
                    request["budget"].update(
                        remaining_gpu_seconds=remaining["gpu_seconds"],
                        remaining_wall_seconds=remaining["wall_seconds"],
                    )
                    save(Path(job["request"]), request)
                    job["request_sha256"] = sha(canonical(request))
                    job["submitted"] = True
                    self.workflow.persist()
                else:
                    # v2 confirms absence under the submit lock. Retry the identical sealed request.
                    saved = read(Path(job["request"]))
                    require(sha(canonical(saved)) == job["request_sha256"]
                            and saved["budget"]["remaining_gpu_seconds"] <= remaining["gpu_seconds"],
                            "cannot replay changed or over-budget TARGET request")
                try:
                    row = self._row(self._bridge("submit", job["request"]))
                except (OSError, ValueError, Blocked, subprocess.TimeoutExpired):
                    row = self._row(self._bridge("query", job["request"]))
            require(row is not None, "TARGET bridge did not bind the submitted job")
            self._merge(job, row)
            self.workflow.persist()
            self._remaining()
            if row["status"] in TERMINAL:
                require(row["cleaned"], "TARGET job did not clean up")
                require(row["status"] == "succeeded",
                        f"TARGET job {row['status']}")
                return self._bind(current, job)
            may_submit = False
            time.sleep(min(0.15, self.workflow._remaining()))

    def _bind(self, current, job):
        evidence = Path(job["evidence"])
        if self.bridge["transport"] == "stdio" and not os.path.lexists(evidence):
            request = read(Path(job["request"]))
            require(sha(canonical(request)) == job["request_sha256"], "TARGET request changed")
            with tempfile.TemporaryFile(dir=self.directory) as output:
                self._transfer("fetch", request, output)
                output.seek(0)
                receive_evidence(output, evidence, request, lambda stage: self._verify(current, stage))
        relation = self._verify(current, evidence)
        bind_target(self.directory, self.b, current["current_candidate"], relation)

    def _verify(self, current, evidence):
        candidate = current["current_candidate"]
        snapshot = self.directory / "snapshots" / candidate["candidate_id"]
        require(evidence.is_absolute()
                and evidence.resolve(strict=True) == evidence
                and evidence.is_dir(),
                "TARGET evidence directory is missing")
        raw = read_protected(evidence / "target-record.json", protected=True)
        body = decode_json(raw)
        require(body["candidate_id"] == candidate["candidate_id"]
                and body["candidate_fingerprint"] == fingerprint(snapshot),
                "TARGET evidence candidate binding differs")
        relation = {
            "path": str(evidence),
            "record_sha256": sha(raw),
            "candidate_id": body["candidate_id"],
            "candidate_fingerprint": body["candidate_fingerprint"],
        }
        contract = read(Path(self.b["frozen"]) / "task.yaml")
        load_target(
            relation,
            judge_root=self.directory.parent.parent,
            frozen=Path(self.b["frozen"]),
            freeze_digest=current["freeze_digest"],
            contract=contract,
            snapshot=snapshot,
            collector_digest=current["collector"]["sha256"],
        )
        return relation
