"""Reconcile scheduler jobs and connect Judge receipts to Clawo evidence."""

import os
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

from judge.bindings import snapshot_digest, subdir
from judge.model import Attempt, Status, VERDICTS
from judge.receipts import Slot, active
from task import TaskError, freeze
from task.runner import decode_json
from task.schema import canonical, digest, fields, integer

from goal.workflow.candidate import DraftViolation, capture, inventory, snapshot_manifest
from goal.workflow.guidance import HINTS, event, placement_event
from goal.workflow.io import Blocked, Clawo, RemoteError, ident, read, require, safe, save, sha
from goal.workflow.runtime import receipt, record, runtime, set_attempt
from goal.workflow.spec import FINAL, gate_checks
from goal.workflow.target_jobs import TargetJobs

NONTERMINAL_JOB = {"queued", "running"}
TERMINAL_JOB = {"succeeded", "failed", "cancelled"}


class Attempts:
    def __init__(self, binding):
        self.b = binding
        self.directory = Path(binding["run_dir"])
        self.path = self.directory / "attempts.json"
        self.state = read(self.path, missing={"jobs": {}, "calls": {}, "links": {}, "actions": {}, "invalid": []})
        self.clawo = Clawo(binding)
        self.targets = TargetJobs(self) if binding.get("evidence_kind") == "official_target" else None

    def persist(self):
        save(self.path, self.state)

    def _remaining(self):
        seconds = self.b["deadline"] - time.time()
        require(seconds > 0, "workflow wall budget exhausted")
        return seconds

    def _command(self, argv, *, scheduler=False, timeout=None, stdin=None, stdout=subprocess.PIPE):
        env = {"PATH": os.defpath, "LANG": "C.UTF-8", "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1",
               "MODELADAPTER_JUDGE_ROOT": self.b["root"], "MODELADAPTER_RUN_ID": self.b["run_id"]}
        cwd = self.b["tool_cwd"] if scheduler else Path(self.b["entry"]).parents[2]
        limit = min(self._remaining(), timeout or 10) if scheduler else self._remaining()
        return subprocess.run(argv, cwd=cwd, env=env, timeout=limit, stdin=stdin, stdout=stdout, stderr=subprocess.PIPE,
                              text=True, errors="replace")

    def _scheduler(self, op, job):
        reply = self._command([*self.b["scheduler_argv"], op, "--key", job["key"]], scheduler=True)
        require(reply.returncode == 0, f"scheduler {op} outcome is unknown")
        result = decode_json(reply.stdout)
        require(isinstance(result, dict) and result.get("key") == job["key"], "scheduler key mismatch")
        return result

    @staticmethod
    def _job_key(identity, check, attempt):
        parts = [identity.run_id, identity.candidate_id, identity.candidate_digest, check, attempt.attempt_id, "target"]
        return sha(canonical(parts))

    def ensure_target(self):
        if self.targets is not None:
            try:
                self.targets.ensure()
            except (Blocked, TaskError, OSError, ValueError, KeyError, TypeError,
                    subprocess.TimeoutExpired) as exc:
                self.state["target_error"] = str(exc)
                self.persist()
                raise
            if "target_error" in self.state:
                self.state.pop("target_error")
                self.persist()

    def _job(self, key):
        jobs = self.state["jobs"]
        if key not in jobs:
            jobs[key] = {"key": key, "side": "target"}
            self.persist()
        job = jobs[key]
        require(job.get("key") == key and job.get("side") == "target", "scheduler ledger key or side changed")
        may_submit = "job_id" not in job
        while True:
            record = self._scheduler("query", job)
            if record.get("result") == "absent":
                require(may_submit, "scheduler lost a known or previously submitted job")
                may_submit = False
                # The durable key precedes the side effect, even if submit never answers.
                try:
                    record = self._scheduler("submit", job)
                except (OSError, ValueError, Blocked, subprocess.TimeoutExpired):
                    record = self._scheduler("query", job)
            require(record.get("result") == "found", "scheduler outcome is ambiguous")
            job_id = ident(record.get("job_id"))
            require(job.get("job_id", job_id) == job_id, "conflicting scheduler job IDs")
            status = record.get("status")
            require(status in NONTERMINAL_JOB | TERMINAL_JOB, "unknown scheduler state")
            job.update(job_id=job_id, status=status, cleaned=record.get("cleaned") is True)
            self.persist()
            if status in TERMINAL_JOB:
                require(status == "succeeded" and job["cleaned"], "scheduler job did not succeed and clean up")
                return
            may_submit = False
            time.sleep(min(0.15, self._remaining()))

    def _receipt(self, run, check, *, checks=None, required=False):
        result = receipt(run, check, checks=checks, required=required)
        if result is not None:
            path = result.path.relative_to(run.directory).as_posix()
            require(path not in self.state["invalid"], "Judge exit/receipt disagreement")
            if check in self.b["scheduled_checks"]:
                key = self._job_key(run.identity, check, run.attempts[check])
                job = self.state["jobs"].get(key, {})
                require(job.get("key") == key and job.get("side") == "target"
                        and job.get("status") == "succeeded" and job.get("cleaned") is True,
                        f"Judge receipt has no successful, cleaned scheduler job: {check}")
                ident(job.get("job_id"))
        return result

    def check_expiry(self, run, checks):
        for check in checks:
            active(run.attempts[check])

    def final_receipt(self, run, checks, *, required=False):
        require(checks.keys() == set(run.contract["required_checks"]) - {FINAL}
                and all(r.status is Status.PASS for r in checks.values()),
                "Final requires all current PASS receipts")
        refs = {check: r.reference(run) for check, r in checks.items()}
        result = self._receipt(run, FINAL, checks=refs, required=required)
        self.check_expiry(run, checks)
        return result

    @staticmethod
    def _evidence_id(node, row):
        require(type(row.get("visits")) is int and type(row.get("attempts")) is int
                and row["visits"] > 0 and row["attempts"] > 0, "Clawo attempt identity is missing")
        return f"{node}-v{row['visits']:02d}-{row['attempts']:02d}"

    def _reference(self, run, check, result):
        reference = {"path": result.path.relative_to(run.directory).as_posix(), "body_sha256": result.body_sha256}
        if check in self.b["scheduled_checks"]:
            key = self._job_key(run.identity, check, run.attempts[check])
            reference.update(job_key=key, job_id=self.state["jobs"][key]["job_id"])
        return reference

    def _capture_draft(self, run, node):
        captured = self.state.setdefault("gate_candidates", {})
        visit = node + ":" + str(run["nodes"][node]["visits"])
        previous = captured.get(visit)
        with record(self.directory, self.b) as current:
            if previous == current["current_candidate"]["candidate_id"]:
                return current["current_candidate"]["snapshot_digest"]
            frozen = Path(self.b["frozen"])
            if "placement_digest" in self.b:
                require(sha((frozen / "freeze.json").read_bytes()) == current["freeze_digest"],
                        "protected freeze digest mismatch")
            contract = read(frozen / "task.yaml")
            require(self.b["write_paths"] == contract["write_paths"],
                    "workflow write paths differ from frozen authorization")
            candidate = capture(Path(self.b["cwd"]), self.directory / "snapshots",
                                self.b["workspace_baseline"], contract["write_paths"],
                                contract=contract)
            require(previous in (None, candidate["candidate_id"]),
                    "candidate changed during a Gate visit")
            captured[visit] = candidate["candidate_id"]
            self.persist()
            if candidate != current["current_candidate"]:
                current.update(current_candidate=candidate, attempts={})
                current.pop("target", None)
                save(self.directory / "run.json", current)
                self.b.pop("run_binding_digest", None)
        if "run_binding_digest" not in self.b:
            # A placement verifier exits before the Judge verifier starts.
            # Local runs need the new binding at that boundary. TARGET binds
            # later, after the scheduler has produced evidence.
            if self.targets is None:
                with runtime(self.directory, self.b) as (current, _):
                    self.b["run_binding_digest"] = current.identity.run_binding_digest
            save(self.directory / "binding.json", self.b)
        return candidate["snapshot_digest"]

    def _placement(self, run, node):
        evidence = self._evidence_id(node, run["nodes"][node])
        checks = self.state.setdefault("placement_checks", {})
        try:
            freeze.verify(Path(self.b["frozen"]), check_inputs=False)
            result = {"status": "PASS", "draft_digest": self._capture_draft(run, node)}
        except DraftViolation as exc:
            result = {"status": "FAIL", **exc.diagnostic}
        except (Blocked, TaskError) as exc:
            checks[evidence] = {"status": "BLOCKED", "reason": str(exc)}
            self.persist()
            raise
        require(checks.get(evidence, result) == result, "conflicting placement evidence")
        checks[evidence] = result
        self.persist()
        print(canonical(result).decode(), end="", flush=True)
        return int(result["status"] != "PASS")

    def _placement_result(self, run, node, passed):
        evidence, bundle = self._bundle(run, node, ["placement"], passed)
        command, = bundle["results"]
        result = self.state.get("placement_checks", {}).get(evidence, {})
        require(command.get("required") is True and command.get("type") == "command"
                and command.get("passed") is passed and result.get("status") == ("PASS" if passed else "FAIL"),
                "missing or inconsistent placement evidence")
        if not passed:
            require(not command.get("timedOut") and command.get("tail") == canonical(result).decode().rstrip(),
                    "placement failure differs from the verifier output")
        links = self.state.setdefault("placement_links", {})
        link = digest({"diagnostic": result, "bundle": bundle})
        require(links.get(evidence, link) == link, "placement evidence changed")
        if evidence not in links:
            links[evidence] = link
            self.persist()
        return evidence, result

    def _repair_placement(self, run, node):
        evidence, issue = self._placement_result(run, node, False)
        actions = self.state["actions"]
        require(actions.get(evidence, "repair-placement") == "repair-placement", "conflicting placement repair")
        if evidence not in actions and len(actions) >= self.b["repair_limit"]:
            return 1
        require(digest(snapshot_manifest(inventory(Path(self.b["cwd"])))) == issue["draft_digest"],
                "draft changed after placement failure")
        with record(self.directory, self.b) as current:
            candidate = current["current_candidate"]
            snapshot = subdir(self.directory, "snapshots", ident(candidate["candidate_id"]))
            require(candidate["candidate_id"] == "c-" + candidate["snapshot_digest"]
                    and snapshot_digest(snapshot) == candidate["snapshot_digest"],
                    "previous snapshot changed before placement repair")
            actions[evidence] = "repair-placement"
            self.persist()
            observation = placement_event(self.b, evidence, issue) if "rsi_policy" in self.b else None
            save(self.directory / "handoff.json", {
                **self._guidance(observation), "stage": "adaptation", "run_id": self.b["run_id"],
                "candidate_id": candidate["candidate_id"], "snapshot_digest": candidate["snapshot_digest"],
                "workspace": self.b["cwd"], "frozen": self.b["frozen"], "deadline": self.b["deadline"],
                "repairs_remaining": self.b["repair_limit"] - len(actions), "checks": {}, "placement": issue,
            })
        self.steer("adaptation", evidence)
        return 0

    def require_current_draft(self, current):
        if "workspace_baseline" in self.b:
            require("c-" + digest(snapshot_manifest(inventory(Path(self.b["cwd"])))) == current.identity.candidate_id,
                    "editable candidate differs from the verified snapshot")

    def _record_call(self, run, node, operation, check):
        row = run["nodes"][node]
        evidence_id = self._evidence_id(node, row)
        require(row["state"] == "running", f"Clawo node {node} is not executing")
        calls = self.state["calls"].setdefault(evidence_id, {})

        def read_result(current, *, required=False):
            if check == FINAL:
                self.require_current_draft(current)
                return self.final_receipt(current, self.final_gate_receipts(run, current), required=required)
            return self._receipt(current, check, required=required)

        def record_result(current, result):
            call = self._reference(current, check, result)
            require(calls.get(check, call) == call, "conflicting receipt for the same Clawo evidence")
            require(all(other == call
                        for bound in self.state["calls"].values() if (other := bound.get(check))
                        and other["path"] == call["path"]), f"Judge receipt or job association changed: {check}")
            calls[check] = call
            self.persist()
            if result.status is not Status.PASS:
                print(canonical({"status": result.status.value, "reason": result.reason,
                                 "receipt": result.reference(current)}).decode(), end="", flush=True)
            return VERDICTS[result.status]

        if operation == "verify":
            if "placement_digest" in self.b:
                owner = node.removesuffix("-gate") + "-placement"
                _, placement = self._placement_result(run, owner, True)
                with record(self.directory, self.b) as value:
                    require(value["current_candidate"]["snapshot_digest"] == placement["draft_digest"],
                            "placement verdict belongs to a different candidate")
                if not calls:
                    require(digest(snapshot_manifest(inventory(Path(self.b["cwd"])))) == placement["draft_digest"],
                            "draft changed after placement check")
            elif "workspace_baseline" in self.b:
                self._capture_draft(run, node)
            self.ensure_target()
        with runtime(self.directory, self.b) as (current, run_record):
            if "run_binding_digest" not in self.b:
                self.b["run_binding_digest"] = current.identity.run_binding_digest
                save(self.directory / "binding.json", self.b)
            result = read_result(current)
            if result is not None:
                return record_result(current, result)
            require(check not in calls, f"missing Judge receipt previously linked to {evidence_id}")
            # A missing receipt behind any older evidence for this exact slot must not be recreated.
            attempt = current.attempts.get(check)
            if attempt:
                path = Slot.for_check(current, check, attempt).receipt.relative_to(current.directory).as_posix()
                require(not any(bound.get(check, {}).get("path") == path for bound in self.state["calls"].values()),
                        f"missing Judge receipt previously recorded for {check}")
            else:
                attempt = Attempt(uuid4().hex, int(self.b["deadline"]))
                active(attempt)
                set_attempt(current, run_record, check, attempt)
        # Workflow lock remains held. The scheduler and Judge never inherit the Runtime lock.
        identity = current.identity
        if check in self.b["scheduled_checks"]:
            self._job(self._job_key(identity, check, attempt))
            with runtime(self.directory, self.b) as (current, _):
                self._same_attempt(identity, attempt, current, check)

        argv = [self.b["python"], "-s", "-B", "-m", "judge", operation, "--task-id", self.b["task_id"],
                "--candidate-id", identity.candidate_id]
        if operation == "verify":
            argv.extend(["--check-id", check])
        child = self._command(argv)
        if child.stderr:
            print(child.stderr[-4000:], end="", file=sys.stderr)
        with runtime(self.directory, self.b) as (current, _):
            self._same_attempt(identity, attempt, current, check)
            result = read_result(current, required=True)
            if child.returncode != VERDICTS[result.status]:
                self.state["invalid"].append(self._reference(current, check, result)["path"])
                self.persist()
                require(False, "Judge exit/receipt disagreement")
            return record_result(current, result)

    @staticmethod
    def _same_attempt(identity, attempt, after, check):
        require(identity == after.identity and attempt == after.attempts.get(check),
                "current candidate or active attempt changed during Judge check")
        active(attempt)

    def final_gate_receipts(self, run, current):
        gates = gate_checks(self.b)
        if "placement_digest" in self.b:
            _, placement = self._placement_result(run, "precision-placement", True)
            require(current.identity.candidate_id == "c-" + placement["draft_digest"],
                    "final placement verdict belongs to a different candidate")
        # A later gate supersedes an earlier gate for a check it repeats.
        # A check unique to an earlier gate must still have a current link there.
        owners = {check: node for node, checks in gates.items() for check in checks}
        required = set(current.contract["required_checks"]) - {FINAL}
        require(owners.keys() == required, "Workflow gates do not cover every required Judge check")
        matched = {}
        for node, checks in gates.items():
            selected = {check for check in checks if owners[check] == node}
            if selected:
                matched.update(self.associate(run, node, checks, current, node_pass=True, selected=selected))
        self.check_expiry(current, matched)
        return matched

    def _bundle(self, run, node, checks, node_pass, evidence_id=None):
        row = run["nodes"].get(node, {})
        expected_id = self._evidence_id(node, row)
        require(row.get("evidenceId") == expected_id and evidence_id in (None, expected_id)
                and row.get("state") in ("succeeded", "failed"), f"missing current Clawo evidence for {node}")
        bundle = self.clawo.evidence(expected_id)
        require(isinstance(bundle, dict) and bundle.get("evidenceId") == expected_id and bundle.get("node") == node
                and bundle.get("runId") == self.b["run_id"] and bundle.get("contractId") == node
                and bundle.get("cwd") == self.b["run_dir"] and type(bundle.get("passed")) is bool
                and bundle["passed"] == (row["state"] == "succeeded")
                and node_pass in (None, bundle["passed"]), f"Clawo evidence identity or verdict mismatch for {node}")
        key = "run" if node == "final" else None
        hashes = run.get("contractHashes", {})
        expected_hash = hashes.get(key) if key else hashes.get("nodes", {}).get(node)
        require(bool(expected_hash) and bundle.get("contractHash") == expected_hash, f"Clawo contract hash mismatch for {node}")
        results = bundle.get("results")
        require(isinstance(results, list) and len(results) == len(checks) and all(isinstance(r, dict) for r in results) and
                [r.get("id") for r in results] == checks, f"incomplete or conflicting Clawo results for {node}")
        return expected_id, bundle

    def associate(self, run, node, checks, current, *, node_pass, evidence_id=None, receipts=None, selected=None):
        expected_id, bundle = self._bundle(run, node, checks, node_pass, evidence_id)
        results = bundle["results"]
        calls = self.state["calls"].get(expected_id, {})
        require(calls.keys() == set(checks), f"missing or conflicting Judge result for {node}")
        selected = set(checks) if selected is None else selected
        matched = {}
        for check, result in zip(checks, results):
            require(result.get("required") is True and result.get("type") == "command"
                    and type(result.get("passed")) is bool and (not bundle["passed"] or result["passed"]),
                    f"invalid Clawo command result for {check}")
            if check not in selected:
                continue
            observed = receipts[check] if receipts is not None else self._receipt(current, check, required=True)
            call = self._reference(current, check, observed)
            require(calls.get(check) == call and result["passed"] is (observed.status is Status.PASS),
                    f"Judge and Clawo evidence differ for {check}")
            matched[check] = observed
        previous = self.state["links"].get(expected_id, {})
        require(all(calls.get(check) == ref for check, ref in previous.items()),
                "conflicting Clawo evidence association")
        links = {**previous, **{check: calls[check] for check in matched}}
        if links != previous:
            self.state["links"][expected_id] = links
            self.persist()
        return matched

    def dispatch(self, run, node, operation, check):
        self._remaining()
        gates = gate_checks(self.b)
        if operation == "placement":
            return self._placement(run, node)
        if operation == "repair-placement":
            return self._repair_placement(run, check)
        if operation == "verify":
            require(check in gates[node], "check not required in this stage")
            return self._record_call(run, node, operation, check)
        if operation == "accept":
            require(node == "final" and check == FINAL, "invalid Final Contract dispatch")
            return self._record_call(run, node, operation, check)
        if operation == "blocked":
            require(False, "Gate has no authorized route; inspect handoff and Judge diagnostics")
        with runtime(self.directory, self.b) as (current, _):
            passed = operation == "advance"
            matched = self.associate(run, check, gates[check], current, node_pass=passed)
            self.check_expiry(current, matched)
            if passed:
                if "workspace_baseline" in self.b and check == "adaptation-gate":
                    self.write_handoff(current, "precision", matched)
                    if run["nodes"]["precision-goal"]["visits"]:
                        self.steer("precision", run["nodes"][check]["evidenceId"])
                return 0
            evidence_id = run["nodes"][check]["evidenceId"]
            action = self.state["actions"].get(evidence_id)
            if action is not None:
                if action == operation and "workspace_baseline" in self.b:
                    self.handoff_repair(current, action, matched, evidence_id)
                return int(action != operation)
            failed = {c: r.status for c, r in matched.items() if r.status is not Status.PASS}
            if operation != disposition(failed) or len(self.state["actions"]) >= self.b["repair_limit"]:
                return 1
            if "workspace_baseline" in self.b:
                calls = self.state["calls"]
                failing = {name: calls[evidence_id][name] for name in failed}
                for previous, repair in self.state["actions"].items():
                    prior = calls.get(previous, {})
                    if repair == operation and all(prior.get(name) == ref for name, ref in failing.items()):
                        reason = "Repair left an unchanged candidate with the same failing Judge receipts"
                        self.state["repair_stall"] = {"candidate_id": current.identity.candidate_id, "reason": reason}
                        self.persist()
                        raise Blocked(reason)
            self.state["actions"][evidence_id] = operation
            self.persist()
            if "workspace_baseline" in self.b:
                self.handoff_repair(current, operation, matched, evidence_id)
            return 0

    def handoff_repair(self, current, action, receipts, evidence_id):
        stage = action.removeprefix("repair-")
        self.write_handoff(current, stage, receipts)
        self.steer(stage, evidence_id)

    def steer(self, stage, evidence_id):
        # The passing routing predicate is itself a Verifier. Its result supersedes
        # the red Gate in Clawo; the native steer queue reopens a settled Goal.
        path = self.directory / "handoff.json"
        text = f"Continue the {stage} stage for {evidence_id}. Read the updated handoff at {path} before acting."
        try:
            reply = self.clawo.request("steer", text=text)
        except RemoteError:
            self._remaining()
            reply = self.clawo.request("steer", text=text)
        require(reply.get("steered") is True, "Clawo did not queue the handoff for the next Goal")

    def _guidance(self, observation):
        if observation:
            archive = subdir(self.directory, "rsi-events", create=True)
            save(archive / (observation["id"] + ".json"), observation)
            action = observation["suggestion"]
            if action:
                return {"repair_hint": {"action": action, "instruction": HINTS[action],
                                        "policy_digest": observation["policy_digest"]}}
        return {}

    def write_handoff(self, current, stage, receipts):
        guidance = self._guidance(event(self.b, receipts)) if "rsi_policy" in self.b else {}
        save(self.directory / "handoff.json", {
            **guidance,
            "stage": stage, "run_id": current.identity.run_id, "candidate_id": current.identity.candidate_id,
            "candidate_digest": current.identity.candidate_digest, "workspace": self.b["cwd"],
            "frozen": str(current.frozen), "deadline": self.b["deadline"],
            "repairs_remaining": self.b["repair_limit"] - len(self.state["actions"]),
            "checks": {name: {**receipt.reference(current), "reason": receipt.reason}
                       for name, receipt in receipts.items()},
        })

    def describe(self, current):
        checks = {}
        receipts = {}
        for check in [*self.b["checks"], FINAL]:
            attempt = current.attempts.get(check)
            if not attempt:
                continue
            row = {"attempt_id": attempt.attempt_id, "valid_until": attempt.valid_until}
            if check in self.b["scheduled_checks"]:
                job = self.state["jobs"].get(self._job_key(current.identity, check, attempt))
                if job:
                    row["job"] = job
            try:
                if check != FINAL:
                    observed = self._receipt(current, check)
                else:
                    observed = self.final_receipt(current, receipts) if receipts.keys() == set(self.b["checks"]) else None
                if observed is not None:
                    receipts[check] = observed
                    call = self._reference(current, check, observed)
                    row.update(status=observed.status.value, reason=observed.reason, receipt=call,
                               evidence_ids=[key for key, calls in self.state["links"].items() if calls.get(check) == call])
            except (Blocked, TaskError, OSError, ValueError, KeyError, TypeError) as exc:
                row["reason"] = str(exc)
            checks[check] = row
        return checks, self.b["repair_limit"] - len(self.state["actions"])


def disposition(failed):
    # The real CPU Judge has no transient/retry hint. Only observed fixture mismatches are repairable.
    if failed and all(c in {"functional", "data", "numerics"} and status == Status.FAIL for c, status in failed.items()):
        return "repair-precision" if failed.keys() == {"numerics"} else "repair-adaptation"
    return None
