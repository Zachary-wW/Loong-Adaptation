"""Drive the trusted Workflow CLI, real Judge, and pinned Clawo via local IPC."""

import fcntl
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import unittest
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tests.judge import test_judge_cli
from judge.model import CHECKS, FINAL, Status
from judge.receipts import lock
from task.schema import digest
from tests.workflow.fixtures.runner import owner, runner_env, runner_logs
from tests.cli_fixture import ROOT, CliFixture
from goal.workflow.__main__ import fingerprint, handoff, main
from goal.workflow.attempts import Attempts
from goal.workflow.io import Blocked, Clawo, RemoteError, locked, read, runner_config
from goal.workflow.runtime import runtime
from tests.workflow.fixtures.driver import publish, select

PACKAGE = os.environ.get("WORKFLOW_CLAWO_PACKAGE")
DRIVER = ROOT / "tests" / "workflow" / "fixtures" / "driver.py"


class WorkflowFixture(CliFixture):
    def prepare_integration(self):
        self.task["budget"].update(max_wall_seconds=45, max_repair_rounds=1)
        test_judge_cli.JudgeCLI.prepare(self)
        self.protected.chmod(0o700)
        self.workflow_config = self.protected / "config.json"

    def config_for(self):
        publish(self.workflow_config, {"scheduler_argv": [sys.executable, "-I", "-B", str(DRIVER)],
                                       "scheduled_checks": ["numerics"]})

    def setup_run(self, run, plan=None, **recipe):
        directory = self.protected / "runs" / run
        (directory / "snapshots").mkdir(parents=True, mode=0o700, exist_ok=True)
        shutil.copyfile(self.run / "collector.py", directory / "collector.py")
        for candidate, overrides in (("c0", recipe), ("c1", {})):
            snapshot = directory / "snapshots" / candidate
            snapshot.mkdir()
            publish(snapshot / "recipe.json", {"registry": "fixture", "builder": "native", "sampler": "stride", **overrides})
        publish(directory / "run.json", {**self.record, "run_id": run, "workflow_digest": fingerprint()})
        select(directory, "c0")
        publish(directory / "plan.json", {"binder": [sys.executable, str(DRIVER)], **(plan or {})})
        return directory

    def select(self, candidate):
        # Standalone fixture preparation calls this hook. Integration runs bind their own snapshots.
        pass

    def args(self, operation, run):
        args = [operation, "--root", str(self.protected), "--run-id", run]
        if operation == "start":
            args += ["--config", str(self.workflow_config), "--frozen", str(self.output)]
        return args

    def read_receipt(self, directory, check, candidate="c0"):
        record = json.loads((directory / "run.json").read_text())
        slot = directory / "receipts" / candidate / check / record["attempts"][check]["attempt_id"]
        return slot / "receipt.json"

    @staticmethod
    def jsonl(path):
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


class WorkflowLocalTests(WorkflowFixture):
    def setUp(self):
        super().setUp()
        self.prepare_integration()
        self.config_for()

    def test_rejects_unpinned_runtime_code(self):
        package = self.protected / "clawo"
        (package / "dist/src").mkdir(parents=True)
        publish(package / "package.json", {"name": "@enderfga/claw-orchestrator", "version": "8.6.0"})
        (package / "dist/src/session-manager.js").write_text("throw Error('unexpected')")
        with self.assertRaisesRegex(Blocked, "runtime files differ"):
            runner_config({"clawo_package": str(package)})

    def test_http_config_cannot_launch_a_new_run(self):
        with self.assertRaisesRegex(Blocked, "remove HTTP"):
            runner_config({"clawo_url": "http://127.0.0.1:12345"})

    def test_same_failed_receipt_does_not_consume_another_managed_repair(self):
        _, binding = self.start_local("unchanged-repair")
        binding.update(workspace_baseline={}, repair_limit=2)
        attempts = Attempts(binding)
        ref = {"path": "same-failed-receipt", "body_sha256": "same-proof"}
        first = "precision-gate-v01-01"
        second = "precision-gate-v02-01"
        attempts.state["actions"][first] = "repair-precision"
        attempts.state["calls"].update({first: {"numerics": ref}, second: {"numerics": ref}})
        run = {"nodes": {"precision-gate": {"evidenceId": second}}}
        current = SimpleNamespace(identity=SimpleNamespace(candidate_id="c-unchanged"))
        with (patch("goal.workflow.attempts.runtime", return_value=nullcontext((current, {}))),
              patch.object(attempts, "associate", return_value={"numerics": SimpleNamespace(status=Status.FAIL)}),
              patch.object(attempts, "check_expiry"), patch.object(attempts, "handoff_repair") as handoff):
            with self.assertRaisesRegex(Blocked, "unchanged candidate"):
                attempts.dispatch(run, "unused", "repair-precision", "precision-gate")
            handoff.assert_not_called()
        self.assertEqual(attempts.state["actions"], {first: "repair-precision"})
        self.assertEqual(json.loads(attempts.path.read_text())["repair_stall"]["candidate_id"], "c-unchanged")

    def test_owner_exit_after_connect_only_retries_offline_reads(self):
        client = Clawo({"run_dir": str(self.protected), "run_id": "closing"})
        with (patch.object(client, "_connect"), patch.object(client, "_launch") as offline,
              patch("goal.workflow.io.socket.socket") as channel):
            stream = channel.return_value.__enter__.return_value.makefile.return_value
            stream.__enter__.return_value.read.return_value = b""
            for op in ("state", "evidence"):
                client.request(op)
                offline.assert_called_once_with({"op": op})
                offline.reset_mock()
            for op in ("state", "steer", "cancel"):
                with self.assertRaisesRegex(RemoteError, "closed before replying"):
                    client.request(op, live=op == "state")
                offline.assert_not_called()

    def test_legacy_judge_override_and_standalone_attempts_cannot_start(self):
        directory = self.setup_run("not-started")
        config = json.loads(self.workflow_config.read_text())
        with patch("goal.workflow.__main__.Clawo.request") as request:
            publish(self.workflow_config, {**config, "judge_argv": [str(DRIVER)]})
            self.assertEqual(main(self.args("start", "not-started")), 2)
            publish(self.workflow_config, config)
            with lock(directory / ".runtime.lock"):
                record = json.loads((directory / "run.json").read_text())
                record["attempts"] = self.record["attempts"]
                publish(directory / "run.json", record)
            self.assertEqual(main(self.args("start", "not-started")), 2)
            request.assert_not_called()
        self.assertFalse((directory / "binding.json").exists())

    def test_formal_workflow_does_not_start_without_isolation(self):
        directory = self.setup_run("formal-blocked")
        record_path = directory / "run.json"
        record = json.loads(record_path.read_text())
        publish(record_path, {**record, "mode": "formal"})
        with patch("goal.workflow.__main__.Clawo.request") as request, redirect_stderr(StringIO()) as error:
            self.assertEqual(main(self.args("start", "formal-blocked")), 2)
            self.assertIn("enforceable candidate isolation", error.getvalue())
            request.assert_not_called()
        self.assertFalse((directory / "binding.json").exists())
        self.assertFalse((directory / "receipts").exists())

    def test_workflow_does_not_resume_with_mismatched_evidence_mode(self):
        directory, binding = self.start_local("resume-mode-mismatch")
        publish(directory / "binding.json", {**binding, "evidence_kind": "formal"})
        with patch("goal.workflow.__main__.Clawo.request") as request, redirect_stderr(StringIO()) as error:
            self.assertEqual(main(self.args("resume", "resume-mode-mismatch")), 2)
            self.assertIn("differ from the frozen task", error.getvalue())
            request.assert_not_called()

    def start_local(self, run, plan=None):
        directory = self.setup_run(run, plan)
        with (patch("goal.workflow.__main__.runner_config", return_value={"clawo_package": "/clawo", "node": "/node"}),
              patch("goal.workflow.__main__.subprocess.check_output", return_value=b"v22.0.0"),
              patch("goal.workflow.__main__.Clawo.request", return_value={"runId": run}),
              redirect_stdout(StringIO())):
            self.assertEqual(main(self.args("start", run)), 0)
        binding = json.loads((directory / "binding.json").read_text())
        return directory, binding

    def test_real_scheduled_judge_call_replays_without_a_second_subprocess(self):
        directory, binding = self.start_local("local-real-judge", {"scheduler": "lost-reply"})
        node = "precision-gate"
        verifier = {"nodes": {node: {"visits": 1, "attempts": 1, "state": "running"}}}
        with locked(directory, "workflow.lock"):
            self.assertEqual(Attempts(binding).dispatch(verifier, node, "verify", "numerics"), 0)
            path = self.read_receipt(directory, "numerics")
            before = (path.stat().st_ino, path.read_bytes())
            with patch.object(Attempts, "_command") as launch:
                self.assertEqual(Attempts(binding).dispatch(verifier, node, "verify", "numerics"), 0)
                launch.assert_not_called()
            self.assertEqual((path.stat().st_ino, path.read_bytes()), before)
        self.assertEqual(len(self.jsonl(directory / "scheduler.jsonl")), 1)
        self.assertEqual(json.loads(path.read_text())["body"]["job_ids"], [])

    def test_terminal_handoff_replays_real_final_and_all_required_receipts(self):
        directory, binding = self.start_local("local-final")
        gate = "precision-gate"
        run = {"state": "completed", "outcome": "verified",
               "contractHashes": {"run": "final-contract", "nodes": {gate: "precision-contract"}}, "nodes": {}}
        bundles = {}

        def begin(node):
            run["nodes"][node] = {"visits": 1, "attempts": 1, "state": "running"}

        def finish(node, contract, checks):
            eid = f"{node}-v01-01"
            run["nodes"][node].update(state="succeeded", evidenceId=eid)
            bundles[eid] = {"evidenceId": eid, "node": node, "runId": binding["run_id"], "contractId": node,
                            "cwd": str(directory), "passed": True, "contractHash": contract,
                            "results": [{"id": c, "required": True, "type": "command", "passed": True} for c in checks]}
            return eid

        def accepted():
            with runtime(directory, binding) as (current, _):
                return handoff(binding, run, False, Attempts(binding), current)["accepted"]

        with locked(directory), patch("goal.workflow.io.Clawo.evidence", side_effect=bundles.__getitem__):
            attempts = Attempts(binding)
            begin(gate)
            for check in binding["checks"]:
                self.assertEqual(attempts.dispatch(run, gate, "verify", check), 0)
            finish(gate, "precision-contract", binding["checks"])
            begin("final")
            self.assertEqual(attempts.dispatch(run, "final", "accept", FINAL), 0)
            final = finish("final", "final-contract", [FINAL])
            run["runContractVerdict"] = {"node": "final", "evidenceId": final, "passed": True}
            self.assertTrue(accepted())
            run["runContractVerdict"]["passed"] = False
            self.assertFalse(accepted())
            run["runContractVerdict"]["passed"] = True
            for check in (*CHECKS, FINAL):
                path = self.read_receipt(directory, check)
                saved = path.rename(path.with_suffix(".saved"))
                self.assertFalse(accepted(), check)
                saved.rename(path)
            select(directory, "c1")
            self.assertFalse(accepted())


@unittest.skipUnless(PACKAGE, "set WORKFLOW_CLAWO_PACKAGE to the pinned package directory")
class WorkflowTests(WorkflowFixture):
    def setUp(self):
        super().setUp()
        self.assertIsNotNone(shutil.which("node"), "Clawo runner tests require Node.js 22 on PATH")
        if self._testMethodName.startswith("test_managed_placement"):
            self.task["write_paths"].append("data")
            self.task["placement"] = {"model_key": "fixture", "paths": {
                "model": "model", "data": "data", "WORK_LOG.md": "log"}}
        self.prepare_integration()
        self.config_for()
        self.managed = ""

    def wait(self, predicate, *, ignored=(), timeout=18):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                result = predicate()
                if result:
                    return result
            except ignored:
                pass
            time.sleep(0.04)
        self.fail(runner_logs(self.protected))

    def run_cli(self, operation, run, *, code=0, raw=False):
        result = subprocess.run([sys.executable, "-B", "-m", "goal.workflow", *self.args(operation, run)],
                                cwd=ROOT, env=runner_env(self.protected, self.managed), capture_output=True, text=True, timeout=18)
        self.assertEqual(result.returncode, code, result.stdout + result.stderr + "\n" + runner_logs(self.protected))
        if raw:
            return result
        self.assertTrue(result.stdout, result.stderr)
        return json.loads(result.stdout)

    def terminal(self, run, *, timeout=18):
        def finished():
            state, _ = owner(self.protected, run).state()
            return state if state.get("state") in ("completed", "failed", "cancelled") else None
        return self.wait(finished, timeout=timeout)

    def assert_final(self, directory, handoff, candidate="c0"):
        self.assertTrue(handoff["accepted"], handoff)
        self.assertFalse(handoff["formal_acceptance"])
        self.assertEqual(handoff["current_candidate"]["candidate_id"], candidate)
        self.assertEqual(handoff["state"], "completed")
        self.assertEqual(handoff["outcome"], "verified")
        self.assertIs(handoff["run_contract_verdict"]["passed"], True)
        self.assertEqual(handoff["checks"][FINAL]["evidence_ids"], [handoff["run_contract_verdict"]["evidenceId"]])
        final = json.loads(self.read_receipt(directory, FINAL, candidate).read_text())
        self.assertEqual(final["body_sha256"], digest(final["body"]))
        self.assertEqual(final["body"]["status"], "PASS")
        self.assertEqual(set(final["body"]["checks"]), set(CHECKS))
        for check, ref in final["body"]["checks"].items():
            path = self.read_receipt(directory, check, candidate)
            self.assertEqual(directory / ref["path"], path)
            self.assertEqual(handoff["checks"][check]["attempt_id"], ref["attempt_id"])
            envelope = json.loads(path.read_text())
            self.assertEqual(envelope["body_sha256"], ref["body_sha256"])
            self.assertEqual(envelope["body"]["candidate_digest"], handoff["current_candidate"]["candidate_digest"])
            self.assertEqual(envelope["body"]["job_ids"], [])
        self.assertEqual(handoff["checks"]["numerics"]["job"]["status"], "succeeded")
        self.assertIs(handoff["checks"]["numerics"]["job"]["cleaned"], True)

    def test_cancel_and_offline_state_without_live_dispatch(self):
        run = "cancel-draft"
        directory = self.setup_run(run, {"pause": True})
        self.run_cli("start", run)
        self.wait((directory / "goals.jsonl").exists)
        client = owner(self.protected, run)
        with self.assertRaisesRegex(RemoteError, "wrong run ID"):
            client.request("cancel", runId="another-run")
        with locked(directory):
            self.assertTrue(self.run_cli("cancel", run)["cancelled"])
        self.assertEqual(self.terminal(run)["state"], "cancelled")
        self.wait(lambda: not (directory / "runner.sock").exists())
        self.assertEqual(client.state()[0]["state"], "cancelled")
        with self.assertRaisesRegex(RemoteError, "unavailable"):
            client.state(live=True)
        with self.assertRaisesRegex(RemoteError, "unavailable"):
            client.request("steer", text="stale")

    def test_replayed_handoff_does_not_queue_the_same_steer_again(self):
        run = "replayed-handoff"
        directory = self.setup_run(run, {"pause": True})
        self.run_cli("start", run)
        pid = int((directory / "owner.pid").read_text())
        self.wait((directory / "goals.jsonl").exists)
        attempts = Attempts(read(directory / "binding.json"))
        exchange = Clawo._exchange
        sent = []

        def lose_first_reply(client, channel, request):
            reply = exchange(client, channel, request)
            sent.append(request["text"])
            if len(sent) == 1:
                raise ConnectionResetError("Clawo closed before replying")
            return reply

        try:
            with patch.object(Clawo, "_exchange", lose_first_reply):
                for evidence in ("precision-gate-v01-01", "precision-gate-v02-01"):
                    attempts.steer("precision", evidence)
            self.assertEqual(len(sent), 3)
            self.assertEqual(sent[0], sent[1])
            events = self.jsonl(directory / "clawo" / run / "events.jsonl")
            self.assertEqual([e["text"] for e in events if e["type"] == "steer"], sent[1:])
        finally:
            self.run_cli("cancel", run)
            self.terminal(run)

            def owner_exited():
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    return True
                return False

            self.wait(owner_exited)

    def test_start_status_final_and_protected_paths(self):
        out = self.target / "probe.json"
        directory = self.setup_run("accept")
        targets = [self.output / "freeze.json", directory / "run.json", directory / "binding.json",
                   directory / "receipts" / "candidate.json", self.workflow_config]
        publish(directory / "plan.json", {"candidate_probe": [str(ROOT / "tests" / "workflow" / "fixtures" / "cpu-candidate.mjs"),
                                                                 str(out), *map(str, targets)]})
        self.assertEqual(self.run_cli("start", "accept")["run_id"], "accept")
        self.terminal("accept")
        self.wait(lambda: not (directory / "runner.sock").exists())
        self.assert_final(directory, self.run_cli("status", "accept"))
        self.assertEqual(self.jsonl(directory / "goals.jsonl"), ["adaptation-goal", "precision-goal"])
        self.assertEqual(len(list((directory / "receipts").rglob("receipt.json"))), 5)
        candidate_probe = json.loads(out.read_text())
        self.assertEqual(candidate_probe["denied"], list(map(str, targets)))
        self.assertEqual(candidate_probe["uid"], os.getuid())
        self.assertLessEqual(set(candidate_probe["env"]), {"__CF_USER_TEXT_ENCODING"})
        self.run_cli("start", "accept", code=2, raw=True)
        self.assert_final(directory, self.run_cli("resume", "accept"))

    def test_real_failure_repair_and_budget(self):
        for name, plan, recipe, repaired in (
            ("numerical", {"repair_candidate": "c1"}, {"delta": 0.5}, "precision-goal"),
            ("structural", {"repair_candidate": "c1"}, {"builder": "fallback"}, "adaptation-goal"),
            ("budget", {}, {"delta": 0.5}, None),
            ("inconclusive", {}, {"mode": "missing"}, None),
            ("collector-error", {}, {"mode": "error"}, None),
        ):
            with self.subTest(name=name):
                directory = self.setup_run(name, plan, **recipe)
                self.run_cli("start", name)
                self.terminal(name)
                result = self.run_cli("status", name, code=0 if repaired else 2)
                goals = self.jsonl(directory / "goals.jsonl")
                if repaired:
                    self.assertIn(repaired, [goal for goal in goals if goals.count(goal) > 1])
                    self.assert_final(directory, result, "c1")
                    self.assertEqual({p.parents[1].name for p in (directory / "receipts" / "c1").rglob("receipt.json")},
                                     {*CHECKS, FINAL})
                else:
                    self.assertFalse(result["accepted"])
                    self.assertFalse(list((directory / "receipts").glob(f"*/{FINAL}/*/receipt.json")))
                    self.assertEqual(result["actions_remaining"], 0 if name == "budget" else 1)

    def managed_config(self, scenario="numerics"):
        self.managed = scenario
        recipe = self.target / "model/recipe.json"
        recipe.parent.mkdir(exist_ok=True)
        publish(recipe, {"registry": "fixture", "builder": "fallback", "sampler": "reverse", "delta": 0.5})
        return {"collector": {"path": str(self.run / "collector.py"), "timeout_seconds": 4},
                "expected": self.record["expected"]}

    def test_managed_candidate_is_resnapshotted_at_each_gate(self):
        publish(self.workflow_config, self.managed_config())
        recipe = self.target / "model/recipe.json"
        run = "managed"
        directory = self.protected / "runs" / run
        self.run_cli("start", run)
        terminal = self.terminal(run)
        self.assertEqual(terminal["state"], "completed", "\n".join(
            f"{path.name}: {path.read_text()}" for path in (directory / "clawo" / run / "evidence").glob("**/checks/*.log")))
        result = self.run_cli("status", run)
        self.assertTrue(result["accepted"], result)
        self.assertFalse(result["formal_acceptance"])
        self.assertEqual(self.jsonl(directory / "goals.jsonl"), ["adaptation-goal", "precision-goal", "precision-goal"])
        final_id = result["current_candidate"]["candidate_id"]
        final = json.loads(self.read_receipt(directory, FINAL, final_id).read_text())["body"]
        for ref in final["checks"].values():
            body = json.loads((directory / ref["path"]).read_text())["body"]
            self.assertEqual((body["candidate_digest"], body["status"]), (final["candidate_digest"], "PASS"))
        rejected, = [p for p in directory.glob("receipts/*/numerics/*/receipt.json") if p.parents[2].name != final_id]
        self.assertEqual(json.loads(rejected.read_text())["body"]["status"], "FAIL")
        self.assertEqual(json.loads((directory / "snapshots" / final_id / "model/recipe.json").read_text()),
                         {"registry": "fixture", "builder": "native", "sampler": "stride"})
        publish(recipe, {"registry": "fixture", "builder": "fallback", "sampler": "reverse"})
        changed = self.run_cli("status", run, code=2)
        self.assertIn("editable candidate differs", changed["reason"])

    def run_placement(self, scenario, *, policy=None, success=False):
        config = self.managed_config(scenario)
        if policy is not None:
            config["rsi_policy"] = {"version": "1", "rules": policy}
        publish(self.workflow_config, config)
        directory = self.protected / "runs" / scenario
        self.run_cli("start", scenario)
        terminal = self.terminal(scenario, timeout=45)
        if success:
            self.assertEqual(terminal["state"], "completed", "\n".join(
                f"{path.name}: {path.read_text()}" for path in
                (directory / "clawo" / scenario / "evidence").glob("**/checks/*.log")))
        result = self.run_cli("status", scenario, code=0 if success else 2)
        self.assertEqual(result["accepted"], success, result)
        self.assertFalse(result["formal_acceptance"])
        return directory, result

    def test_managed_placement_repair(self):
        directory, result = self.run_placement("placement", policy={"misplaced_model": "place_model"}, success=True)
        self.assertEqual(self.jsonl(directory / "goals.jsonl"),
                         ["adaptation-goal", "adaptation-goal", "precision-goal"])
        self.assertEqual(result["actions_remaining"], 0)
        hint, = self.jsonl(directory / "hints.jsonl")
        self.assertEqual(hint["action"], "place_model")
        state = json.loads((directory / "attempts.json").read_text())
        evidence, = state["actions"]
        rejected = "c-" + state["placement_checks"][evidence]["draft_digest"]
        for folder in ("snapshots", "receipts"):
            self.assertFalse((directory / folder / rejected).exists())
        event_path, = (directory / "rsi-events").glob("*.json")
        observation = json.loads(event_path.read_text())
        self.assertEqual(observation["signals"], ["misplaced_model"])
        self.assertNotIn("wrong.py", event_path.read_text())
        from scripts.rsi.__main__ import load
        from scripts.rsi.distill import distill
        from scripts.rsi.harvest import harvest
        from task import TaskError

        self.assertEqual(harvest(directory, load)[0], [observation])
        with patch("scripts.rsi.distill.model_actions", side_effect=AssertionError):
            draft, = distill(directory, load, model="unused")["drafts"]
        self.assertTrue(draft["needs_review"])
        self.assertEqual(draft["action"], "place_model")
        self.assertNotIn("changes", draft)
        self.assertEqual(draft["placement"]["passing_candidate"], result["current_candidate"]["candidate_id"])

        def tamper(path):
            content = load(path)
            if path.name == "attempts.json":
                content["placement_checks"][evidence]["signal"] = "config_file"
            return content

        with self.assertRaisesRegex(TaskError, "placement evidence mismatch"):
            harvest(directory, tamper)

        def stale_pass(path):
            content = load(path)
            if path.name == "attempts.json":
                content["placement_checks"]["precision-placement-v02-01"] = {
                    "status": "FAIL", "draft_digest": rejected[2:]}
            return content

        with self.assertRaisesRegex(TaskError, "placement PASS"):
            harvest(directory, stale_pass)

    def test_managed_placement_shares_judge_budget_without_policy(self):
        directory, result = self.run_placement("placement-budget")
        self.assertEqual(result["actions_remaining"], 0)
        self.assertEqual(result["checks"]["numerics"]["status"], "FAIL")
        self.assertFalse((directory / "rsi-events").exists())
        self.assertEqual(self.jsonl(directory / "goals.jsonl"),
                         ["adaptation-goal", "adaptation-goal", "precision-goal"])

    def test_managed_placement_in_precision_reopens_adaptation(self):
        from scripts.rsi.__main__ import load
        from scripts.rsi.harvest import harvest

        directory, result = self.run_placement("placement-precision", success=True)
        self.assertEqual(self.jsonl(directory / "goals.jsonl"),
                         ["adaptation-goal", "precision-goal", "adaptation-goal", "precision-goal"])
        self.assertEqual(result["actions_remaining"], 0)
        sample, = harvest(directory, load)[0]
        self.assertIsNone(sample["suggestion"])
        self.assertEqual(sample["signals"], ["misplaced_model"])

    def test_managed_placement_repeat_stops_before_judge(self):
        directory, result = self.run_placement("placement-repeat", policy={})
        self.assertEqual(result["placement"]["signal"], "misplaced_model")
        self.assertEqual(result["actions_remaining"], 0)
        self.assertEqual(len(list((directory / "rsi-events").glob("*.json"))), 1)
        self.assertFalse((directory / "receipts").exists())
        self.assertEqual(self.jsonl(directory / "goals.jsonl"), ["adaptation-goal", "adaptation-goal"])

    def test_managed_placement_blocks_unauthorized_changes(self):
        directory, result = self.run_placement("placement-unauthorized", policy={})
        self.assertEqual(result["actions_remaining"], 1)
        self.assertFalse((directory / "rsi-events").exists())
        self.assertEqual(self.jsonl(directory / "goals.jsonl"), ["adaptation-goal"])

    def test_managed_precision_data_regression_returns_to_adaptation(self):
        from scripts.rsi.demo import examples
        from scripts.rsi.engine import EMPTY, evaluate

        _, _, policy = evaluate(examples(), EMPTY, 8)
        publish(self.workflow_config, {**self.managed_config("data-regression"), "rsi_policy": policy})
        run = "managed-data-regression"
        directory = self.protected / "runs" / run
        self.run_cli("start", run)
        self.terminal(run, timeout=self.task["budget"]["max_wall_seconds"])
        result = self.run_cli("status", run)
        self.assertTrue(result["accepted"], result)
        self.assertEqual(self.jsonl(directory / "goals.jsonl"),
                         ["adaptation-goal", "precision-goal", "adaptation-goal", "precision-goal"])
        self.assertEqual(result["actions_remaining"], 0)
        final_id = result["current_candidate"]["candidate_id"]
        data = [json.loads(p.read_text())["body"] for p in directory.glob("receipts/*/data/*/receipt.json")]
        failed, = [body for body in data if body["status"] == "FAIL"]
        self.assertEqual(failed["reason"], "unexpected observed builder")
        hint, = self.jsonl(directory / "hints.jsonl")
        self.assertEqual(hint["action"], "builder")
        event, = (directory / "rsi-events").glob("*.json")
        observation = json.loads(event.read_text())
        self.assertEqual(observation["signals"], ["builder"])
        self.assertEqual(observation["policy_digest"], hint["policy_digest"])
        self.assertFalse(observation["formal_acceptance"])
        from scripts.rsi.__main__ import load as load_json
        from scripts.rsi.harvest import harvest
        from task import TaskError

        pending, final_hash = harvest(directory, load_json)
        self.assertEqual(pending, [observation])
        from scripts.rsi.distill import distill
        draft, = distill(directory, load_json)["drafts"]
        self.assertEqual(draft["event"], observation)
        self.assertEqual(draft["action"], "builder")
        self.assertEqual(draft["changes"]["components"], ["builder"])
        self.assertTrue(draft["needs_review"])
        self.assertEqual(final_hash, json.loads(self.read_receipt(directory, FINAL, final_id).read_text())["body_sha256"])

        def corrupt(path):
            value = load_json(path)
            if path.name == "receipt.json" and value["body"]["status"] == "FAIL":
                value["body"]["reason"] = "different"
            return value

        with self.assertRaisesRegex(TaskError, "digest mismatch"):
            harvest(directory, corrupt)
        self.assertFalse(result["formal_acceptance"])
        final = json.loads(self.read_receipt(directory, FINAL, final_id).read_text())["body"]
        for ref in final["checks"].values():
            body = json.loads((directory / ref["path"]).read_text())["body"]
            self.assertEqual((body["candidate_digest"], body["status"]), (final["candidate_digest"], "PASS"))
        self.assertNotEqual(failed["candidate_digest"], final["candidate_digest"])

    @unittest.skipUnless(os.environ.get("MODELADAPTER_TEST_BWRAP"), "requires pinned bubblewrap")
    def test_native_cancel_stops_isolated_collector_and_child(self):
        config = self.managed_config()
        binary = Path(os.environ["MODELADAPTER_TEST_BWRAP"]).resolve(strict=True)
        config["cpu_sandbox"] = {"path": str(binary), "sha256": hashlib.sha256(binary.read_bytes()).hexdigest()}
        config["collector"]["timeout_seconds"] = 30
        Path(config["collector"]["path"]).write_text("""\
import fcntl
import os
import time
from pathlib import Path

with Path('/output/active').open('w') as stream:
    fcntl.flock(stream, fcntl.LOCK_EX)
    if os.fork() == 0:
        os.setsid()
        Path('/output/ready').touch()
        time.sleep(30)
        os._exit(0)
    os.wait()
""")
        publish(self.workflow_config, config)
        run = "cancel-running-target"
        directory = self.protected / "runs" / run
        self.run_cli("start", run)

        def ready_or_failed():
            for path in directory.glob("receipts/*/functional/*/receipt.json"):
                receipt = json.loads(path.read_text())["body"]
                self.fail(f"functional check ended before cancellation: {receipt['status']}: {receipt['reason']}")
            return next(directory.glob("receipts/*/functional/*/raw/run-001/ready"), None)

        ready = self.wait(ready_or_failed)
        with ready.with_name("active").open() as stream:
            def released():
                try:
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return False
                return True

            self.assertFalse(released(), "collector was not running at the cancel boundary")
            self.assertTrue(self.run_cli("cancel", run)["cancelled"])
            self.assertEqual(self.terminal(run)["state"], "cancelled")
            self.wait(released)
        self.assertFalse(self.run_cli("status", run, code=2)["accepted"])
        self.assertFalse(list(directory.glob(f"receipts/*/{FINAL}/*/receipt.json")))

    def test_terminal_status_rejects_stale_missing_and_wrong_receipts(self):
        run = "stale-final"
        directory = self.setup_run(run)
        self.run_cli("start", run)
        self.terminal(run)
        handoff = self.run_cli("status", run)
        self.assert_final(directory, handoff)
        for check in (*CHECKS, FINAL):
            path = self.read_receipt(directory, check)
            saved = path.with_name("receipt.saved")
            path.rename(saved)
            self.assertFalse(self.run_cli("status", run, code=2)["accepted"], check)
            saved.rename(path)

        for check, wrong in (("numerics", {"candidate_id": "c1"}), ("numerics", {"attempt_id": "unrelated"}),
                             ("numerics", {"check_id": "data"}), (FINAL, {"checks": {}})):
            with self.subTest(wrong=wrong):
                path = self.read_receipt(directory, check)
                saved = path.with_name("receipt.saved")
                body = {**json.loads(path.read_text())["body"], **wrong}
                path.rename(saved)
                publish(path, {"body": body, "body_sha256": digest(body)})
                self.assertFalse(self.run_cli("status", run, code=2)["accepted"])
                saved.replace(path)

        metrics = self.read_receipt(directory, "numerics").parent / "raw" / "run-001" / "metrics.jsonl"
        original_metrics = metrics.read_bytes()
        metrics.write_bytes(original_metrics + b"\n")
        self.assertFalse(self.run_cli("status", run, code=2)["accepted"])
        metrics.write_bytes(original_metrics)
        evidence_id = handoff["run_contract_verdict"]["evidenceId"]
        bundle = directory / "clawo" / run / "evidence" / evidence_id / "bundle.json"
        original = json.loads(bundle.read_text())
        publish(bundle, {**original, "runId": "wrong-run"})
        self.assertFalse(self.run_cli("status", run, code=2)["accepted"])
        publish(bundle, original)
        ledger_path = directory / "attempts.json"
        ledger = json.loads(ledger_path.read_text())
        key = handoff["checks"]["numerics"]["job"]["key"]
        publish(ledger_path, {**ledger, "jobs": {key: {**ledger["jobs"][key], "job_id": "other-job"}}})
        self.assertFalse(self.run_cli("status", run, code=2)["accepted"])
        publish(ledger_path, ledger)
        record_path = directory / "run.json"
        record = json.loads(record_path.read_text())
        expired = {**record["attempts"]["numerics"], "valid_until": int(time.time()) - 1}
        with lock(directory / ".runtime.lock"):
            publish(record_path, {**record, "attempts": {**record["attempts"], "numerics": expired}})
        self.assertFalse(self.run_cli("status", run, code=2)["accepted"])
        with lock(directory / ".runtime.lock"):
            publish(record_path, record)
        self.assert_final(directory, self.run_cli("status", run))
        select(directory, "c1")
        self.assertFalse(self.run_cli("status", run, code=2)["accepted"])

    def test_scheduler_query_disagreement_or_bad_cleanup_blocks(self):
        for plan in ("ambiguous", "failed", "unclean", "lost-reply"):
            with self.subTest(plan=plan):
                directory = self.setup_run(plan, {"scheduler": plan})
                self.run_cli("start", plan)
                self.terminal(plan)
                accept = plan == "lost-reply"
                result = self.run_cli("status", plan, code=0 if accept else 2)
                self.assertEqual(result["accepted"], accept)
                self.assertEqual(len(self.jsonl(directory / "scheduler.jsonl")), int(plan != "ambiguous"))
                self.assertEqual(self.read_receipt(directory, "numerics").is_file(), accept)

    def receipt_inventory(self, directory):
        files = [*directory.glob("receipts/**/receipt.json"), *directory.glob("receipts/**/invocation.json")]
        return {p.relative_to(directory): (p.stat().st_ino, p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest())
                for p in files}

    def test_restart_reattaches_job_and_reuses_actual_receipts(self):
        for run, marker, plan, published in (
            ("recover-submit", "submitted", {"scheduler": "interrupt"}, 3),
            ("recover-numerics", "published", {"interrupt_receipt": "numerics"}, 4),
            ("recover-final", "published", {"interrupt_receipt": FINAL}, 5),
        ):
            with self.subTest(run=run):
                directory = self.setup_run(run, plan)
                self.run_cli("start", run)
                boundary = directory / marker
                self.wait(boundary.is_file)
                pid = json.loads(boundary.read_text())["pid"]
                try:
                    os.kill(int((directory / "owner.pid").read_text()), signal.SIGKILL)
                finally:
                    os.kill(pid, signal.SIGKILL)
                ledger = json.loads((directory / "attempts.json").read_text())
                submitted, = self.jsonl(directory / "scheduler.jsonl")
                if marker == "submitted":
                    self.assertNotIn("job_id", ledger["jobs"][submitted])
                else:
                    check = plan["interrupt_receipt"]
                    self.assertTrue(self.read_receipt(directory, check).is_file())
                    self.assertFalse(any(check in calls for calls in ledger["calls"].values()))
                before = self.receipt_inventory(directory)
                self.assertEqual(sum(p.name == "receipt.json" for p in before), published)
                self.assertTrue(self.run_cli("status", run)["detached"])
                self.run_cli("resume", run)
                self.terminal(run)
                result = self.run_cli("status", run)
                self.assert_final(directory, result)
                self.assertEqual(self.jsonl(directory / "scheduler.jsonl"), [submitted])
                self.assertEqual(result["checks"]["numerics"]["job"]["key"], submitted)
                after = self.receipt_inventory(directory)
                self.assertEqual(sum(p.name == "receipt.json" for p in after), 5)
                self.assertEqual(sum(p.name == "invocation.json" for p in after), 3)
                self.assertEqual({p: after[p] for p in before}, before)

    def test_graceful_shutdown_allows_resume_or_detached_cancel(self):
        for action, expected in (("resume", "completed"), ("cancel", "cancelled")):
            with self.subTest(action=action):
                run = "suspend-" + action
                directory = self.protected / "runs" / run
                directory.mkdir(mode=0o700)
                client = Clawo({"runner": runner_config({}), "run_dir": str(directory), "run_id": run})
                check = {"id": "wait", "required": True, "spec": {"type": "command", "cmd": sys.executable,
                         "args": ["-I", "-c", "import time; time.sleep(1)"]}}
                spec = {"name": run, "nodes": [{"id": "final", "kind": "verifier", "contract": "run"}],
                        "contract": {"checks": [check]}}
                start = client.request("start", spec=spec, cwd=str(self.target))
                self.wait(lambda: client.state()[0]["state"] == "verifying")
                os.kill(start["pid"], signal.SIGTERM)
                self.wait(lambda: not (directory / "runner.sock").exists())
                record, detached = client.state()
                self.assertTrue(detached)
                self.assertTrue(record["suspended"])
                client.request(action)
                self.wait(lambda: not (directory / "runner.sock").exists())
                record, detached = client.state()
                self.assertFalse(detached)
                self.assertEqual(record["state"], expected)

    def test_clawo_terminal_barrier_without_http(self):
        def command(code):
            return {"id": "probe", "required": True, "spec": {"type": "command", "cmd": sys.executable,
                                                              "args": ["-I", "-c", f"raise SystemExit({code})"]}}

        stage = {"id": "stage", "kind": "verifier", "contract": {"checks": [command(0)]}}
        final = {"id": "final", "kind": "verifier", "contract": "run"}
        for run, nodes, passed in (
            ("skips-final", [{"id": "router", "kind": "router", "routes": [], "default": "stage"}, final, stage], None),
            ("masks-final", [{**final, "onFailure": "continue"}, stage], False),
        ):
            with self.subTest(run=run):
                directory = self.protected / "runs" / run
                directory.mkdir(mode=0o700)
                binding = {"runner": runner_config({}), "run_dir": str(directory), "run_id": run}
                publish(directory / "binding.json", binding)
                spec = {"name": run, "nodes": nodes, "contract": {"checks": [command(1)]}}
                response = Clawo(binding).request("start", spec=spec, cwd=str(self.target))
                self.assertEqual(response["runId"], run)
                record = self.terminal(run)
                self.assertEqual(record["nodes"]["stage"]["state"], "succeeded")
                self.assertEqual(record["state"], "failed")
                self.assertIs(record.get("runContractVerdict", {}).get("passed"), passed)
