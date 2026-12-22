"""Exercise formal TARGET binding with CPU Task evidence and pinned Clawo."""

import json
import os
import shutil
import signal
import stat
import subprocess
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from goal.workflow.attempts import Attempts
from goal.workflow.io import Clawo, RemoteError, locked, read, save
from judge.model import CHECKS, FINAL
from task.preflight import sha256_file
from task.schema import digest
from tests.cli_fixture import ROOT
from tests.target_fixture import EXPECTED, TargetFixture
from tests.workflow.fixtures.runner import finished_run, owner, runner_env, runner_logs


PACKAGE = os.environ.get("WORKFLOW_CLAWO_PACKAGE")
BRIDGE = ROOT / "tests/workflow/fixtures/target_bridge.py"


@unittest.skipUnless(PACKAGE, "set WORKFLOW_CLAWO_PACKAGE to the pinned package directory")
class TargetWorkflowTests(TargetFixture):
    def setUp(self):
        super().setUp()
        self.assertIsNotNone(shutil.which("node"), "Clawo runner tests require Node.js 22 on PATH")
        self.task["budget"].update(max_wall_seconds=45, max_repair_rounds=1)
        self.scenario = {
            "test_placement_repair_only_submits_corrected_target": "placement",
            "test_placement_repeat_keeps_target_unbound": "placement-repeat",
            "test_placement_rejects_writes_outside_frozen_scope": "placement-unauthorized",
            "test_placement_and_judge_repairs_share_budget": "placement-budget",
            "test_precision_placement_reopens_adaptation": "placement-precision",
            "test_precision_data_regression_returns_to_adaptation": "data-regression",
            "test_unchanged_failed_candidate_preserves_remaining_repair": "unchanged",
        }.get(self._testMethodName, "managed")
        if self.scenario.startswith("placement"):
            self.task["write_paths"].append("data")
            self.task["placement"] = {"model_key": "fixture", "paths": {
                "model": "model", "data": "data", "WORK_LOG.md": "log"}}
        if self.scenario == "unchanged":
            self.task["budget"]["max_repair_rounds"] = 2
        self.save()
        self.prepare_freeze()
        self.candidate_workspace = self.root / "target"
        (self.candidate_workspace / "model").mkdir()
        save(self.candidate_workspace / "model/recipe.json",
             {"registry": "fixture", "builder": "native", "sampler": "stride"})
        self.collector = self.make_collector()
        if self.scenario == "data-regression":
            source = self.collector.read_text()
            self.collector.write_text(source.replace(
                '"builder": "Builder"',
                '"builder": "Builder" if recipe["builder"] == "native" else "FallbackBuilder"',
            ))
        self.bwrap = self.make_bwrap()
        self.protected = self.root / "judge"
        self.protected.mkdir(mode=0o700)
        self.workflow_config = self.protected / "config.json"
        self.bridge_state = self.root / "bridge-state"
        self.bridge_state.mkdir(mode=0o700)
        self.evidence_root = self.root / "evidence"
        self.evidence_root.mkdir(mode=0o700)
        self.template = self.protected / "target-template.json"
        self.manifest = self.protected / "provisioning.json"
        self.prepare_provisioning()
        self.configure("normal", gpu_seconds=1)

    def prepare_provisioning(self):
        roles = {}
        for number, name in enumerate(("candidate", "launch", "collector", "judge"), 1):
            directory = self.root / "provisioned" / name
            directory.mkdir(mode=0o700, parents=True)
            roles[name] = {"uid": 2000 + number, "gid": 3000 + number,
                           "directory": str(directory)}
        launcher = self.root / "provisioned" / "launcher"
        launcher.write_text("#!/bin/dash\nexit 0\n")
        launcher.chmod(0o750)
        save(self.manifest, {
            "schema_version": "1",
            "isolation": "externally-provisioned-linux-v1",
            "operator_uid": os.getuid(),
            "roles": roles,
            "launcher": str(launcher),
        })
        self.manifest.chmod(0o600)

    def configure(self, scenario, *, gpu_seconds=1):
        save(self.template, {
            "repository": str(ROOT),
            "env": {"PATH": self.target_env["PATH"],
                    "MODELADAPTER_PYTHON": self.target_env["MODELADAPTER_PYTHON"]},
            "sandbox": {"path": str(self.bwrap), "sha256": sha256_file(self.bwrap)},
            "gpu": {"visible_devices": ["0", "1"],
                    "selected_uuids": ["GPU-fixture-zero", "GPU-fixture-one"],
                    "min_free_memory_mib": 4096},
            "scenario": scenario,
            "gpu_seconds": gpu_seconds,
        })
        argv = [str(Path(sys.executable).resolve()), "-I", "-B", str(BRIDGE), "--state", str(self.bridge_state),
                "--template", str(self.template)]
        save(self.workflow_config, {
            "collector": {"path": str(self.collector), "timeout_seconds": 10},
            "expected": dict(EXPECTED),
            "target_bridge": {
                "argv": argv,
                "transport": "stdio" if scenario in ("lost_submit", "truncated", "normal") else "path",
                "files": [str(BRIDGE), str(self.template)],
                "provisioning": str(self.manifest),
                "evidence_root": str(self.evidence_root),
                "timeout_seconds": 60,
            },
        })

    def wait(self, predicate, *, ignored=(), timeout=30):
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

    def args(self, operation, run):
        args = [operation, "--root", str(self.protected), "--run-id", run]
        if operation == "start":
            args += ["--config", str(self.workflow_config), "--frozen", str(self.output)]
        return args

    def run_cli(self, operation, run, *, code=0, raw=False):
        result = subprocess.run([sys.executable, "-B", "-m", "goal.workflow", *self.args(operation, run)],
                                cwd=ROOT, env=runner_env(self.protected, self.scenario), capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, code,
                         result.stdout + result.stderr + "\n" + runner_logs(self.protected))
        if raw:
            return result
        self.assertTrue(result.stdout, result.stderr)
        return json.loads(result.stdout)

    def terminal(self, run, *, timeout=30):
        return self.wait(lambda: finished_run(self.protected, run), timeout=timeout)

    @staticmethod
    def jsonl(path):
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def receipt_path(self, directory, check):
        record = read(directory / "run.json")
        candidate = record["current_candidate"]["candidate_id"]
        attempt = record["attempts"][check]["attempt_id"]
        return directory / "receipts" / candidate / check / attempt / "receipt.json"

    def assert_formal_acceptance(self, directory, status):
        self.assertTrue(status["accepted"], status)
        self.assertIs(status["formal_acceptance"], True)
        self.assertEqual(status["evidence_kind"], "official_target")
        self.assertEqual((status["state"], status["outcome"]), ("completed", "verified"))
        verdict = status["run_contract_verdict"]
        self.assertIs(verdict["passed"], True)
        self.assertEqual(status["checks"][FINAL]["evidence_ids"], [verdict["evidenceId"]])
        final = read(self.receipt_path(directory, FINAL))
        self.assertEqual(final["body_sha256"], digest(final["body"]))
        self.assertEqual(final["body"]["status"], "PASS")
        self.assertEqual(final["body"]["evidence_kind"], "official_target")
        self.assertIs(final["body"]["formal_acceptance"], True)
        self.assertEqual(set(final["body"]["checks"]), set(CHECKS))
        for check, ref in final["body"]["checks"].items():
            with self.subTest(check=check):
                path = self.receipt_path(directory, check)
                self.assertEqual(directory / ref["path"], path)
                self.assertEqual(status["checks"][check]["attempt_id"], ref["attempt_id"])
                envelope = read(path)
                self.assertEqual(envelope["body_sha256"], ref["body_sha256"])
                self.assertEqual(envelope["body"]["candidate_digest"], status["current_candidate"]["candidate_digest"])
                self.assertEqual(envelope["body"]["status"], "PASS")

    def test_operator_launcher_preserves_binding_through_judge(self):
        # CPU-only protocol fixture. It provides no isolation.
        launcher = self.sandbox_stub("operator")
        self.write_exec(launcher, f"""#!{sys.executable} -I
import argparse, os
parser = argparse.ArgumentParser()
parser.add_argument("--protocol", required=True, choices=["launcher-v1"])
parser.add_argument("--python", required=True)
parser.add_argument("--collector", required=True)
parser.add_argument("--asset", action="append", required=True)
parser.add_argument("--gpu", action="append", nargs=2)
args, collector = parser.parse_known_args()
assert args.gpu == [["0","GPU-fixture-zero"], ["1","GPU-fixture-one"]]
assert os.environ["CUDA_VISIBLE_DEVICES"] == "0,1"
assert "MODELADAPTER_PYTHON" not in os.environ
assert all(os.path.isfile(asset) for asset in args.asset)
os.execv(args.python, [args.python, "-I", "-B", args.collector, *collector])
""")
        sandbox = dict(protocol="launcher-v1", path=str(launcher), sha256=sha256_file(launcher))
        template = json.loads(self.template.read_text())
        save(self.template, {**template, "sandbox": sandbox})
        run = "operator"
        self.assertEqual(self.run_cli("start", run)["evidence_kind"], "official_target")
        self.terminal(run)
        directory = self.protected / "runs" / run
        self.assert_formal_acceptance(directory, self.run_cli("status", run))
        duplicate = self.run_cli("start", run, code=2, raw=True)
        self.assertIn("already bound", duplicate.stderr)
        record = read(directory / "run.json")
        evidence = Path(record["target"]["path"])
        self.assertEqual(json.loads((evidence / "target-record.json").read_text())["sandbox"], sandbox)
        for check in ("functional", "data", "numerics"):
            invocation = json.loads((evidence / check / "run-001/invocation.json").read_text())
            self.assertEqual(invocation["argv"][:3], [str(launcher), "--protocol", "launcher-v1"])
            self.assertEqual(invocation["env"]["CUDA_VISIBLE_DEVICES"], "0,1")
            self.assertNotIn("LD_LIBRARY_PATH", invocation["env"])

    def test_placement_repeat_keeps_target_unbound(self):
        run = "placement-repeat"
        self.run_cli("start", run)
        self.terminal(run)
        result = self.run_cli("status", run, code=2)
        self.assertFalse(result["accepted"])
        self.assertEqual(result["placement"]["signal"], "misplaced_model")
        self.assertEqual(result["actions_remaining"], 0)
        self.assertEqual(list(self.bridge_state.iterdir()), [])
        self.assertNotIn("target", json.loads((self.protected / "runs" / run / "run.json").read_text()))

    def test_placement_repair_only_submits_corrected_target(self):
        from scripts.rsi.distill import distill
        from scripts.rsi.harvest import harvest

        save(self.workflow_config, {**read(self.workflow_config),
                                    "rsi_policy": {"version": "1", "rules": {"misplaced_model": "place_model"}}})
        run = "placement"
        self.run_cli("start", run)
        self.terminal(run)
        result = self.run_cli("status", run)
        self.assertTrue(result["accepted"], result)
        directory = self.protected / "runs" / run
        attempts = json.loads((directory / "attempts.json").read_text())
        job, = attempts["jobs"].values()
        self.assertEqual(job["candidate_id"], result["current_candidate"]["candidate_id"])
        snapshot = self.bridge_state / job["key"] / "snapshot"
        self.assertTrue((snapshot / "model/implementation.py").is_file())
        self.assertFalse((snapshot / "data/wrong.py").exists())
        self.assertEqual(self.jsonl(directory / "goals.jsonl"),
                         ["adaptation-goal", "adaptation-goal", "precision-goal"])
        self.assertEqual(result["actions_remaining"], 0)
        hint, = self.jsonl(directory / "hints.jsonl")
        self.assertEqual(hint["action"], "place_model")
        event, = (directory / "rsi-events").glob("*.json")
        self.assertEqual(read(event)["signals"], ["misplaced_model"])
        self.assertNotIn("wrong.py", event.read_text())
        self.assertEqual(harvest(directory, read)[0], [read(event)])
        draft, = distill(directory, read)["drafts"]
        self.assertTrue(draft["needs_review"])
        self.assertEqual(draft["placement"]["passing_candidate"], result["current_candidate"]["candidate_id"])

    def test_numeric_failure_repairs_with_protected_target(self):
        run = "target-repair"
        save(self.candidate_workspace / "model/recipe.json",
             {"registry": "fixture", "builder": "native", "sampler": "stride", "delta": 0.5})
        self.assertEqual(self.run_cli("start", run)["evidence_kind"], "official_target")
        self.assertEqual(self.terminal(run)["state"], "completed")
        result = self.run_cli("status", run)
        directory = self.protected / "runs" / run
        record = json.loads((directory / "run.json").read_text())
        self.assert_formal_acceptance(directory, result)
        jobs = json.loads((directory / "attempts.json").read_text())["jobs"]
        current_job = next(job for job in jobs.values()
                           if job["candidate_id"] == record["current_candidate"]["candidate_id"])
        self.assertEqual(current_job["status"], "succeeded")
        self.assertIs(current_job["cleaned"], True)
        goals = self.jsonl(directory / "goals.jsonl")
        self.assertGreaterEqual(goals.count("precision-goal"), 2)
        self.assertIn("target", record)
        self.assertNotEqual(record["baseline_snapshot_digest"],
                            record["current_candidate"]["snapshot_digest"])
        self.assertTrue((directory / "snapshots" / ("c-" + record["baseline_snapshot_digest"])).is_dir())
        relation = record["target"]
        self.assertTrue(Path(relation["path"]).is_relative_to(self.evidence_root))
        self.assertTrue((self.bridge_state / current_job["key"] / "snapshot").is_dir())
        self.assertTrue(Path(relation["path"]).is_dir())
        self.assertEqual(json.loads((Path(relation["path"]) / "target-record.json").read_text())
                         ["candidate_id"], result["current_candidate"]["candidate_id"])
        failed, = [read(path)["body"] for path in directory.glob("receipts/*/numerics/*/receipt.json")
                   if path.parents[2].name != result["current_candidate"]["candidate_id"]]
        self.assertEqual(failed["status"], "FAIL")
        self.assertNotEqual(failed["candidate_digest"], result["current_candidate"]["candidate_digest"])

    def test_stale_candidate_response_is_rejected(self):
        run = "target-stale"
        save(self.candidate_workspace / "model/recipe.json",
             {"registry": "fixture", "builder": "native", "sampler": "stride", "delta": 0.5})
        self.run_cli("start", run)
        self.terminal(run)
        directory = self.protected / "runs" / run
        record = json.loads((directory / "run.json").read_text())
        stale = record["target"]
        save(self.candidate_workspace / "model/recipe.json",
             {"registry": "fixture", "builder": "native", "sampler": "stride", "post_accept": True})
        changed = self.run_cli("status", run, code=2)
        self.assertFalse(changed["accepted"])
        self.assertIn("candidate", changed["reason"].lower())
        save(self.candidate_workspace / "model/recipe.json",
             {"registry": "fixture", "builder": "native", "sampler": "stride"})
        record = json.loads((directory / "run.json").read_text())
        record["target"] = stale
        save(directory / "run.json", record)
        rejected = self.run_cli("status", run, code=2)
        self.assertFalse(rejected["accepted"])
        self.assertIsNotNone(rejected["reason"])

    def test_failed_or_unclean_target_does_not_bind(self):
        for name, scenario, expected in (("failed", "failed", "failed"),
                                         ("unclean", "unclean", "did not clean up"),
                                         ("budget", "budget", "GPU budget")):
            with self.subTest(name=name):
                self.configure(scenario, gpu_seconds=7200 if scenario == "budget" else 1)
                run = "target-" + name
                save(self.candidate_workspace / "model/recipe.json",
                     {"registry": "fixture", "builder": "native", "sampler": "stride"})
                self.run_cli("start", run)
                self.terminal(run)
                directory = self.protected / "runs" / run
                result = self.run_cli("status", run, code=2)
                self.assertFalse(result["accepted"])
                self.assertIn(expected, result["reason"])
                self.assertNotIn("target", json.loads((directory / "run.json").read_text()))

    def test_truncated_transfer_does_not_publish_or_bind(self):
        self.configure("truncated")
        run = "target-truncated"
        self.run_cli("start", run)
        self.terminal(run)
        self.assertFalse(self.run_cli("status", run, code=2)["accepted"])
        self.assertFalse(list((self.evidence_root / run).iterdir()))
        record = json.loads((self.protected / "runs" / run / "run.json").read_text())
        self.assertNotIn("target", record)

    def test_resume_rejects_unprotected_tool_cwd(self):
        tool_cwd = self.root / "tools"
        tool_cwd.mkdir(mode=0o700)
        config = read(self.workflow_config)
        config["tool_cwd"] = str(tool_cwd)
        save(self.workflow_config, config)
        run = "target-unprotected-tool-cwd"
        self.run_cli("start", run)
        self.terminal(run)
        record = self.protected / "runs" / run / "run.json"
        before = read(record)

        tool_cwd.chmod(0o770)
        result = self.run_cli("resume", run, code=2, raw=True)
        self.assertIn(f"unprotected path: {tool_cwd}", result.stderr)
        self.assertEqual(read(record), before)

    def test_restart_reattaches_after_submit_without_second_call(self):
        self.configure("lost_submit", gpu_seconds=1)
        run = "target-restart"
        save(self.candidate_workspace / "model/recipe.json",
             {"registry": "fixture", "builder": "native", "sampler": "stride"})
        self.run_cli("start", run)
        self.terminal(run)
        job = next((self.bridge_state).glob("*/state.json"))
        job_id = json.loads(job.read_text())["job_id"]
        self.assertEqual(self.jsonl(job.with_name("submissions.jsonl")), [job.parent.name])
        before = {path: path.read_bytes() for path in self.bridge_state.rglob("*") if path.is_file()}
        result = self.run_cli("resume", run)
        self.assertTrue(result["accepted"], result)
        after = {path: path.read_bytes() for path in self.bridge_state.rglob("*") if path.is_file()}
        self.assertEqual(after, before)
        self.assertEqual(json.loads(job.read_text())["job_id"], job_id)


    def test_placement_rejects_writes_outside_frozen_scope(self):
        run = "placement-unauthorized"
        self.run_cli("start", run)
        self.terminal(run)
        status = self.run_cli("status", run, code=2)
        directory = self.protected / "runs" / run
        self.assertFalse(status["accepted"])
        self.assertEqual(status["placement"]["status"], "BLOCKED")
        self.assertEqual(status["actions_remaining"], 1)
        self.assertEqual(self.jsonl(directory / "goals.jsonl"), ["adaptation-goal"])
        self.assertEqual(list(self.bridge_state.iterdir()), [])
        self.assertFalse((directory / "receipts").exists())

    def test_precision_placement_reopens_adaptation(self):
        run = "placement-precision"
        self.run_cli("start", run)
        self.terminal(run)
        directory = self.protected / "runs" / run
        status = self.run_cli("status", run)
        self.assert_formal_acceptance(directory, status)
        self.assertEqual(status["actions_remaining"], 0)
        self.assertEqual(self.jsonl(directory / "goals.jsonl"),
                         ["adaptation-goal", "precision-goal", "adaptation-goal", "precision-goal"])

    def test_placement_and_judge_repairs_share_budget(self):
        run = "placement-budget"
        save(self.candidate_workspace / "model/recipe.json",
             {"registry": "fixture", "builder": "native", "sampler": "stride", "delta": 0.5})
        self.run_cli("start", run)
        self.terminal(run)
        status = self.run_cli("status", run, code=2)
        directory = self.protected / "runs" / run
        self.assertFalse(status["accepted"])
        self.assertEqual(status["actions_remaining"], 0)
        self.assertEqual(status["checks"]["numerics"]["status"], "FAIL")
        self.assertEqual(self.jsonl(directory / "goals.jsonl"),
                         ["adaptation-goal", "adaptation-goal", "precision-goal"])
        self.assertEqual(list(directory.glob(f"receipts/*/{FINAL}/*/receipt.json")), [])

    def test_precision_data_regression_returns_to_adaptation(self):
        from scripts.rsi.distill import distill
        from scripts.rsi.harvest import harvest

        save(self.workflow_config, {**read(self.workflow_config),
                                    "rsi_policy": {"version": "1", "rules": {"builder": "builder"}}})
        run = "data-regression"
        self.run_cli("start", run)
        self.terminal(run)
        directory = self.protected / "runs" / run
        status = self.run_cli("status", run)
        self.assert_formal_acceptance(directory, status)
        self.assertEqual(self.jsonl(directory / "goals.jsonl"),
                         ["adaptation-goal", "precision-goal", "adaptation-goal", "precision-goal"])
        self.assertEqual(status["actions_remaining"], 0)
        failed, = [body for path in directory.glob("receipts/*/data/*/receipt.json")
                   if (body := read(path)["body"])["status"] == "FAIL"]
        self.assertEqual(failed["reason"], "unexpected observed builder")
        hint, = self.jsonl(directory / "hints.jsonl")
        self.assertEqual(hint["action"], "builder")
        event_path, = (directory / "rsi-events").glob("*.json")
        event = read(event_path)
        self.assertEqual(event["signals"], ["builder"])
        self.assertEqual(event["policy_digest"], hint["policy_digest"])
        self.assertFalse(event["formal_acceptance"])
        self.assertEqual(harvest(directory, read),
                         ([event], read(self.receipt_path(directory, FINAL))["body_sha256"]))
        draft, = distill(directory, read)["drafts"]
        self.assertEqual(draft["action"], "builder")
        self.assertTrue(draft["needs_review"])

    def test_unchanged_failed_candidate_preserves_remaining_repair(self):
        run = "unchanged-numerics"
        save(self.candidate_workspace / "model/recipe.json",
             {"registry": "fixture", "builder": "native", "sampler": "stride", "delta": 0.5})
        self.run_cli("start", run)
        self.terminal(run)
        status = self.run_cli("status", run, code=2)
        self.assertFalse(status["accepted"])
        self.assertIn("unchanged candidate", status["reason"])
        self.assertEqual(status["actions_remaining"], 1)
        self.assertEqual(status["checks"]["numerics"]["status"], "FAIL")
        self.assertEqual(len(list(self.bridge_state.iterdir())), 1)

    def test_cancel_and_offline_state_without_live_dispatch(self):
        self.scenario = "pause"
        run = "cancel-draft"
        self.run_cli("start", run)
        directory = self.protected / "runs" / run
        self.wait((directory / "goals.jsonl").exists)
        client = owner(self.protected, run)
        with self.assertRaisesRegex(RemoteError, "wrong run ID"):
            client.request("cancel", runId="another-run")
        with locked(directory, "workflow.lock"):
            self.assertTrue(self.run_cli("cancel", run)["cancelled"])
        self.assertEqual(self.terminal(run)["state"], "cancelled")
        self.assertEqual(client.state()[0]["state"], "cancelled")
        with self.assertRaisesRegex(RemoteError, "unavailable"):
            client.state(live=True)
        with self.assertRaisesRegex(RemoteError, "unavailable"):
            client.request("steer", text="stale")
        status = self.run_cli("status", run, code=2)
        self.assertEqual(status["state"], "cancelled")
        self.assertFalse(status["accepted"])
        self.assertEqual(list(self.bridge_state.iterdir()), [])

    def test_replayed_handoff_does_not_queue_the_same_steer_again(self):
        self.scenario = "pause"
        run = "replayed-handoff"
        self.run_cli("start", run)
        directory = self.protected / "runs" / run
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

    def test_terminal_status_rejects_missing_or_conflicting_evidence(self):
        run = "stale-final"
        self.run_cli("start", run)
        self.terminal(run)
        directory = self.protected / "runs" / run
        status = self.run_cli("status", run)
        self.assert_formal_acceptance(directory, status)
        for check in (*CHECKS, FINAL):
            with self.subTest(missing=check):
                path = self.receipt_path(directory, check)
                saved = path.rename(path.with_suffix(".saved"))
                try:
                    self.assertFalse(self.run_cli("status", run, code=2)["accepted"])
                finally:
                    saved.rename(path)

        for check, wrong in (("numerics", {"candidate_id": "other-candidate"}),
                             ("numerics", {"attempt_id": "unrelated"}),
                             ("numerics", {"check_id": "data"}),
                             (FINAL, {"checks": {}})):
            with self.subTest(wrong=wrong):
                path = self.receipt_path(directory, check)
                original = read(path)
                body = {**original["body"], **wrong}
                save(path, {"body": body, "body_sha256": digest(body)})
                try:
                    self.assertFalse(self.run_cli("status", run, code=2)["accepted"])
                finally:
                    save(path, original)

        def reject_change(path, change):
            value = read(path)
            save(path, change(value))
            try:
                rejected = self.run_cli("status", run, code=2, raw=True)
                if rejected.stdout:
                    self.assertFalse(json.loads(rejected.stdout)["accepted"])
            finally:
                save(path, value)

        evidence_id = status["run_contract_verdict"]["evidenceId"]
        bundle = directory / "clawo" / run / "evidence" / evidence_id / "bundle.json"
        reject_change(bundle, lambda value: {**value, "runId": "wrong-run"})
        reject_change(directory / "run.json", lambda value: {
            **value, "attempts": {**value["attempts"], "numerics": {
                **value["attempts"]["numerics"], "valid_until": int(time.time()) - 1,
            }},
        })
        target = Path(read(directory / "run.json")["target"]["path"])
        metrics = target / "numerics/run-001/metrics.jsonl"
        original = metrics.read_bytes()
        mode = stat.S_IMODE(metrics.stat().st_mode)
        metrics.chmod(mode | stat.S_IWUSR)
        metrics.write_bytes(original + b"\n")
        metrics.chmod(mode)
        try:
            self.run_cli("status", run, code=2, raw=True)
        finally:
            metrics.chmod(mode | stat.S_IWUSR)
            metrics.write_bytes(original)
            metrics.chmod(mode)
        self.assert_formal_acceptance(directory, self.run_cli("status", run))
        binding = directory / "binding.json"
        save(binding, {**read(binding), "evidence_kind": "official_base"})
        result = self.run_cli("resume", run, code=2, raw=True)
        self.assertIn("frozen task", result.stderr)

    def test_resume_reuses_published_judge_receipts(self):
        for check in ("numerics", FINAL):
            with self.subTest(check=check):
                self.scenario = "interrupt-" + check
                run = "resume-" + check.replace("_", "-")
                self.run_cli("start", run)
                directory = self.protected / "runs" / run
                boundary = directory / "published"
                self.wait(boundary.is_file)
                pid = read(boundary)["pid"]
                try:
                    os.kill(int((directory / "owner.pid").read_text()), signal.SIGKILL)
                finally:
                    os.kill(pid, signal.SIGKILL)
                receipt = self.receipt_path(directory, check)
                before = (receipt.stat().st_ino, receipt.stat().st_mtime_ns, receipt.read_bytes())
                submissions = {path: path.read_bytes() for path in self.bridge_state.glob("*/submissions.jsonl")}
                self.assertTrue(self.run_cli("status", run)["detached"])
                self.scenario = "managed"
                self.run_cli("resume", run)
                self.terminal(run)
                self.assert_formal_acceptance(directory, self.run_cli("status", run))
                self.assertEqual(
                    {path: path.read_bytes() for path in self.bridge_state.glob("*/submissions.jsonl")}, submissions,
                )
                self.assertEqual((receipt.stat().st_ino, receipt.stat().st_mtime_ns, receipt.read_bytes()), before)

    def test_start_requires_formal_configuration(self):
        config = read(self.workflow_config)
        for field, reason in (("collector", "managed collector"),
                              ("target_bridge", "explicit target_bridge")):
            with self.subTest(missing=field):
                save(self.workflow_config, {key: value for key, value in config.items() if key != field})
                result = self.run_cli("start", f"missing-{field}", code=2, raw=True)
                self.assertIn(reason, result.stderr)
        self.assertEqual(list(self.bridge_state.iterdir()), [])
        self.assertEqual(list(self.protected.glob("runs/*/binding.json")), [])

    def test_start_rejects_legacy_fixture_freeze_before_launch(self):
        task_path = self.frozen / "task.yaml"
        save(task_path, {**read(task_path), "evidence_kind": "local_fixture"})
        result = self.run_cli("start", "legacy-fixture", code=2, raw=True)
        self.assertIn("requires official_base", result.stderr)
        self.assertEqual(list(self.bridge_state.iterdir()), [])
        self.assertEqual(list(self.protected.glob("runs/*/binding.json")), [])

    def test_start_rejects_retired_configuration(self):
        config = read(self.workflow_config)
        for overrides, reason in (
            ({"judge_argv": [sys.executable]}, "Judge command is fixed"),
            ({"cpu_sandbox": {}}, "CPU sandbox"),
            ({"scheduler_argv": [sys.executable]}, "target_bridge for scheduling"),
            ({"scheduled_checks": ["numerics"]}, "target_bridge for scheduling"),
            ({"scheduled_checks": False}, "target_bridge for scheduling"),
            ({"scheduled_checks": None}, "target_bridge for scheduling"),
        ):
            field = next(iter(overrides))
            with self.subTest(field=field):
                save(self.workflow_config, {**config, **overrides})
                result = self.run_cli("start", field.replace("_", "-"), code=2, raw=True)
                self.assertIn(reason, result.stderr)
        self.assertEqual(list(self.bridge_state.iterdir()), [])
        self.assertEqual(list(self.protected.glob("runs/*/binding.json")), [])


if __name__ == "__main__":
    unittest.main()
