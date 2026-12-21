"""Drive the Judge CLI against simulated protected TARGET publications."""

import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import patch

from judge.bindings import load_run
from judge.checks import evaluate
from judge.model import CHECKS, FINAL, VERDICTS, Status
from judge.service import verify
from task import TaskError
from task.schema import canonical, digest
from tests.cli_fixture import ROOT
from tests.judge.test_target import TargetJudgeFixture


class JudgeCLI(TargetJudgeFixture):
    def prepare_freeze(self):
        self.target_python = self.root / "target-python"
        self.target_python.symlink_to(sys.executable)
        self.task["target_env"]["python"] = str(self.target_python)
        self.save()
        return super().prepare_freeze()

    def slot(self, check, attempt="first"):
        return self.runtime / "receipts" / self.candidate_id / check / attempt

    def command_judge(self, check=None, *, candidate=None, env=None):
        args = [sys.executable, "-B", "-m", "judge", "verify" if check else "accept",
                "--task-id", self.task["task_id"], "--candidate-id", candidate or self.candidate_id]
        if check:
            args += ["--check-id", check]
        return subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=20,
                              env={**os.environ, "MODELADAPTER_JUDGE_ROOT": str(self.protected),
                                   "MODELADAPTER_RUN_ID": "run-1", **(env or {})})

    def judge(self, check=None, status=Status.PASS, **kwargs):
        result = self.command_judge(check, **kwargs)
        self.assertEqual(result.returncode, VERDICTS[status], result.stdout + result.stderr)
        value = json.loads(result.stdout)
        self.assertEqual(value["status"], status.value)
        self.assertIs(value["formal_acceptance"], status is Status.PASS and check is None)
        return value

    def test_receipts_replay_without_rewriting_or_launching(self):
        self.judge(status=Status.NOT_RUN)
        self.assertFalse((self.runtime / "receipts").exists())
        diagnostics = {check: self.judge(check) for check in CHECKS}
        path = self.slot("numerics") / "receipt.json"
        before, info = path.read_bytes(), path.stat()
        self.assertEqual(self.judge("numerics"), diagnostics["numerics"])
        self.assertEqual((path.read_bytes(), path.stat().st_ino), (before, info.st_ino))
        self.assertFalse(info.st_mode & 0o222)
        receipt = json.loads(before)
        self.assertEqual(receipt["body_sha256"], diagnostics["numerics"]["receipt"]["body_sha256"])
        self.assertEqual(receipt["body"]["artifacts"], {})
        self.assertEqual(receipt["body"]["metrics"]["step_rank_pairs"], 4)
        final = self.judge()
        self.assertEqual(self.judge(), final)
        body = json.loads((self.slot(FINAL) / "receipt.json").read_bytes())["body"]
        self.assertEqual(body["checks"], {key: value["receipt"] for key, value in diagnostics.items()})
        self.assertFalse(self.collector_marker.exists())

    def test_receipt_rejects_modified_body_and_unexpected_artifacts(self):
        self.judge("integrity")
        path = self.slot("integrity") / "receipt.json"
        path.chmod(0o600)
        receipt = json.loads(path.read_bytes())
        receipt["body"]["artifacts"] = {"run-001/metrics.jsonl": {}}
        path.write_bytes(canonical(receipt))
        self.assertIn("body digest mismatch", self.judge("integrity", Status.ERROR)["reason"])
        receipt["body_sha256"] = digest(receipt["body"])
        path.write_bytes(canonical(receipt))
        self.assertIn("unexpected artifacts", self.judge("integrity", Status.ERROR)["reason"])

    def test_stale_candidate_conflicting_check_and_expired_receipt(self):
        self.assertIn("not current", self.judge("functional", Status.ERROR, candidate="old")["reason"])
        self.judge("functional")
        self.judge("data")
        destination = self.slot("functional") / "receipt.json"
        destination.chmod(0o600)
        shutil.copyfile(self.slot("data") / "receipt.json", destination)
        self.assertIn("binding conflict", self.judge(status=Status.ERROR)["checks"]["functional"]["reason"])
        self.run_record["attempts"]["data"]["valid_until"] = int(time.time()) - 1
        self.write_run()
        self.assertIn("expired", self.judge(status=Status.ERROR)["checks"]["data"]["reason"])

    def test_explicit_retry_after_interruption_and_final_conflict(self):
        (self.slot("functional") / "raw").mkdir(parents=True)
        self.assertIn("interrupted", self.judge("functional", Status.ERROR)["reason"])
        self.run_record["attempts"]["functional"]["attempt_id"] = "second"
        self.write_run()
        self.verify_all()
        self.judge()
        self.run_record["attempts"]["functional"]["attempt_id"] = "third"
        self.write_run()
        self.judge(status=Status.NOT_RUN)
        self.judge("functional")
        self.assertIn("conflicts", self.judge(status=Status.ERROR)["reason"])
        self.run_record["attempts"][FINAL]["attempt_id"] = "second"
        self.write_run()
        self.judge()
        self.assertTrue((self.slot(FINAL, "second") / "receipt.json").is_file())

    def test_same_attempt_concurrency(self):
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(self.judge, ("functional", "functional")))
        self.assertEqual(results[0], results[1])
        receipts = list(self.slot("functional").rglob("receipt.json"))
        self.assertEqual(len(receipts), 1)
        self.assertFalse(self.collector_marker.exists())

    def test_current_candidate_race_blocks_publication(self):
        started = Event()
        resume = Event()

        def wait_for_candidate_change(run, check):
            started.set()
            self.assertTrue(resume.wait(timeout=10))
            return evaluate(run, check)

        with (patch("judge.service.evaluate", side_effect=wait_for_candidate_change),
              ThreadPoolExecutor(max_workers=1) as executor):
            pending = executor.submit(verify, self.runtime, self.request("data"))
            try:
                self.assertTrue(started.wait(timeout=10))
                self.run_record["current_candidate"]["candidate_id"] = "replacement"
                self.write_run()
            finally:
                resume.set()
            with self.assertRaisesRegex(TaskError, "requested candidate is not current"):
                pending.result(timeout=10)
        self.assertFalse((self.slot("data") / "receipt.json").exists())

    def test_pin_run_snapshot_and_task_freeze(self):
        self.judge("integrity")
        self.judge("integrity", Status.ERROR, env={"MODELADAPTER_RUN_ID": ""})
        self.judge("integrity", Status.ERROR, env={"MODELADAPTER_JUDGE_ROOT": "."})
        recipe = self.snapshot / "recipe.json"
        original = recipe.read_bytes()
        recipe.chmod(0o600)
        recipe.write_text("{}")
        self.assertIn("snapshot/manifest changed", self.judge("integrity", Status.ERROR)["reason"])
        recipe.write_bytes(original)
        recipe.chmod(0o400)
        goal = self.frozen / "GOAL.md"
        goal.chmod(0o600)
        goal.write_text("changed")
        self.assertIn("frozen artifact manifest mismatch", self.judge("integrity", Status.ERROR)["reason"])
        freeze = self.frozen / "freeze.json"
        freeze.chmod(0o600)
        freeze.write_bytes(freeze.read_bytes() + b" ")
        self.assertIn("protected freeze digest mismatch", self.judge("integrity", Status.ERROR)["reason"])

    def test_rejected_runtime_records_fail_before_freeze_verification_or_publication(self):
        original = self.run_record
        no_target = {key: value for key, value in original.items() if key != "target"}
        for record, reason in (
            ({**no_target, "mode": "local_fixture"}, "requires official_target"),
            ({**original, "mode": "formal"}, "requires official_target"),
            ({**original, "cpu_sandbox": {}}, "cpu_sandbox"),
            (no_target, "target"),
        ):
            with self.subTest(reason=reason):
                self.run_record = record
                self.write_run()
                with patch("judge.bindings.freeze.verify") as verify_freeze:
                    with self.assertRaisesRegex(TaskError, reason):
                        load_run(self.runtime, self.request())
                    verify_freeze.assert_not_called()
                for check in ("functional", "integrity", None):
                    result = self.judge(check, Status.ERROR)
                    self.assertIn(reason, result["reason"])
                    self.assertIsNone(result["receipt"])
                self.assertFalse((self.runtime / "receipts").exists())

    def test_changed_target_python_is_not_executed_for_integrity_or_accept(self):
        marker = self.root / "replacement-python-ran"
        self.target_python.unlink()
        self.write_exec(self.target_python, f'#!/bin/dash\ntouch "{marker}"\n')
        self.assertIn("frozen executable changed: target_env", self.judge("integrity", Status.ERROR)["reason"])
        self.judge(status=Status.ERROR)
        self.assertFalse(marker.exists())

    def test_run_binding_and_effective_context_invalidate_receipt(self):
        self.judge("integrity")
        original = self.run_record
        for edit in ({"workflow_digest": "1" * 64},
                     {"expected": {**original["expected"], "builder": "another"}}):
            with self.subTest(edit=edit):
                self.run_record = {**original, **edit}
                self.write_run()
                self.assertIn("binding conflict", self.judge("integrity", Status.ERROR)["reason"])
