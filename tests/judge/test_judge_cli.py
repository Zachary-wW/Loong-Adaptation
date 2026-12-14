"""Drive the public Judge CLI against independently prepared CPU evidence."""

import copy
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from tests.cli_fixture import ROOT, CliFixture

from judge.bindings import judge_digest, load_run, snapshot_digest
from judge.model import CHECKS, FINAL, Request
from judge.receipts import lock
from task import TaskError
from task.preflight import sha256_file
from task.schema import canonical, digest


BASE = '''import argparse
import hashlib
import json
import os
from pathlib import Path

parser = argparse.ArgumentParser()
for name in ('output', 'config', 'seed', 'start-step', 'steps'):
    parser.add_argument('--' + name)
args = parser.parse_args()
out = Path(args.output)
contract = json.loads(Path(os.environ['MODELADAPTER_CONTRACT']).read_text())
train = contract['training']
data = Path(args.config).read_bytes()
features = json.loads(data)
samples = {'0': ['a', 'b'], '1': ['c', 'd']}
metric = contract['comparison']['rule']['metric']
(out / 'effective.json').write_text(json.dumps({'training': train,
    'assets': {'recipe': hashlib.sha256(data).hexdigest()}}))
(out / 'samples.json').write_text(json.dumps(samples))
rows = []
for rank, shard in samples.items():
    for offset, name in enumerate(shard):
        rows.append({'step': int(args.start_step) + offset, 'rank': int(rank),
                     'metrics': {metric: features[name] + offset BASE_GAP}})
(out / 'metrics.jsonl').write_text(''.join(json.dumps(row) + '\\n' for row in rows))
'''


class JudgeCLI(CliFixture):
    def prepare(self, *, inclusive=True, atol=0.01, base_count=1, target_count=1, base_gap=0,
                metric="objective"):
        self.entry.write_text(BASE.replace("BASE_GAP", f"+ ({base_gap} if out.name != 'run-001' else 0)"))
        self.config.write_text('{"a":0,"c":2,"b":1,"d":3}')
        self.task.update(schema_version="2", assets={"recipe": self.task["assets"]["config"]},
                         metrics={metric: {"required": True, "semantics": "Actual fixture objective"},
                                  "extra": {"required": False, "semantics": "Optional scalar"}})
        self.task["base_launch"]["args"][3] = "{recipe}"
        self.task["training"].update(world_size=2, sample_ids_by_rank={"0": ["a", "b"], "1": ["c", "d"]})
        self.task["comparison"] = {"base_repetitions": base_count, "target_repetitions": target_count,
                                   "rule": {"kind": "absolute_difference", "metric": metric,
                                            "atol": atol, "inclusive": inclusive}}
        self.save()
        self.cli()
        self.protected = self.root / "protected"
        self.run = self.protected / "runs" / "run-1"
        (self.run / "snapshots").mkdir(parents=True)
        shutil.copyfile(ROOT / "tests" / "judge" / "fixtures" / "collector.py", self.run / "collector.py")
        self.expiry = int(time.time()) + 120
        self.record = {"schema_version": "1", "task_id": self.task["task_id"], "run_id": "run-1",
                       "mode": "local_fixture", "frozen": str(self.output),
                       "freeze_digest": sha256_file(self.output / "freeze.json"), "judge_digest": judge_digest(),
                       "workflow_digest": "0" * 64,
                       "collector": {"sha256": sha256_file(self.run / "collector.py"), "timeout_seconds": 2},
                       "expected": {"registry": "fixture", "schema": "Recipe", "dataset": "Dataset", "model": "Model",
                                    "trainer": "Trainer", "builder": "Builder", "sampler": "StrideSampler"},
                       "attempts": {check: {"attempt_id": "first", "valid_until": self.expiry}
                                    for check in (*CHECKS, FINAL)}}
        self.select("candidate-a")

    def bind(self):
        with lock(self.run / ".runtime.lock"):
            temp = self.run / "run-next.json"
            temp.write_bytes(canonical(self.record))
            temp.replace(self.run / "run.json")

    def select(self, candidate, **overrides):
        path = self.run / "snapshots" / candidate
        path.mkdir(exist_ok=True)
        (path / "recipe.json").write_bytes(canonical({"registry": "fixture", "builder": "native",
                                                      "sampler": "stride", **overrides}))
        (path / "candidate-pass.json").write_text('{"status":"PASS"}')
        self.record["current_candidate"] = {"candidate_id": candidate, "snapshot_digest": snapshot_digest(path)}
        self.bind()

    def slot(self, check, candidate="candidate-a", attempt="first"):
        return self.run / "receipts" / candidate / check / attempt

    def command_judge(self, check=None, *, candidate=None, env=None):
        args = [sys.executable, "-B", "-m", "judge", "verify" if check else "accept", "--task-id", self.task["task_id"],
                "--candidate-id", candidate or self.record["current_candidate"]["candidate_id"]]
        if check:
            args += ["--check-id", check]
        return subprocess.run(args, cwd=ROOT, env={**os.environ, "MODELADAPTER_JUDGE_ROOT": str(self.protected),
                                                  "MODELADAPTER_RUN_ID": "run-1", **(env or {})},
                              capture_output=True, text=True, timeout=20)

    def judge(self, check=None, status="PASS", **kwargs):
        result = self.command_judge(check, **kwargs)
        self.assertEqual(result.returncode, {"PASS": 0, "FAIL": 1, "ERROR": 2, "INCONCLUSIVE": 3, "NOT_RUN": 4}[status],
                         result.stdout + result.stderr)
        value = json.loads(result.stdout)
        self.assertEqual(value["status"], status)
        self.assertFalse(value["formal_acceptance"])
        return value

    def verify_all(self):
        return {check: self.judge(check) for check in CHECKS}

    def test_strict_decimal_threshold_equality_fails(self):
        self.prepare(inclusive=False)
        self.select("candidate-b", delta=0.01)
        self.judge("numerics", "FAIL")
        receipt = json.loads((self.slot("numerics", "candidate-b") / "receipt.json").read_bytes())
        self.assertEqual(receipt["body"]["metrics"]["max_absolute_difference"], "1/100")
        self.judge(status="FAIL")

    def test_decimal_observation_just_outside_inclusive_threshold_fails(self):
        self.prepare()
        self.select("candidate-a", delta=0.01, mode="beyond_decimal")
        self.judge("numerics", "FAIL")

    def test_declared_metric_and_effective_training_are_bound(self):
        self.prepare(metric="native residual")
        self.select("candidate-a", metric="native residual")
        self.judge("numerics")
        self.select("candidate-b", metric="native residual", training={"seed": 44})
        result = self.judge("numerics", "INCONCLUSIVE")
        self.assertIn("effective training/assets differ", result["reason"])

    def test_inclusive_equality_recovers_and_accept_does_not_launch(self):
        self.prepare(base_count=1, target_count=2)
        self.select("candidate-a", delta=0.01)
        self.judge(status="NOT_RUN")
        self.assertFalse((self.run / "receipts").exists())
        diagnostics = self.verify_all()
        path = self.slot("numerics") / "receipt.json"
        before = path.read_bytes(), path.stat()
        # Replay after a caller loses the result of publication.
        self.assertEqual(self.judge("numerics"), diagnostics["numerics"])
        self.assertEqual((path.read_bytes(), path.stat().st_ino), (before[0], before[1].st_ino))
        self.assertFalse(path.stat().st_mode & 0o222)
        receipt = json.loads(before[0])
        self.assertEqual(receipt["body_sha256"], diagnostics["numerics"]["receipt"]["body_sha256"])
        self.assertEqual(len(receipt["body"]["artifacts"]), 8)
        self.assertEqual(receipt["body"]["metrics"]["step_rank_pairs"], 4)
        target_launches = list(self.run.rglob("invocation.json"))
        final = self.judge()
        self.assertEqual(self.judge(), final)
        self.assertEqual(list(self.run.rglob("invocation.json")), target_launches)
        body = json.loads((self.slot(FINAL) / "receipt.json").read_bytes())["body"]
        self.assertEqual(body["checks"], {key: value["receipt"] for key, value in diagnostics.items()})
        self.assertFalse(body["formal_acceptance"])

    def test_all_repetitions_contribute_even_when_counts_differ(self):
        self.prepare(atol=0.125, base_count=2, target_count=1, base_gap=0.25)
        self.judge("numerics", "FAIL")
        body = json.loads((self.slot("numerics") / "receipt.json").read_bytes())["body"]
        self.assertEqual(body["metrics"]["max_absolute_difference"], "1/4")
        self.assertEqual(body["metrics"]["base_repetitions"], 2)
        self.assertEqual(body["metrics"]["target_repetitions"], 1)

    def test_forged_pass_and_unknown_builder(self):
        self.prepare()
        self.select("echo-only", mode="stdout_only")
        self.judge("functional", "INCONCLUSIVE")
        self.judge(status="INCONCLUSIVE")
        self.select("fallback", builder="unknown")
        result = self.judge("data", "FAIL")
        self.assertIn("builder", result["reason"])
        self.judge(status="FAIL")
        self.assertFalse(self.slot(FINAL, "fallback").exists())

    def test_observed_schema_and_per_rank_order(self):
        self.prepare()
        self.select("bad-schema", builder=123)
        self.judge("functional", "ERROR")
        self.record["expected"]["sampler"] = "ReverseSampler"
        self.select("bad-order", sampler="reverse")
        self.assertIn("order", self.judge("data", "FAIL")["reason"])

    def test_invalid_numeric_evidence_does_not_pass(self):
        self.prepare()
        for mode in ("missing", "duplicate", "wrong_rank", "missing_metric", "unknown_metric", "nan", "vector",
                     "bool", "duplicate_key", "oversized"):
            with self.subTest(mode=mode):
                self.select(mode, mode=mode)
                self.judge("numerics", "INCONCLUSIVE")

    def test_artifact_tampering_and_receipt_body_tampering(self):
        self.prepare()
        self.verify_all()
        raw = self.slot("numerics") / "raw" / "run-001" / "metrics.jsonl"
        raw.write_bytes(raw.read_bytes() + b"\n")
        self.assertIn("artifact digest changed", self.judge(status="ERROR")["checks"]["numerics"]["reason"])
        self.judge("numerics", "ERROR")
        receipt = self.slot("integrity") / "receipt.json"
        receipt.chmod(0o600)
        record = json.loads(receipt.read_bytes())
        record["body"]["reason"] = "fake content"
        receipt.write_bytes(canonical(record))
        self.assertIn("body digest mismatch", self.judge("integrity", "ERROR")["reason"])

    def test_mixed_candidates_missing_expired_and_conflicting_receipts(self):
        self.prepare()
        self.verify_all()
        self.select("candidate-b")
        self.judge(status="NOT_RUN")
        self.judge("functional", "ERROR", candidate="candidate-a")
        self.judge("functional")
        mixed = self.slot("data", "candidate-b")
        mixed.mkdir(parents=True)
        shutil.copyfile(self.slot("data") / "receipt.json", mixed / "receipt.json")
        self.assertIn("binding conflict", self.judge(status="ERROR")["checks"]["data"]["reason"])
        self.record["attempts"]["data"]["valid_until"] = int(time.time()) - 1
        self.bind()
        self.assertIn("expired", self.judge(status="ERROR")["checks"]["data"]["reason"])

    def test_explicit_retry_after_interruption_and_final_conflict(self):
        self.prepare()
        (self.slot("functional") / "raw").mkdir(parents=True)
        self.assertIn("interrupted", self.judge("functional", "ERROR")["reason"])
        self.record["attempts"]["functional"]["attempt_id"] = "second"
        self.bind()
        self.verify_all()
        self.judge()
        self.record["attempts"]["functional"]["attempt_id"] = "third"
        self.bind()
        self.judge(status="NOT_RUN")
        self.judge("functional")
        self.assertIn("conflicts", self.judge(status="ERROR")["reason"])
        self.record["attempts"][FINAL]["attempt_id"] = "second"
        self.bind()
        self.judge()
        self.assertTrue((self.slot(FINAL) / "receipt.json").is_file())

    def test_same_attempt_concurrency_and_current_candidate_race(self):
        self.prepare()
        self.select("candidate-a", mode="slow")
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(self.judge, ("functional", "functional")))
            self.assertEqual(results[0], results[1])
            self.assertEqual(len(list(self.slot("functional").rglob("invocation.json"))), 1)
            pending = executor.submit(self.command_judge, "data", candidate="candidate-a")
            marker = self.slot("data") / "raw" / "run-001" / "started"
            for _ in range(200):
                if marker.exists() or pending.done():
                    break
                time.sleep(0.02)
            self.assertTrue(marker.exists())
            self.select("candidate-b")
            result = pending.result()
            self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
            self.assertIn("not current", json.loads(result.stdout)["reason"])
            self.assertFalse((self.slot("data") / "receipt.json").exists())

    def test_pin_run_snapshot_and_task_freeze(self):
        self.prepare()
        self.judge("integrity")
        self.judge("integrity", "ERROR", env={"MODELADAPTER_RUN_ID": ""})
        self.judge("integrity", "ERROR", env={"MODELADAPTER_JUDGE_ROOT": "."})
        recipe = self.run / "snapshots" / "candidate-a" / "recipe.json"
        original = recipe.read_bytes()
        recipe.write_text('{}')
        self.assertIn("snapshot/manifest changed", self.judge("integrity", "ERROR")["reason"])
        recipe.write_bytes(original)
        (self.output / "GOAL.md").write_text("changed")
        self.assertIn("frozen artifact manifest mismatch", self.judge("integrity", "ERROR")["reason"])
        freeze = self.output / "freeze.json"
        freeze.write_bytes(freeze.read_bytes() + b" ")
        self.assertIn("protected freeze digest mismatch", self.judge("integrity", "ERROR")["reason"])

    def test_unbound_formal_launch_is_blocked_even_before_collection(self):
        self.prepare()
        self.record["mode"] = "formal"
        self.bind()
        self.assertIn("formal launch", self.judge("functional", "ERROR")["reason"])
        self.judge(status="ERROR")
        self.assertFalse((self.run / "receipts").exists())

    def test_formal_runtime_denied_before_freeze_verifier_or_receipt_publication(self):
        self.prepare()
        self.record["mode"] = "formal"
        self.bind()
        reason = "independently trusted execution adapter with enforceable candidate isolation"
        request = Request(self.task["task_id"], "run-1", "candidate-a", "functional")
        with patch("judge.bindings.freeze.verify") as verify_freeze:
            with self.assertRaisesRegex(TaskError, reason):
                load_run(self.run, request)
            verify_freeze.assert_not_called()
        for check in ("functional", "integrity", None):
            with self.subTest(check=check):
                result = self.judge(check, "ERROR")
                self.assertIn(reason, result["reason"])
                self.assertIsNone(result["receipt"])
        self.assertFalse((self.run / "receipts").exists())

    def test_changed_target_python_is_not_executed_for_integrity_or_accept(self):
        target_python = self.root / "target-python"
        target_python.symlink_to(sys.executable)
        self.task["target_env"]["python"] = str(target_python)
        self.prepare()
        marker = self.root / "executed"
        target_python.unlink()
        target_python.write_text(f'#!/bin/dash\ntouch "{marker}"\n')
        target_python.chmod(0o700)
        self.assertIn("frozen executable changed", self.judge("integrity", "ERROR")["reason"])
        self.judge(status="ERROR")
        self.assertFalse(marker.exists())

    def test_unsupported_freeze_cannot_invoke_collector(self):
        self.prepare()
        path = self.output / "freeze.json"
        path.write_bytes(canonical(dict(json.loads(path.read_bytes()), schema_version="1")))
        (self.output / "freeze.sha256").write_text(sha256_file(path) + "\n")
        self.assertIn("unsupported frozen schema_version", self.cli("verify", expected=2).stderr)
        self.judge("numerics", "ERROR")
        self.assertFalse(list(self.run.rglob("invocation.json")))

    def test_complete_receipt_cannot_be_substituted_for_another_check(self):
        self.prepare()
        self.verify_all()
        functional = self.slot("functional") / "receipt.json"
        foreign = self.slot("data") / "receipt.json"
        functional.chmod(0o600)
        functional.write_bytes(foreign.read_bytes())
        self.assertIn("binding conflict", self.judge("functional", "ERROR")["reason"])

    def test_run_binding_and_effective_context_invalidate_receipt(self):
        self.prepare()
        self.judge("integrity")
        old = copy.deepcopy(self.record)
        for edit in ({"workflow_digest": "1" * 64}, {"expected": {**old["expected"], "builder": "another"}}):
            with self.subTest(edit=edit):
                self.record = {**old, **edit}
                self.bind()
                self.assertIn("binding conflict", self.judge("integrity", "ERROR")["reason"])
