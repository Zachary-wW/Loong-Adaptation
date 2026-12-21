"""Exercise formal TARGET binding with CPU Task evidence and pinned Clawo."""

import json
import os
import shutil
import subprocess
import sys
import time
import unittest
from pathlib import Path

from task.preflight import sha256_file
from tests.workflow.fixtures.runner import finished_run, runner_env, runner_logs
from tests.cli_fixture import ROOT
from tests.target_fixture import EXPECTED, TargetFixture
from goal.workflow.io import save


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
        }.get(self._testMethodName, "managed")
        if self.scenario.startswith("placement"):
            self.task["write_paths"].append("data")
            self.task["placement"] = {"model_key": "fixture", "paths": {
                "model": "model", "data": "data", "WORK_LOG.md": "log"}}
        self.save()
        self.prepare_freeze()
        self.candidate_workspace = self.root / "target"
        (self.candidate_workspace / "model").mkdir()
        save(self.candidate_workspace / "model/recipe.json",
             {"registry": "fixture", "builder": "native", "sampler": "stride"})
        self.collector = self.make_collector()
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

    def run_cli(self, operation, run, *, code=0):
        result = subprocess.run([sys.executable, "-B", "-m", "goal.workflow", *self.args(operation, run)],
                                cwd=ROOT, env=runner_env(self.protected, self.scenario), capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, code,
                         result.stdout + result.stderr + "\n" + runner_logs(self.protected))
        self.assertTrue(result.stdout, result.stderr)
        return json.loads(result.stdout)

    def terminal(self, run, *, timeout=30):
        return self.wait(lambda: finished_run(self.protected, run), timeout=timeout)

    @staticmethod
    def jsonl(path):
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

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
        self.run_cli("start", run)
        self.terminal(run)
        result = self.run_cli("status", run)
        self.assertTrue(result["accepted"], result)
        record = json.loads((self.protected / "runs" / run / "run.json").read_text())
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

    def test_numeric_failure_repairs_with_protected_target(self):
        run = "target-repair"
        save(self.candidate_workspace / "model/recipe.json",
             {"registry": "fixture", "builder": "native", "sampler": "stride", "delta": 0.5})
        self.assertEqual(self.run_cli("start", run)["evidence_kind"], "official_target")
        self.assertEqual(self.terminal(run)["state"], "completed")
        result = self.run_cli("status", run)
        directory = self.protected / "runs" / run
        record = json.loads((directory / "run.json").read_text())
        self.assertTrue(result["accepted"], result)
        self.assertTrue(result["formal_acceptance"], result)
        self.assertEqual(result["checks"]["numerics"]["status"], "PASS")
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
        final = next((directory / "receipts").glob(f"*/final_contract/*/receipt.json"))
        body = json.loads(final.read_text())["body"]
        self.assertEqual(body["evidence_kind"], "official_target")
        self.assertIs(body["formal_acceptance"], True)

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

    def test_restart_reattaches_after_submit_without_second_call(self):
        self.configure("lost_submit", gpu_seconds=1)
        run = "target-restart"
        save(self.candidate_workspace / "model/recipe.json",
             {"registry": "fixture", "builder": "native", "sampler": "stride"})
        self.run_cli("start", run)
        self.terminal(run)
        job = next((self.bridge_state).glob("*/state.json"))
        job_id = json.loads(job.read_text())["job_id"]
        before = {path: path.read_bytes() for path in self.bridge_state.rglob("*") if path.is_file()}
        result = self.run_cli("resume", run)
        self.assertTrue(result["accepted"], result)
        after = {path: path.read_bytes() for path in self.bridge_state.rglob("*") if path.is_file()}
        self.assertEqual(after, before)
        self.assertEqual(json.loads(job.read_text())["job_id"], job_id)


if __name__ == "__main__":
    unittest.main()
