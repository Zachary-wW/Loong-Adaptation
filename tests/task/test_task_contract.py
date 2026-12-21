"""Exercise the production Task CLI with a synthetic BASE and GPU inventory."""

import copy
import hashlib
import json
import os
import subprocess
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from goal import GoalError
from goal.common import load_mapping
from task.preflight import preflight
from task import TaskError, runner as runner_module
from task.schema import canonical, load

from tests.cli_fixture import CliFixture, FIXTURE, ROOT, RUN


class TaskContractTests(CliFixture):
    def test_normal_entrypoint_alias_freeze_and_verify(self):
        self.task["scope"] = "training"
        self.save()
        result = self.cli()
        self.assertEqual(json.loads(result.stdout)["evidence_kind"], "official_base")
        self.assertFalse(json.loads(result.stdout)["formal_acceptance"])
        frozen = json.loads((self.output / "task.yaml").read_text())
        self.assertEqual(frozen["scope"], "train")
        self.assertEqual(frozen["required_checks"], ["functional", "data", "numerics", "integrity", "final_contract"])
        self.assertEqual(frozen["target_launch"]["status"], "pending_candidate")
        self.assertEqual(frozen["comparison"]["target_repetitions"], 1)
        self.assertIn("official_base", (self.output / "GOAL.md").read_text())
        staged = json.loads((self.output / "staged-inputs.json").read_text())
        self.assertEqual(staged["workflow"]["owner"], "workflow")
        self.assertEqual(staged["judge"]["owner"], "judge")
        self.assertFalse((self.output / "workflow.json").exists())
        summary = json.loads((self.output / "baseline" / "summary.json").read_text())
        self.assertEqual(summary["base_invocations"], 2)
        self.assertGreater(summary["allocated_gpu_hours"], 0)
        self.assertFalse(summary["determinism_confirmed"])
        self.assertEqual(len(summary["runs"]), 2)
        self.cli("verify")

    def test_preflight_is_read_only(self):
        self.cli("preflight")
        self.assertFalse(self.output.parent.exists())

    def test_production_cli_rejects_fixture_contract_and_legacy_flag(self):
        self.task["evidence_kind"] = "local_fixture"
        self.save()
        for command in ("preflight", "prepare"):
            with self.subTest(command=command):
                self.assert_blocked("BASE evidence_kind must be official_base", command)
        result = subprocess.run([*self.command("prepare"), "--allow-fixture"],
                                env=self.cli_env, capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 2)
        self.assertIn("unrecognized arguments: --allow-fixture", result.stderr)
        self.assertFalse(self.output.parent.exists())

    def test_contract_serialization_is_canonical_and_alias_stable(self):
        first = load(self.task_path)
        self.task["scope"] = "training"
        self.task = dict(reversed(list(self.task.items())))
        self.save()
        second = load(self.task_path)
        self.assertEqual(canonical(first), canonical(second))
        self.assertEqual(canonical({"b": 2, "a": 1}), b'{"a":1,"b":2}\n')

    def test_json_scientific_scalars_leave_quoted_values_and_yaml_scalars_intact(self):
        config = {"ratio": "fixture-number", "quoted": "1e-08", "identifier": "run-1e-08"}
        self.task["training"]["optimizer"]["config"] = config
        for literal, expected in (("1e-08", 1e-8), ("-2E3", -2000.0), ("4.5e2", 450.0)):
            with self.subTest(literal=literal):
                self.task_path.write_bytes(canonical(self.task).replace(
                    b'"fixture-number"', literal.encode("ascii")))
                for value in (load_mapping(self.task_path, "task"), load(self.task_path)):
                    observed = value["training"]["optimizer"]["config"]
                    self.assertIs(type(observed["ratio"]), float)
                    self.assertEqual(observed, {**config, "ratio": expected})

        config["ratio"] = "1e-08"
        self.save()
        self.assertIn("ratio: 1e-08", self.task_path.read_text())
        self.assertEqual(load(self.task_path)["training"]["optimizer"]["config"], config)
        self.assertEqual(yaml.safe_load("ratio: 1e-08"), {"ratio": "1e-08"})

    def test_yaml_flow_document_keeps_identifiers_before_yaml_only_syntax(self):
        self.task["training"]["optimizer"]["config"] = "fixture-config"
        self.task_path.write_bytes(canonical(self.task).replace(
            b'"fixture-config"', b'{"label": Infinity, mode: fixture}'))
        expected = {"label": "Infinity", "mode": "fixture"}
        for value in (load_mapping(self.task_path, "task"), load(self.task_path)):
            self.assertEqual(value["training"]["optimizer"]["config"], expected)

    def test_task_and_goal_reject_duplicate_keys_and_nonfinite_numbers(self):
        self.task["training"]["optimizer"]["config"] = "fixture-config"
        encoded = canonical(self.task)
        for literal, message in (
            (b'{"eps":1,"eps":2}', "duplicate"),
            (b'{"eps":1e999}', "Out of range float"),
            (b'{"eps":NaN}', "non-finite JSON"),
            (b'{"eps":Infinity}', "non-finite JSON"),
            (b'{"eps":-Infinity}', "non-finite JSON"),
            (b'{eps: .nan}', "Out of range float"),
        ):
            with self.subTest(literal=literal):
                self.task_path.write_bytes(encoded.replace(b'"fixture-config"', literal))
                with self.assertRaisesRegex(GoalError, message):
                    load_mapping(self.task_path, "task")
                with self.assertRaisesRegex(TaskError, message):
                    load(self.task_path)

    def test_traversal_escape(self):
        for field, value in (("landing_dir", "../escape"), ("write_paths", ["../escape"]),
                             ("landing_dir", str(self.root / "escape"))):
            with self.subTest(field=field, value=value):
                original = self.task[field]
                self.task[field] = value
                self.save()
                self.assert_blocked("path escape", "preflight")
                self.task[field] = original

    def test_symlink_escape(self):
        (self.target / "model").symlink_to(self.base, target_is_directory=True)
        self.assert_blocked("path escape", "preflight")

    def test_input_symlink_and_write_overlap_are_rejected(self):
        (self.base / "escape.py").symlink_to(self.config)
        self.assert_blocked("symlink in immutable input", "preflight")
        (self.base / "escape.py").unlink()
        self.task["transplant_path"] = str(self.root)
        self.task["landing_dir"] = "base"
        self.task["write_paths"] = ["base"]
        self.save()
        self.assert_blocked("overlaps immutable input", "preflight")

    def test_missing_asset(self):
        (self.asset_root / "checkpoint").unlink()
        self.assert_blocked("missing or invalid input path", "preflight")

    def test_unbound_template_fails_closed(self):
        self.task["base_paths"][0]["path"] = ""
        self.save()
        result = subprocess.run([str(RUN), "preflight", "--task", str(self.task_path),
                                 "--output", str(self.output)], capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 2)
        self.assertIn("unbound or invalid base_paths[0].path", result.stderr)

    def test_missing_environment(self):
        self.task["base_env"]["python"] = str(self.root / "missing-python")
        self.save()
        self.assert_blocked("non-executable base_env.python", "preflight")

    def test_environment_version_mismatch(self):
        self.task["target_env"]["python_version"] = "0.0.0"
        self.save()
        self.assert_blocked("Python version mismatch", "preflight")

    def test_duplicate_yaml_and_unknown_keys(self):
        with self.task_path.open("a") as stream:
            stream.write("scope: train\n")
        self.assert_blocked("duplicate task key", "preflight")
        self.task["extra"] = True
        self.save()
        self.assert_blocked("unknown fields", "preflight")

    def test_launch_scope_and_budget_validation(self):
        cases = [(["scope"], "all", "scope must be train or training"),
                 (["base_launch", "args"], ["--output", "{unknown}"], "must bind {output_dir}"),
                 (["base_launch", "args"], ["{output_dir}", "{config.__class__}"], "unsafe BASE argument"),
                 (["base_launch", "env"], {"LD_PRELOAD": "bad"}, "unknown fields"),
                 (["base_launch", "artifacts"], ["../escape"], "path escape"),
                 (["base_launch", "artifacts"], ["/escape"], "path escape"),
                 (["base_launch", "artifacts"], ["."], "path escape"),
                 (["base_launch", "artifacts"], ["nested/../raw.txt"], "path escape"),
                 (["budget", "max_base_runs"], 1, "must be an integer >= 2"),
                 (["budget", "min_free_memory_mib"], -1, "must be an integer >= 1"),
                 (["budget", "max_wall_seconds"], 1, "BASE timeouts exceed"),
                 (["training", "step_unit"], "microstep", "global_optimizer_step"),
                 (["training", "sample_ids_by_rank"], {"0": ["one"]}, "ordered sample IDs")]
        original = copy.deepcopy(self.task)
        for keys, value, diagnostic in cases:
            with self.subTest(keys=keys):
                self.task = copy.deepcopy(original)
                mapping = self.task
                for key in keys[:-1]:
                    mapping = mapping[key]
                mapping[keys[-1]] = value
                self.save()
                self.assert_blocked(diagnostic, "preflight")

    def test_base_failure_preserves_unpublished_evidence(self):
        self.mode("fail")
        self.assert_blocked("BASE failed with exit 7")
        staging = list(self.output.parent.glob(".frozen.preparing-*"))
        self.assertEqual(len(staging), 1)
        self.assertTrue((staging[0] / "failure.json").is_file())
        self.assertIn("deliberate failure", (staging[0] / "baseline/run-001/stderr.log").read_text())
        self.assertFalse((self.output.parent / ".frozen.lock").exists())

    def test_base_timeout_is_bounded_and_unpublished(self):
        self.mode("timeout")
        self.task["base_launch"]["timeout_seconds"] = 0.1
        self.save()
        started = time.monotonic()
        self.assert_blocked("BASE timed out")
        self.assertLess(time.monotonic() - started, 5)
        stage = next(self.output.parent.glob(".frozen.preparing-*"))
        invocation = json.loads((stage / "baseline/run-001/invocation.json").read_text())
        self.assertEqual(invocation["status"], "timeout")
        self.assertIsNotNone(invocation["exit_code"])

    def test_base_mutation_blocks_freeze(self):
        self.mode("mutate")
        self.assert_blocked("immutable input changed")

    def test_invalid_collection_blocks_freeze(self):
        for mode, diagnostic in (("missing_step", "missing required steps"),
                                 ("duplicate_step", "duplicate BASE step/rank"),
                                 ("missing_gradient", "missing required"),
                                 ("nan", "non-finite"),
                                 ("wrong_samples", "sample sequence"),
                                 ("wrong_effective", "effective configuration")):
            with self.subTest(mode=mode):
                self.mode(mode)
                self.assert_blocked(diagnostic)

    def test_extra_required_artifact_is_manifested(self):
        self.mode("extra_artifact")
        self.task["base_launch"]["artifacts"] = ["raw.txt"]
        self.save()
        self.cli()
        record = json.loads((self.output / "freeze.json").read_text())
        self.assertIn("baseline/run-001/raw.txt", record["artifacts"])

    def test_missing_extra_artifact_blocks_freeze(self):
        self.task["base_launch"]["artifacts"] = ["missing.txt"]
        self.save()
        self.assert_blocked("missing or unsafe BASE artifact")

    def test_review_runner_artifact_aliases_are_reserved(self):
        for artifact in ("./stdout.log", "STDOUT.LOG", "gpu-guard.json", "GPU-GUARD.JSON/child"):
            with self.subTest(artifact=artifact):
                self.task["base_launch"]["artifacts"] = [artifact]
                self.save()
                self.assert_blocked("reserved baseline artifact name", "preflight")
                self.assert_blocked("reserved baseline artifact name")

    def test_review_artifact_aliases_cannot_count_as_distinct_requirements(self):
        for artifacts in (["raw.txt", "./raw.txt"], ["raw.txt", "RAW.TXT"]):
            with self.subTest(artifacts=artifacts):
                self.task["base_launch"]["artifacts"] = artifacts
                self.save()
                self.assert_blocked("duplicate baseline artifact", "preflight")
                self.assert_blocked("duplicate baseline artifact")

    def test_review_valid_artifact_spelling_is_frozen_canonically(self):
        self.mode("extra_artifact")
        self.task["base_launch"]["artifacts"] = ["./raw.txt"]
        self.save()
        self.cli()
        frozen = json.loads((self.output / "task.yaml").read_text())
        self.assertEqual(frozen["base_launch"]["artifacts"], ["raw.txt"])
        self.cli("verify")

    def test_review_artifact_normalization_does_not_consult_host_baseline(self):
        self.task["base_launch"]["artifacts"] = ["./raw.txt", "logs//nested.txt"]
        self.save()
        resolve = Path.resolve

        def resolve_without_host_baseline(path, *args, **kwargs):
            if path == Path("/baseline") or Path("/baseline") in path.parents:
                raise AssertionError(f"artifact normalization consulted host filesystem: {path}")
            return resolve(path, *args, **kwargs)

        with patch.object(Path, "resolve", resolve_without_host_baseline), patch.dict(os.environ, self.cli_env):
            contract = preflight(load(self.task_path), self.task_path, self.output)
        self.assertEqual(contract["base_launch"]["artifacts"], ["raw.txt", "logs/nested.txt"])
        self.assertFalse(self.output.parent.exists())

    def test_changed_input_refuses_old_record(self):
        self.cli()
        (self.asset_root / "dataset").write_text("changed slice")
        result = self.cli("verify", expected=2)
        self.assertIn("immutable input changed", result.stderr)

    def test_tampered_artifact_refuses_old_record(self):
        self.cli()
        (self.output / "baseline/run-001/metrics.jsonl").write_text("tampered\n")
        result = self.cli("verify", expected=2)
        self.assertIn("manifest mismatch", result.stderr)

    def test_tampered_manifest_refuses_old_record(self):
        self.cli()
        (self.output / "freeze.json").write_text("{}\n")
        result = self.cli("verify", expected=2)
        self.assertIn("freeze.json digest mismatch", result.stderr)

    def test_incomplete_destination_is_not_overwritten(self):
        self.output.mkdir(parents=True)
        (self.output / "task.yaml").write_text("incomplete record")
        result = self.cli(expected=2)
        self.assertIn("possibly incomplete", result.stderr)
        self.assertEqual((self.output / "task.yaml").read_text(), "incomplete record")
        self.assertEqual(list(self.output.parent.glob(".frozen.preparing-*")), [])
        self.cli("verify", expected=2)

    def test_existing_freeze_is_not_reexecuted(self):
        self.cli()
        before = (self.output / "freeze.json").read_bytes()
        result = self.cli(expected=2)
        self.assertIn("already exists", result.stderr)
        self.assertEqual(before, (self.output / "freeze.json").read_bytes())
        self.assertEqual(list(self.output.parent.glob(".frozen.preparing-*")), [])

    def test_competing_freeze_has_only_one_owner(self):
        self.mode("slow")
        process = subprocess.Popen(self.command(), cwd=self.root, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, text=True, env=self.cli_env)
        self.addCleanup(lambda: process.poll() is None and process.kill())
        deadline = time.monotonic() + 5
        lock = self.output.parent / ".frozen.lock"
        while not lock.exists() and time.monotonic() < deadline and process.poll() is None:
            time.sleep(0.01)
        self.assertTrue(lock.exists())
        second = self.cli(expected=2)
        self.assertIn("competing or interrupted freeze lock", second.stderr)
        stdout, stderr = process.communicate(timeout=10)
        self.assertEqual(process.returncode, 0, stdout + stderr)
        self.cli("verify")
        summary = json.loads((self.output / "baseline/summary.json").read_text())
        self.assertEqual(summary["base_invocations"], 2)

    def test_interrupted_freeze_lock_never_reexecutes(self):
        self.output.parent.mkdir(parents=True)
        (self.output.parent / ".frozen.lock").mkdir()
        self.assert_blocked("competing or interrupted freeze lock")
        self.assertEqual(list(self.output.parent.glob(".frozen.preparing-*")), [])

    def test_archived_schema_cannot_start_base(self):
        self.task["schema_version"] = "1"
        self.save()
        for command in ("preflight", "prepare"):
            self.assert_blocked("unsupported schema_version", command)
        self.assertFalse(self.output.parent.exists())

    def test_repetitions_do_not_imply_determinism(self):
        self.mode("unstable")
        self.task["comparison"].update(base_repetitions=3, target_repetitions=3)
        self.task["budget"].update(max_base_runs=3, max_wall_seconds=7)
        self.save()
        self.cli()
        summary = json.loads((self.output / "baseline/summary.json").read_text())
        self.assertEqual(summary["base_invocations"], 3)
        self.assertFalse(summary["determinism_confirmed"])
        self.assertEqual(json.loads((self.output / "task.yaml").read_text())["comparison"]["target_repetitions"], 3)

    def test_digest_mismatch_is_rejected_before_base(self):
        self.task["assets"]["dataset"]["sha256"] = "0" * 64
        self.save()
        self.assert_blocked("digest mismatch", "preflight")

    def test_cli_invalid_subcommand_exit_status(self):
        for command in ([], ["start"], ["status"], ["resume"]):
            with self.subTest(command=command):
                result = subprocess.run([str(RUN), *command], capture_output=True, text=True, timeout=5)
                self.assertEqual(result.returncode, 2)
                self.assertIn("Usage:", result.stderr)

    def test_review_environment_runtime_drift_is_rejected(self):
        venv = self.root / "venv"
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)],
                       capture_output=True, text=True, timeout=15, check=True)
        for name in ("base_env", "target_env"):
            self.task[name]["python"] = str(venv / "bin/python")
        self.save()
        self.cli()
        (venv / "pyvenv.cfg").rename(venv / "pyvenv.cfg.hidden")
        result = self.cli("verify", expected=2)
        self.assertIn("environment identity changed", result.stderr)

    def test_review_base_cannot_remove_runner_logs(self):
        for mode, name in (("remove_stdout", "stdout.log"), ("remove_stderr", "stderr.log")):
            with self.subTest(mode=mode):
                self.mode(mode)
                self.assert_blocked("missing or unsafe BASE artifact: ", "prepare")
                staging = max(self.output.parent.glob(".frozen.preparing-*"), key=lambda path: path.stat().st_mtime_ns)
                self.assertIn(name, (staging / "failure.json").read_text())

    def test_review_verify_requires_runner_evidence_independently_of_manifest(self):
        self.cli()
        # Model an incomplete producer record with an internally consistent manifest.
        # This is a completeness check, not an authenticity claim for writable freezes.
        missing = "baseline/run-001/stdout.log"
        (self.output / missing).unlink()
        record = json.loads((self.output / "freeze.json").read_text())
        record["artifacts"].pop(missing)
        body = canonical(record)
        (self.output / "freeze.json").write_bytes(body)
        (self.output / "freeze.sha256").write_text(hashlib.sha256(body).hexdigest() + "\n")
        result = self.cli("verify", expected=2)
        self.assertIn("stdout.log", result.stderr)

    def test_review_gpu_aliases_cannot_double_count_a_physical_device(self):
        binaries = self.root / "bin"
        binaries.mkdir()
        stub = binaries / "nvidia-smi"
        stub.write_text("#!/bin/dash\nprintf '0,GPU-fixture-zero\\n1,GPU-fixture-one\\n'\n")
        stub.chmod(0o755)
        self.task["budget"].update(gpus=2, max_gpu_hours=1, min_free_memory_mib=4096)
        self.task["base_launch"]["env"]["CUDA_VISIBLE_DEVICES"] = "0,GPU-fixture-zero"
        self.save()
        env = {**os.environ, "PATH": str(binaries) + os.pathsep + os.environ.get("PATH", ""),
               "MODELADAPTER_PYTHON": sys.executable}
        result = subprocess.run(self.command("preflight"), capture_output=True, text=True, timeout=15, env=env)
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("duplicate physical GPU", result.stderr)

    def _gpu_stub(self, body):
        binaries = self.root / "bin"
        binaries.mkdir(exist_ok=True)
        stub = binaries / "nvidia-smi"
        stub.write_text("#!/bin/dash\n" + body)
        stub.chmod(0o755)
        return {**os.environ, "PATH": str(binaries) + os.pathsep + os.environ.get("PATH", ""),
                "MODELADAPTER_PYTHON": sys.executable}

    def test_review_gpu_guard_accepts_residual_memory_and_freezes_snapshot(self):
        env = self._gpu_stub(
            "case \"$*\" in\n"
            "  *memory.used*) printf '0,GPU-fixture-zero,512,7680,8192,0\\n1,GPU-fixture-one,800,7392,8192,20\\n' ;;\n"
            "  *index,uuid*) printf '0,GPU-fixture-zero\\n1,GPU-fixture-one\\n' ;;\n"
            "  *compute-apps*) printf 'GPU-fixture-one,123,python,800\\n' ;;\n"
            "esac\n")
        self.task["budget"].update(gpus=1, max_gpu_hours=1, min_free_memory_mib=7680)
        self.task["base_launch"]["env"]["CUDA_VISIBLE_DEVICES"] = "0"
        self.save()
        self.cli(env=env)
        self.cli("verify", env=env)
        for index in (1, 2):
            path = self.output / "baseline" / f"run-{index:03d}" / "gpu-guard.json"
            snapshot = json.loads(path.read_text())
            self.assertEqual(snapshot["status"], "idle")
            self.assertTrue(snapshot["checked_at"].endswith("+00:00"))
            self.assertEqual(snapshot["selected_rows"], [
                {"index": "0", "uuid": "GPU-fixture-zero", "memory_used_mib": 512,
                 "memory_free_mib": 7680, "memory_total_mib": 8192, "utilization_gpu_percent": 0},
            ])
            self.assertEqual(snapshot["compute_apps"][0]["gpu_uuid"], "GPU-fixture-one")
            self.assertEqual(snapshot["selected_compute_apps"], [])
            self.assertTrue(snapshot["performance_may_be_affected"])
        summary = json.loads((self.output / "baseline" / "summary.json").read_text())
        self.assertTrue(summary["performance_may_be_affected"])

    def test_review_gpu_guard_blocked_launch_has_finalized_invocation_and_zero_gpu_billing(self):
        env = self._gpu_stub(
            "case \"$*\" in\n"
            "  *memory.used*) printf '0,GPU-fixture-zero,512,7680,8192,1\\n' ;;\n"
            "  *index,uuid*) printf '0,GPU-fixture-zero\\n' ;;\n"
            "  *compute-apps*) : ;;\n"
            "esac\n")
        self.task["budget"].update(gpus=1, max_gpu_hours=1, max_wall_seconds=5, min_free_memory_mib=4096)
        self.task["base_launch"]["env"]["CUDA_VISIBLE_DEVICES"] = "0"
        self.task["base_launch"]["timeout_seconds"] = 2
        self.save()
        result = subprocess.run(self.command(), cwd=self.root, capture_output=True, text=True, timeout=15, env=env)
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("selected device is busy", result.stderr)
        staging = max(self.output.parent.glob(".frozen.preparing-*"), key=lambda path: path.stat().st_mtime_ns)
        invocation = json.loads((staging / "baseline" / "run-001" / "invocation.json").read_text())
        self.assertEqual(invocation["status"], "blocked_before_launch")
        self.assertIsNone(invocation["exit_code"])
        self.assertEqual(invocation["wall_seconds"], 0.0)
        self.assertEqual(invocation["allocated_gpu_hours"], 0.0)
        self.assertFalse((staging / "baseline" / "run-001" / "stdout.log").exists())

    def test_gpu_guard_rejects_unsafe_or_unverifiable_launch(self):
        inventory = {"visible_devices": ["0"], "selected_uuids": ["GPU-fixture-zero"]}
        cases = (
            ("GPU-fixture-zero,512,7680,8192,0", "GPU-fixture-zero,123,python,512", "has a compute process"),
            ("GPU-fixture-other,512,7680,8192,0", "", "device mapping changed"),
            ("GPU-fixture-zero,4097,4095,8192,0", "", "insufficient free memory"),
            ("GPU-fixture-zero,512,N/A,8192,0", "", "invalid memory or utilization inventory"),
        )
        for index, (row, apps, error) in enumerate(cases):
            with self.subTest(error=error):
                env = self._gpu_stub(
                    "case \"$*\" in\n"
                    f"  *memory.used*) printf '0,{row}\\n' ;;\n"
                    f"  *compute-apps*) printf '{apps}\\n' ;;\n"
                    "esac\n")
                attempt = self.root / f"attempt-{index}"
                attempt.mkdir()
                with patch.dict(os.environ, env), self.assertRaisesRegex(TaskError, error):
                    runner_module.check_gpu_launch(inventory, 4096, attempt)
                guard = json.loads((attempt / "gpu-guard.json").read_text())
                self.assertEqual(guard["status"], "blocked")
                self.assertIn(error, guard["failure"]["message"])
                if apps:
                    self.assertEqual(guard["selected_compute_apps"][0]["pid"], "123")
                    self.assertTrue(guard["performance_may_be_affected"])

    def test_review_slow_guard_cannot_launch_past_wall_budget(self):
        env = self._gpu_stub(
            "case \"$*\" in\n"
            "  *memory.used*) sleep 1; printf '0,GPU-fixture-zero,0,8192,8192,0\\n' ;;\n"
            "  *index,uuid*) printf '0,GPU-fixture-zero\\n' ;;\n"
            "  *compute-apps*) : ;;\n"
            "esac\n")
        self.task["budget"].update(gpus=1, max_gpu_hours=1, max_wall_seconds=0.8, min_free_memory_mib=4096)
        self.task["base_launch"]["env"]["CUDA_VISIBLE_DEVICES"] = "0"
        self.task["base_launch"]["timeout_seconds"] = 0.4
        self.save()
        result = subprocess.run(self.command(), cwd=self.root, capture_output=True, text=True, timeout=15, env=env)
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("budget exhausted", result.stderr)
        staging = max(self.output.parent.glob(".frozen.preparing-*"), key=lambda path: path.stat().st_mtime_ns)
        attempt = staging / "baseline" / "run-001"
        invocation = json.loads((attempt / "invocation.json").read_text())
        self.assertEqual(invocation["status"], "blocked_before_launch")
        self.assertIsNone(invocation["exit_code"])
        self.assertEqual(invocation["allocated_gpu_hours"], 0.0)
        self.assertFalse((attempt / "stdout.log").exists())

    def test_review_gpu_selector_canonicalizes_decimal_index_and_uses_queried_rows(self):
        env = self._gpu_stub("printf '0,GPU-fixture-zero\\n1,GPU-fixture-one\\n'\n")
        self.task["budget"].update(gpus=1, max_gpu_hours=1, min_free_memory_mib=4096)
        self.task["base_launch"]["env"]["CUDA_VISIBLE_DEVICES"] = "00"
        self.save()
        with patch.dict(os.environ, env, clear=False):
            contract = preflight(load(self.task_path), self.task_path, self.output)
        self.assertEqual(contract["base_launch"]["env"]["CUDA_VISIBLE_DEVICES"], "0")
        self.assertEqual(contract["gpu_inventory"]["visible_devices"], ["0"])
        self.assertEqual(contract["gpu_inventory"]["selected_uuids"], ["GPU-fixture-zero"])

    def test_gpu_discovery_identity_must_survive_preflight(self):
        env = self._gpu_stub("printf '3,GPU-replaced\\n'\n")
        self.task["budget"].update(gpus=1, max_gpu_hours=1, min_free_memory_mib=4096)
        self.task["base_launch"]["env"]["CUDA_VISIBLE_DEVICES"] = "3"
        self.task["base_launch"]["gpu_uuids"] = ["GPU-planned"]
        self.save()
        with patch.dict(os.environ, env), self.assertRaisesRegex(TaskError, "UUIDs changed"):
            preflight(load(self.task_path), self.task_path, self.output)

    def test_review_gpu_guard_persists_nonzero_inventory_command(self):
        attempt = self.root / "attempt"
        attempt.mkdir()
        inventory = {"visible_devices": ["0"], "selected_uuids": ["GPU-fixture-zero"]}

        class Result:
            returncode = 17
            stdout = ""
            stderr = "driver unavailable"

        with patch.object(runner_module.shutil, "which", return_value="/bin/nvidia-smi"), \
             patch.object(runner_module.subprocess, "run", return_value=Result()):
            with self.assertRaises(Exception) as raised:
                runner_module.check_gpu_launch(inventory, 4096, attempt)
        self.assertIn("inventory exited 17", str(raised.exception))
        evidence = json.loads((attempt / "gpu-guard.json").read_text())
        self.assertEqual(evidence["status"], "blocked")
        self.assertEqual(evidence["inventory_command"]["returncode"], 17)
        self.assertEqual(evidence["inventory_command"]["stderr"], "driver unavailable")

    def test_review_gpu_guard_persists_timeout_inventory_command(self):
        attempt = self.root / "attempt-timeout"
        attempt.mkdir()
        inventory = {"visible_devices": ["0"], "selected_uuids": ["GPU-fixture-zero"]}

        def timeout(*args, **kwargs):
            raise subprocess.TimeoutExpired(args[0], kwargs.get("timeout"),
                                           output=b"partial-inventory-out",
                                           stderr=b"partial-inventory-err")

        with patch.object(runner_module.shutil, "which", return_value="/bin/nvidia-smi"), \
             patch.object(runner_module.subprocess, "run", side_effect=timeout):
            with self.assertRaises(Exception) as raised:
                runner_module.check_gpu_launch(inventory, 4096, attempt)
        self.assertIn("inventory failed: TimeoutExpired", str(raised.exception))
        evidence = json.loads((attempt / "gpu-guard.json").read_text())
        self.assertEqual(evidence["status"], "blocked")
        self.assertIn("TimeoutExpired", evidence["inventory_command"]["error"])
        self.assertEqual(evidence["inventory_command"]["partial_stdout"], "partial-inventory-out")
        self.assertEqual(evidence["inventory_command"]["partial_stderr"], "partial-inventory-err")

    def test_review_output_binding_must_be_a_real_format_field(self):
        self.task["base_launch"]["args"] = [arg.replace("{output_dir}", "{{output_dir}}")
                                           for arg in self.task["base_launch"]["args"]]
        self.save()
        self.assert_blocked("must bind {output_dir}", "preflight")

    def test_review_excluded_git_subtree_cannot_supply_launch_inputs(self):
        metadata = self.base / ".git"
        metadata.mkdir()
        excluded = metadata / "collector.py"
        excluded.write_text(FIXTURE)
        original = copy.deepcopy(self.task)
        cases = (("entrypoint", str(excluded)), ("cwd", str(metadata)),
                 ("env", {"PYTHONPATH": str(metadata)}))
        for key, value in cases:
            with self.subTest(key=key):
                self.task = copy.deepcopy(original)
                self.task["base_launch"][key] = value
                self.save()
                self.assert_blocked("excluded .git", "preflight")

    def test_review_pythonpath_uses_the_canonical_validated_directory(self):
        alias = self.root / "import-alias"
        alias.symlink_to(self.base, target_is_directory=True)
        self.task["base_launch"]["env"]["PYTHONPATH"] = str(alias)
        self.save()
        self.cli()
        contract = json.loads((self.output / "task.yaml").read_text())
        self.assertEqual(contract["base_launch"]["env"]["PYTHONPATH"], str(self.base))
        invocation = json.loads((self.output / "baseline/run-001/invocation.json").read_text())
        self.assertEqual(invocation["env"]["PYTHONPATH"], str(self.base))
        outside = self.root / "outside-imports"
        outside.mkdir()
        (outside / "untrusted.py").write_text("raise RuntimeError('not used')\n")
        alias.unlink()
        alias.symlink_to(outside, target_is_directory=True)
        # The alias is no longer an effective launch dependency after normalization.
        self.cli("verify")

    def test_review_dangling_output_symlink_is_rejected_before_resolution(self):
        self.output.parent.mkdir(parents=True)
        referent = self.root / "redirected-freeze"
        self.output.symlink_to(referent, target_is_directory=True)
        result = self.cli(expected=2)
        self.assertIn("freeze destination is a symlink", result.stderr)
        self.assertTrue(self.output.is_symlink())
        self.assertFalse(referent.exists())
        self.assertEqual(list(self.output.parent.glob(".frozen.preparing-*")), [])

    def test_review_effective_configuration_preserves_nested_json_types(self):
        self.task["training"]["optimizer"]["config"]["foreach"] = True
        self.mode("wrong_typed_effective")
        self.save()
        self.assert_blocked("effective configuration does not match")

    def test_path_identity_git_case_variant_is_excluded_from_launch(self):
        metadata = self.base / ".git"
        metadata.mkdir()
        (metadata / "collector.py").write_text(FIXTURE)
        alias = self.base / ".GIT"
        if not alias.exists():
            # Case-sensitive filesystems reserve the same metadata spelling variants.
            alias.mkdir()
            (alias / "collector.py").write_text(FIXTURE)
        self.task["base_launch"]["entrypoint"] = str(alias / "collector.py")
        self.save()
        self.assert_blocked("excluded .git", "preflight")

    def test_path_identity_existing_case_alias_and_missing_leaves_overlap_base(self):
        self.base.rename(self.target / "base")
        self.base = self.target / "base"
        self.entry = self.base / "native.py"
        alias = self.target / "BASE"
        if not alias.exists() or not alias.samefile(self.base):
            self.skipTest("filesystem does not alias existing base and BASE")
        self.task["base_paths"][0]["path"] = str(self.base)
        self.task["base_launch"].update(entrypoint=str(self.entry), cwd=str(self.base))
        for scope in ("BASE", "BASE/not-created/nested"):
            with self.subTest(scope=scope):
                self.task["landing_dir"] = scope
                self.task["write_paths"] = [scope]
                self.save()
                self.assert_blocked("overlaps immutable input", "preflight")

    def test_path_identity_hardlink_write_overlaps_immutable_asset(self):
        alias = self.target / "dataset-alias"
        os.link(self.asset_root / "dataset", alias)
        self.task["write_paths"].append("dataset-alias")
        self.save()
        self.assert_blocked("overlaps immutable input", "preflight")

    def test_path_identity_landing_and_write_scopes_freeze_canonical_relative_paths(self):
        allowed = self.target / "allowed"
        allowed.mkdir()
        alias = self.target / "model"
        alias.symlink_to(allowed, target_is_directory=True)
        self.task["write_paths"] = ["allowed"]
        self.save()
        self.cli()
        contract = json.loads((self.output / "task.yaml").read_text())
        self.assertEqual(contract["landing_dir"], "allowed")
        self.assertEqual(contract["write_paths"], ["allowed"])
        outside = self.root / "outside-target"
        outside.mkdir()
        alias.unlink()
        alias.symlink_to(outside, target_is_directory=True)
        # Only the frozen canonical scope remains effective, not the input alias.
        self.cli("verify")

    def test_path_identity_live_scope_cannot_be_swapped_for_an_external_symlink(self):
        scope = self.target / "model"
        scope.mkdir()
        self.cli()
        scope.rename(self.root / "saved-model")
        outside = self.root / "outside-target"
        outside.mkdir()
        scope.symlink_to(outside, target_is_directory=True)
        result = self.cli("verify", expected=2)
        self.assertIn("scope", result.stderr)

    def test_path_identity_existing_scope_cannot_be_replaced_by_another_directory(self):
        scope = self.target / "model"
        scope.mkdir()
        self.cli()
        (scope / "allowed-edit.py").write_text("# authorized target edit\n")
        self.cli("verify")
        scope.rename(self.root / "saved-model")
        scope.mkdir()
        result = self.cli("verify", expected=2)
        self.assertIn("scope", result.stderr)

    def test_path_identity_missing_scope_can_be_created_but_not_redirected(self):
        self.cli()
        scope = self.target / "model"
        scope.mkdir()
        (scope / "new.py").write_text("# new authorized target file\n")
        self.cli("verify")
        scope.rename(self.root / "saved-model")
        outside = self.root / "outside-target"
        outside.mkdir()
        scope.symlink_to(outside, target_is_directory=True)
        result = self.cli("verify", expected=2)
        self.assertIn("scope", result.stderr)


if __name__ == "__main__":
    unittest.main()
