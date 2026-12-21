"""CPU-only tests for evidence replay and delivery publication."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import xml.etree.ElementTree as ElementTree
from pathlib import Path

from scripts.delivery.errors import DeliveryError
from scripts.delivery.evidence import _task_contract, load_frozen, load_target
from scripts.delivery.io import canonical, digest, identity
from scripts.delivery.performance import StepRecorder
from scripts.delivery.service import export, replay
from scripts.delivery.snapshot import judge_snapshot_digest, task_fingerprint


ROOT = Path(__file__).resolve().parents[2]
NOW = "2026-12-14T00:00:00Z"
HEX_A = "a" * 64


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(value, bytes):
        path.write_bytes(value)
    else:
        path.write_bytes(_json_bytes(value))
    return identity(path.read_bytes())


def _metrics(values):
    return b"".join(
        (
            json.dumps(
                {
                    "step": step,
                    "rank": rank,
                    "metrics": {"total_loss": float(values[(step, rank)])},
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n"
        ).encode()
        for step in range(2)
        for rank in range(2)
    )


class DeliveryFixture:
    """Build one complete synthetic evidence chain without model code."""

    def __init__(self, root, *, valid_until=2_000_000_000, out_of_tolerance=False):
        self.root = Path(root)
        self.valid_until = valid_until
        self.bundle = self.root / "bundle"
        self.frozen = self.bundle / "formal" / "frozen"
        self.target = self.bundle / "formal" / "target"
        self.judge = self.bundle / "formal" / "judge"
        self.patch = self.bundle / "agent" / "candidate.patch"
        self.baseline = self.root / "baseline"
        self.snapshot = self.root / "candidate-snapshot"
        self.external = self.root / "external"
        self.base_values = {
            (0, 0): "0.100",
            (0, 1): "0.200",
            (1, 0): "0.300",
            (1, 1): "0.400",
        }
        delta = 0.1 if out_of_tolerance else 0.001
        self.target_values = {
            key: format(float(value) + delta, "f") for key, value in self.base_values.items()
        }

    def create(self):
        task = {
            "schema_version": "2",
            "task_id": "fixture-train",
            "scope": "train",
            "evidence_kind": "official_base",
            "required_checks": [
                "functional",
                "data",
                "numerics",
                "integrity",
                "final_contract",
            ],
            "training": {
                "world_size": 2,
                "steps": 2,
                "start_step": 0,
                "micro_batch_size": 1,
                "gradient_accumulation_steps": 1,
                "precision": "bf16",
                "sample_ids_by_rank": {
                    "0": ["sample-0", "sample-1"],
                    "1": ["sample-2", "sample-3"],
                },
                "seed": 7,
                "optimizer": "adamw",
                "scheduler": "cosine",
                "step_unit": "optimizer",
            },
            "metrics": {"total_loss": {"required": True}},
            "comparison": {
                "base_repetitions": 1,
                "target_repetitions": 1,
                "rule": {
                    "kind": "absolute_difference",
                    "metric": "total_loss",
                    "atol": 0.01,
                    "inclusive": False,
                },
            },
            "write_paths": ["src"],
            "base_paths": {"repo": "/base/repo"},
            "assets": {"repo": {"sha256": HEX_A, "size": 12}},
        }
        task_bytes = _json_bytes(task)
        goal = b"# Fixture goal\n"
        staged = _json_bytes({"schema_version": "1", "inputs": []})
        effective = {
            "training": task["training"],
            "assets": {name: value["sha256"] for name, value in task["assets"].items()},
        }
        sample_ids = task["training"]["sample_ids_by_rank"]
        artifacts = {
            "task.yaml": identity(task_bytes),
            "GOAL.md": identity(goal),
            "staged-inputs.json": identity(staged),
        }
        _write(self.frozen / "task.yaml", task_bytes)
        _write(self.frozen / "GOAL.md", goal)
        _write(self.frozen / "staged-inputs.json", staged)
        run = self.frozen / "baseline" / "run-001"
        artifacts["baseline/run-001/effective.json"] = _write(
            run / "effective.json", effective
        )
        artifacts["baseline/run-001/samples.json"] = _write(
            run / "samples.json", sample_ids
        )
        artifacts["baseline/run-001/metrics.jsonl"] = _write(
            run / "metrics.jsonl", _metrics(self.base_values)
        )
        artifacts["baseline/summary.json"] = _write(
            self.frozen / "baseline" / "summary.json",
            {
                "schema_version": "2",
                "evidence_kind": "official_base",
                "base_invocations": 1,
                "runs": [{"path": "run-001", "exit_code": 0, "wall_seconds": 1}],
            },
        )
        freeze = {
            "schema_version": "2",
            "task_id": task["task_id"],
            "scope": "train",
            "contract_digest": digest(task),
            "base_assets_digest": digest(
                {"base_paths": task["base_paths"], "assets": task["assets"]}
            ),
            "env_launch_digest": HEX_A,
            "tools": {},
            "workflow": {"digest": "b" * 64},
            "staged_inputs_digest": hashlib.sha256(staged).hexdigest(),
            "goal_digest": hashlib.sha256(goal).hexdigest(),
            "artifacts": artifacts,
        }
        freeze_bytes = _json_bytes(freeze)
        _write(self.frozen / "freeze.json", freeze_bytes)
        (self.frozen / "freeze.sha256").write_text(
            hashlib.sha256(freeze_bytes).hexdigest() + "\n", encoding="utf-8"
        )
        self.task = task
        self.freeze_digest = hashlib.sha256(freeze_bytes).hexdigest()
        self._create_patch()
        self._create_linkage_trees()
        self._create_target()
        self._create_judge()
        _write(
            self.bundle / "delivery-bundle.json",
            {
                "schema_version": "1",
                "frozen": "formal/frozen",
                "target": "formal/target",
                "judge_run": "formal/judge",
                "patch": "agent/candidate.patch",
            },
        )
        return self

    def _create_linkage_trees(self):
        baseline_readme = b"fixture baseline\n"
        _write(self.baseline / "README.md", baseline_readme)
        _write(self.snapshot / "README.md", baseline_readme)
        _write(self.snapshot / "src" / "module.py", b"value = 1\nother = 2\n")
        self.candidate_fingerprint = task_fingerprint(self.snapshot)
        self.snapshot_digest = judge_snapshot_digest(self.snapshot)

    def _create_target(self):
        collector = self.external / "collector.py"
        sandbox = self.external / "sandbox"
        collector_binding = _write(collector, b"# collector\n")
        sandbox_binding = _write(sandbox, b"# sandbox\n")
        visible = ["0", "1"]
        uuids = ["GPU-fixture-0", "GPU-fixture-1"]
        guard = {
            "status": "idle",
            "requested_devices": visible,
            "selected_uuids": uuids,
            "min_free_memory_mib": 40000,
            "selected_compute_apps": [],
            "selected_rows": [
                {
                    "uuid": item,
                    "memory_free_mib": 50000,
                    "utilization_gpu_percent": 0,
                }
                for item in uuids
            ],
        }
        guard_binding = _write(self.target / "gpu-guard.json", guard)
        artifacts = {}
        invocations = {}
        for check, names in {
            "functional": ("functional.json",),
            "data": ("data.json", "samples.json"),
            "numerics": ("effective.json", "samples.json", "metrics.jsonl"),
        }.items():
            folder = self.target / check / "run-001"
            for name in names:
                if name == "metrics.jsonl":
                    value = _metrics(self.target_values)
                elif name == "samples.json":
                    value = self.task["training"]["sample_ids_by_rank"]
                elif name == "effective.json":
                    value = {
                        "training": self.task["training"],
                        "assets": {
                            key: binding["sha256"]
                            for key, binding in self.task["assets"].items()
                        },
                    }
                else:
                    value = {"check": check, "status": "PASS"}
                artifacts[f"{check}/run-001/{name}"] = _write(folder / name, value)
            invocations[check] = {
                "run-001": _write(folder / "invocation.json", {"check": check})
            }
        record = {
            "schema_version": "1",
            "task_id": self.task["task_id"],
            "frozen": str(self.frozen.resolve()),
            "freeze_digest": self.freeze_digest,
            "contract_digest": digest(self.task),
            "candidate_id": "candidate-fixture",
            "candidate_fingerprint": self.candidate_fingerprint,
            "collector": {"path": str(collector.resolve()), "sha256": collector_binding["sha256"]},
            "sandbox": {"path": str(sandbox.resolve()), "sha256": sandbox_binding["sha256"]},
            "gpu": {
                "visible_devices": visible,
                "selected_uuids": uuids,
                "min_free_memory_mib": 40000,
            },
            "gpu_guard": {"path": "gpu-guard.json", **guard_binding},
            "repetitions": {
                "functional": 1,
                "data": 1,
                "numerics": 1,
            },
            "artifacts": artifacts,
            "invocations": invocations,
        }
        _write(self.target / "target-record.json", record)
        self.target_record = record
        self.metrics = self.target_values

    def _create_judge(self, *, legacy=False):
        record = {
            "schema_version": "1",
            "task_id": self.task["task_id"],
            "run_id": "fixture-judge",
            "mode": "official_target",
            "frozen": str(self.frozen.resolve()),
            "freeze_digest": self.freeze_digest,
            "judge_digest": "d" * 64,
            "workflow_digest": "e" * 64,
            "collector": {
                "sha256": self.target_record["collector"]["sha256"],
                "timeout_seconds": 60,
            },
            "expected": {
                key: "Fixture" + key for key in (
                    "registry",
                    "schema",
                    "dataset",
                    "model",
                    "trainer",
                    "builder",
                    "sampler",
                )
            },
            "target": {
                "path": str(self.target.resolve()),
                "record_sha256": hashlib.sha256(
                    (self.target / "target-record.json").read_bytes()
                ).hexdigest(),
                "candidate_id": self.target_record["candidate_id"],
                "candidate_fingerprint": self.target_record["candidate_fingerprint"],
            },
        }
        if not legacy:
            record["baseline_snapshot_digest"] = judge_snapshot_digest(self.baseline, normalize=True)
        run_binding = digest(record)
        candidate = {
            "candidate_id": self.target_record["candidate_id"],
            "snapshot_digest": self.snapshot_digest,
        }
        attempts = {
            check: {"attempt_id": "fixture-attempt", "valid_until": self.valid_until}
            for check in (
                "functional",
                "data",
                "numerics",
                "integrity",
                "final_contract",
            )
        }
        record["current_candidate"] = candidate
        record["attempts"] = attempts
        _write(self.judge / "run.json", record)

        env_launch = "1" * 64
        candidate_digest = digest({**candidate, "env_launch_digest": env_launch})
        common = {
            "schema_version": "1",
            "task_id": self.task["task_id"],
            "run_id": record["run_id"],
            "scope": "train",
            "freeze_digest": self.freeze_digest,
            "base_assets_digest": digest(
                {
                    "base_paths": self.task["base_paths"],
                    "assets": self.task["assets"],
                }
            ),
            "env_launch_digest": env_launch,
            "judge_digest": record["judge_digest"],
            "contract_digest": digest(self.task),
            "evidence_kind": "official_target",
            "candidate_id": candidate["candidate_id"],
            "candidate_digest": candidate_digest,
            "run_binding_digest": run_binding,
        }
        receipts = {}
        for check in ("functional", "data", "numerics", "integrity"):
            metrics = None
            if check == "numerics":
                metrics = {
                    "rule": self.task["comparison"]["rule"],
                    "base_repetitions": 1,
                    "target_repetitions": 1,
                    "step_rank_pairs": 4,
                    "max_absolute_difference": "1/1000",
                    "worst_step_rank": [0, 0],
                }
            body = {
                **common,
                "check_id": check,
                "attempt_id": "fixture-attempt",
                "valid_until": self.valid_until,
                "formal_acceptance": False,
                "status": "PASS",
                "reason": "fixture",
                "metrics": metrics,
                "artifacts": {},
                "checks": {},
                "job_ids": [],
            }
            path = self.judge / "receipts" / candidate["candidate_id"] / check / (
                "fixture-attempt/receipt.json"
            )
            _write(path, {"body": body, "body_sha256": digest(body)})
            receipts[check] = {
                "relative": path.relative_to(self.judge).as_posix(),
                "body_sha256": digest(body),
            }
        final_body = {
            **common,
            "check_id": "final_contract",
            "attempt_id": "fixture-attempt",
            "valid_until": self.valid_until,
            "formal_acceptance": True,
            "status": "PASS",
            "reason": "fixture",
            "metrics": None,
            "artifacts": {},
            "checks": {
                check: {
                    "path": receipts[check]["relative"],
                    "body_sha256": receipts[check]["body_sha256"],
                    "attempt_id": "fixture-attempt",
                    "status": "PASS",
                }
                for check in receipts
            },
            "job_ids": [],
        }
        final_path = self.judge / "receipts" / candidate["candidate_id"] / (
            "final_contract/fixture-attempt/receipt.json"
        )
        _write(
            final_path,
            {"body": final_body, "body_sha256": digest(final_body)},
        )

    def _create_patch(self):
        self.patch.parent.mkdir(parents=True, exist_ok=True)
        self.patch.write_bytes(
            b"diff --git a/src/module.py b/src/module.py\n"
            b"new file mode 100644\n"
            b"index 0000000..1111111\n"
            b"--- /dev/null\n"
            b"+++ b/src/module.py\n"
            b"@@ -0,0 +1,2 @@\n"
            b"+value = 1\n"
            b"+other = 2\n"
        )

    def tree_hashes(self):
        return {
            path.relative_to(self.bundle).as_posix(): hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
            for path in sorted(self.bundle.rglob("*"))
            if path.is_file()
        }


class DeliveryReplayTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def fixture(self, **kwargs):
        return DeliveryFixture(self.root, **kwargs).create()

    def output(self, name="delivery"):
        return self.root / name

    def test_replay_recognizes_only_the_declared_launcher_protocol(self):
        fixture = self.fixture()
        frozen = load_frozen(fixture.frozen)
        path = fixture.target / "target-record.json"
        record = json.loads(path.read_bytes())
        record["sandbox"]["protocol"] = "launcher-v1"
        _write(path, record)
        with self.assertRaisesRegex(DeliveryError, "launcher mismatch"):
            load_target(fixture.target, frozen)
        for check, runs in record["invocations"].items():
            argv = [record["sandbox"]["path"], "--protocol", "launcher-v1",
                    "--python", "/python", "--collector", record["collector"]["path"],
                    "--snapshot", "/snapshot", "--contract", "/task", "--output-dir", "/out",
                    "--gpu", "0", "GPU-fixture-0", "--gpu", "1", "GPU-fixture-1",
                    "--check-id", check, "--attempt-id", "t-1", "--repetition", "1"]
            invocation = {"argv": argv, "exit_code": 0, "error": None}
            runs["run-001"] = _write(fixture.target / check / "run-001/invocation.json", invocation)
        _write(path, record)
        self.assertEqual(load_target(fixture.target, frozen).record["sandbox"], record["sandbox"])
        del record["sandbox"]["protocol"]
        _write(path, record)
        with self.assertRaisesRegex(DeliveryError, "launcher mismatch"):
            load_target(fixture.target, frozen)
        record["sandbox"]["protocol"] = "launcher-v1"
        for invalid in (dict(invocation, exit_code=False), dict(invocation, error="failed"),
                        dict(invocation, argv=argv[:3]),
                        dict(invocation, argv=[arg if arg != "GPU-fixture-0" else "GPU-wrong" for arg in argv])):
            with self.subTest(invocation=invalid):
                runs["run-001"] = _write(fixture.target / check / "run-001/invocation.json", invalid)
                _write(path, record)
                with self.assertRaisesRegex(DeliveryError, "launcher mismatch"):
                    load_target(fixture.target, frozen)
        record["sandbox"]["protocol"] = "unknown"
        _write(path, record)
        with self.assertRaisesRegex(DeliveryError, "GPU sandbox protocol"):
            load_target(fixture.target, frozen)

    def test_replay_publishes_contract_and_manifest_but_remains_blocked(self):
        fixture = self.fixture()
        before = fixture.tree_hashes()
        output = self.output()
        result = replay(fixture.bundle, output, now=NOW)

        self.assertEqual("PUBLISHED", result["publication"])
        self.assertEqual("BLOCKED", result["status"])
        self.assertEqual("PASS", result["historical_acceptance"]["status"])
        self.assertEqual("NOT_PROVEN", result["current_acceptance"]["status"])
        self.assertEqual(before, fixture.tree_hashes())
        expected = {
            "changes.md",
            "code/adaptation.patch",
            "evidence/manifest.json",
            "pr-description.md",
            "report/adaptation-report.json",
            "report/adaptation-report.md",
            "report/loss-comparison.csv",
            "report/loss-comparison.svg",
        }
        actual = {
            path.relative_to(output).as_posix()
            for path in output.rglob("*")
            if path.is_file()
        }
        self.assertEqual(expected, actual)

        manifest = json.loads((output / "evidence/manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(digest(manifest["sources"]), manifest["source_set_sha256"])
        self.assertEqual(digest(manifest["artifacts"]), manifest["artifact_set_sha256"])
        for row in manifest["artifacts"]:
            data = (output / row["path"]).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), row["sha256"])
            self.assertEqual(len(data), row["size"])
        for row in manifest["sources"]:
            label = row["path"]
            source = label.removeprefix("bundle/")
            data = (fixture.bundle / source).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), row["sha256"])

        payload = json.loads(
            (output / "report/adaptation-report.json").read_text(encoding="utf-8")
        )
        self.assertTrue(payload["comparison"]["passed"])
        self.assertEqual(4, payload["comparison"]["pairs"])
        self.assertEqual("1/1000", payload["comparison"]["max_absolute_difference"])
        codes = {row["code"] for row in payload["blockers"]}
        self.assertIn("candidate_snapshot_unavailable", codes)
        self.assertIn("patch_linkage_not_proven", codes)
        self.assertNotIn("judge_external_source_unavailable", codes)
        with (output / "report/loss-comparison.csv").open(newline="", encoding="utf-8") as stream:
            self.assertEqual(4, len(list(csv.DictReader(stream))))
        ElementTree.parse(output / "report/loss-comparison.svg")
        description = (output / "pr-description.md").read_text(encoding="utf-8")
        self.assertTrue(description.startswith("# feat(candidate):"))
        self.assertIn("src/module.py", description)
        self.assertNotIn("./scripts/test.sh core", description)
        self.assertLessEqual(len(description.splitlines()), 40)
        self.assertIn("未找到完整、可配对的性能记录", description)
        self.assertEqual(payload["performance"]["status"], "NOT_RUN")
        self.assertIn("最大绝对差 0.001", description)
        changes = (output / "changes.md").read_text(encoding="utf-8")
        self.assertIn("src/module.py", changes)
        self.assertIn("abs(TARGET.total_loss - BASE.total_loss) < 0.01", changes)
        self.assertNotIn("./scripts/test.sh core", changes)
        report = (output / "report/adaptation-report.md").read_text(encoding="utf-8")
        self.assertEqual([line for line in report.splitlines() if line.startswith("## ")],
                         ["## 1. 参考资料", "## 2. 适配详情", "## 3. 对比测试"])
        self.assertIn("| Step | Rank | 参考代码库 | LoongForge | 绝对差 |", report)
        self.assertIn("4/4 个位置通过", report)
        self.assertNotIn("Contract SHA-256", report)
        self.assertNotIn("/base/repo", report)
        self.assertIn("缺少逐项适配说明", report)

    def test_log_observations_are_normalized_and_do_not_claim_steady_state(self):
        fixture = self.fixture()
        base = fixture.frozen / "baseline/run-001/stderr.log"
        target = fixture.target / "numerics/run-001/train.log"
        base.write_text("Step[1/2] eta: 0, time: 2.000, speed: 1.000, cpu_mem: 10 GB\n"
                        "Step[2/2] time: 0.500, speed: 4.000\n"
                        "Pipeline profile window_step[1-2] step_total: 9.0s/step")
        log = "".join(
            f"iteration {i}/ 2 | consumed samples: {2*i} | elapsed time per iteration (ms): {ms} | "
            f"throughput (samples/sec/per_device): {rate} | global batch size: 2 |\n"
            for i, ms, rate in [(1, "1000.0", "1.000"), (2, "400.0", "2.500")]
        )
        target.write_text(log)
        replay(fixture.bundle, self.output(), now=NOW)
        report = (self.output() / "report/adaptation-report.md").read_text()
        self.assertIn("| 1 | 1 | 0.5000 | 0.4000 | -20.00% | 4.000 | 5.000 |", report)
        self.assertIn("无法据此判断稳态性能", report)
        self.assertNotIn("未找到完整、可配对的性能记录", report)
        payload = json.loads((self.output() / "report/adaptation-report.json").read_text())
        self.assertEqual(payload["performance"]["status"], "NOT_RUN")
        self.assertEqual(payload["log_timing"]["runs"][0]["target"]["sha256"],
                         hashlib.sha256(target.read_bytes()).hexdigest())
        self.assertTrue(any(s["path"].endswith("/train.log") for s in payload["sources"]))
        for index, invalid in enumerate((log + log, log.splitlines()[0],
                                         log.replace("size: 2", "size: 1"),
                                         log.replace("2.500", "5.000"), "")):
            target.write_text(invalid)
            path = self.output(f"invalid-{index}")
            replay(fixture.bundle, path, now=NOW)
            self.assertIsNone(json.loads((path / "report/adaptation-report.json").read_text())["log_timing"])

    def test_agent_work_log_changes_are_read_only_from_verified_snapshot(self):
        fixture = self.fixture()
        row = {"source": "source@abc", "target": "src/module.py",
               "component": "训练入口", "change": "沿用原始优化器。"}
        note = "agent notes\n```adaptation-changes\n" + json.dumps([row]) + "\n```\n"
        (fixture.snapshot / "WORK_LOG.md").write_text(note)
        fixture.candidate_fingerprint = task_fingerprint(fixture.snapshot)
        fixture.snapshot_digest = judge_snapshot_digest(fixture.snapshot)
        fixture._create_target()
        fixture._create_judge()
        replay(fixture.bundle, self.output(), snapshot=fixture.snapshot, now=NOW)
        report = (self.output() / "report/adaptation-report.md").read_text()
        self.assertIn("### 训练入口", report)
        self.assertIn("沿用原始优化器。", report)
        self.assertNotIn("agent notes", report)
        self.assertNotIn("缺少逐项适配说明", report)
        (fixture.snapshot / "WORK_LOG.md").write_text("changed")
        with self.assertRaisesRegex(DeliveryError, "fingerprint"):
            replay(fixture.bundle, self.output("tampered"), snapshot=fixture.snapshot, now=NOW)

    def test_step_recorder_omits_failed_steps(self):
        events = []
        recorder = StepRecorder(lambda: events.append("sync"), lambda: events.append("reset"), lambda: 77)
        with mock.patch("scripts.delivery.performance.perf_counter_ns", side_effect=[5, 12, 13]):
            with recorder.step():
                events.append("update")
            with self.assertRaises(RuntimeError), recorder.step():
                raise RuntimeError("failed step")
        self.assertEqual(recorder.samples, [{"ns": 7, "peak_bytes": 77}])
        self.assertEqual(events[:4], ["sync", "reset", "update", "sync"])

    def test_paired_performance_is_advisory_and_bound_to_candidate(self):
        fixture = self.fixture()
        replay(fixture.bundle, self.output("first"), now=NOW)
        original = json.loads((self.output("first") / "report/adaptation-report.json").read_text())
        perf = {key: original["evidence"][key] for key in ("candidate_id", "contract_digest")}
        spec = dict(hardware="test", parallelism="fsdp", sample_plan_sha256=HEX_A,
                    precision="bf16", seed=7, global_batch=2, world_size=2,
                    warmup_steps=1, measured_steps=2)
        for side, scale in (("base", 1), ("target", 2)):
            ranks = {
                str(rank): [
                    {"ns": 9999999999, "peak_bytes": 99 * 2**30},
                    {"ns": 1000000 * scale * (rank + 1), "peak_bytes": 2**30},
                    {"ns": 4000000 * scale, "peak_bytes": (rank + 1) * 2**30},
                ] for rank in range(2)
            }
            perf[side] = {"workload": dict(spec), "runs": [ranks]}
        metadata = self.root / "perf.json"
        row = {"source": "native@deadbee/train.py", "target": "src/module.py", "change": "复用训练器"}
        value = {"schema_version": "1", "performance": perf,
                 "migration": {"changes": [row], "notes": ["一", "二", "三", "四", "五"]}}
        _write(metadata, value)
        replay(fixture.bundle, self.output(), metadata=metadata, now=NOW)
        payload = json.loads((self.output() / "report/adaptation-report.json").read_text())
        self.assertEqual(original["status"], payload["status"])
        metrics = payload["performance"]["metrics"]
        self.assertEqual(metrics["samples_s"]["delta_pct"], -50)
        self.assertEqual(metrics["p50_ms"]["base"], 3)
        self.assertEqual(metrics["p95_ms"]["target"], 8)
        self.assertEqual(metrics["peak_gib"]["base"], 2)
        for name in ("changes.md", "report/adaptation-report.md", "pr-description.md"):
            doc = (self.output() / name).read_text()
            for label in ("native@deadbee/train.py", "复用训练器", "-50.00%"):
                self.assertIn(label, doc)
        self.assertLessEqual(len(doc.splitlines()), 40)
        for key, bad in (("hardware", "different"), ("global_batch", 4), ("measured_steps", 3)):
            perf["target"]["workload"][key] = bad
            _write(metadata, value)
            with self.assertRaises(DeliveryError):
                replay(fixture.bundle, self.output("bad"), metadata=metadata, now=NOW)
            perf["target"]["workload"][key] = spec[key]
        for field, key, bad in (
            (perf, "candidate_id", "other"), (perf, "contract_digest", HEX_A),
            (perf["base"]["workload"], "measured_steps", 2**64),
            (perf["target"]["runs"][0], "1", []),
            (perf["target"]["runs"][0]["0"][1], "ns", 0),
            (row, "target", "src/absent.py"),
        ):
            old, field[key] = field[key], bad
            _write(metadata, value)
            with self.assertRaises(DeliveryError):
                replay(fixture.bundle, self.output("bad"), metadata=metadata, now=NOW)
            field[key] = old

    def test_metadata_pass_claims_do_not_establish_readiness(self):
        fixture = self.fixture()
        metadata = self.root / "metadata.json"
        _write(
            metadata,
            {
                "schema_version": "1",
                "verification": {
                    "tests": [
                        {
                            "name": "claimed test",
                            "command": "true",
                            "status": "PASS",
                        }
                    ]
                },
            },
        )
        result = replay(fixture.bundle, self.output(), metadata=metadata, now=NOW)
        self.assertEqual("BLOCKED", result["status"])
        payload = json.loads(
            (self.output() / "report/adaptation-report.json").read_text(encoding="utf-8")
        )
        self.assertFalse(payload["status"]["ready"])
        self.assertFalse(
            any(
                row["code"] == "verification_not_passed"
                for row in payload["blockers"]
            )
        )

    def test_export_is_equivalent_to_discovery_replay(self):
        fixture = self.fixture()
        replay_result = replay(fixture.bundle, self.output("replay"), now=NOW)
        export_result = export(
            fixture.frozen,
            fixture.target,
            fixture.judge,
            fixture.patch,
            self.output("export"),
            now=NOW,
        )
        self.assertEqual(replay_result["status"], export_result["status"])
        replay_payload = json.loads(
            (self.output("replay") / "report/adaptation-report.json").read_text(
                encoding="utf-8"
            )
        )
        export_payload = json.loads(
            (self.output("export") / "report/adaptation-report.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(replay_payload["comparison"], export_payload["comparison"])
        self.assertEqual(replay_payload["evidence"], export_payload["evidence"])
        self.assertEqual(replay_payload["patch"], export_payload["patch"])
        self.assertEqual(replay_payload["delivery_id"], export_payload["delivery_id"])

    def test_export_with_verified_base_patch_snapshot_linkage_is_ready(self):
        fixture = self.fixture()
        result = export(
            fixture.frozen,
            fixture.target,
            fixture.judge,
            fixture.patch,
            self.output(),
            baseline=fixture.baseline,
            snapshot=fixture.snapshot,
            now=NOW,
        )
        self.assertEqual("READY", result["status"])
        payload = json.loads(
            (self.output() / "report/adaptation-report.json").read_text(encoding="utf-8")
        )
        self.assertEqual("PASS", payload["status"]["patch_linkage"]["status"])
        self.assertNotIn(
            "patch_linkage_not_proven",
            {row["code"] for row in payload["blockers"]},
        )

    def test_reject_alternate_start_even_when_partial_patch_reaches_candidate(self):
        fixture = self.fixture()
        (fixture.baseline / "src").mkdir()
        (fixture.baseline / "src/module.py").write_text("value = 1\n")
        fixture.patch.write_text("diff --git a/src/module.py b/src/module.py\n"
                                 "--- a/src/module.py\n+++ b/src/module.py\n"
                                 "@@ -1 +1,2 @@\n value = 1\n+other = 2\n")
        self.assert_blocked_linkage(fixture, "initial workspace")

    def test_executable_drift_blocks_delivery(self):
        fixture = self.fixture()
        fixture.patch.write_bytes(fixture.patch.read_bytes().replace(b"100644", b"100755"))
        self.assert_blocked_linkage(fixture, "可执行位")

    def test_unbound_historical_baseline_cannot_prove_linkage(self):
        fixture = self.fixture()
        fixture._create_judge(legacy=True)
        self.assert_blocked_linkage(fixture, "baseline_snapshot_digest")

    def assert_blocked_linkage(self, fixture, reason):
        result = export(fixture.frozen, fixture.target, fixture.judge, fixture.patch,
                        self.output(), baseline=fixture.baseline, snapshot=fixture.snapshot, now=NOW)
        self.assertEqual(result["status"], "BLOCKED")
        payload = json.loads((self.output() / "report/adaptation-report.json").read_text())
        self.assertIn(reason, payload["status"]["patch_linkage"]["basis"])

    def test_count_samples_over_all_micro_batches(self):
        task = self.fixture().task
        training = task["training"]
        training.update(micro_batch_size=2, gradient_accumulation_steps=3)
        for ids in training["sample_ids_by_rank"].values():
            ids *= 6
        self.assertEqual(len(_task_contract(task)["expected_pairs"]), 4)
        training["sample_ids_by_rank"]["1"].pop()
        with self.assertRaisesRegex(DeliveryError, "12 ordered"):
            _task_contract(task)

    def test_baseline_patch_snapshot_mismatch_remains_blocked(self):
        fixture = self.fixture()
        different_baseline = self.root / "different-baseline"
        shutil.copytree(fixture.baseline, different_baseline)
        (different_baseline / "README.md").write_bytes(b"different baseline\n")
        result = export(
            fixture.frozen,
            fixture.target,
            fixture.judge,
            fixture.patch,
            self.output(),
            baseline=different_baseline,
            snapshot=fixture.snapshot,
            now=NOW,
        )
        self.assertEqual("BLOCKED", result["status"])
        payload = json.loads(
            (self.output() / "report/adaptation-report.json").read_text(encoding="utf-8")
        )
        self.assertEqual("NOT_PROVEN", payload["status"]["patch_linkage"]["status"])
        self.assertIn("initial workspace", payload["status"]["patch_linkage"]["basis"])
        self.assertIn(
            "patch_linkage_not_proven",
            {row["code"] for row in payload["blockers"]},
        )

    def test_baseline_symlink_is_a_linkage_blocker(self):
        fixture = self.fixture()
        (fixture.baseline / "linked-readme").symlink_to("README.md")
        result = export(
            fixture.frozen,
            fixture.target,
            fixture.judge,
            fixture.patch,
            self.output(),
            baseline=fixture.baseline,
            snapshot=fixture.snapshot,
            now=NOW,
        )
        self.assertEqual("BLOCKED", result["status"])
        payload = json.loads(
            (self.output() / "report/adaptation-report.json").read_text(encoding="utf-8")
        )
        self.assertEqual("NOT_PROVEN", payload["status"]["patch_linkage"]["status"])
        messages = "\n".join(row["message"] for row in payload["blockers"])
        self.assertIn("symlink", messages)

    def test_svg_escapes_metadata_title_and_description(self):
        fixture = self.fixture()
        metadata = self.root / "metadata.json"
        _write(
            metadata,
            {
                "schema_version": "1",
                "title": '<unsafe & "title">',
                "summary": "escaped metadata",
            },
        )
        export(
            fixture.frozen,
            fixture.target,
            fixture.judge,
            fixture.patch,
            self.output(),
            metadata=metadata,
            baseline=fixture.baseline,
            snapshot=fixture.snapshot,
            now=NOW,
        )
        svg = (self.output() / "report/loss-comparison.svg").read_text(encoding="utf-8")
        self.assertIn('&lt;unsafe &amp; "title"&gt;', svg)
        ElementTree.parse(self.output() / "report/loss-comparison.svg")

    def test_existing_output_is_rejected_without_replacing_it(self):
        fixture = self.fixture()
        output = self.output()
        output.mkdir()
        marker = output / "keep"
        marker.write_text("keep", encoding="utf-8")
        with self.assertRaisesRegex(DeliveryError, "output already exists"):
            replay(fixture.bundle, output, now=NOW)
        self.assertEqual("keep", marker.read_text(encoding="utf-8"))
        self.assertEqual({"keep"}, {item.name for item in output.iterdir()})

    def test_output_inside_input_bundle_is_rejected(self):
        fixture = self.fixture()
        output = fixture.bundle / "generated"
        with self.assertRaisesRegex(DeliveryError, "outside evidence sources"):
            replay(fixture.bundle, output, now=NOW)
        self.assertFalse(output.exists())

    def test_tampered_frozen_artifact_is_rejected(self):
        fixture = self.fixture()
        (fixture.frozen / "GOAL.md").write_bytes(b"changed\n")
        with self.assertRaisesRegex(DeliveryError, "frozen artifact digest changed"):
            replay(fixture.bundle, self.output(), now=NOW)
        self.assertFalse(self.output().exists())

    def test_missing_required_artifact_is_rejected(self):
        fixture = self.fixture()
        (fixture.frozen / "baseline/run-001/metrics.jsonl").unlink()
        with self.assertRaisesRegex(DeliveryError, "missing evidence file"):
            replay(fixture.bundle, self.output(), now=NOW)
        self.assertFalse(self.output().exists())

    def test_mismatched_identity_is_rejected(self):
        fixture = self.fixture()
        record = dict(fixture.target_record)
        record["freeze_digest"] = "0" * 64
        _write(fixture.target / "target-record.json", record)
        with self.assertRaisesRegex(DeliveryError, "TARGET freeze digest mismatch"):
            replay(fixture.bundle, self.output(), now=NOW)
        self.assertFalse(self.output().exists())

    def test_tampered_receipt_body_is_rejected(self):
        fixture = self.fixture()
        path = (
            fixture.judge
            / "receipts/candidate-fixture/functional/fixture-attempt/receipt.json"
        )
        envelope = json.loads(path.read_text(encoding="utf-8"))
        envelope["body"]["status"] = "FAIL"
        _write(path, envelope)
        with self.assertRaisesRegex(DeliveryError, "receipt body digest mismatch"):
            replay(fixture.bundle, self.output(), now=NOW)
        self.assertFalse(self.output().exists())

    def test_missing_step_rank_is_rejected(self):
        fixture = self.fixture()
        path = fixture.frozen / "baseline/run-001/metrics.jsonl"
        path.write_bytes(b"\n".join(path.read_bytes().splitlines()[:-1]) + b"\n")
        with self.assertRaises(DeliveryError):
            replay(fixture.bundle, self.output(), now=NOW)

    def test_numeric_outside_tolerance_is_rejected(self):
        fixture = self.fixture(out_of_tolerance=True)
        with self.assertRaisesRegex(DeliveryError, "strict numeric comparison failed"):
            replay(fixture.bundle, self.output(), now=NOW)

    def test_expired_attempts_publish_blocked_not_ready(self):
        fixture = self.fixture(valid_until=1)
        result = replay(fixture.bundle, self.output(), now=NOW)
        self.assertEqual("PUBLISHED", result["publication"])
        self.assertEqual("BLOCKED", result["status"])
        payload = json.loads(
            (self.output() / "report/adaptation-report.json").read_text(encoding="utf-8")
        )
        self.assertEqual("EXPIRED", payload["status"]["freshness"]["status"])
        self.assertIn(
            "receipt_attempt_expired",
            {row["code"] for row in payload["blockers"]},
        )

    def test_patch_absolute_path_is_a_blocker(self):
        fixture = self.fixture()
        fixture.patch.write_bytes(
            b"diff --git a/src/config.py b/src/config.py\n"
            b"--- /dev/null\n"
            b"+++ b/src/config.py\n"
            b"@@ -0,0 +1 @@\n"
            b"+path = '/tmp/insecure'\n"
        )
        result = replay(fixture.bundle, self.output(), now=NOW)
        self.assertEqual("BLOCKED", result["status"])
        self.assertTrue(
            any("machine-specific absolute path" in row["message"] for row in result["blockers"])
        )

    def test_patch_secret_is_a_blocker_without_echoing_the_value(self):
        fixture = self.fixture()
        secret = "correct-horse-battery-staple"
        fixture.patch.write_bytes(
            b"diff --git a/src/config.py b/src/config.py\n"
            b"--- /dev/null\n"
            b"+++ b/src/config.py\n"
            b"@@ -0,0 +1 @@\n"
            + f"+api_key = \"{secret}\"\n".encode()
        )
        result = replay(fixture.bundle, self.output(), now=NOW)
        self.assertEqual("BLOCKED", result["status"])
        messages = "\n".join(row["message"] for row in result["blockers"])
        self.assertIn("secret scan", messages)
        self.assertNotIn(secret, messages)

    def test_patch_outside_write_paths_is_a_blocker(self):
        fixture = self.fixture()
        fixture.patch.write_bytes(
            b"diff --git a/elsewhere/file.py b/elsewhere/file.py\n"
            b"--- /dev/null\n"
            b"+++ b/elsewhere/file.py\n"
            b"@@ -0,0 +1 @@\n"
            b"+value = 1\n"
        )
        result = replay(fixture.bundle, self.output(), now=NOW)
        self.assertEqual("BLOCKED", result["status"])
        self.assertTrue(
            any("outside frozen write_paths" in row["message"] for row in result["blockers"])
        )

    def test_cli_exit_distinguishes_publication_from_readiness(self):
        fixture = self.fixture()
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.delivery",
                "replay",
                "--bundle",
                str(fixture.bundle),
                "--output",
                str(self.output()),
                "--now",
                NOW,
            ],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(0, completed.returncode, completed.stderr)
        result = json.loads(completed.stdout)
        self.assertEqual("PUBLISHED", result["publication"])
        self.assertEqual("BLOCKED", result["status"])
        self.assertTrue((self.output() / "evidence/manifest.json").is_file())


if __name__ == "__main__":
    unittest.main()
