"""Unit checks for monotonic TARGET bridge reconciliation."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from goal.workflow.io import Blocked
from goal.workflow.target_jobs import TargetJobs


def row(status="running", *, cleaned=False, gpu=1, wall=1):
    return {"job_id": "job-1", "status": status, "cleaned": cleaned,
            "budget": {"gpu_seconds": gpu, "wall_seconds": wall}}


class TargetJobsTests(unittest.TestCase):
    def test_terminal_state_cannot_regress(self):
        job = {"job_id": "job-1", "status": "succeeded", "cleaned": True,
               "budget": {"gpu_seconds": 1, "wall_seconds": 1}}
        with self.assertRaisesRegex(Blocked, "regressed"):
            TargetJobs._merge(job, row())

    def test_cleanup_and_counter_cannot_regress(self):
        job = {"job_id": "job-1", "status": "running", "cleaned": True,
               "budget": {"gpu_seconds": 2, "wall_seconds": 2}}
        with self.assertRaisesRegex(Blocked, "revoked cleanup"):
            TargetJobs._merge(job, row(cleaned=False, gpu=3, wall=3))
        job["cleaned"] = False
        with self.assertRaisesRegex(Blocked, "lowered gpu_seconds"):
            TargetJobs._merge(job, row(gpu=1, wall=3))

    def test_omitted_wall_counter_preserves_high_water_mark(self):
        job = row(wall=10)
        partial = row(gpu=2)
        del partial["budget"]["wall_seconds"]
        TargetJobs._merge(job, partial)
        self.assertEqual(job["budget"]["wall_seconds"], 10)
        with self.assertRaisesRegex(Blocked, "lowered wall_seconds"):
            TargetJobs._merge(job, row(gpu=3, wall=2))

    def test_progressing_counters_merge(self):
        job = {"job_id": "job-1", "status": "running", "cleaned": False,
               "budget": {"gpu_seconds": 1, "wall_seconds": 1}}
        TargetJobs._merge(job, row("succeeded", cleaned=True, gpu=2, wall=3))
        self.assertEqual(job["status"], "succeeded")
        self.assertEqual(job["budget"], {"gpu_seconds": 2, "wall_seconds": 3})

    def test_only_remaining_allowances_are_replay_dynamic(self):
        first = {"key": "k", "budget": {"gpus": 1, "remaining_gpu_seconds": 9,
                                        "remaining_wall_seconds": 8}}
        replay = {"key": "k", "budget": {"gpus": 1, "remaining_gpu_seconds": 2,
                                         "remaining_wall_seconds": 1}}
        self.assertEqual(TargetJobs._static_request(first),
                         TargetJobs._static_request(replay))
        replay["key"] = "changed"
        self.assertNotEqual(TargetJobs._static_request(first),
                            TargetJobs._static_request(replay))

    def test_exact_gpu_cap_allows_collection_but_no_more_submission(self):
        with TemporaryDirectory() as frozen:
            root = Path(frozen).resolve()
            (root / "baseline").mkdir()
            (root / "baseline/summary.json").write_text('{"allocated_gpu_hours":0.0009}')
            (root / "task.yaml").write_text('{"budget":{"max_gpu_hours":0.0034,"max_wall_seconds":60}}')
            job = dict(side="target", submitted=True, **row(gpu=9))
            workflow = SimpleNamespace(b={"frozen": str(root)}, directory=root,
                                       state={"jobs": {"a": job}}, _remaining=lambda: 60)
            with patch("goal.workflow.target_jobs.verify_bridge"):
                jobs = TargetJobs(workflow)
            self.assertEqual(jobs._remaining()["gpu_seconds"], 0)
            with self.assertRaisesRegex(Blocked, "exhausted"):
                jobs._remaining(submitting=True)
            job["budget"]["gpu_seconds"] = 9.000000001
            with self.assertRaisesRegex(Blocked, "exceeded"):
                jobs._remaining()

    def test_authoritative_absence_recovers_only_unacknowledged_v2_submission(self):
        from goal.workflow.io import save, sha
        from task.schema import canonical
        from unittest.mock import Mock

        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            request = {"budget": {"remaining_gpu_seconds": 5, "remaining_wall_seconds": 30}}
            save(root / "request", request)
            for protocol, known in [("1", False), ("2", True), ("2", False)]:
                job = dict(submitted=True, request=str(root / "request"), evidence=str(root / "out"),
                           request_sha256=sha(canonical(request)))
                if known:
                    job["job_id"] = "job-1"
                workflow = Mock(directory=root)
                with patch("goal.workflow.target_jobs.verify_bridge", return_value={"protocol": protocol}):
                    jobs = TargetJobs(workflow)
                jobs._job = Mock(return_value=(job, {}))
                jobs._remaining = Mock(return_value={"gpu_seconds": 5, "wall_seconds": 10})
                jobs._bridge = Mock(side_effect=[
                    dict(result="absent", schema_version=protocol, key="k"),
                    dict(result="found", schema_version=protocol, key="k", **row("succeeded", cleaned=True)),
                ])
                jobs._bind = Mock()
                if protocol == "1" or known:
                    with self.assertRaisesRegex(Blocked, "lost a known"):
                        jobs._target({})
                    self.assertEqual(jobs._bridge.call_count, 1)
                else:
                    jobs._target({})
                    self.assertEqual([call.args[0] for call in jobs._bridge.call_args_list], ["query", "submit"])
                    jobs._bind.assert_called_once()
                    self.assertEqual(json.loads((root / "request").read_text()), request)

    def test_target_allowance_counts_frozen_base_and_failed_target(self):
        with TemporaryDirectory() as frozen:
            root = Path(frozen).resolve()
            (root / "baseline").mkdir()
            (root / "baseline" / "summary.json").write_text(json.dumps({"allocated_gpu_hours": 0.25}))
            (root / "task.yaml").write_text(json.dumps({"budget": {
                "max_gpu_hours": 0.5, "max_wall_seconds": 900,
            }}))
            state = {"jobs": {
                "failed": {"side": "target", "submitted": True, **row("failed", gpu=240, wall=240)},
                "not-submitted": {"side": "target", "submitted": False,
                                  "budget": {"gpu_seconds": 600}},
            }}
            workflow = SimpleNamespace(b={"frozen": str(root)}, directory=root, state=state, _remaining=lambda: 900)
            with patch("goal.workflow.target_jobs.verify_bridge"):
                jobs = TargetJobs(workflow)
            self.assertEqual(jobs._remaining(submitting=True)["gpu_seconds"], 660)
            observed = TargetJobs._row({"result": "found", "schema_version": "1", "key": "key",
                                        **row("failed", gpu=240.5, wall=240.5)})
            jobs._merge(state["jobs"]["failed"], observed)
            self.assertEqual(jobs._remaining(submitting=True)["gpu_seconds"], 659.5)


if __name__ == "__main__":
    unittest.main()
