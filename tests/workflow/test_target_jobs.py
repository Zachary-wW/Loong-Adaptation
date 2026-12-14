"""Unit checks for monotonic TARGET bridge reconciliation."""

import unittest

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


if __name__ == "__main__":
    unittest.main()
