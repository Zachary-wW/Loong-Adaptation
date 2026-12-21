"""Focused adapter checks that do not claim Linux provisioning readiness."""

import io
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from task import TaskError
from task.schema import canonical
from goal.workflow.transfer import receive_snapshot
from goal.workflow.provisioning import target_bridge
from goal.workflow.provisioning.target_bridge import (
    _check_live,
    _deadline,
    _reconcile,
    _supervise,
    _executable,
    _saved_request,
    _submit,
)


class TargetBridgeAdapterTests(unittest.TestCase):
    def test_stdio_request_uses_only_local_destinations(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw).resolve()
            key = "a" * 64
            collector = root / "collector.py"
            collector.touch()
            request = dict(schema_version="1", key=key, task_id="t", run_id="run", attempt_id="a",
                           frozen=str(root), freeze_digest="f", provisioning_digest="d",
                           candidate=dict(id="c", path="/private/judge", snapshot_digest="s", fingerprint="f"),
                           collector=dict(path=str(collector), sha256="c", timeout_seconds=10),
                           expected=dict(model="Test"), repetitions=dict(functional=1, data=1, numerics=1),
                           evidence="/private/judge/output",
                           budget=dict(gpus=1, remaining_gpu_seconds=10, remaining_wall_seconds=10,
                                       max_gpu_hours=1, max_wall_seconds=30, deadline_unix=100))
            template = dict(provisioning_digest="d", evidence_root=root / "out",
                            allowed_roots={k: [root] for k in ("candidate", "frozen", "collector")},
                            gpu=dict(visible_devices=["0"], selected_uuids=["GPU-0"]))
            with patch.object(sys, "stdin") as source:
                source.buffer = io.BytesIO(canonical(request))
                value = target_bridge._request("-", template, root)
                self.assertEqual(value["candidate"]["path"], str(root / key / "snapshot"))
                self.assertEqual(value["evidence"], str(root / "out" / key))
                source.buffer = io.BytesIO(canonical({**request, "provisioning_digest": "changed"}))
                with self.assertRaisesRegex(TaskError, "provisioning digest"):
                    target_bridge._request("-", template, root)

    def test_reject_untrusted_snapshot_paths_and_digest(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw).resolve()
            with self.assertRaisesRegex(TaskError, "unsafe snapshot path"):
                receive_snapshot(io.BytesIO(canonical(["../escape", 0o400, 0])), root / "bad", "f")
            self.assertFalse((root / "escape").exists())
            with self.assertRaisesRegex(TaskError, "snapshot digest mismatch"):
                receive_snapshot(io.BytesIO(canonical(["file", 0o400, 1]) + b"xnull\n"), root / "copy", "f")

    def test_lost_supervisor_identity_never_attests_cleanup(self):
        for pid, ticks in ((None, None), (42, None), (42, "")):
            state = {"status": "running", "pid": pid, "start_ticks": ticks}
            _reconcile(state, {})
            self.assertEqual(state["status"], "failed")
            self.assertFalse(state["cleaned"])

    def test_deadline_includes_gpu_wall_and_absolute_cutoff(self):
        limits = dict(gpus=4, remaining_gpu_seconds=6, remaining_wall_seconds=5,
                      max_gpu_hours=1, max_wall_seconds=30, deadline_unix=120)
        self.assertEqual(_deadline(100, limits), 101.5)
        limits.update(remaining_gpu_seconds=120)
        self.assertEqual(_deadline(100, limits), 105)
        limits.update(deadline_unix=102)
        self.assertEqual(_deadline(100, limits), 102)

    def test_supervisor_stops_task_without_query(self):
        with tempfile.TemporaryDirectory() as raw:
            job = Path(raw).resolve()
            code = ("import os,sys,time;from pathlib import Path;"
                    "Path(sys.argv[1]).write_text(str(os.getpid()));time.sleep(15)")
            _supervise(job, [sys.executable, "-c", code, str(job / "pid")], time.time() + 0.6)
            result = json.loads((job / "completion.json").read_text())
            self.assertEqual(result["status"], "failed")
            self.assertFalse(result["cleaned"])
            with self.assertRaises(ProcessLookupError):
                os.kill(int((job / "pid").read_text()), 0)

    def test_reply_preserves_v1_whole_wall_billing_and_v2_precision(self):
        state = dict(key="k", job_id="j", status="succeeded", cleaned=True, gpus=2,
                     budget={"wall_seconds": 0.5, "gpu_seconds": 1.0})
        legacy = target_bridge._reply(dict(state, schema_version="1"))
        self.assertEqual(legacy["budget"], {"wall_seconds": 1, "gpu_seconds": 2})
        self.assertTrue(all(type(x) is int for x in legacy["budget"].values()))
        current = target_bridge._reply(dict(state, schema_version="2"))
        self.assertEqual(current["schema_version"], "2")
        self.assertEqual(current["budget"], state["budget"])

    def test_completion_time_is_independent_of_query_delay(self):
        with tempfile.TemporaryDirectory() as raw:
            job = Path(raw).resolve()
            (job / "target-record.json").write_text("{}")
            _supervise(job, [sys.executable, "-c", "pass"], time.time() + 10)
            end = json.loads((job / "completion.json").read_text())["finished_unix"]
            state = dict(status="running", pid=50, start_ticks="1", started_unix=end-0.5,
                         completion=str(job / "completion.json"), gpus=2, budget={"wall_seconds": 0})
            budget = dict(gpus=2, remaining_gpu_seconds=10, remaining_wall_seconds=10,
                          max_gpu_hours=1, max_wall_seconds=30, deadline_unix=end+1)
            _reconcile(state, dict(budget=budget, evidence=str(job)))
            self.assertEqual(state["status"], "succeeded")
            self.assertTrue(state["cleaned"])
            self.assertEqual(state["budget"], {"gpu_seconds": 1, "wall_seconds": 0.5})

    def test_venv_executable_keeps_lexical_symlink(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw).resolve()
            target = root / "python"
            target.write_text("")
            target.chmod(0o700)
            venv = root / "venv/bin"
            venv.mkdir(parents=True)
            link = venv / "python"
            link.symlink_to(target)
            self.assertEqual(_executable(str(link), "python"), link)

    def test_saved_request_must_match_exactly(self):
        with tempfile.TemporaryDirectory() as raw:
            job = Path(raw).resolve()
            request = {"budget": {"remaining_gpu_seconds": 1}}
            (job / "request.json").write_text('{"budget":{"remaining_gpu_seconds":2}}')
            with self.assertRaisesRegex(TaskError, "saved request changed"):
                _saved_request(job, request)

    def test_retired_launcher_blocks_only_new_submissions(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw).resolve()
            template_path = root / "template.json"
            sandbox = dict(path=str(root / "retired"), sha256="0" * 64, protocol="launcher-v1")
            template_path.write_bytes(canonical(dict(
                schema_version="1", isolation=target_bridge.ISOLATION, repository=str(root),
                python=sys.executable, env={}, sandbox=sandbox, evidence_root=str(root),
                allowed_roots={k: [str(root)] for k in ("candidate", "frozen", "collector")},
                provisioning=str(template_path),
                gpu=dict(visible_devices=["0"], selected_uuids=["GPU-0"], min_free_memory_mib=1))))
            with patch.object(target_bridge, "load_manifest"), patch.object(target_bridge, "check_readiness"):
                template = target_bridge._template(str(template_path))
            request = dict(key="a" * 64, evidence=str(root / "out"),
                           budget=dict(deadline_unix=time.time() + 10, remaining_wall_seconds=10,
                                       remaining_gpu_seconds=10))
            with self.assertRaisesRegex(TaskError, "missing GPU sandbox"):
                _submit(request, template, root)
            job = root / request["key"]
            self.assertFalse(job.exists())
            job.mkdir()
            (job / "request.json").write_bytes(canonical(request))
            state = dict(key=request["key"], job_id="original", status="failed")
            (job / "state.json").write_bytes(canonical(state))
            self.assertEqual(_submit(request, template, root), state)

    def test_expired_request_blocks_before_submit(self):
        request = {"budget": {"deadline_unix": time.time() - 1,
                              "remaining_wall_seconds": 1,
                              "remaining_gpu_seconds": 1}}
        with self.assertRaisesRegex(TaskError, "expired before submission"):
            _check_live(request)

    def test_expired_submit_rejects_before_side_effect(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw).resolve()
            request = {"key": "0" * 64, "evidence": str(root / "evidence"),
                       "budget": {"deadline_unix": time.time() - 1,
                                  "remaining_wall_seconds": 1,
                                  "remaining_gpu_seconds": 1}}
            with self.assertRaisesRegex(TaskError, "expired before submission"):
                _submit(request, {}, root)
            self.assertFalse((root / request["key"]).exists())


if __name__ == "__main__":
    unittest.main()
