"""Focused adapter checks that do not claim Linux provisioning readiness."""

import tempfile
import time
import unittest
from pathlib import Path

from task import TaskError
from workflow.provisioning.target_bridge import (
    _check_live,
    _executable,
    _saved_request,
    _submit,
)


class TargetBridgeAdapterTests(unittest.TestCase):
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
