"""Check the pinned Clawo runtime and its local IPC lifecycle."""

import os
import shutil
import signal
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from goal.workflow.io import Blocked, Clawo, RemoteError, runner_config, save
from tests.workflow.fixtures.runner import finished_run, runner_env, runner_logs


PACKAGE = os.environ.get("WORKFLOW_CLAWO_PACKAGE")


class WorkflowLocalTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="loong-workflow-")
        self.addCleanup(directory.cleanup)
        self.protected = Path(directory.name).resolve()
        (self.protected / "runs").mkdir(mode=0o700)
    def test_rejects_unpinned_runtime_code(self):
        package = self.protected / "clawo"
        (package / "dist/src").mkdir(parents=True)
        save(package / "package.json", {"name": "@enderfga/claw-orchestrator", "version": "8.6.0"})
        (package / "dist/src/session-manager.js").write_text("throw Error('unexpected')")
        with self.assertRaisesRegex(Blocked, "runtime files differ"):
            runner_config({"clawo_package": str(package)})

    def test_http_config_cannot_launch_a_new_run(self):
        with self.assertRaisesRegex(Blocked, "remove HTTP"):
            runner_config({"clawo_url": "http://127.0.0.1:12345"})

    def test_owner_exit_after_connect_only_retries_offline_reads(self):
        client = Clawo({"run_dir": str(self.protected), "run_id": "closing"})
        with (patch.object(client, "_connect"), patch.object(client, "_launch") as offline,
              patch("goal.workflow.io.socket.socket") as channel):
            stream = channel.return_value.__enter__.return_value.makefile.return_value
            stream.__enter__.return_value.read.return_value = b""
            for op in ("state", "evidence"):
                client.request(op)
                offline.assert_called_once_with({"op": op})
                offline.reset_mock()
            for op in ("state", "steer", "cancel"):
                with self.assertRaisesRegex(RemoteError, "closed before replying"):
                    client.request(op, live=op == "state")
                offline.assert_not_called()


    def fixture_node(self):
        self.assertIsNotNone(shutil.which("node"), "Clawo runner tests require Node.js 22 on PATH")
        env = runner_env(self.protected, "managed")
        self.enterContext(patch.dict(os.environ, env))
        return shutil.which("node")

    def wait(self, predicate, *, timeout=18):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            result = predicate()
            if result:
                return result
            time.sleep(0.04)
        self.fail(runner_logs(self.protected))

    @unittest.skipUnless(PACKAGE, "set WORKFLOW_CLAWO_PACKAGE to the pinned package directory")
    def test_graceful_shutdown_allows_resume_or_detached_cancel(self):
        runner = runner_config({"node": self.fixture_node()})
        for action, expected in (("resume", "completed"), ("cancel", "cancelled")):
            with self.subTest(action=action):
                run = "suspend-" + action
                directory = self.protected / "runs" / run
                directory.mkdir(mode=0o700)
                client = Clawo({"runner": runner, "run_dir": str(directory), "run_id": run})
                check = {"id": "wait", "required": True, "spec": {"type": "command", "cmd": sys.executable,
                         "args": ["-I", "-c", "import time; time.sleep(1)"]}}
                spec = {"name": run, "nodes": [{"id": "final", "kind": "verifier", "contract": "run"}],
                        "contract": {"checks": [check]}}
                start = client.request("start", spec=spec, cwd=str(self.protected))
                self.wait(lambda: client.state()[0]["state"] == "verifying")
                os.kill(start["pid"], signal.SIGTERM)
                self.wait(lambda: not (directory / "runner.sock").exists())
                record, detached = client.state()
                self.assertTrue(detached)
                self.assertTrue(record["suspended"])
                client.request(action)
                self.wait(lambda: not (directory / "runner.sock").exists())
                record, detached = client.state()
                self.assertFalse(detached)
                self.assertEqual(record["state"], expected)

    @unittest.skipUnless(PACKAGE, "set WORKFLOW_CLAWO_PACKAGE to the pinned package directory")
    def test_clawo_terminal_barrier_without_http(self):
        runner = runner_config({"node": self.fixture_node()})
        def command(code):
            return {"id": "probe", "required": True, "spec": {"type": "command", "cmd": sys.executable,
                                                              "args": ["-I", "-c", f"raise SystemExit({code})"]}}

        stage = {"id": "stage", "kind": "verifier", "contract": {"checks": [command(0)]}}
        final = {"id": "final", "kind": "verifier", "contract": "run"}
        for run, nodes, passed in (
            ("skips-final", [{"id": "router", "kind": "router", "routes": [], "default": "stage"}, final, stage], None),
            ("masks-final", [{**final, "onFailure": "continue"}, stage], False),
        ):
            with self.subTest(run=run):
                directory = self.protected / "runs" / run
                directory.mkdir(mode=0o700)
                binding = {"runner": runner, "run_dir": str(directory), "run_id": run}
                save(directory / "binding.json", binding)
                spec = {"name": run, "nodes": nodes, "contract": {"checks": [command(1)]}}
                response = Clawo(binding).request("start", spec=spec, cwd=str(self.protected))
                self.assertEqual(response["runId"], run)
                record = self.wait(lambda: finished_run(self.protected, run, response["pid"]))
                self.assertEqual(record["nodes"]["stage"]["state"], "succeeded")
                self.assertEqual(record["state"], "failed")
                self.assertIs(record.get("runContractVerdict", {}).get("passed"), passed)
