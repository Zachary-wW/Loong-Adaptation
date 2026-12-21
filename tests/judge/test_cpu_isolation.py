import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from judge.bindings import FIXTURE
from judge.checks import Evidence, evaluate
from judge.isolation import CpuSandbox, CpuSandboxUnavailable
from judge.model import Status
from task import TaskError
from tests.cli_fixture import ROOT


class CpuSandboxPreflightTest(unittest.TestCase):
    def run_fixture_with_probe_exit(self, probe_exit, check="functional", *, verify_error=None, assets=None):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            binary = root / "bwrap"
            binary.write_text(
                "#!/bin/sh\n"
                'for last; do\n'
                '    if [ "$last" = /missing-asset ]; then exit 9; fi\n'
                'done\n'
                'if [ "$last" = /usr/bin/true ]; then\n'
                '    printf "probe-private-output" >&2\n'
                f'    exit {probe_exit}\n'
                'fi\n'
                'printf "collector-private-output" >&2\n'
                'touch invoked\n'
                'exit 7\n'
            )
            binary.chmod(0o700)
            output = root / "raw"
            output.mkdir(mode=0o700)
            sandbox = CpuSandbox(binary, hashlib.sha256(binary.read_bytes()).hexdigest())
            contract = {
                "target_env": {"python": "/usr/bin/python3"}, "assets": assets or {},
                "budget": {"max_wall_seconds": 30},
                "training": {"start_step": 0, "steps": 1, "world_size": 1},
                "metrics": {"loss": {"required": True, "semantics": "fixture loss"}},
                "comparison": {"base_repetitions": 1, "target_repetitions": 1,
                               "rule": {"kind": "absolute_difference", "metric": "loss",
                                        "atol": 0, "inclusive": True}},
            }
            baseline = root / "baseline/run-001"
            baseline.mkdir(parents=True)
            (baseline / "metrics.jsonl").write_text('{"step":0,"rank":0,"metrics":{"loss":1}}\n')
            run = SimpleNamespace(mode=FIXTURE, sandbox=sandbox, contract=contract, timeout=10,
                                  collector=root / "collector.py", snapshot=root / "snapshot", frozen=root)
            # Use the real subprocesses with a fixture executable and bypass only
            # the executable ownership check for the system temporary directory.
            with mock.patch.object(CpuSandbox, "verify", side_effect=verify_error) as verify:
                result = evaluate(run, check, SimpleNamespace(attempt_id="test"), Evidence(output))
            verify.assert_called_once_with()
            launched = (output / "run-001/invoked").exists()
            invocation = output / "run-001/invocation.json"
            return result, launched, invocation.read_text() if invocation.exists() else None

    def test_failed_namespace_preflight_blocks_collector(self):
        for check in ("functional", "data", "numerics"):
            with self.subTest(check=check):
                result, launched, invocation = self.run_fixture_with_probe_exit(1, check)
                self.assertEqual(result.status, Status.ERROR)
                self.assertEqual(result.reason, "CPU sandbox unavailable: setup preflight exited 1")
                self.assertFalse(launched)
                self.assertIsNone(invocation)

    def test_probe_shares_launch_mounts_and_is_bounded(self):
        sandbox = CpuSandbox(Path("/fixture/bwrap"), "0" * 64)
        cwd = Path("/output")
        args = ("/usr/bin/python3", Path("/collector.py"), Path("/snapshot"),
                Path("/contract"), cwd, [Path("/asset")], [])
        with mock.patch.object(CpuSandbox, "verify") as verify:
            command = sandbox.command(*args)
            verify.assert_called_once_with()
        with (mock.patch.object(CpuSandbox, "verify") as verify,
              mock.patch("judge.isolation.time.monotonic", return_value=10),
              mock.patch("judge.isolation.subprocess.run",
                         side_effect=subprocess.TimeoutExpired(["probe"], 0.25)) as run):
            with self.assertRaisesRegex(CpuSandboxUnavailable, "setup preflight timed out"):
                sandbox.command(*args, probe_deadline=10.25)
            verify.assert_called_once_with()
        probe, = run.call_args.args
        self.assertEqual(probe, [*command[:command.index("--")], "--", "/usr/bin/true"])
        self.assertEqual(run.call_args.kwargs["timeout"], 0.25)
        for stream in ("stdin", "stdout", "stderr"):
            self.assertEqual(run.call_args.kwargs[stream], subprocess.DEVNULL)

    def test_failed_asset_mount_blocks_numeric_collector_as_sandbox_error(self):
        result, launched, invocation = self.run_fixture_with_probe_exit(
            0, "numerics", assets={"asset": {"path": "/missing-asset"}},
        )
        self.assertEqual((result.status, result.reason),
                         (Status.ERROR, "CPU sandbox unavailable: setup preflight exited 9"))
        self.assertFalse(launched)
        self.assertIsNone(invocation)

    def test_numeric_sandbox_validation_errors_keep_their_diagnostics(self):
        for error in (TaskError("bubblewrap executable changed"), OSError("fixture path unreadable")):
            with self.subTest(error=type(error)):
                result, launched, invocation = self.run_fixture_with_probe_exit(0, "numerics", verify_error=error)
                self.assertEqual((result.status, result.reason), (Status.ERROR, str(error)))
                self.assertFalse(launched)
                self.assertIsNone(invocation)
        result, launched, _ = self.run_fixture_with_probe_exit(0, "numerics", assets={"asset": {"path": "/usr"}})
        self.assertEqual(result.status, Status.ERROR)
        self.assertIn("asset overlaps an isolated TARGET mount", result.reason)
        self.assertFalse(launched)

    def test_numeric_wall_timeout_before_and_after_probe_is_an_error(self):
        for phase, clock in (("before", [0, 0, 10]), ("after", [0, 0, 1, 10])):
            with (self.subTest(phase=phase),
                  mock.patch("judge.isolation.time.monotonic", side_effect=clock),
                  mock.patch("judge.isolation.subprocess.run", return_value=SimpleNamespace(returncode=0)) as probe):
                result, launched, invocation = self.run_fixture_with_probe_exit(0, "numerics")
                self.assertEqual(result.status, Status.ERROR)
                self.assertIn(f"wall-time budget exhausted {phase} CPU sandbox preflight", result.reason)
                self.assertEqual(probe.call_count, int(phase == "after"))
                self.assertFalse(launched)
                self.assertIsNone(invocation)

    def test_numeric_probe_start_error_is_an_error(self):
        with mock.patch("judge.isolation.subprocess.run", side_effect=OSError("probe-private-output")):
            result, launched, invocation = self.run_fixture_with_probe_exit(0, "numerics")
        self.assertEqual(result.status, Status.ERROR)
        self.assertEqual(result.reason, "CPU sandbox unavailable: setup preflight could not start")
        self.assertFalse(launched)
        self.assertIsNone(invocation)

    def test_numeric_sandbox_spawn_error_after_preflight_is_an_error(self):
        with (mock.patch("judge.isolation.subprocess.run", return_value=SimpleNamespace(returncode=0)),
              mock.patch("judge.checks.subprocess.Popen", side_effect=OSError("fixture wrapper unavailable"))):
            result, launched, invocation = self.run_fixture_with_probe_exit(0, "numerics")
        self.assertEqual((result.status, result.reason), (Status.ERROR, "fixture wrapper unavailable"))
        self.assertFalse(launched)
        self.assertIsNone(invocation)

    def test_usable_sandbox_keeps_collector_failure_separate(self):
        result, launched, invocation = self.run_fixture_with_probe_exit(0)
        self.assertEqual(result.status, Status.ERROR)
        self.assertEqual(result.reason, "fixture collector exited 7")
        self.assertTrue(launched)
        self.assertNotIn("private-output", invocation)


@unittest.skipUnless(os.environ.get("MODELADAPTER_TEST_BWRAP"), "set MODELADAPTER_TEST_BWRAP to a pinned bubblewrap")
class IsolatedTargetTest(unittest.TestCase):
    def test_real_judge_binds_and_runs_isolated_target(self):
        executable = Path(os.environ["MODELADAPTER_TEST_BWRAP"]).resolve(strict=True)
        settings = {"path": str(executable), "sha256": hashlib.sha256(executable.read_bytes()).hexdigest()}
        CpuSandbox.bind(settings).verify()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "train"
            subprocess.run([sys.executable, "-B", "-m", "tests.native_goal", "prepare", str(root)],
                           cwd=ROOT, check=True, capture_output=True, timeout=60)
            directory = root / "judge/runs/native-goal"
            private = directory / "operator-secret"
            private.write_text("unavailable to TARGET")
            collector = directory / "collector.py"
            collector.write_text(f"""\
import os
import socket
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

assert not Path({str(private)!r}).exists()
assert not Path('/proc/1/root').exists()
assert not list(Path('/dev').glob('nvidia*'))
assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
try:
    Path('/inputs/task.yaml').write_text('changed')
except OSError:
    pass
else:
    raise RuntimeError('the task was writable')
try:
    Path('/inputs/snapshot/recipe.json').write_text('changed')
except OSError:
    pass
else:
    raise RuntimeError('the snapshot was writable')
with socket.socket() as client:
    assert client.connect_ex(('127.0.0.1', 18796)) != 0
""" + collector.read_text())
            binding = root / "judge-binding.json"
            document = json.loads(binding.read_text())
            document["record"]["cpu_sandbox"] = settings
            document["record"]["collector"]["sha256"] = hashlib.sha256(collector.read_bytes()).hexdigest()
            binding.write_text(json.dumps(document))
            (root / "candidate/model/recipe.json").write_text(
                '{"registry":"fixture","builder":"native","sampler":"stride"}')

            def check():
                return subprocess.run([sys.executable, "-B", "-m", "tests.native_goal", "check", str(binding)],
                                      cwd=ROOT, capture_output=True, text=True, timeout=60)

            result = check()
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            final, = directory.glob("receipts/*/final_contract/*/receipt.json")
            body = json.loads(final.read_text())["body"]
            self.assertEqual((body["status"], body["evidence_kind"], body["formal_acceptance"]),
                             ("PASS", "local_fixture", False))
            invocation, = directory.glob("receipts/*/numerics/*/raw/run-001/invocation.json")
            self.assertEqual(json.loads(invocation.read_text())["argv"][0], str(executable))
            document["record"]["cpu_sandbox"]["sha256"] = "0" * 64
            binding.write_text(json.dumps(document))
            result = check()
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("bubblewrap executable changed", result.stderr)
