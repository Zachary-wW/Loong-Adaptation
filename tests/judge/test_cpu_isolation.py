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
from tests.cli_fixture import ROOT


class CpuSandboxPreflightTest(unittest.TestCase):
    def check(self, probe_exit, check="functional"):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            binary = root / "bwrap"
            binary.write_text(
                "#!/bin/sh\n"
                'for last; do :; done\n'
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
                "target_env": {"python": "/usr/bin/python3"}, "assets": {},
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
            with mock.patch.object(CpuSandbox, "verify"):
                result = evaluate(run, check, SimpleNamespace(attempt_id="test"), Evidence(output))
            launched = (output / "run-001/invoked").exists()
            invocation = output / "run-001/invocation.json"
            return result, launched, invocation.read_text() if invocation.exists() else None

    def test_failed_namespace_preflight_blocks_collector(self):
        for check in ("functional", "data", "numerics"):
            with self.subTest(check=check):
                result, launched, invocation = self.check(1, check)
                self.assertEqual(result.status, Status.ERROR)
                self.assertEqual(result.reason, "CPU sandbox unavailable: namespace preflight exited 1")
                self.assertFalse(launched)
                self.assertIsNone(invocation)

    def test_probe_shares_namespace_flags_and_is_bounded(self):
        sandbox = CpuSandbox(Path("/fixture/bwrap"), "0" * 64)
        cwd = Path("/output")
        env = {"PATH": "/usr/bin:/bin"}
        with mock.patch.object(CpuSandbox, "verify"), mock.patch("judge.isolation.time.monotonic", return_value=10), mock.patch(
            "judge.isolation.subprocess.run", side_effect=subprocess.TimeoutExpired(["probe"], 0.25)
        ) as run:
            command = sandbox.command("/usr/bin/python3", Path("/collector.py"), Path("/snapshot"),
                                      Path("/contract"), cwd, [Path("/asset")], [])
            with self.assertRaisesRegex(CpuSandboxUnavailable, "namespace preflight timed out"):
                sandbox.preflight(cwd=cwd, env=env, deadline=10.25)
        probe, = run.call_args.args
        first_bind = command.index("/snapshot") - 1
        self.assertEqual(probe, [*command[:first_bind], "--chdir", "/", "--clearenv", "--", "/usr/bin/true"])
        self.assertEqual(run.call_args.kwargs["timeout"], 0.25)
        for stream in ("stdin", "stdout", "stderr"):
            self.assertEqual(run.call_args.kwargs[stream], subprocess.DEVNULL)

    def test_usable_sandbox_keeps_collector_failure_separate(self):
        result, launched, invocation = self.check(0)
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
