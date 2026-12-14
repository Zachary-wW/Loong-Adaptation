import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from judge.isolation import CpuSandbox
from testing.cli_fixture import ROOT


@unittest.skipUnless(os.environ.get("MODELADAPTER_TEST_BWRAP"), "set MODELADAPTER_TEST_BWRAP to a pinned bubblewrap")
class IsolatedTargetTest(unittest.TestCase):
    def test_real_judge_binds_and_runs_isolated_target(self):
        executable = Path(os.environ["MODELADAPTER_TEST_BWRAP"]).resolve(strict=True)
        settings = {"path": str(executable), "sha256": hashlib.sha256(executable.read_bytes()).hexdigest()}
        CpuSandbox.bind(settings).verify()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "train"
            subprocess.run([sys.executable, "-B", "-m", "testing.native_goal", "prepare", str(root)],
                           cwd=ROOT, check=True, capture_output=True, timeout=60)
            directory = root / "judge/runs/native-goal"
            private = directory / "operator-secret"
            private.write_text("unavailable to TARGET")
            collector = directory / "collector.py"
            collector.write_text(f"""\
import os
import socket
from pathlib import Path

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
                return subprocess.run([sys.executable, "-B", "-m", "testing.native_goal", "check", str(binding)],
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
