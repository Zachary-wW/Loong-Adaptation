import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from testing.cli_fixture import ROOT


class NativeGoalTest(unittest.TestCase):
    def test_contract_rejects_bad_recipe_and_replays_one_accepted_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "example"
            subprocess.run([sys.executable, "-B", "-m", "testing.native_goal", "prepare", str(run)],
                           cwd=ROOT, check=True, capture_output=True, timeout=60)
            candidate = run / "candidate"
            receipts = run / "judge" / "runs" / "native-goal" / "receipts"
            command, = json.loads((run / "contract.json").read_text())["checks"]
            argv = [command["cmd"], *command["args"]]

            def check(code):
                result = subprocess.run(argv, cwd=candidate, capture_output=True, text=True, timeout=60)
                self.assertEqual(result.returncode, code, result.stdout + result.stderr)
                return result

            check(1)
            old_data, = receipts.glob("*/data/*/receipt.json")
            old_bytes = old_data.read_bytes()
            self.assertEqual(json.loads(old_bytes)["body"]["status"], "FAIL")
            self.assertFalse(list(receipts.glob("*/final_contract/*/receipt.json")))

            (candidate / "model/recipe.json").write_text('{"registry":"fixture","builder":"native","sampler":"stride"}\n')
            check(0)
            final, = receipts.glob("*/final_contract/*/receipt.json")
            body = json.loads(final.read_bytes())["body"]
            self.assertEqual(body["status"], "PASS")
            self.assertEqual(body["evidence_kind"], "local_fixture")
            self.assertIs(body["formal_acceptance"], False)
            self.assertEqual(set(body["checks"]), {"functional", "data", "numerics", "integrity"})
            for reference in body["checks"].values():
                check_receipt = json.loads((receipts.parent / reference["path"]).read_bytes())
                self.assertEqual(check_receipt["body_sha256"], reference["body_sha256"])
                self.assertEqual(check_receipt["body"]["candidate_digest"], body["candidate_digest"])

            evidence = {path: (path.stat().st_ino, path.read_bytes()) for path in receipts.rglob("receipt.json")}
            check(0)
            self.assertEqual({path: (path.stat().st_ino, path.read_bytes()) for path in receipts.rglob("receipt.json")}, evidence)
            self.assertEqual(old_data.read_bytes(), old_bytes)

            with (run / "judge-binding.json").open("a") as binding:
                binding.write("\n")
            self.assertIn("adapter or binding changed", check(1).stderr)
