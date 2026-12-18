import json
import subprocess
import sys

from tests.cli_fixture import CliFixture, ROOT


class PlacementCliTests(CliFixture):
    def setUp(self):
        super().setUp()
        self.task["placement"] = {"model_key": "fixture", "paths": {"model": "model", "WORK_LOG.md": "log"}}
        self.save()

    def check(self, *args, expected=0):
        result = subprocess.run([sys.executable, "-B", "-m", "scripts.check_placement", *args],
                                cwd=ROOT, text=True, capture_output=True, timeout=15)
        self.assertEqual(result.returncode, expected, result.stderr)
        return result

    def test_frozen_workspace_is_checked_without_executing_it(self):
        self.cli()
        (self.target / "model").mkdir()
        model = self.target / "model/net.py"
        model.write_text("raise RuntimeError('must never run')\nclass Model: pass")
        status = json.loads(self.check("--frozen", self.output).stdout)
        self.assertEqual(status["status"], "PLACEMENT_OK")
        self.assertFalse(status["formal_acceptance"])
        model.write_text("class WrongDataset: pass")
        self.assertIn("expected data package", self.check("--frozen", self.output, expected=2).stderr)

    def test_unfrozen_task_requires_separate_candidate(self):
        self.check("--task", self.task_path, "--candidate", self.target, expected=2)
        draft = self.root / "draft"
        (draft / "model").mkdir(parents=True)
        (draft / "model/net.py").write_text("class Model: pass")
        self.check("--task", self.task_path, "--candidate", draft)
        (draft / "other.py").touch()
        self.check("--task", self.task_path, "--candidate", draft, expected=2)
