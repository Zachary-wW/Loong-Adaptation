import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from goal.workflow.attempts import Attempts
from goal.workflow.candidate import DraftViolation, capture, inventory
from goal.workflow.io import Blocked, save
from task import placement, TaskError


class PlacementTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name).resolve()
        self.workspace = root / "source"
        self.snapshots = root / "snapshots"
        self.snapshots.mkdir()
        self.workspace.mkdir()
        self.write("outside.py", "flag = True")
        self.write("catalog.py", "names = {'peer': 'peer.yaml'}\n")
        self.write("common.py", "class BaseDataset: pass\n")
        roles = {"model": "model", "data": "data", "configs": "config",
                 "demo": "example", "catalog.py": "registration", "common.py": "shared", "log.md": "log"}
        plan = {"model_key": "new_model", "paths": roles}
        self.contract = {"landing_dir": "model", "write_paths": list(roles), "placement": plan}
        placement.validate_plan(self.contract)
        self.contract["placement_baseline"] = placement.baseline(self.workspace, plan)
        self.before = inventory(self.workspace)
        self.write("model/implementation.py", "class NewPolicy: pass\n")

    def write(self, name, content):
        path = self.workspace / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)

    def capture(self):
        return capture(self.workspace, self.snapshots, self.before,
                       self.contract["write_paths"], contract=self.contract)

    def test_registration_value_only_allows_the_declared_enum_literal(self):
        original = (self.workspace / "catalog.py").read_text()
        plan = self.contract["placement"]
        self.write("catalog.py", original + "NEW_MODEL = 'NewModelV2'")
        with self.assertRaisesRegex(Blocked, "non-registration"):
            self.capture()
        plan["registration_value"] = "NewModelV2"
        placement.validate_plan(self.contract)
        self.capture()
        for assignment in ["NEW_MODEL = 'new_model'", "OTHER = 'NewModelV2'",
                           "NEW_MODEL = factory()", "NEW_MODEL = 'NewModelV3'"]:
            self.write("catalog.py", original + assignment)
            with self.assertRaisesRegex(Blocked, "non-registration"):
                self.capture()
        plan["registration_value"] = "invalid/name"
        with self.assertRaisesRegex(TaskError, "registration_value"):
            placement.validate_plan(self.contract)

    def test_valid_package_and_lazy_registration(self):
        self.write("data/builder.py", "class Samples(Dataset): pass")
        self.write("configs/settings.yaml", "name: new_model")
        self.write("demo/start.sh", "exit 0")
        self.write("catalog.py", "def load_new_model():\n    from models.new_model import create\n"
                   "    return create\nnames = {'peer': 'peer.yaml', 'new_model': load_new_model}\n")
        self.write("common.py", "class BaseDataset:\n    def __len__(self): return 4\n")
        result = self.capture()
        self.assertEqual(result, self.capture())
        placement.verify(self.snapshots / result["candidate_id"], self.contract)

    def test_rejects_misplaced_components_before_publication(self):
        for path, body, error in (
            ("data/a.py", "class Model: pass", "expected model package"),
            ("data/a.py", "class Network(nn.Module):\n    def forward(self): pass", "expected model package"),
            ("model/a.py", "class InputSampler: pass", "expected data package"),
            ("configs/a.py", "print('bad')", "unexpected file"),
            ("demo/a.py", "class FooPolicy: pass", "expected model package"),
            ("model/a.py", "class :", "cannot inspect"),
            ("catalog.py", "names = {}", "non-registration"),
            ("catalog.py", "names = {'peer': 'peer.yaml', 'new_model': launch()}", "non-registration"),
            ("common.py", "class BaseDataset: pass\nif cfg.name == 'NewModel': run()", "model-specific branch"),
            ("common.py", "class BaseDataset: pass\nclass SpecialPolicy: pass", "class inventory"),
            ("log.md/a.py", "pass", "replaced log"),
        ):
            with self.subTest(path=path, body=body):
                target = self.workspace / path
                old = target.read_bytes() if target.exists() else None
                self.write(path, body)
                with self.assertRaisesRegex(Blocked, error):
                    self.capture()
                self.assertEqual(list(self.snapshots.iterdir()), [])
                if old is None:
                    target.unlink()
                else:
                    target.write_bytes(old)

    def test_empty_or_import_only_module_is_not_a_model_implementation(self):
        for body in ("", "# TODO", "from external import Model", "pass", "NAME = 'new_model'"):
            with self.subTest(body=body):
                self.write("model/implementation.py", body)
                with self.assertRaises(DraftViolation) as finding:
                    self.capture()
                self.assertEqual(finding.exception.diagnostic["signal"], "missing_model")
        self.assertFalse(list(self.snapshots.iterdir()))
        self.write("model/implementation.py", "def build(): return object()")
        self.capture()

    def test_reject_reuse_of_initial_snapshot_without_implementation(self):
        (self.workspace / "model/implementation.py").unlink()
        capture(self.workspace, self.snapshots, self.before, self.contract["write_paths"])
        with self.assertRaisesRegex(Blocked, "missing model implementation"):
            self.capture()

    def test_repair_checks_previous_snapshot_before_spending_budget(self):
        prior = self.capture()
        root = self.snapshots.parent
        binding = {"run_dir": str(root), "run_id": "test", "cwd": str(self.workspace),
                   "repair_limit": 1, "workflow_digest": "test", "frozen": "frozen"}
        save(root / "run.json", {**binding, "current_candidate": prior})
        attempts = Attempts(binding)
        self.write("data/wrong.py", "class TestPolicy: pass")
        with self.assertRaises(DraftViolation) as caught:
            self.capture()
        issue = {"status": "FAIL", **caught.exception.diagnostic}
        (self.snapshots / prior["candidate_id"] / "model/implementation.py").unlink()
        with patch.object(attempts, "_placement_result", return_value=("evidence", issue)):
            with self.assertRaisesRegex(Blocked, "previous snapshot changed"):
                attempts._repair_placement({}, "adaptation-placement")
        self.assertEqual(attempts.state["actions"], {})
        self.assertFalse((root / "handoff.json").exists())

    def test_authorization_and_roles_must_match(self):
        plan = self.contract["placement"]
        for change in ({"model": "data"}, {"data": "any"}, {"extra": "shared"}, {"data/inner": "data"}):
            with self.subTest(change=change):
                paths = {**plan["paths"], **change}
                writes = list(paths) if "data/inner" in paths else self.contract["write_paths"]
                with self.assertRaises(TaskError):
                    placement.validate_plan({**self.contract, "placement": {**plan, "paths": paths},
                                             "write_paths": writes})

    def test_baseline_protects_files_changed_before_workflow_start(self):
        self.write("outside.py", "flag = False")
        self.before = inventory(self.workspace)
        with self.assertRaisesRegex(Blocked, "outside placement"):
            self.capture()
