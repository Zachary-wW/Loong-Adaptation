import json
import tempfile
import unittest
from pathlib import Path

from goal.workflow.candidate import capture, inventory
from goal.workflow.io import Blocked


class CandidateTest(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        root = Path(self.scratch.name).resolve()
        self.draft = root / "draft"
        self.snapshots = root / "snapshots"
        self.snapshots.mkdir()
        (self.draft / "model").mkdir(parents=True)
        (self.draft / "model/recipe.json").write_text('{}\n')
        (self.draft / "main.py").write_text('from model import train\n')
        self.baseline = inventory(self.draft)

    def capture(self):
        return capture(self.draft, self.snapshots, self.baseline, ["model"])

    def test_reuses_unchanged_snapshot_and_keeps_previous_bytes(self):
        first = self.capture()
        path = self.snapshots / first["candidate_id"] / "model/recipe.json"
        inode = path.stat().st_ino
        self.assertEqual(self.capture(), first)
        self.assertEqual(path.stat().st_ino, inode)
        draft = self.draft / "model/recipe.json"
        draft.write_text('{"trainer":"native"}\n')
        second = self.capture()
        self.assertNotEqual(first, second)
        self.assertEqual(json.loads(path.read_text()), {})
        self.assertEqual((self.snapshots / second["candidate_id"] / "model/recipe.json").read_bytes(),
                         draft.read_bytes())

    def test_rejects_changes_outside_write_scope(self):
        (self.draft / "main.py").write_text('raise SystemExit(0)\n')
        with self.assertRaisesRegex(Blocked, 'unauthorized candidate change: main.py'):
            self.capture()
        self.assertFalse(list(self.snapshots.iterdir()))

    def test_rejects_symlinks_even_inside_write_scope(self):
        (self.draft / "model/link.py").symlink_to(self.draft / "main.py")
        with self.assertRaisesRegex(Blocked, 'unsafe candidate entry: model/link.py'):
            self.capture()
        self.assertFalse(list(self.snapshots.iterdir()))

    def test_rejects_tamper_to_a_reusable_snapshot(self):
        first = self.capture()
        path = self.snapshots / first["candidate_id"] / "model/recipe.json"
        path.chmod(0o600)
        path.write_text('{"trainer":"other"}\n')
        with self.assertRaisesRegex(Blocked, 'snapshot changed'):
            self.capture()
