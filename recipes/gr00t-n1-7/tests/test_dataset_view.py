import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


RECIPE = Path(__file__).resolve().parents[1]
ROOT = RECIPE.parents[1]
sys.path.insert(0, str(RECIPE))

from dataset_view import dataset_view


FIELDS = ("mean", "std", "min", "max", "q01", "q99")


class DatasetViewTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.dataset = self.root / "dataset"
        self.meta = self.dataset / "meta"
        self.meta.mkdir(parents=True)
        self.runtime = self.root / "runtime"
        self.runtime.mkdir(mode=0o700)
        for name in ("data", "videos"):
            directory = self.dataset / name
            directory.mkdir()
            (directory / "payload").write_bytes(name.encode())
        self.config = self.root / "modality-config.json"
        self.write_json(self.config, {
            "state": {"delta_indices": [0], "modality_keys": ["arm"]},
            "action": {
                "delta_indices": [0, 1], "modality_keys": ["arm"],
                "action_configs": [{"rep": "RELATIVE", "type": "NON_EEF", "format": "DEFAULT"}],
            },
        })
        self.write_json(self.meta / "modality.json", {
            name: {"arm": {"start": 0, "end": 1}} for name in ("state", "action")
        })
        self.write_json(self.meta / "info.json", {
            "features": {name: {"dtype": "float32", "shape": [1]}
                         for name in ("observation.state", "action")},
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        })
        self.absolute = self.meta / "stats.json"
        self.relative = self.meta / "relative_stats.json"
        self.write_json(self.absolute, {
            name: {field: [0] for field in FIELDS} for name in ("observation.state", "action")
        })
        self.write_json(self.relative, {"arm": {field: [[0], [1]] for field in FIELDS}})
        (self.meta / "episodes.jsonl").write_text('{"episode_index":0}\n', encoding="utf-8")
        (self.meta / "tasks.jsonl").write_text('{"task_index":0}\n', encoding="utf-8")

    @staticmethod
    def write_json(path, value):
        path.write_text(json.dumps(value), encoding="utf-8")

    def open_view(self, **kwargs):
        return dataset_view(self.dataset, modality_config=self.config, runtime_dir=self.runtime,
                            **kwargs)

    def test_references_payloads_and_writes_only_physical_metadata_copy(self):
        tasks = self.meta / "tasks.jsonl"
        tasks.chmod(0o444)
        self.meta.chmod(0o555)
        self.addCleanup(self.meta.chmod, 0o700)
        kept = self.runtime / "keep"
        kept.write_bytes(b"keep")
        original = tasks.read_bytes()
        with self.open_view() as view:
            self.assertEqual(view.parent, self.runtime)
            for name in ("data", "videos"):
                path = view / name / "payload"
                self.assertTrue(path.samefile(self.dataset / name / "payload"))
                self.assertEqual(path.read_bytes(), name.encode())
            copy = view / "meta" / tasks.name
            self.assertFalse(copy.samefile(tasks))
            self.assertEqual(copy.read_bytes(), original)
            copy.write_bytes(b"private")
            self.assertEqual(tasks.read_bytes(), original)
        self.assertFalse(view.exists())
        self.assertEqual(list(self.runtime.iterdir()), [kept])
        self.assertEqual(kept.read_bytes(), b"keep")

    def test_cleanup_on_caller_exception_preserves_other_entries(self):
        with self.open_view() as outer:
            with self.assertRaisesRegex(RuntimeError, "factory failed"):
                with self.open_view() as inner:
                    self.assertNotEqual(inner, outer)
                    (inner / "meta" / "stats.json").write_bytes(b"partial")
                    raise RuntimeError("factory failed")
            self.assertFalse(inner.exists())
            self.assertTrue(outer.is_dir())
            self.assertTrue((self.dataset / "data" / "payload").is_file())
        self.assertEqual(list(self.runtime.iterdir()), [])

    def test_runtime_must_exist_and_be_private(self):
        for runtime in (self.root / "missing", self.runtime):
            with self.subTest(runtime=runtime):
                self.runtime.chmod(0o755)
                with self.assertRaisesRegex(ValueError, "directory|private"):
                    with dataset_view(self.dataset, modality_config=self.config, runtime_dir=runtime):
                        self.fail("unacceptable runtime yielded a view")
                self.assertFalse((self.root / "missing").exists())
                self.assertEqual(list(self.runtime.iterdir()), [])

    def test_runtime_cannot_be_inside_dataset_through_a_parent_symlink(self):
        target = self.dataset / "nested" / "runtime"
        target.parent.mkdir()
        target.mkdir(mode=0o700)
        alias = self.root / "alias"
        alias.symlink_to(target.parent, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "outside"):
            with dataset_view(self.dataset, modality_config=self.config, runtime_dir=alias / "runtime"):
                self.fail("input alias yielded a view")
        self.assertEqual(list(target.iterdir()), [])

    def test_runtime_cannot_be_dataset_under_case_alias(self):
        alias = self.dataset.with_name(self.dataset.name.upper())
        if not alias.exists() or not alias.samefile(self.dataset):
            self.skipTest("case-sensitive fixture filesystem")
        self.dataset.chmod(0o700)
        with self.assertRaisesRegex(ValueError, "outside"):
            with dataset_view(self.dataset, modality_config=self.config, runtime_dir=alias):
                self.fail("input alias yielded a view")
        self.assertEqual({p.name for p in self.dataset.iterdir()}, {"data", "videos", "meta"})

    def test_refuses_metadata_links_and_special_files_even_when_nested(self):
        nested = self.meta / "nested"
        nested.mkdir()
        for name, create in (
            ("link", lambda path: path.symlink_to(self.meta / "tasks.jsonl")),
            ("fifo", os.mkfifo),
        ):
            with self.subTest(name=name):
                entry = nested / name
                create(entry)
                with self.assertRaisesRegex(ValueError, "metadata must be a regular"):
                    with self.open_view():
                        self.fail("unsafe metadata yielded a view")
                entry.unlink()
                self.assertEqual(list(self.runtime.iterdir()), [])

    def test_refuses_symlinked_meta_and_payload_roots(self):
        for name in ("meta", "data", "videos"):
            with self.subTest(name=name):
                original = self.dataset / name
                moved = original.rename(self.root / name)
                original.symlink_to(moved, target_is_directory=True)
                try:
                    with self.assertRaisesRegex(ValueError, "symlink"):
                        with self.open_view():
                            self.fail("source symlink yielded a view")
                finally:
                    original.unlink()
                    moved.rename(original)
                self.assertEqual(list(self.runtime.iterdir()), [])

    def derive(self):
        original = json.loads(self.relative.read_bytes())
        original["__fingerprints__"] = {"producer": {"relative": True}}
        self.write_json(self.relative, original)
        content = self.relative.read_text(encoding="utf-8")
        self.relative.write_text(
            content.replace('"mean": [[0], [1]]', '"mean": [[0.123456789012345678901], [1]]'),
            encoding="utf-8",
        )
        output = self.root / "derived"
        result = subprocess.run(
            [sys.executable, "-B", str(RECIPE / "preflight.py"), "--dataset", str(self.dataset),
             "--modality-config", str(self.config), "--derive-relative-stats", str(output)],
            cwd=ROOT, capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return output

    def assert_rejected(self, message, **kwargs):
        with self.assertRaisesRegex(ValueError, message):
            with self.open_view(**kwargs):
                self.fail("invalid inputs yielded a view")
        self.assertEqual(list(self.runtime.iterdir()), [])

    def test_fingerprints_require_explicit_bound_derivation(self):
        derived = self.derive()
        original = self.relative.read_bytes()
        self.assert_rejected("__fingerprints__")
        self.assertEqual(self.relative.read_bytes(), original)
        self.assertTrue((derived / "provenance.json").is_file())

    def test_matching_derivation_is_copied_and_leaves_inputs_unchanged(self):
        derived = self.derive()
        inputs = (self.relative, self.absolute, derived / self.relative.name, derived / "provenance.json")
        original = {file: file.read_bytes() for file in inputs}
        with self.open_view(derived_stats=derived) as view:
            snapshot = view / "meta" / self.relative.name
            self.assertEqual(snapshot.read_bytes(), original[derived / self.relative.name])
            self.assertNotIn(b"__fingerprints__", snapshot.read_bytes())
            self.assertFalse(snapshot.samefile(derived / self.relative.name))
            self.assertFalse(snapshot.samefile(self.relative))
        self.assertEqual({file: file.read_bytes() for file in inputs}, original)

    def test_rejects_derived_stats_if_a_source_digest_changed(self):
        derived = self.derive()
        for source in (self.config, self.absolute, self.relative,
                       self.meta / "info.json", self.meta / "modality.json"):
            with self.subTest(source=source.name):
                original = source.read_bytes()
                try:
                    source.write_bytes(original + b"\n")
                    self.assert_rejected("source digest", derived_stats=derived)
                finally:
                    source.write_bytes(original)

    def test_rejects_altered_derived_digest_or_exact_numeric_value(self):
        derived = self.derive()
        stats = derived / "relative_stats.json"
        receipt = derived / "provenance.json"
        altered = stats.read_bytes().replace(b"0.123456789012345678901", b"0.123456789012345678902")
        self.assertNotEqual(altered, stats.read_bytes())
        stats.write_bytes(altered)
        self.assert_rejected("derived.*digest", derived_stats=derived)
        provenance = json.loads(receipt.read_bytes())
        provenance["derived_relative_stats_sha256"] = hashlib.sha256(altered).hexdigest()
        self.write_json(receipt, provenance)
        self.assert_rejected("statistical values", derived_stats=derived)

    def test_rejects_wrong_fingerprints_even_when_source_and_stats_digests_match(self):
        derived = self.derive()
        receipt = derived / "provenance.json"
        provenance = json.loads(receipt.read_bytes())
        provenance["removed_metadata"]["__fingerprints__"]["producer"]["relative"] = 1
        self.write_json(receipt, provenance)
        self.assert_rejected("__fingerprints__", derived_stats=derived)

    def test_rejects_missing_or_linked_derivation_files(self):
        derived = self.derive()
        receipt = derived / "provenance.json"
        moved = receipt.rename(self.root / receipt.name)
        self.assert_rejected("provenance.json", derived_stats=derived)
        receipt.symlink_to(moved)
        self.assert_rejected("provenance.json", derived_stats=derived)

    def test_runtime_cannot_be_inside_derived_inputs(self):
        derived = self.derive()
        runtime = derived / "runtime"
        runtime.mkdir(mode=0o700)
        with self.assertRaisesRegex(ValueError, "outside"):
            with dataset_view(self.dataset, modality_config=self.config, runtime_dir=runtime,
                              derived_stats=derived):
                self.fail("derived input directory yielded a view")
        self.assertEqual(list(runtime.iterdir()), [])

    def test_rewrite_with_same_decimal_values_is_allowed(self):
        derived = self.derive()
        old_source = self.relative.read_bytes()
        with self.open_view(derived_stats=derived) as view:
            relative = view / "meta" / self.relative.name
            original = relative.read_bytes()
            rewrite = original.replace(b"0.123456789012345678901", b"123456789012345678901e-21")
            self.assertNotEqual(rewrite, original)
            relative.write_bytes(b"\n" + rewrite)
            absolute = view / "meta" / self.absolute.name
            absolute.write_bytes(absolute.read_bytes().replace(b"[0]", b"[0.0]"))
        self.assertFalse(view.exists())
        self.assertEqual(self.relative.read_bytes(), old_source)
        self.assertEqual(json.loads(self.absolute.read_bytes())["action"]["mean"], [0])

    def test_rejects_absolute_and_relative_value_drift_then_cleans_up(self):
        derived = self.derive()
        inputs = {p: p.read_bytes() for p in (self.absolute, self.relative)}
        for name, old, new in (
            ("stats.json", b'"mean": [0]', b'"mean": [1]'),
            ("relative_stats.json", b"0.123456789012345678901", b"0.123456789012345678902"),
        ):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, rf"{name}.*changed"):
                    with self.open_view(derived_stats=derived) as view:
                        stats = view / "meta" / name
                        before = stats.read_bytes()
                        after = before.replace(old, new)
                        self.assertNotEqual(before, after)
                        stats.write_bytes(after)
                self.assertFalse(view.exists())
                self.assertEqual({p: p.read_bytes() for p in inputs}, inputs)

    def test_rejects_statistics_missing_or_replaced_with_link_after_body(self):
        for name, link in (("stats.json", False), ("relative_stats.json", True),
                           ("relative_stats.json", False)):
            with self.subTest(name=name, link=link):
                with self.assertRaisesRegex(ValueError, name):
                    with self.open_view() as view:
                        file = view / "meta" / name
                        file.unlink()
                        if link:
                            file.symlink_to(self.meta / name)
                self.assertFalse(view.exists())
                self.assertTrue((self.meta / name).is_file())

    def test_absent_relative_cache_allows_only_empty_cache_creation(self):
        config = json.loads(self.config.read_bytes())
        config["action"]["action_configs"][0]["rep"] = "ABSOLUTE"
        self.write_json(self.config, config)
        self.relative.unlink()
        with self.open_view() as view:
            self.assertFalse((view / "meta" / self.relative.name).exists())
            self.write_json(view / "meta" / self.relative.name, {})
        with self.assertRaisesRegex(ValueError, "relative_stats.json.*changed"):
            with self.open_view() as view:
                self.write_json(view / "meta" / self.relative.name, {"unexpected": 1})
        self.assertFalse(view.exists())
        self.assertFalse(self.relative.exists())
