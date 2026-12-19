import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path


RECIPE = Path(__file__).resolve().parents[1]
ROOT = RECIPE.parents[1]
FIELDS = ("mean", "std", "min", "max", "q01", "q99")


class PreflightTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.dataset = self.root / "dataset"
        self.meta = self.dataset / "meta"
        self.meta.mkdir(parents=True)
        self.config_path = self.root / "config.json"
        self.config = {
            "state": {"modality_keys": ["pose", "claw"], "delta_indices": [0]},
            "action": {
                "modality_keys": ["arm", "claw"],
                "delta_indices": [0, 2, 4],
                "action_configs": [
                    {"rep": "RELATIVE", "type": "NON_EEF", "format": "DEFAULT", "state_key": "pose"},
                    {"rep": "ABSOLUTE", "type": "NON_EEF", "format": "DEFAULT"},
                ],
            },
        }
        self.modality = {
            "state": {"pose": {"start": 1, "end": 3}, "claw": {"start": 0, "end": 1}},
            "action": {
                "arm": {"start": 0, "end": 2, "original_key": "command"},
                "claw": {"start": 2, "end": 3, "original_key": "command"},
            },
        }
        self.info = {
            "features": {
                name: {"dtype": "float32", "shape": [size]}
                for name, size in (("observation.state", 3), ("command", 3), ("timestamp", 1))
            }
        }
        self.stats = {
            name: {field: [0] * descriptor["shape"][0] for field in FIELDS}
            for name, descriptor in self.info["features"].items()
        }
        self.relative = {"arm": {field: [[0, 1], [2, 3], [4, 5]] for field in FIELDS}}
        self.relative_path = self.meta / "relative_stats.json"
        self.output = self.root / "derived"
        self.write_inputs()

    @staticmethod
    def save(path, value):
        path.write_text(json.dumps(value), encoding="utf-8")

    def write_inputs(self):
        self.save(self.config_path, self.config)
        self.save(self.meta / "modality.json", self.modality)
        self.save(self.meta / "info.json", self.info)
        self.save(self.meta / "stats.json", self.stats)
        self.save(self.relative_path, self.relative)

    def run_cli(self, *extra):
        return subprocess.run(
            [sys.executable, "-B", str(RECIPE / "preflight.py"), "--dataset",
             str(self.dataset), "--modality-config", str(self.config_path), *map(str, extra)],
            cwd=ROOT, text=True, capture_output=True,
        )

    def assert_refused(self, result, message):
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn(message, result.stderr)

    def test_valid_native_stats_use_configured_groups_and_dimensions(self):
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["relative_groups"], {"arm": [3, 2]})
        self.assertFalse(self.output.exists())

    def test_raw_fingerprints_report_native_merge_failure_read_only(self):
        self.relative["__fingerprints__"] = {"inputs": ["fixture"]}
        self.write_inputs()
        before = self.relative_path.read_bytes()
        result = self.run_cli()
        self.assert_refused(result, "__fingerprints__")
        self.assertIn("KeyError('mean')", result.stderr)
        self.assertEqual(self.relative_path.read_bytes(), before)
        self.assertFalse(self.output.exists())

    def test_derived_stats_preserve_numbers_metadata_and_provenance(self):
        self.config_path = self.root / "stats.json"
        self.relative["__fingerprints__"] = {"inputs": ["fixture"]}
        self.relative["arm"]["extra"] = {"opaque": [True, "text", None]}
        self.write_inputs()
        raw = self.relative_path.read_text().replace("[0, 1]", "[0.123456789012345678901, -0.0]")
        self.relative_path.write_text(raw, encoding="utf-8")
        sources = [self.config_path, *sorted(self.meta.iterdir())]
        before = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in sources}
        result = self.run_cli("--derive-relative-stats", self.output)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("__fingerprints__", result.stderr)
        derived_path = self.output / "relative_stats.json"
        expected = json.loads(raw, parse_float=Decimal)
        fingerprints = expected.pop("__fingerprints__")
        self.assertEqual(json.loads(derived_path.read_bytes(), parse_float=Decimal), expected)
        receipt = json.loads((self.output / "provenance.json").read_bytes())
        self.assertEqual(receipt["removed_metadata"], {"__fingerprints__": fingerprints})
        self.assertEqual(receipt["derived_relative_stats_sha256"],
                         hashlib.sha256(derived_path.read_bytes()).hexdigest())
        self.assertEqual(
            {item["path"]: item["sha256"] for item in receipt["sources"].values()},
            {str(path.resolve()): hashlib.sha256(data).hexdigest()
             for path, (data, _) in before.items()},
        )
        for path, (data, mtime) in before.items():
            self.assertEqual(path.read_bytes(), data)
            self.assertEqual(path.stat().st_mtime_ns, mtime)

    def test_unknown_relative_top_level_key_prevents_derivation(self):
        self.relative["__fingerprints__"] = {"inputs": ["fixture"]}
        self.relative["unknown"] = {"data": 42}
        self.write_inputs()
        self.assert_refused(self.run_cli("--derive-relative-stats", self.output), "unknown")
        self.assertFalse(self.output.exists())

    def test_derivation_requires_fingerprints(self):
        self.assert_refused(self.run_cli("--derive-relative-stats", self.output), "__fingerprints__")
        self.assertFalse(self.output.exists())

    def test_refuses_missing_relative_group_or_cache(self):
        self.relative_path.unlink()
        self.assert_refused(self.run_cli(), "relative_stats.json")
        self.save(self.relative_path, {})
        self.assert_refused(self.run_cli(), "arm")

    def test_refuses_wrong_relative_shape_and_missing_field(self):
        self.relative["arm"]["q01"] = [[0, 1]] * 2
        self.write_inputs()
        self.assert_refused(self.run_cli(), "relative_stats.json.arm.q01")
        self.relative["arm"].pop("q01")
        self.write_inputs()
        self.assert_refused(self.run_cli(), "relative_stats.json.arm.q01")

    def test_refuses_wrong_relative_configuration(self):
        actions = self.config["action"]["action_configs"]
        claw = actions.pop()
        self.write_inputs()
        self.assert_refused(self.run_cli(), "action_configs")
        actions.append(claw)
        actions[0]["state_key"] = "claw"
        self.write_inputs()
        self.assert_refused(self.run_cli(), "reference state width")
        actions[0]["state_key"] = "pose"
        self.config["state"]["delta_indices"] = [-1]
        self.write_inputs()
        self.assert_refused(self.run_cli(), "delta_indices")

    def test_relative_eef_requires_native_pose_width(self):
        spec = self.config["action"]["action_configs"][0]
        for fmt, expected in (("XYZ_ROT6D", 9), ("XYZ_ROTVEC", 6)):
            spec.update(type="EEF", format=fmt)
            for width in (5, expected):
                with self.subTest(format=fmt, width=width):
                    self.modality["state"]["pose"]["end"] = width + 1
                    self.modality["action"]["arm"]["end"] = width
                    self.modality["action"]["claw"].update(start=width, end=width + 1)
                    for column in ("observation.state", "command"):
                        self.info["features"][column]["shape"] = [width + 1]
                        self.stats[column] = {field: [0] * (width + 1) for field in FIELDS}
                    self.relative["arm"] = {field: [[0] * width] * 3 for field in FIELDS}
                    self.write_inputs()
                    result = self.run_cli()
                    if width == expected:
                        self.assertEqual(result.returncode, 0, result.stderr)
                    else:
                        self.assert_refused(result, f"{fmt} requires width {expected}")

    def test_refuses_eef_only_format_for_relative_joint_pose(self):
        self.config["action"]["action_configs"][0]["format"] = "XYZ_ROTVEC"
        self.write_inputs()
        self.assert_refused(self.run_cli(), "NON_EEF requires DEFAULT")

    def test_refuses_invalid_slice_and_wrong_absolute_stats_width(self):
        self.modality["action"]["claw"]["end"] = 4
        self.write_inputs()
        self.assert_refused(self.run_cli(), "modality.json.action.claw")
        self.modality["action"]["claw"]["end"] = 3
        self.stats["command"]["std"] = [0, 0]
        self.write_inputs()
        self.assert_refused(self.run_cli(), "stats.json.command.std")

    def test_refuses_missing_absolute_stat_for_float_feature(self):
        del self.stats["timestamp"]["q99"]
        self.write_inputs()
        self.assert_refused(self.run_cli(), "stats.json.timestamp.q99")

    def test_refuses_duplicate_keys_nonfinite_and_boolean_values(self):
        original = self.relative_path.read_text()
        for text, diagnostic in (
            ('{"arm": {}, ' + original[1:], "duplicate key"),
            (original.replace("[0, 1]", "[1e400, 1]"), "finite"),
            (original.replace("[0, 1]", "[NaN, 1]"), "NaN"),
            (original.replace("[0, 1]", "[true, 1]"), "finite"),
        ):
            with self.subTest(diagnostic=diagnostic):
                self.relative_path.write_text(text, encoding="utf-8")
                self.assert_refused(self.run_cli(), diagnostic)

    def test_refuses_negative_std_and_inverted_bounds(self):
        for field, value, diagnostic in (
            ("std", -1, "std: expected nonnegative"),
            ("min", 1, "min exceeds max"),
            ("q99", -1, "q01 exceeds q99"),
        ):
            with self.subTest(field=field, stats="relative"):
                stats = self.relative["arm"]
                original = stats[field][0][0]
                stats[field][0][0] = value
                self.relative["__fingerprints__"] = {}
                self.write_inputs()
                output = self.root / field
                result = self.run_cli("--derive-relative-stats", output)
                stats[field][0][0] = original
                del self.relative["__fingerprints__"]
                self.assert_refused(result, diagnostic)
                self.assertFalse(output.exists())
            with self.subTest(field=field, stats="absolute"):
                self.stats["command"][field][0] = value
                self.write_inputs()
                result = self.run_cli()
                self.stats["command"][field][0] = 0
                self.assert_refused(result, diagnostic)

    def test_refuses_dataset_paths_symlink_aliases_and_existing_destinations(self):
        self.relative["__fingerprints__"] = {}
        self.write_inputs()
        alias = self.root / "alias"
        alias.symlink_to(self.meta, target_is_directory=True)
        self.output.mkdir()
        occupied = self.output / "relative_stats.json"
        occupied.write_bytes(b"keep")
        dangling = self.root / "dangling"
        dangling.symlink_to(self.root / "missing")
        for dest in (self.meta / "new", alias / "new", self.output, dangling):
            with self.subTest(dest=dest):
                self.assert_refused(self.run_cli("--derive-relative-stats", dest), "output")
        self.assertEqual(occupied.read_bytes(), b"keep")
        self.assertEqual(self.relative_path.read_bytes(), json.dumps(self.relative).encode())
        self.assertTrue(dangling.is_symlink())
        self.assertFalse((self.meta / "new").exists())
        self.assertFalse((self.root / "missing").exists())

    def test_refuses_case_alias_of_dataset_ancestor(self):
        alias = self.dataset.with_name(self.dataset.name.upper())
        if not alias.exists() or not alias.samefile(self.dataset):
            self.skipTest("case-sensitive fixture filesystem")
        self.relative["__fingerprints__"] = {}
        self.write_inputs()
        for parent in (alias, alias / "meta"):
            with self.subTest(parent=parent):
                output = parent / "inside"
                self.assert_refused(self.run_cli("--derive-relative-stats", output), "output")
                self.assertFalse(output.exists())
