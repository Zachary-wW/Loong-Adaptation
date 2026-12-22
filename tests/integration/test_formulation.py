import json
import subprocess
import sys
import tempfile
import unittest
import venv
from pathlib import Path

import yaml
from tests.cli_fixture import gpu_environment

from goal.common import load_mapping
from task.preflight import fingerprint
from task.schema import canonical, load as load_task
from tests.cli_fixture import ROOT


FIXTURE = '''\
import argparse
import hashlib
import json
import os
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--output", required=True)
parser.add_argument("--config", required=True)
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--start-step", type=int, required=True)
parser.add_argument("--steps", type=int, required=True)
args = parser.parse_args()
contract = json.loads(Path(os.environ["MODELADAPTER_CONTRACT"]).read_text())
training = contract["training"]
out = Path(args.output)
assets = {}
for name, binding in contract["assets"].items():
    assets[name] = hashlib.sha256(Path(binding["path"]).read_bytes()).hexdigest()
(out / "effective.json").write_text(json.dumps({"training": training, "assets": assets}))
(out / "samples.json").write_text(json.dumps(training["sample_ids_by_rank"]))
metric = contract["comparison"]["rule"]["metric"]
rows = []
for step in range(args.start_step, args.start_step + args.steps):
    for rank in range(training["world_size"]):
        rows.append({"step": step, "rank": rank, "metrics": {metric: 1.0}})
(out / "metrics.jsonl").write_text("".join(json.dumps(row) + "\\n" for row in rows))
'''


class FormulationTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="loong-adaptation-formulation-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.base = self.root / "base"
        (self.base / "configs").mkdir(parents=True)
        self.entry = self.base / "train.py"
        self.entry.write_text(FIXTURE)
        self.config = self.base / "configs" / "train.yaml"
        self.config.write_text("train:\n  max_steps: 1\noptimizer: fixture\n")
        self.target = self.root / "target"
        self.target.mkdir()
        self.assets = self.root / "assets"
        self.assets.mkdir()
        self.checkpoint = self.assets / "checkpoint.bin"
        self.dataset = self.assets / "dataset.jsonl"
        self.tokenizer = self.assets / "tokenizer.json"
        self.manifest = self.assets / "environment.txt"
        self.checkpoint.write_text("checkpoint\n")
        self.dataset.write_text('{"sample":"a"}\n')
        self.tokenizer.write_text('{"vocab":1}\n')
        self.manifest.write_text("fixture-venv-v1\n")

        self.task_env = gpu_environment(self.root / "fixture-bin")
        self.venv = self.root / "venv"
        venv.EnvBuilder(with_pip=False, clear=True, symlinks=True).create(self.venv)
        self.python = self.venv / "bin" / "python"
        if not self.python.is_symlink():
            self.skipTest("this platform does not create a symlinked virtualenv interpreter")

        self.input = self.root / "input.yaml"
        self.input.write_text(yaml.safe_dump({
            "model": "synthetic-model",
            "base_paths": [str(self.base)],
            "transplant_path": str(self.target),
            "ckpt": str(self.checkpoint),
            "datasets": str(self.dataset),
            "tokenizer": str(self.tokenizer),
            "base_env": str(self.python),
            "target_env": str(self.python),
            "landing_dir": "model",
            "write_paths": ["model", "WORK_LOG.md"],
            "scope": "train",
            "gpu_count": 1,
            "agent_model": "fixture-agent",
            "training_config": str(self.config),
        }, sort_keys=False))
        self.inspection = self.root / "inspection"

    def cli(self, *argv, expected=0):
        result = subprocess.run(
            [sys.executable, "-B", "-m", "goal", *map(str, argv)],
            cwd=ROOT, env=self.task_env, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        return result

    def inspect(self, output=None):
        result = self.cli("inspect", "--input", self.input,
                          "--output", output or self.inspection)
        return result, json.loads((Path(output or self.inspection) / "inspection.json").read_text())

    def analysis(self, *, entry=None, model="synthetic-model"):
        template = yaml.safe_load(
            (self.inspection / "analysis.template.yaml").read_text())
        task = template["task"]
        self.assertEqual(template["schema_version"], "1")
        self.assertEqual(task["schema_version"], "2")
        task.update({
            "task_id": "synthetic-cpu",
            "model": model,
            "scope": "train",
            "evidence_kind": "official_base",
            "landing_dir": "model",
            "write_paths": ["model", "WORK_LOG.md"],
        })
        for key in ("base_env", "target_env"):
            task[key].update({
                "python": str(self.python),
                "version": "fixture-venv-v1",
                "manifest": {
                    "path": str(self.manifest),
                    "version": "fixture-environment-v1",
                },
            })
        task["assets"]["config"] = {
            "path": str(self.config),
            "version": "fixture-training-config-v1",
        }
        task["base_launch"] = {
            "entrypoint": str(entry or self.entry),
            "cwd": str(self.base),
            "args": [
                "--output", "{output_dir}",
                "--config", "{config}",
                "--seed", "{seed}",
                "--start-step", "{start_step}",
                "--steps", "{steps}",
            ],
            "env": {"CUDA_VISIBLE_DEVICES": "0"},
            "timeout_seconds": 5,
            "artifacts": [],
        }
        task["target_launch"] = {
            "status": "pending_candidate",
            "framework": "fixture-framework",
            "entrypoint_constraint": "Bind a reviewed entrypoint inside the immutable candidate",
            "bind_before": "formal_acceptance",
        }
        task["training"] = {
            "seed": 7,
            "precision": "fp32",
            "micro_batch_size": 1,
            "world_size": 1,
            "gradient_accumulation_steps": 1,
            "optimizer": {"name": "fixture-SGD", "config": {"lr": 0.001}},
            "scheduler": {"name": "fixture-constant", "config": {}},
            "step_unit": "global_optimizer_step",
            "start_step": 0,
            "steps": 1,
            "sample_ids_by_rank": {"0": ["sample-a"]},
        }
        task["metrics"] = {
            "objective": {
                "required": True,
                "semantics": "Measured synthetic CPU objective",
            },
        }
        task["comparison"] = {
            "base_repetitions": 1,
            "target_repetitions": 1,
            "rule": {
                "kind": "absolute_difference",
                "metric": "objective",
                "atol": 0.01,
                "inclusive": True,
            },
        }
        task["budget"] = {
            "gpus": 1,
            "min_free_memory_mib": 4096,
            "max_base_runs": 1,
            "max_gpu_hours": 1,
            "max_wall_seconds": 10,
            "max_repair_rounds": 1,
        }
        template["answers"] = {}
        template["approvals"] = {"budget": True, "contract": True}
        path = self.root / "analysis.yaml"
        path.write_text(yaml.safe_dump(template, sort_keys=False))
        return path

    def formulate(self, analysis, output=None, expected=0):
        output = output or self.root / "formulated"
        result = self.cli(
            "formulate", "--inspection", self.inspection,
            "--analysis", analysis, "--output", output, expected=expected)
        return result, Path(output)

    def test_cpu_round_trip_preserves_lexical_venv_and_runs_task(self):
        source_before = fingerprint(self.base)
        result, inspection = self.inspect()
        self.assertEqual(result.returncode, 0)
        self.assertEqual(inspection["status"], "READY_FOR_ANALYSIS")
        self.assertEqual(inspection["blocking_questions"], 0)
        self.assertEqual(inspection["environments"]["base_env"]["python"], str(self.python))
        self.assertEqual(inspection["environments"]["base_env"]["resolved_executable"],
                         str(self.python.resolve()))
        self.assertEqual(
            Path(inspection["environments"]["base_env"]["prefix"]).resolve(),
            self.venv.resolve())
        self.assertNotEqual(
            inspection["environments"]["base_env"]["python"],
            inspection["environments"]["base_env"]["resolved_executable"])
        self.assertEqual(inspection["training_entries"][0]["path"], str(self.entry))
        self.assertTrue(any(item["path"] == str(self.config)
                            for item in inspection["training_configs"]))
        self.assertTrue((self.inspection / "FORMULATOR_BRIEF.md").is_file())
        self.assertEqual(fingerprint(self.base), source_before)

        second = self.root / "inspection-second"
        self.inspect(second)
        self.assertEqual((self.inspection / "inspection.json").read_bytes(),
                         (second / "inspection.json").read_bytes())

        analysis = self.analysis()
        result, output = self.formulate(analysis)
        self.assertEqual(result.returncode, 0)
        task_path = output / "task.yaml"
        task = load_task(task_path)
        self.assertEqual(task["model"], "synthetic-model")
        self.assertEqual(task["scope"], "train")
        self.assertEqual(task["base_paths"][0]["sha256"], fingerprint(self.base))
        self.assertEqual(task["base_env"]["python"], str(self.python))
        self.assertEqual(task["target_env"]["python"], str(self.python))
        self.assertEqual(task["assets"]["checkpoint"]["path"], str(self.checkpoint))
        self.assertEqual(task["assets"]["config"]["path"], str(self.config))
        self.assertTrue((output / "ADAPTATION_BRIEF.md").is_file())
        record = json.loads((output / "formulation.json").read_text())
        self.assertEqual(record["status"], "READY_FOR_OWNER_REVIEW")
        self.assertIs(record["formal_acceptance"], False)
        self.assertIs(record["execution_performed"], False)

        preflight = self.root / "preflight"
        result = subprocess.run(
            [sys.executable, "-B", "-m", "task", "preflight",
             "--task", str(task_path), "--output", str(preflight)],
            cwd=ROOT, env=self.task_env, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

        frozen = self.root / "frozen"
        result = subprocess.run(
            [sys.executable, "-B", "-m", "task", "prepare",
             "--task", str(task_path), "--output", str(frozen)],
            cwd=ROOT, env=self.task_env, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        result = subprocess.run(
            [sys.executable, "-B", "-m", "task", "verify", "--frozen", str(frozen)],
            cwd=ROOT, env=self.task_env, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(fingerprint(self.base), source_before)

    def test_scientific_numbers_round_trip_from_goal_to_task_launch(self):
        ids = {"0": ["1e-08"]}
        owner = yaml.safe_load(self.input.read_text())
        owner["training"] = {"sample_ids_by_rank": ids}
        self.input.write_bytes(canonical(owner))

        profiles = {
            "fixture-adam": {
                "optimizer": {"name": "fixture-adam", "config": {"eps": 1e-8, "betas": [0.9, 0.999]}},
                "scheduler": {"name": "fixture-cosine", "config": {"minimum_lr": 3e-7}},
            },
            "fixture-rms": {
                "optimizer": {"name": "fixture-rms", "config": {"eps": 2.5e-9, "momentum": 0.85}},
                "scheduler": {"name": "fixture-linear", "config": {"floor": 6e-10}},
            },
        }
        self.config.write_bytes(canonical(profiles))
        self.entry.write_text(FIXTURE + """
expected = json.loads(Path(args.config).read_text())[training["optimizer"]["name"]]
assert training["optimizer"] == expected["optimizer"], "optimizer lost numeric types before launch"
assert training["scheduler"] == expected["scheduler"], "scheduler lost numeric types before launch"
assert training["sample_ids_by_rank"] == {"0": ["1e-08"]}
""")
        self.inspect()
        generated = self.inspection / "analysis.template.yaml"
        self.assertIn("- 1e-08", generated.read_text())
        from_template = load_mapping(generated, "analysis template")["task"]["training"]
        self.assertEqual(from_template["sample_ids_by_rank"], ids)

        for index, (name, profile) in enumerate(profiles.items()):
            with self.subTest(optimizer=name):
                analysis = self.analysis()
                value = yaml.safe_load(analysis.read_text())
                value["task"]["training"].update(profile, sample_ids_by_rank=ids)
                if index == 0:
                    analysis.write_bytes(canonical(value))  # JSON content in a .yaml file
                else:
                    analysis.write_text(yaml.safe_dump(value))
                _, output = self.formulate(analysis, self.root / f"formulated-{index}")
                task_path = output / "task.yaml"
                task = load_task(task_path)
                self.assertEqual(task["training"]["optimizer"], profile["optimizer"])
                self.assertEqual(task["training"]["scheduler"], profile["scheduler"])
                self.assertEqual(task["training"]["sample_ids_by_rank"], ids)

                result = subprocess.run(
                    [sys.executable, "-B", "-m", "task", "prepare",
                     "--task", str(task_path), "--output", str(self.root / f"frozen-{index}")],
                    cwd=ROOT, env=self.task_env, capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_inspect_reports_missing_inputs_and_refuses_overwrite(self):
        partial = self.root / "partial.yaml"
        partial.write_text("model: incomplete\n")
        result = self.cli("inspect", "--input", partial, "--output", self.inspection)
        self.assertEqual(result.returncode, 0)
        inspection = json.loads((self.inspection / "inspection.json").read_text())
        self.assertEqual(inspection["status"], "NEEDS_INPUT")
        ids = {item["id"] for item in inspection["questions"]}
        self.assertIn("missing_base_paths", ids)
        self.assertIn("missing_write_paths", ids)
        self.assertIn("missing_transplant_path", ids)
        self.assertIn("missing_ckpt", ids)
        self.assertIn("missing_datasets", ids)
        self.assertIn("missing_base_env", ids)
        before = (self.inspection / "inspection.json").read_bytes()
        result = self.cli("inspect", "--input", partial, "--output", self.inspection,
                          expected=2)
        self.assertIn("already exists", result.stderr)
        self.assertEqual((self.inspection / "inspection.json").read_bytes(), before)

        duplicate = self.root / "duplicate.yaml"
        duplicate.write_text("model: first\nmodel: second\n")
        result = self.cli("inspect", "--input", duplicate,
                          "--output", self.root / "duplicate-output", expected=2)
        self.assertIn("duplicate task key", result.stderr)
        self.assertFalse((self.root / "duplicate-output").exists())

    def test_task_schema_defaults_to_current_and_rejects_legacy(self):
        self.inspect()
        path = self.analysis()
        value = yaml.safe_load(path.read_text())
        value["task"]["schema_version"] = "1"
        path.write_text(yaml.safe_dump(value))
        result, output = self.formulate(path, expected=2)
        self.assertIn("unsupported schema_version", result.stderr)
        self.assertFalse(output.exists())
        del value["task"]["schema_version"]
        path.write_text(yaml.safe_dump(value))
        self.formulate(path)
        self.assertEqual(load_task(output / "task.yaml")["schema_version"], "2")

    def test_formulate_fails_closed_on_stale_source_and_schema_disagreement(self):
        _, inspection = self.inspect()
        self.assertEqual(inspection["blocking_questions"], 0)
        analysis = self.analysis()
        original = self.entry.read_text()
        self.entry.write_text(original + "\n# changed after inspection\n")
        result, output = self.formulate(analysis, expected=2)
        self.assertIn("changed since inspection", result.stderr)
        self.assertFalse(output.exists())

        self.entry.write_text(original)
        mismatch = self.analysis(model="different-model")
        result, output = self.formulate(mismatch, expected=2)
        self.assertIn("disagrees with inspected model", result.stderr)
        self.assertFalse(output.exists())

        unknown = yaml.safe_load(analysis.read_text())
        unknown["unexpected"] = True
        path = self.root / "unknown-analysis.yaml"
        path.write_text(yaml.safe_dump(unknown, sort_keys=False))
        result, output = self.formulate(path, expected=2)
        self.assertIn("unknown fields", result.stderr)
        self.assertFalse(output.exists())

    def test_formulate_requires_an_explicit_answer_for_entry_ambiguity(self):
        alternate = self.base / "finetune.py"
        alternate.write_text("# second training entry\n")
        other = self.base / "other.py"
        other.write_text("# not a discovered entry\n")
        _, inspection = self.inspect()
        self.assertEqual(inspection["status"], "NEEDS_INPUT")
        self.assertIn("select_training_entry",
                      {item["id"] for item in inspection["questions"]})
        analysis = self.analysis(entry=other)
        result, output = self.formulate(analysis, expected=2)
        self.assertIn("select_training_entry", result.stderr)
        self.assertFalse(output.exists())

        value = yaml.safe_load(analysis.read_text())
        value["answers"] = {"select_training_entry": str(alternate)}
        path = self.root / "answered-analysis.yaml"
        path.write_text(yaml.safe_dump(value, sort_keys=False))
        result, output = self.formulate(path)
        self.assertEqual(result.returncode, 0)
        task = load_task(output / "task.yaml")
        self.assertEqual(task["base_launch"]["entrypoint"], str(other))

    def test_analysis_cannot_expand_drop_or_duplicate_owner_write_paths(self):
        self.inspect()
        path = self.analysis()
        value = yaml.safe_load(path.read_text())
        for writes in (["model", "WORK_LOG.md", "src"], ["model"], ["model", "model", "WORK_LOG.md"]):
            with self.subTest(writes=writes):
                value["task"]["write_paths"] = writes
                path.write_text(yaml.safe_dump(value))
                result, output = self.formulate(path, expected=2)
                self.assertIn("exactly match", result.stderr)
                self.assertFalse(output.exists())

    def test_owner_plan_is_preserved_and_cannot_be_changed_via_inspection(self):
        owner = yaml.safe_load(self.input.read_text())
        owner["placement"] = {"model_key": "fixture", "paths": {"model": "model", "WORK_LOG.md": "log"}}
        self.input.write_text(yaml.safe_dump(owner))
        _, inspected = self.inspect()
        path = self.analysis()
        _, output = self.formulate(path)
        self.assertEqual(load_task(output / "task.yaml")["placement"], owner["placement"])
        inspected["owner_inputs"]["placement"] = None
        (self.inspection / "inspection.json").write_text(json.dumps(inspected))
        result, _ = self.formulate(path, output=self.root / "tampered", expected=2)
        self.assertIn("differs from the owner input", result.stderr)

    def test_formulate_never_overwrites_a_previous_result(self):
        self.inspect()
        analysis = self.analysis()
        _, output = self.formulate(analysis)
        task_before = (output / "task.yaml").read_bytes()
        result, _ = self.formulate(analysis, output=output, expected=2)
        self.assertIn("already exists", result.stderr)
        self.assertEqual((output / "task.yaml").read_bytes(), task_before)


if __name__ == "__main__":
    unittest.main()
