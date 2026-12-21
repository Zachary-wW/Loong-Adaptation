"""CPU-only checks for the owner-bound GigaBrain staging CLI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[3]
STAGE = ROOT / "recipes/giga-brain07/stage_binding.py"
TEMPLATE = ROOT / "recipes/giga-brain07/task.template.yaml"

CPU_TRAINER = '''
import os
from pathlib import Path
from types import SimpleNamespace

class DefaultSampler:
    epoch = 0

class Loss:
    ndim = 0

    def __init__(self, value):
        self.value = value

    def detach(self):
        return self

    def item(self):
        return self.value

class Trainer:
    def __init__(self, **kwargs):
        cpu = os.environ.get("ACCELERATE_USE_CPU") == "true"
        self.accelerator = SimpleNamespace(
            device="cpu" if cpu else "cuda:0", num_processes=1, process_index=0,
            distributed_type="NO" if cpu else "FSDP", is_fsdp2=not cpu,
            mixed_precision="no", sync_gradients=True,
            backward=lambda loss: None, prepare_data_loader=lambda loader: loader,
        )
        self.num_processes = self.gradient_accumulation_steps = 1
        self.process_index = 0
        self.distributed_type = self.accelerator.distributed_type
        self.optimizer = SimpleNamespace(
            param_groups=[{"lr": 2.5e-5}], step_was_skipped=False,
            step=lambda: None, zero_grad=lambda: None,
        )
        self.scheduler = SimpleNamespace(last_epoch=0, step=self.advance_scheduler)

    @classmethod
    def load(cls, config):
        assert os.environ.get("MODELADAPTER_CONTRACT"), "CPU planner must not load training"
        return cls(**config['train'])

    def advance_scheduler(self):
        self.scheduler.last_epoch += 1

    def forward_step(self, batch):
        return Loss(0.123456789876543 + batch["index"][0])

    def get_dataloaders(self, data):
        assert data["synced"], "missing native state input sync"
        class Loader:
            dataset = object()
            batch_sampler = SimpleNamespace(sampler=DefaultSampler())

            def __iter__(self):
                for index in (7, 11, 7):
                    yield {"index": [index]}
                raise AssertionError("CPU planner or native window consumed an extra batch")
        return Loader()
'''

CPU_OFFICIAL = '''
import argparse
from itertools import islice
from pathlib import Path

from giga_train import load_config
from gigabrain07 import GigaBrain07Trainer, _sync_state_input_config

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
config = load_config(parser.parse_args().config)
trainer = GigaBrain07Trainer.load(config)
data = config["dataloaders"]["train"]
_sync_state_input_config(data, config["models"])
for current, batch in enumerate(islice(trainer.get_dataloaders(data), config["train"]["max_steps"]), 1):
    trainer.cur_step = current
    loss = trainer.forward_step(batch)
    trainer.accelerator.backward(loss)
    trainer.optimizer.step()
    trainer.scheduler.step()
    trainer.optimizer.zero_grad()
checkpoint = Path(config.project_dir) / "models/checkpoint-test/weights"
checkpoint.parent.mkdir(parents=True)
checkpoint.write_bytes(b"CPU fixture checkpoint")
'''


class StageBindingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="stage-binding-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.artifacts = self.root / "artifacts"
        self.docker = self.root / "docker"
        self.cuda_include = self.root / "cuda/include"
        self.cuda_include.mkdir(parents=True)
        (self.cuda_include / "cuda.h").write_text("/* fixture */\n")
        self.ptxas = self.cuda_include.parent / "bin/ptxas"
        self.ptxas.parent.mkdir()
        self.ptxas.write_text("#!/bin/dash\nexit 0\n")
        self.ptxas.chmod(0o755)
        self.cuda_include_alias = self.root / "cuda-include"
        self.cuda_include_alias.symlink_to(self.cuda_include)

        for name in ("giga-brain-0", "giga-train", "giga-datasets", "giga-models"):
            source = self.artifacts / name
            source.mkdir(parents=True)
            (source / "SOURCE.txt").write_text(name)
        model = self.artifacts / "giga-brain-0"
        (model / "scripts").mkdir()
        (model / "scripts/train.py").write_text("print('native entrypoint')\n")
        (model / "configs").mkdir()
        (model / "configs/giga_brain_0_07_a2d_finetune.py").write_text("CONFIG = True\n")
        shims = self.artifacts / "envs/gb0_shims"
        shims.mkdir(parents=True)
        (shims / "README").write_text("fixture shims\n")

        dataset = self.artifacts / "data/agibot-world/AgiBotWorldLerobot_v30/agibotworld/task_327"
        dataset.mkdir(parents=True)
        (dataset / "meta").mkdir()
        (dataset / "meta/info.json").write_text('{"episodes": 1}\n')
        norm_stats = self.artifacts / "data/agibot-world/AgiBotWorldLerobot/agibot_a2d_norm_stats.json"
        norm_stats.parent.mkdir(parents=True)
        norm_stats.write_text("{}\n")
        for relative in (
            "ckpt/open-gigaai/GigaBrain-0.7-3.5B-Base/config.json",
            "ckpt/paligemma-3b-pt-224/tokenizer.model",
            "ckpt/physical-intelligence/fast/tokenizer.json",
        ):
            path = self.artifacts / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("fixture\n")

        (self.docker / "configs/native_a2d_one_step").mkdir(parents=True)
        (self.docker / "configs/native_a2d_one_step/config.json").write_text(json.dumps({
            "train": {
                "max_steps": 1, "mixed_precision": "no", "seed": 6666,
                "gradient_accumulation_steps": 1,
            },
            "launch": {"gpu_ids": [0]},
            "dataloaders": {"train": {
                "batch_size_per_gpu": 1, "num_workers": 0,
                "persistent_workers": False,
                "data_or_config": [{"data_path": str(dataset)}],
                "transform": {
                    "norm_cfg": {"norm_stats_path": {"0": str(norm_stats), "1": str(norm_stats)}},
                    "prompt_cfg": {
                        "tokenizer_model_path": str(self.artifacts / "ckpt/paligemma-3b-pt-224"),
                        "fast_tokenizer_path": str(self.artifacts / "ckpt/physical-intelligence/fast"),
                    },
                },
            }},
            "models": {"pretrained": str(self.artifacts / "ckpt/open-gigaai/GigaBrain-0.7-3.5B-Base")},
            "optimizers": {
                "type": "AdamW", "betas": ["__tuple__", 0.9, 0.95], "lr": 2.5e-5,
                "eps": 1e-8, "weight_decay": 1e-10,
            },
            "schedulers": {
                "type": "WarmupCosineScheduler", "warmup_steps": 10,
                "decay_steps": 300, "end_value": 0.1,
            },
        }))
        (self.docker / "target").mkdir()
        for role in ("base", "target"):
            executable = self.docker / "envs" / role / "bin/python"
            executable.parent.mkdir(parents=True)
            executable.symlink_to(sys.executable)

        self.probe = model / "probe.py"
        self.probe.write_text("print('probe')\n")
        self.sample_plan = self.root / "sample-plan.json"
        self.output = self.root / "bound-task.yaml"
        self.target = self.root / "LoongForge"
        self.target.mkdir()
        for package in ("loongforge/models/embodied", "loongforge/data/embodied", "configs/models", "examples"):
            (self.target / package / "peer").mkdir(parents=True)
        (self.target / "loongforge/models/embodied/registry.py").touch()
        (self.target / "loongforge/models/catalog.py").write_text("models = {}\\n")
        self.input_task = self.root / "owner-task.yaml"
        self.write_task_input()
        self.write_sample_plan()

    def write_sample_plan(self):
        from unittest.mock import patch
        with patch.object(sys, "path", [str(STAGE.parent), *sys.path]):
            from stage_binding import load_task_input, plan_inputs_for, provenance
        config = self.docker / "configs/native_a2d_one_step/config.json"
        inputs = plan_inputs_for(load_task_input(self.input_task))
        self.sample_plan.write_text(json.dumps({
            "schema_version": "2", "steps": 1, "start_step": 0,
            "sample_ids_by_rank": {"0": ["explicit-sample-0"]},
            "provenance": provenance(config, config.read_bytes(), inputs),
        }))

    def task_input_value(self) -> dict[str, object]:
        return {
            "model": "giga-brain0.7",
            "base_paths": [
                str(self.artifacts / name)
                for name in ("giga-brain-0", "giga-train", "giga-datasets", "giga-models")
            ],
            "transplant_path": str(self.target),
            "landing_dir": "loongforge/models/embodied/giga_brain07",
            "scope": "all",
            "base_env": str(self.docker / "envs/base/bin/python"),
            "target_env": str(self.docker / "envs/target/bin/python"),
            "tokenizer": str(self.artifacts / "ckpt/paligemma-3b-pt-224"),
            "ckpt": str(self.artifacts / "ckpt/open-gigaai/GigaBrain-0.7-3.5B-Base"),
            "datasets": str(
                self.artifacts
                / "data/agibot-world/AgiBotWorldLerobot_v30/agibotworld/task_327"
            ),
        }

    def write_task_input(self, **changes: object) -> None:
        value = {**self.task_input_value(), **changes}
        self.input_task.write_text(yaml.safe_dump(value, sort_keys=False))

    def run_task_cli(
        self, *extra: str, output: Path | None = None
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                str(STAGE),
                *([] if "--allocation" in extra else ["--devices", "3", "--min-free-memory-mib", "4096"]),
                "--config", str(self.docker / "configs/native_a2d_one_step/config.json"),
                "--steps", "1", "--base-repetitions", "2", "--target-repetitions", "1",
                "--docker-root", str(self.root / ("stage-" + (output or self.output).name)),
                "--task",
                str(self.input_task),
                "--sample-plan",
                str(self.sample_plan),
                "--output",
                str(output or self.output),
                "--probe",
                str(self.probe),
                "--cuda-include",
                str(self.cuda_include),
                *extra,
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def setup_window(self) -> tuple[Path, Path]:
        self.probe = STAGE.with_name("native_giga07.py")
        model = self.artifacts / "giga-brain-0"
        train = self.artifacts / "giga-train/giga_train"
        (train / "trainers").mkdir(parents=True)
        (train / "trainers/trainer.py").write_text(CPU_TRAINER)
        (train / "__init__.py").write_text('''
import json
from pathlib import Path

class Config(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__

    def save(self, output):
        Path(output).write_text(json.dumps(self))

def load_config(path):
    config = Config(json.loads(Path(path).read_text()))
    betas = config['optimizers']['betas']
    if betas[0] == '__tuple__':
        config['optimizers']['betas'] = betas[1:]
    return config
''')
        (model / "gigabrain07.py").write_text('''
from giga_train.trainers.trainer import Trainer as GigaBrain07Trainer
def _sync_state_input_config(data, model):
    data["synced"] = True
GigaBrain07Trainer.__module__ = __name__
''')
        (model / "scripts/train.py").write_text(CPU_OFFICIAL)
        (self.artifacts / "envs/gb0_shims/torch.py").write_text('''
from types import SimpleNamespace
cuda = SimpleNamespace(is_available=lambda: False)
''')
        config = self.root / "owner-approved.json"
        value = json.loads((self.docker / "configs/native_a2d_one_step/config.json").read_text())
        value["train"]["max_steps"] = 3
        value["runners"] = ["gigabrain07.GigaBrain07Trainer"]
        config.write_text(json.dumps(value))
        self.sample_plan.unlink()
        return config, self.root / "stage"

    def collect_plan(self, config: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run([
            sys.executable, "-B", str(STAGE.with_name("collect_sample_plan.py")),
            "--task", str(self.input_task),
            "--steps", "3", "--config", str(config), "--output", str(self.sample_plan),
        ], cwd=ROOT, capture_output=True, text=True, timeout=30)

    def bind_window(self, config: Path, stage: Path, *extra: str) -> subprocess.CompletedProcess[str]:
        return self.run_task_cli(
            "--config", str(config), "--docker-root", str(stage),
            "--steps", "3", "--base-repetitions", "2", "--target-repetitions", "1", *extra,
        )

    def test_normalize_output_paths_before_creating_directories(self):
        config, stage = self.setup_window()
        transient = self.target / "must-not-create"
        outside = transient / ".." / ".."
        self.sample_plan = outside / "sample-plan.json"
        result = self.collect_plan(config)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(transient.exists())
        self.sample_plan = self.root / "sample-plan.json"
        result = self.bind_window(config, outside / stage.name, "--output", str(outside / self.output.name))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(self.output.is_file())
        self.assertTrue(stage.is_dir())
        self.assertFalse(transient.exists())

    def test_dangling_output_links_are_rejected(self):
        config, stage = self.setup_window()
        destination = self.root / "missing"
        self.sample_plan.symlink_to(destination)
        self.assertEqual(self.collect_plan(config).returncode, 2)
        self.sample_plan.unlink()
        self.assertEqual(self.collect_plan(config).returncode, 0)
        self.output.symlink_to(destination)
        self.assertEqual(self.bind_window(config, stage).returncode, 2)
        self.assertFalse(stage.exists())
        self.assertFalse(destination.exists())

    def native_config_source(self, *, launch=None):
        config, _ = self.setup_window()
        value = json.loads(config.read_text())
        value["optimizers"]["betas"] = tuple(value["optimizers"]["betas"][1:])
        value["launch"].update(launch or {})
        value["dataloaders"]["train"]["transform"]["image_cfg"] = {"enable_image_aug": True}
        value["dataloaders"]["train"].update(num_workers=4, persistent_workers=True, prefetch_factor=2)
        source = self.artifacts / "giga-brain-0/configs/giga_brain_0_07_a2d_finetune.py"
        source.write_text("import os\nconfig = " + repr(value))
        return source

    def prepare_plan(self, output, *extra):
        return subprocess.run([sys.executable, "-B", str(STAGE.with_name("prepare_config.py")),
                               "--task", str(self.input_task), "--output", str(output), "--steps", "3",
                               *extra],
                              cwd=ROOT, capture_output=True, text=True, timeout=30)

    def test_reference_through_precision_plan_to_bound_task(self):
        dest = self.root / "plans"
        self.native_config_source()
        result = self.prepare_plan(dest)
        self.assertEqual(result.returncode, 0, result.stderr)
        approved = dest / "precision.json"
        loader = json.loads((dest / "performance.json").read_text())["dataloaders"]["train"]
        self.assertEqual((loader["num_workers"], loader["prefetch_factor"]), (4, 2))
        self.assertIsNone(json.loads(approved.read_text())["dataloaders"]["train"]["prefetch_factor"])
        self.assertIn("dataloaders.train.prefetch_factor", {
            row["field"] for row in json.loads((dest / "audit.json").read_text())["changes"]["precision"]})
        result = self.collect_plan(approved)
        self.assertEqual(result.returncode, 0, result.stderr)
        result = self.bind_window(approved, self.root / "stage")
        self.assertEqual(result.returncode, 0, result.stderr)
        task = yaml.safe_load(self.output.read_text())
        self.assertEqual(task["training"]["sample_ids_by_rank"], {"0": ["7", "11", "7"]})
        self.assertEqual(task["placement"]["paths"][task["landing_dir"]], "model")
        self.assertEqual(task["assets"]["approved_config"]["path"], str(approved))

    def test_invalid_launcher_does_not_publish_plans(self):
        dest = self.root / "plans"
        self.native_config_source(launch={"distributed_type": "FSDP", "fsdp_config": {"fsdp_version": 1}})
        result = self.prepare_plan(dest)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("fsdp_version", result.stderr)
        self.assertFalse(dest.exists())

    def test_explicit_next_token_prediction_changes_only_derived_models(self):
        self.native_config_source()
        checkpoint_config = Path(self.task_input_value()["ckpt"]) / "config.json"
        checkpoint_config.unlink()
        default = self.root / "default"
        result = self.prepare_plan(default)
        self.assertEqual(result.returncode, 0, result.stderr)
        checkpoint_config.write_bytes(b'{ "enable_next_token_prediction": true }\n')
        dest = self.root / "explicit"
        result = self.prepare_plan(dest, "--explicit-next-token-prediction")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((dest / "reference.json").read_bytes(), (default / "reference.json").read_bytes())

        field = "enable_next_token_prediction"
        audit = json.loads((dest / "audit.json").read_bytes())
        default_audit = json.loads((default / "audit.json").read_bytes())
        self.assertEqual(audit["sources_sha256"], {
            **default_audit["sources_sha256"],
            str(checkpoint_config): sha256(checkpoint_config.read_bytes()).hexdigest(),
        })
        self.assertIn("process_model", audit["override_reasons"][f"models.{field}"])
        for variant in ("precision", "performance"):
            expected = json.loads((default / f"{variant}.json").read_bytes())
            self.assertEqual(expected["models"], {"pretrained": str(checkpoint_config.parent)})
            expected["models"][field] = True
            actual = json.loads((dest / f"{variant}.json").read_bytes())
            self.assertIs(actual["models"][field], True)
            self.assertEqual(actual, expected)
            self.assertEqual(audit["changes"][variant], default_audit["changes"][variant] + [
                {"field": f"models.{field}", "reference": None, "planned": True},
            ])

    def test_explicit_next_token_prediction_rejects_unverified_inputs_without_publication(self):
        source = self.native_config_source()
        original = source.read_text()
        checkpoint = self.task_input_value()["ckpt"]
        checkpoint_config = Path(checkpoint) / "config.json"
        dest = self.root / "explicit"

        def reject(message):
            result = self.prepare_plan(dest, "--explicit-next-token-prediction")
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn(message, result.stderr)
            self.assertFalse(dest.exists())

        checkpoint_config.unlink()
        reject("config.json")
        for raw in (b"[]", b"{}", b'{"enable_next_token_prediction": false}',
                    b'{"enable_next_token_prediction": 1}', b'{"enable_next_token_prediction": "true"}'):
            with self.subTest(checkpoint_config=raw):
                checkpoint_config.write_bytes(raw)
                reject("must explicitly set enable_next_token_prediction to true")
        checkpoint_config.write_bytes(b'{"enable_next_token_prediction": false, "enable_next_token_prediction": true}')
        reject("duplicate JSON key")

        checkpoint_config.write_bytes(b'{"enable_next_token_prediction": true}')
        other = self.root / "other-checkpoint"
        other.mkdir()
        (other / "config.json").write_bytes(checkpoint_config.read_bytes())
        for models, diagnostic in (
            ({"pretrained": str(other)}, "must match the owner checkpoint path"),
            ({"pretrained": checkpoint + "/."}, "must match the owner checkpoint path"),
            ({"pretrained": checkpoint, "enable_next_token_prediction": False}, "requires models with only pretrained"),
            ({"pretrained": checkpoint, "vision_in_channels": 3}, "requires models with only pretrained"),
        ):
            with self.subTest(models=models):
                source.write_text(original.replace(repr({"pretrained": checkpoint}), repr(models)))
                reject(diagnostic)
        source.write_text(original.replace("'gradient_accumulation_steps': 1", "'gradient_accumulation_steps': 2"))
        reject("train/gradient_accumulation_steps differs")
        source.write_text(original)
        checkpoint_config.unlink()
        checkpoint_config.symlink_to(other / "config.json")
        reject("config.json must be a regular file")

    def test_direct_json_cannot_override_training_semantics(self):
        config, stage = self.setup_window()
        raw = json.loads(config.read_text())
        for section, name, value in [
            ("launch", "distributed_type", "DEEPSPEED"), ("launch", "num_machines", 2),
            ("launch", "num_processes", 2), ("train", "activation_checkpointing", "false"),
            ("train", "activation_checkpointing", True), ("train", "world_size", True),
        ]:
            with self.subTest(field=name, value=value):
                self.sample_plan = self.root / f"bad-{name}-{value}.json"
                config.write_text(json.dumps({**raw, section: {**raw[section], name: value}}))
                result = self.collect_plan(config)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertFalse(self.sample_plan.exists())
                self.assertFalse(stage.exists())

    def test_native_plan_bind_and_cpu_fixture_round_trip(self) -> None:
        self.native_config_source()
        checkpoint = Path(self.task_input_value()["ckpt"])
        (checkpoint / "config.json").write_text('{"enable_next_token_prediction": true}\n')
        plans = self.root / "explicit"
        result = self.prepare_plan(plans, "--explicit-next-token-prediction")
        self.assertEqual(result.returncode, 0, result.stderr)
        config, stage = plans / "precision.json", self.root / "stage"
        expected_models = {"pretrained": str(checkpoint), "enable_next_token_prediction": True}
        approved = config.read_bytes()
        result = self.collect_plan(config)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        plan = json.loads(self.sample_plan.read_text())
        self.assertEqual(plan["schema_version"], "2")
        self.assertEqual(plan["sample_ids_by_rank"], {"0": ["7", "11", "7"]})
        result = self.bind_window(config, stage)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        task = yaml.safe_load(self.output.read_text())
        self.assertEqual(task["schema_version"], "2")
        self.assertEqual(task["evidence_kind"], "official_base")
        self.assertEqual(task["training"]["sample_ids_by_rank"], plan["sample_ids_by_rank"])
        self.assertEqual(task["comparison"], {
            "base_repetitions": 2, "target_repetitions": 1,
            "rule": {"kind": "absolute_difference", "metric": "total_loss", "atol": 0.01, "inclusive": False},
        })
        self.assertEqual(task["target_launch"]["status"], "pending_candidate")
        self.assertEqual(task["base_launch"]["artifacts"], ["checkpoint.json", "native-observation.json"])
        self.assertEqual(config.read_bytes(), approved)
        self.assertEqual(task["assets"]["approved_config"]["path"], str(config))
        self.assertEqual(task["assets"]["config"]["version"], "native_a2d_v2-bound")
        self.assertEqual(task["assets"]["approved_config"]["version"], "native_a2d_v2-approved")
        stage_root = Path(task["assets"]["config"]["path"]).parent
        staged_plan = stage_root / "sample-plan.json"
        self.assertEqual(staged_plan.read_bytes(), self.sample_plan.read_bytes())
        self.assertEqual((stage_root / "approved-config.json").read_bytes(), approved)
        self.assertEqual(json.loads(Path(task["assets"]["config"]["path"]).read_bytes())["models"], expected_models)

        # Use the real task CLI and staged collector in a separate CPU contract.
        # The fixture's native doubles report accelerator fields, but never use CUDA.
        task["evidence_kind"] = "local_fixture"
        task["budget"].update(gpus=0, max_gpu_hours=0)
        task["base_launch"]["entrypoint"] = task["assets"]["probe"]["path"]
        task["base_launch"]["args"].remove("{probe}")
        task["base_launch"]["env"].pop("CUDA_VISIBLE_DEVICES")
        fixture_task = self.root / "fixture-task.yaml"
        fixture_task.write_text(yaml.safe_dump(task))
        frozen = self.root / "fixture-frozen"

        def task_cli(action, expected=0):
            args = ["--frozen", str(frozen)] if action == "verify" else [
                "--task", str(fixture_task), "--output", str(frozen), "--allow-fixture",
            ]
            result = subprocess.run([str(ROOT / "scripts/run.sh"), action, *args], cwd=ROOT,
                                    capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
            return result

        task_cli("preflight")
        result = json.loads(task_cli("prepare").stdout)
        self.assertEqual(result["evidence_kind"], "local_fixture")
        self.assertFalse(result["formal_acceptance"])
        task_cli("verify")
        for repetition in ("run-001", "run-002"):
            run = frozen / "baseline" / repetition
            effective, = run.rglob("native-effective-config.json")
            self.assertEqual(json.loads(effective.read_bytes())["models"], expected_models)
            metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
            self.assertEqual(metrics, [
                {"step": step, "rank": 0, "metrics": {"total_loss": loss}}
                for step, loss in enumerate([7.123456789876543, 11.123456789876543, 7.123456789876543])
            ])
            native = json.loads((run / "native-observation.json").read_text())
            self.assertEqual(native["sample_plan"]["sha256"], sha256(staged_plan.read_bytes()).hexdigest())
            self.assertEqual(native["sample_events"], [
                {"ordinal": step + 1, "step": step, "rank": 0, "identity": identity}
                for step, identity in enumerate(["7", "11", "7"])
            ])
            self.assertTrue(json.loads((run / "checkpoint.json").read_text())["files"])
        for path in (config, staged_plan, checkpoint / "config.json"):
            original = path.read_bytes()
            path.write_bytes(original + b"\n")
            self.assertIn("immutable input changed", task_cli("verify", expected=2).stderr)
            path.write_bytes(original)

    def test_binding_rejects_unapproved_inputs_and_excess_repetitions(self) -> None:
        config, stage = self.setup_window()
        result = self.collect_plan(config)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        result = self.bind_window(config, stage, "--base-repetitions", "3")
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("budget cap", result.stderr)
        self.assertFalse(stage.exists())
        self.assertEqual(self.bind_window(config, self.artifacts / "stage").returncode, 2)
        self.assertFalse((self.artifacts / "stage").exists())
        raw = config.read_bytes()
        for path in (config, self.artifacts / "giga-train/SOURCE.txt"):
            original = path.read_bytes()
            path.write_bytes(original + b"\n")
            result = self.bind_window(config, stage)
            self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
            self.assertIn("provenance differs", result.stderr)
            self.assertFalse(self.output.exists())
            path.write_bytes(original)
        self.assertEqual(config.read_bytes(), raw)
        result = self.bind_window(config, stage, "--target-repetitions", "3")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        task = yaml.safe_load(self.output.read_text())
        self.assertEqual(task["comparison"]["base_repetitions"], 2)
        self.assertEqual(task["comparison"]["target_repetitions"], 3)
        self.assertEqual(task["budget"]["max_base_runs"], 2)

    def test_short_loader_publishes_no_plan(self) -> None:
        config, _ = self.setup_window()
        trainer = self.artifacts / "giga-train/giga_train/trainers/trainer.py"
        trainer.write_text(trainer.read_text().replace("for index in (7, 11, 7):", "for index in (7, 11):")
                           .replace('raise AssertionError("CPU planner or native window consumed an extra batch")', "return"))
        result = self.collect_plan(config)
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("ended before step 2", result.stderr)
        self.assertFalse(self.sample_plan.exists())

    def test_generates_bound_task_with_real_probe_arguments(self) -> None:
        template_before = TEMPLATE.read_bytes()
        result = self.run_task_cli()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("BOUND_TASK_WRITTEN", result.stdout)

        task = yaml.safe_load(self.output.read_text())
        self.assertEqual(task["schema_version"], "2")
        self.assertEqual(task["evidence_kind"], "official_base")
        self.assertEqual(task["training"]["sample_ids_by_rank"], {"0": ["explicit-sample-0"]})
        self.assertEqual(task["training"]["precision"], "fp32")
        self.assertEqual(task["training"]["steps"], 1)
        self.assertEqual(task["comparison"]["base_repetitions"], 2)
        self.assertEqual(
            task["base_launch"]["args"],
            [
                "{probe}",
                "--config",
                "{config}",
                "--entrypoint",
                str(self.artifacts / "giga-brain-0/scripts/train.py"),
                "--output",
                "{output_dir}",
            ],
        )
        pinned = {Path(item["path"]).name: item for item in task["base_paths"]}
        for name in ("giga-models", "giga-datasets", "giga-brain-0", "giga-train"):
            self.assertEqual(task["assets"][f"native-{name}"], pinned[name])
        self.assertEqual(TEMPLATE.read_bytes(), template_before)
        template = yaml.safe_load(template_before)
        self.assertEqual(template.keys(), task.keys())
        for key in ("training", "comparison", "assets"):
            self.assertEqual(template[key].keys(), task[key].keys())
        self.assertEqual(template["schema_version"], task["schema_version"])
        self.assertEqual(template["metrics"], task["metrics"])
        self.assertEqual(template["comparison"]["rule"], task["comparison"]["rule"])

    def test_owner_task_binds_single_worker_fsdp2_launcher_and_preserves_floats(self) -> None:
        result = self.run_task_cli()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

        from task.preflight import fingerprint
        from task.schema import load

        task = load(self.output)
        launch = task["base_launch"]
        collector = Path(task["assets"]["probe"]["path"])
        launcher = Path(launch["entrypoint"])
        self.assertEqual(launcher, collector.with_name("launch_fsdp2.py"))
        self.assertEqual(launch["args"][0], "{probe}")
        from unittest.mock import patch
        import runpy

        args = [str(collector), "--config", task["assets"]["config"]["path"]]
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "3"}), patch.object(sys, "argv", [str(launcher), *args]), patch("os.execv") as execv, \
                patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0)) as compile_probe:
            with self.assertRaises(SystemExit):
                runpy.run_path(str(launcher), run_name="__main__")
        self.assertEqual(compile_probe.call_args.args[0][-1], "--check-cuda-build")
        executable, command = execv.call_args.args
        self.assertEqual(executable, sys.executable)
        self.assertEqual(command[3:6], ["-m", "accelerate.commands.launch", "--use_fsdp"])
        for flag, value in (("--fsdp_version", "2"), ("--num_processes", "1"), ("--gpu_ids", "3")):
            self.assertEqual(command[command.index(flag) + 1], value)
        self.assertEqual(command[-len(args):], args)
        thread_flag = command[command.index("--num_cpu_threads_per_process") + 1]
        self.assertEqual(thread_flag, "2")
        self.assertEqual(
            tuple(launch["env"].get(key) for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")),
            (thread_flag, thread_flag),
        )
        self.assertIn("/usr/sbin", launch["env"]["PATH"].split(os.pathsep))
        stage = next(item for item in task["base_paths"] if item["path"] == str(launcher.parent))
        self.assertEqual(stage["sha256"], fingerprint(launcher.parent))
        optimizer = task["training"]["optimizer"]["config"]
        for key, expected in {"lr": 2.5e-5, "eps": 1e-8, "weight_decay": 1e-10}.items():
            self.assertIs(type(optimizer[key]), float)
            self.assertEqual(optimizer[key], expected)

    def test_launcher_does_not_start_accelerate_after_cuda_build_failure(self) -> None:
        import runpy
        from unittest.mock import patch

        launcher = STAGE.with_name("launch_fsdp2.py")
        main = runpy.run_path(str(launcher))["main"]
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "3"}), patch("subprocess.run", return_value=subprocess.CompletedProcess([], 1)), \
                patch("os.execv") as execv:
            self.assertEqual(main(["collector.py"]), 2)
        execv.assert_not_called()

    def test_cuda_probe_exposes_language_module_to_triton_jit(self):
        import runpy
        from types import ModuleType
        from unittest.mock import patch

        launch = runpy.run_path(str(STAGE.with_name("launch_fsdp2.py")))
        triton = ModuleType("triton")
        language = ModuleType("triton.language")
        language.constexpr = object()
        triton.language = language

        class KernelCaptured(Exception):
            pass

        def jit(kernel):
            self.assertIs(kernel.__globals__.get("tl"), language)
            raise KernelCaptured

        triton.jit = jit
        driver = ModuleType("triton.backends.nvidia.driver")
        driver.CudaUtils = lambda: None
        modules = {
            "torch": ModuleType("torch"),
            "triton": triton,
            "triton.language": language,
            "triton.backends.nvidia.driver": driver,
        }
        with patch.dict(sys.modules, modules), self.assertRaises(KernelCaptured):
            launch["check_cuda_build"]()

    def test_discovery_record_must_be_consistent_before_staging(self):
        allocation = self.root / "allocation.json"
        valid = {"status": "available", "devices": [2], "uuids": ["GPU-primary"], "samples": 3,
                 "min_free_memory_mib": 19000, "observed_free_mib": [20000]}
        for changes in ({"status": "idle_only"}, {"samples": 1}, {"observed_free_mib": []},
                        {"observed_free_mib": [18999]}, {"uuids": ["GPU-"]},
                        {"peak_mib": 19000, "margin_mib": 500}):
            with self.subTest(changes=changes):
                allocation.write_text(json.dumps({**valid, **changes}))
                result = self.run_task_cli("--allocation", str(allocation))
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertFalse(self.output.exists())
                self.assertFalse((self.root / ("stage-" + self.output.name)).exists())

    def test_bind_noncontiguous_allocation_and_native_hyperparameters(self):
        path = self.docker / "configs/native_a2d_one_step/config.json"
        config = json.loads(path.read_text())
        config["launch"]["gpu_ids"] = [0, 1]
        config["train"]["seed"] = 71
        config["dataloaders"]["train"]["batch_size_per_gpu"] = 2
        config["optimizers"]["lr"] = 0.00015
        config["schedulers"]["decay_steps"] = 800
        path.write_text(json.dumps(config))
        self.write_sample_plan()
        plan = json.loads(self.sample_plan.read_text())
        allocation = self.root / "allocation.json"
        allocation.write_text(json.dumps({"status": "available", "devices": [6, 2],
            "uuids": ["GPU-primary", "GPU-secondary"], "min_free_memory_mib": 19000,
            "samples": 3, "observed_free_mib": [24000, 20000]}))
        result = self.run_task_cli("--allocation", str(allocation))
        self.assertEqual(result.returncode, 2)
        self.assertIn("every allocated rank", result.stderr)
        plan["sample_ids_by_rank"] = {"0": ["a", "b"], "1": ["c", "d"]}
        self.sample_plan.write_text(json.dumps(plan))
        result = self.run_task_cli("--allocation", str(allocation))
        self.assertEqual(result.returncode, 0, result.stderr)
        task = yaml.safe_load(self.output.read_text())
        self.assertEqual(task["training"]["world_size"], 2)
        self.assertEqual(task["training"]["micro_batch_size"], 2)
        self.assertEqual(task["training"]["seed"], 71)
        self.assertEqual(task["training"]["optimizer"]["config"]["lr"], 0.00015)
        self.assertEqual(task["training"]["scheduler"]["config"]["decay_steps"], 800)
        self.assertEqual(task["base_launch"]["env"]["CUDA_VISIBLE_DEVICES"], "6,2")
        self.assertEqual(task["base_launch"]["gpu_uuids"], ["GPU-primary", "GPU-secondary"])
        self.assertEqual(task["budget"]["min_free_memory_mib"], 19000)
        self.assertEqual(task["base_launch"]["timeout_seconds"], 1800)
        self.assertEqual(json.loads(Path(task["assets"]["config"]["path"]).read_text())["launch"]["gpu_ids"], [6, 2])
        self.assertEqual(json.loads(path.read_text())["launch"]["gpu_ids"], [0, 1])

    def test_missing_probe_fails_closed(self) -> None:
        self.probe.unlink()
        result = self.run_task_cli()
        self.assertEqual(result.returncode, 2)
        self.assertIn("BLOCKED", result.stderr)
        self.assertFalse(self.output.exists())

    def test_binding_canonicalizes_cuda_include_and_refuses_a_missing_header(self) -> None:
        result = self.run_task_cli("--cuda-include", str(self.cuda_include_alias))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        task = yaml.safe_load(self.output.read_text())
        self.assertEqual(task["base_launch"]["env"]["CPATH"], str(self.cuda_include))
        (self.cuda_include / "cuda.h").unlink()
        rejected = self.root / "rejected.yaml"
        result = self.run_task_cli("--cuda-include", str(self.cuda_include_alias), output=rejected)
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("cuda.h", result.stderr)
        self.assertFalse(rejected.exists())

    def test_schema_selector_is_optional_and_cannot_enable_old_tasks(self):
        result = self.run_task_cli("--schema-version", "1")
        self.assertEqual(result.returncode, 2)
        self.assertFalse(self.output.exists())
        result = self.run_task_cli("--schema-version", "2")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(yaml.safe_load(self.output.read_text())["schema_version"], "2")

    def test_unbound_sample_list_cannot_create_task(self):
        self.sample_plan.write_text(json.dumps({"0": ["explicit-sample-0"]}))
        result = self.run_task_cli()
        self.assertEqual(result.returncode, 2)
        self.assertIn("provenance", result.stderr)
        self.assertFalse(self.output.exists())

    def test_existing_output_is_never_replaced(self) -> None:
        self.output.write_text("sentinel\n")
        result = self.run_task_cli()
        self.assertEqual(result.returncode, 2)
        self.assertIn("output already exists", result.stderr)
        self.assertEqual(self.output.read_text(), "sentinel\n")

    def test_binding_requires_executable_ptxas_from_selected_toolkit(self) -> None:
        result = self.run_task_cli("--cuda-include", str(self.cuda_include_alias))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        task = yaml.safe_load(self.output.read_text())
        self.assertEqual(task["base_launch"]["env"].get("TRITON_PTXAS_PATH"), str(self.ptxas))
        self.ptxas.chmod(0o644)
        rejected = self.root / "rejected.yaml"
        result = self.run_task_cli(output=rejected)
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("ptxas", result.stderr)
        self.assertFalse(rejected.exists())

    def test_generated_task_preflight_uses_staged_assets_and_controlled_gpu(self) -> None:
        result = self.run_task_cli()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        task_path = self.output
        fake_smi = self.root / "bin/nvidia-smi"
        fake_smi.parent.mkdir()
        fake_smi.write_text("#!/bin/dash\nprintf '3,GPU-stage-test\\n'\n")
        fake_smi.chmod(0o755)
        from task import TaskError
        from task.preflight import preflight
        from task.schema import load
        old_path = os.environ.get("PATH", "")
        os.environ["PATH"] = str(fake_smi.parent) + os.pathsep + old_path
        self.addCleanup(lambda: os.environ.__setitem__("PATH", old_path))
        task = load(task_path)
        contract = preflight(task, task_path, self.root / "preflight-output")
        self.assertEqual(contract["gpu_inventory"]["selected_uuids"], ["GPU-stage-test"])
        self.assertEqual(contract["base_launch"]["artifacts"], ["checkpoint.json", "native-observation.json"])
        self.assertTrue(any("task-stages" in item["path"] for item in contract["base_paths"]))
        self.assertTrue(any("asset-stages" in item["path"] for item in contract["base_paths"]))
        bundle = Path(next(item["path"] for item in task["base_paths"]
                           if item["version"] == "native-giga07-bound-assets"))
        staged_config = json.loads(Path(task["assets"]["config"]["path"]).read_text())
        transform = staged_config["dataloaders"]["train"]["transform"]
        self.assertTrue(transform["norm_cfg"]["norm_stats_path"]["1"].startswith(str(bundle)))
        self.assertTrue(transform["prompt_cfg"]["fast_tokenizer_path"].startswith(str(bundle)))
        for path in (bundle / "agibot_a2d_norm_stats.json", bundle / "fast/tokenizer.json"):
            original = path.read_bytes()
            path.write_text("tampered\n")
            with self.assertRaises(TaskError) as caught:
                preflight(load(task_path), task_path, self.root / "preflight-output")
            self.assertIn("digest mismatch for base_paths", str(caught.exception))
            path.write_bytes(original)

    def test_owner_task_binds_supplied_paths_and_converts_scope(self) -> None:
        (self.docker / "target").rmdir()
        supplied = self.task_input_value()
        input_before = self.input_task.read_bytes()

        result = self.run_task_cli()

        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.input_task.read_bytes(), input_before)
        self.assertEqual(json.loads(result.stdout)["scope"], "train")
        task = yaml.safe_load(self.output.read_text())
        self.assertEqual(task["scope"], "train")
        self.assertEqual(task["transplant_path"], supplied["transplant_path"])
        self.assertEqual(task["landing_dir"], supplied["landing_dir"])
        self.assertEqual(
            [item["path"] for item in task["base_paths"][:4]], supplied["base_paths"]
        )
        self.assertEqual(task["base_env"]["python"], supplied["base_env"])
        self.assertEqual(task["target_env"]["python"], supplied["target_env"])
        self.assertTrue(Path(str(supplied["base_env"])).is_symlink())
        for name, field in (
            ("dataset", "datasets"),
            ("checkpoint", "ckpt"),
            ("tokenizer", "tokenizer"),
        ):
            self.assertEqual(task["assets"][name]["path"], supplied[field])
        self.assertNotEqual(task["transplant_path"], str(self.docker / "target"))
        self.assertEqual(task["target_launch"]["status"], "pending_candidate")
        self.assertNotIn("entrypoint", task["target_launch"])
        self.assertEqual(
            task["base_launch"]["cwd"], str(self.artifacts / "giga-brain-0")
        )
        fake_smi = self.root / "owner-bin/nvidia-smi"
        fake_smi.parent.mkdir()
        fake_smi.write_text("#!/bin/dash\nprintf '3,GPU-owner-test\\n'\n")
        fake_smi.chmod(0o755)
        from task.preflight import preflight
        from task.schema import load
        old_path = os.environ.get("PATH", "")
        os.environ["PATH"] = str(fake_smi.parent) + os.pathsep + old_path
        self.addCleanup(lambda: os.environ.__setitem__("PATH", old_path))
        contract = preflight(load(self.output), self.output, self.root / "preflight-owner")
        self.assertEqual(contract["transplant_path"], str(self.target))
        self.assertEqual(contract["base_env"]["python"], supplied["base_env"])
        self.assertTrue(self.target.is_dir())

    def test_owner_task_rejects_output_overlapping_inputs(self) -> None:
        input_before = self.input_task.read_bytes()
        candidates = (
            self.input_task,
            self.artifacts
            / "data/agibot-world/AgiBotWorldLerobot_v30/agibotworld/task_327/generated.yaml",
            self.target / "generated.yaml",
        )
        for output in candidates:
            with self.subTest(output=output):
                result = self.run_task_cli(output=output)
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertIn("output overlaps an immutable input", result.stderr)
                self.assertFalse(output.exists() and output != self.input_task)
        self.assertEqual(self.input_task.read_bytes(), input_before)

    def test_owner_task_rejects_config_for_wrong_assets(self) -> None:
        config_path = self.docker / "configs/native_a2d_one_step/config.json"
        original = config_path.read_text()
        changes = (
            (
                "checkpoint",
                ("models", "pretrained"),
                str(self.root / "wrong-checkpoint"),
                "models/pretrained",
            ),
            (
                "dataset",
                ("dataloaders", "train", "data_or_config", 0, "data_path"),
                str(self.root / "wrong-dataset"),
                "dataloaders/train/data_or_config/0/data_path",
            ),
            (
                "tokenizer",
                (
                    "dataloaders",
                    "train",
                    "transform",
                    "prompt_cfg",
                    "tokenizer_model_path",
                ),
                str(self.root / "wrong-tokenizer"),
                "dataloaders/train/transform/prompt_cfg/tokenizer_model_path",
            ),
        )
        try:
            for name, keys, wrong, expected in changes:
                with self.subTest(asset=name):
                    value = json.loads(original)
                    current = value
                    for key in keys[:-1]:
                        current = current[key]
                    current[keys[-1]] = wrong
                    config_path.write_text(json.dumps(value))
                    result = self.run_task_cli()
                    self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                    self.assertIn(expected, result.stderr)
                    self.assertFalse(self.output.exists())
        finally:
            config_path.write_text(original)

    def test_reject_wrong_landing_or_broad_shared_write(self):
        for field, value in [("landing_dir", "loongforge/data/embodied/giga_brain07"),
                             ("extra_write_paths", ["loongforge/models"])]:
            owner = self.task_input_value()
            owner[field] = value
            self.input_task.write_text(yaml.safe_dump(owner))
            result = self.run_task_cli()
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn(field, result.stderr)
            self.assertFalse(self.output.exists())

    def test_owner_can_bind_additional_recipe_paths(self):
        self.input_task.write_text(self.input_task.read_text() +
                                   "extra_write_paths: [examples/giga_brain07]\n")
        result = self.run_task_cli()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        task = yaml.safe_load(self.output.read_text())
        self.assertEqual(task["placement"]["reference_packages"], ["peer"])
        self.assertEqual(task["placement"]["paths"], {
            task["landing_dir"]: "model", "examples/giga_brain07": "example", "WORK_LOG.md": "log",
        })
        self.assertEqual(task["write_paths"],
                         [task["landing_dir"], "examples/giga_brain07", "WORK_LOG.md"])

    def test_owner_task_input_is_strict_and_preserved(self) -> None:
        valid = self.input_task.read_text()
        input_before = self.input_task.read_bytes()
        cases = (
            ("duplicate", valid + "scope: all\n", "duplicate owner key: scope"),
            ("escape", valid + "extra_write_paths: [../example]\n", "normalized relative"),
            ("unknown", valid + "extra: rejected\n", "unknown: extra"),
        )
        try:
            for name, content, expected in cases:
                with self.subTest(case=name):
                    self.input_task.write_text(content)
                    result = self.run_task_cli()
                    self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                    self.assertIn(expected, result.stderr)
                    self.assertFalse(self.output.exists())
            self.write_task_input(scope="train")
            result = self.run_task_cli()
            self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
            self.assertIn("input scope must remain 'all'", result.stderr)
            self.assertFalse(self.output.exists())
            self.input_task.write_bytes(input_before)
            result = self.run_task_cli()
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(self.input_task.read_bytes(), input_before)
        finally:
            self.input_task.write_bytes(input_before)


if __name__ == "__main__":
    unittest.main()
