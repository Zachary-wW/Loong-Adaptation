"""Offline tests for the GigaBrain 0.7 CPU sample-plan collector."""

from __future__ import annotations

import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[3]
MODULE_PATH = ROOT / "recipes/giga-brain07/collect_sample_plan.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("collect_sample_plan", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


SAMPLE_PLAN = _load_module()
CPU_ENV = {
    "CUDA_VISIBLE_DEVICES": "",
    "ACCELERATE_USE_CPU": "true",
}


def valid_config() -> dict:
    return {
        "runners": ["gigabrain07.GigaBrain07Trainer"],
        "project_dir": "/ignored",
        "launch": {
            "gpu_ids": [0],
            "num_machines": 1,
            "distributed_type": "FSDP",
        },
        "dataloaders": {
            "train": {
                "batch_size_per_gpu": 1,
                "num_workers": 0,
                "persistent_workers": False,
                "pin_memory": True,
                "data_or_config": [{"data_path": "/dataset"}],
                "transform": {
                    "state_input_mode": "proprio_anchor",
                    "prompt_cfg": {"discrete_state_input": False},
                },
                "sampler": {"type": "DefaultSampler", "shuffle": True},
            }
        },
        "models": {
            "pretrained": "/checkpoint",
            "state_input_mode": "proprio_anchor",
            "vlm_type": "paligemma2",
        },
        "train": {
            "max_steps": 1,
            "gradient_accumulation_steps": 1,
            "resume": False,
            "mixed_precision": "no",
            "seed": 6666,
        },
    }


class SamplePlanTests(unittest.TestCase):
    def test_import_forces_cpu_guard_before_native_imports(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sample-plan-scratch-") as scratch:
            code = """
import importlib.util
import json
import os
path = __import__("sys").argv[1]
spec = importlib.util.spec_from_file_location("collect_sample_plan_probe", path)
module = importlib.util.module_from_spec(spec)
__import__("sys").modules[spec.name] = module
spec.loader.exec_module(module)
print(json.dumps({
    "cuda": os.environ["CUDA_VISIBLE_DEVICES"],
    "accelerate_cpu": os.environ["ACCELERATE_USE_CPU"],
    "hub_offline": os.environ["HF_HUB_OFFLINE"],
}))
"""
            env = dict(os.environ)
            env.update(
                {
                    "CUDA_VISIBLE_DEVICES": "3",
                    "ACCELERATE_USE_CPU": "false",
                    "HF_HUB_OFFLINE": "0",
                }
            )
            result = subprocess.run(
                [sys.executable, "-c", code, str(MODULE_PATH)],
                cwd=scratch,
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        observed = json.loads(result.stdout)
        self.assertEqual(observed["cuda"], "")
        self.assertEqual(observed["accelerate_cpu"], "true")
        self.assertEqual(observed["hub_offline"], "1")

    def test_cli_help_is_safe_from_empty_scratch_directory(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sample-plan-scratch-") as scratch:
            result = subprocess.run(
                [sys.executable, str(MODULE_PATH), "--help"],
                cwd=scratch,
                capture_output=True,
                text=True,
                timeout=30,
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("--config", result.stdout)
        self.assertIn("--output", result.stdout)

    def test_argparse_requires_config_and_output(self) -> None:
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                SAMPLE_PLAN.main([])
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                SAMPLE_PLAN.main(["--config", "/tmp/config.json"])

    def test_valid_config_is_accepted_and_one_step_is_forced(self) -> None:
        validated = SAMPLE_PLAN.validate_config(valid_config(), CPU_ENV)
        self.assertEqual(validated.train["max_steps"], 1)
        self.assertEqual(validated.train["gradient_accumulation_steps"], 1)
        self.assertIsNone(validated.train["log_with"])
        self.assertFalse(validated.train["allow_tf32"])

    def test_config_rejects_non_single_rank_batch_or_step(self) -> None:
        mutations = [
            (("train", "max_steps"), 2),
            (("launch", "gpu_ids"), [0, 1]),
            (("train", "gradient_accumulation_steps"), 2),
            (("dataloaders", "train", "batch_size_per_gpu"), 2),
            (("train", "data_parallel_size"), 2),
            (("train", "worker_profile"), True),
        ]
        for path, value in mutations:
            with self.subTest(path=path):
                config = valid_config()
                target = config
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = value
                with self.assertRaises(SAMPLE_PLAN.SamplePlanError):
                    SAMPLE_PLAN.validate_config(config, CPU_ENV)

    def test_config_rejects_workers_resume_and_sampler_settings(self) -> None:
        mutations = [
            (("dataloaders", "train", "num_workers"), 1),
            (("dataloaders", "train", "persistent_workers"), True),
            (("dataloaders", "train", "prefetch_factor"), 1),
            (("train", "resume"), True),
            (("train", "max_epochs"), 1),
            (("train", "mixed_precision"), "bf16"),
            (("train", "pipeline_profile"), True),
            (("dataloaders", "train", "batch_sampler"), {"type": "BucketBatchSampler"}),
            (("dataloaders", "train", "sampler"), {"type": "WeightedSampler"}),
            (
                ("dataloaders", "train", "sampler"),
                {"type": "DefaultSampler", "batch_size": 2},
            ),
            (("dataloaders", "train", "cache"), {"type": "hf_arrow"}),
            (("dataloaders", "train", "filter"), {"foo": 1}),
        ]
        for path, value in mutations:
            with self.subTest(path=path):
                config = valid_config()
                target = config
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = value
                with self.assertRaises(SAMPLE_PLAN.SamplePlanError):
                    SAMPLE_PLAN.validate_config(config, CPU_ENV)

    def test_distributed_environment_and_visible_cuda_are_rejected(self) -> None:
        for key, value in (
            ("WORLD_SIZE", "2"),
            ("LOCAL_WORLD_SIZE", "2"),
            ("NPROC_PER_NODE", "2"),
            ("RANK", "1"),
            ("LOCAL_RANK", "1"),
        ):
            with self.subTest(key=key):
                env = dict(CPU_ENV)
                env[key] = value
                with self.assertRaises(SAMPLE_PLAN.SamplePlanError):
                    SAMPLE_PLAN.validate_cpu_environment(env)
        env = dict(CPU_ENV)
        env["CUDA_VISIBLE_DEVICES"] = "0"
        with self.assertRaises(SAMPLE_PLAN.SamplePlanError):
            SAMPLE_PLAN.validate_cpu_environment(env)
        env = dict(CPU_ENV)
        env["ACCELERATE_USE_CPU"] = "false"
        with self.assertRaises(SAMPLE_PLAN.SamplePlanError):
            SAMPLE_PLAN.validate_cpu_environment(env)

    def test_root_resolution_uses_explicit_then_environment(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sample-plan-roots-") as temporary:
            base = Path(temporary)
            explicit = base / "explicit-train"
            env_train = base / "env-train"
            datasets = base / "datasets"
            brain = base / "brain"
            for path in (explicit, env_train, datasets, brain):
                path.mkdir()
            roots = SAMPLE_PLAN.resolve_native_roots(
                giga_train_root=explicit,
                environ={
                    "GIGA_TRAIN_ROOT": str(env_train),
                    "GIGA_DATASETS_ROOT": str(datasets),
                    "GIGA_BRAIN_ROOT": str(brain),
                },
            )
            self.assertEqual(roots.train, explicit.resolve())
            self.assertEqual(roots.datasets, datasets.resolve())
            self.assertEqual(roots.brain, brain.resolve())
            with self.assertRaises(SAMPLE_PLAN.SamplePlanError):
                SAMPLE_PLAN.resolve_native_roots(
                    giga_train_root=base / "missing", environ={}
                )

    def test_native_capture_id_precedence(self) -> None:
        self.assertEqual(SAMPLE_PLAN.capture_sample_id({
            "sample_id": [7], "debug_episode_index": [1], "debug_frame_index": [2], "index": [3],
        }), "7")
        self.assertEqual(SAMPLE_PLAN.capture_sample_id({
            "debug_episode_index": [2], "debug_frame_index": [3], "index": [4],
        }), "episode:2:frame:3")
        self.assertEqual(SAMPLE_PLAN.capture_sample_id({"index": [4]}), "4")
        with self.assertRaisesRegex(SAMPLE_PLAN.SamplePlanError, "no sample identity"):
            SAMPLE_PLAN.capture_sample_id({})
        with self.assertRaisesRegex(SAMPLE_PLAN.SamplePlanError, "exactly one"):
            SAMPLE_PLAN.capture_sample_id({"index": [1, 2]})

    def test_collect_uses_fake_native_loader_without_prepare_or_models(self) -> None:
        calls = {"sync": 0, "get": 0, "prepare_data_loader": 0}
        batches = [{"index": [9]}]
        raw_loader = SimpleNamespace(
            batch_sampler=SimpleNamespace(
                sampler=type("DefaultSampler", (), {"epoch": 0})()
            )
        )
        prepared_loader = list(batches)

        accelerator = SimpleNamespace(
            device=SimpleNamespace(type="cpu"),
            num_processes=1,
            process_index=0,
            distributed_type=SimpleNamespace(name="NO"),
        )

        def prepare_data_loader(loader):
            calls["prepare_data_loader"] += 1
            self.assertIs(loader, raw_loader)
            return prepared_loader

        accelerator.prepare_data_loader = prepare_data_loader

        class FakeTrainer:
            def __init__(self, **kwargs):
                self.accelerator = accelerator
                self.kwargs = kwargs

            def get_dataloaders(self, data):
                calls["get"] += 1
                self.data = data
                return raw_loader

            def prepare(self, *args, **kwargs):
                raise AssertionError("collector must not call trainer.prepare")

            @classmethod
            def load(cls, *args, **kwargs):
                raise AssertionError("collector must not call trainer.load")

        FakeTrainer.__module__ = "gigabrain07"
        native_module = ModuleType("gigabrain07")
        native_module.GigaBrain07Trainer = FakeTrainer

        def sync_state_input_config(data, model):
            calls["sync"] += 1
            self.assertIs(data, config["dataloaders"]["train"])
            self.assertIs(model, config["models"])

        native_module._sync_state_input_config = sync_state_input_config
        config = valid_config()
        giga_train = ModuleType("giga_train")
        giga_train.load_config = lambda path: config
        fake_torch = ModuleType("torch")
        fake_torch.cuda = SimpleNamespace(is_available=lambda: False)

        with tempfile.TemporaryDirectory(prefix="sample-plan-fake-native-") as temporary:
            config_path = Path(temporary) / "config.json"
            config_path.write_text("{}")
            with patch.dict(
                sys.modules,
                {
                    "giga_train": giga_train,
                    "gigabrain07": native_module,
                    "torch": fake_torch,
                },
            ):
                observed = SAMPLE_PLAN.collect_sample_id(
                    config_path,
                    SAMPLE_PLAN.NativeRoots(None, None, None),
                )
        self.assertEqual(observed, "9")
        self.assertEqual(
            calls, {"sync": 1, "get": 1, "prepare_data_loader": 1}
        )

    def test_non_cpu_batch_value_is_rejected(self) -> None:
        fake_cuda = SimpleNamespace(device=SimpleNamespace(type="cuda"))
        with self.assertRaisesRegex(SAMPLE_PLAN.SamplePlanError, "non-CPU"):
            SAMPLE_PLAN.assert_batch_cpu({"image": [fake_cuda]})
        fake_cpu = SimpleNamespace(device=SimpleNamespace(type="cpu"))
        SAMPLE_PLAN.assert_batch_cpu({"image": [fake_cpu]})

    def test_sample_plan_is_exclusive_and_contains_only_rank_zero(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sample-plan-output-") as temporary:
            output = Path(temporary) / "nested/sample-plan.json"
            written = SAMPLE_PLAN.write_sample_plan(output, "sample-7")
            self.assertEqual(json.loads(written.read_text()), {"0": ["sample-7"]})
            self.assertEqual(written.read_text(), '{"0":["sample-7"]}\n')
            before = written.read_bytes()
            with self.assertRaises(FileExistsError):
                SAMPLE_PLAN.write_sample_plan(written, "replacement")
            self.assertEqual(written.read_bytes(), before)

    def test_existing_output_is_rejected_before_native_collection(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sample-plan-output-") as temporary:
            root = Path(temporary)
            config = root / "config.json"
            config.write_text("{}")
            output = root / "sample-plan.json"
            output.write_text("sentinel")
            with redirect_stderr(io.StringIO()):
                result = SAMPLE_PLAN.main(
                    [
                        "--config",
                        str(config),
                        "--output",
                        str(output),
                        "--giga-train-root",
                        str(root),
                        "--giga-datasets-root",
                        str(root),
                        "--giga-brain-root",
                        str(root),
                    ]
                )
            self.assertEqual(result, 2)
            self.assertEqual(output.read_text(), "sentinel")

    def test_failed_collection_creates_no_sample_plan(self) -> None:
        with tempfile.TemporaryDirectory(prefix="sample-plan-output-") as temporary:
            root = Path(temporary)
            config = root / "config.json"
            config.write_text("{}")
            output = root / "sample-plan.json"
            with (
                patch.object(
                    SAMPLE_PLAN,
                    "collect_sample_id",
                    side_effect=RuntimeError("batch failed"),
                ),
                patch.object(
                    SAMPLE_PLAN,
                    "resolve_native_roots",
                    return_value=SAMPLE_PLAN.NativeRoots(None, None, None),
                ),
                redirect_stderr(io.StringIO()),
            ):
                result = SAMPLE_PLAN.main(
                    ["--config", str(config), "--output", str(output)]
                )
            self.assertEqual(result, 2)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
