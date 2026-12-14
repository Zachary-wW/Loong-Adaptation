"""Unit tests for the formal GigaBrain 0.7 TARGET collector.

These tests cover the contract-to-native mapping and the raw trainer-metrics
conversion without importing torch or launching the 3.5B model.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

MODULE_PATH = Path(__file__).resolve().parents[1] / "target_collector.py"

_ORIGINAL_ENV = dict(os.environ)


def _load_collector():
    spec = importlib.util.spec_from_file_location(
        "giga07_target_collector", MODULE_PATH
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load collector from {MODULE_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


collector = _load_collector()
os.environ.clear()
os.environ.update(_ORIGINAL_ENV)


def _asset(root: Path, name: str) -> dict[str, str]:
    path = root / name
    path.write_text("fixture\n", encoding="utf-8")
    return {"path": str(path), "sha256": "a" * 64, "version": "fixture"}


def _contract(root: Path, *, steps: int = 3, world_size: int = 1) -> dict:
    assets = {
        name: _asset(root, name)
        for name in (
            "approved_config",
            "checkpoint",
            "config",
            "dataset",
            "fast_tokenizer",
            "norm_stats",
            "probe",
            "tokenizer",
        )
    }
    samples = {
        str(rank): [
            f"episode:{rank}:frame:{step}"
            for step in range(steps)
        ]
        for rank in range(world_size)
    }
    return {
        "schema_version": "2",
        "evidence_kind": "official_base",
        "assets": assets,
        "training": {
            "seed": 6666,
            "precision": "fp32",
            "micro_batch_size": 1,
            "world_size": world_size,
            "gradient_accumulation_steps": 1,
            "optimizer": {
                "name": "AdamW",
                "config": {
                    "betas": [0.9, 0.95],
                    "eps": 1e-08,
                    "lr": 2.5e-05,
                    "weight_decay": 1e-10,
                },
            },
            "scheduler": {
                "name": "WarmupCosineScheduler",
                "config": {
                    "decay_steps": 300,
                    "end_value": 0.1,
                    "warmup_steps": 10,
                },
            },
            "step_unit": "global_optimizer_step",
            "start_step": 0,
            "steps": steps,
            "sample_ids_by_rank": samples,
        },
    }


def _flag_value(args: list[str], flag: str) -> str:
    index = args.index(flag)
    return args[index + 1]


class TargetCollectorMappingTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.contract = _contract(self.root)
        self.output = self.root / "output"

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_contract_and_native_arguments(self) -> None:
        collector._validate_contract(self.contract)
        args = collector._native_arguments(self.contract, self.output)

        self.assertEqual(_flag_value(args, "--model-name"), "giga_brain07")
        self.assertEqual(
            _flag_value(args, "--dataset-strategy"), "giga_brain07"
        )
        self.assertEqual(_flag_value(args, "--per-device-batch-size"), "1")
        self.assertEqual(_flag_value(args, "--num-workers"), "0")
        self.assertEqual(_flag_value(args, "--seed"), "6666")
        self.assertEqual(_flag_value(args, "--dtype"), "float32")
        self.assertEqual(_flag_value(args, "--optimizer"), "AdamW")
        self.assertEqual(_flag_value(args, "--lr-base"), "2.5e-05")
        self.assertEqual(_flag_value(args, "--lr-decay-style"), "giga_warmup_cosine")
        self.assertEqual(_flag_value(args, "--lr-warmup-iters"), "10")
        self.assertEqual(_flag_value(args, "--lr-decay-iters"), "300")
        self.assertEqual(_flag_value(args, "--adam-beta1"), "0.9")
        self.assertEqual(_flag_value(args, "--adam-beta2"), "0.95")
        self.assertEqual(_flag_value(args, "--adam-eps"), "1e-08")
        self.assertEqual(_flag_value(args, "--weight-decay"), "1e-10")
        self.assertEqual(_flag_value(args, "--clip-grad"), "0")
        self.assertEqual(_flag_value(args, "--save-interval"), "0")
        self.assertEqual(_flag_value(args, "--log-interval"), "1")
        self.assertEqual(_flag_value(args, "--wandb-mode"), "disabled")
        self.assertAlmostEqual(
            float(_flag_value(args, "--min-lr")), 2.5e-06, places=15
        )

        assets = self.contract["assets"]
        self.assertIn(f"data.data_path={assets['dataset']['path']}", args)
        self.assertIn(f"data.norm_stats_path={assets['norm_stats']['path']}", args)
        self.assertIn(
            f"data.tokenizer_model_path={assets['tokenizer']['path']}", args
        )
        self.assertIn(
            f"data.fast_tokenizer_path={assets['fast_tokenizer']['path']}", args
        )
        self.assertIn(f"model.pretrained={assets['checkpoint']['path']}", args)

    def test_training_environment(self) -> None:
        env = collector._training_environment(
            self.contract, self.root, self.output
        )

        self.assertEqual(
            env["PATH"],
            "/usr/local/bin:/usr/local/cuda/bin:/usr/local/nvidia/bin:/usr/bin:/bin",
        )
        self.assertEqual(env["PYTHONPATH"], str(self.root))
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0")
        self.assertEqual(env["TRAIN_ITERS"], "3")
        self.assertEqual(env["SAVE_INTERVAL"], "0")
        self.assertEqual(env["BATCH_SIZE"], "1")
        self.assertEqual(env["GRADIENT_ACCUMULATION_STEPS"], "1")
        self.assertEqual(env["NUM_WORKERS"], "0")
        self.assertEqual(env["SEED"], "6666")
        self.assertEqual(env["DISTRIBUTED_STRATEGY"], "fsdp")
        self.assertEqual(env["DTYPE"], "float32")
        self.assertEqual(env["LR_BASE"], "2.5e-05")
        self.assertEqual(env["LR_WARMUP_ITERS"], "10")
        self.assertEqual(env["LR_DECAY_ITERS"], "300")
        self.assertEqual(env["ADAM_BETA1"], "0.9")
        self.assertEqual(env["ADAM_BETA2"], "0.95")
        self.assertEqual(env["ADAM_EPS"], "1e-08")
        self.assertEqual(env["WEIGHT_DECAY"], "1e-10")
        self.assertEqual(env["OUTPUT_DIR"], str(self.output / "train"))
        self.assertEqual(
            env["TENSORBOARD_DIR"], str(self.output / "train" / "tensorboard")
        )
        self.assertAlmostEqual(float(env["MIN_LR"]), 2.5e-06, places=15)

        # Triton resolves ptxas via TRITON_PTXAS_PATH, not PATH, so the
        # training child must receive the explicit toolkit path.
        with mock.patch.object(
            collector, "_find_tool", side_effect=lambda binary, key: f"/cuda/bin/{binary}"
        ):
            triton_env = collector._training_environment(
                self.contract, self.root, self.output
            )
        self.assertEqual(triton_env["TRITON_PTXAS_PATH"], "/cuda/bin/ptxas")
        self.assertEqual(
            triton_env["TRITON_CUOBJDUMP_PATH"], "/cuda/bin/cuobjdump"
        )
        self.assertEqual(
            triton_env["TRITON_NVDISASM_PATH"], "/cuda/bin/nvdisasm"
        )

        for key, env_name in (
            ("checkpoint", "CHECKPOINT_PATH"),
            ("tokenizer", "TOKENIZER_PATH"),
            ("fast_tokenizer", "FAST_TOKENIZER_PATH"),
            ("dataset", "DATA_PATH"),
            ("norm_stats", "NORM_STATS_PATH"),
        ):
            self.assertEqual(env[env_name], self.contract["assets"][key]["path"])

    def test_multi_rank_allocation_and_environment(self) -> None:
        contract = _contract(self.root, world_size=2)
        collector._validate_contract(contract)

        with mock.patch.dict(
            os.environ, {"CUDA_VISIBLE_DEVICES": "2,3"}, clear=False
        ):
            self.assertEqual(collector._gpu_devices(2), ["2", "3"])
            env = collector._training_environment(
                contract, self.root, self.output, ["2", "3"]
            )
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "2,3")

        with mock.patch.dict(
            os.environ, {"CUDA_VISIBLE_DEVICES": "2"}, clear=False
        ):
            with self.assertRaisesRegex(
                collector.CollectorError, "has 1 devices for world_size 2"
            ):
                collector._gpu_devices(2)


class TargetCollectorMetricsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.training = _contract(self.root)["training"]
        self.raw = self.root / "raw" / "metrics.jsonl"
        self.raw.parent.mkdir()
        self.output = self.root / "metrics.jsonl"

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _write_raw(self, rows: list[dict]) -> None:
        self.raw.write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )

    def test_conversion_maps_steps_and_reconstructs_gigabrain_total(self) -> None:
        self._write_raw(
            [
                {
                    "step": 1,
                    "diffusion_loss": 0.5181497,
                    "llm_loss": 0.0,
                    "traj_loss": 0.0,
                    "lr": 1e-6,
                },
                {
                    "step": 2,
                    "total_loss": 0.1388619,
                    "diffusion_loss": 9.0,
                },
                {
                    "step": 3,
                    "diffusion_loss": 0.3018260,
                    "llm_loss": 0.0,
                },
            ]
        )

        collector._convert_metrics(self.raw, self.output, self.training)

        rows = [
            json.loads(line)
            for line in self.output.read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual([row["step"] for row in rows], [0, 1, 2])
        self.assertTrue(all(row["rank"] == 0 for row in rows))
        self.assertTrue(all(set(row) == {"step", "rank", "metrics"} for row in rows))
        self.assertTrue(
            all(set(row["metrics"]) == {"total_loss"} for row in rows)
        )
        self.assertAlmostEqual(rows[0]["metrics"]["total_loss"], 0.5181497)
        self.assertAlmostEqual(rows[1]["metrics"]["total_loss"], 0.1388619)
        self.assertAlmostEqual(rows[2]["metrics"]["total_loss"], 0.3018260)

    def test_conversion_requires_exact_step_count(self) -> None:
        self._write_raw([{"step": 1, "total_loss": 1.0}])
        with self.assertRaisesRegex(collector.CollectorError, "exactly 3 rows"):
            collector._convert_metrics(self.raw, self.output, self.training)

    def test_multi_rank_conversion_reads_rank_loss_logs(self) -> None:
        training = _contract(self.root, world_size=2)["training"]
        self._write_raw(
            [
                {"step": step, "total_loss": 0.5 + step / 10}
                for step in range(1, 4)
            ]
        )
        rank_log = self.root / "train.log"
        rank_log.write_text(
            "\n".join(
                f"2026-12-13 13:54:00 [WARNING] [rank 1][step {step}] "
                f"diffusion_loss={0.6 + step / 10}"
                for step in range(1, 4)
            )
            + "\n",
            encoding="utf-8",
        )

        collector._convert_metrics(
            self.raw, self.output, training, rank_logs={1: rank_log}
        )

        rows = [
            json.loads(line)
            for line in self.output.read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(
            [(row["step"], row["rank"]) for row in rows],
            [(step, rank) for step in range(3) for rank in range(2)],
        )
        self.assertAlmostEqual(rows[0]["metrics"]["total_loss"], 0.6)
        self.assertAlmostEqual(rows[1]["metrics"]["total_loss"], 0.7)
        self.assertAlmostEqual(rows[3]["metrics"]["total_loss"], 0.8)
        self.assertAlmostEqual(rows[5]["metrics"]["total_loss"], 0.9)

    def test_conversion_rejects_nonfinite_loss(self) -> None:
        self._write_raw(
            [
                {"step": 1, "total_loss": 1.0},
                {"step": 2, "total_loss": float("inf")},
                {"step": 3, "total_loss": 1.0},
            ]
        )
        with self.assertRaises(collector.CollectorError):
            collector._convert_metrics(self.raw, self.output, self.training)

    def test_nan_diagnostic_metric_does_not_block_finite_loss(self) -> None:
        self._write_raw(
            [
                {
                    "step": 1,
                    "diffusion_loss": 0.5181497,
                    "llm_loss": 0.0,
                    "metric/diff_loss_emb_0": float("nan"),
                },
                {
                    "step": 2,
                    "diffusion_loss": 0.1388619,
                    "llm_loss": 0.0,
                    "metric/diff_loss_emb_0": float("nan"),
                },
                {
                    "step": 3,
                    "diffusion_loss": 0.3018260,
                    "llm_loss": 0.0,
                    "metric/diff_loss_emb_0": float("nan"),
                },
            ]
        )

        collector._convert_metrics(self.raw, self.output, self.training)

        rows = [
            json.loads(line)
            for line in self.output.read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual([row["step"] for row in rows], [0, 1, 2])
        for row in rows:
            self.assertAlmostEqual(
                row["metrics"]["total_loss"],
                {0: 0.5181497, 1: 0.1388619, 2: 0.3018260}[row["step"]],
            )

    def test_conversion_rejects_nonconsecutive_raw_steps(self) -> None:
        self._write_raw(
            [
                {"step": 1, "total_loss": 1.0},
                {"step": 3, "total_loss": 1.0},
                {"step": 2, "total_loss": 1.0},
            ]
        )
        with self.assertRaisesRegex(collector.CollectorError, "1-based"):
            collector._convert_metrics(self.raw, self.output, self.training)


if __name__ == "__main__":
    unittest.main()
