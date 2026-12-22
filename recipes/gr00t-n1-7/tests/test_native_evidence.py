from dataclasses import replace
from enum import Enum
import errno
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from task.runner import collect
from tests.cli_fixture import write_stub_gpu_guard


RECIPE = str(Path(__file__).resolve().parents[1])
with patch.object(sys, "path", [RECIPE, *sys.path]):
    from native_capture import StepObservation
    from native_evidence import infer_training, write_native_evidence


class Profile(str, Enum):
    ADAMW = "adamw_torch"
    COSINE = "cosine"


class NativeArgs(SimpleNamespace):
    def get_warmup_steps(self, num_training_steps):
        if num_training_steps != 300:
            raise AssertionError("warmup was resolved against the observation window")
        return 27


class NativeEvidenceTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name)
        self.logs = {
            "stdout.log": b"native trainer stdout\n",
            "stderr.log": b"native trainer stderr\n",
            "invocation.json": b"{}\n",
        }
        for name, contents in self.logs.items():
            (self.output / name).write_bytes(contents)
        self.args = NativeArgs(
            seed=37, bf16=True, fp16=False, per_device_train_batch_size=2, train_batch_size=2,
            world_size=1, process_index=0, gradient_accumulation_steps=1, max_steps=300,
            optim=Profile.ADAMW, optim_args=None, deepspeed=None, fsdp=[],
            learning_rate=0.0007, weight_decay=0.003, adam_beta1=0.8, adam_beta2=0.97,
            adam_epsilon=1e-7, max_grad_norm=0.75,
            lr_scheduler_type=Profile.COSINE, lr_scheduler_kwargs={}, warmup_ratio=0.09,
        )
        self.records = (
            StepObservation(0, ("episode:19:frame:4", "episode:7:frame:1"), 0.625, 0.625),
            StepObservation(1, ("episode:19:frame:4", "episode:2:frame:8"), 0.375, 0.375),
        )
        self.assets = {
            name: hashlib.sha256(name.encode()).hexdigest() for name in ("weights", "dataset")
        }
        self.contract = {
            "training": {
                "seed": 37, "precision": "bf16", "micro_batch_size": 2, "world_size": 1,
                "gradient_accumulation_steps": 1, "start_step": 0, "steps": 2,
                "step_unit": "global_optimizer_step",
                "optimizer": {"name": "adamw_torch", "config": {
                    "learning_rate": 0.0007, "weight_decay": 0.003,
                    "betas": [0.8, 0.97], "eps": 1e-7, "max_grad_norm": 0.75,
                }},
                "scheduler": {"name": "cosine", "config": {
                    "max_steps": 300, "warmup_ratio": 0.09, "warmup_steps": 27, "num_cycles": 0.5,
                }},
                "sample_ids_by_rank": {"0": [
                    "episode:19:frame:4", "episode:7:frame:1",
                    "episode:19:frame:4", "episode:2:frame:8",
                ]},
            },
            "assets": {name: {"path": "/fixture/" + name, "version": "fixture", "sha256": digest}
                       for name, digest in self.assets.items()},
            "metrics": {
                "total_loss": {"required": True, "semantics": "native backward argument"},
                "optional": {"required": False, "semantics": "unused fixture metric"},
            },
            "budget": {"gpus": 1, "min_free_memory_mib": 4096},
            "gpu_inventory": {"visible_devices": ["0"], "selected_uuids": ["GPU-unit"]},
            "base_launch": {"artifacts": []},
        }
        write_stub_gpu_guard(self.contract["gpu_inventory"], 4096, self.output)
        self.logs["gpu-guard.json"] = (self.output / "gpu-guard.json").read_bytes()

    def write(self, **overrides):
        kwargs = dict(contract=self.contract, training_args=self.args,
                      records=self.records, observed_assets=self.assets)
        kwargs.update(overrides)
        return write_native_evidence(self.output, **kwargs)

    def snapshot(self):
        return {path.name: path.read_bytes() for path in self.output.iterdir()}

    def test_runtime_records_produce_artifacts_accepted_by_task_runner(self):
        actual = infer_training(self.args, self.records)
        self.assertEqual(actual, self.contract["training"])
        self.write()
        expected_metrics = [
            {"step": 0, "rank": 0, "metrics": {"total_loss": 0.625}},
            {"step": 1, "rank": 0, "metrics": {"total_loss": 0.375}},
        ]
        self.assertEqual(collect(self.output, self.contract), expected_metrics)
        effective = json.loads((self.output / "effective.json").read_text())
        self.assertEqual(effective, {"training": actual, "assets": self.assets})
        self.assertEqual({name: (self.output / name).read_bytes() for name in self.logs}, self.logs)

    def test_publishes_with_same_directory_links_only(self):
        link = os.link

        def guarded_link(source, target):
            if Path(source).parent != Path(target).parent:
                raise OSError(errno.EXDEV, "cross-directory links are restricted")
            return link(source, target)

        with patch("native_evidence.os.link", side_effect=guarded_link):
            self.write()
        self.assertEqual(
            self.snapshot().keys(),
            self.logs.keys() | {"effective.json", "samples.json", "metrics.jsonl"},
        )
        self.assertEqual(len(collect(self.output, self.contract)), 2)

    def test_rejects_partial_out_of_order_or_malformed_records_without_output(self):
        first, second = self.records
        cases = (
            ((), "observation window"),
            ((first,), "training.steps"),
            ((second, first), "StepObservation for step 0"),
            ((first, first), "StepObservation for step 1"),
            ((replace(first, sample_ids=first.sample_ids[:1]), second), "2 ordered sample IDs"),
            ((replace(first, sample_ids=first.sample_ids[::-1]), second), "training.sample_ids_by_rank"),
            ((first, replace(second, total_loss=float("nan"))), "total_loss"),
            ((first, replace(second, total_loss=True)), "total_loss"),
            ((first, replace(second, total_loss=10**400)), "total_loss"),
        )
        for records, reason in cases:
            with self.subTest(reason=reason):
                with self.assertRaisesRegex(ValueError, reason):
                    self.write(records=records)
                self.assertEqual(self.snapshot(), self.logs)

    def test_rejects_invalid_or_conflicting_compute_loss_without_output(self):
        first, second = self.records
        for loss in (float("nan"), float("inf"), True, 0.37500000000000006):
            with self.subTest(compute_loss=loss):
                records = (first, replace(second, compute_loss=loss))
                with self.assertRaisesRegex(ValueError, "step 1.*compute_loss"):
                    infer_training(self.args, records)
                with self.assertRaisesRegex(ValueError, "step 1.*compute_loss"):
                    self.write(records=records)
                self.assertEqual(self.snapshot(), self.logs)

    def test_rejects_effective_parameter_and_runtime_profile_drift(self):
        cases = (
            ("seed", 31, "training.seed"),
            ("learning_rate", 0.009, "training.optimizer"),
            ("warmup_ratio", 0.04, "training.scheduler"),
            ("max_steps", 2, "training.scheduler"),
            ("world_size", 2, "world_size"),
            ("process_index", 1, "process_index"),
            ("gradient_accumulation_steps", 2, "gradient_accumulation_steps"),
            ("train_batch_size", 4, "native train_batch_size"),
            ("optim", "adamw_torch_fused", "unsupported optimizer profile"),
            ("optim_args", "fused=true", "unsupported optimizer profile"),
            ("lr_scheduler_type", "linear", "unsupported scheduler profile"),
            ("lr_scheduler_kwargs", {"num_cycles": 1}, "unsupported scheduler profile"),
        )
        for key, value, reason in cases:
            with self.subTest(field=key):
                # The warmup stub accepts the same runtime max_steps supplied to infer_training.
                args = NativeArgs(**vars(self.args))
                setattr(args, key, value)
                args.get_warmup_steps = lambda num_steps: 27 if num_steps == args.max_steps else -1
                with self.assertRaisesRegex(ValueError, reason):
                    self.write(training_args=args)
                self.assertEqual(self.snapshot(), self.logs)

    def test_rejects_missing_extra_and_mismatched_asset_observations(self):
        cases = (
            {"weights": self.assets["weights"]},
            {**self.assets, "unknown": self.assets["weights"]},
            {**self.assets, "weights": self.assets["dataset"]},
        )
        for assets in cases:
            with self.subTest(assets=assets.keys()):
                with self.assertRaisesRegex(ValueError, "observed_assets"):
                    self.write(observed_assets=assets)
                self.assertEqual(self.snapshot(), self.logs)

    def test_rejects_contract_that_requires_an_unobserved_metric(self):
        self.contract["metrics"]["optional"]["required"] = True
        with self.assertRaisesRegex(ValueError, "only required metric"):
            self.write()
        self.assertEqual(self.snapshot(), self.logs)

    def test_publication_rolls_back_if_final_artifact_already_exists(self):
        existing = self.output / "metrics.jsonl"
        existing.write_bytes(b"existing metrics\n")
        before = self.snapshot()
        with self.assertRaises(FileExistsError):
            self.write()
        self.assertEqual(self.snapshot(), before)
        existing.unlink()
        self.write()
        self.assertEqual(len(collect(self.output, self.contract)), 2)

    def test_refuses_existing_artifact_symlink_without_touching_runner_log(self):
        link = self.output / "samples.json"
        link.symlink_to(self.output / "stdout.log")
        before = self.snapshot()
        with self.assertRaises(FileExistsError):
            self.write()
        self.assertEqual(self.snapshot(), before)
        self.assertTrue(link.is_symlink())
