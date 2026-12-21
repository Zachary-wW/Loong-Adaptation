"""CPU doubles for the split rank entry. No torchrun or model is started."""

from contextlib import nullcontext
from dataclasses import dataclass
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock

RECIPE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RECIPE))
try:
    import package_target_collector
    import split_target
    from target_capture import TargetCaptureError
finally:
    sys.path.pop(0)


class Tensor:
    ndim = 0

    def __init__(self, scalar, backward_calls):
        self.scalar = scalar
        self.backward_calls = backward_calls

    def detach(self):
        return self

    def item(self):
        return self.scalar

    def backward(self):
        self.backward_calls.append(self.scalar)


class AdamW:
    def __init__(self, fail):
        self.fail = fail
        self.updates = 0
        self.param_groups = [{
            "betas": (0.9, 0.95), "eps": 1e-08, "weight_decay": 1e-10, "initial_lr": 2.5e-05,
        }]

    def step(self):
        if self.fail:
            raise RuntimeError("optimizer failed")
        self.updates += 1


class LambdaLR:
    def __init__(self, optimizer, warmup, decay, end):
        self.optimizer = optimizer
        self.base_lrs = [optimizer.param_groups[0]["initial_lr"]]
        self.last_epoch = 0

        def factor(step):
            if step == 0:
                return 1 / (warmup + 1)
            if step <= warmup:
                return step / warmup
            return end + (1 - end) * (1 + math.cos(math.pi * (step - warmup) / (decay - warmup))) / 2

        self.lr_lambdas = [factor]
        self._set_lrs()

    def _set_lrs(self):
        self.optimizer.param_groups[0]["lr"] = self.base_lrs[0] * self.lr_lambdas[0](self.last_epoch)

    def step(self):
        self.last_epoch += 1
        self._set_lrs()


@dataclass
class PreparedBatch:
    debug_episode_index: list[int]
    debug_frame_index: list[int]


class FinetuneTrainer:
    def __init__(self, assets, issue=None):
        self.issue = issue
        self.training_args = SimpleNamespace(
            dtype="float32", distributed_strategy="fsdp", resume=False, pretrained_checkpoint=None,
            optimizer="AdamW", lr_decay_style="giga_warmup_cosine", lr_warmup_iters=10, lr_decay_iters=300,
            min_lr=2.5e-06, per_device_batch_size=2, gradient_accumulation_steps=2, seed=4321,
        )
        self.model_cfg = SimpleNamespace(pretrained=assets["checkpoint"])
        self.data_cfg = SimpleNamespace(
            data_path=assets["dataset"], norm_stats_path=assets["norm_stats"],
            tokenizer_model_path=assets["tokenizer"], fast_tokenizer_path=assets["fast_tokenizer"],
        )
        self.optimizer = None
        self.completed_steps = 0
        self.train_iters = 1
        self.ctx = None
        self.backward_calls = []

    def _setup(self):
        self.optimizer = AdamW(fail=self.issue == "optimizer")
        end = 0.2 if self.issue == "scheduler" else 0.1
        self.lr_scheduler = LambdaLR(self.optimizer, 10, 300, end)
        if self.issue == "scheduler_lr":
            self.optimizer.param_groups[0]["lr"] = self.lr_scheduler.base_lrs[0]
        self.dataloaders = {"vla": SimpleNamespace(
            batch_size=2, dataset=SimpleNamespace(root=self.data_cfg.data_path))}
        self.ctx = SimpleNamespace(rank=0, world_size=1, local_rank=0,
                                   device=SimpleNamespace(type="cuda", index=int(self.issue == "device")))

    def _grad_sync_ctx(self, sync):
        return nullcontext()

    def _train_forward(self, batch):
        return Tensor(14 if batch.debug_frame_index[0] == 31 else 100, self.backward_calls)

    def _backward_loss(self, loss):
        scaled = loss.item() / self.training_args.gradient_accumulation_steps
        if scaled > 40:
            scaled = 0.0
        if self.issue == "missing_backward":
            return
        Tensor(scaled, self.backward_calls).backward()
        if self.issue == "double_backward":
            Tensor(scaled, self.backward_calls).backward()

    def train(self):
        self._setup()
        for i in range(2):
            batch = PreparedBatch([91, 92], [31 + i, 72 + i])
            with self._grad_sync_ctx(sync_grads=(i == 1 and self.issue != "missing_sync")):
                self._backward_loss(self._train_forward(batch))
        if self.issue != "skip_optimizer":
            self.optimizer.step()
            self.lr_scheduler.step()
        self.completed_steps += 1


FinetuneTrainer.__module__ = "loongforge.training.embodied.sft"


class SplitTargetTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.output = self.root / "observations"
        self.output.mkdir()
        self.entry = self.root / "snapshot/loongforge/train.py"
        self.entry.parent.mkdir(parents=True)
        self.entry.write_text(
            "from loongforge.training.trainer_builder import build_model_trainer\n"
            "build_model_trainer('torch').train()\n"
        )
        self.assets = {}
        for key in ("checkpoint", "dataset", "norm_stats", "tokenizer", "fast_tokenizer", "config"):
            path = self.root / key
            path.write_text(f"actual fixture {key}")
            self.assets[key] = str(path)
        self.torch = SimpleNamespace(
            Tensor=Tensor, cuda=SimpleNamespace(device_count=lambda: 1, current_device=lambda: 0),
            optim=SimpleNamespace(AdamW=AdamW, lr_scheduler=SimpleNamespace(LambdaLR=LambdaLR)),
        )

    def run_entry(self, issue=None, *, fresh_checkpoint=False):
        trainer = FinetuneTrainer(self.assets, issue)
        args = [str(self.entry), "--model-name", "giga_brain07"]
        if fresh_checkpoint:
            trainer.training_args.pretrained_checkpoint = self.assets["checkpoint"]
            del trainer.model_cfg.pretrained
            args[:0] = ["--fresh-checkpoint", self.assets["checkpoint"]]
        builder = ModuleType("loongforge.training.trainer_builder")
        builder.__file__ = str(self.entry.parent / "training/trainer_builder.py")
        builder.build_model_trainer = mock.Mock(return_value=trainer)
        original = builder.build_model_trainer
        env = {
            "LOONGFORGE_PATH": str(self.entry.parent.parent),
            "MODELADAPTER_TARGET_OBSERVATION_DIR": str(self.output),
            "MODELADAPTER_GIGA07_REFERENCE_ASSETS": json.dumps({"config": self.assets["config"]}),
            "CUDA_VISIBLE_DEVICES": "4",
            "RANK": "0", "WORLD_SIZE": "1", "LOCAL_RANK": "0", "LOCAL_WORLD_SIZE": "1",
        }
        with mock.patch.dict(sys.modules, {builder.__name__: builder, "torch": self.torch}), \
                mock.patch.dict("os.environ", env, clear=True):
            try:
                self.assertEqual(split_target.main(args), 0)
            finally:
                self.assertIs(builder.build_model_trainer, original)
                self.assertIs(Tensor.backward, ORIGINAL_BACKWARD)
        builder.build_model_trainer.assert_called_once_with("torch")
        return trainer

    def test_fresh_checkpoint_worker_uses_reviewed_cli_path(self):
        self.run_entry(fresh_checkpoint=True)
        report = json.loads((self.output / "rank-0000.json").read_bytes())
        self.assertEqual(report["assets"]["checkpoint"]["path"], self.assets["checkpoint"])

    def test_native_entry_records_actual_batches_guarded_loss_update_and_assets(self):
        trainer = self.run_entry()
        report = json.loads((self.output / "rank-0000.json").read_bytes())
        self.assertEqual(trainer.backward_calls, [7.0, 0.0])
        self.assertEqual(trainer.optimizer.updates, 1)
        self.assertEqual(report["steps"], [{
            "step": 0, "sample_ids": ["episode:91:frame:31", "episode:92:frame:72",
                                     "episode:91:frame:32", "episode:92:frame:73"],
            "total_loss": 0.0, "optimizer_step_completed": True,
        }])
        self.assertEqual(report["training"]["seed"], 4321)
        self.assertEqual(report["training"]["gradient_accumulation_steps"], 2)
        self.assertEqual(report["training"]["optimizer"]["config"]["betas"], [0.9, 0.95])
        self.assertEqual(report["training"]["scheduler"]["config"]["end_value"], 0.1)
        self.assertEqual({key: value["path"] for key, value in report["assets"].items()}, self.assets)
        self.assertNotIn("sample_ids_by_rank", report["training"])

    def test_rejects_wrong_device_scheduler_or_native_step_lifecycle(self):
        for issue, match in (
            ("device", "rank or device"), ("scheduler", "active scheduler"),
            ("scheduler_lr", "optimizer learning rate drifted"),
            ("missing_backward", "did not call Tensor.backward"), ("double_backward", "called backward twice"),
            ("missing_sync", "accumulation boundary"), ("skip_optimizer", "full optimizer window"),
            ("optimizer", "optimizer failed"),
        ):
            with self.subTest(issue=issue), self.assertRaisesRegex(RuntimeError, match):
                self.run_entry(issue)
            self.assertEqual(list(self.output.iterdir()), [])

    def test_successful_native_cli_exit_publishes_rank_file(self):
        with self.entry.open("a") as stream:
            stream.write("raise SystemExit(0)\n")
        self.run_entry()
        self.assertTrue((self.output / "rank-0000.json").is_file())

    def test_failed_native_cli_exit_leaves_no_rank_file(self):
        with self.entry.open("a") as stream:
            stream.write("raise SystemExit(7)\n")
        with self.assertRaises(SystemExit) as raised:
            self.run_entry()
        self.assertEqual(raised.exception.code, 7)
        self.assertEqual(list(self.output.iterdir()), [])

    def test_entry_failure_after_train_leaves_no_rank_file(self):
        with self.entry.open("a") as stream:
            stream.write("raise RuntimeError('native entry failed')\n")
        with self.assertRaisesRegex(RuntimeError, "native entry failed"):
            self.run_entry()
        self.assertEqual(list(self.output.iterdir()), [])

    def test_rank_identity_validates_inherited_device_mask(self):
        env = {"RANK": "0", "WORLD_SIZE": "1", "LOCAL_RANK": "0",
               "LOCAL_WORLD_SIZE": "1", "CUDA_VISIBLE_DEVICES": "4"}
        with mock.patch.dict("os.environ", env, clear=True):
            self.assertEqual(split_target._rank_identity(self.torch), (0, 1, 0))
        for changed in ({"CUDA_VISIBLE_DEVICES": "4,4"}, {"LOCAL_RANK": "1"}, {"RANK": ""},
                        {"CUDA_VISIBLE_DEVICES": ""}):
            with mock.patch.dict("os.environ", {**env, **changed}, clear=True):
                with self.assertRaises(TargetCaptureError):
                    split_target._rank_identity(self.torch)

    def test_packaged_rank_and_collector_can_start_with_only_pinned_file_mounted(self):
        archive = self.root / "collector.pyz"
        package_target_collector.package(archive)
        mounted = self.root / "mount/collector.py"
        mounted.parent.mkdir()
        shutil.copyfile(archive, mounted)
        second_archive = self.root / "second.pyz"
        package_target_collector.package(second_archive)
        self.assertEqual(archive.read_bytes(), second_archive.read_bytes())
        with self.assertRaises(FileExistsError):
            package_target_collector.package(mounted)
        help_run = subprocess.run([sys.executable, "-IB", str(mounted), "--help"],
                                  capture_output=True, text=True, timeout=10)
        self.assertEqual(help_run.returncode, 0, help_run.stderr)
        self.assertIn("--check-id", help_run.stdout)
        rank_run = subprocess.run([sys.executable, "-IB", str(mounted), "--split-worker"],
                                  env={}, capture_output=True, text=True, timeout=10)
        self.assertNotEqual(rank_run.returncode, 0)
        self.assertIn("requires the native entry under the bound candidate", rank_run.stderr)
        self.assertNotIn("ModuleNotFoundError", rank_run.stderr)


ORIGINAL_BACKWARD = Tensor.backward

if __name__ == "__main__":
    unittest.main()
