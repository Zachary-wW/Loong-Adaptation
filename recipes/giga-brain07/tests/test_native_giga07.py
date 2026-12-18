import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from native_giga07 import Capture, CaptureError, run_native


def contract():
    return {
        "schema_version": "2",
        "training": {
            "start_step": 0,
            "steps": 2,
            "micro_batch_size": 1,
            "gradient_accumulation_steps": 1,
            "world_size": 1,
            "precision": "fp32",
            "optimizer": {"config": {"lr": 1.0}},
            "sample_ids_by_rank": {"0": ["1", "2"]},
        },
        "assets": {},
    }


class RawLoss:
    def __init__(self, value, *, ndim=0):
        self.value = value
        self.ndim = ndim

    def detach(self):
        return self

    def item(self):
        return self.value


class NativeGiga07Tests(unittest.TestCase):
    def capture(self):
        return Capture(Path(self.tmp.name), contract(), {})

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="native-giga07-test-")
        self.addCleanup(self.tmp.cleanup)
        self.tmp.name = str(Path(self.tmp.name).resolve())

    def test_run_native_accepts_only_runner_layout_before_loading_config(self):
        output = Path(self.tmp.name).resolve() / "attempt"
        (output / "runtime").mkdir(parents=True)
        for name in ("invocation.json", "stdout.log", "stderr.log", "gpu-guard.json"):
            (output / name).write_text("{}")
        contract_path = Path(self.tmp.name) / "contract.json"
        contract_path.write_text(json.dumps(contract()))
        module = ModuleType("giga_train")
        loaded = []

        def load_config(path):
            loaded.append(path)
            raise RuntimeError("reached native config")

        module.load_config = load_config
        with patch.dict(sys.modules, {"giga_train": module}), patch.dict(
            os.environ, {"MODELADAPTER_CONTRACT": str(contract_path)}
        ):
            with self.assertRaisesRegex(RuntimeError, "reached native config"):
                run_native("fixture-config", "unused", str(output))
        self.assertEqual(loaded, ["fixture-config"])

    def test_run_native_rejects_stale_native_output_before_launch(self):
        output = Path(self.tmp.name) / "attempt"
        (output / "models").mkdir(parents=True)
        with self.assertRaisesRegex(CaptureError, "stale or unauthorized"):
            run_native("unused", "unused", str(output))

    def test_run_native_rejects_symlink_alias_in_runner_owned_path(self):
        output = Path(self.tmp.name) / "attempt"
        output.mkdir()
        target = Path(self.tmp.name) / "target.log"
        target.write_text("runner log")
        (output / "stdout.log").symlink_to(target)
        with self.assertRaisesRegex(CaptureError, "symlink alias"):
            run_native("unused", "unused", str(output))

    def test_run_native_rejects_symlinked_output_parent(self):
        real_parent = Path(self.tmp.name) / "real-parent"
        real_parent.mkdir()
        linked_parent = Path(self.tmp.name) / "linked-parent"
        linked_parent.symlink_to(real_parent, target_is_directory=True)
        with self.assertRaisesRegex(CaptureError, "symlink alias"):
            run_native("unused", "unused", str(linked_parent / "attempt"))

    def test_run_native_rejects_dangling_output_symlink_as_capture_error(self):
        output = Path(self.tmp.name) / "dangling-output"
        output.symlink_to(Path(self.tmp.name) / "missing", target_is_directory=True)
        with self.assertRaisesRegex(CaptureError, "symlink alias"):
            run_native("unused", "unused", str(output))

    def test_scheduler_calls_original_once_and_requires_progress(self):
        capture = self.capture()
        calls = []
        scheduler = SimpleNamespace(last_epoch=0)

        def advance():
            calls.append("step")
            scheduler.last_epoch += 1

        scheduler.step = advance
        scheduler.optimizer = SimpleNamespace(param_groups=[{"lr": 0.5}])
        capture._last_observed_step = 0
        capture.optimizer_steps.append(0)
        capture._pending_records[0] = {"step": 0, "metrics": {"total_loss": 0.5}}
        capture._wrap_method(scheduler, "step", capture.scheduler_steps, "scheduler.step")

        scheduler.step()
        self.assertEqual(calls, ["step"])
        self.assertEqual(capture.scheduler_steps, [0])
        self.assertEqual(capture.records, [])

        with self.assertRaisesRegex(CaptureError, "duplicate scheduler"):
            scheduler.step()
        self.assertEqual(calls, ["step"])

    def test_scheduler_without_counter_is_rejected_before_original(self):
        capture = self.capture()
        calls = []
        scheduler = SimpleNamespace(optimizer=SimpleNamespace(param_groups=[{"lr": 1.0}]))
        scheduler.step = lambda: calls.append("step")
        capture._last_observed_step = 0
        capture.optimizer_steps.append(0)
        capture._pending_records[0] = {"step": 0, "metrics": {"total_loss": 0.5}}
        capture._wrap_method(scheduler, "step", capture.scheduler_steps, "scheduler.step")
        with self.assertRaisesRegex(CaptureError, "counter is unavailable"):
            scheduler.step()
        self.assertEqual(calls, [])

    def test_wrapped_scheduler_progress_and_nan_counter_rejection(self):
        for after in (4, float("nan")):
            with self.subTest(after=after):
                capture = self.capture()
                calls = []
                inner = SimpleNamespace(
                    last_epoch=3, optimizer=SimpleNamespace(param_groups=[{"lr": 0.25}])
                )
                owner = SimpleNamespace(scheduler=inner)

                def advance():
                    calls.append("step")
                    inner.last_epoch = after

                owner.step = advance
                capture._last_observed_step = 0
                capture.optimizer_steps.append(0)
                capture._pending_records[0] = {"step": 0, "metrics": {"total_loss": 0.5}}
                capture._wrap_method(owner, "step", capture.scheduler_steps, "scheduler.step")
                if after == 4:
                    owner.step()
                    self.assertEqual(capture.records, [])
                else:
                    with self.assertRaisesRegex(CaptureError, "counter is malformed"):
                        owner.step()
                    self.assertEqual(capture.records, [])
                self.assertEqual(calls, ["step"])

    def test_capture_rejects_unsupported_schema(self):
        with self.assertRaisesRegex(CaptureError, "task schema_version"):
            Capture(self.tmp.name, dict(contract(), schema_version="1"), {})

    def test_attach_accepts_warmup_lr_but_checks_initial_lr(self):
        capture = self.capture()
        optimizer = SimpleNamespace(
            param_groups=[{"lr": 0.1, "initial_lr": 1.0}],
            step=lambda: None,
            zero_grad=lambda: None,
        )
        scheduler = SimpleNamespace(
            last_epoch=0,
            optimizer=optimizer,
            step=lambda: None,
        )
        accelerator = SimpleNamespace(
            is_fsdp2=True,
            mixed_precision="no",
            device="cuda:0",
            sync_gradients=True,
            optimizer_step_was_skipped=False,
            backward=lambda loss: None,
        )
        trainer = SimpleNamespace(
            num_processes=1,
            gradient_accumulation_steps=1,
            distributed_type="FSDP",
            accelerator=accelerator,
            optimizer=optimizer,
            scheduler=scheduler,
            cur_step=0,
            process_index=0,
            models=[],
            forward_step=lambda batch: batch,
        )
        capture.attach(trainer)
        self.assertEqual(capture._configured_optimizer_lr, 1.0)

        bad = self.capture()
        optimizer.param_groups[0]["initial_lr"] = 2.0
        with self.assertRaisesRegex(CaptureError, "initial lr"):
            bad.attach(trainer)

    def test_large_batch_checks_every_identity_at_backward(self):
        capture = self.capture()
        capture.training.update(micro_batch_size=2, sample_ids_by_rank={"0": ["1", "2", "3", "4"]})
        trainer = SimpleNamespace(cur_step=1)
        capture.record_batch({"index": [1, 2]})
        first = capture._backward_record(trainer, RawLoss(0.2))
        capture.records.append(first)
        trainer.cur_step += 1
        capture.record_batch({"index": [3, 5]})
        self.assertEqual([row["ordinal"] for row in capture.sample_events], [1, 2, 3, 4])
        with self.assertRaisesRegex(CaptureError, "differs from frozen plan"):
            capture._backward_record(trainer, RawLoss(0.1))

    def test_rejects_multiple_samples_per_step(self):
        with self.assertRaisesRegex(CaptureError, "one sample identity"):
            self.capture().record_batch({"index": [1, 2]})

    def test_cannot_publish_without_backward(self):
        capture = self.capture()
        with self.assertRaisesRegex(CaptureError, "metric record missing"):
            capture._publish_record(0)
        self.assertFalse((capture.output / "metrics.jsonl").exists())

    def test_skipped_step_must_be_a_boolean(self):
        capture = self.capture()
        for skipped in (None, 0, "false"):
            with self.assertRaisesRegex(CaptureError, "skipped-step state"):
                capture._check_optimizer_skip(SimpleNamespace(step_was_skipped=skipped), 0)

    def attach_trainer(self, name, *, skipped=None, fail_backward=False):
        requested = contract()
        capture = Capture(Path(self.tmp.name) / name, requested, {})
        calls = []
        optimizer = SimpleNamespace(param_groups=[{"lr": 1.0}], step_was_skipped=False)
        scheduler = SimpleNamespace(last_epoch=0)

        def update():
            calls.append("optimizer")
            if skipped is not None:
                optimizer.step_was_skipped = skipped

        def schedule():
            calls.append("scheduler")
            scheduler.last_epoch += 1

        def backward(loss):
            calls.append("backward")
            if fail_backward:
                raise RuntimeError("native backward failed")

        optimizer.step = update
        optimizer.zero_grad = lambda: calls.append("zero_grad")
        scheduler.step = schedule
        trainer = SimpleNamespace(
            num_processes=1, process_index=0, gradient_accumulation_steps=1, cur_step=1,
            distributed_type="FSDP", optimizer=optimizer, scheduler=scheduler,
            forward_step=lambda batch: calls.append("forward"),
            accelerator=SimpleNamespace(
                is_fsdp2=True, mixed_precision="no", device="cuda:0", sync_gradients=True,
                backward=backward,
            ),
        )
        capture.attach(trainer)
        return capture, trainer, calls

    def test_rejects_corrupt_first_window_before_native_backward(self):
        for name, step, batch, pattern in (
            ("zero-native-step", 0, [1], "outside frozen window"),
            ("second-step-first", 2, [1], "out of order"),
            ("wrong-first-sample", 1, [2], "differs from frozen plan at step 0"),
            ("absent-forward", 1, None, "one delivered forward batch"),
        ):
            with self.subTest(name=name):
                capture, trainer, calls = self.attach_trainer(name)
                trainer.cur_step = step
                if batch is not None:
                    trainer.forward_step({"index": batch})
                with self.assertRaisesRegex(CaptureError, pattern):
                    trainer.accelerator.backward(RawLoss(0.5))
                self.assertNotIn("backward", calls)
                self.assertFalse((capture.output / "metrics.jsonl").exists())

    def test_requires_each_native_update_phase_before_publishing(self):
        for event in ("skip", "scheduler-first", "zero-first", "duplicate-backward",
                      "duplicate-forward", "failed-backward", "no-zero", "absent-step",
                      "duplicate-step", "extra-forward", "wrong-second-sample"):
            with self.subTest(event=event):
                capture, trainer, calls = self.attach_trainer(
                    event, skipped=event == "skip", fail_backward=event == "failed-backward",
                )
                trainer.forward_step({"index": [1]})
                if event == "duplicate-forward":
                    with self.assertRaisesRegex(CaptureError, "multiple forward batches"):
                        trainer.forward_step({"index": [1]})
                if event == "failed-backward":
                    with self.assertRaisesRegex(RuntimeError, "native backward failed"):
                        trainer.accelerator.backward(RawLoss(0.5))
                    with self.assertRaisesRegex(CaptureError, "before an observed step"):
                        trainer.optimizer.step()
                    self.assertEqual(calls, ["forward", "backward"])
                    self.assertFalse((capture.output / "metrics.jsonl").exists())
                    continue
                trainer.accelerator.backward(RawLoss(0.5))
                metrics = capture.output / "metrics.jsonl"
                if event == "skip":
                    with self.assertRaisesRegex(CaptureError, "optimizer step 0 was skipped"):
                        trainer.optimizer.step()
                    self.assertEqual(calls, ["forward", "backward", "optimizer"])
                    self.assertFalse(metrics.exists())
                    continue
                if event == "scheduler-first":
                    with self.assertRaisesRegex(CaptureError, "scheduler completed before optimizer"):
                        trainer.scheduler.step()
                if event == "duplicate-backward":
                    with self.assertRaisesRegex(CaptureError, "duplicate pending step"):
                        trainer.accelerator.backward(RawLoss(0.5))
                trainer.optimizer.step()
                if event == "zero-first":
                    with self.assertRaisesRegex(CaptureError, "zero_grad completed before scheduler"):
                        trainer.optimizer.zero_grad()
                trainer.scheduler.step()
                self.assertFalse(metrics.exists())
                if event == "no-zero":
                    with self.assertRaises(CaptureError):
                        capture.finalize()
                    continue
                trainer.optimizer.zero_grad()
                self.assertEqual(calls, ["forward", "backward", "optimizer", "scheduler", "zero_grad"])
                if event == "absent-step":
                    with self.assertRaises(CaptureError):
                        capture.finalize()
                    continue
                trainer.forward_step({"index": [1 if event == "wrong-second-sample" else 2]})
                if event == "duplicate-step":
                    with self.assertRaisesRegex(CaptureError, "duplicate step 0"):
                        trainer.accelerator.backward(RawLoss(0.5))
                    continue
                trainer.cur_step = 2
                if event == "wrong-second-sample":
                    with self.assertRaisesRegex(CaptureError, "differs from frozen plan at step 1"):
                        trainer.accelerator.backward(RawLoss(0.5))
                    continue
                trainer.accelerator.backward(RawLoss(0.75))
                trainer.optimizer.step()
                trainer.scheduler.step()
                trainer.optimizer.zero_grad()
                if event == "extra-forward":
                    with self.assertRaisesRegex(CaptureError, "extra batch"):
                        trainer.forward_step({"index": [2]})
                capture.finalize()

    def test_refuses_loss_aggregation_and_non_numeric_values(self):
        for index, loss in enumerate((RawLoss(0.5, ndim=1), RawLoss(float("nan")), RawLoss(True))):
            capture, trainer, calls = self.attach_trainer(f"bad-loss-{index}")
            trainer.forward_step({"index": [1]})
            with self.assertRaisesRegex(CaptureError, "native total_loss"):
                trainer.accelerator.backward(loss)
            self.assertEqual(calls, ["forward"])
            self.assertFalse((capture.output / "metrics.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
