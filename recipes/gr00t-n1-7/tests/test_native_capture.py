"""Synthetic tests of the GR00T Trainer hook boundaries."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


RECIPE = str(Path(__file__).resolve().parents[1])
with patch.object(sys, "path", [RECIPE, *sys.path]):
    from native_capture import capture_native
    from sample_order import SamplePlan


class Scalar:
    ndim = 0

    def __init__(self, value, readbacks):
        self.value = value
        self.readbacks = readbacks

    def is_floating_point(self):
        return True

    def detach(self):
        return self

    def clone(self):
        return Scalar(self.value, self.readbacks)

    def __add__(self, value):
        return Scalar(self.value + value, self.readbacks)

    def __truediv__(self, other):
        divisor = other.value if isinstance(other, Scalar) else other
        return Scalar(self.value / divisor, self.readbacks)

    def item(self):
        self.readbacks.append(self.value)
        return self.value


class Array:
    def __init__(self, values, readbacks):
        self.values = values
        self.shape = (1, len(values))
        self.readbacks = readbacks

    def detach(self):
        return self

    def sum(self):
        return Scalar(float(sum(self.values)), self.readbacks)


class ActionHead:
    loss_value = 8.0 / 2.000001

    def __init__(self, readbacks):
        self.hooks = []
        self.readbacks = readbacks

    def register_forward_hook(self, hook):
        self.hooks.append(hook)
        return SimpleNamespace(remove=lambda: self.hooks.remove(hook))

    def __call__(self, batch):
        loss = Scalar(self.loss_value, self.readbacks)
        outputs = {"loss": loss, "action_loss": Array([3.0, 5.0, 0.0, 0.0], self.readbacks),
                   "action_mask": Array([1.0, 1.0, 0.0, 0.0], self.readbacks)}
        for hook in self.hooks:
            hook(self, (batch,), outputs)
        return outputs


class Accelerator:
    process_index = 0
    num_processes = 1
    gradient_accumulation_steps = 1
    optimizer_step_was_skipped = False

    def __init__(self):
        self.inputs = []

    def backward(self, loss, **kwargs):
        self.inputs.append((loss, kwargs))
        return "native backward"


class CallbackHandler:
    def __init__(self):
        self.calls = []

    def on_step_end(self, args, state, control):
        self.calls.append((state.global_step, control))
        return {"native_callback_return": control}


class Trainer:
    def __init__(self):
        self.readbacks = []
        self.model = SimpleNamespace(action_head=ActionHead(self.readbacks))
        self.args = SimpleNamespace(gradient_accumulation_steps=1, n_gpu=1)
        self.state = SimpleNamespace(global_step=0)
        self.accelerator = Accelerator()
        self.callback_handler = CallbackHandler()
        self.seen_batches = []
        self.results = []

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        outputs = model.action_head(inputs)
        self.loss = outputs["loss"]
        return (self.loss, outputs) if return_outputs else self.loss

    def training_step(self, model, inputs, num_items_in_batch=None):
        assert "_loong_sample_ids" not in inputs
        self.seen_batches.append(inputs)
        loss = self.compute_loss(model, inputs, num_items_in_batch=num_items_in_batch)
        argument = loss / 1
        self.results.append((argument, self.accelerator.backward(argument, native_kwarg=3)))
        return argument.detach()

    def update(self, payload, control=None):
        self.training_step(self.model, payload)
        self.state.global_step += 1
        return self.callback_handler.on_step_end(self.args, self.state, control)


def split_batch(batch):
    native_batch = dict(batch)
    return native_batch, tuple(native_batch.pop("_loong_sample_ids"))


class NativeCaptureTests(unittest.TestCase):
    ids = (("episode:7:frame:0", "episode:7:frame:1"),
           ("episode:19:frame:5", "episode:19:frame:2"))

    def setUp(self):
        self.trainer = Trainer()
        self.plan = SamplePlan(self.ids)

    def batch(self, step):
        return {"inputs": {"action": object()}, "_loong_sample_ids": list(self.ids[step])}

    def test_collects_real_order_and_two_loss_boundaries_after_successful_updates(self):
        first, second = self.batch(0), self.batch(1)
        with capture_native(self.trainer, self.plan, split_batch=split_batch) as capture:
            control = object()
            returned = self.trainer.update(first, control)
            self.assertIs(returned["native_callback_return"], control)
            self.trainer.update(second)
            self.assertEqual(self.trainer.readbacks, [])
        self.assertEqual([record.step for record in capture.records], [0, 1])
        self.assertEqual([record.sample_ids for record in capture.records], list(self.ids))
        for record in capture.records:
            self.assertEqual(record.compute_loss, 8.0 / 2.000001)
            self.assertEqual(record.total_loss, 8.0 / 2.000001)
        self.assertEqual(self.trainer.callback_handler.calls, [(1, control), (2, None)])
        self.assertIs(self.trainer.seen_batches[0]["inputs"], first["inputs"])
        self.assertIn("_loong_sample_ids", first)
        passed, kwargs = self.trainer.accelerator.inputs[0]
        returned_loss, backward_return = self.trainer.results[0]
        self.assertIs(passed, returned_loss)
        self.assertEqual(kwargs, {"native_kwarg": 3})
        self.assertEqual(backward_return, "native backward")
        self.assertEqual(self.trainer.model.action_head.hooks, [])

    def test_missing_or_reordered_metadata_cannot_be_replaced_by_the_plan(self):
        first = self.batch(0)
        for ids in (None, list(reversed(self.ids[0]))):
            with self.subTest(ids=ids):
                batch = {**first, "_loong_sample_ids": ids}
                with self.assertRaisesRegex(ValueError, "missing actual batch|sample position"):
                    with capture_native(self.trainer, self.plan, split_batch=split_batch):
                        self.trainer.update(batch)
                self.assertEqual(self.trainer.seen_batches, [])

        def replacement(batch):
            native, _ = split_batch(batch)
            return native, self.ids[0]

        with self.assertRaisesRegex(ValueError, "preserve actual IDs"):
            with capture_native(self.trainer, self.plan, split_batch=replacement):
                self.trainer.update(self.batch(1))
        self.assertEqual(self.trainer.seen_batches, [])

    def test_padded_mean_from_action_head_is_rejected_at_final_readback(self):
        head = self.trainer.model.action_head
        head.loss_value = 2.0
        with self.assertRaisesRegex(ValueError, "compute_loss 2.0 differs from masked reduction"):
            with capture_native(self.trainer, self.plan, split_batch=split_batch) as capture:
                for step in range(2):
                    self.trainer.update(self.batch(step))
                self.assertEqual(self.trainer.readbacks, [])
        with self.assertRaisesRegex(ValueError, "complete capture"):
            _ = capture.records
        self.assertEqual(head.hooks, [])

    def test_backward_input_is_independent_of_compute_loss_and_passed_unchanged(self):
        passed = Scalar(2.0, self.trainer.readbacks)

        def wrong_backward(model, inputs, num_items_in_batch=None):
            self.trainer.compute_loss(model, inputs, return_outputs=True)
            self.trainer.accelerator.backward(loss=passed)

        with patch.object(self.trainer, "training_step", wrong_backward):
            with self.assertRaisesRegex(ValueError, "backward argument 2.0 differs from compute_loss"):
                with capture_native(self.trainer, self.plan, split_batch=split_batch) as capture:
                    for step in range(2):
                        self.trainer.update(self.batch(step))
        self.assertIs(self.trainer.accelerator.inputs[0][0], passed)
        with self.assertRaisesRegex(ValueError, "complete capture"):
            _ = capture.records

    def test_loss_tensor_stays_native_when_the_values_are_deferred(self):
        original = self.trainer.training_step

        def mutated_step(model, inputs, *args, **kwargs):
            loss = original(model, inputs, *args, **kwargs)
            loss.value = -123.0
            return loss

        with patch.object(self.trainer, "training_step", mutated_step):
            with capture_native(self.trainer, self.plan, split_batch=split_batch) as capture:
                for step in range(2):
                    self.trainer.update(self.batch(step))
                self.assertEqual(self.trainer.readbacks, [])
        self.assertEqual(capture.records[0].total_loss, 8.0 / 2.000001)
        self.assertEqual(self.trainer.accelerator.inputs[0][0].value, -123.0)

    def test_rejects_incomplete_duplicate_and_skipped_updates(self):
        with self.assertRaisesRegex(ValueError, "0 of 2"):
            with capture_native(self.trainer, self.plan, split_batch=split_batch):
                self.trainer.training_step(self.trainer.model, self.batch(0))

        with self.assertRaisesRegex(ValueError, "previous training batch"):
            with capture_native(self.trainer, self.plan, split_batch=split_batch):
                self.trainer.training_step(self.trainer.model, self.batch(0))
                self.trainer.training_step(self.trainer.model, self.batch(0))

        self.trainer.accelerator.optimizer_step_was_skipped = True
        with self.assertRaisesRegex(ValueError, "optimizer update was skipped"):
            with capture_native(self.trainer, self.plan, split_batch=split_batch):
                self.trainer.update(self.batch(0))
        self.assertEqual(self.trainer.callback_handler.calls, [(1, None)])

    def test_duplicate_backward_or_duplicate_step_end_cannot_emit_records(self):
        original_step = self.trainer.training_step

        def twice(model, inputs, *args, **kwargs):
            loss = original_step(model, inputs, *args, **kwargs)
            self.trainer.accelerator.backward(loss)
            return loss

        with patch.object(self.trainer, "training_step", twice):
            with self.assertRaisesRegex(ValueError, "duplicate accelerator.backward"):
                with capture_native(self.trainer, self.plan, split_batch=split_batch):
                    self.trainer.update(self.batch(0))

        with self.assertRaisesRegex(ValueError, "unexpected optimizer step completion"):
            with capture_native(self.trainer, self.plan, split_batch=split_batch):
                self.trainer.update(self.batch(0))
                self.trainer.callback_handler.on_step_end(self.trainer.args, self.trainer.state, None)

    def test_rejects_nonfloating_or_nonfinite_backward_values(self):
        for value in (True, Scalar(float("inf"), self.trainer.readbacks)):
            with self.subTest(value=type(value).__name__):
                def step(model, inputs):
                    self.trainer.compute_loss(model, inputs)
                    self.trainer.accelerator.backward(value)

                with patch.object(self.trainer, "training_step", step):
                    with self.assertRaisesRegex(ValueError, "floating-point scalar"):
                        with capture_native(self.trainer, self.plan, split_batch=split_batch):
                            for n in range(2):
                                self.trainer.update(self.batch(n))
                self.trainer.state.global_step = 0

    def test_native_callback_exception_propagates_and_restores_every_hook(self):
        error = RuntimeError("native callback failed")
        callback = self.trainer.callback_handler

        def boom(args, state, control):
            raise error

        with patch.object(callback, "on_step_end", boom):
            compute = self.trainer.compute_loss
            training_step = self.trainer.training_step
            backward = self.trainer.accelerator.backward
            with self.assertRaises(RuntimeError) as raised:
                with capture_native(self.trainer, self.plan, split_batch=split_batch) as capture:
                    self.trainer.update(self.batch(0))
            self.assertIs(raised.exception, error)
            self.assertIs(callback.on_step_end, boom)
            self.assertEqual(self.trainer.compute_loss, compute)
            self.assertEqual(self.trainer.training_step, training_step)
            self.assertEqual(self.trainer.accelerator.backward, backward)
            self.assertEqual(self.trainer.model.action_head.hooks, [])
            self.assertEqual(self.trainer.readbacks, [])
        with self.assertRaisesRegex(ValueError, "complete capture"):
            _ = capture.records

    def test_evaluation_compute_loss_also_preserves_native_outputs(self):
        with capture_native(self.trainer, self.plan, split_batch=split_batch):
            loss, out = self.trainer.compute_loss(self.trainer.model, self.batch(0), return_outputs=True)
            self.assertIs(loss, out["loss"])
            for step in range(2):
                self.trainer.update(self.batch(step))

    def test_refuses_resumed_or_distributed_or_accumulating_run(self):
        for holder, key, bad in (
            (self.trainer.state, "global_step", 7), (self.trainer.accelerator, "num_processes", 2),
            (self.trainer.args, "gradient_accumulation_steps", 2),
            (self.trainer.accelerator, "gradient_accumulation_steps", 2),
            (self.trainer.args, "n_gpu", 2),
        ):
            with self.subTest(key=key), patch.object(holder, key, bad):
                with self.assertRaisesRegex(ValueError, key if key != "n_gpu" else "one visible"):
                    with capture_native(self.trainer, self.plan, split_batch=split_batch):
                        self.fail("invalid run should not be entered")

    def test_duplicate_attachment_is_refused_without_disturbing_the_first_capture(self):
        with capture_native(self.trainer, self.plan, split_batch=split_batch) as capture:
            with self.assertRaisesRegex(ValueError, "capture is already attached"):
                with capture_native(self.trainer, self.plan, split_batch=split_batch):
                    self.fail("second attachment would shadow the training hooks")
            for step in range(2):
                self.trainer.update(self.batch(step))
        self.assertEqual(len(capture.records), 2)

    def test_recomputed_compute_loss_cannot_impersonate_the_action_head_tensor(self):
        original = self.trainer.compute_loss

        def replacement(*args, **kwargs):
            loss = original(*args, **kwargs) / 1
            self.trainer.loss = loss
            return loss

        with patch.object(self.trainer, "compute_loss", replacement):
            with self.assertRaisesRegex(ValueError, "did not return the native action head loss"):
                with capture_native(self.trainer, self.plan, split_batch=split_batch):
                    self.trainer.update(self.batch(0))
        self.assertEqual(self.trainer.accelerator.inputs, [])
