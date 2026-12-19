"""Observe the native GR00T N1.7 Trainer at one batch per optimizer step."""

from collections.abc import Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import math
from unittest.mock import patch

from sample_order import SamplePlan


_SAMPLE_IDS_KEY = "_loong_sample_ids"


@dataclass(frozen=True)
class StepObservation:
    step: int
    sample_ids: tuple[str, ...]
    compute_loss: float
    total_loss: float  # The argument to accelerator.backward, before its own scaling.


@dataclass
class _Step:
    step: int
    sample_ids: tuple[str, ...]
    head: object = None
    expected: object = None
    compute: object = None
    backward: object = None


def _snapshot(value, label):
    is_float = getattr(value, "is_floating_point", None)
    if getattr(value, "ndim", None) != 0 or not callable(is_float) or not is_float():
        raise ValueError(f"{label} must be a floating-point scalar tensor")
    return value.detach().clone()


def _finite_value(tensor, label, step):
    value = tensor.item()
    if type(value) is not float or not math.isfinite(value):
        raise ValueError(f"step {step}: {label} must be a finite floating-point scalar")
    return value


class _Capture:
    def __init__(self, trainer, plan, split_batch):
        self.trainer = trainer
        self.plan = plan
        self.split_batch = split_batch
        self.original_step = trainer.training_step
        self.original_compute = trainer.compute_loss
        self.original_backward = trainer.accelerator.backward
        self.original_step_end = trainer.callback_handler.on_step_end
        self.active = None
        self.awaiting_step_end = None
        self.inside_compute = False
        self.completed = []
        self.result = None

    @property
    def records(self) -> tuple[StepObservation, ...]:
        if self.result is None:
            raise ValueError("observations are available only after a complete capture")
        return self.result

    def training_step(self, model, inputs, *args, **kwargs):
        step = self.trainer.state.global_step
        if self.active is not None or self.awaiting_step_end is not None:
            raise ValueError(f"step {step}: previous training batch has no completed optimizer step")
        if type(step) is not int or step != len(self.completed) or step >= len(self.plan.batches):
            raise ValueError(f"unexpected training step {step}; expected step {len(self.completed)} in plan")
        raw_ids = inputs.get(_SAMPLE_IDS_KEY) if isinstance(inputs, Mapping) else None
        if not isinstance(raw_ids, Sequence) or isinstance(raw_ids, (str, bytes)):
            raise ValueError(f"step {step}: missing actual batch {_SAMPLE_IDS_KEY}")
        observed = tuple(raw_ids)
        if any(not isinstance(sample, str) for sample in observed):
            raise ValueError(f"step {step}: actual batch IDs must be strings")
        native_inputs, ids = self.split_batch(inputs)
        if (not isinstance(native_inputs, Mapping) or _SAMPLE_IDS_KEY in native_inputs
                or not isinstance(ids, tuple) or ids != observed):
            raise ValueError(f"step {step}: split_batch must remove the sidecar and preserve actual IDs")
        self.plan.verify_step(step, ids)
        self.active = pending = _Step(step, ids)
        try:
            result = self.original_step(model, native_inputs, *args, **kwargs)
            if pending.compute is None or pending.backward is None:
                raise ValueError(f"step {step}: missing native compute_loss or accelerator.backward call")
            self.awaiting_step_end = pending
            return result
        finally:
            self.active = None

    def head_forward(self, _module, _inputs, output):
        if not self.inside_compute:
            return
        pending = self.active
        if pending.head is not None:
            raise ValueError(f"step {pending.step}: duplicate action head output inside compute_loss")
        pending.head = output["loss"]
        masked, mask = output["action_loss"], output["action_mask"]
        if not masked.shape or 0 in masked.shape or masked.shape != mask.shape:
            raise ValueError(f"step {pending.step}: action_loss and action_mask must have the same nonempty shape")
        # Recompute from the native masked elementwise values on-device, with
        # the original reduction dtype and epsilon. Keep only the scalar.
        pending.expected = masked.detach().sum() / (mask.detach().sum() + 1e-6)

    def compute_loss(self, model, inputs, *args, **kwargs):
        pending = self.active
        if pending is None:
            return self.original_compute(model, inputs, *args, **kwargs)
        if self.inside_compute or pending.compute is not None:
            raise ValueError(f"step {pending.step}: duplicate compute_loss call")
        self.inside_compute = True
        try:
            result = self.original_compute(model, inputs, *args, **kwargs)
            loss = result[0] if isinstance(result, tuple) else result
            if pending.expected is None or loss is not pending.head or loss is not self.trainer.loss:
                raise ValueError(f"step {pending.step}: compute_loss did not return the native action head loss")
            pending.compute = _snapshot(loss, "compute_loss")
            return result
        finally:
            self.inside_compute = False
            pending.head = None

    def backward(self, loss, *args, **kwargs):
        pending = self.active
        if pending is None or pending.compute is None:
            raise ValueError("accelerator.backward outside an observed native compute_loss step")
        if pending.backward is not None:
            raise ValueError(f"step {pending.step}: duplicate accelerator.backward call")
        pending.backward = _snapshot(loss, "accelerator.backward argument")
        return self.original_backward(loss, *args, **kwargs)

    def on_step_end(self, args, state, control, **kwargs):
        global_step = state.global_step
        skipped = self.trainer.accelerator.optimizer_step_was_skipped
        result = self.original_step_end(args, state, control, **kwargs)
        pending = self.awaiting_step_end
        if pending is None or type(global_step) is not int or global_step != pending.step + 1:
            raise ValueError(f"unexpected optimizer step completion at global_step {global_step}")
        if skipped:
            raise ValueError(f"step {pending.step}: optimizer update was skipped")
        self.completed.append(pending)
        self.awaiting_step_end = None
        return result

    def finish(self):
        steps = len(self.plan.batches)
        if (self.awaiting_step_end is not None or len(self.completed) != steps
                or self.trainer.state.global_step != steps):
            raise ValueError(f"incomplete sample window: {len(self.completed)} of {steps} completed optimizer steps")
        records = []
        for pending in self.completed:
            step = pending.step
            compute = _finite_value(pending.compute, "compute_loss", step)
            backward = _finite_value(pending.backward, "accelerator.backward argument", step)
            expected = _finite_value(pending.expected, "native masked reduction", step)
            if compute != expected:
                raise ValueError(f"step {step}: compute_loss {compute!r} differs from masked reduction {expected!r}")
            if backward != compute:
                raise ValueError(
                    f"step {step}: accelerator.backward argument {backward!r} differs from compute_loss {compute!r}"
                )
            records.append(StepObservation(step, pending.sample_ids, compute, backward))
        self.result = tuple(records)
        self.completed.clear()


@contextmanager
def capture_native(trainer, plan: SamplePlan, *, split_batch):
    """Observe a fresh native run and make the complete in-memory records available on exit."""
    if isinstance(getattr(trainer.training_step, "__self__", None), _Capture):
        raise ValueError("capture is already attached to this Trainer")
    accelerator = trainer.accelerator
    for label, actual, expected in (
        ("process_index", accelerator.process_index, 0),
        ("num_processes", accelerator.num_processes, 1),
        ("Trainer gradient_accumulation_steps", trainer.args.gradient_accumulation_steps, 1),
        ("Accelerator gradient_accumulation_steps", accelerator.gradient_accumulation_steps, 1),
        ("global_step", trainer.state.global_step, 0),
    ):
        if type(actual) is not int or actual != expected:
            raise ValueError(f"{label}: expected {expected}, got {actual!r}")
    if type(trainer.args.n_gpu) is not int or trainer.args.n_gpu not in (0, 1):
        raise ValueError("capture requires at most one visible Trainer GPU")
    if not isinstance(plan, SamplePlan) or not plan.batches:
        raise ValueError("capture requires a nonempty recipe SamplePlan")
    if not callable(split_batch):
        raise ValueError("capture requires a split_batch callback")

    capture = _Capture(trainer, plan, split_batch)
    with ExitStack() as stack:
        handle = trainer.model.action_head.register_forward_hook(capture.head_forward)
        stack.callback(handle.remove)
        stack.enter_context(patch.object(trainer, "training_step", capture.training_step))
        stack.enter_context(patch.object(trainer, "compute_loss", capture.compute_loss))
        stack.enter_context(patch.object(accelerator, "backward", capture.backward))
        stack.enter_context(patch.object(trainer.callback_handler, "on_step_end", capture.on_step_end))
        yield capture
    capture.finish()
