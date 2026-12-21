"""Observe one prefix of the GR00T N1.7 native experiment."""

from collections.abc import Mapping
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass
import json
import math
from pathlib import Path
from unittest.mock import patch

from native_capture import StepObservation, capture_native
from sample_identity import split_batch, with_sample_identity
from sample_order import SampleContext, SamplePlan, _check_context, _match_settings


@dataclass(frozen=True)
class _Result:
    records: tuple[StepObservation, ...]
    training_args: object
    sample_context: SampleContext


class _Window:
    def __init__(self):
        self._result = None

    def _complete(self):
        if self._result is None:
            raise ValueError("window observations are available only after a complete experiment")
        return self._result

    @property
    def records(self) -> tuple[StepObservation, ...]:
        return self._complete().records

    @property
    def training_args(self):
        return self._complete().training_args

    @property
    def sample_context(self) -> SampleContext:
        return self._complete().sample_context


def _sample_context(mixture, args, num_workers):
    if len(mixture.datasets) != 1:
        raise ValueError("native window requires one training dataset")
    single, = mixture.datasets
    return SampleContext(
        dataset_path=Path(single.dataset_path).resolve(),
        embodiment=single.embodiment_tag.value,
        seed=args.seed,
        micro_batch_size=args.per_device_train_batch_size,
        num_workers=num_workers,
        shard_size=single.shard_size,
        episode_sampling_rate=single.episode_sampling_rate,
        num_shards_per_epoch=mixture.num_shards_per_epoch,
        action_delta_indices=tuple(single.modality_configs["action"].delta_indices),
        allow_padding=single.allow_padding,
    )


def _run_window(trainer, native_train, plan, resume_from_checkpoint, kwargs):
    from transformers.trainer_callback import TrainerCallback
    from transformers.trainer_utils import get_last_checkpoint

    args = trainer.args
    if ((resume_from_checkpoint is not None and type(resume_from_checkpoint) is not bool)
            or "model_path" in kwargs):
        raise ValueError("native window does not accept an explicit resume checkpoint")
    output_dir = Path(args.output_dir)
    if ((output_dir.is_dir() and get_last_checkpoint(str(output_dir)) is not None)
            or (output_dir / "trainer_state.json").exists()):
        raise ValueError(
            f"native window requires a fresh output directory with no checkpoint or old state: {output_dir}"
        )

    steps = len(plan.batches)
    if type(args.max_steps) is not int or args.max_steps < steps:
        raise ValueError(f"native max_steps must be a positive integer at least {steps}; got {args.max_steps!r}")
    context = _sample_context(trainer.train_dataset, args, plan.num_workers)
    _check_context(trainer.train_dataset, context, args, args.train_batch_size,
                   trainer.multiprocessing_context)
    if any(len(batch) != context.micro_batch_size for batch in plan.batches):
        raise ValueError("sample plan batch size differs from the native micro batch size")

    native_loader = trainer.get_train_dataloader
    saw_loader = False

    def train_loader(*loader_args, **loader_kwargs):
        nonlocal saw_loader
        mixture = trainer.train_dataset
        _check_context(mixture, context, trainer.args, trainer._train_batch_size,
                       trainer.multiprocessing_context)
        dataset, collator = with_sample_identity(mixture, trainer.data_collator)
        # Only training loader construction receives the sidecar dataset and collator.
        with patch.object(trainer, "train_dataset", dataset), patch.object(trainer, "data_collator", collator):
            loader = native_loader(*loader_args, **loader_kwargs)
        if loader.dataset is not dataset or loader.collate_fn is not collator:
            raise ValueError("native training DataLoader lost its sample identity inputs")
        mp = loader.multiprocessing_context
        _match_settings((
            ("DataLoader.batch_size", loader.batch_size, context.micro_batch_size),
            ("DataLoader.num_workers", loader.num_workers, context.num_workers),
            ("DataLoader.multiprocessing_context", mp.get_start_method() if mp is not None else None, "fork"),
            ("DataLoader.persistent_workers", loader.persistent_workers, True),
            ("DataLoader.in_order", getattr(loader, "in_order", None), True),
            ("DataLoader.pin_memory", loader.pin_memory, args.dataloader_pin_memory),
            ("DataLoader.drop_last", loader.drop_last, False),
        ))
        saw_loader = True
        return loader

    class StopAtWindow(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step == steps:
                control.should_training_stop = True
            return control

    stopper = StopAtWindow()
    try:
        trainer.add_callback(stopper)
        with patch.object(trainer, "get_train_dataloader", train_loader):
            with capture_native(trainer, plan, split_batch=split_batch) as capture:
                # Native True resolves to None in a fresh directory. Pass that
                # resolution explicitly, so the native call cannot auto-resume.
                returned = native_train(resume_from_checkpoint=None, **kwargs)
                if not saw_loader:
                    raise ValueError("native training did not construct its training DataLoader")
    finally:
        trainer.remove_callback(stopper)
    return returned, _Result(capture.records, args, context)


def _log_throughput(train_output, records):
    steps = len(records)
    reported_step = getattr(train_output, "global_step", None)
    metrics = getattr(train_output, "metrics", None)
    if not steps or type(reported_step) is not int or reported_step != steps or not isinstance(metrics, Mapping):
        return
    runtime = metrics.get("train_runtime")
    if type(runtime) not in (int, float) or runtime <= 0:
        return
    try:
        runtime = float(runtime)
    except OverflowError:
        return
    if not math.isfinite(runtime):
        return

    samples = sum(len(record.sample_ids) for record in records)
    steps_per_second = steps / runtime
    samples_per_second = samples / runtime
    if not (math.isfinite(steps_per_second) and math.isfinite(samples_per_second)):
        return
    payload = {
        "completed_steps": steps,
        "consumed_samples": samples,
        "runtime_seconds": runtime,
        "steps_per_second": steps_per_second,
        "samples_per_second": samples_per_second,
    }
    with suppress(OSError, ValueError):
        print("GR00T_WINDOW_THROUGHPUT " + json.dumps(payload, allow_nan=False))


@contextmanager
def observe_native_window(experiment_module, plan: SamplePlan):
    """Install the recipe on the one Trainer built by experiment_module.run."""
    if not isinstance(plan, SamplePlan) or not plan.batches:
        raise ValueError("native window requires a nonempty recipe SamplePlan")
    if plan.num_workers is None:
        raise ValueError("native window requires the sample plan worker count")
    window = _Window()
    native_trainer = experiment_module.Gr00tTrainer
    constructions = calls = 0
    train_output = result = None

    with ExitStack() as stack:
        def construct(*args, **kwargs):
            nonlocal constructions
            constructions += 1
            if constructions != 1:
                raise ValueError("native window requires exactly one Gr00tTrainer")
            trainer = native_trainer(*args, **kwargs)
            native_train = trainer.train

            def train(resume_from_checkpoint=None, **kwargs):
                nonlocal calls, result, train_output
                calls += 1
                if calls != 1:
                    raise ValueError("native window requires exactly one Trainer.train call")
                train_output, result = _run_window(trainer, native_train, plan, resume_from_checkpoint, kwargs)
                return train_output

            stack.enter_context(patch.object(trainer, "train", train))
            return trainer

        stack.enter_context(patch.object(experiment_module, "Gr00tTrainer", construct))
        yield window
    if constructions != 1 or calls != 1 or result is None:
        raise ValueError("native window requires one complete Gr00tTrainer training call")
    window._result = result
    _log_throughput(train_output, result.records)
