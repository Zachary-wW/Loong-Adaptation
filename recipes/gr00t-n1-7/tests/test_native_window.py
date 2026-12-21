"""Exercise native window assembly through a synthetic experiment and Trainer."""

from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from itertools import islice, repeat
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from test_native_capture import Trainer as StepTrainer
from test_sample_identity import Collator, Mixture


RECIPE = str(Path(__file__).resolve().parents[1])
with patch.object(sys, "path", [RECIPE, *sys.path]):
    from native_capture import StepObservation
    from native_window import observe_native_window
    from sample_order import SampleContext, SamplePlan


class TrainerCallback:
    def on_step_end(self, args, state, control, **kwargs):
        return None


class NativeCallback(TrainerCallback):
    def __init__(self):
        self.steps = []

    def on_step_end(self, args, state, control, **kwargs):
        self.steps.append(state.global_step)


class CallbackHandler:
    def __init__(self):
        self.callbacks = []

    def on_step_end(self, args, state, control):
        for callback in self.callbacks:
            returned = callback.on_step_end(args, state, control)
            if returned is not None:
                control = returned
        return control


class Loader:
    def __init__(self, trainer):
        self.dataset = trainer.train_dataset
        self.collate_fn = trainer.data_collator
        self.batch_size = trainer._train_batch_size
        self.num_workers = trainer.args.dataloader_num_workers
        self.persistent_workers = self.num_workers > 0
        self.multiprocessing_context = SimpleNamespace(get_start_method=lambda: trainer.multiprocessing_context)
        self.in_order = True
        self.pin_memory = trainer.args.dataloader_pin_memory
        self.drop_last = False

    def __iter__(self):
        while True:
            samples = iter(self.dataset)
            while batch := list(islice(samples, self.batch_size)):
                yield self.collate_fn(batch)


class Trainer(StepTrainer):
    def __init__(self, *, args, train_dataset, data_collator, multiprocessing_context):
        super().__init__()
        self.args = args
        self.train_dataset = train_dataset
        self.data_collator = data_collator
        self.multiprocessing_context = multiprocessing_context
        self.callback_handler = CallbackHandler()
        self.calls = []
        self.saved = False

    def add_callback(self, callback):
        self.callback_handler.callbacks.append(callback)

    def remove_callback(self, callback):
        self.callback_handler.callbacks.remove(callback)

    def save_model(self):
        self.saved = True

    def get_train_dataloader(self):
        return Loader(self)

    def train(self, resume_from_checkpoint=None):
        self.calls.append(resume_from_checkpoint)
        self.schedule_args = (self.args.max_steps, self.args.warmup_ratio, self.args.lr_scheduler_type)
        self._train_batch_size = self.args.train_batch_size
        loader = self.get_train_dataloader()
        iterator = iter(loader)
        control = SimpleNamespace(should_training_stop=False)
        for _ in range(self.args.max_steps):
            control = self.update(next(iterator), control)
            if control.should_training_stop:
                break
        return getattr(self.args, "train_output", "native train result")


class Experiment:
    Gr00tTrainer = Trainer
    resume_from_checkpoint = True

    def run(self, config):
        trainer = self.Gr00tTrainer(
            args=config.args, train_dataset=config.dataset, data_collator=config.collator,
            multiprocessing_context="fork",
        )
        self.trainer = trainer
        self.callback = NativeCallback()
        trainer.add_callback(self.callback)
        self.train_result = trainer.train(resume_from_checkpoint=self.resume_from_checkpoint)
        trainer.save_model()


def get_last_checkpoint(directory):
    checkpoints = [p for p in Path(directory).iterdir()
                   if p.is_dir() and re.fullmatch(r"checkpoint-\d+", p.name)]
    return str(max(checkpoints, key=lambda p: int(p.name.split("-")[1]))) if checkpoints else None


class NativeWindowTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=Path(RECIPE).parents[1])
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.experiment = Experiment()
        self.args = SimpleNamespace(
            output_dir=temp.name, max_steps=10_000, warmup_ratio=0.05, lr_scheduler_type="cosine",
            seed=42, per_device_train_batch_size=2, train_batch_size=2, dataloader_num_workers=4,
            gradient_accumulation_steps=1, n_gpu=1, optim="adamw_torch", remove_unused_columns=False,
            dataloader_pin_memory=True,
        )
        self.dataset = Mixture()
        single, = self.dataset.datasets
        self.dataset.rank = self.dataset.epoch = 0
        self.dataset.world_size = 1
        self.dataset.seed = single.seed = 42
        self.dataset.training = True
        self.dataset.num_shards_per_epoch = 100
        self.dataset.shard_sampling_schedule = [(0, 0)] * 100
        self.dataset.worker_id = self.dataset.num_workers = self.dataset.curr_shard = None
        self.dataset._executor = self.dataset._cache_job = None
        single.dataset_path = single.episode_loader.dataset_path = self.directory / "fixture-data"
        single.embodiment_tag = SimpleNamespace(value="new_embodiment")
        single.shard_size = 8
        single.episode_sampling_rate = 0.1
        single.modality_configs = {"action": SimpleNamespace(delta_indices=[0, 1])}
        single.action_horizon = 2
        single.allow_padding = False
        self.collator = Collator()
        self.config = SimpleNamespace(args=self.args, dataset=self.dataset, collator=self.collator)
        self.plan = SamplePlan((
            ("episode:91:frame:2", "episode:8:frame:0"),
            ("episode:91:frame:2", "episode:8:frame:3"),
        ), num_workers=4)
        utilities = ModuleType("transformers.trainer_utils")
        utilities.get_last_checkpoint = get_last_checkpoint
        callbacks = ModuleType("transformers.trainer_callback")
        callbacks.TrainerCallback = TrainerCallback
        modules = patch.dict(sys.modules, {utilities.__name__: utilities, callbacks.__name__: callbacks})
        modules.start()
        self.addCleanup(modules.stop)

    def test_native_run_stops_at_plan_without_rescaling_schedule_and_returns_complete_records(self):
        with observe_native_window(self.experiment, self.plan) as window:
            self.experiment.run(self.config)
            with self.assertRaisesRegex(ValueError, "complete"):
                _ = window.records

        trainer = self.experiment.trainer
        self.assertEqual(trainer.calls, [None])
        self.assertEqual(trainer.schedule_args, (10_000, 0.05, "cosine"))
        self.assertEqual(trainer.state.global_step, 2)
        self.assertEqual(self.experiment.callback.steps, [1, 2])
        self.assertEqual(trainer.callback_handler.callbacks, [self.experiment.callback])
        self.assertEqual(self.experiment.train_result, "native train result")
        self.assertTrue(trainer.saved)
        self.assertIs(trainer.train_dataset, self.dataset)
        self.assertIs(trainer.data_collator, self.collator)
        self.assertIs(self.experiment.Gr00tTrainer, Trainer)
        self.assertIs(window.training_args, self.args)
        self.assertEqual(window.sample_context, SampleContext(
            dataset_path=self.directory / "fixture-data", embodiment="new_embodiment",
            seed=42, micro_batch_size=2, num_workers=4, shard_size=8, episode_sampling_rate=0.1,
            num_shards_per_epoch=100, action_delta_indices=(0, 1), allow_padding=False,
        ))
        self.assertEqual(window.records, tuple(
            StepObservation(step, ids, 8.0 / 2.000001, 8.0 / 2.000001)
            for step, ids in enumerate(self.plan.batches)
        ))
        self.assertEqual([batch["inputs"]["action"] for batch in trainer.seen_batches], [[13, 21], [13, 24]])

    def test_existing_checkpoint_or_trainer_state_is_rejected_before_train(self):
        for name, resume_flag in (("checkpoint-17", False), ("trainer_state.json", True)):
            self.experiment.resume_from_checkpoint = resume_flag
            stale = self.directory / name
            if name.startswith("checkpoint"):
                stale.mkdir()
            else:
                stale.write_text('{"global_step":17}')
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, "no checkpoint or old state"):
                    with observe_native_window(self.experiment, self.plan) as window:
                        self.experiment.run(self.config)
                self.assertEqual(self.experiment.trainer.calls, [])
                self.assertIs(self.experiment.Gr00tTrainer, Trainer)
                with self.assertRaisesRegex(ValueError, "complete"):
                    _ = window.records
            # Run each case in an otherwise fresh directory.
            if stale.is_dir():
                stale.rmdir()
            else:
                stale.unlink()

    def test_loaded_progress_explicit_resume_and_large_window_do_not_call_train(self):
        for attribute, wrong, reason in (
            ("previous_step", 3, "global_step"),
            ("resume_flag", "checkpoint-3", "explicit resume checkpoint"),
            ("max_steps", 1, "max_steps"),
        ):
            with self.subTest(attribute=attribute):
                class Variant(Trainer):
                    def __init__(self, **kwargs):
                        super().__init__(**kwargs)
                        if attribute == "previous_step":
                            self.state.global_step = wrong

                def run():
                    trainer = self.experiment.Gr00tTrainer(
                        args=self.args, train_dataset=self.dataset, data_collator=self.collator,
                        multiprocessing_context="fork",
                    )
                    self.experiment.trainer = trainer
                    return trainer.train(resume_from_checkpoint=wrong if attribute == "resume_flag" else True)

                with patch.object(self.experiment, "Gr00tTrainer", Variant), patch.object(
                    self.args, "max_steps", wrong if attribute == "max_steps" else self.args.max_steps,
                ):
                    with self.assertRaisesRegex(ValueError, reason):
                        with observe_native_window(self.experiment, self.plan):
                            run()
                    self.assertIs(self.experiment.Gr00tTrainer, Variant)
                self.assertEqual(self.experiment.trainer.calls, [])

    def test_rejects_worker_count_drift_even_when_loader_matches_trainer(self):
        self.args.dataloader_num_workers = 2
        with self.assertRaisesRegex(ValueError, "dataloader_num_workers: expected 4, got 2"):
            with observe_native_window(self.experiment, self.plan):
                self.experiment.run(self.config)
        self.assertEqual(self.experiment.trainer.calls, [])

    def test_rejects_native_context_drift_and_observed_zero_worker_loader(self):
        self.dataset.seed = 43
        with self.assertRaisesRegex(ValueError, "mixture.seed"):
            with observe_native_window(self.experiment, self.plan):
                self.experiment.run(self.config)
        self.assertEqual(self.experiment.trainer.calls, [])
        self.dataset.seed = 42

        def fallback(trainer):
            loader = Loader(trainer)
            loader.num_workers = 0
            return loader

        with patch.object(Trainer, "get_train_dataloader", fallback):
            with self.assertRaisesRegex(ValueError, "DataLoader.num_workers"):
                with observe_native_window(self.experiment, self.plan):
                    self.experiment.run(self.config)
        trainer = self.experiment.trainer
        self.assertEqual(len(trainer.calls), 1)
        self.assertEqual(trainer.state.global_step, 0)
        self.assertIs(trainer.train_dataset, self.dataset)
        self.assertIs(trainer.data_collator, self.collator)
        self.assertEqual(trainer.callback_handler.callbacks, [self.experiment.callback])

    def test_actual_later_batch_must_match_plan_and_restores_capture_on_error(self):
        wrong = replace(self.plan, batches=(self.plan.batches[0], tuple(reversed(self.plan.batches[1]))))
        with self.assertRaisesRegex(ValueError, "step 1 sample position"):
            with observe_native_window(self.experiment, wrong) as window:
                self.experiment.run(self.config)
        trainer = self.experiment.trainer
        self.assertEqual(trainer.state.global_step, 1)
        self.assertEqual(len(trainer.calls), 1)
        self.assertFalse(trainer.saved)
        self.assertEqual(trainer.callback_handler.callbacks, [self.experiment.callback])
        self.assertEqual(trainer.model.action_head.hooks, [])
        self.assertIs(self.experiment.Gr00tTrainer, Trainer)
        with self.assertRaisesRegex(ValueError, "complete"):
            _ = window.records

    def test_second_trainer_or_second_train_call_is_refused(self):
        with self.assertRaisesRegex(ValueError, "one Gr00tTrainer"):
            with observe_native_window(self.experiment, self.plan):
                self.experiment.run(self.config)
                self.experiment.run(self.config)
        self.assertEqual(len(self.experiment.trainer.calls), 1)
        self.assertIs(self.experiment.Gr00tTrainer, Trainer)
        with self.assertRaisesRegex(ValueError, "one Trainer.train"):
            with observe_native_window(self.experiment, self.plan) as window:
                self.experiment.run(self.config)
                self.experiment.trainer.train()
        self.assertEqual(len(self.experiment.trainer.calls), 1)
        with self.assertRaisesRegex(ValueError, "complete"):
            _ = window.records

    def test_native_save_exception_retains_native_error_and_hides_the_window(self):
        failure = RuntimeError("native save failed")
        self.args.train_output = SimpleNamespace(global_step=2, metrics={"train_runtime": 2.0})

        def fail_save(_trainer):
            raise failure

        with patch.object(Trainer, "save_model", fail_save), redirect_stdout(StringIO()) as output:
            with self.assertRaises(RuntimeError) as caught:
                with observe_native_window(self.experiment, self.plan) as window:
                    self.experiment.run(self.config)
        self.assertIs(caught.exception, failure)
        self.assertEqual(output.getvalue(), "")
        with self.assertRaisesRegex(ValueError, "complete"):
            _ = window.records
        trainer = self.experiment.trainer
        self.assertEqual(trainer.state.global_step, 2)
        self.assertNotIn("train", vars(trainer))
        self.assertNotIn("get_train_dataloader", vars(trainer))
        self.assertIs(self.experiment.Gr00tTrainer, Trainer)

    def test_callback_installation_failure_does_not_leave_a_stop_callback(self):
        class Variant(Trainer):
            def add_callback(self, callback):
                super().add_callback(callback)
                if not isinstance(callback, NativeCallback):
                    raise RuntimeError("callback installation failed")

        with patch.object(self.experiment, "Gr00tTrainer", Variant):
            with self.assertRaisesRegex(RuntimeError, "callback installation"):
                with observe_native_window(self.experiment, self.plan):
                    self.experiment.run(self.config)
        self.assertEqual(self.experiment.trainer.callback_handler.callbacks, [self.experiment.callback])

    def test_context_without_a_native_run_cannot_publish_records(self):
        with self.assertRaisesRegex(ValueError, "one complete"):
            with observe_native_window(self.experiment, self.plan) as window:
                pass
        self.assertIs(self.experiment.Gr00tTrainer, Trainer)
        with self.assertRaisesRegex(ValueError, "complete"):
            _ = window.sample_context

    def test_requires_fixed_positive_integer_native_horizon_covering_the_window(self):
        for max_steps in (-1, 0, True, 3.5, "10000", None, 1):
            plan = replace(self.plan, batches=self.plan.batches[:1]) if max_steps is True else self.plan
            with self.subTest(max_steps=max_steps), patch.object(self.args, "max_steps", max_steps):
                with self.assertRaisesRegex(ValueError, "max_steps"):
                    with observe_native_window(self.experiment, plan):
                        self.experiment.run(self.config)
                self.assertEqual(self.experiment.trainer.calls, [])
                self.assertFalse(self.experiment.trainer.saved)
                self.assertEqual(self.experiment.trainer.callback_handler.callbacks, [self.experiment.callback])

    def test_native_horizon_equal_to_window_is_supported(self):
        self.args.max_steps = len(self.plan.batches)
        with observe_native_window(self.experiment, self.plan) as window:
            self.experiment.run(self.config)
        self.assertEqual(len(window.records), self.args.max_steps)
        self.assertEqual(self.experiment.trainer.schedule_args, (2, 0.05, "cosine"))

    def test_window_throughput_uses_completed_counts_and_preserves_native_output(self):
        class WiderMixture(Mixture):
            def __iter__(self):
                for sample in super().__iter__():
                    yield from repeat(sample, 16)

        mixture = WiderMixture()
        mixture.__dict__.update(vars(self.dataset))
        self.config.dataset = mixture
        self.args.train_batch_size = self.args.per_device_train_batch_size = 32
        batches = tuple(tuple(sample for sample in batch for _ in range(16)) for batch in self.plan.batches)
        plan = replace(self.plan, batches=batches)
        original_metrics = {
            "train_runtime": 2.0,
            "train_steps_per_second": 5000.0,
            "train_samples_per_second": 160000.0,
        }
        self.args.train_output = SimpleNamespace(global_step=2, metrics=original_metrics.copy())
        with redirect_stdout(StringIO()) as output:
            with observe_native_window(self.experiment, plan) as window:
                self.experiment.run(self.config)
                self.assertEqual(output.getvalue(), "")
        line, = output.getvalue().splitlines()
        prefix, payload = line.split(" ", 1)
        self.assertEqual(prefix, "GR00T_WINDOW_THROUGHPUT")
        self.assertEqual(json.loads(payload), {
            "completed_steps": 2, "consumed_samples": 64, "runtime_seconds": 2.0,
            "steps_per_second": 1.0, "samples_per_second": 32.0,
        })
        self.assertIs(self.experiment.train_result, self.args.train_output)
        self.assertEqual(self.experiment.train_result.metrics, original_metrics)
        self.assertEqual(sum(len(record.sample_ids) for record in window.records), 64)


    def test_invalid_timing_or_conflicting_step_totals_do_not_change_success(self):
        invalid_outputs = [
            None,
            SimpleNamespace(global_step=2),
            SimpleNamespace(global_step=2, metrics=None),
            SimpleNamespace(global_step=2, metrics={}),
            SimpleNamespace(metrics={"train_runtime": 2.0}),
            *(SimpleNamespace(global_step=2, metrics={"train_runtime": value}) for value in (
                None, True, "2", 0, -1, float("nan"), float("inf"), -float("inf"), 5e-324, 10**400,
            )),
            *(SimpleNamespace(global_step=step, metrics={"train_runtime": 2.0})
              for step in (1, 10_000, 2.0, True)),
        ]
        for index, native_output in enumerate(invalid_outputs):
            with self.subTest(case=index), redirect_stdout(StringIO()) as output:
                self.args.train_output = native_output
                with observe_native_window(self.experiment, self.plan) as window:
                    self.experiment.run(self.config)
                self.assertEqual(output.getvalue(), "")
                self.assertEqual(len(window.records), 2)
                self.assertIs(self.experiment.train_result, native_output)

    def test_incomplete_window_emits_no_throughput_with_valid_native_timing(self):
        self.args.train_output = SimpleNamespace(global_step=1, metrics={"train_runtime": 2.0})
        original = NativeCallback.on_step_end

        def stop_early(callback, args, state, control, **kwargs):
            original(callback, args, state, control, **kwargs)
            control.should_training_stop = True
            return control

        with patch.object(NativeCallback, "on_step_end", stop_early), redirect_stdout(StringIO()) as output:
            with self.assertRaisesRegex(ValueError, "incomplete sample window"):
                with observe_native_window(self.experiment, self.plan) as window:
                    self.experiment.run(self.config)
        self.assertEqual(output.getvalue(), "")
        with self.assertRaisesRegex(ValueError, "complete"):
            _ = window.records

    def test_stdout_failure_does_not_discard_a_valid_window(self):
        self.args.train_output = SimpleNamespace(global_step=2, metrics={"train_runtime": 2.0})

        class ClosedStdout:
            def write(self, _value):
                raise BrokenPipeError()

        with redirect_stdout(ClosedStdout()):
            with observe_native_window(self.experiment, self.plan) as window:
                self.experiment.run(self.config)
        self.assertEqual(len(window.records), 2)
        self.assertIs(self.experiment.train_result, self.args.train_output)
