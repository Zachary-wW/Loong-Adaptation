"""Exercise the recipe against synthetic GR00T and PyTorch boundaries."""

from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace, ModuleType
import unittest
from unittest.mock import patch


RECIPE = str(Path(__file__).resolve().parents[1])
with patch.object(sys, "path", [RECIPE, *sys.path]):
    from sample_order import SampleContext, collect_sample_plan, format_sample_id


class EpisodeLoader:
    dataset_path = Path("fixture-data")
    episodes_metadata = [{"episode_index": 7}, {"episode_index": 19}]

    def __getitem__(self, episode):
        raise AssertionError("the plan attempted to read the original trajectory")


class SingleStepDataset:
    dataset_path = EpisodeLoader.dataset_path
    embodiment_tag = SimpleNamespace(value="new_embodiment")
    seed = 42
    shard_size = 8
    episode_sampling_rate = 0.1
    modality_configs = {"action": SimpleNamespace(delta_indices=[0, 1])}
    action_horizon = 2
    allow_padding = False
    episode_loader = EpisodeLoader()
    shards = (
        ((0, (0, 1, 2, 3)),),
        ((1, (5, 2)),),
    )

    def get_effective_episode_length(self, episode):
        return (4, 6)[episode]

    def get_datapoint(self, episode, frame):
        raise AssertionError("the plan attempted to process the original sample")

    def get_shard(self, shard):
        return [self.get_datapoint(self.episode_loader[episode], frame)
                for episode, frames in self.shards[shard] for frame in frames]


class Mixture:
    rank = 0
    world_size = 1
    training = True
    epoch = 0
    seed = 42
    num_shards_per_epoch = 100
    shard_sampling_schedule = ((0, 0), (0, 1)) * 50
    worker_id = num_workers = curr_shard = _executor = _cache_job = None

    def __init__(self):
        self.datasets = [SingleStepDataset()]


class LoaderIterator:
    def __init__(self, batches):
        self.batches = iter(batches)
        self.closed = False

    def __next__(self):
        return next(self.batches)

    def _shutdown_workers(self):
        self.closed = True


class DataLoader:
    """Two fixed legal prefixes for the same synthetic shards."""

    def __init__(self, dataset, *, batch_size, num_workers, collate_fn, pin_memory,
                 persistent_workers, multiprocessing_context):
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.collate_fn = collate_fn
        self.pin_memory = pin_memory
        self.persistent_workers = persistent_workers
        self.multiprocessing_context = SimpleNamespace(get_start_method=lambda: multiprocessing_context)
        self.in_order = True
        self.drop_last = False
        self.iterator = None

    def __iter__(self):
        dataset = self.dataset.datasets[0]
        batches = []
        if self.num_workers:
            for _, shard in self.dataset.shard_sampling_schedule[:4]:
                batches.append(self.collate_fn(dataset.get_shard(shard)[:self.batch_size]))
        else:
            shard = dataset.get_shard(0)
            batches.extend(self.collate_fn(shard[i:i + self.batch_size])
                           for i in range(0, len(shard), self.batch_size))
        self.iterator = LoaderIterator(batches)
        return self.iterator


class Trainer:
    last_loader = None

    def _get_collator_with_removed_columns(self, collator, description):
        if self.args.remove_unused_columns:
            raise AssertionError("removed-column collator would alter the ID batches")
        return collator

    def get_train_dataloader(self):
        if self.state.global_step:
            raise AssertionError("native Trainer would reseed on resume")
        collator = self._get_collator_with_removed_columns(self.data_collator, "training")
        loader = DataLoader(
            self.train_dataset, batch_size=self._train_batch_size,
            num_workers=self.args.dataloader_num_workers, collate_fn=collator,
            pin_memory=self.args.dataloader_pin_memory,
            persistent_workers=self.args.dataloader_num_workers > 0,
            multiprocessing_context=self.multiprocessing_context,
        )
        Trainer.last_loader = loader
        return loader


class SampleOrderTests(unittest.TestCase):
    def setUp(self):
        self.dataset = Mixture()
        self.context = SampleContext(
            dataset_path=EpisodeLoader.dataset_path, embodiment="new_embodiment",
            seed=42, micro_batch_size=2, num_workers=4, shard_size=8,
            episode_sampling_rate=0.1, num_shards_per_epoch=100,
            action_delta_indices=(0, 1), allow_padding=False,
        )
        self.args = SimpleNamespace(
            seed=42, per_device_train_batch_size=2, dataloader_num_workers=4,
            gradient_accumulation_steps=1, optim="adamw_torch", remove_unused_columns=False,
        )
        modules = {}
        for module, name, native in (
            ("gr00t.data.dataset.lerobot_episode_loader", "LeRobotEpisodeLoader", EpisodeLoader),
            ("gr00t.data.dataset.sharded_single_step_dataset", "ShardedSingleStepDataset", SingleStepDataset),
            ("gr00t.data.dataset.sharded_mixture_dataset", "ShardedMixtureDataset", Mixture),
            ("gr00t.experiment.trainer", "Gr00tTrainer", Trainer),
            ("torch.utils.data", "DataLoader", DataLoader),
        ):
            shim = ModuleType(module)
            setattr(shim, name, native)
            modules[module] = shim
        native_modules = patch.dict(sys.modules, modules)
        native_modules.start()
        self.addCleanup(native_modules.stop)
        Trainer.last_loader = None

    def plan(self, **overrides):
        options = dict(context=self.context, training_args=self.args, train_batch_size=2,
                       multiprocessing_context="fork", global_step=0,
                       resume_from_checkpoint=None, steps=2)
        return collect_sample_plan(self.dataset, **(options | overrides))

    def test_plan_uses_native_loader_order_for_requested_steps(self):
        plan = self.plan(steps=3)
        self.assertEqual(plan.num_workers, self.context.num_workers)
        self.assertEqual(plan.sample_ids_by_rank, {"0": [
            "episode:7:frame:0", "episode:7:frame:1",
            "episode:19:frame:5", "episode:19:frame:2",
            "episode:7:frame:0", "episode:7:frame:1",
        ]})
        self.assertTrue(Trainer.last_loader.iterator.closed)
        self.assertIs(self.dataset.datasets[0].episode_loader, SingleStepDataset.episode_loader)
        self.assertEqual(self.plan(steps=3).sample_ids_by_rank, plan.sample_ids_by_rank)

    def test_first_batch_match_does_not_hide_later_zero_worker_divergence(self):
        plan = self.plan()
        zero_worker_batches = (
            ["episode:7:frame:0", "episode:7:frame:1"],
            ["episode:7:frame:2", "episode:7:frame:3"],
        )
        plan.verify_step(0, zero_worker_batches[0])
        with self.assertRaisesRegex(ValueError, "step 1.*position 0"):
            plan.verify_step(1, zero_worker_batches[1])
        with self.assertRaisesRegex(ValueError, "step 0.*position 0"):
            plan.verify_step(0, zero_worker_batches[0][::-1])
        with self.assertRaisesRegex(ValueError, "outside"):
            plan.verify_step(2, zero_worker_batches[0])

    def test_actual_trainer_arguments_must_match(self):
        for key, wrong in (
            ("dataloader_num_workers", 0), ("dataloader_num_workers", 2),
            ("seed", 11), ("per_device_train_batch_size", 3),
            ("gradient_accumulation_steps", 2), ("optim", "sgd"),
            ("remove_unused_columns", True),
        ):
            with self.subTest(key=key, wrong=wrong):
                args = SimpleNamespace(**(vars(self.args) | {key: wrong}))
                with self.assertRaisesRegex(ValueError, key):
                    self.plan(training_args=args)
                self.assertIsNone(Trainer.last_loader)

        with self.assertRaisesRegex(ValueError, "train_batch_size"):
            self.plan(train_batch_size=3)
        with self.assertRaisesRegex(ValueError, "multiprocessing_context"):
            self.plan(multiprocessing_context="spawn")
        with self.assertRaisesRegex(ValueError, "num_workers"):
            self.plan(context=replace(self.context, num_workers=0))

    def test_actual_dataset_identity_and_sampling_settings_must_match(self):
        for key, wrong in (
            ("dataset_path", Path("other-fixture")), ("embodiment", "other"),
            ("shard_size", 16), ("episode_sampling_rate", 0.2), ("num_shards_per_epoch", 50),
            ("action_delta_indices", (0, 2)), ("allow_padding", True),
        ):
            with self.subTest(key=key):
                with self.assertRaisesRegex(ValueError, key):
                    self.plan(context=replace(self.context, **{key: wrong}))
        self.dataset.datasets[0].seed = 43
        with self.assertRaisesRegex(ValueError, "seed"):
            self.plan()
        self.dataset.datasets.append(SingleStepDataset())
        with self.assertRaisesRegex(ValueError, "one dataset"):
            self.plan()

    def test_dataloader_worker_fallback_is_rejected_before_iteration(self):
        native = Trainer.get_train_dataloader

        def fallback(state):
            loader = native(state)
            loader.num_workers = 0
            return loader

        with patch.object(Trainer, "get_train_dataloader", fallback):
            with self.assertRaisesRegex(ValueError, "DataLoader.num_workers"):
                self.plan()
        self.assertIsNone(Trainer.last_loader.iterator)

    def test_resumed_non_training_and_multi_rank_sources_are_refused(self):
        with self.assertRaisesRegex(ValueError, "global_step"):
            self.plan(global_step=1)
        for checkpoint in ("checkpoint-3", True):
            with self.subTest(checkpoint=checkpoint):
                with self.assertRaisesRegex(ValueError, "resume"):
                    self.plan(resume_from_checkpoint=checkpoint)
        with self.assertRaisesRegex(ValueError, "steps"):
            self.plan(steps=True)
        self.dataset.epoch = 1
        with self.assertRaisesRegex(ValueError, "fresh"):
            self.plan()
        self.dataset.epoch = 0
        self.dataset.training = False
        with self.assertRaisesRegex(ValueError, "training"):
            self.plan()
        self.dataset.training = True
        self.dataset.world_size = 2
        with self.assertRaisesRegex(ValueError, "world_size"):
            self.plan()

    def test_invalid_episode_and_frame_ids_are_rejected_and_iterator_is_closed(self):
        for bad in (-1, True, 3.0, "3"):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "nonnegative integer"):
                    format_sample_id(0, bad)
        self.dataset.datasets[0].shards = (((0, (0, 1)),), ((1, (5, 6)),))
        with self.assertRaisesRegex(ValueError, "episode:19:frame:6.*effective"):
            self.plan()
        self.assertTrue(Trainer.last_loader.iterator.closed)
        self.dataset.datasets[0].episode_loader = EpisodeLoader()
        self.dataset.datasets[0].episode_loader.episodes_metadata = [
            {"episode_index": 7}, {"episode_index": 7},
        ]
        with self.assertRaisesRegex(ValueError, "duplicate metadata episode_index"):
            self.plan()

    def test_short_and_exhausted_loader_does_not_return_partial_plan(self):
        self.dataset.datasets[0].shards = (((0, (0,)),), ((1, (5, 2)),))
        with self.assertRaisesRegex(ValueError, "batch size"):
            self.plan()
        self.assertTrue(Trainer.last_loader.iterator.closed)
        self.dataset.datasets[0].shards = SingleStepDataset.shards
        with self.assertRaisesRegex(ValueError, "ended before step 4"):
            self.plan(steps=5)
        self.assertTrue(Trainer.last_loader.iterator.closed)
