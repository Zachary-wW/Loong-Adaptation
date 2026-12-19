from collections import UserDict
from concurrent.futures import ThreadPoolExecutor
import multiprocessing
from pathlib import Path
import sys
import unittest
from unittest.mock import patch


RECIPE = str(Path(__file__).resolve().parents[1])
with patch.object(sys, "path", [RECIPE, *sys.path]):
    from sample_identity import SAMPLE_IDS_KEY, split_batch, with_sample_identity


class EpisodeLoader:
    def __init__(self):
        self.episodes_metadata = [{"episode_index": 91}, {"episode_index": 8}]
        # The native loader returns modality data without either index column.
        self.episodes = [[{"action": n} for n in range(11, 16)],
                         [{"action": n} for n in range(21, 26)]]
        self.reads = []

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, position):
        self.reads.append(position)
        return self.episodes[position]


class SingleStepDataset:
    def __init__(self):
        self.episode_loader = EpisodeLoader()
        self.processed = []
        self.fail_frame = None

    def get_datapoint(self, episode_data, step_index):
        if self.fail_frame == step_index:
            raise LookupError("processor failed")
        feature = {"action": episode_data[step_index]["action"]}
        self.processed.append((episode_data, step_index, feature))
        return feature

    def get_shard(self, shard):
        result = []
        for position, frames in shard:
            episode_data = self.episode_loader[position]
            for step_index in frames:
                result.append(self.get_datapoint(episode_data, step_index))
        return result


class Mixture:
    def __init__(self):
        self.datasets = [SingleStepDataset()]
        self.schedule = ((1, (3, 0)), (0, (2, 2)))

    def __iter__(self):
        # Match the native handoff from background shard loading to worker batching.
        with ThreadPoolExecutor(max_workers=1) as executor:
            shard = executor.submit(self.datasets[0].get_shard, self.schedule).result()
        for index in (3, 1, 2, 0):
            yield shard[index]


class BatchFeature(UserDict):
    pass


class Collator:
    def __init__(self):
        self.calls = []
        self.batch = None

    def __call__(self, features):
        self.calls.append(features)
        self.batch = BatchFeature({"inputs": {"action": [item["action"] for item in features]}})
        return self.batch


def fork_batch(dataset, collate, pipe):
    with pipe:
        native, ids = split_batch(collate(list(dataset)))
        pipe.send((native["inputs"]["action"], ids))


class SampleIdentityTests(unittest.TestCase):
    def setUp(self):
        self.mixture = Mixture()
        self.original = self.mixture.datasets[0]
        self.collator = Collator()

    def test_real_episode_and_frame_follow_native_features_in_batch_order(self):
        mixture, collate = with_sample_identity(self.mixture, self.collator)
        self.assertIs(type(mixture), type(self.mixture))
        self.assertIs(type(mixture.datasets[0]), type(self.original))
        self.assertIs(mixture.schedule, self.mixture.schedule)

        samples = list(mixture)
        batch = collate(samples)
        native, ids = split_batch(batch)

        self.assertEqual(ids, ("episode:91:frame:2", "episode:8:frame:0",
                               "episode:91:frame:2", "episode:8:frame:3"))
        self.assertEqual(native, {"inputs": {"action": [13, 21, 13, 24]}})
        self.assertIs(type(native), BatchFeature)
        self.assertIs(native["inputs"], batch["inputs"])
        self.assertNotIn(SAMPLE_IDS_KEY, native["inputs"])
        self.assertIn(SAMPLE_IDS_KEY, batch)
        self.assertNotIn(SAMPLE_IDS_KEY, self.collator.batch)
        self.assertEqual(len(self.collator.calls), 1)
        self.assertEqual(self.original.episode_loader.reads, [1, 0])
        for feature, index in zip(self.collator.calls[0], (3, 1, 2, 0)):
            self.assertIs(feature, self.original.processed[index][2])
        self.assertIs(self.original.processed[0][0], self.original.episode_loader.episodes[1])
        self.assertEqual([record[1] for record in self.original.processed], [3, 0, 2, 2])

    def test_worker_fork_collates_samples_from_background_shard_load(self):
        if "fork" not in multiprocessing.get_all_start_methods():
            self.skipTest("requires fork")
        mixture, collate = with_sample_identity(self.mixture, self.collator)
        context = multiprocessing.get_context("fork")
        receiver, sender = context.Pipe(duplex=False)
        worker = context.Process(target=fork_batch, args=(mixture, collate, sender))
        with receiver, sender:
            worker.start()
            sender.close()
            try:
                self.assertTrue(receiver.poll(5), "fork worker did not return a batch")
                actions, ids = receiver.recv()
                self.assertEqual(actions, [13, 21, 13, 24])
                self.assertEqual(ids, ("episode:91:frame:2", "episode:8:frame:0",
                                       "episode:91:frame:2", "episode:8:frame:3"))
            finally:
                worker.join(timeout=5)
                if worker.is_alive():
                    worker.terminate()
                    worker.join()
        self.assertEqual(worker.exitcode, 0)
        self.assertEqual(self.original.episode_loader.reads, [])

    def test_processor_failure_leaves_original_bindings_and_allows_retry(self):
        loader = self.original.episode_loader
        datapoint = self.original.get_datapoint
        self.original.fail_frame = 0
        mixture, collate = with_sample_identity(self.mixture, self.collator)
        with self.assertRaisesRegex(LookupError, "processor failed"):
            list(mixture)
        self.assertIs(self.mixture.datasets[0], self.original)
        self.assertIs(self.original.episode_loader, loader)
        self.assertEqual(self.original.get_datapoint, datapoint)
        self.assertEqual(self.collator.calls, [])
        mixture.datasets[0].fail_frame = None
        native, ids = split_batch(collate(list(mixture)))
        self.assertEqual(native["inputs"]["action"], [13, 21, 13, 24])
        self.assertEqual(ids[1], "episode:8:frame:0")

    def test_native_collator_failure_can_retry_the_same_samples(self):
        calls = []

        def collator(features):
            calls.append(features)
            if len(calls) == 1:
                raise LookupError("collator failed")
            return self.collator(features)

        mixture, collate = with_sample_identity(self.mixture, collator)
        samples = list(mixture)
        with self.assertRaisesRegex(LookupError, "collator failed"):
            collate(samples)
        _, ids = split_batch(collate(samples))
        self.assertEqual(len(calls), 2)
        for before, after in zip(*calls, strict=True):
            self.assertIs(before, after)
        self.assertEqual(ids[0], "episode:91:frame:2")

    def test_rejects_reserved_field_at_feature_or_batch_boundaries(self):
        for location in ("feature", "batch", "inputs"):
            with self.subTest(location=location):
                native_batch = BatchFeature({"inputs": {}})
                calls = []

                def collator(features):
                    calls.append(features)
                    return native_batch

                mixture, collate = with_sample_identity(self.mixture, collator)
                samples = list(mixture)
                if location == "feature":
                    self.original.processed[-1][2][SAMPLE_IDS_KEY] = "existing"
                elif location == "batch":
                    native_batch[SAMPLE_IDS_KEY] = "existing"
                else:
                    native_batch["inputs"][SAMPLE_IDS_KEY] = "existing"
                with self.assertRaisesRegex(ValueError, "reserved field"):
                    collate(samples)
                self.assertEqual(len(calls), 0 if location == "feature" else 1)
                if location == "batch":
                    self.assertEqual(native_batch[SAMPLE_IDS_KEY], "existing")
                if location == "inputs":
                    self.assertEqual(native_batch["inputs"][SAMPLE_IDS_KEY], "existing")

    def test_split_validates_sidecar_without_mutating_the_outer_batch(self):
        inputs = {"action": object()}
        batch = {"inputs": inputs, SAMPLE_IDS_KEY: ["episode:7:frame:2"]}
        native, ids = split_batch(batch)
        self.assertEqual(ids, ("episode:7:frame:2",))
        self.assertIs(native["inputs"], inputs)
        self.assertEqual(batch[SAMPLE_IDS_KEY], ["episode:7:frame:2"])
        for invalid in ("episode:7:frame:2", [], ["valid", 7], [""]):
            with self.subTest(invalid=invalid):
                batch[SAMPLE_IDS_KEY] = invalid
                with self.assertRaisesRegex(ValueError, "sequence of strings"):
                    split_batch(batch)
                self.assertIs(batch[SAMPLE_IDS_KEY], invalid)
        with self.assertRaisesRegex(ValueError, "sequence of strings"):
            split_batch({"inputs": inputs})

    def test_attachment_requires_one_original_dataset(self):
        with self.assertRaisesRegex(ValueError, "already attached"):
            mixture, collate = with_sample_identity(self.mixture, self.collator)
            with_sample_identity(mixture, collate)
        self.mixture.datasets.append(SingleStepDataset())
        with self.assertRaisesRegex(ValueError, "one dataset"):
            with_sample_identity(self.mixture, self.collator)

    def test_invalid_metadata_is_not_replaced_with_loader_position(self):
        self.original.episode_loader.episodes_metadata[1]["episode_index"] = "bad"
        mixture, _ = with_sample_identity(self.mixture, self.collator)
        with self.assertRaisesRegex(ValueError, "nonnegative integer"):
            list(mixture)
