"""Carry the identities of real GR00T N1.7 samples through native collation."""

from collections import UserDict
from collections.abc import Mapping
from copy import copy
from dataclasses import dataclass
from numbers import Integral

from sample_order import format_sample_id


SAMPLE_IDS_KEY = "_loong_sample_ids"


@dataclass(frozen=True)
class _Episode:
    data: object
    index: Integral


@dataclass(frozen=True)
class _Sample:
    features: Mapping
    sample_id: str


class _EpisodeLoader:
    def __init__(self, native_loader):
        self.native_loader = native_loader

    def __getitem__(self, position):
        data = self.native_loader[position]
        index = self.native_loader.episodes_metadata[position]["episode_index"]
        return _Episode(data, index)

    def __len__(self):
        return len(self.native_loader)

    def __getattr__(self, name):
        return getattr(self.native_loader, name)


def _copy_batch(batch):
    # The native collator returns transformers.BatchFeature, a UserDict.
    if not isinstance(batch, (dict, UserDict)):
        raise TypeError("expected a native dict or UserDict batch")
    inputs = batch.get("inputs")
    if isinstance(inputs, Mapping) and SAMPLE_IDS_KEY in inputs:
        raise ValueError(f"reserved field {SAMPLE_IDS_KEY!r} inside batch inputs")
    return copy(batch)


def with_sample_identity(mixture, native_collator):
    """Return same-type dataset copies and a collator for the native train DataLoader."""
    if len(mixture.datasets) != 1:
        raise ValueError("sample identity requires a mixture with one dataset")
    single, = mixture.datasets
    if isinstance(single.episode_loader, _EpisodeLoader):
        raise ValueError("sample identity is already attached to this dataset")

    observed_single = copy(single)
    native_datapoint = observed_single.get_datapoint

    def get_datapoint(episode, step_index):
        sample_id = format_sample_id(episode.index, step_index)
        features = native_datapoint(episode.data, step_index)
        return _Sample(features, sample_id)

    def collate(samples):
        if not samples or any(not isinstance(sample, _Sample) for sample in samples):
            raise ValueError("expected a nonempty batch of samples with observed identities")
        features = [sample.features for sample in samples]
        if any(SAMPLE_IDS_KEY in feature for feature in features):
            raise ValueError(f"reserved field {SAMPLE_IDS_KEY!r} in sample features")
        batch = _copy_batch(native_collator(features))
        if SAMPLE_IDS_KEY in batch:
            raise ValueError(f"reserved field {SAMPLE_IDS_KEY!r} in native batch")
        batch[SAMPLE_IDS_KEY] = tuple(sample.sample_id for sample in samples)
        return batch

    # Native get_shard passes the loader result straight to get_datapoint.
    observed_single.episode_loader = _EpisodeLoader(single.episode_loader)
    observed_single.get_datapoint = get_datapoint
    observed_mixture = copy(mixture)
    observed_mixture.datasets = [observed_single]
    return observed_mixture, collate


def split_batch(batch) -> tuple[dict | UserDict, tuple[str, ...]]:
    """Return a shallow native batch copy and its observed IDs in batch order."""
    native = _copy_batch(batch)
    ids = native.pop(SAMPLE_IDS_KEY, None)
    if not isinstance(ids, (tuple, list)) or not ids or any(
        not isinstance(sample_id, str) or not sample_id for sample_id in ids
    ):
        raise ValueError(f"expected a nonempty sequence of strings in {SAMPLE_IDS_KEY!r}")
    return native, tuple(ids)
