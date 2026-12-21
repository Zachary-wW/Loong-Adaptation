"""Plan sample IDs with the native GR00T N1.7 training DataLoader."""

from copy import copy
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from types import SimpleNamespace


@dataclass(frozen=True, kw_only=True)
class SampleContext:
    dataset_path: str | Path
    embodiment: str
    seed: int
    micro_batch_size: int
    num_workers: int
    shard_size: int
    episode_sampling_rate: float
    num_shards_per_epoch: int
    action_delta_indices: tuple[int, ...]
    allow_padding: bool


@dataclass(frozen=True)
class SamplePlan:
    """One ordered batch per optimizer step, with the worker count when bound."""

    batches: tuple[tuple[str, ...], ...]
    num_workers: int | None = None

    @property
    def sample_ids_by_rank(self) -> dict[str, list[str]]:
        return {"0": [sample for batch in self.batches for sample in batch]}

    def ids_for_step(self, step: int) -> tuple[str, ...]:
        if not _nonnegative_int(step) or step >= len(self.batches):
            raise ValueError(f"step {step!r} is outside the sample plan")
        return self.batches[step]

    def verify_step(self, step: int, observed: list[str] | tuple[str, ...]) -> None:
        expected = self.ids_for_step(step)
        if not isinstance(observed, (list, tuple)) or len(observed) != len(expected):
            raise ValueError(f"step {step} requires {len(expected)} observed IDs")
        for position, (actual, planned) in enumerate(zip(observed, expected)):
            if not isinstance(actual, str) or actual != planned:
                raise ValueError(
                    f"step {step} sample position {position}: expected {planned!r}, got {actual!r}"
                )


def _nonnegative_int(value):
    return isinstance(value, Integral) and not isinstance(value, bool) and value >= 0


def format_sample_id(episode_index, frame_index) -> str:
    """Format the LeRobot episode ID and zero-based window start in that episode."""
    if not _nonnegative_int(episode_index) or not _nonnegative_int(frame_index):
        raise ValueError("sample IDs require nonnegative integer episode and frame indices")
    return f"episode:{int(episode_index)}:frame:{int(frame_index)}"


@dataclass(frozen=True)
class _EpisodeIDs:
    ids: tuple[int, ...]

    def __getitem__(self, position):
        if not _nonnegative_int(position) or position >= len(self.ids):
            raise ValueError(f"invalid native episode position {position!r}")
        return self.ids[position]


def _sample_indices(episode, frame):
    return episode, frame


def _preserve_order(batch):
    return batch


def _index_view(mixture):
    single, = mixture.datasets
    episode_ids = []
    valid_frames = {}
    for position, row in enumerate(single.episode_loader.episodes_metadata):
        episode = row.get("episode_index")
        if not _nonnegative_int(episode) or episode in valid_frames:
            raise ValueError(f"invalid or duplicate metadata episode_index {episode!r}")
        limit = single.get_effective_episode_length(position)
        if not _nonnegative_int(limit):
            raise ValueError(f"invalid effective length for episode {episode}")
        episode_ids.append(int(episode))
        valid_frames[episode] = limit

    # Native get_shard, native mixture iteration, and their existing schedule
    # are shared. Only these two payload access points on the copies change.
    id_dataset = copy(single)
    id_dataset.episode_loader = _EpisodeIDs(tuple(episode_ids))
    id_dataset.get_datapoint = _sample_indices
    id_mixture = copy(mixture)
    id_mixture.datasets = [id_dataset]
    return id_mixture, valid_frames


def _batch_ids(batch, size, valid_frames):
    if len(batch) != size:
        raise ValueError(f"native batch size {len(batch)} differs from expected {size}")
    ids = []
    for sample in batch:
        if not isinstance(sample, (tuple, list)) or len(sample) != 2:
            raise ValueError(f"invalid native sample ID {sample!r}")
        episode, frame = sample
        sample_id = format_sample_id(episode, frame)
        if episode not in valid_frames or frame >= valid_frames[episode]:
            raise ValueError(f"{sample_id} is outside the effective episode window")
        ids.append(sample_id)
    return tuple(ids)


def _match_settings(settings):
    for label, actual, expected in settings:
        if isinstance(expected, bool):
            matches = actual is expected
        elif isinstance(expected, Integral):
            matches = _nonnegative_int(actual) and actual == expected
        else:
            matches = actual == expected
        if not matches:
            raise ValueError(f"{label}: expected {expected!r}, got {actual!r}")


def _check_context(mixture, context, args, train_batch_size, multiprocessing_context):
    single, = mixture.datasets
    for label in ("micro_batch_size", "num_workers", "shard_size", "num_shards_per_epoch"):
        value = getattr(context, label)
        if not _nonnegative_int(value) or value == 0:
            raise ValueError(f"context.{label} must be a positive integer")
    if not _nonnegative_int(context.seed):
        raise ValueError("context.seed must be a nonnegative integer")
    if not isinstance(context.allow_padding, bool):
        raise ValueError("context.allow_padding must be a boolean")
    if not context.action_delta_indices or any(
        not isinstance(i, Integral) or isinstance(i, bool) for i in context.action_delta_indices
    ):
        raise ValueError("context.action_delta_indices must contain integer offsets")
    if not isinstance(context.episode_sampling_rate, (int, float)) or isinstance(
        context.episode_sampling_rate, bool
    ) or not 0 < context.episode_sampling_rate <= 1:
        raise ValueError("context.episode_sampling_rate must be in (0, 1]")

    _match_settings((
        ("rank", mixture.rank, 0),
        ("world_size", mixture.world_size, 1),
        ("training", mixture.training, True),
        ("dataset_path", Path(single.dataset_path).resolve(), Path(context.dataset_path).resolve()),
        ("episode_loader.dataset_path", Path(single.episode_loader.dataset_path).resolve(),
         Path(context.dataset_path).resolve()),
        ("embodiment", single.embodiment_tag.value, context.embodiment),
        ("mixture.seed", mixture.seed, context.seed),
        ("dataset.seed", single.seed, context.seed),
        ("training_args.seed", args.seed, context.seed),
        ("shard_size", single.shard_size, context.shard_size),
        ("episode_sampling_rate", single.episode_sampling_rate, context.episode_sampling_rate),
        ("num_shards_per_epoch", mixture.num_shards_per_epoch, context.num_shards_per_epoch),
        ("shard_sampling_schedule length", len(mixture.shard_sampling_schedule),
         context.num_shards_per_epoch),
        ("action_delta_indices", tuple(single.modality_configs["action"].delta_indices),
         tuple(context.action_delta_indices)),
        ("action_horizon", single.action_horizon,
         max(context.action_delta_indices) - min(context.action_delta_indices) + 1),
        ("allow_padding", single.allow_padding, context.allow_padding),
        ("per_device_train_batch_size", args.per_device_train_batch_size, context.micro_batch_size),
        ("train_batch_size", train_batch_size, context.micro_batch_size),
        ("dataloader_num_workers", args.dataloader_num_workers, context.num_workers),
        ("multiprocessing_context", multiprocessing_context, "fork"),
        ("gradient_accumulation_steps", args.gradient_accumulation_steps, 1),
        ("optim", args.optim, "adamw_torch"),
        ("remove_unused_columns", args.remove_unused_columns, False),
    ))
    if not _nonnegative_int(mixture.epoch) or mixture.epoch != 0 or any(
        getattr(mixture, name) is not None
        for name in ("worker_id", "num_workers", "curr_shard", "_executor", "_cache_job")
    ) or hasattr(mixture, "curr_shard_index"):
        raise ValueError("sample planning requires a fresh epoch-zero mixture")
    if context.num_shards_per_epoch < context.num_workers:
        raise ValueError("native schedule must have at least one shard per worker")


def collect_sample_plan(mixture, *, context: SampleContext, training_args, train_batch_size: int,
                        multiprocessing_context: str, global_step: int,
                        resume_from_checkpoint, steps: int) -> SamplePlan:
    """Read an ordered prefix from a fresh native dataset in a diagnostic process."""
    from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
    from gr00t.data.dataset.sharded_mixture_dataset import ShardedMixtureDataset
    from gr00t.data.dataset.sharded_single_step_dataset import ShardedSingleStepDataset
    from gr00t.experiment.trainer import Gr00tTrainer
    from torch.utils.data import DataLoader

    if type(mixture) is not ShardedMixtureDataset or len(mixture.datasets) != 1:
        raise ValueError("expected native ShardedMixtureDataset with one dataset")
    single, = mixture.datasets
    if (type(single) is not ShardedSingleStepDataset
            or type(single.episode_loader) is not LeRobotEpisodeLoader):
        raise ValueError("expected native single-step dataset and LeRobot episode loader")

    if not _nonnegative_int(steps) or steps == 0:
        raise ValueError("steps must be a positive integer")
    if not _nonnegative_int(global_step) or global_step != 0:
        raise ValueError("global_step must be zero for a new run")
    if resume_from_checkpoint is not None and resume_from_checkpoint is not False:
        raise ValueError("resume_from_checkpoint requires a resolved fresh run")
    _check_context(mixture, context, training_args, train_batch_size, multiprocessing_context)
    id_mixture, valid_frames = _index_view(mixture)
    native_state = SimpleNamespace(
        args=SimpleNamespace(dataloader_num_workers=training_args.dataloader_num_workers,
                             remove_unused_columns=training_args.remove_unused_columns,
                             dataloader_pin_memory=False),
        state=SimpleNamespace(global_step=global_step),
        train_dataset=id_mixture,
        _train_batch_size=train_batch_size,
        multiprocessing_context=multiprocessing_context,
        data_collator=_preserve_order,
    )
    native_state._get_collator_with_removed_columns = (
        Gr00tTrainer._get_collator_with_removed_columns.__get__(native_state)
    )
    loader = Gr00tTrainer.get_train_dataloader(native_state)
    if type(loader) is not DataLoader or loader.dataset is not id_mixture:
        raise ValueError("expected the native PyTorch DataLoader over the ID mixture")
    loader_context = loader.multiprocessing_context
    _match_settings((
        ("DataLoader.num_workers", loader.num_workers, context.num_workers),
        ("DataLoader.batch_size", loader.batch_size, context.micro_batch_size),
        ("DataLoader.persistent_workers", loader.persistent_workers, True),
        ("DataLoader.multiprocessing_context",
         loader_context.get_start_method() if loader_context is not None else None, "fork"),
        ("DataLoader.in_order", getattr(loader, "in_order", None), True),
        ("DataLoader.pin_memory", loader.pin_memory, False),
        ("DataLoader.drop_last", loader.drop_last, False),
    ))
    if loader.collate_fn is not _preserve_order:
        raise ValueError("DataLoader must preserve the ID batch order")

    batches = []
    iterator = iter(loader)
    try:
        for step in range(steps):
            try:
                batch = next(iterator)
            except StopIteration as error:
                raise ValueError(f"native DataLoader ended before step {step}") from error
            batches.append(_batch_ids(batch, context.micro_batch_size, valid_frames))
    finally:
        iterator._shutdown_workers()
    return SamplePlan(tuple(batches), num_workers=context.num_workers)
