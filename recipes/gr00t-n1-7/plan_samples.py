"""Build a native GR00T ID plan from a trusted configuration export without training."""

import argparse
from contextlib import contextmanager
from dataclasses import asdict, replace
import errno
import json
import os
from pathlib import Path
import re
import socket
import stat
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset_view import dataset_view, directory, require_type
from preflight import reject_constant, require_object, unique_object
from prepare_config import (
    ENTRY, ENTRY_SHA256, LAUNCH_ENV, SHELL, SHELL_SHA256, export_path,
    option_names, package_versions, reviewed_bytes, serialize, sha256,
)
from sample_order import SampleContext, collect_sample_plan


UPSTREAM_COMMIT = "23ace64f17aa5015259b8609d371eb61a357c776"
# Canonical JSON of the relative Python source paths and SHA-256 digests.
GROOT_PACKAGE_SHA256 = "1811e24a992440ddfc1c31b0ca7557c8cb0b8b4cdeb576c2b35c0f9747da70fd"
SO100_SOURCE_SHA256 = "5257ac7980856565ea9d822e99c1ec7d5e57b34763b3b86658ff9f831237effb"
SO100_MODALITY_SHA256 = "7d4938e26cf5baa125de44dc8f91a00c85a0ed95a55d33bb28e0f3e8435fb806"
SCOPE = "validated before experiment.run; no training or checkpoint loading"
META_FILES = ("episodes.jsonl", "info.json", "modality.json", "relative_stats.json", "stats.json", "tasks.jsonl")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False,
                      default=serialize).encode()


def source_digest(sources):
    return sha256(canonical({name: sha256(data) for name, data in sources.items()}))


def read_object(path):
    require_type(path, stat.S_ISREG, "a regular JSON file")
    raw = path.read_bytes()
    obj = require_object(json.loads(raw, object_pairs_hook=unique_object,
                                    parse_constant=reject_constant), str(path))
    canonical(obj)
    return obj, raw


def verified_sources(provenance):
    root = directory(Path(provenance["upstream_root"]))
    package = directory(root / "gr00t")
    files = {}
    for path in package.rglob("*.py"):
        require_type(path, stat.S_ISREG, "a regular upstream source file")
        if path.resolve() != path:
            raise ValueError(f"upstream source resolves through a link: {path}")
        files[path.relative_to(root).as_posix()] = path.read_bytes()
    if source_digest(files) != GROOT_PACKAGE_SHA256:
        raise ValueError("upstream gr00t package source digest does not match the reviewed version")

    known = {root / name: sha256(content) for name, content in files.items()}
    for name, digest in ((SHELL, SHELL_SHA256), (ENTRY, ENTRY_SHA256)):
        reviewed_bytes(root, name, digest)
        known[root / name] = digest

    cli = require_object(provenance["native_cli_values"], "native_cli_values")
    modality = Path(cli["modality_config_path"])
    if not modality.is_absolute() or modality.suffix != ".py":
        raise ValueError("expected an absolute exported modality source path")
    require_type(modality, stat.S_ISREG, "a regular modality source file")
    known[modality] = sha256(modality.read_bytes())
    recorded = require_object(provenance["source_sha256"], "source_sha256")
    for path in (root / SHELL, root / ENTRY, root / "gr00t/configs/base_config.py", modality):
        if str(path) not in recorded:
            raise ValueError(f"configuration provenance is missing {path.name}")
    for name, digest in recorded.items():
        if known.get(Path(name)) != digest or not isinstance(digest, str):
            raise ValueError(f"configuration source digest mismatch for {Path(name).name}")
    if provenance["package_versions"] != package_versions():
        raise ValueError("configuration provenance package versions differ from the sampling environment")
    return root, files


def positive_int(value):
    return type(value) is int and value > 0


def check_value(label, actual, expected):
    if canonical(actual) != canonical(expected):
        raise ValueError(f"{label} does not match the native configuration")


def validate_export(document, provenance, root, dataset, steps):
    if provenance["scope"] != SCOPE:
        raise ValueError("expected a prepare_config pre-run configuration export")
    argv = provenance["argv"]
    cli = provenance["native_cli_values"]
    if (not isinstance(argv, list) or not argv or argv[0] != ENTRY
            or any(not isinstance(arg, str) for arg in argv)
            or option_names(argv) & {"resume", "resume_from_checkpoint", "model_path", "load_config_path"}):
        raise ValueError("unsupported entrypoint or resume option in configuration provenance")

    overrides = require_object(provenance["launcher_env_overrides"], "launcher_env_overrides")
    for name, raw in overrides.items():
        if name not in LAUNCH_ENV or not isinstance(raw, str):
            raise ValueError(f"invalid launcher override: {name}")
        try:
            value = float(raw) if name == "EPISODE_SAMPLING_RATE" else int(raw)
        except ValueError as error:
            raise ValueError(f"invalid launcher override: {name}") from error
        if not 0 < value or name == "EPISODE_SAMPLING_RATE" and value > 1:
            raise ValueError(f"invalid launcher override: {name}")
        key = name.lower()
        if provenance["cli_sources"].get(key) != "extra_argv":
            check_value(f"launcher override {name}", value, cli[key])

    if set(document) != {"embodiment_tag", "model", "data", "training", "summary"}:
        raise ValueError("unsupported prepare_config document")
    training, data = document["training"], document["data"]
    for section in (training, data):
        for name in section.keys() & cli.keys():
            check_value(name, section[name], cli[name])
    for key, expected in {
        "num_gpus": 1, "gradient_accumulation_steps": 1, "optim": "adamw_torch",
        "eval_strategy": "no", "remove_unused_columns": False, "use_wandb": False,
        "start_from_checkpoint": cli["base_model_path"],
    }.items():
        check_value(key, training[key], expected)
    for key, expected in {
        "multiprocessing_context": "fork", "download_cache": False,
        "mode": "single_turn", "mock_dataset_mode": False,
    }.items():
        check_value(key, data[key], expected)
    check_value("use_relative_action", document["model"]["use_relative_action"], True)
    horizon = training["max_steps"]
    if not positive_int(steps) or not positive_int(horizon) or steps > horizon:
        raise ValueError("steps must be positive and within the fixed native max_steps")
    for key in ("global_batch_size", "dataloader_num_workers"):
        if not positive_int(training[key]):
            raise ValueError(f"expected positive integer {key}")
    batch_size = training["batch_size"]
    if batch_size is None:
        batch_size = training["global_batch_size"]
    if not positive_int(batch_size):
        raise ValueError("expected positive native per-device batch size")
    check_value("batch summary", document["summary"], {
        "per_device_train_batch_size": batch_size, "effective_batch_size": batch_size,
    })

    if not isinstance(data["datasets"], list) or len(data["datasets"]) != 1 or "modality_configs" in data:
        raise ValueError("sample planning requires exactly one exported dataset and separate modality JSON")
    spec, = data["datasets"]
    paths = spec["dataset_paths"]
    if (not isinstance(paths, list) or len(paths) != 1
            or not (root / paths[0]).samefile(dataset)
            or not (root / cli["dataset_path"]).samefile(dataset)):
        raise ValueError("--dataset must identify the dataset in the configuration export")
    check_value("dataset embodiment", spec["embodiment_tag"], document["embodiment_tag"])
    defaults = provenance["config_dataclass_defaults"]["data"]
    for key in ("seed", "allow_padding"):
        check_value(key, data[key], defaults[key])
    for key, expected in {"dataset_type": "physical_embodiment", "val_dataset_path": None}.items():
        check_value(key, spec[key], expected)

    output_dir = root / training["output_dir"]
    if training["experiment_name"] is not None:
        output_dir /= training["experiment_name"]
    output_dir = output_dir.resolve()
    if output_dir.is_dir() and (
        (output_dir / "trainer_state.json").exists()
        or any(re.fullmatch(r"checkpoint-\d+", p.name) and p.is_dir() for p in output_dir.iterdir())
    ):
        raise ValueError("sample planning requires fresh training output without checkpoint or old progress")
    return batch_size, output_dir


@contextmanager
def offline_runtime(runtime, upstream_stage, forbidden_roots):
    if any(name == "gr00t" or name.startswith("gr00t.") for name in sys.modules):
        raise ValueError("sample planning requires a fresh process before importing GR00T")
    enabled = True
    blocked = []

    def deny(event):
        blocked.append(event)
        raise PermissionError(f"offline sample planning blocked {event}")

    def audit(event, args):
        if not enabled:
            return
        if event == "socket.bind" and args[1][:2] == ("::1", 0) and args[0].family == socket.AF_INET6:
            raise OSError(errno.EAFNOSUPPORT, "IPv6 availability probe disabled")
        if event in {"socket.connect", "socket.bind", "socket.sendto"} and args[0].family != socket.AF_UNIX:
            deny(event)
        if event in {"socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyname_ex",
                     "socket.gethostbyaddr", "urllib.Request", "os.exec", "os.forkpty",
                     "os.posix_spawn", "os.system", "pty.spawn", "subprocess.Popen"}:
            deny(event)
        if event == "open" and not isinstance(args[0], int):
            path = Path(os.fsdecode(args[0])).resolve()
            if (any(path.is_relative_to(root) for root in forbidden_roots)
                    or path.name.startswith("nvidia") and path.parent == Path("/dev")
                    or path.suffix in {".safetensors", ".pt", ".pth", ".ckpt", ".parquet", ".mp4"}
                    and not (path.suffix == ".pth" and path.parent.name == "site-packages")):
                deny("payload or device access")
            flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
            if args[2] & flags and path != Path("/dev/null") and not path.is_relative_to(runtime):
                deny("write outside private runtime")

    sys.addaudithook(audit)
    environment = dict(
        HOME=str(runtime), TMPDIR=str(runtime), XDG_CACHE_HOME=str(runtime),
        CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", NVIDIA_VISIBLE_DEVICES="void",
        HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1", WANDB_MODE="disabled",
        NO_ALBUMENTATIONS_UPDATE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
    )
    try:
        with patch.dict(os.environ, environment, clear=True), patch.object(
            sys, "path", [str(upstream_stage), *sys.path]
        ), patch.object(sys, "dont_write_bytecode", True), patch.object(
            sys, "pycache_prefix", str(runtime / "pycache")
        ):
            yield
        if blocked:
            raise ValueError(f"offline sample planning blocked {blocked[0]}")
    finally:
        enabled = False


def blocked_call(*args, **kwargs):
    raise RuntimeError("training, CUDA and weight loading are disabled in sample planning")


def _collect(view, runtime, steps, *, root, sources, document, modality, batch_size, dataset, cli_tag):
    stage = runtime / "native"
    for name, content in sources.items():
        if name.startswith(("gr00t/configs/", "gr00t/data/", "gr00t/utils/")) or name in {
            "gr00t/__init__.py", "gr00t/experiment/__init__.py", "gr00t/experiment/dist_utils.py",
            "gr00t/experiment/trainer.py",
        }:
            path = stage / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)

    checkpoint_path = (root / document["training"]["start_from_checkpoint"]).resolve()
    with offline_runtime(runtime, stage, (dataset, checkpoint_path)):
        import torch
        from gr00t.configs.base_config import Config
        from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
        from gr00t.data.dataset.factory import DatasetFactory
        from gr00t.data.embodiment_tags import EmbodimentTag
        from gr00t.data.utils import parse_modality_configs
        from gr00t.experiment.trainer import Gr00tTrainer

        if torch.cuda.is_initialized() or torch.distributed.is_initialized():
            raise ValueError("sample planning requires an uninitialized CPU single-rank process")
        torch.set_num_threads(1)
        config = Config()
        for key in ("seed", "allow_padding"):
            check_value(key, document["data"][key], getattr(config.data, key))
        config.load_dict({key: document[key] for key in ("model", "training", "data")})
        tag = document["embodiment_tag"]
        check_value("embodiment", EmbodimentTag.resolve(cli_tag).value, tag)
        config.data.modality_configs = parse_modality_configs({tag: modality})
        config.validate()
        native_data = asdict(config.data)
        normalized = native_data.pop("modality_configs")
        check_value("modality", normalized[tag], modality)
        check_value("data", native_data, document["data"])
        check_value("training", asdict(config.training), document["training"])
        check_value("model", asdict(config.model), document["model"])

        class StatisticsSink:
            def set_statistics(self, statistics, override=False):
                if set(statistics) != {tag}:
                    raise ValueError("native factory returned statistics for an unexpected embodiment")

        config.data.datasets[0].dataset_paths = [str(view)]
        context = SampleContext(
            dataset_path=view, embodiment=tag, seed=config.data.seed, micro_batch_size=batch_size,
            num_workers=config.training.dataloader_num_workers, shard_size=config.data.shard_size,
            episode_sampling_rate=config.data.episode_sampling_rate,
            num_shards_per_epoch=config.data.num_shards_per_epoch,
            action_delta_indices=tuple(config.data.modality_configs[tag]["action"].delta_indices),
            allow_padding=config.data.allow_padding,
        )
        args = SimpleNamespace(
            seed=config.data.seed, per_device_train_batch_size=batch_size,
            dataloader_num_workers=config.training.dataloader_num_workers,
            gradient_accumulation_steps=config.training.gradient_accumulation_steps,
            optim=config.training.optim, remove_unused_columns=config.training.remove_unused_columns,
        )
        with patch.dict(MODALITY_CONFIGS, config.data.modality_configs), patch.multiple(
            Gr00tTrainer, train=blocked_call, training_step=blocked_call, compute_loss=blocked_call
        ), patch.object(torch, "load", blocked_call), patch.object(torch.cuda, "_lazy_init", blocked_call):
            mixture, eval_dataset = DatasetFactory(config).build(StatisticsSink())
            if eval_dataset is not None:
                raise ValueError("sample planning does not support an evaluation dataset")
            plan = collect_sample_plan(
                mixture, context=context, training_args=args, train_batch_size=batch_size,
                multiprocessing_context=config.data.multiprocessing_context, global_step=0,
                resume_from_checkpoint=None, steps=steps,
            )
    return plan, context


def metadata_digests(meta):
    digests = {}
    for name in META_FILES:
        path = meta / name
        if name == "relative_stats.json" and not (path.exists() or path.is_symlink()):
            continue
        require_type(path, stat.S_ISREG, "a regular native metadata file")
        digests[name] = sha256(path.read_bytes())
    return digests


def prepare_plan(args):
    exported, dataset = directory(args.config), directory(args.dataset)
    derived = directory(args.derived_stats) if args.derived_stats is not None else None
    provenance, provenance_bytes = read_object(exported / "provenance.json")
    root, sources = verified_sources(provenance)
    document, config_bytes = read_object(exported / "config.json")
    modality, modality_bytes = read_object(exported / "modality.json")
    batch_size, training_output = validate_export(document, provenance, root, dataset, args.steps)
    cli = provenance["native_cli_values"]
    modality_source = provenance["source_sha256"][cli["modality_config_path"]]
    if modality_source == SO100_SOURCE_SHA256 and sha256(canonical(modality)) != SO100_MODALITY_SHA256:
        raise ValueError("exported modality does not match the reviewed native SO100 configuration")
    checkpoint = root / document["training"]["start_from_checkpoint"]
    inputs = [exported, dataset, root, checkpoint, training_output]
    if derived is not None:
        inputs.append(derived)
    output = export_path(args.output, inputs)
    config_hashes = {
        name: sha256(content) for name, content in (
            ("config.json", config_bytes), ("modality.json", modality_bytes),
            ("provenance.json", provenance_bytes),
        )
    }
    metadata = directory(dataset / "meta")
    original_meta = metadata_digests(metadata)
    with TemporaryDirectory(prefix=".gr00t-plan-", dir=output.parent) as scratch:
        runtime = Path(scratch)
        private_modality = runtime / "modality.json"
        private_modality.write_bytes(modality_bytes)
        with dataset_view(dataset, modality_config=private_modality, runtime_dir=runtime,
                          derived_stats=derived) as view:
            for name in ("data", "videos"):
                (view / name).unlink(missing_ok=True)
            used_meta = metadata_digests(view / "meta")
            plan, context = _collect(
                view, runtime, args.steps, root=root, sources=sources, document=document,
                modality=modality, batch_size=batch_size, dataset=dataset, cli_tag=cli["embodiment_tag"],
            )
        if (metadata_digests(metadata) != original_meta
                or any(sha256((exported / name).read_bytes()) != digest for name, digest in config_hashes.items())):
            raise ValueError("inputs changed during sample planning")
        if len(plan.batches) != args.steps or any(len(batch) != batch_size for batch in plan.batches):
            raise ValueError("native sample plan has an incomplete window")
        ids = plan.sample_ids_by_rank
        result = {
            "schema_version": "1", "start_step": 0, "steps": args.steps,
            "sample_ids_by_rank": ids, "sample_ids_sha256": sha256(canonical(ids)),
            "sample_context": asdict(replace(context, dataset_path=str(dataset))),
            "config_sha256": config_hashes, "upstream_commit": UPSTREAM_COMMIT,
            "upstream_python_sha256": source_digest(sources),
            "original_meta_sha256": original_meta, "used_meta_sha256": used_meta,
            "derived_stats": str(derived) if derived is not None else None,
            "package_versions": provenance["package_versions"],
        }
        temporary = runtime / "samples.json"
        with temporary.open("xb") as file:
            file.write(canonical(result) + b"\n")
        temporary.chmod(0o600)
        os.link(temporary, output)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--derived-stats", type=Path)
    parser.add_argument("--steps", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        print(prepare_plan(args))
    except Exception as error:
        print(f"plan_samples: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
