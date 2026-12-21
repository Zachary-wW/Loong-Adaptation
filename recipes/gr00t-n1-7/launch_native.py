"""Run the reviewed GR00T N1.7 native BASE entry for one frozen sample window."""

import argparse
from dataclasses import asdict
import hashlib
from importlib import import_module
from importlib.machinery import PathFinder
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from task.preflight import fingerprint, inside
from task.runner import decode_json, read_json
from task.schema import canonical

from dataset_view import dataset_view
from native_evidence import _profiles, write_native_evidence
from native_window import observe_native_window
from prepare_config import ENTRY, ENTRY_SHA256, SHELL, SHELL_SHA256, module_source, reviewed_bytes, serialize
from sample_order import SamplePlan


EXPERIMENT = "gr00t.experiment.experiment"
PROCESSOR = "nvidia/Cosmos-Reason2-2B"
ASSETS = {"dataset", "checkpoint", "tokenizer", "config"}
PATH_OPTIONS = ("base_model_path", "dataset_path", "modality_config_path", "output_dir")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_equal(label, actual, expected):
    require(canonical(actual) == canonical(expected), f"{label} differs from the approved configuration")


def bound_assets(contract):
    assets = contract["assets"]
    require(ASSETS <= assets.keys() <= ASSETS | {"derived_stats"}, "unexpected BASE asset names")
    paths, observed = {}, {}
    for name, binding in assets.items():
        path = Path(binding["path"])
        require(path.is_absolute() and path.is_dir(), f"{name} must be a bound absolute directory")
        observed[name] = fingerprint(path)
        require(observed[name] == binding["sha256"], f"bound asset digest changed: {name}")
        paths[name] = path.resolve(strict=True)
    return paths, observed


def sample_plan(contract, *, num_workers):
    train = contract["training"]
    for key, expected in (("world_size", 1), ("start_step", 0), ("gradient_accumulation_steps", 1),
                          ("step_unit", "global_optimizer_step")):
        check_equal(key, train[key], expected)
    steps, size = train["steps"], train["micro_batch_size"]
    require(type(steps) is int and steps > 0 and type(size) is int and size > 0,
            "invalid frozen window or micro batch size")
    ranks = train["sample_ids_by_rank"]
    require(ranks.keys() == {"0"} and isinstance(ranks["0"], list)
            and len(ranks["0"]) == steps * size
            and all(isinstance(item, str) and item.strip() for item in ranks["0"]),
            "invalid frozen rank 0 sample sequence")
    require({key for key, spec in contract["metrics"].items() if spec["required"]} == {"total_loss"},
            "native BASE requires total_loss as its only required metric")
    batches = tuple(tuple(ranks["0"][i:i + size]) for i in range(0, steps * size, size))
    return SamplePlan(batches, num_workers=num_workers)


def replay_inputs(provenance, assets, roots):
    root = Path(provenance["upstream_root"]).resolve(strict=True)
    require(root in roots, "provenance upstream root is not a bound BASE source")
    reviewed_bytes(root, SHELL, SHELL_SHA256)
    entry = reviewed_bytes(root, ENTRY, ENTRY_SHA256)

    argv = provenance["argv"]
    values = provenance["native_cli_values"]
    require(isinstance(argv, list) and argv and argv[0] == ENTRY
            and all(isinstance(token, str) and "\x00" not in token for token in argv),
            "invalid reviewed native argv")
    flags = {}
    for index, argument in enumerate(argv):
        if argument.startswith("--"):
            name = argument[2:].partition("=")[0].replace("-", "_").removeprefix("no_")
            require(name != "help" and name in values and name not in flags,
                    f"unknown or duplicate native option: {argument}")
            flags[name] = index
        elif argument == "-h":
            raise ValueError("native help is not a BASE invocation")

    for name in PATH_OPTIONS:
        position = flags.get(name)
        require(position is not None and argv[position] == "--" + name
                and position + 1 < len(argv) and argv[position + 1] == values[name],
                f"reviewed argv must bind --{name} as a separate value")
    for field, asset in (("base_model_path", "checkpoint"), ("dataset_path", "dataset")):
        supplied = Path(values[field])
        actual = supplied if field == "base_model_path" else (root / supplied).resolve(strict=True)
        require(actual == assets[asset],
                f"reviewed {field} does not match the bound {asset}")

    modality = Path(values["modality_config_path"])
    require(modality.is_absolute() and modality == modality.resolve(strict=True)
            and modality.is_relative_to(root) and modality.suffix == ".py" and modality.stem.isidentifier(),
            "reviewed modality must be an absolute Python file inside the bound upstream root")
    sources = provenance["source_sha256"]
    require({str(root / SHELL), str(root / ENTRY), str(modality)} <= sources.keys(),
            "reviewed source SHA-256 list is incomplete")
    for filename, digest in sources.items():
        path = Path(filename)
        require(path.is_absolute() and path.resolve().is_relative_to(root),
                f"reviewed source outside the bound upstream root: {path}")
        require(hashlib.sha256(path.read_bytes()).hexdigest() == digest,
                f"reviewed source digest changed: {path}")
    require(type(values["num_gpus"]) is int and values["num_gpus"] == 1
            and values["use_wandb"] is False and values["skip_weight_loading"] is False,
            "native BASE requires one GPU, W&B disabled, and bound checkpoint loading")
    return root, entry, modality, flags


def check_training_args(args, expected, output, *, gpus):
    require(type(args.bf16) is bool and type(args.fp16) is bool and not (args.bf16 and args.fp16),
            "invalid native precision flags")
    require(type(args.max_steps) is int and args.max_steps >= expected["steps"],
            "native max_steps does not cover the frozen window")
    optimizer, scheduler = _profiles(args, args.max_steps)
    actual = {
        "seed": args.seed,
        "precision": "bf16" if args.bf16 else ("fp16" if args.fp16 else "fp32"),
        "micro_batch_size": args.per_device_train_batch_size,
        "world_size": args.world_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "optimizer": optimizer, "scheduler": scheduler,
    }
    for key, value in actual.items():
        check_equal(f"native training.{key}", value, expected[key])
    check_equal("native train batch size", args.train_batch_size, expected["micro_batch_size"])
    check_equal("native process index", args.process_index, 0)
    if gpus:
        device_type = getattr(getattr(args, "device", None), "type", None)
        count = getattr(args, "n_gpu", None)
        require(device_type == "cuda" and type(count) is int and count == 1,
                "native BASE requires CUDA TrainingArguments with n_gpu=1")
    require(Path(args.output_dir).resolve() == output and args.report_to == [],
            "native Trainer output or reporting differs from the BASE launch")


def approved_replay(config, approved, modality_json, modality, inputs, view, output):
    require(config.load_config_path is None, "native BASE cannot load a second config")
    require(module_source(modality.stem, sys.modules.get(modality.stem)) == modality,
            "native modality did not load from the reviewed path")
    config.validate()
    data = asdict(config.data)
    modalities = data.pop("modality_configs")
    train = asdict(config.training)
    model = asdict(config.model)
    dataset, = approved["data"]["datasets"]
    check_equal("reviewed dataset", dataset["dataset_paths"], [inputs["dataset_path"]])
    check_equal("reviewed checkpoint", approved["training"]["start_from_checkpoint"], inputs["base_model_path"])
    check_equal("reviewed output", approved["training"]["output_dir"], inputs["output_dir"])
    dataset["dataset_paths"] = [str(view)]
    approved["training"]["output_dir"] = str(output)
    observed = {"embodiment_tag": data["datasets"][0]["embodiment_tag"],
                "training": train, "data": data, "model": model}
    check_equal("native config", json.loads(json.dumps(observed, default=serialize)), {
        name: approved[name] for name in observed
    })
    check_equal("native modality", json.loads(json.dumps(modalities, default=serialize)),
                {approved["embodiment_tag"]: modality_json})
    require(model["model_name"] == PROCESSOR and train["transformers_cache_dir"] is None
            and train["transformers_access_token"] is None,
            "native processor must resolve through the isolated local alias")
    name = train["experiment_name"]
    require(name is None or (isinstance(name, str) and name not in ("", ".", "..")
                             and Path(name).name == name),
            "native experiment_name must be a single safe directory name")
    return output if name is None else output / name


def execute(root, entry, modality, provenance, flags, approved, modality_json, view, output, plan, training, *, gpus):
    experiment = import_module(EXPERIMENT)
    require(module_source(EXPERIMENT, experiment) == root / "gr00t/experiment/experiment.py",
            "experiment.run did not load from the bound upstream root")
    tyro = import_module("tyro")
    parse, run, make_args = tyro.cli, experiment.run, experiment.TrainingArguments
    argv = list(provenance["argv"])
    argv[0] = str(root / ENTRY)
    inputs = provenance["native_cli_values"]
    replacements = {"dataset_path": str(view), "output_dir": str(output)}
    for name, value in replacements.items():
        argv[flags[name] + 1] = value

    def checked_parse(*args, **kwargs):
        parsed = parse(*args, **kwargs)
        check_equal("native parsed argv", asdict(parsed), {**inputs, **replacements})
        spec = PathFinder.find_spec(modality.stem, [*sys.path, str(modality.parent)])
        require(modality.stem not in sys.modules and spec is not None and spec.origin
                and Path(spec.origin).resolve() == modality, "native modality import is shadowed")
        return parsed

    result = None

    def checked_run(config):
        nonlocal result
        require(result is None, "native BASE entry called experiment.run more than once")
        train_output = approved_replay(config, approved, modality_json, modality, inputs, view, output)

        verified_args = None

        def checked_args(*args, **kwargs):
            nonlocal verified_args
            require(verified_args is None, "native BASE requires a single TrainingArguments instance")
            actual = make_args(*args, **kwargs)
            check_training_args(actual, training, train_output, gpus=gpus)
            verified_args = actual
            return actual

        with patch.object(experiment, "TrainingArguments", checked_args):
            with observe_native_window(experiment, plan) as window:
                run(config)
        require(verified_args is not None and window.training_args is verified_args,
                "observed Trainer did not use the checked native TrainingArguments")
        result = window

    with patch.object(sys, "argv", argv), patch.object(tyro, "cli", checked_parse), \
         patch.object(experiment, "run", checked_run):
        exec(compile(entry, str(root / ENTRY), "exec"), {"__name__": "__main__", "__file__": str(root / ENTRY)})
    require(result is not None, "native BASE entry did not complete the observed window")
    return result


def launch(output, contract):
    roots = [Path(item["path"]).resolve(strict=True) for item in contract["base_paths"]]
    entrypoint = Path(__file__).resolve()
    require(Path(contract["base_launch"]["entrypoint"]).resolve() == entrypoint
            and any(inside(entrypoint, root) for root in roots),
            "launcher is not the bound BASE entrypoint")
    assets, observed = bound_assets(contract)
    require(output.is_dir() and not any(inside(output, path) for path in [*roots, *assets.values()]),
            "BASE attempt must be an existing directory outside the bound inputs")
    gpus = contract["budget"]["gpus"]
    require(type(gpus) is int and gpus in (0, 1),
            "native BASE supports a single GPU or a zero-GPU fixture")
    require(os.environ.get("WORLD_SIZE", "1") == "1", "native BASE requires a single process")
    provenance = read_json(assets["config"] / "provenance.json")
    root, entry, modality, flags = replay_inputs(provenance, assets, roots)
    approved = read_json(assets["config"] / "config.json")
    plan = sample_plan(contract, num_workers=approved["training"]["dataloader_num_workers"])
    modality_json = read_json(assets["config"] / "modality.json")
    checkpoint = read_json(assets["checkpoint"] / "config.json")
    require(checkpoint.get("model_name", PROCESSOR) == PROCESSOR,
            "checkpoint requests a different backbone processor")
    for name in ("effective.json", "samples.json", "metrics.jsonl"):
        require(not os.path.lexists(output / name), f"BASE artifact already exists: {name}")
    native_output = output / "native"
    native_output.mkdir(mode=0o700)

    with TemporaryDirectory(prefix="native-runtime-", dir=output) as work:
        runtime = Path(work)
        alias = runtime / PROCESSOR
        alias.parent.mkdir()
        alias.symlink_to(assets["tokenizer"], target_is_directory=True)
        cache = str(runtime / "hf")
        offline = dict(HF_HOME=cache, HF_HUB_CACHE=cache, HUGGINGFACE_HUB_CACHE=cache,
                       TRANSFORMERS_CACHE=cache, HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                       TRANSFORMERS_OFFLINE="1", WANDB_MODE="disabled", NO_ALBUMENTATIONS_UPDATE="1",
                       HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
        cwd = Path.cwd()
        with patch.dict(os.environ, offline), patch.object(sys, "path", [str(root), *sys.path]):
            os.chdir(runtime)
            try:
                with dataset_view(assets["dataset"], modality_config=assets["config"] / "modality.json",
                                  runtime_dir=runtime, derived_stats=assets.get("derived_stats")) as view:
                    window = execute(root, entry, modality, provenance, flags, approved, modality_json,
                                     view, native_output, plan, contract["training"], gpus=gpus)
            finally:
                os.chdir(cwd)

    write_native_evidence(output, contract=contract, training_args=window.training_args,
                          records=window.records, observed_assets=observed)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    source = os.environ.get("MODELADAPTER_CONTRACT")
    require(source, "MODELADAPTER_CONTRACT must be supplied by Task runner")
    raw = Path(source).read_bytes()
    contract = decode_json(raw.decode("utf-8"))
    require(raw == canonical(contract), "MODELADAPTER_CONTRACT must contain canonical frozen JSON")
    launch(args.output_dir.resolve(strict=True), contract)


if __name__ == "__main__":
    main()
