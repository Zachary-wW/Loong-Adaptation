"""Write GR00T N1.7 BASE artifacts from observed native training."""

from collections.abc import Mapping
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from native_capture import StepObservation


def _integer(name, value, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _number(name, value):
    try:
        if type(value) in (int, float) and math.isfinite(value):
            return value
    except OverflowError:
        pass
    raise ValueError(f"{name} must be finite and numeric")


def _profiles(args, max_steps):
    if args.optim != "adamw_torch" or args.optim_args not in (None, "") or args.deepspeed or args.fsdp:
        raise ValueError("unsupported optimizer profile: expected native adamw_torch")
    if args.lr_scheduler_type != "cosine" or args.lr_scheduler_kwargs not in (None, {}):
        raise ValueError("unsupported scheduler profile: expected native cosine with default kwargs")

    optimizer = {
        "name": "adamw_torch",
        "config": {
            "learning_rate": _number("learning_rate", args.learning_rate),
            "weight_decay": _number("weight_decay", args.weight_decay),
            "betas": [_number(name, getattr(args, name)) for name in ("adam_beta1", "adam_beta2")],
            "eps": _number("adam_epsilon", args.adam_epsilon),
            "max_grad_norm": _number("max_grad_norm", args.max_grad_norm),
        },
    }
    scheduler = {
        "name": "cosine",
        "config": {
            "max_steps": max_steps,
            "warmup_ratio": _number("warmup_ratio", args.warmup_ratio),
            "warmup_steps": _integer("effective warmup_steps", args.get_warmup_steps(max_steps)),
            "num_cycles": 0.5,  # Transformers' default for cosine without scheduler kwargs.
        },
    }
    return optimizer, scheduler


def infer_training(training_args, records):
    """Derive the BASE training mapping from native arguments and completed steps."""
    args = training_args
    for name, expected in (("world_size", 1), ("process_index", 0), ("gradient_accumulation_steps", 1)):
        if _integer(name, getattr(args, name)) != expected:
            raise ValueError(f"{name} must be {expected}")
    if type(args.bf16) is not bool or type(args.fp16) is not bool or (args.bf16 and args.fp16):
        raise ValueError("invalid Trainer precision flags")
    precision = "bf16" if args.bf16 else "fp16" if args.fp16 else "fp32"
    batch_size = _integer("per_device_train_batch_size", args.per_device_train_batch_size, 1)
    if _integer("train_batch_size", args.train_batch_size, 1) != batch_size:
        raise ValueError("native train_batch_size differs from the per-device batch size")
    max_steps = _integer("max_steps", args.max_steps, 1)
    optimizer, scheduler = _profiles(args, max_steps)

    samples = []
    steps = 0
    for step, record in enumerate(records):
        if not isinstance(record, StepObservation) or type(record.step) is not int or record.step != step:
            raise ValueError(f"expected StepObservation for step {step}")
        ids = record.sample_ids
        if not isinstance(ids, tuple) or len(ids) != batch_size or any(
            not isinstance(sample, str) or not sample.strip() for sample in ids
        ):
            raise ValueError(f"step {step} requires {batch_size} ordered sample IDs")
        for name, loss in (("compute_loss", record.compute_loss), ("total_loss", record.total_loss)):
            if type(loss) is not float or not math.isfinite(loss):
                raise ValueError(f"step {step}: {name} must be a finite floating-point scalar")
        if record.total_loss != record.compute_loss:
            raise ValueError(f"step {step}: total_loss differs from compute_loss")
        samples.extend(ids)
        steps += 1
    if not 0 < steps <= max_steps:
        raise ValueError("observation window must contain 1 through native max_steps completed steps")

    return {
        "seed": _integer("seed", args.seed), "precision": precision,
        "micro_batch_size": batch_size, "world_size": args.world_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "optimizer": optimizer, "scheduler": scheduler,
        "step_unit": "global_optimizer_step", "start_step": 0, "steps": steps,
        "sample_ids_by_rank": {"0": samples},
    }


def _json(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                       separators=(",", ":")) + "\n").encode("utf-8")


def _publish(output, payloads):
    with ExitStack() as stack:
        staged = {}
        for name, payload in payloads.items():
            stream = stack.enter_context(NamedTemporaryFile(prefix=".native-evidence-", dir=output))
            stream.write(payload)
            stream.flush()
            staged[name] = Path(stream.name)

        try:
            for name, source in staged.items():
                os.link(source, output / name)
        except BaseException:
            for name, source in staged.items():
                target = output / name
                try:
                    identity = target.lstat()
                except FileNotFoundError:
                    continue
                if os.path.samestat(identity, source.stat()):
                    target.unlink()
            raise


def write_native_evidence(output_dir, *, contract, training_args, records, observed_assets):
    """Validate and write all three BASE artifacts into an existing attempt directory."""
    records = tuple(records)
    training = infer_training(training_args, records)
    expected = contract["training"]
    if training.keys() != expected.keys():
        raise ValueError("observed training fields do not match the frozen contract")
    for name, value in training.items():
        if _json(value) != _json(expected[name]):
            raise ValueError(f"observed training.{name} does not match the frozen contract")

    if not isinstance(observed_assets, Mapping):
        raise ValueError("observed_assets must map asset names to SHA-256 digests")
    assets = dict(observed_assets)
    expected_assets = {name: binding["sha256"] for name, binding in contract["assets"].items()}
    if assets != expected_assets or any(
        not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value)
        for value in assets.values()
    ):
        raise ValueError("observed_assets does not match the frozen asset names and SHA-256 digests")
    required = {name for name, spec in contract["metrics"].items() if spec["required"]}
    if required != {"total_loss"}:
        raise ValueError("the contract must require total_loss as its only required metric")

    _publish(Path(output_dir), {
        "effective.json": _json({"training": training, "assets": assets}),
        "samples.json": _json(training["sample_ids_by_rank"]),
        "metrics.jsonl": b"".join(_json({
            "step": record.step, "rank": 0, "metrics": {"total_loss": record.total_loss},
        }) for record in records),
    })
