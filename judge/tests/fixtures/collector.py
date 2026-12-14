"""Independent native CPU fixture. Tests copy this program into the protected run."""

import argparse
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Recipe:
    builder: str
    sampler: str
    delta: float = 0.0
    later_delta: float = 0.0
    mode: str = "ok"

    def __post_init__(self):
        if type(self.builder) is not str or type(self.sampler) is not str:
            raise TypeError("fixture schema requires string builder and sampler")


class Dataset:
    def __init__(self, path):
        self.values = json.loads(path.read_text())


class Builder:
    def build(self, path):
        return Dataset(path)


class FallbackBuilder(Builder):
    pass


class StrideSampler:
    def shard(self, dataset, rank, world):
        return list(dataset.values)[rank::world]


class ReverseSampler(StrideSampler):
    def shard(self, dataset, rank, world):
        return super().shard(dataset, rank, world)[::-1]


class Model:
    def __init__(self, seed):
        self.weight = float(seed % 2)

    def objective(self, feature, bias):
        return feature + self.weight + bias


class Trainer:
    def __init__(self, model, lr):
        self.model = model
        self.lr = lr

    def update(self, feature, bias):
        result = self.model.objective(feature, bias)
        self.model.weight -= self.lr * -1000
        return result


REGISTRY = {"fixture": (Recipe, Model, Trainer)}
BUILDERS = {"native": Builder}
SAMPLERS = {"stride": StrideSampler, "reverse": ReverseSampler}


@dataclass(frozen=True)
class NativeTraining:
    seed: int = 42
    precision: str = "fp32"
    world_size: int = 2
    start_step: int = 2
    steps: int = 2
    lr: float = 0.001

    def effective(self, trainer, samples):
        return {"seed": self.seed, "precision": self.precision, "world_size": self.world_size,
                "start_step": self.start_step, "steps": self.steps, "micro_batch_size": 1,
                "gradient_accumulation_steps": 1, "step_unit": "global_optimizer_step",
                "optimizer": {"name": "fixture-SGD", "config": {"lr": trainer.lr}},
                "scheduler": {"name": "fixture-constant", "config": {}}, "sample_ids_by_rank": samples}


def main():
    parser = argparse.ArgumentParser()
    for name in ("snapshot", "output-dir", "contract"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("check-id", "attempt-id"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--repetition", type=int, required=True)
    args = parser.parse_args()
    emit = lambda name, value: (args.output_dir / name).write_text(json.dumps(value))
    recipe_path = args.snapshot / "model/recipe.json"
    if not recipe_path.is_file():
        recipe_path = args.snapshot / "recipe.json"
    config = json.loads(recipe_path.read_text())
    contract = json.loads(args.contract.read_text())
    metric = config.pop("metric", "objective")
    training = NativeTraining(**config.pop("training", {}))
    entry = config.pop("registry")
    schema, model_type, trainer_type = REGISTRY[entry]
    recipe = schema(**config)
    asset = Path(contract["assets"]["recipe"]["path"])
    builder = BUILDERS.get(recipe.builder, FallbackBuilder)()
    sampler = SAMPLERS[recipe.sampler]()
    dataset = builder.build(asset)
    trainer = trainer_type(model_type(training.seed), training.lr)
    print('{"status":"PASS","task_id":"fixture-train"}', flush=True)
    if recipe.mode == "stdout_only":
        return
    if recipe.mode == "slow":
        (args.output_dir / "started").touch()
        time.sleep(0.6)
    if recipe.mode == "error":
        raise RuntimeError("fixture launch failed")
    if args.check_id == "functional":
        emit("functional.json", {"registry": entry, "schema": schema.__name__, "dataset": type(dataset).__name__,
                                 "model": type(trainer.model).__name__, "trainer": type(trainer).__name__})
        return
    world = training.world_size
    samples = {str(rank): sampler.shard(dataset, rank, world) for rank in range(world)}
    if args.check_id == "data":
        emit("data.json", {"builder": type(builder).__name__, "sampler": type(sampler).__name__})
        emit("samples.json", samples)
        return

    emit("samples.json", samples)
    emit("effective.json", {"training": training.effective(trainer, samples),
                            "assets": {"recipe": hashlib.sha256(asset.read_bytes()).hexdigest()}})
    rows = []
    bias = recipe.delta + (recipe.later_delta if args.repetition > 1 else 0)
    for rank in range(world):
        rank_trainer = trainer_type(model_type(training.seed), training.lr)
        for offset, sample in enumerate(samples[str(rank)][:training.steps]):
            objective = rank_trainer.update(dataset.values[sample], bias)
            rows.append({"step": training.start_step + offset, "rank": rank, "metrics": {metric: objective}})
    if recipe.mode == "missing":
        rows.pop()
    if recipe.mode == "duplicate":
        rows.append(rows[0])
    if recipe.mode == "wrong_rank":
        rows[0]["rank"] = 2
    if recipe.mode == "missing_metric":
        rows[0]["metrics"] = {}
    if recipe.mode == "unknown_metric":
        rows[0]["metrics"]["undeclared"] = 1
    if recipe.mode in {"nan", "vector", "bool"}:
        rows[0]["metrics"][metric] = {"nan": float("nan"), "vector": [1], "bool": True}[recipe.mode]
    raw = "".join(json.dumps(row) + "\n" for row in rows)
    if recipe.mode == "duplicate_key":
        raw = raw.replace('"objective":', '"objective": 0, "objective":')
    if recipe.mode == "beyond_decimal":
        raw = raw.replace('"objective": 0.01}', '"objective": 0.010000000000000000001}')
    if recipe.mode == "oversized":
        raw += " " * (1024 * 1024)
    (args.output_dir / "metrics.jsonl").write_text(raw)


if __name__ == "__main__":
    main()
