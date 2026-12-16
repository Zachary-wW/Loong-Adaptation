"""Paired, operator-supplied training measurements. Never a Judge receipt."""

from __future__ import annotations

from contextlib import contextmanager
from math import ceil, isfinite
from statistics import median
from time import perf_counter_ns
from typing import Any

from .io import integer, require, sha256, text


class StepRecorder:
    """Record synchronized optimizer steps per rank, including warmup."""

    def __init__(self, synchronize, reset_peak, peak_allocated):
        self.synchronize = synchronize
        self.reset_peak = reset_peak
        self.peak_allocated = peak_allocated
        self.samples = []

    @contextmanager
    def step(self):
        self.synchronize()
        self.reset_peak()
        start = perf_counter_ns()
        yield
        self.synchronize()
        elapsed = perf_counter_ns() - start
        self.samples.append({"ns": elapsed, "peak_bytes": self.peak_allocated()})


def _window(ranks, world_size, warmup, steps, batch):
    require(isinstance(ranks, dict) and set(ranks) == {str(i) for i in range(world_size)},
            "performance requires all ranks")
    require(all(isinstance(rows, list) and len(rows) == warmup + steps for rows in ranks.values()),
            "performance window length mismatch")
    durations = [0] * steps
    peak = 0
    for rows in ranks.values():
        for index, row in enumerate(rows):
            require(isinstance(row, dict) and set(row) == {"ns", "peak_bytes"},
                    "invalid performance sample")
            ns = integer(row["ns"], "step duration", 1)
            memory = integer(row["peak_bytes"], "peak allocated bytes", 1)
            require(max(ns, memory) < 2**63, "performance measurement exceeds int64")
            if index >= warmup:
                durations[index - warmup] = max(durations[index - warmup], ns)
                peak = max(peak, memory)
    durations.sort()
    return {
        "samples_s": batch * steps * 1e9 / sum(durations),
        "p50_ms": median(durations) / 1e6,
        "p95_ms": durations[ceil(0.95 * steps) - 1] / 1e6,
        "peak_gib": peak / 2**30,
    }


def compare_performance(metadata: dict, evidence: dict, training: dict) -> dict[str, Any]:
    if "performance" not in metadata:
        return {"status": "NOT_RUN"}
    value = metadata["performance"]
    require(isinstance(value, dict) and set(value) == {"candidate_id", "contract_digest", "base", "target"},
            "invalid performance fields")
    for key in ("candidate_id", "contract_digest"):
        require(value[key] == evidence[key], f"performance {key} mismatch")
    workload = None
    windows = {}
    for side in ("base", "target"):
        record = value[side]
        require(isinstance(record, dict) and set(record) == {"workload", "runs"},
                f"invalid performance {side}")
        spec = record["workload"]
        fields = {"hardware", "parallelism", "sample_plan_sha256", "precision", "seed",
                  "global_batch", "world_size", "warmup_steps", "measured_steps"}
        require(isinstance(spec, dict) and set(spec) == fields, "invalid performance workload")
        for key in ("hardware", "parallelism", "precision"):
            text(spec[key], f"performance {key}")
        sha256(spec["sample_plan_sha256"], "performance sample plan")
        world = integer(spec["world_size"], "world_size", 1)
        batch = integer(spec["global_batch"], "global_batch", 1)
        integer(spec["seed"], "seed")
        require(all(spec[k] == training[k] for k in ("precision", "world_size", "seed"))
                and batch == world * training["micro_batch_size"] * training["gradient_accumulation_steps"],
                "performance workload differs from contract")
        warmup = integer(spec["warmup_steps"], "warmup_steps", 1)
        steps = integer(spec["measured_steps"], "measured_steps", 2)
        require(workload is None or spec == workload, "performance workloads differ")
        workload = spec
        runs = record["runs"]
        require(isinstance(runs, list) and runs, "performance runs missing")
        windows[side] = [_window(run, world, warmup, steps, batch) for run in runs]
    require(len(windows["base"]) == len(windows["target"]), "performance repetitions differ")
    metrics = {}
    for key in windows["base"][0]:
        pair = {side: median(row[key] for row in runs) for side, runs in windows.items()}
        delta = 100 * (pair["target"] / pair["base"] - 1)
        require(isfinite(delta), "non-finite performance delta")
        metrics[key] = {**pair, "delta_pct": delta}
    return {"status": "REPORTED", "workload": workload, "windows": windows, "metrics": metrics}
