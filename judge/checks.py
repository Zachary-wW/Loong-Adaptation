"""Run and evaluate trusted CPU fixture probes, without consulting stdout."""

import json
import os
import signal
import subprocess
import time
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Callable

from task import TaskError
from task.runner import decode_json, effective_configuration
from task.schema import canonical, fields, finite_scalar, require, validate_comparison, validate_metrics

from .bindings import (DATA_FIELDS, FIXTURE, FUNCTIONAL_FIELDS, TARGET, Run, raw_identity, read_bytes,
                       subdir)
from .isolation import CpuSandboxUnavailable
from .model import Attempt, Status, Verdict

MAX_TARGET_REPETITIONS = 32
RAW_FILES = {
    "functional": ("functional.json",),
    "data": ("data.json", "samples.json"),
    "numerics": ("effective.json", "samples.json", "metrics.jsonl"),
    "integrity": (),
}


class Evidence:
    def __init__(self, directory: Path):
        self.directory = directory
        self.artifacts: dict[str, dict] = {}

    def read(self, path: Path) -> bytes:
        relative = path.relative_to(self.directory)
        subdir(self.directory.parent, self.directory.name, *relative.parts[:-1])
        data = read_bytes(path, protected=True)
        self.artifacts[relative.as_posix()] = raw_identity(data)
        return data


def launch(run: Run, check: str, attempt: Attempt, ordinal: int, evidence: Evidence, deadline: float) -> Path:
    require(run.mode == FIXTURE, "official_target never launches a collector")
    output = evidence.directory / f"run-{ordinal:03d}"
    output.mkdir(mode=0o700)
    home = output / "runtime"
    home.mkdir(mode=0o700)
    env = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "CUDA_VISIBLE_DEVICES": "",
           "HOME": str(home), "TMPDIR": str(home), "XDG_CACHE_HOME": str(home)}
    python = run.contract["target_env"]["python"]
    contract = run.frozen / "task.yaml"
    check_args = ["--check-id", check, "--attempt-id", attempt.attempt_id, "--repetition", str(ordinal)]
    if run.sandbox:
        launch_deadline = min(deadline, time.monotonic() + run.timeout)
        argv = run.sandbox.command(python, run.collector, run.snapshot, contract, output,
                                   [Path(asset["path"]) for asset in run.contract["assets"].values()], check_args,
                                   probe_deadline=launch_deadline)
        remaining = launch_deadline - time.monotonic()
        if remaining <= 0:
            raise CpuSandboxUnavailable("fixture wall-time budget exhausted after CPU sandbox preflight")
    else:
        argv = [python, "-I", "-B", str(run.collector), "--snapshot", str(run.snapshot),
                "--output-dir", str(output), "--contract", str(contract), *check_args]
        remaining = min(run.timeout, deadline - time.monotonic())
        require(remaining > 0, "fixture wall-time budget exhausted before launch")
    try:
        process = subprocess.Popen(argv, cwd=output, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   stdin=subprocess.DEVNULL, start_new_session=True)
    except OSError as exc:
        if run.sandbox:
            raise CpuSandboxUnavailable(str(exc)) from exc
        raise
    error = None
    try:
        process.wait(timeout=remaining)
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            pass
        else:
            error = "fixture collector left descendants running"
    except subprocess.TimeoutExpired:
        error = "fixture collector timed out"
    finally:
        if error is not None or process.returncode is None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
        invocation = output / "invocation.json"
        with invocation.open("xb") as stream:
            stream.write(canonical({"argv": argv, "cwd": str(output), "env": env, "exit_code": process.returncode,
                                    "timeout_seconds": remaining, "error": error}))
        evidence.read(invocation)
    require(error is None and process.returncode == 0, error or f"fixture collector exited {process.returncode}")
    return output


def observed(raw: bytes, names: tuple[str, ...]) -> dict:
    result = decode_json(raw)
    fields(result, "observed identities", names)
    require(all(isinstance(value, str) and value for value in result.values()), "invalid observation")
    return result


def matches(run: Run, result: dict) -> Verdict:
    mismatches = [key for key, value in result.items() if value != run.expected[key]]
    if mismatches:
        return Verdict(Status.FAIL, "unexpected observed " + ", ".join(sorted(mismatches)))
    reason = ("protected TARGET observations match protected bindings" if run.mode == TARGET
              else "fixture observations match protected bindings")
    return Verdict(Status.PASS, reason)


def functional(run: Run, raw: dict[str, bytes]) -> Verdict:
    return matches(run, observed(raw["functional.json"], FUNCTIONAL_FIELDS))


def data(run: Run, raw: dict[str, bytes]) -> Verdict:
    result = matches(run, observed(raw["data.json"], DATA_FIELDS))
    if result.status is not Status.PASS:
        return result
    if decode_json(raw["samples.json"]) != run.contract["training"]["sample_ids_by_rank"]:
        return Verdict(Status.FAIL, "observed sample IDs, rank shards, or order differ from the frozen plan")
    reason = ("observed protected TARGET builder, sampler and ordered rank shards match"
              if run.mode == TARGET else "observed builder, sampler and ordered rank shards match")
    return Verdict(Status.PASS, reason)


def metric_rows(raw: bytes, contract: dict) -> dict[tuple[int, int], Fraction]:
    declared = contract["metrics"]
    required = {name for name, spec in declared.items() if spec["required"]}
    metric = contract["comparison"]["rule"]["metric"]
    training = contract["training"]
    steps = range(training["start_step"], training["start_step"] + training["steps"])
    ranks = range(training["world_size"])
    rows = {}
    for line in raw.splitlines():
        row = decode_json(line)
        fields(row, "metric row", ("step", "rank", "metrics"))
        step, rank = row["step"], row["rank"]
        require(type(step) is int and type(rank) is int, "metric step/rank must be integers")
        key = step, rank
        require(step in steps and rank in ranks and key not in rows, f"unexpected or duplicate step/rank: {key}")
        values = row["metrics"]
        require(isinstance(values, dict) and required <= values.keys() <= declared.keys(),
                f"missing required or unknown metrics at {key}")
        require(all(finite_scalar(value) for value in values.values()), f"non-finite or invalid metric at {key}")
        # After the finite scalar and strict JSON checks, compare the original
        # decimal tokens without binary subtraction or rounding them to floats.
        try:
            exact = json.loads(line, parse_float=Decimal)["metrics"][metric]
        except InvalidOperation as exc:
            raise TaskError(f"invalid decimal metric at {key}") from exc
        require(not isinstance(exact, Decimal) or (abs(exact.as_tuple().exponent) <= 1024 and
                len(exact.as_tuple().digits) <= 1024), f"metric precision exceeds CPU fixture bound at {key}")
        rows[key] = Fraction(exact)
    require(len(rows) == len(steps) * len(ranks), "metrics are missing required steps/ranks")
    return rows


def extrema(ranges: dict, rows: dict) -> None:
    for key, value in rows.items():
        low, high = ranges.get(key, (value, value))
        ranges[key] = min(low, value), max(high, value)


def numeric_result(contract: dict, base: dict, target: dict) -> Verdict:
    comparison = contract["comparison"]
    rule = comparison["rule"]
    atol = Fraction(str(rule["atol"]))
    gaps = {key: max(base_hi - target[key][0], target[key][1] - base_lo)
            for key, (base_lo, base_hi) in base.items()}
    worst = max(gaps.values())
    passes = worst <= atol if rule["inclusive"] else worst < atol
    return Verdict(Status.PASS if passes else Status.FAIL, "declared rule passed" if passes else "declared rule failed",
                   {"rule": rule, "base_repetitions": comparison["base_repetitions"],
                    "target_repetitions": comparison["target_repetitions"], "step_rank_pairs": len(gaps),
                    "max_absolute_difference": str(worst),
                    "worst_step_rank": list(min(key for key, gap in gaps.items() if gap == worst))})


def numerics(run: Run, attempt: Attempt, evidence: Evidence, deadline: float) -> Verdict:
    contract = run.contract
    validate_metrics(contract["metrics"])
    validate_comparison(contract["comparison"], contract["metrics"])
    comparison = contract["comparison"]
    if comparison["target_repetitions"] > MAX_TARGET_REPETITIONS:
        return Verdict(Status.INCONCLUSIVE, "TARGET repetition count exceeds the CPU fixture limit")
    base, target = {}, {}
    try:
        for ordinal in range(1, comparison["base_repetitions"] + 1):
            raw = read_bytes(run.frozen / "baseline" / f"run-{ordinal:03d}" / "metrics.jsonl")
            extrema(base, metric_rows(raw, contract))
    except (TaskError, OSError, ValueError) as exc:
        return Verdict(Status.INCONCLUSIVE, f"BASE numeric evidence is not comparable: {exc}")
    for ordinal in range(1, comparison["target_repetitions"] + 1):
        try:
            raw = (target_raw(run, "numerics", ordinal) if run.mode == TARGET
                   else collect_raw(launch(run, "numerics", attempt, ordinal, evidence, deadline),
                                    "numerics", evidence))
            require(canonical(decode_json(raw["effective.json"])) == canonical(effective_configuration(contract)),
                    "observed TARGET effective training/assets differ from the freeze")
            require(decode_json(raw["samples.json"]) == contract["training"]["sample_ids_by_rank"],
                    "observed TARGET samples differ from the freeze")
            extrema(target, metric_rows(raw["metrics.jsonl"], contract))
        except CpuSandboxUnavailable:
            raise
        except (TaskError, OSError, ValueError) as exc:
            label = ("protected TARGET numeric evidence is not comparable" if run.mode == TARGET
                     else "TARGET numeric evidence is not comparable")
            return Verdict(Status.INCONCLUSIVE, f"{label}: {exc}")
    return numeric_result(contract, base, target)


def collect_raw(output: Path, check: str, evidence: Evidence) -> dict[str, bytes]:
    result = {}
    errors = []
    for name in RAW_FILES[check]:
        try:
            result[name] = evidence.read(output / name)
        except (TaskError, OSError) as exc:
            errors.append(str(exc))
    require(not errors, "; ".join(errors))
    return result


def target_raw(run: Run, check: str, ordinal: int = 1) -> dict[str, bytes]:
    require(run.mode == TARGET and run.target is not None,
            "protected TARGET evidence is unavailable")
    folder = f"{check}/run-{ordinal:03d}"
    return {name: run.target.read_artifact(f"{folder}/{name}") for name in RAW_FILES[check]}


OBSERVATION_CHECKS: dict[str, Callable[[Run, dict[str, bytes]], Verdict]] = {"functional": functional, "data": data}


def evaluate(run: Run, check: str, attempt: Attempt, evidence: Evidence) -> Verdict:
    if check == "integrity":
        if run.mode == TARGET:
            try:
                require(run.target is not None, "protected TARGET evidence is unavailable")
                run.target.verify(run.snapshot)
                return Verdict(Status.PASS,
                               "protected TARGET evidence, candidate and freeze bindings verified")
            except (TaskError, OSError, ValueError) as exc:
                return Verdict(Status.INCONCLUSIVE,
                               f"protected TARGET evidence failed integrity: {exc}")
        return Verdict(Status.PASS, "freeze, live inputs, collector and candidate snapshot verified")
    deadline = time.monotonic() + run.contract["budget"]["max_wall_seconds"]
    try:
        if check == "numerics":
            return numerics(run, attempt, evidence, deadline)
        launched = None if run.mode == TARGET else launch(run, check, attempt, 1, evidence, deadline)
        try:
            raw = (target_raw(run, check) if run.mode == TARGET else
                   collect_raw(launched, check, evidence))
            return OBSERVATION_CHECKS[check](run, raw)
        except (TaskError, OSError, ValueError) as exc:
            label = ("protected TARGET evidence is unavailable" if run.mode == TARGET
                     else "fixture observations unavailable")
            return Verdict(Status.INCONCLUSIVE, f"{label}: {exc}")
    except (TaskError, OSError, ValueError) as exc:
        return Verdict(Status.ERROR, str(exc))
