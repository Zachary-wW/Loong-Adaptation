"""Evaluate the observations bound by protected TARGET evidence."""

import json
from decimal import Decimal, InvalidOperation
from fractions import Fraction

from task import TaskError
from task.runner import decode_json, effective_configuration
from task.schema import canonical, fields, finite_scalar, require, validate_comparison, validate_metrics

from .bindings import DATA_FIELDS, FUNCTIONAL_FIELDS, Run, read_bytes
from .model import Status, Verdict
from .target import CHECK_ARTIFACTS

MAX_TARGET_REPETITIONS = 32


def observed(raw: bytes, names: tuple[str, ...]) -> dict:
    result = decode_json(raw)
    fields(result, "observed identities", names)
    require(all(isinstance(value, str) and value for value in result.values()), "invalid observation")
    return result


def matches(run: Run, result: dict) -> Verdict:
    mismatches = [key for key, value in result.items() if value != run.expected[key]]
    if mismatches:
        return Verdict(Status.FAIL, "unexpected observed " + ", ".join(sorted(mismatches)))
    return Verdict(Status.PASS, "protected TARGET observations match protected bindings")


def functional(run: Run, raw: dict[str, bytes]) -> Verdict:
    return matches(run, observed(raw["functional.json"], FUNCTIONAL_FIELDS))


def data(run: Run, raw: dict[str, bytes]) -> Verdict:
    result = matches(run, observed(raw["data.json"], DATA_FIELDS))
    if result.status is not Status.PASS:
        return result
    if decode_json(raw["samples.json"]) != run.contract["training"]["sample_ids_by_rank"]:
        return Verdict(Status.FAIL, "observed sample IDs, rank shards, or order differ from the frozen plan")
    return Verdict(Status.PASS, "observed protected TARGET builder, sampler and ordered rank shards match")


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
                len(exact.as_tuple().digits) <= 1024), f"metric precision exceeds Judge limit at {key}")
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


def numerics(run: Run) -> Verdict:
    contract = run.contract
    validate_metrics(contract["metrics"])
    validate_comparison(contract["comparison"], contract["metrics"])
    comparison = contract["comparison"]
    if comparison["target_repetitions"] > MAX_TARGET_REPETITIONS:
        return Verdict(Status.INCONCLUSIVE, "TARGET repetition count exceeds the Judge limit")
    base, target = {}, {}
    try:
        for ordinal in range(1, comparison["base_repetitions"] + 1):
            raw = read_bytes(run.frozen / "baseline" / f"run-{ordinal:03d}" / "metrics.jsonl")
            extrema(base, metric_rows(raw, contract))
    except (TaskError, OSError, ValueError) as exc:
        return Verdict(Status.INCONCLUSIVE, f"BASE numeric evidence is not comparable: {exc}")
    for ordinal in range(1, comparison["target_repetitions"] + 1):
        try:
            raw = target_raw(run, "numerics", ordinal)
            require(canonical(decode_json(raw["effective.json"])) == canonical(effective_configuration(contract)),
                    "observed TARGET effective training/assets differ from the freeze")
            require(decode_json(raw["samples.json"]) == contract["training"]["sample_ids_by_rank"],
                    "observed TARGET samples differ from the freeze")
            extrema(target, metric_rows(raw["metrics.jsonl"], contract))
        except (TaskError, OSError, ValueError) as exc:
            return Verdict(Status.INCONCLUSIVE, f"protected TARGET numeric evidence is not comparable: {exc}")
    return numeric_result(contract, base, target)


def target_raw(run: Run, check: str, ordinal: int = 1) -> dict[str, bytes]:
    folder = f"{check}/run-{ordinal:03d}"
    return {name: run.target.read_artifact(f"{folder}/{name}") for name in CHECK_ARTIFACTS[check]}


OBSERVATION_CHECKS = {"functional": functional, "data": data}


def evaluate(run: Run, check: str) -> Verdict:
    if check == "integrity":
        try:
            run.target.verify(run.snapshot)
        except (TaskError, OSError, ValueError) as exc:
            return Verdict(Status.INCONCLUSIVE, f"protected TARGET evidence failed integrity: {exc}")
        return Verdict(Status.PASS, "protected TARGET evidence, candidate and freeze bindings verified")
    if check == "numerics":
        try:
            return numerics(run)
        except (TaskError, OSError, ValueError) as exc:
            return Verdict(Status.ERROR, str(exc))
    try:
        return OBSERVATION_CHECKS[check](run, target_raw(run, check))
    except (TaskError, OSError, ValueError) as exc:
        return Verdict(Status.INCONCLUSIVE, f"protected TARGET evidence is unavailable: {exc}")
