"""Read optional per-update timing observations. Logs never establish acceptance."""

from __future__ import annotations

import re
from decimal import Decimal
from pathlib import Path

from .io import DEFAULT_MAX_BYTES, identity, read_bytes, require

# Require both time and rate so the printed units can be checked against
# the global batch. Ignore progress bars, data timing and pipeline summaries.
_NUM = r"([0-9]{1,12}(?:\.[0-9]{1,12})?)"
_STEP = re.compile(
    r"\bStep\[([0-9]{1,9})/([0-9]{1,9})\][^\n]{0,150}?\btime:\s*" + _NUM
    + r",\s*speed:\s*" + _NUM + r"(?=,|\s|$)"
)
_ITER = re.compile(
    r"\biteration\s+([0-9]{1,9})/\s*([0-9]{1,9})\s*\|\s*consumed samples:\s*[0-9]+\s*\|"
    r"\s*elapsed time per iteration \(ms\):\s*" + _NUM
    + r"\s*\|\s*throughput \(samples/sec/per_device\):\s*" + _NUM
    + r"\s*\|[^\n]{0,200}?global batch size:\s*([0-9]{1,12})\s*\|"
)


def _consistent(seconds, rate, batch, devices, scale):
    # Each printed decimal is rounded independently to its final digit.
    dt = Decimal(1).scaleb(seconds.as_tuple().exponent) / 2
    dr = Decimal(1).scaleb(rate.as_tuple().exponent) / 2
    low = (seconds - dt) * (rate - dr) * devices
    high = (seconds + dt) * (rate + dr) * devices
    return seconds > 0 and rate >= 0 and low <= batch * scale <= high


def _parse(data, steps, batch, world):
    rows = []
    style = None
    for line in data.decode("utf-8", errors="replace").splitlines():
        match = _STEP.search(line) or _ITER.search(line)
        if not match:
            continue
        if style is not None and style != match.re:
            return None
        style = match.re
        step, total, duration, speed = match.groups()[:4]
        if int(total) != steps or int(step) != len(rows) + 1:
            return None
        if style == _ITER and int(match[5]) != batch:
            return None
        scale, devices = (1000, world) if style == _ITER else (1, 1)
        duration, speed = Decimal(duration), Decimal(speed)
        if not _consistent(duration, speed, batch, devices, scale):
            return None
        rows.append(float(duration / scale))
    return rows if len(rows) == steps else None


def _read_run(root: Path, folder, steps, batch, world, touched, artifacts):
    matches = []
    run = root / folder
    if run.parent.is_symlink() or run.is_symlink():
        return None
    for name in ("train.log", "stderr.log", "stdout.log"):
        path = run / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size > DEFAULT_MAX_BYTES:
            continue
        data = read_bytes(path)
        rows = _parse(data, steps, batch, world)
        if rows is None:
            continue
        relative = f"{folder}/{name}"
        if relative in artifacts:
            require(identity(data) == artifacts[relative], f"timing log changed: {relative}")
        touched.append(path)
        matches.append({"path": relative, **identity(data), "seconds": rows})
    if not matches or any(x["seconds"] != matches[0]["seconds"] for x in matches):
        return None
    return matches[0]


def log_timing(frozen, target, touched):
    contract = frozen.contract
    comparison = contract["comparison"]
    repetitions = comparison["base_repetitions"]
    if contract["start_step"] or repetitions != comparison["target_repetitions"]:
        return None
    training = contract["training"]
    world, steps = contract["world_size"], contract["steps"]
    batch = world * training["micro_batch_size"] * training["gradient_accumulation_steps"]
    runs = []
    for n in range(1, repetitions + 1):
        pair = {}
        for side, evidence, folder in (("base", frozen, "baseline"), ("target", target, "numerics")):
            log = _read_run(evidence.root, f"{folder}/run-{n:03d}", steps, batch, world,
                            touched, evidence.record["artifacts"])
            if not log:
                return None
            pair[side] = log
        runs.append(pair)
    return {"global_batch": batch, "runs": runs}
