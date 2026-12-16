"""Generate deterministic CPU diagnostics using the project's actual Judge comparisons."""

from fractions import Fraction
from types import SimpleNamespace

from goal.workflow.guidance import signals
from judge.bindings import DATA_FIELDS, FUNCTIONAL_FIELDS
from judge.checks import data, functional, numeric_result
from task.schema import canonical, digest

from .engine import EMPTY


def examples():
    # Each row describes an injected fault and a reviewed first diagnostic.
    # Holdout combines independent faults and includes an unseen trainer issue.
    faults = {
        "train": [
            (["registry"], "registration"), (["builder"], "builder"),
            (["sampler"], "sampler"), (["order"], "sample_order"),
            (["drift"], "forward"),
        ],
        "holdout": [
            (["registry", "schema"], "registration"), (["builder", "sampler"], "builder"),
            (["sampler", "drift"], "sampler"), (["order", "drift"], "sample_order"),
            (["drift"], "forward"), (["trainer"], "trainer"),
        ],
    }
    rows = []
    for split, cases in faults.items():
        for index, (fault, action) in enumerate(cases):
            name = f"cpu-{split}-{index}"
            expected = {key: f"{name}-{key}" for key in (*DATA_FIELDS, *FUNCTIONAL_FIELDS)}
            samples = [[f"{name}-a", f"{name}-b"]]
            contract = {"training": {"sample_ids_by_rank": samples},
                        "comparison": {"rule": {"atol": 0, "inclusive": True},
                                       "base_repetitions": 1, "target_repetitions": 1}}
            run = SimpleNamespace(expected=expected, contract=contract, mode="local_fixture")

            def observed(keys):
                return canonical({key: "fallback" if key in fault else expected[key] for key in keys})

            base = Fraction(index + 1, 10)
            target = base + (base if "drift" in fault else 0)
            checks = {
                "functional": functional(run, {"functional.json": observed(FUNCTIONAL_FIELDS)}),
                "data": data(run, {"data.json": observed(DATA_FIELDS),
                                    "samples.json": canonical([samples[0][::-1]] if "order" in fault else samples)}),
                "numerics": numeric_result(contract, {(0, 0): (base, base)}, {(0, 0): (target, target)}),
            }
            sample = {"id": digest([name, fault]), "group": digest(name), "source": "synthetic",
                      "signals": signals(checks), "suggestion": None, "policy_digest": digest(EMPTY),
                      "formal_acceptance": False}
            rows.append({"split": split, "event": sample, "action": action})
    return rows
