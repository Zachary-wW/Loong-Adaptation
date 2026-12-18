"""Generate deterministic CPU diagnostics using the project's actual Judge comparisons."""

from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from goal.workflow.candidate import snapshot_manifest
from goal.workflow.guidance import placement_event, signals
from judge.bindings import DATA_FIELDS, FUNCTIONAL_FIELDS
from judge.checks import data, functional, numeric_result
from task import placement
from task.schema import canonical, digest, require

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


def placement_examples():
    """Exercise the real static checker with two sets of synthetic faults."""
    rows = []
    for split, key in (("train", "alpha"), ("holdout", "beta")):
        paths = {key: "model", "inputs": "data", "settings": "config",
                 "registry.py": "registration", "shared.py": "shared"}
        plan = {"model_key": key, "paths": paths}
        faults = [
            ("inputs/entry.py", "class NewPolicy: pass" if split == "train" else "class NetModel: pass", "place_model"),
            (key + "/stream.py", "class BatchSampler: pass" if split == "train" else "class D(Dataset): pass",
             "place_data"),
            ("settings/run.py" if split == "train" else "settings/train.sh", "pass", "restrict_config"),
            ("registry.py", f"other = '{key}'", "restrict_registration"),
            ("shared.py", f"if name == '{key}': pass" if split == "train" else "class Special: pass", "isolate_shared"),
            (None, None, "place_model"),
        ]
        for index, (name, text, action) in enumerate(faults):
            with TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                for path in ("registry.py", "shared.py"):
                    (root / path).write_text("entries = {}")
                contract = {"placement": plan, "placement_baseline": placement.baseline(root, plan),
                            "write_paths": list(paths), "landing_dir": key}
                placement.validate_plan(contract)
                if name:
                    (root / key).mkdir()
                    (root / key / "net.py").write_text("class BaseModel: pass")
                    (root / name).parent.mkdir(exist_ok=True)
                    (root / name).write_text(text)
                entries = placement.inventory(root)
                try:
                    placement.verify(root, contract, entries)
                except placement.PlacementViolation as exc:
                    issue = {**exc.diagnostic, "status": "FAIL", "draft_digest": digest(snapshot_manifest(entries))}
                else:
                    require(False, "injected placement fault went undetected")
                task = f"synthetic-{key}-{index}"
                binding = {"task_id": task, "run_id": task, "evidence_kind": "synthetic",
                           "placement_digest": digest(plan), "rsi_policy": EMPTY}
                sample = placement_event(binding, "adaptation-placement-v01-01", issue)
                rows.append({"split": split, "event": sample, "action": action})
    return rows
