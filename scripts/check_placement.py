"""Read-only placement diagnostics for a draft. Never issues an acceptance receipt."""

import argparse
import json
import sys
from pathlib import Path

from task import TaskError, freeze, placement
from task.preflight import overlaps
from task.runner import read_json
from task.schema import load, require


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--frozen", type=Path, help="verified freeze with a recorded pre-edit baseline")
    source.add_argument("--task", type=Path, help="unfrozen task pointing at the unchanged TARGET")
    parser.add_argument("--candidate", type=Path, help="separate working copy for an unfrozen task")
    args = parser.parse_args(argv)
    if bool(args.task) != bool(args.candidate):
        parser.error("--task requires --candidate, --frozen uses the bound workspace")
    try:
        if args.frozen:
            freeze.verify(args.frozen, check_inputs=False)
            contract = read_json(args.frozen / "task.yaml")
            candidate = Path(contract["transplant_path"])
        else:
            contract = load(args.task)
            original = (args.task.resolve().parent / contract["transplant_path"]).resolve(strict=True)
            candidate = args.candidate.resolve(strict=True)
            require(not overlaps(original, candidate), "provide a separate candidate and unchanged TARGET")
        require("placement" in contract, "task lacks an approved placement plan")
        if args.task:
            contract["placement_baseline"] = placement.baseline(original, contract["placement"])
        placement.verify(candidate, contract)
        print(json.dumps({"status": "PLACEMENT_OK", "formal_acceptance": False,
                          "task_id": contract["task_id"], "candidate": str(candidate)}))
        return 0
    except (OSError, TaskError, ValueError, RuntimeError) as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
