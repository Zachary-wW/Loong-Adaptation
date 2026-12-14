"""Public command-line interface for agent-first task formulation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from goal import GoalError


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Inspect model sources, ask bounded questions, and formulate a validated task")
    sub = parser.add_subparsers(dest="command", required=True)

    inspect_parser = sub.add_parser("inspect", help="inspect basic model inputs without modifying them")
    inspect_parser.add_argument("--input", type=Path, required=True,
                                help="basic model input YAML")
    inspect_parser.add_argument("--output", type=Path, required=True,
                                help="new inspection directory")

    formulate_parser = sub.add_parser(
        "formulate", help="compose inspection facts and reviewed analysis into task.yaml")
    formulate_parser.add_argument("--inspection", "--input", dest="inspection", type=Path,
                                  required=True, help="inspection directory or inspection.json")
    formulate_parser.add_argument("--analysis", type=Path, required=True,
                                  help="completed agent/source-analysis YAML")
    formulate_parser.add_argument("--output", type=Path, required=True,
                                  help="new formulation directory")

    args = parser.parse_args(argv)
    try:
        if args.command == "inspect":
            from goal.inspect import inspect

            result = inspect(args.input, args.output)
        else:
            from goal.formulate import formulate

            result = formulate(args.inspection, args.analysis, args.output)
        print(json.dumps(result, sort_keys=True))
        return 0
    except (GoalError, OSError, ValueError, TypeError, KeyError) as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 2
    except ModuleNotFoundError as exc:
        print(f"BLOCKED: missing dependency {exc.name}; install requirements.txt", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
