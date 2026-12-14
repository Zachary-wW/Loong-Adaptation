"""Judge CLI. JSON on stdout is diagnostic; the file receipt is authoritative."""

import argparse
import os

from task import TaskError
from task.schema import canonical

from .bindings import run_directory
from .model import CHECKS, FINAL, VERDICTS, Request, Status, identifier
from .service import Result, accept, verify


def main() -> int:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("verify", "accept"):
        cli = commands.add_parser(command, allow_abbrev=False)
        cli.add_argument("--task-id", required=True)
        cli.add_argument("--candidate-id", required=True)
        if command == "verify":
            cli.add_argument("--check-id", choices=CHECKS, required=True)
    args = parser.parse_args()
    run_id = os.environ.get("MODELADAPTER_RUN_ID")
    check_id = args.check_id if args.command == "verify" else FINAL
    try:
        request = Request(identifier(args.task_id, "task_id"), identifier(run_id, "MODELADAPTER_RUN_ID"),
                          identifier(args.candidate_id, "candidate_id"), check_id)
        root = run_directory(os.environ.get("MODELADAPTER_JUDGE_ROOT", ""), request.run_id)
        result = (verify if args.command == "verify" else accept)(root, request)
    except (TaskError, OSError, ValueError, KeyError, TypeError, RecursionError) as exc:
        result = Result(Status.ERROR, str(exc)[:2048])
    diagnostic = {"status": result.status.value, "reason": result.reason, "task_id": args.task_id,
                  "run_id": run_id, "candidate_id": args.candidate_id, "check_id": check_id,
                  "formal_acceptance": result.formal_acceptance,
                  "receipt": result.receipt, "checks": result.checks}
    print(canonical(diagnostic).decode(), end="")
    return VERDICTS[result.status]


if __name__ == "__main__":
    raise SystemExit(main())
