import argparse
import json
import signal
import sys
from pathlib import Path

from task import TaskError


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Validate, run BASE, freeze a train task, or run one formal GPU TARGET")
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("prepare", "preflight"):
        action = sub.add_parser(command)
        action.add_argument("--task", type=Path, required=True)
        action.add_argument("--output", type=Path, required=True, help="new immutable run directory (never overwritten)")
        action.add_argument("--allow-fixture", action="store_true", help="local tests only; not live BASE acceptance")
    action = sub.add_parser("verify")
    action.add_argument("--frozen", type=Path, required=True)
    action = sub.add_parser("target")
    action.add_argument("--frozen", type=Path, required=True)
    action.add_argument("--binding", type=Path, required=True)
    action.add_argument("--output", type=Path, required=True,
                        help="new protected target evidence directory (never overwritten)")
    args = parser.parse_args(argv)
    try:
        from task.freeze import publish, verify
        from task.preflight import preflight
        from task.schema import digest, load

        if args.command == "target":
            from task.target import target

            previous = signal.signal(signal.SIGTERM, signal.default_int_handler)
            try:
                print(json.dumps(target(args.frozen, args.binding, args.output)))
            finally:
                signal.signal(signal.SIGTERM, previous)
        elif args.command == "verify":
            record = verify(args.frozen)
            print(json.dumps({"status": "VERIFIED", "task_id": record["task_id"], "frozen": str(args.frozen.resolve())}))
        else:
            contract = preflight(load(args.task), args.task, args.output, allow_fixture=args.allow_fixture)
            if args.command == "preflight":
                print(json.dumps({"status": "PREFLIGHT_OK", "task_id": contract["task_id"],
                                  "contract_digest": digest(contract), "evidence_kind": contract["evidence_kind"],
                                  "required_checks": contract["required_checks"]}))
            else:
                path = publish(contract, args.output)
                print(json.dumps({"status": "FROZEN", "task_id": contract["task_id"], "frozen": str(path),
                                  "evidence_kind": contract["evidence_kind"], "formal_acceptance": False}))
        return 0
    except (TaskError, OSError, ValueError, TypeError, KeyError, RecursionError) as exc:
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 2
    except ModuleNotFoundError as exc:
        print(f"BLOCKED: missing dependency {exc.name}; install requirements.txt", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
