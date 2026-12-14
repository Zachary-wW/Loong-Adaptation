"""Command line interface for delivery replay and export."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .errors import DeliveryError
from .service import export, replay


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output", required=True, type=Path, help="new output directory")
    parser.add_argument("--metadata", type=Path, help="review metadata JSON")
    parser.add_argument("--now", help="ISO-8601 replay time with timezone")
    parser.add_argument("--snapshot", type=Path, help="optional current candidate snapshot")
    parser.add_argument("--baseline", type=Path, help="initial TARGET workspace snapshot before adaptation")


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        prog="python3 -m scripts.delivery",
        description=(
            "Validate archived Loong-Adaptation evidence and publish a portable delivery. "
            "Bundle code is never imported or executed."
        ),
    )
    commands = result.add_subparsers(dest="command", required=True)
    replay_parser = commands.add_parser(
        "replay",
        help="discover matching frozen/TARGET/Judge records inside one bundle",
    )
    replay_parser.add_argument("--bundle", required=True, type=Path)
    _common(replay_parser)
    export_parser = commands.add_parser(
        "export",
        help="build from explicit frozen, TARGET, Judge run and patch paths",
    )
    export_parser.add_argument("--frozen", required=True, type=Path)
    export_parser.add_argument("--target", required=True, type=Path)
    export_parser.add_argument("--judge-run", required=True, type=Path)
    export_parser.add_argument("--patch", required=True, type=Path)
    _common(export_parser)
    return result


def main(argv: list[str] | None = None) -> int:
    arguments = parser().parse_args(argv)
    try:
        if arguments.command == "replay":
            result = replay(
                arguments.bundle,
                arguments.output,
                metadata=arguments.metadata,
                now=arguments.now,
                snapshot=arguments.snapshot,
                baseline=arguments.baseline,
            )
        else:
            result = export(
                arguments.frozen,
                arguments.target,
                arguments.judge_run,
                arguments.patch,
                arguments.output,
                metadata=arguments.metadata,
                now=arguments.now,
                snapshot=arguments.snapshot,
                baseline=arguments.baseline,
            )
    except (DeliveryError, OSError) as exc:
        print(f"delivery error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    # Publication is the command outcome. Readiness is a separate evidence
    # conclusion carried in the published report and JSON payload.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
