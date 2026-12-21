#!/usr/bin/env python3
"""Package the trusted GigaBrain collector for the single-file sandbox mount."""

import argparse
from pathlib import Path
from zipfile import ZipFile, ZipInfo

MAIN = """\
import sys

if sys.argv[1:2] == ["--split-worker"]:
    from split_target import main
    raise SystemExit(main(sys.argv[2:]))

from target_collector import main
raise SystemExit(main())
"""


def package(output: Path) -> None:
    root = Path(__file__).resolve().parent
    with ZipFile(output, "x") as archive:
        archive.writestr(ZipInfo("__main__.py"), MAIN)
        for name in ("native_roots.py", "split_target.py", "target_capture.py", "target_collector.py"):
            archive.writestr(ZipInfo(name), (root / name).read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="fresh collector.pyz")
    package(parser.parse_args().output)
