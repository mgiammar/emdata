"""Command line: ``python -m emdata validate FILE [FILE ...]``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from emdata.validate import validate


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line; return the exit status (1 if any file is invalid)."""
    parser = argparse.ArgumentParser(prog="python -m emdata")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("validate", help="check files against the spec")
    check.add_argument("files", nargs="+", help="emdata files")
    args = parser.parse_args(argv)

    reports = [validate(path) for path in args.files]
    for report in reports:
        print(report)
    return 0 if all(r.ok for r in reports) else 1


if __name__ == "__main__":
    sys.exit(main())
