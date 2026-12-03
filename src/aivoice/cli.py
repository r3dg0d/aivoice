"""Command-line entry point. Only --version/--help exist so far."""

from __future__ import annotations

import argparse
import sys

from aivoice import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aivoice",
        description="Local RVC voice conversion studio for Linux.",
        epilog="Early development: no commands are implemented yet.",
    )
    parser.add_argument("--version", action="version", version=f"aivoice {__version__}")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    parser.parse_args(argv)
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
