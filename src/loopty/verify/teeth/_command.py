"""The options of ``loopty check --teeth`` and what they run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from loopty.verify.teeth import BUDGET, check_teeth

__all__ = ["add_options", "run"]


def add_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--teeth",
        action="store_true",
        help=(
            "break the kernels of the file in small ways instead, and say which "
            "postconditions and test_* functions notice"
        ),
    )
    parser.add_argument(
        "--budget",
        type=int,
        metavar="N",
        help="with --teeth: try at most N changes (default: 24)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        metavar="N",
        help="with --teeth: which changes the budget picks (default: 0)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="with --teeth: exit non-zero if a claim or a test rejects no change",
    )


def run(args: Any) -> int | None:
    """The exit code of ``--teeth``, or None if the command does not ask for it."""
    if not getattr(args, "teeth", False):
        for option in ("budget", "seed", "strict"):
            if getattr(args, option, None) not in (None, False):
                print(f"loopty check: --{option} goes with --teeth")
                return 2
        return None

    budget = BUDGET if args.budget is None else args.budget
    if budget < 1:
        print("loopty check: --budget is a number of changes, at least 1")
        return 2
    if not Path(args.file).is_file():
        print(f"loopty check: no such file: {args.file}")
        return 2
    try:
        report = check_teeth(args.file, budget=budget, seed=args.seed or 0)
    except (RuntimeError, SyntaxError) as exc:
        print(f"loopty check: {exc}")
        return 1
    print(report)
    if args.json_out:
        text = json.dumps(report.to_dict(), indent=2)
        Path(args.json_out).write_text(text, encoding="utf-8")
    return 1 if args.strict and report.toothless else 0
