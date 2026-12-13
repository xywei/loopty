"""Run the platform calibration and schedule search experiments from a checkout."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any


def _platform_arguments(verbs: Any) -> None:
    """Measure or show a platform file."""
    platform_parser = verbs.add_parser(
        "platform", help="measure or show what operations cost on this machine"
    )
    actions = platform_parser.add_subparsers(dest="action")
    measure = actions.add_parser(
        "measure", help="measure this machine and build with loopty kernels"
    )
    measure.add_argument(
        "--out",
        required=True,
        help="the platform file to write; keep it outside a repository",
    )
    measure.add_argument(
        "--quick", action="store_true", help="fewer sizes and calls, for a test"
    )
    measure.add_argument("--label", default=None, help="the platform's label")
    measure.add_argument("--seed", type=int, default=0, help="the draws' seed")
    show = actions.add_parser("show", help="print a platform file's costs")
    show.add_argument("file", help="the platform file")


def _search_arguments(verbs: Any) -> None:
    """``python -m benchmarks.experiments search``."""
    search_parser = verbs.add_parser(
        "search", help="search a kernel's precomputes and tables on a platform"
    )
    search_parser.add_argument("file", nargs="?", help="the Python file")
    search_parser.add_argument("--kernel", help="the kernel (or schedule) to search")
    search_parser.add_argument("--platform", help="the platform file to rank with")
    search_parser.add_argument(
        "--within",
        type=float,
        default=1e-12,
        help="the relative error the application needs (default 1e-12)",
    )
    search_parser.add_argument(
        "--sizes",
        default=None,
        help="the sizes the inputs are made at, ne=4096,nm=8, given to --inputs",
    )
    search_parser.add_argument(
        "--inputs",
        default="make_inputs",
        help="the function of the file that makes the inputs the wall is timed on "
        "(default make_inputs); the error is measured on example_inputs()",
    )
    search_parser.add_argument(
        "--tabulate",
        action="append",
        default=[],
        metavar="F=LO:HI",
        help="a function to try reading from a table over [LO, HI], exp=-30:0",
    )
    search_parser.add_argument(
        "--budget", type=int, default=32, help="the most candidates timed"
    )
    search_parser.add_argument("--seed", type=int, default=0, help="the draws' seed")
    search_parser.add_argument(
        "--json", dest="json_out", metavar="OUT", help="write the frontier as JSON"
    )
    search_parser.add_argument(
        "--compare",
        nargs="+",
        metavar="JSON",
        help="print the best recipe of each frontier, one platform at a time",
    )


def _sizes(text: str | None) -> dict[str, int]:
    """``ne=4096,nm=8`` as a dictionary."""
    out: dict[str, int] = {}
    for item in (text or "").split(","):
        if not item.strip():
            continue
        name, _, value = item.partition("=")
        out[name.strip()] = int(value)
    return out


def _tables(items: list[str]) -> dict[str, tuple[float, float]]:
    """``exp=-30:0`` as ``{"exp": (-30.0, 0.0)}``."""
    out: dict[str, tuple[float, float]] = {}
    for item in items:
        name, _, interval = item.partition("=")
        low, _, high = interval.partition(":")
        out[name.strip()] = (float(low), float(high))
    return out


def platform_command(args: Any) -> int:
    """``python -m benchmarks.experiments platform measure`` or ``show``."""
    import sys

    from benchmarks.experiments.platform import Platform, measure

    if args.action == "measure":
        found = measure(
            quick=args.quick,
            label=args.label,
            seed=args.seed,
            progress=lambda text: print(text, file=sys.stderr),
        )
        found.save(args.out)
        print(f"{found.label}: {found.key}, written to {args.out}")
        return 0
    if args.action == "show":
        found = Platform.load(args.file)
        print(f"{found.label} ({found.key})")
        for key, entry in sorted(found.measured.get("operators", {}).items()):
            madds = entry.get("madds")
            shown = "" if madds is None else f", {madds:.1f} multiply-adds"
            if entry.get("resolved") is False:
                shown += " (within the call's overhead: not resolved)"
            print(f"  {key}: {entry.get('ns', 0.0):.3g} ns{shown}")
        memory = found.measured.get("memory", {})

        def shown_rate(row: dict) -> str:
            if row.get("gbps") is None:
                return row.get("note", "not measured")
            return f"{row['gbps']:.3g} GB/s"

        overhead = memory.get("call_overhead_ns")
        if overhead is not None:
            print(f"  a call's overhead, taken off: {overhead / 1e3:.3g} us")
        for row in memory.get("stream", []):
            print(f"  stream {row['bytes']} bytes: {shown_rate(row)}")
        for row in memory.get("gather", []):
            print(f"  gather from {row['table_bytes']} bytes: {shown_rate(row)}")
        return 0
    print("choose platform measure --out FILE or platform show FILE")
    return 2


def search_command(args: Any) -> int:
    """Compare a kernel's term steps on a platform."""
    import json
    import sys

    from benchmarks.experiments.search import compare, search

    if args.compare:
        print(compare(args.compare))
        return 0
    if not args.file or not args.kernel:
        print("search FILE --kernel NAME [--platform FILE] [--within TOL]")
        return 2
    from lanky.check import import_path

    module = import_path(args.file)
    source = getattr(module, args.kernel, None)
    if source is None:
        print(f"{args.file} has no {args.kernel}")
        return 2
    maker = getattr(module, args.inputs, None)
    sizes = _sizes(args.sizes)
    inputs = None
    if callable(maker):
        inputs = maker(**sizes)
    elif sizes:
        print(f"--sizes is given to {args.inputs}, which {args.file} does not define")
        return 2
    frontier = search(
        source,
        inputs=inputs,
        platform=args.platform,
        within=args.within,
        tabulate=_tables(args.tabulate) or None,
        budget=args.budget,
        seed=args.seed,
        progress=lambda text: print(text, file=sys.stderr),
    )
    print(frontier.table())
    best = frontier.best()
    print()
    print(f"best within {args.within:g}: {best.recipe if best else 'none'}")
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(frontier.to_json(), indent=2, default=str) + "\n"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m benchmarks.experiments")
    verbs = parser.add_subparsers(dest="verb", required=True)
    _platform_arguments(verbs)
    _search_arguments(verbs)
    args = parser.parse_args(argv)
    if args.verb == "platform":
        return platform_command(args)
    return search_command(args)


if __name__ == "__main__":
    raise SystemExit(main())
