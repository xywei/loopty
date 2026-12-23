"""List the undecided facts of the library and the examples, with their reasons.

``python scripts/undecided_facts.py library`` looks at every kernel and program a
module of loopty holds. ``examples`` runs each example in a process of its own and
looks at every kernel it makes. A path runs one file.

A fact is listed under what rests on it: ``every build``, ``emitted code`` (a
compiled call checks it on its arguments, code handed out as text does not), or
``nothing``. ``--strict`` exits with 1 where a build of the library rests on a fact
that is neither proved nor waived.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import io
import json
import pkgutil
import runpy
import subprocess
import sys
import warnings
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

EVERY, EMITTED, NOTHING = "every build", "emitted code", "nothing"

#: What a file prints before its rows, when it is run in a process of its own.
MARK = "undecided-facts:"


def rows_of(term: Any) -> list[dict[str, str]]:
    """The facts of ``term`` that are not proved, one row each."""
    from loopty.verify.decided import Outcome, basis_of, known_facts

    every = {f.id for f in basis_of(term, checked_by_calls=True).open}
    emitted = {f.id for f in basis_of(term).open}
    rows = []
    for fact in known_facts(term):
        if fact.outcome is Outcome.PROVED:
            continue
        why = fact.undecided
        rows.append(
            {
                "kernel": term.name,
                "id": fact.id,
                "kind": fact.kind,
                "where": fact.where,
                "statement": fact.statement,
                "cause": "refuted" if why is None else str(why.cause),
                "detail": "" if why is None else why.detail,
                "under": EVERY
                if fact.id in every
                else EMITTED
                if fact.id in emitted
                else NOTHING,
            }
        )
    return rows


def library_terms() -> Iterator[tuple[str, Any]]:
    """The term of every kernel and program a module of loopty holds."""
    import loopty
    from loopty.ir.kernel import Kernel, Program

    for found in pkgutil.walk_packages(loopty.__path__, "loopty."):
        if "_skills" in found.name or found.name.endswith("__main__"):
            continue
        try:
            module = importlib.import_module(found.name)
        except ImportError as exc:
            print(f"not imported: {found.name}: {exc}", file=sys.stderr)
            continue
        for name, value in list(vars(module).items()):
            if not isinstance(value, Kernel | Program):
                continue
            if value.fn.__module__ != found.name:
                continue
            if getattr(value, "is_generic", False):
                print(f"generic: {found.name}.{name}", file=sys.stderr)
                continue
            yield found.name, value.term


def file_terms(path: Path) -> list[Any]:
    """The terms of the kernels a run of ``path`` makes."""
    from loopty.ir.kernel import Kernel, Program

    made: list[Any] = []

    def recorded(cls: type) -> None:
        plain = cls.__init__

        def init(self: Any, *args: Any, **kwargs: Any) -> None:
            plain(self, *args, **kwargs)
            made.append(self)

        cls.__init__ = init

    recorded(Kernel)
    recorded(Program)
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(path.parent), str(root)]
    sys.argv = [str(path)]
    stopped = ""
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            runpy.run_path(str(path), run_name="__main__")
        except SystemExit as exc:
            stopped = f"exit {exc.code}" if exc.code else ""
        except Exception as exc:  # noqa: BLE001 - the kernels made so far still count
            stopped = f"{type(exc).__name__}: {exc}"
    if stopped:
        print(f"stopped: {path}: {stopped}", file=sys.stderr)
    terms = []
    for kernel in made:
        if getattr(kernel, "is_generic", False):
            continue
        try:
            terms.append(kernel.term)
        except Exception as exc:  # noqa: BLE001 - an example of a refused kernel
            print(
                f"no term: {path}: {kernel.qualname}: {type(exc).__name__}",
                file=sys.stderr,
            )
    return terms


def surveyed(pairs: Iterator[tuple[str, Any]]) -> tuple[int, list[dict[str, str]]]:
    """How many different terms there are, and their rows."""
    seen: set[int] = set()
    count, rows = 0, []
    for source, term in pairs:
        if id(term) in seen:
            continue
        seen.add(id(term))
        count += 1
        rows += [{"source": source, **row} for row in rows_of(term)]
    return count, rows


def examples(root: Path, timeout: float) -> tuple[int, list[dict[str, str]]]:
    """The rows of every example, each run in a process of its own."""
    count, rows = 0, []
    for path in sorted((root / "examples").rglob("*.py")):
        name = path.relative_to(root)
        command = [sys.executable, __file__, "--rows", str(name)]
        try:
            done = subprocess.run(
                command, cwd=root, capture_output=True, text=True, timeout=timeout
            )
        except subprocess.TimeoutExpired:
            print(f"timed out: {name}", file=sys.stderr)
            continue
        found = [ln for ln in done.stdout.splitlines() if ln.startswith(MARK)]
        if not found:
            print(f"no rows: {name}: {done.stderr[-300:]}", file=sys.stderr)
            continue
        said = [
            line
            for line in done.stderr.splitlines()
            if line.startswith(("stopped:", "no term:"))
        ]
        print("\n".join(said), end="\n" if said else "", file=sys.stderr)
        one, new = json.loads(found[-1].removeprefix(MARK))
        count += one
        rows += new
    return count, rows


def table(rows: list[dict[str, str]]) -> str:
    """How many facts there are by what rests on them, kind and reason."""
    counts = Counter(
        (r["under"], r["kind"], r["cause"], r["detail"].splitlines()[0][:100])
        if r["detail"]
        else (r["under"], r["kind"], r["cause"], "")
        for r in rows
    )
    order = {EVERY: 0, EMITTED: 1, NOTHING: 2}
    lines = []
    for (under, kind, cause, detail), number in sorted(
        counts.items(), key=lambda item: (order[item[0][0]], -item[1], item[0])
    ):
        lines.append(f"{number:5}  {under:12}  {kind}: {cause}: {detail}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", help="library, examples, or a Python file")
    parser.add_argument("--strict", action="store_true", help="fail on an open fact")
    parser.add_argument("--json", type=Path, help="write every row here")
    parser.add_argument("--timeout", type=float, default=600.0, help="per example")
    parser.add_argument("--rows", action="store_true", help=argparse.SUPPRESS)
    options = parser.parse_args(argv)
    warnings.simplefilter("ignore")
    root = Path(__file__).resolve().parents[1]
    if options.what == "library":
        count, rows = surveyed(library_terms())
    elif options.what == "examples":
        count, rows = examples(root, options.timeout)
    else:
        path = Path(options.what)
        count, rows = surveyed((options.what, term) for term in file_terms(path))
    if options.rows:
        print(MARK + json.dumps([count, rows]))
        return 0
    if options.json:
        options.json.write_text(json.dumps(rows, indent=1) + "\n")
    print(f"{count} terms, {len(rows)} facts that are not proved")
    print(table(rows))
    under = [row for row in rows if row["under"] == EVERY]
    for row in under:
        print(f"{row['where']}: {row['statement']} [{row['id']}]")
    return 1 if options.strict and under else 0


if __name__ == "__main__":
    raise SystemExit(main())
