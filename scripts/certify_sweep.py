#!/usr/bin/env python
"""How many schedules of loopty's own kernels Lean certifies for all sizes.

Every kernel, program and schedule of ``src/loopty/stdlib``, ``examples`` and
``tests/kernels`` gets one more step at a time, and ``Schedule.certify`` is asked
about the result:

- ``tile`` and ``interchange`` of the first two loops of a statement, or ``split`` of
  the only loop;
- ``fuse`` of the first two calls that loopty can fuse;
- ``expand_reduction`` of the first sum that loopty can write out.

::

    uv run python scripts/certify_sweep.py --jobs 4

It needs ``lean`` on the path and takes about an hour of processor time. The last
lines count the verdicts and say how long Lean took, and each schedule that is not
certified is listed with its reason. It fails where Lean refuses a schedule that
loopty took, and where fewer are certified than ``FLOOR`` says.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import io
import statistics
import sys
import warnings
from collections import Counter
from collections.abc import Iterator
from multiprocessing import get_context
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from read_back import library  # noqa: E402

#: How many have to be certified. Raise a number when a rule is added.
FLOOR = {
    "expand_reduction": 63, "fuse": 100, "interchange": 181, "split": 168, "tile": 163,
}


@functools.cache
def _library() -> list[tuple[str, Any]]:
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        return list(library())


def steps(schedule: Any) -> Iterator[tuple[str, Any]]:
    """The schedules one step further, each with the name of the step."""
    def first(name: str, tries: Any) -> Iterator[tuple[str, Any]]:
        for args in tries:
            try:
                yield name, getattr(schedule, name)(*args)
                return
            except Exception:  # noqa: BLE001 - loopty does not take this step
                continue

    handle = schedule._handle_of
    nests = [
        coords for name, coords in schedule._layout.coords.items()
        if coords and name not in schedule._gone
    ]
    pair = next((coords[:2] for coords in nests if len(coords) > 1), None)
    if pair:
        outer, inner = map(handle, pair)
        yield from first("tile", [(outer, inner, 8, 4)])
        yield from first("interchange", [(inner, outer)])
    elif nests:
        yield from first("split", [(handle(nests[0][0]), 8)])
    yield from first("fuse", (
        (handle(a[0]), handle(b[0]))
        for a, b in zip(nests, nests[1:], strict=False) if a[0] != b[0]
    ))
    sums = dict.fromkeys(key for key in schedule._reductions)
    yield from first("expand_reduction", ((handle(loop),) for loop in sums))


def certified(
    index: int, timeout: float = 600
) -> list[tuple[str, str, str, str, float]]:
    """The name, the step, the verdict on each schedule of one library entry, the
    reason, and the time Lean took."""
    from loopty import Schedule

    warnings.simplefilter("ignore")
    name, value = _library()[index]
    out = []
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            schedule = value if isinstance(value, Schedule) else Schedule(value)
        except Exception:  # noqa: BLE001 - loopty has no schedule of it
            return []
        for step, made in steps(schedule):
            try:
                last = made.certify(timeout=timeout).steps[-1]
            except Exception as exc:  # noqa: BLE001 - counted as a failure
                out.append((name, step, "crashed", f"{type(exc).__name__}: {exc}", 0))
            else:
                out.append((name, step, last.verdict, last.reason, last.seconds))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--only", default="", help="a part of the names to try")
    args = parser.parse_args()
    chosen = [k for k, (name, _) in enumerate(_library()) if args.only in name]
    count: dict[str, Counter[str]] = {}
    seconds = []
    with get_context("spawn").Pool(args.jobs) as pool:
        for found in pool.imap_unordered(certified, chosen):
            for name, step, verdict, reason, time in found:
                count.setdefault(step, Counter())[verdict] += 1
                if verdict == "certified":
                    seconds.append(time)
                else:
                    print(f"{verdict}: {name}: {step}: {reason[:300]}", flush=True)
    failed = False
    for step in sorted({*count, *(() if args.only else FLOOR)}):
        verdicts = count.get(step, Counter())
        print(f"{step}: " + ", ".join(f"{v} {n}" for v, n in verdicts.most_common()))
        failed |= bool(set(verdicts) - {"certified", "not certified"})
        if not args.only and verdicts["certified"] < FLOOR.get(step, 0):
            print(f"{step}: at least {FLOOR[step]} were certified before")
            failed = True
    if seconds:
        print(
            f"Lean took {statistics.median(seconds):.1f} s in the middle and "
            f"{max(seconds):.1f} s at most"
        )
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
