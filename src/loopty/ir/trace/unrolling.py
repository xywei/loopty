"""Loops over a fixed count that Python walks while a kernel is traced.

``for s in Fin[4]`` in a kernel body is an ordinary Python loop: its body runs
four times, and the trace records four copies of its statements. Each copy is
then checked against the others, so a long body copied a few times can take
much longer to check than the loop it was written as. This module counts the
copies and says so when they are most of the kernel.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

from loopty.ir.bytecode import for_targets, starts_a_for

#: How many statements unrolling may add before the kernel's author is told.
MANY_COPIES = 24


@dataclass
class Unrolled:
    """One ``for`` over a fixed count, and the statements walking it recorded."""

    variable: str | None
    count: int
    filename: str
    line: int
    #: The names of the module the loop is in, where Python keeps which
    #: warnings it has shown.
    namespace: dict[str, Any]
    statements: int = 0

    @property
    def copies(self) -> int:
        """The statements recorded beyond those of one point."""
        return self.statements - self.statements // self.count if self.count else 0

    @property
    def text(self) -> str:
        """The loop as the kernel spells it, with its place in the source."""
        where = f"{self.filename.rsplit('/', 1)[-1]}:{self.line}"
        return f"`for {self.variable or '...'} in Fin[{self.count}]` ({where})"


def walk(tracer: Any, count: int, points: Iterator[Any], frame: Any) -> Iterator[Any]:
    """The points of a fixed count, noting what the body recorded at them."""
    if not starts_a_for(frame.f_code, frame.f_lasti):
        return points
    names = for_targets(frame.f_code, frame.f_lasti) or ()
    loop = Unrolled(
        ", ".join(names) or None,
        count,
        frame.f_code.co_filename,
        frame.f_lineno,
        frame.f_globals,
    )
    return _walk(tracer, loop, points)


def _walk(tracer: Any, loop: Unrolled, points: Iterator[Any]) -> Iterator[Any]:
    run = tracer.runs
    # Before its points, so that a loop is listed before those inside it.
    tracer.unrolled_loops.append(loop)
    for point in points:
        before = len(tracer.stmts)
        yield point
        if tracer.runs != run:  # pragma: no cover - the body left the loop early
            return
        loop.statements += len(tracer.stmts) - before


def report(name: str, loops: Sequence[Unrolled], total: int) -> None:
    """Say which loops were unrolled, when their copies are most of the kernel.

    ``loops`` may name one loop several times, once for each time the body
    came to it. The line reported is that of the loop with the most copies.
    """
    from loopty.perf.cost_model import PerformanceWarning, _perf_warnings_disabled

    if _perf_warnings_disabled():
        return
    places: dict[tuple[str, int, int], Unrolled] = {}
    for loop in loops:
        kept = places.setdefault((loop.filename, loop.line, loop.count), loop)
        if kept is not loop:
            kept.statements += loop.statements
    if not places:
        return
    # A loop inside another is counted in both, so the largest is the bound.
    worst = max(places.values(), key=lambda loop: loop.copies)
    if worst.copies < MANY_COPIES:
        return
    shown = sorted(
        (loop for loop in places.values() if loop.copies),
        key=lambda loop: -loop.copies,
    )
    listed = "; ".join(f"{loop.text} {loop.count} times" for loop in shown[:3])
    if len(shown) > 3:
        listed += f"; and {len(shown) - 3} more"
    count = worst.count
    warnings.warn_explicit(
        f"{name}: unrolled {listed}. The kernel now has {total} statements to "
        f"check, and every copy adds to ISL checking time/quota. Write "
        f"Fin.loop({count}) to keep a single IR loop, or Fin.unrolled({count}) "
        "to opt into trace-time unrolling explicitly (e.g. when the body uses "
        "the loop variable as a Python int)",
        PerformanceWarning,
        worst.filename,
        worst.line,
        module=worst.namespace.get("__name__"),
        registry=worst.namespace.setdefault("__warningregistry__", {}),
    )
