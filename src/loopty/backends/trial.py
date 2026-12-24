"""Random kernels on every compiler and device, for ``loopty doctor --minutes``."""

from __future__ import annotations

import contextlib
import io
import random
import sys
import time
import warnings
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from loopty.backends.cross_check import Case, Comparison
from loopty.backends.who_is_at_fault import Fault
from loopty.ir.trace import TraceError
from loopty.verify.random_kernels.families import kernel_of
from loopty.verify.random_kernels.kernels import (
    SIZES,
    Invalid,
    arguments,
    load,
    plain,
    shrink,
)

__all__ = ["Trial", "run"]

_JOBS = 4
#: Kernels made while others run.
_AHEAD = 6
#: Seconds to make a kernel smaller, and the most kernels to try for that.
_SHRINK_LIMIT = 60.0
_SHRINK_TRIES = 200


@dataclass
class Trial:
    """What random kernels showed."""

    kernels: int = 0
    #: Results compared: one for each kernel and tool.
    results: int = 0
    faults: list[Fault] = field(default_factory=list)

    def __str__(self) -> str:
        if not self.results:
            return "Random kernels: nothing here ran one."
        text = f"{self.kernels:,} random kernels, {self.results:,} results: "
        if self.faults:
            names = dict.fromkeys(fault.tool for fault in self.faults)
            return f"{text}wrong ones on {', '.join(names)}."
        return f"{text}all right."


def _comparison(
    source: str, tools: Sequence[Any], pool: ThreadPoolExecutor
) -> Comparison | None:
    """The kernel on every tool, or ``None`` if loopty does not take it."""
    from loopty.backends.executor import check_call
    from loopty.backends.standalone import Stage
    from loopty.schedule import Schedule

    # loopy prints a kernel that it refuses
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        try:
            schedule = Schedule(load(source), target="c")
            if getattr(schedule.source, "is_generic", False):
                from loopty.backends.cross_check import _concrete

                schedule = _concrete(schedule)
            stage = Stage.of(schedule, "c")
        except Exception:  # noqa: BLE001 - loopty refuses some of them
            return None
        cases = []
        for n, m in SIZES:
            sizes = {"n": n, "m": m}
            try:
                given = arguments(source, sizes, 0)
                want = plain(source, given, sizes)
                taken = {name: value.copy() for name, value in given.items()}
                check_call(schedule, stage.term, stage.kernel, stage.lowering, taken)
            except Exception:  # noqa: BLE001 - no meaning at this size, or refused
                continue
            left = {name: want[name] for name in stage.lowering.results}
            cases.append(Case(given, left, True))
        if not cases:
            return None
        return Comparison(schedule, cases, tools, pool)


@contextlib.contextmanager
def _without_traces() -> Iterator[None]:
    """Keep Python from printing the refusal that a loop left early raises again."""
    before = sys.unraisablehook

    def hook(unraisable: Any) -> None:
        if not isinstance(unraisable.exc_value, TraceError):
            before(unraisable)

    sys.unraisablehook = hook
    try:
        yield
    finally:
        sys.unraisablehook = before


def _smaller(source: str, tool: Any) -> str:
    """The kernel shrunk while ``tool`` still computes it wrongly."""
    until = time.monotonic() + _SHRINK_LIMIT

    def fails(smaller: str) -> bool:
        if time.monotonic() > until:
            return False
        with ThreadPoolExecutor(_JOBS) as pool:
            found = _comparison(smaller, [tool], pool)
            return found is not None and found.rows()[0].state == "wrong"

    return shrink(source, fails, _SHRINK_TRIES)


def _fault(source: str, tool: Any, tools: Sequence[Any]) -> Fault | None:
    """The fault that a kernel shows on ``tool``, on the smallest kernel found."""
    with ThreadPoolExecutor(_JOBS) as pool:
        for text in (_smaller(source, tool), source):
            alike = [each for each in tools if each.target == tool.target]
            found = _comparison(text, alike, pool)
            if found is None:
                continue
            found.rows()
            found.wrong = [one for one in found.wrong if one[0] is tool]
            if found.wrong:
                return found.faults()[0]
    return None


def run(
    tools: Sequence[Any],
    seconds: float,
    *,
    seeds: Any = None,
    say: Callable[[Fault], None] = lambda fault: None,
) -> Trial:
    """Try random kernels on ``tools`` for this long, and then finish those begun.

    A tool that computes one wrongly is left out from there on, and ``say`` is told.
    """
    out, left = Trial(), list(tools)
    if seeds is None:
        first = random.randrange(10**9)
        seeds = range(first, first + 10**9)
    until = time.monotonic() + seconds
    seeds = iter(seeds)
    waiting: deque[tuple[str, Comparison]] = deque()
    more = True
    with _without_traces(), ThreadPoolExecutor(_JOBS) as pool:
        while left and (more or waiting):
            more = more and time.monotonic() < until
            if more and len(waiting) < _AHEAD:
                seed = next(seeds, None)
                if seed is None:
                    more = False
                    continue
                try:
                    source = kernel_of(seed)
                except Invalid:
                    continue
                made = _comparison(source, left, pool)
                if made is not None:
                    waiting.append((source, made))
                continue
            if not waiting:  # the time ended before a kernel was found
                break
            source, made = waiting.popleft()
            rows = made.rows()
            ran = sum(row.state != "not checked" for row in rows)
            out.kernels += ran > 0
            out.results += ran
            for tool, _build, _at in made.wrong:
                if tool not in left:
                    continue
                left.remove(tool)
                fault = _fault(source, tool, tools)
                if fault is not None:
                    out.faults.append(fault)
                    say(fault)
    return out
