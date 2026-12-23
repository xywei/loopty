"""The plans whose models are checked, and the same plans with an error planted.

``tests/test_plan_models.py`` checks both, and ``verified/plan_models.py`` writes
the first kind to a directory.
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path
from typing import Any

import numpy as np
from lanky.prelude import Nat, Real
from loopy.schedule import Barrier

from loopty import Arr, Fin, Schedule, kernel, program, reduce_sum
from loopty.pipeline.arena import (
    IndexView,
    LoopStage,
    Pipeline,
    Stage,
    pipeline_from_program,
)
from loopty.pipeline.out_of_core import partition_chunks
from loopty.schedule.ring_buffer import _lower_modulo_term, analyze_ring_buffer

if (verified := str(Path(__file__).resolve().parents[2] / "verified")) not in sys.path:
    sys.path.append(verified)

import plan_models  # noqa: E402

# {{{ work groups


@kernel
def fill(x: Arr[Fin[n], Fin[4], Real], buf: Arr[Fin[n], Fin[4], Real]):
    for i, j in x.dom:
        buf[i, j] = x[i, j] * 2


@kernel
def consume(buf: Arr[Fin[n], Fin[4], Real], y: Arr[Fin[n], Fin[4], Real]):
    for i, t in y.dom:
        y[i, t] = buf[i, 3 - t]


@program
def reverse_rows(x, y):
    buf = Arr.zeros_like(x)
    fill(x, buf)
    consume(buf, y)


def exchange() -> Schedule:
    """One group of four items. It keeps one row at a time and reverses it."""
    k = reverse_rows
    plan = Schedule(k, target="opencl").fuse(k.fill.i, k.consume.i)
    plan = plan.contract(k.buf, lambda i, j: j, memory="local")
    return plan.tag({k.fill.j: "l.0", k.consume.t: "l.0"})


def work_group() -> plan_models.Model:
    return plan_models.work_group(exchange(), {"n": 3})


def blocked() -> plan_models.Model:
    """Two rows in each group, one after the other."""
    k = reverse_rows
    plan = exchange().split(k.fill.i, 2).on_groups(k.fill.i.outer)
    return plan_models.work_group(plan, {"n": 3}, name="Blocked")


def without_barrier(which: int) -> plan_models.Model:
    """The exchange with one of its two barriers taken out of the order."""
    plan = exchange()
    order = list(plan._checked_exchange.order)
    fences = [k for k, item in enumerate(order) if isinstance(item, Barrier)]
    del order[fences[which]]
    return plan_models.work_group(plan, {"n": 3}, order=order)


@kernel
def windows(x: Arr[Fin[n], Real], b: Arr[Fin[m], Real], y: Arr[Fin[n], Real]):
    """The kernel of issue 772: ``s`` is read again after ``t`` is written."""
    s: Arr[Fin[n], Real]
    t: Arr[Fin[n], Fin[m], Real]
    for i in Fin[n]:
        s[i] = x[i]
        for j in Fin[m]:
            y[i] += s[i] * b[j]
            t[i, j] = y[i] + 1.0
            y[i] = t[i, j]


def two_windows(shared: bool) -> Schedule:
    plan = Schedule(windows, target="opencl")
    plan = plan.contract(windows.s, lambda i: 0, memory="local")
    plan = plan.contract(windows.t, lambda i, j: (0, 0), memory="local")
    if shared:
        plan = plan.alias_scratchpads(windows.s, windows.t)
    return plan.on_groups(windows.i)


def windows_apart() -> plan_models.Model:
    return plan_models.work_group(two_windows(False), {"n": 2, "m": 2}, name="Windows")


def windows_on_one_cell() -> plan_models.Model:
    """The same schedule, with the cells of ``t`` put on those of ``s``."""
    return plan_models.work_group(
        two_windows(False), {"n": 2, "m": 2}, name="Windows",
        storage={"t_window": "s_window"},
    )


def windows_aliased() -> plan_models.Model:
    """What ``alias_scratchpads`` makes of it."""
    return plan_models.work_group(two_windows(True), {"n": 2, "m": 2}, name="Windows")


# }}}


# {{{ arenas


@kernel
def double(p: Arr[Fin[n], Real], q: Arr[Fin[n], Real]):
    for i in p.dom:
        q[i] = 2 * p[i]


@kernel
def add(p: Arr[Fin[n], Real], q: Arr[Fin[n], Real]):
    for i in p.dom:
        q[i] += p[i]


@kernel
def total(rows: Arr[Fin[m], Fin[n], Real], q: Arr[Fin[n], Real], last: Nat):
    for j in q.dom:
        q[j] = reduce_sum(rows[r, j] for r in rows.dom if r <= last)


def chain() -> Pipeline:
    """Six stages over four buffers, which fit in two slots.

    The stages run in a loop, and ``total`` lives through every round of it.
    """
    vector = ((3,), np.float64)
    return Pipeline(
        "chain",
        [
            Stage(double, {"p": "x", "q": "total"}, name="start"),
            LoopStage(
                "k",
                2,
                [
                    Stage(double, {"p": "x", "q": "a"}, name="first"),
                    Stage(double, {"p": "a", "q": "b"}, name="second"),
                    Stage(double, {"p": "b", "q": "c"}, name="third"),
                    Stage(add, {"p": "c", "q": "total"}, name="add"),
                ],
            ),
            Stage(double, {"p": "total", "q": "y"}, name="end"),
        ],
        inputs={"x": vector},
        outputs={"y": vector},
    )


def arena() -> plan_models.Model:
    return plan_models.arena(chain(), {"n": 3})


def offset(buffer: str) -> int:
    return chain().plan_arena(sizes={"n": 3}).offsets[buffer]


def arena_with(buffer: str, **changes: Any) -> plan_models.Model:
    """The chain's arena with one allocation changed."""
    pipeline = chain()
    plan = pipeline.plan_arena(sizes={"n": 3})
    changed = dataclasses.replace(plan.allocations[buffer], **changes)
    plan = dataclasses.replace(
        plan, allocations={**plan.allocations, buffer: changed}
    )
    return plan_models.arena(pipeline, {"n": 3}, plan=plan)


@program
def late_zeros(x, y):
    """``b`` starts as zeros, and ``a`` is written before ``b`` is used."""
    a = Arr.zeros_like(x)
    double(x, a)
    double(a, y)
    b = Arr.zeros_like(x)
    add(y, b)
    double(b, y)


def arena_of_late_zeros() -> plan_models.Model:
    return plan_models.arena(pipeline_from_program(late_zeros), {"n": 3})


def rows_over_rounds() -> Pipeline:
    """Each round writes one row of ``rows`` and adds up the rows so far."""
    vector = ((3,), np.float64)
    rounds = [
        Stage(double, {"p": "x", "q": "a"}, name="first"),
        Stage(double, {"p": "a", "q": "b"}, name="second"),
        Stage(double, {"p": "b", "q": IndexView("rows", "k")}, name="row"),
        Stage(total, {"rows": "rows", "q": "y", "last": "k"}, name="total"),
    ]
    return Pipeline(
        "rows_over_rounds",
        [LoopStage("k", 2, rounds)],
        inputs={"x": vector},
        outputs={"y": vector},
        buffers={"rows": ((2, 3), np.float64)},
    )


def arena_of_rows() -> plan_models.Model:
    return plan_models.arena(rows_over_rounds(), {"m": 2, "n": 3})


# }}}


# {{{ streams


@kernel
def smooth(x: Arr[Fin[n_in], Real], y: Arr[Fin[n_out], Real], left_halo: Nat):
    """A three-point mean over one chunk, clamped at the ends of what it holds."""
    held = x.dom.size
    for j in y.dom:
        k = j + left_halo
        low = k - 1 if k > 0 else 0
        high = k + 1 if k + 1 < held else held - 1
        if (low >= 0) & (k < held) & (high >= 0):
            y[j] = 0.25 * x[low] + 0.5 * x[k] + 0.25 * x[high]


def stream(halo: Any = 1, **options: Any) -> plan_models.Model:
    chunks = partition_chunks(10, chunk_size=2, halo=halo)
    return plan_models.stream(smooth, chunks, **{"ring_depth": 2, **options})


class NoReuseWait(plan_models._Recorded):
    """The engine, with a copy into a slot that does not wait for its last user."""

    def _opencl_enqueue_h2d(self, arg_name, slot_idx, host_arr, wait_for, prev):
        return super()._opencl_enqueue_h2d(arg_name, slot_idx, host_arr, (), prev)


# }}}


# {{{ rings


@kernel
def chebyshev(x: Arr[Fin[n], Real], c: Arr[Fin[p], Real], out: Arr[Fin[n], Real]):
    u: Arr[Fin[n], Fin[p], Real]
    for i in out.dom:
        for k in c.dom:
            if k == 0:
                u[i, k] = c[0]
            elif k == 1:
                u[i, k] = x[i]
            else:
                u[i, k] = 2.0 * x[i] * u[i, k - 1] - u[i, k - 2]
        if c.dom.size > 0:
            out[i] = u[i, p - 1]


@kernel
def restarted(c: Arr[Fin[m], Real], y: Arr[Fin[n], Real]):
    """The kernel of issue 762: one row for all ``i``."""
    u: Arr[Fin[m], Real]
    for i in Fin[n]:
        for j in Fin[m]:
            if j == 0:
                u[j] = 1.0
            else:
                u[j] = u[j - 1] + c[j]
        if m > 0:
            y[i] = u[m - 1]


@kernel
def differences(x: Arr[Fin[n], Fin[p], Real], y: Arr[Fin[n], Fin[p], Real]):
    """Reads the window after it has stored the new value."""
    u: Arr[Fin[n], Fin[p], Real]
    for i in x.dom:
        for k in x.dom[i]:
            u[i, k] = 2.0 * x[i, k]
            if k >= 2:
                y[i, k] = u[i, k] - 2.0 * u[i, k - 1] + u[i, k - 2]


@kernel
def gathered(ix: Arr[Fin[n], Fin[n]], x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        y[i] = x[ix[i]]


def ring(mode: str = "modulo") -> plan_models.Model:
    plan = Schedule(differences)
    after = plan.ring_buffer("u", "k", mode=mode)
    name = {"modulo": "Ring", "registers": "Registers"}[mode]
    return plan_models.ring(plan.term, after.term, {"n": 2, "p": 6}, name=name)


def ring_one_short(source: Any = differences) -> plan_models.Model:
    """The rewrite of ``ring_buffer`` with one slot less than the analysis found."""
    term = Schedule(source).term
    analysis = analyze_ring_buffer(term, "u", "k")
    short = dataclasses.replace(analysis, chosen_window=analysis.chosen_window - 1)
    after, _ = _lower_modulo_term(term, short)
    return plan_models.ring(term, after, {"n": 2, "p": 6})


def restarted_ring(mode: str) -> plan_models.Model:
    plan = Schedule(restarted)
    after = plan.ring_buffer("u", "j", mode=mode)
    return plan_models.ring(plan.term, after.term, {"n": 2, "m": 3})


# }}}

#: The models that CI checks, each of a plan as Loopty makes it.
MODELS = {
    "WorkGroup": work_group,
    "Blocked": blocked,
    "Windows": windows_apart,
    "Arena": arena,
    "Stream": stream,
    "Ring": ring,
    "Registers": lambda: ring("registers"),
}
