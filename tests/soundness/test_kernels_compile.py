"""Kernels that Python runs and that once ended in an error of loopy or of isl.

Each is compared with plain Python at every size, in the interpreter and compiled.
"""

from __future__ import annotations

import pytest

from soundness.check import check

pytest.importorskip("loopy")

FIRST_ROUND = """
@kernel
def f(b: Arr[Fin[m], np.int64], y: Arr[Fin[n], np.int64], z: Arr[Fin[1], np.int64]):
    for i in Fin[n]:
        z[0] += 1
        for j in Fin[m]:
            if i == 0:
                y[i] += b[j]
"""

ELSE_OF_THE_FIRST = """
@kernel
def f(y: Arr[Fin[m], Real]):
    for i in Fin[m]:
        for j in Fin[i + 1]:
            if i > 0:
                y[1] = 1.0
            else:
                y[m - 1] = 1.0
        y[m - 1] = 2.0
"""

TWO_LOOPS_THEN_ONE = """
@kernel
def f(y: Arr[Fin[m], Fin[n], Real], z: Arr[Fin[n], Fin[m], Real]):
    for i in y.dom:
        for j in z.dom:
            y[m - 1, j] = 1.0
        for k in z.dom:
            if i == 0:
                z[k, 0] = 1.0
"""

GUARD_ON_A_SUM = """
@kernel
def f(a: Arr[Fin[n], Fin[m], Real], y: Arr[Fin[n], Real]):
    t: Arr[Fin[n], Real]
    for i in Fin[n]:
        if i == 0:
            y[i] += reduce_sum(a[i, j] for j in Fin[m])
        for k in Fin[n]:
            t[i] = 1.0
"""

TRIANGLE_BESIDE_A_GUARD = """
@kernel
def f(a: Arr[Fin[n], Fin[m], Real], y: Arr[Fin[n], Real]):
    t: Arr[Fin[1], Real]
    w: Arr[Fin[1], Real]
    for i in Fin[m]:
        t[0] = 1.0
        for k in y.dom:
            if i == 0:
                w[0] = a[n - 1, i]
            y[k] = reduce_sum(1.0 for p in Fin[i])
"""

TRIANGLE = """
@kernel
def f(b: Arr[Fin[m], Real], y: Arr[Fin[n], Fin[m], Real]):
    t: Arr[Fin[n], Real]
    for i in b.dom:
        for j in Fin[n]:
            y[j, m - 1] = reduce_sum(b[k] for k in Fin[i])
    for q in Fin[n]:
        t[q] = 0.5
"""

TWO_BRANCHES = """
@kernel
def f(y: Arr[Fin[n], Real], z: Arr[Fin[n], Real]):
    t: Arr[Fin[n], Real]
    for i in y.dom:
        t[i] = 2.0
    for k in y.dom:
        z[0] = 1.0
    for r in y.dom:
        if 1 < n:
            z[r] = 1.0
        else:
            t[r] = reduce_sum(z[r] for s in y.dom)
        y[r] += 1.0
"""

GUARDED_SUM = """
@kernel
def f(a: Arr[Fin[n], Fin[n], T], y: Arr[Fin[m], T]):
    for k in Fin[m]:
        if k == 0:
            y[0] = reduce_sum(a[q, 0] for q in Fin[n])
"""

SUM_WHERE_POSITIVE = """
@kernel
def f(a: Arr[Fin[n], Fin[m], T], b: Arr[Fin[m], T], y: Arr[Fin[m], T]):
    for k in Fin[m]:
        if b[k] > 0:
            y[k] = reduce_sum(a[q, k] for q in Fin[n])
"""

RUNNING = "s.running(k.y.q, keep='R')"
IN_PARTS = (
    "s.split(k.y.q, 2).running(k.y.q.outer, keep='R')"
    ".split_reduce(k.y.q.outer, parts=2)"
)

COPIED_ROW = """
@kernel
def f(a: Arr[Fin[n], Fin[m], Real], y: Arr[Fin[n], Real]):
    for i in Fin[n]:
        w = scratch((1,), dtype=np.float64)
        w[0] = 1.0
        for j in Fin[m]:
            w[0] = a[i, j]
        y[i] = w[0]
"""

CASES = [
    pytest.param(source, step, id=name)
    for name, source, step in (
        ("a guard on the outer loop (#783)", FIRST_ROUND, "s"),
        ("an else for the first round (#783)", ELSE_OF_THE_FIRST, "s"),
        ("a guard beside another loop (#783)", TWO_LOOPS_THEN_ONE, "s"),
        ("copies of a guarded sum (#783)", GUARD_ON_A_SUM, "s.batch('copy', 3)"),
        ("a triangular sum beside a guard (#784)", TRIANGLE_BESIDE_A_GUARD, "s"),
        ("a triangular sum after fuse (#784)", TRIANGLE, "s.fuse(k.i, k.q)"),
        ("two branches after fuse (#787)", TWO_BRANCHES, "s.fuse(k.i, k.k)"),
        ("running under a guard (#788)", GUARDED_SUM, RUNNING),
        ("running in parts under a guard (#788)", GUARDED_SUM, IN_PARTS),
        ("running under a guard on values (#788)", SUM_WHERE_POSITIVE, RUNNING),
        ("in parts under a guard on values (#788)", SUM_WHERE_POSITIVE, IN_PARTS),
        ("copies of a loop with scratch (#786)", COPIED_ROW, "s.batch('copy', 3)"),
    )
]


@pytest.mark.parametrize(("source", "step"), CASES)
def test_c(source: str, step: str) -> None:
    outcome = check(source, step)
    assert (outcome.kind, outcome.stopped) == ("agrees", 0), outcome.detail


@pytest.mark.parametrize(("source", "step"), CASES)
def test_opencl(source: str, step: str, queue) -> None:
    outcome = check(source, step, queue)
    assert (outcome.kind, outcome.stopped) == ("agrees", 0), outcome.detail


# {{{ the strips of tile_waterfall are kernels, or are refused by name (#780)

STRIPS = ".tile_waterfall('i', widths=(4, 2, 1))"

TRIANGULAR_SUM = """
@kernel
def f(y: Arr[Fin[n], Real]):
    for i in Fin[n]:
        y[i] = reduce_sum(1.0 for k in Fin[i])
"""

EVEN_ROUNDS = """
@kernel
def f(z: Arr[Fin[n], Real]):
    for i in Fin[n]:
        if i % 2 == 0:
            z[n - 1] += 0.5
"""

GROWING_LOOP = """
@kernel
def f(b: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in Fin[n]:
        for j in Fin[i + 1]:
            y[i] += b[j]
"""

GROWING_SUM = """
@kernel
def f(a: Arr[Fin[n], Real], b: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in Fin[n]:
        y[i] = reduce_sum(a[k] * b[i] for k in Fin[i + 1])
"""

FIRST_CELL = """
@kernel
def f(b: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in Fin[n]:
        y[i] = y[0] + b[i]
"""


@pytest.mark.parametrize(
    "source",
    [TRIANGULAR_SUM, EVEN_ROUNDS, GROWING_LOOP, GROWING_SUM, FIRST_CELL],
    ids=["sum to i", "even rounds", "loop to i", "products to i", "first cell"],
)
def test_strips(source: str) -> None:
    outcome = check(source, f"s{STRIPS}")
    assert (outcome.kind, outcome.stopped) == ("agrees", 0), outcome.detail


def test_strips_with_scratch_are_refused_by_name() -> None:
    outcome = check(COPIED_ROW, f"s{STRIPS}")
    assert outcome.kind == "refused"
    assert "w is declared inside a loop" in outcome.detail


# }}}


def test_a_folded_sum_that_another_statement_waits_for_is_refused() -> None:
    """``fold_symmetric`` accepted this kernel and loopy found a cycle (#786)."""
    outcome = check(
        """
@kernel
def f(B: Arr[Fin[n], Fin[n], Real], U: Arr[Fin[n], Fin[n], Real],
      Y: Arr[Fin[n], Fin[n], Real], Z: Arr[Fin[n], Fin[n], Real]):
    for i in Fin[n]:
        for j in Fin[n]:
            Y[i, j] = reduce_sum(B[j, s] * U[r, s] for r in Fin[n] for s in Fin[n])
        Z[i, i] = Y[i, 0]
""",
        "s.fold_symmetric('s', parity='even_odd')",
    )
    assert outcome.kind == "refused"
    assert "read by Z[i, i] = Y[i, 0]" in outcome.detail
