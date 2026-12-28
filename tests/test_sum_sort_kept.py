# ruff: noqa: F821
"""A sum written out as steps still adds in the sort ``dtype=`` names (#767)."""

from __future__ import annotations

import numpy as np
import pytest

from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.ir.compose import rename_expr
from loopty.ir.interpret import interpret
from loopty.ir.term import Reduction


@kernel
def rows(A: Arr[Fin[n], Fin[m], np.float32], y: Arr[Fin[n], np.float32]):
    for i in y.dom:
        y[i] = reduce_sum((A[i, j] for j in A.dom[i]), dtype=np.float64)


@kernel
def onto(A: Arr[Fin[n], Fin[m], np.float32], y: Arr[Fin[n], np.float32]):
    for i in y.dom:
        y[i] += reduce_sum((A[i, j] for j in A.dom[i]), dtype=np.float64)


@kernel
def started(A: Arr[Fin[n], Fin[m], np.float32], y: Arr[Fin[n], np.float32]):
    for i in y.dom:
        y[i] = 2.0 + reduce_sum((A[i, j] for j in A.dom[i]), dtype=np.float64)


@kernel
def amid(A: Arr[Fin[n], Fin[m], np.float32], y: Arr[Fin[n], np.float32]):
    b: Arr[Fin[n], np.float32]
    for i in y.dom:
        b[i] = y[i] + 1.0
        y[i] = reduce_sum((A[i, j] * b[i] for j in A.dom[i]), dtype=np.float64)
        y[i] += b[i]


@kernel
def planes(
    A: Arr[Fin[n], Fin[m], np.float32],
    y: Arr[Fin[n], np.float32],
):
    for i in y.dom:
        y[i] = reduce_sum(
            (A[i, j] * A[i, k] for j in A.dom[i] for k in A.dom[i]), dtype=np.float64
        )


@kernel
def plain(A: Arr[Fin[n], Fin[m], np.float32], y: Arr[Fin[n], np.float32]):
    for i in y.dom:
        y[i] = reduce_sum((A[i, j] for j in A.dom[i]), dtype=np.float32)


#: Adds up to 2 in double precision, and row by row to 0 in single precision.
A = np.array([[1e8, 1.0, 1.0, -1e8], [1.0, 1e8, 1.0, -1e8]], dtype=np.float32)


def results(schedule: Schedule) -> list[np.ndarray]:
    out = []
    for run in (
        lambda **data: interpret(schedule.term, data),
        schedule.compiled(),
    ):
        y = np.zeros(2, np.float32)
        run(A=A.copy(), y=y)
        out.append(y)
    return out


@pytest.mark.parametrize("fn", [rows, onto, started, amid])
def test_the_steps_add_in_the_sort_of_the_sum(fn) -> None:
    whole = Schedule(fn, target="c")
    out = whole.expand_reduction(fn.y.writes[0])
    assert dict(out.term.temporaries)["y_sum"].dtype is np.float64
    assert out._reductions == {}
    expected = results(whole)[1]
    for got in results(out):
        np.testing.assert_array_equal(got, expected)


def test_a_sum_expanded_in_part_keeps_its_sort_in_both_parts() -> None:
    whole = Schedule(planes, target="c")
    out = whole.expand_reduction(planes.y, over=planes.y.j)
    def _kids(node):
        raw = getattr(node, "children", ())
        return raw() if callable(raw) else raw

    (inner,) = (
        part
        for stmt in out.term.stmts
        for part in _kids(stmt.expr)
        if isinstance(part, Reduction)
    )
    assert inner.dtype is np.float64
    assert dict(out.term.temporaries)["y_sum"].dtype is np.float64
    for got in results(out):
        np.testing.assert_array_equal(got, [4.0, 4.0])


def test_a_sum_in_the_sort_of_its_output_needs_no_array() -> None:
    out = Schedule(plain, target="c").expand_reduction(plain.y)
    assert not out.term.temporaries
    np.testing.assert_array_equal(results(out)[1], [0.0, 0.0])


def test_renamed_loops_keep_the_sort_of_the_sum() -> None:
    (stmt,) = rows.trace().stmts
    assert rename_expr(stmt.expr, {"j": "k"}, {}).dtype is np.float64
