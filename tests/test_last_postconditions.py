"""Postconditions over the last source write in each logical cell."""

# ruff: noqa: F821 -- kernel annotations bind their index names
from __future__ import annotations

import numpy as np
from lanky.ledger import Status
from lanky.prelude import Int, Nat

from loopty import Arr, Fin, kernel
from loopty.backends.executor import LoopyExecutor


@kernel
def parity(y: Arr[Fin[n], Int]) -> all(y[i] == 7 for i in Fin[n] if i % 2 == 1) & all(
    y[i] == i for i in Fin[n] if i % 2 == 0
):
    for i in y.dom:
        y[i] = 7
    for i in y.dom:
        if i % 2 == 0:
            y[i] = i


@kernel
def repeated_instances(y: Arr[Fin[4], Int]) -> all(y[i] == 3 for i in Fin[4]):
    for i in y.dom:
        for j in y.dom:
            y[i] = j


@kernel
def copy_to_even_cells(
    x: Arr[Fin[n], Int], y: Arr[Fin[2 * n], Int]
) -> all(y[2 * i] == x[i] for i in Fin[n]):
    for i in y.dom:
        y[i] = 0
    for i in x.dom:
        y[2 * i] = x[i]


@kernel(non_polyhedral=True)
def final_nonempty_row(
    counts: Arr[Fin[n], Nat], row: Arr[Fin[1], Int], y: Arr[Fin[n], Int]
) -> all(y[i] == 2 for i in Fin[n]):
    for i in counts.dom:
        for j in Fin[counts[i]]:
            row[0] = i
    for i in y.dom:
        y[i] = 1
    for i in y.dom:
        y[i] = 2


@kernel
def read_an_earlier_value(y: Arr[Fin[n], Int], z: Arr[Fin[n], Int]) -> all(
    z[i] == 2 for i in Fin[n]
):
    for i in y.dom:
        y[i] = 1
    for i in y.dom:
        z[i] = y[i]
    for i in y.dom:
        y[i] = 2


def test_piecewise_and_repeated_instances_select_the_actual_source_order():
    for k in (parity, repeated_instances, copy_to_even_cells):
        (post,) = (f for f in k.facts() if f.kind == "postcondition")
        (last,) = (f for f in k.facts() if f.kind == "last-writer")
        assert post.status is Status.DECIDED, post.provenance
        assert post.rests_on == (last.id,)
    for count in (0, 1, 5, 8):
        y = np.zeros(count, dtype=np.int64)
        LoopyExecutor().run(parity, y)
        np.testing.assert_array_equal(y, [i if i % 2 == 0 else 7 for i in range(count)])
        x = np.arange(count, dtype=np.int64) + 7
        y = np.full(2 * count, -1, dtype=np.int64)
        LoopyExecutor().run(copy_to_even_cells, x, y)
        np.testing.assert_array_equal(y[::2], x)
        np.testing.assert_array_equal(y[1::2], np.zeros_like(x))


def test_an_intermediate_read_never_acquires_the_written_arrays_final_value():
    from loopty.verify.dataflow import decide_postcondition, stores

    term = read_an_earlier_value.term
    equations = stores(term, "historical").equations
    assert isinstance(decide_postcondition(term, equations), str)
    (post,) = (f for f in read_an_earlier_value.facts() if f.kind == "postcondition")
    assert post.status is Status.REFUTED


def test_a_collision_in_the_source_time_cannot_authorize_a_final_value():
    from dataclasses import replace

    from loopty.verify.dataflow import _last_writes
    from test_dataflow import kernels

    term = kernels.twice.term
    a, b = term.stmts
    b = replace(b, order=a.order)
    assert _last_writes(replace(term, stmts=(a, b)), (a, b)) is None


def test_a_row_bound_can_change_between_two_writers_of_the_same_cell():
    from loopty.verify.dataflow import stores

    flow = stores(final_nonempty_row.term, "final_nonempty_row")
    assert set(flow.facts) == {"y"}
    assert all("row" not in eq.mentions for eq in flow.equations)
    (post,) = (f for f in final_nonempty_row.facts() if f.kind == "postcondition")
    assert post.status is Status.DECIDED
    for counts, expected in [([2, 0], 0), ([0, 2], 1), ([0, 0], -1)]:
        row = np.array([-1], dtype=np.int64)
        y = np.zeros(2, dtype=np.int64)
        LoopyExecutor().run(
            final_nonempty_row, np.array(counts, dtype=np.int64), row, y
        )
        assert row[0] == expected
        np.testing.assert_array_equal(y, [2, 2])
