"""Postconditions over the last source write in each logical cell."""

# ruff: noqa: F821 -- kernel annotations bind their index names
from __future__ import annotations

import numpy as np
from lanky.ledger import Status
from lanky.prelude import Int

from loopty import Arr, Fin, kernel
from loopty.executor import LoopyExecutor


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
    for k in (parity, repeated_instances):
        (post,) = (f for f in k.facts() if f.kind == "postcondition")
        (last,) = (f for f in k.facts() if f.kind == "last-writer")
        assert post.status is Status.DECIDED, post.provenance
        assert post.rests_on == (last.id,)
    for count in (0, 1, 5, 8):
        y = np.zeros(count, dtype=np.int64)
        LoopyExecutor().run(parity, y)
        np.testing.assert_array_equal(y, [i if i % 2 == 0 else 7 for i in range(count)])


def test_an_intermediate_read_never_acquires_the_written_arrays_final_value():
    from loopty.dataflow import decide_postcondition, stores

    term = read_an_earlier_value.term
    equations = stores(term, "historical").equations
    assert isinstance(decide_postcondition(term, equations), str)
    (post,) = (f for f in read_an_earlier_value.facts() if f.kind == "postcondition")
    assert post.status is Status.REFUTED


def test_a_collision_in_the_source_time_cannot_authorize_a_final_value():
    from dataclasses import replace

    from loopty.dataflow import _last_writes
    from test_dataflow import kernels

    term = kernels.twice.term
    a, b = term.stmts
    b = replace(b, order=a.order)
    assert _last_writes(replace(term, stmts=(a, b)), (a, b)) is None
