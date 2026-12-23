"""Intermediate contracts visit precisely the declared points of domain arrays."""

from __future__ import annotations

import numpy as np
import pytest
from lanky.prelude import Fin, Int, Nat
from lanky.terms import Var, render

from loopty import Arr, Sigma, Where, kernel, program
from loopty.backends.executor import LoopyExecutor

i, j, n = Var("i"), Var("j"), Var("n")
TRIANGLE = Where[i : Fin[n], j : Fin[n], j < i]
SIMPLEX = Sigma[i : Fin[n], Fin[i]]
PIECES = Fin[n] + Fin[2]


@kernel
def fill_triangle(k: Int, a: Arr[TRIANGLE, Fin[3]]):
    for i in a.dom:
        for j in a.dom[i]:
            a[i, j] = k


@kernel
def copy_triangle(a: Arr[SIMPLEX, Fin[3]], y: Arr[SIMPLEX, Int]):
    for i in a.dom:
        for j in a.dom[i]:
            y[i, j] = a[i, j]


@program
def triangle(k, a, y):
    fill_triangle(k, a)
    copy_triangle(a, y)


@kernel
def known_zero(a: Arr[TRIANGLE, Fin[3]]) -> all(
    a[i, j] == 0 for i in Fin[n] for j in Fin[n] if j < i  # noqa: F821
):
    for i in a.dom:
        for j in a.dom[i]:
            a[i, j] = 0


@program
def decided_triangle(a, y):
    known_zero(a)
    copy_triangle(a, y)


@kernel
def fill_piece(k: Int, a: Arr[PIECES, Nat]):
    for i in a.dom[1]:
        a[1, i] = k


@kernel
def copy_union(a: Arr[PIECES, Nat], y: Arr[PIECES, Int]):
    for p in a.dom:
        for i in a.dom[p]:
            y[p, i] = a[p, i]


@program
def union(k, a, y):
    fill_piece(k, a)
    copy_union(a, y)


@pytest.mark.parametrize("storage", ["box", "packed"])
def test_where_and_sigma_skip_padding_and_preserve_writes(storage):
    requirement, = triangle.term.requirements
    assert requirement.flag and "a[" in render(requirement.claim)
    for value in (2, 4):
        a = Arr.zeros(TRIANGLE, dtype=np.int64, n=4, storage=storage)
        y = Arr.zeros(SIMPLEX, dtype=np.int64, n=4, storage=storage)
        if storage == "box":
            a.numpy().fill(19)
            for row in range(4):
                for column in range(row):
                    a[row, column] = 0
        if value == 2:
            LoopyExecutor().run(triangle, k=value, a=a, y=y)
            np.testing.assert_array_equal(y.cells(), np.full(6, 2))
        else:
            with pytest.raises(ValueError, match="stops before copy_triangle"):
                LoopyExecutor().run(triangle, k=value, a=a, y=y)
            np.testing.assert_array_equal(a.cells(), np.full(6, 4))
            np.testing.assert_array_equal(y.cells(), np.zeros(6))


def test_a_guarded_producer_claim_can_decide_a_domain_element_requirement():
    requirement, = decided_triangle.term.requirements
    assert requirement.decided and requirement.flag is None, requirement.reason
    assert any("known_zero" in h.source for h in requirement.used)


def test_union_checks_every_piece_including_the_later_written_piece():
    req, = union.term.requirements
    assert req.flag and "a[0," in render(req.claim) and "a[1," in render(req.claim)
    a = Arr.from_cells(PIECES, [5, 6, 7, 8, 9], dtype=np.int64, n=3)
    y = Arr.zeros(PIECES, dtype=np.int64, n=3)
    LoopyExecutor().run(union, k=3, a=a, y=y)
    np.testing.assert_array_equal(y.cells(), [5, 6, 7, 3, 3])
    y.numpy().fill(0)
    with pytest.raises(ValueError, match="stops before copy_union"):
        LoopyExecutor().run(union, k=-1, a=a, y=y)
    np.testing.assert_array_equal(a.cells(), [5, 6, 7, -1, -1])
    np.testing.assert_array_equal(y.cells(), [0] * 5)

def test_an_empty_triangle_has_no_obligations_about_box_padding():
    a = Arr.zeros(TRIANGLE, dtype=np.int64, n=1)
    y = Arr.zeros(SIMPLEX, dtype=np.int64, n=1)
    a.numpy().fill(101)
    LoopyExecutor().run(triangle, k=3, a=a, y=y)
    assert not a.cells().size and not y.cells().size


def test_native_check_and_compiled_check_stop_in_the_same_state():
    for execute in ("native", "compiled"):
        a = Arr.zeros(TRIANGLE, dtype=np.int64, n=3)
        y = Arr.zeros(SIMPLEX, dtype=np.int64, n=3)
        with pytest.raises(ValueError):
            if execute == "native":
                triangle(4, a, y)
            else:
                LoopyExecutor().run(triangle, k=4, a=a, y=y)
        np.testing.assert_array_equal(a.cells(), [4, 4, 4])
        np.testing.assert_array_equal(y.cells(), [0, 0, 0])
