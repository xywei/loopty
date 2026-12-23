"""Independent equality checks for reads within one active statement."""

from __future__ import annotations

from lanky.prelude import Real
from lanky.terms import Var

from loopty import Arr, Fin, kernel
from loopty.verify.read_equivalence import compare_reads


@kernel
def diagonal(
    a: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        for j in y.dom[i]:
            if i == j:
                y[i, j] = a[i] + a[j]


@kernel
def square(
    a: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        for j in y.dom[i]:
            y[i, j] = a[i] + a[j]


def test_diagonal_equality_cannot_escape_to_the_full_square():
    term = diagonal.term
    (stmt,) = term.stmts
    a, b = stmt.expr.children
    assert compare_reads(term, stmt, a, b).equal
    assert not compare_reads(square.term, stmt, a, b).equal
    result = compare_reads(square.term, square.term.stmts[0], a, b)
    assert not result.equal
    instance = result.witness
    assert 0 <= instance["i"] < instance["n"]
    assert 0 <= instance["j"] < instance["n"]
    assert instance["i"] != instance["j"]


def test_refuse_widened_or_unsafe_accesses():
    term = square.term
    (stmt,) = term.stmts
    i, j, a = Var("i"), Var("j"), Var("a")
    for read in (a[i * j], a[a[i]], a[Var("k")], a[i + 1], Var("y")[i, j], a[i, j]):
        result = compare_reads(term, stmt, read, read)
        assert not result.equal and result.witness is None and result.reason
    assert not compare_reads(term, stmt, a[i], Var("x")[i]).equal
    assert compare_reads(term, stmt, a[i], a[(i + j) - j]).equal


@kernel
def data_guard(
    a: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        if a[i] > 0.0:
            y[i] = a[i]


def test_runtime_only_guard_does_not_supply_a_scope():
    term = data_guard.term
    (stmt,) = term.stmts
    assert stmt.unnarrowed
    result = compare_reads(term, stmt, stmt.expr, stmt.expr)
    assert not result.equal and result.witness is None
