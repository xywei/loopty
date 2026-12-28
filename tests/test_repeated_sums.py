"""A sum a statement writes out more than once is computed once.

A Python temporary that holds a sum is written out at every use in the
statement's value, so ``u0 = where(hi, b0, where(lo, f0, a0 / m))`` used in a
square, the square in a selected value, and that value in a few outputs,
multiplied ten sums into hundreds. loopy realized each occurrence as a loop of
its own: building such a kernel took minutes and ran out of memory. Each
distinct sum is now assigned to a private temporary once per instance, where
C would evaluate it in the value: a sum read only in an arm of a select is
computed only where the arm is taken.
"""

from __future__ import annotations

import numpy as np
import pymbolic.primitives as prim
import pytest
from lanky.prelude import Int, Real

from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.backends.executor import LoopyExecutor
from loopty.backends.lower import _shared_sums, lower_generic, walk
from loopty.math import sqrt, where

pytest.importorskip("loopy")


@kernel
def blended(
    x: Arr[Fin[3], Fin[8], Fin[n], Real],  # noqa: F821
    w: Arr[Fin[8], Real],  # noqa: F821
    e: Arr[Fin[2], Fin[8], Real],  # noqa: F821
    s: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[3], Fin[n], Real],  # noqa: F821
):
    """Ten sums, each read through Python temporaries many times over."""
    for c, i in y.dom:
        a0 = reduce_sum(x[0, k, i] * w[k] for k in w.dom)
        a1 = reduce_sum(x[1, k, i] * w[k] for k in w.dom)
        a2 = reduce_sum(x[2, k, i] * w[k] for k in w.dom)
        b0 = reduce_sum(x[0, k, i] * e[0, k] for k in w.dom)
        b1 = reduce_sum(x[1, k, i] * e[0, k] for k in w.dom)
        b2 = reduce_sum(x[2, k, i] * e[0, k] for k in w.dom)
        f0 = reduce_sum(x[0, k, i] * e[1, k] for k in w.dom)
        f1 = reduce_sum(x[1, k, i] * e[1, k] for k in w.dom)
        f2 = reduce_sum(x[2, k, i] * e[1, k] for k in w.dom)
        m = 1.0 + reduce_sum(w[k] * x[0, k, i] * x[0, k, i] for k in w.dom)
        hi = s[i] > 0.5
        lo = s[i] < -0.5
        u0 = where(hi, b0, where(lo, f0, a0 / m))
        u1 = where(hi, b1, where(lo, f1, a1 / m))
        u2 = where(hi, b2, where(lo, f2, a2 / m))
        r = u0 * u0 + u1 * u1 + u2 * u2
        q = where(hi, r + s[i], where(lo, r - s[i], 2.0 * r))
        z = sqrt(q * q + 1.0)
        y[c, i] = where(c == 0, z + abs(q), where(c == 1, z - r, q))


@kernel
def twice(x: Arr[Fin[n], Fin[m], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    """One sum, read twice."""
    for i in y.dom:
        s = reduce_sum(x[i, j] for j in x.dom[i])
        y[i] = s * s + s


@kernel
def once(x: Arr[Fin[n], Fin[m], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    """One sum, read once."""
    for i in y.dom:
        y[i] = 2.0 * reduce_sum(x[i, j] for j in x.dom[i])


@kernel
def two_precisions(
    x: Arr[Fin[n], Fin[m], np.float32],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    """Two sums alike but for a literal's type: one in single precision."""
    for i in y.dom:
        s = reduce_sum(x[i, j] for j in x.dom[i])
        single = reduce_sum(x[i, j] * 3.0 for j in x.dom[i])
        double = reduce_sum(x[i, j] * np.float64(3.0) for j in x.dom[i])
        y[i] = s * s + single + double


@kernel(non_polyhedral=True)
def beside_a_neighbour(
    u: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    nbr: Arr[Fin[n], Int],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    """A sum read twice, and the sum of a neighbour's row where there is one."""
    for a in y.dom:
        s = reduce_sum(u[a, j] for j in u.dom[a])
        if nbr[a] >= 0:
            t = reduce_sum(u[nbr[a], j] for j in u.dom[a])
        else:
            t = 0.0
        y[a] = s * s + t


@kernel
def chosen_by_a_sum(x: Arr[Fin[n], Fin[m], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    """A sum read only where another sum is positive."""
    for i in y.dom:
        s = reduce_sum(x[i, j] for j in x.dom[i])
        t = reduce_sum(x[i, j] * x[i, j] for j in x.dom[i])
        y[i] = where(s > 0.0, t, 0.0) + s


@kernel
def apart(
    x: Arr[Fin[8], Fin[8], Real],
    y: Arr[Fin[8], Real],
    z: Arr[Fin[8], Real],
):
    """A statement in a loop of its own, beside one that reads its sum twice."""
    for i in y.dom:
        y[i] = x[i, 0]
    for k in z.dom:
        t = reduce_sum(x[k, j] for j in x.dom[k])
        z[k] = t * t


def _sums_in(expression) -> int:
    from loopy.symbolic import Reduction

    return sum(isinstance(node, Reduction) for node in walk(expression))


def _instructions(kern):
    """The lowering, the statement's instruction, and its sums' instructions."""
    lowering = lower_generic(kern.term)
    insns = lowering.kernel.default_entrypoint.instructions
    stmt = kern.term.stmts[-1]
    statement = next(insn for insn in insns if insn.id == lowering.insn_ids[stmt.id])
    held = [insn for insn in insns if insn.id in lowering.sum_statements]
    return lowering, statement, held


def test_each_distinct_sum_is_one_instruction() -> None:
    from loopty.backends.lower import reductions_of

    (stmt,) = blended.term.stmts
    occurrences = reductions_of(stmt.expr)
    assert len(occurrences) > 400
    lowering, statement, held = _instructions(blended)
    assert _sums_in(statement.expression) == 0
    assert len(held) == 10
    assert all(_sums_in(insn.expression) == 1 for insn in held)
    assert statement.depends_on >= {insn.id for insn in held}
    assert set(lowering.sum_statements.values()) == {stmt.id}
    # Each sum is computed where the selects on s[i] choose it, for every
    # output c: three under s[i] > 0.5, three under s[i] < -0.5 alone, four
    # under neither.
    for insn in held:
        (condition,) = insn.predicates
        read = {
            node.name for node in walk(condition) if isinstance(node, prim.Variable)
        }
        assert read == {"s", "i"}, condition


def test_a_sum_read_once_is_lowered_as_before() -> None:
    lowering = lower_generic(once.term)
    insns = lowering.kernel.default_entrypoint.instructions
    assert len(insns) == 1 and _sums_in(insns[0].expression) == 1
    assert not lowering.sum_statements


def _blended_arrays() -> dict:
    rng = np.random.default_rng(5)
    count = 9
    s = rng.uniform(-1.5, 1.5, count)
    s[0], s[1], s[2] = 1.2, -1.3, 0.1
    return {
        "x": rng.normal(size=(3, 8, count)),
        "w": rng.uniform(0.5, 1.5, 8),
        "e": rng.normal(size=(2, 8)),
        "s": s,
        "y": np.zeros((3, count)),
    }


def _twice_arrays() -> dict:
    rng = np.random.default_rng(2)
    return {"x": rng.normal(size=(6, 5)), "y": np.zeros(6)}


def _precision_arrays() -> dict:
    rng = np.random.default_rng(3)
    return {
        "x": rng.uniform(0.1, 1.0, size=(6, 50)).astype(np.float32),
        "y": np.zeros(6),
    }


def _neighbour_arrays() -> dict:
    rng = np.random.default_rng(7)
    return {
        "u": rng.normal(size=(5, 4)),
        "nbr": np.array([2, -1, 0, -1, 4], dtype=np.int64),
        "y": np.zeros(5),
    }


def _chosen_arrays() -> dict:
    x = np.array([[1.0, 2.0, -0.5], [-1.0, -2.0, 0.5], [0.25, 0.5, 0.125]])
    return {"x": x, "y": np.zeros(3)}


RUNS = {
    "blended": (blended, _blended_arrays),
    "twice": (twice, _twice_arrays),
    "two_precisions": (two_precisions, _precision_arrays),
    "beside_a_neighbour": (beside_a_neighbour, _neighbour_arrays),
    "chosen_by_a_sum": (chosen_by_a_sum, _chosen_arrays),
}


@pytest.mark.parametrize("name", sorted(RUNS))
def test_the_compiled_run_agrees_with_the_native_one(name) -> None:
    kern, make = RUNS[name]
    native = make()
    kern(**native)
    compiled = make()
    LoopyExecutor().run(kern, **compiled)
    for array, value in native.items():
        np.testing.assert_allclose(compiled[array], value, rtol=1e-13, atol=0)
    # A host build may fuse a multiply and an add, which rounds a single
    # precision sum at its own precision.
    rtol = 1e-6 if kern is two_precisions else 1e-12
    call = Schedule(kern).with_host_isa().compiled()
    again = make()
    call(**again)
    for array, value in native.items():
        np.testing.assert_allclose(again[array], value, rtol=rtol, atol=1e-300)


class _Names:
    """What :func:`_shared_sums` asks of the lowering: fresh names."""

    def __init__(self) -> None:
        self.shared_sums: set[str] = set()

    def fresh_argument(self, name: str) -> str:
        return name


def test_sums_that_differ_in_a_literals_type_are_two_sums() -> None:
    from loopy.symbolic import Reduction

    x, j = prim.Variable("x"), prim.Variable("j")
    single = Reduction("sum", ("j",), x[j] * np.float32(3.0))
    double = Reduction("sum", ("j",), x[j] * np.float64(3.0))
    plain = Reduction("sum", ("j",), x[j])
    # pymbolic finds the two equal, as it finds 3.0 == np.float32(3.0).
    assert single == double
    # Two sums alike but for a literal's type are no sum written twice.
    assert _shared_sums(single + double, "sum", _Names()) == ([], single + double)
    sums, value = _shared_sums(plain * plain + single + double, "sum", _Names())
    assert [name for name, _sum, _where in sums] == ["sum_0", "sum_1", "sum_2"]
    held = [held for _name, held, _where in sums]
    assert held[0] is plain and held[1] is single and held[2] is double
    assert value == prim.Variable("sum_0") * prim.Variable("sum_0") + prim.Variable(
        "sum_1"
    ) + prim.Variable("sum_2")


def test_two_sums_alike_but_for_a_literals_type_keep_their_types() -> None:
    from loopty.ir.operations import ScalarLiteral

    _lowering, _statement, held = _instructions(two_precisions)
    assert len(held) == 3
    dtypes = set()
    for insn in held:
        for node in walk(insn.expression):
            if isinstance(node, ScalarLiteral):
                dtypes.add(node.type.numpy_dtype)
            elif isinstance(node, np.floating):
                dtypes.add(node.dtype)
    assert {np.dtype(np.float32), np.dtype(np.float64)} <= dtypes


def test_a_sum_in_an_arm_is_computed_where_the_arm_is_taken() -> None:
    # nbr[a] is -1 where there is no neighbour, and u[-1, j] is no cell of u:
    # natively, interpreted, and compiled as ?:, that read is never made. The
    # statement is one, y[a] = s * s + (t if nbr[a] >= 0 else 0.0): the
    # neighbour's sum is computed under nbr[a] >= 0, and s everywhere.
    (stmt,) = beside_a_neighbour.term.stmts
    assert stmt.guard is None
    _lowering, _statement, held = _instructions(beside_a_neighbour)
    assert len(held) == 2
    by_read = {
        "nbr" in {node.name for node in walk(insn.expression)
                  if isinstance(node, prim.Variable)}: insn
        for insn in held
    }
    assert not by_read[False].predicates
    (condition,) = by_read[True].predicates
    assert "nbr" in {
        node.name for node in walk(condition) if isinstance(node, prim.Variable)
    }


def test_a_sum_chosen_by_a_sum_stays_in_the_statement() -> None:
    # t is read where s > 0: computed on its own it would have to wait for s,
    # and the two share their loop.
    lowering, statement, held = _instructions(chosen_by_a_sum)
    assert not held and not lowering.sum_statements
    assert _sums_in(statement.expression) >= 3


def test_a_message_names_the_statement_a_sum_is_computed_for(plain_opencl) -> None:
    from loopty.ir.handles import scope

    names = scope(apart)
    schedule = Schedule(apart, target="opencl").tag({names.i: "g.0"})
    ok, said = schedule.buildable
    assert not ok
    assert "runs in no loop on g.0" in said, said
    assert "the statement " in said, said
    assert "ragged row" not in said and "S1_sum" not in said, said
