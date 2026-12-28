from __future__ import annotations

import numpy as np
import pytest
from lanky.prelude import Fin, Real
from lanky.terms import Var, render

from loopty import Arr, Schedule, Sigma, Where, kernel, reduce_sum
from loopty.backends.executor import LoopyExecutor
from loopty.ir.interpret import interpret

i, j, n, m = (Var(name) for name in ("i", "j", "n", "m"))
TRIANGLE = Where[i : Fin[n], j : Fin[n], j < i]
RECT = Where[i : Fin[n], j : Fin[n], i >= 0]
INCLUSIVE = Sigma[i : Fin[n], Fin[i + 1]]


def run(body, target, **args):
    if target == "native":
        return body(**args)
    if target == "interpreter":
        return interpret(body.term, args)
    if target == "opencl":
        cl = pytest.importorskip("pyopencl")
        try:
            cl.create_some_context(interactive=False)
        except cl.Error:
            pytest.skip("no OpenCL device")
    schedule = Schedule(body, target=target)
    if args["L"].storage == "packed":
        schedule = schedule.pack(body.L)
    return LoopyExecutor().run(schedule, **args)


@kernel(non_polyhedral=True)
def gather(L: Arr[TRIANGLE, Real], p: Arr[Fin[m], np.int32], y: Arr[Fin[m], Real]):
    for k in y.dom:
        y[k] = reduce_sum(L[p[k], j] for j in L.dom[p[k]])


@kernel
def fill(L: Arr[TRIANGLE, Real], p: Arr[Fin[m], Fin[n]]):
    for k in p.dom:
        for j in L.dom[p[k]]:
            L[p[k], j] = 10 * k + j


@pytest.mark.parametrize("target", ["native", "interpreter", "c", "opencl"])
@pytest.mark.parametrize("storage", ["box", "packed"])
def test_indirect_selected_fibers(storage, target):
    L = Arr.from_cells(TRIANGLE, np.arange(1.0, 7), n=4, storage=storage)
    p = Arr.from_numpy(np.array([-1, 3, 1, 5, 0, 2], dtype=np.int32))
    y = Arr.from_numpy(np.full(6, -1.0))
    run(gather, target, L=L, p=p, y=y)
    assert y.numpy().tolist() == [0, 15, 1, 0, 0, 5]


@kernel
def rectangle(L: Arr[RECT, Real], p: Arr[Fin[m], np.int64], y: Arr[Fin[m], Real]):
    for k in y.dom:
        y[k] = reduce_sum(L[0, j] for j in L.dom[p[k]])


@kernel(non_polyhedral=True)
def access(L: Arr[TRIANGLE, Real], p: Arr[Fin[m], np.int32], y: Arr[Fin[m], Real]):
    for k in y.dom:
        y[k] = L[p[k], 1]


@pytest.mark.parametrize("target", ["native", "interpreter", "c"])
def test_fiber_membership_can_select_an_entire_rectangular_row(target):
    L = Arr.from_cells(RECT, np.ones(9), n=3)
    p = Arr.from_numpy(np.array([1, -2, 2**32 + 1, 0], dtype=np.int64))
    y = Arr.zeros(Fin[4])
    run(rectangle, target, L=L, p=p, y=y)
    assert y.numpy().tolist() == [3, 0, 0, 3]


@pytest.mark.parametrize("target", ["native", "c"])
@pytest.mark.parametrize("storage", ["box", "packed"])
def test_an_indirect_read_outside_the_logical_triangle_refuses(storage, target):
    L = Arr.from_cells(TRIANGLE, np.arange(1.0, 7), n=4, storage=storage)
    p = Arr.from_numpy(np.array([3, 1, 2], dtype=np.int32))
    y = Arr.from_numpy(np.full(3, -1.0))
    with pytest.raises(IndexError):
        run(access, target, L=L, p=p, y=y)
    assert y.numpy().tolist() == [5, -1, -1]


@kernel(non_polyhedral=True)
def different(L: Arr[TRIANGLE, Real], p: Arr[Fin[m], np.int32], y: Arr[Fin[m], Real]):
    for k in y.dom:
        y[k] = reduce_sum(L[p[0], j] for j in L.dom[p[k]])


def test_same_selected_row_is_proved_but_another_row_is_checked():
    from lanky.ledger import Status

    from loopty.verify.oracle import IslOracle
    from loopty.verify.typing import in_bounds_facts

    for body, proven in [(gather, True), (fill, True), (different, False)]:
        facts = [
            fact
            for fact in in_bounds_facts(body.term, body.__name__)
            if fact.statement.startswith("L[p[")
        ]
        assert len(facts) == 1
        fact = facts[0]
        if proven:
            established = IslOracle().establish(fact)
            assert established is not None and established.status is Status.DECIDED
            (part,) = established.term.lean_obligation().parts
            assert "p[k]" in render(part.term.guard)
            assert "nl_p_k" not in render(part.term)
            assert body.term.access_check_sizes == ()
        else:
            assert fact.term is None and fact.status is Status.ASSUMED
            assert body.term.access_check_sizes is None


@kernel(non_polyhedral=True)
def changed(L: Arr[TRIANGLE, Real], p: Arr[Fin[m], np.int32], y: Arr[Fin[m], Real]):
    for k in p.dom:
        for j in L.dom[p[k]]:
            p[k] = 1
            y[k] = L[p[k], j]


@pytest.mark.parametrize("target", ["native", "interpreter", "c"])
def test_source_row_is_taken_before_the_body_changes_its_selector(target):
    L = Arr.from_cells(TRIANGLE, np.arange(1.0, 7.0), n=4)
    p = Arr.from_numpy(np.array([3], dtype=np.int32))
    y = Arr.from_numpy(np.array([-1.0]))
    if target == "c":
        from loopty.backends.lower import LoweringError

        with pytest.raises(LoweringError, match="rewrites p"):
            Schedule(changed, target=target)
        assert changed.term.access_check_sizes is None
        return
    with pytest.raises(IndexError):
        run(changed, target, L=L, p=p, y=y)
    assert y.numpy().tolist() == [1.0]
    assert p.numpy().tolist() == [1]


@pytest.mark.parametrize("target", ["native", "interpreter", "c", "opencl"])
def test_repeated_row_writes_keep_their_source_order(target):
    L = Arr.zeros(TRIANGLE, n=4)
    p = Arr.from_numpy(np.array([3, 1, 3], dtype=np.int32))
    run(fill, target, L=L, p=p)
    assert L.cells().tolist() == [10.0, 0.0, 0.0, 20.0, 21.0, 22.0]


@kernel(non_polyhedral=True)
def unsigned(L: Arr[INCLUSIVE, Real], p: Arr[Fin[m], np.uint64], y: Arr[Fin[m], Real]):
    for k in y.dom:
        y[k] = reduce_sum(L[p[k], j] for j in L.dom[p[k]])


@kernel
def composed(L: Arr[RECT, Real], p: Arr[Fin[m], np.int64], y: Arr[Fin[m], Real]):
    rectangle(L, p, y)


@pytest.mark.parametrize("target", ["native", "interpreter", "c", "opencl"])
def test_large_unsigned_selector_preserves_empty_dependent_fibers(target):
    L = Arr.from_cells(INCLUSIVE, np.arange(1.0, 7.0), n=3)
    p = Arr.from_numpy(np.array([2, 2**32 + 1, 2**64 - 1, 0], dtype=np.uint64))
    y = Arr.zeros(Fin[4])
    run(unsigned, target, L=L, p=p, y=y)
    assert y.numpy().tolist() == [15, 0, 0, 1]


def test_composing_a_rectangular_fiber_preserves_its_selector_scope():
    L = Arr.from_cells(RECT, np.ones(9), n=3)
    p = Arr.from_numpy(np.array([2, 7], dtype=np.int64))
    y = Arr.zeros(Fin[2])
    run(composed, "c", L=L, p=p, y=y)
    assert y.numpy().tolist() == [3, 0]


@kernel
def selector_read(L: Arr[RECT, Real], p: Arr[Fin[m], np.int64], y: Arr[Fin[m], Real]):
    for k in y.dom:
        y[k] = reduce_sum(L[0, j] for j in L.dom[p[k + 1]])


@pytest.mark.parametrize("target", ["native", "interpreter", "c", "opencl"])
def test_the_selector_itself_is_read_before_an_empty_row(target):
    L = Arr.zeros(RECT, n=0)
    p = Arr.from_numpy(np.array([0], dtype=np.int64))
    y = Arr.zeros(Fin[1])
    with pytest.raises(IndexError):
        run(selector_read, target, L=L, p=p, y=y)


DIAGONAL = Where[i : Fin[n], j : Fin[n], j == i]


@kernel
def crossing(L: Arr[DIAGONAL, Real], p: Arr[Fin[n], Fin[n]], y: Arr[Fin[2 * n], Real]):
    for k in p.dom:
        for j in L.dom[p[k]]:
            y[k + j] = L[p[k], j] + k


def test_different_iterations_can_select_different_rows_of_one_expression():
    from lanky.ledger import Status

    from loopty.ir import flow
    from loopty.verify.oracle import IslOracle
    from loopty.verify.typing import write_disjointness_facts

    # k=0 selects j=1; k=1 selects j=0. Both write cell 1.
    (fact,) = write_disjointness_facts(crossing.term, "crossing")
    checked = IslOracle().establish(fact) if fact.term is not None else None
    assert checked is None or checked.status is not Status.DECIDED
    assert not flow.dependences(crossing.term).is_empty()

    from loopty.schedule import IllegalCast
    from loopty.verify.dataflow import stores

    assert "y" not in stores(crossing.term, "crossing").facts
    with pytest.raises(IllegalCast):
        Schedule(crossing, target="opencl").tag(crossing.k, "g.0")
    with pytest.raises(IllegalCast):
        Schedule(crossing).affine("{[k,j] -> [back,col]: back=-k and col=j}")
    for target in ["native", "c"]:
        L = Arr.from_cells(DIAGONAL, np.zeros(2), n=2)
        p = Arr.from_numpy(np.array([1, 0], dtype=np.int32))
        y = Arr.from_numpy(np.full(4, -1.0))
        run(crossing, target, L=L, p=p, y=y)
        assert y.numpy().tolist() == [-1.0, 1.0, -1.0, -1.0]
