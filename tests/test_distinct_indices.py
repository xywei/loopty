"""Injectivity facts for finite arrays used for scatter indices."""

from __future__ import annotations

import numpy as np
import pytest
from lanky.ledger import Status
from lanky.prelude import Int, Nat

from loopty import Arr, Distinct, Fin, Schedule, TraceError, kernel, program
from loopty.backends.executor import LoopyExecutor


@kernel
def scatter(p: Arr[Fin[n], Distinct[Fin[n]]], x: Arr[Fin[n], Int], y: Arr[Fin[n], Int]):  # noqa: F821
    for i in x.dom:
        y[p[i]] = x[i]


@kernel
def update(p: Arr[Fin[n], Distinct[Fin[n]]], x: Arr[Fin[n], Int], y: Arr[Fin[n], Int]):  # noqa: F821
    for i in x.dom:
        y[p[i]] += x[i]


@pytest.mark.parametrize("kern", [scatter, update])
def test_parallel_permutation_scatter_is_disjoint_by_type(kern, plain_opencl):
    (fact,) = [row for row in kern.facts() if row.kind == "disjoint-writes"]
    assert fact.status is Status.DECIDED and fact.decided_by == "type"
    assert fact.provenance["distinct_indices"] == ("p",)
    p = np.array([2, 0, 3, 1])
    x = np.array([3, 5, 7, 13])
    y = np.ones(4, dtype=np.int64)
    kern(p, x, y)
    expected = np.array([5, 13, 3, 7]) + (kern is update)
    np.testing.assert_array_equal(y, expected)
    out = LoopyExecutor().run(kern, p=p, x=x, y=np.ones_like(y))
    np.testing.assert_array_equal(out["y"], expected)
    schedule = Schedule(kern, target="opencl").tag(kern.i, "g.0")
    assert schedule.buildable == (True, "")
    assert not schedule.atomics


@pytest.mark.parametrize("mode", ["native", "compiled"])
@pytest.mark.parametrize("p", [[2, 0, 2], [-1, 0, 2]])
def test_entry_rejects_duplicate_and_out_of_range_indices(mode, p):
    y = np.full(3, -1)
    args = dict(p=np.array(p), x=np.arange(3), y=y)
    with pytest.raises(ValueError, match="more than one cell|0 <= v < 3"):
        scatter(**args) if mode == "native" else LoopyExecutor().run(scatter, **args)
    np.testing.assert_array_equal(y, [-1, -1, -1])


@kernel
def mixed(p: Arr[Fin[n], Distinct[Fin[n]]], y: Arr[Fin[n], Int]):  # noqa: F821
    for i in p.dom:
        y[p[i]] = i
        y[i] = y[i] + 1


@kernel
def edited(p: Arr[Fin[n], Distinct[Fin[n]]], y: Arr[Fin[n], Int]):  # noqa: F821
    for i in p.dom:
        p[i] = 0
    for j in p.dom:
        y[p[j]] = j


def test_distinctness_does_not_equate_a_permutation_with_the_identity():
    from loopty.ir.flow import dependences

    assert not dependences(mixed.term).is_empty()
    assert not edited.term.distinct_inputs
    (row,) = [f for f in edited.facts() if f.kind == "disjoint-writes" and
              f.provenance["array"] == "y"]
    assert row.status is Status.REFUTED


def test_type_draws_give_distinct_indices_and_tolerate_zero_length():
    from loopty.verify.faithful import sample_arguments

    rng = np.random.default_rng(123)
    for _ in range(3):
        inputs, sizes = sample_arguments(scatter.term, rng)
        assert sorted(inputs["p"].numpy()) == list(range(sizes["n"]))
    y = np.empty(0, np.int64)
    scatter(p=np.empty(0, np.int64), x=np.empty(0, np.int64), y=y)
    assert not y.size


@pytest.mark.parametrize("kern", [scatter, update])
def test_hardware_scatter_needs_no_atomic(kern):
    cl = pytest.importorskip("pyopencl")
    try:
        if not any(platform.get_devices() for platform in cl.get_platforms()):
            pytest.skip("no OpenCL device")
    except cl.LogicError:
        pytest.skip("no OpenCL device")
    p = np.array([2, 0, 3, 1])
    x = np.array([3, 5, 7, 13])
    schedule = Schedule(kern, target="opencl").tag(kern.i, "g.0")
    result = LoopyExecutor(target="opencl").run(schedule, p=p, x=x, y=np.ones_like(x))
    expected = np.array([5, 13, 3, 7]) + (kern is update)
    np.testing.assert_array_equal(result["y"], expected)


def test_inlined_and_composed_calls_keep_the_checked_distinct_input():
    @kernel
    def outer(
        p: Arr[Fin[n], Distinct[Fin[n]]],  # noqa: F821
        x: Arr[Fin[n], Int], y: Arr[Fin[n], Int],  # noqa: F821
    ):
        scatter(p, x, y)

    @program
    def composed(p, x, y):
        scatter(p, x, y)

    for kern in (outer, composed):
        assert kern.term.distinct_inputs == frozenset({"p"})
        args = dict(p=np.array([1, 0]), x=np.arange(2), y=np.zeros(2, np.int64))
        np.testing.assert_array_equal(LoopyExecutor().run(kern, **args)["y"], [1, 0])
        args["p"][:] = 0
        with pytest.raises(ValueError, match="more than one cell"):
            LoopyExecutor().run(kern, **args)

    @kernel
    def unverified(p: Arr[Fin[n], Fin[n]], x: Arr[Fin[n], Int], y: Arr[Fin[n], Int]):  # noqa: F821
        scatter(p, x, y)

    with pytest.raises(TraceError, match="requires distinct indices"):
        unverified.trace()


def test_a_ragged_mapping_is_injective_across_rows():
    @kernel
    def ragged(
        cnt: Arr[Fin[n], Nat], p: Arr[Fin[n], Fin[cnt], Distinct[Fin[m]]],  # noqa: F821
        y: Arr[Fin[m], Int],  # noqa: F821
    ):
        for i in p.dom:
            for j in p.dom[i]:
                y[p[i, j]] = j

    (fact,) = [f for f in ragged.facts() if f.kind == "disjoint-writes"]
    assert fact.status is Status.DECIDED and fact.decided_by == "type"
    cnt = np.array([1, 2])
    with pytest.raises(ValueError, match="more than one cell"):
        ragged(cnt=cnt, p=Arr.ragged(cnt, [2, 1, 2]), y=np.zeros(3, np.int64))
    out = LoopyExecutor().run(
        ragged, cnt=cnt, p=Arr.ragged(cnt, [2, 0, 1]), y=np.zeros(3, np.int64)
    )
    np.testing.assert_array_equal(out["y"], [0, 1, 0])
