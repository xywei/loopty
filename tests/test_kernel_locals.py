"""Kernel allocations and sharing of scalar math in generated code."""

from __future__ import annotations

import numpy as np
import pytest
from lanky.ledger import Status
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel, scope
from loopty.backends.executor import emit_code
from loopty.ir.trace import TraceError
from loopty.math import cosh, sinh
from loopty.verify.oracle import IslOracle
from loopty.verify.typing import facts_for


@kernel
def scratch(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    work = Arr.zeros_like(x)
    pair = Arr.zeros((x.dom.size, 2))
    for i in x.dom:
        if i > 0:
            work[i] += x[i] * x[i]
    for j in y.dom:
        pair[j, 0] = work[j]
        y[j] = pair[j, 0] + pair[j, 1]


@kernel
def twice(x, y):
    work = Arr.zeros_like(x)
    scratch(x, work)
    scratch(work, y)


@pytest.mark.parametrize("function,power", [(scratch, 2), (twice, 4)])
def test_scratch_is_per_invocation_and_fresh_for_each_call(function, power):
    term = function.term
    assert term.param_names == ("x", "y")
    names = [name for name, _ in term.temporaries]
    assert len(set(names)) == len(names) == (2 if function is scratch else 5)
    assert {name + ".zeros" for name in names} <= {stmt.id for stmt in term.stmts}
    if function is twice:
        assert scope(twice).scratch[0].work != scope(twice).scratch[1].work
    run = Schedule(function).compiled()
    for n in (7, 4, 7):
        x = np.arange(1.0, n + 1.0)
        want = x**power
        want[0] = 0
        y = np.full_like(x, np.nan)
        function(x, y)
        np.testing.assert_array_equal(y, want)
        y.fill(np.nan)
        run(x=x, y=y)
        np.testing.assert_array_equal(y, want)


def test_local_bounds_and_scratch_dtype():
    @kernel
    def bad(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
        buf = Arr.zeros_like(x, dtype=np.float32)
        for i in y.dom:
            y[i] = buf[i + 1]

    assert dict(bad.term.temporaries)["buf"].dtype is np.float32
    assert not bad.term.temporaries_like
    (fact,) = [f for f in facts_for(bad.term) if ":read:buf[" in f.id]
    assert IslOracle().establish(fact).status is Status.REFUTED


def test_reject_allocating_per_iteration_and_data_dependent_size():
    @kernel
    def inner(y: Arr[Fin[n], Real]):  # noqa: F821
        for i in y.dom:
            a = Arr.zeros(1)
            y[i] = a[0]

    @kernel
    def data(y: Arr[Fin[n], Real]):  # noqa: F821
        a = Arr.zeros(y[0])
        y[0] = a[0]

    with pytest.raises(TraceError, match="outside loops"):
        _ = inner.term
    with pytest.raises(TraceError, match="dense argument extents"):
        _ = data.term


@kernel
def nodes(
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
    z: Arr[Fin[n], Real],  # noqa: F821
):
    for i in x.dom:
        node = sinh(x[i])
        weight = cosh(node)
        y[i] = node * weight
        z[i] = node + weight * weight


def test_reuse_repeated_math_across_statements_and_transforms():
    base = Schedule(nodes)
    for schedule in (base, base.split(nodes.i, 4), base.retarget("opencl")):
        code = emit_code(schedule)
        assert code.count("sinh(") == code.count("cosh(") == 1
    x = np.linspace(-0.5, 0.5, 7)
    y, z = np.empty_like(x), np.empty_like(x)
    base.split(nodes.i, 4).compiled()(x=x, y=y, z=z)
    value = np.sinh(x)
    np.testing.assert_allclose(y, value * np.cosh(value))
    np.testing.assert_allclose(z, value + np.cosh(value) ** 2)


def test_mutable_and_conditional_calls_are_left_in_place():
    @kernel
    def mutable(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
        for i in x.dom:
            y[i] = sinh(x[i])
            x[i] = sinh(x[i]) + 1.0
            y[i] += sinh(x[i])

    @kernel
    def guarded(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
        for i in x.dom:
            if i > 0:
                y[i] = sinh(x[i - 1]) * sinh(x[i - 1])

    for function in (mutable, guarded):
        assert "shared_call" not in emit_code(Schedule(function))
