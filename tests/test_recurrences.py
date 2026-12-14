"""Scalar formulas and updates carried by ordinary statement loops."""

from __future__ import annotations

import numpy as np
import pytest
from lanky.prelude import Real

from loopty import Arr, Fin, IllegalCast, Schedule, kernel
from loopty.executor import emit_code
from loopty.trace import TraceError


@kernel
def root(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    for i in y.dom:
        y[i] = 1.0
        for step in Fin.loop(6):
            y[i] = 0.5 * (y[i] + x[i] / y[i])


@kernel
def horner(
    x: Arr[Fin[n], Real],  # noqa: F821
    a: Arr[Fin[m], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = 0.0
        for k in Fin.loop(a.dom.size):
            y[i] = y[i] * x[i] + a[k]


def test_newton_carries_state_across_steps_only():
    assert len(root.term.stmts) == 2
    base = Schedule(root)
    assert emit_code(base).count("x[i]") == 1
    with pytest.raises(IllegalCast, match="writes y"):
        base.simd(root.step)
    x = np.array([1., 2., 3., 4.])
    y = np.empty_like(x)
    for run in (root, base.simd(root.i).compiled()):
        y.fill(np.nan)
        run(x=x, y=y)
        np.testing.assert_allclose(y, np.sqrt(x), rtol=1e-14)


def test_horner_coefficient_order_and_dynamic_bound():
    x = np.array([-2., 0., 0.5, 3.])
    y = np.empty_like(x)
    for run in (horner, Schedule(horner).compiled()):
        for a in (np.array([2., -3., 1.]), np.array([5.])):
            y.fill(np.nan)
            run(x=x, a=a, y=y)
            np.testing.assert_array_equal(y, np.polyval(a, x))


def test_fixed_count_and_python_bindings():
    assert list(Fin.loop(0)) == []
    assert list(Fin.loop(np.int64(3))) == list(Fin[3])
    with pytest.raises(ValueError, match="nonnegative"):
        Fin.loop(-1)
    for invalid in (True, 2.5, "3"):
        with pytest.raises(TypeError, match="integer"):
            Fin.loop(invalid)

    @kernel
    def bad(y: Arr[Fin[n], Real]):  # noqa: F821
        value = 0.0
        for step in Fin.loop(6):
            value = value + 1.0
        y[0] = value

    with pytest.raises(TraceError, match="carries .*value"):
        _ = bad.term


def test_arithmetic_reuse_preserves_nested_dependencies():
    @kernel
    def layers(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
        for i in y.dom:
            v = x[i] + 1.0
            for _ in range(4):
                v = v * v + 1.0
            y[i] = v + v

    base = Schedule(layers)
    for schedule in (base, base.retarget("opencl")):
        code = emit_code(schedule)
        assert code.count("x[i]") == 1
        assert code.count("double shared_scalar_") == 5
    x = np.linspace(-1., 1., 9)
    y = np.empty_like(x)
    base.split(layers.i, 4).compiled()(x=x, y=y)
    v = x + 1.
    for _ in range(4):
        v = v * v + 1.
    np.testing.assert_array_equal(y, v + v)


def test_preserve_guards_and_mutable_reads():
    @kernel
    def update(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
        for i in y.dom:
            if i > 0:
                v = 1.0 / x[i]
                y[i] = v + v
            t = y[i] + 1.0
            y[i] = t * t

    assert "shared_scalar_" not in emit_code(Schedule(update))


def test_shared_quotient_and_zero_iterations():
    @kernel
    def ratio(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
        for i in y.dom:
            q = (x[i] * x[i]) / (x[i] + 1.0)
            y[i] = q * q + q
            for step in Fin.loop(0):
                y[i] = 0.0

    base = Schedule(ratio)
    assert emit_code(base).count(" / ") == 1
    x = np.array([1., 3., 7.])
    y = np.empty_like(x)
    q = (x * x) / (x + 1.0)
    for run in (ratio, base.compiled()):
        run(x=x, y=y)
        np.testing.assert_array_equal(y, q * q + q)
