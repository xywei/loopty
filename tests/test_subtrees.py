"""Arithmetic selectors retain the kernel's operand order, grouping and types."""

from __future__ import annotations

import numpy as np
import pytest
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.math import exp
from loopty.schedule.precompute import IllegalPrecompute


@kernel
def weighted(
    x: Arr[Fin[m], Real],  # noqa: F821
    z: Arr[Fin[m], Real],  # noqa: F821
    w: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[m], Fin[n], Real],  # noqa: F821
):
    for i, j in y.dom:
        y[i, j] = ((x[i] - z[i]) / (1.0 + x[i] ** 2) + exp(x[i])) * w[j]


def test_store_nested_arithmetic_and_replay():
    k = weighted
    base = Schedule(k)
    x, z = k.y.read(k.x), k.y.read(k.z)
    fraction = (x - z) / (1.0 + x**2)
    staged = base.precompute(fraction, over=k.i, name="T")
    assert "exp" not in str(staged.precomputed[0].part)
    assert "exp" in str(staged.term.stmts[-1].expr)
    assert staged.key == staged.retarget("opencl").retarget("c").key
    assert str(fraction) in staged.history[0]
    assert not base.history
    with pytest.raises(IllegalPrecompute, match="found 0"):
        staged.precompute(fraction, over=k.i)

    value = base.part(fraction + k.y.call(exp), over=k.i)
    plan = base.storage(value)
    plan.stage(name="T", at=(k.i,), memory="private")
    out = base.materialize(plan)
    assert out.windows["T"].private
    a = np.array([-1.0, 1.5, 2.5])
    b = np.array([3.0, -0.25, 4.0])
    weights = np.array([1.25, 0.0])
    y = np.empty((3, 2))
    out.compiled()(x=a, z=b, w=weights, y=y)
    np.testing.assert_allclose(
        y, ((a - b) / (1.0 + a**2) + np.exp(a))[:, None] * weights
    )


def test_match_order_grouping_and_types():
    k = weighted
    x, z = k.y.read(k.x), k.y.read(k.z)
    assert len({x**2, x**2.0, x**2}) == 2
    s = Schedule(k)
    for absent in (z - x, x**2.0, x**2 + 1.0, 1.0 + x, (1.0 + x) ** 2):
        with pytest.raises(IllegalPrecompute, match="found 0"):
            s.part(absent, over=k.i)
    with pytest.raises(IllegalPrecompute, match="no part"):
        s.part((x - z) / (1.0 + x**2), over=k.j)
    with pytest.raises(TypeError, match="expression handle"):
        x * k.z
    with pytest.raises(ValueError, match="same writer"):
        x + k.z.read(k.x)


@kernel
def two_products(
    x: Arr[Fin[n], Real],  # noqa: F821
    z: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Fin[n], Real],  # noqa: F821
):
    for i, j in y.dom:
        y[i, j] = (x[i] * z[i] + 2.0) + x[j] * z[j]


def test_arithmetic_can_disambiguate_by_context_before_axes_are_checked():
    k = two_products
    product = k.y.read(k.x) * k.y.read(k.z)
    s = Schedule(k)
    with pytest.raises(IllegalPrecompute, match="found 2"):
        s.part(product, over=k.i)
    out = s.precompute(product + 2.0, over=k.i)
    assert "x[i]" in str(out.precomputed[0].part)
    assert "x[j]" in str(out.term.stmts[-1].expr)
