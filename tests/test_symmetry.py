"""Reflection requires structural, input and numeric evidence."""

# ruff: noqa: F821
from __future__ import annotations

import numpy as np
import pytest
from examples.steps.step_06 import rays, reference, scheduled
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.stdlib.symmetry import reflect


@kernel
def odd(x: Arr[Fin[n], Real], d: Arr[Fin[r], Real], y: Arr[Fin[r], Real]):
    for z in y.dom:
        y[z] = 0.0
    for i in x.dom:
        for j in y.dom:
            y[j] = y[j] + x[i] * d[j] * d[j]


@kernel
def mixed(x: Arr[Fin[n], Real], d: Arr[Fin[r], Real], y: Arr[Fin[r], Real]):
    for z in y.dom:
        y[z] = 0.0
    for i in x.dom:
        for j in y.dom:
            y[j] = y[j] + (1.0 + x[i]) * d[j]


@kernel
def partial(x: Arr[Fin[n], Real], d: Arr[Fin[r], Real], y: Arr[Fin[r], Real]):
    for z in y.dom:
        y[z] = 0.0
    for i in x.dom:
        for j in y.dom:
            if i > 0:
                y[j] = y[j] + x[i] * d[j]


@kernel
def missing_column(x: Arr[Fin[n], Real], d: Arr[Fin[r], Real], y: Arr[Fin[r], Real]):
    for z in y.dom:
        y[z] = 0.0
    for i in x.dom:
        for j in y.dom:
            y[j] = y[j] + x[i] * d[0]


@kernel
def simple(x: Arr[Fin[n], Real], d: Arr[Fin[r], Real], y: Arr[Fin[r], Real]):
    for z in y.dom:
        y[z] = 0.0
    for i in x.dom:
        for j in y.dom:
            v = x[i] + d[j]
            y[j] = y[j] + 1.0 / (1.0 + v * v)


@pytest.mark.parametrize("width", [1, 7, 8])
def test_reflected_snapshots(width):
    t = np.arange(-2.0, 3.0)
    offsets = np.arange(width, dtype=float) - (width - 1) * 0.5
    expected = reference(t, offsets)
    out = np.full(width, np.nan)
    plan = reflect(scheduled().realize(rays.out), rays.out)
    assert dict(plan.parity) == {"points": -1, "weights": 1, "t": -1, "offset": -1}
    run = plan.prepare(t=t, offset=offsets, out=out, rtol=1e-13, atol=0)
    np.testing.assert_allclose(out, expected, rtol=1e-13)
    offsets[0] = t[0] = np.nan
    out.fill(np.nan)
    assert run()["out"] is out
    np.testing.assert_allclose(out, expected, rtol=1e-13)
    out.flags.writeable = False
    with pytest.raises(ValueError, match="permissions"):
        run()


def test_check_every_assumption():
    with pytest.raises(ValueError, match="realize"):
        reflect(scheduled(), rays.out)
    split = scheduled().realize(rays.out).split(rays.i, 2)
    with pytest.raises(ValueError, match="unchanged axes"):
        reflect(split, rays.out)
    for fn, error in [
        (odd, "even"),
        (mixed, "mixes"),
        (partial, "full rectangle|unguarded"),
        (missing_column, "direct"),
    ]:
        with pytest.raises(ValueError, match=error):
            reflect(Schedule(fn).realize(fn.y), fn.y)


def test_concrete_guards():
    plan = reflect(
        Schedule(simple).with_host_isa(contract=False).realize(simple.y), simple.y
    )
    x = np.arange(-1.0, 2.0)
    d = np.array([-2.0, 2.0])
    y = np.array([19.0, 20.0])
    # The first ray adds 0.1 + 0.2 + 0.5. Its partner visits the terms in
    # reverse. Algebraic parity cannot justify bitwise agreement.
    with pytest.raises(ValueError, match="FP64"):
        plan.prepare(x=x, d=d, y=y, rtol=0, atol=0)
    np.testing.assert_array_equal(y, [19.0, 20.0])
    for bad in [np.array([-2.0, 1.0]), np.array([-np.inf, np.inf])]:
        with pytest.raises(ValueError, match="reversal"):
            plan.prepare(x=x, d=bad, y=y, rtol=1e-12, atol=0)
    with pytest.raises(ValueError, match="matching"):
        plan.prepare(x=x, d=d, y=np.zeros(3), rtol=1e-12, atol=0)
    with pytest.raises(ValueError, match="contiguous"):
        plan.prepare(x=x, d=d, y=np.zeros(4)[::2], rtol=1e-12, atol=0)
    with pytest.raises(ValueError, match="tolerance"):
        plan.prepare(x=x, d=d, y=y, rtol=np.inf, atol=0)
    plan.prepare(x=x, d=d, y=y, rtol=1e-12, atol=0)
    np.testing.assert_allclose(y, [0.8, 0.8])
