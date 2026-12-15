"""Reflection requires structural, input and numeric evidence."""

# ruff: noqa: F821
from __future__ import annotations

import numpy as np
import pytest
from benchmarks.fixtures.mirrored_rays import rays, reference, scheduled
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.stdlib.symmetry import Permutation, permute, reflect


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


@kernel
def weighted(x: Arr[Fin[n], Real], d: Arr[Fin[r], Real], y: Arr[Fin[r], Real]):
    for z in y.dom:
        y[z] = 0.0
    for i in x.dom:
        for j in y.dom:
            y[j] = y[j] + x[i] * d[j]


def test_signed_cycles():
    # Traverse columns 0 -> 3 -> 1 -> 2 -> 0. Column 4 is fixed.
    columns = Permutation((3, 2, 0, 1, 4))
    assert columns.cycles() == ((0, 3, 1, 2), (4,))
    assert columns.then(columns).image == (1, 0, 3, 2, 4)
    reduction = Permutation((1, 2, 0))
    plan = permute(
        Schedule(weighted).realize(weighted.y),
        weighted.y,
        reduction=reduction,
        columns=columns,
        signs={weighted.d: -1, weighted.x: 1},
    )
    assert plan.output_sign == -1
    assert plan.representatives == (0, 4)
    d = np.array([3.0, 3.0, -3.0, -3.0, 0.0])
    y = np.empty_like(d)
    run = plan.prepare(x=np.full(3, 2.0), d=d, y=y, rtol=0, atol=0)
    expected = 6 * d
    np.testing.assert_array_equal(y, expected)
    d.fill(np.nan)
    y.fill(np.nan)
    assert run()["y"] is y
    np.testing.assert_array_equal(y, expected)
    y.flags.writeable = False
    with pytest.raises(ValueError, match="permissions"):
        run()


def test_even_cycles_with_a_nontrivial_reduction_permutation():
    columns = Permutation((1, 3, 2, 0))
    reduction = Permutation((2, 3, 0, 1))
    plan = permute(
        Schedule(odd).realize(odd.y),
        odd.y,
        reduction=columns,
        columns=reduction,
        signs={odd.x: 1, odd.d: -1},
    )
    assert plan.output_sign == 1
    x = np.array([2.0, 2.0, 3.0, 2.0])
    d = np.array([4.0, 6.0, -4.0, -6.0])
    out = np.full(4, np.nan)
    plan.prepare(x=x, d=d, y=out, rtol=0, atol=0)
    np.testing.assert_array_equal(out, x.sum() * d**2)
    for bad in (
        dict(x=x + np.arange(4)),
        dict(d=d + 1),
        dict(x=x[:2]),
        dict(y=np.empty(3)),
    ):
        with pytest.raises(ValueError, match="permutation|matching"):
            plan.prepare(**(dict(x=x, d=d, y=out) | bad), rtol=0, atol=0)
    np.testing.assert_array_equal(out, x.sum() * d**2)


def test_invalid_permutation_claims():
    for bad in [(), (1,), (1, 1), (-1, 0), (False, 1), (0.0, 1)]:
        with pytest.raises(ValueError, match="permutation"):
            Permutation(bad)
    rev = Permutation((1, 0))
    with pytest.raises(ValueError, match="extent"):
        rev.then(Permutation((0,)))
    s = Schedule(weighted).realize(weighted.y)
    for signs in (
        {weighted.x: 1},
        {weighted.x: 1, weighted.y: -1},
        {weighted.x: 1, weighted.d: 0},
        {weighted.x: True, weighted.d: -1},
    ):
        with pytest.raises(ValueError, match="sign"):
            permute(s, weighted.y, columns=rev, reduction=rev, signs=signs)
    with pytest.raises(ValueError, match="mixes"):
        permute(
            Schedule(mixed).realize(mixed.y),
            mixed.y,
            reduction=rev,
            columns=rev,
            signs={mixed.x: -1, mixed.d: 1},
        )
