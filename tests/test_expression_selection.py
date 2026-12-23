"""Scoped selectors choose an expression before a transform checks legality."""

from __future__ import annotations

import math

import numpy as np
import pytest
from lanky.ledger import Status
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.math import exp, sin
from loopty.schedule.precompute import IllegalPrecompute


@kernel
def blend(
    x: Arr[Fin[m], Real],  # noqa: F821
    z: Arr[Fin[m], Real],  # noqa: F821
    w: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[m], Fin[n], Real],  # noqa: F821
):
    for i, j in y.dom:
        y[i, j] = (exp(x[i]) + exp(z[i])) * w[j]


def test_choose_inside_larger_eligible_sum_and_replay():
    k = blend
    s = Schedule(k, target="c")
    left = k.y.call(exp, reading=k.x)
    right = k.y.call(exp, reading=k.z)
    assert len({left, right, k.y.call(exp, reading=k.x)}) == 2
    assert str(left) == "blend.y.call(exp, reading=blend.x)"
    out = s.precompute(left, over=k.i, name="T")
    assert "exp(x[i])" in str(out.precomputed[0].part)
    assert "exp(z[i])" not in str(out.precomputed[0].part)
    assert out.key != s.precompute(right, over=k.i, name="T").key
    assert out.retarget("opencl").retarget("c").key == out.key
    with pytest.raises(IllegalPrecompute, match="found 0"):
        out.precompute(left, over=k.i)
    both = out.precompute(right, over=k.i, name="U")
    assert [t.name for t in both.precomputed] == ["T", "U"]
    assert not s.history


def test_scoped_storage_of_one_call():
    k = blend
    s = Schedule(k, target="c")
    part = s.part(k.y.call(exp, reading=k.x), over=k.i)
    plan = s.storage(part)
    plan.stage(name="T", at=(k.i,), memory="private")
    out = s.materialize(plan)
    assert out.windows["T"].private
    assert "rewrite" in {f.kind for f in out.facts() if f.status is Status.DECIDED}
    x = np.array([0.0, 1.0, -1.0])
    w = np.array([2.0, -3.0])
    y = np.empty((3, 2))
    out.compiled()(x=x, z=-x, w=w, y=y)
    np.testing.assert_allclose(y, (np.exp(x) + np.exp(-x))[:, None] * w)


def test_refuse_ambiguous_missing_and_illegal():
    k = blend
    s = Schedule(k)
    with pytest.raises(IllegalPrecompute, match="found 2.*reading="):
        s.part(k.y.call(exp), over=k.i)
    with pytest.raises(IllegalPrecompute, match="found 0"):
        s.part(k.y.call(sin), over=k.i)
    with pytest.raises(IllegalPrecompute, match="no part"):
        s.part(k.y.call(exp, reading=k.x), over=k.j)
    with pytest.raises(TypeError, match="loopty.math"):
        k.y.call(math.exp)
    with pytest.raises(TypeError, match="array handle"):
        k.y.call(exp, reading="x")


@kernel
def crossed(
    x: Arr[Fin[m], Real],  # noqa: F821
    y: Arr[Fin[m], Fin[m], Real],  # noqa: F821
):
    for i, j in y.dom:
        y[i, j] = exp(x[i]) * exp(x[j])


def test_match_before_checking_axes_and_keep_roots_separate():
    s = Schedule(crossed)
    with pytest.raises(IllegalPrecompute, match="found 2"):
        s.precompute(crossed.y.call(exp, reading=crossed.x), over=crossed.i)
    with pytest.raises(IllegalPrecompute, match="found 2"):
        s.part(crossed.y.read(crossed.x), over=crossed.i)
    with pytest.raises(ValueError, match="different roots"):
        crossed.y.call(exp, reading=blend.x)
    with pytest.raises(ValueError, match="schedule is of crossed"):
        s.part(blend.y.call(exp, reading=blend.x), over=crossed.i)
