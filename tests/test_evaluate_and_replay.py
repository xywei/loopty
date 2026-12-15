"""The one-shot CPU path, exact sample budgets and named recipes."""

# ruff: noqa: F821
from __future__ import annotations

import json
from fractions import Fraction

import numpy as np
import pytest
from benchmarks.fixtures import filter_replay, image_edges, thin_wall
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.stdlib.execution import evaluate
from loopty.stdlib.observations import ErrorBudget
from loopty.stdlib.transforms import record, replay


@kernel
def partial(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
    for i in out.dom:
        if i > 0:
            out[i] = x[i]


@kernel
def updates(x: Arr[Fin[n], Real]):
    for i in x.dom:
        x[i] = x[i] * 2


@kernel
def unknown(x: Arr[Fin[1], Real], out: Arr[Fin[m], Real]):
    for i in out.dom:
        out[i] = x[0]


@kernel
def pair(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real], z: Arr[Fin[n], Real]):
    for i in y.dom:
        y[i] = x[i]
        z[i] = x[i]


def test_inferred_and_explicit_sizes():
    for s in (image_edges.edges, image_edges.blocks()):
        for cols in (1, 6, 10):
            x = np.arange(3 * cols, dtype=float).reshape(3, cols)
            np.testing.assert_array_equal(evaluate(s, image=x), np.diff(x, axis=1))
    x = np.array([10.0, 15.0])
    np.testing.assert_array_equal(evaluate(partial, x=x), [0.0, 15.0])
    with pytest.raises(TypeError, match="automatically"):
        evaluate(partial, x=x, out=x)
    with pytest.raises(ValueError, match="infer"):
        evaluate(unknown, x=x[:1])
    with pytest.raises(ValueError, match="C schedule"):
        evaluate(Schedule(partial, target="opencl"), x=x)
    for f in (updates, pair):
        with pytest.raises(ValueError, match="write-only"):
            evaluate(f, x=x)
    np.testing.assert_array_equal(x, [10.0, 15.0])


@pytest.mark.parametrize("bound", [-1, float("nan"), np.inf, True, "1"])
def test_budget_rejects_invalid_tolerances(bound):
    with pytest.raises((TypeError, ValueError)):
        ErrorBudget(atol=bound)


def test_exact_budget_no_overflow_or_reference_rounding():
    budget = ErrorBudget(rtol=1.5)
    assert not budget([1.6e308], [-1.6e308]).equal
    assert not budget([np.inf], [np.inf]).equal
    assert not budget([np.nan], [0.0]).equal
    assert not budget([0.0], [[0.0]]).equal
    with pytest.raises(ValueError, match="nonempty"):
        budget([], [])
    assert not ErrorBudget()(1.0, Fraction(2**55 + 1, 2**55)).equal
    assert ErrorBudget(atol=Fraction(1, 2**55))(1.0, Fraction(2**55 + 1, 2**55)).equal
    assert not ErrorBudget()(2**55 + 1, 2**55).equal


def test_budget_composition_anchors_to_fixed_reference():
    ref = np.array([1.0])
    check = ErrorBudget(atol=1).against(ref, observe=lambda x: x)
    ref[0] = 2
    assert check([1], [2]).equal
    assert not check([2], [3]).equal
    np.testing.assert_array_equal(thin_wall.check(), [16.0, 2**28 + 1.0, 0.0])


def test_replay_roundtrip_and_source_drift():
    report = json.loads(json.dumps(filter_replay.trial()))
    plan = filter_replay.verify(report)
    assert plan.source is filter_replay.filter_row
    saved = report["candidates"]["blocks"]
    assert saved["facts"]
    base = Schedule(filter_replay.filter_row)
    with pytest.raises(ValueError, match="schedule"):
        replay(base, {"blocks": lambda s: s}, saved)
    with pytest.raises(ValueError, match="unknown recipe name"):
        replay(base, filter_replay.RECIPES, dict(saved, recipe="__import__"))
    with pytest.raises(ValueError, match="source_sha256"):
        replay(base, filter_replay.RECIPES, dict(saved, source_sha256="0" * 64))
    with pytest.raises(ValueError, match="facts"):
        replay(base, filter_replay.RECIPES, dict(saved, facts=[]))
    with pytest.raises(ValueError, match="unexpected"):
        replay(base, filter_replay.RECIPES, dict(saved, commands=[]))
    with pytest.raises(ValueError, match="nonempty"):
        record("", base)
