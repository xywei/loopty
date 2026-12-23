"""``check_rounding``: a compiled kernel against its formulas in high precision."""

from __future__ import annotations

import math

import numpy as np
import pytest
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, dims, kernel
from loopty.math import where
from loopty.perf.tools import check_rounding

pytest.importorskip("mpmath")

n, m = dims("n m")


@kernel
def lost(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    """``x``, by a subtraction that loses it where it is small."""
    for i in x.dom:
        y[i] = (x[i] + 1.0) - 1.0


@kernel
def tenth(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in x.dom:
        y[i] = x[i] * 0.1


@kernel
def ratios(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in x.dom:
        y[i] = x[i] * ((i + 1) / (i + 3))


@kernel
def legendre(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    """Degree 39 by the recurrence, held in a local array."""
    P: Arr[Fin[40], Fin[n], Real]
    for i in x.dom:
        P[0, i] = 1.0  # noqa: F821
        P[1, i] = x[i]  # noqa: F821
    for k in Fin.loop(38):
        for i in x.dom:
            P[k + 2, i] = (  # noqa: F821
                (2 * k + 3) * x[i] * P[k + 1, i] - (k + 1) * P[k, i]  # noqa: F821
            ) / (k + 2)
    for i in x.dom:
        y[i] = P[39, i]  # noqa: F821


@kernel
def chosen(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in x.dom:
        y[i] = where(x[i] > 0.0, 1.0 / x[i], 0.0)


def test_it_finds_the_entry_that_loses_most():
    x = np.array([1.0, 1e-3, 1e-9, 0.5])
    y = np.full(4, 7.0)
    report = check_rounding(lost, {"x": x, "y": y}, digits=40)
    assert report.worst.array == "y" and report.worst.index == (2,)
    assert report.worst.computed == (1e-9 + 1.0) - 1.0
    want = abs(((1e-9 + 1.0) - 1.0) - 1e-9) / 1e-9
    assert float(report.worst) == pytest.approx(want, rel=1e-6)
    assert report.errors["y"][0] == 0.0
    assert str(report).startswith("lost: 8.3e-08 relative, in y[2]")
    # the caller's arrays are as they were
    np.testing.assert_array_equal(y, 7.0)


def test_numbers_are_read_as_they_are_written():
    report = check_rounding(tenth, {"x": np.array([1.0]), "y": np.zeros(1)})
    import mpmath

    with mpmath.workdps(50):
        exact = mpmath.mpf(1) / 10
        assert abs(report.exact["y"][0] - exact) < mpmath.mpf(10) ** -45
        assert float(report.worst) == pytest.approx(
            float(abs(mpmath.mpf(0.1) - exact) / exact), rel=1e-6
        )


def test_a_ratio_of_integers_is_not_rounded_first():
    import mpmath

    x = np.ones(4)
    report = check_rounding(ratios, {"x": x, "y": np.zeros(4)})
    with mpmath.workdps(50):
        for i in range(4):
            exact = mpmath.mpf(i + 1) / (i + 3)
            assert abs(report.exact["y"][i] - exact) < mpmath.mpf(10) ** -45


def test_a_recurrence_in_a_local_array():
    x = np.array([-0.9, 0.1, 0.35, 1.0])
    report = check_rounding(legendre, {"x": x, "y": np.zeros(4)})
    assert set(report.errors) == {"y"}
    assert report.unsettled == 0
    assert report.exact["y"][3] == 1
    assert 0.0 < float(report.worst) < 1e-12


def test_a_schedule_is_checked_as_it_is_compiled():
    x = np.array([1.0, 1e-3, 1e-9, 0.5, 2.0])
    plan = Schedule(lost).simd(lost.i)
    report = check_rounding(plan, {"x": x, "y": np.zeros(5)})
    assert report.worst.index == (2,)


def test_the_branch_not_taken_is_not_computed():
    x = np.array([0.0, 3.0])
    report = check_rounding(chosen, {"x": x, "y": np.zeros(2)})
    assert report.errors["y"][0] == 0.0
    assert float(report.worst) < 2**-53


def test_an_overflow_is_an_infinite_error():
    @kernel
    def square(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in x.dom:
            y[i] = x[i] * x[i]

    report = check_rounding(square, {"x": np.array([1e200]), "y": np.zeros(1)})
    assert math.isinf(float(report.worst))


def test_a_size_no_array_gives_alone_is_passed_by_name():
    @kernel
    def ends(x: Arr[Fin[n], Real], c: Arr[Fin[n + m], Real]):
        for i in x.dom:
            x[i] = c[i + m] / 3.0

    inputs = {"x": np.zeros(2), "c": np.arange(1.0, 6.0)}
    report = check_rounding(ends, {**inputs, "m": 3})
    assert float(report.worst) < 2**-53
    with pytest.raises(TypeError, match="the size m of ends"):
        check_rounding(ends, inputs)


def test_what_it_refuses():
    x, y = np.ones(2), np.zeros(2)
    with pytest.raises(TypeError, match="missing y"):
        check_rounding(lost, {"x": x})
    with pytest.raises(ValueError, match="digits of 20 or more"):
        check_rounding(lost, {"x": x, "y": y}, digits=10)
    with pytest.raises(ValueError, match="smaller sizes, or pass a larger limit="):
        check_rounding(lost, {"x": x, "y": y}, limit=1)
