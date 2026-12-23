"""The high-precision reference: what the math as written computes, and when."""

from __future__ import annotations

import numpy as np
import pytest
from lanky.prelude import Real

from loopty import Arr, Fin, kernel, reduce_sum
from loopty.math import bessel_j, exp, expm1

mpmath = pytest.importorskip("mpmath")

from loopty.verify.reference import reference, relative_errors  # noqa: E402


@kernel
def total(
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[m], Real],  # noqa: F821
):
    """The sum of every element, in each cell of ``y``."""
    for i in y.dom:
        y[i] = reduce_sum(x[j] for j in x.dom)


@kernel
def difference(
    a: Arr[Fin[n], Real],  # noqa: F821
    b: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    """``(a + b) - a``, which binary64 loses ``b`` in where ``a`` is large."""
    for i in y.dom:
        y[i] = (a[i] + b[i]) - a[i]


@kernel
def gaussian(
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    """``exp(-x * x)``."""
    for i in y.dom:
        y[i] = exp(-(x[i] * x[i]))


def test_a_cancelling_sum_is_exact_at_the_reference() -> None:
    x = np.array([1e16, 1.0, -1e16, 1.0])
    found = reference(total.term, {"x": Arr.from_numpy(x), "y": Arr.zeros(1)})
    assert found.values["y"][0] == 2
    assert found.stable["y"].all()
    assert found.evaluations == 2
    # binary64 adds 1e16 + 1 into 1e16 and leaves 1, which is half the sum
    errors = relative_errors(np.array([1.0]), found, "y")
    assert errors["max"] == pytest.approx(0.5)


def test_a_cell_that_needs_more_bits_is_escalated() -> None:
    a = np.array([2.0**200, 1.0])
    b = np.array([1.0, 1.0])
    found = reference(
        difference.term,
        {"a": Arr.from_numpy(a), "b": Arr.from_numpy(b), "y": Arr.zeros(2)},
    )
    # 2**200 + 1 needs 201 bits: 128 bits lose the 1, 256 bits keep it
    assert found.values["y"][0] == 1
    assert found.precision["y"][0] == 512
    assert found.precision["y"][1] == 256
    assert found.evaluations == 3


def test_a_cell_that_never_settles_is_excluded_and_counted() -> None:
    a = np.array([2.0**80, 1.0])
    b = np.array([1.0, 1.0])
    found = reference(
        difference.term,
        {"a": Arr.from_numpy(a), "b": Arr.from_numpy(b), "y": Arr.zeros(2)},
        precisions=(64, 96),
    )
    assert found.unstable == 1
    assert not found.stable["y"][0]
    errors = relative_errors(np.array([0.0, 1.0]), found, "y")
    assert errors["compared"] == 1 and errors["excluded"] == 1


def test_a_library_function_is_computed_by_mpmath() -> None:
    x = np.array([0.5, 1.5])
    found = reference(gaussian.term, {"x": Arr.from_numpy(x), "y": Arr.zeros(2)})
    with mpmath.workprec(256):
        want = mpmath.exp(-(mpmath.mpf(1.5) ** 2))
    assert abs(found.values["y"][1] - want) < mpmath.mpf(2) ** -200
    assert found.binary64 == ()
    errors = relative_errors(np.exp(-(x * x)), found, "y")
    assert errors["max"] < 1e-15


@kernel
def small_growth(
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    """``expm1(x) + J_1(x)``: functions of a target's library, in mpmath here."""
    for i in y.dom:
        y[i] = expm1(x[i]) + bessel_j(1, x[i])


def test_the_library_functions_of_loopty_math_are_computed_by_mpmath() -> None:
    x = np.array([1e-10, 0.75])
    found = reference(small_growth.term, {"x": Arr.from_numpy(x), "y": Arr.zeros(2)})
    assert found.binary64 == ()
    with mpmath.workprec(256):
        want = mpmath.expm1(mpmath.mpf(0.75)) + mpmath.besselj(1, mpmath.mpf(0.75))
    assert abs(found.values["y"][1] - want) < mpmath.mpf(2) ** -200


@pytest.mark.parametrize(("size", "expected"), [(1, np.inf), (2, np.inf), (101, 0)])
def test_overflow_in_the_error_percentile(size, expected):
    ref = reference(total.term, {"x": np.ones(1), "y": np.zeros(size)})
    values = np.ones(size)
    values[-1] = np.inf
    with np.errstate(invalid="raise"):
        errors = relative_errors(values, ref, "y")
    assert errors["max"] == np.inf
    assert errors["p99"] == expected
