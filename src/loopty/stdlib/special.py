"""Special functions that no target library has, written from their formulas.

::

    from loopty.stdlib.special import exp1, owens_t

    @kernel
    def line_moments(h: Arr[Fin[n], Real], a: Arr[Fin[n], Real],
                     e1: Arr[Fin[n], Real], t: Arr[Fin[n], Real]):
        for i in h.dom:
            e1[i] = exp1(h[i] * h[i])
            t[i] = owens_t(h[i], a[i])

The C library has ``erf`` and ``erfc`` (:mod:`loopty.math`), and neither C
nor OpenCL C has the exponential integral or Owen's T function. Each is
written here as ordinary Python over :mod:`loopty.math`, with a fixed number
of operations and no loop that waits for convergence, so the same function
runs natively on numbers, traces into a kernel's term, and compiles on every
target: a fixed-length Python loop is straight-line code, and a choice by
the argument is :func:`loopty.math.where`, a select that branches nothing,
so a kernel may call them as often as it likes.

``exp1(x)``, for ``x > 0``
    The exponential integral ``E_1(x) = int_x^inf exp(-s) / s ds``. On
    ``(0, 1]`` its power series, ``-gamma - log(x) + sum_k (-1)^(k+1) x^k /
    (k k!)``, :data:`SERIES_TERMS` terms by Horner's rule. On ``(1, 2]`` and
    ``(2, 4]``, where the continued fraction converges slowly, its Taylor
    series about ``1.5`` and ``3`` (:data:`TAYLOR_CENTRES`), whose
    coefficients are ``E_1(x0)`` and ``E_1^(k)(x0) / k! = (-1)^k exp(-x0) /
    (k x0^k) sum_(j<k) x0^j / j!``. Above ``4``, its continued fraction
    ``exp(-x) / (x + 1 - 1/(x + 3 - 4/(x + 5 - ...)))``, evaluated from the
    bottom at a fixed depth for each range (:data:`FRACTION_DEPTHS`).

``ein(x)``, for ``x >= 0``
    ``E_1(x) + gamma + log(x)``, the entire part of ``E_1``: the series alone on
    ``(0, 1]``, without the logarithm, so it is exact to the last place at ``0``.

``owens_t(h, a)``
    Owen's T, ``T(h, a) = (2 pi)^-1 int_0^a exp(-h^2 (1 + s^2) / 2) / (1 +
    s^2) ds``, even in ``h`` and odd in ``a``. For ``|a| <= 1``, Gauss-Legendre
    on ``[0, min(|a|, c / |h|)]`` (:data:`OWEN_NODES` nodes), past which the
    integrand is below ``exp(-c^2 / 2)`` of its value at zero; for ``|a| >
    1``, the reduction ``T(h, a) = (Q(h) + Q(ah)) / 2 - Q(h) Q(ah) - T(ah,
    1/a)`` with ``Q(x) = erfc(x / sqrt 2) / 2``, which keeps the relative
    accuracy of ``erfc`` where ``T`` is small.

The coefficients and the quadrature rule are computed from their formulas
when the module is imported: ``(-1)^(k+1) / (k k!)``, the Taylor
coefficients above (``E_1(x0)`` by the continued fraction at depth 400), and
the Legendre nodes by numpy's ``leggauss`` (eigenvalues refined by Newton's
method). Every expression is a few hundred levels deep at most, so a kernel
that calls them traces and lowers within Python's recursion limit. The
depths were chosen against mpmath at 50 digits; ``tests/test_special.py``
holds the bounds: relative error at most ``1e-15`` for ``exp1`` on ``(0,
700]``, and for ``owens_t`` at most ``1e-15`` relative or ``1e-17``
absolute, whichever is larger, on ``|h| <= 40``, ``|a| <= 1e6``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from loopty.math import erfc, exp, fmax, fmin, log, where

__all__ = [
    "FRACTION_DEPTHS", "OWEN_CUT", "OWEN_NODES", "SERIES_TERMS", "TAYLOR_CENTRES",
    "TAYLOR_TERMS", "ein", "exp1", "owens_t",
]

#: Euler's constant, to the last digit a double holds.
EULER_GAMMA = 0.57721566490153286061

#: Terms of the series of ``E_1`` on ``(0, 1]``: the last, ``1 / (k k!)`` at
#: ``k = 18``, is below ``1e-17``.
SERIES_TERMS = 18

#: Taylor series of ``E_1`` on ``(1, 2]`` and ``(2, 4]``: the upper end of
#: each range and the centre. The series about ``x0`` converges within ``x0``
#: of it (``E_1`` is singular at ``0``), so each range is a third of that wide.
TAYLOR_CENTRES = ((2.0, 1.5), (4.0, 3.0))

#: Terms of each Taylor series: ``3^-34`` is below ``1e-16``.
TAYLOR_TERMS = 34

#: Depths of the continued fraction of ``E_1`` above ``4``, by the upper end
#: of the range of ``x`` each serves: it converges faster the larger ``x``.
FRACTION_DEPTHS = ((10.0, 32), (40.0, 18), (math.inf, 12))

#: Gauss-Legendre nodes for Owen's T on ``[0, min(a, c / h)]``.
OWEN_NODES = 20

#: Where Owen's integrand is cut: ``exp(-c^2 / 2)`` is below ``1e-17``.
OWEN_CUT = 8.9

_SERIES = [
    (-1.0) ** (k + 1) / (k * math.factorial(k)) for k in range(1, SERIES_TERMS + 1)
]

_X, _W = np.polynomial.legendre.leggauss(OWEN_NODES)
#: The rule on ``[0, 1]``: nodes and weights, halved from ``[-1, 1]``.
OWEN_RULE = tuple(zip((0.5 * (1.0 + _X)).tolist(), (0.5 * _W).tolist(), strict=True))

_INV_TWO_PI = 1.0 / (2.0 * math.pi)
_INV_SQRT2 = 1.0 / math.sqrt(2.0)


def _exp1_fraction(x: Any, depth: int) -> Any:
    """``E_1(x)`` by its continued fraction from the bottom, for ``x > 1``."""
    denominator = x + (2 * depth + 1)
    for k in range(depth, 0, -1):
        denominator = x + (2 * k - 1) - (k * k) / denominator
    return exp(-x) / denominator


def _taylor_coefficients(centre: float) -> list[float]:
    """``E_1(x0)`` and ``E_1^(k)(x0) / k!`` for ``k`` up to :data:`TAYLOR_TERMS`."""
    out = [float(_exp1_fraction(centre, 400))]
    partial, power = 0.0, 1.0
    for k in range(1, TAYLOR_TERMS + 1):
        partial += power / math.factorial(k - 1)
        power *= centre
        out.append((-1.0) ** k * math.exp(-centre) * partial / (k * centre**k))
    return out


_TAYLOR = [
    (upper, centre, _taylor_coefficients(centre)) for upper, centre in TAYLOR_CENTRES
]


def _exp1_taylor(x: Any, centre: float, coefficients: list[float]) -> Any:
    """``E_1(x)`` by its Taylor series about ``centre``, by Horner's rule."""
    d = x - centre
    value = coefficients[-1]
    for coefficient in reversed(coefficients[:-1]):
        value = value * d + coefficient
    return value


def _exp1_above_one(x: Any) -> Any:
    """``E_1(x)`` for ``x >= 1``: the Taylor series, then the continued fraction."""
    value = _exp1_fraction(x, FRACTION_DEPTHS[-1][1])
    for upper, depth in reversed(FRACTION_DEPTHS[:-1]):
        value = where(x <= upper, _exp1_fraction(x, depth), value)
    for upper, centre, coefficients in reversed(_TAYLOR):
        value = where(x <= upper, _exp1_taylor(x, centre, coefficients), value)
    return value


def _ein_series(x: Any) -> Any:
    """``sum_k (-1)^(k+1) x^k / (k k!)`` for ``|x| <= 1``, by Horner's rule."""
    tail = _SERIES[-1]
    for coefficient in reversed(_SERIES[:-1]):
        tail = tail * x + coefficient
    return x * tail


def exp1(x: Any) -> Any:
    """The exponential integral ``E_1(x)`` of a positive real ``x``."""
    return where(
        x <= 1.0,
        -EULER_GAMMA - log(fmin(x, 1.0)) + _ein_series(fmin(x, 1.0)),
        _exp1_above_one(fmax(x, 1.0)),
    )


def ein(x: Any) -> Any:
    """``Ein(x) = int_0^x (1 - exp(-s)) / s ds = E_1(x) + gamma + log(x)``, ``x >= 0``.

    An entire function: where ``E_1`` and ``log`` are singular at ``0`` their sum
    is not, so a kernel such as ``E_1(r^2 / 4t) + log(r^2 / 4t)`` at ``r = 0`` is
    ``ein(z) - gamma`` with no cancellation.
    """
    above = fmax(x, 1.0)
    return where(
        x <= 1.0,
        _ein_series(fmin(x, 1.0)),
        _exp1_above_one(above) + EULER_GAMMA + log(above),
    )


def _owen_quadrature(h: Any, a: Any) -> Any:
    """``T(h, a)`` for ``h >= 0`` and ``0 <= a <= 1``, by Gauss-Legendre.

    The rule covers ``[0, b]`` with ``b = min(a, c / h)``, written without a
    division by ``h``: past ``c / h`` the integrand has fallen below
    ``exp(-c^2 / 2)`` of its value at zero.
    """
    b = a * OWEN_CUT / fmax(OWEN_CUT, a * h)
    half_h2 = 0.5 * h * h

    def integrand(s: Any) -> Any:
        s2 = s * s
        return exp(-half_h2 * s2) / (1.0 + s2)

    total = sum(weight * integrand(b * node) for node, weight in OWEN_RULE)
    return _INV_TWO_PI * b * exp(-half_h2) * total


def owens_t(h: Any, a: Any) -> Any:
    """Owen's T function ``T(h, a)`` of real ``h`` and ``a``."""
    h = abs(h)
    slope = abs(a)
    steep = fmax(slope, 1.0)
    q_h = 0.5 * erfc(h * _INV_SQRT2)
    q_ah = 0.5 * erfc(steep * h * _INV_SQRT2)
    reduced = 0.5 * (q_h + q_ah) - q_h * q_ah - _owen_quadrature(steep * h, 1.0 / steep)
    value = where(slope <= 1.0, _owen_quadrature(h, fmin(slope, 1.0)), reduced)
    return where(a >= 0.0, value, -value)
