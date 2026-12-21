"""Special functions (``exp1``, ``ein``, ``owens_t``) over :mod:`loopty.math`.

Straight-line fixed-depth formulas using :func:`loopty.math.where` so each
runs natively in Python, traces into kernels, and lowers to every target.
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

EULER_GAMMA = 0.57721566490153286061
SERIES_TERMS = 18
TAYLOR_CENTRES = ((2.0, 1.5), (4.0, 3.0))
TAYLOR_TERMS = 34
FRACTION_DEPTHS = ((10.0, 32), (40.0, 18), (math.inf, 12))
OWEN_NODES = 20
OWEN_CUT = 8.9

_SERIES = [
    (-1.0) ** (k + 1) / (k * math.factorial(k)) for k in range(1, SERIES_TERMS + 1)
]
_X, _W = np.polynomial.legendre.leggauss(OWEN_NODES)
OWEN_RULE = tuple(zip((0.5 * (1.0 + _X)).tolist(), (0.5 * _W).tolist(), strict=True))
_INV_TWO_PI = 1.0 / (2.0 * math.pi)
_INV_SQRT2 = 1.0 / math.sqrt(2.0)


def _horner(x: Any, coeffs: list[float]) -> Any:
    value: Any = coeffs[-1]
    for c in reversed(coeffs[:-1]):
        value = value * x + c
    return value


def _exp1_fraction(x: Any, depth: int) -> Any:
    denom = x + (2 * depth + 1)
    for k in range(depth, 0, -1):
        denom = x + (2 * k - 1) - (k * k) / denom
    return exp(-x) / denom


def _taylor_coefficients(centre: float) -> list[float]:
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


def _exp1_above_one(x: Any) -> Any:
    value = _exp1_fraction(x, FRACTION_DEPTHS[-1][1])
    for upper, depth in reversed(FRACTION_DEPTHS[:-1]):
        value = where(x <= upper, _exp1_fraction(x, depth), value)
    for upper, centre, coeffs in reversed(_TAYLOR):
        value = where(x <= upper, _horner(x - centre, coeffs), value)
    return value


def exp1(x: Any) -> Any:
    """The exponential integral ``E_1(x)`` of a positive real ``x``."""
    below = fmin(x, 1.0)
    return where(
        x <= 1.0,
        -EULER_GAMMA - log(below) + below * _horner(below, _SERIES),
        _exp1_above_one(fmax(x, 1.0)),
    )


def ein(x: Any) -> Any:
    """``Ein(x) = E_1(x) + gamma + log(x)``, entire for ``x >= 0``."""
    below, above = fmin(x, 1.0), fmax(x, 1.0)
    return where(
        x <= 1.0,
        below * _horner(below, _SERIES),
        _exp1_above_one(above) + EULER_GAMMA + log(above),
    )


def _owen_quadrature(h: Any, a: Any) -> Any:
    b = a * OWEN_CUT / fmax(OWEN_CUT, a * h)
    half_h2 = 0.5 * h * h
    total = sum(
        w * exp(-half_h2 * (s := b * n) * s) / (1.0 + s * s) for n, w in OWEN_RULE
    )
    return _INV_TWO_PI * b * exp(-half_h2) * total


def owens_t(h: Any, a: Any) -> Any:
    """Owen's T function ``T(h, a)`` of real ``h`` and ``a``."""
    h, slope = abs(h), abs(a)
    steep = fmax(slope, 1.0)
    q_h = 0.5 * erfc(h * _INV_SQRT2)
    q_ah = 0.5 * erfc(steep * h * _INV_SQRT2)
    reduced = 0.5 * (q_h + q_ah) - q_h * q_ah - _owen_quadrature(steep * h, 1.0 / steep)
    value = where(slope <= 1.0, _owen_quadrature(h, fmin(slope, 1.0)), reduced)
    return where(a >= 0.0, value, -value)
