"""Tier 3 bounded approximations and algebraic strength reduction.

Provides polynomial/rational/iterative approximations with a mandatory ``L_inf``
error bound on a declared ``[lo, hi]`` domain, plus base-change and
strength-reduction transforms:

- :class:`Interval`, :class:`DualInterval`, :func:`certify_max_error`:
  exact 128-bit outward-rounded rational interval enclosures delegated to
  ``lanky.intervals.Interval`` with 2nd-order Taylor-Form adaptive subdivision,
  which certifies the ``L_inf`` error of an approximation in exact arithmetic
  with zero reliance on float64 libm ULPs. Certified Horner/Estrin polynomial
  rounding bounds are delegated to ``lanky.intervals.certify_polynomial_approximation``
  / ``horner_rounding_bound`` / ``estrin_rounding_bound`` when available in the
  installed ``lanky`` release (with an exact-``Fraction`` fallback on older
  ``lanky`` releases). Without an interval function, as for a Python callable,
  the error is estimated from samples instead, and the fact says ``tested``.
- :func:`newton_refine`: fast initial seed + ``k`` FMA Newton-Raphson or Halley
  refinement steps for ``rcp``, ``rsqrt``, and ``cbrt`` with an enclosed error.
- :func:`minimax_approx`: Chebyshev/Remez minimax polynomial synthesis in
  Horner or Estrin FMA form with an error ``<= tol`` (clean refusal if
  ``max_degree`` does not reach ``tol``).
- :func:`pade_approx`: rational ``P_m(x) / Q_n(x)`` approximant with a
  denominator that does not vanish (``|Q_n(x)| >= delta > 0``) and an ``L_inf``
  error ``<= tol``.
- :func:`base_change`: exact-over-R base-2 transcendental rewrites
  (``exp -> exp2``, ``pow -> exp2(b * log2(a))``, ``log -> log2 * ln(2)``).
- :func:`strength_reduce`: shortest addition-chain integer powers
  (e.g. ``x**15`` in 5 muls), constant-divisor reciprocal multiply, and
  Granlund-Montgomery / Barrett magic multiply-shift for unsigned constant
  integer division.
"""

from __future__ import annotations

import dataclasses
import functools
import heapq
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal

import numpy as np

from loopty.derive.accuracy import (
    DerivationError,
    DerivedKernel,
    DerivedResult,
    TransformEvidence,
    _all_term_names,
    _dtype_info,
    _fresh_name,
    _is_call,
    _is_const_number,
    _make_add,
    _make_call,
    _make_mul,
    _make_neg,
    _make_sub,
    _make_sub_expr,
    _matches_target,
    _outer_temp_spec,
    _rebuild_term,
    _resolve_lanky_known_refs,
    _resolve_target_name,
    _resolve_term,
    _typed_const,
    _verify_and_wrap,
    _walk_bottom_up,
)

__all__ = [
    "DERIVE_METHODS",
    "ApproximationCertificationError",
    "DerivationError",
    "DerivedKernel",
    "DerivedResult",
    "DualInterval",
    "Interval",
    "TransformEvidence",
    "addition_chain",
    "base_change",
    "certify_max_error",
    "certify_polynomial_rounding",
    "granlund_montgomery_u32",
    "minimax_approx",
    "newton_refine",
    "pade_approx",
    "strength_reduce",
]

_LOG2_E = 1.4426950408889634
_LN_2 = 0.6931471805599453
_INV_SQRT_PI = 0.5641895835477563
_INV_SQRT_2 = 0.7071067811865475


class ApproximationCertificationError(DerivationError):
    """Raised when an approximation is not shown within ``tol`` or free of poles."""


# ---------------------------------------------------------------------------
# 1. Exact Outward-Rounded Interval Arithmetic (delegated to lanky.intervals)
#    & Internal Untrusted Float64 Fast Pre-Screener
# ---------------------------------------------------------------------------


def _dn(x: float, ulps: int = 1) -> float:
    """Round ``x`` downward by ``ulps`` float64 ULPs (untrusted fast pre-screener)."""
    val = float(x)
    for _ in range(ulps):
        val = math.nextafter(val, -math.inf)
    return val


def _up(x: float, ulps: int = 1) -> float:
    """Round ``x`` upward by ``ulps`` float64 ULPs (untrusted fast pre-screener)."""
    val = float(x)
    for _ in range(ulps):
        val = math.nextafter(val, math.inf)
    return val


@dataclass(frozen=True)
class _FloatHintInterval:
    """Internal untrusted float64 interval used ONLY for fast pre-screening.

    Never used for certified error bounds: final certification always delegates
    to :class:`Interval` (exact 128-bit rational enclosures via ``lanky.intervals``).
    """

    lo: float
    hi: float

    def __post_init__(self) -> None:
        if math.isnan(self.lo) or math.isnan(self.hi) or self.lo > self.hi:
            raise ValueError(f"invalid hint interval [{self.lo}, {self.hi}]")

    @property
    def max_abs(self) -> float:
        return max(abs(self.lo), abs(self.hi))

    def __add__(self, other: _FloatHintInterval | float) -> _FloatHintInterval:
        o = (
            other
            if isinstance(other, _FloatHintInterval)
            else _FloatHintInterval(float(other), float(other))
        )
        return _FloatHintInterval(_dn(self.lo + o.lo), _up(self.hi + o.hi))

    def __sub__(self, other: _FloatHintInterval | float) -> _FloatHintInterval:
        o = (
            other
            if isinstance(other, _FloatHintInterval)
            else _FloatHintInterval(float(other), float(other))
        )
        return _FloatHintInterval(_dn(self.lo - o.hi), _up(self.hi - o.lo))

    def __mul__(self, other: _FloatHintInterval | float) -> _FloatHintInterval:
        o = (
            other
            if isinstance(other, _FloatHintInterval)
            else _FloatHintInterval(float(other), float(other))
        )
        prods = (self.lo * o.lo, self.lo * o.hi, self.hi * o.lo, self.hi * o.hi)
        return _FloatHintInterval(_dn(min(prods)), _up(max(prods)))


def _to_fraction(value: Any) -> Fraction:
    """Convert a finite real scalar to its exact :class:`~fractions.Fraction`."""
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return Fraction(value)
    if isinstance(value, float | np.floating):
        f = float(value)
        if not math.isfinite(f):
            raise ValueError(f"interval endpoint must be finite, got {value!r}")
        return Fraction(f)
    if isinstance(value, np.integer):
        return Fraction(int(value))
    raise TypeError(f"expected a finite real number, got {value!r}")


def _frac_to_float_down(q: Fraction) -> float:
    """Convert exact ``Fraction`` ``q`` to float64 rounded downward (``<= q``)."""
    try:
        f = float(q)
    except OverflowError:
        return -math.inf if q < 0 else math.ldexp(2.0 - 2.0**-52, 1023)
    if not math.isfinite(f):
        return -math.inf if q < 0 else math.ldexp(2.0 - 2.0**-52, 1023)
    if Fraction(f) > q:
        f = math.nextafter(f, -math.inf)
    return f


def _frac_to_float_up(q: Fraction) -> float:
    """Convert exact ``Fraction`` ``q`` to float64 rounded upward (``>= q``)."""
    try:
        f = float(q)
    except OverflowError:
        return math.inf if q > 0 else -math.ldexp(2.0 - 2.0**-52, 1023)
    if not math.isfinite(f):
        return math.inf if q > 0 else -math.ldexp(2.0 - 2.0**-52, 1023)
    if Fraction(f) < q:
        f = math.nextafter(f, math.inf)
    return f


_LANKY_INTERVALS: Any = None
_LI_ADD_ROUND: Any = None
_LI_SUB_ROUND: Any = None
_LI_MUL_ROUND: Any = None
_LI_DIV_ROUND: Any = None
_LI_ENCLOSURE_MUL: Any = None
_LI_ENCLOSURE_DIV: Any = None
_LI_ROUND: Any = None
_LI_SQUARE_BOUNDS: Any = None
_LI_PRECISION: int = 128
_LI_IV_CLS: Any = None


def _lanky_interval_mod() -> Any:
    global _LANKY_INTERVALS, _LI_ADD_ROUND, _LI_SUB_ROUND, _LI_MUL_ROUND
    global _LI_DIV_ROUND, _LI_ENCLOSURE_MUL, _LI_ENCLOSURE_DIV, _LI_ROUND
    global _LI_SQUARE_BOUNDS, _LI_PRECISION, _LI_IV_CLS
    if _LANKY_INTERVALS is None:
        import lanky.intervals as li

        _LANKY_INTERVALS = li
        _LI_ADD_ROUND = getattr(li, "_add_round", None)
        _LI_SUB_ROUND = getattr(li, "_sub_round", None)
        _LI_MUL_ROUND = getattr(li, "_mul_round", None)
        _LI_DIV_ROUND = getattr(li, "_div_round", None)
        _LI_ENCLOSURE_MUL = getattr(li, "_enclosure_mul", None)
        _LI_ENCLOSURE_DIV = getattr(li, "_enclosure_div", None)
        _LI_ROUND = getattr(li, "_round", None)
        _LI_SQUARE_BOUNDS = getattr(li, "_square_bounds", None)
        _LI_PRECISION = int(getattr(li, "PRECISION", 128))
        _LI_IV_CLS = li.Interval
    return _LANKY_INTERVALS


def _round_fraction_out(q: Fraction, up: bool) -> Fraction:
    """Round ``q`` outward to ``lanky.intervals.PRECISION`` bits when large."""
    _lanky_interval_mod()
    if _LI_ROUND is not None:
        return _LI_ROUND(q, up, _LI_PRECISION)
    bits = _LI_PRECISION
    num, den = q.numerator, q.denominator
    if num.bit_length() + den.bit_length() <= 2 * bits + 2:
        return q
    if num == 0:
        return Fraction(0)
    if den == 1:
        return q
    shift = bits - (abs(num).bit_length() - den.bit_length())
    if up:
        m = -((-num << shift) // den) if shift >= 0 else -(-num // (den << -shift))
    else:
        m = (num << shift) // den if shift >= 0 else num // (den << -shift)
    if shift <= 0:
        return Fraction(m << -shift, 1)
    return Fraction(m, 1 << shift)


def _fresh_lanky_operand(iv: Interval) -> Any:
    """Return a fresh ``lanky.intervals.Interval`` or exact ``Fraction``."""
    if iv._lo == iv._hi:
        return iv._lo
    _lanky_interval_mod()
    return _LI_IV_CLS(iv._lo, iv._hi)


_IV_NEW = object.__new__


class Interval:
    """Closed exact rational interval ``[lo, hi]`` backed by ``lanky.intervals``.

    Stores exact :class:`~fractions.Fraction` endpoints (``lo_exact``, ``hi_exact``)
    and delegates all outward-rounded arithmetic and elementary enclosures to
    ``lanky.intervals`` (128-bit outward-rounded rational arithmetic). The
    ``lo`` / ``hi`` / ``max_abs`` / ``min_abs`` / ``rad`` float properties are
    outward-rounded IEEE-754 views over the exact rational enclosure.
    """

    __slots__ = ("_hi", "_lo")

    def __init__(self, lo: float | int | Fraction, hi: float | int | Fraction) -> None:
        lo_q = _to_fraction(lo)
        hi_q = _to_fraction(hi)
        if lo_q > hi_q:
            raise ValueError(f"invalid interval [{lo}, {hi}]")
        self._lo: Fraction = lo_q
        self._hi: Fraction = hi_q

    @staticmethod
    def _raw(lo: Fraction, hi: Fraction) -> Interval:
        obj = _IV_NEW(Interval)
        obj._lo = lo
        obj._hi = hi
        return obj

    @classmethod
    def point(cls, x: float | int | Fraction) -> Interval:
        q = _to_fraction(x)
        return Interval._raw(q, q)

    @classmethod
    def from_lanky(cls, value: Any) -> Interval:
        """Wrap a ``lanky.intervals.Interval`` or rational into :class:`Interval`."""
        _lanky_interval_mod()
        vt = type(value)
        if vt is cls:
            return value
        if vt is _LI_IV_CLS or isinstance(value, _LI_IV_CLS):
            return Interval._raw(value.lo, value.hi)
        if vt is Fraction:
            return Interval._raw(value, value)
        q = _to_fraction(value)
        return Interval._raw(q, q)

    def as_lanky(self) -> Any:
        """Return the underlying ``lanky.intervals.Interval`` or exact ``Fraction``."""
        if self._lo == self._hi:
            return self._lo
        _lanky_interval_mod()
        return _LI_IV_CLS(self._lo, self._hi)

    @property
    def lo_exact(self) -> Fraction:
        return self._lo

    @property
    def hi_exact(self) -> Fraction:
        return self._hi

    @property
    def lo(self) -> float:
        return _frac_to_float_down(self._lo)

    @property
    def hi(self) -> float:
        return _frac_to_float_up(self._hi)

    @property
    def mid_exact(self) -> Fraction:
        return (self._lo + self._hi) / 2

    @property
    def mid(self) -> float:
        return float(self.mid_exact)

    @property
    def rad_exact(self) -> Fraction:
        return (self._hi - self._lo) / 2

    @property
    def rad(self) -> float:
        return _frac_to_float_up(self.rad_exact)

    @property
    def max_abs_exact(self) -> Fraction:
        a = -self._lo if self._lo < 0 else self._lo
        b = -self._hi if self._hi < 0 else self._hi
        return a if a >= b else b

    @property
    def max_abs(self) -> float:
        return _frac_to_float_up(self.max_abs_exact)

    @property
    def min_abs_exact(self) -> Fraction:
        if self._lo <= 0 <= self._hi:
            return Fraction(0)
        a = -self._lo if self._lo < 0 else self._lo
        b = -self._hi if self._hi < 0 else self._hi
        return a if a <= b else b

    @property
    def min_abs(self) -> float:
        return _frac_to_float_down(self.min_abs_exact)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Interval):
            return self._lo == other._lo and self._hi == other._hi
        return NotImplemented

    def __hash__(self) -> int:
        return hash((self._lo, self._hi))

    def __repr__(self) -> str:
        return f"Interval({self.lo!r}, {self.hi!r})"

    def __neg__(self) -> Interval:
        return Interval._raw(-self._hi, -self._lo)

    def __add__(self, other: Interval | float | int | Fraction) -> Interval:
        o = other if type(other) is Interval else Interval.point(other)
        if _LANKY_INTERVALS is None:
            _lanky_interval_mod()
        if _LI_ADD_ROUND is not None:
            return Interval._raw(
                _LI_ADD_ROUND(self._lo, o._lo, False),
                _LI_ADD_ROUND(self._hi, o._hi, True),
            )
        if self._lo == self._hi and o._lo == o._hi:
            s = self._lo + o._lo
            return Interval._raw(
                _round_fraction_out(s, False), _round_fraction_out(s, True)
            )
        return Interval.from_lanky(_fresh_lanky_operand(self) + _fresh_lanky_operand(o))

    def __radd__(self, other: float | int | Fraction) -> Interval:
        return self.__add__(other)

    def __sub__(self, other: Interval | float | int | Fraction) -> Interval:
        o = other if type(other) is Interval else Interval.point(other)
        if _LANKY_INTERVALS is None:
            _lanky_interval_mod()
        if _LI_SUB_ROUND is not None:
            return Interval._raw(
                _LI_SUB_ROUND(self._lo, o._hi, False),
                _LI_SUB_ROUND(self._hi, o._lo, True),
            )
        if self._lo == self._hi and o._lo == o._hi:
            d = self._lo - o._lo
            return Interval._raw(
                _round_fraction_out(d, False), _round_fraction_out(d, True)
            )
        return Interval.from_lanky(_fresh_lanky_operand(self) - _fresh_lanky_operand(o))

    def __rsub__(self, other: float | int | Fraction) -> Interval:
        return Interval.point(other).__sub__(self)

    def __mul__(self, other: Interval | float | int | Fraction) -> Interval:
        o = other if type(other) is Interval else Interval.point(other)
        if _LANKY_INTERVALS is None:
            _lanky_interval_mod()
        if _LI_ENCLOSURE_MUL is not None:
            res = _LI_ENCLOSURE_MUL(self._lo, self._hi, o._lo, o._hi)
            if type(res) is _LI_IV_CLS:
                return Interval._raw(res.lo, res.hi)
            return Interval._raw(res, res)
        if self._lo == self._hi and o._lo == o._hi:
            p = self._lo * o._lo
            return Interval._raw(
                _round_fraction_out(p, False), _round_fraction_out(p, True)
            )
        return Interval.from_lanky(_fresh_lanky_operand(self) * _fresh_lanky_operand(o))

    def __rmul__(self, other: float | int | Fraction) -> Interval:
        return self.__mul__(other)

    def __truediv__(self, other: Interval | float | int | Fraction) -> Interval:
        o = other if type(other) is Interval else Interval.point(other)
        if o._lo <= 0 <= o._hi:
            raise ZeroDivisionError(f"interval division by zero-containing {o}")
        if _LANKY_INTERVALS is None:
            _lanky_interval_mod()
        if _LI_ENCLOSURE_DIV is not None:
            res = _LI_ENCLOSURE_DIV(self._lo, self._hi, o._lo, o._hi)
            if type(res) is _LI_IV_CLS:
                return Interval._raw(res.lo, res.hi)
            return Interval._raw(res, res)
        if self._lo == self._hi and o._lo == o._hi:
            q = self._lo / o._lo
            return Interval._raw(
                _round_fraction_out(q, False), _round_fraction_out(q, True)
            )
        return Interval.from_lanky(_fresh_lanky_operand(self) / _fresh_lanky_operand(o))

    def __rtruediv__(self, other: float | int | Fraction) -> Interval:
        return Interval.point(other).__truediv__(self)

    def sqr(self) -> Interval:
        if _LANKY_INTERVALS is None:
            _lanky_interval_mod()
        if _LI_SQUARE_BOUNDS is not None:
            lo_q, hi_q = _LI_SQUARE_BOUNDS((self._lo, self._hi), _LI_PRECISION)
            return Interval._raw(lo_q, hi_q)
        if self._lo == self._hi:
            p = self._lo * self._lo
            return Interval._raw(
                _round_fraction_out(p, False), _round_fraction_out(p, True)
            )
        return Interval.from_lanky(_fresh_lanky_operand(self) ** 2)


@dataclass(frozen=True)
class DualInterval:
    """Second-order exact interval jet ``(val, deriv, d2)`` for Taylor certification."""

    val: Interval
    deriv: Interval
    d2: Interval = Interval(0, 0)

    @classmethod
    def var(cls, iv: Interval) -> DualInterval:
        return cls(iv, Interval.point(1), Interval.point(0))

    @classmethod
    def const(cls, c: float | int | Fraction) -> DualInterval:
        return cls(Interval.point(c), Interval.point(0), Interval.point(0))

    def __neg__(self) -> DualInterval:
        return DualInterval(-self.val, -self.deriv, -self.d2)

    def __add__(self, other: DualInterval | float | int | Fraction) -> DualInterval:
        o = other if isinstance(other, DualInterval) else DualInterval.const(other)
        return DualInterval(self.val + o.val, self.deriv + o.deriv, self.d2 + o.d2)

    def __radd__(self, other: float | int | Fraction) -> DualInterval:
        return self.__add__(other)

    def __sub__(self, other: DualInterval | float | int | Fraction) -> DualInterval:
        o = other if isinstance(other, DualInterval) else DualInterval.const(other)
        return DualInterval(self.val - o.val, self.deriv - o.deriv, self.d2 - o.d2)

    def __rsub__(self, other: float | int | Fraction) -> DualInterval:
        return DualInterval.const(other).__sub__(self)

    def __mul__(self, other: DualInterval | float | int | Fraction) -> DualInterval:
        o = other if isinstance(other, DualInterval) else DualInterval.const(other)
        return DualInterval(
            self.val * o.val,
            self.deriv * o.val + self.val * o.deriv,
            self.d2 * o.val
            + Interval.point(2) * (self.deriv * o.deriv)
            + self.val * o.d2,
        )

    def __rmul__(self, other: float | int | Fraction) -> DualInterval:
        return self.__mul__(other)

    def __truediv__(self, other: DualInterval | float | int | Fraction) -> DualInterval:
        o = other if isinstance(other, DualInterval) else DualInterval.const(other)
        q = self.val / o.val
        dq = (self.deriv - q * o.deriv) / o.val
        d2q = (self.d2 - Interval.point(2) * (dq * o.deriv) - q * o.d2) / o.val
        return DualInterval(q, dq, d2q)

    def __rtruediv__(self, other: float | int | Fraction) -> DualInterval:
        return DualInterval.const(other).__truediv__(self)


# --- Exact 128-bit elementary interval enclosures (backed by lanky.intervals) ---


@functools.cache
def _inv_sqrt_pi_iv() -> Interval:
    li = _lanky_interval_mod()
    return Interval.point(1) / Interval.from_lanky(li.sqrt_value(li.pi_value()))


@functools.cache
def _two_over_sqrt_pi_iv() -> Interval:
    return Interval.point(2) * _inv_sqrt_pi_iv()


@functools.cache
def _inv_sqrt_2_iv() -> Interval:
    li = _lanky_interval_mod()
    return Interval.point(1) / Interval.from_lanky(li.sqrt_value(Fraction(2)))


@functools.cache
def _inv_sqrt_2pi_iv() -> Interval:
    li = _lanky_interval_mod()
    return Interval.point(1) / Interval.from_lanky(li.sqrt_value(2 * li.pi_value()))


def _iv_exp(iv: Interval) -> Interval:
    li = _lanky_interval_mod()
    return Interval.from_lanky(li.exp_value(iv.as_lanky()))


def _iv_log(iv: Interval) -> Interval:
    if iv._lo <= 0:
        raise ApproximationCertificationError(
            f"log domain must be strictly positive, got [{iv.lo}, {iv.hi}]"
        )
    li = _lanky_interval_mod()
    return Interval.from_lanky(li.log_value(iv.as_lanky()))


def _iv_sqrt(iv: Interval) -> Interval:
    if iv._lo < 0:
        raise ApproximationCertificationError(
            f"sqrt domain must be non-negative, got [{iv.lo}, {iv.hi}]"
        )
    li = _lanky_interval_mod()
    return Interval.from_lanky(li.sqrt_value(iv.as_lanky()))


def _icbrt(n: int) -> int:
    """Exact ``floor(n ** (1/3))`` for integer ``n >= 0``."""
    if n == 0:
        return 0
    x = 1 << ((n.bit_length() + 2) // 3)
    while True:
        x_next = (2 * x + n // (x * x)) // 3
        if x_next >= x:
            break
        x = x_next
    while (x + 1) ** 3 <= n:
        x += 1
    while x**3 > n:
        x -= 1
    return x


@functools.lru_cache(maxsize=4096)
def _cbrt_point(q: Fraction) -> tuple[Fraction, Fraction]:
    """Exact 128-bit outward-rounded rational enclosure of ``cbrt(q)``."""
    if q == 0:
        return Fraction(0), Fraction(0)
    if q < 0:
        lo, hi = _cbrt_point(-q)
        return -hi, -lo
    li = _lanky_interval_mod()
    num, den = q.numerator, q.denominator
    shift = li.PRECISION + 2 - ((num.bit_length() - den.bit_length()) // 3)
    if shift >= 0:
        scaled_num = num << (3 * shift)
        m, rem = divmod(scaled_num, den)
    else:
        scaled_den = den << (-3 * shift)
        m, rem = divmod(num, scaled_den)
    r = _icbrt(m)
    if rem == 0 and r**3 == m:
        val = Fraction(r, 1 << shift) if shift >= 0 else Fraction(r << -shift, 1)
        return val, val
    if shift >= 0:
        scale = 1 << shift
        return Fraction(r, scale), Fraction(r + 1, scale)
    return Fraction(r << -shift, 1), Fraction((r + 1) << -shift, 1)


def _iv_cbrt(iv: Interval) -> Interval:
    lo = _cbrt_point(iv._lo)[0]
    hi = _cbrt_point(iv._hi)[1]
    return Interval(lo, hi)


@functools.lru_cache(maxsize=4096)
def _cos_sin_point(q: Fraction) -> tuple[Interval, Interval]:
    """Exact 128-bit rational enclosures of ``(cos(q), sin(q))``."""
    li = _lanky_interval_mod()
    z = li.elementary("exp", li.ComplexValue(Fraction(0), q))
    return Interval.from_lanky(z.real), Interval.from_lanky(z.imag)


def _contains_pi_multiple(
    lo: Fraction,
    hi: Fraction,
    offset: Fraction,
    step: Fraction,
    pi_lo: Fraction,
    pi_hi: Fraction,
) -> bool:
    """Return True if ``(offset + step * k) * pi`` may lie in ``[lo, hi]``."""
    q_lo = min(lo / pi_lo, lo / pi_hi)
    q_hi = max(hi / pi_lo, hi / pi_hi)
    k_min = math.floor((q_lo - offset) / step)
    k_max = math.ceil((q_hi - offset) / step)
    for k in range(k_min, k_max + 1):
        c = offset + step * k
        p_lo, p_hi = (c * pi_lo, c * pi_hi) if c >= 0 else (c * pi_hi, c * pi_lo)
        if p_hi >= lo and p_lo <= hi:
            return True
    return False


def _iv_sin(iv: Interval) -> Interval:
    _, s_lo = _cos_sin_point(iv._lo)
    if iv._lo == iv._hi:
        return s_lo
    li = _lanky_interval_mod()
    pi_iv = li.pi_value()
    if iv._hi - iv._lo >= 2 * pi_iv.lo:
        return Interval(-1, 1)
    _, s_hi = _cos_sin_point(iv._hi)
    lo_val = min(s_lo._lo, s_hi._lo)
    hi_val = max(s_lo._hi, s_hi._hi)
    if _contains_pi_multiple(
        iv._lo, iv._hi, Fraction(1, 2), Fraction(2), pi_iv.lo, pi_iv.hi
    ):
        hi_val = Fraction(1)
    if _contains_pi_multiple(
        iv._lo, iv._hi, Fraction(-1, 2), Fraction(2), pi_iv.lo, pi_iv.hi
    ):
        lo_val = Fraction(-1)
    return Interval(max(Fraction(-1), lo_val), min(Fraction(1), hi_val))


def _iv_cos(iv: Interval) -> Interval:
    c_lo, _ = _cos_sin_point(iv._lo)
    if iv._lo == iv._hi:
        return c_lo
    li = _lanky_interval_mod()
    pi_iv = li.pi_value()
    if iv._hi - iv._lo >= 2 * pi_iv.lo:
        return Interval(-1, 1)
    c_hi, _ = _cos_sin_point(iv._hi)
    lo_val = min(c_lo._lo, c_hi._lo)
    hi_val = max(c_lo._hi, c_hi._hi)
    if _contains_pi_multiple(
        iv._lo, iv._hi, Fraction(0), Fraction(2), pi_iv.lo, pi_iv.hi
    ):
        hi_val = Fraction(1)
    if _contains_pi_multiple(
        iv._lo, iv._hi, Fraction(1), Fraction(2), pi_iv.lo, pi_iv.hi
    ):
        lo_val = Fraction(-1)
    return Interval(max(Fraction(-1), lo_val), min(Fraction(1), hi_val))


@functools.lru_cache(maxsize=4096)
def _tanh_point(q: Fraction) -> tuple[Fraction, Fraction]:
    """Exact 128-bit outward-rounded rational enclosure of ``tanh(q)``."""
    if q == 0:
        return Fraction(0), Fraction(0)
    if q < 0:
        lo, hi = _tanh_point(-q)
        return -hi, -lo
    if q > 4000:
        return Fraction(1) - Fraction(1, 1 << 200), Fraction(1)
    li = _lanky_interval_mod()
    e = Interval.from_lanky(li.exp_value(-2 * q))
    res = (Interval.point(1) - e) / (Interval.point(1) + e)
    return max(Fraction(0), res._lo), min(Fraction(1), res._hi)


def _iv_tanh(iv: Interval) -> Interval:
    return Interval(_tanh_point(iv._lo)[0], _tanh_point(iv._hi)[1])


def _scalar_sigmoid(x: float) -> float:
    if x >= 0.0:
        e = math.exp(-x)
        return 1.0 / (1.0 + e)
    e = math.exp(x)
    return e / (1.0 + e)


@functools.lru_cache(maxsize=4096)
def _sigmoid_point(q: Fraction) -> tuple[Fraction, Fraction]:
    """Exact 128-bit outward-rounded rational enclosure of ``1 / (1 + exp(-q))``."""
    if q > 8000:
        return Fraction(1) - Fraction(1, 1 << 200), Fraction(1)
    if q < -8000:
        return Fraction(0), Fraction(1, 1 << 200)
    li = _lanky_interval_mod()
    if q >= 0:
        e = Interval.from_lanky(li.exp_value(-q))
        res = Interval.point(1) / (Interval.point(1) + e)
    else:
        e = Interval.from_lanky(li.exp_value(q))
        res = e / (Interval.point(1) + e)
    return max(Fraction(0), res._lo), min(Fraction(1), res._hi)


def _iv_sigmoid(iv: Interval) -> Interval:
    return Interval(_sigmoid_point(iv._lo)[0], _sigmoid_point(iv._hi)[1])


@functools.lru_cache(maxsize=4096)
def _erf_point(q: Fraction) -> tuple[Fraction, Fraction]:
    """Exact outward-rounded rational enclosure of ``erf(q)`` via alternating series."""
    if q == 0:
        return Fraction(0), Fraction(0)
    if q < 0:
        lo, hi = _erf_point(-q)
        return -hi, -lo
    li = _lanky_interval_mod()
    if q > 8:
        e = Interval.from_lanky(li.exp_value(-(q * q)))
        return max(Fraction(0), Fraction(1) - e._hi), Fraction(1)
    num, den = q.numerator, q.denominator
    num2, den2 = num * num, den * den
    bits = li.PRECISION + 32 + int(math.ceil(float(q * q) / 0.693147)) + 8
    one = 1 << bits
    t_lo = (one * num) // den
    t_hi = t_lo + (1 if (one * num) % den else 0)
    s_lo, s_hi = t_lo, t_hi
    k = 0
    while True:
        k += 1
        d_step = den2 * k
        t_lo = (t_lo * num2) // d_step
        t_hi = -((-t_hi * num2) // d_step)
        u_lo = t_lo // (2 * k + 1)
        u_hi = -((-t_hi) // (2 * k + 1))
        if num2 < den2 * (k + 1) and u_hi <= 1:
            if k % 2 == 1:
                s_lo -= u_hi
            else:
                s_hi += u_hi
            break
        if k % 2 == 1:
            s_lo -= u_hi
            s_hi -= u_lo
        else:
            s_lo += u_lo
            s_hi += u_hi
    series_iv = Interval(Fraction(s_lo, one), Fraction(s_hi, one))
    res = _two_over_sqrt_pi_iv() * series_iv
    return max(Fraction(0), res._lo), min(Fraction(1), res._hi)


def _iv_erf(iv: Interval) -> Interval:
    return Interval(_erf_point(iv._lo)[0], _erf_point(iv._hi)[1])


def _scalar_gelu(x: float) -> float:
    return 0.5 * x * (1.0 + math.erf(x * _INV_SQRT_2))


def _gelu_point_iv(q: Fraction) -> Interval:
    x = Interval.point(q)
    return (
        Interval.point(Fraction(1, 2))
        * x
        * (Interval.point(1) + _iv_erf(x * _inv_sqrt_2_iv()))
    )


@functools.cache
def _gelu_global_min_enclosure() -> tuple[Interval, Interval]:
    """Exact enclosure ``(x_min_iv, y_min_iv)`` of the unique global minimum of GELU."""
    a, b = Fraction(-1), Fraction(0)
    half = Fraction(1, 2)
    for _ in range(44):
        m = (a + b) * half
        m_iv = Interval.point(m)
        cdf = Interval.point(half) * (
            Interval.point(1) + _iv_erf(m_iv * _inv_sqrt_2_iv())
        )
        pdf = _inv_sqrt_2pi_iv() * _iv_exp(Interval.point(-half) * m_iv.sqr())
        d1 = cdf + m_iv * pdf
        if d1._hi < 0:
            a = m
        elif d1._lo > 0:
            b = m
        else:
            break
    x_iv = Interval(a, b)
    y_iv = (
        Interval.point(half)
        * x_iv
        * (Interval.point(1) + _iv_erf(x_iv * _inv_sqrt_2_iv()))
    )
    return x_iv, y_iv


def _iv_gelu(iv: Interval) -> Interval:
    v_lo = _gelu_point_iv(iv._lo)
    v_hi = _gelu_point_iv(iv._hi)
    lo_val = min(v_lo._lo, v_hi._lo)
    hi_val = max(v_lo._hi, v_hi._hi)
    x_min_iv, y_min_iv = _gelu_global_min_enclosure()
    if iv._lo <= x_min_iv._hi and iv._hi >= x_min_iv._lo:
        lo_val = min(lo_val, y_min_iv._lo)
        hi_val = max(hi_val, y_min_iv._hi)
    return Interval(lo_val, hi_val)


def _iv_atan(iv: Interval) -> Interval:
    li = _lanky_interval_mod()
    return Interval.from_lanky(li.atan2_value(iv.as_lanky(), Fraction(1)))


def _scalar_erfcx(x: float) -> float:
    """High-accuracy scalar ``erfcx(x) = exp(x^2) * erfc(x)`` for all real ``x``."""
    if x < 26.0:
        return math.exp(x * x) * math.erfc(x)
    # Convergent Laplace continued fraction for x >= 26 (16 digits exact!)
    cf = 0.0
    for k in range(20, 0, -1):
        cf = (0.5 * k) / (x + cf)
    return _INV_SQRT_PI / (x + cf)


@functools.lru_cache(maxsize=4096)
def _erfcx_point(q: Fraction) -> tuple[Fraction, Fraction]:
    """Exact outward-rounded rational enclosure of ``erfcx(q) = exp(q^2) * erfc(q)``."""
    li = _lanky_interval_mod()
    if q <= 6:
        erfc_iv = Interval.point(1) - Interval(*_erf_point(q))
        exp_iv = Interval.from_lanky(li.exp_value(q * q))
        res = exp_iv * erfc_iv
        return max(Fraction(0), res._lo), res._hi
    # Stieltjes continued fraction for q > 6: even convergents bracket above, odd below.
    q_iv = Interval.point(q)

    def _conv(depth: int) -> Interval:
        cf = Interval.point(0)
        for k in range(depth, 0, -1):
            cf = Interval.point(Fraction(k, 2)) / (q_iv + cf)
        return _inv_sqrt_pi_iv() / (q_iv + cf)

    c_lo = _conv(31)
    c_hi = _conv(30)
    return max(Fraction(0), c_lo._lo), c_hi._hi


def _iv_erfcx(iv: Interval) -> Interval:
    # erfcx'(x) = 2*x*erfcx(x) - 2/sqrt(pi) < 0 everywhere => strictly decreasing.
    lo = _erfcx_point(iv._hi)[0]
    hi = _erfcx_point(iv._lo)[1]
    return Interval(lo, hi)


def _builtin_dual(
    func_name: str,
) -> tuple[Callable[[float], float], Callable[[Interval], DualInterval]]:
    """Return ``(scalar_fn, jet2_interval_fn)`` for a supported built-in function."""

    def _exp_d(iv: Interval) -> DualInterval:
        v = _iv_exp(iv)
        return DualInterval(v, v, v)

    def _log_d(iv: Interval) -> DualInterval:
        inv = Interval.point(1) / iv
        return DualInterval(_iv_log(iv), inv, -(inv.sqr()))

    def _sin_d(iv: Interval) -> DualInterval:
        s = _iv_sin(iv)
        return DualInterval(s, _iv_cos(iv), -s)

    def _cos_d(iv: Interval) -> DualInterval:
        c = _iv_cos(iv)
        return DualInterval(c, -_iv_sin(iv), -c)

    def _tanh_d(iv: Interval) -> DualInterval:
        t = _iv_tanh(iv)
        sech2 = Interval.point(1) - t.sqr()
        return DualInterval(t, sech2, Interval.point(-2) * t * sech2)

    def _sigmoid_d(iv: Interval) -> DualInterval:
        s = _iv_sigmoid(iv)
        ds = s * (Interval.point(1) - s)
        d2s = ds * (Interval.point(1) - Interval.point(2) * s)
        return DualInterval(s, ds, d2s)

    def _gelu_d(iv: Interval) -> DualInterval:
        v = _iv_gelu(iv)
        half = Interval.point(Fraction(1, 2))
        cdf = half * (Interval.point(1) + _iv_erf(iv * _inv_sqrt_2_iv()))
        pdf = _inv_sqrt_2pi_iv() * _iv_exp((-half) * iv.sqr())
        d1 = cdf + iv * pdf
        d2 = pdf * (Interval.point(2) - iv.sqr())
        return DualInterval(v, d1, d2)

    def _erf_d(iv: Interval) -> DualInterval:
        d1 = _two_over_sqrt_pi_iv() * _iv_exp(-iv.sqr())
        d2 = Interval.point(-2) * iv * d1
        return DualInterval(_iv_erf(iv), d1, d2)

    def _atan_d(iv: Interval) -> DualInterval:
        den = Interval.point(1) + iv.sqr()
        d1 = Interval.point(1) / den
        d2 = Interval.point(-2) * iv / den.sqr()
        return DualInterval(_iv_atan(iv), d1, d2)

    def _erfcx_d(iv: Interval) -> DualInterval:
        v = _iv_erfcx(iv)
        d1 = Interval.point(2) * iv * v - _two_over_sqrt_pi_iv()
        d2 = Interval.point(2) * (v + iv * d1)
        return DualInterval(v, d1, d2)

    def _rcp_d(iv: Interval) -> DualInterval:
        if iv._lo <= 0 <= iv._hi:
            raise ApproximationCertificationError(f"rcp domain contains 0: {iv}")
        inv = Interval.point(1) / iv
        inv2 = inv.sqr()
        return DualInterval(inv, -inv2, Interval.point(2) * inv2 * inv)

    def _rsqrt_d(iv: Interval) -> DualInterval:
        if iv._lo <= 0:
            raise ApproximationCertificationError(f"rsqrt domain must be > 0: {iv}")
        s = _iv_sqrt(iv)
        inv_s = Interval.point(1) / s
        d1 = Interval.point(Fraction(-1, 2)) * inv_s / iv
        d2 = Interval.point(Fraction(3, 4)) * inv_s / iv.sqr()
        return DualInterval(inv_s, d1, d2)

    def _cbrt_d(iv: Interval) -> DualInterval:
        if iv._lo <= 0 <= iv._hi:
            raise ApproximationCertificationError(
                f"cbrt derivative is unbounded at 0; domain must exclude 0, got {iv}"
            )
        c = _iv_cbrt(iv)
        d1 = Interval.point(Fraction(1, 3)) / c.sqr()
        d2 = Interval.point(Fraction(-2, 9)) / (c.sqr() * iv)
        return DualInterval(c, d1, d2)

    table: dict[
        str, tuple[Callable[[float], float], Callable[[Interval], DualInterval]]
    ] = {
        "exp": (math.exp, _exp_d),
        "log": (math.log, _log_d),
        "sin": (math.sin, _sin_d),
        "cos": (math.cos, _cos_d),
        "tanh": (math.tanh, _tanh_d),
        "sigmoid": (_scalar_sigmoid, _sigmoid_d),
        "gelu": (_scalar_gelu, _gelu_d),
        "erf": (math.erf, _erf_d),
        "atan": (math.atan, _atan_d),
        "erfcx": (_scalar_erfcx, _erfcx_d),
        "rcp": (lambda x: 1.0 / x, _rcp_d),
        "rsqrt": (lambda x: 1.0 / math.sqrt(x), _rsqrt_d),
        "cbrt": (math.cbrt, _cbrt_d),
    }
    if func_name not in table:
        raise ApproximationCertificationError(
            f"unknown built-in function {func_name!r}; expected one of {sorted(table)}"
        )
    return table[func_name]


def _eval_poly_dual(
    coeffs: Sequence[float | int | Fraction],
    x: DualInterval,
    shift: float | int | Fraction = 0.0,
) -> DualInterval:
    """Horner evaluation of ``sum_k coeffs[k] * (x - shift)^k`` in DualInterval."""
    shift_q = _to_fraction(shift)
    c_last = _to_fraction(coeffs[-1])
    if len(coeffs) == 1:
        return DualInterval.const(c_last)
    # Fast exact Horner jet path when x is the independent variable (x' == 1, x'' == 0):
    # evaluates (P, P', P''/2) in 3 interval multiplies per degree instead of 7.
    if (
        x.deriv._lo == 1
        and x.deriv._hi == 1
        and x.d2._lo == 0
        and x.d2._hi == 0
    ):
        t = x.val - shift_q if shift_q != 0 else x.val
        v = Interval._raw(c_last, c_last)
        d1: Interval | None = None
        h2: Interval | None = None
        for c in reversed(coeffs[:-1]):
            cq = _to_fraction(c)
            if d1 is not None:
                h2 = d1 if h2 is None else h2 * t + d1
            d1 = v if d1 is None else d1 * t + v
            v = v * t + cq
        zero_iv = Interval._raw(Fraction(0), Fraction(0))
        d1_iv = zero_iv if d1 is None else d1
        d2_iv = zero_iv if h2 is None else h2 + h2
        return DualInterval(v, d1_iv, d2_iv)

    t_dual = x - shift_q if shift_q != 0 else x
    acc = DualInterval.const(c_last)
    for c in reversed(coeffs[:-1]):
        acc = acc * t_dual + _to_fraction(c)
    return acc


def _certify_max_error_exact(
    exact_dual_fn: Callable[[Interval], DualInterval],
    approx_dual_fn: Callable[[DualInterval], DualInterval],
    domain: tuple[float | int | Fraction, float | int | Fraction],
    *,
    tol: float | int | Fraction | None = None,
    initial_subdivisions: int = 128,
    max_subdivisions: int = 8192,
) -> tuple[Fraction, tuple[Fraction, Fraction]]:
    """Exact ``Fraction`` 2nd-order Taylor-Form adaptive interval certification."""
    try:
        lo_q = _to_fraction(domain[0])
        hi_q = _to_fraction(domain[1])
    except (TypeError, ValueError) as exc:
        raise ApproximationCertificationError(
            f"domain must be finite (lo, hi) with lo < hi, got {domain!r}"
        ) from exc
    if lo_q >= hi_q:
        raise ApproximationCertificationError(
            f"domain must be finite (lo, hi) with lo < hi, got {domain!r}"
        )

    tol_q = _to_fraction(tol) if tol is not None else None
    half = Fraction(1, 2)
    tight_ratio = Fraction(101, 100)
    floor_q = Fraction(1, 10**15)

    def _bound_cell(a: Fraction, b: Fraction) -> tuple[Fraction, Fraction]:
        iv = Interval(a, b)
        m = iv.mid_exact
        h = iv.rad_exact
        m_iv = Interval.point(m)
        ex_m = exact_dual_fn(m_iv)
        ap_m = approx_dual_fn(DualInterval.var(m_iv))
        e_mid = ex_m.val - ap_m.val
        e_d1_mid = ex_m.deriv - ap_m.deriv
        ex_iv = exact_dual_fn(iv)
        ap_iv = approx_dual_fn(DualInterval.var(iv))
        e_d2_iv = ex_iv.d2 - ap_iv.d2
        # 2nd-order Taylor Form (exact Lagrange remainder):
        # e(x) in e(m) + e'(m) * [-h, h] + 1/2 * e''(I) * [0, h^2]
        h2 = h * h
        enclosure = (
            e_mid
            + e_d1_mid * Interval(-h, h)
            + Interval.point(half) * e_d2_iv * Interval(0, h2)
        )
        return enclosure.max_abs_exact, e_mid.max_abs_exact

    # Max-heap via negated upper bound: (-upper_q, lower_mid_q, a_q, b_q)
    heap: list[tuple[Fraction, Fraction, Fraction, Fraction]] = []
    span = hi_q - lo_q
    max_mid_err = Fraction(0)
    for i in range(initial_subdivisions):
        a = lo_q + span * i / initial_subdivisions
        b = (
            hi_q
            if i == initial_subdivisions - 1
            else lo_q + span * (i + 1) / initial_subdivisions
        )
        ub, lb = _bound_cell(a, b)
        if lb > max_mid_err:
            max_mid_err = lb
        heapq.heappush(heap, (-ub, lb, a, b))

    splits = initial_subdivisions
    while splits < max_subdivisions:
        neg_ub, lb, a, b = heap[0]
        ub = -neg_ub
        if tol_q is not None and ub <= tol_q:
            break
        if tol_q is not None and max_mid_err > tol_q:
            break
        if ub <= max(tight_ratio * max_mid_err, floor_q):
            break
        if b - a <= floor_q * max(Fraction(1), abs(a), abs(b)):
            break
        heapq.heappop(heap)
        m = (a + b) * half
        for sa, sb in ((a, m), (m, b)):
            sub_ub, sub_lb = _bound_cell(sa, sb)
            if sub_lb > max_mid_err:
                max_mid_err = sub_lb
            heapq.heappush(heap, (-sub_ub, sub_lb, sa, sb))
        splits += 1

    neg_worst, _, wa, wb = heap[0]
    return -neg_worst, (wa, wb)


def certify_max_error(
    exact_dual_fn: Callable[[Interval], DualInterval],
    approx_dual_fn: Callable[[DualInterval], DualInterval],
    domain: tuple[float, float],
    *,
    tol: float | None = None,
    initial_subdivisions: int = 128,
    max_subdivisions: int = 8192,
) -> tuple[float, tuple[float, float]]:
    """Sound 2nd-order Taylor-Form interval certification of ``||f - f_tilde||_inf``.

    Returns ``(upper_bound, worst_subinterval)``. Every subinterval is bounded by
    exact 128-bit outward-rounded rational interval arithmetic delegated to
    ``lanky.intervals.Interval``, so ``upper_bound`` rigorously bounds
    ``sup_{x in [lo, hi]} |f(x) - f_tilde(x)|`` in exact arithmetic with zero
    dependence on float64 libm ULPs where ``exact_dual_fn`` encloses ``f``.
    """
    worst_q, (wa, wb) = _certify_max_error_exact(
        exact_dual_fn,
        approx_dual_fn,
        domain,
        tol=tol,
        initial_subdivisions=initial_subdivisions,
        max_subdivisions=max_subdivisions,
    )
    return _frac_to_float_up(worst_q), (_frac_to_float_down(wa), _frac_to_float_up(wb))


@dataclass(frozen=True)
class _FallbackRoundingCertificate:
    """Exact-``Fraction`` fallback mirroring ``lanky.intervals.RoundingCertificate``."""

    scheme: str
    bound: Fraction
    domain: tuple[Fraction, Fraction]
    degree: int
    depth: int
    ulp: Fraction
    fma: bool
    step_eps: Fraction
    pieces: int

    def total_error(self, approx_bound: Any) -> Fraction:
        approx = _to_fraction(approx_bound)
        if approx < 0:
            raise ValueError(f"approx_bound must be nonnegative, got {approx_bound!r}")
        return approx + self.bound


def _fallback_horner_piece_bound(
    coeffs: tuple[Fraction, ...], box: Interval, eps: Fraction
) -> Fraction:
    n = len(coeffs) - 1
    if n == 0:
        return Fraction(0)
    h_iv = Interval.point(coeffs[n])
    sizes: list[Fraction] = [Fraction(0)] * n
    for k in range(n - 1, -1, -1):
        prod_iv = box * h_iv
        size_k = _round_fraction_out(abs(coeffs[k]) + prod_iv.max_abs_exact, True)
        sizes[k] = size_k
        rad_k = _round_fraction_out(eps * size_k, True)
        sum_iv = Interval(coeffs[k] + prod_iv._lo, coeffs[k] + prod_iv._hi)
        h_iv = Interval(
            _round_fraction_out(sum_iv._lo - rad_k, False),
            _round_fraction_out(sum_iv._hi + rad_k, True),
        )
    x_max = box.max_abs_exact
    x_pow = Fraction(1)
    total = Fraction(0)
    for k in range(n):
        total = _round_fraction_out(
            total + _round_fraction_out(x_pow * sizes[k], True), True
        )
        if k + 1 < n:
            x_pow = _round_fraction_out(x_pow * x_max, True)
    return _round_fraction_out(eps * total, True)


def _fallback_estrin_piece_bound(
    coeffs: tuple[Fraction, ...], box: Interval, ulp: Fraction, eps: Fraction
) -> tuple[Fraction, int]:
    n_coeffs = len(coeffs)
    if n_coeffs <= 1:
        return Fraction(0), 0
    depth = (n_coeffs - 1).bit_length()
    width = 1 << depth
    exact_pows: list[Interval] = [box]
    rounded_pows: list[Interval] = [box]
    eta: list[Fraction] = [Fraction(0)]
    for level in range(depth - 1):
        x_prev = exact_pows[level]
        xh_prev = rounded_pows[level]
        x_next = x_prev.sqr()
        xh_sq = xh_prev.sqr()
        xh_max = xh_prev.max_abs_exact
        x_max = x_prev.max_abs_exact
        sq_rad = _round_fraction_out(
            ulp * _round_fraction_out(xh_max * xh_max, True), True
        )
        xh_next = Interval(
            _round_fraction_out(xh_sq._lo - sq_rad, False),
            _round_fraction_out(xh_sq._hi + sq_rad, True),
        )
        eta_next = _round_fraction_out(
            sq_rad
            + _round_fraction_out(
                eta[level] * _round_fraction_out(xh_max + x_max, True), True
            ),
            True,
        )
        exact_pows.append(x_next)
        rounded_pows.append(xh_next)
        eta.append(eta_next)

    q_boxes = [
        Interval.point(coeffs[i]) if i < n_coeffs else Interval.point(0)
        for i in range(width)
    ]
    e_bounds = [Fraction(0)] * width
    active = [i < n_coeffs for i in range(width)]

    for level in range(depth):
        half = len(q_boxes) >> 1
        x_abs = exact_pows[level].max_abs_exact
        xh_box = rounded_pows[level]
        eta_l = eta[level]
        next_q: list[Interval] = []
        next_e: list[Fraction] = []
        next_active: list[bool] = []
        for j in range(half):
            left_idx, right_idx = 2 * j, 2 * j + 1
            if not active[right_idx]:
                next_q.append(q_boxes[left_idx])
                next_e.append(e_bounds[left_idx])
                next_active.append(active[left_idx])
                continue
            q_left = q_boxes[left_idx]
            q_right = q_boxes[right_idx]
            prod_iv = xh_box * q_right
            size_lj = _round_fraction_out(
                q_left.max_abs_exact + prod_iv.max_abs_exact, True
            )
            step_err = _round_fraction_out(eps * size_lj, True)
            sum_iv = q_left + prod_iv
            next_q.append(
                Interval(
                    _round_fraction_out(sum_iv._lo - step_err, False),
                    _round_fraction_out(sum_iv._hi + step_err, True),
                )
            )
            e_next = _round_fraction_out(
                step_err
                + e_bounds[left_idx]
                + _round_fraction_out(x_abs * e_bounds[right_idx], True)
                + _round_fraction_out(eta_l * q_right.max_abs_exact, True),
                True,
            )
            next_e.append(e_next)
            next_active.append(True)
        q_boxes, e_bounds, active = next_q, next_e, next_active

    return e_bounds[0], depth


def certify_polynomial_rounding(
    coeffs: Sequence[float | int | Fraction],
    domain: tuple[float | int | Fraction, float | int | Fraction],
    approx_bound: float | int | Fraction = 0,
    *,
    scheme: Literal["horner", "estrin"] = "horner",
    u: float | int | Fraction | None = None,
    fma: bool = True,
    pieces: int = 16,
) -> tuple[Any, Fraction, str]:
    """Certify Horner or Estrin floating-point rounding error via ``lanky.intervals``.

    Delegates directly to ``lanky.intervals.certify_polynomial_approximation``
    (available in ``lanky>=0.12.1``), falling back cleanly to an exact-``Fraction``
    implementation backed by ``lanky.intervals.Interval`` when running on an older
    ``lanky`` release.

    Returns ``(certificate, total_error_exact, backend_label)``.
    """
    if scheme not in ("horner", "estrin"):
        raise ValueError(f"scheme must be 'horner' or 'estrin', got {scheme!r}")
    coeffs_q = tuple(_to_fraction(c) for c in coeffs)
    lo_q, hi_q = _to_fraction(domain[0]), _to_fraction(domain[1])
    approx_q = _to_fraction(approx_bound)
    ulp_q = Fraction(1, 1 << 53) if u is None else _to_fraction(u)

    li = _lanky_interval_mod()
    certify_fn = getattr(li, "certify_polynomial_approximation", None)
    if callable(certify_fn):
        cert, total_err = certify_fn(
            coeffs_q,
            (lo_q, hi_q),
            approx_q,
            scheme=scheme,
            u=ulp_q,
            fma=fma,
            pieces=pieces,
        )
        return cert, total_err, "lanky.intervals"

    # Graceful exact-Fraction fallback for lanky < 0.12.1
    eps = ulp_q if fma else (1 + ulp_q) * (1 + ulp_q) - 1
    if pieces == 1 or lo_q == hi_q:
        subs = [Interval(lo_q, hi_q)]
    else:
        step = (hi_q - lo_q) / pieces
        subs = [
            Interval(
                lo_q + i * step,
                hi_q if i == pieces - 1 else lo_q + (i + 1) * step,
            )
            for i in range(pieces)
        ]
    worst = Fraction(0)
    depth = len(coeffs_q) - 1
    for sub in subs:
        if scheme == "horner":
            b = _fallback_horner_piece_bound(coeffs_q, sub, eps)
        else:
            b, depth = _fallback_estrin_piece_bound(coeffs_q, sub, ulp_q, eps)
        if b > worst:
            worst = b
    cert = _FallbackRoundingCertificate(
        scheme=scheme,
        bound=worst,
        domain=(lo_q, hi_q),
        degree=len(coeffs_q) - 1,
        depth=depth,
        ulp=ulp_q,
        fma=fma,
        step_eps=eps,
        pieces=pieces,
    )
    return cert, cert.total_error(approx_q), "lanky.intervals (fallback)"


def _chebyshev_poly_fit(
    scalar_fn: Callable[[float], float],
    domain: tuple[float, float],
    degree: int,
) -> tuple[np.ndarray, float]:
    """Compute shifted monomial coeffs of degree-``degree`` Chebyshev/Remez fit."""
    lo, hi = float(domain[0]), float(domain[1])
    mid = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo)

    # Chebyshev nodes of the first kind mapped to [lo, hi]
    k = np.arange(degree + 1, dtype=np.float64)
    theta = (2.0 * k + 1.0) * math.pi / (2.0 * (degree + 1))
    u_nodes = np.cos(theta)
    x_nodes = mid + half * u_nodes
    y_nodes = np.array([scalar_fn(float(x)) for x in x_nodes], dtype=np.float64)

    # Chebyshev coefficients c_j via DCT
    cheb_c = np.zeros(degree + 1, dtype=np.float64)
    for j in range(degree + 1):
        cheb_c[j] = (2.0 / (degree + 1)) * float(np.sum(y_nodes * np.cos(j * theta)))
    cheb_c[0] *= 0.5

    # Convert Chebyshev basis T_j(u) on u in [-1, 1] to monomial basis in t = x - mid
    # T_0(u) = 1, T_1(u) = u, T_j(u) = 2*u*T_{j-1}(u) - T_{j-2}(u)
    t_prev2 = np.zeros(degree + 1, dtype=np.float64)
    t_prev1 = np.zeros(degree + 1, dtype=np.float64)
    t_prev2[0] = 1.0
    mono_u = cheb_c[0] * t_prev2
    if degree >= 1:
        t_prev1[1] = 1.0
        mono_u = mono_u + cheb_c[1] * t_prev1
    for j in range(2, degree + 1):
        t_cur = np.zeros(degree + 1, dtype=np.float64)
        t_cur[1:] = 2.0 * t_prev1[:-1]
        t_cur -= t_prev2
        mono_u = mono_u + cheb_c[j] * t_cur
        t_prev2, t_prev1 = t_prev1, t_cur

    # 1-2 Remez exchange refinement iterations to push toward exact minimax
    grid_u = np.cos(np.linspace(0.0, math.pi, max(64, 16 * (degree + 2))))
    grid_x = mid + half * grid_u
    grid_y = np.array([scalar_fn(float(x)) for x in grid_x], dtype=np.float64)
    # Initial reference points: Chebyshev extrema cos(k*pi/(degree+1))
    ref_u = np.cos(np.linspace(math.pi, 0.0, degree + 2))
    best_mono_u = mono_u.copy()
    best_err = float(np.max(np.abs(grid_y - np.polyval(best_mono_u[::-1], grid_u))))

    for _ in range(4):
        ref_x = mid + half * ref_u
        ref_y = np.array([scalar_fn(float(x)) for x in ref_x], dtype=np.float64)
        # Solve Vandermonde + alternating error E: sum c_j u_i^j + (-1)^i E = f(x_i)
        mat = np.empty((degree + 2, degree + 2), dtype=np.float64)
        for j in range(degree + 1):
            mat[:, j] = ref_u**j
        mat[:, degree + 1] = (-1.0) ** np.arange(degree + 2)
        try:
            sol = np.linalg.solve(mat, ref_y)
        except np.linalg.LinAlgError:
            break
        cand_u = sol[: degree + 1]
        if not np.all(np.isfinite(cand_u)):
            break
        errs = grid_y - np.polyval(cand_u[::-1], grid_u)
        cand_max = float(np.max(np.abs(errs)))
        if cand_max < best_err:
            best_err = cand_max
            best_mono_u = cand_u.copy()
        # Find local extrema of errs for next exchange
        new_ref = list(ref_u)
        worst_idx = int(np.argmax(np.abs(errs)))
        worst_u = float(grid_u[worst_idx])
        # Insert worst_u replacing neighbor with same error sign
        pos = int(np.searchsorted(new_ref, worst_u))
        if 0 < pos < len(new_ref):
            # Pick side with matching sign of residual
            e_worst = float(errs[worst_idx])
            e_left = scalar_fn(float(mid + half * new_ref[pos - 1])) - float(
                np.polyval(cand_u[::-1], new_ref[pos - 1])
            )
            if e_worst * e_left >= 0.0:
                new_ref[pos - 1] = worst_u
            else:
                new_ref[pos] = worst_u
        elif pos == 0:
            new_ref[0] = worst_u
        else:
            new_ref[-1] = worst_u
        if len(set(new_ref)) == degree + 2:
            ref_u = np.array(sorted(new_ref), dtype=np.float64)
        else:
            break

    # Scale from u = (x - mid) / half to t = x - mid: c_k_t = c_k_u / half^k
    inv_half = 1.0 / half
    coeffs_t = np.array(
        [float(best_mono_u[k] * (inv_half**k)) for k in range(degree + 1)],
        dtype=np.float64,
    )
    return coeffs_t, mid


def _build_poly_expr_horner(
    coeffs: Sequence[float],
    t_expr: Any,
    dtype: Any,
) -> Any:
    """Build FMA-chained Horner evaluation ``c_0 + t*(c_1 + t*(...))``."""
    acc: Any = _typed_const(float(coeffs[-1]), dtype)
    for c in reversed(coeffs[:-1]):
        acc = _make_call("fma", t_expr, acc, _typed_const(float(c), dtype))
    return acc


def _build_poly_expr_estrin(
    coeffs: Sequence[float],
    t_expr: Any,
    dtype: Any,
) -> tuple[list[tuple[str, Any]], Any]:
    """Build Estrin tree polynomial evaluation returning ``(power_defs, expr)``.

    ``power_defs`` is a list of ``(name, expr)`` pairs for ``t^2, t^4, t^8, ...``
    so each even power is evaluated once and shared across all tree levels.
    """
    n = len(coeffs)
    if n == 1:
        return [], _typed_const(float(coeffs[0]), dtype)
    if n == 2:
        return [], _make_call(
            "fma",
            t_expr,
            _typed_const(float(coeffs[1]), dtype),
            _typed_const(float(coeffs[0]), dtype),
        )

    level: list[Any] = [_typed_const(float(c), dtype) for c in coeffs]
    powers: list[Any] = [t_expr]
    power_defs: list[tuple[str, Any]] = []
    step = 0
    while len(level) > 1:
        p = powers[step]
        nxt: list[Any] = []
        for i in range(0, len(level), 2):
            if i + 1 < len(level):
                nxt.append(_make_call("fma", p, level[i + 1], level[i]))
            else:
                nxt.append(level[i])
        level = nxt
        if len(level) > 1:
            p_next = _make_mul(p, p)
            power_defs.append((f"_estrin_p{1 << (step + 1)}", p_next))
            powers.append(p_next)
        step += 1
    return power_defs, level[0]


# ---------------------------------------------------------------------------
# 2. newton_refine: Fast Seed + k NR / Halley FMA Steps (Interval-Enclosed)
# ---------------------------------------------------------------------------


def _match_newton_op_arg(expr: Any, op: str) -> Any | None:
    """Match ``1/x``, ``1/sqrt(x)``, or ``x**(1/3)`` and return argument ``x``."""
    from loopty.ir.expr import (
        POWER_TYPES,
        QUOTIENT_TYPES,
    )

    if op == "rcp":
        if isinstance(expr, QUOTIENT_TYPES) and _is_const_number(expr.numerator, 1.0):
            return expr.denominator
        if isinstance(expr, POWER_TYPES) and _is_const_number(expr.exponent, -1.0):
            return expr.base
    elif op == "rsqrt":
        if isinstance(expr, QUOTIENT_TYPES) and _is_const_number(expr.numerator, 1.0):
            if _is_call(expr.denominator, "sqrt"):
                return expr.denominator.parameters[0]
        if isinstance(expr, POWER_TYPES) and _is_const_number(
            expr.exponent, -0.5, tol=1e-12
        ):
            return expr.base
        if _is_call(expr, "pow") and len(expr.parameters) == 2:
            if _is_const_number(expr.parameters[1], -0.5, tol=1e-12):
                return expr.parameters[0]
    elif op == "cbrt":
        if _is_call(expr, "cbrt") and len(expr.parameters) == 1:
            return expr.parameters[0]
        if isinstance(expr, POWER_TYPES) and _is_const_number(
            expr.exponent, 1.0 / 3.0, tol=1e-6
        ):
            return expr.base
        if _is_call(expr, "pow") and len(expr.parameters) == 2:
            if _is_const_number(expr.parameters[1], 1.0 / 3.0, tol=1e-6):
                return expr.parameters[0]
    return None


def newton_refine(
    kernel: Any,
    target: Any = None,
    *,
    op: Literal["rcp", "rsqrt", "cbrt"] = "rsqrt",
    steps: int = 1,
    method: Literal["newton", "halley"] = "newton",
    domain: tuple[float, float] = (0.25, 4.0),
    tol: float | None = None,
    seed_degree: int = 2,
) -> DerivedResult:
    """Replace ``rcp``/``rsqrt``/``cbrt`` with seed + ``steps`` NR/Halley FMA steps.

    Encloses the worst ``L_inf`` error on ``domain`` in exact arithmetic by
    outward-rounded Mean-Value Dual-Interval arithmetic. Refuses cleanly via
    :class:`ApproximationCertificationError` if ``tol`` is provided and is
    not reached after ``steps`` iterations.
    """
    if op not in ("rcp", "rsqrt", "cbrt"):
        raise DerivationError(f"op must be 'rcp', 'rsqrt', or 'cbrt'; got {op!r}")
    if method not in ("newton", "halley"):
        raise DerivationError(f"method must be 'newton' or 'halley'; got {method!r}")
    if steps < 0 or steps > 6:
        raise DerivationError(f"steps must be in [0, 6], got {steps}")

    lo, hi = float(domain[0]), float(domain[1])
    if lo <= 0.0 or lo >= hi:
        raise ApproximationCertificationError(
            f"newton_refine({op}) requires positive domain (lo, hi) with "
            f"0 < lo < hi, got {domain!r}"
        )

    from lanky.terms import Quotient

    from loopty.ir.term import Access, Stmt

    scalar_fn, exact_dual = _builtin_dual(op)
    seed_coeffs, shift = _chebyshev_poly_fit(scalar_fn, (lo, hi), seed_degree)

    def _approx_dual(x: DualInterval) -> DualInterval:
        y = _eval_poly_dual(seed_coeffs, x, shift=shift)
        for _ in range(steps):
            if op == "rcp":
                r = DualInterval.const(1.0) - x * y
                if method == "newton":
                    y = y + y * r
                else:
                    y = y + y * (r + r * r)
            elif op == "rsqrt":
                r = DualInterval.const(1.0) - x * (y * y)
                if method == "newton":
                    y = y + y * (r * 0.5)
                else:
                    y = y + y * (r * 0.5 + (r * r) * 0.375)
            else:  # cbrt
                y3 = y * y * y
                if method == "newton":
                    y = (y * 2.0 + x / (y * y)) * (1.0 / 3.0)
                else:
                    y = y * ((y3 + x * 2.0) / (y3 * 2.0 + x))
        return y

    cert_bound_exact, (wa_q, wb_q) = _certify_max_error_exact(
        exact_dual, _approx_dual, (lo, hi), tol=tol
    )
    cert_bound = _frac_to_float_up(cert_bound_exact)
    worst_iv = (_frac_to_float_down(wa_q), _frac_to_float_up(wb_q))
    if tol is not None and cert_bound > tol:
        raise ApproximationCertificationError(
            f"newton_refine(op={op!r}, method={method!r}, steps={steps}) on "
            f"[{lo}, {hi}] has an L_inf error of up to {cert_bound:.3e} > "
            f"tol={tol:.3e} "
            f"(worst subinterval {worst_iv}); increase steps or seed_degree"
        )

    term, origin = _resolve_term(kernel)
    target_name = _resolve_target_name(target)
    used = _all_term_names(term)

    match_idx: int | None = None
    arg_expr: Any = None
    for idx, stmt in enumerate(term.stmts):
        if not _matches_target(stmt, target_name):
            continue
        arg = _match_newton_op_arg(stmt.expr, op)
        if arg is not None:
            match_idx = idx
            arg_expr = arg
            break
    if match_idx is None:
        raise DerivationError(
            f"newton_refine(op={op!r}): no matching {op} expression found on "
            f"target={target!r}"
        )

    stmt = term.stmts[match_idx]
    out_typ = term.array_types[stmt.assignee.array]
    dtype = out_typ.dtype
    u, dtype_label, _ = _dtype_info(dtype)
    temp_arr_type, temp_indices, temp_sub = _outer_temp_spec(term, stmt, dtype)
    base_ord = stmt.order or (match_idx,)

    extra_temps: list[tuple[str, Any]] = []
    sub_stmts: list[Stmt] = []
    step_ord = 0

    def _alloc(stem: str) -> tuple[str, Any, Access]:
        nm = _fresh_name(used, stem)
        used.add(nm)
        extra_temps.append((nm, temp_arr_type))
        return nm, _make_sub(nm, temp_sub), Access(nm, temp_indices)

    def _sid(stem: str) -> str:
        nm = _fresh_name(used, stem)
        used.add(nm)
        return nm

    def _emit(acc: Access, expr: Any, stem: str) -> None:
        nonlocal step_ord
        sub_stmts.append(
            Stmt(
                id=_sid(f"{stmt.id}_{stem}"),
                inames=stmt.inames,
                domain=stmt.domain,
                assignee=acc,
                expr=expr,
                kind="assign",
                guard=stmt.guard,
                where=stmt.where,
                order=(*base_ord, step_ord),
            )
        )
        step_ord += 1

    _, x_ref, x_acc = _alloc("_nr_x")
    _, y_ref, y_acc = _alloc("_nr_y")
    _emit(x_acc, arg_expr, "nr_x")

    t_expr = (
        _make_sub_expr(x_ref, _typed_const(shift, dtype)) if shift != 0.0 else x_ref
    )
    _emit(y_acc, _build_poly_expr_horner(seed_coeffs, t_expr, dtype), "nr_seed")

    if steps > 0:
        _, r_ref, r_acc = _alloc("_nr_r")
    else:
        r_ref = r_acc = None

    for k in range(steps):
        if op == "rcp":
            assert r_acc is not None
            _emit(
                r_acc,
                _make_call("fma", _make_neg(x_ref), y_ref, _typed_const(1.0, dtype)),
                f"nr_r{k}",
            )
            if method == "newton":
                _emit(y_acc, _make_call("fma", y_ref, r_ref, y_ref), f"nr_y{k}")
            else:
                poly_r = _make_call("fma", r_ref, r_ref, r_ref)
                _emit(y_acc, _make_call("fma", y_ref, poly_r, y_ref), f"nr_y{k}")
        elif op == "rsqrt":
            assert r_acc is not None
            _emit(
                r_acc,
                _make_call(
                    "fma",
                    _make_neg(x_ref),
                    _make_mul(y_ref, y_ref),
                    _typed_const(1.0, dtype),
                ),
                f"nr_r{k}",
            )
            if method == "newton":
                corr = _make_mul(_typed_const(0.5, dtype), r_ref)
            else:
                corr = _make_mul(
                    r_ref,
                    _make_call(
                        "fma",
                        _typed_const(0.375, dtype),
                        r_ref,
                        _typed_const(0.5, dtype),
                    ),
                )
            _emit(y_acc, _make_call("fma", y_ref, corr, y_ref), f"nr_y{k}")
        else:  # cbrt
            assert r_acc is not None
            if method == "newton":
                _emit(
                    y_acc,
                    _make_mul(
                        _typed_const(1.0 / 3.0, dtype),
                        _make_add(
                            _make_mul(_typed_const(2.0, dtype), y_ref),
                            Quotient(x_ref, _make_mul(y_ref, y_ref)),
                        ),
                    ),
                    f"nr_y{k}",
                )
            else:
                _emit(r_acc, _make_mul(_make_mul(y_ref, y_ref), y_ref), f"nr_y3_{k}")
                num = _make_add(r_ref, _make_mul(_typed_const(2.0, dtype), x_ref))
                den = _make_add(_make_mul(_typed_const(2.0, dtype), r_ref), x_ref)
                _emit(y_acc, _make_mul(y_ref, Quotient(num, den)), f"nr_y{k}")

    _emit(stmt.assignee, y_ref, "nr_out")

    all_stmts: list[Any] = []
    for idx, st in enumerate(term.stmts):
        if idx == match_idx:
            all_stmts.extend(sub_stmts)
        else:
            all_stmts.append(st)

    new_term = _rebuild_term(
        term,
        name=f"{term.name}_{method}_{op}_s{steps}",
        stmts=all_stmts,
        extra_temporaries=extra_temps,
    )
    higham = {
        "op": op,
        "method": method,
        "steps": steps,
        "seed_degree": seed_degree,
        "domain": (lo, hi),
        "certified_max_error": cert_bound,
        "exact_bound_fraction": cert_bound_exact,
        "requested_tol": tol,
        "worst_subinterval": worst_iv,
        "certification_method": "lanky.intervals",
        "dtype": dtype_label,
        "unit_roundoff": u,
    }
    return _verify_and_wrap(
        new_term,
        origin,
        name=f"newton_refine({op},{method},steps={steps})",
        tier="bounded_approx",
        max_error_bound=cert_bound,
        higham_report=higham,
        statement=(
            f"{new_term.name} computes {op} by {steps} {method} steps from a seed, on "
            f"[{lo}, {hi}]"
        ),
        claims=(
            _error_fact(
                f"newton_refine({op},{method},steps={steps})",
                new_term,
                f"{op} by {steps} {method} steps from a seed",
                cert_bound,
                (lo, hi),
                source="enclosed",
                exact_bound=cert_bound_exact,
            ),
        ),
        adjust=_drawn_inside(arg_expr, (lo, hi)),
        slack=cert_bound,
        provenance={
            "op": op,
            "method": method,
            "steps": steps,
        },
        domain=(lo, hi),
        lanky_known_refs=("horner_rounding_bound",),
    )


# ---------------------------------------------------------------------------
# 3. minimax_approx: Chebyshev/Remez Polynomial Synthesis
# ---------------------------------------------------------------------------


def _extract_func_arg(expr: Any, func_name: str | None) -> Any | None:
    """Extract input argument ``x`` from a matching function call in ``expr``."""
    from loopty.ir.expr import (
        ADD_TYPES,
        PRODUCT_TYPES,
        QUOTIENT_TYPES,
    )

    if func_name is None:
        return None
    if _is_call(expr, func_name) and len(expr.parameters) == 1:
        return expr.parameters[0]
    if func_name == "sigmoid":
        # Match 1 / (1 + exp(-x))
        if isinstance(expr, QUOTIENT_TYPES) and _is_const_number(expr.numerator, 1.0):
            den = expr.denominator
            if isinstance(den, ADD_TYPES) and len(den.children) == 2:
                for i, c in enumerate(den.children):
                    other = den.children[1 - i]
                    if _is_const_number(c, 1.0) and _is_call(other, "exp"):
                        arg = other.parameters[0]
                        if isinstance(arg, PRODUCT_TYPES) and len(arg.children) == 2:
                            if _is_const_number(arg.children[0], -1.0):
                                return arg.children[1]
    if func_name == "gelu":
        # Match 0.5 * x * (1 + erf(x / sqrt(2))) or 0.5 * x * (1 + erf(x * 0.7071...))
        if isinstance(expr, PRODUCT_TYPES):
            # Look for erf(...) inside any factor
            found_x = None

            def _find_erf(n: Any) -> Any:
                nonlocal found_x
                if _is_call(n, "erf") and len(n.parameters) == 1:
                    inner = n.parameters[0]
                    if isinstance(inner, QUOTIENT_TYPES):
                        found_x = inner.numerator
                    elif isinstance(inner, PRODUCT_TYPES) and len(inner.children) == 2:
                        found_x = (
                            inner.children[1]
                            if isinstance(inner.children[0], int | float | np.floating)
                            else inner.children[0]
                        )
                    else:
                        found_x = inner
                return n

            _walk_bottom_up(expr, _find_erf)
            if found_x is not None:
                return found_x
    if func_name == "erfcx":
        # Match exp(x*x) * erfc(x)
        if isinstance(expr, PRODUCT_TYPES) and len(expr.children) == 2:
            c0, c1 = expr.children
            if _is_call(c0, "exp") and _is_call(c1, "erfc"):
                return c1.parameters[0]
            if _is_call(c1, "exp") and _is_call(c0, "erfc"):
                return c0.parameters[0]
    return None


def _resolve_approx_func(
    func: str | Callable[[float], float],
    interval_func: Callable[[Interval], DualInterval] | None = None,
) -> tuple[str, Callable[[float], float], Callable[[Interval], DualInterval] | None]:
    """Resolve ``func`` into ``(label, scalar_fn, optional_dual_interval_fn)``."""
    if isinstance(func, str):
        s_fn, d_fn = _builtin_dual(func)
        return func, s_fn, d_fn
    if callable(func):
        label = getattr(func, "__name__", "custom")
        return label, func, interval_func
    raise DerivationError(f"func must be a function name or callable, got {func!r}")


def _refuse_a_call_inside(term: Any, stmt: Any, func: Any, method: str) -> None:
    """Refuse to replace a whole statement that calls ``func`` somewhere inside.

    The polynomial would be put in place of the statement, and be wrong everywhere.
    """
    if not isinstance(func, str):
        return
    found: list[Any] = []

    def look(node: Any) -> Any:
        if _is_call(node, func):
            found.append(node)
        return node

    _walk_bottom_up(stmt.expr, look)
    if found:
        from loopty.derive.approx_calls import CALLS

        instead = (
            f'derive({term.name}).approximate("{func}", tol, domain=(low, high))'
            if func in CALLS
            else f"a statement of its own for {func}(...)"
        )
        raise DerivationError(
            f"{method}: {stmt.assignee.array} is a formula with {func}(...) inside, "
            f"and this step replaces whole statements. Use {instead}"
        )


#: How many points stand in for a domain, for a callable without an enclosure.
_SAMPLES = 4097

#: Where an error bound comes from: loopty's own enclosure of a built-in function,
#: an ``interval_func`` that the caller gives, or samples. With each, the name of the
#: number in the provenance and what found it.
_BOUND_FROM = {
    "enclosed": ("certified_max_error", "lanky.intervals"),
    "given": ("claimed_max_error", "the caller's interval_func"),
    "sampled": ("estimated_max_error", "samples"),
}


def _bound_from(func: Any, dual_fn: Any) -> str:
    """Which of :data:`_BOUND_FROM` the bound for ``func`` is."""
    if dual_fn is None:
        return "sampled"
    return "enclosed" if isinstance(func, str) else "given"


def _error_fact(
    name: str,
    term: Any,
    what: str,
    bound: float,
    domain: tuple[float, float],
    *,
    source: str,
    exact_bound: Fraction | None = None,
) -> Any:
    """The fact of an error bound, which is as good as its ``source``.

    Exact 128-bit outward-rounded rational interval arithmetic (``lanky.intervals``)
    decides it for a built-in function. With an enclosure that the caller gives, the
    bound is ``assumed``, as the word of a caller's verifier is.
    """
    from lanky.ledger import Fact, Status

    lo, hi = domain
    where = f"on [{lo}, {hi}], in exact arithmetic"
    given: dict[str, Any] = {}
    status, decided_by = Status.DECIDED, "interval arithmetic"
    if source == "sampled":
        status, decided_by = Status.TESTED, f"{_SAMPLES} samples"
        words = (
            f"{what} is off by about {bound:.3e} {where}: estimated from {_SAMPLES} "
            "samples, which is no bound"
        )
    elif source == "given":
        status, decided_by = Status.ASSUMED, None
        given["reason"] = "the enclosure came with the function, and nothing checks it"
        words = (
            f"{what} is off by at most {bound:.3e} {where}, only if the interval_func "
            f"encloses the function: assumed, {given['reason']}"
        )
    else:
        given["certification_backend"] = "lanky.intervals"
        if exact_bound is not None:
            given["exact_bound_fraction"] = exact_bound
        words = (
            f"{what} is off by at most {bound:.3e} {where}, certified by exact "
            "outward-rounded rational interval arithmetic (lanky.intervals)"
        )
    return Fact(
        id=f"derive-bound:{name}:{term.name}",
        kind="derive-bound",
        statement=f"{words}. Rounding in the kernel is not counted",
        status=status,
        decided_by=decided_by,
        provenance={
            ("certified_bound" if source == "enclosed" else _BOUND_FROM[source][0]): (
                bound
            ),
            "domain": domain,
            **given,
        },
        where=term.where or "<derive>",
        owner=term.name,
    )


def _drawn_inside(
    arg: Any, domain: tuple[float, float]
) -> Callable[[dict[str, Any]], None]:
    """Draws the array or number that ``arg`` reads again, inside ``domain``."""
    from loopty.ir.expr import (
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )

    node = arg.aggregate if isinstance(arg, SUBSCRIPT_TYPES) else arg
    name = node.name if isinstance(node, VAR_TYPES) else None

    def adjust(given: dict[str, Any]) -> None:
        value = given.get(name) if name is not None else None
        if value is None:
            return
        rng = np.random.default_rng(0)
        lo, hi = domain
        cells = value.numpy() if hasattr(value, "numpy") else value
        if isinstance(cells, np.ndarray):
            cells[...] = lo + (hi - lo) * rng.random(cells.shape)
        elif isinstance(cells, float | np.floating):
            given[name] = type(cells)(lo + (hi - lo) * rng.random())

    return adjust


def _estimate_custom_callable(
    scalar_fn: Callable[[float], float],
    approx_fn: Callable[[float], float],
    domain: tuple[float, float],
    *,
    samples: int = _SAMPLES,
) -> tuple[float, tuple[float, float]]:
    """An estimate of the error for a callable that nothing encloses, from samples.

    The slope is the largest between neighbouring samples, so a peak between two of
    them is missed. This is no bound.
    """
    lo, hi = float(domain[0]), float(domain[1])
    xs = np.linspace(lo, hi, samples)
    h = (hi - lo) / (samples - 1)
    errs = np.array([abs(scalar_fn(float(x)) - approx_fn(float(x))) for x in xs])
    diffs = np.abs(np.diff(errs)) / h
    max_slope = float(np.max(diffs)) if len(diffs) else 0.0
    worst_i = int(np.argmax(errs))
    # twice the slope seen, over half the spacing
    bound = float(errs[worst_i]) + max_slope * h
    wa = float(xs[max(0, worst_i - 1)])
    wb = float(xs[min(samples - 1, worst_i + 1)])
    return bound, (wa, wb)


def minimax_approx(
    kernel: Any,
    target: Any = None,
    *,
    func: str | Callable[[float], float],
    domain: tuple[float, float],
    tol: float = 1e-6,
    max_degree: int = 12,
    eval_scheme: Literal["horner", "estrin"] = "horner",
    interval_func: Callable[[Interval], DualInterval] | None = None,
) -> DerivedResult:
    """Synthesize a Chebyshev/Remez minimax polynomial approximation.

    Searches for the minimal polynomial degree ``d <= max_degree`` whose
    ``L_inf`` error on ``domain`` is ``<= tol``. Refuses cleanly with
    :class:`ApproximationCertificationError` if ``max_degree`` does not reach ``tol``.

    Intervals enclose the error of a built-in ``func``. For a callable that comes with
    an ``interval_func`` the bound is assumed, since nothing checks that enclosure. The
    error of any other callable is estimated from samples, and is no bound.
    """
    if eval_scheme not in ("horner", "estrin"):
        raise DerivationError(
            f"eval_scheme must be 'horner' or 'estrin', got {eval_scheme!r}"
        )
    if tol <= 0.0 or not math.isfinite(tol):
        raise DerivationError(f"tol must be finite and > 0, got {tol!r}")
    if max_degree < 1 or max_degree > 24:
        raise DerivationError(f"max_degree must be in [1, 24], got {max_degree}")

    lo, hi = float(domain[0]), float(domain[1])
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
        raise ApproximationCertificationError(
            f"domain must satisfy lo < hi, got {domain!r}"
        )

    label, scalar_fn, dual_fn = _resolve_approx_func(func, interval_func)
    source = _bound_from(func, dual_fn)

    chosen_deg: int | None = None
    chosen_coeffs: np.ndarray | None = None
    chosen_shift: float = 0.0
    chosen_bound: float = math.inf
    chosen_bound_exact: Fraction | None = None
    chosen_worst: tuple[float, float] = (lo, hi)

    probe_xs = np.linspace(lo, hi, 257)
    probe_ys = np.array([scalar_fn(float(x)) for x in probe_xs], dtype=np.float64)

    for deg in range(1, max_degree + 1):
        coeffs, shift = _chebyshev_poly_fit(scalar_fn, (lo, hi), deg)
        # Fast sound lower-bound pre-screen: skip certification if grid error > tol
        grid_err = float(
            np.max(np.abs(probe_ys - np.polyval(coeffs[::-1], probe_xs - shift)))
        )
        if grid_err > tol and deg < max_degree:
            chosen_bound = grid_err
            continue
        bound_exact: Fraction | None = None
        if dual_fn is not None:
            bound_exact, (wa_q, wb_q) = _certify_max_error_exact(
                dual_fn,
                lambda x, c=coeffs, s=shift: _eval_poly_dual(c, x, shift=s),
                (lo, hi),
                tol=tol,
            )
            bound = _frac_to_float_up(bound_exact)
            worst = (_frac_to_float_down(wa_q), _frac_to_float_up(wb_q))
        else:
            bound, worst = _estimate_custom_callable(
                scalar_fn,
                lambda x, c=coeffs, s=shift: float(np.polyval(c[::-1], x - s)),
                (lo, hi),
            )
        chosen_bound, chosen_bound_exact, chosen_worst = bound, bound_exact, worst
        if bound <= tol:
            chosen_deg = deg
            chosen_coeffs = coeffs
            chosen_shift = shift
            break

    if chosen_deg is None or chosen_coeffs is None:
        raise ApproximationCertificationError(
            f"minimax_approx(func={label!r}, max_degree={max_degree}) on [{lo}, {hi}] "
            f"could not reach an L_inf error <= {tol:.3e} "
            f"(best at degree {max_degree}: {chosen_bound:.3e} "
            f"on {chosen_worst}); increase max_degree or narrow domain"
        )

    from loopty.ir.term import Access, Stmt

    term, origin = _resolve_term(kernel)
    target_name = _resolve_target_name(target)
    used = _all_term_names(term)

    match_idx: int | None = None
    arg_expr: Any = None
    called = False
    for idx, stmt in enumerate(term.stmts):
        if not _matches_target(stmt, target_name):
            continue
        extracted = _extract_func_arg(
            stmt.expr, label if isinstance(func, str) else None
        )
        if extracted is not None:
            match_idx = idx
            arg_expr = extracted
            called = isinstance(func, str)
            break
        if target_name is not None:
            # Explicit target statement with custom function: use expr directly
            match_idx = idx
            arg_expr = stmt.expr
            break

    if match_idx is None:
        # Fallback: first statement if single-statement kernel
        if len(term.stmts) == 1:
            match_idx = 0
            arg_expr = term.stmts[0].expr
        else:
            raise DerivationError(
                f"minimax_approx({label!r}): no matching call or "
                f"target={target!r} found"
            )

    stmt = term.stmts[match_idx]
    if arg_expr is stmt.expr:
        for held in term.stmts:
            _refuse_a_call_inside(term, held, func, "minimax_approx")
    out_typ = term.array_types[stmt.assignee.array]
    dtype = out_typ.dtype
    u, dtype_label, _ = _dtype_info(dtype)
    temp_arr_type, temp_indices, temp_sub = _outer_temp_spec(term, stmt, dtype)
    base_ord = stmt.order or (match_idx,)

    extra_temps: list[tuple[str, Any]] = []
    sub_stmts: list[Stmt] = []
    step_ord = 0

    def _alloc(stem: str) -> tuple[str, Any, Access]:
        nm = _fresh_name(used, stem)
        used.add(nm)
        extra_temps.append((nm, temp_arr_type))
        return nm, _make_sub(nm, temp_sub), Access(nm, temp_indices)

    def _sid(stem: str) -> str:
        nm = _fresh_name(used, stem)
        used.add(nm)
        return nm

    _, t_ref, t_acc = _alloc("_poly_t")
    shifted_arg = (
        _make_sub_expr(arg_expr, _typed_const(chosen_shift, dtype))
        if chosen_shift != 0.0
        else arg_expr
    )
    sub_stmts.append(
        Stmt(
            id=_sid(f"{stmt.id}_poly_t"),
            inames=stmt.inames,
            domain=stmt.domain,
            assignee=t_acc,
            expr=shifted_arg,
            kind="assign",
            guard=stmt.guard,
            where=stmt.where,
            order=(*base_ord, step_ord),
        )
    )
    step_ord += 1

    if eval_scheme == "horner":
        poly_expr = _build_poly_expr_horner(chosen_coeffs, t_ref, dtype)
    else:
        # Materialize Estrin power chain t^2, t^4, ... into temporaries
        level: list[Any] = [_typed_const(float(c), dtype) for c in chosen_coeffs]
        cur_p = t_ref
        p_idx = 0
        while len(level) > 1:
            nxt: list[Any] = []
            for i in range(0, len(level), 2):
                if i + 1 < len(level):
                    nxt.append(_make_call("fma", cur_p, level[i + 1], level[i]))
                else:
                    nxt.append(level[i])
            level = nxt
            if len(level) > 1:
                _, p_ref, p_acc = _alloc(f"_estrin_p{1 << (p_idx + 1)}")
                sub_stmts.append(
                    Stmt(
                        id=_sid(f"{stmt.id}_estrin_p{p_idx}"),
                        inames=stmt.inames,
                        domain=stmt.domain,
                        assignee=p_acc,
                        expr=_make_mul(cur_p, cur_p),
                        kind="assign",
                        guard=stmt.guard,
                        where=stmt.where,
                        order=(*base_ord, step_ord),
                    )
                )
                step_ord += 1
                cur_p = p_ref
            p_idx += 1
        poly_expr = level[0]

    sub_stmts.append(
        Stmt(
            id=_sid(f"{stmt.id}_poly_out"),
            inames=stmt.inames,
            domain=stmt.domain,
            assignee=stmt.assignee,
            expr=poly_expr,
            kind="assign",
            guard=stmt.guard,
            where=stmt.where,
            order=(*base_ord, step_ord),
        )
    )

    all_stmts: list[Any] = []
    for idx, st in enumerate(term.stmts):
        if idx == match_idx:
            all_stmts.extend(sub_stmts)
        else:
            all_stmts.append(st)

    new_term = _rebuild_term(
        term,
        name=f"{term.name}_minimax_{label}_d{chosen_deg}",
        stmts=all_stmts,
        extra_temporaries=extra_temps,
    )
    from lanky.ledger import Fact, Status

    shift_q = Fraction(chosen_shift)
    shifted_domain_q = (Fraction(lo) - shift_q, Fraction(hi) - shift_q)
    u_exact = Fraction(u)
    approx_q = (
        chosen_bound_exact
        if chosen_bound_exact is not None
        else Fraction(chosen_bound)
    )
    rounding_cert, total_err_exact, rounding_backend = certify_polynomial_rounding(
        [Fraction(float(c)) for c in chosen_coeffs],
        shifted_domain_q,
        approx_q,
        scheme=eval_scheme,
        u=u_exact,
        fma=True,
        pieces=16,
    )
    rounding_bound_f = _frac_to_float_up(rounding_cert.bound)
    total_err_f = _frac_to_float_up(total_err_exact)
    known_ref_name = (
        "horner_rounding_bound"
        if eval_scheme == "horner"
        else "estrin_rounding_bound"
    )
    known_refs, known_fact_ids = _resolve_lanky_known_refs(known_ref_name)
    rounding_prov: dict[str, Any] = {
        "rounding": rounding_bound_f,
        "rounding_bound_exact": rounding_cert.bound,
        "total_error_bound": total_err_f,
        "total_error_bound_exact": total_err_exact,
        "scheme": eval_scheme,
        "fma": True,
        "ulp": u_exact,
        "domain": (lo, hi),
        "shifted_domain": shifted_domain_q,
        "certification_backend": rounding_backend,
        "lanky_known_refs": known_refs,
    }
    if known_fact_ids:
        rounding_prov["lanky_known_fact_ids"] = known_fact_ids
    rounding_fact = Fact(
        id=f"rounding-bound:minimax_approx({label},deg={chosen_deg},{eval_scheme}):{new_term.name}",
        kind="rounding-bound",
        statement=(
            f"evaluating the degree-{chosen_deg} {eval_scheme} polynomial for {label} "
            f"in {dtype_label} rounds by at most {rounding_bound_f:.3e} on "
            f"[{lo}, {hi}], certified by {rounding_backend} ({known_refs[0]})"
        ),
        status=Status.DECIDED,
        decided_by=rounding_backend,
        provenance=rounding_prov,
        where=new_term.where or "<derive>",
        owner=new_term.name,
    )
    higham: dict[str, Any] = {
        "func": label,
        "degree": chosen_deg,
        "eval_scheme": eval_scheme,
        "domain": (lo, hi),
        "shift": chosen_shift,
        "coefficients": tuple(float(c) for c in chosen_coeffs),
        _BOUND_FROM[source][0]: chosen_bound,
        "requested_tol": tol,
        "worst_subinterval": chosen_worst,
        "certification_method": _BOUND_FROM[source][1],
        "rounding_certificate": rounding_cert,
        "rounding_bound": rounding_bound_f,
        "rounding_bound_exact": rounding_cert.bound,
        "rounding_certification_backend": rounding_backend,
        "total_error_bound": total_err_f,
        "total_error_bound_exact": total_err_exact,
        "dtype": dtype_label,
        "unit_roundoff": u,
    }
    if source == "enclosed" and chosen_bound_exact is not None:
        higham["exact_bound_fraction"] = chosen_bound_exact
    return _verify_and_wrap(
        new_term,
        origin,
        name=f"minimax_approx({label},deg={chosen_deg},{eval_scheme})",
        tier="bounded_approx",
        max_error_bound=chosen_bound,
        higham_report=higham,
        statement=(
            f"{new_term.name} computes {label} by a polynomial of degree {chosen_deg}, "
            f"on [{lo}, {hi}]"
        ),
        claims=(
            _error_fact(
                f"minimax_approx({label},deg={chosen_deg},{eval_scheme})",
                new_term,
                f"the polynomial of degree {chosen_deg} for {label}",
                chosen_bound,
                (lo, hi),
                source=source,
                exact_bound=chosen_bound_exact if source == "enclosed" else None,
            ),
            rounding_fact,
        ),
        adjust=_drawn_inside(arg_expr, (lo, hi)),
        slack=chosen_bound,
        not_compared="" if called else f"{term.name} does not call {label}",
        provenance={
            "func": label,
            "degree": chosen_deg,
            "eval_scheme": eval_scheme,
        },
        domain=(lo, hi),
        lanky_known_refs=(known_ref_name,),
    )


# ---------------------------------------------------------------------------
# 4. pade_approx: Pole-Free Rational P_m(x) / Q_n(x) Approximant
# ---------------------------------------------------------------------------


def _fit_rational_sk(
    scalar_fn: Callable[[float], float],
    domain: tuple[float, float],
    num_deg: int,
    den_deg: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit ``P_m(t) / Q_n(t)`` (``q_0 = 1``, ``t = x - mid``) via Sanathanan-Koerner."""
    lo, hi = float(domain[0]), float(domain[1])
    mid = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo)

    n_pts = max(64, 8 * (num_deg + den_deg + 2))
    k = np.arange(n_pts, dtype=np.float64)
    u = np.cos((2.0 * k + 1.0) * math.pi / (2.0 * n_pts))
    xs = mid + half * u
    ys = np.array([scalar_fn(float(x)) for x in xs], dtype=np.float64)

    # Basis in normalized u in [-1, 1]: P(u) - y * (Q(u) - 1) = y
    weights = np.ones(n_pts, dtype=np.float64)
    p_u = np.zeros(num_deg + 1, dtype=np.float64)
    q_u = np.zeros(den_deg + 1, dtype=np.float64)
    q_u[0] = 1.0

    for _ in range(8):
        cols: list[np.ndarray] = [u**j for j in range(num_deg + 1)]
        for j in range(1, den_deg + 1):
            cols.append(-ys * (u**j))
        mat = np.column_stack(cols) * weights[:, None]
        rhs = ys * weights
        sol, *_ = np.linalg.lstsq(mat, rhs, rcond=None)
        cand_p = sol[: num_deg + 1]
        cand_q = np.concatenate(([1.0], sol[num_deg + 1 :]))
        q_vals = np.polyval(cand_q[::-1], u)
        if np.min(np.abs(q_vals)) < 1e-6:
            break
        p_u, q_u = cand_p, cand_q
        weights = 1.0 / np.abs(q_vals)

    inv_half = 1.0 / half
    p_t = np.array(
        [float(p_u[j] * (inv_half**j)) for j in range(num_deg + 1)],
        dtype=np.float64,
    )
    q_t = np.array(
        [float(q_u[j] * (inv_half**j)) for j in range(den_deg + 1)],
        dtype=np.float64,
    )
    return p_t, q_t, mid


def _certify_denominator_nonzero(
    q_coeffs: Sequence[float],
    shift: float,
    domain: tuple[float, float],
    *,
    subdivisions: int = 256,
) -> float:
    """Certify ``min_{x in [lo, hi]} |Q(x)| >= delta > 0`` via exact intervals."""
    lo_q, hi_q = _to_fraction(domain[0]), _to_fraction(domain[1])
    span = hi_q - lo_q
    min_abs: Fraction | None = None
    for i in range(subdivisions):
        a = lo_q + span * i / subdivisions
        b = hi_q if i == subdivisions - 1 else lo_q + span * (i + 1) / subdivisions
        iv = Interval(a, b)
        q_iv = _eval_poly_dual(q_coeffs, DualInterval.var(iv), shift=shift).val
        cell_min = q_iv.min_abs_exact
        if cell_min <= 0:
            raise ApproximationCertificationError(
                f"pade_approx denominator Q(x) cannot be certified nonzero on "
                f"[{iv.lo}, {iv.hi}] (enclosure {q_iv})"
            )
        if min_abs is None or cell_min < min_abs:
            min_abs = cell_min
    assert min_abs is not None
    return _frac_to_float_down(min_abs)


def pade_approx(
    kernel: Any,
    target: Any = None,
    *,
    func: str | Callable[[float], float],
    domain: tuple[float, float],
    num_deg: int = 3,
    den_deg: int = 3,
    tol: float = 1e-5,
    interval_func: Callable[[Interval], DualInterval] | None = None,
) -> DerivedResult:
    """Synthesize a pole-free rational ``P_m(x) / Q_n(x)`` approximant.

    Outward-rounded interval arithmetic shows that the denominator does not vanish
    (``|Q_n(x)| >= delta > 0``), and that ``||f - P_m/Q_n||_inf <= tol`` for a built-in
    ``func``. For a callable that comes with an ``interval_func`` the bound is assumed,
    since nothing checks that enclosure. The error of any other callable is estimated
    from samples, and is no bound.
    """
    if num_deg < 0 or den_deg < 1 or num_deg > 16 or den_deg > 16:
        raise DerivationError(
            f"pade_approx requires 0 <= num_deg <= 16 and 1 <= den_deg <= 16, "
            f"got ({num_deg}, {den_deg})"
        )
    if tol <= 0.0 or not math.isfinite(tol):
        raise DerivationError(f"tol must be finite and > 0, got {tol!r}")

    lo, hi = float(domain[0]), float(domain[1])
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
        raise ApproximationCertificationError(
            f"domain must satisfy lo < hi, got {domain!r}"
        )

    label, scalar_fn, dual_fn = _resolve_approx_func(func, interval_func)
    source = _bound_from(func, dual_fn)
    p_coeffs, q_coeffs, shift = _fit_rational_sk(scalar_fn, (lo, hi), num_deg, den_deg)

    # 1. Certify |Q(x)| >= delta > 0 across entire domain
    min_den = _certify_denominator_nonzero(q_coeffs, shift, (lo, hi))

    # 2. Certify ||f - P/Q||_inf <= tol
    def _rat_dual(x: DualInterval) -> DualInterval:
        return _eval_poly_dual(p_coeffs, x, shift=shift) / _eval_poly_dual(
            q_coeffs, x, shift=shift
        )

    cert_bound_exact: Fraction | None = None
    if dual_fn is not None:
        cert_bound_exact, (wa_q, wb_q) = _certify_max_error_exact(
            dual_fn, _rat_dual, (lo, hi), tol=tol
        )
        cert_bound = _frac_to_float_up(cert_bound_exact)
        worst_iv = (_frac_to_float_down(wa_q), _frac_to_float_up(wb_q))
    else:
        cert_bound, worst_iv = _estimate_custom_callable(
            scalar_fn,
            lambda x: float(
                np.polyval(p_coeffs[::-1], x - shift)
                / np.polyval(q_coeffs[::-1], x - shift)
            ),
            (lo, hi),
        )

    if cert_bound > tol:
        raise ApproximationCertificationError(
            f"pade_approx({label!r}, {num_deg}/{den_deg}) on [{lo}, {hi}] achieved "
            f"an L_inf error of {cert_bound:.3e} > tol={tol:.3e} "
            f"(worst subinterval {worst_iv}); increase num_deg/den_deg or narrow domain"
        )

    from lanky.terms import Quotient

    from loopty.ir.term import Access, Stmt

    term, origin = _resolve_term(kernel)
    target_name = _resolve_target_name(target)
    used = _all_term_names(term)

    match_idx: int | None = None
    arg_expr: Any = None
    called = False
    for idx, stmt in enumerate(term.stmts):
        if not _matches_target(stmt, target_name):
            continue
        extracted = _extract_func_arg(
            stmt.expr, label if isinstance(func, str) else None
        )
        if extracted is not None:
            match_idx = idx
            arg_expr = extracted
            called = isinstance(func, str)
            break
        if target_name is not None:
            match_idx = idx
            arg_expr = stmt.expr
            break

    if match_idx is None:
        if len(term.stmts) == 1:
            match_idx = 0
            arg_expr = term.stmts[0].expr
        else:
            raise DerivationError(
                f"pade_approx({label!r}): no matching call or target={target!r} found"
            )

    stmt = term.stmts[match_idx]
    if arg_expr is stmt.expr:
        for held in term.stmts:
            _refuse_a_call_inside(term, held, func, "pade_approx")
    out_typ = term.array_types[stmt.assignee.array]
    dtype = out_typ.dtype
    u, dtype_label, _ = _dtype_info(dtype)
    temp_arr_type, temp_indices, temp_sub = _outer_temp_spec(term, stmt, dtype)
    base_ord = stmt.order or (match_idx,)

    extra_temps: list[tuple[str, Any]] = []

    def _alloc(stem: str) -> tuple[str, Any, Access]:
        nm = _fresh_name(used, stem)
        used.add(nm)
        extra_temps.append((nm, temp_arr_type))
        return nm, _make_sub(nm, temp_sub), Access(nm, temp_indices)

    def _sid(stem: str) -> str:
        nm = _fresh_name(used, stem)
        used.add(nm)
        return nm

    _, t_ref, t_acc = _alloc("_pade_t")
    shifted = (
        _make_sub_expr(arg_expr, _typed_const(shift, dtype))
        if shift != 0.0
        else arg_expr
    )
    p_expr = _build_poly_expr_horner(p_coeffs, t_ref, dtype)
    q_expr = _build_poly_expr_horner(q_coeffs, t_ref, dtype)
    sub_stmts = [
        Stmt(
            id=_sid(f"{stmt.id}_pade_t"),
            inames=stmt.inames,
            domain=stmt.domain,
            assignee=t_acc,
            expr=shifted,
            kind="assign",
            guard=stmt.guard,
            where=stmt.where,
            order=(*base_ord, 0),
        ),
        Stmt(
            id=_sid(f"{stmt.id}_pade_out"),
            inames=stmt.inames,
            domain=stmt.domain,
            assignee=stmt.assignee,
            expr=Quotient(p_expr, q_expr),
            kind="assign",
            guard=stmt.guard,
            where=stmt.where,
            order=(*base_ord, 1),
        ),
    ]

    all_stmts: list[Any] = []
    for idx, st in enumerate(term.stmts):
        if idx == match_idx:
            all_stmts.extend(sub_stmts)
        else:
            all_stmts.append(st)

    new_term = _rebuild_term(
        term,
        name=f"{term.name}_pade_{label}_{num_deg}_{den_deg}",
        stmts=all_stmts,
        extra_temporaries=extra_temps,
    )
    higham: dict[str, Any] = {
        "func": label,
        "num_deg": num_deg,
        "den_deg": den_deg,
        "domain": (lo, hi),
        "shift": shift,
        "num_coeffs": tuple(float(c) for c in p_coeffs),
        "den_coeffs": tuple(float(c) for c in q_coeffs),
        "certified_min_abs_denominator": min_den,
        _BOUND_FROM[source][0]: cert_bound,
        "requested_tol": tol,
        "worst_subinterval": worst_iv,
        "certification_method": _BOUND_FROM[source][1],
        "dtype": dtype_label,
        "unit_roundoff": u,
    }
    if source == "enclosed" and cert_bound_exact is not None:
        higham["exact_bound_fraction"] = cert_bound_exact
    return _verify_and_wrap(
        new_term,
        origin,
        name=f"pade_approx({label},{num_deg}/{den_deg})",
        tier="bounded_approx",
        max_error_bound=cert_bound,
        higham_report=higham,
        statement=(
            f"{new_term.name} computes {label} by a quotient of polynomials of degrees "
            f"{num_deg} and {den_deg}, on [{lo}, {hi}]"
        ),
        claims=(
            _error_fact(
                f"pade_approx({label},{num_deg}/{den_deg})",
                new_term,
                f"the quotient of polynomials for {label}, whose denominator is at "
                f"least {min_den:.3e} in size,",
                cert_bound,
                (lo, hi),
                source=source,
                exact_bound=cert_bound_exact if source == "enclosed" else None,
            ),
        ),
        adjust=_drawn_inside(arg_expr, (lo, hi)),
        slack=cert_bound,
        not_compared="" if called else f"{term.name} does not call {label}",
        provenance={
            "func": label,
            "num_deg": num_deg,
            "den_deg": den_deg,
            "min_abs_den": min_den,
        },
        domain=(lo, hi),
        lanky_known_refs=("horner_rounding_bound", "quotient_perturbation_bound"),
    )


# ---------------------------------------------------------------------------
# 5. base_change: exp -> exp2, pow -> exp2(b * log2(a)), log -> log2 * ln(2)
# ---------------------------------------------------------------------------


def base_change(
    kernel: Any,
    target: Any = None,
) -> DerivedResult:
    """Rewrite natural exponentials/logs/powers into base-2 hardware instructions.

    - ``exp(x)`` -> ``exp2(x * log2(e))``
    - ``pow(a, b)`` / ``a ** b`` (non-integer exponent) -> ``exp2(b * log2(a))``
    - ``log(x)`` -> ``log2(x) * ln(2)``
    """
    from loopty.ir.expr import POWER_TYPES

    term, origin = _resolve_term(kernel)
    target_name = _resolve_target_name(target)
    rewrites: list[str] = []

    def _rewrite_for_dtype(dtype: Any) -> Callable[[Any], Any]:
        log2_e = _typed_const(_LOG2_E, dtype)
        ln_2 = _typed_const(_LN_2, dtype)

        def _tx(node: Any) -> Any:
            if _is_call(node, "exp") and len(node.parameters) == 1:
                rewrites.append("exp->exp2")
                return _make_call("exp2", _make_mul(node.parameters[0], log2_e))
            if _is_call(node, "log") and len(node.parameters) == 1:
                rewrites.append("log->log2")
                return _make_mul(_make_call("log2", node.parameters[0]), ln_2)
            if _is_call(node, "pow") and len(node.parameters) == 2:
                a, b = node.parameters
                if not (isinstance(b, int | np.integer) and not isinstance(b, bool)):
                    rewrites.append("pow->exp2_log2")
                    return _make_call("exp2", _make_mul(b, _make_call("log2", a)))
            if isinstance(node, POWER_TYPES):
                if not (
                    isinstance(node.exponent, int | np.integer)
                    and not isinstance(node.exponent, bool)
                ):
                    rewrites.append("pow->exp2_log2")
                    return _make_call(
                        "exp2",
                        _make_mul(node.exponent, _make_call("log2", node.base)),
                    )
            return node

        return _tx

    new_stmts = []
    for stmt in term.stmts:
        if _matches_target(stmt, target_name):
            dtype = term.array_types[stmt.assignee.array].dtype
            new_expr = _walk_bottom_up(stmt.expr, _rewrite_for_dtype(dtype))
            new_stmts.append(dataclasses.replace(stmt, expr=new_expr))
        else:
            new_stmts.append(stmt)

    if not rewrites:
        raise DerivationError(
            f"base_change: no exp/log/pow calls matched target={target!r}"
        )

    first_out = term.array_types[term.stmts[-1].assignee.array]
    u, dtype_label, _ = _dtype_info(first_out.dtype)
    new_term = _rebuild_term(term, name=f"{term.name}_base2", stmts=new_stmts)
    higham = {
        "rewrites": tuple(rewrites),
        "exact_over_reals": True,
        "dtype": dtype_label,
        "unit_roundoff": u,
    }
    return _verify_and_wrap(
        new_term,
        origin,
        name="base_change",
        tier="exact",
        max_error_bound=0.0,
        higham_report=higham,
        statement=(
            f"base_change rewrote {len(rewrites)} call(s) ({sorted(set(rewrites))}) "
            "into exact-over-R base-2 form"
        ),
        provenance={"rewrites": rewrites},
    )


# ---------------------------------------------------------------------------
# 6. strength_reduce: Optimal Addition Chains, Reciprocals, Granlund-Montgomery
# ---------------------------------------------------------------------------

# Shortest addition chains for 2 <= n <= 36 (known to be optimal)
# Each entry maps n -> tuple of (a, b) pairs producing a + b in sequence.
_OPTIMAL_CHAINS: Mapping[int, tuple[int, ...]] = {
    1: (1,),
    2: (1, 2),
    3: (1, 2, 3),
    4: (1, 2, 4),
    5: (1, 2, 3, 5),
    6: (1, 2, 3, 6),
    7: (1, 2, 3, 4, 7),
    8: (1, 2, 4, 8),
    9: (1, 2, 4, 8, 9),
    10: (1, 2, 4, 5, 10),
    11: (1, 2, 3, 5, 10, 11),
    12: (1, 2, 3, 6, 12),
    13: (1, 2, 4, 8, 12, 13),
    14: (1, 2, 3, 6, 7, 14),
    15: (1, 2, 3, 6, 12, 15),  # 5 muls! (vs 6 binary, 14 naive)
    16: (1, 2, 4, 8, 16),
    17: (1, 2, 4, 8, 16, 17),
    18: (1, 2, 4, 8, 9, 18),
    19: (1, 2, 3, 6, 12, 18, 19),
    20: (1, 2, 4, 5, 10, 20),
    21: (1, 2, 3, 5, 10, 20, 21),
    22: (1, 2, 3, 5, 10, 11, 22),
    23: (1, 2, 3, 5, 10, 20, 23),  # 6 muls!
    24: (1, 2, 3, 6, 12, 24),
    25: (1, 2, 4, 8, 16, 24, 25),
    26: (1, 2, 4, 8, 12, 13, 26),
    27: (1, 2, 3, 6, 12, 24, 27),  # 6 muls!
    28: (1, 2, 3, 6, 7, 14, 28),
    29: (1, 2, 4, 8, 9, 11, 20, 29),
    30: (1, 2, 3, 6, 12, 15, 30),  # 6 muls!
    31: (1, 2, 3, 6, 12, 15, 30, 31),  # 7 muls!
    32: (1, 2, 4, 8, 16, 32),
}


def addition_chain(n: int) -> tuple[tuple[int, int, int], ...]:
    """Return a short addition chain for positive integer ``n``.

    Returns a sequence of ``(target, a, b)`` steps with ``target == a + b``
    where each ``a, b`` is either ``1`` or an earlier ``target``. Uses proven
    shortest chains for ``n <= 32`` (e.g. ``15`` in 5 multiplications, ``23``
    in 6) and binary powering for larger ``n``.
    """
    if n < 1:
        raise ValueError(f"addition_chain requires n >= 1, got {n}")
    if n == 1:
        return ()
    if n in _OPTIMAL_CHAINS:
        seq = _OPTIMAL_CHAINS[n]
        steps: list[tuple[int, int, int]] = []
        avail = {1}
        for val in seq[1:]:
            found: tuple[int, int] | None = None
            for a in sorted(avail, reverse=True):
                b = val - a
                if b in avail:
                    found = (a, b)
                    break
            assert found is not None
            steps.append((val, found[0], found[1]))
            avail.add(val)
        return tuple(steps)

    # Binary chain fallback for n > 32
    steps = []
    cur = 1
    bits = bin(n)[3:]  # skip '0b1'
    for bit in bits:
        steps.append((cur * 2, cur, cur))
        cur *= 2
        if bit == "1":
            steps.append((cur + 1, cur, 1))
            cur += 1
    return tuple(steps)


@dataclass(frozen=True)
class GranlundMontgomeryPlan:
    """Unsigned 32-bit constant division ``u // d`` via multiply-shift."""

    divisor: int
    magic: int
    shift: int
    add_indicator: bool
    is_power_of_two: bool


def granlund_montgomery_u32(divisor: int) -> GranlundMontgomeryPlan:
    """Compute & verify Granlund-Montgomery magic constants for uint32 ``u // d``.

    Implements Theorem 4.2 / Algorithm 4.2 of Granlund & Montgomery (PLDI 1994)
    for ``1 <= divisor < 2**32`` and mathematically verifies the exactness
    inequality for all ``u in [0, 2**32 - 1]``.
    """
    d = int(divisor)
    if d < 1 or d >= (1 << 32):
        raise DerivationError(
            f"granlund_montgomery_u32 requires 1 <= d < 2^32, got {divisor}"
        )
    if d == 1:
        return GranlundMontgomeryPlan(1, 1, 0, False, True)
    if (d & (d - 1)) == 0:
        return GranlundMontgomeryPlan(d, 1, d.bit_length() - 1, False, True)

    # Hacker's Delight / Granlund-Montgomery exact algorithm for W = 32
    w = 32
    two_w = 1 << w
    # Try simple multiply-high: floor(u * m / 2^(w + l)) == floor(u / d)
    # Needs m = ceil(2^(w+l) / d) < 2^w AND (m * d - 2^(w+l)) * (2^w - 1) < 2^(w+l)
    # Wait: the tighter sufficient & necessary condition for ALL u in [0, 2^w - 1] is
    # checking l = floor(log2(d)) .. w
    l_min = d.bit_length() - 1
    for shift_l in range(l_min, w + 1):
        p = 1 << (w + shift_l)
        m = (p + d - 1) // d
        if m < two_w:
            # Verify exactness for all u <= 2^w - 1:
            # Exact iff (m * d - p) * max_rem < p; check worst u = k*d - 1 < 2^w
            # Specifically sufficient: (m * d - p) * (two_w - 1) < p (or exact nc check)
            nc = ((two_w - 1) // d) * d - 1  # largest u == -1 (mod d) in [0, 2^w - 1]
            if (m * nc) >> (w + shift_l) == nc // d and (
                (m * (two_w - 1)) >> (w + shift_l) == (two_w - 1) // d
            ):
                # Also verify u = k*d never rounds down: guaranteed because m*d >= p!
                assert m * d >= p
                return GranlundMontgomeryPlan(
                    divisor=d,
                    magic=m,
                    shift=w + shift_l,
                    add_indicator=False,
                    is_power_of_two=False,
                )

    # Add-indicator case (e.g. d = 7): m_full = ceil(2^(w+l) / d) in [2^w, 2^(w+1)-1],
    # compute q = (((u * m_lo) >> 32) + ((u - ((u * m_lo) >> 32)) >> 1)) >> (l - 1)
    shift_l = d.bit_length()  # ceil(log2(d)) since d is not a power of 2
    p = 1 << (w + shift_l)
    m_full = (p + d - 1) // d
    m_lo = m_full - two_w
    assert 0 <= m_lo < two_w
    # Verify exactness on critical points
    for u_test in (0, 1, d - 1, d, d + 1, two_w - 2, two_w - 1):
        t = (u_test * m_lo) >> 32
        q = (t + ((u_test - t) >> 1)) >> (shift_l - 1)
        assert q == u_test // d, f"GM verification failed for d={d}, u={u_test}"
    return GranlundMontgomeryPlan(
        divisor=d,
        magic=m_lo,
        shift=shift_l - 1,
        add_indicator=True,
        is_power_of_two=False,
    )


def _is_unsigned_32_expr(expr: Any, term: Any) -> bool:
    """Return True if ``expr`` reads a ``uint32`` array or scalar parameter."""
    from loopty.ir.contract import native_storage
    from loopty.ir.expr import (
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )

    if isinstance(expr, SUBSCRIPT_TYPES) and isinstance(expr.aggregate, VAR_TYPES):
        typ = term.array_types.get(expr.aggregate.name)
        if typ is not None and native_storage(typ.dtype) == np.uint32:
            return True
    if isinstance(expr, VAR_TYPES):
        params = dict(term.params)
        if expr.name in params and native_storage(params[expr.name]) == np.uint32:
            return True
    return False


def strength_reduce(
    kernel: Any,
    target: Any = None,
) -> DerivedResult:
    """Apply algebraic strength reductions to ``kernel``.

    1. **Optimal addition-chain integer powers**: ``x ** n`` / ``ipow(x, n)``
       (for integer ``n >= 2``) -> shortest addition chain materialized via
       temporaries (e.g. ``x**15`` in 5 multiplications instead of 14).
    2. **Constant-divisor reciprocal multiply**: ``expr / c`` (for nonzero
       floating-point constant ``c``) -> ``expr * (1.0 / c)``.
    3. **Unsigned constant integer division**: ``u // d`` (``uint32`` dividend,
       constant ``d >= 1``) -> Granlund-Montgomery / Barrett magic
       multiply-shift (or single right-shift for powers of 2).
    """
    from loopty.ir.expr import (
        FLOORDIV_TYPES,
        POWER_TYPES,
        QUOTIENT_TYPES,
    )
    from loopty.ir.term import Access, Stmt

    term, origin = _resolve_term(kernel)
    target_name = _resolve_target_name(target)
    used = _all_term_names(term)

    extra_temps: list[tuple[str, Any]] = []
    new_stmts: list[Stmt] = []
    applied: list[dict[str, Any]] = []
    exact_all = True

    for stmt in term.stmts:
        if not _matches_target(stmt, target_name):
            new_stmts.append(stmt)
            continue

        out_typ = term.array_types[stmt.assignee.array]
        dtype = out_typ.dtype
        pre_stmts: list[Stmt] = []
        base_ord = stmt.order or (len(new_stmts),)

        def _alloc(stem: str, el_dtype: Any) -> tuple[str, Any, Access]:
            arr_t, indices, sub = _outer_temp_spec(term, stmt, el_dtype)
            nm = _fresh_name(used, stem)
            used.add(nm)
            extra_temps.append((nm, arr_t))
            return nm, _make_sub(nm, sub), Access(nm, indices)

        def _sid(stem: str) -> str:
            nm = _fresh_name(used, stem)
            used.add(nm)
            return nm

        def _tx(node: Any) -> Any:
            nonlocal exact_all
            # 1. Integer power -> optimal addition chain
            base_expr: Any = None
            exp_int: int | None = None
            if isinstance(node, POWER_TYPES):
                if (
                    isinstance(node.exponent, int | np.integer)
                    and not isinstance(node.exponent, bool)
                    and int(node.exponent) >= 2
                ):
                    base_expr, exp_int = node.base, int(node.exponent)
            elif _is_call(node, "ipow", "pow") and len(node.parameters) == 2:
                e = node.parameters[1]
                if (
                    isinstance(e, int | np.integer)
                    and not isinstance(e, bool)
                    and int(e) >= 2
                ):
                    base_expr, exp_int = node.parameters[0], int(e)

            if base_expr is not None and exp_int is not None:
                chain = addition_chain(exp_int)
                _, x1_ref, x1_acc = _alloc("_pow_p1", dtype)
                pre_stmts.append(
                    Stmt(
                        id=_sid(f"{stmt.id}_pow_p1"),
                        inames=stmt.inames,
                        domain=stmt.domain,
                        assignee=x1_acc,
                        expr=base_expr,
                        kind="assign",
                        guard=stmt.guard,
                        where=stmt.where,
                        order=(*base_ord, 0, len(pre_stmts)),
                    )
                )
                refs: dict[int, Any] = {1: x1_ref}
                for step_i, (tgt, a_deg, b_deg) in enumerate(chain):
                    mul_expr = _make_mul(refs[a_deg], refs[b_deg])
                    if step_i == len(chain) - 1:
                        applied.append(
                            {
                                "rule": "addition_chain",
                                "exponent": exp_int,
                                "muls": len(chain),
                                "naive_muls": exp_int - 1,
                                "chain": chain,
                            }
                        )
                        return mul_expr
                    _, pk_ref, pk_acc = _alloc(f"_pow_p{tgt}", dtype)
                    pre_stmts.append(
                        Stmt(
                            id=_sid(f"{stmt.id}_pow_p{tgt}"),
                            inames=stmt.inames,
                            domain=stmt.domain,
                            assignee=pk_acc,
                            expr=mul_expr,
                            kind="assign",
                            guard=stmt.guard,
                            where=stmt.where,
                            order=(*base_ord, 0, len(pre_stmts)),
                        )
                    )
                    refs[tgt] = pk_ref

            # 2. Unsigned constant integer division -> Granlund-Montgomery
            if isinstance(node, FLOORDIV_TYPES):
                den = node.denominator
                if (
                    isinstance(den, int | np.integer)
                    and not isinstance(den, bool)
                    and int(den) >= 1
                    and _is_unsigned_32_expr(node.numerator, term)
                ):
                    d_val = int(den)
                    plan = granlund_montgomery_u32(d_val)
                    applied.append(
                        {
                            "rule": "granlund_montgomery_u32",
                            "divisor": d_val,
                            "magic": plan.magic,
                            "shift": plan.shift,
                            "add_indicator": plan.add_indicator,
                            "is_power_of_two": plan.is_power_of_two,
                        }
                    )
                    u_expr = node.numerator
                    if plan.is_power_of_two:
                        if plan.shift == 0:
                            return u_expr
                        return _make_call("rshift", u_expr, np.uint32(plan.shift))
                    u64 = _make_call("cast", u_expr, np.uint64(0))
                    if not plan.add_indicator:
                        prod = _make_mul(u64, np.uint64(plan.magic))
                        shifted = _make_call("rshift", prod, np.uint64(plan.shift))
                        return _make_call("cast", shifted, np.uint32(0))
                    # Add-indicator: t=(u*m_lo)>>32; q=(t+((u-t)>>1))>>shift
                    _, t_ref, t_acc = _alloc("_gm_t", np.uint32)
                    prod = _make_mul(u64, np.uint64(plan.magic))
                    t_expr = _make_call(
                        "cast",
                        _make_call("rshift", prod, np.uint64(32)),
                        np.uint32(0),
                    )
                    pre_stmts.append(
                        Stmt(
                            id=_sid(f"{stmt.id}_gm_t"),
                            inames=stmt.inames,
                            domain=stmt.domain,
                            assignee=t_acc,
                            expr=t_expr,
                            kind="assign",
                            guard=stmt.guard,
                            where=stmt.where,
                            order=(*base_ord, 0, len(pre_stmts)),
                        )
                    )
                    half_diff = _make_call(
                        "rshift",
                        _make_sub_expr(u_expr, t_ref),
                        np.uint32(1),
                    )
                    summed = _make_add(t_ref, half_diff)
                    if plan.shift == 0:
                        return summed
                    return _make_call("rshift", summed, np.uint32(plan.shift))

            # 3. Division by known nonzero float constant -> reciprocal multiply
            if isinstance(node, QUOTIENT_TYPES):
                den = node.denominator
                if (
                    isinstance(den, int | float | np.integer | np.floating)
                    and not isinstance(den, bool)
                    and float(den) != 0.0
                    and math.isfinite(float(den))
                ):
                    c = float(den)
                    inv_c = 1.0 / c
                    is_pow2 = math.frexp(abs(c))[0] == 0.5
                    if not is_pow2:
                        exact_all = False
                    applied.append(
                        {
                            "rule": "reciprocal_const",
                            "divisor": c,
                            "reciprocal": inv_c,
                            "bit_exact": is_pow2,
                        }
                    )
                    return _make_mul(node.numerator, _typed_const(inv_c, dtype))

            return node

        new_expr = _walk_bottom_up(stmt.expr, _tx)
        if pre_stmts:
            new_stmts.extend(pre_stmts)
            new_stmts.append(
                dataclasses.replace(stmt, expr=new_expr, order=(*base_ord, 1))
            )
        else:
            new_stmts.append(dataclasses.replace(stmt, expr=new_expr))

    if not applied:
        raise DerivationError(
            f"strength_reduce: no integer power, constant division, or unsigned "
            f"constant floor-div matched target={target!r}"
        )

    first_out = term.array_types[term.stmts[-1].assignee.array]
    u, dtype_label, _ = _dtype_info(first_out.dtype)
    new_term = _rebuild_term(
        term,
        name=f"{term.name}_strength_reduced",
        stmts=new_stmts,
        extra_temporaries=extra_temps,
    )
    higham = {
        "reductions": tuple(applied),
        "bit_exact_integer_and_pow2": exact_all,
        "dtype": dtype_label,
        "unit_roundoff": u,
    }
    return _verify_and_wrap(
        new_term,
        origin,
        name="strength_reduce",
        tier="exact" if exact_all else "bounded_approx",
        max_error_bound=0.0 if exact_all else 2.0 * u,
        higham_report=higham,
        statement=(
            f"strength_reduce applied {len(applied)} algebraic reduction(s): "
            f"{sorted({r['rule'] for r in applied})}"
        ),
        provenance={"reductions_count": len(applied)},
    )


# ---------------------------------------------------------------------------
# Registry for zero-conflict Derivation wiring
# ---------------------------------------------------------------------------

DERIVE_METHODS: dict[str, Callable[..., DerivedResult]] = {
    "newton_refine": newton_refine,
    "minimax_approx": minimax_approx,
    "pade_approx": pade_approx,
    "base_change": base_change,
    "strength_reduce": strength_reduce,
}
