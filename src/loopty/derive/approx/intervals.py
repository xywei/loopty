"""Exact 128-bit outward-rounded interval enclosures for ``loopty.derive.approx``."""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np

from loopty.derive.accuracy import DerivationError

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
