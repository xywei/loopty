"""Where a downward recurrence may start: Miller's method with a checked first index.

:func:`downward_start` reads one step of the recurrence from the Python function that
the kernel calls, bounds its coefficients on a range of points with exact fractions,
and gives the lowest start that keeps the neglected tail under a tolerance. The rule it
applies is ``lanky.known.downward_recurrence_start``. It is about exact numbers.

Its error in other forms: F. W. J. Olver, J. Res. NBS 71B (1967), 111-129, eq. (5.01),
and W. Gautschi, SIAM Review 9 (1967), 24-82, eq. (3.15).
"""

from __future__ import annotations

import functools
import inspect
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from numbers import Rational
from typing import Any

from loopty.derive._core import DerivationRefusal

__all__ = ["DownwardStart", "downward_start"]

#: Fractions are rounded outward to this many binary digits, which keeps them short.
_DIGITS = 96
#: A start further than this above the last wanted index is not searched for.
_SEARCH = 2000
#: The largest finite number of ``Real``, FP64.
_LARGEST = Fraction(math.ldexp(2.0 - 2.0**-52, 1023))


def _short(x: Fraction, up: bool) -> Fraction:
    """``x`` rounded up or down to a short fraction."""
    if x.numerator.bit_length() <= _DIGITS and x.denominator.bit_length() <= _DIGITS:
        return x
    shift = _DIGITS - (abs(x.numerator).bit_length() - x.denominator.bit_length())
    scaled = x * Fraction(2) ** shift
    whole = math.ceil(scaled) if up else math.floor(scaled)
    return whole / Fraction(2) ** shift


def _sqrt_exact(x: Fraction, up: bool) -> Fraction:
    """Outward-rounded rational bound on ``sqrt(x)`` for ``x >= 0``."""
    if x == 0:
        return Fraction(0)
    lead = x.numerator.bit_length() - x.denominator.bit_length()
    shift = max(0, _DIGITS - lead // 2)
    num = x.numerator << (2 * shift)
    den = x.denominator
    q, rem = divmod(num, den)
    root = math.isqrt(q)
    if up and (root * root < q or rem != 0):
        root += 1
    return _short(Fraction(root, 1 << shift), up)


class _Interval:
    """All numbers from ``low`` to ``high``, with exact ends."""

    __slots__ = ("high", "low")

    def __init__(self, low: Fraction, high: Fraction) -> None:
        self.low, self.high = _short(low, False), _short(high, True)

    def __add__(self, other: _Interval) -> _Interval:
        return _Interval(self.low + other.low, self.high + other.high)

    def __neg__(self) -> _Interval:
        return _Interval(-self.high, -self.low)

    def __mul__(self, other: _Interval) -> _Interval:
        ends = [a * b for a in (self.low, self.high) for b in (other.low, other.high)]
        return _Interval(min(ends), max(ends))

    def __contains__(self, x: int) -> bool:
        return self.low <= x <= self.high

    def inverse(self) -> _Interval:
        return _Interval(1 / self.high, 1 / self.low)

    def sqrt(self) -> _Interval:
        if self.low < 0:
            raise _Reading("it takes the square root of a number that may be negative")
        return _Interval(_sqrt_exact(self.low, False), _sqrt_exact(self.high, True))

    @property
    def size(self) -> Fraction:
        """The largest absolute value."""
        return max(abs(self.low), abs(self.high))

    @property
    def least(self) -> Fraction:
        """The smallest absolute value."""
        return Fraction(0) if 0 in self else min(abs(self.low), abs(self.high))


_ZERO = _Interval(Fraction(0), Fraction(0))
_ONE = _Interval(Fraction(1), Fraction(1))


class _Reading(Exception):
    """What the step does that is not read here."""


def _exact(x: Any) -> Fraction:
    """A number as a fraction. A float is its binary value."""
    if isinstance(x, bool) or not isinstance(x, Rational | float):
        try:
            x = float(x)
        except (TypeError, ValueError):
            raise _Reading(f"it uses {x!r}, which is not a number") from None
    if isinstance(x, float) and not math.isfinite(x):
        raise _Reading(f"it uses {x!r}")
    return Fraction(x)


class _Linear:
    """``one + here * y[n] + above * y[n + 1]``, each part an interval.

    The step runs on these, so that it is read and not trusted: what it returns is
    linear in the two values by construction, or the reading stops.
    """

    __slots__ = ("above", "here", "one")

    def __init__(self, one: Any, here: Any = _ZERO, above: Any = _ZERO) -> None:
        self.one, self.here, self.above = one, here, above

    @staticmethod
    def of(x: Any) -> _Linear:
        if isinstance(x, _Linear):
            return x
        exact = _exact(x)
        return _Linear(_Interval(exact, exact))

    @property
    def is_number(self) -> bool:
        return self.here is _ZERO and self.above is _ZERO

    def _times(self, by: _Interval) -> _Linear:
        if self.is_number:
            return _Linear(self.one * by)
        return _Linear(self.one * by, self.here * by, self.above * by)

    def __add__(self, other: Any) -> _Linear:
        other = _Linear.of(other)
        if self.is_number and other.is_number:
            return _Linear(self.one + other.one)
        return _Linear(
            self.one + other.one, self.here + other.here, self.above + other.above
        )

    __radd__ = __add__

    def __neg__(self) -> _Linear:
        return self._times(-_ONE)

    def __pos__(self) -> _Linear:
        return self

    def __sub__(self, other: Any) -> _Linear:
        return self + (-_Linear.of(other))

    def __rsub__(self, other: Any) -> _Linear:
        return _Linear.of(other) + (-self)

    def __mul__(self, other: Any) -> _Linear:
        other = _Linear.of(other)
        if other.is_number:
            return self._times(other.one)
        if self.is_number:
            return other._times(self.one)
        raise _Reading("it multiplies two values of the recurrence")

    __rmul__ = __mul__

    def __truediv__(self, other: Any) -> _Linear:
        other = _Linear.of(other)
        if not other.is_number:
            raise _Reading("it divides by a value of the recurrence")
        if 0 in other.one:
            raise _Reading("it divides by a number that may be 0 on this range")
        return self._times(other.one.inverse())

    def __rtruediv__(self, other: Any) -> _Linear:
        return _Linear.of(other) / self

    def sqrt(self) -> _Linear:
        if not self.is_number:
            raise _Reading("it takes the square root of a value of the recurrence")
        return _Linear(self.one.sqrt())

    def __array_ufunc__(
        self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any
    ) -> Any:
        if (
            method == "__call__"
            and len(inputs) == 1
            and not kwargs
            and getattr(ufunc, "__name__", None) == "sqrt"
        ):
            return _Linear.of(inputs[0]).sqrt()
        return NotImplemented

    def __pow__(self, power: Any) -> _Linear:
        if (isinstance(power, float) and power == 0.5) or (
            isinstance(power, Rational) and power == Fraction(1, 2)
        ):
            return self.sqrt()
        if not isinstance(power, int) or isinstance(power, bool) or power < 0:
            raise _Reading(f"it raises to the power {power!r}")
        out = _Linear(_ONE)
        for _ in range(power):
            out = out * self
        return out

    def __bool__(self) -> bool:
        raise _Reading("it asks for the truth of a value")

    def _compared(self, other: Any) -> Any:
        raise _Reading("it compares values")

    __lt__ = __le__ = __gt__ = __ge__ = _compared
    __eq__ = _compared  # type: ignore[assignment]
    __hash__ = None  # type: ignore[assignment]

    def _function(self, *_args: Any) -> Any:
        raise _Reading("it calls a function; only +, -, *, / and whole powers are read")

    __float__ = __int__ = __index__ = __abs__ = _function


def _say(x: Fraction, up: bool = True) -> str:
    """``x`` with two digits, rounded up or down so that the text stays true."""
    if x == 0:
        return "0"
    if x < 0:
        return f"-{_say(-x, not up)}"
    exponent = math.floor(
        (x.numerator.bit_length() - x.denominator.bit_length()) * math.log10(2)
    )
    while x >= Fraction(10) ** (exponent + 1):
        exponent += 1
    while x < Fraction(10) ** exponent:
        exponent -= 1
    scaled = x / Fraction(10) ** (exponent - 1)
    digits = math.ceil(scaled) if up else math.floor(scaled)
    if digits == 100:
        digits, exponent = 10, exponent + 1
    if -4 <= exponent <= 5:
        return f"{float(digits * Fraction(10) ** (exponent - 1)):g}"
    head = f"{digits // 10}.{digits % 10}".removesuffix(".0")
    return f"{head}e{exponent}"


@functools.cache
def _evidence() -> str:
    """Who checked the rule, as lanky says it."""
    from lanky import check
    from lanky.known import downward_recurrence_start as rule

    ledger = check(rule)
    status = str(ledger[rule.fact().id].status.value)
    said = "proved in Lean" if status == "proved" else status
    return f"{said}, lanky.known.downward_recurrence_start"


@dataclass(frozen=True)
class DownwardStart:
    """A start index, what was found out about it, and what was taken on trust.

    It stands for its ``index`` where Python wants a whole number.
    """

    #: The loop starts from ``y[index] = 1`` and ``y[index + 1] = 0``.
    index: int
    #: The last index whose value is within ``tol``.
    last: int
    tol: float
    #: The neglected tail before the division by ``y[0]``, at most.
    tail: Fraction
    #: ``y[0]`` has at least this size.
    divisor: Fraction
    #: The caller said so. Otherwise it was computed for the whole range.
    divisor_assumed: bool
    #: No value of the loop is larger than this.
    largest: Fraction
    bound: Fraction
    ranges: tuple[tuple[str, float, float], ...]
    #: Which index normalizes the solution (``0`` for ``y[0]``, ``1`` for ``y[1]``).
    divisor_index: int = 0
    #: IEEE rounding-growth bound along the loop, when ``bits`` was given.
    rounding: Fraction | None = None
    #: IEEE significand precision in bits (e.g. ``53`` for FP64, ``24`` for FP32).
    bits: int | None = None

    def __index__(self) -> int:
        return self.index

    __int__ = __index__

    @property
    def evidence(self) -> str:
        """What is known of the rule: ``proved in Lean`` or ``assumed``, and why."""
        return _evidence()

    def __str__(self) -> str:
        said = _ranges_text(self.ranges)
        divisor = _say(self.divisor, up=False)
        d = self.divisor_index
        lines = [
            f"Start at n = {self.index}: y[n] * f[{d}] / y[{d}] is within "
            f"{self.tol:g} of "
            f"f[n] for n = 0 to {self.last}, in exact numbers{said}.",
            f"  tail: at most {_say(self.tail)}, before the division by y[{d}]",
            f"  rule: {self.evidence}",
            f"  assumed: abs(f[{self.index + 1}]) <= {_say(self.bound)} for the f you "
            "want. A solution that grows with n has no such bound, and a downward loop "
            "does not find it",
        ]
        if self.divisor_assumed:
            lines.append(
                f"  assumed: abs(y[{d}]) >= {divisor}. Check it in the kernel before "
                "the division"
            )
        else:
            lines.append(f"  y[{d}] has at least size {divisor}")
        lines.append(f"  no y[n] is larger than {_say(self.largest)}")
        if self.largest > _LARGEST:
            lines[-1] += ", which FP64 does not hold: the loop may overflow. Scale it"
        if self.rounding is not None and self.bits is not None:
            unit_name = (
                "FP64"
                if self.bits == 53
                else "FP32"
                if self.bits == 24
                else f"{self.bits}-bit"
            )
            lines.append(
                f"  rounding ({unit_name}): at most {_say(self.rounding)} more along "
                f"the loop and division by y[{d}]"
            )
        else:
            lines.append("  Rounding is not part of this.")
        return "\n".join(lines)


def _ranges_text(ranges: Sequence[tuple[str, float, float]]) -> str:
    said = " and ".join(f"{name} from {lo:g} to {hi:g}" for name, lo, hi in ranges)
    return f", for {said}" if said else ""


def _coefficients(
    step: Callable[..., Any], n: int, points: Sequence[_Interval]
) -> tuple[_Interval, _Interval]:
    """``a`` and ``b`` of ``y[n - 1] = a * y[n] - b * y[n + 1]`` on the whole range."""
    index = _Interval(Fraction(n), Fraction(n))
    try:
        out = _Linear.of(
            step(
                _Linear(index),
                *(_Linear(point) for point in points),
                _Linear(_ZERO, _ONE, _ZERO),
                _Linear(_ZERO, _ZERO, _ONE),
            )
        )
        if out.one.size != 0:
            raise _Reading("it adds a term without y[n] or y[n + 1]")
    except (_Reading, TypeError) as why:
        name = getattr(step, "__name__", "step")
        what = why if isinstance(why, _Reading) else f"it stops with: {why}"
        raise DerivationRefusal(
            f"downward_start reads y[n - 1] = a * y[n] - b * y[n + 1] from {name}, and "
            f"at n = {n} {what}"
        ) from None
    return out.here, -out.above


def _divisors_0_1(
    a: Sequence[_Interval], b: Sequence[_Interval], start: int
) -> tuple[tuple[Fraction, int], tuple[Fraction, int]]:
    """Lower bounds on ``|y[0]|`` and ``|y[1]|``, or 0 with the first possible zero."""
    size, ratio = Fraction(1), _ZERO  # abs(y[n]) at least, and y[n + 1] / y[n]
    size1, zero1 = Fraction(1), 1
    for n in range(start, 0, -1):
        factor = a[n] + -(b[n] * ratio)  # y[n - 1] / y[n]
        if 0 in factor:
            if n == 1:
                return (Fraction(0), 0), (size1, 1)
            return (Fraction(0), n - 1), (Fraction(0), n - 1)
        size, ratio = _short(size * factor.least, False), factor.inverse()
        if n == 2:
            size1, zero1 = size, 1
    return (size, 0), (size1, zero1)


def _divisor(
    a: Sequence[_Interval], b: Sequence[_Interval], start: int
) -> tuple[Fraction, int]:
    """How small ``y[0]`` can be, or 0 with the first index that may be 0."""
    return _divisors_0_1(a, b, start)[0]


def _largest(a: Sequence[_Interval], b: Sequence[_Interval], start: int) -> Fraction:
    """A bound on every value of the loop."""
    top, here, above = Fraction(1), Fraction(1), Fraction(0)
    ratio: _Interval | None = _ZERO
    for n in range(start, 0, -1):
        below = a[n].size * here + b[n].size * above
        if ratio is not None:
            factor = a[n] + -(b[n] * ratio)
            below = min(below, factor.size * here)
            ratio = None if 0 in factor else factor.inverse()
        here, above = _short(below, True), here
        top = max(top, here)
    return top


def _rounding_growth(
    a: Sequence[_Interval],
    b: Sequence[_Interval],
    start: int,
    last: int,
    *,
    bits: int,
    divisor: Fraction,
    divisor_index: int,
    bound: Fraction,
) -> Fraction | None:
    """Outward-rounded upper bound on IEEE rounding error of ``y[n] * f[d] / y[d]``.

    Returns ``None`` if rounding error on ``y[d]`` can reach ``divisor``.
    """
    u = Fraction(1, 1 << bits)
    mag = [Fraction(0)] * (start + 2)
    err = [Fraction(0)] * (start + 2)
    mag[start] = Fraction(1)
    ratio: _Interval | None = _ZERO
    for n in range(start, 0, -1):
        here, above = mag[n], mag[n + 1]
        below = a[n].size * here + b[n].size * above
        if ratio is not None:
            factor = a[n] + -(b[n] * ratio)
            below = min(below, factor.size * here)
            ratio = None if 0 in factor else factor.inverse()
        mag[n - 1] = _short(below, True)
        # Propagated error + local rounding (coefficient + mul + sub <= 3 * u)
        prop = a[n].size * err[n] + b[n].size * err[n + 1]
        local = (
            3
            * u
            * (a[n].size * (here + err[n]) + b[n].size * (above + err[n + 1]))
        )
        err[n - 1] = _short(prop + local, True)

    d = divisor_index
    ed = err[d]
    md = mag[d]
    if divisor <= ed:
        return None
    denom = divisor * (divisor - ed)
    worst = Fraction(0)
    for n in range(0, last + 1):
        if n == d:
            # y[d] / y[d] * f[d]: at most 2 * u * bound from final mul/div
            step_err = _short(2 * u * bound, True)
        else:
            ratio_err = (err[n] * md + mag[n] * ed) / denom + (
                2 * u * mag[n] / (divisor - ed)
            )
            step_err = _short(ratio_err * bound, True)
        if step_err > worst:
            worst = step_err
    return worst


def _read_ranges(
    step: Callable[..., Any], ranges: dict[str, Any]
) -> tuple[list[_Interval], tuple[tuple[str, float, float], ...]]:
    names = list(inspect.signature(step).parameters)
    if len(names) < 3:
        raise TypeError(
            "downward_start(): the step takes n first and y[n], y[n + 1] last, as in "
            "def step(n, x, y1, y2)"
        )
    wanted = names[1:-2]
    if set(wanted) != set(ranges):
        raise TypeError(
            "downward_start(): the step has the arguments "
            f"{', '.join(wanted) or 'none'} between n and the two values, and ranges "
            "are given for "
            f"{', '.join(ranges) or 'none'}. Give each one, as in x=(0, 4)"
        )
    points, said = [], []
    for name in wanted:
        value = ranges[name]
        low, high = value if isinstance(value, tuple | list) else (value, value)
        try:
            ends = _exact(low), _exact(high)
        except _Reading:
            raise ValueError(
                f"downward_start(): {name}={value!r} is not a range of finite numbers"
            ) from None
        if ends[0] > ends[1]:
            raise ValueError(f"downward_start(): {name}={value!r} runs downward")
        points.append(_Interval(*ends))
        said.append((name, float(low), float(high)))
    return points, tuple(said)


def downward_start(
    step: Callable[..., Any],
    *,
    last: int,
    tol: float,
    bound: float,
    start: int | None = None,
    divisor: float | None = None,
    divisor_index: int | str = 0,
    bits: int | None = None,
    **ranges: Any,
) -> DownwardStart:
    """The lowest index from which a downward recurrence gives ``f[0], ..., f[last]``.

    ``step(n, x, y1, y2)`` is ``y[n - 1]`` from ``y1 = y[n]`` and ``y2 = y[n + 1]``. Use
    the same function in the kernel. The arguments between are data; give the range of
    each one, ``x=(0, 4)``. The kernel starts from ``y[start] = 1`` and
    ``y[start + 1] = 0``, runs down, and takes ``y[n] * f[d] / y[d]`` (where ``d`` is
    ``0`` by default, ``1`` for ``divisor_index=1``, or chosen automatically between
    ``0`` and ``1`` when ``divisor_index="auto"``). In exact numbers that is within
    ``tol`` of ``f[n]``. When ``bits`` (e.g. ``53`` for FP64 or ``24`` for FP32) is
    given, the exact IEEE rounding-growth bound along the loop is also checked against
    ``tol``.

    ``bound`` is a bound on ``abs(f[n])`` for every ``n`` above ``last``. It says which
    solution you want, and it is taken on trust.

    ``start`` checks an index of yours, and a wrong one is refused. ``divisor`` says how
    small ``y[d]`` may be, where the range alone does not: the kernel has to check it.
    """
    for name, count in (("last", last), ("start", start)):
        if count is not None and (
            isinstance(count, bool) or not isinstance(count, int) or count < 0
        ):
            raise ValueError(f"downward_start(): {name}={count!r} is not an index")
    if divisor_index not in (0, 1, "auto"):
        raise ValueError(
            "downward_start(): divisor_index must be 0, 1, or 'auto', "
            f"got {divisor_index!r}"
        )
    if bits is not None and (
        isinstance(bits, bool) or not isinstance(bits, int) or bits < 2
    ):
        raise ValueError(
            f"downward_start(): bits must be an integer >= 2, got {bits!r}"
        )
    sizes = {"tol": tol, "bound": bound}
    if divisor is not None:
        sizes["divisor"] = divisor
    for name, value in sizes.items():
        if not (math.isfinite(value) and value > 0):
            raise ValueError(f"downward_start(): {name} has to be a positive number")
    points, said = _read_ranges(step, ranges)

    a, b = [_ZERO], [_ZERO]
    growth = [Fraction(0), Fraction(1)]  # V of the rule for y[0]
    growth1 = [Fraction(0), Fraction(1)]  # V shifted by 1 for y[1]
    shrunk: list[Fraction] = []  # b[n] * ... * b[N], for n = 1 to last

    def reach(top: int) -> None:
        """Take the coefficients up to ``top`` into account."""
        for n in range(len(a), top + 1):
            here, above = _coefficients(step, n, points)
            a.append(here)
            b.append(above)
            if n < last:
                grown = here.size * growth[n] + b[n - 1].size * growth[n - 1]
                growth.append(_short(grown, True))
            if n >= 2 and n < last:
                m = n - 1
                grown1 = here.size * growth1[m] + b[n - 1].size * growth1[m - 1]
                growth1.append(_short(grown1, True))
            if n <= last:
                shrunk.append(Fraction(1))
            for k in range(len(shrunk)):
                shrunk[k] = _short(shrunk[k] * above.size, True)

    def tail_for(d: int) -> Fraction:
        """The largest ``V[n] * T[n]`` up to ``last`` normalizing by ``y[d]``."""
        if d == 0:
            worst = max(
                (growth[n] * shrunk[n - 1] for n in range(1, last + 1)),
                default=Fraction(0),
            )
            return worst * _exact(bound)
        # Normalizing by y[1]:
        # - n = 0: |y[0]*f[1]/y[1] - f[0]| = |b[1]|*|y[2]*f[1]/y[1] - f[2]| -> shrunk[0]
        # - n = 1: 0
        # - n = 2..last: growth1[n - 1] * shrunk[n - 1]
        terms = [shrunk[0]] if shrunk else []
        terms.extend(growth1[n - 1] * shrunk[n - 1] for n in range(2, last + 1))
        worst = max(terms, default=Fraction(0))
        return worst * _exact(bound)

    def evaluate_candidate(
        index: int,
    ) -> tuple[bool, Fraction, Fraction, int, int, Fraction | None]:
        (least0, zero0), (least1, zero1) = _divisors_0_1(a, b, index)
        if divisor is not None:
            d_choices = [0] if divisor_index in (0, "auto") else [1]
        elif divisor_index == "auto":
            # Prefer y[0] when nonzero and >= y[1], otherwise choose y[1] if larger
            if least0 > 0 and least0 >= least1:
                d_choices = [0, 1]
            elif least1 > 0:
                d_choices = [1, 0]
            else:
                d_choices = [0, 1]
        else:
            d_choices = [int(divisor_index)]

        best_fail: (
            tuple[bool, Fraction, Fraction, int, int, Fraction | None] | None
        ) = None
        tol_exact = _exact(tol)
        bound_exact = _exact(bound)
        for d in d_choices:
            left = tail_for(d)
            if divisor is not None:
                least, zero = _exact(divisor), d
            else:
                least, zero = (least0, zero0) if d == 0 else (least1, zero1)
            rnd: Fraction | None = None
            if least > 0 and bits is not None:
                rnd = _rounding_growth(
                    a,
                    b,
                    index,
                    last,
                    bits=bits,
                    divisor=least,
                    divisor_index=d,
                    bound=bound_exact,
                )
            ok = least > 0 and (
                (left <= tol_exact * least)
                if bits is None
                else (rnd is not None and left + rnd * least <= tol_exact * least)
            )
            cand = (ok, left, least, zero, d, rnd)
            if ok:
                return cand
            if best_fail is None:
                best_fail = cand
        assert best_fail is not None
        return best_fail

    def result(
        index: int,
        left: Fraction,
        least: Fraction,
        d: int,
        rnd: Fraction | None,
    ) -> DownwardStart:
        return DownwardStart(
            index,
            last,
            float(tol),
            left,
            least,
            divisor is not None,
            _largest(a, b, index),
            _exact(bound),
            said,
            divisor_index=d,
            rounding=rnd,
            bits=bits,
        )

    def lowest() -> DownwardStart:
        first = max(last + 1, len(a) - 1)
        last_rnd: Fraction | None = None
        for index in range(first, last + _SEARCH + 1):
            reach(index)
            good, left, least, zero, d, rnd = evaluate_candidate(index)
            last_rnd = rnd
            if good:
                return result(index, left, least, d, rnd)
            if least == 0 and left <= _exact(tol) * _exact(tol):
                raise DerivationRefusal(
                    f"downward_start: no bound for the division by y[{d}], since "
                    f"y[{zero}] may be 0{_ranges_text(said)}. Take a shorter range, or "
                    f"say divisor=0.1 if the kernel divides only where "
                    f"abs(y[{d}]) >= 0.1"
                )
            if (
                bits is not None
                and least > 0
                and left <= _exact(tol) * least / 100
                and (rnd is None or rnd > _exact(tol))
            ):
                rnd_text = "exceeds the divisor" if rnd is None else _say(rnd)
                raise DerivationRefusal(
                    f"downward_start: rounding growth in {bits}-bit arithmetic "
                    f"({rnd_text}) exceeds tol={tol:g}{_ranges_text(said)}; the "
                    "exact tail already shrinks below tol, so increasing start will "
                    "not reduce rounding error"
                )
        extra = (
            f" (rounding bound: {_say(last_rnd)})"
            if last_rnd is not None
            else ""
        )
        raise DerivationRefusal(
            f"downward_start: no start up to n = {last + _SEARCH} keeps the tail under "
            f"{tol:g}{_ranges_text(said)}{extra}. The tail does not shrink: b[n] is up "
            f"to {_say(b[-1].size)} and a[n] up to {_say(a[-1].size)} there. As "
            "far as these bounds show, no solution dies out as n grows, and a downward "
            "loop picks out none"
        )

    if start is None:
        return lowest()
    if start <= last:
        raise DerivationRefusal(
            f"downward_start: start={start} is not above last={last}. The loop "
            "computes y[start - 1] and below, so it does not reach every value you want"
        )
    reach(start)
    good, left, least, zero, d, rnd = evaluate_candidate(start)
    if good:
        return result(start, left, least, d, rnd)
    if least == 0:
        why = (
            f"y[{zero}] may be 0 on this range, and the division by y[{d}] has no bound"
        )
    elif bits is not None and (rnd is None or left + rnd * least > _exact(tol) * least):
        rnd_s = "exceeds the divisor" if rnd is None else _say(rnd)
        why = (
            f"the neglected tail ({_say(left / least)}) plus {bits}-bit rounding "
            f"({rnd_s}) exceeds tol {tol:g}"
        )
    else:
        why = (
            f"the neglected tail may be {_say(left)}, which is {_say(left / least)} "
            f"after the division by y[{d}], and tol is {tol:g}"
        )
    try:
        better = f"The next start that passes is {lowest().index}"
    except DerivationRefusal as none:
        better = str(none).removeprefix("downward_start: ")
        better = better[0].upper() + better[1:]
    raise DerivationRefusal(
        f"downward_start: start={start} is refused: {why}. {better}"
    )
