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
    __array_ufunc__ = None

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

    def __pow__(self, power: Any) -> _Linear:
        if not isinstance(power, int) or power < 0:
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
    """Who checked the rule, as far as the installed lanky can tell."""
    from lanky import check, known

    rule = getattr(known, "downward_recurrence_start", None)
    if rule is None:
        return (
            "assumed. The lanky installed here does not have it; a newer one has it "
            "with a proof, as lanky.known.downward_recurrence_start"
        )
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
        lines = [
            f"Start at n = {self.index}: y[n] * f[0] / y[0] is within {self.tol:g} of "
            f"f[n] for n = 0 to {self.last}, in exact numbers{said}.",
            f"  tail: at most {_say(self.tail)}, before the division by y[0]",
            f"  rule: {self.evidence}",
            f"  assumed: abs(f[{self.index + 1}]) <= {_say(self.bound)} for the f you "
            "want. A solution that grows with n has no such bound, and a downward loop "
            "does not find it",
        ]
        if self.divisor_assumed:
            lines.append(
                f"  assumed: abs(y[0]) >= {divisor}. Check it in the kernel before the "
                "division"
            )
        else:
            lines.append(f"  y[0] has at least size {divisor}")
        lines.append(f"  no y[n] is larger than {_say(self.largest)}")
        if self.largest > _LARGEST:
            lines[-1] += ", which FP64 does not hold: the loop may overflow. Scale it"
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


def _divisor(
    a: Sequence[_Interval], b: Sequence[_Interval], start: int
) -> tuple[Fraction, int]:
    """How small ``y[0]`` can be, or 0 with the first index that may be 0."""
    size, ratio = Fraction(1), _ZERO  # abs(y[n]) at least, and y[n + 1] / y[n]
    for n in range(start, 0, -1):
        factor = a[n] + -(b[n] * ratio)  # y[n - 1] / y[n]
        if 0 in factor:
            return Fraction(0), n - 1
        size, ratio = _short(size * factor.least, False), factor.inverse()
    return size, 0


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
    **ranges: Any,
) -> DownwardStart:
    """The lowest index from which a downward recurrence gives ``f[0], ..., f[last]``.

    ``step(n, x, y1, y2)`` is ``y[n - 1]`` from ``y1 = y[n]`` and ``y2 = y[n + 1]``. Use
    the same function in the kernel. The arguments between are data; give the range of
    each one, ``x=(0, 4)``. The kernel starts from ``y[start] = 1`` and
    ``y[start + 1] = 0``, runs down, and takes ``y[n] * f[0] / y[0]``. In exact numbers
    that is within ``tol`` of ``f[n]``. The start is above ``last``, so the loop
    itself computes every value you want.

    ``bound`` is a bound on ``abs(f[n])`` for every ``n`` above ``last``. It says which
    solution you want, and it is taken on trust.

    ``start`` checks an index of yours, and a wrong one is refused. ``divisor`` says how
    small ``y[0]`` may be, where the range alone does not: the kernel has to check it.
    """
    for name, count in (("last", last), ("start", start)):
        if count is not None and (
            isinstance(count, bool) or not isinstance(count, int) or count < 0
        ):
            raise ValueError(f"downward_start(): {name}={count!r} is not an index")
    sizes = {"tol": tol, "bound": bound}
    if divisor is not None:
        sizes["divisor"] = divisor
    for name, value in sizes.items():
        if not (math.isfinite(value) and value > 0):
            raise ValueError(f"downward_start(): {name} has to be a positive number")
    points, said = _read_ranges(step, ranges)

    a, b = [_ZERO], [_ZERO]
    growth = [Fraction(0), Fraction(1)]  # V of the rule
    shrunk: list[Fraction] = []  # b[n] * ... * b[N], for n = 0 to last

    def reach(top: int) -> None:
        """Take the coefficients up to ``top`` into account."""
        for n in range(len(a), top + 1):
            here, above = _coefficients(step, n, points)
            a.append(here)
            b.append(above)
            if n < last:
                grown = here.size * growth[n] + b[n - 1].size * growth[n - 1]
                growth.append(_short(grown, True))
            if n <= last:
                shrunk.append(Fraction(1))
            for k in range(len(shrunk)):
                shrunk[k] = _short(shrunk[k] * above.size, True)

    def tail() -> Fraction:
        """The largest ``V[n] * T[n]`` for ``n`` up to ``last``."""
        worst = max(
            (growth[n] * shrunk[n - 1] for n in range(1, last + 1)), default=Fraction(0)
        )
        return worst * _exact(bound)

    def found(index: int) -> tuple[bool, Fraction, Fraction, int]:
        left = tail()
        if divisor is not None:
            least, zero = _exact(divisor), 0
        else:
            least, zero = _divisor(a, b, index)
        return least > 0 and left <= _exact(tol) * least, left, least, zero

    def result(index: int, left: Fraction, least: Fraction) -> DownwardStart:
        return DownwardStart(
            index, last, float(tol), left, least, divisor is not None,
            _largest(a, b, index), _exact(bound), said,
        )

    def lowest() -> DownwardStart:
        first = max(last + 1, len(a) - 1)
        for index in range(first, last + _SEARCH + 1):
            reach(index)
            good, left, least, zero = found(index)
            if good:
                return result(index, left, least)
            if least == 0 and left <= _exact(tol) * _exact(tol):
                raise DerivationRefusal(
                    f"downward_start: no bound for the division by y[0], since "
                    f"y[{zero}] may be 0{_ranges_text(said)}. Take a shorter range, or "
                    "say divisor=0.1 if the kernel divides only where abs(y[0]) >= 0.1"
                )
        raise DerivationRefusal(
            f"downward_start: no start up to n = {last + _SEARCH} keeps the tail under "
            f"{tol:g}{_ranges_text(said)}. The tail does not shrink: b[n] is up to "
            f"{_say(b[-1].size)} and a[n] up to {_say(a[-1].size)} there. As "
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
    good, left, least, zero = found(start)
    if good:
        return result(start, left, least)
    if least == 0:
        why = f"y[{zero}] may be 0 on this range, and the division by y[0] has no bound"
    else:
        why = (
            f"the neglected tail may be {_say(left)}, which is {_say(left / least)} "
            f"after the division by y[0], and tol is {tol:g}"
        )
    try:
        better = f"The next start that passes is {lowest().index}"
    except DerivationRefusal as none:
        better = str(none).removeprefix("downward_start: ")
        better = better[0].upper() + better[1:]
    raise DerivationRefusal(
        f"downward_start: start={start} is refused: {why}. {better}"
    )
