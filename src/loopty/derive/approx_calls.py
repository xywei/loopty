"""Replace the calls of ``exp``, ``cos`` and ``sin`` in a kernel by polynomials.

``derive(kernel).approximate("exp", 1e-12, domain=(-8.0, 0.0))`` replaces every call of
``exp``, wherever it stands in a formula or a sum. ``domain`` is the interval of the
argument. The code calls no library and reads no table: it is products and ``fma``.

- ``exp(x)`` is ``p(x / 2**n)``, squared ``n`` times. No rounded constant is needed.
- ``cos(x)`` and ``sin(x)`` are taken at ``r = x - k * pi`` for the nearest integer
  ``k``, with ``pi`` in two parts, and change their sign for an odd ``k``. On a short
  interval ``k`` is left out.

A :class:`Plan` holds the numbers. :func:`bounds` works out from those numbers alone how
far the result can be off, in two parts that are never added up into one:

- *approximation*: the difference in exact arithmetic. Lanky decides how far the
  polynomial is from the function. The reduction adds its error, by exact fractions.
- *rounding*: what each operation can add, for IEEE numbers and the operations as
  written.

:func:`_evaluate` is the one place that says what is computed. It is run on expressions
to make the code, and on error bounds to make the second part.

Outside of ``domain`` the result is NaN, or the library's with ``outside="call"``.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np

from loopty.derive.accuracy import (
    DerivationError,
    DerivedResult,
    _all_term_names,
    _fresh_name,
    _is_call,
    _make_call,
    _make_mul,
    _make_where,
    _matches_target,
    _rebuild_term,
    _resolve_target_name,
    _resolve_term,
    _typed_const,
    _verify_and_wrap,
    _walk_bottom_up,
)

__all__ = ["CALLS", "Bounds", "Plan", "approximate_calls", "bounds", "make_plan"]

#: The functions whose calls can be replaced.
CALLS = ("cos", "exp", "sin")

#: The most squarings, the highest degree, and the largest angle without reduction.
_MOST_SQUARINGS = 12
_MOST_DEGREE = 16
_MOST_ANGLE = 6

#: What the largest error on a grid is raised by before it is claimed for the interval.
_ROOM = (Fraction(21, 20), Fraction(3, 2))

_SAMPLES = 1025


@dataclass(frozen=True)
class Plan:
    """The numbers of one polynomial for ``func`` on ``[low, high]``."""

    func: str
    low: float
    high: float
    #: The coefficients, lowest first, in ``x / 2**squarings - center`` for ``exp`` and
    #: in ``r * r - center`` for ``cos`` and ``sin``, which also has a factor ``r``.
    coefficients: tuple[float, ...]
    center: float
    squarings: int = 0
    #: Numbers that add up to ``pi``, nearly, and one over ``pi``, nearly.
    half_turn: tuple[float, ...] = ()
    per_half_turn: float = 0.0
    #: The largest size of ``r``. :func:`bounds` checks it.
    reach: float = 0.0
    scheme: str = "estrin"
    bits: int = 53

    @property
    def degree(self) -> int:
        """The degree of the polynomial."""
        return len(self.coefficients) - 1

    def __str__(self) -> str:
        where = f"{self.func} on [{self.low:g}, {self.high:g}]"
        if self.func == "exp":
            inner = f"x / {2**self.squarings}" if self.squarings else "x"
            after = f", squared {self.squarings} times" if self.squarings else ""
            return f"{where} is a polynomial of degree {self.degree} in {inner}{after}"
        inner = "x - k * pi" if self.half_turn else "x"
        times = " times r" if self.func == "sin" else ""
        return (
            f"{where} is a polynomial of degree {self.degree} in r**2{times}, "
            f"for r = {inner}"
        )


@dataclass(frozen=True)
class Bounds:
    """How far a :class:`Plan` can be from its function, in parts."""

    approximation: Fraction
    #: ``decided``, or ``tested`` where Lanky does not decide it: then it is no bound.
    status: str
    decided_by: str
    rounding: Fraction
    #: Propagated error from imperfect argument ``x_hat`` (``max |f'| * arg_error``).
    argument_error: Fraction = Fraction(0)

    @property
    def total(self) -> Fraction:
        """Sum of approximation, rounding, and propagated argument error."""
        return self.approximation + self.rounding + self.argument_error


# {{{ exact numbers


def _down_up(value: Fraction, digits: int = 3) -> float:
    """``value`` as a float with few digits, never below it."""
    if not value:
        return 0.0
    place = 10 ** Fraction(math.floor(math.log10(value)) - digits + 1)
    out = float(f"{float(math.ceil(value / place) * place):.{digits - 1}e}")
    while Fraction(out) < value:
        out = math.nextafter(out, math.inf)
    return out


@functools.cache
def _pi() -> tuple[Fraction, Fraction]:
    """Two fractions with ``pi`` between them, from Machin's formula.

    ``pi / 4 = 4 * arctan(1/5) - arctan(1/239)``, and a sum with alternating signs and
    falling terms lies between any two that follow each other.
    """

    def arctan(n: int, terms: int) -> tuple[Fraction, Fraction]:
        total = sum(
            Fraction((-1) ** k, (2 * k + 1) * n ** (2 * k + 1)) for k in range(terms)
        )
        more = total + Fraction((-1) ** terms, (2 * terms + 1) * n ** (2 * terms + 1))
        return min(total, more), max(total, more)

    (a, b), (c, d) = arctan(5, 60), arctan(239, 20)
    return 16 * a - 4 * d, 16 * b - 4 * c


def _up(value: Fraction, bits: int = 80) -> Fraction:
    """A fraction with ``bits`` leading bits, not below ``value``, which is >= 0."""
    shift = bits + value.denominator.bit_length() - value.numerator.bit_length()
    if not value or shift <= 0 or value.denominator.bit_length() <= bits:
        return value
    return Fraction(-(-value.numerator * 2**shift // value.denominator), 2**shift)


#: Fractions with this denominator stand for real numbers where a plan is looked for.
_FINE = 2**200


def _value(func: str, x: Fraction) -> Fraction:
    """``func(x)`` to about 40 digits for small ``x``: to find plans, not to prove."""
    if func == "exp":
        fixed = x.numerator * _FINE // x.denominator
        term, total, k = _FINE, _FINE, 0
        while term:
            k += 1
            term = term * fixed // (_FINE * k)
            total += term
            if term == -1:  # a floor of something negative never gets to 0
                break
        return Fraction(total, _FINE)
    return _even(func, x * x) * (x if func == "sin" else 1)


def _even(func: str, square: Fraction) -> Fraction:
    """``cos(t)``, or ``sin(t) / t``, at ``t**2 = square``, to about 40 digits."""
    fixed = square.numerator * _FINE // square.denominator
    term = total = _FINE
    k = 0 if func == "cos" else 1
    while term not in (0, -1):
        term = -term * fixed // (_FINE * (k + 1) * (k + 2))
        total += term
        k += 2
    return Fraction(total, _FINE)


def _exp_above(x: Fraction) -> Fraction:
    """A fraction above ``exp(x)``, and above 1.

    For ``2 * x <= n + 1`` the terms of the series from ``x**n`` on add up to at most
    ``2 * x**n / n!``.
    """
    total = term = Fraction(1)
    if x <= 0:
        return total
    k = 1
    while k < 2 * x or term > Fraction(1, 2**80):
        term = _up(term * x / k)
        total += term
        k += 1
    return _up(total + 2 * term)


def _horner(coefficients: tuple[float, ...], v: Fraction) -> Fraction:
    total = Fraction(0)
    for c in reversed(coefficients):
        total = total * v + Fraction(c)
    return total


# }}}


# {{{ what is computed


def _polynomial(plan: Plan, v: Any, do: Any) -> Any:
    level = [do.number(c) for c in plan.coefficients]
    if plan.scheme == "horner":
        total = level[-1]
        for c in reversed(level[:-1]):
            total = do.fma(v, total, c)
        return total
    while len(level) > 1:
        level = [
            do.fma(v, level[i + 1], level[i]) if i + 1 < len(level) else level[i]
            for i in range(0, len(level), 2)
        ]
        if len(level) > 1:
            v = do.keep(do.mul(v, v))
    return level[0]


def _evaluate(plan: Plan, x: Any, do: Any) -> Any:
    """The value the kernel computes for the number ``x`` of the interval."""
    if plan.func == "exp":
        scale = 2.0**-plan.squarings
        wide = _exp_width(plan)
        y = _polynomial(
            plan,
            do.keep(do.fma(x, do.number(scale), do.number(-plan.center), size=wide)),
            do,
        )
        for _ in range(plan.squarings):
            y = do.keep(y)
            y = do.mul(y, y)
        return do.keep(y)
    k, r = None, x
    if plan.half_turn:
        k = do.keep(do.rint(do.mul(x, do.number(plan.per_half_turn))))
        for index, part in enumerate(plan.half_turn):
            left = sum(abs(Fraction(p)) for p in plan.half_turn[index + 1 :])
            size = Fraction(plan.reach) + _most_turns(plan) * left
            r = do.keep(do.fma(k, do.number(-part), r, size=size))
    wide = max(
        abs(Fraction(plan.center)), Fraction(plan.reach) ** 2 - Fraction(plan.center)
    )
    y = _polynomial(plan, do.keep(do.fma(r, r, do.number(-plan.center), size=wide)), do)
    if plan.func == "sin":
        y = do.mul(r, y)
    if k is not None:
        y = do.mul(y, do.sign(k))
    return do.keep(y)


def _exp_width(plan: Plan) -> Fraction:
    """The largest size of ``x / 2**n - center`` on the interval."""
    ends = (Fraction(end) / 2**plan.squarings for end in (plan.low, plan.high))
    return max(abs(end - Fraction(plan.center)) for end in ends)


def _most_turns(plan: Plan) -> int:
    """The largest size of ``k``."""
    most = max(abs(Fraction(plan.low)), abs(Fraction(plan.high)))
    return math.ceil(most * Fraction(plan.per_half_turn)) + 1


class _Code:
    """Runs :func:`_evaluate` on expressions: the result is what the kernel computes."""

    def __init__(self, dtype: Any) -> None:
        self.dtype = dtype
        self.lets: list[Any] = []

    def number(self, value: float) -> Any:
        return _typed_const(value, self.dtype)

    def mul(self, a: Any, b: Any) -> Any:
        return _make_mul(a, b)

    def fma(self, a: Any, b: Any, c: Any, size: Fraction | None = None) -> Any:
        return _make_call("fma", a, b, c)

    def rint(self, a: Any) -> Any:
        return _make_call("rint", a)

    def sign(self, k: Any) -> Any:
        """1 for an even ``k`` and -1 for an odd one, without rounding."""
        half = self.rint(self.mul(self.number(0.5), k))
        odd = self.keep(self.fma(self.number(-2.0), half, k))
        return self.fma(self.mul(self.number(-2.0), odd), odd, self.number(1.0))

    def keep(self, value: Any) -> Any:
        self.lets.append(value)
        return value


class _Error:
    """Runs :func:`_evaluate` on pairs: the largest exact size, and the largest error.

    Each operation is rounded once, to nearest. A product that a compiler fuses into an
    ``fma`` is rounded less often, which keeps the bound.
    """

    def __init__(self, bits: int) -> None:
        self.unit = Fraction(1, 2**bits)
        self.least = Fraction(1, 2 ** (1075 if bits == 53 else 150))

    def _rounded(self, size: Fraction, error: Fraction) -> tuple[Fraction, Fraction]:
        return _up(size), _up(error + (size + error) * self.unit + self.least)

    def number(self, value: float) -> tuple[Fraction, Fraction]:
        return abs(Fraction(value)), Fraction(0)

    def mul(self, a: Any, b: Any) -> tuple[Fraction, Fraction]:
        return self.fma(a, b, (Fraction(0), Fraction(0)))

    def fma(
        self, a: Any, b: Any, c: Any, size: Fraction | None = None
    ) -> tuple[Fraction, Fraction]:
        error = a[0] * b[1] + a[1] * b[0] + a[1] * b[1] + c[1]
        return self._rounded(a[0] * b[0] + c[0] if size is None else size, error)

    def rint(self, a: Any) -> tuple[Fraction, Fraction]:
        # k is the integer that came out. That it is the right one is in ``reach``.
        return a[0] + a[1] + Fraction(1, 2), Fraction(0)

    def sign(self, k: Any) -> tuple[Fraction, Fraction]:
        return Fraction(1), Fraction(0)

    def keep(self, value: Any) -> Any:
        return value


# }}}


# {{{ the two bounds


def _claim(plan: Plan, bound: Fraction) -> Any:
    """The fact that the polynomial of ``plan`` is within ``bound`` of its function."""
    import lanky
    from lanky.ledger import Fact
    from lanky.terms import Abs, Comparison, Elementary, Forall, LogicalAnd, Var

    t = Var("t")
    if plan.func == "exp":
        low, high = (Fraction(end) / 2**plan.squarings for end in (plan.low, plan.high))
        true, v = Elementary("exp", t), t - Fraction(plan.center)
    else:
        high = Fraction(plan.reach)
        low, true = -high, getattr(lanky, plan.func)(t)
        v = t * t - Fraction(plan.center)
    near: Any = Fraction(plan.coefficients[-1])
    for c in reversed(plan.coefficients[:-1]):
        near = near * v + Fraction(c)
    if plan.func == "sin":
        near = near * t
    return Fact(
        id=f"polynomial-for-{plan.func}",
        kind="claim",
        statement=f"a polynomial of degree {plan.degree} is close to {plan.func}",
        term=Forall(
            ((t, lanky.Real),),
            Comparison(Abs(true - near), "<=", bound),
            LogicalAnd((Comparison(t, ">=", low), Comparison(t, "<=", high))),
        ),
        where="<derive>",
        owner=plan.func,
    )


def _decided_by_lanky(plan: Plan, bound: Fraction) -> str:
    """Which decision procedure of Lanky's decides the claim; empty for none.

    Where none does, the error is only estimated from samples. That is no bound.
    """
    import lanky.oracles  # noqa: F401 - registers what Lanky ships
    from lanky.ledger import Status
    from lanky.plugins import registry

    fact = _claim(plan, bound)
    for oracle in registry.sorted_oracles():
        if oracle.trust_class() == "decision-procedure" and oracle.can_establish(fact):
            answer = oracle.establish(fact)
            if answer is not None and answer.status is Status.DECIDED:
                return f"lanky ({oracle.name})"
    return ""


def _on_grid(plan: Plan, points: int = _SAMPLES) -> Fraction:
    """The largest error of the polynomial on a grid, in exact arithmetic."""
    if plan.func == "exp":
        low, high = (Fraction(end) / 2**plan.squarings for end in (plan.low, plan.high))
    else:
        low, high = Fraction(0), Fraction(plan.reach)
    worst = Fraction(0)
    for i in range(points):
        t = Fraction(
            round((low + (high - low) * Fraction(i, points - 1)) * 2**60), 2**60
        )
        if plan.func == "exp":
            near = _horner(plan.coefficients, t - Fraction(plan.center))
        else:
            near = _horner(plan.coefficients, t * t - Fraction(plan.center))
            near *= t if plan.func == "sin" else 1
        worst = max(worst, abs(near - _value(plan.func, t)))
    return worst


def _composed(plan: Plan, inner: Fraction) -> Fraction:
    """The exact error of the whole formula, for ``inner`` of the polynomial."""
    if plan.func == "exp":
        # a**n - b**n is at most n * max(a, b, 1)**n * (a - b)
        n = 2**plan.squarings
        most = _exp_above(Fraction(plan.high) / n) + inner
        for _ in range(plan.squarings):
            most = _up(most * most)
        return n * most * inner
    if not plan.half_turn:
        most = max(abs(Fraction(plan.low)), abs(Fraction(plan.high)))
        if most > Fraction(plan.reach):
            raise DerivationError(
                f"the polynomial for {plan.func} is for angles up to {plan.reach:g}, "
                f"and the interval goes to {float(most):g}"
            )
        return inner
    below, above = _pi()
    most = max(abs(Fraction(plan.low)), abs(Fraction(plan.high)))
    per, unit = Fraction(plan.per_half_turn), Fraction(1, 2**plan.bits)
    # k is the integer next to x * per, which is rounded once
    slip = most * (max(abs(per - 1 / above), abs(per - 1 / below)) + abs(per) * unit)
    parts = sum(Fraction(part) for part in plan.half_turn)
    wrong = _most_turns(plan) * max(abs(parts - below), abs(parts - above))
    needed = above * (Fraction(1, 2) + slip) + wrong
    if needed > Fraction(plan.reach):
        raise DerivationError(
            f"the angle that is left after the reduction can be {float(needed):.6g}, "
            f"and the polynomial for {plan.func} is for angles up to {plan.reach:.6g}: "
            "a constant of the reduction is wrong, or the interval is too long"
        )
    return inner + wrong


def _argument_error_bound(plan: Plan, arg_error: float | Fraction) -> Fraction:
    """Outward-rounded Lipschitz bound on ``|f(x_hat) - f(x)|``."""
    if isinstance(arg_error, Fraction):
        err = arg_error
    else:
        if not (math.isfinite(float(arg_error)) and float(arg_error) >= 0.0):
            raise DerivationError(
                f"arg_error must be finite and >= 0, got {arg_error!r}"
            )
        err = Fraction(float(arg_error))
    if err < 0:
        raise DerivationError(f"arg_error must be >= 0, got {arg_error!r}")
    if err == 0:
        return Fraction(0)
    if plan.func == "exp":
        # exp'(t) = exp(t) increases monotonically; max on [low - err, high + err].
        return _up(_exp_above(Fraction(plan.high) + err) * err)
    # |cos'(t)| = |sin(t)| <= 1 and |sin'(t)| = |cos(t)| <= 1 everywhere on R.
    return _up(err)


def bounds(plan: Plan, *, arg_error: float | Fraction = 0.0) -> Bounds:
    """How far the kernel can be from ``plan.func``, from the numbers of ``plan``."""
    arg_bound = _argument_error_bound(plan, arg_error)
    _, rounding = _evaluate(
        plan,
        (max(abs(Fraction(plan.low)), abs(Fraction(plan.high))), Fraction(0)),
        _Error(plan.bits),
    )
    seen = _on_grid(plan)
    for room in _ROOM:
        inner = Fraction(_down_up(seen * room))
        by = _decided_by_lanky(plan, inner)
        if by:
            return Bounds(_composed(plan, inner), "decided", by, rounding, arg_bound)
    return Bounds(
        _composed(plan, seen), "tested", f"{_SAMPLES} samples", rounding, arg_bound
    )


# }}}


# {{{ the plan


def _fit(
    func: str, low: Fraction, high: Fraction, degree: int, bits: int
) -> tuple[Any, float]:
    """The polynomial through ``func`` at the Chebyshev points, in ``v - center``.

    ``v`` is ``t`` for ``exp`` and ``t * t`` for the others. The interpolation is exact,
    and the coefficients are rounded once, to the numbers the kernel holds.
    """
    as_held = float if bits == 53 else (lambda c: float(np.float32(c)))
    center = Fraction(as_held(float((low + high) / 2)))
    half = (high - low) / 2
    nodes = [
        (low + high) / 2
        + half * Fraction(math.cos((2 * i + 1) * math.pi / (2 * degree + 2)))
        for i in range(degree + 1)
    ]
    if func == "exp":
        table = [_value("exp", v) for v in nodes]
    else:
        table = [_even(func, v) for v in nodes]
    # Newton's divided differences, then powers of v - center
    for gap in range(1, degree + 1):
        for i in range(degree, gap - 1, -1):
            table[i] = (table[i] - table[i - 1]) / (nodes[i] - nodes[i - gap])
    out = [table[degree]]
    for i in range(degree - 1, -1, -1):
        shift = center - nodes[i]
        out = [
            (out[k - 1] if k else 0) + (out[k] * shift if k < len(out) else 0)
            for k in range(len(out) + 1)
        ]
        out[0] += table[i]
    return tuple(as_held(float(c)) for c in out), float(center)


def _split_pi(bits: int) -> tuple[tuple[float, ...], float]:
    as_held = float if bits == 53 else (lambda c: float(np.float32(c)))
    left, parts = sum(_pi()) / 2, []
    for _ in range(2):
        parts.append(as_held(float(left)))
        left -= Fraction(parts[-1])
    return tuple(parts), as_held(float(2 / sum(_pi())))


def _guess(plan: Plan) -> tuple[Fraction, Fraction]:
    """Both parts, the first from a coarse grid: enough to compare plans."""
    _, rounding = _evaluate(
        plan,
        (max(abs(Fraction(plan.low)), abs(Fraction(plan.high))), Fraction(0)),
        _Error(plan.bits),
    )
    return _composed(plan, _on_grid(plan, 4 * plan.degree + 9) * _ROOM[0]), rounding


def _hopeless(
    start: Fraction, end: Fraction, degree: int, squarings: int, tol: float
) -> bool:
    """Whether a polynomial of this degree is far too coarse, so that none is fitted.

    The error is near ``f_(n+1) / (n+1)! * 2 * (width/4)**(n+1)``. For ``cos`` and
    ``sin`` in the square of the angle the derivative is near ``n! / (2*n)!`` or more.
    """
    n, width = degree + 1, float(end - start)
    size = n * math.log(width / 4) + math.log(2) - math.lgamma(n + 1)
    if start == 0 and end > 0 and squarings == 0:
        size += math.lgamma(n + 1) - math.lgamma(2 * n + 2)
    else:
        size += float(start) + squarings * math.log(2)
    return size > math.log(tol) + 3


def make_plan(
    func: str,
    domain: tuple[float, float],
    tol: float,
    *,
    scheme: str = "estrin",
    bits: int = 53,
    arg_error: float | Fraction = 0.0,
) -> tuple[Plan, Bounds]:
    """The plan with the fewest operations whose error parts stay within ``tol``."""
    low, high = float(domain[0]), float(domain[1])
    if not (math.isfinite(low) and math.isfinite(high) and low < high):
        raise DerivationError(f"domain must be two numbers low < high, got {domain!r}")
    if scheme not in ("estrin", "horner"):
        raise DerivationError(
            f"eval_scheme must be 'horner' or 'estrin', got {scheme!r}"
        )
    common: dict[str, Any] = {
        "func": func,
        "low": low,
        "high": high,
        "scheme": scheme,
        "bits": bits,
    }
    arg_bound = _argument_error_bound(
        Plan(func, low, high, (), 0.0, scheme=scheme, bits=bits), arg_error
    )
    if arg_bound >= Fraction(tol):
        raise DerivationError(
            f"argument error propagation ({float(arg_bound):.1e}) for {func} on "
            f"[{low:g}, {high:g}] already reaches tol={tol:g}; reduce arg_error or "
            "relax tol"
        )
    shapes: list[tuple[int, dict[str, Any], Fraction, Fraction]] = []
    if func == "exp":
        for n in range(_MOST_SQUARINGS + 1):
            ends = Fraction(low) / 2**n, Fraction(high) / 2**n
            if ends[1] - ends[0] <= 6 and abs(ends[0]) <= 8 and ends[1] <= 8:
                shapes.append((n, {"squarings": n}, *ends))
    else:
        most = max(abs(low), abs(high))
        if most <= _MOST_ANGLE:
            shapes.append((0, {"reach": most}, Fraction(0), Fraction(most) ** 2))
        parts, per = _split_pi(bits)
        reach = 1.5709
        reduced = {"half_turn": parts, "per_half_turn": per, "reach": reach}
        shapes.append((8, reduced, Fraction(0), Fraction(reach) ** 2))
    best: tuple[int, Plan] | None = None
    nearest = (Fraction(10) ** 400, Fraction(0))
    for extra, given, start, end in shapes:
        for degree in range(2, _MOST_DEGREE + 1):
            if best is not None and degree + extra >= best[0]:
                break
            if _hopeless(
                start,
                end,
                degree,
                extra if func == "exp" else 0,
                float(Fraction(tol) - arg_bound),
            ):
                continue
            coefficients, center = _fit(func, start, end, degree, bits)
            plan = Plan(**common, **given, coefficients=coefficients, center=center)
            try:
                parts_of_it = _guess(plan)
            except DerivationError:
                break
            nearest = min(nearest, parts_of_it, key=sum)
            if sum(parts_of_it) + arg_bound <= Fraction(tol):
                best = degree + extra, plan
                break
    if best is not None:
        found = bounds(best[1], arg_error=arg_error)
        if found.total <= Fraction(tol):
            return best[1], found
        nearest = found.approximation, found.rounding
    arg_note = (
        f" and by up to {float(arg_bound):.1e} from argument error"
        if arg_bound > 0
        else ""
    )
    raise DerivationError(
        f"no polynomial for {func} on [{low:g}, {high:g}] stays within {tol:g}. The "
        f"nearest is off by {float(nearest[0]):.1e} in exact arithmetic and by up to "
        f"{float(nearest[1]):.1e} from rounding{arg_note}. Allow more, or shorten "
        "the domain"
    )


# }}}


# {{{ the kernel


def _facts(plan: Plan, found: Bounds, name: str, term: Any) -> tuple[Any, ...]:
    """One fact for each part."""
    from lanky.ledger import Fact, Status

    size = _down_up(found.approximation)
    unit = "double" if plan.bits == 53 else "single"
    if found.status == "decided":
        words = f"approximation: at most {size:.2e} in exact arithmetic"
        by = f"{found.decided_by} and exact fractions"
    else:
        words = (
            f"approximation: about {size:.2e} in exact arithmetic, estimated from "
            f"{_SAMPLES} samples, which is no bound. Lanky did not decide it"
        )
        by = found.decided_by
    said = {"term": None, "where": term.where or "<derive>", "owner": term.name}
    shared = {"domain": (plan.low, plan.high)}
    facts = [
        Fact(
            id=f"derive-bound:{name}:{term.name}",
            kind="derive-bound",
            statement=f"{plan}. {words}. Rounding is not counted here",
            status=Status(found.status),
            decided_by=by,
            provenance={**shared, "approximation": size},
            **said,
        ),
        Fact(
            id=f"rounding-bound:{name}:{term.name}",
            kind="rounding-bound",
            statement=(
                f"rounding: at most {_down_up(found.rounding):.2e} more, for IEEE "
                f"{unit} precision, rounding to nearest, and the operations as written "
                "or fused. A compiler that reorders them, as with -ffast-math, voids "
                f"it. The argument of {plan.func} is taken as computed"
            ),
            status=Status.DECIDED,
            decided_by="exact fractions, one rounding for each operation",
            provenance={**shared, "rounding": _down_up(found.rounding)},
            **said,
        ),
    ]
    if found.argument_error > 0:
        arg_size = _down_up(found.argument_error)
        facts.append(
            Fact(
                id=f"argument-error-bound:{name}:{term.name}",
                kind="argument-error-bound",
                statement=(
                    f"argument error propagation: at most {arg_size:.2e} more from "
                    f"input perturbation via exact Lipschitz bound on {plan.func}"
                ),
                status=Status.DECIDED,
                decided_by="exact fractions, mean-value Lipschitz bound",
                provenance={**shared, "argument_error": arg_size},
                **said,
            )
        )
    return tuple(facts)


def _inside(plan: Plan, x: Any) -> Any:
    """Whether ``x`` is in the interval. A NaN is not."""
    from lanky.terms import Comparison, LogicalAnd

    return LogicalAnd((Comparison(x, ">=", plan.low), Comparison(x, "<=", plan.high)))


def _or_nan(plan: Plan, x: Any, value: Any, width: Any) -> Any:
    """``value`` where ``x`` is in the interval, and NaN elsewhere.

    Added as 0 or NaN, which leaves ``value`` as it is and gives a compiler no branch,
    so that several calls share what they have in common.
    """
    from lanky.terms import Add, Quotient

    # 0 / 0 and no NaN literal: a term holding one would not be equal to itself
    zero = width.type(0)
    return Add((value, _make_where(_inside(plan, x), zero, Quotient(zero, zero))))


def _draws(func: str) -> Callable[[dict[str, Any]], None]:
    """Makes the drawn numbers smaller, and of one sign, more so at each try.

    The arguments of the calls then come to lie in the interval at some of the tries.
    """
    tries = 0

    def adjust(given: dict[str, Any]) -> None:
        nonlocal tries
        scale = (1.0, 1.0, 0.5, 0.25, 0.1, 0.03, 0.01, 0.003)[min(tries, 7)]
        for name, value in given.items():
            cells = value.numpy() if hasattr(value, "numpy") else value
            if isinstance(cells, np.ndarray) and cells.dtype.kind == "f":
                cells[...] = scale * (np.abs(cells) if tries % 2 else cells)
            elif isinstance(cells, float | np.floating):
                given[name] = type(cells)(scale * (abs(cells) if tries % 2 else cells))
        tries += 1

    return adjust


def approximate_calls(
    kernel: Any,
    func: str,
    tol: float,
    *,
    domain: tuple[float, float] | None = None,
    within: Any = None,
    eval_scheme: str = "estrin",
    outside: str = "nan",
    arg_error: float | Fraction = 0.0,
) -> DerivedResult:
    """Replace every call of ``func`` by a polynomial that is within ``tol`` of it.

    ``domain`` is the interval of the argument, and ``within`` names an array or a
    statement to look in only there. Outside of ``domain`` the result is NaN, and with
    ``outside="call"`` it is the library's. When ``arg_error > 0`` is given, its
    exact Lipschitz propagation ``max |f'(t)| * arg_error`` is included in the
    checked total bound and emitted as an ``argument-error-bound`` fact.
    """
    from loopty.ir.contract import native_storage
    from loopty.ir.promotion import Promotion

    if func not in CALLS:
        raise DerivationError(f"func must be one of {CALLS}, got {func!r}")
    if outside not in ("nan", "call"):
        raise DerivationError(f"outside must be 'nan' or 'call', got {outside!r}")
    if domain is None:
        raise DerivationError(
            f"approximate({func!r}, ...) needs domain=(low, high), the interval of the "
            f"argument of {func}. For {func}(-kappa * r) with kappa * r up to 8 that "
            "is (-8.0, 0.0)"
        )
    if tol is None or not (math.isfinite(tol) and tol > 0):
        raise DerivationError(f"tol must be finite and > 0, got {tol!r}")
    term, origin = _resolve_term(kernel)
    place = _resolve_target_name(within)
    types = Promotion(term)
    plans: dict[int, tuple[Plan, Bounds]] = {}
    lets: list[Any] = []

    def replaced(node: Any) -> Any:
        if not _is_call(node, func):
            return node
        x = node.parameters[0]
        width = types.types(node)[1]
        width = np.dtype(native_storage(width) or width or np.float64)
        if width not in (np.dtype(np.float64), np.dtype(np.float32)):
            raise DerivationError(f"a call of {func} computes in {width}, not in reals")
        bits = 53 if width == np.float64 else 24
        if bits not in plans:
            plans[bits] = make_plan(
                func,
                domain,
                tol,
                scheme=eval_scheme,
                bits=bits,
                arg_error=arg_error,
            )
        plan = plans[bits][0]
        code = _Code(width)
        value = _evaluate(plan, code.keep(x), code)
        lets.extend(code.lets)
        if outside == "call":
            return _make_where(_inside(plan, x), value, node)
        return _or_nan(plan, x, value, width)

    def bounded(node: Any) -> Any:
        if not _is_call(node, func):
            return node
        plan = Plan(func, float(domain[0]), float(domain[1]), (), 0.0)
        return _or_nan(plan, node.parameters[0], node, np.dtype(np.float64))

    stmts, reference = [], []
    for stmt in term.stmts:
        if place is not None and not _matches_target(stmt, place):
            stmts.append(stmt)
            reference.append(stmt)
            continue
        lets.clear()
        expr = _walk_bottom_up(stmt.expr, replaced)
        if not lets:
            stmts.append(stmt)
            reference.append(stmt)
            continue
        old = tuple(_walk_bottom_up(let, replaced) for let in stmt.lets)
        stmts.append(dataclasses.replace(stmt, expr=expr, lets=(*old, *lets)))
        reference.append(
            dataclasses.replace(stmt, expr=_walk_bottom_up(stmt.expr, bounded), lets=())
        )
    if not plans:
        where = f" in {place}" if place else ""
        raise DerivationError(f"{term.name} does not call {func}{where}")

    # one kernel can call the function in two widths: the facts are about each
    name = _fresh_name(_all_term_names(term), f"{term.name}_{func}")
    new_term = _rebuild_term(term, name=name, stmts=stmts)
    step = "approximate_calls"
    claims = tuple(
        fact
        for bits, (plan, found) in plans.items()
        for fact in _facts(plan, found, f"{step}:{func}:{bits}", new_term)
    )
    plan, found = next(iter(plans.values()))
    worst = max(b.total for _, b in plans.values())
    approximation = max(b.approximation for _, b in plans.values())
    arg_note = (
        f", argument_error {_down_up(found.argument_error):.2e} (decided)"
        if found.argument_error > 0
        else ""
    )
    return _verify_and_wrap(
        new_term,
        origin,
        name=step,
        tier="bounded_approx",
        max_error_bound=_down_up(approximation),
        higham_report={
            **dataclasses.asdict(plan),
            "approximation": _down_up(found.approximation),
            "approximation_status": found.status,
            "rounding": _down_up(found.rounding),
            "argument_error": _down_up(found.argument_error),
            "total_error": _down_up(found.total),
            "outside": outside,
        },
        statement=(
            f"{name} computes {func} by a polynomial on [{plan.low:g}, {plan.high:g}], "
            f"and {'gives NaN' if outside == 'nan' else 'calls the library'} outside"
        ),
        claims=claims,
        reference=(
            _rebuild_term(term, name=term.name, stmts=reference)
            if outside == "nan"
            else None
        ),
        adjust=_draws(func),
        slack=float(worst),
        notes=(
            f"approximation {_down_up(found.approximation):.2e} ({found.status}), "
            f"rounding {_down_up(found.rounding):.2e} (decided){arg_note}"
        ),
        provenance={"func": func, "degree": plan.degree, "eval_scheme": eval_scheme},
        domain=(plan.low, plan.high),
    )


# }}}
