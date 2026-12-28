"""Tabulate: a function of one real argument read from a piecewise polynomial."""

from __future__ import annotations

import bisect
import dataclasses
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np
from lanky.ir import Add as _lanky_Add
from lanky.ir import LogicalAnd as _lanky_LogicalAnd
from lanky.ir import Product as _lanky_Product
from lanky.ledger import Fact, Status
from lanky.terms import Comparison, init_args

from loopty.ir.expr import (
    CALL_TYPES,
    EXPR_NODE_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)
from loopty.ir.term import Reduction, Term
from loopty.verify.rewriting import IllegalRewrite

__all__ = [
    "BOUND",
    "FUNCTIONS",
    "TABLE",
    "Bound",
    "IllegalTabulate",
    "TabulateRows",
    "Tabulated",
    "coefficients",
    "evaluate",
    "function_name",
    "reached_from",
    "sample_bound",
    "table_check",
    "tabulate_term",
]

#: The kind of the row that bounds the error of a table.
BOUND = "tabulation-bound"

#: The kind of the row that says the coefficients are the ones computed.
TABLE = "tabulation-table"

#: The precision the coefficients and the reference are computed at, in bits.
BITS = 113

#: The points drawn on each panel besides its extrema and its ends.
DRAWS = 64

#: The functions a table may stand for, by the name a term's call gives each,
FUNCTIONS: dict[str, str] = {
    "exp": "exp",
    "log": "log",
    "log2": "log2",
    "log10": "log10",
    "sqrt": "sqrt",
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "sinh": "sinh",
    "cosh": "cosh",
    "tanh": "tanh",
    "asin": "asin",
    "acos": "acos",
    "atan": "atan",
    "erf": "erf",
    "erfc": "erfc",
}

#: The names :mod:`loopty.math` gives functions whose call has another name.
_PUBLIC = {"arcsin": "asin", "arccos": "acos", "arctan": "atan"}


class IllegalTabulate(IllegalRewrite):
    """A tabulation refused before anything is rewritten."""


def _mpmath() -> Any:
    try:
        import mpmath
    except ImportError as exc:  # pragma: no cover - mpmath is in the dev group
        raise IllegalTabulate(
            "tabulate computes its coefficients with mpmath, which is not "
            "installed; install loopty's 'precision' extra, pip install "
            "'loopty[precision]'"
        ) from exc
    return mpmath


def function_name(function: Any) -> str:
    """The name a term's call gives ``function``: ``exp`` for ``loopty.math.exp``."""
    if isinstance(function, str):
        name = function
    else:
        name = getattr(function, "__name__", None)
        if not isinstance(name, str):
            raise IllegalTabulate(
                f"tabulate takes a function of loopty.math, or its name, and "
                f"{function!r} is neither"
            )
    name = _PUBLIC.get(name, name)
    if name not in FUNCTIONS:
        raise IllegalTabulate(
            f"tabulate approximates a function of one real argument it has a "
            f"high-precision reference for ({', '.join(sorted(FUNCTIONS))}), and "
            f"{name} is none of them"
        )
    return name


def _reference(name: str) -> Callable[[Any], Any]:
    mpmath = _mpmath()
    if name == "log2":
        return lambda x: mpmath.log(x, 2)
    return getattr(mpmath, FUNCTIONS[name])


def _binary64(value: Any) -> float:
    """``value``, an mpmath number, rounded to the nearest binary64, ties to even."""
    mpmath = _mpmath()
    value = mpmath.mpf(value)
    if mpmath.isnan(value) or mpmath.isinf(value):
        raise ValueError(f"{value} has no binary64 rounding a table can hold")
    # mpmath's raw form is (sign, mantissa, exponent, bits), the mantissa
    # without its sign
    sign, man, exp, _bits = value._mpf_
    exact = Fraction(int(man)) * (Fraction(2) ** int(exp))
    return float(-exact if sign else exact)


@dataclass(frozen=True, eq=False)
class Panels:
    """A table's panels: their ends, centers and scales, and the coefficients."""

    name: str
    lo: float
    hi: float
    degree: int
    ends: np.ndarray
    centers: np.ndarray
    scales: np.ndarray
    coefficients: np.ndarray

    @property
    def panels(self) -> int:
        return len(self.centers)


def _chebyshev_monomials(degree: int) -> list[list[int]]:
    """The monomial coefficients of ``T_0`` to ``T_degree``, by the recurrence."""
    out = [[1], [0, 1]]
    for k in range(2, degree + 1):
        previous, before = out[k - 1], out[k - 2]
        current = [0] * (k + 1)
        for m, c in enumerate(previous):
            current[m + 1] += 2 * c
        for m, c in enumerate(before):
            current[m] -= c
        out.append(current)
    return out[: degree + 1]


def coefficients(name: str, lo: float, hi: float, degree: int, panels: int) -> Panels:
    """The coefficients of a table of ``name`` on ``[lo, hi]``, computed at 113 bits."""
    mpmath = _mpmath()
    f = _reference(name)
    monomials = _chebyshev_monomials(degree)
    with mpmath.workprec(BITS):
        low, high = mpmath.mpf(lo), mpmath.mpf(hi)
        width = (high - low) / panels
        nodes = [
            mpmath.cos(mpmath.pi * (j + mpmath.mpf(1) / 2) / (degree + 1))
            for j in range(degree + 1)
        ]
        ends = [_binary64(low + i * width) for i in range(panels)]
        ends.append(float(hi))
        centers = []
        scales = []
        table = np.empty((panels, degree + 1), dtype=np.float64)
        for i in range(panels):
            a = low + i * width
            center = a + width / 2
            half = width / 2
            values = []
            for node in nodes:
                try:
                    value = f(center + half * node)
                except (ValueError, ZeroDivisionError) as exc:
                    raise IllegalTabulate(
                        f"{name} is not real on [{lo}, {hi}]: {exc}"
                    ) from exc
                if isinstance(value, mpmath.mpc) or not mpmath.isfinite(value):
                    raise IllegalTabulate(
                        f"{name} is not a finite real number at "
                        f"{mpmath.nstr(center + half * node, 8)}, in [{lo}, {hi}]"
                    )
                values.append(value)
            series = []
            for k in range(degree + 1):
                total = mpmath.fsum(
                    values[j]
                    * mpmath.cos(k * mpmath.pi * (j + mpmath.mpf(1) / 2) / (degree + 1))
                    for j in range(degree + 1)
                )
                total = 2 * total / (degree + 1)
                if k == 0:
                    total /= 2
                series.append(total)
            for m in range(degree + 1):
                total = mpmath.fsum(
                    series[k] * monomials[k][m]
                    for k in range(m, degree + 1)
                    if m < len(monomials[k])
                )
                table[i, m] = _binary64(total)
            centers.append(_binary64(center))
            scales.append(_binary64(1 / half))
    return Panels(
        name=name,
        lo=float(lo),
        hi=float(hi),
        degree=degree,
        ends=np.array(ends, dtype=np.float64),
        centers=np.array(centers, dtype=np.float64),
        scales=np.array(scales, dtype=np.float64),
        coefficients=table,
    )


def _panel_of(panels: Panels, x: float) -> int:
    """The panel the comparison tree picks for ``x`` in the domain."""
    ends = panels.ends
    # the tree compares x < ends[mid] and goes right otherwise: the panel is
    # the last whose start is at or below x
    index = bisect.bisect_right(list(ends[1:-1]), x)
    return min(index, panels.panels - 1)


def evaluate(panels: Panels, x: float) -> float:
    """The table at ``x``, in binary64, as the compiled code computes it."""
    x = np.float64(x)
    i = _panel_of(panels, float(x))
    u = (x + np.float64(-panels.centers[i])) * np.float64(panels.scales[i])
    row = panels.coefficients[i]
    inner = np.float64(row[-1])
    for k in range(panels.degree - 1, -1, -1):
        inner = np.float64(row[k]) + u * inner
    return float(inner)


@dataclass(frozen=True)
class Bound:
    """A sampled bound of a table's absolute error on its domain."""

    sampled: float
    claimed: float
    points: int
    worst: float
    contraction: bool
    seed: int


def _neighbours(x: float) -> list[float]:
    return [float(np.nextafter(x, -np.inf)), x, float(np.nextafter(x, np.inf))]


def sample_points(panels: Panels, seed: int = 0) -> list[float]:
    """Where a table's bound is sampled: extrema, ends and their neighbours, draws."""
    rng = np.random.default_rng(seed)
    points: list[float] = []
    degree = panels.degree
    extrema = np.cos(np.pi * np.arange(degree + 2) / (degree + 1))
    for i in range(panels.panels):
        a, b = float(panels.ends[i]), float(panels.ends[i + 1])
        center, half = (a + b) / 2, (b - a) / 2
        points.extend(float(center + half * u) for u in extrema)
        points.extend(_neighbours(a))
        points.extend(_neighbours(b))
        points.extend(float(v) for v in rng.uniform(a, b, size=DRAWS))
    return [x for x in points if panels.lo <= x <= panels.hi]


def sample_bound(panels: Panels, contraction: bool, seed: int = 0) -> Bound:
    """The sampled bound of ``panels``' absolute error against mpmath at 113 bits."""
    mpmath = _mpmath()
    f = _reference(panels.name)
    worst, at = 0.0, panels.lo
    points = sample_points(panels, seed)
    with mpmath.workprec(BITS):
        for x in points:
            got = evaluate(panels, x)
            error = abs(mpmath.mpf(got) - f(mpmath.mpf(x)))
            error = float(error)
            if error > worst or worst != worst:
                worst, at = error, x
    claimed = 2.0 * worst
    if contraction:
        largest = float(np.max(np.sum(np.abs(panels.coefficients), axis=1)))
        claimed += panels.degree * 2.0**-53 * largest
    return Bound(
        sampled=worst,
        claimed=claimed,
        points=len(points),
        worst=at,
        contraction=contraction,
        seed=seed,
    )


def panels_within(
    name: str,
    lo: float,
    hi: float,
    degree: int,
    within: float,
    contraction: bool,
    most: int = 4096,
) -> tuple[Panels, Bound]:
    """The fewest power-of-two panels whose sampled bound meets ``within``."""
    count = 1
    while count <= most:
        found = coefficients(name, lo, hi, degree, count)
        bound = sample_bound(found, contraction)
        if bound.claimed <= within:
            return found, bound
        count *= 2
    raise IllegalTabulate(
        f"no table of {name} of degree {degree} on [{lo}, {hi}] meets {within:g} "
        f"with {most} panels or fewer; raise the degree or narrow the domain"
    )


@dataclass(frozen=True, eq=False)
class Tabulated:
    """A tabulation of one function in one array's statement: terms and table."""

    array: str
    shown: str
    text: str
    before: Term
    after: Term
    stmt: str
    panels: Panels
    sites: int
    contraction: bool
    bound: Bound | None


def _literal(value: float) -> float:
    return float(value)


def _horner(u: Any, row: np.ndarray) -> Any:
    """``a_0 + u * (a_1 + u * (... + u * a_d))``, as Horner's rule writes it."""
    inner: Any = _literal(row[-1])
    for k in range(len(row) - 2, -1, -1):
        inner = _lanky_Add((_literal(row[k]), _lanky_Product((u, inner))))
    return inner


def polynomial(panels: Panels, x: Any) -> Any:
    """The table at ``x`` as a term: the comparison tree, then Horner's rule."""

    def panel(i: int) -> Any:
        u = _lanky_Product(
            (
                _lanky_Add((x, _literal(-panels.centers[i]))),
                _literal(panels.scales[i]),
            )
        )
        return _horner(u, panels.coefficients[i])

    def tree(first: int, last: int) -> Any:
        if last - first == 1:
            return panel(first)
        middle = (first + last) // 2
        from loopty.ir.trace import Select

        return Select(
            Comparison(x, "<", _literal(panels.ends[middle])),
            tree(first, middle),
            tree(middle, last),
        )

    return tree(0, panels.panels)


def guarded(panels: Panels, call: Any) -> Any:
    """``(P(x) if lo <= x <= hi else f(x))`` for the call ``f(x)``."""
    from loopty.ir.trace import Select

    (x,) = call.parameters
    inside = _lanky_LogicalAnd(
        (
            Comparison(x, ">=", _literal(panels.lo)),
            Comparison(x, "<=", _literal(panels.hi)),
        )
    )
    return Select(inside, polynomial(panels, x), call)


def _replaced(expr: Any, name: str, panels: Panels, promotion: Any) -> tuple[Any, int]:
    """``expr`` with each double call of ``name`` of one argument guarded; the count."""
    count = 0

    def visit(node: Any) -> Any:
        nonlocal count
        if isinstance(node, Reduction):
            body = visit(node.body)
            return node if body is node.body else dataclasses.replace(node, body=body)
        if isinstance(node, SUBSCRIPT_TYPES):
            return node
        if isinstance(node, CALL_TYPES):
            parameters = tuple(visit(parameter) for parameter in node.parameters)
            if not all(
                a is b for a, b in zip(parameters, node.parameters, strict=True)
            ):
                node = type(node)(node.function, parameters)
            function = node.function
            if (
                isinstance(function, VAR_TYPES)
                and function.name == name
                and len(node.parameters) == 1
                and _double(promotion, node)
            ):
                count += 1
                return guarded(panels, node)
            return node
        if isinstance(node, EXPR_NODE_TYPES):
            args = init_args(node)
            new = tuple(visit(arg) for arg in args)
            if all(a is b for a, b in zip(new, args, strict=True)):
                return node
            return type(node)(*new)
        if isinstance(node, tuple):
            return tuple(visit(item) for item in node)
        return node

    return visit(expr), count


def _double(promotion: Any, node: Any) -> bool:
    try:
        dtype = promotion.types(node)[1]
    except Exception:  # noqa: BLE001 - a call of no known type stays a call
        return False
    return dtype is not None and np.dtype(dtype) == np.dtype(np.float64)


def reached_from(term: Term, array: str) -> tuple[str, ...]:
    """``array``, and every array whose statement reads it, to any depth."""
    from loopty.ir.term import Access
    from loopty.ir.trace import _nodes

    reached = [array]
    changed = True
    while changed:
        changed = False
        for stmt in term.stmts:
            written = stmt.assignee.array
            if written in reached:
                continue
            sources = (stmt.expr, tuple(stmt.assignee.indices), stmt.guard)
            for node in _nodes(sources):
                read = (
                    node.array
                    if isinstance(node, Access)
                    else getattr(node.aggregate, "name", None)
                    if isinstance(node, SUBSCRIPT_TYPES)
                    else None
                )
                if read in reached:
                    reached.append(written)
                    changed = True
                    break
    return tuple(reached)


def tabulate_term(
    term: Term,
    array: str,
    name: str,
    domain: tuple[float, float],
    degree: int,
    panels: int | None,
    within: float | None,
    text: str,
    shown: str,
    *,
    contraction: bool,
) -> Tabulated:
    """``term`` with each call of ``name`` in ``array``'s statement read from a ta..."""
    from loopty.ir.promotion import Promotion
    from loopty.schedule.precompute import statement_of

    try:
        lo, hi = (float(domain[0]), float(domain[1]))
    except (TypeError, ValueError, IndexError) as exc:
        raise IllegalTabulate(
            f"{text}: domain= is the interval (lo, hi) the table covers"
        ) from exc
    if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
        raise IllegalTabulate(
            f"{text}: domain= is a finite interval (lo, hi) with lo < hi, not "
            f"({lo}, {hi})"
        )
    if not isinstance(degree, int) or isinstance(degree, bool) or not 1 <= degree <= 32:
        raise IllegalTabulate(f"{text}: degree= is a whole number from 1 to 32")
    if (panels is None) == (within is None):
        raise IllegalTabulate(
            f"{text}: give panels= (how many) or within= (the bound to meet), one "
            "of them"
        )
    try:
        stmt = statement_of(term, array, text, shown)
    except IllegalRewrite as exc:
        raise IllegalTabulate(str(exc)) from exc
    bound = None
    if within is not None:
        table, bound = panels_within(name, lo, hi, degree, float(within), contraction)
    else:
        if (
            not isinstance(panels, int)
            or isinstance(panels, bool)
            or not 1 <= panels <= 4096
        ):
            raise IllegalTabulate(f"{text}: panels= is a whole number from 1 to 4096")
        table = coefficients(name, lo, hi, degree, panels)
    expr, sites = _replaced(stmt.expr, name, table, Promotion(term))
    if not sites:
        raise IllegalTabulate(
            f"{text}: {stmt.text or stmt.id} calls {name} of one double nowhere"
        )
    after = dataclasses.replace(
        term,
        stmts=tuple(
            dataclasses.replace(other, expr=expr) if other.id == stmt.id else other
            for other in term.stmts
        ),
    )
    return Tabulated(
        array=array,
        shown=shown,
        text=text,
        before=term,
        after=after,
        stmt=stmt.id,
        panels=table,
        sites=sites,
        contraction=contraction,
        bound=bound,
    )


def table_check(done: Tabulated) -> str | None:
    """Whether the term reads the coefficients computed again, every bit; else why."""
    from loopty.ir.promotion import Promotion
    from loopty.schedule.precompute import same

    record = done.panels
    again = coefficients(
        record.name, record.lo, record.hi, record.degree, record.panels
    )
    for label in ("ends", "centers", "scales", "coefficients"):
        mine, theirs = getattr(record, label), getattr(again, label)
        if mine.shape != theirs.shape or not np.array_equal(
            mine.view(np.uint64), theirs.view(np.uint64)
        ):
            where = np.argwhere(mine.view(np.uint64) != theirs.view(np.uint64))
            first = tuple(int(i) for i in where[0]) if len(where) else ()
            return f"the {label} of the table differ from those computed again" + (
                f", first at {first}" if first else ""
            )
    before = done.before.stmt(done.stmt)
    expected, _sites = _replaced(
        before.expr, record.name, record, Promotion(done.before)
    )
    found = same(done.after.stmt(done.stmt).expr, expected)
    if found is not None:
        return f"the statement does not read the table the record holds: {found}"
    return None


class TabulateRows:
    """The rows of one tabulation, made when they are first asked for."""

    def __init__(
        self,
        done: Tabulated,
        identifier: Any,
        where: str,
        was: str,
        reached: tuple[tuple[str, str], ...] = (),
    ) -> None:
        self.done = done
        self.identifier = identifier
        self.where = where
        self.was = was
        #: Each array whose value the table reaches and its class before the
        self.reached = reached or ((done.array, was),)
        self._rows: tuple[Fact, ...] | None = None

    @property
    def arrays(self) -> tuple[str, ...]:
        """The arrays that hold an approximation after the step."""
        return tuple(name for name, _was in self.reached)

    @property
    def array(self) -> str:
        return self.done.array

    def facts(self, schedule: Any) -> tuple[Fact, ...]:
        if self._rows is None:
            self._rows = self._make()
        return self._rows

    def bound(self) -> Bound:
        done = self.done
        if done.bound is None:
            done = dataclasses.replace(
                done, bound=sample_bound(done.panels, done.contraction)
            )
            self.done = done
        assert done.bound is not None
        return done.bound

    def _make(self) -> tuple[Fact, ...]:
        done = self.done
        record = done.panels
        owner = done.before.name
        try:
            bound = self.bound()
        except Exception as exc:  # noqa: BLE001 - said as the reason
            bound_fact = Fact(
                id=self.identifier(BOUND),
                kind=BOUND,
                statement=f"{done.text}: the table's error is bounded",
                status=Status.ASSUMED,
                provenance={"reason": f"the bound was not sampled: {exc}"},
                where=self.where,
                owner=owner,
            )
        else:
            bound_fact = Fact(
                id=self.identifier(BOUND),
                kind=BOUND,
                statement=(
                    f"{record.name}(x) is read from a degree-{record.degree} table "
                    f"on {record.panels} panels of [{record.lo:g}, {record.hi:g}] "
                    f"within {bound.claimed:.2g}, absolute, at every x in "
                    f"[{record.lo:g}, {record.hi:g}], and computed directly "
                    f"elsewhere ({done.sites} call{'s' if done.sites != 1 else ''} "
                    f"in {done.array})"
                ),
                status=Status.TESTED,
                decided_by="loopty-sampled",
                provenance={
                    "goal_reached": bound.points,
                    "sampled": bound.sampled,
                    "claimed": bound.claimed,
                    "worst_at": bound.worst,
                    "seed": bound.seed,
                    "contraction": bound.contraction,
                    "reference": f"mpmath at {BITS} bits",
                    "how": (
                        "the binary64 evaluation as compiled, at each panel's "
                        "Chebyshev extrema, its ends and their neighbours, and "
                        f"{DRAWS} drawn points; twice the largest error"
                    ),
                },
                where=self.where,
                owner=owner,
                rests_on=(self.identifier(TABLE),),
            )
        try:
            problem = table_check(done)
        except Exception as exc:  # noqa: BLE001 - said as the reason
            problem = f"the coefficients were not computed again: {exc}"
            status = Status.ASSUMED
        else:
            status = Status.REFUTED if problem is not None else Status.DECIDED
        table_fact = Fact(
            id=self.identifier(TABLE),
            kind=TABLE,
            statement=(
                f"the table of {record.name} in {done.array} holds the binary64 "
                f"roundings of its coefficients computed at {BITS} bits, and the "
                "statement reads them"
            ),
            status=status,
            decided_by=None if status is Status.ASSUMED else "loopty",
            provenance={
                "check": "computed again and compared bit for bit",
                "trust_class": "decision-procedure",
                **({"reason": problem} if problem is not None else {}),
            },
            where=self.where,
            owner=owner,
        )
        exactness = tuple(
            Fact(
                id=self.identifier(f"exactness:{name}"),
                kind="exactness",
                statement=(
                    f"after {done.text}, {name} is compared at approx (it was {was})"
                    + (
                        ""
                        if name == done.array
                        else f"; it reads {done.array}, to any depth"
                    )
                ),
                status=Status.DECIDED,
                decided_by="type",
                provenance={"detail": f"exactness of {name} after a tabulation"},
                where=self.where,
                owner=owner,
            )
            for name, was in self.reached
        )
        return (bound_fact, table_fact, *exactness)


# vim: foldmethod=marker
