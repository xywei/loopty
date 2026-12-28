"""Theorem condition sampling, numeric counterexamples, and condition facts."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import islpy as isl
import numpy as np
from lanky.ledger import Fact, Status
from lanky.prelude import FinType
from lanky.terms import Forall, init_args, render
from lanky.terms import Sum as LankySum

from loopty.ir.expr import (
    ADD_TYPES,
    COMPARISON_TYPES,
    EXPR_NODE_TYPES,
    LOGICAL_AND_TYPES,
    LOGICAL_OR_TYPES,
    POWER_TYPES,
    PRODUCT_TYPES,
    QUOTIENT_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)
from loopty.ir.term import Stmt, Term

from .identities import CONDITION, Condition, _decided_by_isl


def _sizes_of(term: Term, arguments: Mapping[str, Any]) -> dict[str, int]:
    from loopty.verify.faithful import _sizes_of as sizes_of

    return sizes_of(term, arguments)


def _fingerprint(arguments: Mapping[str, Any]) -> tuple:
    """What the arguments hold, as a key: each array's dtype, shape and bytes hashed."""
    import hashlib

    out = []
    for name, value in sorted(_values(arguments).items()):
        array = np.asarray(value)
        if array.dtype == object:
            out.append((name, repr(value)))
            continue
        digest = hashlib.sha1(np.ascontiguousarray(array).tobytes()).hexdigest()
        out.append((name, array.dtype.str, array.shape, digest))
    return tuple(out)


def _values(arguments: Mapping[str, Any]) -> dict[str, Any]:
    """The arguments as numpy arrays and numbers, as lanky evaluates a claim at them."""
    out: dict[str, Any] = {}
    for name, value in arguments.items():
        numpy = getattr(value, "numpy", None)
        out[name] = numpy() if callable(numpy) else value
    return out


def _statement_points(stmt: Stmt, sizes: Mapping[str, int]) -> list[dict[str, int]]:
    """Every point of ``stmt``'s domain at ``sizes``, by its loops' names."""
    domain = stmt.domain
    for position in range(domain.dim(isl.dim_type.param)):
        name = domain.get_dim_name(isl.dim_type.param, position)
        if name in sizes:
            domain = domain.fix_val(isl.dim_type.param, position, int(sizes[name]))
    domain = (
        domain.project_out(isl.dim_type.param, 0, domain.dim(isl.dim_type.param))
        if all(
            domain.get_dim_name(isl.dim_type.param, k) in sizes
            for k in range(domain.dim(isl.dim_type.param))
        )
        else domain
    )
    if domain.dim(isl.dim_type.param):
        raise ValueError(
            "the statement's domain names a parameter the inputs do not fix: "
            + ", ".join(
                domain.get_dim_name(isl.dim_type.param, k)
                for k in range(domain.dim(isl.dim_type.param))
            )
        )
    names = stmt.domain.get_var_names(isl.dim_type.set)
    points: list[dict[str, int]] = []

    def take(point: Any) -> None:
        points.append(
            {
                name: int(point.get_coordinate_val(isl.dim_type.set, k).to_python())
                for k, name in enumerate(names)
            }
        )

    domain.foreach_point(take)
    return points


#: The most points a condition is evaluated at, on one input.
_MOST_POINTS = 2_000_000


#: The decimal digits a table of each floating dtype carries: every number of
_DIGITS = {
    np.dtype(np.float64): 15,
    np.dtype(np.complex128): 15,
    np.dtype(np.float32): 6,
    np.dtype(np.complex64): 6,
}


def table_digits(claim: Any, values: Mapping[str, Any]) -> int:
    """The digits the tables ``claim`` reads carry: the fewest of their dtypes'."""
    from loopty.verify.unfolding import _read

    found = []
    for name in _read(claim):
        value = values.get(name)
        if value is None:
            continue
        found.append(_DIGITS.get(np.asarray(value).dtype, 15))
    return min(found, default=15)


def _magnitude(expr: Any) -> Any:
    """``expr`` with every value it reads taken positive and every term added."""
    if isinstance(expr, bool | np.bool_):
        return expr
    if isinstance(expr, int | float | complex | np.number):
        return abs(expr)
    if isinstance(expr, LankySum):
        return LankySum(expr.binders, _magnitude(expr.body), expr.guard)
    if isinstance(expr, ADD_TYPES):
        return type(expr)(tuple(_magnitude(child) for child in expr.children))
    if isinstance(expr, PRODUCT_TYPES):
        return type(expr)(tuple(_magnitude(child) for child in expr.children))
    if isinstance(expr, QUOTIENT_TYPES):
        from lanky.terms import Abs

        return type(expr)(_magnitude(expr.numerator), Abs(expr.denominator))
    if (
        isinstance(expr, POWER_TYPES)
        and isinstance(expr.exponent, int | np.integer)
        and not isinstance(expr.exponent, bool)
        and expr.exponent >= 0
    ):
        return type(expr)(_magnitude(expr.base), expr.exponent)
    from fractions import Fraction

    if isinstance(expr, Fraction):
        return abs(expr)
    from lanky.terms import Abs

    return Abs(expr)


def _reads(expr: Any) -> int:
    """How many cells of arrays ``expr`` writes it reads, counted as written."""
    if isinstance(expr, SUBSCRIPT_TYPES) and isinstance(expr.aggregate, VAR_TYPES):
        return 1 + _reads(expr.index)
    if isinstance(expr, LankySum):
        return _reads(expr.body)
    if isinstance(expr, EXPR_NODE_TYPES):
        return sum(_reads(arg) for arg in init_args(expr))
    if isinstance(expr, tuple | list):
        return sum(_reads(item) for item in expr)
    return 0


def _true(value: Any) -> bool:
    return value is True or (isinstance(value, np.bool_) and bool(value))


class _AtTheDigits:
    """A condition on tables evaluated with its equations at the tables' digits."""

    def __init__(self, digits: int) -> None:
        self.digits = digits
        self.ratio = -1.0
        self.worst = ""

    def held(self, claim: Any, env: dict[str, Any]) -> bool:
        from lanky.terms import evaluate

        if isinstance(claim, bool | np.bool_):
            return bool(claim)
        if isinstance(claim, Forall) and all(
            isinstance(sort, FinType) for _var, sort in claim.binders
        ):
            return self._every(claim, list(claim.binders), env)
        if isinstance(claim, LOGICAL_AND_TYPES):
            return all(self.held(child, env) for child in claim.children)
        if isinstance(claim, LOGICAL_OR_TYPES):
            return any(self.held(child, env) for child in claim.children)
        if isinstance(claim, COMPARISON_TYPES) and claim.operator == "==":
            return self._equal(claim, env)
        return _true(evaluate(claim, env))

    def _every(self, claim: Forall, rest: list, env: dict[str, Any]) -> bool:
        from lanky.terms import evaluate

        if not rest:
            if claim.guard is not None and not _true(evaluate(claim.guard, env)):
                return True
            return self.held(claim.body, env)
        (var, sort), tail = rest[0], rest[1:]
        extent = int(evaluate(sort.bound, env))
        return all(
            self._every(claim, tail, {**env, var.name: value})
            for value in range(extent)
        )

    def _equal(self, claim: Any, env: dict[str, Any]) -> bool:
        from lanky.terms import evaluate

        left = evaluate(claim.left, env)
        right = evaluate(claim.right, env)
        exact = (int, np.integer)
        if isinstance(left, exact) and isinstance(right, exact):
            return int(left) == int(right)
        gap = abs(complex(left) - complex(right))
        size = abs(complex(evaluate(_magnitude(claim.left), env))) + abs(
            complex(evaluate(_magnitude(claim.right), env))
        )
        allowed = max(1, _reads(claim)) * 10.0 ** (1 - self.digits) * size
        ratio = gap / allowed if allowed else (0.0 if gap == 0 else float("inf"))
        if ratio > self.ratio:
            self.ratio = ratio
            self.worst = (
                f"{render(claim)} is off by {gap:.1e}, within {allowed:.1e}"
                if gap <= allowed
                else f"{render(claim)} is off by {gap:.1e}, beyond {allowed:.1e}"
            )
        return gap <= allowed


def failing_point(
    condition: Condition,
    term: Term,
    arguments: Mapping[str, Any],
) -> tuple[bool, str]:
    """Whether ``condition`` holds at every point it is over, on ``arguments``."""
    from lanky.terms import evaluate

    stmt = term.stmt(condition.stmt)
    sizes = _sizes_of(term, arguments)
    values = _values(arguments)
    values.update(sizes)
    count = 0
    loops = set(stmt.inames)
    sums = [(name, bound) for name, bound in condition.over if name not in loops]
    digits = (
        _AtTheDigits(table_digits(condition.claim, values))
        if condition.kind == "table"
        else None
    )

    def holds(env: dict[str, Any]) -> bool:
        if digits is not None:
            return digits.held(condition.claim, env)
        return _true(evaluate(condition.claim, env))

    def walk(env: dict[str, Any], rest: list) -> tuple[bool, str] | None:
        nonlocal count
        if not rest:
            count += 1
            if count > _MOST_POINTS:
                raise ValueError(f"more than {_MOST_POINTS} points to test")
            if not holds(env):
                names = dict(condition.spelled)
                at = ", ".join(
                    f"{names.get(name, name)}={env[name]}" for name, _ in condition.over
                )
                where = f" at {at}" if at else ""
                if digits is not None:
                    return False, (
                        f"{condition.shown} fails{where} at the tables' "
                        f"{digits.digits} digits: {digits.worst}"
                    )
                return False, f"{condition.shown} fails{where}"
            return None
        (name, bound), tail = rest[0], rest[1:]
        extent = int(evaluate(bound, env))
        for value in range(extent):
            found = walk({**env, name: value}, tail)
            if found is not None:
                return found
        return None

    guard = stmt.guard if stmt.unnarrowed else None
    for point in _statement_points(stmt, sizes):
        env = {**values, **point}
        if guard is not None and not _runs_at(guard, env):
            # the statement does not run here, so it needs nothing here (Codex,
            # #341): a guard that reads data, isl leaves out of the domain
            continue
        found = walk(env, sums)
        if found is not None:
            return found
        if not condition.over:
            # the same claim at every point: once is enough
            break
    if digits is not None and digits.worst:
        return True, f"{digits.worst}, at the tables' {digits.digits} digits"
    return True, f"{count} points"


def _runs_at(guard: Any, env: Mapping[str, Any]) -> bool:
    """Whether a statement's guard holds at a point; ``True`` where it cannot tell."""
    from lanky.terms import evaluate

    try:
        held = evaluate(guard, env)
    except Exception:  # noqa: BLE001 - a point that cannot be ruled out is tested
        return True
    return held is True or (isinstance(held, np.bool_) and bool(held))


def condition_fact(
    condition: Condition,
    term: Term,
    arguments: Mapping[str, Any] | None,
    identifier: str,
    owner: str,
    where: str,
    text: str,
) -> Fact:
    """The row of one condition: tested on the inputs, decided by isl, or at a table."""
    verb = "need" if " and " in condition.theorem else "needs"
    statement = f"{condition.text}, which {condition.theorem} {verb}"
    provenance: dict[str, Any] = {
        "theorem": condition.theorem,
        "hypothesis": condition.hypothesis,
        "condition": render(condition.claim),
        "kind": condition.kind,
    }

    def fact(status: Status, decided_by: str | None, words: str, **extra: Any) -> Fact:
        return Fact(
            id=identifier,
            kind=CONDITION,
            statement=words,
            term=None,
            status=status,
            decided_by=decided_by,
            provenance={**provenance, **extra},
            where=where,
            owner=owner,
        )

    if condition.kind == "index":
        decided, why = _decided_by_isl(condition, term)
        if decided is True:
            return fact(Status.DECIDED, "isl", statement, detail=why)
        if decided is False and not term.stmt(condition.stmt).unnarrowed:
            return fact(Status.REFUTED, "isl", statement, reason=why, detail=why)
        # isl's point may be one a guard that reads data keeps the statement
        # from running at: the condition is tested on the inputs instead
        if arguments is None:
            return fact(Status.ASSUMED, None, statement, reason=why)
    if condition.kind == "table":
        from loopty.verify.unfolding import _read

        constant = {name for name, _ in term.tables}
        read = _read(condition.claim)
        whose = "table's" if len(read) == 1 else "tables'"
        statement = f"{statement}, at the {whose} digits"
        if not read <= constant:
            # tables the kernel takes as arguments: the example inputs' values
            if arguments is None:
                return fact(
                    Status.ASSUMED,
                    None,
                    f"{statement}, on the example inputs",
                    reason=(
                        "no example inputs to test it on: give the schedule some "
                        "with .example(...), or the file an example_inputs()"
                    ),
                )
            statement = f"{statement}, on the example inputs"
        arguments = {**(arguments or {}), **dict(term.tables)}
    elif arguments is None:
        return fact(
            Status.ASSUMED,
            None,
            f"{statement}, on the example inputs",
            reason=(
                "no example inputs to test it on: give the schedule some with "
                ".example(...), or the file an example_inputs()"
            ),
        )
    else:
        statement = f"{statement}, on the example inputs"
    try:
        held, detail = failing_point(condition, term, arguments)
    except Exception as exc:  # noqa: BLE001 - a row, never a crash of the check
        return fact(
            Status.ASSUMED,
            None,
            statement,
            reason=f"the condition could not be evaluated: {type(exc).__name__}: {exc}",
        )
    if held:
        return fact(Status.TESTED, "run", statement, detail=detail)
    return fact(Status.REFUTED, "run", statement, reason=detail, detail=detail)
