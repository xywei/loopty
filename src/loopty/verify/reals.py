"""A postcondition's equations of reals, at the class of what they compare."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import islpy as isl
import numpy as np
import pymbolic.primitives as prim
from lanky.ledger import Fact, Status
from lanky.terms import (
    Abs,
    Comparison,
    Forall,
    Subscript,
    Var,
    conjuncts,
    init_args,
    render,
)

from loopty.ir.expr import (
    ADD_TYPES,
    COMPARISON_TYPES,
    EXPR_NODE_TYPES,
    POWER_TYPES,
    PRODUCT_TYPES,
    QUOTIENT_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)
from loopty.ir.term import ArrType, Reduction, Term
from loopty.verify.typing import AfterCall

__all__ = [
    "AtTheClass",
    "ByTheorem",
    "at_the_class",
    "cited_over_the_reals",
    "comparison_class",
    "proved_over_the_reals",
    "statement",
    "tolerance_words",
]


# {{{ the class of an equation


def _numbers(term: Term) -> set[str]:
    """The kernel's arrays and scalars of reals or complex numbers."""
    from loopty.verify.dataflow import _real

    out = set()
    for name, typ in (*term.params, *term.temporaries):
        sort = typ.dtype if isinstance(typ, ArrType) else typ
        base = sort.base if hasattr(sort, "base") else sort
        if _real(sort) or getattr(base, "name", None) == "Complex":
            out.add(name)
            continue
        try:
            if np.dtype(base).kind == "c":
                out.add(name)
        except TypeError:
            pass
    return out


def comparison_class(term: Term, comparison: Any) -> str:
    """The class an equation of ``term``'s numbers is compared at, ``exact`` if none."""
    from loopty.ir.trace import EXACTNESS_ORDER
    from loopty.verify.dataflow import exact
    from loopty.verify.hypotheses import _names
    from loopty.verify.tolerance import element_class, output_class

    numbers = _numbers(term)
    names = _names(comparison) & numbers
    if not names or exact(comparison, numbers):
        return "exact"
    types = dict((*term.params, *term.temporaries))
    classes = ["exact"]
    for name in names:
        typ = types.get(name)
        if isinstance(typ, ArrType):
            classes.append(output_class(term, name))
        elif typ is not None:
            classes.append(element_class(typ))
    known = [c for c in classes if c in EXACTNESS_ORDER]
    return max(known, key=EXACTNESS_ORDER.index)


def _within(left: Any, right: Any, exactness: str) -> Any:
    """``|left - right| <= eps * (|right| + 1)``: the comparison of a class."""
    from loopty.verify.tolerance import TOLERANCE, TOLERANCE_FLOOR

    return Comparison(
        Abs(left - right),
        "<=",
        TOLERANCE[exactness] * (Abs(right) + TOLERANCE_FLOOR),
    )


def _classes(term: Term, prop: Any) -> list[str]:
    """The classes of the equations of ``prop`` that are compared within one."""
    out = []
    for node in _walk(prop):
        if isinstance(node, COMPARISON_TYPES) and node.operator == "==":
            exactness = comparison_class(term, node)
            if exactness != "exact":
                out.append(exactness)
    return out


def _walk(expr: Any) -> list[Any]:
    out: list[Any] = []
    stack = [expr]
    while stack:
        node = stack.pop()
        if isinstance(node, tuple | list):
            stack.extend(node)
        elif isinstance(node, EXPR_NODE_TYPES):
            out.append(node)
            stack.extend(init_args(node))
    return out


def at_the_class(term: Term, prop: Any) -> Any:
    """``prop`` with each equation of numbers that rounds read at its class."""
    from loopty.math import _mapped

    def leaf(node: Any) -> Any:
        if isinstance(node, COMPARISON_TYPES) and node.operator == "==":
            exactness = comparison_class(term, node)
            if exactness != "exact":
                return _within(node.left, node.right, exactness)
            return node
        return None

    return _mapped(prop, leaf)


def tolerance_words(term: Term, prop: Any) -> str:
    """``, to the approx tolerance`` where an equation of ``prop`` is at its class."""
    classes = list(dict.fromkeys(_classes(term, prop)))
    return f", to the {' and '.join(classes)} tolerance" if classes else ""


def statement(term: Term, prop: Any) -> str:
    """The claim as the ledger says it: its text and the tolerance it is compared to."""
    return render(prop) + tolerance_words(term, prop)


# }}}


# {{{ proved over the reals


class _Unstated(Exception):
    """A claim at the class that is not stated for Lean, and why."""


def _concrete(value: Any) -> int | None:
    if isinstance(value, bool | np.bool_):
        return None
    if isinstance(value, int | np.integer):
        return int(value)
    return None


def _points(
    domain: Any, fixed: dict[str, int], inames: Sequence[str]
) -> list[dict[str, int]]:
    """The points of ``domain`` with the ``fixed`` dimensions at their values."""
    names = domain.get_var_names(isl.dim_type.set)
    found = domain
    for position, name in enumerate(domain.get_var_names(isl.dim_type.param)):
        if name not in fixed:
            raise _Unstated(f"a sum's bound is {name}, which has no value here")
        found = found.fix_val(isl.dim_type.param, position, fixed[name])
    for position, name in enumerate(names):
        if name in fixed:
            found = found.fix_val(isl.dim_type.set, position, fixed[name])
    if not found.is_bounded():
        raise _Unstated("a sum has no end")
    points: list[dict[str, int]] = []

    def take(point: Any) -> None:
        values = {
            name: int(point.get_coordinate_val(isl.dim_type.set, k).to_python())
            for k, name in enumerate(names)
        }
        points.append({name: values[name] for name in inames})

    found.foreach_point(take)
    points.sort(key=lambda point: [point[name] for name in inames])
    return points


def _constant_fiber(reduction: Reduction, domain: isl.Set) -> list[dict[str, int]]:
    """The same finite reduction points at every instance of the writer."""
    space = isl.dim_type.set
    names = reduction.domain.get_var_names(space)
    outer = domain.get_var_names(space)
    if names != [*outer, *reduction.inames]:
        raise _Unstated("the sum's enclosing loops differ from the statement's")
    inner = reduction.domain.project_out(space, 0, len(outer))
    inner = inner.project_out(isl.dim_type.param, 0, inner.dim(isl.dim_type.param))
    if not inner.is_bounded():
        raise _Unstated("the sum has no fixed finite bounds across the enclosing loops")
    points = _points(inner, {}, reduction.inames)
    for point in points:
        fiber = reduction.domain
        for name, value in point.items():
            fiber = fiber.fix_val(space, names.index(name), value)
        where = fiber.project_out(space, len(outer), len(point))
        if not where.is_equal(domain):
            raise _Unstated("the sum's points vary across the statement's loops")
    return points


def _expanded(
    expr: Any,
    values: dict[str, int],
    term: Term,
    read_tables: bool = True,
    *,
    outer_domain: isl.Set | None = None,
) -> Any:
    """``expr`` at ``values``: each sum written out and each table read at its point."""
    from loopty.verify.hypotheses import substitute

    tables = dict(term.tables) if read_tables else {}

    def walk(node: Any) -> Any:
        if isinstance(node, Reduction):
            if node.op != "sum":
                raise _Unstated(f"a {node.op} is no sum of terms")
            # the sum is no pymbolic node, and its body is put at the point
            # with the loops around it
            points = (
                _points(node.domain, values, node.inames)
                if outer_domain is None
                else _constant_fiber(node, outer_domain)
            )
            pieces = [
                walk(substitute(node.body, {**values, **point})) for point in points
            ]
            if not pieces:
                return 0
            total = pieces[0]
            for piece in pieces[1:]:
                total = total + piece
            return total
        if isinstance(node, SUBSCRIPT_TYPES) and isinstance(
            node.aggregate, VAR_TYPES
        ):
            index = node.index if isinstance(node.index, tuple) else (node.index,)
            index = tuple(walk(item) for item in index)
            if node.aggregate.name in tables:
                at = tuple(_concrete(item) for item in index)
                if any(item is None for item in at):
                    raise _Unstated(
                        f"{render(node)} reads a table at a point with no value"
                    )
                return float(np.asarray(tables[node.aggregate.name])[at])
            return Subscript(node.aggregate, index if len(index) > 1 else index[0])
        if isinstance(node, tuple):
            return tuple(walk(item) for item in node)
        if isinstance(node, EXPR_NODE_TYPES):
            args = init_args(node)
            mapped = tuple(walk(arg) for arg in args)
            if all(a is b for a, b in zip(mapped, args, strict=True)):
                return node
            return type(node)(*mapped)
        return node

    return walk(substitute(expr, dict(values)))


def _cell_value(
    term: Term, cell: Any, written: set[str], read_tables: bool = True
) -> tuple[str, Any]:
    """The array of ``cell`` and what its statement leaves there, over the inputs."""
    array = cell.aggregate.name
    index = cell.index if isinstance(cell.index, tuple) else (cell.index,)
    at = tuple(_concrete(item) for item in index)
    if any(item is None for item in at):
        raise _Unstated(f"{render(cell)} is no cell at a point with a value")
    from loopty.ir.handles import statement_names

    named = statement_names(term)
    found = []
    for stmt in term.stmts:
        if (
            stmt.assignee.array != array
            or stmt.kind != "assign"
            or stmt.guard is not None
        ):
            continue
        indices = tuple(stmt.assignee.indices)
        if len(indices) != len(at):
            continue
        values: dict[str, int] = {}
        stored_here = True
        for item, value in zip(indices, at, strict=True):
            if isinstance(item, VAR_TYPES) and item.name in stmt.inames:
                if values.setdefault(item.name, value) != value:
                    stored_here = False
            elif _concrete(item) is not None:
                # a cell the statement names, y[0]
                stored_here = stored_here and _concrete(item) == value
            else:
                raise _Unstated(
                    f"{named(stmt.id)} stores {array} at cells that are not its loops"
                )
        if not stored_here:
            continue
        if set(values) != set(stmt.inames):
            raise _Unstated(
                f"{named(stmt.id)} stores {array} at cells that are not its loops"
            )
        domain = stmt.domain
        if domain.dim(isl.dim_type.param):
            raise _Unstated(
                f"the loops of {named(stmt.id)} run to a size, which has no value here"
            )
        point = domain
        for position, name in enumerate(domain.get_var_names(isl.dim_type.set)):
            point = point.fix_val(isl.dim_type.set, position, values[name])
        if point.is_empty():
            continue
        from loopty.verify.hypotheses import _names

        if _names(stmt.expr) & written:
            raise _Unstated(f"{named(stmt.id)} reads what {term.name} writes")
        found.append(_expanded(stmt.expr, values, term, read_tables))
    if len(found) != 1:
        raise _Unstated(f"no one statement of {term.name} stores {render(cell)}")
    return array, found[0]


def _cells(prop: Any, written: set[str]) -> list[Any]:
    """The cells of written arrays ``prop`` reads, each once, in order."""
    out: dict[str, Any] = {}
    for node in _walk(prop):
        if (
            isinstance(node, SUBSCRIPT_TYPES)
            and isinstance(node.aggregate, VAR_TYPES)
            and node.aggregate.name in written
        ):
            out.setdefault(render(node), node)
    return list(out.values())


def _sorts(term: Term) -> dict[str, Any]:
    from lanky.prelude import Real

    from loopty.verify.dataflow import _real

    return {
        name: Real
        for name, typ in term.params
        if _real(typ.dtype if isinstance(typ, ArrType) else typ)
    }


def _quantified_claim(
    claim: Any, prop: Forall, term: Term, written: set[str]
) -> tuple[Any, Any]:
    """State the real comparison at a generic point and instantiate its stores there."""
    from loopty.verify.dataflow import _equation
    from loopty.verify.hypotheses import _domain_condition, _names, substitute
    from loopty.verify.obligations import _lanky_obligations

    lanky = _lanky_obligations()
    # The point is free in the goal and fresh for every input and writer.
    mapping = {}
    for var, sort in prop.binders:
        point = claim.fresh(var.name)
        conditions = _domain_condition(var, sort, point)
        if conditions is None:
            raise _Unstated(f"the quantified index {var.name} has sort {sort}")
        claim.coords.append(point)
        claim.hypotheses.extend(
            substitute(condition, mapping) for condition in conditions
        )
        mapping[var.name] = point
    if prop.guard is not None:
        claim.hypotheses.append(substitute(prop.guard, mapping))
    goal = substitute(prop.body, mapping)
    if not isinstance(goal, COMPARISON_TYPES):
        raise _Unstated(f"{render(goal)} is not a comparison")
    instances = []
    for cell in _cells(goal, written):
        index = cell.index if isinstance(cell.index, tuple) else (cell.index,)
        for stmt in term.stmts:
            if stmt.assignee.array != cell.aggregate.name:
                continue
            if stmt.kind != "assign" or stmt.guard is not None:
                raise _Unstated(f"the store to {render(cell)} is not unconditional")
            indices = stmt.assignee.indices
            if (
                len(indices) != len(index)
                or not all(isinstance(i, VAR_TYPES) for i in indices)
                or {i.name for i in indices} != set(stmt.inames)
                or len(indices) != len(stmt.inames)
            ):
                raise _Unstated(
                    f"the store to {render(cell)} does not use its loop coordinates"
                )
            expr = _expanded(stmt.expr, {}, term, outer_domain=stmt.domain)
            if _names(expr) & written:
                raise _Unstated(f"the store to {render(cell)} reads a written array")
            equation = _equation(replace(stmt, expr=expr))
            if not isinstance(equation, Forall):
                raise _Unstated(
                    f"the domain of the store to {render(cell)} cannot be stated"
                )
            claim.hypotheses.append(equation)
            at = {i.name: value for i, value in zip(indices, index, strict=True)}
            instances.append(
                (render(equation), tuple(at[name] for name in stmt.inames))
            )
    closed = claim.close(at_the_class(term, goal))
    guards = [render(part) for part in conjuncts(closed.guard)]
    return closed, lanky.Hints(
        instances=tuple(
            lanky.Instance(guards.index(equation), values)
            for equation, values in instances
        )
    )


@dataclass(frozen=True)
class AtTheClass(AfterCall):
    """A postcondition of reals as its fact's term: run natively, proved over the reals.
    """

    term: Term | None = None

    def lean_obligation(self) -> Any:
        """One part per conjunct, about reals: Mathlib's (:mod:`lanky.obligations`)."""
        from loopty.verify.obligations import Claim, _declined, _lanky_obligations

        lanky = _lanky_obligations()
        if "mathlib" not in getattr(lanky.Part, "__dataclass_fields__", {}):
            return _declined(
                "the claim is about real numbers, and this lanky states no part of "
                "Mathlib's"
            )
        term = self.term
        assert term is not None
        written = {stmt.assignee.array for stmt in term.stmts}
        sorts = _sorts(term)
        parts = []
        try:
            for k, conjunct in enumerate(conjuncts(self.claim)):
                claim = Claim(term, sorts=sorts)
                if isinstance(conjunct, Forall):
                    closed, hints = _quantified_claim(claim, conjunct, term, written)
                else:
                    if not isinstance(conjunct, COMPARISON_TYPES):
                        raise _Unstated(f"{render(conjunct)} is not a comparison")
                    for cell in _cells(conjunct, written):
                        _array, value = _cell_value(term, cell, written)
                        claim.hypotheses.append(Comparison(cell, "==", value))
                    closed = claim.close(at_the_class(term, conjunct))
                    hints = lanky.Hints()
                parts.append(
                    lanky.Part(
                        f"conjunct_{k}",
                        render(conjunct),
                        closed,
                        hints,
                        mathlib=True,
                    )
                )
        except _Unstated as exc:
            return _declined(f"the claim is not stated for Lean: {exc}")
        extra = {}
        if "stated_by" in getattr(lanky.Obligation, "__dataclass_fields__", {}):
            extra["stated_by"] = "loopty"
        # no solver decided it, or found hints: the native runs tested it
        return lanky.Obligation(parts=tuple(parts), **extra)


def proved_over_the_reals(
    term: Term, post: Fact, stored: Any, faithful: str
) -> tuple[Fact, list[Fact]] | None:
    """``post`` with a term Lean can prove it from, and what it rests on, or ``None``.
    """
    claim = term.post
    if claim is None or post.status is Status.REFUTED or not _classes(term, claim):
        return None
    written = {stmt.assignee.array for stmt in term.stmts}
    arrays = list(
        dict.fromkeys(cell.aggregate.name for cell in _cells(claim, written))
    )
    if not arrays or not all(
        array in stored.facts and stored.facts[array].kind == "single-assignment"
        for array in arrays
    ):
        return None
    needed = [stored.facts[array] for array in arrays]
    fact = Fact(
        id=post.id,
        kind=post.kind,
        statement=post.statement,
        term=AtTheClass(term.name, claim, term),
        status=post.status,
        decided_by=post.decided_by,
        provenance={
            **post.provenance,
            "rule": (
                "each equation of reals is compared within its class's tolerance, "
                "as the compiled run is with the native one; Lean proves it of "
                "the term read over the reals, from what the kernel stores, no "
                "cell of " + ", ".join(arrays) + " stored twice or read before "
                "its store; the floats the kernel produces are what the native "
                "runs test"
            ),
        },
        where=post.where,
        owner=post.owner,
        rests_on=(*post.rests_on, *(fact.id for fact in needed), faithful),
    )
    return fact, needed


# }}}


# {{{ by a cited theorem, under conditions on the kernel's tables


def _written_out(expr: Any) -> Any:
    """``expr`` with each sum over a literal range written out, term by term."""
    from lanky.terms import Sum as LankySum

    from loopty.verify.hypotheses import substitute

    if isinstance(expr, LankySum):
        bounds = []
        for _var, sort in expr.binders:
            bound = getattr(sort, "bound", None)
            if expr.guard is not None or _concrete(bound) is None:
                body = _written_out(expr.body)
                return LankySum(expr.binders, body, expr.guard)
            bounds.append(_concrete(bound))
        pieces: list[Any] = []

        def walk(k: int, env: dict[str, int]) -> None:
            if k == len(bounds):
                pieces.append(_written_out(substitute(expr.body, dict(env))))
                return
            for value in range(bounds[k]):
                walk(k + 1, {**env, expr.binders[k][0].name: value})

        walk(0, {})
        if not pieces:
            return 0
        total = pieces[0]
        for piece in pieces[1:]:
            total = total + piece
        return total
    if isinstance(expr, EXPR_NODE_TYPES):
        args = init_args(expr)
        mapped = tuple(_written_out(arg) for arg in args)
        if all(a is b for a, b in zip(mapped, args, strict=True)):
            return expr
        return type(expr)(*mapped)
    if isinstance(expr, tuple):
        return tuple(_written_out(item) for item in expr)
    return expr


def _flat(expr: Any) -> Any:
    """``expr`` with nested sums and products flat, and a sum's zero terms left out."""
    if isinstance(expr, ADD_TYPES | PRODUCT_TYPES):
        kind = prim.Sum if isinstance(expr, ADD_TYPES) else prim.Product
        children: list[Any] = []
        for child in expr.children:
            child = _flat(child)
            if isinstance(child, kind):
                children.extend(child.children)
            else:
                children.append(child)
        if kind is prim.Sum:
            children = [
                child
                for child in children
                if not (isinstance(child, int | float) and child == 0)
            ]
        if not children:
            return 0 if kind is prim.Sum else 1
        if len(children) == 1:
            return children[0]
        return type(expr)(tuple(children))
    if isinstance(expr, EXPR_NODE_TYPES):
        args = init_args(expr)
        mapped = tuple(_flat(arg) for arg in args)
        if all(a is b for a, b in zip(mapped, args, strict=True)):
            return expr
        return type(expr)(*mapped)
    if isinstance(expr, tuple):
        return tuple(_flat(item) for item in expr)
    return expr


@dataclass(frozen=True)
class ByTheorem(AfterCall):
    """A postcondition of reals that a cited theorem concludes, as its fact's term."""

    term: Term | None = None
    theorem: Any = None
    conditions: tuple[Any, ...] = ()

    def lean_obligation(self) -> Any:
        from lanky.prelude import Real

        from loopty.verify.obligations import (
            Claim,
            _declined,
            _lanky_obligations,
            cited,
        )
        from loopty.verify.rewriting import cited as statement_of

        lanky = _lanky_obligations()
        if "mathlib" not in getattr(lanky.Part, "__dataclass_fields__", {}):
            return _declined(
                "the claim is about real numbers, and this lanky states no part of "
                "Mathlib's"
            )
        term = self.term
        assert term is not None
        written = {stmt.assignee.array for stmt in term.stmts}
        sorts = _sorts(term)
        sorts.update({name: Real for name, _ in term.tables})
        statement = statement_of(self.theorem)
        if statement is None:
            return _declined(f"{self.theorem!r} has no statement to restate")
        parts = []
        try:
            for k, conjunct in enumerate(conjuncts(self.claim)):
                if not isinstance(conjunct, COMPARISON_TYPES):
                    raise _Unstated(f"{render(conjunct)} is not a comparison")
                claim = Claim(term, sorts=sorts)
                for cell in _cells(conjunct, written):
                    _array, value = _cell_value(term, cell, written, read_tables=False)
                    claim.hypotheses.append(Comparison(cell, "==", value))
                claim.hypotheses.append(statement)
                claim.hypotheses.extend(self.conditions)
                closed = claim.close(conjunct)
                guards = [render(part) for part in conjuncts(closed.guard)]
                parts.append(
                    lanky.Part(
                        f"conjunct_{k}",
                        render(conjunct),
                        closed,
                        _unfolding(lanky, closed, render(statement)),
                        mathlib=True,
                        **cited(guards, (self.theorem,)),
                    )
                )
        except _Unstated as exc:
            return _declined(f"the claim is not stated for Lean: {exc}")
        extra = {}
        if "stated_by" in getattr(lanky.Obligation, "__dataclass_fields__", {}):
            extra["stated_by"] = "loopty"
        return lanky.Obligation(parts=tuple(parts), **extra)


def _unfolding(lanky: Any, closed: Any, statement: str) -> Any:
    """A :class:`ByTheorem` part's script: its equations rewritten with, then ``ring``.
    """
    rewrite = getattr(lanky, "Rewrite", None)
    fields = getattr(lanky.Hints, "__dataclass_fields__", {})
    if rewrite is None or "rewrites" not in fields:
        return lanky.Hints()
    steps = tuple(
        rewrite(position)
        for position, part in enumerate(conjuncts(closed.guard))
        if isinstance(part, COMPARISON_TYPES)
        and part.operator == "=="
        and render(part) != statement
    )
    return lanky.Hints(rewrites=steps) if steps else lanky.Hints()


def _concluded(
    theorem: Any, term: Term, claim: Any, written: set[str]
) -> dict[str, Any] | None:
    """Where ``theorem`` concludes ``claim`` of what ``term`` stores: its bindings."""
    from lanky.prelude import FnType

    from loopty.verify.hypotheses import _Matcher
    from loopty.verify.rewriting import _base

    goal = getattr(theorem, "goal", None)
    variables = dict(getattr(theorem, "variables", ()) or ())
    if goal is None or not variables:
        return None
    functions = {
        name for name, sort in variables.items() if isinstance(_base(sort), FnType)
    }
    scalars = set(variables) - functions
    equations = [
        part
        for part in conjuncts(_written_out(goal))
        if isinstance(part, COMPARISON_TYPES) and part.operator == "=="
    ]
    sigma: dict[str, Any] = {}
    for conjunct in conjuncts(claim):
        if not (isinstance(conjunct, COMPARISON_TYPES) and conjunct.operator == "=="):
            return None
        cells = _cells(conjunct.left, written)
        if len(cells) != 1 or cells[0] is not conjunct.left:
            return None
        try:
            _array, value = _cell_value(term, cells[0], written, read_tables=False)
        except _Unstated:
            return None
        value = _flat(value)
        if _cells(conjunct.right, written):
            # a right side that reads what the kernel writes is not about its inputs
            return None
        for equation in equations:
            trial = dict(sigma)
            matcher = _Matcher(functions, scalars)
            if not matcher.match(_flat(equation.left), value, trial, {}):
                continue
            concluded = _concluded_side(equation.right, trial, variables, functions)
            if _one_value(concluded, conjunct.right):
                sigma = trial
                break
        else:
            return None
    return sigma


def _concluded_side(
    side: Any, sigma: dict[str, Any], variables: dict[str, Any], functions: set[str]
) -> Any:
    """A side of a theorem's equation at ``sigma``; ``None`` if a variable is free."""
    from lanky.terms import free_variables

    from loopty.verify.unfolding import _instantiate

    if (set(variables) - set(sigma)) & set(free_variables(side)):
        return None
    bound = {
        name: (Var(value) if isinstance(value, str) else value)
        for name, value in sigma.items()
    }
    return _instantiate(side, bound, functions)


def _one_value(concluded: Any, claimed: Any) -> bool:
    """Whether a theorem's right side at its binding is the claim's, by algebra."""
    if concluded is None:
        return False
    try:
        return _polynomial(concluded) == _polynomial(claimed)
    except _Unstated:
        return False


def _polynomial(expr: Any) -> dict[tuple, Any]:
    """``expr`` as a polynomial: each monomial and its coefficient (:func:`_one_value`).
    """
    import math
    import numbers
    from fractions import Fraction

    if isinstance(expr, bool | np.bool_):
        raise _Unstated("a truth value is no number")
    if isinstance(expr, numbers.Rational):
        return {(): Fraction(expr)} if expr else {}
    if isinstance(expr, float | np.floating):
        if not math.isfinite(float(expr)):
            raise _Unstated(f"{expr} is not finite")
        return {(): Fraction(float(expr))} if expr else {}
    if isinstance(expr, ADD_TYPES):
        out: dict[tuple, Any] = {}
        for child in expr.children:
            out = _added(out, _polynomial(child))
        return out
    if isinstance(expr, PRODUCT_TYPES):
        out = {(): Fraction(1)}
        for child in expr.children:
            out = _multiplied(out, _polynomial(child))
        return out
    if isinstance(expr, QUOTIENT_TYPES):
        denominator = _polynomial(expr.denominator)
        if set(denominator) == {()}:
            inverse = {(): 1 / denominator[()]}
            return _multiplied(_polynomial(expr.numerator), inverse)
    if (
        isinstance(expr, POWER_TYPES)
        and isinstance(expr.exponent, int | np.integer)
        and not isinstance(expr.exponent, bool | np.bool_)
        and 0 <= int(expr.exponent) <= 16
    ):
        base = _polynomial(expr.base)
        out = {(): Fraction(1)}
        for _ in range(int(expr.exponent)):
            out = _multiplied(out, base)
        return out
    return {((_indeterminate(expr), 1),): Fraction(1)}


def _indeterminate(expr: Any) -> str:
    """The key of a subterm read as an indeterminate: its kind, its parts read so."""
    if isinstance(expr, VAR_TYPES):
        return f"var {expr.name}"
    if not isinstance(expr, EXPR_NODE_TYPES):
        return repr(expr)
    from loopty.ir.expr import node_kind

    kind = node_kind(expr)

    def part(item: Any) -> str:
        if isinstance(item, EXPR_NODE_TYPES | int | float | np.number):
            return repr(sorted(_polynomial(item).items()))
        if isinstance(item, tuple):
            return "(" + ", ".join(part(inner) for inner in item) + ")"
        return repr(item)

    return f"{kind}({'; '.join(part(arg) for arg in init_args(expr))})"


def _added(first: dict[tuple, Any], second: dict[tuple, Any]) -> dict[tuple, Any]:
    out = dict(first)
    for monomial, value in second.items():
        total = out.get(monomial, 0) + value
        if total:
            out[monomial] = total
        else:
            out.pop(monomial, None)
    return out


def _multiplied(first: dict[tuple, Any], second: dict[tuple, Any]) -> dict[tuple, Any]:
    out: dict[tuple, Any] = {}
    for one, a in first.items():
        for other, b in second.items():
            powers = dict(one)
            for key, power in other:
                powers[key] = powers.get(key, 0) + power
            out = _added(out, {tuple(sorted(powers.items())): a * b})
    return out


def cited_over_the_reals(
    term: Term,
    post: Fact,
    stored: Any,
    faithful: str,
    theorems: Sequence[Any],
    owner: str,
    identifier: Any,
) -> tuple[Fact, list[Fact], list[Fact]] | None:
    """``post`` concluded by a theorem the kernel cites, and the rows it rests on."""
    from loopty.verify.rewriting import (
        Condition,
        _condition_kind,
        condition_fact,
    )
    from loopty.verify.unfolding import _instantiate

    claim = term.post
    if claim is None or post.status is Status.REFUTED or not _classes(term, claim):
        return None
    written = {stmt.assignee.array for stmt in term.stmts}
    arrays = list(
        dict.fromkeys(cell.aggregate.name for cell in _cells(claim, written))
    )
    if not arrays or not all(
        array in stored.facts and stored.facts[array].kind == "single-assignment"
        for array in arrays
    ):
        return None
    for theorem in theorems:
        try:
            sigma = _concluded(theorem, term, claim, written)
        except Exception:  # noqa: BLE001 - a theorem that does not conclude it
            sigma = None
        if sigma is None:
            continue
        from lanky.prelude import FnType

        from loopty.verify.rewriting import _base

        variables = dict(theorem.variables)
        functions = {
            name for name, sort in variables.items() if isinstance(_base(sort), FnType)
        }
        bound = {
            name: (Var(value) if isinstance(value, str) else value)
            for name, value in sigma.items()
        }
        cell = _cells(claim, written)[0]
        stmt = next(
            other for other in term.stmts if other.assignee.array == cell.aggregate.name
        )
        conditions = []
        for name, prop in getattr(theorem, "hypotheses", ()):
            instance = _instantiate(prop, dict(bound), functions)
            conditions.append(
                Condition(
                    theorem=theorem.__name__,
                    hypothesis=name,
                    claim=instance,
                    kind=_condition_kind(instance, term, ()),
                    over=(),
                    stmt=stmt.id,
                    spelled=tuple(
                        zip(stmt.inames, stmt.spelled or stmt.inames, strict=False)
                    ),
                )
            )
        rows = [
            condition_fact(
                condition,
                term,
                None,
                identifier(f"cited-condition:{position}"),
                owner,
                post.where,
                theorem.__name__,
            )
            for position, condition in enumerate(conditions)
        ]
        needed = [stored.facts[array] for array in arrays]
        tables = _listed([name for name, _ in term.tables])
        fact = Fact(
            id=post.id,
            kind=post.kind,
            statement=f"{render(claim)}, by {theorem.__name__}",
            term=ByTheorem(
                term.name,
                claim,
                term,
                theorem,
                tuple(condition.claim for condition in conditions),
            ),
            status=post.status,
            decided_by=post.decided_by,
            provenance={
                **post.provenance,
                "rule": (
                    f"{theorem.__name__} concludes it of what the kernel stores, "
                    f"where its tables {tables} are as {theorem.__name__} takes "
                    "them, which a row tests at the tables' digits; Lean proves it "
                    "over the reals from them, no cell of "
                    + ", ".join(arrays)
                    + " stored twice or read before its store; the floats the "
                    "kernel produces are what the native runs test, at the class"
                ),
            },
            where=post.where,
            owner=post.owner,
            rests_on=(
                *post.rests_on,
                *(fact.id for fact in needed),
                faithful,
                getattr(theorem, "fact_id", theorem.__name__),
                *(row.id for row in rows),
            ),
        )
        return fact, needed, rows
    return None


def _listed(names: Sequence[str]) -> str:
    if len(names) <= 1:
        return "".join(names)
    return f"{', '.join(names[:-1])} and {names[-1]}"


# }}}
