"""A cited theorem applied to the terms a kernel adds: one row per series."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from lanky.ledger import Fact, Status, fact_id
from lanky.prelude import Complex, FnType, Nat, Real, Refined, Sort
from lanky.terms import Call, Comparison, Forall, Var, conjuncts, init_args, render

from loopty.ir.expr import (
    ADD_TYPES,
    COMPARISON_TYPES,
    EXPR_NODE_TYPES,
    VAR_TYPES,
)
from loopty.ir.term import ArrType, Reduction, Stmt, Term

__all__ = ["Series", "SeriesTerms", "series_applications", "series_facts"]

#: The kind of the rows, a cited theorem's application
#: (:data:`loopty.verify.dataflow.APPLIED`).
KIND = "by-theorem"

#: The most nodes of a statement's term a theorem's term is matched against.
_MOST_NODES = 20_000


# {{{ the theorems


@dataclass(frozen=True)
class _SeriesTheorem:
    """A theorem that concludes a series' terms: ``all(c(n) == E for n ...)``."""

    theorem: Any
    family: str
    binder: Var
    sort: Any
    term: Any
    guard: Any


@dataclass(frozen=True)
class _Identity:
    """A theorem whose conclusion is an equation of scalar variables: ``L == R``."""

    theorem: Any
    left: Any
    right: Any


def _families(theorem: Any) -> set[str]:
    return {
        name
        for name, sort in getattr(theorem, "variables", ())
        if isinstance(sort, FnType)
    }


def _series_theorem(theorem: Any) -> _SeriesTheorem | None:
    """``theorem`` read as one about a series' terms, or ``None``."""
    from loopty.verify.hypotheses import _call_spine, _names

    goal = getattr(theorem, "goal", None)
    families = _families(theorem)
    if not isinstance(goal, Forall) or len(goal.binders) != 1:
        return None
    ((var, sort),) = goal.binders
    body = goal.body
    if not (isinstance(body, COMPARISON_TYPES) and body.operator == "=="):
        return None
    for left, right in ((body.left, body.right), (body.right, body.left)):
        spine = _call_spine(left)
        if spine is None or spine[0] not in families or len(spine[1]) != 1:
            continue
        (argument,) = spine[1]
        if not (isinstance(argument, VAR_TYPES) and argument.name == var.name):
            continue
        if _names(right) & families:
            # a term the family itself gives is no closed form
            continue
        return _SeriesTheorem(theorem, spine[0], var, sort, right, goal.guard)
    return None


def _identity(theorem: Any) -> _Identity | None:
    """``theorem`` read as an identity of its scalar variables, or ``None``."""
    goal = getattr(theorem, "goal", None)
    if _families(theorem) or not (
        isinstance(goal, COMPARISON_TYPES) and goal.operator == "=="
    ):
        return None
    return _Identity(theorem, goal.left, goal.right)


def _scalars(theorem: Any) -> set[str]:
    return {
        name
        for name, sort in getattr(theorem, "variables", ())
        if not isinstance(sort, FnType)
    }


# }}}


# {{{ the terms a kernel adds


@dataclass(frozen=True)
class Series:
    """A series theorem's terms, found in one statement of a kernel."""

    theorem: Any
    family: str
    binder: str
    stmt: Stmt
    bindings: tuple[tuple[str, Any], ...]
    rewrites: tuple[tuple[Any, tuple[tuple[str, Any], ...]], ...]
    terms: tuple[tuple[int | Var, Any], ...]
    order_domain: Any = None

    @property
    def orders(self) -> tuple[int | Var, ...]:
        return tuple(order for order, _ in self.terms)


def _nodes(expr: Any) -> list[Any]:
    """Every node of ``expr``, outermost first, at most :data:`_MOST_NODES`."""
    from loopty.ir.term import Reduction

    out: list[Any] = []
    stack = [expr]
    while stack and len(out) < _MOST_NODES:
        node = stack.pop()
        if isinstance(node, tuple | list):
            stack.extend(reversed(node))
            continue
        if isinstance(node, Reduction):
            # a kernel's sum, whose body holds what it adds
            stack.append(node.body)
            continue
        if not isinstance(node, EXPR_NODE_TYPES):
            continue
        out.append(node)
        stack.extend(reversed(init_args(node)))
    return out


def _addends(expr: Any) -> list[tuple[Any, Reduction | None]]:
    """What ``expr`` adds: each term of a sum in it, outermost first."""
    out = []
    stack = [(expr, None)]
    seen = 0
    while stack and seen < _MOST_NODES:
        node, reduction = stack.pop()
        if isinstance(node, tuple | list):
            stack.extend((child, reduction) for child in reversed(node))
            continue
        if isinstance(node, Reduction):
            if node.op == "sum":
                out.append((node.body, node))
            stack.append((node.body, node))
            continue
        if not isinstance(node, EXPR_NODE_TYPES):
            continue
        seen += 1
        if isinstance(node, ADD_TYPES):
            out.extend((child, reduction) for child in node.children)
        stack.extend((child, reduction) for child in reversed(init_args(node)))
    return out


def _kernel_sorts(term: Term) -> dict[str, Any]:
    """Each of the kernel's arrays and scalars as Lean reads it, of numbers."""
    from lanky.prelude import Int

    from loopty.verify.obligations import _array_sort

    out: dict[str, Any] = {}
    for name, typ in term.params:
        sort = _number_sort(typ) or Int
        out[name] = _array_sort(typ.ndim, sort) if isinstance(typ, ArrType) else sort
    return out


def _kind(expr: Any, types: dict[str, Any]) -> str | None:
    """``ℂ``, ``ℝ`` or ``Int``: what ``expr`` is a number of, in ``types``."""
    from lanky.lean import number_type

    try:
        return number_type(expr, types, mathlib=True)
    except Exception:  # noqa: BLE001 - what cannot be read is of no kind
        return None


def _of_its_sorts(
    series: _SeriesTheorem,
    sigma: dict[str, Any],
    used: Sequence[tuple[_Identity, dict[str, Any]]],
    added: Any,
    types: dict[str, Any],
) -> bool:
    """Whether each binding is of the sort the theorem takes it at."""
    from loopty.verify.hypotheses import substitute

    def same(ours: Any, name: Any, scope: dict[str, Any]) -> bool:
        # a side whose kind cannot be read is not known to be the same
        kind = _kind(ours, types)
        return kind is not None and kind == _kind(name, scope)

    theirs = dict(series.theorem.variables)
    for name, value in sigma.items():
        if not same(value, Var(name), theirs):
            return False
    for identity, values in used:
        own = dict(identity.theorem.variables)
        for name, value in values.items():
            if not same(substitute(value, sigma), Var(name), own):
                return False
    return same(added, Call(Var(series.family), (0,)), theirs)


def _replaced(expr: Any, found: Any, by: Any) -> Any:
    """``expr`` with the node ``found``, that one object, replaced by ``by``."""
    if expr is found:
        return by
    if isinstance(expr, tuple):
        items = tuple(_replaced(item, found, by) for item in expr)
        return expr if all(a is b for a, b in zip(items, expr, strict=True)) else items
    if isinstance(expr, EXPR_NODE_TYPES):
        args = init_args(expr)
        items = tuple(_replaced(arg, found, by) for arg in args)
        if all(a is b for a, b in zip(items, args, strict=True)):
            return expr
        return type(expr)(*items)
    return expr


#: The most ways of rewriting a series' term by the identities that are tried.
_MOST_PATTERNS = 64


def _patterns(
    series: _SeriesTheorem, identities: Sequence[_Identity]
) -> list[tuple[Any, tuple[tuple[_Identity, dict[str, Any]], ...]]]:
    """The series' term, and each way of rewriting it by the identities, right to left.
    """
    from loopty.verify.hypotheses import _Matcher, substitute

    patterns: list[tuple[Any, tuple[tuple[_Identity, dict[str, Any]], ...]]] = [
        (series.term, ())
    ]
    for identity in identities:
        matcher = _Matcher(set(), _scalars(identity.theorem))
        more = []
        for pattern, used in patterns:
            for node in _nodes(pattern):
                sigma: dict[str, Any] = {}
                if not matcher.match(identity.right, node, sigma, {}):
                    continue
                rewritten = _replaced(pattern, node, substitute(identity.left, sigma))
                more.append((rewritten, (*used, (identity, sigma))))
        patterns = (patterns + more)[:_MOST_PATTERNS]
    return patterns


def _order(value: Any, series: _SeriesTheorem) -> int | None:
    """``value`` as a point of the series' index that its guard admits, or ``None``."""
    from lanky.terms import evaluate

    if isinstance(value, bool | np.bool_) or not isinstance(value, int | np.integer):
        return None
    order = int(value)
    base = series.sort
    while isinstance(base, Refined):
        base = base.base
    if isinstance(base, Sort) and base.name == "Nat" and order < 0:
        return None
    if not (isinstance(base, Sort) and base.name in ("Nat", "Int")):
        return None
    if series.guard is not None:
        try:
            admitted = evaluate(series.guard, {series.binder.name: order})
        except Exception:  # noqa: BLE001 - a guard it cannot evaluate admits nothing
            return None
        if admitted is not True and not (
            isinstance(admitted, bool | np.bool_) and bool(admitted)
        ):
            return None
    return order


def _symbolic_order(
    value: Any, reduction: Reduction | None, series: _SeriesTheorem,
    sigma: dict[str, Any],
) -> Any | None:
    """Read a summation index only when its whole domain admits the theorem."""
    from loopty.ir.description import Unstatable, conjunction, description_of
    from loopty.verify.hypotheses import _domain_condition, discharge, substitute

    if (
        reduction is None or reduction.op != "sum"
        or not isinstance(value, VAR_TYPES) or value.name not in reduction.inames
    ):
        return None
    description = description_of(reduction.domain)
    if description is None or reduction.domain.is_empty():
        return None
    index = Var(value.name)
    conditions = _domain_condition(series.binder, series.sort, index)
    if conditions is None:
        return None
    if series.guard is not None:
        bindings = {**sigma, series.binder.name: index}
        conditions.append(substitute(series.guard, bindings))
    if conditions and not discharge(
        reduction.domain, conjunction(conditions), (), integral=()
    ).decided:
        return None
    try:
        return description.predicate([Var(name) for name in description.names])
    except Unstatable:
        return None


def series_applications(term: Term, theorems: Sequence[Any]) -> list[Series]:
    """The terms each cited series theorem gives, statement by statement."""
    from loopty.math import as_stated
    from loopty.verify.hypotheses import _Matcher, structural_key, substitute

    series_theorems = [found for t in theorems if (found := _series_theorem(t))]
    identities = [found for t in theorems if (found := _identity(t))]
    types = _kernel_sorts(term)
    out: list[Series] = []
    for series in series_theorems:
        scalars = _scalars(series.theorem) | {series.binder.name}
        matcher = _Matcher(set(), scalars)
        patterns = _patterns(series, identities)
        for stmt in term.stmts:
            nodes = _addends(as_stated(stmt.expr))
            groups: dict[Any, dict[str, Any]] = {}
            for position, (pattern, used) in enumerate(patterns):
                for node, reduction in nodes:
                    sigma: dict[str, Any] = {}
                    if not matcher.match(pattern, node, sigma, {}):
                        continue
                    value = sigma.pop(series.binder.name, None)
                    order = _order(value, series)
                    domain = None
                    if order is None:
                        domain = _symbolic_order(value, reduction, series, sigma)
                        if domain is None:
                            continue
                        order = Var(value.name)
                    if not _of_its_sorts(series, sigma, used, node, types):
                        continue
                    key = (
                        position,
                        (render(order), render(domain)) if domain is not None else None,
                        tuple(
                            (name, structural_key(sigma[name]))
                            for name in sorted(sigma)
                        ),
                    )
                    group = groups.setdefault(
                        key,
                        {"sigma": sigma, "used": used, "terms": {}, "domain": domain},
                    )
                    order_key = order.name if isinstance(order, Var) else order
                    group["terms"].setdefault(order_key, (order, node))
            for group in groups.values():
                sigma = group["sigma"]
                rewrites = tuple(
                    (
                        identity,
                        tuple(
                            (name, substitute(value, sigma))
                            for name, value in values.items()
                        ),
                    )
                    for identity, values in group["used"]
                )
                out.append(
                    Series(
                        theorem=series.theorem,
                        family=series.family,
                        binder=series.binder.name,
                        stmt=stmt,
                        bindings=tuple(
                            (name, sigma[name])
                            for name, _sort in series.theorem.variables
                            if name in sigma
                        ),
                        rewrites=rewrites,
                        terms=tuple(group["terms"][k] for k in sorted(group["terms"])),
                        order_domain=group["domain"],
                    )
                )
    return out


# }}}


# {{{ the claim, for Lean


def _number_sort(typ: Any) -> Any:
    """``Real`` or ``Complex`` for an array or a scalar of numbers, else ``None``."""
    dtype = typ.dtype if isinstance(typ, ArrType) else typ
    base = dtype
    while isinstance(base, Refined):
        base = base.base
    if isinstance(base, Sort):
        return base if base.name in ("Real", "Complex") else None
    try:
        kind = np.dtype(base).kind
    except TypeError:
        return None
    return Complex if kind == "c" else Real if kind == "f" else None


def _codomain(sort: Any) -> Any:
    while isinstance(sort, FnType):
        sort = sort.codomain
    return sort


def _over(term: Term, series: Series) -> str:
    """What the row reads the kernel's term over: the complex numbers or the reals."""
    sorts = [
        _number_sort(typ) for _name, typ in term.params
    ] + [
        _codomain(sort) for _name, sort in series.theorem.variables
    ]
    complex_ = any(getattr(sort, "name", None) == "Complex" for sort in sorts)
    return "the complex numbers" if complex_ else "the reals"


def _listed(names: Sequence[str]) -> str:
    if len(names) <= 1:
        return "".join(names)
    return f"{', '.join(names[:-1])} and {names[-1]}"


def _orders_text(orders: Sequence[int]) -> str:
    """``1..5`` for a run of whole numbers, else ``1, 3``."""
    if len(orders) > 2 and list(orders) == list(range(orders[0], orders[-1] + 1)):
        return f"{orders[0]}..{orders[-1]}"
    return ", ".join(str(order) for order in orders)


def _premises(series: Series) -> list[str]:
    """What the row assumes, by name: the theorem's hypotheses, then the identities'."""
    from loopty.verify.hypotheses import structural_key, substitute

    bound = dict(series.bindings)
    names: list[str] = []
    seen: set[Any] = set()
    for name, prop in getattr(series.theorem, "hypotheses", ()):
        names.append(name)
        seen.add(structural_key(substitute(prop, bound)))
    for identity, values in series.rewrites:
        own = getattr(identity.theorem, "__name__", "an identity")
        for name, prop in getattr(identity.theorem, "hypotheses", ()):
            key = structural_key(substitute(prop, dict(values)))
            if key not in seen:
                seen.add(key)
                names.append(f"{own}'s {name}")
    return names


def series_statement(owner: str, term: Term, series: Series) -> str:
    """The ledger's words for a row: the kernel, the theorem's terms, for what."""
    from loopty.verify.hypotheses import held_under

    theorem = getattr(series.theorem, "__name__", "claim")
    bound = {name for name, _ in series.bindings}
    free = [name for name, _ in series.theorem.variables if name not in bound]
    under, given = held_under(series.theorem)
    hypotheses = [name for name in _premises(series) if name not in given]
    words = f"{owner} adds {theorem}'s {series.family}({series.binder}) for "
    if series.order_domain is not None:
        words += (
            f"{series.binder} = {series.orders[0]} where {render(series.order_domain)}"
        )
    else:
        words += f"{series.binder} in {_orders_text(series.orders)}"
    if under:
        words += f", {under}"
    if free:
        words += f", for every {_listed(free)}"
        if hypotheses:
            words += f" with {_listed(hypotheses)}"
    elif hypotheses:
        words += f", given {_listed(hypotheses)}"
    return f"{words}, read over {_over(term, series)}"


@dataclass(frozen=True)
class SeriesTerms:
    """The claim of a series row, as the term of its fact, for Lean."""

    term: Term
    series: Series
    owner: str

    def lean_obligation(self) -> Any:
        """The parts, one per order (see :mod:`lanky.obligations`)."""
        from loopty.verify.hypotheses import _fresh, substitute
        from loopty.verify.obligations import (
            Claim,
            _declined,
            _lanky_obligations,
            _obligation,
            cited,
        )

        lanky = _lanky_obligations()
        if "rewrites" not in getattr(lanky.Hints, "__dataclass_fields__", {}):
            return _declined(
                "this lanky's Lean oracle rewrites by no identity a hypothesis of a "
                "part is; lanky 0.3 does"
            )
        if "mathlib" not in getattr(lanky.Part, "__dataclass_fields__", {}):
            return _declined(
                "the claim is about numbers that are not integers, and this lanky "
                "states no part of Mathlib's"
            )
        series = self.series
        theorem = series.theorem
        theorem_term = getattr(theorem, "term", None)
        if theorem_term is None:
            return _declined("the claim has no statement to apply")
        sorts: dict[str, Any] = {}
        for name, typ in self.term.params:
            sort = _number_sort(typ)
            if sort is not None:
                sorts[name] = sort
        taken = {order.name for order in series.orders if isinstance(order, Var)}
        taken |= {name for name, _ in self.term.params} | set(self.term.sizes)
        for stmt in self.term.stmts:
            taken |= set(stmt.inames)
        bound = dict(series.bindings)
        mapping: dict[str, Any] = dict(bound)
        for name, sort in theorem.variables:
            if name in bound:
                continue
            fresh = name if name not in taken else _fresh(name, taken)
            taken.add(fresh)
            mapping[name] = Var(fresh)
            sorts[fresh] = _codomain(sort)
        hypotheses = [
            substitute(prop, mapping)
            for _name, prop in getattr(theorem, "hypotheses", ())
        ]
        rewritten: list[tuple[Any, tuple[tuple[str, Any], ...]]] = []
        for identity, values in series.rewrites:
            identity_term = getattr(identity.theorem, "term", None)
            if identity_term is None:
                return _declined("an identity it rewrites by has no statement")
            given = dict(values)
            hypotheses += [
                substitute(prop, given)
                for _name, prop in getattr(identity.theorem, "hypotheses", ())
            ]
            rewritten.append((identity_term, values))
        family = mapping[series.family]
        theorems = (theorem, *(identity.theorem for identity, _ in series.rewrites))
        parts = []
        for order, added in series.terms:
            claim = Claim(self.term, sorts=sorts)
            claim.hypotheses.append(theorem_term)
            claim.hypotheses.extend(term for term, _ in rewritten)
            claim.hypotheses.extend(hypotheses)
            if series.order_domain is not None:
                if theorem.goal.binders[0][1] == Nat:
                    claim.sorts[order.name] = Nat
                claim.hypotheses.append(series.order_domain)
            closed = claim.close(Comparison(Call(family, (order,)), "==", added))
            guards = [render(part) for part in conjuncts(closed.guard)]
            try:
                index = guards.index(render(theorem_term))
                rewrites = tuple(
                    lanky.Application(guards.index(render(term)), values)
                    for term, values in rewritten
                )
            except ValueError:
                return _declined("a claim is no hypothesis of its own part")
            hints = lanky.Hints(
                applications=(lanky.Application(index, tuple(mapping.items())),),
                rewrites=rewrites,
            )
            parts.append(
                lanky.Part(
                    f"term_{order}",
                    f"{getattr(theorem, '__name__', 'theorem')}'s "
                    f"{series.family}({order}) is what {self.owner} adds",
                    closed,
                    hints,
                    mathlib=True,
                    **cited(guards, theorems),
                )
            )
        return _obligation(
            parts,
            rests_on=tuple(
                getattr(t, "fact_id", "")
                for t in (
                    theorem,
                    *(identity.theorem for identity, _ in series.rewrites),
                )
            ),
        )

    def __str__(self) -> str:
        return series_statement(self.owner, self.term, self.series)


def series_facts(
    term: Term,
    theorems: Sequence[Any],
    owner: str,
    *,
    module: str | None = None,
    line: int | None = None,
) -> list[Fact]:
    """One row per series a cited theorem gives (:func:`series_applications`)."""
    from loopty.ir.handles import statement_names

    named = statement_names(term)
    out = []
    seen: dict[str, int] = {}
    for series in series_applications(term, theorems):
        theorem = series.theorem
        name = getattr(theorem, "__name__", "theorem")
        identifier = getattr(theorem, "fact_id", name)
        identities = [identity.theorem for identity, _ in series.rewrites]
        shown = ", ".join(
            f"{var} = {render(value)}" for var, value in series.bindings
        )
        rule = (
            f"{named(series.stmt.id)} adds {render(series.terms[0][1])} and the "
            "terms like "
            f"it, which are {name}'s {series.family}({series.binder}) at {shown}"
        )
        if identities:
            rule += ", once " + _listed(
                [
                    getattr(identity, "__name__", "an identity")
                    for identity in identities
                ]
            ) + " rewrites the claim's term into the kernel's"
        detail = f"{identifier}:{series.stmt.id}"
        count = seen.get(detail, 0)
        seen[detail] = count + 1
        if count:
            # a second series of the theorem's in one statement, at other bindings
            detail = f"{detail}:{count}"
        out.append(
            Fact(
                id=fact_id(KIND, owner, module=module, line=line, detail=detail),
                kind=KIND,
                statement=series_statement(owner, term, series),
                term=SeriesTerms(term, series, owner),
                status=Status.DECIDED,
                decided_by="claim",
                provenance={
                    "theorem": identifier,
                    "identities": [
                        getattr(identity, "fact_id", "") for identity in identities
                    ],
                    "bindings": shown,
                    "orders": [
                        order.name if isinstance(order, Var) else order
                        for order in series.orders
                    ],
                    "terms": [render(added) for _order, added in series.terms],
                    "rule": rule,
                },
                where=series.stmt.where,
                owner=owner,
                rests_on=(
                    identifier,
                    *(getattr(identity, "fact_id", "") for identity in identities),
                ),
            )
        )
    return out


# }}}
