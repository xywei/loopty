"""Linear forms, capture-avoiding substitution, and canonical cell terms."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Collection, Mapping, Sequence
from functools import partial
from typing import Any

import numpy as np
import pymbolic.primitives as prim
from lanky.prelude import FinType, FnType, Refined, SumType
from lanky.terms import (
    Add,
    Exists,
    Forall,
    Product,
    Subscript,
    Var,
    init_args,
)
from lanky.terms import Sum as LankySum

from loopty.ir.expr import (
    ADD_TYPES,
    EXPR_NODE_TYPES,
    PRODUCT_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)

#: How many rounds of instantiation a hypothesis gets: the cells the claim
#: reads, then the cells the first instances read, and so on.
ROUNDS = 3

#: How many instances one universal hypothesis may have in one round, a bound
#: on the work rather than on what is true.
MAX_INSTANCES = 64

#: The comparisons a negation flips into.
_FLIPPED = {"==": "!=", "!=": "==", "<": ">=", "<=": ">", ">": "<=", ">=": "<"}

#: The comparisons that say the same with their sides swapped.
_MIRRORED = {"==": "==", "!=": "!=", "<": ">", ">": "<", "<=": ">=", ">=": "<="}

#: The nodes that bind names, each over a sort: the quantifiers, and the sum
#: ``lanky.sum(c(i) for i in Fin[n])``, whose ``Fin[n]`` is a sort as much as a
#: quantifier's is.
_BINDING = (Forall, Exists, LankySum)


def linear(expr: Any) -> tuple[dict[str, int], int] | None:
    """``expr`` as an integer combination of names plus a constant, or ``None``."""
    if isinstance(expr, bool | np.bool_):
        return None
    if isinstance(expr, int | np.integer):
        return {}, int(expr)
    if isinstance(expr, VAR_TYPES):
        return {expr.name: 1}, 0
    if isinstance(expr, ADD_TYPES):
        names: dict[str, int] = {}
        constant = 0
        for child in expr.children:
            part = linear(child)
            if part is None:
                return None
            for name, coefficient in part[0].items():
                names[name] = names.get(name, 0) + coefficient
            constant += part[1]
        return {name: c for name, c in names.items() if c}, constant
    if isinstance(expr, PRODUCT_TYPES):
        factor = 1
        rest: tuple[dict[str, int], int] | None = None
        for child in expr.children:
            if isinstance(child, int | np.integer) and not isinstance(
                child, bool | np.bool_
            ):
                factor *= int(child)
                continue
            if rest is not None:
                return None
            rest = linear(child)
            if rest is None:
                return None
        if rest is None:
            return {}, factor
        return (
            {name: c * factor for name, c in rest[0].items() if c * factor},
            rest[1] * factor,
        )
    return None


def linear_expr(names: Mapping[str, int], constant: int) -> Any:
    """The expression of a linear form, its names in order and its constant last."""
    terms: list[Any] = []
    for name in sorted(names):
        coefficient = names[name]
        if not coefficient:
            continue
        terms.append(
            Var(name) if coefficient == 1 else Product((coefficient, Var(name)))
        )
    if constant or not terms:
        terms.append(constant)
    return terms[0] if len(terms) == 1 else Add(tuple(terms))


def structural_key(expr: Any) -> Any:
    """A hashable key that two terms share exactly when they are one term."""
    if isinstance(expr, EXPR_NODE_TYPES):
        from loopty.ir.expr import node_kind

        kind = node_kind(expr)
        return (kind, tuple(structural_key(arg) for arg in init_args(expr)))
    if isinstance(expr, tuple | list):
        return ("tuple", tuple(structural_key(item) for item in expr))
    if isinstance(expr, FinType):
        return ("Fin", structural_key(expr.bound))
    if isinstance(expr, Refined):
        return ("Refined", structural_key(expr.base), structural_key(tuple(expr.props)))
    if isinstance(expr, bool | np.bool_):
        return ("bool", bool(expr))
    if isinstance(expr, int | np.integer):
        return ("int", int(expr))
    if isinstance(expr, float | np.floating):
        return ("float", float(expr))
    if isinstance(expr, str):
        return ("str", expr)
    return ("other", type(expr).__name__, str(expr))


def _canonical(expr: Any) -> Any:
    """``expr`` in its canonical linear spelling when it has one, as it is else."""
    form = linear(expr)
    return expr if form is None else linear_expr(*form)


def _names(expr: Any) -> set[str]:
    """Every variable name in ``expr``, bound or free."""
    out: set[str] = set()

    def visit(node: Any) -> None:
        if isinstance(node, VAR_TYPES):
            out.add(node.name)
        elif isinstance(node, _BINDING):
            for var, domain in node.binders:
                out.add(var.name)
                visit(_sort_terms(domain))
            visit(node.body)
            visit(node.guard)
        elif isinstance(node, EXPR_NODE_TYPES):
            for arg in init_args(node):
                visit(arg)
        elif isinstance(node, tuple | list):
            for item in node:
                visit(item)

    visit(expr)
    return out


def free_in(expr: Any) -> set[str]:
    """The names ``expr`` mentions that no quantifier of it binds."""
    out: set[str] = set()

    def visit(node: Any, bound: frozenset[str]) -> None:
        if isinstance(node, VAR_TYPES):
            if node.name not in bound:
                out.add(node.name)
        elif isinstance(node, _BINDING):
            inner = set(bound)
            for var, domain in node.binders:
                visit(_sort_terms(domain), frozenset(inner))
                inner.add(var.name)
            visit(node.body, frozenset(inner))
            visit(node.guard, frozenset(inner))
        elif isinstance(node, EXPR_NODE_TYPES):
            for arg in init_args(node):
                visit(arg, bound)
        elif isinstance(node, tuple | list):
            for item in node:
                visit(item, bound)

    visit(expr, frozenset())
    return out


def mentioned(expr: Any) -> set[str]:
    """Every name ``expr`` mentions, a binder's sort included."""
    return _names(expr)


def _sort_terms(sort: Any) -> tuple[Any, ...]:
    """The terms a binder's sort mentions: a ``Fin``'s bound, a refinement's props."""
    if isinstance(sort, FinType):
        return (sort.bound,)
    if isinstance(sort, Refined):
        return (*_sort_terms(sort.base), *sort.props)
    if isinstance(sort, FnType):
        return (*_sort_terms(sort.domain), *_sort_terms(sort.codomain))
    if isinstance(sort, SumType):
        return tuple(term for piece in sort.pieces for term in _sort_terms(piece))
    return ()


def _map_sort(sort: Any, terms: Callable[[Any], Any]) -> Any:
    """``sort`` with ``terms`` applied to every term it mentions (:func:`_sort_terms`).
    """
    if isinstance(sort, FinType):
        return dataclasses.replace(sort, bound=terms(sort.bound))
    if isinstance(sort, Refined) and dataclasses.is_dataclass(sort):
        return dataclasses.replace(
            sort,
            base=_map_sort(sort.base, terms),
            props=tuple(terms(prop) for prop in sort.props),
        )
    if isinstance(sort, FnType):
        return FnType(_map_sort(sort.domain, terms), _map_sort(sort.codomain, terms))
    if isinstance(sort, SumType):
        return SumType(tuple(_map_sort(piece, terms) for piece in sort.pieces))
    return sort


def _substitute_sort(sort: Any, mapping: Mapping[str, Any]) -> Any:
    """A binder's sort with ``mapping`` applied to the terms it mentions."""
    return _map_sort(sort, partial(substitute, mapping=mapping))


def substitute(expr: Any, mapping: Mapping[str, Any]) -> Any:
    """``expr`` with every free name in ``mapping`` replaced, capture-avoiding."""
    if not mapping:
        return expr
    if isinstance(expr, VAR_TYPES):
        return mapping.get(expr.name, expr)
    if isinstance(expr, _BINDING):
        inner = dict(mapping)
        captured = set()
        for value in mapping.values():
            captured |= _names(value)
        taken = captured | _names(expr) | set(mapping)
        binders = []
        renames: dict[str, Any] = {}
        for var, domain in expr.binders:
            domain = _substitute_sort(_substitute_sort(domain, renames), inner)
            inner.pop(var.name, None)
            if var.name in captured:
                fresh = _fresh(var.name, taken)
                taken.add(fresh)
                renames[var.name] = Var(fresh)
                binders.append((Var(fresh), domain))
            else:
                binders.append((var, domain))
        body = substitute(substitute(expr.body, renames), inner)
        guard = (
            None
            if expr.guard is None
            else substitute(substitute(expr.guard, renames), inner)
        )
        return type(expr)(tuple(binders), body, guard)
    if isinstance(expr, EXPR_NODE_TYPES):
        args = init_args(expr)
        new = tuple(substitute(arg, mapping) for arg in args)
        if all(old is changed for old, changed in zip(args, new, strict=True)):
            return expr
        return type(expr)(*new)
    if isinstance(expr, tuple):
        return tuple(substitute(item, mapping) for item in expr)
    return expr


def _fresh(stem: str, taken: Collection[str]) -> str:
    """``stem`` with a numeric suffix nothing in ``taken`` has."""
    suffix = 0
    name = f"{stem}_{suffix}"
    while name in taken:
        suffix += 1
        name = f"{stem}_{suffix}"
    return name


def cells_in(expr: Any) -> list[prim.Subscript]:
    """Every cell ``expr`` reads, ``a[i]`` with ``a`` a name, outermost first."""
    out: list[prim.Subscript] = []

    def visit(node: Any, bound: frozenset[str]) -> None:
        if isinstance(node, SUBSCRIPT_TYPES) and isinstance(
            node.aggregate, VAR_TYPES
        ):
            if not (_names(node.index) & bound):
                out.append(node)
            visit(node.index, bound)
        elif isinstance(node, Forall | Exists):
            inner = bound | {var.name for var, _ in node.binders}
            for _var, domain in node.binders:
                for term in _sort_terms(domain):
                    visit(term, inner)
            visit(node.body, inner)
            visit(node.guard, inner)
        elif isinstance(node, EXPR_NODE_TYPES):
            for arg in init_args(node):
                visit(arg, bound)
        elif isinstance(node, tuple | list):
            for item in node:
                visit(item, bound)

    visit(expr, frozenset())
    return out


def _indices(cell: prim.Subscript) -> tuple[Any, ...]:
    index = cell.index
    return index if isinstance(index, tuple) else (index,)


def _cell(array: str, indices: Sequence[Any]) -> Subscript:
    """``array[indices]``, each index in its canonical spelling."""
    canonical = tuple(_canonical(index) for index in indices)
    return Subscript(Var(array), canonical[0] if len(canonical) == 1 else canonical)


def canonical_cells(expr: Any) -> Any:
    """``expr`` with every cell it reads in its canonical spelling (:func:`_cell`)."""
    if isinstance(expr, SUBSCRIPT_TYPES) and isinstance(expr.aggregate, VAR_TYPES):
        index = expr.index if isinstance(expr.index, tuple) else (expr.index,)
        return _cell(expr.aggregate.name, [canonical_cells(item) for item in index])
    if isinstance(expr, Forall | Exists):
        return expr
    if isinstance(expr, EXPR_NODE_TYPES):
        args = init_args(expr)
        new = tuple(canonical_cells(arg) for arg in args)
        if all(old is changed for old, changed in zip(args, new, strict=True)):
            return expr
        return type(expr)(*new)
    if isinstance(expr, tuple):
        return tuple(canonical_cells(item) for item in expr)
    return expr


def _atom_key(prop: prim.Comparison) -> Any:
    """The key of an equation as an atom: both sides, canonical, in either order."""
    left = structural_key(canonical_cells(prop.left))
    right = structural_key(canonical_cells(prop.right))
    if left == right:
        return True
    return ("equation", frozenset((left, right)))
