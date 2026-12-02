"""Sample concrete integer array cells from a plugin part's affine constraints."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations
from typing import Any

import islpy as isl
import pymbolic.primitives as prim
from lanky.prelude import FnType, Int
from lanky.terms import Var, conjuncts, evaluate, init_args, render

from loopty.flow import NonAffine, expr_text


def _predicate(prop: Any, names: dict[str, str]) -> str | None:
    """The integer proposition in isl syntax, or no query if any part is unsupported."""
    if isinstance(prop, bool):
        return "1 = 1" if prop else "1 = 0"
    if isinstance(prop, prim.LogicalAnd | prim.LogicalOr):
        parts = [_predicate(child, names) for child in prop.children]
        if None in parts:
            return None
        joiner = " and " if isinstance(prop, prim.LogicalAnd) else " or "
        return "(" + joiner.join(parts) + ")"
    if isinstance(prop, prim.LogicalNot):
        inner = _predicate(prop.child, names)
        return None if inner is None else f"(not {inner})"
    if not isinstance(prop, prim.Comparison):
        return None
    try:
        left = expr_text(prop.left, names)
        right = expr_text(prop.right, names)
    except (NonAffine, ValueError):
        return None
    operator = "=" if prop.operator == "==" else prop.operator
    return f"({left} {operator} {right})"


def sample_tables(
    part: Any, conditions: Sequence[Any] = ()
) -> tuple[dict[str, int], dict[str, dict[tuple[int, ...], int]]] | None:
    """A scalar point and tables satisfying the part's hypotheses and conditions.

    Each distinct array application introduces an integer dimension. For two
    reads of the same array, equal index tuples require the same value.
    This includes nested reads, whose inner cells have dimensions of their own.
    """
    binders = part.term.binders
    scalars = [var.name for var, sort in binders if sort is Int]
    arrays = {var.name for var, sort in binders if isinstance(sort, FnType)}
    if len(scalars) + len(arrays) != len(binders):
        return None
    cells: dict[str, tuple[str, tuple[Any, ...]]] = {}
    keys = {}
    reserved = set(scalars) | arrays

    def atomize(expr: Any) -> Any:
        node, indices = expr, ()
        while isinstance(node, prim.Subscript | prim.Call):
            if isinstance(node, prim.Subscript):
                at = node.index if isinstance(node.index, tuple) else (node.index,)
                node = node.aggregate
            else:
                at, node = node.parameters, node.function
            indices = (*at, *indices)
        if indices and isinstance(node, prim.Variable) and node.name in arrays:
            point = tuple(atomize(index) for index in indices)
            key = (node.name, tuple(render(index) for index in point))
            if key not in keys:
                number = len(cells)
                name = f"__cell{number}"
                while name in reserved or name in cells:
                    number += 1
                    name = f"__cell{number}"
                keys[key] = name
                cells[name] = (node.name, point)
            return Var(keys[key])
        if isinstance(expr, tuple | list):
            return type(expr)(atomize(item) for item in expr)
        if isinstance(expr, prim.ExpressionNode):
            return type(expr)(*(atomize(arg) for arg in init_args(expr)))
        return expr

    claims = (*conjuncts(part.term.guard), *conditions)
    propositions = [atomize(prop) for prop in claims]
    for (one, (first, at)), (other, (second, there)) in combinations(cells.items(), 2):
        if first == second:
            if len(at) != len(there):
                return None
            apart = [
                prim.Comparison(a, "!=", b) for a, b in zip(at, there, strict=True)
            ]
            same_value = prim.Comparison(Var(one), "==", Var(other))
            propositions.append(prim.LogicalOr((*apart, same_value)))
    names = [*scalars, *cells]
    # Stable dimension names also handle source names such as "min" and "or".
    renamed = {name: f"v{k}" for k, name in enumerate(names)}
    predicates = [_predicate(prop, renamed) for prop in propositions]
    if None in predicates:
        return None
    body = " and ".join(predicates) or "1 = 1"
    try:
        possible = isl.Set(f"{{ [{', '.join(renamed.values())}] : {body} }}")
        if possible.is_empty():
            return None
        point = possible.sample_point()
        values = {
            name: int(point.get_coordinate_val(isl.dim_type.set, k).to_python())
            for k, name in enumerate(names)
        }
        tables = {name: {} for name in sorted(arrays)}
        for name, (array, indices) in cells.items():
            at = tuple(int(evaluate(index, values)) for index in indices)
            tables[array][at] = values[name]
    except (isl.Error, ValueError, TypeError, KeyError):
        return None
    return {name: values[name] for name in scalars}, tables
