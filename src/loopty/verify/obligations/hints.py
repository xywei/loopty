"""ISL case-split shadow hints and functional-form term extraction."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import islpy as isl
from lanky.ir import (
    Add as _lanky_Add,
)
from lanky.ir import (
    FloorDiv as _lanky_FloorDiv,
)
from lanky.ir import (
    Product as _lanky_Product,
)
from lanky.prelude import Int
from lanky.terms import (
    Comparison,
    Forall,
    LogicalAnd,
    LogicalOr,
    Var,
    conjuncts,
    render,
)

from loopty.ir.description import Unstatable, conjunction, disjunction
from loopty.ir.expr import (
    CALL_TYPES,
    COMPARISON_TYPES,
    EXPR_NODE_TYPES,
    SUBSCRIPT_TYPES,
)

from .claim import _lanky_obligations

#: How fine the rational relaxation is read: a rational point with this
#: denominator is an integer point of the set scaled by it.
_SCALE = 64


#: The most values a variable may take for a split on it to be offered.
_SPLIT_VALUES = 4


def shadow_hints(term: Any) -> Any:
    """isl's case splits for a part ``omega`` did not close: a fallback hint."""
    lanky = _lanky_obligations()
    if not isinstance(term, Forall) or term.guard is None:
        return lanky.Hints()
    try:
        atoms: dict[str, Any] = {}
        names = [var.name for var, sort in term.binders if sort is Int]
        linear: list[str] = []
        disjunctive: list[Any] = []
        for hypothesis in conjuncts(term.guard):
            if isinstance(hypothesis, LogicalOr):
                disjunctive.append(hypothesis)
                continue
            text = _linear_text(hypothesis, names, atoms)
            if text is not None:
                linear.append(text)
    except (Unstatable, isl.Error, ValueError):
        return lanky.Hints()
    variables = [*names, *atoms]
    splits: list[Any] = []
    try:
        bound = _bounded_variable(linear, variables, names)
    except (Unstatable, isl.Error, ValueError):
        bound = None
    if bound is not None:
        name, values = bound
        splits.append(
            disjunction([Comparison(Var(name), "==", value) for value in values])
        )
    for hypothesis in disjunctive[:1]:
        possible = []
        try:
            for option in hypothesis.children:
                text = _linear_text(option, names, atoms)
                if text is None or _satisfiable([*linear, text], [*names, *atoms]):
                    possible.append(option)
        except (Unstatable, isl.Error, ValueError):
            continue
        if possible and len(possible) < len(hypothesis.children):
            splits.append(disjunction(possible))
    return lanky.Hints(splits=tuple(splits))


def _linear_text(prop: Any, names: Sequence[str], atoms: dict[str, Any]) -> str | None:
    """Linear comparisons, conjoined, as isl text over ``v0, v1, ...``; else ``None``.
    """
    from loopty.verify.hypotheses import linear

    if isinstance(prop, LogicalAnd):
        parts = [_linear_text(child, names, atoms) for child in prop.children]
        return None if None in parts else " and ".join(f"({p})" for p in parts)
    if not isinstance(prop, COMPARISON_TYPES) or prop.operator == "!=":
        return None
    difference = _lanky_Add((prop.left, _lanky_Product((-1, prop.right))))
    difference = _atomized(difference, atoms)
    form = linear(difference)
    if form is None:
        return None
    coefficients, constant = form
    order = [*names, *atoms]
    terms = []
    for name, value in coefficients.items():
        if name not in order:
            return None
        terms.append(f"{value} * v{order.index(name)}")
    expression = " + ".join([*terms, str(constant)]) or "0"
    relation = {"==": "=", "<": "<", "<=": "<=", ">": ">", ">=": ">="}[prop.operator]
    return f"{expression} {relation} 0"


def _atomized(expr: Any, atoms: dict[str, Any]) -> Any:
    """``expr`` with each array cell a variable named after its text."""
    if isinstance(expr, SUBSCRIPT_TYPES | CALL_TYPES):
        key = f"__cell_{len(atoms)}"
        for name, cell in atoms.items():
            if render(cell) == render(expr):
                return Var(name)
        atoms[key] = expr
        return Var(key)
    if isinstance(expr, EXPR_NODE_TYPES):
        from lanky.terms import init_args

        return type(expr)(*(_atomized(arg, atoms) for arg in init_args(expr)))
    if isinstance(expr, tuple):
        return tuple(_atomized(item, atoms) for item in expr)
    return expr


def _satisfiable(constraints: Sequence[str], variables: Sequence[str]) -> bool:
    """Whether the constraints, over ``v0, v1, ...``, have an integer point."""
    dims = ", ".join(f"v{k}" for k in range(len(variables)))
    body = " and ".join(f"({c})" for c in constraints) or "1 = 1"
    return not isl.Set(f"{{ [{dims}] : {body} }}").is_empty()


def _bounded_variable(
    constraints: Sequence[str], variables: Sequence[str], names: Sequence[str]
) -> tuple[str, list[int]] | None:
    """The variable the rational relaxation confines to the fewest integers."""
    if not constraints:
        return None
    dims = ", ".join(f"v{k}" for k in range(len(variables)))
    scaled = [_scaled(text) for text in constraints]
    points = isl.Set(f"{{ [{dims}] : {' and '.join(scaled)} }}")
    if points.is_empty():
        return None
    best: tuple[str, list[int]] | None = None
    for position, name in enumerate(variables):
        if name not in names:
            continue
        try:
            low = _extreme(points.dim_min(position))
            high = _extreme(points.dim_max(position))
        except (isl.Error, ValueError):
            continue
        if low is None or high is None:
            continue
        values = list(range(low // _SCALE, -(-high // _SCALE) + 1))
        fewer = best is None or len(values) < len(best[1])
        if len(values) <= _SPLIT_VALUES and fewer:
            best = (name, values)
    return best


def _scaled(text: str) -> str:
    """``a * v + c rel 0`` as ``a * v + c * D rel 0``, the constraint at ``v / D``."""
    expression, relation = text.rsplit(" ", 2)[0], text.rsplit(" ", 2)[1]
    *terms, constant = expression.split(" + ")
    return " + ".join([*terms, str(int(constant) * _SCALE)]) + f" {relation} 0"


def _extreme(value: Any) -> int | None:
    """The constant a bound isl gives is, or ``None`` for one that is not."""
    pieces = value.get_pieces()
    if len(pieces) != 1:
        return None
    aff = pieces[0][1]
    if any(
        not aff.get_coefficient_val(isl.dim_type.in_, k).is_zero()
        for k in range(aff.dim(isl.dim_type.in_))
    ):
        return None
    found = aff.get_constant_val()
    if not found.is_int():
        return None
    return int(found.to_python())


def _rational(value: Any) -> Any:
    """An isl value as a Python ``Fraction``."""
    from fractions import Fraction

    return Fraction(str(value))


def _aff_term(aff: Any, inputs: Sequence[Any], params: Mapping[str, Any]) -> Any:
    """An isl quasi-affine function as a lanky term over ``inputs``."""
    parts: list[tuple[Any, Any]] = []
    for k, value in enumerate(inputs):
        parts.append((_rational(aff.get_coefficient_val(isl.dim_type.in_, k)), value))
    names = aff.get_var_names(isl.dim_type.param)
    for k, name in enumerate(names):
        parts.append(
            (_rational(aff.get_coefficient_val(isl.dim_type.param, k)), params[name])
        )
    for k in range(aff.dim(isl.dim_type.div)):
        floor = _floor_term(aff.get_div(k), inputs, params)
        parts.append((_rational(aff.get_coefficient_val(isl.dim_type.div, k)), floor))
    return _linear(parts, _rational(aff.get_constant_val()))


def _floor_term(argument: Any, inputs: Sequence[Any], params: Mapping[str, Any]) -> Any:
    """``floor(argument)`` for an isl aff with rational coefficients, as ``e // m``."""
    from math import lcm

    names = argument.get_var_names(isl.dim_type.param)
    coefficients = [
        _rational(argument.get_coefficient_val(isl.dim_type.in_, j))
        for j in range(len(inputs))
    ]
    coefficients += [
        _rational(argument.get_coefficient_val(isl.dim_type.param, j))
        for j in range(len(names))
    ]
    constant = _rational(argument.get_constant_val())
    if any(
        not argument.get_coefficient_val(isl.dim_type.div, j).is_zero()
        for j in range(argument.dim(isl.dim_type.div))
    ):
        raise Unstatable("a floor of a floor in isl's function")
    scale = lcm(*(c.denominator for c in (*coefficients, constant)))
    values = (*inputs, *(params[n] for n in names))
    numerator = _linear(
        [(c * scale, v) for c, v in zip(coefficients, values, strict=True)],
        constant * scale,
    )
    return _lanky_FloorDiv(numerator, scale) if scale != 1 else numerator


def _set_term(obj: Any, inputs: Sequence[Any], params: Mapping[str, Any]) -> Any:
    """An isl set over ``inputs`` as a lanky proposition: a piece's condition."""
    out = []
    for basic in obj.get_basic_sets():
        local = basic.get_local_space()
        floors = [
            _floor_term(local.get_div(k), inputs, params)
            for k in range(basic.dim(isl.dim_type.div))
        ]
        names = basic.get_var_names(isl.dim_type.param)
        parts = []
        for constraint in basic.get_constraints():
            terms = [
                (_rational(constraint.get_coefficient_val(isl.dim_type.set, k)), value)
                for k, value in enumerate(inputs)
            ]
            terms += [
                (
                    _rational(constraint.get_coefficient_val(isl.dim_type.param, k)),
                    params[n],
                )
                for k, n in enumerate(names)
            ]
            terms += [
                (_rational(constraint.get_coefficient_val(isl.dim_type.div, k)), floor)
                for k, floor in enumerate(floors)
            ]
            value = _linear(terms, _rational(constraint.get_constant_val()))
            relation = "==" if constraint.is_equality() else ">="
            parts.append(Comparison(value, relation, 0))
        out.append(conjunction(parts))
    return disjunction(out)


def _linear(parts: Sequence[tuple[Any, Any]], constant: Any) -> Any:
    """``c0 * x0 + ... + constant`` from integer coefficients, with zeros left out."""
    terms: list[Any] = []
    for coefficient, value in parts:
        if coefficient.denominator != 1:
            raise Unstatable(f"a rational coefficient {coefficient} in isl's function")
        coefficient = int(coefficient)
        if coefficient == 0:
            continue
        terms.append(
            value if coefficient == 1 else _lanky_Product((coefficient, value))
        )
    if constant.denominator != 1:
        raise Unstatable(f"a rational constant {constant} in isl's function")
    if int(constant) or not terms:
        terms.append(int(constant))
    return terms[0] if len(terms) == 1 else _lanky_Add(tuple(terms))


def _functional_form(
    mapping: Any, inputs: Sequence[Any], params: Mapping[str, Any]
) -> list[tuple[Any, list[Any]]] | None:
    """isl's functional form of a step's map, piece by piece: the witness."""
    try:
        function = isl.PwMultiAff.from_map(mapping)
        pieces: list[tuple[Any, Any]] = []
        function.foreach_piece(lambda where, value: pieces.append((where, value)))
        if not pieces:
            return None
        out = []
        for k, (where, value) in enumerate(pieces):
            condition = (
                None if k == len(pieces) - 1 else _set_term(where, inputs, params)
            )
            values = [
                _aff_term(value.get_at(j), inputs, params)
                for j in range(value.dim(isl.dim_type.out))
            ]
            out.append((condition, values))
        return out
    except (Unstatable, isl.Error, KeyError, ValueError):
        return None
