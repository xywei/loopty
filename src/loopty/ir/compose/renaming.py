"""Renaming, expression algebra, and domain/type helpers for program composition."""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Mapping
from typing import Any

import islpy as isl
import numpy as np
from lanky.prelude import FinType, Refined
from lanky.terms import (
    init_args,
    render,
    structurally_equal,
)

from loopty.ir.description import describe, description_of
from loopty.ir.expr import (
    ADD_TYPES,
    EXPR_NODE_TYPES,
    PRODUCT_TYPES,
    VAR_TYPES,
)
from loopty.ir.flow import NonAffine, expr_text, free_names
from loopty.ir.names import rename
from loopty.ir.term import Access, ArrType, Reduction
from loopty.ir.trace import TraceError

_NON_WORD_RE = re.compile(r"\W")


# {{{ renaming a term's names


def rename_expr(expr: Any, names: Mapping[str, str], exprs: Mapping[str, Any]) -> Any:
    """Simultaneously rename names in ``names`` and substitute ``exprs`` in ``expr``."""
    import sys

    if sys.modules.get("loopy") is not None:
        from loopy.symbolic import TypeCast

        if isinstance(expr, TypeCast):
            child = rename_expr(expr.child, names, exprs)
            return expr if child is expr.child else TypeCast(expr.type, child)
    if isinstance(expr, Access):
        return Access(
            names.get(expr.array, expr.array),
            tuple(rename_expr(index, names, exprs) for index in expr.indices),
        )
    if isinstance(expr, Reduction):
        return Reduction(
            op=expr.op,
            inames=tuple(names.get(name, name) for name in expr.inames),
            domain=rename_set(expr.domain, names, exprs),
            body=rename_expr(expr.body, names, exprs),
            exactness=expr.exactness,
            loop_domain=(
                None
                if expr.loop_domain is None
                else rename_set(expr.loop_domain, names, exprs)
            ),
            unnarrowed=expr.unnarrowed,
            outer=(
                None if expr.outer is None else rename_set(expr.outer, names, exprs)
            ),
            clause=(
                None if expr.clause is None else rename_expr(expr.clause, names, exprs)
            ),
            dtype=expr.dtype,
        )
    if isinstance(expr, VAR_TYPES):
        if expr.name in exprs:
            return exprs[expr.name]
        return type(expr)(names[expr.name]) if expr.name in names else expr
    if isinstance(expr, EXPR_NODE_TYPES):
        args = init_args(expr)
        new = tuple(rename_expr(arg, names, exprs) for arg in args)
        if all(old is changed for old, changed in zip(args, new, strict=True)):
            return expr
        return type(expr)(*new)
    if isinstance(expr, tuple):
        return tuple(rename_expr(item, names, exprs) for item in expr)
    return expr


def rename_set(obj: Any, names: Mapping[str, str], exprs: Mapping[str, Any]) -> Any:
    """An isl set with its dimensions renamed and its parameters replaced."""
    out = rename(obj, names, exprs, what="a callee's domain in its caller's names")
    described = description_of(obj)
    if described is not None:
        describe(out, described.renamed(names, exprs))
    return out


def _isl_text(value: Any) -> str:
    if isinstance(value, bool | np.bool_):
        return "1" if value else "0"
    if isinstance(value, int | np.integer):
        return str(int(value))
    if isinstance(value, float | np.floating):
        if float(value).is_integer():
            return str(int(value))
        raise TraceError(
            f"the number {value} would have to stand in an iteration domain, "
            "which holds integers only; pass an integer, or pass it as a "
            "parameter of the program"
        )
    try:
        return expr_text(value)
    except NonAffine as exc:
        raise TraceError(
            f"{render(value)} would have to stand in an iteration domain, and "
            "isl can state only an affine expression of integers there"
        ) from exc


def _rename_sort(sort: Any, names: Mapping[str, str], exprs: Mapping[str, Any]) -> Any:
    if isinstance(sort, FinType):
        return dataclasses.replace(
            sort, bound=_tidy(rename_expr(sort.bound, names, exprs))
        )
    if isinstance(sort, Refined) and dataclasses.is_dataclass(sort):
        return dataclasses.replace(
            sort,
            base=_rename_sort(sort.base, names, exprs),
            props=tuple(rename_expr(prop, names, exprs) for prop in sort.props),
        )
    return sort


def _rename_type(typ: Any, names: Mapping[str, str], exprs: Mapping[str, Any]) -> Any:
    if isinstance(typ, ArrType):
        return ArrType(
            axes=tuple(_tidy(rename_expr(axis, names, exprs)) for axis in typ.axes),
            dtype=_rename_sort(typ.dtype, names, exprs),
            ragged=typ.ragged,
            layout=typ.layout,
            domain=(
                None if typ.domain is None else _rename_domain(typ.domain, names, exprs)
            ),
        )
    return _rename_sort(typ, names, exprs)


def _rename_domain(
    domain: Any, names: Mapping[str, str], exprs: Mapping[str, Any]
) -> Any:
    from loopty.ir.domain import Polyhedron, Union

    if isinstance(domain, Union):
        return Union(tuple(_rename_domain(p, names, exprs) for p in domain.pieces))
    sizes = domain.size_names()
    own_names = {k: v for k, v in names.items() if k in sizes}
    own_exprs = {k: v for k, v in exprs.items() if k in sizes}
    if not own_names and not own_exprs:
        return domain
    meant = set(own_names.values())
    for value in own_exprs.values():
        meant |= set(_names_in(value))
    if meant & set(domain.names):
        raise TraceError(
            f"the domain {domain} would be read in names one of its binders has "
            f"({', '.join(sorted(meant & set(domain.names)))}); rename the binder "
            "in the kernel's annotation"
        )
    assert isinstance(domain, Polyhedron)
    return Polyhedron(
        binders=tuple(
            (n, _tidy(rename_expr(b, own_names, own_exprs)))
            for n, b in domain.binders
        ),
        constraints=tuple(
            rename_expr(prop, own_names, own_exprs) for prop in domain.constraints
        ),
        spelling=domain.spelling,
        shown=domain.shown,
    )


def _shape_text(typ: Any) -> str:
    if isinstance(typ, ArrType) and typ.domain is not None:
        return f"an array over {typ.domain}"
    return "a dense or ragged array"


def _ragged_axes(typ: ArrType) -> str:
    axes = [str(k) for k, ragged in enumerate(typ.ragged) if ragged]
    if not axes:
        return "no axis"
    return f"axis {axes[0]}" if len(axes) == 1 else f"axes {', '.join(axes)}"


def _same_domain(first: Any, second: Any) -> bool:
    from loopty.ir.domain import compatible_ranks, dimension_names

    if not compatible_ranks(first, second):
        return False
    names = dimension_names(first.ndim, first.size_names() | second.size_names())
    left, right = first.isl_set(names), second.isl_set(names)
    left = left.align_params(right.get_space())
    right = right.align_params(left.get_space())
    return bool(left.is_equal(right))


def _is_int_leaf(node: Any) -> bool:
    return isinstance(node, int | np.integer) and not isinstance(node, bool)


def _tidy(expr: Any) -> Any:
    if not isinstance(expr, ADD_TYPES):
        return expr
    leaves: list[Any] = []

    def flatten(node: Any) -> None:
        if isinstance(node, ADD_TYPES):
            for child in node.children:
                flatten(child)
        else:
            leaves.append(node)

    flatten(expr)
    others = [leaf for leaf in leaves if not _is_int_leaf(leaf)]
    constant = sum(int(leaf) for leaf in leaves if _is_int_leaf(leaf))
    if not all(isinstance(leaf, VAR_TYPES) for leaf in others):
        return expr
    if not others:
        return constant
    out = others[0]
    for leaf in others[1:]:
        out = out + leaf
    return out + constant if constant else out


def _variables(expr: Any) -> list[Any]:
    out: list[Any] = []

    def visit(node: Any) -> None:
        if isinstance(node, VAR_TYPES):
            out.append(node)
        elif isinstance(node, EXPR_NODE_TYPES):
            for arg in init_args(node):
                visit(arg)
        elif isinstance(node, tuple | list):
            for item in node:
                visit(item)

    visit(expr)
    return out


def _names_in(expr: Any) -> list[str]:
    return list(dict.fromkeys(node.name for node in _variables(expr)))


def _same(left: Any, right: Any) -> bool:
    if structurally_equal(left, right):
        return True
    try:
        first, second = expr_text(left), expr_text(right)
    except NonAffine:
        return False
    params = sorted(free_names(first) | free_names(second))
    head = f"[{', '.join(params)}] -> " if params else ""
    return bool(
        isl.Set(f"{head}{{ : {first} < {second} or {first} > {second} }}").is_empty()
    )


def _scaled(expr: Any) -> tuple[str, int] | None:
    if not isinstance(expr, PRODUCT_TYPES) or len(expr.children) != 2:
        return None
    left, right = expr.children
    if isinstance(right, int) and not isinstance(right, bool):
        left, right = right, left
    if (
        isinstance(left, int)
        and not isinstance(left, bool)
        and left > 0
        and isinstance(right, VAR_TYPES)
    ):
        return right.name, left
    return None


def _shifted(expr: Any) -> tuple[str, int] | None:
    if isinstance(expr, VAR_TYPES):
        return expr.name, 0
    if not isinstance(expr, ADD_TYPES):
        return None
    names = [c for c in expr.children if isinstance(c, VAR_TYPES)]
    constants = [c for c in expr.children if _is_int_leaf(c)]
    if len(names) != 1 or len(names) + len(constants) != len(expr.children):
        return None
    return names[0].name, int(sum(constants))


def _plus(expr: Any, constant: int) -> Any:
    if not constant:
        return expr
    shifted = _shifted(expr)
    if shifted is None:
        return expr + constant
    name, known = shifted
    total = known + constant
    variable = next(node for node in _variables(expr) if node.name == name)
    return variable + total if total else variable


def _shown(value: Any) -> str:
    if isinstance(value, EXPR_NODE_TYPES):
        return render(value)
    if isinstance(value, type) and issubclass(value, np.generic):
        return np.dtype(value).name
    return str(value)


# }}}

