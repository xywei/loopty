"""Low-level expression, ISL domain, and type comparison helpers for rewrites."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import fields
from typing import TYPE_CHECKING, Any

import islpy as isl
import numpy as np
import pymbolic.primitives as prim
from lanky.terms import init_args, structurally_equal

from loopty.ir.expr import SUBSCRIPT_TYPES, VAR_TYPES
from loopty.ir.flow import NonAffine, expr_text, free_names
from loopty.ir.term import ArrType, Stmt

if TYPE_CHECKING:
    from loopty.schedule.rewrites.check import _Check

def _covers(parts: Sequence[isl.Set], every: isl.Set) -> bool:
    """Whether ``parts`` together have every point of ``every``."""
    if not parts:
        return bool(every.is_empty())
    whole = parts[0]
    for part in parts[1:]:
        whole = whole.union(part)
    return bool(every.is_subset(whole.coalesce()))


def _extracted(stmt: Stmt, check: _Check) -> tuple[Any, bool, Any]:
    """The sum a statement stores, and what it starts from."""
    from loopty.ir.term import _extract_top_sum

    try:
        return _extract_top_sum(stmt)
    except ValueError as exc:
        raise check.refuse(f"{stmt.id} stores no sum to take steps of") from exc


def _text(expr: Any) -> str:
    """``expr`` in a message, also where a sum in it has no text of its own."""
    try:
        return str(expr)
    except ValueError:
        return repr(expr)


def _params(domain: isl.Set) -> tuple[str, ...]:
    return tuple(domain.get_var_names(isl.dim_type.param))


def _with_loops(domain: isl.Set, names: Sequence[str]) -> isl.Set:
    """``domain`` with the parameters ``names`` as loops of it, at the end."""
    kind = isl.dim_type.set
    for name in names:
        if name in _dims(domain):
            continue
        count, at = domain.dim(kind), domain.find_dim_by_name(isl.dim_type.param, name)
        if at < 0:
            domain = domain.add_dims(kind, 1).set_dim_name(kind, count, name)
        else:
            domain = domain.move_dims(kind, count, isl.dim_type.param, at, 1)
    return domain


def _dims(domain: isl.Set) -> tuple[str, ...]:
    return tuple(domain.get_var_names(isl.dim_type.set))


def _array_of(expr: Any) -> str | None:
    from loopty.ir.term import Access

    if isinstance(expr, Access):
        return expr.array
    if isinstance(expr, SUBSCRIPT_TYPES) and isinstance(expr.aggregate, VAR_TYPES):
        return expr.aggregate.name
    return None


def _indices_of(expr: Any) -> tuple[Any, ...]:
    if isinstance(expr, SUBSCRIPT_TYPES):
        return expr.index if isinstance(expr.index, tuple) else (expr.index,)
    return tuple(expr.indices)


def _same_subscript(left: Any, right: Any) -> bool:
    return (
        _array_of(right) is not None
        and _array_of(left) == _array_of(right)
        and structurally_equal(_indices_of(left), _indices_of(right))
    )


def _parts(node: Any) -> tuple[Any, ...]:
    import sys

    if sys.modules.get("loopy") is not None:
        from loopy.symbolic import TypeCast

        if isinstance(node, TypeCast):
            return (str(node.type), node.child)
    return init_args(node)


def _is_index(expr: Any, env: Mapping[str, Any]) -> bool:
    """Whether ``expr`` is arithmetic of loops and sizes, equal where isl says so."""
    try:
        expr_text(_substituted(expr, env), None, None)
    except (NonAffine, ValueError, TypeError):
        return False
    return True


def _substituted(expr: Any, env: Mapping[str, Any]) -> Any:
    from loopty.ir.compose import rename_expr

    return rename_expr(expr, {}, dict(env))


def _equal_index(left: Any, right: Any) -> bool:
    """Whether two quasi-affine expressions are equal everywhere."""
    if structurally_equal(left, right):
        return True
    try:
        texts = [expr_text(expr, None, None) for expr in (left, right)]
        names = sorted(free_names(" ".join(texts)))
        differ = isl.Set(
            f"[{', '.join(names)}] -> {{ : not ({texts[0]} = {texts[1]}) }}"
        )
    except (NonAffine, ValueError, TypeError, isl.Error):
        return False
    return bool(differ.is_empty())


def _both_nan(left: Any, right: Any) -> bool:
    try:
        return type(left) is type(right) and bool(np.isnan(left) and np.isnan(right))
    except TypeError:
        return False


def _same_number(left: Any, right: Any) -> bool:
    """Whether two constants, ``0`` and ``0.0`` say, are one value in a cell."""
    return prim.is_constant(left) and prim.is_constant(right) and bool(left == right)


def _integral(sort: Any) -> bool:
    from loopty.ir.contract import integral_sort

    if sort is None:
        return False
    try:
        return np.dtype(sort).kind in "iu"
    except TypeError:
        return bool(integral_sort(sort))


def _another_dtype(left: Any, right: Any) -> bool:
    """Whether two sorts are both numpy's, and not the same one."""
    if left is None or right is None:
        return False
    try:
        return np.dtype(left) != np.dtype(right)
    except TypeError:
        return False


def _same_type(old: Any, new: Any) -> bool:
    if old is new:
        return True
    if isinstance(old, ArrType) and isinstance(new, ArrType):
        return all(
            _same_field(getattr(old, field.name), getattr(new, field.name))
            for field in fields(ArrType)
        )
    return _same_field(old, new)


def _same_field(old: Any, new: Any) -> bool:
    if old is new:
        return True
    if isinstance(old, isl.Set) and isinstance(new, isl.Set):
        return bool(old.is_equal(new))
    if isinstance(old, np.ndarray) or isinstance(new, np.ndarray):
        return bool(np.array_equal(old, new))
    try:
        return structurally_equal(old, new)
    except Exception:  # noqa: BLE001 - two sorts that cannot be compared differ
        return False


