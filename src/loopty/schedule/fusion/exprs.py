"""Buffer read collection, write inversion, reduction renaming, and replacement."""

from __future__ import annotations

import numbers
from collections.abc import Mapping, Sequence
from typing import Any

import islpy as isl
import pymbolic.primitives as prim
from lanky.ir import Term as LankyTerm
from lanky.ir import Var
from pymbolic.mapper import IdentityMapper

from loopty.ir.expr import (
    ADD_TYPES,
    BITWISE_AND_TYPES,
    BITWISE_NOT_TYPES,
    BITWISE_OR_TYPES,
    BITWISE_XOR_TYPES,
    CALL_TYPES,
    COMPARISON_TYPES,
    FLOORDIV_TYPES,
    IF_TYPES,
    LEFT_SHIFT_TYPES,
    LOGICAL_AND_TYPES,
    LOGICAL_NOT_TYPES,
    LOGICAL_OR_TYPES,
    POWER_TYPES,
    PRODUCT_TYPES,
    QUOTIENT_TYPES,
    REMAINDER_TYPES,
    RIGHT_SHIFT_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)
from loopty.schedule.fusion.isl_helpers import _ExprSubstitutor
from loopty.schedule.fusion.types import FusionError


def _subscript_indices(expr: prim.Subscript) -> tuple[Any, ...]:
    idx = expr.index
    return idx if isinstance(idx, tuple) else (idx,)


def _collect_buffer_reads(
    expr: Any,
    buffer: str,
    *,
    inside_reduction: bool = False,
) -> list[tuple[tuple[Any, ...], bool]]:
    """Collect ``(indices, in_reduction)`` for every read of ``buffer`` in ``expr``."""
    from loopty.ir.term import Reduction

    found: list[tuple[tuple[Any, ...], bool]] = []

    def walk(node: Any, in_red: bool) -> None:
        if isinstance(node, SUBSCRIPT_TYPES):
            if (
                isinstance(node.aggregate, VAR_TYPES)
                and node.aggregate.name == buffer
            ):
                found.append((_subscript_indices(node), in_red))
            for idx_item in _subscript_indices(node):
                walk(idx_item, in_red)
            return
        if isinstance(node, Reduction):
            walk(node.body, True)
            if node.clause is not None:
                walk(node.clause, True)
            return
        if isinstance(node, CALL_TYPES):
            for p in node.parameters:
                walk(p, in_red)
            return
        if isinstance(node, IF_TYPES):
            walk(node.condition, in_red)
            walk(node.then, in_red)
            walk(node.else_, in_red)
            return
        if isinstance(node, COMPARISON_TYPES):
            walk(node.left, in_red)
            walk(node.right, in_red)
            return
        if isinstance(
            node, ADD_TYPES | PRODUCT_TYPES | LOGICAL_AND_TYPES | LOGICAL_OR_TYPES
        ):
            for c in node.children:
                walk(c, in_red)
            return
        if isinstance(node, QUOTIENT_TYPES | FLOORDIV_TYPES | REMAINDER_TYPES):
            walk(node.numerator, in_red)
            walk(node.denominator, in_red)
            return
        if isinstance(node, POWER_TYPES):
            walk(node.base, in_red)
            walk(node.exponent, in_red)
            return
        if isinstance(node, LOGICAL_NOT_TYPES | BITWISE_NOT_TYPES):
            walk(node.child, in_red)
            return
        if isinstance(
            node,
            BITWISE_AND_TYPES
            | BITWISE_OR_TYPES
            | BITWISE_XOR_TYPES
            | LEFT_SHIFT_TYPES
            | RIGHT_SHIFT_TYPES,
        ):
            kids = getattr(node, "children", None)
            if isinstance(kids, tuple):
                for c in kids:
                    walk(c, in_red)
            if hasattr(node, "shiftee"):
                walk(node.shiftee, in_red)
                walk(node.shift, in_red)
            return
        if isinstance(node, tuple | list):
            for item in node:
                walk(item, in_red)
            return
        cls_name = type(node).__name__
        if cls_name == "Abs":
            walk(getattr(node, "operand", getattr(node, "child", None)), in_red)
            return
        if cls_name == "Extremum":
            for c in node.children:
                walk(c, in_red)
            return

    walk(expr, inside_reduction)
    return found


def _contains_reduction(expr: Any) -> bool:
    """Return True if ``expr`` contains any :class:`~loopty.ir.term.Reduction`."""
    from loopty.ir.term import Reduction

    if isinstance(expr, Reduction):
        return True
    if isinstance(expr, SUBSCRIPT_TYPES):
        return any(_contains_reduction(i) for i in _subscript_indices(expr))
    if isinstance(expr, CALL_TYPES):
        return any(_contains_reduction(p) for p in expr.parameters)
    if isinstance(expr, IF_TYPES):
        return (
            _contains_reduction(expr.condition)
            or _contains_reduction(expr.then)
            or _contains_reduction(expr.else_)
        )
    if isinstance(expr, COMPARISON_TYPES):
        return _contains_reduction(expr.left) or _contains_reduction(expr.right)
    if isinstance(
        expr, ADD_TYPES | PRODUCT_TYPES | LOGICAL_AND_TYPES | LOGICAL_OR_TYPES
    ):
        return any(_contains_reduction(c) for c in expr.children)
    if isinstance(expr, QUOTIENT_TYPES | FLOORDIV_TYPES | REMAINDER_TYPES):
        return _contains_reduction(expr.numerator) or _contains_reduction(
            expr.denominator
        )
    if isinstance(expr, POWER_TYPES):
        return _contains_reduction(expr.base) or _contains_reduction(expr.exponent)
    if isinstance(expr, LOGICAL_NOT_TYPES | BITWISE_NOT_TYPES):
        return _contains_reduction(expr.child)
    cls_name = type(expr).__name__
    if cls_name == "Abs":
        return _contains_reduction(
            getattr(expr, "operand", getattr(expr, "child", None))
        )
    if cls_name == "Extremum":
        return any(_contains_reduction(c) for c in expr.children)
    return False


def _invert_write_indices(
    p_inames: tuple[str, ...],
    write_indices: tuple[Any, ...],
) -> list[tuple[str, Any]]:
    """Compute the inverse map ``p_iname -> expr(cell_0, ..., cell_{r-1})``.

    Handles direct/permuted inames (``buf[i]``, ``buf[i, j]``, ``buf[j, i]``)
    and constant-shifted affine indices (``buf[i + c]`` -> ``i = cell - c``).
    """
    if len(p_inames) != len(write_indices):
        raise FusionError(
            f"cannot invert producer write of {len(p_inames)} inames into "
            f"{len(write_indices)}-D buffer indices"
        )
    inv: dict[str, Any] = {}
    for axis, widx in enumerate(write_indices):
        cell_var = Var(f"__cell_{axis}")
        if isinstance(widx, VAR_TYPES) and widx.name in p_inames:
            inv[widx.name] = cell_var
        elif isinstance(widx, ADD_TYPES):
            # Support v + const or const + v
            vars_in = [c for c in widx.children if isinstance(c, VAR_TYPES)]
            consts = [c for c in widx.children if isinstance(c, numbers.Integral)]
            if (
                len(vars_in) == 1
                and len(vars_in) + len(consts) == len(widx.children)
                and vars_in[0].name in p_inames
            ):
                shift = sum(int(c) for c in consts)
                inv[vars_in[0].name] = (
                    cell_var if shift == 0 else cell_var + (-shift)
                )
            else:
                raise FusionError(
                    f"unsupported non-trivial affine write index {widx!r} in producer"
                )
        else:
            raise FusionError(
                f"unsupported producer write index {widx!r}; expected loop variable "
                "or constant shift"
            )
    if set(inv) != set(p_inames):
        raise FusionError(
            f"producer write indices {write_indices!r} do not cover all "
            f"producer inames {p_inames!r}"
        )
    return [(iname, inv[iname]) for iname in p_inames]


def _instantiate_producer_expr(
    p_expr: Any,
    inv_map: Sequence[tuple[str, Any]],
    read_indices: tuple[Any, ...],
    avoid_names: set[str],
) -> Any:
    """Substitute ``read_indices`` into ``p_expr`` and alpha-rename reductions."""
    cell_sub = {f"__cell_{axis}": r_idx for axis, r_idx in enumerate(read_indices)}
    p_sub: dict[str, Any] = {}
    for iname, inv_expr in inv_map:
        p_sub[iname] = _ExprSubstitutor(cell_sub).rec(inv_expr)
    inst = _ExprSubstitutor(p_sub).rec(p_expr)
    return _alpha_rename_reductions(inst, avoid_names)


def _alpha_rename_reductions(expr: Any, avoid_names: set[str]) -> Any:
    """Ensure every ``Reduction`` binder inside ``expr`` is fresh."""
    from loopty.ir.term import Reduction

    def fresh(base: str) -> str:
        cand = base
        k = 0
        while cand in avoid_names:
            cand = f"{base}_{k}"
            k += 1
        avoid_names.add(cand)
        return cand

    def walk(node: Any) -> Any:
        if isinstance(node, Reduction):
            rename: dict[str, Any] = {}
            new_inames: list[str] = []
            new_dom = node.domain
            n_total = new_dom.dim(isl.dim_type.set)
            offset = n_total - len(node.inames)
            for idx_i, old in enumerate(node.inames):
                if old in avoid_names:
                    nw = fresh(old)
                    rename[old] = Var(nw)
                    new_inames.append(nw)
                    if 0 <= offset + idx_i < n_total:
                        new_dom = new_dom.set_dim_name(
                            isl.dim_type.set, offset + idx_i, nw
                        )
                else:
                    avoid_names.add(old)
                    new_inames.append(old)
            body = _ExprSubstitutor(rename).rec(node.body) if rename else node.body
            clause = (
                _ExprSubstitutor(rename).rec(node.clause)
                if (rename and node.clause is not None)
                else node.clause
            )
            return Reduction(
                op=node.op,
                inames=tuple(new_inames),
                domain=new_dom,
                body=walk(body),
                exactness=node.exactness,
                loop_domain=node.loop_domain,
                unnarrowed=node.unnarrowed,
                clause=walk(clause) if clause is not None else None,
                outer=node.outer,
                dtype=node.dtype,
            )
        if isinstance(node, SUBSCRIPT_TYPES):
            return type(node)(node.aggregate, walk(node.index))
        if isinstance(node, CALL_TYPES):
            return type(node)(node.function, tuple(walk(p) for p in node.parameters))
        if isinstance(node, IF_TYPES):
            return type(node)(walk(node.condition), walk(node.then), walk(node.else_))
        if isinstance(node, COMPARISON_TYPES):
            return type(node)(walk(node.left), node.operator, walk(node.right))
        if isinstance(
            node, ADD_TYPES | PRODUCT_TYPES | LOGICAL_AND_TYPES | LOGICAL_OR_TYPES
        ):
            return type(node)(tuple(walk(c) for c in node.children))
        if isinstance(node, QUOTIENT_TYPES | FLOORDIV_TYPES | REMAINDER_TYPES):
            return type(node)(walk(node.numerator), walk(node.denominator))
        if isinstance(node, POWER_TYPES):
            return type(node)(walk(node.base), walk(node.exponent))
        if isinstance(node, LOGICAL_NOT_TYPES | BITWISE_NOT_TYPES):
            return type(node)(walk(node.child))
        if isinstance(node, tuple):
            return tuple(walk(x) for x in node)
        cls_name = type(node).__name__
        if cls_name == "Abs":
            return type(node)(
                walk(getattr(node, "operand", getattr(node, "child", None)))
            )
        if cls_name == "Extremum":
            return type(node)(
                node.function, tuple(walk(c) for c in node.children)
            )
        return node

    return walk(expr)


class _BufferReplacer(IdentityMapper):
    """Replace reads of ``buffer`` with hoisted local vars or inline producer exprs."""

    def __init__(
        self,
        buffer: str,
        hoisted: Mapping[str, str],
        inline_fn: Any,
        *,
        in_reduction: bool = False,
    ) -> None:
        super().__init__()
        self._buffer = buffer
        self._hoisted = dict(hoisted)
        self._inline_fn = inline_fn
        self._in_reduction = in_reduction

    def rec_arith(self, expr: Any, *args: Any, **kwargs: Any) -> Any:
        return self.rec(expr)

    def map_subscript(self, expr: prim.Subscript) -> Any:
        if (
            isinstance(expr.aggregate, VAR_TYPES)
            and expr.aggregate.name == self._buffer
        ):
            indices = tuple(self.rec(i) for i in _subscript_indices(expr))
            key = repr(indices)
            if not self._in_reduction and key in self._hoisted:
                return Var(self._hoisted[key])
            return self._inline_fn(indices)
        return type(expr)(self.rec(expr.aggregate), self.rec(expr.index))

    def map_call(self, expr: prim.Call) -> Any:
        return type(expr)(expr.function, tuple(self.rec(p) for p in expr.parameters))

    def map_if(self, expr: prim.If) -> Any:
        return type(expr)(
            self.rec(expr.condition), self.rec(expr.then), self.rec(expr.else_)
        )

    def rec(self, expr: Any) -> Any:
        from loopty.ir.term import Reduction

        if isinstance(expr, Reduction):
            inner = _BufferReplacer(
                self._buffer,
                self._hoisted,
                self._inline_fn,
                in_reduction=True,
            )
            return Reduction(
                op=expr.op,
                inames=expr.inames,
                domain=expr.domain,
                body=inner.rec(expr.body),
                exactness=expr.exactness,
                loop_domain=expr.loop_domain,
                unnarrowed=expr.unnarrowed,
                clause=inner.rec(expr.clause) if expr.clause is not None else None,
                outer=expr.outer,
                dtype=expr.dtype,
            )
        if isinstance(expr, tuple):
            return tuple(self.rec(x) for x in expr)
        if isinstance(expr, numbers.Number | str | bool | type(None)):
            return expr
        cls_name = type(expr).__name__
        if cls_name == "Abs":
            operand = getattr(expr, "operand", getattr(expr, "child", None))
            return type(expr)(self.rec(operand))
        if cls_name == "Extremum":
            return type(expr)(
                expr.function, tuple(self.rec(c) for c in expr.children)
            )
        if isinstance(expr, LankyTerm):
            if isinstance(expr, SUBSCRIPT_TYPES):
                return self.map_subscript(expr)
            if isinstance(expr, CALL_TYPES):
                return type(expr)(
                    expr.function, tuple(self.rec(p) for p in expr.parameters)
                )
            if isinstance(expr, IF_TYPES):
                return type(expr)(
                    self.rec(expr.condition),
                    self.rec(expr.then),
                    self.rec(expr.else_),
                )
            kids = expr.children()
            new_kids = tuple(self.rec(c) for c in kids)
            return expr.with_children(new_kids)
        return super().rec(expr)

