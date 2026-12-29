"""ISL domain helpers, parameter renaming, and expression substitution."""

from __future__ import annotations

import numbers
from collections.abc import Mapping
from typing import Any

import islpy as isl
import pymbolic.primitives as prim
from lanky.ir import Term as LankyTerm
from lanky.ir import Var
from pymbolic.mapper import IdentityMapper

from loopty.ir.expr import CALL_TYPES, IF_TYPES, SUBSCRIPT_TYPES, VAR_TYPES


def _align_set_params(a: isl.Set, b: isl.Set) -> tuple[isl.Set, isl.Set]:
    """Align two ISL sets to the union of their symbolic parameters."""
    a_params = [
        a.get_dim_name(isl.dim_type.param, i)
        for i in range(a.dim(isl.dim_type.param))
    ]
    b_params = [
        b.get_dim_name(isl.dim_type.param, i)
        for i in range(b.dim(isl.dim_type.param))
    ]
    all_params: list[str] = list(a_params)
    for p in b_params:
        if p not in all_params:
            all_params.append(p)

    def _lift(s: isl.Set, cur: list[str]) -> isl.Set:
        res = s
        for p in all_params:
            if p not in cur:
                pos = res.dim(isl.dim_type.param)
                res = res.insert_dims(isl.dim_type.param, pos, 1)
                res = res.set_dim_name(isl.dim_type.param, pos, p)
        return res

    a2 = _lift(a, a_params)
    b2 = _lift(b, b_params)
    a2, b2 = a2.align_params(b2.get_space()), b2.align_params(a2.get_space())
    return a2, b2


def _assume_nonneg_params(s: isl.Set) -> isl.Set:
    """Constrain all symbolic size parameters in ``s`` to be non-negative."""
    nparam = s.dim(isl.dim_type.param)
    res = s
    for i in range(nparam):
        ls = isl.LocalSpace.from_space(res.get_space())
        c = isl.Constraint.inequality_alloc(ls)
        c = c.set_coefficient_val(isl.dim_type.param, i, 1)
        res = res.add_constraint(c)
    return res


def _extract_set_witness(s: isl.Set) -> dict[str, Any]:
    """Extract a concrete minimal witness point from a non-empty ISL set."""
    try:
        chosen = s.lexmin()
        if chosen.is_empty():
            chosen = s
    except Exception:  # noqa: BLE001
        chosen = s
    pt = chosen.sample_point()
    params: dict[str, int] = {}
    for i in range(s.dim(isl.dim_type.param)):
        pname = s.get_dim_name(isl.dim_type.param, i) or f"p{i}"
        params[pname] = int(pt.get_coordinate_val(isl.dim_type.param, i).to_python())
    coords: list[int] = []
    for i in range(s.dim(isl.dim_type.set)):
        coords.append(int(pt.get_coordinate_val(isl.dim_type.set, i).to_python()))
    return {"params": params, "cell": tuple(coords), "isl_set": str(s)}


def _rename_term_sizes_expr(expr: Any, mapping: Mapping[str, str]) -> Any:
    """Substitute size variable names inside a pymbolic/lanky expression."""
    if not mapping:
        return expr
    sub = {k: Var(v) for k, v in mapping.items()}
    return _ExprSubstitutor(sub)(expr)


def _rename_isl_set_params(s: isl.Set, mapping: Mapping[str, str]) -> isl.Set:
    """Rename ISL set parameters according to ``mapping``."""
    if not mapping:
        return s
    res = s
    for i in range(res.dim(isl.dim_type.param)):
        old = res.get_dim_name(isl.dim_type.param, i)
        if old in mapping:
            res = res.set_dim_name(isl.dim_type.param, i, mapping[old])
    return res


def _rename_isl_map_params(m: isl.Map, mapping: Mapping[str, str]) -> isl.Map:
    """Rename ISL map parameters according to ``mapping``."""
    if not mapping:
        return m
    res = m
    for i in range(res.dim(isl.dim_type.param)):
        old = res.get_dim_name(isl.dim_type.param, i)
        if old in mapping:
            res = res.set_dim_name(isl.dim_type.param, i, mapping[old])
    return res


class _ExprSubstitutor(IdentityMapper):
    """Deep substitutor that also traverses ``Reduction`` and ``Access`` nodes."""

    def __init__(self, mapping: Mapping[str, Any]) -> None:
        super().__init__()
        self._mapping = dict(mapping)

    def rec_arith(self, expr: Any, *args: Any, **kwargs: Any) -> Any:
        return self.rec(expr)

    def map_variable(self, expr: prim.Variable) -> Any:
        return self._mapping.get(expr.name, expr)

    def map_subscript(self, expr: prim.Subscript) -> Any:
        agg = self.rec(expr.aggregate)
        idx = self.rec(expr.index)
        return type(expr)(agg, idx)

    def map_call(self, expr: prim.Call) -> Any:
        # Preserve function name (do not rename math function names as variables)
        params = tuple(self.rec(p) for p in expr.parameters)
        return type(expr)(expr.function, params)

    def map_if(self, expr: prim.If) -> Any:
        return type(expr)(
            self.rec(expr.condition), self.rec(expr.then), self.rec(expr.else_)
        )

    def __call__(self, expr: Any, *args: Any, **kwargs: Any) -> Any:
        return self.rec(expr)

    def rec(self, expr: Any) -> Any:
        from loopty.ir.term import Access, Reduction

        if isinstance(expr, Access):
            return Access(expr.array, tuple(self.rec(i) for i in expr.indices))
        if isinstance(expr, Reduction):
            # Do not shadow reduction binders
            inner_map = {
                k: v for k, v in self._mapping.items() if k not in expr.inames
            }
            sub = _ExprSubstitutor(inner_map)
            size_map = {
                k: v.name
                for k, v in inner_map.items()
                if isinstance(v, VAR_TYPES)
            }
            return Reduction(
                op=expr.op,
                inames=expr.inames,
                domain=_rename_isl_set_params(expr.domain, size_map)
                if size_map
                else expr.domain,
                body=sub.rec(expr.body),
                exactness=expr.exactness,
                loop_domain=_rename_isl_set_params(expr.loop_domain, size_map)
                if (size_map and expr.loop_domain is not None)
                else expr.loop_domain,
                unnarrowed=expr.unnarrowed,
                clause=sub.rec(expr.clause) if expr.clause is not None else None,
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
        if cls_name == "Cast":
            if isinstance(expr, LankyTerm):
                return expr.with_children((self.rec(expr.child),))
            return type(expr)(self.rec(expr.child), expr.dtype)
        if cls_name == "Extremum":
            return type(expr)(
                expr.function, tuple(self.rec(c) for c in expr.children)
            )
        if isinstance(expr, LankyTerm):
            if isinstance(expr, VAR_TYPES):
                return self._mapping.get(expr.name, expr)
            if isinstance(expr, SUBSCRIPT_TYPES):
                return type(expr)(self.rec(expr.aggregate), self.rec(expr.index))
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

