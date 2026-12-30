"""Semantic ``RankInvarianceObligation`` & reduction homomorphism checks for MPI.

Wires ``lanky.proof_ir.RankInvarianceObligation`` and an exact 1-rank vs 2-rank
reduction homomorphism refuter alongside algebraic homomorphism rules so that:

- Non-homomorphic ``reduce_op`` expressions (``5 + sum``, ``sum // 2``,
  ``sum % 5``, ``sqrt(sum)``, ``sum * sum``, ``sum + max``, chained
  ``y = sum(x); z = sum(x * y)``, negative scaling of ``max``, or summing two
  distinct ``max`` reductions) are refuted semantically with concrete 1-rank vs
  2-rank counterexamples.
- Valid homomorphic programs (``2 * max`` and ``max + max`` under ``max``,
  ``sum`` scaled by an entry of a small non-distributed array, ``sum`` under a
  non-distributed guard with ``0.0`` else-branch, and valid post-scaled
  ``y = sum(x); y = 2 * y``) are accepted cleanly.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import Any

__all__ = [
    "build_rank_invariance_obligation",
]


def _render(expr: Any) -> str:
    from lanky.terms import render

    return str(render(expr))


def _extract_array_access(node: Any) -> tuple[str, tuple[Any, ...]] | None:
    """Return ``(array_name, indices_tuple)`` for ``Access`` or ``Subscript``."""
    from loopty.ir.expr import SUBSCRIPT_TYPES, VAR_TYPES
    from loopty.ir.term import Access

    if isinstance(node, Access):
        return node.array, tuple(node.indices)
    if isinstance(node, SUBSCRIPT_TYPES):
        agg = node.aggregate
        if isinstance(agg, VAR_TYPES):
            idx = node.index
            return agg.name, idx if isinstance(idx, tuple) else (idx,)
    return None


def _expr_has_access(expr: Any) -> bool:
    from loopty.ir.description import fast_init_args
    from loopty.ir.expr import EXPR_NODE_TYPES
    from loopty.ir.term import Reduction

    stack = [expr]
    while stack:
        node = stack.pop()
        if _extract_array_access(node) is not None or isinstance(node, Reduction):
            return True
        if isinstance(node, EXPR_NODE_TYPES):
            stack.extend(fast_init_args(node))
        elif isinstance(node, (tuple, list)):
            stack.extend(node)
    return False


def _isl_param_names(isl: Any, isl_set: Any) -> list[str]:
    out: list[str] = []
    for k in range(isl_set.dim(isl.dim_type.param)):
        nm = isl_set.get_dim_name(isl.dim_type.param, k)
        if nm:
            out.append(nm)
    return out


def _reduction_covered_axes(
    isl: Any,
    node: Any,
    candidate_axes: Sequence[int],
    divided_sizes_per_axis: Mapping[int, set[str]],
    dist_arrays_per_axis: Mapping[int, set[str]],
) -> dict[int, str]:
    """Return ``{axis: binder}`` for divided axes reduced over by ``node``."""
    from loopty.ir.description import fast_init_args, variables_in
    from loopty.ir.expr import EXPR_NODE_TYPES
    from loopty.ir.term import Reduction

    if not candidate_axes or not node.inames:
        return {}

    dom = node.domain
    n_set = dom.dim(isl.dim_type.set)
    n_param = dom.dim(isl.dim_type.param)
    param_names = [dom.get_dim_name(isl.dim_type.param, k) for k in range(n_param)]

    binder_params: dict[str, set[str]] = {}
    for v in node.inames:
        v_idx = dom.find_dim_by_name(isl.dim_type.set, v)
        if v_idx < 0:
            binder_params[v] = set()
            continue
        dom_v = dom
        if v_idx + 1 < n_set:
            dom_v = dom_v.project_out(isl.dim_type.set, v_idx + 1, n_set - v_idx - 1)
        if v_idx > 0:
            dom_v = dom_v.project_out(isl.dim_type.set, 0, v_idx)
        binder_params[v] = {
            pname
            for k, pname in enumerate(param_names)
            if pname and dom_v.involves_dims(isl.dim_type.param, k, 1)
        }

    cand_set = set(candidate_axes)
    binder_set = set(node.inames)
    body_axis_hints: dict[str, list[int]] = {v: [] for v in node.inames}
    stack: list[Any] = [node.body]
    while stack:
        cur = stack.pop()
        if cur is None or isinstance(cur, (int, float, bool, str, Reduction)):
            continue
        acc = _extract_array_access(cur)
        if acc is not None:
            arr_name, acc_indices = acc
            for d, idx_expr in enumerate(acc_indices):
                if d in cand_set and arr_name in dist_arrays_per_axis[d]:
                    for v in variables_in(idx_expr) & binder_set:
                        if d not in body_axis_hints[v]:
                            body_axis_hints[v].append(d)
                stack.append(idx_expr)
            continue
        if isinstance(cur, EXPR_NODE_TYPES):
            stack.extend(fast_init_args(cur))
        elif isinstance(cur, (tuple, list)):
            stack.extend(cur)

    eligible = {
        ax: [v for v in node.inames if binder_params[v] & divided_sizes_per_axis[ax]]
        for ax in candidate_axes
    }
    covered: dict[int, str] = {}
    used_binders: set[str] = set()
    for ax in candidate_axes:
        for v in eligible[ax]:
            if v not in used_binders and ax in body_axis_hints[v]:
                covered[ax] = v
                used_binders.add(v)
                break
    for ax in candidate_axes:
        if ax in covered:
            continue
        for v in eligible[ax]:
            if v not in used_binders:
                covered[ax] = v
                used_binders.add(v)
                break
    return covered


def _is_rank_invariant_expr(
    isl: Any,
    expr: Any,
    *,
    axes: Sequence[int],
    dist_arrays_per_axis: Mapping[int, set[str]],
    divided_sizes_per_axis: Mapping[int, set[str]],
    div_inames: Mapping[str, int],
    size_var_to_axis: Mapping[str, int],
    reduced_outputs: set[str],
) -> bool:
    """Return True iff ``expr`` evaluates to the same scalar value on every rank."""
    from loopty.ir.description import fast_init_args
    from loopty.ir.expr import EXPR_NODE_TYPES, VAR_TYPES
    from loopty.ir.term import Reduction

    def _ok(node: Any) -> bool:
        if node is None or isinstance(node, (int, float, bool, str)):
            return True
        if isinstance(node, Reduction):
            red_params = set(_isl_param_names(isl, node.domain))
            if any(red_params & divided_sizes_per_axis[ax] for ax in axes):
                return False
            return (node.clause is None or _ok(node.clause)) and _ok(node.body)
        acc = _extract_array_access(node)
        if acc is not None:
            arr_name, acc_indices = acc
            if arr_name in reduced_outputs or any(
                arr_name in dist_arrays_per_axis[ax] for ax in axes
            ):
                return False
            return all(_ok(idx_e) for idx_e in acc_indices)
        if isinstance(node, VAR_TYPES):
            return node.name not in div_inames and node.name not in size_var_to_axis
        if isinstance(node, EXPR_NODE_TYPES):
            return all(_ok(arg) for arg in fast_init_args(node))
        if isinstance(node, (tuple, list)):
            return all(_ok(item) for item in node)
        return False

    return _ok(expr)


def _has_divided_reduction(
    isl: Any,
    expr: Any,
    *,
    axes: Sequence[int],
    divided_sizes_per_axis: Mapping[int, set[str]],
    dist_arrays_per_axis: Mapping[int, set[str]],
) -> bool:
    """Return True if ``expr`` contains any ``Reduction`` over a divided axis."""
    from loopty.ir.description import fast_init_args
    from loopty.ir.expr import EXPR_NODE_TYPES
    from loopty.ir.term import Reduction

    stack: list[Any] = [expr]
    while stack:
        cur = stack.pop()
        if cur is None or isinstance(cur, (int, float, bool, str)):
            continue
        if isinstance(cur, Reduction):
            red_params = set(_isl_param_names(isl, cur.domain))
            if any(red_params & divided_sizes_per_axis[ax] for ax in axes):
                return True
            if _reduction_covered_axes(
                isl, cur, axes, divided_sizes_per_axis, dist_arrays_per_axis
            ):
                return True
            stack.append(cur.body)
            if cur.clause is not None:
                stack.append(cur.clause)
            continue
        if isinstance(cur, EXPR_NODE_TYPES):
            stack.extend(fast_init_args(cur))
        elif isinstance(cur, (tuple, list)):
            stack.extend(cur)
    return False


def _is_integer_arr_type(arr_type: Any) -> bool:
    """Return True if ``arr_type`` (or scalar sort) has an exact integer dtype."""
    if arr_type is None:
        return False
    dtype = getattr(arr_type, "dtype", arr_type)
    if dtype is None:
        return False
    if hasattr(dtype, "bound"):
        return True
    name = getattr(dtype, "name", None)
    if isinstance(name, str):
        return name in ("Int", "Nat", "Bool") or name.startswith(
            ("Int", "UInt", "int", "uint")
        )
    return getattr(dtype, "kind", None) in ("i", "u", "b")


def _expr_is_exact_integer(expr: Any, all_arrays: Mapping[str, Any]) -> bool:
    """Return True iff ``expr`` produces an exact integer (no float truncation)."""
    from loopty.ir.expr import (
        ADD_TYPES,
        FLOORDIV_TYPES,
        IF_TYPES,
        PRODUCT_TYPES,
        QUOTIENT_TYPES,
        REMAINDER_TYPES,
        VAR_TYPES,
    )
    from loopty.ir.term import Reduction

    if isinstance(expr, bool | int):
        return True
    if isinstance(expr, float | complex) or isinstance(expr, QUOTIENT_TYPES):
        return False
    if isinstance(expr, Reduction):
        return _expr_is_exact_integer(expr.body, all_arrays)
    acc = _extract_array_access(expr)
    if acc is not None:
        return _is_integer_arr_type(all_arrays.get(acc[0]))
    if isinstance(expr, VAR_TYPES):
        typ = all_arrays.get(expr.name)
        return True if typ is None else _is_integer_arr_type(typ)
    if isinstance(expr, (ADD_TYPES, PRODUCT_TYPES)):
        return all(_expr_is_exact_integer(c, all_arrays) for c in expr.children)
    if isinstance(expr, (FLOORDIV_TYPES, REMAINDER_TYPES)):
        return _expr_is_exact_integer(
            getattr(expr, "numerator", None), all_arrays
        ) and _expr_is_exact_integer(getattr(expr, "denominator", None), all_arrays)
    if isinstance(expr, IF_TYPES):
        return _expr_is_exact_integer(
            getattr(expr, "then", None), all_arrays
        ) and _expr_is_exact_integer(getattr(expr, "else_", None), all_arrays)
    return False


def _reads_any_array(expr: Any, target_arrays: set[str]) -> str | None:
    """Return the first array name in ``target_arrays`` read anywhere in ``expr``."""
    from loopty.ir.description import fast_init_args
    from loopty.ir.expr import EXPR_NODE_TYPES
    from loopty.ir.term import Reduction

    if not target_arrays:
        return None
    stack: list[Any] = [expr]
    while stack:
        cur = stack.pop()
        if cur is None or isinstance(cur, (int, float, bool, str)):
            continue
        acc = _extract_array_access(cur)
        if acc is not None:
            arr_name, acc_indices = acc
            if arr_name in target_arrays:
                return arr_name
            stack.extend(acc_indices)
            continue
        if isinstance(cur, Reduction):
            stack.append(cur.body)
            if cur.clause is not None:
                stack.append(cur.clause)
            continue
        if isinstance(cur, EXPR_NODE_TYPES):
            stack.extend(fast_init_args(cur))
        elif isinstance(cur, (tuple, list)):
            stack.extend(cur)
    return None


def _eval_const_num(expr: Any) -> float | None:
    """Evaluate a pure numeric constant expression, or return ``None``."""
    from loopty.ir.expr import (
        ADD_TYPES,
        FLOORDIV_TYPES,
        PRODUCT_TYPES,
        QUOTIENT_TYPES,
    )

    if isinstance(expr, bool):
        return None
    if isinstance(expr, (int, float)):
        return float(expr)
    if isinstance(expr, ADD_TYPES):
        vals = [_eval_const_num(c) for c in expr.children]
        if any(v is None for v in vals):
            return None
        return float(sum(v for v in vals if v is not None))
    if isinstance(expr, PRODUCT_TYPES):
        acc = 1.0
        for c in expr.children:
            v = _eval_const_num(c)
            if v is None:
                return None
            acc *= v
        return acc
    if isinstance(expr, QUOTIENT_TYPES):
        n = _eval_const_num(getattr(expr, "numerator", None))
        d = _eval_const_num(getattr(expr, "denominator", None))
        return None if n is None or d is None or d == 0.0 else n / d
    if isinstance(expr, FLOORDIV_TYPES):
        n = _eval_const_num(getattr(expr, "numerator", None))
        d = _eval_const_num(getattr(expr, "denominator", None))
        return None if n is None or d is None or d == 0.0 else float(n // d)
    return None


def _subst_cell_access(
    expr: Any, cell_defs: Mapping[tuple[str, tuple[str, ...]], Any]
) -> Any:
    """Substitute known single-cell definitions ``arr[idx] -> expr`` in ``expr``."""
    from lanky.ir import Term

    from loopty.ir.term import Reduction

    if not cell_defs or expr is None or isinstance(expr, (int, float, bool, str)):
        return expr
    acc = _extract_array_access(expr)
    if acc is not None:
        key = (acc[0], tuple(_render(ix) for ix in acc[1]))
        return cell_defs.get(key, expr)
    if isinstance(expr, Reduction):
        new_body = _subst_cell_access(expr.body, cell_defs)
        if new_body is expr.body:
            return expr
        return Reduction(
            op=expr.op,
            inames=expr.inames,
            domain=expr.domain,
            body=new_body,
            clause=expr.clause,
            exactness=expr.exactness,
        )
    if isinstance(expr, Term):
        kids = expr.children()
        new_kids = tuple(_subst_cell_access(k, cell_defs) for k in kids)
        if all(a is b for a, b in zip(kids, new_kids, strict=True)):
            return expr
        return expr.with_children(new_kids)
    if isinstance(expr, tuple):
        return tuple(_subst_cell_access(k, cell_defs) for k in expr)
    return expr


def _expr_to_rank_inv_term(
    expr: Any,
    *,
    axis: int,
    dist_arrays: set[str],
    scalar_names: set[str],
    index_var: str,
    size_var: str,
) -> Any | None:
    """Translate a Loopty expression into ``lanky.ir`` for RankInvarianceObligation."""
    from lanky.ir import (
        Abs,
        Add,
        FloorDiv,
        Power,
        Product,
        Quotient,
        Remainder,
        Subscript,
        Var,
    )

    from loopty.ir.expr import (
        ADD_TYPES,
        FLOORDIV_TYPES,
        POWER_TYPES,
        PRODUCT_TYPES,
        QUOTIENT_TYPES,
        REMAINDER_TYPES,
        VAR_TYPES,
    )

    def _conv(node: Any) -> Any | None:
        if isinstance(node, bool) or node is None:
            return None
        if isinstance(node, (int, float)):
            return node
        if isinstance(node, VAR_TYPES):
            if node.name not in (index_var, size_var):
                scalar_names.add(node.name)
            return Var(node.name)
        acc = _extract_array_access(node)
        if acc is not None:
            arr_name, indices = acc
            if arr_name not in dist_arrays or axis >= len(indices):
                if any(
                    isinstance(ix, VAR_TYPES) and ix.name in (index_var, size_var)
                    for ix in indices
                ):
                    return None
                tag = f"__nondist_{arr_name}_{'_'.join(_render(ix) for ix in indices)}"
                safe = "".join(c if c.isalnum() or c == "_" else "_" for c in tag)
                scalar_names.add(safe)
                return Var(safe)
            # Indirect gather x[idx[i]] is undecided (not_affine), not refuted.
            if _expr_has_access(indices[axis]):
                return None
            idx_t = _conv(indices[axis])
            return None if idx_t is None else Subscript(Var(arr_name), idx_t)
        if isinstance(node, (ADD_TYPES, PRODUCT_TYPES)):
            kids = [_conv(c) for c in node.children]
            if any(k is None for k in kids):
                return None
            if isinstance(node, ADD_TYPES):
                return Add(tuple(kids))
            return Product(tuple(kids))
        if isinstance(node, (QUOTIENT_TYPES, FLOORDIV_TYPES, REMAINDER_TYPES)):
            n = _conv(getattr(node, "numerator", None))
            d = _conv(getattr(node, "denominator", None))
            if n is None or d is None:
                return None
            if isinstance(node, QUOTIENT_TYPES):
                return Quotient(n, d)
            if isinstance(node, FLOORDIV_TYPES):
                return FloorDiv(n, d)
            return Remainder(n, d)
        if isinstance(node, POWER_TYPES):
            b = _conv(getattr(node, "base", None))
            e = _conv(getattr(node, "exponent", None))
            return None if b is None or e is None else Power(b, e)
        if isinstance(node, Abs):
            op_t = _conv(node.operand)
            return None if op_t is None else Abs(op_t)
        return None

    return _conv(expr)


def build_rank_invariance_obligation(
    obligation_id: str,
    expr: Any,
    *,
    axis: int,
    index_var: str,
    size_var: str,
    dist_arrays: set[str],
    halo_width: int = 0,
) -> Any | None:
    """Build a ``lanky.proof_ir.RankInvarianceObligation`` for ``expr``, or ``None``."""
    from lanky.prelude import Real as LReal
    from lanky.proof_ir.rank_invariance import RankInvarianceObligation

    if not index_var or not size_var or index_var == size_var:
        return None
    scalars: set[str] = set()
    lanky_expr = _expr_to_rank_inv_term(
        expr,
        axis=axis,
        dist_arrays=dist_arrays,
        scalar_names=scalars,
        index_var=index_var,
        size_var=size_var,
    )
    if lanky_expr is None:
        return None
    return RankInvarianceObligation(
        id=obligation_id,
        expr=lanky_expr,
        index_var=index_var,
        size_var=size_var,
        array_vars=tuple(sorted(dist_arrays)),
        scalar_params=tuple((nm, LReal) for nm in sorted(scalars)),
        halo_width=max(0, int(halo_width)),
    )


def _refute_two_rank_reduction(
    isl: Any,
    expr: Any,
    *,
    op: str,
    axes: tuple[int, ...],
    dist_arrays_per_axis: Mapping[int, set[str]],
    divided_sizes_per_axis: Mapping[int, set[str]],
    output_is_int: bool,
    obligation_id: str,
) -> Any | None:
    """Semantic 1-rank vs 2-rank reduction homomorphism refuter.

    Returns a refuted ``lanky.proof_ir.Certificate`` upon finding any 1-rank vs
    2-rank discrepancy, or ``None`` if every tested partition is invariant.
    """
    from lanky.ir import Abs, Elementary
    from lanky.proof_ir.types import Certificate, EvidenceTier

    from loopty.ir.expr import (
        ADD_TYPES,
        CALL_TYPES,
        COMPARISON_TYPES,
        FLOORDIV_TYPES,
        IF_TYPES,
        LOGICAL_AND_TYPES,
        LOGICAL_NOT_TYPES,
        LOGICAL_OR_TYPES,
        POWER_TYPES,
        PRODUCT_TYPES,
        QUOTIENT_TYPES,
        REMAINDER_TYPES,
        VAR_TYPES,
    )
    from loopty.ir.term import Reduction

    def _combine(a: float, b: float) -> float:
        if op == "sum":
            return a + b
        if op == "max":
            return max(a, b)
        if op == "min":
            return min(a, b)
        if op == "prod":
            return a * b
        raise ValueError(op)

    def _eval_bool(
        node: Any, env: Mapping[str, float], arrs: Mapping[str, Any]
    ) -> bool:
        if isinstance(node, bool):
            return node
        if isinstance(node, COMPARISON_TYPES):
            lv, rv = _eval(node.left, env, arrs), _eval(node.right, env, arrs)
            cmp = node.operator
            return (
                lv == rv
                if cmp == "=="
                else lv != rv
                if cmp == "!="
                else lv < rv
                if cmp == "<"
                else lv <= rv
                if cmp == "<="
                else lv > rv
                if cmp == ">"
                else lv >= rv
            )
        if isinstance(node, LOGICAL_AND_TYPES):
            return all(_eval_bool(c, env, arrs) for c in node.children)
        if isinstance(node, LOGICAL_OR_TYPES):
            return any(_eval_bool(c, env, arrs) for c in node.children)
        if isinstance(node, LOGICAL_NOT_TYPES):
            return not _eval_bool(node.child, env, arrs)
        return bool(_eval(node, env, arrs))

    def _eval(node: Any, env: Mapping[str, float], arrs: Mapping[str, Any]) -> float:
        if isinstance(node, (int, float)) and not isinstance(node, bool):
            return float(node)
        if isinstance(node, VAR_TYPES):
            return float(env.get(node.name, 3.0))
        acc = _extract_array_access(node)
        if acc is not None:
            aname, idxs = acc
            vals = arrs.get(aname)
            if vals is None:
                return 3.0
            i0 = int(round(_eval(idxs[0], env, arrs)))
            if len(idxs) == 1:
                return float(vals[i0 % len(vals)])
            i1 = int(round(_eval(idxs[1], env, arrs)))
            row = vals[i0 % len(vals)]
            return float(row[i1 % len(row)])
        if isinstance(node, Reduction):
            cov = _reduction_covered_axes(
                isl, node, axes, divided_sizes_per_axis, dist_arrays_per_axis
            )
            ranges = []
            for v in node.inames:
                ax_hit = next((ax for ax, bv in cov.items() if bv == v), None)
                lim = int(env[f"__len_ax{ax_hit}"]) if ax_hit is not None else 4
                ranges.append((v, range(lim)))
            items: list[float] = []

            def _walk(pos: int, cur_env: dict[str, float]) -> None:
                if pos == len(ranges):
                    if node.clause is None or _eval_bool(node.clause, cur_env, arrs):
                        items.append(_eval(node.body, cur_env, arrs))
                    return
                vn, rng = ranges[pos]
                for k in rng:
                    cur_env[vn] = float(k)
                    _walk(pos + 1, cur_env)

            _walk(0, dict(env))
            if not items:
                return 0.0 if node.op == "sum" else 1.0
            if node.op == "sum":
                return sum(items)
            if node.op == "max":
                return max(items)
            if node.op == "min":
                return min(items)
            if node.op == "prod":
                p = 1.0
                for it in items:
                    p *= it
                return p
            raise ValueError(node.op)
        if isinstance(node, IF_TYPES):
            cond = _eval_bool(getattr(node, "condition", None), env, arrs)
            branch = getattr(node, "then" if cond else "else_", None)
            return _eval(branch, env, arrs)
        if isinstance(node, ADD_TYPES):
            return sum(_eval(c, env, arrs) for c in node.children)
        if isinstance(node, PRODUCT_TYPES):
            p = 1.0
            for c in node.children:
                p *= _eval(c, env, arrs)
            return p
        if isinstance(node, QUOTIENT_TYPES):
            return _eval(node.numerator, env, arrs) / _eval(node.denominator, env, arrs)
        if isinstance(node, FLOORDIV_TYPES):
            return float(
                int(_eval(node.numerator, env, arrs))
                // int(_eval(node.denominator, env, arrs))
            )
        if isinstance(node, REMAINDER_TYPES):
            return float(
                int(_eval(node.numerator, env, arrs))
                % int(_eval(node.denominator, env, arrs))
            )
        if isinstance(node, POWER_TYPES):
            return _eval(node.base, env, arrs) ** _eval(node.exponent, env, arrs)
        if isinstance(node, Abs):
            return abs(_eval(node.operand, env, arrs))
        if isinstance(node, (Elementary, *CALL_TYPES)):
            fn = getattr(node, "name", None) or getattr(
                getattr(node, "function", None), "name", ""
            )
            args = (
                (node.operand,)
                if isinstance(node, Elementary)
                else getattr(node, "parameters", ())
            )
            av = [_eval(a, env, arrs) for a in args]
            if fn == "sqrt":
                return math.sqrt(abs(av[0]))
            if fn == "exp":
                return math.exp(max(-20.0, min(20.0, av[0])))
            if fn == "abs":
                return abs(av[0])
            raise ValueError(fn)
        raise ValueError(type(node).__name__)

    all_dist = sorted({a for ax in axes for a in dist_arrays_per_axis[ax]})
    if not all_dist or op not in ("sum", "max", "min", "prod"):
        return None
    ax0 = axes[0]
    variants = (
        ([1.0, 3.0, 2.0, 5.0], 2.0),
        ([-7.0, 3.0, -2.0, 5.0], -3.0),
        ([10.0, 1.0, 8.0, 2.0], 1.0),
        ([3.0, 3.0, 1.0, 1.0], -1.0),
    )
    for v_idx, (base_seq, non_dist_val) in enumerate(variants):
        arrs_g: dict[str, Any] = {}
        arrs_0: dict[str, Any] = {}
        arrs_1: dict[str, Any] = {}
        for a_i, nm in enumerate(all_dist):
            seq = (
                list(reversed(base_seq))
                if (v_idx == 2 and a_i % 2 == 1)
                else [x + (a_i * 2.0 if v_idx == 0 else 0.0) for x in base_seq]
            )
            if len(axes) == 1:
                arrs_g[nm], arrs_0[nm], arrs_1[nm] = seq, seq[:2], seq[2:]
            else:
                mat = [[seq[r] + c for c in range(4)] for r in range(4)]
                arrs_g[nm], arrs_0[nm], arrs_1[nm] = mat, mat[:2], mat[2:]
        env_g = {sv: 4.0 for sv in divided_sizes_per_axis[ax0]}
        env_0 = {sv: 2.0 for sv in divided_sizes_per_axis[ax0]}
        env_1 = {sv: 2.0 for sv in divided_sizes_per_axis[ax0]}
        for ax in axes:
            env_g[f"__len_ax{ax}"] = 4.0
            env_0[f"__len_ax{ax}"] = 2.0 if ax == ax0 else 4.0
            env_1[f"__len_ax{ax}"] = 2.0 if ax == ax0 else 4.0

        class _NDMap(dict):
            def get(self, k: str, default: Any = None) -> Any:
                return self[k] if k in self else [non_dist_val] * 4

        try:
            vg = _eval(expr, env_g, _NDMap(arrs_g))
            v0 = _eval(expr, env_0, _NDMap(arrs_0))
            v1 = _eval(expr, env_1, _NDMap(arrs_1))
            if output_is_int:
                vg, v0, v1 = float(int(vg)), float(int(v0)), float(int(v1))
            v2 = _combine(v0, v1)
        except Exception:  # noqa: BLE001
            continue
        if not math.isfinite(vg) or not math.isfinite(v2):
            continue
        tol = 0.0 if output_is_int else 1e-9 * max(1.0, abs(vg), abs(v2))
        if abs(vg - v2) > tol:
            return Certificate(
                obligation_id=obligation_id,
                status="refuted",
                evidence_tier=EvidenceTier.REFUTED,
                proof=None,
                counterexample={
                    "reduce_op": op,
                    "val_1rank": Fraction(vg).limit_denominator(10**6),
                    "val_2rank": Fraction(v2).limit_denominator(10**6),
                    "rank0": Fraction(v0).limit_denominator(10**6),
                    "rank1": Fraction(v1).limit_denominator(10**6),
                },
                backend="two-rank-reduction-refuter",
                metadata={
                    "reason": (
                        f"1-rank vs 2-rank reduction mismatch for reduce_op={op!r}: "
                        f"1-rank={vg:g} != 2-rank {op}({v0:g}, {v1:g})={v2:g}"
                    )
                },
            )
    return None


def _check_reduce_op_homomorphic(
    isl: Any,
    expr: Any,
    *,
    op: str,
    remaining_axes: tuple[int, ...],
    axes: tuple[int, ...],
    dist_arrays_per_axis: Mapping[int, set[str]],
    divided_sizes_per_axis: Mapping[int, set[str]],
    div_inames: Mapping[str, int],
    size_var_to_axis: Mapping[str, int],
    reduced_outputs: set[str],
    output_is_int: bool = False,
    all_arrays: Mapping[str, Any] = (),  # type: ignore[assignment]
) -> tuple[bool, str]:
    """Verify that ``expr`` is rank-homomorphic under MPI allreduce ``op``."""
    from loopty.ir.expr import (
        ADD_TYPES,
        FLOORDIV_TYPES,
        IF_TYPES,
        PRODUCT_TYPES,
        QUOTIENT_TYPES,
        REMAINDER_TYPES,
    )
    from loopty.ir.term import Reduction

    arrays_map: Mapping[str, Any] = (
        all_arrays if isinstance(all_arrays, Mapping) else {}
    )

    def _is_inv(node: Any, cur_div: Mapping[str, int]) -> bool:
        return _is_rank_invariant_expr(
            isl,
            node,
            axes=axes,
            dist_arrays_per_axis=dist_arrays_per_axis,
            divided_sizes_per_axis=divided_sizes_per_axis,
            div_inames=cur_div,
            size_var_to_axis=size_var_to_axis,
            reduced_outputs=reduced_outputs,
        )

    def _rec(
        node: Any, rem_axes: tuple[int, ...], cur_div: Mapping[str, int]
    ) -> tuple[bool, str, frozenset[str]]:
        if isinstance(node, Reduction):
            if node.op != op:
                return (
                    False,
                    f"reduction operator `{node.op}` in `{_render(node)}` does not "
                    f"match distribute_mpi reduce_op={op!r}",
                    frozenset(),
                )
            covered = _reduction_covered_axes(
                isl, node, rem_axes, divided_sizes_per_axis, dist_arrays_per_axis
            )
            if not covered:
                return (
                    False,
                    f"reduction `{_render(node)}` does not reduce over divided "
                    f"axis {rem_axes}",
                    frozenset(),
                )
            still_needed = tuple(ax for ax in rem_axes if ax not in covered)
            if still_needed:
                inner_div = {**cur_div, **{v: ax for ax, v in covered.items()}}
                return _rec(node.body, still_needed, inner_div)
            if _has_divided_reduction(
                isl,
                node.body,
                axes=axes,
                divided_sizes_per_axis=divided_sizes_per_axis,
                dist_arrays_per_axis=dist_arrays_per_axis,
            ) or (
                node.clause is not None
                and _has_divided_reduction(
                    isl,
                    node.clause,
                    axes=axes,
                    divided_sizes_per_axis=divided_sizes_per_axis,
                    dist_arrays_per_axis=dist_arrays_per_axis,
                )
            ):
                return (
                    False,
                    f"nested reduction over divided axis inside `{_render(node)}` "
                    f"is not rank-invariant for reduce_op={op!r}",
                    frozenset(),
                )
            hit = _reads_any_array(node.body, reduced_outputs) or (
                _reads_any_array(node.clause, reduced_outputs)
                if node.clause is not None
                else None
            )
            if hit is not None:
                return (
                    False,
                    f"reduction `{_render(node)}` reads reduced output `{hit}` "
                    f"before the MPI allreduce({op!r}) barrier",
                    frozenset(),
                )
            if output_is_int and not _expr_is_exact_integer(node.body, arrays_map):
                return (
                    False,
                    f"reduction `{_render(node)}` stores a non-integer value into "
                    "an integer reduced output",
                    frozenset(),
                )
            return True, "", frozenset({_render(node)})

        if isinstance(node, IF_TYPES):
            cond = getattr(node, "condition", None)
            if not _is_inv(cond, cur_div):
                return (
                    False,
                    f"conditional `{_render(node)}` is not rank-invariant for "
                    f"reduce_op={op!r}",
                    frozenset(),
                )
            ok_t, msg_t, sig_t = _rec(getattr(node, "then", None), rem_axes, cur_div)
            if not ok_t:
                return False, msg_t, frozenset()
            ok_e, msg_e, sig_e = _rec(getattr(node, "else_", None), rem_axes, cur_div)
            return (True, "", sig_t | sig_e) if ok_e else (False, msg_e, frozenset())

        if op == "sum":
            cval = _eval_const_num(node)
            if cval is not None and cval == 0.0:
                return True, "", frozenset()
            if isinstance(node, ADD_TYPES):
                sigs: set[str] = set()
                for child in node.children:
                    ok_c, msg_c, sig_c = _rec(child, rem_axes, cur_div)
                    if not ok_c:
                        return (
                            False,
                            f"additive term `{_render(child)}` in `{_render(node)}` "
                            f"is not a homomorphic sum reduction ({msg_c})",
                            frozenset(),
                        )
                    sigs.update(sig_c)
                return True, "", frozenset(sigs)
            if isinstance(node, PRODUCT_TYPES):
                inv_f = [c for c in node.children if _is_inv(c, cur_div)]
                non_inv = [c for c in node.children if not _is_inv(c, cur_div)]
                if len(non_inv) != 1:
                    return (
                        False,
                        f"product `{_render(node)}` is not linear/homomorphic for "
                        "reduce_op='sum'",
                        frozenset(),
                    )
                if output_is_int and not all(
                    _expr_is_exact_integer(c, arrays_map) for c in inv_f
                ):
                    return (
                        False,
                        f"product `{_render(node)}` scales an integer reduced "
                        "output by a non-integer factor",
                        frozenset(),
                    )
                return _rec(non_inv[0], rem_axes, cur_div)
            if isinstance(node, (FLOORDIV_TYPES, REMAINDER_TYPES)):
                lbl = "floor division"
                if isinstance(node, REMAINDER_TYPES):
                    lbl = "remainder"
                return (
                    False,
                    f"{lbl} `{_render(node)}` is not linear/homomorphic for "
                    "reduce_op='sum'",
                    frozenset(),
                )
            if isinstance(node, QUOTIENT_TYPES):
                if output_is_int:
                    return (
                        False,
                        f"division `{_render(node)}` into an integer reduced output "
                        "truncates per-rank partial sums",
                        frozenset(),
                    )
                num = getattr(node, "numerator", None)
                den = getattr(node, "denominator", None)
                if not _is_inv(den, cur_div):
                    return (
                        False,
                        f"division `{_render(node)}` has rank-dependent denominator",
                        frozenset(),
                    )
                return _rec(num, rem_axes, cur_div)

        if op in ("max", "min"):
            if isinstance(node, ADD_TYPES):
                non_inv_sigs: set[str] = set()
                has_red = False
                for child in node.children:
                    if _is_inv(child, cur_div):
                        if output_is_int and not _expr_is_exact_integer(
                            child, arrays_map
                        ):
                            return (
                                False,
                                f"non-integer shift `{_render(child)}`",
                                frozenset(),
                            )
                        continue
                    ok_c, msg_c, sig_c = _rec(child, rem_axes, cur_div)
                    if not ok_c or not sig_c:
                        return (
                            False,
                            msg_c or f"non-monotone term `{_render(child)}`",
                            frozenset(),
                        )
                    has_red = True
                    non_inv_sigs.update(sig_c)
                if has_red and len(non_inv_sigs) == 1:
                    return True, "", frozenset(non_inv_sigs)
                return (
                    False,
                    f"sum `{_render(node)}` combines distinct reductions or lacks a "
                    f"single monotone `{op}` reduction",
                    frozenset(),
                )
            if isinstance(node, PRODUCT_TYPES):
                inv_f = [c for c in node.children if _is_inv(c, cur_div)]
                non_inv = [c for c in node.children if not _is_inv(c, cur_div)]
                if len(non_inv) == 1 and inv_f:
                    scale = 1.0
                    for f in inv_f:
                        fv = _eval_const_num(f)
                        if fv is None:
                            scale = -1.0
                            break
                        scale *= fv
                    if scale >= 0.0 and (
                        not output_is_int
                        or all(_expr_is_exact_integer(f, arrays_map) for f in inv_f)
                    ):
                        return _rec(non_inv[0], rem_axes, cur_div)
                return (
                    False,
                    f"product `{_render(node)}` is not provably monotone "
                    f"non-decreasing for reduce_op={op!r}",
                    frozenset(),
                )
            if isinstance(node, QUOTIENT_TYPES):
                num = getattr(node, "numerator", None)
                den = getattr(node, "denominator", None)
                dv = _eval_const_num(den)
                if not output_is_int and dv is not None and dv > 0.0:
                    return _rec(num, rem_axes, cur_div)

        return (
            False,
            f"expression `{_render(node)}` is not a direct homomorphic `{op}` "
            f"reduction over divided axis {rem_axes}",
            frozenset(),
        )

    ok, msg, _sigs = _rec(expr, remaining_axes, div_inames)
    return ok, msg
