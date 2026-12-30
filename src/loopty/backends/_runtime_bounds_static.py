# SPDX-License-Identifier: MIT
"""Static self-clamped / self-guarded proofs, unguarded fast-accepts, and extra
pure IR Call evaluators for :mod:`loopty.backends._runtime_bounds_vec`.

Every fast-accept in this module is **strictly sound**:
- A static proof accepts only when ``0 <= idx < tgt_bound`` holds unconditionally
  for every possible evaluation of the clamped/guarded sub-expression (even if
  that sub-expression or an enclosing guard reads a written/scratch array).
- An unguarded fast-accept accepts only when the full unguarded bounding box
  (a superset of the guarded active domain) lies within ``[0, tgt_bound)``.
- Whenever a fast-accept does *not* prove safety (e.g. an out-of-bounds fallback,
  ``tgt_bound == 0``, or an unguarded sentinel value), it returns ``False`` so
  the caller falls through to exact guarded vectorized checking (or exact
  concrete interpretation if written arrays are involved).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "_StaticBoundProof",
    "_UnguardedFastCheck",
    "build_unguarded_fast_check",
    "check_static_proof",
    "check_unguarded_fast",
    "eval_cast_call_vec",
    "eval_extra_call_vec",
    "match_static_bound_proof",
]


@dataclass(frozen=True)
class _StaticBoundProof:
    """O(1) call-time proof that a self-guarded or self-clamped axis is in bounds."""

    kind: str  # "self_guarded" or "self_clamped"
    lo_expr: Any
    lo_delta: int
    hi_expr: Any
    hi_delta: int
    fallback_expr: Any | None = None
    fallback_expr2: Any | None = None


@dataclass(frozen=True)
class _UnguardedFastCheck:
    """Sound unguarded superset fast-accept for an axis expression."""

    kind: str  # "affine" or "slice"
    # For kind == "affine": const + sum(coeff * bound_iname).
    affine_const: int = 0
    affine_terms: tuple[tuple[Any, int], ...] = ()
    # For kind == "slice": zero-copy _DirectSliceSpec over scalar-only bounds.
    slice_spec: Any | None = None
    slice_bounds: tuple[Any, ...] = ()


def _expr_equal(a: Any, b: Any) -> bool:
    if a is b:
        return True
    if isinstance(a, (bool, np.bool_)) or isinstance(b, (bool, np.bool_)):
        return type(a) is type(b) and bool(a) == bool(b)
    if isinstance(a, (int, np.integer)) and isinstance(b, (int, np.integer)):
        return int(a) == int(b)
    if isinstance(a, (float, np.floating)) and isinstance(b, (float, np.floating)):
        return float(a) == float(b)
    if isinstance(a, str) and isinstance(b, str):
        return a == b
    if isinstance(a, tuple) and isinstance(b, tuple):
        return len(a) == len(b) and all(
            _expr_equal(x, y) for x, y in zip(a, b, strict=True)
        )
    if type(a) is not type(b):
        return False
    fields = getattr(type(a), "__dataclass_fields__", None)
    if fields is not None:
        return all(_expr_equal(getattr(a, f), getattr(b, f)) for f in fields)
    init_args = getattr(a, "init_arg_names", None)
    if init_args is not None:
        return all(_expr_equal(getattr(a, f), getattr(b, f)) for f in init_args)
    try:
        res = a == b
        return res if isinstance(res, bool) else False
    except Exception:  # noqa: BLE001
        return False


def _flatten_and(node: Any, land_types: Any) -> list[Any]:
    out: list[Any] = []
    stack = [node]
    while stack:
        cur = stack.pop()
        if isinstance(cur, land_types):
            stack.extend(reversed(cur.children))
        else:
            out.append(cur)
    return out


def _flatten_or(node: Any, lor_types: Any) -> list[Any]:
    out: list[Any] = []
    stack = [node]
    while stack:
        cur = stack.pop()
        if isinstance(cur, lor_types):
            stack.extend(reversed(cur.children))
        else:
            out.append(cur)
    return out


def _is_scalar_only(
    expr: Any,
    reflected_map: Mapping[str, Any],
    active_inames: set[str],
) -> bool:
    from loopty.backends._runtime_bounds_vec import _expr_vars_and_arrays

    va = _expr_vars_and_arrays(expr, reflected_map)
    if va is None:
        return False
    vnames, anames = va
    return not anames and not (vnames & active_inames)


def _negate_comparison(
    node: Any,
    cmp_types: Any,
) -> tuple[Any, str, Any] | None:
    if not isinstance(node, cmp_types):
        return None
    inv = {
        "<": ">=",
        "<=": ">",
        ">": "<=",
        ">=": "<",
        "==": "!=",
        "!=": "==",
    }.get(node.operator)
    if inv is None:
        return None
    return node.left, inv, node.right


def _nonneg_inames_from_bounds(all_bounds: Sequence[Any]) -> set[str]:
    """Return inames whose ISL domain has a constant lower bound ``>= 0``."""
    out: set[str] = set()
    for b in all_bounds:
        for lin in b.lowers:
            if not lin.terms:
                lo_val = -((-lin.const) // lin.denom)
                if lo_val >= 0:
                    out.add(b.iname)
                    break
    return out


def _expr_proven_nonneg(expr: Any, nonneg_vars: set[str]) -> bool:
    """Return ``True`` iff ``expr`` is mathematically guaranteed ``>= 0``."""
    from loopty.backends._runtime_bounds_vec import _get_expr_types

    if isinstance(expr, (bool, np.bool_)):
        return False
    if isinstance(expr, (int, np.integer)):
        return int(expr) >= 0
    et = _get_expr_types()
    if isinstance(expr, et["VAR"]):
        return expr.name in nonneg_vars
    if isinstance(expr, (et["ADD"], et["PROD"])):
        return all(_expr_proven_nonneg(c, nonneg_vars) for c in expr.children)
    if isinstance(expr, et["FLOORDIV"]):
        den = expr.denominator
        return (
            isinstance(den, (int, np.integer))
            and not isinstance(den, (bool, np.bool_))
            and int(den) > 0
            and _expr_proven_nonneg(expr.numerator, nonneg_vars)
        )
    if isinstance(expr, et["Abs"]):
        return True
    if isinstance(expr, et["IF"]):
        return _expr_proven_nonneg(expr.then, nonneg_vars) and _expr_proven_nonneg(
            expr.else_, nonneg_vars
        )
    return False


def _extract_target_bounds(
    comparisons: Sequence[tuple[Any, str, Any]],
    target: Any,
    reflected_map: Mapping[str, Any],
    active_inames: set[str],
    nonneg_vars: set[str] | None = None,
) -> tuple[tuple[Any, int], tuple[Any, int]] | None:
    """Find scalar-only ``(lo_expr, lo_delta)`` and ``(hi_expr, hi_delta)``.

    Guarantees ``lo_expr + lo_delta <= target < hi_expr + hi_delta`` whenever
    every comparison in ``comparisons`` holds.
    """
    lo_found: tuple[Any, int] | None = None
    hi_found: tuple[Any, int] | None = None
    for lhs, op, rhs in comparisons:
        if _expr_equal(lhs, target):
            if op == ">=" and _is_scalar_only(rhs, reflected_map, active_inames):
                lo_found = (rhs, 0)
            elif op == ">" and _is_scalar_only(rhs, reflected_map, active_inames):
                lo_found = (rhs, 1)
            elif op == "<" and _is_scalar_only(rhs, reflected_map, active_inames):
                hi_found = (rhs, 0)
            elif op == "<=" and _is_scalar_only(rhs, reflected_map, active_inames):
                hi_found = (rhs, 1)
        elif _expr_equal(rhs, target):
            if op == "<=" and _is_scalar_only(lhs, reflected_map, active_inames):
                lo_found = (lhs, 0)
            elif op == "<" and _is_scalar_only(lhs, reflected_map, active_inames):
                lo_found = (lhs, 1)
            elif op == ">" and _is_scalar_only(lhs, reflected_map, active_inames):
                hi_found = (lhs, 0)
            elif op == ">=" and _is_scalar_only(lhs, reflected_map, active_inames):
                hi_found = (lhs, 1)
        if lo_found is not None and hi_found is not None:
            return lo_found, hi_found
    if (
        hi_found is not None
        and lo_found is None
        and nonneg_vars
        and _expr_proven_nonneg(target, nonneg_vars)
    ):
        return (0, 0), hi_found
    return None


def _as_cmps(nodes: Sequence[Any], cmp_types: Any) -> list[tuple[Any, str, Any]]:
    return [
        (n.left, n.operator, n.right) for n in nodes if isinstance(n, cmp_types)
    ]


def match_static_bound_proof(
    axis_expr: Any,
    guards: Sequence[Any],
    reflected_map: Mapping[str, Any],
    active_inames: set[str],
    all_bounds: Sequence[Any] = (),
) -> _StaticBoundProof | None:
    """Recognize self-guarded or self-clamped axis expressions for O(1) verification."""
    from loopty.backends._runtime_bounds_vec import _get_expr_types

    et = _get_expr_types()
    CMP_TYPES = et["CMP"]
    IF_TYPES = et["IF"]
    LAND_TYPES = et["LAND"]
    LOR_TYPES = et["LOR"]
    nonneg_vars = _nonneg_inames_from_bounds(all_bounds)

    # Pattern 1: Self-guarded by enclosing guards (``if (e >= 0) & (e < N): a[e]``).
    if guards:
        guard_conj: list[Any] = []
        for g in guards:
            guard_conj.extend(_flatten_and(g, LAND_TYPES))
        gb = _extract_target_bounds(
            _as_cmps(guard_conj, CMP_TYPES),
            axis_expr,
            reflected_map,
            active_inames,
            nonneg_vars,
        )
        if gb is not None:
            (lo_e, lo_d), (hi_e, hi_d) = gb
            return _StaticBoundProof(
                kind="self_guarded",
                lo_expr=lo_e,
                lo_delta=lo_d,
                hi_expr=hi_e,
                hi_delta=hi_d,
            )

    if not isinstance(axis_expr, IF_TYPES):
        return None

    # Pattern 2a: ``where((e >= lo) & (e < hi) & ..., e, fallback)``.
    if _is_scalar_only(axis_expr.else_, reflected_map, active_inames):
        conj = _flatten_and(axis_expr.condition, LAND_TYPES)
        cb = _extract_target_bounds(
            _as_cmps(conj, CMP_TYPES),
            axis_expr.then,
            reflected_map,
            active_inames,
            nonneg_vars,
        )
        if cb is not None:
            (lo_e, lo_d), (hi_e, hi_d) = cb
            return _StaticBoundProof(
                kind="self_clamped",
                lo_expr=lo_e,
                lo_delta=lo_d,
                hi_expr=hi_e,
                hi_delta=hi_d,
                fallback_expr=axis_expr.else_,
            )

    # Pattern 2b: ``where((e < lo) | (e >= hi), fallback, e)``.
    if _is_scalar_only(axis_expr.then, reflected_map, active_inames):
        disj = _flatten_or(axis_expr.condition, LOR_TYPES)
        neg_cmps: list[tuple[Any, str, Any]] = []
        for d in disj:
            nc = _negate_comparison(d, CMP_TYPES)
            if nc is not None:
                neg_cmps.append(nc)
        if neg_cmps:
            cb = _extract_target_bounds(
                neg_cmps,
                axis_expr.else_,
                reflected_map,
                active_inames,
                nonneg_vars,
            )
            if cb is not None:
                (lo_e, lo_d), (hi_e, hi_d) = cb
                return _StaticBoundProof(
                    kind="self_clamped",
                    lo_expr=lo_e,
                    lo_delta=lo_d,
                    hi_expr=hi_e,
                    hi_delta=hi_d,
                    fallback_expr=axis_expr.then,
                )

    # Pattern 2c: Nested 2-sided clamp ``If(c1, fb1, If(c2, fb2, e))``.
    if (
        isinstance(axis_expr.else_, IF_TYPES)
        and _is_scalar_only(axis_expr.then, reflected_map, active_inames)
        and _is_scalar_only(axis_expr.else_.then, reflected_map, active_inames)
    ):
        nc1 = _negate_comparison(axis_expr.condition, CMP_TYPES)
        nc2 = _negate_comparison(axis_expr.else_.condition, CMP_TYPES)
        if nc1 is not None and nc2 is not None:
            cb = _extract_target_bounds(
                [nc1, nc2],
                axis_expr.else_.else_,
                reflected_map,
                active_inames,
                nonneg_vars,
            )
            if cb is not None:
                (lo_e, lo_d), (hi_e, hi_d) = cb
                return _StaticBoundProof(
                    kind="self_clamped",
                    lo_expr=lo_e,
                    lo_delta=lo_d,
                    hi_expr=hi_e,
                    hi_delta=hi_d,
                    fallback_expr=axis_expr.then,
                    fallback_expr2=axis_expr.else_.then,
                )

    return None


def _decompose_int_affine(
    expr: Any,
    allowed_vars: set[str],
) -> tuple[int, dict[str, int]] | None:
    """Decompose ``expr`` as ``const + sum(coeff * v)`` over ``allowed_vars``."""
    from loopty.backends._runtime_bounds_vec import _get_expr_types

    et = _get_expr_types()
    ADD_TYPES = et["ADD"]
    PROD_TYPES = et["PROD"]
    VAR_TYPES = et["VAR"]

    if isinstance(expr, bool):
        return None
    if isinstance(expr, int):
        return int(expr), {}
    if isinstance(expr, VAR_TYPES):
        if expr.name in allowed_vars:
            return 0, {expr.name: 1}
        return None
    if isinstance(expr, PROD_TYPES):
        coeff = 1
        var_nm: str | None = None
        for ch in expr.children:
            if isinstance(ch, int) and not isinstance(ch, bool):
                coeff *= int(ch)
            elif (
                isinstance(ch, VAR_TYPES)
                and ch.name in allowed_vars
                and var_nm is None
            ):
                var_nm = ch.name
            else:
                return None
        if var_nm is None:
            return coeff, {}
        return 0, ({var_nm: coeff} if coeff != 0 else {})
    if isinstance(expr, ADD_TYPES):
        const = 0
        terms: dict[str, int] = {}
        for ch in expr.children:
            sub = _decompose_int_affine(ch, allowed_vars)
            if sub is None:
                return None
            c2, t2 = sub
            const += c2
            for k, v in t2.items():
                nv = terms.get(k, 0) + v
                if nv == 0:
                    terms.pop(k, None)
                else:
                    terms[k] = nv
        return const, terms
    return None


def build_unguarded_fast_check(
    axis_expr: Any,
    all_bounds: Sequence[Any],
    reflected_map: Mapping[str, Any],
    dense_ro_arrays: Mapping[str, Any],
) -> _UnguardedFastCheck | None:
    """Build a sound unguarded superset fast-accept for ``axis_expr`` if possible."""
    from loopty.backends._runtime_bounds_vec import (
        _bound_vars,
        _expr_vars_and_arrays,
        _try_direct_slice_spec,
    )

    va = _expr_vars_and_arrays(axis_expr, reflected_map)
    if va is None:
        return None
    expr_vars, expr_arrs = va
    if not expr_arrs.issubset(dense_ro_arrays):
        return None

    all_iname_set = {b.iname for b in all_bounds}
    used_bounds = [b for b in all_bounds if b.iname in expr_vars]
    # Every referenced loop bound must be strictly scalar-only (no cross-iname
    # dependence, no reflected vars, no divisibility) so the Cartesian box of
    # used_bounds is an exact superset of the ISL domain.
    for b in used_bounds:
        if b.divisibility:
            return None
        bvars = _bound_vars(b, reflected_map)
        if (bvars & all_iname_set) or any(v in reflected_map for v in bvars):
            return None

    if not expr_arrs:
        used_names = {b.iname for b in used_bounds}
        aff = _decompose_int_affine(axis_expr, used_names)
        if aff is not None:
            const, terms = aff
            bmap = {b.iname: b for b in used_bounds}
            return _UnguardedFastCheck(
                kind="affine",
                affine_const=const,
                affine_terms=tuple((bmap[nm], coeff) for nm, coeff in terms.items()),
            )
        return None

    ds = _try_direct_slice_spec(
        axis_expr,
        used_bounds,
        dense_ro_arrays,
        (),
        (),
        (),
        reflected_map,
    )
    if ds is not None:
        return _UnguardedFastCheck(
            kind="slice",
            slice_spec=ds,
            slice_bounds=tuple(used_bounds),
        )
    return None


def check_static_proof(
    proof: _StaticBoundProof,
    tgt_bound: int,
    eval_scalar_expr: Callable[[Any], int],
) -> bool:
    """Return ``True`` iff ``proof`` guarantees ``0 <= idx < tgt_bound``."""
    lo_val = eval_scalar_expr(proof.lo_expr) + proof.lo_delta
    hi_val = eval_scalar_expr(proof.hi_expr) + proof.hi_delta
    if lo_val < 0 or hi_val > tgt_bound:
        return False
    if proof.kind == "self_guarded":
        return True
    if proof.fallback_expr is not None:
        fb = eval_scalar_expr(proof.fallback_expr)
        if fb < 0 or fb >= tgt_bound:
            return False
    if proof.fallback_expr2 is not None:
        fb2 = eval_scalar_expr(proof.fallback_expr2)
        if fb2 < 0 or fb2 >= tgt_bound:
            return False
    return True


def check_unguarded_fast(
    uf: _UnguardedFastCheck,
    tgt_bound: int,
    ctx: Any,
    tables: Mapping[str, np.ndarray],
    eval_bound_scalar: Callable[[Any, Any], tuple[int, int]],
) -> bool:
    """Return ``True`` iff the unguarded bounding box is strictly in ``[0, tgt_bound)``.

    Never raises ``IndexError``; returns ``False`` on any violation so callers
    fall through to exact guarded checking.
    """
    if uf.kind == "affine":
        mn = uf.affine_const
        mx = uf.affine_const
        for b, coeff in uf.affine_terms:
            lo, hi = eval_bound_scalar(b, ctx)
            if lo >= hi:
                return True
            a1 = coeff * lo
            a2 = coeff * (hi - 1)
            mn += a1 if a1 <= a2 else a2
            mx += a2 if a1 <= a2 else a1
        return 0 <= mn and mx < tgt_bound

    if uf.kind == "slice" and uf.slice_spec is not None:
        ds = uf.slice_spec
        idx_arr, idx_offs = ctx.get_array(ds.index_array, tables)
        if idx_offs is not None or len(ds.sub_specs) != idx_arr.ndim:
            return False
        slices: list[int | slice] = []
        for ax_i, (kind, val) in enumerate(ds.sub_specs):
            dim_sz = int(idx_arr.shape[ax_i])
            if kind == "const":
                if val < 0 or val >= dim_sz:
                    return False
                slices.append(val)
            else:
                alo, ahi = eval_bound_scalar(uf.slice_bounds[val], ctx)
                if alo >= ahi:
                    return True
                if alo < 0 or ahi > dim_sz:
                    return False
                slices.append(slice(alo, ahi))
        sub = idx_arr[tuple(slices)]
        if sub.size == 0:
            return True
        v_lo = int(sub.min())
        v_hi = int(sub.max())
        a = v_lo * ds.scale + ds.const_offset
        b = v_hi * ds.scale + ds.const_offset
        mn = a if a <= b else b
        mx = b if a <= b else a
        return 0 <= mn and mx < tgt_bound

    return False


def eval_cast_call_vec(
    val: np.ndarray,
    proto_node: Any,
    n_pts: int,
) -> np.ndarray:
    """Evaluate ``Call(Var('cast'), (val, proto))`` preserving exact target dtype."""
    from loopty.backends._runtime_bounds_vec import NeedConcreteFallback

    dt_attr = getattr(proto_node, "dtype", None)
    if dt_attr is None:
        raise NeedConcreteFallback("cast call missing prototype dtype")
    target_dt = np.dtype(dt_attr)
    if n_pts == 0:
        return np.empty(0, dtype=target_dt)
    if target_dt.kind in "iu" and val.dtype.kind == "f":
        if not np.all(np.isfinite(val)):
            raise NeedConcreteFallback("non-finite float cast to integer")
        info = np.iinfo(target_dt)
        if float(val.min()) < float(info.min) or float(val.max()) > float(info.max):
            raise NeedConcreteFallback("out-of-range float cast to integer")
    return val.astype(target_dt)


def eval_extra_call_vec(
    fname: str,
    vals: Sequence[np.ndarray],
    n_pts: int,
) -> np.ndarray | None:
    """Evaluate extended pure IR ``Call`` ops (bitwise, shifts, floor/ceil/trunc)."""
    from loopty.backends._runtime_bounds_eval import _to_int64_safe
    from loopty.backends._runtime_bounds_vec import NeedConcreteFallback

    if fname == "floor" and len(vals) == 1:
        a = vals[0]
        return a if a.dtype.kind in "biu" else np.floor(a)
    if fname == "ceil" and len(vals) == 1:
        a = vals[0]
        return a if a.dtype.kind in "biu" else np.ceil(a)
    if fname == "trunc" and len(vals) == 1:
        a = vals[0]
        return a if a.dtype.kind in "biu" else np.trunc(a)

    if fname in ("bit_and", "bit_or", "bit_xor") and len(vals) == 2:
        a, b = vals[0], vals[1]
        op_fn = (
            np.bitwise_and
            if fname == "bit_and"
            else (np.bitwise_or if fname == "bit_or" else np.bitwise_xor)
        )
        if a.dtype == np.uint64 or b.dtype == np.uint64:
            if n_pts == 0:
                return np.empty(0, dtype=np.uint64)
            if a.dtype == np.uint64 and b.dtype == np.uint64:
                return op_fn(a, b)
            if a.dtype == np.uint64 and b.dtype.kind in "iu" and int(b.min()) >= 0:
                return op_fn(a, b.astype(np.uint64))
            if b.dtype == np.uint64 and a.dtype.kind in "iu" and int(a.min()) >= 0:
                return op_fn(a.astype(np.uint64), b)
            return op_fn(a.astype(object), b.astype(object))
        ai = _to_int64_safe(a)
        bi = _to_int64_safe(b)
        if ai.dtype == object or bi.dtype == object:
            return op_fn(ai.astype(object), bi.astype(object))
        return op_fn(ai, bi)

    if fname == "rshift" and len(vals) == 2:
        a, b = vals[0], vals[1]
        if n_pts == 0:
            return a
        bi = _to_int64_safe(b)
        if bi.dtype == object or int(bi.min()) < 0:
            raise NeedConcreteFallback("negative or huge rshift amount")
        if a.dtype == np.uint64:
            if int(bi.max()) >= 64:
                return np.where(
                    bi >= 64,
                    np.uint64(0),
                    np.right_shift(a, np.minimum(bi, 63).astype(np.uint64)),
                )
            return np.right_shift(a, bi.astype(np.uint64))
        ai = _to_int64_safe(a)
        if ai.dtype == object:
            return ai >> bi.astype(object)
        if int(bi.max()) >= 63:
            raise NeedConcreteFallback("signed rshift >= 63")
        return np.right_shift(ai, bi)

    if fname == "lshift" and len(vals) == 2:
        a, b = vals[0], vals[1]
        if n_pts == 0:
            return a
        bi = _to_int64_safe(b)
        if bi.dtype == object or int(bi.min()) < 0 or int(bi.max()) >= 63:
            raise NeedConcreteFallback("lshift out of int64 range")
        if a.dtype == np.uint64:
            return np.left_shift(a, bi.astype(np.uint64))
        ai = _to_int64_safe(a)
        if ai.dtype == object:
            return ai << bi.astype(object)
        return np.left_shift(ai, bi)

    return None
