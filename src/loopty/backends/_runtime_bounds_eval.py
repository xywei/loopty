# SPDX-License-Identifier: MIT
"""Runtime vectorized NumPy evaluator for ``_runtime_bounds_vec``."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from loopty.backends._runtime_bounds_static import (
    check_static_proof,
    check_unguarded_fast,
    eval_cast_call_vec,
    eval_extra_call_vec,
)
from loopty.backends._runtime_bounds_vec import (
    _CHUNK_TARGET_POINTS,
    _SAFE_ADD_LIMIT,
    NeedConcreteFallback,
    _AffineLinear,
    _get_expr_types,
    _LoopAxisBound,
    _VectorizedAxisCheck,
)

__all__ = ["_CallContext", "_run_axis_check"]

# ---------------------------------------------------------------------------
# Runtime vectorized evaluator
# ---------------------------------------------------------------------------


_ROWS_CLS: type | None = None


def _unwrap_array_and_offsets(
    value: Any,
) -> tuple[np.ndarray, np.ndarray | None] | None:
    """Return ``(values_ndarray, offsets_or_None)`` or ``None`` if unsupported."""
    if isinstance(value, np.ndarray):
        return value, None
    global _ROWS_CLS
    if _ROWS_CLS is None:
        from loopty.backends.compiled.types import Rows

        _ROWS_CLS = Rows
    if isinstance(value, _ROWS_CLS):
        return np.asarray(value.values), np.asarray(value.offsets, dtype=np.int64)
    numpy_fn = getattr(value, "numpy", None)
    if callable(numpy_fn):
        arr = numpy_fn()
        if isinstance(arr, np.ndarray):
            if getattr(value, "is_ragged", False):
                offs = getattr(value, "offsets", None)
                if offs is None:
                    return None
                return arr, np.asarray(offs, dtype=np.int64)
            return arr, None
    return None


class _CallContext:
    """Per-call cache of unwrapped read-only arrays, ragged offsets, and scalars."""

    __slots__ = ("_arrays", "_row_lens", "_scalars", "sizes", "supplied")

    def __init__(self, supplied: Mapping[str, Any], sizes: Mapping[str, int]) -> None:
        self.supplied = supplied
        self.sizes = sizes
        self._arrays: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
        self._row_lens: dict[str, np.ndarray] = {}
        self._scalars: dict[str, Any] = {}

    def get_array(
        self, name: str, tables: Mapping[str, np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray | None]:
        cached = self._arrays.get(name)
        if cached is not None:
            return cached
        if name in tables:
            res = (tables[name], None)
            self._arrays[name] = res
            return res
        raw = self.supplied.get(name)
        if raw is None:
            raise NeedConcreteFallback(f"missing array {name!r}")
        unwrapped = _unwrap_array_and_offsets(raw)
        if unwrapped is None:
            raise NeedConcreteFallback(f"cannot unwrap array {name!r}")
        self._arrays[name] = unwrapped
        return unwrapped

    def get_row_lengths(
        self, rag_arr_name: str, tables: Mapping[str, np.ndarray]
    ) -> np.ndarray:
        cached = self._row_lens.get(rag_arr_name)
        if cached is not None:
            return cached
        _, offs = self.get_array(rag_arr_name, tables)
        if offs is None or offs.ndim != 1 or offs.size < 1:
            raise NeedConcreteFallback(f"missing ragged offsets for {rag_arr_name!r}")
        rl = np.diff(offs).astype(np.int64, copy=False)
        self._row_lens[rag_arr_name] = rl
        return rl

    def get_scalar(self, name: str) -> Any:
        if name in self._scalars:
            return self._scalars[name]
        if name in self.sizes:
            v = int(self.sizes[name])
            self._scalars[name] = v
            return v
        if name in self.supplied:
            raw = self.supplied[name]
            if isinstance(raw, (bool, np.bool_)):
                v = bool(raw)
            elif isinstance(raw, (int, np.integer)):
                v = int(raw)
            elif isinstance(raw, (float, np.floating)):
                v = float(raw)
            else:
                raise NeedConcreteFallback(f"unsupported scalar {name!r}")
            self._scalars[name] = v
            return v
        raise NeedConcreteFallback(f"unknown scalar {name!r}")


def _to_int64_safe(arr: np.ndarray) -> np.ndarray:
    """Convert an integer array to int64, or object dtype if exceeding int64 range."""
    if arr.dtype == np.int64:
        return arr
    if arr.dtype == object:
        return arr
    if arr.dtype == np.uint64:
        if arr.size and int(arr.max()) > _SAFE_ADD_LIMIT:
            return arr.astype(object)
        return arr.astype(np.int64)
    if arr.dtype.kind in "biu":
        return arr.astype(np.int64, copy=False)
    raise NeedConcreteFallback(f"non-integer index dtype {arr.dtype}")


def _safe_add(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.dtype == object or b.dtype == object:
        return a.astype(object) + b.astype(object)
    if a.dtype.kind in "fc" or b.dtype.kind in "fc":
        return a + b
    ai = _to_int64_safe(a)
    bi = _to_int64_safe(b)
    if ai.dtype == object or bi.dtype == object:
        return ai.astype(object) + bi.astype(object)
    if ai.size and bi.size:
        amax = max(abs(int(ai.min())), abs(int(ai.max())))
        bmax = max(abs(int(bi.min())), abs(int(bi.max())))
        if amax + bmax > _SAFE_ADD_LIMIT:
            return ai.astype(object) + bi.astype(object)
    return ai + bi


def _safe_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.dtype == object or b.dtype == object:
        return a.astype(object) * b.astype(object)
    if a.dtype.kind in "fc" or b.dtype.kind in "fc":
        return a * b
    ai = _to_int64_safe(a)
    bi = _to_int64_safe(b)
    if ai.dtype == object or bi.dtype == object:
        return ai.astype(object) * bi.astype(object)
    if ai.size and bi.size:
        amax = max(abs(int(ai.min())), abs(int(ai.max())))
        bmax = max(abs(int(bi.min())), abs(int(bi.max())))
        if amax * bmax > _SAFE_ADD_LIMIT:
            return ai.astype(object) * bi.astype(object)
    return ai * bi


def _eval_affine_scalar(lin: _AffineLinear, ctx: _CallContext) -> int:
    total = lin.const
    for nm, coeff in lin.terms:
        val = ctx.get_scalar(nm)
        if not isinstance(val, int) or isinstance(val, bool):
            raise NeedConcreteFallback(f"non-int bound var {nm!r}")
        total += coeff * val
    return total


def _eval_bound_scalar(bound: _LoopAxisBound, ctx: _CallContext) -> tuple[int, int]:
    """Return scalar ``(lo_inclusive, hi_exclusive)`` for a size-only loop bound."""
    lo: int | None = None
    for lin in bound.lowers:
        num = _eval_affine_scalar(lin, ctx)
        # ceil(num / denom) = -((-num) // denom)
        val = -((-num) // lin.denom)
        lo = val if lo is None or val > lo else lo
    hi_inc: int | None = None
    for lin in bound.uppers:
        num = _eval_affine_scalar(lin, ctx)
        val = num // lin.denom
        hi_inc = val if hi_inc is None or val < hi_inc else hi_inc
    assert lo is not None and hi_inc is not None
    for lin in bound.divisibility:
        num = _eval_affine_scalar(lin, ctx)
        if num % lin.denom != 0:
            return 0, 0
    return lo, hi_inc + 1


def _eval_affine_vec(
    lin: _AffineLinear,
    env: Mapping[str, np.ndarray],
    n_pts: int,
    ctx: _CallContext,
    reflected_map: Mapping[str, Any],
    rag_axis_map: Mapping[str, str],
    tables: Mapping[str, np.ndarray],
    term_name: str,
    stmt_id: str,
) -> np.ndarray:
    acc = np.full(n_pts, lin.const, dtype=np.int64)
    for nm, coeff in lin.terms:
        if nm in env:
            v = env[nm]
        elif nm in reflected_map:
            v = _eval_expr_vec(
                reflected_map[nm],
                env,
                n_pts,
                ctx,
                reflected_map,
                rag_axis_map,
                tables,
                term_name,
                stmt_id,
            )
            v = _to_int64_safe(v)
        else:
            sc = ctx.get_scalar(nm)
            if not isinstance(sc, int) or isinstance(sc, bool):
                raise NeedConcreteFallback(f"non-int affine term {nm!r}")
            acc = _safe_add(acc, np.full(n_pts, coeff * sc, dtype=np.int64))
            continue
        if coeff == 1:
            acc = _safe_add(acc, v)
        elif coeff == -1:
            acc = _safe_add(acc, -v)
        else:
            acc = _safe_add(acc, _safe_mul(v, np.full(n_pts, coeff, dtype=np.int64)))
    return acc


def _eval_bound_vec(
    bound: _LoopAxisBound,
    env: Mapping[str, np.ndarray],
    n_pts: int,
    ctx: _CallContext,
    reflected_map: Mapping[str, Any],
    rag_axis_map: Mapping[str, str],
    tables: Mapping[str, np.ndarray],
    term_name: str,
    stmt_id: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return vectorized ``(lo_inclusive, hi_exclusive)`` arrays of length ``n_pts``."""
    lo_arr: np.ndarray | None = None
    for lin in bound.lowers:
        num = _eval_affine_vec(
            lin,
            env,
            n_pts,
            ctx,
            reflected_map,
            rag_axis_map,
            tables,
            term_name,
            stmt_id,
        )
        val = num if lin.denom == 1 else -np.floor_divide(-num, lin.denom)
        lo_arr = val if lo_arr is None else np.maximum(lo_arr, val)
    hi_inc_arr: np.ndarray | None = None
    for lin in bound.uppers:
        num = _eval_affine_vec(
            lin,
            env,
            n_pts,
            ctx,
            reflected_map,
            rag_axis_map,
            tables,
            term_name,
            stmt_id,
        )
        val = num if lin.denom == 1 else np.floor_divide(num, lin.denom)
        hi_inc_arr = val if hi_inc_arr is None else np.minimum(hi_inc_arr, val)
    assert lo_arr is not None and hi_inc_arr is not None
    hi_arr = _safe_add(hi_inc_arr, np.ones(n_pts, dtype=np.int64))
    for lin in bound.divisibility:
        num = _eval_affine_vec(
            lin,
            env,
            n_pts,
            ctx,
            reflected_map,
            rag_axis_map,
            tables,
            term_name,
            stmt_id,
        )
        bad = np.remainder(num, lin.denom) != 0
        if np.any(bad):
            hi_arr = np.where(bad, lo_arr, hi_arr)
    return _to_int64_safe(lo_arr), _to_int64_safe(hi_arr)


def _eval_expr_vec(
    expr: Any,
    env: Mapping[str, np.ndarray],
    n_pts: int,
    ctx: _CallContext,
    reflected_map: Mapping[str, Any],
    rag_axis_map: Mapping[str, str],
    tables: Mapping[str, np.ndarray],
    term_name: str,
    stmt_id: str,
) -> np.ndarray:
    """Evaluate a pure IR expression vectorized over ``n_pts`` active points."""
    et = _get_expr_types()
    Access = et["Access"]
    Abs = et["Abs"]
    Cast = et["Cast"]
    Extremum = et["Extremum"]
    ADD_TYPES = et["ADD"]
    BITWISE_AND_TYPES = et["BIT_AND"]
    BITWISE_NOT_TYPES = et["BIT_NOT"]
    BITWISE_OR_TYPES = et["BIT_OR"]
    BITWISE_XOR_TYPES = et["BIT_XOR"]
    CALL_TYPES = et["CALL"]
    COMPARISON_TYPES = et["CMP"]
    FLOORDIV_TYPES = et["FLOORDIV"]
    IF_TYPES = et["IF"]
    LEFT_SHIFT_TYPES = et["LSHIFT"]
    LOGICAL_AND_TYPES = et["LAND"]
    LOGICAL_NOT_TYPES = et["LNOT"]
    LOGICAL_OR_TYPES = et["LOR"]
    MAX_TYPES = et["MAX"]
    MIN_TYPES = et["MIN"]
    POWER_TYPES = et["POW"]
    PRODUCT_TYPES = et["PROD"]
    QUOTIENT_TYPES = et["QUOT"]
    REMAINDER_TYPES = et["REM"]
    RIGHT_SHIFT_TYPES = et["RSHIFT"]
    SUBSCRIPT_TYPES = et["SUB"]
    VAR_TYPES = et["VAR"]

    if isinstance(expr, (bool, np.bool_)):
        return np.full(n_pts, bool(expr), dtype=np.bool_)
    if isinstance(expr, (int, np.integer)):
        iv = int(expr)
        if abs(iv) > _SAFE_ADD_LIMIT:
            arr_o = np.empty(n_pts, dtype=object)
            arr_o[:] = iv
            return arr_o
        return np.full(n_pts, iv, dtype=np.int64)
    if isinstance(expr, (float, np.floating)):
        return np.full(n_pts, float(expr), dtype=np.float64)

    if isinstance(expr, VAR_TYPES):
        nm = expr.name
        if nm in env:
            return env[nm]
        if nm in reflected_map:
            return _eval_expr_vec(
                reflected_map[nm],
                env,
                n_pts,
                ctx,
                reflected_map,
                rag_axis_map,
                tables,
                term_name,
                stmt_id,
            )
        sc = ctx.get_scalar(nm)
        if isinstance(sc, bool):
            return np.full(n_pts, sc, dtype=np.bool_)
        if isinstance(sc, int):
            if abs(sc) > _SAFE_ADD_LIMIT:
                arr_o = np.empty(n_pts, dtype=object)
                arr_o[:] = sc
                return arr_o
            return np.full(n_pts, sc, dtype=np.int64)
        return np.full(n_pts, sc, dtype=np.float64)

    if isinstance(expr, (Access, SUBSCRIPT_TYPES)):
        if isinstance(expr, Access):
            arr_name = expr.array
            subs = tuple(expr.indices)
        else:
            agg = expr.aggregate
            if not isinstance(agg, VAR_TYPES):
                raise NeedConcreteFallback("non-variable subscript aggregate")
            arr_name = agg.name
            subs = expr.index if isinstance(expr.index, tuple) else (expr.index,)

        # Ragged axis row-length lookup: ``rm[j]`` -> ``row_lengths[j]``.
        if arr_name in rag_axis_map and len(subs) == 1:
            rl = ctx.get_row_lengths(rag_axis_map[arr_name], tables)
            j_idx = _to_int64_safe(
                _eval_expr_vec(
                    subs[0],
                    env,
                    n_pts,
                    ctx,
                    reflected_map,
                    rag_axis_map,
                    tables,
                    term_name,
                    stmt_id,
                )
            )
            if n_pts == 0:
                return np.empty(0, dtype=np.int64)
            _assert_axis_in_bounds(
                j_idx, int(rl.shape[0]), term_name, stmt_id, 0, arr_name
            )
            return rl[j_idx]

        arr, offs = ctx.get_array(arr_name, tables)
        sub_vals = [
            _to_int64_safe(
                _eval_expr_vec(
                    s,
                    env,
                    n_pts,
                    ctx,
                    reflected_map,
                    rag_axis_map,
                    tables,
                    term_name,
                    stmt_id,
                )
            )
            for s in subs
        ]
        if n_pts == 0:
            return np.empty(0, dtype=arr.dtype)
        if offs is not None:
            if len(sub_vals) != 2:
                raise NeedConcreteFallback(f"ragged rank mismatch on {arr_name!r}")
            n_rows = int(offs.shape[0]) - 1
            r_idx, c_idx = sub_vals
            _assert_axis_in_bounds(r_idx, n_rows, term_name, stmt_id, 0, arr_name)
            row_start = offs[r_idx]
            row_len = offs[r_idx + 1] - row_start
            _assert_vec_in_bounds(c_idx, row_len, term_name, stmt_id, 1, arr_name)
            flat = row_start + c_idx
            _assert_axis_in_bounds(
                flat, int(arr.shape[0]), term_name, stmt_id, 1, arr_name
            )
            return arr[flat]
        if len(sub_vals) != arr.ndim:
            raise NeedConcreteFallback(f"rank mismatch on {arr_name!r}")
        for ax, sv in enumerate(sub_vals):
            _assert_axis_in_bounds(
                sv, int(arr.shape[ax]), term_name, stmt_id, ax, arr_name
            )
        return arr[tuple(sub_vals)]

    if isinstance(expr, ADD_TYPES):
        vals = [
            _eval_expr_vec(
                c,
                env,
                n_pts,
                ctx,
                reflected_map,
                rag_axis_map,
                tables,
                term_name,
                stmt_id,
            )
            for c in expr.children
        ]
        acc = vals[0]
        for v in vals[1:]:
            acc = _safe_add(acc, v)
        return acc

    if isinstance(expr, PRODUCT_TYPES):
        vals = [
            _eval_expr_vec(
                c,
                env,
                n_pts,
                ctx,
                reflected_map,
                rag_axis_map,
                tables,
                term_name,
                stmt_id,
            )
            for c in expr.children
        ]
        acc = vals[0]
        for v in vals[1:]:
            acc = _safe_mul(acc, v)
        return acc

    if isinstance(expr, FLOORDIV_TYPES):
        num = _eval_expr_vec(
            expr.numerator,
            env,
            n_pts,
            ctx,
            reflected_map,
            rag_axis_map,
            tables,
            term_name,
            stmt_id,
        )
        den = _eval_expr_vec(
            expr.denominator,
            env,
            n_pts,
            ctx,
            reflected_map,
            rag_axis_map,
            tables,
            term_name,
            stmt_id,
        )
        if n_pts and np.any(den == 0):
            raise NeedConcreteFallback("floor division by zero")
        return np.floor_divide(num, den)

    if isinstance(expr, REMAINDER_TYPES):
        num = _eval_expr_vec(
            expr.numerator,
            env,
            n_pts,
            ctx,
            reflected_map,
            rag_axis_map,
            tables,
            term_name,
            stmt_id,
        )
        den = _eval_expr_vec(
            expr.denominator,
            env,
            n_pts,
            ctx,
            reflected_map,
            rag_axis_map,
            tables,
            term_name,
            stmt_id,
        )
        if n_pts and np.any(den == 0):
            raise NeedConcreteFallback("modulo by zero")
        return np.remainder(num, den)

    if isinstance(expr, QUOTIENT_TYPES):
        num = _eval_expr_vec(
            expr.numerator,
            env,
            n_pts,
            ctx,
            reflected_map,
            rag_axis_map,
            tables,
            term_name,
            stmt_id,
        )
        den = _eval_expr_vec(
            expr.denominator,
            env,
            n_pts,
            ctx,
            reflected_map,
            rag_axis_map,
            tables,
            term_name,
            stmt_id,
        )
        if n_pts and np.any(den == 0):
            raise NeedConcreteFallback("division by zero")
        return num / den

    if isinstance(expr, POWER_TYPES):
        base = _eval_expr_vec(
            expr.base,
            env,
            n_pts,
            ctx,
            reflected_map,
            rag_axis_map,
            tables,
            term_name,
            stmt_id,
        )
        exp = _eval_expr_vec(
            expr.exponent,
            env,
            n_pts,
            ctx,
            reflected_map,
            rag_axis_map,
            tables,
            term_name,
            stmt_id,
        )
        if n_pts == 0:
            return base
        if base.dtype.kind in "biu" and exp.dtype.kind in "biu":
            if int(exp.min()) < 0:
                return base.astype(np.float64) ** exp.astype(np.float64)
            bmax = max(abs(int(base.min())), abs(int(base.max())))
            emax = int(exp.max())
            if emax > 60 or (bmax > 1 and bmax ** min(emax, 60) > _SAFE_ADD_LIMIT):
                return base.astype(object) ** exp.astype(object)
            return np.power(
                base.astype(np.int64, copy=False), exp.astype(np.int64, copy=False)
            )
        return np.power(base, exp)

    if isinstance(expr, COMPARISON_TYPES):
        lhs = _eval_expr_vec(
            expr.left,
            env,
            n_pts,
            ctx,
            reflected_map,
            rag_axis_map,
            tables,
            term_name,
            stmt_id,
        )
        rhs = _eval_expr_vec(
            expr.right,
            env,
            n_pts,
            ctx,
            reflected_map,
            rag_axis_map,
            tables,
            term_name,
            stmt_id,
        )
        op = expr.operator
        if op == "==":
            return np.asarray(lhs == rhs, dtype=np.bool_)
        if op == "!=":
            return np.asarray(lhs != rhs, dtype=np.bool_)
        if op == "<":
            return np.asarray(lhs < rhs, dtype=np.bool_)
        if op == "<=":
            return np.asarray(lhs <= rhs, dtype=np.bool_)
        if op == ">":
            return np.asarray(lhs > rhs, dtype=np.bool_)
        if op == ">=":
            return np.asarray(lhs >= rhs, dtype=np.bool_)
        raise NeedConcreteFallback(f"unsupported comparison {op!r}")

    if isinstance(expr, LOGICAL_NOT_TYPES):
        inner = _eval_expr_vec(
            expr.child,
            env,
            n_pts,
            ctx,
            reflected_map,
            rag_axis_map,
            tables,
            term_name,
            stmt_id,
        )
        return np.logical_not(np.asarray(inner, dtype=np.bool_))

    if isinstance(expr, LOGICAL_AND_TYPES):
        # Short-circuit left-to-right: only evaluate later children on active points!
        res = np.ones(n_pts, dtype=np.bool_)
        active_idx = np.arange(n_pts, dtype=np.intp)
        for ch in expr.children:
            if active_idx.size == 0:
                break
            sub_env = {k: v[active_idx] for k, v in env.items()}
            ch_val = np.asarray(
                _eval_expr_vec(
                    ch,
                    sub_env,
                    int(active_idx.size),
                    ctx,
                    reflected_map,
                    rag_axis_map,
                    tables,
                    term_name,
                    stmt_id,
                ),
                dtype=np.bool_,
            )
            res[active_idx] = ch_val
            active_idx = active_idx[ch_val]
        return res

    if isinstance(expr, LOGICAL_OR_TYPES):
        # Short-circuit left-to-right: only evaluate later children where still False!
        res = np.zeros(n_pts, dtype=np.bool_)
        rem_idx = np.arange(n_pts, dtype=np.intp)
        for ch in expr.children:
            if rem_idx.size == 0:
                break
            sub_env = {k: v[rem_idx] for k, v in env.items()}
            ch_val = np.asarray(
                _eval_expr_vec(
                    ch,
                    sub_env,
                    int(rem_idx.size),
                    ctx,
                    reflected_map,
                    rag_axis_map,
                    tables,
                    term_name,
                    stmt_id,
                ),
                dtype=np.bool_,
            )
            res[rem_idx] = ch_val
            rem_idx = rem_idx[~ch_val]
        return res

    if isinstance(expr, IF_TYPES):
        cond = np.asarray(
            _eval_expr_vec(
                expr.condition,
                env,
                n_pts,
                ctx,
                reflected_map,
                rag_axis_map,
                tables,
                term_name,
                stmt_id,
            ),
            dtype=np.bool_,
        )
        t_idx = np.flatnonzero(cond)
        e_idx = np.flatnonzero(~cond)
        t_val = (
            _eval_expr_vec(
                expr.then,
                {k: v[t_idx] for k, v in env.items()},
                int(t_idx.size),
                ctx,
                reflected_map,
                rag_axis_map,
                tables,
                term_name,
                stmt_id,
            )
            if t_idx.size
            else None
        )
        e_val = (
            _eval_expr_vec(
                expr.else_,
                {k: v[e_idx] for k, v in env.items()},
                int(e_idx.size),
                ctx,
                reflected_map,
                rag_axis_map,
                tables,
                term_name,
                stmt_id,
            )
            if e_idx.size
            else None
        )
        if t_val is None and e_val is None:
            return np.empty(0, dtype=np.int64)
        if t_val is None:
            assert e_val is not None
            return e_val
        if e_val is None:
            return t_val
        out_dt = np.result_type(t_val.dtype, e_val.dtype)
        out = np.empty(n_pts, dtype=out_dt)
        out[t_idx] = t_val
        out[e_idx] = e_val
        return out

    if isinstance(expr, Abs):
        inner = _eval_expr_vec(
            expr.child,
            env,
            n_pts,
            ctx,
            reflected_map,
            rag_axis_map,
            tables,
            term_name,
            stmt_id,
        )
        return np.abs(inner)

    if isinstance(expr, (MIN_TYPES, MAX_TYPES, Extremum)):
        vals = [
            _eval_expr_vec(
                c,
                env,
                n_pts,
                ctx,
                reflected_map,
                rag_axis_map,
                tables,
                term_name,
                stmt_id,
            )
            for c in expr.children
        ]
        is_min = isinstance(expr, MIN_TYPES) or (
            isinstance(expr, Extremum) and getattr(expr, "kind", None) == "min"
        )
        fn = np.minimum if is_min else np.maximum
        acc = vals[0]
        for v in vals[1:]:
            acc = fn(acc, v)
        return acc

    if isinstance(expr, CALL_TYPES) and isinstance(expr.function, VAR_TYPES):
        fname = expr.function.name
        if fname == "cast" and len(expr.parameters) == 2:
            v0 = _eval_expr_vec(
                expr.parameters[0],
                env,
                n_pts,
                ctx,
                reflected_map,
                rag_axis_map,
                tables,
                term_name,
                stmt_id,
            )
            return eval_cast_call_vec(v0, expr.parameters[1], n_pts)
        vals = [
            _eval_expr_vec(
                p,
                env,
                n_pts,
                ctx,
                reflected_map,
                rag_axis_map,
                tables,
                term_name,
                stmt_id,
            )
            for p in expr.parameters
        ]
        if fname == "abs" and len(vals) == 1:
            return np.abs(vals[0])
        if fname == "min" and len(vals) >= 2:
            acc = vals[0]
            for v in vals[1:]:
                acc = np.minimum(acc, v)
            return acc
        if fname == "max" and len(vals) >= 2:
            acc = vals[0]
            for v in vals[1:]:
                acc = np.maximum(acc, v)
            return acc
        extra = eval_extra_call_vec(fname, vals, n_pts)
        if extra is not None:
            return extra
        raise NeedConcreteFallback(f"unsupported call {fname!r}")

    if isinstance(expr, Cast):
        inner = _eval_expr_vec(
            expr.operand,
            env,
            n_pts,
            ctx,
            reflected_map,
            rag_axis_map,
            tables,
            term_name,
            stmt_id,
        )
        dt = getattr(expr, "dtype", None)
        if isinstance(dt, np.dtype):
            return inner.astype(dt)
        raise NeedConcreteFallback("unsupported cast dtype")

    if isinstance(expr, BITWISE_NOT_TYPES):
        return np.bitwise_not(
            _to_int64_safe(
                _eval_expr_vec(
                    expr.child,
                    env,
                    n_pts,
                    ctx,
                    reflected_map,
                    rag_axis_map,
                    tables,
                    term_name,
                    stmt_id,
                )
            )
        )

    if isinstance(expr, (BITWISE_AND_TYPES, BITWISE_OR_TYPES, BITWISE_XOR_TYPES)):
        vals = [
            _to_int64_safe(
                _eval_expr_vec(
                    c,
                    env,
                    n_pts,
                    ctx,
                    reflected_map,
                    rag_axis_map,
                    tables,
                    term_name,
                    stmt_id,
                )
            )
            for c in expr.children
        ]
        op_fn = (
            np.bitwise_and
            if isinstance(expr, BITWISE_AND_TYPES)
            else (
                np.bitwise_or if isinstance(expr, BITWISE_OR_TYPES) else np.bitwise_xor
            )
        )
        acc = vals[0]
        for v in vals[1:]:
            acc = op_fn(acc, v)
        return acc

    if isinstance(expr, (LEFT_SHIFT_TYPES, RIGHT_SHIFT_TYPES)):
        lhs = _to_int64_safe(
            _eval_expr_vec(
                expr.shiftee,
                env,
                n_pts,
                ctx,
                reflected_map,
                rag_axis_map,
                tables,
                term_name,
                stmt_id,
            )
        )
        rhs = _to_int64_safe(
            _eval_expr_vec(
                expr.shift,
                env,
                n_pts,
                ctx,
                reflected_map,
                rag_axis_map,
                tables,
                term_name,
                stmt_id,
            )
        )
        if n_pts and (int(rhs.min()) < 0 or int(rhs.max()) >= 63):
            raise NeedConcreteFallback("shift out of int64 range")
        return (
            np.left_shift(lhs, rhs)
            if isinstance(expr, LEFT_SHIFT_TYPES)
            else np.right_shift(lhs, rhs)
        )

    raise NeedConcreteFallback(f"unsupported expr node {type(expr).__name__}")


def _assert_axis_in_bounds(
    vals: np.ndarray,
    bound: int,
    term_name: str,
    stmt_id: str,
    axis: int,
    array_name: str = "",
) -> None:
    if vals.size == 0:
        return
    arr_lbl = f"{array_name!r} " if array_name else ""
    if vals.dtype == object:
        for raw in vals.reshape(-1):
            v = int(raw)
            if v < 0 or v >= bound:
                raise IndexError(
                    f"{term_name}, {stmt_id}: {arr_lbl}index {v} is out of bounds "
                    f"for axis {axis} with size {bound}"
                )
        return
    mn = int(vals.min())
    mx = int(vals.max())
    if mn < 0 or mx >= bound:
        bad = mn if mn < 0 else mx
        raise IndexError(
            f"{term_name}, {stmt_id}: {arr_lbl}index {bad} is out of bounds "
            f"for axis {axis} with size {bound}"
        )


def _assert_vec_in_bounds(
    vals: np.ndarray,
    bounds: np.ndarray,
    term_name: str,
    stmt_id: str,
    axis: int,
    array_name: str = "",
) -> None:
    if vals.size == 0:
        return
    bad_mask = (vals < 0) | (vals >= bounds)
    if np.any(bad_mask):
        idx0 = int(np.flatnonzero(bad_mask)[0])
        arr_lbl = f"{array_name!r} " if array_name else ""
        raise IndexError(
            f"{term_name}, {stmt_id}: {arr_lbl}index {int(vals[idx0])} is out of "
            f"bounds for axis {axis} with size {int(bounds[idx0])}"
        )


def _expand_iname(
    env: dict[str, np.ndarray],
    n_pts: int,
    iname: str,
    lo: np.ndarray,
    hi: np.ndarray,
) -> tuple[dict[str, np.ndarray], int]:
    """Expand ``env`` across ``lo[p] <= iname < hi[p]`` for every active point ``p``."""
    counts = np.maximum(hi - lo, 0).astype(np.int64, copy=False)
    total = int(counts.sum())
    if total == 0:
        return {}, 0
    if n_pts == 1:
        v_arr = np.arange(int(lo[0]), int(hi[0]), dtype=np.int64)
        new_env = {k: np.repeat(v, total) for k, v in env.items()}
        new_env[iname] = v_arr
        return new_env, total

    nz = counts > 0
    if not np.all(nz):
        env = {k: v[nz] for k, v in env.items()}
        lo = lo[nz]
        counts = counts[nz]
    new_env = {k: np.repeat(v, counts) for k, v in env.items()}
    starts = np.repeat(lo, counts)
    # Offset within each group: arange(total) - repeat(cumsum(counts) - counts, counts)
    group_base = np.cumsum(counts) - counts
    offsets = np.arange(total, dtype=np.int64) - np.repeat(group_base, counts)
    new_env[iname] = starts + offsets
    return new_env, total


def _run_axis_check(
    term_name: str,
    chk: _VectorizedAxisCheck,
    ctx: _CallContext,
) -> None:
    tables = chk.tables_map
    reflected_map = chk.reflected_map
    rag_axis_map = chk.rag_axis_map

    # 1. Scalar non-emptiness checks (projected independent loops, e.g. b, ce).
    for sb in chk.scalar_nonempty:
        lo_s, hi_s = _eval_bound_scalar(sb, ctx)
        if lo_s >= hi_s:
            return

    # 2. Pure scalar parameter constraints from ISL domain.
    for lin, is_eq in chk.scalar_pcs:
        val = _eval_affine_scalar(lin, ctx)
        if is_eq:
            if val != 0:
                return
        elif val < 0:
            return

    tgt_offs: np.ndarray | None = None
    if chk.target_bound_expr is not None:
        tb_ex = chk.target_bound_expr
        if isinstance(tb_ex, int) and not isinstance(tb_ex, bool):
            tgt_bound = int(tb_ex)
        else:
            tb_arr = _eval_expr_vec(
                tb_ex,
                {},
                1,
                ctx,
                reflected_map,
                rag_axis_map,
                tables,
                term_name,
                chk.stmt_id,
            )
            tgt_bound = int(tb_arr[0])
    else:
        tgt_arr, tgt_offs = ctx.get_array(chk.target_array, tables)
        if chk.target_is_ragged:
            if tgt_offs is None:
                raise NeedConcreteFallback(
                    f"expected ragged target {chk.target_array!r}"
                )
        else:
            tgt_bound = int(tgt_arr.shape[chk.axis])

    if not chk.target_is_ragged:
        # 2a. O(1) static self-guarded / self-clamped proof fast-accept!
        if chk.static_proof is not None:
            def _eval_sc(ex: Any) -> int:
                if isinstance(ex, int) and not isinstance(ex, bool):
                    return int(ex)
                arr = _eval_expr_vec(
                    ex,
                    {},
                    1,
                    ctx,
                    reflected_map,
                    rag_axis_map,
                    tables,
                    term_name,
                    chk.stmt_id,
                )
                return int(arr[0])

            if check_static_proof(chk.static_proof, tgt_bound, _eval_sc):
                return

        # 2b. Sound unguarded superset fast-accept (affine bounds or direct slice).
        if chk.unguarded_fast is not None:
            if check_unguarded_fast(
                chk.unguarded_fast, tgt_bound, ctx, tables, _eval_bound_scalar
            ):
                return

        if chk.fallback_to_concrete:
            raise NeedConcreteFallback(
                f"static fast-accept did not prove {chk.target_array!r} axis {chk.axis}"
            )

        # O(1) fast-accept when base_expr is an integer constant and every folded
        # additive loop bound is scalar: if the full unconditional range already
        # lies in [0, tgt_bound), no guarded subset can ever be out of bounds.
        if (
            isinstance(chk.base_expr, int)
            and not isinstance(chk.base_expr, bool)
            and chk.folded_all_scalar
        ):
            mn_c = int(chk.base_expr)
            mx_c = int(chk.base_expr)
            nonempty_all = True
            for fa in chk.folded_adds:
                flo, fhi = _eval_bound_scalar(fa.bound, ctx)
                if flo >= fhi:
                    nonempty_all = False
                    break
                a1 = fa.coeff * flo
                a2 = fa.coeff * (fhi - 1)
                mn_c += min(a1, a2)
                mx_c += max(a1, a2)
            if not nonempty_all or (0 <= mn_c and mx_c < tgt_bound):
                return

    # 3. Ultra-fast zero-copy slice path for unguarded dense multi-D slices!
    if (
        chk.direct_slice is not None
        and not chk.deferred_pc_reqs
        and chk.folded_all_scalar
    ):
        ds = chk.direct_slice
        fold_lo_add = 0
        fold_hi_add = 0
        for fa in chk.folded_adds:
            flo, fhi = _eval_bound_scalar(fa.bound, ctx)
            if flo >= fhi:
                return
            a1 = fa.coeff * flo
            a2 = fa.coeff * (fhi - 1)
            fold_lo_add += min(a1, a2)
            fold_hi_add += max(a1, a2)

        idx_arr, idx_offs = ctx.get_array(ds.index_array, tables)
        if idx_offs is None and len(ds.sub_specs) == idx_arr.ndim:
            slices: list[int | slice] = []
            for ax_i, (kind, val) in enumerate(ds.sub_specs):
                dim_sz = int(idx_arr.shape[ax_i])
                if kind == "const":
                    if val < 0 or val >= dim_sz:
                        raise IndexError(
                            f"{term_name}, {chk.stmt_id}: {ds.index_array!r} "
                            f"index {val} is out of bounds for axis {ax_i} "
                            f"with size {dim_sz}"
                        )
                    slices.append(val)
                else:
                    alo, ahi = _eval_bound_scalar(chk.active_bounds[val], ctx)
                    if alo >= ahi:
                        return
                    if alo < 0 or ahi > dim_sz:
                        bad = alo if alo < 0 else ahi - 1
                        raise IndexError(
                            f"{term_name}, {chk.stmt_id}: {ds.index_array!r} "
                            f"index {bad} is out of bounds for axis {ax_i} "
                            f"with size {dim_sz}"
                        )
                    slices.append(slice(alo, ahi))
            sub = idx_arr[tuple(slices)]
            if sub.size == 0:
                return
            v_lo = int(sub.min())
            v_hi = int(sub.max())
            a = v_lo * ds.scale + ds.const_offset
            b = v_hi * ds.scale + ds.const_offset
            mn = (a if a <= b else b) + fold_lo_add
            mx = (b if a <= b else a) + fold_hi_add
            if mn < 0 or mx >= tgt_bound:
                bad = mn if mn < 0 else mx
                raise IndexError(
                    f"{term_name}, {chk.stmt_id}: {chk.target_array!r} "
                    f"index {bad} is out of bounds for axis {chk.axis} "
                    f"with size {tgt_bound}"
                )
            return

    # 4. General chunked vectorized NumPy path over active_bounds!
    bound_guard_reqs = chk.guard_reqs
    pc_reqs = chk.deferred_pc_reqs
    extra_ne_reqs = chk.extra_ne_reqs

    def _process_chunk(
        init_env: dict[str, np.ndarray],
        init_n: int,
        start_depth: int,
    ) -> None:
        env = init_env
        n_pts = init_n
        bound_so_far: set[str] = set(env)
        used_guards: list[bool] = [False] * len(bound_guard_reqs)
        used_pcs: list[bool] = [False] * len(pc_reqs)
        used_extra: list[bool] = [False] * len(extra_ne_reqs)

        def _apply_ready_filters() -> bool:
            nonlocal env, n_pts
            # Parameter constraints ready now:
            for pi, (lin, is_eq, reqs) in enumerate(pc_reqs):
                if used_pcs[pi] or not reqs.issubset(bound_so_far):
                    continue
                used_pcs[pi] = True
                vals = _eval_affine_vec(
                    lin,
                    env,
                    n_pts,
                    ctx,
                    reflected_map,
                    rag_axis_map,
                    tables,
                    term_name,
                    chk.stmt_id,
                )
                mask = (vals == 0) if is_eq else (vals >= 0)
                if not np.all(mask):
                    env = {k: v[mask] for k, v in env.items()}
                    n_pts = int(mask.sum())
                    if n_pts == 0:
                        return False
            # Extra projected non-emptiness checks ready now:
            for ei, (eb, reqs) in enumerate(extra_ne_reqs):
                if used_extra[ei] or not reqs.issubset(bound_so_far):
                    continue
                used_extra[ei] = True
                elo, ehi = _eval_bound_vec(
                    eb,
                    env,
                    n_pts,
                    ctx,
                    reflected_map,
                    rag_axis_map,
                    tables,
                    term_name,
                    chk.stmt_id,
                )
                mask = elo < ehi
                if not np.all(mask):
                    env = {k: v[mask] for k, v in env.items()}
                    n_pts = int(mask.sum())
                    if n_pts == 0:
                        return False
            # Guards in strict left-to-right order (preserving short-circuit!):
            for gi, (g, reqs) in enumerate(bound_guard_reqs):
                if used_guards[gi]:
                    continue
                if not reqs.issubset(bound_so_far):
                    break  # Preserve strict left-to-right short-circuit order!
                used_guards[gi] = True
                mask = np.asarray(
                    _eval_expr_vec(
                        g,
                        env,
                        n_pts,
                        ctx,
                        reflected_map,
                        rag_axis_map,
                        tables,
                        term_name,
                        chk.stmt_id,
                    ),
                    dtype=np.bool_,
                )
                if not np.all(mask):
                    env = {k: v[mask] for k, v in env.items()}
                    n_pts = int(mask.sum())
                    if n_pts == 0:
                        return False
            return True

        if not _apply_ready_filters():
            return

        for depth in range(start_depth, len(chk.active_bounds)):
            ab = chk.active_bounds[depth]
            lo, hi = _eval_bound_vec(
                ab,
                env,
                n_pts,
                ctx,
                reflected_map,
                rag_axis_map,
                tables,
                term_name,
                chk.stmt_id,
            )
            env, n_pts = _expand_iname(env, n_pts, ab.iname, lo, hi)
            if n_pts == 0:
                return
            bound_so_far.add(ab.iname)
            if not _apply_ready_filters():
                return

        if n_pts == 0:
            return

        # Folded additive bounds: filter out points where any folded loop is empty!
        lo_add: np.ndarray | None = None
        hi_add: np.ndarray | None = None
        for fa in chk.folded_adds:
            flo, fhi = _eval_bound_vec(
                fa.bound,
                env,
                n_pts,
                ctx,
                reflected_map,
                rag_axis_map,
                tables,
                term_name,
                chk.stmt_id,
            )
            mask = flo < fhi
            if not np.all(mask):
                env = {k: v[mask] for k, v in env.items()}
                flo = flo[mask]
                fhi = fhi[mask]
                if lo_add is not None:
                    lo_add = lo_add[mask]
                if hi_add is not None:
                    hi_add = hi_add[mask]
                n_pts = int(mask.sum())
                if n_pts == 0:
                    return
            fhi_inc = _safe_add(fhi, np.full(n_pts, -1, dtype=np.int64))
            c_arr = np.full(n_pts, fa.coeff, dtype=np.int64)
            t1 = _safe_mul(flo, c_arr)
            t2 = _safe_mul(fhi_inc, c_arr)
            f_min = np.minimum(t1, t2)
            f_max = np.maximum(t1, t2)
            lo_add = f_min if lo_add is None else _safe_add(lo_add, f_min)
            hi_add = f_max if hi_add is None else _safe_add(hi_add, f_max)

        if chk.target_is_ragged:
            assert tgt_offs is not None
            row_ex, col_ex = chk.base_expr
            r_vals = _to_int64_safe(
                _eval_expr_vec(
                    row_ex,
                    env,
                    n_pts,
                    ctx,
                    reflected_map,
                    rag_axis_map,
                    tables,
                    term_name,
                    chk.stmt_id,
                )
            )
            c_vals = _to_int64_safe(
                _eval_expr_vec(
                    col_ex,
                    env,
                    n_pts,
                    ctx,
                    reflected_map,
                    rag_axis_map,
                    tables,
                    term_name,
                    chk.stmt_id,
                )
            )
            n_rows = int(tgt_offs.shape[0]) - 1
            _assert_axis_in_bounds(
                r_vals, n_rows, term_name, chk.stmt_id, 0, chk.target_array
            )
            row_lens = tgt_offs[r_vals + 1] - tgt_offs[r_vals]
            _assert_vec_in_bounds(
                c_vals, row_lens, term_name, chk.stmt_id, 1, chk.target_array
            )
            return

        base_vals = _to_int64_safe(
            _eval_expr_vec(
                chk.base_expr,
                env,
                n_pts,
                ctx,
                reflected_map,
                rag_axis_map,
                tables,
                term_name,
                chk.stmt_id,
            )
        )
        lo_vals = base_vals if lo_add is None else _safe_add(base_vals, lo_add)
        hi_vals = base_vals if hi_add is None else _safe_add(base_vals, hi_add)
        _assert_axis_in_bounds(
            lo_vals, tgt_bound, term_name, chk.stmt_id, chk.axis, chk.target_array
        )
        if hi_vals is not lo_vals:
            _assert_axis_in_bounds(
                hi_vals, tgt_bound, term_name, chk.stmt_id, chk.axis, chk.target_array
            )

    if not chk.active_bounds:
        _process_chunk({}, 1, 0)
        return

    # Chunk the outermost active iname when there are >= 2 active inames so
    # peak memory stays bounded even on large multi-D domains.
    if chk.outer_chunkable:
        outer_b = chk.active_bounds[0]
        olo, ohi = _eval_bound_scalar(outer_b, ctx)
        if olo >= ohi:
            return
        # Estimate inner fanout conservatively to pick chunk stride.
        inner_est = 1
        for ib in chk.inner_scalar_bounds:
            if ib is not None:
                ilo, ihi = _eval_bound_scalar(ib, ctx)
                if ilo >= ihi:
                    return
                inner_est *= max(1, ihi - ilo)
            else:
                inner_est *= 64
        chunk_sz = max(1, _CHUNK_TARGET_POINTS // max(1, inner_est))
        if ohi - olo > chunk_sz:
            pos = olo
            while pos < ohi:
                end = min(pos + chunk_sz, ohi)
                v_chunk = np.arange(pos, end, dtype=np.int64)
                _process_chunk({outer_b.iname: v_chunk}, int(v_chunk.size), 1)
                pos = end
            return

    _process_chunk({}, 1, 0)
