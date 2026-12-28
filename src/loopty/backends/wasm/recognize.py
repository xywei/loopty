"""Structured Loopty IR (Term) recognition for WebAssembly SIMD128 lowerings.

Recognizes dense GELU, tanh, per-row int8 quantization, LayerNorm+quantization,
and int8-embedding+LayerNorm+quantization kernels directly from the Loopty
:class:`~loopty.ir.term.Term` before C code is emitted (#921).

Because recognition operates on the structured AST (normalizing commutative
``+``, ``*``, ``fmax``, ``fmin``, stripping harmless casts / zero-adds, and
resolving simple ``let`` bindings), harmless changes in operand order, cast
syntax, or Loopy's emitted C formatting never silently regress a kernel to
scalar code.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "WasmLoweringMatch",
    "emit_recognized_wasm_body",
    "recognize_wasm_lowering",
    "replace_c_function_body",
]

# GELU tanh-approximation constants: sqrt(2/pi) and 0.044715.
_GELU_SQRT_2_OVER_PI = 0.7978845608
_GELU_CUBIC_COEFF = 0.044715


@dataclass(frozen=True)
class WasmLoweringMatch:
    """Structured IR match for a specialized WebAssembly SIMD128 kernel lowering."""

    kind: str
    helper: str
    bindings: tuple[tuple[str, Any], ...] = ()

    @property
    def binding_map(self) -> dict[str, Any]:
        return dict(self.bindings)


# ---------------------------------------------------------------------------
# AST normalization & algebraic pattern helpers
# ---------------------------------------------------------------------------


def _as_float(node: Any) -> float | None:
    if isinstance(node, bool):
        return None
    if isinstance(node, int | float | np.integer | np.floating):
        val = float(node)
        return val if math.isfinite(val) else None
    return None


def _is_close(
    node: Any, target: float, *, rtol: float = 1e-4, atol: float = 1e-7
) -> bool:
    val = _as_float(node)
    return val is not None and math.isclose(val, target, rel_tol=rtol, abs_tol=atol)


def _is_zero(node: Any) -> bool:
    val = _as_float(node)
    return val is not None and val == 0.0


def _is_one(node: Any) -> bool:
    val = _as_float(node)
    return val is not None and val == 1.0


def _var_name(node: Any) -> str | None:
    from loopty.ir.expr import VAR_TYPES

    return node.name if isinstance(node, VAR_TYPES) else None


def _call_name(node: Any) -> str | None:
    from loopty.ir.expr import (
        CALL_TYPES,
        VAR_TYPES,
    )

    if not isinstance(node, CALL_TYPES):
        return None
    fn = node.function
    return fn.name if isinstance(fn, VAR_TYPES) else None


def _unwrap_cast(node: Any) -> Any:
    """Strip harmless casts, ``0 + expr``, and ``1 * expr`` wrappers."""
    from loopty.ir.expr import (
        ADD_TYPES,
        PRODUCT_TYPES,
    )

    while True:
        cname = _call_name(node)
        if cname == "cast" and len(node.parameters) >= 1:
            node = node.parameters[0]
            continue
        if isinstance(node, ADD_TYPES):
            non_zero = [c for c in node.children if not _is_zero(c)]
            if len(non_zero) == 1 and len(non_zero) < len(node.children):
                node = non_zero[0]
                continue
        if isinstance(node, PRODUCT_TYPES):
            non_one = [c for c in node.children if not _is_one(c)]
            if len(non_one) == 1 and len(non_one) < len(node.children):
                node = non_one[0]
                continue
        return node


def _flatten_sum(node: Any) -> list[Any]:
    from loopty.ir.expr import ADD_TYPES
    from loopty.ir.term import Difference

    node = _unwrap_cast(node)
    if isinstance(node, ADD_TYPES) and not isinstance(node, Difference):
        out: list[Any] = []
        for child in node.children:
            out.extend(_flatten_sum(child))
        return out
    return [node]


def _flatten_prod(node: Any) -> list[Any]:
    from loopty.ir.expr import PRODUCT_TYPES

    node = _unwrap_cast(node)
    if isinstance(node, PRODUCT_TYPES):
        out: list[Any] = []
        for child in node.children:
            out.extend(_flatten_prod(child))
        return out
    return [node]


def _subscript_parts(node: Any) -> tuple[str, tuple[Any, ...]] | None:
    from loopty.ir.expr import SUBSCRIPT_TYPES

    node = _unwrap_cast(node)
    if not isinstance(node, SUBSCRIPT_TYPES):
        return None
    arr = _var_name(node.aggregate)
    if arr is None:
        return None
    idx = node.index
    return arr, idx if isinstance(idx, tuple) else (idx,)


def _is_sub_2d(node: Any, arr: str, row_var: str, col_var: str) -> bool:
    parts = _subscript_parts(node)
    if parts is None or parts[0] != arr or len(parts[1]) != 2:
        return False
    return _var_name(parts[1][0]) == row_var and _var_name(parts[1][1]) == col_var


def _is_sub_1d(node: Any, arr: str, idx_var: str) -> bool:
    parts = _subscript_parts(node)
    if parts is None or parts[0] != arr or len(parts[1]) != 1:
        return False
    return _var_name(parts[1][0]) == idx_var


def _is_neg_of(node: Any, target: Any) -> bool:
    """Return True if ``node`` is ``-target`` (i.e. ``-1 * target`` or unary neg)."""
    import pymbolic.primitives as prim

    from loopty.ir.expr import PRODUCT_TYPES

    node = _unwrap_cast(node)
    target = _unwrap_cast(target)
    if isinstance(node, PRODUCT_TYPES):
        factors = _flatten_prod(node)
        neg_ones = [i for i, f in enumerate(factors) if _is_close(f, -1.0)]
        if len(neg_ones) == 1:
            rest = [f for i, f in enumerate(factors) if i != neg_ones[0]]
            rem = rest[0] if len(rest) == 1 else prim.Product(tuple(rest))
            return _same_expr(rem, target)
    return False


def _same_expr(a: Any, b: Any) -> bool:
    """Structural equality up to cast stripping and commutative Sum/Product."""
    from lanky.terms import Abs, Elementary

    from loopty.ir.expr import (
        ADD_TYPES,
        CALL_TYPES,
        POWER_TYPES,
        PRODUCT_TYPES,
        QUOTIENT_TYPES,
        SUBSCRIPT_TYPES,
    )

    a, b = _unwrap_cast(a), _unwrap_cast(b)
    if a is b:
        return True
    fa, fb = _as_float(a), _as_float(b)
    if fa is not None and fb is not None:
        return math.isclose(fa, fb, rel_tol=1e-6, abs_tol=1e-12)
    va, vb = _var_name(a), _var_name(b)
    if va is not None or vb is not None:
        return va is not None and va == vb
    if isinstance(a, str) and isinstance(b, str):
        return a == b
    if isinstance(a, Abs) and isinstance(b, Abs):
        return _same_expr(a.operand, b.operand)
    if isinstance(a, Elementary) and isinstance(b, Elementary):
        return a.function == b.function and _same_expr(a.argument, b.argument)
    if isinstance(a, SUBSCRIPT_TYPES) and isinstance(b, SUBSCRIPT_TYPES):
        pa, pb = _subscript_parts(a), _subscript_parts(b)
        return (
            pa is not None
            and pb is not None
            and pa[0] == pb[0]
            and len(pa[1]) == len(pb[1])
            and all(_same_expr(x, y) for x, y in zip(pa[1], pb[1], strict=True))
        )
    if isinstance(a, CALL_TYPES) and isinstance(b, CALL_TYPES):
        return (
            _call_name(a) == _call_name(b)
            and len(a.parameters) == len(b.parameters)
            and all(
                _same_expr(x, y)
                for x, y in zip(a.parameters, b.parameters, strict=True)
            )
        )
    if isinstance(a, QUOTIENT_TYPES) and isinstance(b, QUOTIENT_TYPES):
        return _same_expr(a.numerator, b.numerator) and _same_expr(
            a.denominator, b.denominator
        )
    if isinstance(a, POWER_TYPES) and isinstance(b, POWER_TYPES):
        return _same_expr(a.base, b.base) and _same_expr(a.exponent, b.exponent)
    from loopty.ir.term import Difference

    if isinstance(a, Difference) and isinstance(b, Difference):
        da, db = _match_diff(a), _match_diff(b)
        return (
            da is not None
            and db is not None
            and _same_expr(da[0], db[0])
            and _same_expr(da[1], db[1])
        )
    if (
        isinstance(a, ADD_TYPES)
        and isinstance(b, ADD_TYPES)
        and not isinstance(a, Difference)
        and not isinstance(b, Difference)
    ):
        ca = _flatten_sum(a)
        cb = _flatten_sum(b)
        if len(ca) != len(cb):
            return False
        used = [False] * len(cb)
        for item in ca:
            matched = False
            for j, cand in enumerate(cb):
                if not used[j] and _same_expr(item, cand):
                    used[j] = True
                    matched = True
                    break
            if not matched:
                return False
        return True
    if isinstance(a, PRODUCT_TYPES) and isinstance(b, PRODUCT_TYPES):
        ca = _flatten_prod(a)
        cb = _flatten_prod(b)
        if len(ca) != len(cb):
            return False
        used = [False] * len(cb)
        for item in ca:
            matched = False
            for j, cand in enumerate(cb):
                if not used[j] and _same_expr(item, cand):
                    used[j] = True
                    matched = True
                    break
            if not matched:
                return False
        return True
    return False


def _match_diff(node: Any) -> tuple[Any, Any] | None:
    """Match ``a - b`` (either ``Difference((a, -b))`` or ``Sum((a, -b))``)."""
    import pymbolic.primitives as prim

    from loopty.ir.expr import (
        ADD_TYPES,
        PRODUCT_TYPES,
    )
    from loopty.ir.term import Difference

    node = _unwrap_cast(node)
    if isinstance(node, Difference) and len(node.children) == 2:
        lhs, rhs = node.children
        rhs_u = _unwrap_cast(rhs)
        if isinstance(rhs_u, PRODUCT_TYPES):
            factors = _flatten_prod(rhs_u)
            neg_idx = next(
                (i for i, f in enumerate(factors) if _is_close(f, -1.0)), None
            )
            if neg_idx is not None:
                rest = [f for i, f in enumerate(factors) if i != neg_idx]
                pos_rhs = rest[0] if len(rest) == 1 else prim.Product(tuple(rest))
                return _unwrap_cast(lhs), _unwrap_cast(pos_rhs)
    if isinstance(node, ADD_TYPES):
        terms = _flatten_sum(node)
        if len(terms) == 2:
            for i in (0, 1):
                other = terms[1 - i]
                t_u = _unwrap_cast(terms[i])
                if isinstance(t_u, PRODUCT_TYPES):
                    factors = _flatten_prod(t_u)
                    neg_idx = next(
                        (k for k, f in enumerate(factors) if _is_close(f, -1.0)), None
                    )
                    if neg_idx is not None:
                        rest = [f for k, f in enumerate(factors) if k != neg_idx]
                        pos_rhs = (
                            rest[0] if len(rest) == 1 else prim.Product(tuple(rest))
                        )
                        return _unwrap_cast(other), _unwrap_cast(pos_rhs)
    return None


def _match_abs(node: Any) -> Any | None:
    """Match ``abs(v)``, ``fabs(v)``, ``fmax(v, -v)``, or ``v if v >= 0 else -v``."""
    from lanky.terms import Abs

    from loopty.ir.expr import (
        COMPARISON_TYPES,
        IF_TYPES,
    )

    node = _unwrap_cast(node)
    if isinstance(node, Abs):
        return _unwrap_cast(node.operand)
    cname = _call_name(node)
    if cname in ("abs", "fabs", "fabsf") and len(node.parameters) == 1:
        return _unwrap_cast(node.parameters[0])
    if cname in ("fmax", "max") and len(node.parameters) == 2:
        a, b = node.parameters
        if _is_neg_of(b, a):
            return _unwrap_cast(a)
        if _is_neg_of(a, b):
            return _unwrap_cast(b)
    if isinstance(node, IF_TYPES) and isinstance(node.condition, COMPARISON_TYPES):
        cmp = node.condition
        left, op, right = cmp.left, cmp.operator, cmp.right
        if op in (">=", ">") and _is_zero(right):
            if _same_expr(node.then, left) and _is_neg_of(node.else_, left):
                return _unwrap_cast(left)
        if op in ("<=", "<") and _is_zero(right):
            if _is_neg_of(node.then, left) and _same_expr(node.else_, left):
                return _unwrap_cast(left)
    return None


def _match_cube(node: Any, v: Any) -> bool:
    """Match ``v * v * v``, ``v ** 3``, or ``pow(v, 3)``."""
    from loopty.ir.expr import POWER_TYPES

    node = _unwrap_cast(node)
    if isinstance(node, POWER_TYPES):
        return _same_expr(node.base, v) and _is_close(node.exponent, 3.0)
    if _call_name(node) in ("pow", "powf") and len(node.parameters) == 2:
        return _same_expr(node.parameters[0], v) and _is_close(node.parameters[1], 3.0)
    factors = _flatten_prod(node)
    return len(factors) == 3 and all(_same_expr(f, v) for f in factors)


def _match_gelu_expr(node: Any) -> Any | None:
    """Match ``0.5 * v * (1.0 + tanh(sqrt(2/pi) * (v + 0.044715 * v^3)))``.

    Returns the inner operand ``v`` regardless of multiplicative/additive order
    or harmless cast wrappers, or ``None`` if ``node`` is not tanh-GELU.
    """
    import pymbolic.primitives as prim

    factors = _flatten_prod(node)
    if len(factors) < 3:
        return None
    half_idx = next((i for i, f in enumerate(factors) if _is_close(f, 0.5)), None)
    if half_idx is None:
        return None
    rest = [f for i, f in enumerate(factors) if i != half_idx]
    if len(rest) != 2:
        return None

    for i in (0, 1):
        v = _unwrap_cast(rest[i])
        one_plus_tanh = rest[1 - i]
        add_terms = _flatten_sum(one_plus_tanh)
        if len(add_terms) != 2:
            continue
        one_idx = next((k for k, t in enumerate(add_terms) if _is_one(t)), None)
        if one_idx is None:
            continue
        tanh_node = _unwrap_cast(add_terms[1 - one_idx])
        if _call_name(tanh_node) != "tanh" or len(tanh_node.parameters) != 1:
            continue
        inner = tanh_node.parameters[0]
        inner_factors = _flatten_prod(inner)
        if len(inner_factors) < 2:
            continue
        c1_idx = next(
            (
                k
                for k, f in enumerate(inner_factors)
                if _is_close(f, _GELU_SQRT_2_OVER_PI, rtol=1e-4)
            ),
            None,
        )
        if c1_idx is None:
            continue
        poly_parts = [f for k, f in enumerate(inner_factors) if k != c1_idx]
        poly = (
            poly_parts[0] if len(poly_parts) == 1 else prim.Product(tuple(poly_parts))
        )
        poly_terms = _flatten_sum(poly)
        if len(poly_terms) != 2:
            continue
        v_idx = next((k for k, t in enumerate(poly_terms) if _same_expr(t, v)), None)
        if v_idx is None:
            continue
        cubic = poly_terms[1 - v_idx]
        cubic_factors = _flatten_prod(cubic)
        c2_idx = next(
            (
                k
                for k, f in enumerate(cubic_factors)
                if _is_close(f, _GELU_CUBIC_COEFF, rtol=1e-3)
            ),
            None,
        )
        if c2_idx is None:
            continue
        v3_parts = [f for k, f in enumerate(cubic_factors) if k != c2_idx]
        v3 = v3_parts[0] if len(v3_parts) == 1 else prim.Product(tuple(v3_parts))
        if _match_cube(v3, v):
            return v
    return None


def _match_clamp_127(node: Any) -> Any | None:
    """Match ``clamp(u, -127.0, 127.0)`` via nested ``fmin``/``fmax`` in any order."""
    node = _unwrap_cast(node)
    cname = _call_name(node)
    if cname not in ("fmin", "fmax", "min", "max") or len(node.parameters) != 2:
        return None
    a, b = node.parameters
    if cname in ("fmin", "min"):
        if _is_close(b, 127.0):
            inner = a
        elif _is_close(a, 127.0):
            inner = b
        else:
            return None
        inner = _unwrap_cast(inner)
        if _call_name(inner) not in ("fmax", "max") or len(inner.parameters) != 2:
            return None
        ia, ib = inner.parameters
        if _is_close(ib, -127.0):
            return _unwrap_cast(ia)
        if _is_close(ia, -127.0):
            return _unwrap_cast(ib)
        return None
    # Outer fmax(..., -127.0) wrapping fmin(..., 127.0)
    if _is_close(b, -127.0):
        inner = a
    elif _is_close(a, -127.0):
        inner = b
    else:
        return None
    inner = _unwrap_cast(inner)
    if _call_name(inner) not in ("fmin", "min") or len(inner.parameters) != 2:
        return None
    ia, ib = inner.parameters
    if _is_close(ib, 127.0):
        return _unwrap_cast(ia)
    if _is_close(ia, 127.0):
        return _unwrap_cast(ib)
    return None


# ---------------------------------------------------------------------------
# Dense-domain & array-shape checks
# ---------------------------------------------------------------------------


def _is_dense_term(term: Any) -> bool:
    """Return True if every array and statement of ``term`` is dense and unguarded."""
    if getattr(term, "calls", ()) or getattr(term, "checks", ()):
        return False
    for stmt in term.stmts:
        if (
            getattr(stmt, "guard", None) is not None
            or bool(getattr(stmt, "path", None))
            or bool(getattr(stmt, "unnarrowed", None))
        ):
            return False
    for _name, arr_type in term.array_types.items():
        if getattr(arr_type, "domain", None) is not None:
            return False
        if any(getattr(arr_type, "ragged", ())):
            return False
    return True


def _dim_str(axis: Any) -> str | None:
    if isinstance(axis, int) and not isinstance(axis, bool):
        return str(axis)
    name = _var_name(axis)
    return name


def _arr_shape_2d(
    term: Any, name: str, expected_dtype: type[np.generic]
) -> tuple[str, str] | None:
    arr = term.array_types.get(name)
    if arr is None or arr.domain is not None or len(arr.axes) != 2:
        return None
    if getattr(arr, "dtype", None) != expected_dtype:
        return None
    d0, d1 = _dim_str(arr.axes[0]), _dim_str(arr.axes[1])
    return (d0, d1) if d0 is not None and d1 is not None else None


def _arr_shape_1d(term: Any, name: str, expected_dtype: type[np.generic]) -> str | None:
    arr = term.array_types.get(name)
    if arr is None or arr.domain is not None or len(arr.axes) != 1:
        return None
    if getattr(arr, "dtype", None) != expected_dtype:
        return None
    return _dim_str(arr.axes[0])


def _is_scalar_f32(term: Any, name: str) -> bool:
    params = dict(term.params)
    return params.get(name) == np.float32


def _match_quant_tail(
    term: Any,
    stmts: Sequence[Any],
    *,
    nt: str,
    dim: str,
    src_mode: str,
    src_arr: str,
    amax_arr: str | None = None,
    amax_stmt_already_done: bool = False,
) -> dict[str, Any] | None:
    """Match the trailing symmetric int8 quantization statements of a kernel.

    Supports both loop-accumulated ``amax[p]`` and inline ``reduce_max(...)``,
    optional ``inv_s[p]`` temporary, and both ``src_mode == 'array'`` (quantizing
    ``src_arr[p, j]``) and ``src_mode == 'gelu'`` (quantizing ``gelu(src_arr[p, j])``).
    """
    from loopty.ir.term import Reduction

    idx = 0
    n = len(stmts)
    if idx >= n:
        return None

    # 1. Determine amax expression / statement(s)
    inline_amax_expr: Any | None = None
    if not amax_stmt_already_done:
        s0 = stmts[idx]
        # Pattern A: amax[p] = 0.0; for j: amax[p] = fmax(amax[p], abs(src[p, j]))
        if (
            len(s0.inames) == 1
            and len(s0.assignee.indices) == 1
            and _var_name(s0.assignee.indices[0]) == s0.inames[0]
            and _is_zero(s0.expr)
            and idx + 1 < n
        ):
            amax_name = s0.assignee.array
            if _arr_shape_1d(term, amax_name, np.float32) != nt:
                return None
            s1 = stmts[idx + 1]
            if len(s1.inames) != 2 or s1.assignee.array != amax_name:
                return None
            p1, j1 = s1.inames
            if len(s1.assignee.indices) != 1 or _var_name(s1.assignee.indices[0]) != p1:
                return None
            if (
                _call_name(s1.expr) not in ("fmax", "max")
                or len(s1.expr.parameters) != 2
            ):
                return None
            a, b = s1.expr.parameters
            if _is_sub_1d(a, amax_name, p1):
                abs_inner = _match_abs(b)
            elif _is_sub_1d(b, amax_name, p1):
                abs_inner = _match_abs(a)
            else:
                return None
            if abs_inner is None:
                return None
            if src_mode == "array":
                if not _is_sub_2d(abs_inner, src_arr, p1, j1):
                    return None
            else:
                v = _match_gelu_expr(abs_inner)
                if v is None or not _is_sub_2d(v, src_arr, p1, j1):
                    return None
            amax_arr = amax_name
            idx += 2
        else:
            # Pattern B: inline reduce_max(abs(...)) inside x_scale[p] statement
            inline_amax_expr = True

    if idx >= n:
        return None

    # 2. x_scale[p] = fmax(amax / 127.0, 1e-30)
    s_scale = stmts[idx]
    if len(s_scale.inames) != 1 or len(s_scale.assignee.indices) != 1:
        return None
    p_sc = s_scale.inames[0]
    if _var_name(s_scale.assignee.indices[0]) != p_sc:
        return None
    x_scale = s_scale.assignee.array
    if _arr_shape_1d(term, x_scale, np.float32) != nt:
        return None
    if (
        _call_name(s_scale.expr) not in ("fmax", "max")
        or len(s_scale.expr.parameters) != 2
    ):
        return None
    sa, sb = s_scale.expr.parameters
    if _is_close(sb, 1e-30, rtol=1e-3, atol=0.0):
        div_expr = sa
    elif _is_close(sa, 1e-30, rtol=1e-3, atol=0.0):
        div_expr = sb
    else:
        return None
    import pymbolic.primitives as prim

    from loopty.ir.expr import QUOTIENT_TYPES

    div_expr = _unwrap_cast(div_expr)
    if isinstance(div_expr, QUOTIENT_TYPES) and _is_close(div_expr.denominator, 127.0):
        amax_val = _unwrap_cast(div_expr.numerator)
    else:
        return None

    if amax_arr is not None:
        if not _is_sub_1d(amax_val, amax_arr, p_sc):
            return None
    elif inline_amax_expr:
        if (
            not isinstance(amax_val, Reduction)
            or amax_val.op != "max"
            or len(amax_val.inames) != 1
        ):
            return None
        j_red = amax_val.inames[0]
        abs_inner = _match_abs(amax_val.body)
        if abs_inner is None:
            return None
        if src_mode == "array":
            if not _is_sub_2d(abs_inner, src_arr, p_sc, j_red):
                return None
        else:
            v = _match_gelu_expr(abs_inner)
            if v is None or not _is_sub_2d(v, src_arr, p_sc, j_red):
                return None
    else:
        return None
    idx += 1

    # 3. Optional inv_s[p] = 1.0 / x_scale[p]
    inv_s_arr: str | None = None
    if idx < n:
        s_inv = stmts[idx]
        if (
            len(s_inv.inames) == 1
            and len(s_inv.assignee.indices) == 1
            and _var_name(s_inv.assignee.indices[0]) == s_inv.inames[0]
            and isinstance(_unwrap_cast(s_inv.expr), QUOTIENT_TYPES)
        ):
            q = _unwrap_cast(s_inv.expr)
            if _is_one(q.numerator) and _is_sub_1d(
                q.denominator, x_scale, s_inv.inames[0]
            ):
                if _arr_shape_1d(term, s_inv.assignee.array, np.float32) == nt:
                    inv_s_arr = s_inv.assignee.array
                    idx += 1

    if idx + 1 >= n:
        return None

    # 4. x_q[p, j] = cast(rint(clamp(src * inv_s[p], -127.0, 127.0)), int8)
    s_q = stmts[idx]
    if len(s_q.inames) != 2 or len(s_q.assignee.indices) != 2:
        return None
    p_q, j_q = s_q.inames
    if (
        _var_name(s_q.assignee.indices[0]) != p_q
        or _var_name(s_q.assignee.indices[1]) != j_q
    ):
        return None
    x_q = s_q.assignee.array
    if _arr_shape_2d(term, x_q, np.int8) != (nt, dim):
        return None
    rint_node = _unwrap_cast(s_q.expr)
    if _call_name(rint_node) not in ("rint", "rintf") or len(rint_node.parameters) != 1:
        return None
    scaled = _match_clamp_127(rint_node.parameters[0])
    if scaled is None:
        return None
    # Match either src * inv_s[p] (any order) or src / x_scale[p]
    src_val: Any | None = None
    if isinstance(scaled, QUOTIENT_TYPES) and _is_sub_1d(
        scaled.denominator, x_scale, p_q
    ):
        src_val = _unwrap_cast(scaled.numerator)
    else:
        factors = _flatten_prod(scaled)
        if len(factors) < 2:
            return None
        inv_idx: int | None = None
        for k_i, f in enumerate(factors):
            fu = _unwrap_cast(f)
            if inv_s_arr is not None and _is_sub_1d(fu, inv_s_arr, p_q):
                inv_idx = k_i
                break
            if (
                isinstance(fu, QUOTIENT_TYPES)
                and _is_one(fu.numerator)
                and _is_sub_1d(fu.denominator, x_scale, p_q)
            ):
                inv_idx = k_i
                break
        if inv_idx is None:
            return None
        rem = [f for k_i, f in enumerate(factors) if k_i != inv_idx]
        src_val = rem[0] if len(rem) == 1 else prim.Product(tuple(rem))

    if src_mode == "array":
        if not _is_sub_2d(src_val, src_arr, p_q, j_q):
            return None
    else:
        v = _match_gelu_expr(src_val)
        if v is None or not _is_sub_2d(v, src_arr, p_q, j_q):
            return None
    idx += 1

    # 5. x_sum[p] = reduce_sum(cast(x_q[p, j], int32))
    #    (or x_sum[p] = 0; for j: x_sum[p] = x_sum[p] + cast(x_q[p, j], int32))
    s_sum = stmts[idx]
    if len(s_sum.inames) != 1 or len(s_sum.assignee.indices) != 1:
        return None
    p_s = s_sum.inames[0]
    if _var_name(s_sum.assignee.indices[0]) != p_s:
        return None
    x_sum = s_sum.assignee.array
    if _arr_shape_1d(term, x_sum, np.int32) != nt:
        return None
    if isinstance(s_sum.expr, Reduction):
        red = s_sum.expr
        if red.op != "sum" or len(red.inames) != 1:
            return None
        if not _is_sub_2d(red.body, x_q, p_s, red.inames[0]):
            return None
        idx += 1
    elif _is_zero(s_sum.expr) and idx + 1 < n:
        s_acc = stmts[idx + 1]
        if len(s_acc.inames) != 2 or s_acc.assignee.array != x_sum:
            return None
        p_a, j_a = s_acc.inames
        if (
            len(s_acc.assignee.indices) != 1
            or _var_name(s_acc.assignee.indices[0]) != p_a
        ):
            return None
        add_terms = _flatten_sum(s_acc.expr)
        if len(add_terms) != 2:
            return None
        if not (
            (
                _is_sub_1d(add_terms[0], x_sum, p_a)
                and _is_sub_2d(add_terms[1], x_q, p_a, j_a)
            )
            or (
                _is_sub_1d(add_terms[1], x_sum, p_a)
                and _is_sub_2d(add_terms[0], x_q, p_a, j_a)
            )
        ):
            return None
        idx += 2
    else:
        return None

    if idx != n:
        return None

    return {
        "x_q": x_q,
        "x_scale": x_scale,
        "x_sum": x_sum,
    }


def _match_layernorm_body(
    term: Any,
    stmts: Sequence[Any],
    *,
    nt: str,
    dim: str,
    src_arr: str,
) -> dict[str, Any] | None:
    """Match ``mu``, ``inv_std``, ``y_out`` (+ ``amax``), and quant tail."""
    from loopty.ir.expr import QUOTIENT_TYPES
    from loopty.ir.term import Reduction

    if len(stmts) < 6:
        return None
    # 1. mu[p] = reduce_sum(src[p, i1]) * inv_d  (or inv_d * reduce_sum(...))
    s_mu = stmts[0]
    if len(s_mu.inames) != 1 or len(s_mu.assignee.indices) != 1:
        return None
    p0 = s_mu.inames[0]
    if _var_name(s_mu.assignee.indices[0]) != p0:
        return None
    mu_arr = s_mu.assignee.array
    if _arr_shape_1d(term, mu_arr, np.float32) != nt:
        return None
    mu_factors = _flatten_prod(s_mu.expr)
    if len(mu_factors) != 2:
        return None
    red_mu = next((f for f in mu_factors if isinstance(f, Reduction)), None)
    inv_d_node = next((f for f in mu_factors if f is not red_mu), None)
    inv_d = _var_name(_unwrap_cast(inv_d_node))
    if (
        red_mu is None
        or red_mu.op != "sum"
        or len(red_mu.inames) != 1
        or inv_d is None
        or not _is_scalar_f32(term, inv_d)
        or not _is_sub_2d(red_mu.body, src_arr, p0, red_mu.inames[0])
    ):
        return None

    # 2. inv_std[p] = 1.0 / sqrt(reduce_sum((src[p, i2] - mu[p])^2) * inv_d + eps)
    s_std = stmts[1]
    if len(s_std.inames) != 1 or len(s_std.assignee.indices) != 1:
        return None
    p1 = s_std.inames[0]
    if _var_name(s_std.assignee.indices[0]) != p1:
        return None
    inv_std_arr = s_std.assignee.array
    if _arr_shape_1d(term, inv_std_arr, np.float32) != nt:
        return None
    q_std = _unwrap_cast(s_std.expr)
    if not isinstance(q_std, QUOTIENT_TYPES) or not _is_one(q_std.numerator):
        return None
    sqrt_node = _unwrap_cast(q_std.denominator)
    if _call_name(sqrt_node) not in ("sqrt", "sqrtf") or len(sqrt_node.parameters) != 1:
        return None
    var_terms = _flatten_sum(sqrt_node.parameters[0])
    if len(var_terms) != 2:
        return None
    eps_node = next(
        (t for t in var_terms if _var_name(_unwrap_cast(t)) is not None), None
    )
    eps = _var_name(_unwrap_cast(eps_node))
    if eps is None or not _is_scalar_f32(term, eps):
        return None
    var_prod = next(t for t in var_terms if t is not eps_node)
    var_factors = _flatten_prod(var_prod)
    if len(var_factors) != 2:
        return None
    red_var = next((f for f in var_factors if isinstance(f, Reduction)), None)
    inv_d2 = next((f for f in var_factors if f is not red_var), None)
    if (
        red_var is None
        or red_var.op != "sum"
        or len(red_var.inames) != 1
        or _var_name(_unwrap_cast(inv_d2)) != inv_d
    ):
        return None
    i2 = red_var.inames[0]
    sq_factors = _flatten_prod(red_var.body)
    if len(sq_factors) != 2:
        return None
    for sq_f in sq_factors:
        diff = _match_diff(sq_f)
        if diff is None:
            return None
        if not (
            (_is_sub_2d(diff[0], src_arr, p1, i2) and _is_sub_1d(diff[1], mu_arr, p1))
            or (
                _is_sub_2d(diff[1], src_arr, p1, i2) and _is_sub_1d(diff[0], mu_arr, p1)
            )
        ):
            return None

    # 3. amax[p] = 0.0;
    #    y_out[p, i3] = (src[p, i3] - mu[p]) * inv_std[p] * w[i3] + b[i3];
    #    amax[p] = fmax(amax[p], abs(y_out[p, i3]))
    #    (or y_out loop followed by quant_tail computing amax)
    pos = 2
    amax_arr: str | None = None
    amax_done = False
    if (
        len(stmts[pos].inames) == 1
        and len(stmts[pos].assignee.indices) == 1
        and _var_name(stmts[pos].assignee.indices[0]) == stmts[pos].inames[0]
        and _is_zero(stmts[pos].expr)
    ):
        amax_arr = stmts[pos].assignee.array
        if _arr_shape_1d(term, amax_arr, np.float32) != nt:
            return None
        pos += 1

    if pos >= len(stmts):
        return None
    s_y = stmts[pos]
    if len(s_y.inames) != 2 or len(s_y.assignee.indices) != 2:
        return None
    p3, i3 = s_y.inames
    if (
        _var_name(s_y.assignee.indices[0]) != p3
        or _var_name(s_y.assignee.indices[1]) != i3
    ):
        return None
    y_out = s_y.assignee.array
    if _arr_shape_2d(term, y_out, np.float32) != (nt, dim):
        return None
    y_terms = _flatten_sum(s_y.expr)
    if len(y_terms) != 2:
        return None
    b_term = next(
        (
            t
            for t in y_terms
            if (sp := _subscript_parts(t)) is not None
            and len(sp[1]) == 1
            and _var_name(sp[1][0]) == i3
        ),
        None,
    )
    if b_term is None:
        return None
    b_parts = _subscript_parts(b_term)
    assert b_parts is not None
    bias_arr = b_parts[0]
    if _arr_shape_1d(term, bias_arr, np.float32) != dim:
        return None
    scale_term = next(t for t in y_terms if t is not b_term)
    y_factors = _flatten_prod(scale_term)
    if len(y_factors) != 3:
        return None
    w_arr: str | None = None
    saw_inv_std = False
    saw_centered = False
    for yf in y_factors:
        if not saw_inv_std and _is_sub_1d(yf, inv_std_arr, p3):
            saw_inv_std = True
            continue
        sp = _subscript_parts(yf)
        if (
            w_arr is None
            and sp is not None
            and len(sp[1]) == 1
            and _var_name(sp[1][0]) == i3
        ):
            if _arr_shape_1d(term, sp[0], np.float32) == dim:
                w_arr = sp[0]
                continue
        diff = _match_diff(yf)
        if (
            not saw_centered
            and diff is not None
            and _is_sub_2d(diff[0], src_arr, p3, i3)
            and _is_sub_1d(diff[1], mu_arr, p3)
        ):
            saw_centered = True
            continue
        return None
    if not (saw_inv_std and saw_centered and w_arr is not None):
        return None
    pos += 1

    if amax_arr is not None:
        if pos >= len(stmts):
            return None
        s_am = stmts[pos]
        if len(s_am.inames) != 2 or s_am.assignee.array != amax_arr:
            return None
        pa, ia = s_am.inames
        if len(s_am.assignee.indices) != 1 or _var_name(s_am.assignee.indices[0]) != pa:
            return None
        if (
            _call_name(s_am.expr) not in ("fmax", "max")
            or len(s_am.expr.parameters) != 2
        ):
            return None
        a, b = s_am.expr.parameters
        if _is_sub_1d(a, amax_arr, pa):
            abs_in = _match_abs(b)
        elif _is_sub_1d(b, amax_arr, pa):
            abs_in = _match_abs(a)
        else:
            return None
        if abs_in is None or not _is_sub_2d(abs_in, y_out, pa, ia):
            return None
        amax_done = True
        pos += 1

    qtail = _match_quant_tail(
        term,
        stmts[pos:],
        nt=nt,
        dim=dim,
        src_mode="array",
        src_arr=y_out,
        amax_arr=amax_arr,
        amax_stmt_already_done=amax_done,
    )
    if qtail is None:
        return None
    return {
        "nt": nt,
        "dim": dim,
        "w": w_arr,
        "b": bias_arr,
        "inv_d": inv_d,
        "eps": eps,
        "y_out": y_out,
        **qtail,
    }


# ---------------------------------------------------------------------------
# Top-level Term recognizers
# ---------------------------------------------------------------------------


def _try_embedding_layernorm_quant(term: Any) -> WasmLoweringMatch | None:
    stmts = term.stmts
    if len(stmts) < 7:
        return None
    s0 = stmts[0]
    if len(s0.inames) != 2 or len(s0.assignee.indices) != 2:
        return None
    p0, i0 = s0.inames
    if (
        _var_name(s0.assignee.indices[0]) != p0
        or _var_name(s0.assignee.indices[1]) != i0
    ):
        return None
    emb_tmp = s0.assignee.array
    shape = _arr_shape_2d(term, emb_tmp, np.float32)
    if shape is None:
        return None
    nt, dim = shape
    add_terms = _flatten_sum(s0.expr)
    if len(add_terms) != 3:
        return None
    pos_emb: str | None = None
    tok_type: str | None = None
    we_q: str | None = None
    we_s: str | None = None
    tids: str | None = None
    for t in add_terms:
        sp = _subscript_parts(t)
        if (
            sp is not None
            and len(sp[1]) == 2
            and _var_name(sp[1][0]) == p0
            and _var_name(sp[1][1]) == i0
        ):
            if pos_emb is None and _arr_shape_2d(term, sp[0], np.float32) == (nt, dim):
                pos_emb = sp[0]
                continue
        if sp is not None and len(sp[1]) == 1 and _var_name(sp[1][0]) == i0:
            if tok_type is None and _arr_shape_1d(term, sp[0], np.float32) == dim:
                tok_type = sp[0]
                continue
        factors = _flatten_prod(t)
        if len(factors) == 2 and we_q is None:
            for k_i in (0, 1):
                p_w = _subscript_parts(factors[k_i])
                p_s = _subscript_parts(factors[1 - k_i])
                if (
                    p_w is not None
                    and p_s is not None
                    and len(p_w[1]) == 2
                    and len(p_s[1]) == 1
                    and _var_name(p_w[1][1]) == i0
                    and _same_expr(p_w[1][0], p_s[1][0])
                ):
                    tid_sub = _subscript_parts(p_s[1][0])
                    if (
                        tid_sub is not None
                        and len(tid_sub[1]) == 1
                        and _var_name(tid_sub[1][0]) == p0
                    ):
                        w_arr = term.array_types.get(p_w[0])
                        s_arr = term.array_types.get(p_s[0])
                        if (
                            w_arr is not None
                            and s_arr is not None
                            and w_arr.domain is None
                            and s_arr.domain is None
                            and len(w_arr.axes) == 2
                            and len(s_arr.axes) == 1
                            and w_arr.dtype == np.int8
                            and s_arr.dtype == np.float32
                            and _dim_str(w_arr.axes[1]) == dim
                            and _dim_str(w_arr.axes[0]) == _dim_str(s_arr.axes[0])
                        ):
                            we_q, we_s, tids = p_w[0], p_s[0], tid_sub[0]
                            break
    if None in (pos_emb, tok_type, we_q, we_s, tids):
        return None
    ln = _match_layernorm_body(term, stmts[1:], nt=nt, dim=dim, src_arr=emb_tmp)
    if ln is None:
        return None
    return WasmLoweringMatch(
        kind="wasm_simd_embedding_layernorm_quant",
        helper="loopty_wasm_embedding_i8_layernorm_quant_row",
        bindings=(
            ("nt", nt),
            ("dim", dim),
            ("we_q", we_q),
            ("we_s", we_s),
            ("tids", tids),
            ("pos", pos_emb),
            ("tt", tok_type),
            ("emb_tmp", emb_tmp),
            ("w", ln["w"]),
            ("b", ln["b"]),
            ("inv_d", ln["inv_d"]),
            ("eps", ln["eps"]),
            ("y_out", ln["y_out"]),
            ("x_q", ln["x_q"]),
            ("x_scale", ln["x_scale"]),
            ("x_sum", ln["x_sum"]),
        ),
    )


def _try_layernorm_quant(term: Any) -> WasmLoweringMatch | None:
    stmts = term.stmts
    if len(stmts) < 6:
        return None
    # Variant A: residual_layernorm_quant_row (starts with res_buf[p, i0] = x + res)
    s0 = stmts[0]
    if (
        len(s0.inames) == 2
        and len(s0.assignee.indices) == 2
        and _var_name(s0.assignee.indices[0]) == s0.inames[0]
        and _var_name(s0.assignee.indices[1]) == s0.inames[1]
    ):
        res_buf = s0.assignee.array
        shape = _arr_shape_2d(term, res_buf, np.float32)
        if shape is not None:
            nt, dim = shape
            p0, i0 = s0.inames
            add_terms = _flatten_sum(s0.expr)
            if len(add_terms) == 2:
                pa, pb = _subscript_parts(add_terms[0]), _subscript_parts(add_terms[1])
                if (
                    pa is not None
                    and pb is not None
                    and len(pa[1]) == 2
                    and len(pb[1]) == 2
                    and _var_name(pa[1][0]) == p0
                    and _var_name(pa[1][1]) == i0
                    and _var_name(pb[1][0]) == p0
                    and _var_name(pb[1][1]) == i0
                    and _arr_shape_2d(term, pa[0], np.float32) == (nt, dim)
                    and _arr_shape_2d(term, pb[0], np.float32) == (nt, dim)
                ):
                    ln = _match_layernorm_body(
                        term, stmts[1:], nt=nt, dim=dim, src_arr=res_buf
                    )
                    if ln is not None:
                        return WasmLoweringMatch(
                            kind="wasm_simd_layernorm_quant_row",
                            helper="loopty_wasm_layernorm_quant_row",
                            bindings=(
                                ("nt", nt),
                                ("dim", dim),
                                ("x", pa[0]),
                                ("residual", pb[0]),
                                ("w", ln["w"]),
                                ("b", ln["b"]),
                                ("inv_d", ln["inv_d"]),
                                ("eps", ln["eps"]),
                                ("y_out", ln["y_out"]),
                                ("x_q", ln["x_q"]),
                                ("x_scale", ln["x_scale"]),
                                ("x_sum", ln["x_sum"]),
                            ),
                        )

    # Variant B: plain layernorm_quant_row (starts with mu[p] = sum(x) * inv_d)
    from loopty.ir.term import Reduction

    mu_factors = _flatten_prod(s0.expr)
    red_mu = next((f for f in mu_factors if isinstance(f, Reduction)), None)
    if red_mu is not None and red_mu.op == "sum" and len(red_mu.inames) == 1:
        sp = _subscript_parts(red_mu.body)
        if sp is not None and len(sp[1]) == 2:
            src_arr = sp[0]
            shape = _arr_shape_2d(term, src_arr, np.float32)
            if shape is not None:
                nt, dim = shape
                ln = _match_layernorm_body(term, stmts, nt=nt, dim=dim, src_arr=src_arr)
                if ln is not None:
                    return WasmLoweringMatch(
                        kind="wasm_simd_layernorm_quant_row",
                        helper="loopty_wasm_layernorm_quant_row",
                        bindings=(
                            ("nt", nt),
                            ("dim", dim),
                            ("x", src_arr),
                            ("residual", None),
                            ("w", ln["w"]),
                            ("b", ln["b"]),
                            ("inv_d", ln["inv_d"]),
                            ("eps", ln["eps"]),
                            ("y_out", ln["y_out"]),
                            ("x_q", ln["x_q"]),
                            ("x_scale", ln["x_scale"]),
                            ("x_sum", ln["x_sum"]),
                        ),
                    )
    return None


def _try_gelu_quant_row(term: Any, *, fast_math: bool) -> WasmLoweringMatch | None:
    stmts = term.stmts
    if len(stmts) < 3:
        return None
    helper = (
        "loopty_wasm_gelu_quant_row_fast"
        if fast_math
        else "loopty_wasm_gelu_quant_row_exact"
    )

    # Variant A: materialized tmp[p, j] = gelu(x[p, j]), optional amax[p] = 0
    pos = 0
    amax_arr: str | None = None
    if (
        len(stmts[0].inames) == 1
        and len(stmts[0].assignee.indices) == 1
        and _var_name(stmts[0].assignee.indices[0]) == stmts[0].inames[0]
        and _is_zero(stmts[0].expr)
    ):
        amax_arr = stmts[0].assignee.array
        pos = 1

    if pos < len(stmts):
        s_g = stmts[pos]
        if (
            len(s_g.inames) == 2
            and len(s_g.assignee.indices) == 2
            and _var_name(s_g.assignee.indices[0]) == s_g.inames[0]
            and _var_name(s_g.assignee.indices[1]) == s_g.inames[1]
        ):
            tmp_arr = s_g.assignee.array
            shape = _arr_shape_2d(term, tmp_arr, np.float32)
            gelu_in = _match_gelu_expr(s_g.expr)
            if shape is not None and gelu_in is not None:
                nt, dim = shape
                p0, j0 = s_g.inames
                sp = _subscript_parts(gelu_in)
                if (
                    sp is not None
                    and len(sp[1]) == 2
                    and _var_name(sp[1][0]) == p0
                    and _var_name(sp[1][1]) == j0
                    and _arr_shape_2d(term, sp[0], np.float32) == (nt, dim)
                ):
                    x_arr = sp[0]
                    next_pos = pos + 1
                    amax_done = False
                    if amax_arr is not None and next_pos < len(stmts):
                        s_am = stmts[next_pos]
                        if (
                            len(s_am.inames) == 2
                            and s_am.assignee.array == amax_arr
                            and len(s_am.assignee.indices) == 1
                            and _var_name(s_am.assignee.indices[0]) == s_am.inames[0]
                            and _call_name(s_am.expr) in ("fmax", "max")
                            and len(s_am.expr.parameters) == 2
                        ):
                            pa, ja = s_am.inames
                            a, b = s_am.expr.parameters
                            abs_in = (
                                _match_abs(b)
                                if _is_sub_1d(a, amax_arr, pa)
                                else (
                                    _match_abs(a)
                                    if _is_sub_1d(b, amax_arr, pa)
                                    else None
                                )
                            )
                            if abs_in is not None and _is_sub_2d(
                                abs_in, tmp_arr, pa, ja
                            ):
                                amax_done = True
                                next_pos += 1
                    if amax_arr is None or amax_done:
                        qtail = _match_quant_tail(
                            term,
                            stmts[next_pos:],
                            nt=nt,
                            dim=dim,
                            src_mode="array",
                            src_arr=tmp_arr,
                            amax_arr=amax_arr if amax_done else None,
                            amax_stmt_already_done=amax_done,
                        )
                        if qtail is not None:
                            return WasmLoweringMatch(
                                kind="wasm_simd_gelu_quant_row",
                                helper=helper,
                                bindings=(
                                    ("nt", nt),
                                    ("dim", dim),
                                    ("x", x_arr),
                                    ("tmp", tmp_arr),
                                    ("x_q", qtail["x_q"]),
                                    ("x_scale", qtail["x_scale"]),
                                    ("x_sum", qtail["x_sum"]),
                                ),
                            )

    # Variant B: fused (no tmp buffer), GELU inlined in amax + quant statements
    for pname, arr_type in term.array_types.items():
        shape = _arr_shape_2d(term, pname, np.float32)
        if shape is None:
            continue
        nt, dim = shape
        qtail = _match_quant_tail(
            term,
            stmts,
            nt=nt,
            dim=dim,
            src_mode="gelu",
            src_arr=pname,
        )
        if qtail is not None:
            return WasmLoweringMatch(
                kind="wasm_simd_gelu_quant_row",
                helper=helper,
                bindings=(
                    ("nt", nt),
                    ("dim", dim),
                    ("x", pname),
                    ("tmp", None),
                    ("x_q", qtail["x_q"]),
                    ("x_scale", qtail["x_scale"]),
                    ("x_sum", qtail["x_sum"]),
                ),
            )
    return None


def _try_quant_row_i8(term: Any) -> WasmLoweringMatch | None:
    if len(term.stmts) < 3:
        return None
    for pname, _arr_type in term.array_types.items():
        shape = _arr_shape_2d(term, pname, np.float32)
        if shape is None:
            continue
        nt, dim = shape
        qtail = _match_quant_tail(
            term,
            term.stmts,
            nt=nt,
            dim=dim,
            src_mode="array",
            src_arr=pname,
        )
        if qtail is not None:
            return WasmLoweringMatch(
                kind="wasm_simd_quant_row_i8",
                helper="loopty_wasm_quant_row_i8",
                bindings=(
                    ("nt", nt),
                    ("dim", dim),
                    ("x", pname),
                    ("x_q", qtail["x_q"]),
                    ("x_scale", qtail["x_scale"]),
                    ("x_sum", qtail["x_sum"]),
                ),
            )
    return None


def _try_elementwise_gelu_or_tanh(
    term: Any, *, fast_math: bool
) -> WasmLoweringMatch | None:
    if not fast_math or len(term.stmts) != 1:
        return None
    stmt = term.stmts[0]
    inames = tuple(stmt.inames)
    if not inames or len(stmt.assignee.indices) != len(inames):
        return None
    if any(
        _var_name(idx) != name
        for idx, name in zip(stmt.assignee.indices, inames, strict=True)
    ):
        return None
    out_arr = stmt.assignee.array
    out_type = term.array_types.get(out_arr)
    if (
        out_type is None
        or out_type.domain is not None
        or out_type.dtype != np.float32
        or len(out_type.axes) != len(inames)
    ):
        return None
    dim_strs = [_dim_str(ax) for ax in out_type.axes]
    if any(d is None for d in dim_strs):
        return None

    # Check GELU first, then plain tanh
    gelu_in = _match_gelu_expr(stmt.expr)
    if gelu_in is not None:
        sp = _subscript_parts(gelu_in)
        if (
            sp is not None
            and len(sp[1]) == len(inames)
            and all(
                _var_name(idx) == name for idx, name in zip(sp[1], inames, strict=True)
            )
        ):
            x_arr = sp[0]
            x_type = term.array_types.get(x_arr)
            if (
                x_type is not None
                and x_type.domain is None
                and x_type.dtype == np.float32
                and len(x_type.axes) == len(inames)
                and [_dim_str(ax) for ax in x_type.axes] == dim_strs
            ):
                total = " * ".join(f"(size_t)({d})" for d in dim_strs)
                return WasmLoweringMatch(
                    kind="wasm_simd_pade_gelu",
                    helper="loopty_wasm_pade_gelu_vec",
                    bindings=(
                        ("n_expr", total if len(dim_strs) > 1 else dim_strs[0]),
                        ("x", x_arr),
                        ("out", out_arr),
                    ),
                )

    expr_u = _unwrap_cast(stmt.expr)
    if _call_name(expr_u) == "tanh" and len(expr_u.parameters) == 1:
        sp = _subscript_parts(expr_u.parameters[0])
        if (
            sp is not None
            and len(sp[1]) == len(inames)
            and all(
                _var_name(idx) == name for idx, name in zip(sp[1], inames, strict=True)
            )
        ):
            x_arr = sp[0]
            x_type = term.array_types.get(x_arr)
            if (
                x_type is not None
                and x_type.domain is None
                and x_type.dtype == np.float32
                and len(x_type.axes) == len(inames)
                and [_dim_str(ax) for ax in x_type.axes] == dim_strs
            ):
                total = " * ".join(f"(size_t)({d})" for d in dim_strs)
                return WasmLoweringMatch(
                    kind="wasm_simd_pade_tanh",
                    helper="loopty_wasm_pade_tanh_vec",
                    bindings=(
                        ("n_expr", total if len(dim_strs) > 1 else dim_strs[0]),
                        ("x", x_arr),
                        ("out", out_arr),
                    ),
                )
    return None


def recognize_wasm_lowering(
    obj: Any,
    *,
    simd128: bool = True,
    fast_math: bool = False,
) -> WasmLoweringMatch | None:
    """Decide from the Loopty ``Term`` whether a specialized WASM SIMD lowering applies.

    Returns ``None`` if ``simd128`` is False, if the kernel has masks/guards or
    custom non-default layouts/strides, or if no specialized lowering matches.
    """
    if not simd128 or obj is None:
        return None
    # Unwrap Schedule / Kernel / FusedKernel to (term, schedule)
    sched: Any = None
    term: Any = None
    if hasattr(obj, "_term") and hasattr(obj, "_layouts"):
        sched = obj
        term = obj._term
    elif hasattr(obj, "schedule"):
        sched = obj.schedule
        term = getattr(sched, "_term", None) or getattr(obj, "term", None)
    elif hasattr(obj, "kernel") and not hasattr(obj, "term"):
        term = getattr(obj.kernel, "term", None)
    elif hasattr(obj, "term"):
        term = obj.term
    elif hasattr(obj, "stmts") and hasattr(obj, "array_types"):
        term = obj
    if term is None:
        return None
    if sched is not None and (
        getattr(sched, "_layouts", None)
        or getattr(sched, "_strides", None)
        or getattr(sched, "_windows", None)
    ):
        return None
    if not _is_dense_term(term):
        return None

    # Most specific compound epilogues first
    for matcher in (
        _try_embedding_layernorm_quant,
        _try_layernorm_quant,
        lambda t: _try_gelu_quant_row(t, fast_math=fast_math),
        _try_quant_row_i8,
        lambda t: _try_elementwise_gelu_or_tanh(t, fast_math=fast_math),
    ):
        matched = matcher(term)
        if matched is not None:
            return matched
    return None


# ---------------------------------------------------------------------------
# Direct C-body emission from a verified WasmLoweringMatch
# ---------------------------------------------------------------------------

_C_SIG_RE = re.compile(
    r"(?ms)^(?P<prefix>(?:__attribute__\(\([^)]*\)\)\s*\n)?void\s+[A-Za-z_]\w*\s*"
    r"\((?P<params>[^)]*)\))\s*\{.*\}\s*$"
)
_C_PARAM_NAME_RE = re.compile(r"([A-Za-z_]\w*)\s*$")


def _extract_c_param_names(params_str: str) -> set[str]:
    names: set[str] = set()
    for part in params_str.split(","):
        m = _C_PARAM_NAME_RE.search(part.strip())
        if m:
            names.add(m.group(1))
    return names


def _row_ptr(arr: str, p: str, dim: str) -> str:
    return f"{arr} + (size_t){p} * (size_t)({dim})"


def emit_recognized_wasm_body(
    match: WasmLoweringMatch,
    *,
    c_params: set[str],
    fast_math: bool = False,
) -> str | None:
    """Emit the indented C function body statements for ``match``, or ``None``."""
    b = match.binding_map
    kind = match.kind

    def _has_sym(name: str | None) -> bool:
        if name is None:
            return True
        return name.isdigit() or name in c_params

    if kind == "wasm_simd_quant_row_i8":
        if not all(
            _has_sym(b[k]) for k in ("nt", "dim", "x", "x_q", "x_scale", "x_sum")
        ):
            return None
        nt, dim = b["nt"], b["dim"]
        return (
            f"  for (int32_t p = 0; p < (int32_t)({nt}); ++p)\n"
            f"    loopty_wasm_quant_row_i8((int32_t)({dim}), "
            f"{_row_ptr(b['x'], 'p', dim)}, {_row_ptr(b['x_q'], 'p', dim)}, "
            f"&({b['x_scale']}[p]), &({b['x_sum']}[p]));"
        )

    if kind == "wasm_simd_gelu_quant_row":
        if not all(
            _has_sym(b[k]) for k in ("nt", "dim", "x", "x_q", "x_scale", "x_sum")
        ):
            return None
        nt, dim = b["nt"], b["dim"]
        tmp = b["tmp"]
        tmp_arg = (
            _row_ptr(tmp, "p", dim)
            if (tmp is not None and tmp in c_params)
            else "(float *)0"
        )
        fn = (
            "loopty_wasm_gelu_quant_row_fast"
            if fast_math
            else "loopty_wasm_gelu_quant_row_exact"
        )
        return (
            f"  for (int32_t p = 0; p < (int32_t)({nt}); ++p)\n"
            f"    {fn}((int32_t)({dim}), {_row_ptr(b['x'], 'p', dim)}, {tmp_arg}, "
            f"{_row_ptr(b['x_q'], 'p', dim)}, &({b['x_scale']}[p]), "
            f"&({b['x_sum']}[p]));"
        )

    if kind == "wasm_simd_layernorm_quant_row":
        req = (
            "nt",
            "dim",
            "x",
            "w",
            "b",
            "inv_d",
            "eps",
            "y_out",
            "x_q",
            "x_scale",
            "x_sum",
        )
        if not all(_has_sym(b[k]) for k in req) or not _has_sym(b["residual"]):
            return None
        nt, dim = b["nt"], b["dim"]
        res = b["residual"]
        res_arg = _row_ptr(res, "p", dim) if res is not None else "(float const *)0"
        return (
            f"  for (int32_t p = 0; p < (int32_t)({nt}); ++p)\n"
            f"    loopty_wasm_layernorm_quant_row((int32_t)({dim}), "
            f"{_row_ptr(b['x'], 'p', dim)}, {res_arg}, {b['w']}, {b['b']}, "
            f"{b['inv_d']}, {b['eps']}, {_row_ptr(b['y_out'], 'p', dim)}, "
            f"{_row_ptr(b['x_q'], 'p', dim)}, &({b['x_scale']}[p]), "
            f"&({b['x_sum']}[p]));"
        )

    if kind == "wasm_simd_embedding_layernorm_quant":
        req_emb = (
            "nt",
            "dim",
            "we_q",
            "we_s",
            "tids",
            "pos",
            "tt",
            "emb_tmp",
            "w",
            "b",
            "inv_d",
            "eps",
            "y_out",
            "x_q",
            "x_scale",
            "x_sum",
        )
        if not all(_has_sym(b[k]) for k in req_emb):
            return None
        nt, dim, tids = b["nt"], b["dim"], b["tids"]
        return (
            f"  for (int32_t p = 0; p < (int32_t)({nt}); ++p)\n"
            f"    loopty_wasm_embedding_i8_layernorm_quant_row((int32_t)({dim}), "
            f"{b['we_q']} + (size_t){tids}[p] * (size_t)({dim}), "
            f"{b['we_s']}[{tids}[p]], {_row_ptr(b['pos'], 'p', dim)}, {b['tt']}, "
            f"{b['w']}, {b['b']}, {b['inv_d']}, {b['eps']}, "
            f"{_row_ptr(b['emb_tmp'], 'p', dim)}, {_row_ptr(b['y_out'], 'p', dim)}, "
            f"{_row_ptr(b['x_q'], 'p', dim)}, &({b['x_scale']}[p]), "
            f"&({b['x_sum']}[p]));"
        )

    if kind in ("wasm_simd_pade_gelu", "wasm_simd_pade_tanh"):
        if not all(_has_sym(b[k]) for k in ("x", "out")):
            return None
        # Ensure any symbolic names inside n_expr are present in c_params
        for sym in re.findall(r"[A-Za-z_]\w*", str(b["n_expr"])):
            if sym != "size_t" and sym not in c_params:
                return None
        return f"  {match.helper}((int32_t)({b['n_expr']}), {b['x']}, {b['out']});"

    return None


def replace_c_function_body(
    annotated_c: str, match: WasmLoweringMatch, *, fast_math: bool = False
) -> str | None:
    """Replace the function body in ``annotated_c`` using structured ``match``."""
    m = _C_SIG_RE.search(annotated_c)
    if m is None:
        return None
    c_params = _extract_c_param_names(m.group("params"))
    body = emit_recognized_wasm_body(match, c_params=c_params, fast_math=fast_math)
    if body is None:
        return None
    prefix = m.group("prefix")
    return f"{annotated_c[: m.start()]}{prefix}\n{{\n{body}\n}}{annotated_c[m.end() :]}"
