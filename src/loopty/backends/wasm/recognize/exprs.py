"""AST normalization and algebraic expression matchers for Wasm lowering."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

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


