# SPDX-License-Identifier: MIT
"""Shared runtime shape inference and strict bounds checking for LIR and AOT calls.

Zero ``loopy`` imports and strictly L0 (``loopty.ir``) so both LIR executors
(:mod:`loopty.ir.lir_schedule`) and L3 backends (:mod:`loopty.backends.c_cache`,
:mod:`loopty.backends.aot`, :mod:`loopty.backends.loopy_outline`) share one
exact runtime array-ndim and per-axis extent validator before any C FFI call.
"""

from __future__ import annotations

import ast
import contextlib
import re
from collections.abc import Mapping, Sequence
from typing import Any

__all__ = [
    "eval_lir_shape_expr",
    "eval_shape_str_expr",
    "solve_lir_symbolic_sizes",
    "validate_aot_buffer_shapes",
    "validate_lir_buffer_shapes",
]

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_AFFINE_EXPR_RE = re.compile(
    r"^\s*\(?\s*([A-Za-z_][A-Za-z0-9_]*)\s*([+-])\s*(\d+)\s*\)?\s*$"
)


def eval_lir_shape_expr(expr: Any, sizes: Mapping[str, int]) -> int | None:
    """Evaluate a symbolic integer ``LIRExpr`` shape extent against ``sizes``.

    Returns ``None`` only when ``expr`` references an unbound variable or an
    unsupported expression node (e.g. an indirect memory load).
    """
    from loopty.ir.lir import (
        LIRBinary,
        LIRCast,
        LIRConst,
        LIRSelect,
        LIRUnary,
        LIRVar,
    )

    if isinstance(expr, bool):
        return None
    if isinstance(expr, int):
        return int(expr)
    if isinstance(expr, LIRConst):
        if isinstance(expr.value, bool) or not isinstance(expr.value, int):
            return None
        return int(expr.value)
    if isinstance(expr, LIRVar):
        val = sizes.get(expr.name)
        return int(val) if val is not None else None
    if isinstance(expr, LIRCast):
        return eval_lir_shape_expr(expr.expr, sizes)
    if isinstance(expr, LIRUnary):
        inner = eval_lir_shape_expr(expr.operand, sizes)
        if inner is None:
            return None
        if expr.op == "-":
            return -inner
        if expr.op == "+":
            return inner
        return None
    if isinstance(expr, LIRBinary):
        lv = eval_lir_shape_expr(expr.left, sizes)
        rv = eval_lir_shape_expr(expr.right, sizes)
        if lv is None or rv is None:
            return None
        if expr.op == "+":
            return lv + rv
        if expr.op == "-":
            return lv - rv
        if expr.op == "*":
            return lv * rv
        if expr.op in ("//", "/"):
            return None if rv == 0 else lv // rv
        if expr.op == "%":
            return None if rv == 0 else lv % rv
        if expr.op == "min":
            return min(lv, rv)
        if expr.op == "max":
            return max(lv, rv)
        return None
    if isinstance(expr, LIRSelect):
        cond_val = _eval_lir_bool_expr(expr.cond, sizes)
        if cond_val is None:
            return None
        branch = expr.then_val if cond_val else expr.else_val
        return eval_lir_shape_expr(branch, sizes)
    if isinstance(expr, str):
        return eval_shape_str_expr(expr, sizes)
    return None


def _eval_lir_bool_expr(expr: Any, sizes: Mapping[str, int]) -> bool | None:
    from loopty.ir.lir import LIRBinary, LIRConst, LIRUnary

    if isinstance(expr, LIRConst) and isinstance(expr.value, bool):
        return bool(expr.value)
    if isinstance(expr, LIRUnary) and expr.op == "!":
        inner = _eval_lir_bool_expr(expr.operand, sizes)
        return None if inner is None else (not inner)
    if isinstance(expr, LIRBinary):
        if expr.op in ("&&", "||"):
            lb = _eval_lir_bool_expr(expr.left, sizes)
            rb = _eval_lir_bool_expr(expr.right, sizes)
            if lb is None or rb is None:
                return None
            return (lb and rb) if expr.op == "&&" else (lb or rb)
        lv = eval_lir_shape_expr(expr.left, sizes)
        rv = eval_lir_shape_expr(expr.right, sizes)
        if lv is None or rv is None:
            return None
        if expr.op == "==":
            return lv == rv
        if expr.op == "!=":
            return lv != rv
        if expr.op == "<":
            return lv < rv
        if expr.op == "<=":
            return lv <= rv
        if expr.op == ">":
            return lv > rv
        if expr.op == ">=":
            return lv >= rv
    return None


def eval_shape_str_expr(expr_str: str, sizes: Mapping[str, int]) -> int | None:
    """Safely evaluate a serialized integer shape string (e.g. ``'(nz + 2)'``)."""
    text = expr_str.strip()
    if not text:
        return None
    try:
        node = ast.parse(text, mode="eval").body
    except SyntaxError:
        return None
    return _eval_ast_int(node, sizes)


def _eval_ast_int(node: ast.AST, sizes: Mapping[str, int]) -> int | None:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, int):
            return None
        return int(node.value)
    if isinstance(node, ast.Name):
        val = sizes.get(node.id)
        return int(val) if val is not None else None
    if isinstance(node, ast.UnaryOp):
        inner = _eval_ast_int(node.operand, sizes)
        if inner is None:
            return None
        if isinstance(node.op, ast.USub):
            return -inner
        if isinstance(node.op, ast.UAdd):
            return inner
        return None
    if isinstance(node, ast.BinOp):
        lv = _eval_ast_int(node.left, sizes)
        rv = _eval_ast_int(node.right, sizes)
        if lv is None or rv is None:
            return None
        if isinstance(node.op, ast.Add):
            return lv + rv
        if isinstance(node.op, ast.Sub):
            return lv - rv
        if isinstance(node.op, ast.Mult):
            return lv * rv
        if isinstance(node.op, (ast.FloorDiv, ast.Div)):
            return None if rv == 0 else lv // rv
        if isinstance(node.op, ast.Mod):
            return None if rv == 0 else lv % rv
        return None
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.func.id in ("min", "max") and len(node.args) >= 2 and not node.keywords:
            vals = [_eval_ast_int(a, sizes) for a in node.args]
            if any(v is None for v in vals):
                return None
            ints = [int(v) for v in vals if v is not None]
            return min(ints) if node.func.id == "min" else max(ints)
    return None


def _collect_lir_expr_vars(expr: Any) -> set[str]:
    from loopty.ir.lir import LIRBinary, LIRCast, LIRSelect, LIRUnary, LIRVar

    if isinstance(expr, LIRVar):
        return {expr.name}
    if isinstance(expr, LIRCast):
        return _collect_lir_expr_vars(expr.expr)
    if isinstance(expr, LIRUnary):
        return _collect_lir_expr_vars(expr.operand)
    if isinstance(expr, LIRBinary):
        return _collect_lir_expr_vars(expr.left) | _collect_lir_expr_vars(expr.right)
    if isinstance(expr, LIRSelect):
        return (
            _collect_lir_expr_vars(expr.cond)
            | _collect_lir_expr_vars(expr.then_val)
            | _collect_lir_expr_vars(expr.else_val)
        )
    if isinstance(expr, str):
        text = expr.strip()
        if not text:
            return set()
        try:
            node = ast.parse(text, mode="eval").body
        except SyntaxError:
            return set()
        return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
    return set()


def _is_ragged_value(arr: Any) -> bool:
    """Return True if ``arr`` is a ``Rows`` or ragged ``Arr`` wrapper."""
    if getattr(arr, "is_ragged", False):
        return True
    cls = type(arr)
    return cls.__name__ == "Rows" and hasattr(arr, "values") and hasattr(arr, "offsets")


def _flat_ragged_values(arr: Any) -> Any:
    """Return the underlying 1D flat values ndarray for ``Rows`` or ragged ``Arr``."""
    if getattr(arr, "is_ragged", False):
        raw = getattr(arr, "_values", None)
        if raw is not None:
            return raw
    if hasattr(arr, "values") and hasattr(arr, "offsets"):
        vals = arr.values
        if vals is not None:
            return vals
    return arr


def _solve_linear_axes_fixpoint(
    lir_params: Sequence[Any],
    bound: Mapping[str, Any],
    sizes: dict[str, int],
) -> None:
    """Iteratively solve single-unknown linear axis expressions into ``sizes``."""
    changed = True
    while changed:
        changed = False
        for p in lir_params:
            if not p.is_buffer or p.name not in bound:
                continue
            arr = bound[p.name]
            if _is_ragged_value(arr):
                continue
            shape = getattr(arr, "shape", None)
            if shape is None:
                continue
            for ax, dim_expr in enumerate(p.shape):
                if ax >= len(shape):
                    continue
                unknown = _collect_lir_expr_vars(dim_expr) - set(sizes)
                if len(unknown) != 1:
                    continue
                (sym,) = unknown
                v0 = eval_lir_shape_expr(dim_expr, {**sizes, sym: 0})
                v1 = eval_lir_shape_expr(dim_expr, {**sizes, sym: 1})
                v2 = eval_lir_shape_expr(dim_expr, {**sizes, sym: 2})
                if v0 is None or v1 is None or v2 is None:
                    continue
                slope = v1 - v0
                if slope == 0 or (v2 - v1) != slope:
                    continue
                dim_val = int(shape[ax])
                if (dim_val - v0) % slope != 0:
                    continue
                inferred = (dim_val - v0) // slope
                sizes[sym] = inferred
                changed = True


def solve_lir_symbolic_sizes(
    lir_params: Sequence[Any],
    bound: Mapping[str, Any],
    *,
    size_hints: Mapping[str, int] | None = None,
) -> dict[str, int]:
    """Infer implicit symbolic integer size parameters from NumPy buffer shapes.

    Explicitly supplied scalar integer parameters always take precedence over
    buffer-inferred sizes so downstream shape validation catches mismatches.
    Optional ``size_hints`` (e.g. from ``Schedule(..., sizes={'par': 0})``)
    fill in any size parameters not uniquely determined by buffer shapes alone
    and never override explicitly supplied or shape-inferred sizes.
    """
    from loopty.ir.lir import LIRBinary, LIRConst, LIRVar

    sizes: dict[str, int] = {}
    for p in lir_params:
        if not p.is_buffer and p.name in bound:
            val = bound[p.name]
            if not isinstance(val, bool) and (
                isinstance(val, int) or hasattr(val, "__index__")
            ):
                with contextlib.suppress(TypeError, ValueError):
                    sizes[p.name] = int(val)

    # Pass 1: direct variable axes win over affine solved axes.
    for p in lir_params:
        if not p.is_buffer or p.name not in bound:
            continue
        arr = bound[p.name]
        if _is_ragged_value(arr):
            continue
        shape = getattr(arr, "shape", None)
        if shape is None:
            continue
        for ax, dim_expr in enumerate(p.shape):
            if ax >= len(shape):
                continue
            dim_val = int(shape[ax])
            if isinstance(dim_expr, LIRVar):
                sizes.setdefault(dim_expr.name, dim_val)
            elif isinstance(dim_expr, str):
                text = dim_expr.strip()
                if _IDENT_RE.match(text):
                    sizes.setdefault(text, dim_val)

    # Pass 2: simple affine `sym +/- const` axes.
    for p in lir_params:
        if not p.is_buffer or p.name not in bound:
            continue
        arr = bound[p.name]
        if _is_ragged_value(arr):
            continue
        shape = getattr(arr, "shape", None)
        if shape is None:
            continue
        for ax, dim_expr in enumerate(p.shape):
            if ax >= len(shape):
                continue
            dim_val = int(shape[ax])
            if (
                isinstance(dim_expr, LIRBinary)
                and dim_expr.op in ("+", "-")
                and isinstance(dim_expr.left, LIRVar)
                and isinstance(dim_expr.right, LIRConst)
                and not isinstance(dim_expr.right.value, bool)
                and isinstance(dim_expr.right.value, int)
            ):
                off = int(dim_expr.right.value)
                inferred = dim_val - off if dim_expr.op == "+" else dim_val + off
                sizes.setdefault(dim_expr.left.name, inferred)
            else:
                text = str(dim_expr).strip()
                if _IDENT_RE.match(text):
                    sizes.setdefault(text, dim_val)
                else:
                    m = _AFFINE_EXPR_RE.match(text)
                    if m is not None:
                        sym, sign, num_s = m.group(1), m.group(2), m.group(3)
                        off = int(num_s)
                        inferred = dim_val - off if sign == "+" else dim_val + off
                        sizes.setdefault(sym, inferred)

    # Pass 3: iterative elimination for multi-variable linear axes (e.g. `2*qo + par`).
    _solve_linear_axes_fixpoint(lir_params, bound, sizes)

    # Pass 4: fill remaining undetermined sizes from Schedule size hints, then
    # re-run linear elimination so coupled sizes (e.g. `qo` from `qo + par`) solve.
    if size_hints:
        added_hint = False
        for k, v in size_hints.items():
            if k not in sizes and not isinstance(v, bool):
                with contextlib.suppress(TypeError, ValueError):
                    sizes[k] = int(v)
                    added_hint = True
        if added_hint:
            _solve_linear_axes_fixpoint(lir_params, bound, sizes)
    return sizes


def validate_lir_buffer_shapes(
    kernel_name: str,
    lir_params: Sequence[Any],
    bound: Mapping[str, Any],
    sizes: Mapping[str, int],
    *,
    ragged_buffers: Sequence[str] | frozenset[str] | set[str] = (),
) -> None:
    """Validate every buffer parameter's ``ndim`` and per-axis extents before C call.

    Raises :class:`ValueError` on any rank mismatch, negative resolved extent,
    or axis length differing from the bound/inferred symbolic shape expression.
    Ragged buffer parameters (``Rows`` / ragged ``Arr`` / names in
    ``ragged_buffers``) are validated as 1D flat value storage while leaving
    row-length and offset consistency to ``CallContract`` / ``ragged_arguments``.
    """
    ragged_set = frozenset(ragged_buffers)
    for p in lir_params:
        if not p.is_buffer or p.name not in bound:
            continue
        arr = bound[p.name]
        is_ragged = (p.name in ragged_set) or _is_ragged_value(arr)
        if is_ragged:
            flat_vals = _flat_ragged_values(arr)
            shape = getattr(flat_vals, "shape", None)
            if shape is None:
                continue
            if len(shape) != 1:
                raise ValueError(
                    f"{kernel_name}(): shape mismatch for ragged buffer {p.name!r}: "
                    f"got {len(shape)} dimension(s) (shape {tuple(shape)}), "
                    "expected 1"
                )
            continue
        shape = getattr(arr, "shape", None)
        if shape is None:
            continue
        expected_rank = len(p.shape)
        if len(shape) != expected_rank:
            raise ValueError(
                f"{kernel_name}(): shape mismatch for buffer {p.name!r}: "
                f"got {len(shape)} dimension(s) (shape {tuple(shape)}), "
                f"expected {expected_rank}"
            )
        for ax, dim_expr in enumerate(p.shape):
            expected = eval_lir_shape_expr(dim_expr, sizes)
            if expected is None:
                continue
            if expected < 0:
                raise ValueError(
                    f"{kernel_name}(): negative expected extent {expected} for "
                    f"buffer {p.name!r} axis {ax} (buffer shape {tuple(shape)})"
                )
            actual = int(shape[ax])
            if actual != expected:
                raise ValueError(
                    f"{kernel_name}(): shape mismatch for buffer {p.name!r} "
                    f"axis {ax}: got extent {actual}, expected {expected} "
                    f"(buffer shape {tuple(shape)})"
                )


def validate_aot_buffer_shapes(
    kernel_name: str,
    param_specs: Sequence[Any],
    bound: Mapping[str, Any],
) -> None:
    """Validate every AOT buffer parameter's ``ndim`` and per-axis extents.

    Uses the serialized ``AOTParamSpec.shape_exprs`` from ``manifest.json``
    and the resolved scalar integer arguments in ``bound``. External C
    functions with empty ``shape_exprs`` are skipped cleanly.
    """
    sizes: dict[str, int] = {}
    for p in param_specs:
        if not p.is_buffer and p.name in bound:
            val = bound[p.name]
            if not isinstance(val, bool) and (
                isinstance(val, int) or hasattr(val, "__index__")
            ):
                with contextlib.suppress(TypeError, ValueError):
                    sizes[p.name] = int(val)

    for p in param_specs:
        if not p.is_buffer or p.numpy_dtype == "void" or not p.shape_exprs:
            continue
        arr = bound.get(p.name)
        shape = getattr(arr, "shape", None)
        if shape is None:
            continue
        expected_rank = len(p.shape_exprs)
        if len(shape) != expected_rank:
            raise ValueError(
                f"{kernel_name}(): shape mismatch for buffer {p.name!r}: "
                f"got {len(shape)} dimension(s) (shape {tuple(shape)}), "
                f"expected {expected_rank}"
            )
        for ax, expr_str in enumerate(p.shape_exprs):
            expected = eval_shape_str_expr(expr_str, sizes)
            if expected is None:
                continue
            if expected < 0:
                raise ValueError(
                    f"{kernel_name}(): negative expected extent {expected} for "
                    f"buffer {p.name!r} axis {ax} (expr={expr_str!r}, "
                    f"buffer shape {tuple(shape)})"
                )
            actual = int(shape[ax])
            if actual != expected:
                raise ValueError(
                    f"{kernel_name}(): shape mismatch for buffer {p.name!r} "
                    f"axis {ax}: got extent {actual}, expected {expected} "
                    f"(expr={expr_str!r}, buffer shape {tuple(shape)})"
                )
