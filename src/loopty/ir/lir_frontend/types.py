# SPDX-License-Identifier: MIT
"""Annotation-to-LIRType and symbolic shape expression conversions."""

from __future__ import annotations

import ast
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from loopty.ir.lir import (
    BOOL,
    C64,
    C128,
    F32,
    F64,
    I32,
    I64,
    AddressSpace,
    LIRBinary,
    LIRConst,
    LIRExpr,
    LIRFor,
    LIRLet,
    LIRSelect,
    LIRStmt,
    LIRType,
    LIRUnary,
    LIRVar,
)


def _sort_to_lir_type(sort: Any) -> LIRType:
    """Convert a Loopty/Lanky sort, NumPy dtype, or Python type to ``LIRType``."""
    if isinstance(sort, LIRType):
        return sort
    # Handle Refined(base, ...) / FinType / etc. (avoid class descriptors like
    # numpy.generic.base when sort is a NumPy scalar type such as np.float32).
    if not isinstance(sort, type):
        base = getattr(sort, "base", None)
        if base is not None and base is not sort:
            return _sort_to_lir_type(base)
    cls_name = type(sort).__name__
    if cls_name in ("FinType", "Fin", "Distinct", "IndexSort"):
        return I64
    name = getattr(sort, "name", None)
    if isinstance(name, str):
        low = name.lower()
        if low == "real":
            return F64
        if low == "complex":
            return C128
        if low in ("int", "nat", "fin"):
            return I64
        if low == "bool":
            return BOOL
        if low in ("float32", "f32"):
            return F32
        if low in ("float64", "f64"):
            return F64
        if low in ("int32", "i32"):
            return I32
        if low in ("int64", "i64"):
            return I64
        if low in ("complex64", "c64"):
            return C64
        if low in ("complex128", "c128"):
            return C128
    return LIRType.from_dtype(sort)


def _axis_expr_to_lir(axis: Any, scalar_vars: set[str]) -> LIRExpr:
    """Convert an ``ArrType``/``ArrSpec`` symbolic axis expression to ``LIRExpr``."""
    if isinstance(axis, (int, bool)):
        return LIRConst(int(axis), I64)
    # Lanky FinType(bound)
    if hasattr(axis, "bound") and getattr(axis, "bound") is not None:
        return _axis_expr_to_lir(axis.bound, scalar_vars)
    # Pymbolic / Lanky Var
    cls_name = type(axis).__name__
    if cls_name in ("Var", "Variable", "Dim"):
        vname = str(getattr(axis, "name", axis))
        scalar_vars.add(vname)
        return LIRVar(vname, I64)
    if cls_name in ("Sum", "Add", "Difference"):
        children = tuple(getattr(axis, "children", ()))
        if not children:
            return LIRConst(0, I64)
        acc = _axis_expr_to_lir(children[0], scalar_vars)
        for ch in children[1:]:
            acc = LIRBinary("+", acc, _axis_expr_to_lir(ch, scalar_vars), I64)
        return acc
    if cls_name in ("Product", "ExplicitProduct"):
        children = tuple(getattr(axis, "children", ()))
        if not children:
            return LIRConst(1, I64)
        acc = _axis_expr_to_lir(children[0], scalar_vars)
        for ch in children[1:]:
            acc = LIRBinary("*", acc, _axis_expr_to_lir(ch, scalar_vars), I64)
        return acc
    if cls_name in ("Quotient", "FloorDiv"):
        num = getattr(axis, "numerator", None)
        den = getattr(axis, "denominator", None)
        if num is not None and den is not None:
            return LIRBinary(
                "//",
                _axis_expr_to_lir(num, scalar_vars),
                _axis_expr_to_lir(den, scalar_vars),
                I64,
            )
    # Fallback: parse rendered expression as Python AST!
    text = str(axis).strip()
    try:
        node = ast.parse(text, mode="eval").body
        return _ast_int_expr_to_lir(node, scalar_vars)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(
            f"Cannot lower array axis expression {axis!r} to LIR: {exc}"
        ) from exc


def _ast_int_expr_to_lir(node: ast.AST, scalar_vars: set[str]) -> LIRExpr:
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return LIRConst(int(node.value), I64)
    if isinstance(node, ast.Name):
        scalar_vars.add(node.id)
        return LIRVar(node.id, I64)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return LIRUnary("-", _ast_int_expr_to_lir(node.operand, scalar_vars), I64)
    if isinstance(node, ast.BinOp):
        left = _ast_int_expr_to_lir(node.left, scalar_vars)
        right = _ast_int_expr_to_lir(node.right, scalar_vars)
        op_map = {
            ast.Add: "+",
            ast.Sub: "-",
            ast.Mult: "*",
            ast.FloorDiv: "//",
            ast.Mod: "%",
        }
        op = op_map.get(type(node.op))
        if op is None:
            raise ValueError(f"Unsupported integer shape operator {type(node.op)}")
        return LIRBinary(op, left, right, I64)
    raise ValueError(f"Unsupported shape AST node: {ast.dump(node)}")


@dataclass
class _BufMeta:
    name: str
    dtype: LIRType
    shape: tuple[LIRExpr, ...]
    address_space: AddressSpace
    readonly: bool = False


def _build_canonical_step_for(
    *,
    var: str,
    start: LIRExpr,
    stop: LIRExpr,
    step: LIRExpr,
    step_const: int | None,
    body: Sequence[LIRStmt],
    fresh: Callable[[str], str],
) -> list[LIRStmt]:
    """Canonicalize negative/symbolic-step ``range(...)`` to ascending ``LIRFor``."""
    k_var = fresh(f"rev_{var}")
    start_v = fresh(f"rev_start_{var}")
    trip_v = fresh(f"rev_trip_{var}")
    start_ref = LIRVar(start_v, I64)
    k_ref = LIRVar(k_var, I64)
    pre_lets: list[LIRStmt] = [LIRLet(start_v, start, I64)]

    if step_const is not None:
        d = -step_const
        diff = LIRBinary("-", start_ref, stop, I64)
        if d == 1:
            trip_expr: LIRExpr = diff
            var_expr: LIRExpr = LIRBinary("-", start_ref, k_ref, I64)
        else:
            trip_expr = LIRBinary(
                "//",
                LIRBinary("+", diff, LIRConst(d - 1, I64), I64),
                LIRConst(d, I64),
                I64,
            )
            var_expr = LIRBinary(
                "-",
                start_ref,
                LIRBinary("*", k_ref, LIRConst(d, I64), I64),
                I64,
            )
    else:
        step_v = fresh(f"rev_step_{var}")
        step_ref = LIRVar(step_v, I64)
        pre_lets.append(LIRLet(step_v, step, I64))
        zero = LIRConst(0, I64)
        one = LIRConst(1, I64)
        pos_d = LIRSelect(
            LIRBinary(">", step_ref, zero, BOOL), step_ref, one, I64
        )
        neg_step = LIRUnary("-", step_ref, I64)
        neg_d = LIRSelect(
            LIRBinary("<", step_ref, zero, BOOL), neg_step, one, I64
        )
        pos_trip = LIRBinary(
            "//",
            LIRBinary(
                "+",
                LIRBinary("-", stop, start_ref, I64),
                LIRBinary("-", pos_d, one, I64),
                I64,
            ),
            pos_d,
            I64,
        )
        neg_trip = LIRBinary(
            "//",
            LIRBinary(
                "+",
                LIRBinary("-", start_ref, stop, I64),
                LIRBinary("-", neg_d, one, I64),
                I64,
            ),
            neg_d,
            I64,
        )
        trip_expr = LIRSelect(
            LIRBinary(">", step_ref, zero, BOOL),
            pos_trip,
            LIRSelect(LIRBinary("<", step_ref, zero, BOOL), neg_trip, zero, I64),
            I64,
        )
        var_expr = LIRBinary(
            "+", start_ref, LIRBinary("*", k_ref, step_ref, I64), I64
        )

    pre_lets.append(LIRLet(trip_v, trip_expr, I64))
    return [
        *pre_lets,
        LIRFor(
            var=k_var,
            start=LIRConst(0, I64),
            stop=LIRVar(trip_v, I64),
            step=LIRConst(1, I64),
            body=(LIRLet(var, var_expr, I64), *body),
        ),
    ]
