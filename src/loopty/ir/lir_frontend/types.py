# SPDX-License-Identifier: MIT
"""Annotation-to-LIRType and symbolic shape expression conversions."""

from __future__ import annotations

import ast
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
