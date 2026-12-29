# SPDX-License-Identifier: MIT
"""Shared typed LIR AST expression helpers for ``loopty.linalg``."""

from __future__ import annotations

from typing import Any

from loopty.ir.lir import (
    LIRBinary,
    LIRCall,
    LIRCast,
    LIRConst,
    LIRExpr,
    LIRKernel,
    LIRType,
    LIRUnary,
    verify_lir,
)

__all__ = [
    "_abs_expr",
    "_add",
    "_conj_expr",
    "_div",
    "_from_real",
    "_mul",
    "_neg",
    "_norm2_expr",
    "_one",
    "_real_const",
    "_real_expr",
    "_sub",
    "_validate_dim",
    "_validate_scalar_dtype",
    "_verify_generated",
    "_zero",
]


def _validate_dim(val: int, name: str = "k") -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 1:
        raise ValueError(f"{name} must be a positive integer >= 1, got {val!r}")
    return int(val)


def _validate_scalar_dtype(dtype: Any) -> LIRType:
    dt = LIRType.from_dtype(dtype)
    if dt.is_vector or not (dt.is_float or dt.is_complex):
        raise ValueError(
            f"Expected scalar real/complex LIRType (f32/f64/complex64/complex128), "
            f"got {dtype!r}"
        )
    return dt


def _zero(dt: LIRType) -> LIRConst:
    return LIRConst(0j, dt) if dt.is_complex else LIRConst(0.0, dt)


def _one(dt: LIRType) -> LIRConst:
    return LIRConst(1.0 + 0j, dt) if dt.is_complex else LIRConst(1.0, dt)


def _real_const(value: float, dt: LIRType) -> LIRConst:
    return LIRConst(float(value), dt.component_type)


def _from_real(expr: LIRExpr, dt: LIRType) -> LIRExpr:
    if dt.is_complex:
        if expr.dtype == dt:
            return expr
        return LIRCast(expr, dt)
    if expr.dtype == dt:
        return expr
    return LIRCast(expr, dt)


def _add(a: LIRExpr, b: LIRExpr, dt: LIRType) -> LIRBinary:
    return LIRBinary("+", a, b, dt)


def _sub(a: LIRExpr, b: LIRExpr, dt: LIRType) -> LIRBinary:
    return LIRBinary("-", a, b, dt)


def _mul(a: LIRExpr, b: LIRExpr, dt: LIRType) -> LIRBinary:
    return LIRBinary("*", a, b, dt)


def _div(a: LIRExpr, b: LIRExpr, dt: LIRType) -> LIRBinary:
    return LIRBinary("/", a, b, dt)


def _neg(a: LIRExpr) -> LIRUnary:
    return LIRUnary("-", a, a.dtype)


def _conj_expr(a: LIRExpr) -> LIRExpr:
    if a.dtype.is_complex:
        return LIRUnary("conj", a, a.dtype)
    return a


def _real_expr(a: LIRExpr) -> LIRExpr:
    if a.dtype.is_complex:
        return LIRUnary("real", a, a.dtype.component_type)
    return a


def _abs_expr(a: LIRExpr) -> LIRExpr:
    if a.dtype.is_complex:
        return LIRUnary("cabs", a, a.dtype.component_type)
    return LIRCall("abs", (a,), a.dtype)


def _norm2_expr(a: LIRExpr) -> LIRExpr:
    cdt = a.dtype.component_type
    if a.dtype.is_complex:
        re = LIRUnary("real", a, cdt)
        im = LIRUnary("imag", a, cdt)
        return LIRBinary(
            "+",
            LIRBinary("*", re, re, cdt),
            LIRBinary("*", im, im, cdt),
            cdt,
        )
    return LIRBinary("*", a, a, cdt)


def _verify_generated(kernel: LIRKernel) -> LIRKernel:
    errors = verify_lir(kernel)
    if errors:
        raise RuntimeError(
            f"Internal LIR verification failed for {kernel.name!r}: "
            + "; ".join(errors)
        )
    return kernel
