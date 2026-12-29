# SPDX-License-Identifier: MIT
"""Shared typed LIR AST builders for ``loopty.special``."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from loopty.ir.lir import (
    AddressSpace,
    LIRAlloc,
    LIRBinary,
    LIRConst,
    LIRExpr,
    LIRKernel,
    LIRLet,
    LIRStmt,
    LIRStore,
    LIRType,
    LIRVar,
    verify_lir,
)

__all__ = [
    "_add",
    "_div",
    "_emit_clenshaw_const",
    "_fconst",
    "_mul",
    "_sub",
    "_validate_float_dtype",
    "_validate_order_p",
    "_validate_real_or_complex_dtype",
    "_verify_generated",
    "_zero",
]


def _validate_order_p(order_p: int, name: str = "order_p") -> int:
    if isinstance(order_p, bool) or not isinstance(order_p, int) or order_p < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {order_p!r}")
    return int(order_p)


def _validate_float_dtype(dtype: Any) -> LIRType:
    dt = LIRType.from_dtype(dtype)
    if not dt.is_float or dt.is_vector:
        raise ValueError(f"Expected scalar real LIRType (F32/F64), got {dtype!r}")
    return dt


def _validate_real_or_complex_dtype(dtype: Any) -> LIRType:
    dt = LIRType.from_dtype(dtype)
    if dt.is_vector or not (dt.is_float or dt.is_complex):
        raise ValueError(
            f"Expected scalar real/complex LIRType (F32/F64/C64/C128), got {dtype!r}"
        )
    return dt


def _fconst(value: float, dt: LIRType) -> LIRConst:
    return LIRConst(float(value), dt)


def _zero(dt: LIRType) -> LIRConst:
    return LIRConst(0j, dt) if dt.is_complex else LIRConst(0.0, dt)


def _add(a: LIRExpr, b: LIRExpr, dt: LIRType) -> LIRBinary:
    return LIRBinary("+", a, b, dt)


def _sub(a: LIRExpr, b: LIRExpr, dt: LIRType) -> LIRBinary:
    return LIRBinary("-", a, b, dt)


def _mul(a: LIRExpr, b: LIRExpr, dt: LIRType) -> LIRBinary:
    return LIRBinary("*", a, b, dt)


def _div(a: LIRExpr, b: LIRExpr, dt: LIRType) -> LIRBinary:
    return LIRBinary("/", a, b, dt)


def _emit_clenshaw_const(
    coeffs: Sequence[float],
    u_expr: LIRExpr,
    result_var: str,
    dt: LIRType,
    *,
    prefix: str,
) -> tuple[LIRStmt, ...]:
    """Emit register-resident Clenshaw evaluation of ``sum c_k T_k(u)``."""
    priv = AddressSpace.PRIVATE
    n = len(coeffs)
    if n == 0:
        return (LIRLet(result_var, _fconst(0.0, dt), dt),)
    if n == 1:
        return (LIRLet(result_var, _fconst(coeffs[0], dt), dt),)

    two_u_name = f"{prefix}_2u"
    b1_name = f"{prefix}_b1"
    b2_name = f"{prefix}_b2"
    tmp_name = f"{prefix}_b0"
    two_u_v = LIRVar(two_u_name, dt)
    b1_v = LIRVar(b1_name, dt)
    b2_v = LIRVar(b2_name, dt)
    tmp_v = LIRVar(tmp_name, dt)

    stmts: list[LIRStmt] = [
        LIRLet(two_u_name, _mul(_fconst(2.0, dt), u_expr, dt), dt),
        LIRAlloc(
            b1_name, dt, shape=(), address_space=priv, init=_fconst(coeffs[-1], dt)
        ),
        LIRAlloc(b2_name, dt, shape=(), address_space=priv, init=_fconst(0.0, dt)),
        LIRAlloc(tmp_name, dt, shape=(), address_space=priv, init=_fconst(0.0, dt)),
    ]
    for k in range(n - 2, 0, -1):
        # b0 = 2*u*b1 - b2 + c_k
        stmts.append(
            LIRStore(
                tmp_name,
                (),
                _add(
                    _sub(_mul(two_u_v, b1_v, dt), b2_v, dt),
                    _fconst(coeffs[k], dt),
                    dt,
                ),
                priv,
            )
        )
        stmts.append(LIRStore(b2_name, (), b1_v, priv))
        stmts.append(LIRStore(b1_name, (), tmp_v, priv))
    stmts.append(
        LIRLet(
            result_var,
            _add(_sub(_mul(u_expr, b1_v, dt), b2_v, dt), _fconst(coeffs[0], dt), dt),
            dt,
        )
    )
    return tuple(stmts)


def _verify_generated(kernel: LIRKernel) -> LIRKernel:
    errors = verify_lir(kernel)
    if errors:
        raise RuntimeError(
            f"Internal LIR verification failed for {kernel.name!r}: "
            + "; ".join(errors)
        )
    return kernel
