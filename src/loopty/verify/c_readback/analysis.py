# SPDX-License-Identifier: MIT
"""Integer polynomial equivalence and buffer/access analysis for C99 readback."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from loopty.ir.lir import (
    LIRAlloc,
    LIRAtomic,
    LIRBinary,
    LIRCall,
    LIRCast,
    LIRConst,
    LIRExpr,
    LIRFor,
    LIRIf,
    LIRKernel,
    LIRLet,
    LIRLoad,
    LIRSelect,
    LIRStmt,
    LIRStore,
    LIRUnary,
    LIRVar,
)

from .types import (
    _INT_SCALARS,
    _INT_WIDTHS,
    CAlloc,
    CAtomic,
    CBinary,
    CCall,
    CCast,
    CConst,
    CExpr,
    CIf,
    CKernel,
    CLet,
    CLoad,
    CLoop,
    CSelect,
    CStmt,
    CStore,
    CUnary,
    CVar,
)

# ---------------------------------------------------------------------------
# Exact Multivariate Integer Polynomial Normal Form (for Bounds/Strides/Indices)
# ---------------------------------------------------------------------------

_Poly = dict[tuple[str, ...], int]


def _poly_const(c: int) -> _Poly:
    return {(): c} if c != 0 else {}


def _poly_var(name: str) -> _Poly:
    return {(name,): 1}


def _poly_add(a: _Poly, b: _Poly, sign: int = 1) -> _Poly:
    out = dict(a)
    for k, v in b.items():
        nv = out.get(k, 0) + sign * v
        if nv == 0:
            out.pop(k, None)
        else:
            out[k] = nv
    return out


def _poly_mul(a: _Poly, b: _Poly) -> _Poly:
    out: _Poly = {}
    for ka, va in a.items():
        for kb, vb in b.items():
            key = tuple(sorted((*ka, *kb)))
            nv = out.get(key, 0) + va * vb
            if nv == 0:
                out.pop(key, None)
            else:
                out[key] = nv
    return out


def _poly_sub(a: _Poly, b: _Poly) -> _Poly:
    return _poly_add(a, b, sign=-1)


def _poly_add_const(p: _Poly, c: int) -> _Poly:
    return _poly_add(p, _poly_const(c), sign=1)


def _poly_vars(p: _Poly) -> set[str]:
    vs: set[str] = set()
    for mono in p:
        vs.update(mono)
    return vs


def _remap_poly(
    poly: _Poly | None, c_names: Mapping[str, str] | None
) -> _Poly | None:
    if poly is None or not c_names:
        return poly
    remapped: _Poly = {}
    for mono, coeff in poly.items():
        key = tuple(sorted(c_names.get(v, v) for v in mono))
        remapped[key] = remapped.get(key, 0) + coeff
    return {k: v for k, v in remapped.items() if v != 0}


def _lir_to_int_poly(expr: LIRExpr) -> _Poly | None:
    if isinstance(expr, LIRConst):
        if isinstance(expr.value, bool) or not isinstance(expr.value, int):
            return None
        return _poly_const(expr.value)
    if isinstance(expr, LIRVar):
        if not expr.dtype.is_int:
            return None
        return _poly_var(expr.name)
    if isinstance(expr, LIRUnary) and expr.op == "-":
        p = _lir_to_int_poly(expr.operand)
        return None if p is None else _poly_add({}, p, sign=-1)
    if isinstance(expr, LIRBinary) and expr.op in ("+", "-", "*"):
        lp = _lir_to_int_poly(expr.left)
        rp = _lir_to_int_poly(expr.right)
        if lp is None or rp is None:
            return None
        if expr.op == "+":
            return _poly_add(lp, rp, sign=1)
        if expr.op == "-":
            return _poly_add(lp, rp, sign=-1)
        return _poly_mul(lp, rp)
    if isinstance(expr, LIRCast) and expr.dtype.is_int:
        return _lir_to_int_poly(expr.expr)
    return None


def _c_to_int_poly(expr: CExpr) -> _Poly | None:
    if isinstance(expr, CConst):
        if isinstance(expr.value, bool) or not isinstance(expr.value, int):
            return None
        return _poly_const(expr.value)
    if isinstance(expr, CVar):
        if expr.dtype not in _INT_SCALARS:
            return None
        return _poly_var(expr.name)
    if isinstance(expr, CUnary) and expr.op == "-":
        p = _c_to_int_poly(expr.operand)
        return None if p is None else _poly_add({}, p, sign=-1)
    if isinstance(expr, CBinary) and expr.op in ("+", "-", "*"):
        lp = _c_to_int_poly(expr.left)
        rp = _c_to_int_poly(expr.right)
        if lp is None or rp is None:
            return None
        if expr.op == "+":
            return _poly_add(lp, rp, sign=1)
        if expr.op == "-":
            return _poly_add(lp, rp, sign=-1)
        return _poly_mul(lp, rp)
    if isinstance(expr, CCast) and expr.dtype in _INT_SCALARS:
        return _c_to_int_poly(expr.expr)
    return None


def _has_narrow_int_subexpr(
    expr: CExpr,
    min_bits: int,
    *,
    allowed_narrow_vars: dict[str, int] | None = None,
) -> str | None:
    """Return a diagnostic if any subexpr in ``expr`` narrows below ``min_bits``."""
    if isinstance(expr, CVar):
        bits, _ = _INT_WIDTHS.get(expr.dtype, (64, True))
        if bits < min_bits:
            if allowed_narrow_vars and allowed_narrow_vars.get(expr.name) == bits:
                return None
            return (
                f"variable {expr.name!r} has narrowed type "
                f"{expr.dtype} (< {min_bits}-bit)"
            )
        return None
    if isinstance(expr, CCast):
        bits, _ = _INT_WIDTHS.get(expr.dtype, (64, True))
        if bits < min_bits:
            return (
                f"explicit cast to narrowed integer type "
                f"{expr.dtype} (< {min_bits}-bit)"
            )
        return _has_narrow_int_subexpr(
            expr.expr, min_bits, allowed_narrow_vars=allowed_narrow_vars
        )
    if isinstance(expr, CUnary):
        return _has_narrow_int_subexpr(
            expr.operand, min_bits, allowed_narrow_vars=allowed_narrow_vars
        )
    if isinstance(expr, CBinary):
        bits, _ = _INT_WIDTHS.get(expr.dtype, (64, True))
        # Allow pure constant expressions like `0 + 1` in i32 when promoted,
        # but forbid narrowing when variables are involved.
        if bits < min_bits and not (
            _is_const_only(expr.left) and _is_const_only(expr.right)
        ):
            return (
                f"binary {expr.op!r} evaluated in narrowed integer type "
                f"{expr.dtype} (< {min_bits}-bit)"
            )
        return _has_narrow_int_subexpr(
            expr.left, min_bits, allowed_narrow_vars=allowed_narrow_vars
        ) or _has_narrow_int_subexpr(
            expr.right, min_bits, allowed_narrow_vars=allowed_narrow_vars
        )
    if isinstance(expr, CLoad):
        return _has_narrow_int_subexpr(
            expr.index, min_bits, allowed_narrow_vars=allowed_narrow_vars
        )
    if isinstance(expr, CSelect):
        return _has_narrow_int_subexpr(
            expr.then_expr, min_bits, allowed_narrow_vars=allowed_narrow_vars
        ) or _has_narrow_int_subexpr(
            expr.else_expr, min_bits, allowed_narrow_vars=allowed_narrow_vars
        )
    return None


def _is_const_only(expr: CExpr) -> bool:
    if isinstance(expr, CConst):
        return True
    if isinstance(expr, CUnary):
        return _is_const_only(expr.operand)
    if isinstance(expr, CCast):
        return _is_const_only(expr.expr)
    return False


# ---------------------------------------------------------------------------
# Independent Read/Write/Loop/Reduction Extractor (on parsed CKernel)
# ---------------------------------------------------------------------------


def _analyze_parsed_kernel(
    ck: CKernel,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...], int]:
    """Return ``(reads, writes, loop_vars, reduction_ops, stmt_count)``."""
    reads: set[str] = set()
    writes: set[str] = set()
    loop_vars: list[str] = []
    reduction_ops: set[str] = set()
    scalar_allocs: set[str] = set()
    stmt_count = 0

    def walk_expr(e: CExpr) -> None:
        if isinstance(e, CLoad):
            reads.add(e.buffer)
            walk_expr(e.index)
        elif isinstance(e, CUnary):
            walk_expr(e.operand)
        elif isinstance(e, CBinary):
            walk_expr(e.left)
            walk_expr(e.right)
        elif isinstance(e, CSelect):
            walk_expr(e.cond)
            walk_expr(e.then_expr)
            walk_expr(e.else_expr)
        elif isinstance(e, CCast):
            walk_expr(e.expr)
        elif isinstance(e, CCall):
            for a in e.args:
                walk_expr(a)

    def walk_stmts(stmts: Sequence[CStmt], loop_depth: int) -> None:
        nonlocal stmt_count
        for s in stmts:
            stmt_count += 1
            if isinstance(s, CAlloc):
                if s.size is not None:
                    walk_expr(s.size)
                else:
                    scalar_allocs.add(s.name)
                if s.init is not None:
                    walk_expr(s.init)
            elif isinstance(s, CLet):
                walk_expr(s.value)
            elif isinstance(s, CStore):
                if s.index is not None:
                    writes.add(s.buffer)
                    walk_expr(s.index)
                    if s.op is not None:
                        reads.add(s.buffer)
                        reduction_ops.add(s.op)
                elif loop_depth > 0 and s.buffer in scalar_allocs:
                    if s.op is not None:
                        reduction_ops.add(s.op)
                    elif isinstance(s.value, CBinary) and s.value.op in (
                        "+",
                        "*",
                        "min",
                        "max",
                    ):
                        if (
                            isinstance(s.value.left, CVar)
                            and s.value.left.name == s.buffer
                        ) or (
                            isinstance(s.value.right, CVar)
                            and s.value.right.name == s.buffer
                        ):
                            reduction_ops.add(s.value.op)
                walk_expr(s.value)
            elif isinstance(s, CAtomic):
                writes.add(s.buffer)
                reads.add(s.buffer)
                walk_expr(s.index)
                walk_expr(s.value)
                reduction_ops.add(f"atomic_{s.op}")
            elif isinstance(s, CLoop):
                loop_vars.append(s.var)
                walk_expr(s.start)
                walk_expr(s.stop)
                walk_expr(s.step)
                walk_stmts(s.body, loop_depth + 1)
            elif isinstance(s, CIf):
                walk_expr(s.cond)
                walk_stmts(s.then_body, loop_depth)
                walk_stmts(s.else_body, loop_depth)

    walk_stmts(ck.body, loop_depth=0)
    return (
        tuple(sorted(reads)),
        tuple(sorted(writes)),
        tuple(loop_vars),
        tuple(sorted(reduction_ops)),
        stmt_count,
    )


def _analyze_lir_buffers(kernel: LIRKernel) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return ``(read_buffers, written_buffers)`` from the reference ``LIRKernel``."""
    reads: set[str] = set()
    writes: set[str] = set()
    buf_names: set[str] = {p.name for p in kernel.params if p.is_buffer}

    def walk_expr(e: LIRExpr) -> None:
        if isinstance(e, LIRLoad):
            if e.indices:
                reads.add(e.buffer)
                for idx in e.indices:
                    walk_expr(idx)
        elif isinstance(e, LIRUnary):
            walk_expr(e.operand)
        elif isinstance(e, LIRBinary):
            walk_expr(e.left)
            walk_expr(e.right)
        elif isinstance(e, LIRSelect):
            walk_expr(e.cond)
            walk_expr(e.then_val)
            walk_expr(e.else_val)
        elif isinstance(e, LIRCast):
            walk_expr(e.expr)
        elif isinstance(e, LIRCall):
            for a in e.args:
                walk_expr(a)

    def walk_stmts(stmts: Sequence[LIRStmt]) -> None:
        for s in stmts:
            if isinstance(s, LIRAlloc):
                if s.is_buffer:
                    buf_names.add(s.name)
                    for dim in s.shape:
                        walk_expr(dim)
                    if s.init is not None:
                        writes.add(s.name)
                        walk_expr(s.init)
                elif s.init is not None:
                    walk_expr(s.init)
            elif isinstance(s, LIRLet):
                walk_expr(s.value)
            elif isinstance(s, LIRStore):
                if s.indices:
                    writes.add(s.buffer)
                    for idx in s.indices:
                        walk_expr(idx)
                    if s.op is not None:
                        reads.add(s.buffer)
                walk_expr(s.value)
            elif isinstance(s, LIRAtomic):
                writes.add(s.buffer)
                reads.add(s.buffer)
                for idx in s.indices:
                    walk_expr(idx)
                walk_expr(s.value)
            elif isinstance(s, LIRFor):
                walk_expr(s.start)
                walk_expr(s.stop)
                walk_expr(s.step)
                walk_stmts(s.body)
            elif isinstance(s, LIRIf):
                walk_expr(s.cond)
                walk_stmts(s.then_body)
                walk_stmts(s.else_body)

    walk_stmts(kernel.body)
    return tuple(sorted(reads)), tuple(sorted(writes))
