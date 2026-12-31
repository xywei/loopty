# SPDX-License-Identifier: MIT
"""Structural verifier for LIR kernels (:func:`verify_lir`)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from loopty.ir.lir.affine import (
    _eval_const_int,
    _is_expr_disjoint_in_var,
    _resolve_lets_in_expr,
)
from loopty.ir.lir.nodes import (
    LIRAffineRegion,
    LIRAlloc,
    LIRAtomic,
    LIRBarrier,
    LIRBinary,
    LIRBreak,
    LIRBufferSlice,
    LIRCall,
    LIRCast,
    LIRConst,
    LIRContinue,
    LIRExpr,
    LIRFor,
    LIRForeignCall,
    LIRIf,
    LIRKernel,
    LIRKernelCall,
    LIRLet,
    LIRLoad,
    LIRReturn,
    LIRSelect,
    LIRStmt,
    LIRStore,
    LIRUnary,
    LIRVar,
    LIRWhile,
)
from loopty.ir.lir.types import (
    _ARITH_BINARY_OPS,
    _BITWISE_BINARY_OPS,
    _CMP_BINARY_OPS,
    _COMPLEX_ARITH_BINARY_OPS,
    _COMPLEX_CMP_BINARY_OPS,
    _IDENT_RE,
    _LOGIC_BINARY_OPS,
    _REGION_NAME_RE,
    _VALID_ATOMIC_OPS,
    _VALID_BINARY_OPS,
    _VALID_STORE_OPS,
    _VALID_UNARY_OPS,
    C64,
    C128,
    F32,
    I64,
    AddressSpace,
    LIRType,
)


@dataclass(frozen=True)
class _BufferInfo:
    dtype: LIRType
    rank: int
    address_space: AddressSpace
    readonly: bool
    is_scalar_alloc: bool = False
    layout: str | None = None
    is_local_alloc: bool = False
    decl_parallel_vars: frozenset[str] = frozenset()


def verify_lir(kernel: LIRKernel) -> list[str]:
    """Structurally verify an :class:`LIRKernel` and return all diagnostic errors.

    Returns an empty list when the kernel satisfies every LIR invariant:
    1. Valid kernel/parameter names without duplicates.
    2. All variables and buffers are defined in lexical scope before use.
    3. Address-space consistency across loads, stores, atomics, and barriers.
    4. Non-zero positive loop steps, valid unroll/vector-lane metadata, integer bounds.
    5. No :class:`LIRBarrier` inside non-uniform (divergent) :class:`LIRIf`.
    6. Consistent scalar/vector types and buffer ranks.
    """
    errors: list[str] = []

    if not _IDENT_RE.match(kernel.name):
        errors.append(f"Invalid kernel name: {kernel.name!r}")
    if kernel.return_type is not None and kernel.return_type.is_complex:
        errors.append(
            f"Kernel {kernel.name!r}: complex return type "
            f"{kernel.return_type.scalar!r} "
            "is not supported; pass an output buffer parameter instead"
        )

    defined_vars: dict[str, LIRType] = {}
    defined_buffers: dict[str, _BufferInfo] = {}
    seen_params: set[str] = set()
    uninit_local_bufs: set[str] = set()
    read_local_bufs: set[str] = set()
    written_local_bufs: set[str] = set()

    # Pass 1: register all scalar parameters so buffer shapes can reference them.
    for param in kernel.params:
        if not _IDENT_RE.match(param.name):
            errors.append(f"Invalid parameter name: {param.name!r}")
        if param.name in seen_params:
            errors.append(f"Duplicate parameter name: {param.name!r}")
        seen_params.add(param.name)

        if not param.is_buffer:
            defined_vars[param.name] = param.dtype
        else:
            if param.address_space is AddressSpace.PRIVATE:
                errors.append(
                    f"Buffer parameter {param.name!r} cannot use PRIVATE address space"
                )
            readonly = param.readonly or param.address_space is AddressSpace.CONSTANT
            defined_buffers[param.name] = _BufferInfo(
                dtype=param.dtype,
                rank=len(param.shape),
                address_space=param.address_space,
                readonly=readonly,
                layout=param.layout,
            )

    def check_expr(
        expr: LIRExpr,
        vars_scope: Mapping[str, LIRType],
        bufs_scope: Mapping[str, _BufferInfo],
        ctx: str,
    ) -> LIRType:
        if isinstance(expr, LIRConst):
            if expr.dtype.is_bool and not isinstance(expr.value, bool):
                errors.append(
                    f"{ctx}: bool LIRConst holds non-bool value {expr.value!r}"
                )
            elif expr.dtype.is_complex:
                if isinstance(expr.value, bool) or not isinstance(
                    expr.value, (int, float, complex)
                ):
                    errors.append(
                        f"{ctx}: complex LIRConst holds invalid value {expr.value!r}"
                    )
            elif isinstance(expr.value, complex):
                errors.append(
                    f"{ctx}: non-complex {expr.dtype.scalar} LIRConst holds complex "
                    f"value {expr.value!r}"
                )
            return expr.dtype

        if isinstance(expr, LIRVar):
            if expr.name not in vars_scope:
                errors.append(f"{ctx}: use of undefined variable {expr.name!r}")
                return expr.dtype
            declared = vars_scope[expr.name]
            if declared.scalar != expr.dtype.scalar:
                errors.append(
                    f"{ctx}: variable {expr.name!r} has declared type "
                    f"{declared.scalar}, used as {expr.dtype.scalar}"
                )
            return declared

        if isinstance(expr, LIRUnary):
            if expr.op not in _VALID_UNARY_OPS:
                errors.append(f"{ctx}: invalid unary op {expr.op!r}")
            op_ty = check_expr(expr.operand, vars_scope, bufs_scope, ctx)
            if expr.op == "!" and not op_ty.is_bool:
                errors.append(
                    f"{ctx}: logical '!' requires bool operand, got {op_ty.scalar}"
                )
            elif expr.op == "~" and (op_ty.is_float or op_ty.is_complex):
                errors.append(
                    f"{ctx}: bitwise '~' requires integer/bool operand, "
                    f"got {op_ty.scalar}"
                )
            elif expr.op == "conj":
                if not op_ty.is_complex:
                    errors.append(
                        f"{ctx}: 'conj' requires complex operand, got {op_ty.scalar}"
                    )
                elif expr.dtype.scalar != op_ty.scalar:
                    errors.append(
                        f"{ctx}: 'conj' result type {expr.dtype.scalar} must match "
                        f"operand type {op_ty.scalar}"
                    )
            elif expr.op in ("real", "imag", "cabs"):
                if not op_ty.is_complex:
                    errors.append(
                        f"{ctx}: {expr.op!r} requires complex operand, "
                        f"got {op_ty.scalar}"
                    )
                elif expr.dtype.scalar != op_ty.component_type.scalar:
                    errors.append(
                        f"{ctx}: {expr.op!r} on {op_ty.scalar} must have result type "
                        f"{op_ty.component_type.scalar}, got {expr.dtype.scalar}"
                    )
            elif expr.op == "cexp":
                if op_ty.is_complex:
                    if expr.dtype.scalar != op_ty.scalar:
                        errors.append(
                            f"{ctx}: 'cexp' on {op_ty.scalar} must return "
                            f"{op_ty.scalar}, got {expr.dtype.scalar}"
                        )
                elif op_ty.is_float:
                    expected = C64 if op_ty == F32 else C128
                    if expr.dtype.scalar != expected.scalar:
                        errors.append(
                            f"{ctx}: 'cexp' on {op_ty.scalar} must return "
                            f"{expected.scalar}, got {expr.dtype.scalar}"
                        )
                else:
                    errors.append(
                        f"{ctx}: 'cexp' requires complex or float operand, "
                        f"got {op_ty.scalar}"
                    )
            elif expr.op == "cexp_i":
                if op_ty.is_float:
                    expected = C64 if op_ty == F32 else C128
                    if expr.dtype.scalar != expected.scalar:
                        errors.append(
                            f"{ctx}: 'cexp_i' on {op_ty.scalar} must return "
                            f"{expected.scalar}, got {expr.dtype.scalar}"
                        )
                elif op_ty.is_complex:
                    if expr.dtype.scalar != op_ty.scalar:
                        errors.append(
                            f"{ctx}: 'cexp_i' on {op_ty.scalar} must return "
                            f"{op_ty.scalar}, got {expr.dtype.scalar}"
                        )
                else:
                    errors.append(
                        f"{ctx}: 'cexp_i' requires float or complex operand, "
                        f"got {op_ty.scalar}"
                    )
            elif expr.op == "-" and op_ty.is_complex:
                if expr.dtype.scalar != op_ty.scalar:
                    errors.append(
                        f"{ctx}: unary '-' on {op_ty.scalar} must return "
                        f"{op_ty.scalar}, got {expr.dtype.scalar}"
                    )
            return expr.dtype

        if isinstance(expr, LIRBinary):
            if expr.op not in _VALID_BINARY_OPS:
                errors.append(f"{ctx}: invalid binary op {expr.op!r}")
            lty = check_expr(expr.left, vars_scope, bufs_scope, ctx)
            rty = check_expr(expr.right, vars_scope, bufs_scope, ctx)
            if expr.op in _LOGIC_BINARY_OPS:
                if not lty.is_bool or not rty.is_bool:
                    errors.append(
                        f"{ctx}: logical op {expr.op!r} requires bool operands, "
                        f"got ({lty.scalar}, {rty.scalar})"
                    )
                if not expr.dtype.is_bool:
                    errors.append(
                        f"{ctx}: logical op {expr.op!r} must have bool result type, "
                        f"got {expr.dtype.scalar}"
                    )
            elif expr.op in _CMP_BINARY_OPS:
                if not expr.dtype.is_bool:
                    errors.append(
                        f"{ctx}: comparison {expr.op!r} must have bool result type, "
                        f"got {expr.dtype.scalar}"
                    )
                if lty.is_bool != rty.is_bool:
                    errors.append(
                        f"{ctx}: cannot compare {lty.scalar} with {rty.scalar}"
                    )
                if (lty.is_complex or rty.is_complex) and (
                    expr.op not in _COMPLEX_CMP_BINARY_OPS
                ):
                    errors.append(
                        f"{ctx}: ordered comparison {expr.op!r} is undefined on "
                        f"complex types ({lty.scalar}, {rty.scalar})"
                    )
            elif expr.op in _ARITH_BINARY_OPS:
                if lty.is_bool or rty.is_bool:
                    errors.append(
                        f"{ctx}: arithmetic op {expr.op!r} cannot take bool operands"
                    )
                if lty.is_complex or rty.is_complex:
                    if expr.op not in _COMPLEX_ARITH_BINARY_OPS:
                        errors.append(
                            f"{ctx}: binary op {expr.op!r} is not supported on complex "
                            f"types ({lty.scalar}, {rty.scalar})"
                        )
                    elif lty.scalar != rty.scalar:
                        # Allow matching real-component * complex mixed arithmetic.
                        c_ty = lty if lty.is_complex else rty
                        other_ty = rty if lty.is_complex else lty
                        if other_ty.scalar != c_ty.component_type.scalar:
                            errors.append(
                                f"{ctx}: mismatched types "
                                f"({lty.scalar} vs {rty.scalar}) "
                                f"in binary op {expr.op!r}"
                            )
                        elif expr.dtype.scalar != c_ty.scalar:
                            errors.append(
                                f"{ctx}: complex binary op {expr.op!r} must have "
                                f"result type {c_ty.scalar}, got {expr.dtype.scalar}"
                            )
                    elif expr.dtype.scalar != lty.scalar:
                        errors.append(
                            f"{ctx}: complex binary op {expr.op!r} must have result "
                            f"type {lty.scalar}, got {expr.dtype.scalar}"
                        )
                elif lty.scalar != rty.scalar:
                    errors.append(
                        f"{ctx}: mismatched types ({lty.scalar} vs {rty.scalar}) "
                        f"in binary op {expr.op!r}"
                    )
            elif expr.op in _BITWISE_BINARY_OPS:
                if not lty.is_int or not rty.is_int:
                    errors.append(
                        f"{ctx}: bitwise op {expr.op!r} requires integer operands, "
                        f"got ({lty.scalar}, {rty.scalar})"
                    )
                elif expr.op not in ("<<", ">>") and lty.scalar != rty.scalar:
                    errors.append(
                        f"{ctx}: mismatched types ({lty.scalar} vs {rty.scalar}) "
                        f"in binary op {expr.op!r}"
                    )
                elif expr.dtype.scalar != lty.scalar:
                    errors.append(
                        f"{ctx}: bitwise op {expr.op!r} must have result type "
                        f"{lty.scalar}, got {expr.dtype.scalar}"
                    )
            return expr.dtype

        if isinstance(expr, LIRSelect):
            cty = check_expr(expr.cond, vars_scope, bufs_scope, ctx)
            tty = check_expr(expr.then_val, vars_scope, bufs_scope, ctx)
            ety = check_expr(expr.else_val, vars_scope, bufs_scope, ctx)
            if not cty.is_bool:
                errors.append(
                    f"{ctx}: LIRSelect condition must be bool, got {cty.scalar}"
                )
            if tty.scalar != ety.scalar:
                errors.append(
                    f"{ctx}: LIRSelect branch mismatch ({tty.scalar} vs {ety.scalar})"
                )
            if expr.dtype.scalar != tty.scalar:
                errors.append(
                    f"{ctx}: LIRSelect result type {expr.dtype.scalar} does not match "
                    f"branch type {tty.scalar}"
                )
            return expr.dtype

        if isinstance(expr, LIRLoad):
            read_local_bufs.add(expr.buffer)
            info = bufs_scope.get(expr.buffer)
            if info is None:
                errors.append(f"{ctx}: load from undefined buffer {expr.buffer!r}")
                for idx in expr.indices:
                    check_expr(idx, vars_scope, bufs_scope, ctx)
                return expr.dtype
            if expr.address_space is not info.address_space:
                errors.append(
                    f"{ctx}: load from {expr.buffer!r} uses address space "
                    f"{expr.address_space.value!r}, "
                    f"expected {info.address_space.value!r}"
                )
            if len(expr.indices) != info.rank:
                errors.append(
                    f"{ctx}: load from {expr.buffer!r} has {len(expr.indices)} "
                    f"indices, expected {info.rank}"
                )
            for pos, idx in enumerate(expr.indices):
                ity = check_expr(idx, vars_scope, bufs_scope, ctx)
                if not ity.is_int:
                    errors.append(
                        f"{ctx}: index {pos} of load from {expr.buffer!r} must be "
                        f"integer, got {ity.scalar}"
                    )
            if expr.dtype.scalar != info.dtype.scalar:
                errors.append(
                    f"{ctx}: load from {expr.buffer!r} has type {expr.dtype.scalar}, "
                    f"buffer element type is {info.dtype.scalar}"
                )
            return expr.dtype

        if isinstance(expr, LIRCall):
            if not _IDENT_RE.match(expr.func):
                errors.append(f"{ctx}: invalid function name {expr.func!r}")
            arg_tys = [
                check_expr(arg, vars_scope, bufs_scope, ctx) for arg in expr.args
            ]
            fn = expr.func
            if fn == "conj":
                if len(arg_tys) != 1 or not arg_tys[0].is_complex:
                    errors.append(
                        f"{ctx}: 'conj' requires 1 complex argument, "
                        f"got {[t.scalar for t in arg_tys]}"
                    )
                elif expr.dtype.scalar != arg_tys[0].scalar:
                    errors.append(
                        f"{ctx}: 'conj' result type {expr.dtype.scalar} must match "
                        f"argument type {arg_tys[0].scalar}"
                    )
            elif fn in ("real", "creal", "imag", "cimag", "cabs"):
                if len(arg_tys) != 1 or not arg_tys[0].is_complex:
                    errors.append(
                        f"{ctx}: {fn!r} requires 1 complex argument, "
                        f"got {[t.scalar for t in arg_tys]}"
                    )
                elif expr.dtype.scalar != arg_tys[0].component_type.scalar:
                    errors.append(
                        f"{ctx}: {fn!r} on {arg_tys[0].scalar} must have result type "
                        f"{arg_tys[0].component_type.scalar}, got {expr.dtype.scalar}"
                    )
            elif fn == "abs" and len(arg_tys) == 1 and arg_tys[0].is_complex:
                if expr.dtype.scalar != arg_tys[0].component_type.scalar:
                    errors.append(
                        f"{ctx}: 'abs' on {arg_tys[0].scalar} must have result type "
                        f"{arg_tys[0].component_type.scalar}, got {expr.dtype.scalar}"
                    )
            elif fn == "cexp":
                if len(arg_tys) != 1 or not (
                    arg_tys[0].is_complex or arg_tys[0].is_float
                ):
                    errors.append(
                        f"{ctx}: 'cexp' requires 1 complex or float argument, "
                        f"got {[t.scalar for t in arg_tys]}"
                    )
                else:
                    exp_dt = (
                        arg_tys[0]
                        if arg_tys[0].is_complex
                        else (C64 if arg_tys[0] == F32 else C128)
                    )
                    if expr.dtype.scalar != exp_dt.scalar:
                        errors.append(
                            f"{ctx}: 'cexp' must have result type {exp_dt.scalar}, "
                            f"got {expr.dtype.scalar}"
                        )
            elif fn == "cexp_i":
                if len(arg_tys) != 1 or not (
                    arg_tys[0].is_float or arg_tys[0].is_complex
                ):
                    errors.append(
                        f"{ctx}: 'cexp_i' requires 1 float or complex argument, "
                        f"got {[t.scalar for t in arg_tys]}"
                    )
                else:
                    exp_dt = (
                        arg_tys[0]
                        if arg_tys[0].is_complex
                        else (C64 if arg_tys[0] == F32 else C128)
                    )
                    if expr.dtype.scalar != exp_dt.scalar:
                        errors.append(
                            f"{ctx}: 'cexp_i' must have result type {exp_dt.scalar}, "
                            f"got {expr.dtype.scalar}"
                        )
            elif fn in ("cmplx", "complex", "make_complex"):
                if not expr.dtype.is_complex:
                    errors.append(
                        f"{ctx}: {fn!r} must have complex result type, "
                        f"got {expr.dtype.scalar}"
                    )
                elif len(arg_tys) != 2 or any(
                    t.scalar != expr.dtype.component_type.scalar for t in arg_tys
                ):
                    errors.append(
                        f"{ctx}: {fn!r} requires 2 {expr.dtype.component_type.scalar} "
                        f"arguments, got {[t.scalar for t in arg_tys]}"
                    )
            return expr.dtype

        if isinstance(expr, LIRCast):
            check_expr(expr.expr, vars_scope, bufs_scope, ctx)
            return expr.dtype

        errors.append(f"{ctx}: unrecognized LIRExpr node {type(expr).__name__}")
        return I64

    # Pass 2: validate buffer parameter shapes.
    for param in kernel.params:
        for ax, dim_expr in enumerate(param.shape):
            dty = check_expr(
                dim_expr,
                defined_vars,
                defined_buffers,
                f"param {param.name}.shape[{ax}]",
            )
            if not dty.is_int:
                errors.append(
                    f"param {param.name}.shape[{ax}]: shape extent must be integer, "
                    f"got {dty.scalar}"
                )

    def check_block(
        stmts: Sequence[LIRStmt],
        vars_scope: dict[str, LIRType],
        bufs_scope: dict[str, _BufferInfo],
        in_divergent_if: bool,
        in_loop: bool = False,
        innermost_loop_parallel: bool = False,
        active_parallel: tuple[tuple[str, frozenset[str]], ...] = (),
        loop_bounds: Mapping[str, tuple[LIRExpr, LIRExpr]] | None = None,
        let_defs: Mapping[str, LIRExpr] | None = None,
    ) -> None:
        local_vars = dict(vars_scope)
        local_bufs = dict(bufs_scope)
        local_bounds: dict[str, tuple[LIRExpr, LIRExpr]] = (
            dict(loop_bounds) if loop_bounds else {}
        )
        local_lets: dict[str, LIRExpr] = dict(let_defs) if let_defs else {}
        current_par_vars = frozenset(pv for pv, _ in active_parallel)

        for stmt in stmts:
            if isinstance(stmt, LIRAlloc):
                if not _IDENT_RE.match(stmt.name):
                    errors.append(f"LIRAlloc: invalid name {stmt.name!r}")
                if stmt.address_space is AddressSpace.CONSTANT:
                    errors.append(
                        f"LIRAlloc {stmt.name!r}: cannot allocate in CONSTANT space"
                    )
                for ax, dim_expr in enumerate(stmt.shape):
                    dty = check_expr(
                        dim_expr,
                        local_vars,
                        local_bufs,
                        f"LIRAlloc {stmt.name}.shape[{ax}]",
                    )
                    if not dty.is_int:
                        errors.append(
                            f"LIRAlloc {stmt.name}.shape[{ax}]: extent must be "
                            f"integer, got {dty.scalar}"
                        )
                if stmt.init is not None:
                    ity = check_expr(
                        stmt.init, local_vars, local_bufs, f"LIRAlloc {stmt.name}.init"
                    )
                    if ity.scalar != stmt.dtype.scalar:
                        errors.append(
                            f"LIRAlloc {stmt.name!r}: init type {ity.scalar} does not "
                            f"match alloc dtype {stmt.dtype.scalar}"
                        )
                if stmt.is_buffer:
                    if stmt.init is None:
                        uninit_local_bufs.add(stmt.name)
                    local_bufs[stmt.name] = _BufferInfo(
                        dtype=stmt.dtype,
                        rank=len(stmt.shape),
                        address_space=stmt.address_space,
                        readonly=False,
                        is_local_alloc=True,
                        decl_parallel_vars=current_par_vars,
                    )
                else:
                    # Scalar alloc: LIRVar for reads, LIRStore(indices=()) for writes.
                    local_vars[stmt.name] = stmt.dtype
                    local_lets.pop(stmt.name, None)
                    local_bufs[stmt.name] = _BufferInfo(
                        dtype=stmt.dtype,
                        rank=0,
                        address_space=stmt.address_space,
                        readonly=False,
                        is_scalar_alloc=True,
                        is_local_alloc=True,
                        decl_parallel_vars=current_par_vars,
                    )

            elif isinstance(stmt, LIRLet):
                if not _IDENT_RE.match(stmt.name):
                    errors.append(f"LIRLet: invalid name {stmt.name!r}")
                vty = check_expr(
                    stmt.value, local_vars, local_bufs, f"LIRLet {stmt.name}"
                )
                if stmt.dtype is not None and stmt.dtype.scalar != vty.scalar:
                    errors.append(
                        f"LIRLet {stmt.name!r}: annotated type {stmt.dtype.scalar} "
                        f"does not match value type {vty.scalar}"
                    )
                local_vars[stmt.name] = stmt.resolved_dtype
                if stmt.resolved_dtype.is_int:
                    local_lets[stmt.name] = stmt.value
                else:
                    local_lets.pop(stmt.name, None)

            elif isinstance(stmt, LIRStore):
                written_local_bufs.add(stmt.buffer)
                ctx = f"LIRStore({stmt.buffer})"
                info = local_bufs.get(stmt.buffer)
                if info is None:
                    errors.append(f"{ctx}: store to undefined buffer {stmt.buffer!r}")
                else:
                    if info.readonly or info.address_space is AddressSpace.CONSTANT:
                        errors.append(
                            f"{ctx}: cannot store to read-only/CONSTANT "
                            f"buffer {stmt.buffer!r}"
                        )
                    if stmt.address_space is not info.address_space:
                        errors.append(
                            f"{ctx}: address space {stmt.address_space.value!r} "
                            f"mismatches buffer space {info.address_space.value!r}"
                        )
                    if len(stmt.indices) != info.rank:
                        errors.append(
                            f"{ctx}: store has {len(stmt.indices)} indices, "
                            f"expected {info.rank}"
                        )
                if stmt.op is not None and stmt.op not in _VALID_STORE_OPS:
                    errors.append(f"{ctx}: invalid compound store op {stmt.op!r}")
                for pos, idx in enumerate(stmt.indices):
                    ity = check_expr(
                        idx, local_vars, local_bufs, f"{ctx}.indices[{pos}]"
                    )
                    if not ity.is_int:
                        errors.append(
                            f"{ctx}: index {pos} must be integer, got {ity.scalar}"
                        )
                vty = check_expr(stmt.value, local_vars, local_bufs, f"{ctx}.value")
                if info is not None and vty.scalar != info.dtype.scalar:
                    errors.append(
                        f"{ctx}: value type {vty.scalar} does not match buffer "
                        f"element type {info.dtype.scalar}"
                    )
                if info is not None and info.is_local_alloc and active_parallel:
                    for p_var, outer_vars in active_parallel:
                        if p_var in info.decl_parallel_vars:
                            continue
                        if info.is_scalar_alloc or not stmt.indices:
                            errors.append(
                                f"{ctx}: unsynchronized write to enclosing scalar "
                                f"LIRAlloc {stmt.buffer!r} inside parallel "
                                f"LIRFor({p_var!r}) (data race)"
                            )
                        elif not any(
                            _is_expr_disjoint_in_var(
                                ix,
                                p_var,
                                outer_vars,
                                local_bounds,
                                local_lets,
                            )
                            for ix in stmt.indices
                        ):
                            errors.append(
                                f"{ctx}: unsynchronized write to enclosing LIRAlloc "
                                f"{stmt.buffer!r} inside parallel LIRFor({p_var!r}) "
                                "is not provably disjoint across threads (data race)"
                            )

            elif isinstance(stmt, LIRAtomic):
                written_local_bufs.add(stmt.buffer)
                ctx = f"LIRAtomic({stmt.op}, {stmt.buffer})"
                if stmt.op not in _VALID_ATOMIC_OPS:
                    errors.append(f"{ctx}: invalid atomic op {stmt.op!r}")
                if stmt.address_space not in (AddressSpace.GLOBAL, AddressSpace.SHARED):
                    errors.append(
                        f"{ctx}: atomic requires GLOBAL or SHARED address space, "
                        f"got {stmt.address_space.value!r}"
                    )
                info = local_bufs.get(stmt.buffer)
                if info is None:
                    errors.append(f"{ctx}: atomic on undefined buffer {stmt.buffer!r}")
                else:
                    if info.readonly or info.address_space is AddressSpace.CONSTANT:
                        errors.append(
                            f"{ctx}: cannot perform atomic on read-only/CONSTANT "
                            f"buffer {stmt.buffer!r}"
                        )
                    if stmt.address_space is not info.address_space:
                        errors.append(
                            f"{ctx}: address space {stmt.address_space.value!r} "
                            f"mismatches buffer space {info.address_space.value!r}"
                        )
                    if len(stmt.indices) != info.rank:
                        errors.append(
                            f"{ctx}: atomic has {len(stmt.indices)} indices, "
                            f"expected {info.rank}"
                        )
                for pos, idx in enumerate(stmt.indices):
                    ity = check_expr(
                        idx, local_vars, local_bufs, f"{ctx}.indices[{pos}]"
                    )
                    if not ity.is_int:
                        errors.append(
                            f"{ctx}: index {pos} must be integer, got {ity.scalar}"
                        )
                vty = check_expr(stmt.value, local_vars, local_bufs, f"{ctx}.value")
                if vty.is_complex or (info is not None and info.dtype.is_complex):
                    errors.append(
                        f"{ctx}: LIRAtomic is not supported on complex dtypes"
                    )
                if info is not None and vty.scalar != info.dtype.scalar:
                    errors.append(
                        f"{ctx}: value type {vty.scalar} does not match buffer "
                        f"element type {info.dtype.scalar}"
                    )
                if stmt.result_var is not None:
                    if not _IDENT_RE.match(stmt.result_var):
                        errors.append(f"{ctx}: invalid result_var {stmt.result_var!r}")
                    local_vars[stmt.result_var] = (
                        info.dtype if info is not None else vty
                    )

            elif isinstance(stmt, LIRFor):
                ctx = f"LIRFor({stmt.var})"
                if not _IDENT_RE.match(stmt.var):
                    errors.append(f"{ctx}: invalid loop variable name {stmt.var!r}")
                if stmt.var in local_bufs and not local_bufs[stmt.var].is_scalar_alloc:
                    errors.append(
                        f"{ctx}: loop variable {stmt.var!r} shadows buffer name"
                    )
                sty = check_expr(stmt.start, local_vars, local_bufs, f"{ctx}.start")
                ety = check_expr(stmt.stop, local_vars, local_bufs, f"{ctx}.stop")
                step_ty = check_expr(stmt.step, local_vars, local_bufs, f"{ctx}.step")
                if not sty.is_int:
                    errors.append(f"{ctx}: start must be integer, got {sty.scalar}")
                if not ety.is_int:
                    errors.append(f"{ctx}: stop must be integer, got {ety.scalar}")
                if not step_ty.is_int:
                    errors.append(f"{ctx}: step must be integer, got {step_ty.scalar}")
                step_const = _eval_const_int(stmt.step)
                if step_const is not None and step_const <= 0:
                    errors.append(
                        f"{ctx}: loop step must be a positive non-zero integer, "
                        f"got {step_const!r}"
                    )
                elif isinstance(stmt.step, LIRConst) and isinstance(
                    stmt.step.value, bool
                ):
                    errors.append(
                        f"{ctx}: loop step must be a positive non-zero integer, "
                        f"got {stmt.step.value!r}"
                    )
                if stmt.unroll is not None and stmt.unroll < 1:
                    errors.append(
                        f"{ctx}: unroll factor must be >= 1, got {stmt.unroll!r}"
                    )
                if stmt.vector_lanes < 1:
                    errors.append(
                        f"{ctx}: vector_lanes must be >= 1, got {stmt.vector_lanes!r}"
                    )
                if stmt.schedule_policy is not None and stmt.schedule_policy not in (
                    "static",
                    "dynamic",
                    "guided",
                    "worksteal",
                ):
                    errors.append(
                        f"{ctx}: invalid schedule_policy {stmt.schedule_policy!r}; "
                        "expected 'static', 'dynamic', 'guided', or 'worksteal'"
                    )
                if stmt.schedule_chunk is not None and (
                    isinstance(stmt.schedule_chunk, bool)
                    or not isinstance(stmt.schedule_chunk, int)
                    or stmt.schedule_chunk < 1
                ):
                    errors.append(
                        f"{ctx}: schedule_chunk must be a positive integer, "
                        f"got {stmt.schedule_chunk!r}"
                    )
                body_vars = dict(local_vars)
                body_vars[stmt.var] = sty if sty.is_int else I64
                body_lets = dict(local_lets)
                body_lets.pop(stmt.var, None)
                body_bounds = dict(local_bounds)
                body_bounds[stmt.var] = (
                    _resolve_lets_in_expr(stmt.start, local_lets),
                    _resolve_lets_in_expr(stmt.stop, local_lets),
                )
                body_parallel = (
                    (
                        *active_parallel,
                        (stmt.var, frozenset(local_vars.keys())),
                    )
                    if stmt.parallel
                    else active_parallel
                )
                check_block(
                    stmt.body,
                    body_vars,
                    local_bufs,
                    in_divergent_if,
                    in_loop=True,
                    innermost_loop_parallel=bool(stmt.parallel),
                    active_parallel=body_parallel,
                    loop_bounds=body_bounds,
                    let_defs=body_lets,
                )

            elif isinstance(stmt, LIRIf):
                cty = check_expr(stmt.cond, local_vars, local_bufs, "LIRIf.cond")
                if not cty.is_bool:
                    errors.append(f"LIRIf: condition must be bool, got {cty.scalar}")
                branch_divergent = in_divergent_if or (not stmt.uniform)
                check_block(
                    stmt.then_body,
                    local_vars,
                    local_bufs,
                    branch_divergent,
                    in_loop=in_loop,
                    innermost_loop_parallel=innermost_loop_parallel,
                    active_parallel=active_parallel,
                    loop_bounds=local_bounds,
                    let_defs=local_lets,
                )
                if stmt.else_body:
                    check_block(
                        stmt.else_body,
                        local_vars,
                        local_bufs,
                        branch_divergent,
                        in_loop=in_loop,
                        innermost_loop_parallel=innermost_loop_parallel,
                        active_parallel=active_parallel,
                        loop_bounds=local_bounds,
                        let_defs=local_lets,
                    )

            elif isinstance(stmt, LIRWhile):
                ctx = f"LIRWhile({stmt.name})" if stmt.name else "LIRWhile"
                if stmt.name is not None and not _IDENT_RE.match(stmt.name):
                    errors.append(f"{ctx}: invalid loop name {stmt.name!r}")
                cty = check_expr(stmt.cond, local_vars, local_bufs, f"{ctx}.cond")
                if not cty.is_bool:
                    errors.append(
                        f"{ctx}: condition must be bool, got {cty.scalar}"
                    )
                if stmt.max_iters is not None:
                    mty = check_expr(
                        stmt.max_iters, local_vars, local_bufs, f"{ctx}.max_iters"
                    )
                    if not mty.is_int:
                        errors.append(
                            f"{ctx}: max_iters must be integer, got {mty.scalar}"
                        )
                    if isinstance(stmt.max_iters, LIRConst):
                        if (
                            isinstance(stmt.max_iters.value, bool)
                            or stmt.max_iters.value < 0
                        ):
                            errors.append(
                                f"{ctx}: max_iters must be non-negative, "
                                f"got {stmt.max_iters.value!r}"
                            )
                loop_divergent = in_divergent_if or (not stmt.uniform)
                check_block(
                    stmt.body,
                    local_vars,
                    local_bufs,
                    loop_divergent,
                    in_loop=True,
                    innermost_loop_parallel=False,
                    active_parallel=active_parallel,
                    loop_bounds=local_bounds,
                    let_defs=local_lets,
                )

            elif isinstance(stmt, LIRKernelCall):
                ctx = f"LIRKernelCall({stmt.callee})"
                if not _IDENT_RE.match(stmt.callee):
                    errors.append(f"{ctx}: invalid callee name {stmt.callee!r}")
                for pos, arg in enumerate(stmt.args):
                    if isinstance(arg, str):
                        written_local_bufs.add(arg)
                        if arg not in local_bufs and arg not in local_vars:
                            errors.append(
                                f"{ctx}: arg {pos} references undefined "
                                f"buffer/variable {arg!r}"
                            )
                    elif isinstance(arg, LIRBufferSlice):
                        written_local_bufs.add(arg.buffer)
                        binfo = local_bufs.get(arg.buffer)
                        if binfo is None or binfo.is_scalar_alloc:
                            errors.append(
                                f"{ctx}: arg {pos} slice references undefined "
                                f"buffer {arg.buffer!r}"
                            )
                        elif len(arg.indices) > binfo.rank:
                            errors.append(
                                f"{ctx}: arg {pos} slice has {len(arg.indices)} "
                                f"leading indices for rank-{binfo.rank} buffer "
                                f"{arg.buffer!r}"
                            )
                        oty = check_expr(
                            arg.offset,
                            local_vars,
                            local_bufs,
                            f"{ctx}.args[{pos}].offset",
                        )
                        if not oty.is_int:
                            errors.append(
                                f"{ctx}: arg {pos} slice offset must be integer, "
                                f"got {oty.scalar}"
                            )
                        for i_idx, ix in enumerate(arg.indices):
                            ity = check_expr(
                                ix,
                                local_vars,
                                local_bufs,
                                f"{ctx}.args[{pos}].indices[{i_idx}]",
                            )
                            if not ity.is_int:
                                errors.append(
                                    f"{ctx}: arg {pos} slice index {i_idx} must be "
                                    f"integer, got {ity.scalar}"
                                )
                        for e_idx, ex in enumerate(arg.extent):
                            ety = check_expr(
                                ex,
                                local_vars,
                                local_bufs,
                                f"{ctx}.args[{pos}].extent[{e_idx}]",
                            )
                            if not ety.is_int:
                                errors.append(
                                    f"{ctx}: arg {pos} slice extent {e_idx} must be "
                                    f"integer, got {ety.scalar}"
                                )
                    else:
                        check_expr(arg, local_vars, local_bufs, f"{ctx}.args[{pos}]")
                if stmt.result is not None:
                    if not _IDENT_RE.match(stmt.result):
                        errors.append(f"{ctx}: invalid result name {stmt.result!r}")
                    existing_buf = local_bufs.get(stmt.result)
                    if existing_buf is not None and existing_buf.is_scalar_alloc:
                        if (
                            stmt.result_dtype is not None
                            and stmt.result_dtype.scalar != existing_buf.dtype.scalar
                        ):
                            errors.append(
                                f"{ctx}: result_dtype {stmt.result_dtype.scalar} "
                                f"mismatches scalar alloc {stmt.result!r} "
                                f"({existing_buf.dtype.scalar})"
                            )
                    elif existing_buf is not None:
                        errors.append(
                            f"{ctx}: result {stmt.result!r} shadows buffer name"
                        )
                    else:
                        if stmt.result_dtype is None:
                            errors.append(
                                f"{ctx}: result_dtype is required when binding "
                                f"fresh result variable {stmt.result!r}"
                            )
                        else:
                            local_vars[stmt.result] = stmt.result_dtype

            elif isinstance(stmt, LIRForeignCall):
                from loopty.ir.foreign import ForeignFunc

                spec = stmt.spec
                assert isinstance(spec, ForeignFunc)
                ctx = f"LIRForeignCall({spec.c_symbol})"
                if len(stmt.args) != len(spec.params):
                    errors.append(
                        f"{ctx}: expected {len(spec.params)} arguments, "
                        f"got {len(stmt.args)}"
                    )
                for pos, (fparam, arg) in enumerate(
                    zip(spec.params, stmt.args, strict=False)
                ):
                    if fparam.is_buffer:
                        bname: str | None = None
                        if isinstance(arg, str):
                            bname = arg
                        elif isinstance(arg, LIRBufferSlice):
                            bname = arg.buffer
                            binfo_sl = local_bufs.get(arg.buffer)
                            if (
                                binfo_sl is not None
                                and not binfo_sl.is_scalar_alloc
                                and len(arg.indices) > binfo_sl.rank
                            ):
                                errors.append(
                                    f"{ctx}: arg {pos} ({fparam.name!r}) slice has "
                                    f"{len(arg.indices)} leading indices for "
                                    f"rank-{binfo_sl.rank} buffer {arg.buffer!r}"
                                )
                            oty = check_expr(
                                arg.offset,
                                local_vars,
                                local_bufs,
                                f"{ctx}.args[{pos}].offset",
                            )
                            if not oty.is_int:
                                errors.append(
                                    f"{ctx}: arg {pos} ({fparam.name!r}) slice offset "
                                    f"must be integer, got {oty.scalar}"
                                )
                            for i_idx, ix in enumerate(arg.indices):
                                ity = check_expr(
                                    ix,
                                    local_vars,
                                    local_bufs,
                                    f"{ctx}.args[{pos}].indices[{i_idx}]",
                                )
                                if not ity.is_int:
                                    errors.append(
                                        f"{ctx}: arg {pos} ({fparam.name!r}) slice "
                                        f"index {i_idx} must be integer, "
                                        f"got {ity.scalar}"
                                    )
                            for e_idx, ex in enumerate(arg.extent):
                                ety = check_expr(
                                    ex,
                                    local_vars,
                                    local_bufs,
                                    f"{ctx}.args[{pos}].extent[{e_idx}]",
                                )
                                if not ety.is_int:
                                    errors.append(
                                        f"{ctx}: arg {pos} ({fparam.name!r}) slice "
                                        f"extent {e_idx} must be integer, "
                                        f"got {ety.scalar}"
                                    )
                        else:
                            errors.append(
                                f"{ctx}: buffer parameter {fparam.name!r} (arg {pos}) "
                                f"requires a buffer name or LIRBufferSlice, "
                                f"got {type(arg).__name__}"
                            )
                            continue
                        binfo = local_bufs.get(bname)
                        if binfo is None or binfo.is_scalar_alloc:
                            errors.append(
                                f"{ctx}: buffer parameter {fparam.name!r} references "
                                f"undefined buffer {bname!r}"
                            )
                        else:
                            if binfo.dtype.scalar != fparam.dtype.scalar:
                                errors.append(
                                    f"{ctx}: buffer {bname!r} has dtype "
                                    f"{binfo.dtype.scalar}, expected "
                                    f"{fparam.dtype.scalar} for {fparam.name!r}"
                                )
                            if fparam.is_written:
                                written_local_bufs.add(bname)
                                if (
                                    binfo.readonly
                                    or binfo.address_space is AddressSpace.CONSTANT
                                ):
                                    errors.append(
                                        f"{ctx}: cannot pass read-only/CONSTANT "
                                        f"buffer {bname!r} to writable foreign "
                                        f"parameter {fparam.name!r}"
                                    )
                                if binfo.is_local_alloc and active_parallel:
                                    for p_var, outer_vars in active_parallel:
                                        if p_var in binfo.decl_parallel_vars:
                                            continue
                                        if isinstance(arg, str):
                                            errors.append(
                                                f"{ctx}: writable foreign parameter "
                                                f"{fparam.name!r} writes enclosing "
                                                f"LIRAlloc {bname!r} inside parallel "
                                                f"LIRFor({p_var!r}) (data race)"
                                            )
                                        elif isinstance(arg, LIRBufferSlice):
                                            disjoint_slice = any(
                                                _is_expr_disjoint_in_var(
                                                    ix,
                                                    p_var,
                                                    outer_vars,
                                                    local_bounds,
                                                    local_lets,
                                                )
                                                for ix in arg.indices
                                            ) or (
                                                not arg.indices
                                                and _is_expr_disjoint_in_var(
                                                    arg.offset,
                                                    p_var,
                                                    outer_vars,
                                                    local_bounds,
                                                    local_lets,
                                                )
                                            )
                                            if not disjoint_slice:
                                                errors.append(
                                                    f"{ctx}: writable foreign param "
                                                    f"{fparam.name!r} writes enclosing "
                                                    f"LIRAlloc {bname!r} via "
                                                    "non-disjoint slice inside "
                                                    f"parallel LIRFor({p_var!r}) "
                                                    "(data race)"
                                                )
                            if fparam.is_read:
                                read_local_bufs.add(bname)
                            if (
                                fparam.layout in ("C", "F")
                                and binfo.layout in ("C", "F")
                                and binfo.layout != fparam.layout
                            ):
                                errors.append(
                                    f"{ctx}: buffer {bname!r} has layout "
                                    f"{binfo.layout!r}, incompatible with foreign "
                                    f"parameter {fparam.name!r} layout "
                                    f"{fparam.layout!r}"
                                )
                            if (
                                isinstance(arg, LIRBufferSlice)
                                and arg.indices
                                and binfo.layout == "F"
                                and binfo.rank > 1
                                and fparam.layout in ("C", "F")
                            ):
                                errors.append(
                                    f"{ctx}: leading-axis slice on Fortran-layout "
                                    f"buffer {bname!r} is non-contiguous for "
                                    f"parameter {fparam.name!r}"
                                )
                    else:
                        if fparam.is_char:
                            if isinstance(arg, bytes):
                                if len(arg) != 1:
                                    errors.append(
                                        f"{ctx}: char parameter {fparam.name!r} "
                                        f"requires 1-byte literal, got {arg!r}"
                                    )
                            elif isinstance(arg, (str, LIRBufferSlice)):
                                errors.append(
                                    f"{ctx}: char parameter {fparam.name!r} expects "
                                    f"1-byte bytes or integer expr, got {arg!r}"
                                )
                            else:
                                cty = check_expr(
                                    arg, local_vars, local_bufs, f"{ctx}.args[{pos}]"
                                )
                                if not cty.is_int:
                                    errors.append(
                                        f"{ctx}: char parameter {fparam.name!r} "
                                        f"requires integer/char expr, got {cty.scalar}"
                                    )
                        elif isinstance(arg, (str, bytes, LIRBufferSlice)):
                            errors.append(
                                f"{ctx}: scalar parameter {fparam.name!r} (arg {pos}) "
                                f"requires a scalar LIRExpr, got {type(arg).__name__}"
                            )
                        else:
                            sty = check_expr(
                                arg, local_vars, local_bufs, f"{ctx}.args[{pos}]"
                            )
                            if fparam.dtype.is_bool != sty.is_bool:
                                errors.append(
                                    f"{ctx}: scalar parameter {fparam.name!r} expects "
                                    f"{fparam.dtype.scalar}, got {sty.scalar}"
                                )
                            elif fparam.dtype.is_complex != sty.is_complex:
                                errors.append(
                                    f"{ctx}: scalar parameter {fparam.name!r} expects "
                                    f"{fparam.dtype.scalar}, got {sty.scalar}"
                                )
                            elif fparam.dtype.is_int and sty.is_float:
                                errors.append(
                                    f"{ctx}: integer scalar parameter {fparam.name!r} "
                                    f"cannot accept float expr {sty.scalar}"
                                )
                if stmt.result is not None:
                    if spec.return_type is None:
                        errors.append(
                            f"{ctx}: void foreign function cannot bind result "
                            f"{stmt.result!r}"
                        )
                    if not _IDENT_RE.match(stmt.result):
                        errors.append(f"{ctx}: invalid result name {stmt.result!r}")
                    existing_buf = local_bufs.get(stmt.result)
                    if existing_buf is not None and existing_buf.is_scalar_alloc:
                        if (
                            stmt.result_dtype is not None
                            and stmt.result_dtype.scalar != existing_buf.dtype.scalar
                        ):
                            errors.append(
                                f"{ctx}: result_dtype {stmt.result_dtype.scalar} "
                                f"mismatches scalar alloc {stmt.result!r} "
                                f"({existing_buf.dtype.scalar})"
                            )
                    elif existing_buf is not None:
                        errors.append(
                            f"{ctx}: result {stmt.result!r} shadows buffer name"
                        )
                    else:
                        rdt = stmt.result_dtype or spec.return_type
                        if rdt is None:
                            errors.append(
                                f"{ctx}: result_dtype is required for {stmt.result!r}"
                            )
                        else:
                            if (
                                spec.return_type is not None
                                and rdt.scalar != spec.return_type.scalar
                            ):
                                errors.append(
                                    f"{ctx}: result_dtype {rdt.scalar} mismatches "
                                    f"foreign return_type {spec.return_type.scalar}"
                                )
                            local_vars[stmt.result] = rdt

            elif isinstance(stmt, LIRAffineRegion):
                ctx = f"LIRAffineRegion({stmt.name})"
                if not _REGION_NAME_RE.match(stmt.name):
                    errors.append(f"{ctx}: invalid region name {stmt.name!r}")
                for inp in stmt.inputs:
                    if inp not in local_bufs:
                        errors.append(
                            f"{ctx}: input buffer {inp!r} is not defined in scope"
                        )
                for out_name in stmt.outputs:
                    info = local_bufs.get(out_name)
                    if info is None:
                        errors.append(
                            f"{ctx}: output buffer {out_name!r} is not defined in scope"
                        )
                    elif info.readonly or info.address_space is AddressSpace.CONSTANT:
                        errors.append(
                            f"{ctx}: output buffer {out_name!r} is read-only/CONSTANT"
                        )
                for pname in stmt.params:
                    if pname not in local_vars:
                        errors.append(
                            f"{ctx}: scalar parameter {pname!r} is not defined in scope"
                        )
                if stmt.anchor_kind == "label":
                    # Point labels do not introduce a lexical block scope: a
                    # labeled LIRLet/LIRAlloc stays visible to following stmts.
                    check_block(
                        stmt.body,
                        local_vars,
                        local_bufs,
                        in_divergent_if,
                        in_loop=in_loop,
                        innermost_loop_parallel=innermost_loop_parallel,
                        active_parallel=active_parallel,
                        loop_bounds=local_bounds,
                        let_defs=local_lets,
                    )
                    for inner_s in stmt.body:
                        if isinstance(inner_s, LIRLet):
                            local_vars[inner_s.name] = inner_s.resolved_dtype
                            if inner_s.resolved_dtype.is_int:
                                local_lets[inner_s.name] = inner_s.value
                        elif isinstance(inner_s, LIRAlloc):
                            local_bufs[inner_s.name] = _BufferInfo(
                                dtype=inner_s.dtype,
                                rank=len(inner_s.shape),
                                address_space=inner_s.address_space,
                                readonly=False,
                                is_scalar_alloc=not inner_s.is_buffer,
                                is_local_alloc=True,
                                decl_parallel_vars=current_par_vars,
                            )
                            if not inner_s.is_buffer:
                                local_vars[inner_s.name] = inner_s.dtype
                else:
                    check_block(
                        stmt.body,
                        local_vars,
                        local_bufs,
                        in_divergent_if,
                        in_loop=in_loop,
                        innermost_loop_parallel=innermost_loop_parallel,
                        active_parallel=active_parallel,
                        loop_bounds=local_bounds,
                        let_defs=local_lets,
                    )

            elif isinstance(stmt, LIRBarrier):
                if stmt.scope not in (AddressSpace.SHARED, AddressSpace.GLOBAL):
                    errors.append(
                        f"LIRBarrier: scope must be SHARED or GLOBAL, "
                        f"got {stmt.scope.value!r}"
                    )
                if in_divergent_if:
                    errors.append(
                        "LIRBarrier: barrier inside non-uniform (divergent) LIRIf"
                    )

            elif isinstance(stmt, LIRReturn):
                if active_parallel:
                    errors.append(
                        "LIRReturn: return cannot exit an enclosing parallel "
                        "LIRFor (OpenMP structured block)"
                    )
                if kernel.return_type is None:
                    if stmt.value is not None:
                        errors.append(
                            "LIRReturn: void kernel cannot return a value"
                        )
                else:
                    if stmt.value is None:
                        errors.append(
                            f"LIRReturn: kernel with return_type "
                            f"{kernel.return_type.scalar} must return a value"
                        )
                    else:
                        rty = check_expr(
                            stmt.value, local_vars, local_bufs, "LIRReturn.value"
                        )
                        if rty.scalar != kernel.return_type.scalar:
                            errors.append(
                                f"LIRReturn: return value type {rty.scalar} does not "
                                f"match kernel return_type {kernel.return_type.scalar}"
                            )

            elif isinstance(stmt, LIRBreak):
                if not in_loop:
                    errors.append(
                        "LIRBreak: break statement outside of an enclosing loop"
                    )
                elif innermost_loop_parallel:
                    errors.append(
                        "LIRBreak: break cannot exit a parallel LIRFor directly "
                        "(wrap in an inner sequential loop or use continue)"
                    )

            elif isinstance(stmt, LIRContinue):
                if not in_loop:
                    errors.append(
                        "LIRContinue: continue statement outside of an enclosing loop"
                    )

            else:
                errors.append(f"Unrecognized LIRStmt node: {type(stmt).__name__}")

    check_block(kernel.body, defined_vars, defined_buffers, in_divergent_if=False)
    for buf_name in sorted((uninit_local_bufs & read_local_bufs) - written_local_bufs):
        errors.append(
            f"Local buffer {buf_name!r} is read without ever being written "
            "(uninitialized memory / dropped producer)"
        )
    return errors
