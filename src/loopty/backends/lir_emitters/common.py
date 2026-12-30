# SPDX-License-Identifier: MIT
"""Shared verification, feature analysis, and split-complex helpers for LIR emitters.

This module imports **no** ``loopy``, **no** ``islpy``, and **no** ``re``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from loopty.backends.protocol import TargetCaps
from loopty.ir.lir import (
    I32,
    I64,
    AddressSpace,
    LIRAffineRegion,
    LIRAlloc,
    LIRAtomic,
    LIRBarrier,
    LIRBinary,
    LIRBufferSlice,
    LIRCall,
    LIRCast,
    LIRConst,
    LIRExpr,
    LIRFor,
    LIRIf,
    LIRKernel,
    LIRKernelCall,
    LIRLet,
    LIRLoad,
    LIRReturn,
    LIRSelect,
    LIRStmt,
    LIRStore,
    LIRType,
    LIRUnary,
    LIRVar,
    LIRWhile,
    verify_lir,
)

# ---------------------------------------------------------------------------
# Exceptions & Verification / Capability Gates
# ---------------------------------------------------------------------------


class LIRVerificationError(ValueError):
    """Raised when :func:`verify_lir` rejects an invalid :class:`LIRKernel`."""

    def __init__(self, kernel_name: str, errors: Sequence[str]) -> None:
        self.kernel_name = kernel_name
        self.errors = tuple(errors)
        joined = "\n  - ".join(self.errors)
        super().__init__(
            f"LIR verification failed for kernel {kernel_name!r}:\n  - {joined}"
        )


class LIRCapabilityError(ValueError):
    """Raised when an :class:`LIRKernel` exceeds target :class:`TargetCaps`."""

    def __init__(
        self, kernel_name: str, target: str, reasons: Sequence[str]
    ) -> None:
        self.kernel_name = kernel_name
        self.target = target
        self.reasons = tuple(reasons)
        joined = "\n  - ".join(self.reasons)
        super().__init__(
            f"Kernel {kernel_name!r} is incompatible with target {target!r}:\n"
            f"  - {joined}"
        )


def _require_valid_lir(kernel: LIRKernel) -> None:
    errors = verify_lir(kernel)
    if errors:
        raise LIRVerificationError(kernel.name, errors)


@dataclass(frozen=True)
class KernelFeatures:
    """Structural feature summary extracted directly from an :class:`LIRKernel`."""

    uses_f32: bool
    uses_f64: bool
    uses_i64: bool
    uses_shared_mem: bool
    uses_constant_mem: bool
    uses_barriers: bool
    uses_atomics: bool
    uses_int64_atomics: bool
    uses_f64_atomics: bool
    max_vector_lanes: int
    used_address_spaces: frozenset[AddressSpace]


def analyze_kernel_features(kernel: LIRKernel) -> KernelFeatures:
    """Walk ``kernel`` structurally to collect types, memory spaces, and ops."""
    uses_f32 = False
    uses_f64 = False
    uses_i64 = False
    uses_shared_mem = False
    uses_constant_mem = False
    uses_barriers = False
    uses_atomics = False
    uses_int64_atomics = False
    uses_f64_atomics = False
    max_vector_lanes = 1
    spaces: set[AddressSpace] = set()

    def note_type(ty: LIRType | None) -> None:
        nonlocal uses_f32, uses_f64, uses_i64, max_vector_lanes
        if ty is None:
            return
        if ty.scalar in ("f32", "complex64"):
            uses_f32 = True
        elif ty.scalar in ("f64", "complex128"):
            uses_f64 = True
        elif ty.scalar in ("i64", "u64"):
            uses_i64 = True
        if ty.lanes > max_vector_lanes:
            max_vector_lanes = ty.lanes

    def note_space(space: AddressSpace) -> None:
        nonlocal uses_shared_mem, uses_constant_mem
        spaces.add(space)
        if space is AddressSpace.SHARED:
            uses_shared_mem = True
        elif space is AddressSpace.CONSTANT:
            uses_constant_mem = True

    def walk_expr(expr: LIRExpr) -> None:
        note_type(expr.dtype)
        if isinstance(expr, LIRUnary):
            walk_expr(expr.operand)
        elif isinstance(expr, LIRBinary):
            walk_expr(expr.left)
            walk_expr(expr.right)
        elif isinstance(expr, LIRSelect):
            walk_expr(expr.cond)
            walk_expr(expr.then_val)
            walk_expr(expr.else_val)
        elif isinstance(expr, LIRLoad):
            note_space(expr.address_space)
            for idx in expr.indices:
                walk_expr(idx)
        elif isinstance(expr, LIRCall):
            for arg in expr.args:
                walk_expr(arg)
        elif isinstance(expr, LIRCast):
            walk_expr(expr.expr)

    def walk_stmts(stmts: Sequence[LIRStmt]) -> None:
        nonlocal uses_barriers, uses_atomics, uses_int64_atomics, uses_f64_atomics
        nonlocal max_vector_lanes
        for stmt in stmts:
            if isinstance(stmt, LIRAlloc):
                note_type(stmt.dtype)
                note_space(stmt.address_space)
                for dim in stmt.shape:
                    walk_expr(dim)
                if stmt.init is not None:
                    walk_expr(stmt.init)
            elif isinstance(stmt, LIRLet):
                note_type(stmt.resolved_dtype)
                walk_expr(stmt.value)
            elif isinstance(stmt, LIRStore):
                note_space(stmt.address_space)
                for idx in stmt.indices:
                    walk_expr(idx)
                walk_expr(stmt.value)
            elif isinstance(stmt, LIRAtomic):
                uses_atomics = True
                note_space(stmt.address_space)
                for idx in stmt.indices:
                    walk_expr(idx)
                walk_expr(stmt.value)
                if stmt.value.dtype.scalar in ("i64", "u64"):
                    uses_int64_atomics = True
                elif stmt.value.dtype.scalar == "f64":
                    uses_f64_atomics = True
            elif isinstance(stmt, LIRFor):
                if stmt.vector_lanes > max_vector_lanes:
                    max_vector_lanes = stmt.vector_lanes
                walk_expr(stmt.start)
                walk_expr(stmt.stop)
                walk_expr(stmt.step)
                walk_stmts(stmt.body)
            elif isinstance(stmt, LIRIf):
                walk_expr(stmt.cond)
                walk_stmts(stmt.then_body)
                walk_stmts(stmt.else_body)
            elif isinstance(stmt, LIRWhile):
                walk_expr(stmt.cond)
                if stmt.max_iters is not None:
                    walk_expr(stmt.max_iters)
                walk_stmts(stmt.body)
            elif isinstance(stmt, LIRKernelCall):
                for arg in stmt.args:
                    if isinstance(arg, LIRBufferSlice):
                        walk_expr(arg.offset)
                        for ix in arg.indices:
                            walk_expr(ix)
                        for ex in arg.extent:
                            walk_expr(ex)
                    elif not isinstance(arg, str):
                        walk_expr(arg)
                note_type(stmt.result_dtype)
            elif isinstance(stmt, LIRAffineRegion):
                walk_stmts(stmt.body)
            elif isinstance(stmt, LIRBarrier):
                uses_barriers = True
                note_space(stmt.scope)
            elif isinstance(stmt, LIRReturn):
                if stmt.value is not None:
                    walk_expr(stmt.value)

    note_type(kernel.return_type)
    for p in kernel.params:
        note_type(p.dtype)
        note_space(p.address_space)
        for dim in p.shape:
            walk_expr(dim)
    walk_stmts(kernel.body)

    return KernelFeatures(
        uses_f32=uses_f32,
        uses_f64=uses_f64,
        uses_i64=uses_i64,
        uses_shared_mem=uses_shared_mem,
        uses_constant_mem=uses_constant_mem,
        uses_barriers=uses_barriers,
        uses_atomics=uses_atomics,
        uses_int64_atomics=uses_int64_atomics,
        uses_f64_atomics=uses_f64_atomics,
        max_vector_lanes=max_vector_lanes,
        used_address_spaces=frozenset(spaces),
    )


def validate_target_compatibility(
    kernel: LIRKernel,
    caps: TargetCaps,
    *,
    features: KernelFeatures | None = None,
) -> list[str]:
    """Return all capability-mismatch diagnostics for ``kernel`` on ``caps``."""
    feat = analyze_kernel_features(kernel) if features is None else features
    reasons: list[str] = []
    if feat.uses_f64 and not caps.supports_fp64:
        reasons.append(
            f"kernel uses f64 arithmetic/storage, but target {caps.name!r} "
            "has supports_fp64=False"
        )
    if feat.uses_shared_mem and not caps.supports_shared_mem:
        reasons.append(
            f"kernel uses SHARED address space / shared barrier, but target "
            f"{caps.name!r} has supports_shared_mem=False"
        )
    return reasons


# ---------------------------------------------------------------------------
# Shared Helpers for C-like Emitters
# ---------------------------------------------------------------------------


def _const_int_value(expr: LIRExpr) -> int | None:
    if isinstance(expr, LIRConst) and expr.dtype.is_int and not isinstance(
        expr.value, bool
    ):
        return int(expr.value)
    if isinstance(expr, LIRUnary) and expr.op == "-":
        inner = _const_int_value(expr.operand)
        return None if inner is None else -inner
    return None


def _format_for_cond(
    c_var: str, stop_c: str, step_c: str, step_const: int | None
) -> str:
    """Format a C-like ``for`` bound condition for positive/negative/symbolic step."""
    if step_const is not None:
        if step_const > 0:
            return f"{c_var} < {stop_c}"
        return f"{c_var} > {stop_c}"
    return (
        f"(({step_c}) > 0 ? ({c_var} < {stop_c}) "
        f": (({step_c}) < 0 && ({c_var} > {stop_c})))"
    )


def _static_shape_product(shape: Sequence[LIRExpr]) -> int | None:
    prod = 1
    for dim in shape:
        val = _const_int_value(dim)
        if val is None or val <= 0:
            return None
        prod *= val
    return prod


#: Maximum per-thread byte budget for compile-time-constant ``PRIVATE``
#: ``LIRAlloc`` buffers in GPU emitters (:func:`emit_cuda`, :func:`emit_opencl`).
#: Dynamic-extent ``PRIVATE`` allocations and static allocations exceeding this
#: budget are rejected with :class:`LIRCapabilityError` because CUDA C++ and
#: OpenCL C forbid dynamic VLAs in private/register memory and oversized
#: per-thread arrays cause catastrophic local-memory spills.
GPU_PRIVATE_STACK_LIMIT_BYTES: int = 16 * 1024  # 16 KiB

#: Maximum byte size of a single compile-time-constant ``LIRAlloc`` buffer kept
#: on the freestanding WebAssembly stack in :func:`emit_wasm_c`.
WASM_STACK_ALLOC_LIMIT_BYTES: int = 4 * 1024  # 4 KiB

#: Cumulative byte budget for compile-time-constant ``LIRAlloc`` buffers kept
#: on the freestanding WebAssembly stack within a single kernel (default WASM
#: stacks are typically 64 KiB and freestanding WASM has no libc ``malloc``).
WASM_STACK_ALLOC_CUMULATIVE_LIMIT_BYTES: int = 16 * 1024  # 16 KiB


def _find_nonpositive_static_dim(shape: Sequence[LIRExpr]) -> int | None:
    """Return the first non-positive compile-time integer extent, if any."""
    for dim in shape:
        val = _const_int_value(dim)
        if val is not None and val <= 0:
            return val
    return None


def _validate_gpu_shared_alloc(
    kernel_name: str, target: str, stmt: LIRAlloc
) -> int | None:
    """Validate a ``SHARED`` buffer ``LIRAlloc`` for CUDA/OpenCL emission.

    Returns the positive compile-time element count for static shared arrays,
    or ``None`` for dynamic shared memory. Rejects non-positive compile-time
    extents with :class:`LIRCapabilityError`.
    """
    bad_dim = _find_nonpositive_static_dim(stmt.shape)
    if bad_dim is not None:
        raise LIRCapabilityError(
            kernel_name,
            target,
            [
                f"SHARED buffer LIRAlloc {stmt.name!r} has non-positive "
                f"compile-time extent {bad_dim}; buffer extents must be "
                "strictly positive"
            ],
        )
    return _static_shape_product(stmt.shape)


def _validate_gpu_private_alloc(
    kernel_name: str,
    target: str,
    stmt: LIRAlloc,
    used_bytes: int,
) -> tuple[int, int]:
    """Validate a non-``SHARED`` buffer ``LIRAlloc`` for CUDA/OpenCL emission.

    Returns ``(static_total, updated_used_bytes)`` when ``stmt`` is a valid
    compile-time-constant ``PRIVATE`` array within
    :data:`GPU_PRIVATE_STACK_LIMIT_BYTES`, or raises
    :class:`LIRCapabilityError`.
    """
    if stmt.address_space is AddressSpace.GLOBAL:
        raise LIRCapabilityError(
            kernel_name,
            target,
            [
                f"buffer LIRAlloc {stmt.name!r} in GLOBAL address space cannot "
                f"be allocated inside a {target} kernel; pass an explicit "
                "workspace/arena buffer as a kernel parameter instead"
            ],
        )

    bad_dim = _find_nonpositive_static_dim(stmt.shape)
    if bad_dim is not None:
        raise LIRCapabilityError(
            kernel_name,
            target,
            [
                f"PRIVATE buffer LIRAlloc {stmt.name!r} has non-positive "
                f"compile-time extent {bad_dim}; {target} private arrays "
                "require strictly positive compile-time constant extents"
            ],
        )

    static_total = _static_shape_product(stmt.shape)
    if static_total is None:
        raise LIRCapabilityError(
            kernel_name,
            target,
            [
                f"PRIVATE buffer LIRAlloc {stmt.name!r} has dynamic extent(s), "
                f"which are forbidden in {target} private/register memory "
                "(no C99 VLAs); specialize the dimension with Const[...], "
                "allocate in AddressSpace.SHARED, or pass an explicit "
                "workspace/arena buffer parameter"
            ],
        )

    nbytes = static_total * stmt.dtype.byte_width
    if nbytes > GPU_PRIVATE_STACK_LIMIT_BYTES:
        raise LIRCapabilityError(
            kernel_name,
            target,
            [
                f"PRIVATE buffer LIRAlloc {stmt.name!r} requires {nbytes} bytes "
                f"({static_total} x {stmt.dtype.scalar}), exceeding the "
                f"{GPU_PRIVATE_STACK_LIMIT_BYTES}-byte per-thread GPU private "
                "stack limit; specialize to a smaller tile with Const[...], "
                "move to AddressSpace.SHARED, or pass an explicit "
                "workspace/arena buffer parameter"
            ],
        )

    new_used = used_bytes + nbytes
    if new_used > GPU_PRIVATE_STACK_LIMIT_BYTES:
        raise LIRCapabilityError(
            kernel_name,
            target,
            [
                f"cumulative PRIVATE buffer LIRAlloc storage reaches "
                f"{new_used} bytes with {stmt.name!r} ({nbytes} bytes), "
                f"exceeding the {GPU_PRIVATE_STACK_LIMIT_BYTES}-byte per-thread "
                "GPU private stack limit; move buffers to AddressSpace.SHARED "
                "or pass an explicit workspace/arena buffer parameter"
            ],
        )
    return static_total, new_used


def _validate_wasm_c_buffer_alloc(
    kernel_name: str,
    stmt: LIRAlloc,
    used_bytes: int,
) -> tuple[int, int]:
    """Validate a buffer ``LIRAlloc`` for freestanding WASM C emission.

    Small compile-time-constant buffers (<= :data:`WASM_STACK_ALLOC_LIMIT_BYTES`
    and within :data:`WASM_STACK_ALLOC_CUMULATIVE_LIMIT_BYTES`) stay on the
    WASM stack. Dynamic-extent or oversized buffers raise
    :class:`LIRCapabilityError` rather than emitting unbounded C99 VLAs that
    overflow the tiny freestanding WASM stack.
    """
    if stmt.address_space is AddressSpace.SHARED:
        raise LIRCapabilityError(
            kernel_name,
            "wasm",
            [
                f"buffer LIRAlloc {stmt.name!r} uses SHARED address space, "
                "which is unsupported on target 'wasm'"
            ],
        )
    if stmt.address_space is AddressSpace.GLOBAL:
        raise LIRCapabilityError(
            kernel_name,
            "wasm",
            [
                f"buffer LIRAlloc {stmt.name!r} in GLOBAL address space cannot "
                "be allocated inside freestanding WASM C; pass a pre-allocated "
                "linear-memory workspace / arena_plan() buffer parameter"
            ],
        )

    bad_dim = _find_nonpositive_static_dim(stmt.shape)
    if bad_dim is not None:
        raise LIRCapabilityError(
            kernel_name,
            "wasm",
            [
                f"buffer LIRAlloc {stmt.name!r} has non-positive compile-time "
                f"extent {bad_dim}; freestanding WASM C stack arrays require "
                "strictly positive compile-time constant extents"
            ],
        )

    static_total = _static_shape_product(stmt.shape)
    if static_total is None:
        raise LIRCapabilityError(
            kernel_name,
            "wasm",
            [
                f"buffer LIRAlloc {stmt.name!r} has dynamic extent(s), which "
                "cannot safely be stack-allocated as a C99 VLA in freestanding "
                "WASM (default ~64 KiB stack, no libc malloc); specialize with "
                "Const[...] or pass a pre-allocated linear-memory workspace / "
                "arena_plan() buffer parameter"
            ],
        )

    nbytes = static_total * stmt.dtype.byte_width
    if nbytes > WASM_STACK_ALLOC_LIMIT_BYTES:
        raise LIRCapabilityError(
            kernel_name,
            "wasm",
            [
                f"buffer LIRAlloc {stmt.name!r} requires {nbytes} bytes "
                f"({static_total} x {stmt.dtype.scalar}), exceeding the "
                f"{WASM_STACK_ALLOC_LIMIT_BYTES}-byte freestanding WASM stack "
                "limit; pass a pre-allocated linear-memory workspace / "
                "arena_plan() buffer parameter"
            ],
        )

    new_used = used_bytes + nbytes
    if new_used > WASM_STACK_ALLOC_CUMULATIVE_LIMIT_BYTES:
        raise LIRCapabilityError(
            kernel_name,
            "wasm",
            [
                f"cumulative stack LIRAlloc storage reaches {new_used} bytes "
                f"with {stmt.name!r} ({nbytes} bytes), exceeding the "
                f"{WASM_STACK_ALLOC_CUMULATIVE_LIMIT_BYTES}-byte freestanding "
                "WASM stack budget; pass a pre-allocated linear-memory "
                "workspace / arena_plan() buffer parameter"
            ],
        )
    return static_total, new_used


def _format_float_literal(val: float, *, f32: bool) -> str:
    if math.isnan(val):
        return "((float)NAN)" if f32 else "((double)NAN)"
    if math.isinf(val):
        if f32:
            return "((float)INFINITY)" if val > 0 else "((float)-INFINITY)"
        return "((double)INFINITY)" if val > 0 else "((double)-INFINITY)"
    txt = repr(val)
    if "." not in txt and "e" not in txt and "E" not in txt:
        txt += ".0"
    return f"{txt}f" if f32 else txt


def _can_negate_const(expr: LIRExpr) -> bool:
    if not isinstance(expr, LIRConst) or isinstance(expr.value, (bool, complex)):
        return False
    if expr.dtype.is_float:
        return float(expr.value) < 0.0  # type: ignore[arg-type]
    iv = int(expr.value)  # type: ignore[arg-type]
    if expr.dtype == I64 and iv == -(1 << 63):
        return False
    if expr.dtype == I32 and iv == -(1 << 31):
        return False
    return iv < 0


class _SplitComplexMixin:
    """Shared SIMD-friendly split-register ``complex64``/``complex128`` lowering.

    Used by :class:`_OpenCLEmitter`, :class:`_CUDAEmitter`, and
    :class:`_WasmCEmitter` so interleaved complex buffers (``re = z[2*i]``,
    ``im = z[2*i + 1]``) lower to explicit scalar ``(re, im)`` registers with
    zero ``<complex.h>`` dependencies.
    """

    _ctmp_counter: int
    _idx_type: str
    _idx_suffix: str

    def _fresh_ctmp(self, prefix: str = "__ctmp") -> str:
        idx = self._ctmp_counter
        self._ctmp_counter += 1
        return f"{prefix}_{idx}"

    def _complex_math_fn(self, op: str, *, f32: bool) -> str:
        raise NotImplementedError

    def _emit_cabs(self, are: str, aim: str, *, f32: bool) -> str:
        fn = self._complex_math_fn("hypot", f32=f32)
        return f"{fn}({are}, {aim})"

    def _format_complex_float(self, val: float, *, f32: bool) -> str:
        return _format_float_literal(val, f32=f32)

    def _emit_expr(
        self, expr: LIRExpr, pre: list[str] | None = None, pad: str = ""
    ) -> str:
        raise NotImplementedError

    def _linear_index(
        self,
        buffer: str,
        indices: Sequence[LIRExpr],
        pre: list[str] | None = None,
        pad: str = "",
    ) -> str:
        raise NotImplementedError

    def _emit_complex_expr(
        self,
        expr: LIRExpr,
        pre: list[str],
        pad: str,
    ) -> tuple[str, str]:
        dt = expr.dtype
        f32 = dt.scalar == "complex64"
        comp_c = "float" if f32 else "double"
        zero_lit = "0.0f" if f32 else "0.0"
        s2 = f"2{self._idx_suffix}"
        s1 = f"1{self._idx_suffix}"

        if not dt.is_complex:
            val = self._emit_expr(expr, pre, pad)
            if dt.scalar not in ("f32", "f64"):
                val = f"(({comp_c})({val}))"
            return val, zero_lit

        if isinstance(expr, LIRConst):
            z = complex(expr.value)  # type: ignore[arg-type]
            return (
                self._format_complex_float(z.real, f32=f32),
                self._format_complex_float(z.imag, f32=f32),
            )

        if isinstance(expr, LIRVar):
            return f"{expr.name}_re", f"{expr.name}_im"

        if isinstance(expr, LIRLoad):
            if not expr.indices:
                return f"{expr.buffer}_re", f"{expr.buffer}_im"
            idx_c = self._linear_index(expr.buffer, expr.indices, pre, pad)
            idx_v = self._fresh_ctmp("__cidx")
            re_v = self._fresh_ctmp("__cre")
            im_v = self._fresh_ctmp("__cim")
            pre.append(
                f"{pad}const {self._idx_type} {idx_v} = ({self._idx_type})({idx_c});"
            )
            pre.append(
                f"{pad}const {comp_c} {re_v} = {expr.buffer}[{s2} * {idx_v}];"
            )
            pre.append(
                f"{pad}const {comp_c} {im_v} = {expr.buffer}[{s2} * {idx_v} + {s1}];"
            )
            return re_v, im_v

        if isinstance(expr, LIRUnary):
            if expr.op == "-":
                are, aim = self._emit_complex_expr(expr.operand, pre, pad)
                return f"(-({are}))", f"(-({aim}))"
            if expr.op == "conj":
                are, aim = self._emit_complex_expr(expr.operand, pre, pad)
                return are, f"(-({aim}))"
            if expr.op == "cexp_i":
                cos_fn = self._complex_math_fn("cos", f32=f32)
                sin_fn = self._complex_math_fn("sin", f32=f32)
                exp_fn = self._complex_math_fn("exp", f32=f32)
                if expr.operand.dtype.is_complex:
                    are, aim = self._emit_complex_expr(expr.operand, pre, pad)
                    mag_v = self._fresh_ctmp("__cmag")
                    re_v = self._fresh_ctmp("__cre")
                    im_v = self._fresh_ctmp("__cim")
                    pre.append(f"{pad}const {comp_c} {mag_v} = {exp_fn}(-({aim}));")
                    pre.append(
                        f"{pad}const {comp_c} {re_v} = {mag_v} * {cos_fn}({are});"
                    )
                    pre.append(
                        f"{pad}const {comp_c} {im_v} = {mag_v} * {sin_fn}({are});"
                    )
                    return re_v, im_v
                th_c = self._emit_expr(expr.operand, pre, pad)
                th_v = self._fresh_ctmp("__cth")
                re_v = self._fresh_ctmp("__cre")
                im_v = self._fresh_ctmp("__cim")
                pre.append(f"{pad}const {comp_c} {th_v} = {th_c};")
                pre.append(f"{pad}const {comp_c} {re_v} = {cos_fn}({th_v});")
                pre.append(f"{pad}const {comp_c} {im_v} = {sin_fn}({th_v});")
                return re_v, im_v
            if expr.op == "cexp":
                cos_fn = self._complex_math_fn("cos", f32=f32)
                sin_fn = self._complex_math_fn("sin", f32=f32)
                exp_fn = self._complex_math_fn("exp", f32=f32)
                if expr.operand.dtype.is_complex:
                    are, aim = self._emit_complex_expr(expr.operand, pre, pad)
                    mag_v = self._fresh_ctmp("__cexp")
                    re_v = self._fresh_ctmp("__cre")
                    im_v = self._fresh_ctmp("__cim")
                    pre.append(f"{pad}const {comp_c} {mag_v} = {exp_fn}({are});")
                    pre.append(
                        f"{pad}const {comp_c} {re_v} = {mag_v} * {cos_fn}({aim});"
                    )
                    pre.append(
                        f"{pad}const {comp_c} {im_v} = {mag_v} * {sin_fn}({aim});"
                    )
                    return re_v, im_v
                val_c = self._emit_expr(expr.operand, pre, pad)
                re_v = self._fresh_ctmp("__cre")
                pre.append(f"{pad}const {comp_c} {re_v} = {exp_fn}({val_c});")
                return re_v, zero_lit

        if isinstance(expr, LIRBinary):
            op = expr.op
            if not expr.left.dtype.is_complex and expr.right.dtype.is_complex:
                sc = self._emit_expr(expr.left, pre, pad)
                bre, bim = self._emit_complex_expr(expr.right, pre, pad)
                are, aim = sc, zero_lit
                if op == "+":
                    return f"({sc} + {bre})", bim
                if op == "-":
                    return f"({sc} - {bre})", f"(-({bim}))"
                if op == "*":
                    sc_v = self._fresh_ctmp("__csca")
                    re_v = self._fresh_ctmp("__cre")
                    im_v = self._fresh_ctmp("__cim")
                    pre.append(f"{pad}const {comp_c} {sc_v} = {sc};")
                    pre.append(f"{pad}const {comp_c} {re_v} = ({sc_v} * {bre});")
                    pre.append(f"{pad}const {comp_c} {im_v} = ({sc_v} * {bim});")
                    return re_v, im_v
            elif expr.left.dtype.is_complex and not expr.right.dtype.is_complex:
                are, aim = self._emit_complex_expr(expr.left, pre, pad)
                sc = self._emit_expr(expr.right, pre, pad)
                bre, bim = sc, zero_lit
                if op == "+":
                    return f"({are} + {sc})", aim
                if op == "-":
                    return f"({are} - {sc})", aim
                if op == "*":
                    sc_v = self._fresh_ctmp("__csca")
                    re_v = self._fresh_ctmp("__cre")
                    im_v = self._fresh_ctmp("__cim")
                    pre.append(f"{pad}const {comp_c} {sc_v} = {sc};")
                    pre.append(f"{pad}const {comp_c} {re_v} = ({are} * {sc_v});")
                    pre.append(f"{pad}const {comp_c} {im_v} = ({aim} * {sc_v});")
                    return re_v, im_v
                if op == "/":
                    sc_v = self._fresh_ctmp("__csca")
                    re_v = self._fresh_ctmp("__cre")
                    im_v = self._fresh_ctmp("__cim")
                    pre.append(f"{pad}const {comp_c} {sc_v} = {sc};")
                    pre.append(f"{pad}const {comp_c} {re_v} = ({are} / {sc_v});")
                    pre.append(f"{pad}const {comp_c} {im_v} = ({aim} / {sc_v});")
                    return re_v, im_v
            else:
                are, aim = self._emit_complex_expr(expr.left, pre, pad)
                bre, bim = self._emit_complex_expr(expr.right, pre, pad)

            if op == "+":
                re_v = self._fresh_ctmp("__cre")
                im_v = self._fresh_ctmp("__cim")
                pre.append(f"{pad}const {comp_c} {re_v} = ({are} + {bre});")
                pre.append(f"{pad}const {comp_c} {im_v} = ({aim} + {bim});")
                return re_v, im_v
            if op == "-":
                re_v = self._fresh_ctmp("__cre")
                im_v = self._fresh_ctmp("__cim")
                pre.append(f"{pad}const {comp_c} {re_v} = ({are} - {bre});")
                pre.append(f"{pad}const {comp_c} {im_v} = ({aim} - {bim});")
                return re_v, im_v
            if op == "*":
                re_v = self._fresh_ctmp("__cre")
                im_v = self._fresh_ctmp("__cim")
                pre.append(
                    f"{pad}const {comp_c} {re_v} = ({are} * {bre} - {aim} * {bim});"
                )
                pre.append(
                    f"{pad}const {comp_c} {im_v} = ({are} * {bim} + {aim} * {bre});"
                )
                return re_v, im_v
            if op == "/":
                den_v = self._fresh_ctmp("__cden")
                re_v = self._fresh_ctmp("__cre")
                im_v = self._fresh_ctmp("__cim")
                pre.append(
                    f"{pad}const {comp_c} {den_v} = ({bre} * {bre} + {bim} * {bim});"
                )
                pre.append(
                    f"{pad}const {comp_c} {re_v} = "
                    f"({are} * {bre} + {aim} * {bim}) / {den_v};"
                )
                pre.append(
                    f"{pad}const {comp_c} {im_v} = "
                    f"({aim} * {bre} - {are} * {bim}) / {den_v};"
                )
                return re_v, im_v

        if isinstance(expr, LIRSelect):
            cond_c = self._emit_expr(expr.cond, pre, pad)
            cond_v = self._fresh_ctmp("__ccond")
            pre.append(f"{pad}const bool {cond_v} = ({cond_c});")
            tre, tim = self._emit_complex_expr(expr.then_val, pre, pad)
            ere, eim = self._emit_complex_expr(expr.else_val, pre, pad)
            re_v = self._fresh_ctmp("__cre")
            im_v = self._fresh_ctmp("__cim")
            pre.append(f"{pad}const {comp_c} {re_v} = ({cond_v} ? ({tre}) : ({ere}));")
            pre.append(f"{pad}const {comp_c} {im_v} = ({cond_v} ? ({tim}) : ({eim}));")
            return re_v, im_v

        if isinstance(expr, LIRCall):
            fn = expr.func
            if fn in ("conj", "cexp", "cexp_i") and len(expr.args) == 1:
                return self._emit_complex_expr(
                    LIRUnary(fn, expr.args[0], expr.dtype), pre, pad
                )
            if fn in ("cmplx", "complex", "make_complex") and len(expr.args) == 2:
                re_c = self._emit_expr(expr.args[0], pre, pad)
                im_c = self._emit_expr(expr.args[1], pre, pad)
                re_v = self._fresh_ctmp("__cre")
                im_v = self._fresh_ctmp("__cim")
                pre.append(f"{pad}const {comp_c} {re_v} = ({comp_c})({re_c});")
                pre.append(f"{pad}const {comp_c} {im_v} = ({comp_c})({im_c});")
                return re_v, im_v

        if isinstance(expr, LIRCast):
            if expr.expr.dtype.is_complex:
                are, aim = self._emit_complex_expr(expr.expr, pre, pad)
                return f"(({comp_c})({are}))", f"(({comp_c})({aim}))"
            val_c = self._emit_expr(expr.expr, pre, pad)
            return f"(({comp_c})({val_c}))", zero_lit

        raise TypeError(f"Unsupported complex LIRExpr: {type(expr).__name__}")

    def _emit_complex_store(
        self,
        stmt: LIRStore,
        out: list[str],
        pad: str,
    ) -> None:
        st_pre: list[str] = []
        vre, vim = self._emit_complex_expr(stmt.value, st_pre, pad)
        comp_c = stmt.value.dtype.component_type.c_type
        s2 = f"2{self._idx_suffix}"
        s1 = f"1{self._idx_suffix}"
        if not stmt.indices:
            out.extend(st_pre)
            lhs_re = f"{stmt.buffer}_re"
            lhs_im = f"{stmt.buffer}_im"
        else:
            idx_c = self._linear_index(stmt.buffer, stmt.indices, st_pre, pad)
            idx_v = self._fresh_ctmp("__cidx")
            st_pre.append(
                f"{pad}const {self._idx_type} {idx_v} = ({self._idx_type})({idx_c});"
            )
            out.extend(st_pre)
            lhs_re = f"{stmt.buffer}[{s2} * {idx_v}]"
            lhs_im = f"{stmt.buffer}[{s2} * {idx_v} + {s1}]"
        if stmt.op is None:
            out.append(f"{pad}{lhs_re} = {vre};")
            out.append(f"{pad}{lhs_im} = {vim};")
        elif stmt.op in ("+", "-"):
            out.append(f"{pad}{lhs_re} {stmt.op}= {vre};")
            out.append(f"{pad}{lhs_im} {stmt.op}= {vim};")
        elif stmt.op == "*":
            old_re = self._fresh_ctmp("__cold_re")
            old_im = self._fresh_ctmp("__cold_im")
            out.append(f"{pad}const {comp_c} {old_re} = {lhs_re};")
            out.append(f"{pad}const {comp_c} {old_im} = {lhs_im};")
            out.append(f"{pad}{lhs_re} = ({old_re} * {vre} - {old_im} * {vim});")
            out.append(f"{pad}{lhs_im} = ({old_re} * {vim} + {old_im} * {vre});")
        elif stmt.op == "/":
            old_re = self._fresh_ctmp("__cold_re")
            old_im = self._fresh_ctmp("__cold_im")
            den_v = self._fresh_ctmp("__cden")
            out.append(f"{pad}const {comp_c} {old_re} = {lhs_re};")
            out.append(f"{pad}const {comp_c} {old_im} = {lhs_im};")
            out.append(
                f"{pad}const {comp_c} {den_v} = ({vre} * {vre} + {vim} * {vim});"
            )
            out.append(
                f"{pad}{lhs_re} = ({old_re} * {vre} + {old_im} * {vim}) / {den_v};"
            )
            out.append(
                f"{pad}{lhs_im} = ({old_im} * {vre} - {old_re} * {vim}) / {den_v};"
            )
