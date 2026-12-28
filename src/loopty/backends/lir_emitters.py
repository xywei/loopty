# SPDX-License-Identifier: MIT
"""Multi-target zero-``loopy`` emitters consuming structured :class:`LIRKernel`.

Phase 2B of Architecture RFC #971 (``Term -> Schedule -> LIR -> Target``):

- **OpenCL C emitter** (:func:`emit_opencl`): emits ``__kernel void ...`` with
  explicit ``__global`` / ``__local`` / ``__constant`` address-space qualifiers,
  ``barrier(CLK_LOCAL_MEM_FENCE)`` / ``barrier(CLK_GLOBAL_MEM_FENCE)``,
  ``get_global_id(...)`` grid-stride mapping for ``LIRFor(parallel=True)``,
  conditional ``cl_khr_fp64`` enablement, and OpenCL atomics.
- **CUDA C++ emitter** (:func:`emit_cuda`): emits ``extern "C" __global__ void``,
  static and dynamic ``__shared__`` allocations, ``__syncthreads()``,
  ``blockIdx.* * blockDim.* + threadIdx.*`` mapping for ``LIRFor(parallel=True)``,
  and ``atomicAdd`` / ``atomicMax`` / ``atomicMin`` / bitwise atomics.
- **Freestanding WebAssembly C99 + SIMD128 emitter** (:func:`emit_wasm_c`):
  emits zero-libc freestanding C99 with ``__attribute__((export_name(...)))``
  and direct AST-driven ``wasm_simd128.h`` intrinsics for vectorizable
  ``LIRFor(vector_lanes=...)`` loops (zero regex matching on C text).
- **WebAssembly Text (WAT) emitter** (:func:`emit_wasm_wat`): emits structured
  S-expression ``(module ...)`` WAT directly from :class:`LIRKernel`.
- **Capability-gated target dispatcher** (:func:`emit_for_target`,
  :func:`emit_target`) and :class:`LIRTargetAdapter` implementing
  :class:`~loopty.backends.protocol.Backend` for direct zero-``loopy`` source
  emission.

This module imports **no** ``loopy``, **no** ``islpy``, and **no** ``re``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from loopty.backends.protocol import (
    DEFAULT_REGISTRY,
    BackendRegistry,
    TargetCaps,
)
from loopty.ir.lir import (
    F32,
    F64,
    I32,
    I64,
    U32,
    U64,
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
    emit_c,
    verify_lir,
)

__all__ = [
    "KernelFeatures",
    "LIRCapabilityError",
    "LIRTargetAdapter",
    "LIRVerificationError",
    "analyze_kernel_features",
    "emit_cuda",
    "emit_for_target",
    "emit_opencl",
    "emit_target",
    "emit_wasm_c",
    "emit_wasm_wat",
    "validate_target_compatibility",
]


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
    return None


def _static_shape_product(shape: Sequence[LIRExpr]) -> int | None:
    prod = 1
    for dim in shape:
        val = _const_int_value(dim)
        if val is None or val <= 0:
            return None
        prod *= val
    return prod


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


_CUDA_MATH_F32: dict[str, str] = {
    "abs": "fabsf",
    "fabs": "fabsf",
    "sqrt": "sqrtf",
    "exp": "expf",
    "exp2": "exp2f",
    "log": "logf",
    "log2": "log2f",
    "log10": "log10f",
    "sin": "sinf",
    "cos": "cosf",
    "tan": "tanf",
    "asin": "asinf",
    "acos": "acosf",
    "atan": "atanf",
    "atan2": "atan2f",
    "sinh": "sinhf",
    "cosh": "coshf",
    "tanh": "tanhf",
    "floor": "floorf",
    "ceil": "ceilf",
    "erf": "erff",
    "erfc": "erfcf",
    "fmin": "fminf",
    "fmax": "fmaxf",
    "pow": "powf",
}

_CUDA_MATH_F64: dict[str, str] = {
    "abs": "fabs",
    "fabs": "fabs",
    "sqrt": "sqrt",
    "exp": "exp",
    "exp2": "exp2",
    "log": "log",
    "log2": "log2",
    "log10": "log10",
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "asin": "asin",
    "acos": "acos",
    "atan": "atan",
    "atan2": "atan2",
    "sinh": "sinh",
    "cosh": "cosh",
    "tanh": "tanh",
    "floor": "floor",
    "ceil": "ceil",
    "erf": "erf",
    "erfc": "erfc",
    "fmin": "fmin",
    "fmax": "fmax",
    "pow": "pow",
}


# ---------------------------------------------------------------------------
# 1. OpenCL C Emitter: emit_opencl(kernel) -> str
# ---------------------------------------------------------------------------

_OPENCL_SCALAR_TYPE: dict[str, str] = {
    "f32": "float",
    "f64": "double",
    "i32": "int",
    "i64": "long",
    "u32": "uint",
    "u64": "ulong",
    "bool": "bool",
    "complex64": "float",
    "complex128": "double",
}

_OPENCL_SPACE_QUAL: dict[AddressSpace, str] = {
    AddressSpace.GLOBAL: "__global",
    AddressSpace.SHARED: "__local",
    AddressSpace.CONSTANT: "__constant",
    AddressSpace.PRIVATE: "",
}

_OPENCL_GENERIC_MATH = frozenset(
    {
        "fabs",
        "sqrt",
        "exp",
        "exp2",
        "log",
        "log2",
        "log10",
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "atan2",
        "sinh",
        "cosh",
        "tanh",
        "floor",
        "ceil",
        "erf",
        "erfc",
        "fmin",
        "fmax",
        "pow",
    }
)


class _OpenCLEmitter(_SplitComplexMixin):
    """Structured OpenCL C code generator consuming :class:`LIRKernel`."""

    _idx_type = "long"
    _idx_suffix = "L"

    def __init__(
        self,
        kernel: LIRKernel,
        features: KernelFeatures,
        *,
        map_parallel: bool = True,
    ) -> None:
        self.kernel = kernel
        self.features = features
        self.map_parallel = map_parallel
        self.buffer_shapes: dict[str, tuple[LIRExpr, ...]] = {}
        self.buffer_dtypes: dict[str, LIRType] = {}
        self.scalar_dtypes: dict[str, LIRType] = {}
        self.helpers: set[str] = set()
        self.dynamic_local_params: list[tuple[str, LIRType]] = []
        self._seen_dynamic_locals: set[str] = set()
        self._ctmp_counter = 0

        for p in kernel.params:
            if p.is_buffer:
                self.buffer_shapes[p.name] = p.shape
                self.buffer_dtypes[p.name] = p.dtype
            else:
                self.scalar_dtypes[p.name] = p.dtype

    def _complex_math_fn(self, op: str, *, f32: bool) -> str:
        return op

    def _ocl_type(self, ty: LIRType) -> str:
        return _OPENCL_SCALAR_TYPE[ty.scalar]

    def _emit_const(self, expr: LIRConst) -> str:
        val = expr.value
        sc = expr.dtype.scalar
        if sc == "bool":
            return "true" if bool(val) else "false"
        if sc == "f64":
            return _format_float_literal(float(val), f32=False)  # type: ignore[arg-type]
        if sc == "f32":
            return _format_float_literal(float(val), f32=True)  # type: ignore[arg-type]
        iv = int(val)  # type: ignore[arg-type]
        if sc == "i64":
            if iv == -(1 << 63):
                return "(-9223372036854775807L - 1L)"
            return f"{iv}L"
        if sc == "i32":
            if iv == -(1 << 31):
                return "(-2147483647 - 1)"
            return f"{iv}"
        if sc == "u64":
            return f"{iv}UL"
        if sc == "u32":
            return f"{iv}U"
        return str(val)

    def _linear_index(
        self,
        buffer: str,
        indices: Sequence[LIRExpr],
        pre: list[str] | None = None,
        pad: str = "",
    ) -> str:
        if len(indices) == 1:
            return self._emit_expr(indices[0], pre, pad)
        shape = self.buffer_shapes.get(buffer, ())
        acc = self._emit_expr(indices[0], pre, pad)
        for k in range(1, len(indices)):
            stride_expr = (
                self._emit_expr(shape[k], pre, pad) if k < len(shape) else "1L"
            )
            idx_expr = self._emit_expr(indices[k], pre, pad)
            acc = f"(({acc}) * ({stride_expr}) + ({idx_expr}))"
        return acc

    def _emit_expr(
        self,
        expr: LIRExpr,
        pre: list[str] | None = None,
        pad: str = "",
    ) -> str:
        if isinstance(expr, LIRConst):
            return self._emit_const(expr)
        if isinstance(expr, LIRVar):
            return expr.name
        if isinstance(expr, LIRUnary):
            if expr.op in ("real", "imag", "cabs"):
                buf = pre if pre is not None else []
                are, aim = self._emit_complex_expr(expr.operand, buf, pad)
                if expr.op == "real":
                    return are
                if expr.op == "imag":
                    return aim
                return self._emit_cabs(are, aim, f32=(expr.dtype == F32))
            inner = self._emit_expr(expr.operand, pre, pad)
            return f"({expr.op}({inner}))"
        if isinstance(expr, LIRBinary):
            if expr.left.dtype.is_complex or expr.right.dtype.is_complex:
                buf = pre if pre is not None else []
                lre, lim = self._emit_complex_expr(expr.left, buf, pad)
                rre, rim = self._emit_complex_expr(expr.right, buf, pad)
                if expr.op == "==":
                    return f"(({lre} == {rre}) && ({lim} == {rim}))"
                if expr.op == "!=":
                    return f"(({lre} != {rre}) || ({lim} != {rim}))"
                raise TypeError(
                    f"Unsupported complex scalar binary op in emit_opencl: {expr.op!r}"
                )
            lhs = self._emit_expr(expr.left, pre, pad)
            rhs = self._emit_expr(expr.right, pre, pad)
            op = expr.op
            if op == "//":
                if expr.dtype.is_float:
                    return f"floor(({lhs}) / ({rhs}))"
                self.helpers.add("floordiv_i64")
                return f"loopty_floordiv_i64((long)({lhs}), (long)({rhs}))"
            if op == "%":
                if expr.dtype.is_float:
                    return f"fmod({lhs}, {rhs})"
                self.helpers.add("mod_i64")
                return f"loopty_mod_i64((long)({lhs}), (long)({rhs}))"
            if op == "min":
                if expr.dtype.is_float:
                    return f"fmin({lhs}, {rhs})"
                return f"min({lhs}, {rhs})"
            if op == "max":
                if expr.dtype.is_float:
                    return f"fmax({lhs}, {rhs})"
                return f"max({lhs}, {rhs})"
            if op == "pow":
                if expr.dtype.is_float:
                    return f"pow({lhs}, {rhs})"
                return f"pow((double)({lhs}), (double)({rhs}))"
            if op == "+" and _can_negate_const(expr.right):
                assert isinstance(expr.right, LIRConst)
                pos_rhs = self._emit_const(
                    LIRConst(-expr.right.value, expr.right.dtype)  # type: ignore[operator]
                )
                return f"({lhs} - {pos_rhs})"
            return f"({lhs} {op} {rhs})"
        if isinstance(expr, LIRSelect):
            c = self._emit_expr(expr.cond, pre, pad)
            t = self._emit_expr(expr.then_val, pre, pad)
            e = self._emit_expr(expr.else_val, pre, pad)
            return f"(({c}) ? ({t}) : ({e}))"
        if isinstance(expr, LIRLoad):
            if not expr.indices:
                return expr.buffer
            idx = self._linear_index(expr.buffer, expr.indices, pre, pad)
            return f"{expr.buffer}[{idx}]"
        if isinstance(expr, LIRCall):
            if expr.func in ("real", "creal") and len(expr.args) == 1:
                buf = pre if pre is not None else []
                are, _aim = self._emit_complex_expr(expr.args[0], buf, pad)
                return are
            if expr.func in ("imag", "cimag") and len(expr.args) == 1:
                buf = pre if pre is not None else []
                _are, aim = self._emit_complex_expr(expr.args[0], buf, pad)
                return aim
            if (
                expr.func in ("cabs", "abs")
                and len(expr.args) == 1
                and expr.args[0].dtype.is_complex
            ):
                buf = pre if pre is not None else []
                are, aim = self._emit_complex_expr(expr.args[0], buf, pad)
                return self._emit_cabs(are, aim, f32=(expr.dtype == F32))
            call_args: list[str] = []
            for a in expr.args:
                if a.dtype.is_complex:
                    buf = pre if pre is not None else []
                    are, aim = self._emit_complex_expr(a, buf, pad)
                    call_args.extend((are, aim))
                else:
                    call_args.append(self._emit_expr(a, pre, pad))
            args_c = ", ".join(call_args)
            if expr.func == "abs":
                if expr.dtype.is_float:
                    return f"fabs({args_c})"
                return f"(({self._ocl_type(expr.dtype)})abs({args_c}))"
            if expr.func in _OPENCL_GENERIC_MATH:
                return f"{expr.func}({args_c})"
            return f"{expr.func}({args_c})"
        if isinstance(expr, LIRCast):
            if expr.expr.dtype.is_complex:
                buf = pre if pre is not None else []
                are, _aim = self._emit_complex_expr(expr.expr, buf, pad)
                return f"(({self._ocl_type(expr.dtype)})({are}))"
            inner = self._emit_expr(expr.expr, pre, pad)
            return f"(({self._ocl_type(expr.dtype)})({inner}))"
        raise TypeError(f"Unsupported LIRExpr in emit_opencl: {type(expr).__name__}")

    def _emit_atomic(self, stmt: LIRAtomic, out: list[str], pad: str) -> None:
        idx_c = self._linear_index(stmt.buffer, stmt.indices)
        addr = f"&{stmt.buffer}[{idx_c}]"
        val_c = self._emit_expr(stmt.value)
        ty = stmt.value.dtype
        space_tag = "local" if stmt.address_space is AddressSpace.SHARED else "global"
        prefix = (
            f"const {self._ocl_type(ty)} {stmt.result_var} = "
            if stmt.result_var is not None
            else ""
        )

        if ty in (I32, U32):
            fn = f"atomic_{stmt.op}"
            out.append(f"{pad}{prefix}{fn}({addr}, {val_c});")
            return
        if ty in (I64, U64):
            fn = f"atom_{stmt.op}"
            out.append(f"{pad}{prefix}{fn}({addr}, {val_c});")
            return
        if ty in (F32, F64):
            key = f"atomic_{stmt.op}_{ty.scalar}_{space_tag}"
            self.helpers.add(key)
            out.append(f"{pad}{prefix}loopty_{key}({addr}, {val_c});")
            return
        raise TypeError(f"Unsupported atomic dtype in OpenCL: {ty}")

    def _emit_block(
        self,
        stmts: Sequence[LIRStmt],
        out: list[str],
        indent: int,
        parallel_depth: int,
    ) -> None:
        pad = "    " * indent
        for stmt in stmts:
            if isinstance(stmt, LIRAlloc):
                if stmt.is_buffer:
                    self.buffer_shapes[stmt.name] = stmt.shape
                    self.buffer_dtypes[stmt.name] = stmt.dtype
                    static_total = _static_shape_product(stmt.shape)
                    ty_c = self._ocl_type(stmt.dtype)
                    is_cpx = stmt.dtype.is_complex
                    if stmt.address_space is AddressSpace.SHARED:
                        if static_total is not None:
                            decl_n = 2 * static_total if is_cpx else static_total
                            out.append(
                                f"{pad}__local {ty_c} {stmt.name}[{decl_n}];"
                            )
                            total_expr = f"{static_total}L"
                        else:
                            if stmt.name not in self._seen_dynamic_locals:
                                self._seen_dynamic_locals.add(stmt.name)
                                self.dynamic_local_params.append(
                                    (stmt.name, stmt.dtype)
                                )
                            total_expr = " * ".join(
                                f"({self._emit_expr(s)})" for s in stmt.shape
                            )
                            out.append(
                                f"{pad}/* dynamic __local buffer {stmt.name} "
                                f"(passed as kernel param) */"
                            )
                        if stmt.init is not None:
                            iv = f"__init_{stmt.name}"
                            if is_cpx:
                                ipre: list[str] = []
                                ire, iim = self._emit_complex_expr(stmt.init, ipre, pad)
                                out.extend(ipre)
                                out.append(
                                    f"{pad}for (long {iv} = (long)get_local_id(0); "
                                    f"{iv} < ({total_expr}); "
                                    f"{iv} += (long)get_local_size(0)) {{"
                                )
                                out.append(f"{pad}    {stmt.name}[2L * {iv}] = {ire};")
                                out.append(
                                    f"{pad}    {stmt.name}[2L * {iv} + 1L] = {iim};"
                                )
                                out.append(f"{pad}}}")
                                out.append(f"{pad}barrier(CLK_LOCAL_MEM_FENCE);")
                            else:
                                ipre = []
                                init_c = self._emit_expr(stmt.init, ipre, pad)
                                out.extend(ipre)
                                out.append(
                                    f"{pad}for (long {iv} = (long)get_local_id(0); "
                                    f"{iv} < ({total_expr}); "
                                    f"{iv} += (long)get_local_size(0)) {{"
                                )
                                out.append(f"{pad}    {stmt.name}[{iv}] = {init_c};")
                                out.append(f"{pad}}}")
                                out.append(f"{pad}barrier(CLK_LOCAL_MEM_FENCE);")
                    else:
                        if static_total is None:
                            total_str = " * ".join(
                                f"({self._emit_expr(s)})" for s in stmt.shape
                            )
                            decl_str = f"2L * ({total_str})" if is_cpx else total_str
                            out.append(f"{pad}{ty_c} {stmt.name}[{decl_str}];")
                            total_expr = total_str
                        else:
                            decl_n = 2 * static_total if is_cpx else static_total
                            out.append(f"{pad}{ty_c} {stmt.name}[{decl_n}];")
                            total_expr = f"{static_total}L"
                        if stmt.init is not None:
                            iv = f"__init_{stmt.name}"
                            if is_cpx:
                                ipre = []
                                ire, iim = self._emit_complex_expr(stmt.init, ipre, pad)
                                out.extend(ipre)
                                out.append(
                                    f"{pad}for (long {iv} = 0L; "
                                    f"{iv} < ({total_expr}); ++{iv}) {{"
                                )
                                out.append(f"{pad}    {stmt.name}[2L * {iv}] = {ire};")
                                out.append(
                                    f"{pad}    {stmt.name}[2L * {iv} + 1L] = {iim};"
                                )
                                out.append(f"{pad}}}")
                            else:
                                ipre = []
                                init_c = self._emit_expr(stmt.init, ipre, pad)
                                out.extend(ipre)
                                out.append(
                                    f"{pad}for (long {iv} = 0L; "
                                    f"{iv} < ({total_expr}); ++{iv}) {{"
                                )
                                out.append(f"{pad}    {stmt.name}[{iv}] = {init_c};")
                                out.append(f"{pad}}}")
                else:
                    self.scalar_dtypes[stmt.name] = stmt.dtype
                    ty_c = self._ocl_type(stmt.dtype)
                    qual = _OPENCL_SPACE_QUAL[stmt.address_space]
                    prefix = f"{qual} " if qual else ""
                    if stmt.dtype.is_complex:
                        if (
                            stmt.init is not None
                            and stmt.address_space is not AddressSpace.SHARED
                        ):
                            ipre = []
                            ire, iim = self._emit_complex_expr(stmt.init, ipre, pad)
                            out.extend(ipre)
                            out.append(f"{pad}{prefix}{ty_c} {stmt.name}_re = {ire};")
                            out.append(f"{pad}{prefix}{ty_c} {stmt.name}_im = {iim};")
                        else:
                            out.append(f"{pad}{prefix}{ty_c} {stmt.name}_re;")
                            out.append(f"{pad}{prefix}{ty_c} {stmt.name}_im;")
                            if stmt.init is not None:
                                ipre = []
                                ire, iim = self._emit_complex_expr(stmt.init, ipre, pad)
                                out.extend(ipre)
                                out.append(f"{pad}if (get_local_id(0) == 0) {{")
                                out.append(f"{pad}    {stmt.name}_re = {ire};")
                                out.append(f"{pad}    {stmt.name}_im = {iim};")
                                out.append(f"{pad}}}")
                                out.append(f"{pad}barrier(CLK_LOCAL_MEM_FENCE);")
                    elif (
                        stmt.init is not None
                        and stmt.address_space is not AddressSpace.SHARED
                    ):
                        ipre = []
                        init_c = self._emit_expr(stmt.init, ipre, pad)
                        out.extend(ipre)
                        out.append(f"{pad}{prefix}{ty_c} {stmt.name} = {init_c};")
                    else:
                        out.append(f"{pad}{prefix}{ty_c} {stmt.name};")
                        if stmt.init is not None:
                            ipre = []
                            init_c = self._emit_expr(stmt.init, ipre, pad)
                            out.extend(ipre)
                            out.append(
                                f"{pad}if (get_local_id(0) == 0) "
                                f"{stmt.name} = {init_c};"
                            )
                            out.append(f"{pad}barrier(CLK_LOCAL_MEM_FENCE);")

            elif isinstance(stmt, LIRLet):
                rdt = stmt.resolved_dtype
                self.scalar_dtypes[stmt.name] = rdt
                ty_c = self._ocl_type(rdt)
                if rdt.is_complex:
                    lpre: list[str] = []
                    vre, vim = self._emit_complex_expr(stmt.value, lpre, pad)
                    out.extend(lpre)
                    out.append(f"{pad}const {ty_c} {stmt.name}_re = {vre};")
                    out.append(f"{pad}const {ty_c} {stmt.name}_im = {vim};")
                else:
                    lpre = []
                    val_c = self._emit_expr(stmt.value, lpre, pad)
                    out.extend(lpre)
                    out.append(f"{pad}const {ty_c} {stmt.name} = {val_c};")

            elif isinstance(stmt, LIRStore):
                if stmt.value.dtype.is_complex:
                    self._emit_complex_store(stmt, out, pad)
                else:
                    spre: list[str] = []
                    val_c = self._emit_expr(stmt.value, spre, pad)
                    op_c = f"{stmt.op}=" if stmt.op is not None else "="
                    if not stmt.indices:
                        out.extend(spre)
                        out.append(f"{pad}{stmt.buffer} {op_c} {val_c};")
                    else:
                        idx_c = self._linear_index(
                            stmt.buffer, stmt.indices, spre, pad
                        )
                        out.extend(spre)
                        out.append(f"{pad}{stmt.buffer}[{idx_c}] {op_c} {val_c};")

            elif isinstance(stmt, LIRAtomic):
                self._emit_atomic(stmt, out, pad)

            elif isinstance(stmt, LIRFor):
                v_ty = self._ocl_type(stmt.start.dtype)
                s_c = self._emit_expr(stmt.start)
                e_c = self._emit_expr(stmt.stop)
                step_c = self._emit_expr(stmt.step)
                if self.map_parallel and stmt.parallel and parallel_depth < 3:
                    dim = parallel_depth
                    s_const = _const_int_value(stmt.start)
                    step_const = _const_int_value(stmt.step)
                    gid = f"({v_ty})get_global_id({dim})"
                    gsize = f"({v_ty})get_global_size({dim})"
                    if s_const == 0 and step_const == 1:
                        init_expr = gid
                        stride_expr = gsize
                    elif step_const == 1:
                        init_expr = f"({s_c}) + {gid}"
                        stride_expr = gsize
                    elif s_const == 0:
                        init_expr = f"{gid} * ({step_c})"
                        stride_expr = f"{gsize} * ({step_c})"
                    else:
                        init_expr = f"({s_c}) + {gid} * ({step_c})"
                        stride_expr = f"{gsize} * ({step_c})"
                    out.append(
                        f"{pad}for ({v_ty} {stmt.var} = {init_expr}; "
                        f"{stmt.var} < {e_c}; {stmt.var} += {stride_expr}) {{"
                    )
                    self._emit_block(stmt.body, out, indent + 1, parallel_depth + 1)
                    out.append(f"{pad}}}")
                else:
                    if stmt.unroll is not None and stmt.unroll > 1:
                        out.append(f"{pad}/* lir.for: unroll={stmt.unroll} */")
                    out.append(
                        f"{pad}for ({v_ty} {stmt.var} = {s_c}; "
                        f"{stmt.var} < {e_c}; {stmt.var} += {step_c}) {{"
                    )
                    self._emit_block(stmt.body, out, indent + 1, parallel_depth)
                    out.append(f"{pad}}}")

            elif isinstance(stmt, LIRIf):
                ipre = []
                cond_c = self._emit_expr(stmt.cond, ipre, pad)
                out.extend(ipre)
                out.append(f"{pad}if ({cond_c}) {{")
                self._emit_block(stmt.then_body, out, indent + 1, parallel_depth)
                if stmt.else_body:
                    out.append(f"{pad}}} else {{")
                    self._emit_block(stmt.else_body, out, indent + 1, parallel_depth)
                out.append(f"{pad}}}")

            elif isinstance(stmt, LIRWhile):
                wpre: list[str] = []
                inner_pad = "    " * (indent + 1)
                cond_c = self._emit_expr(stmt.cond, wpre, inner_pad)
                if stmt.max_iters is None:
                    if wpre:
                        out.append(f"{pad}while (true) {{")
                        out.extend(wpre)
                        out.append(f"{inner_pad}if (!({cond_c})) break;")
                    else:
                        out.append(f"{pad}while ({cond_c}) {{")
                else:
                    ctr = f"__while_iter_{len(out)}"
                    max_c = self._emit_expr(stmt.max_iters)
                    if wpre:
                        out.append(
                            f"{pad}for (long {ctr} = 0L; "
                            f"{ctr} < ({max_c}); ++{ctr}) {{"
                        )
                        out.extend(wpre)
                        out.append(f"{inner_pad}if (!({cond_c})) break;")
                    else:
                        out.append(
                            f"{pad}for (long {ctr} = 0L; "
                            f"({ctr} < ({max_c})) && ({cond_c}); ++{ctr}) {{"
                        )
                self._emit_block(stmt.body, out, indent + 1, parallel_depth)
                out.append(f"{pad}}}")

            elif isinstance(stmt, LIRKernelCall):
                cpre: list[str] = []
                formatted_args: list[str] = []
                for a in stmt.args:
                    if isinstance(a, str):
                        if (
                            a in self.scalar_dtypes
                            and self.scalar_dtypes[a].is_complex
                            and a not in self.buffer_shapes
                        ):
                            formatted_args.extend((f"{a}_re", f"{a}_im"))
                        else:
                            formatted_args.append(a)
                    elif a.dtype.is_complex:
                        are, aim = self._emit_complex_expr(a, cpre, pad)
                        formatted_args.extend((are, aim))
                    else:
                        formatted_args.append(self._emit_expr(a, cpre, pad))
                args_c = ", ".join(formatted_args)
                out.extend(cpre)
                if stmt.result is None:
                    out.append(f"{pad}{stmt.callee}({args_c});")
                else:
                    rty = (
                        self._ocl_type(stmt.result_dtype)
                        if stmt.result_dtype is not None
                        else ""
                    )
                    prefix = f"const {rty} " if rty else ""
                    out.append(f"{pad}{prefix}{stmt.result} = {stmt.callee}({args_c});")

            elif isinstance(stmt, LIRAffineRegion):
                out.append(f"{pad}/* lir.affine_region: {stmt.name} */")
                out.append(f"{pad}{{")
                self._emit_block(stmt.body, out, indent + 1, parallel_depth)
                out.append(f"{pad}}}")

            elif isinstance(stmt, LIRBarrier):
                fence = (
                    "CLK_LOCAL_MEM_FENCE"
                    if stmt.scope is AddressSpace.SHARED
                    else "CLK_GLOBAL_MEM_FENCE"
                )
                out.append(f"{pad}barrier({fence});")

            elif isinstance(stmt, LIRReturn):
                if stmt.value is None:
                    out.append(f"{pad}return;")
                else:
                    rpre: list[str] = []
                    rc = self._emit_expr(stmt.value, rpre, pad)
                    out.extend(rpre)
                    out.append(f"{pad}return {rc};")

            else:
                raise TypeError(
                    f"Unsupported LIRStmt in emit_opencl: {type(stmt).__name__}"
                )

    def _emit_float_atomic_helper(self, key: str) -> list[str]:
        # key format: atomic_<op>_<f32|f64>_<global|local>
        _, op, sc, space_tag = key.split("_")
        ty_c = "float" if sc == "f32" else "double"
        ity_c = "uint" if sc == "f32" else "ulong"
        as_int = "as_uint" if sc == "f32" else "as_ulong"
        as_flt = "as_float" if sc == "f32" else "as_double"
        cmpxchg = "atomic_cmpxchg" if sc == "f32" else "atom_cmpxchg"
        qual = "__local" if space_tag == "local" else "__global"

        if op == "add":
            update = "old_val + val"
        elif op == "min":
            update = "fmin(old_val, val)"
        elif op == "max":
            update = "fmax(old_val, val)"
        elif op == "xchg":
            update = "val"
        else:
            raise ValueError(f"Float atomic op {op!r} is not supported in OpenCL")

        return [
            f"static inline {ty_c} loopty_{key}("
            f"volatile {qual} {ty_c} *addr, {ty_c} val) {{",
            f"    volatile {qual} {ity_c} *iaddr = (volatile {qual} {ity_c} *)addr;",
            f"    {ity_c} prev = *iaddr;",
            f"    {ity_c} assumed;",
            "    do {",
            "        assumed = prev;",
            f"        {ty_c} old_val = {as_flt}(assumed);",
            f"        {ity_c} next = {as_int}({update});",
            f"        prev = {cmpxchg}(iaddr, assumed, next);",
            "    } while (prev != assumed);",
            f"    return {as_flt}(prev);",
            "}",
            "",
        ]

    def emit(self) -> str:
        body_lines: list[str] = []
        self._emit_block(self.kernel.body, body_lines, indent=1, parallel_depth=0)

        lines: list[str] = [
            "/* Generated by loopty.backends.lir_emitters.emit_opencl "
            "(zero-loopy LIR -> OpenCL C) */",
        ]
        if self.features.uses_f64:
            lines.extend(
                [
                    "#if defined(cl_khr_fp64)",
                    "#pragma OPENCL EXTENSION cl_khr_fp64 : enable",
                    "#elif defined(cl_amd_fp64)",
                    "#pragma OPENCL EXTENSION cl_amd_fp64 : enable",
                    "#endif",
                ]
            )
        if self.features.uses_int64_atomics or self.features.uses_f64_atomics:
            lines.extend(
                [
                    "#if defined(cl_khr_int64_base_atomics)",
                    "#pragma OPENCL EXTENSION cl_khr_int64_base_atomics : enable",
                    "#endif",
                    "#if defined(cl_khr_int64_extended_atomics)",
                    "#pragma OPENCL EXTENSION cl_khr_int64_extended_atomics : enable",
                    "#endif",
                ]
            )
        lines.append("")

        if "floordiv_i64" in self.helpers:
            lines.extend(
                [
                    "static inline long loopty_floordiv_i64(long a, long b) {",
                    "    long q = a / b;",
                    "    long r = a % b;",
                    "    if (r != 0L && ((r < 0L) != (b < 0L))) q -= 1L;",
                    "    return q;",
                    "}",
                    "",
                ]
            )
        if "mod_i64" in self.helpers:
            lines.extend(
                [
                    "static inline long loopty_mod_i64(long a, long b) {",
                    "    long r = a % b;",
                    "    if (r != 0L && ((r < 0L) != (b < 0L))) r += b;",
                    "    return r;",
                    "}",
                    "",
                ]
            )
        for key in sorted(h for h in self.helpers if h.startswith("atomic_")):
            lines.extend(self._emit_float_atomic_helper(key))

        sig_params: list[str] = []
        for p in self.kernel.params:
            ty_c = self._ocl_type(p.dtype)
            if p.is_buffer:
                qual = _OPENCL_SPACE_QUAL[p.address_space]
                const_q = (
                    "const "
                    if (p.readonly and p.address_space is not AddressSpace.CONSTANT)
                    else ""
                )
                sig_params.append(f"{qual} {const_q}{ty_c} *restrict {p.name}")
            elif p.dtype.is_complex:
                sig_params.append(f"{ty_c} {p.name}_re")
                sig_params.append(f"{ty_c} {p.name}_im")
            else:
                p_ty = "uchar" if p.dtype.is_bool else ty_c
                sig_params.append(f"{p_ty} {p.name}")

        for dyn_name, dyn_ty in self.dynamic_local_params:
            sig_params.append(f"__local {self._ocl_type(dyn_ty)} *restrict {dyn_name}")

        param_str = ", ".join(sig_params)
        lines.append(f"__kernel void {self.kernel.name}({param_str}) {{")
        lines.extend(body_lines)
        lines.append("}")
        lines.append("")
        return "\n".join(lines)


def emit_opencl(kernel: LIRKernel, *, map_parallel: bool = True) -> str:
    """Emit standalone OpenCL C source code directly from ``kernel``.

    Runs :func:`verify_lir` before emission and raises
    :class:`LIRVerificationError` on invalid IR.
    """
    _require_valid_lir(kernel)
    features = analyze_kernel_features(kernel)
    return _OpenCLEmitter(kernel, features, map_parallel=map_parallel).emit()


# ---------------------------------------------------------------------------
# 2. CUDA C++ Emitter: emit_cuda(kernel) -> str
# ---------------------------------------------------------------------------

_CUDA_AXIS = ("x", "y", "z")


class _CUDAEmitter(_SplitComplexMixin):
    """Structured CUDA C++ code generator consuming :class:`LIRKernel`."""

    _idx_type = "int64_t"
    _idx_suffix = "LL"

    def __init__(
        self,
        kernel: LIRKernel,
        features: KernelFeatures,
        *,
        map_parallel: bool = True,
    ) -> None:
        self.kernel = kernel
        self.features = features
        self.map_parallel = map_parallel
        self.buffer_shapes: dict[str, tuple[LIRExpr, ...]] = {}
        self.scalar_dtypes: dict[str, LIRType] = {}
        self.helpers: set[str] = set()
        self.uses_dynamic_smem = False
        self._dyn_smem_offset_terms: list[str] = []
        self._ctmp_counter = 0

        for p in kernel.params:
            if p.is_buffer:
                self.buffer_shapes[p.name] = p.shape
            else:
                self.scalar_dtypes[p.name] = p.dtype

    def _complex_math_fn(self, op: str, *, f32: bool) -> str:
        return f"{op}f" if f32 else op

    def _emit_const(self, expr: LIRConst) -> str:
        val = expr.value
        sc = expr.dtype.scalar
        if sc == "bool":
            return "true" if bool(val) else "false"
        if sc == "f64":
            return _format_float_literal(float(val), f32=False)  # type: ignore[arg-type]
        if sc == "f32":
            return _format_float_literal(float(val), f32=True)  # type: ignore[arg-type]
        iv = int(val)  # type: ignore[arg-type]
        if sc == "i64":
            if iv == -(1 << 63):
                return "INT64_MIN"
            return f"{iv}LL"
        if sc == "i32":
            if iv == -(1 << 31):
                return "INT32_MIN"
            return f"{iv}"
        if sc == "u64":
            return f"{iv}ULL"
        if sc == "u32":
            return f"{iv}U"
        return str(val)

    def _linear_index(
        self,
        buffer: str,
        indices: Sequence[LIRExpr],
        pre: list[str] | None = None,
        pad: str = "",
    ) -> str:
        if len(indices) == 1:
            return self._emit_expr(indices[0], pre, pad)
        shape = self.buffer_shapes.get(buffer, ())
        acc = self._emit_expr(indices[0], pre, pad)
        for k in range(1, len(indices)):
            stride_expr = (
                self._emit_expr(shape[k], pre, pad) if k < len(shape) else "1LL"
            )
            idx_expr = self._emit_expr(indices[k], pre, pad)
            acc = f"(({acc}) * ({stride_expr}) + ({idx_expr}))"
        return acc

    def _emit_expr(
        self,
        expr: LIRExpr,
        pre: list[str] | None = None,
        pad: str = "",
    ) -> str:
        if isinstance(expr, LIRConst):
            return self._emit_const(expr)
        if isinstance(expr, LIRVar):
            return expr.name
        if isinstance(expr, LIRUnary):
            if expr.op in ("real", "imag", "cabs"):
                buf = pre if pre is not None else []
                are, aim = self._emit_complex_expr(expr.operand, buf, pad)
                if expr.op == "real":
                    return are
                if expr.op == "imag":
                    return aim
                return self._emit_cabs(are, aim, f32=(expr.dtype == F32))
            inner = self._emit_expr(expr.operand, pre, pad)
            return f"({expr.op}({inner}))"
        if isinstance(expr, LIRBinary):
            if expr.left.dtype.is_complex or expr.right.dtype.is_complex:
                buf = pre if pre is not None else []
                lre, lim = self._emit_complex_expr(expr.left, buf, pad)
                rre, rim = self._emit_complex_expr(expr.right, buf, pad)
                if expr.op == "==":
                    return f"(({lre} == {rre}) && ({lim} == {rim}))"
                if expr.op == "!=":
                    return f"(({lre} != {rre}) || ({lim} != {rim}))"
                raise TypeError(
                    f"Unsupported complex scalar binary op in emit_cuda: {expr.op!r}"
                )
            lhs = self._emit_expr(expr.left, pre, pad)
            rhs = self._emit_expr(expr.right, pre, pad)
            op = expr.op
            if op == "//":
                if expr.dtype.is_float:
                    fn = "floorf" if expr.dtype == F32 else "floor"
                    return f"{fn}(({lhs}) / ({rhs}))"
                self.helpers.add("floordiv_i64")
                return f"loopty_floordiv_i64((int64_t)({lhs}), (int64_t)({rhs}))"
            if op == "%":
                if expr.dtype.is_float:
                    fn = "fmodf" if expr.dtype == F32 else "fmod"
                    return f"{fn}({lhs}, {rhs})"
                self.helpers.add("mod_i64")
                return f"loopty_mod_i64((int64_t)({lhs}), (int64_t)({rhs}))"
            if op == "min":
                if expr.dtype == F32:
                    return f"fminf({lhs}, {rhs})"
                if expr.dtype == F64:
                    return f"fmin({lhs}, {rhs})"
                self.helpers.add("min_i64")
                return f"loopty_min_i64((int64_t)({lhs}), (int64_t)({rhs}))"
            if op == "max":
                if expr.dtype == F32:
                    return f"fmaxf({lhs}, {rhs})"
                if expr.dtype == F64:
                    return f"fmax({lhs}, {rhs})"
                self.helpers.add("max_i64")
                return f"loopty_max_i64((int64_t)({lhs}), (int64_t)({rhs}))"
            if op == "pow":
                fn = "powf" if expr.dtype == F32 else "pow"
                return (
                    f"{fn}((double)({lhs}), (double)({rhs}))"
                    if fn == "pow"
                    else f"{fn}({lhs}, {rhs})"
                )
            if op == "+" and _can_negate_const(expr.right):
                assert isinstance(expr.right, LIRConst)
                pos_rhs = self._emit_const(
                    LIRConst(-expr.right.value, expr.right.dtype)  # type: ignore[operator]
                )
                return f"({lhs} - {pos_rhs})"
            return f"({lhs} {op} {rhs})"
        if isinstance(expr, LIRSelect):
            c = self._emit_expr(expr.cond, pre, pad)
            t = self._emit_expr(expr.then_val, pre, pad)
            e = self._emit_expr(expr.else_val, pre, pad)
            return f"(({c}) ? ({t}) : ({e}))"
        if isinstance(expr, LIRLoad):
            if not expr.indices:
                return expr.buffer
            idx = self._linear_index(expr.buffer, expr.indices, pre, pad)
            return f"{expr.buffer}[{idx}]"
        if isinstance(expr, LIRCall):
            if expr.func in ("real", "creal") and len(expr.args) == 1:
                buf = pre if pre is not None else []
                are, _aim = self._emit_complex_expr(expr.args[0], buf, pad)
                return are
            if expr.func in ("imag", "cimag") and len(expr.args) == 1:
                buf = pre if pre is not None else []
                _are, aim = self._emit_complex_expr(expr.args[0], buf, pad)
                return aim
            if (
                expr.func in ("cabs", "abs")
                and len(expr.args) == 1
                and expr.args[0].dtype.is_complex
            ):
                buf = pre if pre is not None else []
                are, aim = self._emit_complex_expr(expr.args[0], buf, pad)
                return self._emit_cabs(are, aim, f32=(expr.dtype == F32))
            call_args: list[str] = []
            for a in expr.args:
                if a.dtype.is_complex:
                    buf = pre if pre is not None else []
                    are, aim = self._emit_complex_expr(a, buf, pad)
                    call_args.extend((are, aim))
                else:
                    call_args.append(self._emit_expr(a, pre, pad))
            args_c = ", ".join(call_args)
            if expr.func == "abs":
                if expr.dtype == F32:
                    return f"fabsf({args_c})"
                if expr.dtype == F64:
                    return f"fabs({args_c})"
                if expr.dtype == I64:
                    return f"llabs({args_c})"
                return f"abs({args_c})"
            if expr.dtype == F32 and expr.func in _CUDA_MATH_F32:
                return f"{_CUDA_MATH_F32[expr.func]}({args_c})"
            if expr.func in _CUDA_MATH_F64:
                return f"{_CUDA_MATH_F64[expr.func]}({args_c})"
            return f"{expr.func}({args_c})"
        if isinstance(expr, LIRCast):
            if expr.expr.dtype.is_complex:
                buf = pre if pre is not None else []
                are, _aim = self._emit_complex_expr(expr.expr, buf, pad)
                return f"(({expr.dtype.c_type})({are}))"
            inner = self._emit_expr(expr.expr, pre, pad)
            return f"(({expr.dtype.c_type})({inner}))"
        raise TypeError(f"Unsupported LIRExpr in emit_cuda: {type(expr).__name__}")

    def _emit_atomic(self, stmt: LIRAtomic, out: list[str], pad: str) -> None:
        idx_c = self._linear_index(stmt.buffer, stmt.indices)
        addr = f"&{stmt.buffer}[{idx_c}]"
        val_c = self._emit_expr(stmt.value)
        ty = stmt.value.dtype
        prefix = (
            f"const {ty.c_type} {stmt.result_var} = "
            if stmt.result_var is not None
            else ""
        )

        op_map = {
            "add": "atomicAdd",
            "min": "atomicMin",
            "max": "atomicMax",
            "and": "atomicAnd",
            "or": "atomicOr",
            "xor": "atomicXor",
            "xchg": "atomicExch",
        }

        if stmt.op == "add":
            if ty in (F32, F64, I32, U32):
                out.append(f"{pad}{prefix}atomicAdd({addr}, {val_c});")
            elif ty in (I64, U64):
                cast_res = f"({ty.c_type})" if stmt.result_var is not None else ""
                out.append(
                    f"{pad}{prefix}{cast_res}atomicAdd("
                    f"(unsigned long long *){addr}, (unsigned long long)({val_c}));"
                )
            return

        if stmt.op in ("min", "max") and ty in (F32, F64):
            key = f"atomic_{stmt.op}_{ty.scalar}"
            self.helpers.add(key)
            out.append(f"{pad}{prefix}loopty_{key}({addr}, {val_c});")
            return

        cuda_fn = op_map[stmt.op]
        if ty == I64:
            cast_res = "(int64_t)" if stmt.result_var is not None else ""
            out.append(
                f"{pad}{prefix}{cast_res}{cuda_fn}("
                f"(long long *){addr}, (long long)({val_c}));"
            )
        elif ty == U64:
            cast_res = "(uint64_t)" if stmt.result_var is not None else ""
            out.append(
                f"{pad}{prefix}{cast_res}{cuda_fn}("
                f"(unsigned long long *){addr}, (unsigned long long)({val_c}));"
            )
        else:
            out.append(f"{pad}{prefix}{cuda_fn}({addr}, {val_c});")

    def _emit_block(
        self,
        stmts: Sequence[LIRStmt],
        out: list[str],
        indent: int,
        parallel_depth: int,
    ) -> None:
        pad = "    " * indent
        for stmt in stmts:
            if isinstance(stmt, LIRAlloc):
                if stmt.is_buffer:
                    self.buffer_shapes[stmt.name] = stmt.shape
                    static_total = _static_shape_product(stmt.shape)
                    ty_c = stmt.dtype.c_type
                    is_cpx = stmt.dtype.is_complex
                    if stmt.address_space is AddressSpace.SHARED:
                        if static_total is not None:
                            decl_n = 2 * static_total if is_cpx else static_total
                            out.append(
                                f"{pad}__shared__ {ty_c} {stmt.name}[{decl_n}];"
                            )
                            total_expr = f"{static_total}LL"
                        else:
                            self.uses_dynamic_smem = True
                            total_expr = " * ".join(
                                f"({self._emit_expr(s)})" for s in stmt.shape
                            )
                            if not self._dyn_smem_offset_terms:
                                out.append(
                                    f"{pad}{ty_c} *{stmt.name} = "
                                    f"({ty_c} *)__loopty_smem;"
                                )
                            else:
                                offset_expr = " + ".join(self._dyn_smem_offset_terms)
                                out.append(
                                    f"{pad}{ty_c} *{stmt.name} = "
                                    f"({ty_c} *)(__loopty_smem + ({offset_expr}));"
                                )
                            elem_mult = "2LL * " if is_cpx else ""
                            self._dyn_smem_offset_terms.append(
                                f"({elem_mult}({total_expr}) * (int64_t)sizeof({ty_c}))"
                            )
                        if stmt.init is not None:
                            iv = f"__init_{stmt.name}"
                            if is_cpx:
                                ipre = []
                                ire, iim = self._emit_complex_expr(stmt.init, ipre, pad)
                                out.extend(ipre)
                                out.append(
                                    f"{pad}for (int64_t {iv} = (int64_t)threadIdx.x; "
                                    f"{iv} < ({total_expr}); "
                                    f"{iv} += (int64_t)blockDim.x) {{"
                                )
                                out.append(f"{pad}    {stmt.name}[2LL * {iv}] = {ire};")
                                out.append(
                                    f"{pad}    {stmt.name}[2LL * {iv} + 1LL] = {iim};"
                                )
                                out.append(f"{pad}}}")
                                out.append(f"{pad}__syncthreads();")
                            else:
                                ipre = []
                                init_c = self._emit_expr(stmt.init, ipre, pad)
                                out.extend(ipre)
                                out.append(
                                    f"{pad}for (int64_t {iv} = (int64_t)threadIdx.x; "
                                    f"{iv} < ({total_expr}); "
                                    f"{iv} += (int64_t)blockDim.x) {{"
                                )
                                out.append(f"{pad}    {stmt.name}[{iv}] = {init_c};")
                                out.append(f"{pad}}}")
                                out.append(f"{pad}__syncthreads();")
                    else:
                        total_str = (
                            str(static_total)
                            if static_total is not None
                            else " * ".join(
                                f"({self._emit_expr(s)})" for s in stmt.shape
                            )
                        )
                        decl_str = (
                            str(2 * static_total)
                            if (is_cpx and static_total is not None)
                            else (f"2LL * ({total_str})" if is_cpx else total_str)
                        )
                        out.append(f"{pad}{ty_c} {stmt.name}[{decl_str}];")
                        if stmt.init is not None:
                            iv = f"__init_{stmt.name}"
                            if is_cpx:
                                ipre = []
                                ire, iim = self._emit_complex_expr(stmt.init, ipre, pad)
                                out.extend(ipre)
                                out.append(
                                    f"{pad}for (int64_t {iv} = 0LL; "
                                    f"{iv} < ({total_str}); ++{iv}) {{"
                                )
                                out.append(f"{pad}    {stmt.name}[2LL * {iv}] = {ire};")
                                out.append(
                                    f"{pad}    {stmt.name}[2LL * {iv} + 1LL] = {iim};"
                                )
                                out.append(f"{pad}}}")
                            else:
                                ipre = []
                                init_c = self._emit_expr(stmt.init, ipre, pad)
                                out.extend(ipre)
                                out.append(
                                    f"{pad}for (int64_t {iv} = 0LL; "
                                    f"{iv} < ({total_str}); ++{iv}) {{"
                                )
                                out.append(f"{pad}    {stmt.name}[{iv}] = {init_c};")
                                out.append(f"{pad}}}")
                else:
                    self.scalar_dtypes[stmt.name] = stmt.dtype
                    ty_c = stmt.dtype.c_type
                    if stmt.dtype.is_complex:
                        if stmt.address_space is AddressSpace.SHARED:
                            out.append(f"{pad}__shared__ {ty_c} {stmt.name}_re;")
                            out.append(f"{pad}__shared__ {ty_c} {stmt.name}_im;")
                            if stmt.init is not None:
                                ipre = []
                                ire, iim = self._emit_complex_expr(stmt.init, ipre, pad)
                                out.extend(ipre)
                                out.append(f"{pad}if (threadIdx.x == 0) {{")
                                out.append(f"{pad}    {stmt.name}_re = {ire};")
                                out.append(f"{pad}    {stmt.name}_im = {iim};")
                                out.append(f"{pad}}}")
                                out.append(f"{pad}__syncthreads();")
                        else:
                            if stmt.init is not None:
                                ipre = []
                                ire, iim = self._emit_complex_expr(stmt.init, ipre, pad)
                                out.extend(ipre)
                                out.append(f"{pad}{ty_c} {stmt.name}_re = {ire};")
                                out.append(f"{pad}{ty_c} {stmt.name}_im = {iim};")
                            else:
                                out.append(f"{pad}{ty_c} {stmt.name}_re;")
                                out.append(f"{pad}{ty_c} {stmt.name}_im;")
                    elif stmt.address_space is AddressSpace.SHARED:
                        out.append(f"{pad}__shared__ {ty_c} {stmt.name};")
                        if stmt.init is not None:
                            ipre = []
                            init_c = self._emit_expr(stmt.init, ipre, pad)
                            out.extend(ipre)
                            out.append(
                                f"{pad}if (threadIdx.x == 0) "
                                f"{stmt.name} = {init_c};"
                            )
                            out.append(f"{pad}__syncthreads();")
                    else:
                        if stmt.init is not None:
                            ipre = []
                            init_c = self._emit_expr(stmt.init, ipre, pad)
                            out.extend(ipre)
                            out.append(f"{pad}{ty_c} {stmt.name} = {init_c};")
                        else:
                            out.append(f"{pad}{ty_c} {stmt.name};")

            elif isinstance(stmt, LIRLet):
                rdt = stmt.resolved_dtype
                self.scalar_dtypes[stmt.name] = rdt
                ty_c = rdt.c_type
                if rdt.is_complex:
                    lpre = []
                    vre, vim = self._emit_complex_expr(stmt.value, lpre, pad)
                    out.extend(lpre)
                    out.append(f"{pad}const {ty_c} {stmt.name}_re = {vre};")
                    out.append(f"{pad}const {ty_c} {stmt.name}_im = {vim};")
                else:
                    lpre = []
                    val_c = self._emit_expr(stmt.value, lpre, pad)
                    out.extend(lpre)
                    out.append(f"{pad}const {ty_c} {stmt.name} = {val_c};")

            elif isinstance(stmt, LIRStore):
                if stmt.value.dtype.is_complex:
                    self._emit_complex_store(stmt, out, pad)
                else:
                    spre = []
                    val_c = self._emit_expr(stmt.value, spre, pad)
                    op_c = f"{stmt.op}=" if stmt.op is not None else "="
                    if not stmt.indices:
                        out.extend(spre)
                        out.append(f"{pad}{stmt.buffer} {op_c} {val_c};")
                    else:
                        idx_c = self._linear_index(
                            stmt.buffer, stmt.indices, spre, pad
                        )
                        out.extend(spre)
                        out.append(f"{pad}{stmt.buffer}[{idx_c}] {op_c} {val_c};")

            elif isinstance(stmt, LIRAtomic):
                self._emit_atomic(stmt, out, pad)

            elif isinstance(stmt, LIRFor):
                v_ty = stmt.start.dtype.c_type
                s_c = self._emit_expr(stmt.start)
                e_c = self._emit_expr(stmt.stop)
                step_c = self._emit_expr(stmt.step)
                if self.map_parallel and stmt.parallel and parallel_depth < 3:
                    ax = _CUDA_AXIS[parallel_depth]
                    s_const = _const_int_value(stmt.start)
                    step_const = _const_int_value(stmt.step)
                    tid = f"({v_ty})(blockIdx.{ax} * blockDim.{ax} + threadIdx.{ax})"
                    gstride = f"({v_ty})(gridDim.{ax} * blockDim.{ax})"
                    if s_const == 0 and step_const == 1:
                        init_expr = tid
                        stride_expr = gstride
                    elif step_const == 1:
                        init_expr = f"({s_c}) + {tid}"
                        stride_expr = gstride
                    elif s_const == 0:
                        init_expr = f"{tid} * ({step_c})"
                        stride_expr = f"{gstride} * ({step_c})"
                    else:
                        init_expr = f"({s_c}) + {tid} * ({step_c})"
                        stride_expr = f"{gstride} * ({step_c})"
                    out.append(
                        f"{pad}for ({v_ty} {stmt.var} = {init_expr}; "
                        f"{stmt.var} < {e_c}; {stmt.var} += {stride_expr}) {{"
                    )
                    self._emit_block(stmt.body, out, indent + 1, parallel_depth + 1)
                    out.append(f"{pad}}}")
                else:
                    if stmt.unroll is not None and stmt.unroll > 1:
                        out.append(f"{pad}#pragma unroll {stmt.unroll}")
                    out.append(
                        f"{pad}for ({v_ty} {stmt.var} = {s_c}; "
                        f"{stmt.var} < {e_c}; {stmt.var} += {step_c}) {{"
                    )
                    self._emit_block(stmt.body, out, indent + 1, parallel_depth)
                    out.append(f"{pad}}}")

            elif isinstance(stmt, LIRIf):
                ipre = []
                cond_c = self._emit_expr(stmt.cond, ipre, pad)
                out.extend(ipre)
                out.append(f"{pad}if ({cond_c}) {{")
                self._emit_block(stmt.then_body, out, indent + 1, parallel_depth)
                if stmt.else_body:
                    out.append(f"{pad}}} else {{")
                    self._emit_block(stmt.else_body, out, indent + 1, parallel_depth)
                out.append(f"{pad}}}")

            elif isinstance(stmt, LIRWhile):
                wpre = []
                inner_pad = "    " * (indent + 1)
                cond_c = self._emit_expr(stmt.cond, wpre, inner_pad)
                if stmt.max_iters is None:
                    if wpre:
                        out.append(f"{pad}while (true) {{")
                        out.extend(wpre)
                        out.append(f"{inner_pad}if (!({cond_c})) break;")
                    else:
                        out.append(f"{pad}while ({cond_c}) {{")
                else:
                    ctr = f"__while_iter_{len(out)}"
                    max_c = self._emit_expr(stmt.max_iters)
                    if wpre:
                        out.append(
                            f"{pad}for (int64_t {ctr} = 0LL; "
                            f"{ctr} < ({max_c}); ++{ctr}) {{"
                        )
                        out.extend(wpre)
                        out.append(f"{inner_pad}if (!({cond_c})) break;")
                    else:
                        out.append(
                            f"{pad}for (int64_t {ctr} = 0LL; "
                            f"({ctr} < ({max_c})) && ({cond_c}); ++{ctr}) {{"
                        )
                self._emit_block(stmt.body, out, indent + 1, parallel_depth)
                out.append(f"{pad}}}")

            elif isinstance(stmt, LIRKernelCall):
                cpre = []
                formatted_args = []
                for a in stmt.args:
                    if isinstance(a, str):
                        if (
                            a in self.scalar_dtypes
                            and self.scalar_dtypes[a].is_complex
                            and a not in self.buffer_shapes
                        ):
                            formatted_args.extend((f"{a}_re", f"{a}_im"))
                        else:
                            formatted_args.append(a)
                    elif a.dtype.is_complex:
                        are, aim = self._emit_complex_expr(a, cpre, pad)
                        formatted_args.extend((are, aim))
                    else:
                        formatted_args.append(self._emit_expr(a, cpre, pad))
                args_c = ", ".join(formatted_args)
                out.extend(cpre)
                if stmt.result is None:
                    out.append(f"{pad}{stmt.callee}({args_c});")
                else:
                    prefix = (
                        f"const {stmt.result_dtype.c_type} "
                        if stmt.result_dtype is not None
                        else ""
                    )
                    out.append(f"{pad}{prefix}{stmt.result} = {stmt.callee}({args_c});")

            elif isinstance(stmt, LIRAffineRegion):
                out.append(f"{pad}/* lir.affine_region: {stmt.name} */")
                out.append(f"{pad}{{")
                self._emit_block(stmt.body, out, indent + 1, parallel_depth)
                out.append(f"{pad}}}")

            elif isinstance(stmt, LIRBarrier):
                if stmt.scope is AddressSpace.GLOBAL:
                    out.append(f"{pad}__threadfence();")
                out.append(f"{pad}__syncthreads();")

            elif isinstance(stmt, LIRReturn):
                if stmt.value is None:
                    out.append(f"{pad}return;")
                else:
                    rpre = []
                    rc = self._emit_expr(stmt.value, rpre, pad)
                    out.extend(rpre)
                    out.append(f"{pad}return {rc};")

            else:
                raise TypeError(
                    f"Unsupported LIRStmt in emit_cuda: {type(stmt).__name__}"
                )

    def _emit_float_atomic_helper(self, key: str) -> list[str]:
        # key format: atomic_<min|max>_<f32|f64>
        _, op, sc = key.split("_")
        ty_c = "float" if sc == "f32" else "double"
        ity_c = "unsigned int" if sc == "f32" else "unsigned long long"
        to_int = "__float_as_uint" if sc == "f32" else "__double_as_longlong"
        to_flt = "__uint_as_float" if sc == "f32" else "__longlong_as_double"
        fn = ("fminf" if sc == "f32" else "fmin") if op == "min" else (
            "fmaxf" if sc == "f32" else "fmax"
        )
        return [
            f"__device__ static inline {ty_c} loopty_{key}("
            f"{ty_c} *addr, {ty_c} val) {{",
            f"    {ity_c} *iaddr = ({ity_c} *)addr;",
            f"    {ity_c} prev = *iaddr;",
            f"    {ity_c} assumed;",
            "    do {",
            "        assumed = prev;",
            f"        {ty_c} old_val = {to_flt}(assumed);",
            f"        {ity_c} next = ({ity_c}){to_int}({fn}(old_val, val));",
            "        prev = atomicCAS(iaddr, assumed, next);",
            "    } while (prev != assumed);",
            f"    return {to_flt}(prev);",
            "}",
            "",
        ]

    def emit(self) -> str:
        body_lines: list[str] = []
        self._emit_block(self.kernel.body, body_lines, indent=1, parallel_depth=0)

        lines: list[str] = [
            "/* Generated by loopty.backends.lir_emitters.emit_cuda "
            "(zero-loopy LIR -> CUDA C++) */",
            "#include <limits.h>",
            "#include <math.h>",
            "#include <stdbool.h>",
            "#include <stdint.h>",
            "",
        ]

        if "floordiv_i64" in self.helpers:
            lines.extend(
                [
                    "__device__ static inline int64_t loopty_floordiv_i64("
                    "int64_t a, int64_t b) {",
                    "    int64_t q = a / b;",
                    "    int64_t r = a % b;",
                    "    if (r != 0LL && ((r < 0LL) != (b < 0LL))) q -= 1LL;",
                    "    return q;",
                    "}",
                    "",
                ]
            )
        if "mod_i64" in self.helpers:
            lines.extend(
                [
                    "__device__ static inline int64_t loopty_mod_i64("
                    "int64_t a, int64_t b) {",
                    "    int64_t r = a % b;",
                    "    if (r != 0LL && ((r < 0LL) != (b < 0LL))) r += b;",
                    "    return r;",
                    "}",
                    "",
                ]
            )
        if "min_i64" in self.helpers:
            lines.extend(
                [
                    "__device__ static inline int64_t loopty_min_i64("
                    "int64_t a, int64_t b) {",
                    "    return a < b ? a : b;",
                    "}",
                    "",
                ]
            )
        if "max_i64" in self.helpers:
            lines.extend(
                [
                    "__device__ static inline int64_t loopty_max_i64("
                    "int64_t a, int64_t b) {",
                    "    return a > b ? a : b;",
                    "}",
                    "",
                ]
            )
        for key in sorted(h for h in self.helpers if h.startswith("atomic_")):
            lines.extend(self._emit_float_atomic_helper(key))

        sig_params: list[str] = []
        for p in self.kernel.params:
            if p.is_buffer:
                qual = (
                    "const "
                    if (p.readonly or p.address_space is AddressSpace.CONSTANT)
                    else ""
                )
                sig_params.append(f"{qual}{p.dtype.c_type}* __restrict__ {p.name}")
            elif p.dtype.is_complex:
                comp_c = p.dtype.component_type.c_type
                sig_params.append(f"{comp_c} {p.name}_re")
                sig_params.append(f"{comp_c} {p.name}_im")
            else:
                sig_params.append(f"{p.dtype.c_type} {p.name}")

        param_str = ", ".join(sig_params)
        lines.append(f'extern "C" __global__ void {self.kernel.name}({param_str}) {{')
        if self.uses_dynamic_smem:
            lines.append("    extern __shared__ unsigned char __loopty_smem[];")
        lines.extend(body_lines)
        lines.append("}")
        lines.append("")
        return "\n".join(lines)


def emit_cuda(kernel: LIRKernel, *, map_parallel: bool = True) -> str:
    """Emit standalone CUDA C++ source code directly from ``kernel``.

    Runs :func:`verify_lir` before emission and raises
    :class:`LIRVerificationError` on invalid IR.
    """
    _require_valid_lir(kernel)
    features = analyze_kernel_features(kernel)
    return _CUDAEmitter(kernel, features, map_parallel=map_parallel).emit()


# ---------------------------------------------------------------------------
# 3. Freestanding WebAssembly C99 + Direct SIMD128 Emitter: emit_wasm_c()
# ---------------------------------------------------------------------------

_WASM_SIMD_PREFIX: dict[tuple[str, int], str] = {
    ("f32", 4): "wasm_f32x4",
    ("f64", 2): "wasm_f64x2",
    ("i32", 4): "wasm_i32x4",
}

_WASM_SIMD_BINOPS: dict[str, str] = {
    "+": "add",
    "-": "sub",
    "*": "mul",
    "/": "div",
    "min": "min",
    "max": "max",
    "==": "eq",
    "!=": "ne",
    "<": "lt",
    "<=": "le",
    ">": "gt",
    ">=": "ge",
}


def _expr_uses_var(expr: LIRExpr, var_name: str) -> bool:
    if isinstance(expr, LIRVar):
        return expr.name == var_name
    if isinstance(expr, LIRUnary):
        return _expr_uses_var(expr.operand, var_name)
    if isinstance(expr, LIRBinary):
        return _expr_uses_var(expr.left, var_name) or _expr_uses_var(
            expr.right, var_name
        )
    if isinstance(expr, LIRSelect):
        return (
            _expr_uses_var(expr.cond, var_name)
            or _expr_uses_var(expr.then_val, var_name)
            or _expr_uses_var(expr.else_val, var_name)
        )
    if isinstance(expr, LIRLoad):
        return any(_expr_uses_var(idx, var_name) for idx in expr.indices)
    if isinstance(expr, LIRCall):
        return any(_expr_uses_var(arg, var_name) for arg in expr.args)
    if isinstance(expr, LIRCast):
        return _expr_uses_var(expr.expr, var_name)
    return False


def _is_unit_stride_in(expr: LIRExpr, var_name: str) -> bool:
    """Return True if ``expr`` has exact affine form ``var_name + const``."""
    if isinstance(expr, LIRVar):
        return expr.name == var_name
    if isinstance(expr, LIRBinary) and expr.op in ("+", "-"):
        if (
            isinstance(expr.left, LIRVar)
            and expr.left.name == var_name
            and not _expr_uses_var(expr.right, var_name)
        ):
            return True
        if (
            expr.op == "+"
            and isinstance(expr.right, LIRVar)
            and expr.right.name == var_name
            and not _expr_uses_var(expr.left, var_name)
        ):
            return True
    return False


class _WasmCEmitter(_SplitComplexMixin):
    """Freestanding zero-libc C99/WASM emitter with direct AST SIMD128 lowering."""

    _idx_type = "int64_t"
    _idx_suffix = "LL"

    def __init__(self, kernel: LIRKernel, *, simd128: bool = True) -> None:
        self.kernel = kernel
        self.simd128 = simd128
        self.buffer_shapes: dict[str, tuple[LIRExpr, ...]] = {}
        self.buffer_dtypes: dict[str, LIRType] = {}
        self.scalar_dtypes: dict[str, LIRType] = {}
        self.helpers: set[str] = set()
        self.emitted_simd128 = False
        self._ctmp_counter = 0

        for p in kernel.params:
            if p.is_buffer:
                self.buffer_shapes[p.name] = p.shape
                self.buffer_dtypes[p.name] = p.dtype
            else:
                self.scalar_dtypes[p.name] = p.dtype

    def _complex_math_fn(self, op: str, *, f32: bool) -> str:
        return f"__builtin_{op}f" if f32 else f"__builtin_{op}"

    def _emit_cabs(self, are: str, aim: str, *, f32: bool) -> str:
        fn = "__builtin_sqrtf" if f32 else "__builtin_sqrt"
        return f"{fn}({are} * {are} + {aim} * {aim})"

    def _format_complex_float(self, val: float, *, f32: bool) -> str:
        if f32:
            if math.isnan(val):
                return '__builtin_nanf("")'
            if math.isinf(val):
                return "__builtin_inff()" if val > 0 else "(-__builtin_inff())"
            txt = repr(val)
            if "." not in txt and "e" not in txt and "E" not in txt:
                txt += ".0"
            return f"{txt}f"
        if math.isnan(val):
            return '__builtin_nan("")'
        if math.isinf(val):
            return "__builtin_inf()" if val > 0 else "(-__builtin_inf())"
        txt = repr(val)
        if "." not in txt and "e" not in txt and "E" not in txt:
            txt += ".0"
        return txt

    def _emit_const(self, expr: LIRConst) -> str:
        val = expr.value
        sc = expr.dtype.scalar
        if sc == "bool":
            return "true" if bool(val) else "false"
        if sc == "f64":
            return self._format_complex_float(float(val), f32=False)  # type: ignore[arg-type]
        if sc == "f32":
            return self._format_complex_float(float(val), f32=True)  # type: ignore[arg-type]
        iv = int(val)  # type: ignore[arg-type]
        if sc == "i64":
            if iv == -(1 << 63):
                return "(-9223372036854775807LL - 1LL)"
            return f"{iv}LL"
        if sc == "i32":
            if iv == -(1 << 31):
                return "(-2147483647 - 1)"
            return f"{iv}"
        if sc == "u64":
            return f"{iv}ULL"
        if sc == "u32":
            return f"{iv}U"
        return str(val)

    def _linear_index(
        self,
        buffer: str,
        indices: Sequence[LIRExpr],
        pre: list[str] | None = None,
        pad: str = "",
    ) -> str:
        if len(indices) == 1:
            return self._emit_expr(indices[0], pre, pad)
        shape = self.buffer_shapes.get(buffer, ())
        acc = self._emit_expr(indices[0], pre, pad)
        for k in range(1, len(indices)):
            stride_expr = (
                self._emit_expr(shape[k], pre, pad) if k < len(shape) else "1LL"
            )
            idx_expr = self._emit_expr(indices[k], pre, pad)
            acc = f"(({acc}) * ({stride_expr}) + ({idx_expr}))"
        return acc

    def _emit_expr(
        self,
        expr: LIRExpr,
        pre: list[str] | None = None,
        pad: str = "",
    ) -> str:
        if isinstance(expr, LIRConst):
            return self._emit_const(expr)
        if isinstance(expr, LIRVar):
            return expr.name
        if isinstance(expr, LIRUnary):
            if expr.op in ("real", "imag", "cabs"):
                buf = pre if pre is not None else []
                are, aim = self._emit_complex_expr(expr.operand, buf, pad)
                if expr.op == "real":
                    return are
                if expr.op == "imag":
                    return aim
                return self._emit_cabs(are, aim, f32=(expr.dtype == F32))
            inner = self._emit_expr(expr.operand, pre, pad)
            return f"({expr.op}({inner}))"
        if isinstance(expr, LIRBinary):
            if expr.left.dtype.is_complex or expr.right.dtype.is_complex:
                buf = pre if pre is not None else []
                lre, lim = self._emit_complex_expr(expr.left, buf, pad)
                rre, rim = self._emit_complex_expr(expr.right, buf, pad)
                if expr.op == "==":
                    return f"(({lre} == {rre}) && ({lim} == {rim}))"
                if expr.op == "!=":
                    return f"(({lre} != {rre}) || ({lim} != {rim}))"
                raise TypeError(
                    f"Unsupported complex scalar binary op in emit_wasm_c: {expr.op!r}"
                )
            lhs = self._emit_expr(expr.left, pre, pad)
            rhs = self._emit_expr(expr.right, pre, pad)
            op = expr.op
            if op == "//":
                if expr.dtype.is_float:
                    fn = "__builtin_floorf" if expr.dtype == F32 else "__builtin_floor"
                    return f"{fn}(({lhs}) / ({rhs}))"
                self.helpers.add("floordiv_i64")
                return f"loopty_floordiv_i64((int64_t)({lhs}), (int64_t)({rhs}))"
            if op == "%":
                if expr.dtype.is_float:
                    fn = "__builtin_fmodf" if expr.dtype == F32 else "__builtin_fmod"
                    return f"{fn}({lhs}, {rhs})"
                self.helpers.add("mod_i64")
                return f"loopty_mod_i64((int64_t)({lhs}), (int64_t)({rhs}))"
            if op == "min":
                if expr.dtype == F32:
                    self.helpers.add("min_f32")
                    return f"loopty_min_f32({lhs}, {rhs})"
                if expr.dtype == F64:
                    self.helpers.add("min_f64")
                    return f"loopty_min_f64({lhs}, {rhs})"
                self.helpers.add("min_i64")
                return f"loopty_min_i64((int64_t)({lhs}), (int64_t)({rhs}))"
            if op == "max":
                if expr.dtype == F32:
                    self.helpers.add("max_f32")
                    return f"loopty_max_f32({lhs}, {rhs})"
                if expr.dtype == F64:
                    self.helpers.add("max_f64")
                    return f"loopty_max_f64({lhs}, {rhs})"
                self.helpers.add("max_i64")
                return f"loopty_max_i64((int64_t)({lhs}), (int64_t)({rhs}))"
            if op == "pow":
                fn = "__builtin_powf" if expr.dtype == F32 else "__builtin_pow"
                return f"{fn}({lhs}, {rhs})"
            if op == "+" and _can_negate_const(expr.right):
                assert isinstance(expr.right, LIRConst)
                pos_rhs = self._emit_const(
                    LIRConst(-expr.right.value, expr.right.dtype)  # type: ignore[operator]
                )
                return f"({lhs} - {pos_rhs})"
            return f"({lhs} {op} {rhs})"
        if isinstance(expr, LIRSelect):
            c = self._emit_expr(expr.cond, pre, pad)
            t = self._emit_expr(expr.then_val, pre, pad)
            e = self._emit_expr(expr.else_val, pre, pad)
            return f"(({c}) ? ({t}) : ({e}))"
        if isinstance(expr, LIRLoad):
            if not expr.indices:
                return expr.buffer
            idx = self._linear_index(expr.buffer, expr.indices, pre, pad)
            return f"{expr.buffer}[{idx}]"
        if isinstance(expr, LIRCall):
            if expr.func in ("real", "creal") and len(expr.args) == 1:
                buf = pre if pre is not None else []
                are, _aim = self._emit_complex_expr(expr.args[0], buf, pad)
                return are
            if expr.func in ("imag", "cimag") and len(expr.args) == 1:
                buf = pre if pre is not None else []
                _are, aim = self._emit_complex_expr(expr.args[0], buf, pad)
                return aim
            if (
                expr.func in ("cabs", "abs")
                and len(expr.args) == 1
                and expr.args[0].dtype.is_complex
            ):
                buf = pre if pre is not None else []
                are, aim = self._emit_complex_expr(expr.args[0], buf, pad)
                return self._emit_cabs(are, aim, f32=(expr.dtype == F32))
            call_args: list[str] = []
            for a in expr.args:
                if a.dtype.is_complex:
                    buf = pre if pre is not None else []
                    are, aim = self._emit_complex_expr(a, buf, pad)
                    call_args.extend((are, aim))
                else:
                    call_args.append(self._emit_expr(a, pre, pad))
            args_c = ", ".join(call_args)
            if expr.func == "abs":
                if expr.dtype == F32:
                    return f"__builtin_fabsf({args_c})"
                if expr.dtype == F64:
                    return f"__builtin_fabs({args_c})"
                if expr.dtype == I64:
                    self.helpers.add("abs_i64")
                    return f"loopty_abs_i64({args_c})"
                self.helpers.add("abs_i32")
                return f"loopty_abs_i32({args_c})"
            builtin_f32 = {
                "fabs": "__builtin_fabsf",
                "sqrt": "__builtin_sqrtf",
                "floor": "__builtin_floorf",
                "ceil": "__builtin_ceilf",
                "fmin": "__builtin_fminf",
                "fmax": "__builtin_fmaxf",
            }
            builtin_f64 = {
                "fabs": "__builtin_fabs",
                "sqrt": "__builtin_sqrt",
                "floor": "__builtin_floor",
                "ceil": "__builtin_ceil",
                "fmin": "__builtin_fmin",
                "fmax": "__builtin_fmax",
            }
            if expr.dtype == F32 and expr.func in builtin_f32:
                return f"{builtin_f32[expr.func]}({args_c})"
            if expr.dtype == F64 and expr.func in builtin_f64:
                return f"{builtin_f64[expr.func]}({args_c})"
            return f"__builtin_{expr.func}({args_c})"
        if isinstance(expr, LIRCast):
            if expr.expr.dtype.is_complex:
                buf = pre if pre is not None else []
                are, _aim = self._emit_complex_expr(expr.expr, buf, pad)
                return f"(({expr.dtype.c_type})({are}))"
            inner = self._emit_expr(expr.expr, pre, pad)
            return f"(({expr.dtype.c_type})({inner}))"
        raise TypeError(f"Unsupported LIRExpr in emit_wasm_c: {type(expr).__name__}")

    def _try_emit_simd_expr(
        self,
        expr: LIRExpr,
        loop_var: str,
        scalar_kind: str,
        lanes: int,
        vec_lets: set[str],
    ) -> str | None:
        """Directly lower an LIR expression AST node to a ``v128_t`` expression."""
        prefix = _WASM_SIMD_PREFIX.get((scalar_kind, lanes))
        if prefix is None:
            return None

        if isinstance(expr, LIRConst):
            if expr.dtype.scalar != scalar_kind:
                return None
            return f"{prefix}_splat({self._emit_const(expr)})"

        if isinstance(expr, LIRVar):
            if expr.name in vec_lets:
                return expr.name
            if expr.name == loop_var or expr.dtype.scalar != scalar_kind:
                return None
            return f"{prefix}_splat({expr.name})"

        if isinstance(expr, LIRLoad):
            if expr.dtype.scalar != scalar_kind or not expr.indices:
                return None
            # Loop-invariant load -> splat scalar element.
            if not any(_expr_uses_var(idx, loop_var) for idx in expr.indices):
                return f"{prefix}_splat({self._emit_expr(expr)})"
            # Contiguous unit-stride in innermost index -> wasm_v128_load.
            if all(
                not _expr_uses_var(idx, loop_var) for idx in expr.indices[:-1]
            ) and _is_unit_stride_in(expr.indices[-1], loop_var):
                idx_c = self._linear_index(expr.buffer, expr.indices)
                return f"wasm_v128_load(&{expr.buffer}[{idx_c}])"
            return None

        if isinstance(expr, LIRUnary):
            if expr.op == "-" and expr.dtype.scalar == scalar_kind:
                inner = self._try_emit_simd_expr(
                    expr.operand, loop_var, scalar_kind, lanes, vec_lets
                )
                return None if inner is None else f"{prefix}_neg({inner})"
            return None

        if isinstance(expr, LIRBinary):
            suffix = _WASM_SIMD_BINOPS.get(expr.op)
            if suffix is None:
                return None
            if expr.op == "/" and scalar_kind == "i32":
                return None
            if (
                expr.left.dtype.scalar != scalar_kind
                or expr.right.dtype.scalar != scalar_kind
            ):
                return None
            lhs = self._try_emit_simd_expr(
                expr.left, loop_var, scalar_kind, lanes, vec_lets
            )
            rhs = self._try_emit_simd_expr(
                expr.right, loop_var, scalar_kind, lanes, vec_lets
            )
            if lhs is None or rhs is None:
                return None
            return f"{prefix}_{suffix}({lhs}, {rhs})"

        if isinstance(expr, LIRSelect):
            if expr.dtype.scalar != scalar_kind:
                return None
            c = self._try_emit_simd_expr(
                expr.cond, loop_var, scalar_kind, lanes, vec_lets
            )
            t = self._try_emit_simd_expr(
                expr.then_val, loop_var, scalar_kind, lanes, vec_lets
            )
            e = self._try_emit_simd_expr(
                expr.else_val, loop_var, scalar_kind, lanes, vec_lets
            )
            if c is None or t is None or e is None:
                return None
            return f"wasm_v128_bitselect({t}, {e}, {c})"

        if isinstance(expr, LIRCall):
            if expr.dtype.scalar != scalar_kind or len(expr.args) != 1:
                return None
            if expr.func in ("abs", "fabs"):
                inner = self._try_emit_simd_expr(
                    expr.args[0], loop_var, scalar_kind, lanes, vec_lets
                )
                return None if inner is None else f"{prefix}_abs({inner})"
            if expr.func == "sqrt" and scalar_kind in ("f32", "f64"):
                inner = self._try_emit_simd_expr(
                    expr.args[0], loop_var, scalar_kind, lanes, vec_lets
                )
                return None if inner is None else f"{prefix}_sqrt({inner})"
            return None

        return None

    def _try_lower_simd128_loop(
        self, stmt: LIRFor, pad: str
    ) -> list[str] | None:
        """Directly emit a ``wasm_simd128.h`` vector loop + scalar tail from LIR."""
        if not self.simd128 or stmt.vector_lanes <= 1:
            return None
        if _const_int_value(stmt.step) != 1 or not stmt.body:
            return None

        # Infer vector element type from the loop's stores.
        store_scalars: set[str] = set()
        for sub in stmt.body:
            if isinstance(sub, LIRStore):
                if sub.op is not None or not sub.indices:
                    return None
                if not (
                    all(not _expr_uses_var(idx, stmt.var) for idx in sub.indices[:-1])
                    and _is_unit_stride_in(sub.indices[-1], stmt.var)
                ):
                    return None
                store_scalars.add(sub.value.dtype.scalar)
            elif not isinstance(sub, LIRLet):
                return None

        if len(store_scalars) != 1:
            return None
        scalar_kind = next(iter(store_scalars))
        lanes = stmt.vector_lanes
        if (scalar_kind, lanes) not in _WASM_SIMD_PREFIX:
            return None

        vec_lets: set[str] = set()
        vec_body: list[str] = []
        for sub in stmt.body:
            if isinstance(sub, LIRLet):
                if sub.resolved_dtype.scalar != scalar_kind:
                    return None
                v_expr = self._try_emit_simd_expr(
                    sub.value, stmt.var, scalar_kind, lanes, vec_lets
                )
                if v_expr is None:
                    return None
                vec_lets.add(sub.name)
                vec_body.append(f"{pad}    const v128_t {sub.name} = {v_expr};")
            elif isinstance(sub, LIRStore):
                v_expr = self._try_emit_simd_expr(
                    sub.value, stmt.var, scalar_kind, lanes, vec_lets
                )
                if v_expr is None:
                    return None
                idx_c = self._linear_index(sub.buffer, sub.indices)
                vec_body.append(
                    f"{pad}    wasm_v128_store(&{sub.buffer}[{idx_c}], {v_expr});"
                )

        v_ty = stmt.start.dtype.c_type
        s_c = self._emit_expr(stmt.start)
        e_c = self._emit_expr(stmt.stop)
        lanes_c = self._emit_const(LIRConst(lanes, stmt.start.dtype))
        one_c = self._emit_const(LIRConst(1, stmt.start.dtype))
        scalar_body: list[str] = []
        self._emit_block(stmt.body, scalar_body, indent=len(pad) // 4 + 1)

        self.emitted_simd128 = True
        lines = [
            f"{pad}#if defined(__wasm_simd128__)",
            f"{pad}{{",
            f"{pad}    {v_ty} {stmt.var} = {s_c};",
            f"{pad}    for (; {stmt.var} + {lanes_c} <= {e_c}; "
            f"{stmt.var} += {lanes_c}) {{",
            *[f"    {line}" for line in vec_body],
            f"{pad}    }}",
            f"{pad}    for (; {stmt.var} < {e_c}; {stmt.var} += {one_c}) {{",
            *[f"    {line}" for line in scalar_body],
            f"{pad}    }}",
            f"{pad}}}",
            f"{pad}#else",
            f"{pad}for ({v_ty} {stmt.var} = {s_c}; "
            f"{stmt.var} < {e_c}; {stmt.var} += {one_c}) {{",
            *scalar_body,
            f"{pad}}}",
            f"{pad}#endif",
        ]
        return lines

    def _emit_block(
        self, stmts: Sequence[LIRStmt], out: list[str], indent: int
    ) -> None:
        pad = "    " * indent
        for stmt in stmts:
            if isinstance(stmt, LIRAlloc):
                if stmt.is_buffer:
                    self.buffer_shapes[stmt.name] = stmt.shape
                    self.buffer_dtypes[stmt.name] = stmt.dtype
                    is_cpx = stmt.dtype.is_complex
                    total = " * ".join(f"({self._emit_expr(s)})" for s in stmt.shape)
                    decl_total = f"2LL * ({total})" if is_cpx else total
                    out.append(f"{pad}{stmt.dtype.c_type} {stmt.name}[{decl_total}];")
                    if stmt.init is not None:
                        iv = f"__init_{stmt.name}"
                        if is_cpx:
                            ipre: list[str] = []
                            ire, iim = self._emit_complex_expr(stmt.init, ipre, pad)
                            out.extend(ipre)
                            out.append(
                                f"{pad}for (int64_t {iv} = 0LL; "
                                f"{iv} < ({total}); ++{iv}) {{"
                            )
                            out.append(f"{pad}    {stmt.name}[2LL * {iv}] = {ire};")
                            out.append(
                                f"{pad}    {stmt.name}[2LL * {iv} + 1LL] = {iim};"
                            )
                            out.append(f"{pad}}}")
                        else:
                            ipre = []
                            init_c = self._emit_expr(stmt.init, ipre, pad)
                            out.extend(ipre)
                            out.append(
                                f"{pad}for (int64_t {iv} = 0LL; "
                                f"{iv} < ({total}); ++{iv}) {{"
                            )
                            out.append(f"{pad}    {stmt.name}[{iv}] = {init_c};")
                            out.append(f"{pad}}}")
                else:
                    self.scalar_dtypes[stmt.name] = stmt.dtype
                    if stmt.dtype.is_complex:
                        comp_c = stmt.dtype.component_type.c_type
                        if stmt.init is not None:
                            ipre = []
                            ire, iim = self._emit_complex_expr(stmt.init, ipre, pad)
                            out.extend(ipre)
                            out.append(f"{pad}{comp_c} {stmt.name}_re = {ire};")
                            out.append(f"{pad}{comp_c} {stmt.name}_im = {iim};")
                        else:
                            out.append(f"{pad}{comp_c} {stmt.name}_re;")
                            out.append(f"{pad}{comp_c} {stmt.name}_im;")
                    else:
                        if stmt.init is not None:
                            ipre = []
                            init_c = self._emit_expr(stmt.init, ipre, pad)
                            out.extend(ipre)
                            out.append(
                                f"{pad}{stmt.dtype.c_type} {stmt.name} = {init_c};"
                            )
                        else:
                            out.append(f"{pad}{stmt.dtype.c_type} {stmt.name};")

            elif isinstance(stmt, LIRLet):
                rdt = stmt.resolved_dtype
                self.scalar_dtypes[stmt.name] = rdt
                ty_c = rdt.c_type
                if rdt.is_complex:
                    lpre: list[str] = []
                    vre, vim = self._emit_complex_expr(stmt.value, lpre, pad)
                    out.extend(lpre)
                    out.append(f"{pad}const {ty_c} {stmt.name}_re = {vre};")
                    out.append(f"{pad}const {ty_c} {stmt.name}_im = {vim};")
                else:
                    lpre = []
                    val_c = self._emit_expr(stmt.value, lpre, pad)
                    out.extend(lpre)
                    out.append(f"{pad}const {ty_c} {stmt.name} = {val_c};")

            elif isinstance(stmt, LIRStore):
                if stmt.value.dtype.is_complex:
                    self._emit_complex_store(stmt, out, pad)
                else:
                    spre: list[str] = []
                    val_c = self._emit_expr(stmt.value, spre, pad)
                    op_c = f"{stmt.op}=" if stmt.op is not None else "="
                    if not stmt.indices:
                        out.extend(spre)
                        out.append(f"{pad}{stmt.buffer} {op_c} {val_c};")
                    else:
                        idx_c = self._linear_index(
                            stmt.buffer, stmt.indices, spre, pad
                        )
                        out.extend(spre)
                        out.append(f"{pad}{stmt.buffer}[{idx_c}] {op_c} {val_c};")

            elif isinstance(stmt, LIRAtomic):
                idx_c = self._linear_index(stmt.buffer, stmt.indices)
                lhs = f"{stmt.buffer}[{idx_c}]"
                val_c = self._emit_expr(stmt.value)
                if stmt.result_var is not None:
                    out.append(
                        f"{pad}const {stmt.value.dtype.c_type} "
                        f"{stmt.result_var} = {lhs};"
                    )
                if stmt.op == "add":
                    out.append(f"{pad}{lhs} += {val_c};")
                elif stmt.op == "min":
                    out.append(f"{pad}if (({val_c}) < {lhs}) {lhs} = {val_c};")
                elif stmt.op == "max":
                    out.append(f"{pad}if (({val_c}) > {lhs}) {lhs} = {val_c};")
                elif stmt.op == "and":
                    out.append(f"{pad}{lhs} &= {val_c};")
                elif stmt.op == "or":
                    out.append(f"{pad}{lhs} |= {val_c};")
                elif stmt.op == "xor":
                    out.append(f"{pad}{lhs} ^= {val_c};")
                elif stmt.op == "xchg":
                    out.append(f"{pad}{lhs} = {val_c};")

            elif isinstance(stmt, LIRFor):
                simd_lines = self._try_lower_simd128_loop(stmt, pad)
                if simd_lines is not None:
                    out.extend(simd_lines)
                    continue
                v_ty = stmt.start.dtype.c_type
                s_c = self._emit_expr(stmt.start)
                e_c = self._emit_expr(stmt.stop)
                step_c = self._emit_expr(stmt.step)
                out.append(
                    f"{pad}for ({v_ty} {stmt.var} = {s_c}; "
                    f"{stmt.var} < {e_c}; {stmt.var} += {step_c}) {{"
                )
                self._emit_block(stmt.body, out, indent + 1)
                out.append(f"{pad}}}")

            elif isinstance(stmt, LIRIf):
                ipre = []
                cond_c = self._emit_expr(stmt.cond, ipre, pad)
                out.extend(ipre)
                out.append(f"{pad}if ({cond_c}) {{")
                self._emit_block(stmt.then_body, out, indent + 1)
                if stmt.else_body:
                    out.append(f"{pad}}} else {{")
                    self._emit_block(stmt.else_body, out, indent + 1)
                out.append(f"{pad}}}")

            elif isinstance(stmt, LIRWhile):
                wpre = []
                inner_pad = "    " * (indent + 1)
                cond_c = self._emit_expr(stmt.cond, wpre, inner_pad)
                if stmt.max_iters is None:
                    if wpre:
                        out.append(f"{pad}while (true) {{")
                        out.extend(wpre)
                        out.append(f"{inner_pad}if (!({cond_c})) break;")
                    else:
                        out.append(f"{pad}while ({cond_c}) {{")
                else:
                    ctr = f"__while_iter_{len(out)}"
                    max_c = self._emit_expr(stmt.max_iters)
                    if wpre:
                        out.append(
                            f"{pad}for (int64_t {ctr} = 0LL; "
                            f"{ctr} < ({max_c}); ++{ctr}) {{"
                        )
                        out.extend(wpre)
                        out.append(f"{inner_pad}if (!({cond_c})) break;")
                    else:
                        out.append(
                            f"{pad}for (int64_t {ctr} = 0LL; "
                            f"({ctr} < ({max_c})) && ({cond_c}); ++{ctr}) {{"
                        )
                self._emit_block(stmt.body, out, indent + 1)
                out.append(f"{pad}}}")

            elif isinstance(stmt, LIRKernelCall):
                cpre = []
                formatted_args = []
                for a in stmt.args:
                    if isinstance(a, str):
                        if (
                            a in self.scalar_dtypes
                            and self.scalar_dtypes[a].is_complex
                            and a not in self.buffer_shapes
                        ):
                            formatted_args.extend((f"{a}_re", f"{a}_im"))
                        else:
                            formatted_args.append(a)
                    elif a.dtype.is_complex:
                        are, aim = self._emit_complex_expr(a, cpre, pad)
                        formatted_args.extend((are, aim))
                    else:
                        formatted_args.append(self._emit_expr(a, cpre, pad))
                args_c = ", ".join(formatted_args)
                out.extend(cpre)
                if stmt.result is None:
                    out.append(f"{pad}{stmt.callee}({args_c});")
                else:
                    prefix = (
                        f"const {stmt.result_dtype.c_type} "
                        if stmt.result_dtype is not None
                        else ""
                    )
                    out.append(f"{pad}{prefix}{stmt.result} = {stmt.callee}({args_c});")

            elif isinstance(stmt, LIRAffineRegion):
                out.append(f"{pad}/* lir.affine_region: {stmt.name} */")
                out.append(f"{pad}{{")
                self._emit_block(stmt.body, out, indent + 1)
                out.append(f"{pad}}}")

            elif isinstance(stmt, LIRBarrier):
                out.append(f"{pad}/* lir.barrier({stmt.scope.value}) */")

            elif isinstance(stmt, LIRReturn):
                if stmt.value is None:
                    out.append(f"{pad}return;")
                else:
                    rpre = []
                    rc = self._emit_expr(stmt.value, rpre, pad)
                    out.extend(rpre)
                    out.append(f"{pad}return {rc};")

            else:
                raise TypeError(
                    f"Unsupported LIRStmt in emit_wasm_c: {type(stmt).__name__}"
                )

    def emit(self) -> str:
        body_lines: list[str] = []
        self._emit_block(self.kernel.body, body_lines, indent=1)

        lines: list[str] = [
            "/* Generated by loopty.backends.lir_emitters.emit_wasm_c "
            "(zero-loopy freestanding LIR -> WASM C99) */",
            "#include <stdbool.h>",
            "#include <stdint.h>",
        ]
        if self.emitted_simd128:
            lines.extend(
                [
                    "#if defined(__wasm_simd128__)",
                    "#include <wasm_simd128.h>",
                    "#endif",
                ]
            )
        lines.append("")

        if "floordiv_i64" in self.helpers:
            lines.extend(
                [
                    "static inline int64_t loopty_floordiv_i64(int64_t a, int64_t b) {",
                    "    int64_t q = a / b;",
                    "    int64_t r = a % b;",
                    "    if (r != 0LL && ((r < 0LL) != (b < 0LL))) q -= 1LL;",
                    "    return q;",
                    "}",
                    "",
                ]
            )
        if "mod_i64" in self.helpers:
            lines.extend(
                [
                    "static inline int64_t loopty_mod_i64(int64_t a, int64_t b) {",
                    "    int64_t r = a % b;",
                    "    if (r != 0LL && ((r < 0LL) != (b < 0LL))) r += b;",
                    "    return r;",
                    "}",
                    "",
                ]
            )
        if "min_i64" in self.helpers:
            lines.extend(
                [
                    "static inline int64_t loopty_min_i64(int64_t a, int64_t b) {",
                    "    return a < b ? a : b;",
                    "}",
                    "",
                ]
            )
        if "max_i64" in self.helpers:
            lines.extend(
                [
                    "static inline int64_t loopty_max_i64(int64_t a, int64_t b) {",
                    "    return a > b ? a : b;",
                    "}",
                    "",
                ]
            )
        if "min_f32" in self.helpers:
            lines.extend(
                [
                    "static inline float loopty_min_f32(float a, float b) {",
                    "    return a < b ? a : b;",
                    "}",
                    "",
                ]
            )
        if "max_f32" in self.helpers:
            lines.extend(
                [
                    "static inline float loopty_max_f32(float a, float b) {",
                    "    return a > b ? a : b;",
                    "}",
                    "",
                ]
            )
        if "min_f64" in self.helpers:
            lines.extend(
                [
                    "static inline double loopty_min_f64(double a, double b) {",
                    "    return a < b ? a : b;",
                    "}",
                    "",
                ]
            )
        if "max_f64" in self.helpers:
            lines.extend(
                [
                    "static inline double loopty_max_f64(double a, double b) {",
                    "    return a > b ? a : b;",
                    "}",
                    "",
                ]
            )
        if "abs_i64" in self.helpers:
            lines.extend(
                [
                    "static inline int64_t loopty_abs_i64(int64_t a) {",
                    "    return a < 0LL ? -a : a;",
                    "}",
                    "",
                ]
            )
        if "abs_i32" in self.helpers:
            lines.extend(
                [
                    "static inline int32_t loopty_abs_i32(int32_t a) {",
                    "    return a < 0 ? -a : a;",
                    "}",
                    "",
                ]
            )

        ret_c = (
            "void"
            if self.kernel.return_type is None
            else self.kernel.return_type.c_type
        )
        sig_params: list[str] = []
        for p in self.kernel.params:
            if p.is_buffer:
                qual = (
                    "const "
                    if (p.readonly or p.address_space is AddressSpace.CONSTANT)
                    else ""
                )
                sig_params.append(f"{qual}{p.dtype.c_type} *restrict {p.name}")
            elif p.dtype.is_complex:
                comp_c = p.dtype.component_type.c_type
                sig_params.append(f"{comp_c} {p.name}_re")
                sig_params.append(f"{comp_c} {p.name}_im")
            else:
                sig_params.append(f"{p.dtype.c_type} {p.name}")
        param_str = ", ".join(sig_params) if sig_params else "void"

        lines.extend(
            [
                "#if defined(__wasm__)",
                f'__attribute__((export_name("{self.kernel.name}")))',
                "#endif",
                f"{ret_c} {self.kernel.name}({param_str}) {{",
            ]
        )
        lines.extend(body_lines)
        lines.append("}")
        lines.append("")
        return "\n".join(lines)


def emit_wasm_c(kernel: LIRKernel, *, simd128: bool = True) -> str:
    """Emit freestanding zero-libc C99/WASM source directly from ``kernel``.

    When ``simd128=True``, vectorizable :class:`LIRFor` loops with
    ``vector_lanes > 1`` are lowered directly from the LIR AST to
    ``wasm_simd128.h`` intrinsics with zero regex matching.
    """
    _require_valid_lir(kernel)
    return _WasmCEmitter(kernel, simd128=simd128).emit()


# ---------------------------------------------------------------------------
# 4. WebAssembly Text (WAT) Emitter: emit_wasm_wat(kernel) -> str
# ---------------------------------------------------------------------------

_WAT_SCALAR_TYPE: dict[str, str] = {
    "f32": "f32",
    "f64": "f64",
    "i32": "i32",
    "i64": "i64",
    "u32": "i32",
    "u64": "i64",
    "bool": "i32",
}


class _WasmWATEmitter:
    """Direct structured WebAssembly Text Format (WAT) emitter from LIR."""

    def __init__(self, kernel: LIRKernel) -> None:
        self.kernel = kernel
        self.buffer_shapes: dict[str, tuple[LIRExpr, ...]] = {}
        self.buffer_dtypes: dict[str, LIRType] = {}
        self.locals: dict[str, str] = {}
        self.imports: dict[str, tuple[tuple[str, ...], str]] = {}
        self._label_counter = 0

        for p in kernel.params:
            if p.is_buffer:
                self.buffer_shapes[p.name] = p.shape
                self.buffer_dtypes[p.name] = p.dtype

    def _wat_type(self, ty: LIRType) -> str:
        if ty.is_complex:
            raise LIRCapabilityError(
                self.kernel.name,
                "wasm-wat",
                [
                    f"complex dtype {ty.scalar!r} is not supported in minimal "
                    "WAT emitter; use emit_wasm_c()"
                ],
            )
        return _WAT_SCALAR_TYPE[ty.scalar]

    def _fresh_label(self, prefix: str) -> str:
        lbl = f"${prefix}_{self._label_counter}"
        self._label_counter += 1
        return lbl

    def _declare_local(self, name: str, ty: LIRType) -> str:
        wty = self._wat_type(ty)
        if name not in self.locals:
            self.locals[name] = wty
        return f"${name}"

    def _emit_const(self, expr: LIRConst) -> str:
        sc = expr.dtype.scalar
        val = expr.value
        if sc == "bool":
            return "(i32.const 1)" if bool(val) else "(i32.const 0)"
        if sc in ("f32", "f64"):
            fv = float(val)
            if math.isnan(fv):
                return f"({sc}.const nan)"
            if math.isinf(fv):
                return f"({sc}.const {'inf' if fv > 0 else '-inf'})"
            return f"({sc}.const {fv!r})"
        wty = _WAT_SCALAR_TYPE[sc]
        return f"({wty}.const {int(val)})"

    def _linear_index_i64(self, buffer: str, indices: Sequence[LIRExpr]) -> str:
        def as_i64(e: LIRExpr) -> str:
            s = self._emit_expr(e)
            if e.dtype in (I64, U64):
                return s
            if e.dtype == U32:
                return f"(i64.extend_i32_u {s})"
            return f"(i64.extend_i32_s {s})"

        acc = as_i64(indices[0])
        shape = self.buffer_shapes.get(buffer, ())
        for k in range(1, len(indices)):
            stride_s = as_i64(shape[k]) if k < len(shape) else "(i64.const 1)"
            idx_s = as_i64(indices[k])
            acc = f"(i64.add (i64.mul {acc} {stride_s}) {idx_s})"
        return acc

    def _addr_expr(
        self, buffer: str, indices: Sequence[LIRExpr], elem_ty: LIRType
    ) -> str:
        lin = self._linear_index_i64(buffer, indices)
        byte_off = f"(i32.mul (i32.wrap_i64 {lin}) (i32.const {elem_ty.byte_width}))"
        return f"(i32.add (local.get ${buffer}) {byte_off})"

    def _emit_cast(self, inner: str, src: LIRType, dst: LIRType) -> str:
        if src.scalar == dst.scalar:
            return inner
        s, d = src.scalar, dst.scalar
        if (s, d) == ("f32", "f64"):
            return f"(f64.promote_f32 {inner})"
        if (s, d) == ("f64", "f32"):
            return f"(f32.demote_f64 {inner})"
        if d in ("f32", "f64") and src.is_int:
            sign = "s" if src.is_signed else "u"
            wsrc = _WAT_SCALAR_TYPE[s]
            return f"({d}.convert_{wsrc}_{sign} {inner})"
        if dst.is_int and src.is_float:
            sign = "s" if dst.is_signed else "u"
            wdst = _WAT_SCALAR_TYPE[d]
            return f"({wdst}.trunc_{s}_{sign} {inner})"
        if s in ("i64", "u64") and d in ("i32", "u32", "bool"):
            return f"(i32.wrap_i64 {inner})"
        if s in ("i32", "u32", "bool") and d in ("i64", "u64"):
            sign = "s" if src.is_signed else "u"
            return f"(i64.extend_i32_{sign} {inner})"
        return inner

    def _emit_expr(self, expr: LIRExpr) -> str:
        if isinstance(expr, LIRConst):
            return self._emit_const(expr)
        if isinstance(expr, LIRVar):
            return f"(local.get ${expr.name})"
        if isinstance(expr, LIRUnary):
            inner = self._emit_expr(expr.operand)
            if expr.op == "-":
                if expr.dtype.is_float:
                    return f"({expr.dtype.scalar}.neg {inner})"
                wty = self._wat_type(expr.dtype)
                return f"({wty}.sub ({wty}.const 0) {inner})"
            if expr.op == "!":
                return f"(i32.eqz {inner})"
            if expr.op == "~":
                wty = self._wat_type(expr.dtype)
                return f"({wty}.xor {inner} ({wty}.const -1))"
        if isinstance(expr, LIRBinary):
            lhs = self._emit_expr(expr.left)
            rhs = self._emit_expr(expr.right)
            op = expr.op
            op_ty = expr.left.dtype
            wty = self._wat_type(op_ty)
            if op in ("+", "-", "*"):
                m = {"+": "add", "-": "sub", "*": "mul"}[op]
                return f"({wty}.{m} {lhs} {rhs})"
            if op == "/":
                if op_ty.is_float:
                    return f"({wty}.div {lhs} {rhs})"
                sign = "s" if op_ty.is_signed else "u"
                return f"({wty}.div_{sign} {lhs} {rhs})"
            if op == "//":
                if op_ty.is_float:
                    return f"({wty}.floor ({wty}.div {lhs} {rhs}))"
                sign = "s" if op_ty.is_signed else "u"
                return f"({wty}.div_{sign} {lhs} {rhs})"
            if op == "%":
                sign = "s" if op_ty.is_signed else "u"
                return f"({wty}.rem_{sign} {lhs} {rhs})"
            if op in ("min", "max"):
                if op_ty.is_float:
                    return f"({wty}.{op} {lhs} {rhs})"
                cmp_op = ("lt" if op == "min" else "gt") + (
                    "_s" if op_ty.is_signed else "_u"
                )
                return f"(select {lhs} {rhs} ({wty}.{cmp_op} {lhs} {rhs}))"
            if op == "pow":
                fn = f"pow_{wty}"
                self.imports[fn] = ((wty, wty), wty)
                return f"(call ${fn} {lhs} {rhs})"
            if op in ("==", "!=", "<", "<=", ">", ">="):
                cmp_map = {
                    "==": "eq",
                    "!=": "ne",
                    "<": "lt",
                    "<=": "le",
                    ">": "gt",
                    ">=": "ge",
                }
                base = cmp_map[op]
                if op_ty.is_float or op in ("==", "!="):
                    return f"({wty}.{base} {lhs} {rhs})"
                sign = "s" if op_ty.is_signed else "u"
                return f"({wty}.{base}_{sign} {lhs} {rhs})"
            if op == "&&":
                return f"(i32.and {lhs} {rhs})"
            if op == "||":
                return f"(i32.or {lhs} {rhs})"
        if isinstance(expr, LIRSelect):
            c = self._emit_expr(expr.cond)
            t = self._emit_expr(expr.then_val)
            e = self._emit_expr(expr.else_val)
            return f"(select {t} {e} {c})"
        if isinstance(expr, LIRLoad):
            if not expr.indices:
                return f"(local.get ${expr.buffer})"
            addr = self._addr_expr(expr.buffer, expr.indices, expr.dtype)
            wty = self._wat_type(expr.dtype)
            if expr.dtype.is_bool:
                return f"(i32.load8_u {addr})"
            return f"({wty}.load {addr})"
        if isinstance(expr, LIRCall):
            wty = self._wat_type(expr.dtype)
            args_w = [self._emit_expr(a) for a in expr.args]
            if expr.dtype.is_float and len(args_w) == 1:
                if expr.func in ("abs", "fabs"):
                    return f"({wty}.abs {args_w[0]})"
                if expr.func in ("sqrt", "floor", "ceil"):
                    return f"({wty}.{expr.func} {args_w[0]})"
            fn_name = f"{expr.func}_{wty}"
            arg_tys = tuple(self._wat_type(a.dtype) for a in expr.args)
            self.imports[fn_name] = (arg_tys, wty)
            return f"(call ${fn_name} {' '.join(args_w)})"
        if isinstance(expr, LIRCast):
            return self._emit_cast(
                self._emit_expr(expr.expr), expr.expr.dtype, expr.dtype
            )
        raise TypeError(f"Unsupported LIRExpr in emit_wasm_wat: {type(expr).__name__}")

    def _emit_block(
        self, stmts: Sequence[LIRStmt], out: list[str], indent: int
    ) -> None:
        pad = "  " * indent
        for stmt in stmts:
            if isinstance(stmt, LIRAlloc):
                if stmt.is_buffer:
                    raise LIRCapabilityError(
                        self.kernel.name,
                        "wasm-wat",
                        [
                            f"local buffer allocation {stmt.name!r} is not supported "
                            "in minimal WAT emitter; use emit_wasm_c()"
                        ],
                    )
                local_name = self._declare_local(stmt.name, stmt.dtype)
                if stmt.init is not None:
                    out.append(
                        f"{pad}(local.set {local_name} {self._emit_expr(stmt.init)})"
                    )

            elif isinstance(stmt, LIRLet):
                local_name = self._declare_local(stmt.name, stmt.resolved_dtype)
                out.append(
                    f"{pad}(local.set {local_name} {self._emit_expr(stmt.value)})"
                )

            elif isinstance(stmt, LIRStore):
                val_w = self._emit_expr(stmt.value)
                if not stmt.indices:
                    if stmt.op is not None:
                        wty = self._wat_type(stmt.value.dtype)
                        op_m = {"+": "add", "-": "sub", "*": "mul", "/": "div"}[stmt.op]
                        val_w = f"({wty}.{op_m} (local.get ${stmt.buffer}) {val_w})"
                    out.append(f"{pad}(local.set ${stmt.buffer} {val_w})")
                else:
                    elem_ty = self.buffer_dtypes.get(stmt.buffer, stmt.value.dtype)
                    addr = self._addr_expr(stmt.buffer, stmt.indices, elem_ty)
                    wty = self._wat_type(elem_ty)
                    if stmt.op is not None:
                        op_m = {"+": "add", "-": "sub", "*": "mul", "/": "div"}[stmt.op]
                        val_w = f"({wty}.{op_m} ({wty}.load {addr}) {val_w})"
                    store_op = "i32.store8" if elem_ty.is_bool else f"{wty}.store"
                    out.append(f"{pad}({store_op} {addr} {val_w})")

            elif isinstance(stmt, LIRFor):
                v_ty = stmt.start.dtype
                wty = self._wat_type(v_ty)
                local_v = self._declare_local(stmt.var, v_ty)
                blk_lbl = self._fresh_label("break")
                loop_lbl = self._fresh_label("loop")
                ge_op = "ge_s" if v_ty.is_signed else "ge_u"
                out.append(
                    f"{pad}(local.set {local_v} {self._emit_expr(stmt.start)})"
                )
                out.append(f"{pad}(block {blk_lbl}")
                out.append(f"{pad}  (loop {loop_lbl}")
                out.append(
                    f"{pad}    (br_if {blk_lbl} ({wty}.{ge_op} "
                    f"(local.get {local_v}) {self._emit_expr(stmt.stop)}))"
                )
                self._emit_block(stmt.body, out, indent + 2)
                out.append(
                    f"{pad}    (local.set {local_v} ({wty}.add "
                    f"(local.get {local_v}) {self._emit_expr(stmt.step)}))"
                )
                out.append(f"{pad}    (br {loop_lbl})")
                out.append(f"{pad}  )")
                out.append(f"{pad})")

            elif isinstance(stmt, LIRIf):
                out.append(f"{pad}(if {self._emit_expr(stmt.cond)}")
                out.append(f"{pad}  (then")
                self._emit_block(stmt.then_body, out, indent + 2)
                out.append(f"{pad}  )")
                if stmt.else_body:
                    out.append(f"{pad}  (else")
                    self._emit_block(stmt.else_body, out, indent + 2)
                    out.append(f"{pad}  )")
                out.append(f"{pad})")

            elif isinstance(stmt, LIRWhile):
                blk_lbl = self._fresh_label("break")
                loop_lbl = self._fresh_label("while")
                ctr_local: str | None = None
                if stmt.max_iters is not None:
                    ctr_local = self._declare_local(
                        f"__while_iter_{self._label_counter}", I64
                    )
                    out.append(f"{pad}(local.set {ctr_local} (i64.const 0))")
                out.append(f"{pad}(block {blk_lbl}")
                out.append(f"{pad}  (loop {loop_lbl}")
                if ctr_local is not None and stmt.max_iters is not None:
                    out.append(
                        f"{pad}    (br_if {blk_lbl} (i64.ge_s "
                        f"(local.get {ctr_local}) {self._emit_expr(stmt.max_iters)}))"
                    )
                out.append(
                    f"{pad}    (br_if {blk_lbl} (i32.eqz {self._emit_expr(stmt.cond)}))"
                )
                self._emit_block(stmt.body, out, indent + 2)
                if ctr_local is not None:
                    out.append(
                        f"{pad}    (local.set {ctr_local} "
                        f"(i64.add (local.get {ctr_local}) (i64.const 1)))"
                    )
                out.append(f"{pad}    (br {loop_lbl})")
                out.append(f"{pad}  )")
                out.append(f"{pad})")

            elif isinstance(stmt, LIRAffineRegion):
                self._emit_block(stmt.body, out, indent)

            elif isinstance(stmt, LIRKernelCall):
                raise LIRCapabilityError(
                    self.kernel.name,
                    "wasm-wat",
                    [
                        f"LIRKernelCall({stmt.callee!r}) is not supported in minimal "
                        "WAT emitter; use emit_wasm_c()"
                    ],
                )

            elif isinstance(stmt, LIRBarrier):
                out.append(f"{pad};; lir.barrier({stmt.scope.value})")

            elif isinstance(stmt, LIRReturn):
                raise LIRCapabilityError(
                    self.kernel.name,
                    "wasm-wat",
                    [
                        "LIRReturn is not supported in minimal WAT emitter; "
                        "use emit_wasm_c()"
                    ],
                )

            elif isinstance(stmt, LIRAtomic):
                raise LIRCapabilityError(
                    self.kernel.name,
                    "wasm-wat",
                    ["LIRAtomic is not supported in minimal WAT emitter"],
                )

            else:
                raise TypeError(
                    f"Unsupported LIRStmt in emit_wasm_wat: {type(stmt).__name__}"
                )

    def emit(self) -> str:
        body_lines: list[str] = []
        self._emit_block(self.kernel.body, body_lines, indent=2)

        lines: list[str] = [
            ";; Generated by loopty.backends.lir_emitters.emit_wasm_wat "
            "(zero-loopy LIR -> WAT)",
            "(module",
        ]
        for fn_name, (arg_tys, ret_ty) in sorted(self.imports.items()):
            params_s = " ".join(f"(param {t})" for t in arg_tys)
            lines.append(
                f'  (import "env" "{fn_name}" (func ${fn_name} '
                f"{params_s} (result {ret_ty})))"
            )
        lines.append('  (memory (export "memory") 1)')

        sig_parts = [f'(export "{self.kernel.name}")']
        for p in self.kernel.params:
            wty = "i32" if p.is_buffer else self._wat_type(p.dtype)
            sig_parts.append(f"(param ${p.name} {wty})")
        if self.kernel.return_type is not None:
            sig_parts.append(f"(result {self._wat_type(self.kernel.return_type)})")

        lines.append(f"  (func {' '.join(sig_parts)}")
        for lname, lwty in self.locals.items():
            lines.append(f"    (local ${lname} {lwty})")
        lines.extend(body_lines)
        lines.append("  )")
        lines.append(")")
        lines.append("")
        return "\n".join(lines)


def emit_wasm_wat(kernel: LIRKernel) -> str:
    """Emit structured WebAssembly Text (WAT) directly from ``kernel``.

    Runs :func:`verify_lir` and rejects ``SHARED`` memory kernels.
    """
    _require_valid_lir(kernel)
    features = analyze_kernel_features(kernel)
    if features.uses_shared_mem:
        raise LIRCapabilityError(
            kernel.name,
            "wasm",
            ["kernel uses SHARED memory, which is unsupported on target 'wasm'"],
        )
    return _WasmWATEmitter(kernel).emit()


# ---------------------------------------------------------------------------
# 5. Capability-Gated Dispatcher & Backend Protocol Adapter
# ---------------------------------------------------------------------------


def emit_for_target(
    kernel: LIRKernel,
    target: str,
    *,
    registry: BackendRegistry | None = None,
    caps: TargetCaps | None = None,
    emitters: Mapping[str, Callable[..., str]] | None = None,
    **kwargs: Any,
) -> str:
    """Validate ``kernel`` against target :class:`TargetCaps` and emit source.

    Resolves ``target`` (canonical name, alias, or parameterized spec like
    ``"cuda:sm_90a"`` or ``"wasm_simd128"``) through ``registry`` (defaults to
    :data:`~loopty.backends.protocol.DEFAULT_REGISTRY`), verifies LIR invariants
    and capability compatibility, and dispatches to the matching zero-``loopy``
    emitter.
    """
    _require_valid_lir(kernel)

    reg = DEFAULT_REGISTRY if registry is None else registry
    resolved_caps = reg.caps(target) if caps is None else caps

    features = analyze_kernel_features(kernel)
    incompat = validate_target_compatibility(
        kernel, resolved_caps, features=features
    )
    if incompat:
        raise LIRCapabilityError(kernel.name, resolved_caps.name, incompat)

    canonical = resolved_caps.name.strip().lower()
    if emitters is not None and canonical in emitters:
        return emitters[canonical](kernel, **kwargs)

    if canonical in ("c", "c-source"):
        return emit_c(
            kernel,
            openmp=bool(kwargs.get("openmp", True)),
            simd=bool(kwargs.get("simd", True)),
            unroll_pragmas=bool(kwargs.get("unroll_pragmas", True)),
            restrict=bool(kwargs.get("restrict", True)),
            callees=kwargs.get("callees", ()),
            emit_callee_defs=bool(kwargs.get("emit_callee_defs", False)),
        )
    if canonical == "opencl":
        return emit_opencl(
            kernel, map_parallel=bool(kwargs.get("map_parallel", True))
        )
    if canonical == "cuda":
        return emit_cuda(
            kernel, map_parallel=bool(kwargs.get("map_parallel", True))
        )
    if canonical == "wasm":
        fmt = kwargs.get("format", "c")
        if fmt == "wat":
            return emit_wasm_wat(kernel)
        if fmt == "c":
            return emit_wasm_c(
                kernel, simd128=bool(kwargs.get("simd128", True))
            )
        raise ValueError(
            f"Unsupported WASM emission format {fmt!r}; expected 'c' or 'wat'"
        )

    raise NotImplementedError(
        f"no LIR emitter registered for target {resolved_caps.name!r}"
    )


#: Convenience alias for :func:`emit_for_target`.
emit_target = emit_for_target


class LIRTargetAdapter:
    """Lightweight :class:`~loopty.backends.protocol.Backend` for zero-``loopy`` LIR.

    Wraps a target name (resolved via :class:`BackendRegistry`) or an explicit
    :class:`TargetCaps` and provides direct ``LIRKernel`` (or ``Term``-bearing
    object) source emission without importing ``loopy``.
    """

    __slots__ = ("_caps", "_emit_kwargs", "_registry")

    def __init__(
        self,
        target_or_caps: str | TargetCaps,
        *,
        registry: BackendRegistry | None = None,
        **emit_kwargs: Any,
    ) -> None:
        self._registry = DEFAULT_REGISTRY if registry is None else registry
        if isinstance(target_or_caps, TargetCaps):
            self._caps = target_or_caps
        else:
            self._caps = self._registry.caps(target_or_caps)
        self._emit_kwargs = dict(emit_kwargs)

    @property
    def name(self) -> str:
        return self._caps.name

    @property
    def caps(self) -> TargetCaps:
        return self._caps

    def is_available(self) -> tuple[bool, str]:
        return (
            True,
            f"zero-loopy LIR source emitter available for {self._caps.name!r}",
        )

    def emit(self, kernel: LIRKernel, **kwargs: Any) -> str:
        """Emit target source code for ``kernel`` gated by ``self.caps``."""
        merged = {**self._emit_kwargs, **kwargs}
        return emit_for_target(
            kernel,
            self._caps.name,
            registry=self._registry,
            caps=self._caps,
            **merged,
        )

    def compile_schedule(
        self, schedule: Any, *args: Any, **kwargs: Any
    ) -> str:
        """Emit source for an ``LIRKernel``, ``Schedule``, or ``Term`` object."""
        if isinstance(schedule, LIRKernel):
            lir_kernel = schedule
        elif hasattr(schedule, "term") or hasattr(schedule, "_term"):
            from loopty.backends.lir_lower import lower_schedule_to_lir

            strict_soundness = kwargs.pop("strict_soundness", None)
            minimum_proof = kwargs.pop("minimum_proof", None)
            certify = bool(kwargs.pop("certify", False))
            lir_kernel = lower_schedule_to_lir(
                schedule,
                checked_by_calls=False,
                strict_soundness=strict_soundness,
                minimum_proof=minimum_proof,
                certify=certify,
            )
        else:
            raise TypeError(
                "LIRTargetAdapter.compile_schedule expects an LIRKernel, Schedule, "
                "LIRScheduleSpec, or an object with a .term attribute; "
                f"got {type(schedule).__name__}"
            )
        return self.emit(lir_kernel, **kwargs)

    def hardware_profile(self, device: Any = None) -> Any:
        return None

    def __repr__(self) -> str:
        return (
            f"LIRTargetAdapter(name={self._caps.name!r}, "
            f"kind={self._caps.kind!r})"
        )
