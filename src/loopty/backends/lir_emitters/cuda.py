# SPDX-License-Identifier: MIT
"""CUDA C++ emitter consuming structured :class:`~loopty.ir.lir.LIRKernel`.

This module imports **no** ``loopy``, **no** ``islpy``, and **no** ``re``.
"""

from __future__ import annotations

from collections.abc import Sequence

from loopty.backends.lir_emitters.common import (
    GPU_PRIVATE_STACK_LIMIT_BYTES as GPU_PRIVATE_STACK_LIMIT_BYTES,
)
from loopty.backends.lir_emitters.common import (
    KernelFeatures,
    _can_negate_const,
    _const_int_value,
    _format_float_literal,
    _format_for_cond,
    _require_valid_lir,
    _SplitComplexMixin,
    _validate_gpu_private_alloc,
    _validate_gpu_shared_alloc,
    analyze_kernel_features,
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
    LIRBreak,
    LIRCall,
    LIRCast,
    LIRConst,
    LIRContinue,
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
)

# ---------------------------------------------------------------------------
# 2. CUDA C++ Emitter: emit_cuda(kernel) -> str
# ---------------------------------------------------------------------------

_CUDA_AXIS = ("x", "y", "z")

_CUDA_MATH_F32: dict[str, str] = {
    "abs": "fabsf",
    "fabs": "fabsf",
    "sqrt": "sqrtf",
    "cbrt": "cbrtf",
    "exp": "expf",
    "exp2": "exp2f",
    "expm1": "expm1f",
    "log": "logf",
    "log2": "log2f",
    "log10": "log10f",
    "log1p": "log1pf",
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
    "asinh": "asinhf",
    "acosh": "acoshf",
    "atanh": "atanhf",
    "floor": "floorf",
    "ceil": "ceilf",
    "erf": "erff",
    "erfc": "erfcf",
    "fmin": "fminf",
    "fmax": "fmaxf",
    "hypot": "hypotf",
    "copysign": "copysignf",
    "fma": "fmaf",
    "pow": "powf",
}

_CUDA_MATH_F64: dict[str, str] = {
    "abs": "fabs",
    "fabs": "fabs",
    "sqrt": "sqrt",
    "cbrt": "cbrt",
    "exp": "exp",
    "exp2": "exp2",
    "expm1": "expm1",
    "log": "log",
    "log2": "log2",
    "log10": "log10",
    "log1p": "log1p",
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
    "asinh": "asinh",
    "acosh": "acosh",
    "atanh": "atanh",
    "floor": "floor",
    "ceil": "ceil",
    "erf": "erf",
    "erfc": "erfc",
    "fmin": "fmin",
    "fmax": "fmax",
    "hypot": "hypot",
    "copysign": "copysign",
    "fma": "fma",
    "pow": "pow",
}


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
        self._private_alloc_bytes = 0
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
        if sc in ("u8", "u16", "u32"):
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
                    ty_c = stmt.dtype.c_type
                    is_cpx = stmt.dtype.is_complex
                    if stmt.address_space is AddressSpace.SHARED:
                        static_total = _validate_gpu_shared_alloc(
                            self.kernel.name, "cuda", stmt
                        )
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
                        static_total, self._private_alloc_bytes = (
                            _validate_gpu_private_alloc(
                                self.kernel.name,
                                "cuda",
                                stmt,
                                self._private_alloc_bytes,
                            )
                        )
                        decl_n = 2 * static_total if is_cpx else static_total
                        total_expr = f"{static_total}LL"
                        out.append(f"{pad}{ty_c} {stmt.name}[{decl_n}];")
                        if stmt.init is not None:
                            iv = f"__init_{stmt.name}"
                            if is_cpx:
                                ipre = []
                                ire, iim = self._emit_complex_expr(stmt.init, ipre, pad)
                                out.extend(ipre)
                                out.append(
                                    f"{pad}for (int64_t {iv} = 0LL; "
                                    f"{iv} < ({total_expr}); ++{iv}) {{"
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
                                    f"{iv} < ({total_expr}); ++{iv}) {{"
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
                step_const = _const_int_value(stmt.step)
                cond_c = _format_for_cond(stmt.var, e_c, step_c, step_const)
                if self.map_parallel and stmt.parallel and parallel_depth < 3:
                    ax = _CUDA_AXIS[parallel_depth]
                    s_const = _const_int_value(stmt.start)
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
                        f"{cond_c}; {stmt.var} += {stride_expr}) {{"
                    )
                    self._emit_block(stmt.body, out, indent + 1, parallel_depth + 1)
                    out.append(f"{pad}}}")
                else:
                    if stmt.unroll is not None and stmt.unroll > 1:
                        out.append(f"{pad}#pragma unroll {stmt.unroll}")
                    out.append(
                        f"{pad}for ({v_ty} {stmt.var} = {s_c}; "
                        f"{cond_c}; {stmt.var} += {step_c}) {{"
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

            elif isinstance(stmt, LIRBreak):
                out.append(f"{pad}break;")

            elif isinstance(stmt, LIRContinue):
                out.append(f"{pad}continue;")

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
