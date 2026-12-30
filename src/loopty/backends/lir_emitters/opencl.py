# SPDX-License-Identifier: MIT
"""OpenCL C emitter consuming structured :class:`~loopty.ir.lir.LIRKernel`.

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
# 1. OpenCL C Emitter: emit_opencl(kernel) -> str
# ---------------------------------------------------------------------------

_OPENCL_SCALAR_TYPE: dict[str, str] = {
    "f32": "float",
    "f64": "double",
    "i8": "char",
    "i16": "short",
    "i32": "int",
    "i64": "long",
    "u8": "uchar",
    "u16": "ushort",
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
        "cbrt",
        "exp",
        "exp2",
        "expm1",
        "log",
        "log2",
        "log10",
        "log1p",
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
        "asinh",
        "acosh",
        "atanh",
        "floor",
        "ceil",
        "erf",
        "erfc",
        "fmin",
        "fmax",
        "hypot",
        "copysign",
        "fma",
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
        self._private_alloc_bytes = 0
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
                    ty_c = self._ocl_type(stmt.dtype)
                    is_cpx = stmt.dtype.is_complex
                    if stmt.address_space is AddressSpace.SHARED:
                        static_total = _validate_gpu_shared_alloc(
                            self.kernel.name, "opencl", stmt
                        )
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
                        static_total, self._private_alloc_bytes = (
                            _validate_gpu_private_alloc(
                                self.kernel.name,
                                "opencl",
                                stmt,
                                self._private_alloc_bytes,
                            )
                        )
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
                step_const = _const_int_value(stmt.step)
                cond_c = _format_for_cond(stmt.var, e_c, step_c, step_const)
                if self.map_parallel and stmt.parallel and parallel_depth < 3:
                    dim = parallel_depth
                    s_const = _const_int_value(stmt.start)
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
                        f"{cond_c}; {stmt.var} += {stride_expr}) {{"
                    )
                    self._emit_block(stmt.body, out, indent + 1, parallel_depth + 1)
                    out.append(f"{pad}}}")
                else:
                    if stmt.unroll is not None and stmt.unroll > 1:
                        out.append(f"{pad}/* lir.for: unroll={stmt.unroll} */")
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

            elif isinstance(stmt, LIRBreak):
                out.append(f"{pad}break;")

            elif isinstance(stmt, LIRContinue):
                out.append(f"{pad}continue;")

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
