# SPDX-License-Identifier: MIT
"""Freestanding WebAssembly C99 + SIMD128 emitter consuming ``LIRKernel``.

This module imports **no** ``loopy``, **no** ``islpy``, and **no** ``re``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from loopty.backends.lir_emitters.common import (
    WASM_STACK_ALLOC_CUMULATIVE_LIMIT_BYTES as WASM_STACK_ALLOC_CUMULATIVE_LIMIT_BYTES,
)
from loopty.backends.lir_emitters.common import (
    WASM_STACK_ALLOC_LIMIT_BYTES as WASM_STACK_ALLOC_LIMIT_BYTES,
)
from loopty.backends.lir_emitters.common import (
    _can_negate_const,
    _const_int_value,
    _format_for_cond,
    _require_valid_lir,
    _SplitComplexMixin,
    _validate_wasm_c_buffer_alloc,
)
from loopty.ir.lir import (
    F32,
    F64,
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
from loopty.ir.lir._c_helpers import (
    emit_c_abs_call,
    emit_c_helper_defs,
    wrap_c_narrow_int,
)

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

_WASM_MATH_BUILTIN_F32: dict[str, str] = {
    "fabs": "__builtin_fabsf",
    "sqrt": "__builtin_sqrtf",
    "cbrt": "__builtin_cbrtf",
    "exp": "__builtin_expf",
    "exp2": "__builtin_exp2f",
    "expm1": "__builtin_expm1f",
    "log": "__builtin_logf",
    "log2": "__builtin_log2f",
    "log10": "__builtin_log10f",
    "log1p": "__builtin_log1pf",
    "sin": "__builtin_sinf",
    "cos": "__builtin_cosf",
    "tan": "__builtin_tanf",
    "asin": "__builtin_asinf",
    "acos": "__builtin_acosf",
    "atan": "__builtin_atanf",
    "atan2": "__builtin_atan2f",
    "sinh": "__builtin_sinhf",
    "cosh": "__builtin_coshf",
    "tanh": "__builtin_tanhf",
    "asinh": "__builtin_asinhf",
    "acosh": "__builtin_acoshf",
    "atanh": "__builtin_atanhf",
    "floor": "__builtin_floorf",
    "ceil": "__builtin_ceilf",
    "erf": "__builtin_erff",
    "erfc": "__builtin_erfcf",
    "fmin": "__builtin_fminf",
    "fmax": "__builtin_fmaxf",
    "hypot": "__builtin_hypotf",
    "copysign": "__builtin_copysignf",
    "fma": "__builtin_fmaf",
    "pow": "__builtin_powf",
}

_WASM_MATH_BUILTIN_F64: dict[str, str] = {
    "fabs": "__builtin_fabs",
    "sqrt": "__builtin_sqrt",
    "cbrt": "__builtin_cbrt",
    "exp": "__builtin_exp",
    "exp2": "__builtin_exp2",
    "expm1": "__builtin_expm1",
    "log": "__builtin_log",
    "log2": "__builtin_log2",
    "log10": "__builtin_log10",
    "log1p": "__builtin_log1p",
    "sin": "__builtin_sin",
    "cos": "__builtin_cos",
    "tan": "__builtin_tan",
    "asin": "__builtin_asin",
    "acos": "__builtin_acos",
    "atan": "__builtin_atan",
    "atan2": "__builtin_atan2",
    "sinh": "__builtin_sinh",
    "cosh": "__builtin_cosh",
    "tanh": "__builtin_tanh",
    "asinh": "__builtin_asinh",
    "acosh": "__builtin_acosh",
    "atanh": "__builtin_atanh",
    "floor": "__builtin_floor",
    "ceil": "__builtin_ceil",
    "erf": "__builtin_erf",
    "erfc": "__builtin_erfc",
    "fmin": "__builtin_fmin",
    "fmax": "__builtin_fmax",
    "hypot": "__builtin_hypot",
    "copysign": "__builtin_copysign",
    "fma": "__builtin_fma",
    "pow": "__builtin_pow",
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
        self._stack_alloc_bytes = 0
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
            if op == "<<":
                sc = expr.dtype.scalar
                self.helpers.add(f"lshift_{sc}")
                return (
                    f"loopty_lshift_{sc}(({expr.dtype.c_type})({lhs}), "
                    f"(uint64_t)({rhs}))"
                )
            if op == ">>":
                sc = expr.dtype.scalar
                self.helpers.add(f"rshift_{sc}")
                return (
                    f"loopty_rshift_{sc}(({expr.dtype.c_type})({lhs}), "
                    f"(uint64_t)({rhs}))"
                )
            if op == "+" and _can_negate_const(expr.right):
                assert isinstance(expr.right, LIRConst)
                pos_rhs = self._emit_const(
                    LIRConst(-expr.right.value, expr.right.dtype)  # type: ignore[operator]
                )
                return wrap_c_narrow_int(expr.dtype, f"({lhs} - {pos_rhs})")
            return wrap_c_narrow_int(expr.dtype, f"({lhs} {op} {rhs})")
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
                return emit_c_abs_call(expr.dtype, args_c, self.helpers)
            if expr.dtype == F32 and expr.func in _WASM_MATH_BUILTIN_F32:
                return f"{_WASM_MATH_BUILTIN_F32[expr.func]}({args_c})"
            if expr.dtype == F64 and expr.func in _WASM_MATH_BUILTIN_F64:
                return f"{_WASM_MATH_BUILTIN_F64[expr.func]}({args_c})"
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
                    static_total, self._stack_alloc_bytes = (
                        _validate_wasm_c_buffer_alloc(
                            self.kernel.name,
                            stmt,
                            self._stack_alloc_bytes,
                        )
                    )
                    self.buffer_shapes[stmt.name] = stmt.shape
                    self.buffer_dtypes[stmt.name] = stmt.dtype
                    is_cpx = stmt.dtype.is_complex
                    decl_n = 2 * static_total if is_cpx else static_total
                    total_expr = f"{static_total}LL"
                    out.append(f"{pad}{stmt.dtype.c_type} {stmt.name}[{decl_n}];")
                    if stmt.init is not None:
                        iv = f"__init_{stmt.name}"
                        if is_cpx:
                            ipre: list[str] = []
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
                step_const = _const_int_value(stmt.step)
                cond_c = _format_for_cond(stmt.var, e_c, step_c, step_const)
                out.append(
                    f"{pad}for ({v_ty} {stmt.var} = {s_c}; "
                    f"{cond_c}; {stmt.var} += {step_c}) {{"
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

            elif isinstance(stmt, LIRBreak):
                out.append(f"{pad}break;")

            elif isinstance(stmt, LIRContinue):
                out.append(f"{pad}continue;")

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
        wasm_extra_helpers = {
            h
            for h in self.helpers
            if h.startswith(("abs_", "lshift_", "rshift_"))
        }
        lines.extend(emit_c_helper_defs(wasm_extra_helpers))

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
