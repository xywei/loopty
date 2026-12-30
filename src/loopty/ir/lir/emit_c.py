# SPDX-License-Identifier: MIT
"""Dependency-free C99 emitter consuming :class:`~loopty.ir.lir.nodes.LIRKernel`."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from loopty.ir.lir._c_helpers import (
    _C_MATH_F32 as _C_MATH_F32,
)
from loopty.ir.lir._c_helpers import (
    _C_MATH_F64 as _C_MATH_F64,
)
from loopty.ir.lir._c_helpers import (
    emit_c_helper_defs as emit_c_helper_defs,
)
from loopty.ir.lir._c_helpers import (
    format_c_for_cond as _format_c_for_cond,
)
from loopty.ir.lir.affine import _eval_const_int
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
    _contains_loop_or_sync,
)
from loopty.ir.lir.types import F32, F64, I64, AddressSpace, LIRType

#: Maximum byte size of a single compile-time-constant ``LIRAlloc`` buffer
#: kept on the C stack. Larger static buffers and all dynamic-extent buffers
#: are heap-allocated to prevent C99 stack-VLA overflow (SIGSEGV).
STACK_ALLOC_THRESHOLD_BYTES: int = 32 * 1024  # 32 KiB

#: Cumulative byte budget for stack-allocated ``LIRAlloc`` buffers within a
#: single emitted C function. Additional static buffers spill to the heap so
#: many medium buffers cannot exhaust the thread stack.
STACK_ALLOC_CUMULATIVE_LIMIT_BYTES: int = 256 * 1024  # 256 KiB


@dataclass
class _ScopeFrame:
    """Tracks heap-allocated ``LIRAlloc`` buffers owned by a lexical C scope."""

    kind: str  # "func", "loop", or "block"
    heap_allocs: list[str] = field(default_factory=list)


def _ends_with_unconditional_jump(stmts: Sequence[LIRStmt]) -> bool:
    """Return True if ``stmts`` always transfers control out before falling through."""
    if not stmts:
        return False
    last = stmts[-1]
    if isinstance(last, (LIRReturn, LIRBreak, LIRContinue)):
        return True
    if isinstance(last, LIRAffineRegion) and last.anchor_kind == "label":
        return _ends_with_unconditional_jump(last.body)
    if (
        isinstance(last, LIRIf)
        and bool(last.else_body)
        and _ends_with_unconditional_jump(last.then_body)
        and _ends_with_unconditional_jump(last.else_body)
    ):
        return True
    return False


class _CEmitter:
    """Clean C99 code generator consuming :class:`LIRKernel`."""

    def __init__(
        self,
        kernel: LIRKernel,
        *,
        openmp: bool = True,
        simd: bool = True,
        unroll_pragmas: bool = True,
        restrict: bool = True,
        callees: Sequence[LIRKernel] = (),
        emit_callee_defs: bool = False,
    ) -> None:
        self.kernel = kernel
        self.openmp = openmp
        self.simd = simd
        self.unroll_pragmas = unroll_pragmas
        self.restrict = restrict
        self.callees = tuple(callees)
        self.emit_callee_defs = emit_callee_defs
        self.buffer_shapes: dict[str, tuple[LIRExpr, ...]] = {}
        self.buffer_dtypes: dict[str, LIRType] = {}
        self.scalar_dtypes: dict[str, LIRType] = {}
        self.scalar_allocs: set[str] = set()
        self.helpers: set[str] = set()
        self._while_counter = 0
        self._ctmp_counter = 0
        self._stack_alloc_bytes = 0
        self._scope_stack: list[_ScopeFrame] = []
        self._hoisted_alloc_counts: dict[int, str] = {}
        self._dlopen_vars: dict[tuple[str, str], str] = {}
        from loopty.ir.lir._c_ident import build_lir_c_ident_map

        self._c_names: dict[str, str] = build_lir_c_ident_map(kernel)
        for p in kernel.params:
            if p.is_buffer:
                self.buffer_shapes[p.name] = p.shape
                self.buffer_dtypes[p.name] = p.dtype
            else:
                self.scalar_dtypes[p.name] = p.dtype

    def _cid(self, name: str) -> str:
        return self._c_names.get(name, name)

    def _fresh_ctmp(self, prefix: str = "__ctmp") -> str:
        idx = self._ctmp_counter
        self._ctmp_counter += 1
        return f"{prefix}_{idx}"

    def _format_signature(
        self, knl: LIRKernel, c_names: dict[str, str] | None = None
    ) -> str:
        names_map = self._c_names if c_names is None else c_names
        ret_c = "void" if knl.return_type is None else knl.return_type.c_type
        sig_params: list[str] = []
        for p in knl.params:
            cname = names_map.get(p.name, p.name)
            if p.is_buffer:
                qual = (
                    "const "
                    if (p.readonly or p.address_space is AddressSpace.CONSTANT)
                    else ""
                )
                r_qual = "__restrict__ " if self.restrict else ""
                sig_params.append(f"{qual}{p.dtype.c_type} *{r_qual}{cname}")
            elif p.dtype.is_complex:
                comp_c = p.dtype.component_type.c_type
                sig_params.append(f"{comp_c} {cname}_re")
                sig_params.append(f"{comp_c} {cname}_im")
            else:
                sig_params.append(f"{p.dtype.c_type} {cname}")
        param_str = ", ".join(sig_params) if sig_params else "void"
        return f"{ret_c} {knl.name}({param_str})"

    def emit(self) -> str:
        from loopty.ir.lir._foreign_c import (
            collect_foreign_calls,
            emit_foreign_preamble,
        )

        all_foreign_calls = collect_foreign_calls(
            self.kernel, self.callees if self.emit_callee_defs else ()
        )
        foreign_specs = tuple(fc.spec for fc in all_foreign_calls)
        (
            ffi_includes,
            ffi_decl_lines,
            dlopen_vars,
            ffi_resolver_name,
        ) = emit_foreign_preamble(foreign_specs)
        self._dlopen_vars = dlopen_vars

        callee_blocks: list[list[str]] = []
        for callee in self.callees:
            if self.emit_callee_defs:
                sub = _CEmitter(
                    callee,
                    openmp=self.openmp,
                    simd=self.simd,
                    unroll_pragmas=self.unroll_pragmas,
                    restrict=self.restrict,
                )
                sub._dlopen_vars = dlopen_vars
                sub_body: list[str] = []
                sub._emit_block(callee.body, sub_body, indent=1, in_parallel=False)
                if callee.return_type is not None and (
                    "__return__" in sub.scalar_dtypes
                    or "__return__" in sub.scalar_allocs
                ):
                    sub_body.append("    return __return__;")
                self.helpers.update(sub.helpers)
                sig = self._format_signature(callee, sub._c_names)
                callee_blocks.append([f"static {sig} {{", *sub_body, "}", ""])
            else:
                from loopty.ir.lir._c_ident import build_lir_c_ident_map

                c_sig = self._format_signature(callee, build_lir_c_ident_map(callee))
                callee_blocks.append([f"extern {c_sig};", ""])

        body_lines: list[str] = []
        if ffi_resolver_name is not None:
            body_lines.append(f"    {ffi_resolver_name}();")
        self._emit_block(self.kernel.body, body_lines, indent=1, in_parallel=False)
        if self.kernel.return_type is not None and (
            "__return__" in self.scalar_dtypes
            or "__return__" in self.scalar_allocs
        ):
            body_lines.append("    return __return__;")

        from loopty.ir.lir._c_ident import format_c_alias_comment

        alias_line = format_c_alias_comment(self._c_names)
        lines: list[str] = [
            "/* Generated by loopty.ir.lir.emit_c (zero-loopy LIR -> C99) */",
            *([alias_line] if alias_line is not None else []),
            "#include <limits.h>",
            "#include <math.h>",
            "#include <stdbool.h>",
            "#include <stddef.h>",
            "#include <stdint.h>",
            "#include <stdlib.h>",
            *ffi_includes,
            "",
        ]

        lines.extend(emit_c_helper_defs(self.helpers))

        if ffi_decl_lines:
            lines.extend(ffi_decl_lines)

        for block in callee_blocks:
            lines.extend(block)

        lines.append(f"{self._format_signature(self.kernel)} {{")
        lines.extend(body_lines)
        lines.append("}")
        lines.append("")
        return "\n".join(lines)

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
            stride_expr = self._emit_expr(shape[k], pre, pad) if k < len(shape) else "1"
            idx_expr = self._emit_expr(indices[k], pre, pad)
            acc = f"(({acc}) * ({stride_expr}) + ({idx_expr}))"
        return acc

    def _emit_float_lit(self, fv: float, *, f32: bool) -> str:
        if f32:
            if math.isnan(fv):
                return "((float)NAN)"
            if math.isinf(fv):
                return "((float)INFINITY)" if fv > 0 else "((float)-INFINITY)"
            txt = repr(fv)
            if "." not in txt and "e" not in txt and "E" not in txt:
                txt += ".0"
            return f"{txt}f"
        if math.isnan(fv):
            return "((double)NAN)"
        if math.isinf(fv):
            return "((double)INFINITY)" if fv > 0 else "((double)-INFINITY)"
        txt = repr(fv)
        if "." not in txt and "e" not in txt and "E" not in txt:
            txt += ".0"
        return txt

    def _emit_const(self, expr: LIRConst) -> str:
        val = expr.value
        sc = expr.dtype.scalar
        if sc == "bool":
            return "true" if bool(val) else "false"
        if sc == "f64":
            return self._emit_float_lit(float(val), f32=False)  # type: ignore[arg-type]
        if sc == "f32":
            return self._emit_float_lit(float(val), f32=True)  # type: ignore[arg-type]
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

    def _emit_complex_expr(
        self,
        expr: LIRExpr,
        pre: list[str],
        pad: str,
    ) -> tuple[str, str]:
        """Lower complex ``LIRExpr`` to explicit scalar ``(re, im)`` C99 exprs."""
        dt = expr.dtype
        f32 = dt.scalar == "complex64"
        comp_c = "float" if f32 else "double"
        zero_lit = "0.0f" if f32 else "0.0"

        if not dt.is_complex:
            val = self._emit_expr(expr, pre, pad)
            if dt.scalar not in ("f32", "f64"):
                val = f"(({comp_c})({val}))"
            return val, zero_lit

        if isinstance(expr, LIRConst):
            z = complex(expr.value)  # type: ignore[arg-type]
            return (
                self._emit_float_lit(z.real, f32=f32),
                self._emit_float_lit(z.imag, f32=f32),
            )

        if isinstance(expr, LIRVar):
            cn = self._cid(expr.name)
            return f"{cn}_re", f"{cn}_im"

        if isinstance(expr, LIRLoad):
            cb = self._cid(expr.buffer)
            if not expr.indices:
                return f"{cb}_re", f"{cb}_im"
            idx_c = self._linear_index(expr.buffer, expr.indices, pre, pad)
            idx_var = self._fresh_ctmp("__cidx")
            re_var = self._fresh_ctmp("__cre")
            im_var = self._fresh_ctmp("__cim")
            pre.append(f"{pad}const int64_t {idx_var} = (int64_t)({idx_c});")
            pre.append(
                f"{pad}const {comp_c} {re_var} = {cb}[2LL * {idx_var}];"
            )
            pre.append(
                f"{pad}const {comp_c} {im_var} = {cb}[2LL * {idx_var} + 1LL];"
            )
            return re_var, im_var

        if isinstance(expr, LIRUnary):
            if expr.op == "-":
                are, aim = self._emit_complex_expr(expr.operand, pre, pad)
                return f"(-({are}))", f"(-({aim}))"
            if expr.op == "conj":
                are, aim = self._emit_complex_expr(expr.operand, pre, pad)
                return are, f"(-({aim}))"
            if expr.op == "cexp_i":
                cos_fn = "cosf" if f32 else "cos"
                sin_fn = "sinf" if f32 else "sin"
                exp_fn = "expf" if f32 else "exp"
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
                cos_fn = "cosf" if f32 else "cos"
                sin_fn = "sinf" if f32 else "sin"
                exp_fn = "expf" if f32 else "exp"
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
                b_re, b_im = self._emit_complex_expr(expr.right, pre, pad)
                a_re, a_im = sc, zero_lit
                if op == "+":
                    return f"({sc} + {b_re})", b_im
                if op == "-":
                    return f"({sc} - {b_re})", f"(-({b_im}))"
                if op == "*":
                    sc_v = self._fresh_ctmp("__csca")
                    re_v = self._fresh_ctmp("__cre")
                    im_v = self._fresh_ctmp("__cim")
                    pre.append(f"{pad}const {comp_c} {sc_v} = {sc};")
                    pre.append(f"{pad}const {comp_c} {re_v} = ({sc_v} * {b_re});")
                    pre.append(f"{pad}const {comp_c} {im_v} = ({sc_v} * {b_im});")
                    return re_v, im_v
            elif expr.left.dtype.is_complex and not expr.right.dtype.is_complex:
                a_re, a_im = self._emit_complex_expr(expr.left, pre, pad)
                sc = self._emit_expr(expr.right, pre, pad)
                b_re, b_im = sc, zero_lit
                if op == "+":
                    return f"({a_re} + {sc})", a_im
                if op == "-":
                    return f"({a_re} - {sc})", a_im
                if op == "*":
                    sc_v = self._fresh_ctmp("__csca")
                    re_v = self._fresh_ctmp("__cre")
                    im_v = self._fresh_ctmp("__cim")
                    pre.append(f"{pad}const {comp_c} {sc_v} = {sc};")
                    pre.append(f"{pad}const {comp_c} {re_v} = ({a_re} * {sc_v});")
                    pre.append(f"{pad}const {comp_c} {im_v} = ({a_im} * {sc_v});")
                    return re_v, im_v
                if op == "/":
                    sc_v = self._fresh_ctmp("__csca")
                    re_v = self._fresh_ctmp("__cre")
                    im_v = self._fresh_ctmp("__cim")
                    pre.append(f"{pad}const {comp_c} {sc_v} = {sc};")
                    pre.append(f"{pad}const {comp_c} {re_v} = ({a_re} / {sc_v});")
                    pre.append(f"{pad}const {comp_c} {im_v} = ({a_im} / {sc_v});")
                    return re_v, im_v
            else:
                a_re, a_im = self._emit_complex_expr(expr.left, pre, pad)
                b_re, b_im = self._emit_complex_expr(expr.right, pre, pad)

            if op == "+":
                re_v = self._fresh_ctmp("__cre")
                im_v = self._fresh_ctmp("__cim")
                pre.append(f"{pad}const {comp_c} {re_v} = ({a_re} + {b_re});")
                pre.append(f"{pad}const {comp_c} {im_v} = ({a_im} + {b_im});")
                return re_v, im_v
            if op == "-":
                re_v = self._fresh_ctmp("__cre")
                im_v = self._fresh_ctmp("__cim")
                pre.append(f"{pad}const {comp_c} {re_v} = ({a_re} - {b_re});")
                pre.append(f"{pad}const {comp_c} {im_v} = ({a_im} - {b_im});")
                return re_v, im_v
            if op == "*":
                re_v = self._fresh_ctmp("__cre")
                im_v = self._fresh_ctmp("__cim")
                pre.append(
                    f"{pad}const {comp_c} {re_v} = ({a_re} * {b_re} - {a_im} * {b_im});"
                )
                pre.append(
                    f"{pad}const {comp_c} {im_v} = ({a_re} * {b_im} + {a_im} * {b_re});"
                )
                return re_v, im_v
            if op == "/":
                den_v = self._fresh_ctmp("__cden")
                re_v = self._fresh_ctmp("__cre")
                im_v = self._fresh_ctmp("__cim")
                pre.append(
                    f"{pad}const {comp_c} {den_v} = "
                    f"({b_re} * {b_re} + {b_im} * {b_im});"
                )
                pre.append(
                    f"{pad}const {comp_c} {re_v} = "
                    f"({a_re} * {b_re} + {a_im} * {b_im}) / {den_v};"
                )
                pre.append(
                    f"{pad}const {comp_c} {im_v} = "
                    f"({a_im} * {b_re} - {a_re} * {b_im}) / {den_v};"
                )
                return re_v, im_v

        if isinstance(expr, LIRSelect):
            cond_c = self._emit_expr(expr.cond, pre, pad)
            cond_v = self._fresh_ctmp("__ccond")
            pre.append(f"{pad}const bool {cond_v} = ({cond_c});")
            t_re, t_im = self._emit_complex_expr(expr.then_val, pre, pad)
            e_re, e_im = self._emit_complex_expr(expr.else_val, pre, pad)
            re_v = self._fresh_ctmp("__cre")
            im_v = self._fresh_ctmp("__cim")
            pre.append(
                f"{pad}const {comp_c} {re_v} = ({cond_v} ? ({t_re}) : ({e_re}));"
            )
            pre.append(
                f"{pad}const {comp_c} {im_v} = ({cond_v} ? ({t_im}) : ({e_im}));"
            )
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

        raise TypeError(
            f"Unsupported complex LIRExpr in emit_c: {type(expr).__name__}"
        )

    def _emit_expr(
        self,
        expr: LIRExpr,
        pre: list[str] | None = None,
        pad: str = "",
    ) -> str:
        if isinstance(expr, LIRConst):
            return self._emit_const(expr)
        if isinstance(expr, LIRVar):
            return self._cid(expr.name)
        if isinstance(expr, LIRUnary):
            if expr.op in ("real", "imag", "cabs"):
                buf = pre if pre is not None else []
                are, aim = self._emit_complex_expr(expr.operand, buf, pad)
                if expr.op == "real":
                    return are
                if expr.op == "imag":
                    return aim
                fn = "hypotf" if expr.dtype == F32 else "hypot"
                return f"{fn}({are}, {aim})"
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
                    f"Unsupported complex scalar binary op in emit_c: {expr.op!r}"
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
            if (
                op == "+"
                and isinstance(expr.right, LIRConst)
                and not isinstance(expr.right.value, (bool, complex))
                and expr.right.value < 0  # type: ignore[operator]
            ):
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
            cb = self._cid(expr.buffer)
            if not expr.indices:
                return cb
            idx = self._linear_index(expr.buffer, expr.indices, pre, pad)
            return f"{cb}[{idx}]"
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
                fn = "hypotf" if expr.dtype == F32 else "hypot"
                return f"{fn}({are}, {aim})"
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
            if expr.dtype == F32 and expr.func in _C_MATH_F32:
                return f"{_C_MATH_F32[expr.func]}({args_c})"
            if expr.func in _C_MATH_F64:
                return f"{_C_MATH_F64[expr.func]}({args_c})"
            return f"{expr.func}({args_c})"
        if isinstance(expr, LIRCast):
            if expr.expr.dtype.is_complex:
                buf = pre if pre is not None else []
                are, _aim = self._emit_complex_expr(expr.expr, buf, pad)
                return f"(({expr.dtype.c_type})({are}))"
            inner = self._emit_expr(expr.expr, pre, pad)
            return f"(({expr.dtype.c_type})({inner}))"
        raise TypeError(f"Unsupported LIRExpr in emit_c: {type(expr).__name__}")

    def _emit_buffer_slice(
        self,
        sl: LIRBufferSlice,
        pre: list[str] | None = None,
        pad: str = "",
    ) -> str:
        shape = self.buffer_shapes.get(sl.buffer, ())
        parts: list[str] = []
        if sl.indices:
            acc = self._emit_expr(sl.indices[0], pre, pad)
            for k in range(1, len(sl.indices)):
                stride_e = (
                    self._emit_expr(shape[k], pre, pad) if k < len(shape) else "1LL"
                )
                idx_e = self._emit_expr(sl.indices[k], pre, pad)
                acc = f"(({acc}) * ({stride_e}) + ({idx_e}))"
            for k in range(len(sl.indices), len(shape)):
                stride_e = self._emit_expr(shape[k], pre, pad)
                acc = f"(({acc}) * ({stride_e}))"
            parts.append(acc)
        if not (
            isinstance(sl.offset, LIRConst)
            and sl.offset.dtype.is_int
            and not isinstance(sl.offset.value, bool)
            and int(sl.offset.value) == 0
        ):
            parts.append(self._emit_expr(sl.offset, pre, pad))
        cb = self._cid(sl.buffer)
        if not parts:
            return cb
        flat_off = parts[0] if len(parts) == 1 else f"(({parts[0]}) + ({parts[1]}))"
        bdt = self.buffer_dtypes.get(sl.buffer)
        if bdt is not None and bdt.is_complex:
            flat_off = f"(2LL * ({flat_off}))"
        return f"({cb} + ({flat_off}))"

    def _static_positive_prod(self, shape: Sequence[LIRExpr]) -> int | None:
        """Return positive compile-time element count for ``shape``, or ``None``."""
        if not all(
            isinstance(s, LIRConst)
            and s.dtype.is_int
            and not isinstance(s.value, bool)
            and int(s.value) > 0  # type: ignore[arg-type]
            for s in shape
        ):
            return None
        static_prod = 1
        for s in shape:
            assert isinstance(s, LIRConst)
            static_prod *= int(s.value)  # type: ignore[arg-type]
        return static_prod

    def _can_stack_alloc(self, stmt: LIRAlloc, static_prod: int | None) -> bool:
        """Return True if a buffer ``LIRAlloc`` fits within stack byte limits."""
        if static_prod is None:
            return False
        nbytes = static_prod * stmt.dtype.byte_width
        return (
            nbytes <= STACK_ALLOC_THRESHOLD_BYTES
            and self._stack_alloc_bytes + nbytes <= STACK_ALLOC_CUMULATIVE_LIMIT_BYTES
        )

    def _body_has_heap_alloc(self, stmts: Sequence[LIRStmt]) -> bool:
        """Return True if ``stmts`` contains any buffer ``LIRAlloc`` lowered to heap."""
        for st in stmts:
            if isinstance(st, LIRAlloc) and st.is_buffer:
                if not self._can_stack_alloc(st, self._static_positive_prod(st.shape)):
                    return True
            elif isinstance(st, LIRIf):
                if self._body_has_heap_alloc(
                    st.then_body
                ) or self._body_has_heap_alloc(st.else_body):
                    return True
            elif isinstance(st, LIRAffineRegion):
                if self._body_has_heap_alloc(st.body):
                    return True
        return False

    def _active_heap_allocs_for_loop_exit(self) -> list[str]:
        """Collect active heap buffers to free before ``break`` / ``continue``."""
        to_free: list[str] = []
        for frame in reversed(self._scope_stack):
            to_free.extend(reversed(frame.heap_allocs))
            if frame.kind == "loop":
                break
        return to_free

    def _active_heap_allocs_for_return(self) -> list[str]:
        """Collect all active heap buffers to free before ``return``."""
        to_free: list[str] = []
        for frame in reversed(self._scope_stack):
            to_free.extend(reversed(frame.heap_allocs))
        return to_free

    def _emit_block(
        self,
        stmts: Sequence[LIRStmt],
        out: list[str],
        indent: int,
        *,
        in_parallel: bool = False,
        scope_kind: str | None = "func",
    ) -> None:
        pad = "    " * indent
        pushed_frame: _ScopeFrame | None = None
        if scope_kind is not None:
            pushed_frame = _ScopeFrame(kind=scope_kind)
            self._scope_stack.append(pushed_frame)
        try:
            self._emit_stmts(stmts, out, indent, pad, in_parallel=in_parallel)
            if (
                pushed_frame is not None
                and pushed_frame.heap_allocs
                and not _ends_with_unconditional_jump(stmts)
            ):
                for buf_name in reversed(pushed_frame.heap_allocs):
                    out.append(f"{pad}free({self._cid(buf_name)});")
        finally:
            if pushed_frame is not None:
                self._scope_stack.pop()

    def _emit_buffer_init(
        self,
        stmt: LIRAlloc,
        bound_expr: str,
        out: list[str],
        pad: str,
        *,
        use_size_t: bool,
    ) -> None:
        assert stmt.init is not None
        cname = self._cid(stmt.name)
        idx_var = f"__init_{cname}"
        idx_ty = "size_t" if use_size_t else "int64_t"
        zero_lit = "(size_t)0" if use_size_t else "0"
        two_lit = "(size_t)2" if use_size_t else "2LL"
        one_lit = "(size_t)1" if use_size_t else "1LL"
        bound_c = bound_expr if use_size_t else f"({bound_expr})"
        if stmt.dtype.is_complex:
            init_pre: list[str] = []
            ire, iim = self._emit_complex_expr(stmt.init, init_pre, pad)
            out.extend(init_pre)
            out.append(
                f"{pad}for ({idx_ty} {idx_var} = {zero_lit}; "
                f"{idx_var} < {bound_c}; ++{idx_var}) {{"
            )
            out.append(f"{pad}    {cname}[{two_lit} * {idx_var}] = {ire};")
            out.append(
                f"{pad}    {cname}[{two_lit} * {idx_var} + {one_lit}] = {iim};"
            )
            out.append(f"{pad}}}")
        else:
            init_pre = []
            init_c = self._emit_expr(stmt.init, init_pre, pad)
            out.extend(init_pre)
            out.append(
                f"{pad}for ({idx_ty} {idx_var} = {zero_lit}; "
                f"{idx_var} < {bound_c}; ++{idx_var}) {{"
            )
            out.append(f"{pad}    {cname}[{idx_var}] = {init_c};")
            out.append(f"{pad}}}")

    def _emit_heap_buffer_alloc(
        self,
        stmt: LIRAlloc,
        static_prod: int | None,
        out: list[str],
        pad: str,
    ) -> str:
        """Emit heap allocation for buffer ``stmt`` and return its count C expr."""
        self.helpers.add("heap_alloc")
        r_qual = "__restrict__ " if self.restrict else ""
        elem_sz = (
            f"((size_t)2 * sizeof({stmt.dtype.c_type}))"
            if stmt.dtype.is_complex
            else f"sizeof({stmt.dtype.c_type})"
        )
        pre: list[str] = []
        if static_prod is not None:
            count_expr = f"(size_t){static_prod}ULL"
        else:
            dim_exprs = [
                "loopty_dim_to_size((int64_t)"
                f"({self._emit_expr(s, pre, pad)}))"
                for s in stmt.shape
            ]
            acc_dim = dim_exprs[0]
            for de in dim_exprs[1:]:
                acc_dim = f"loopty_checked_mul_size({acc_dim}, {de})"
            count_var = self._fresh_ctmp("__alloc_n")
            pre.append(f"{pad}const size_t {count_var} = {acc_dim};")
            count_expr = count_var
        out.extend(pre)
        cname = self._cid(stmt.name)
        out.append(
            f"{pad}{stmt.dtype.c_type} *{r_qual}{cname} = "
            f"({stmt.dtype.c_type} *)loopty_heap_alloc("
            f"{count_expr}, {elem_sz});"
        )
        if self._scope_stack:
            self._scope_stack[-1].heap_allocs.append(stmt.name)
        return count_expr

    def _emit_split_omp_for(
        self,
        stmt: LIRFor,
        hoisted_allocs: Sequence[LIRAlloc],
        raw_policy: str,
        sched_clause: str,
        out: list[str],
        indent: int,
        pad: str,
    ) -> None:
        """Emit ``#pragma omp parallel`` with per-thread hoisted heap allocs."""
        for_pre: list[str] = []
        v_ty = stmt.start.dtype.c_type
        s_c = self._emit_expr(stmt.start, for_pre, pad)
        e_c = self._emit_expr(stmt.stop, for_pre, pad)
        step_c = self._emit_expr(stmt.step, for_pre, pad)
        out.extend(for_pre)
        out.append(f"{pad}#ifdef _OPENMP")
        out.append(f"{pad}#pragma omp parallel")
        out.append(f"{pad}#endif")
        out.append(f"{pad}{{")
        inner_pad = "    " * (indent + 1)
        par_frame = _ScopeFrame(kind="block")
        self._scope_stack.append(par_frame)
        hoisted_ids: list[int] = []
        try:
            for alloc in hoisted_allocs:
                self.buffer_shapes[alloc.name] = alloc.shape
                self.buffer_dtypes[alloc.name] = alloc.dtype
                cnt = self._emit_heap_buffer_alloc(
                    alloc, self._static_positive_prod(alloc.shape), out, inner_pad
                )
                self._hoisted_alloc_counts[id(alloc)] = cnt
                hoisted_ids.append(id(alloc))
            out.append(f"{inner_pad}#ifdef _OPENMP")
            if raw_policy == "worksteal":
                out.append(
                    f"{inner_pad}/* worksteal lowered to OpenMP {sched_clause} */"
                )
            out.append(f"{inner_pad}#pragma omp for {sched_clause}")
            out.append(f"{inner_pad}#endif")
            c_var = self._cid(stmt.var)
            out.append(
                f"{inner_pad}for ({v_ty} {c_var} = {s_c}; "
                f"{c_var} < {e_c}; {c_var} += {step_c}) {{"
            )
            self._emit_block(
                stmt.body, out, indent + 2, in_parallel=True, scope_kind="loop"
            )
            out.append(f"{inner_pad}}}")
            for buf_name in reversed(par_frame.heap_allocs):
                out.append(f"{inner_pad}free({self._cid(buf_name)});")
        finally:
            for hid in hoisted_ids:
                self._hoisted_alloc_counts.pop(hid, None)
            self._scope_stack.pop()
        out.append(f"{pad}}}")

    def _emit_stmts(
        self,
        stmts: Sequence[LIRStmt],
        out: list[str],
        indent: int,
        pad: str,
        *,
        in_parallel: bool = False,
    ) -> None:
        for stmt in stmts:
            if isinstance(stmt, LIRAlloc):
                cname = self._cid(stmt.name)
                if stmt.is_buffer:
                    hoisted_cnt = self._hoisted_alloc_counts.get(id(stmt))
                    if hoisted_cnt is not None:
                        if stmt.init is not None:
                            self._emit_buffer_init(
                                stmt, hoisted_cnt, out, pad, use_size_t=True
                            )
                        continue
                    self.buffer_shapes[stmt.name] = stmt.shape
                    self.buffer_dtypes[stmt.name] = stmt.dtype
                    static_prod = self._static_positive_prod(stmt.shape)
                    if self._can_stack_alloc(stmt, static_prod):
                        assert static_prod is not None
                        self._stack_alloc_bytes += static_prod * stmt.dtype.byte_width
                        total_decl = str(
                            2 * static_prod if stmt.dtype.is_complex else static_prod
                        )
                        out.append(
                            f"{pad}{stmt.dtype.c_type} {cname}[{total_decl}];"
                        )
                        if stmt.init is not None:
                            self._emit_buffer_init(
                                stmt, f"{static_prod}LL", out, pad, use_size_t=False
                            )
                    else:
                        count_expr = self._emit_heap_buffer_alloc(
                            stmt, static_prod, out, pad
                        )
                        if stmt.init is not None:
                            self._emit_buffer_init(
                                stmt, count_expr, out, pad, use_size_t=True
                            )
                else:
                    self.scalar_allocs.add(stmt.name)
                    self.scalar_dtypes[stmt.name] = stmt.dtype
                    if stmt.dtype.is_complex:
                        comp_c = stmt.dtype.component_type.c_type
                        if stmt.init is not None:
                            init_pre = []
                            ire, iim = self._emit_complex_expr(stmt.init, init_pre, pad)
                            out.extend(init_pre)
                            out.append(f"{pad}{comp_c} {cname}_re = {ire};")
                            out.append(f"{pad}{comp_c} {cname}_im = {iim};")
                        else:
                            out.append(f"{pad}{comp_c} {cname}_re;")
                            out.append(f"{pad}{comp_c} {cname}_im;")
                    else:
                        if stmt.init is not None:
                            init_pre = []
                            init_c = self._emit_expr(stmt.init, init_pre, pad)
                            out.extend(init_pre)
                            out.append(
                                f"{pad}{stmt.dtype.c_type} {cname} = {init_c};"
                            )
                        else:
                            out.append(f"{pad}{stmt.dtype.c_type} {cname};")

            elif isinstance(stmt, LIRLet):
                rdt = stmt.resolved_dtype
                cname = self._cid(stmt.name)
                self.scalar_dtypes[stmt.name] = rdt
                if rdt.is_complex:
                    comp_c = rdt.component_type.c_type
                    let_pre: list[str] = []
                    vre, vim = self._emit_complex_expr(stmt.value, let_pre, pad)
                    out.extend(let_pre)
                    out.append(f"{pad}const {comp_c} {cname}_re = {vre};")
                    out.append(f"{pad}const {comp_c} {cname}_im = {vim};")
                else:
                    let_pre = []
                    val_c = self._emit_expr(stmt.value, let_pre, pad)
                    out.extend(let_pre)
                    out.append(f"{pad}const {rdt.c_type} {cname} = {val_c};")

            elif isinstance(stmt, LIRStore):
                cbuf = self._cid(stmt.buffer)
                if stmt.value.dtype.is_complex:
                    st_pre: list[str] = []
                    vre, vim = self._emit_complex_expr(stmt.value, st_pre, pad)
                    comp_c = stmt.value.dtype.component_type.c_type
                    if not stmt.indices:
                        lhs_re = f"{cbuf}_re"
                        lhs_im = f"{cbuf}_im"
                        out.extend(st_pre)
                    else:
                        idx_c = self._linear_index(
                            stmt.buffer, stmt.indices, st_pre, pad
                        )
                        idx_var = self._fresh_ctmp("__cidx")
                        st_pre.append(
                            f"{pad}const int64_t {idx_var} = (int64_t)({idx_c});"
                        )
                        out.extend(st_pre)
                        lhs_re = f"{cbuf}[2LL * {idx_var}]"
                        lhs_im = f"{cbuf}[2LL * {idx_var} + 1LL]"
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
                        out.append(
                            f"{pad}{lhs_re} = ({old_re} * {vre} - {old_im} * {vim});"
                        )
                        out.append(
                            f"{pad}{lhs_im} = ({old_re} * {vim} + {old_im} * {vre});"
                        )
                    elif stmt.op == "/":
                        old_re = self._fresh_ctmp("__cold_re")
                        old_im = self._fresh_ctmp("__cold_im")
                        den_v = self._fresh_ctmp("__cden")
                        out.append(f"{pad}const {comp_c} {old_re} = {lhs_re};")
                        out.append(f"{pad}const {comp_c} {old_im} = {lhs_im};")
                        out.append(
                            f"{pad}const {comp_c} {den_v} = "
                            f"({vre} * {vre} + {vim} * {vim});"
                        )
                        out.append(
                            f"{pad}{lhs_re} = "
                            f"({old_re} * {vre} + {old_im} * {vim}) / {den_v};"
                        )
                        out.append(
                            f"{pad}{lhs_im} = "
                            f"({old_im} * {vre} - {old_re} * {vim}) / {den_v};"
                        )
                else:
                    st_pre = []
                    val_c = self._emit_expr(stmt.value, st_pre, pad)
                    op_c = f"{stmt.op}=" if stmt.op is not None else "="
                    if not stmt.indices:
                        out.extend(st_pre)
                        out.append(f"{pad}{cbuf} {op_c} {val_c};")
                    else:
                        idx_c = self._linear_index(
                            stmt.buffer, stmt.indices, st_pre, pad
                        )
                        out.extend(st_pre)
                        out.append(f"{pad}{cbuf}[{idx_c}] {op_c} {val_c};")

            elif isinstance(stmt, LIRAtomic):
                at_pre: list[str] = []
                idx_c = self._linear_index(stmt.buffer, stmt.indices, at_pre, pad)
                lhs = f"{self._cid(stmt.buffer)}[{idx_c}]"
                val_c = self._emit_expr(stmt.value, at_pre, pad)
                out.extend(at_pre)
                omp_sync = self.openmp and in_parallel
                if stmt.op == "add":
                    op_line = f"/* atomic_add */ {lhs} += {val_c};"
                elif stmt.op == "min":
                    op_line = (
                        f"/* atomic_min */ if (({val_c}) < {lhs}) {lhs} = {val_c};"
                    )
                elif stmt.op == "max":
                    op_line = (
                        f"/* atomic_max */ if (({val_c}) > {lhs}) {lhs} = {val_c};"
                    )
                elif stmt.op == "and":
                    op_line = f"/* atomic_and */ {lhs} &= {val_c};"
                elif stmt.op == "or":
                    op_line = f"/* atomic_or */ {lhs} |= {val_c};"
                elif stmt.op == "xor":
                    op_line = f"/* atomic_xor */ {lhs} ^= {val_c};"
                else:
                    op_line = f"/* atomic_xchg */ {lhs} = {val_c};"
                if stmt.result_var is not None:
                    rty = stmt.value.dtype.c_type
                    rname = self._cid(stmt.result_var)
                    if omp_sync:
                        out.append(f"{pad}{rty} {rname};")
                        out.append(f"{pad}#ifdef _OPENMP")
                        out.append(f"{pad}#pragma omp critical")
                        out.append(f"{pad}#endif")
                        out.append(f"{pad}{{ {rname} = {lhs}; {op_line} }}")
                    else:
                        out.append(f"{pad}const {rty} {rname} = {lhs};")
                        out.append(f"{pad}{op_line}")
                else:
                    if omp_sync:
                        omp_clause = (
                            "atomic write"
                            if stmt.op == "xchg"
                            else "atomic update"
                            if stmt.op in ("add", "and", "or", "xor")
                            else "critical"
                        )
                        out.append(f"{pad}#ifdef _OPENMP")
                        out.append(f"{pad}#pragma omp {omp_clause}")
                        out.append(f"{pad}#endif")
                    out.append(f"{pad}{op_line}")

            elif isinstance(stmt, LIRFor):
                hints: list[str] = []
                if stmt.parallel:
                    hints.append("parallel")
                if stmt.schedule_policy is not None:
                    if stmt.schedule_chunk is not None:
                        hints.append(
                            f"schedule={stmt.schedule_policy}({stmt.schedule_chunk})"
                        )
                    else:
                        hints.append(f"schedule={stmt.schedule_policy}")
                if stmt.unroll is not None and stmt.unroll > 1:
                    hints.append(f"unroll={stmt.unroll}")
                if stmt.vector_lanes > 1:
                    hints.append(f"vector_lanes={stmt.vector_lanes}")
                if hints:
                    out.append(f"{pad}/* lir.for: {', '.join(hints)} */")

                step_const = _eval_const_int(stmt.step)
                emit_omp_par = (
                    self.openmp
                    and stmt.parallel
                    and not in_parallel
                    and step_const is not None
                )
                emit_simd = (
                    self.simd
                    and stmt.vector_lanes > 1
                    and step_const is not None
                    and not emit_omp_par
                    and not _contains_loop_or_sync(stmt.body)
                    and not self._body_has_heap_alloc(stmt.body)
                )
                emit_unroll = (
                    self.unroll_pragmas
                    and stmt.unroll is not None
                    and stmt.unroll > 1
                    and not emit_omp_par
                    and not emit_simd
                )
                if emit_omp_par:
                    from loopty.ir.lir._omp_hoist import find_hoistable_omp_heap_allocs

                    raw_policy = stmt.schedule_policy or "static"
                    omp_policy = (
                        "guided" if raw_policy == "worksteal" else raw_policy
                    )
                    if stmt.schedule_chunk is not None:
                        sched_clause = f"schedule({omp_policy}, {stmt.schedule_chunk})"
                    else:
                        sched_clause = f"schedule({omp_policy})"
                    hoisted_allocs = find_hoistable_omp_heap_allocs(
                        stmt,
                        static_positive_prod=self._static_positive_prod,
                        initial_stack_bytes=self._stack_alloc_bytes,
                        stack_threshold_bytes=STACK_ALLOC_THRESHOLD_BYTES,
                        stack_cumulative_limit_bytes=STACK_ALLOC_CUMULATIVE_LIMIT_BYTES,
                    )
                    if hoisted_allocs:
                        self._emit_split_omp_for(
                            stmt,
                            hoisted_allocs,
                            raw_policy,
                            sched_clause,
                            out,
                            indent,
                            pad,
                        )
                        continue
                    out.append(f"{pad}#ifdef _OPENMP")
                    if raw_policy == "worksteal":
                        out.append(
                            f"{pad}/* worksteal lowered to OpenMP {sched_clause} */"
                        )
                    out.append(f"{pad}#pragma omp parallel for {sched_clause}")
                    out.append(f"{pad}#endif")
                elif emit_simd:
                    out.append(f"{pad}#ifdef _OPENMP")
                    out.append(f"{pad}#pragma omp simd")
                    out.append(f"{pad}#elif defined(__GNUC__) && !defined(__clang__)")
                    out.append(f"{pad}#pragma GCC ivdep")
                    out.append(f"{pad}#elif defined(__clang__)")
                    out.append(f"{pad}#pragma clang loop vectorize(enable)")
                    out.append(f"{pad}#endif")
                elif emit_unroll:
                    assert stmt.unroll is not None
                    out.append(f"{pad}#if defined(__GNUC__) && !defined(__clang__)")
                    out.append(f"{pad}#pragma GCC unroll {stmt.unroll}")
                    out.append(f"{pad}#elif defined(__clang__)")
                    out.append(f"{pad}#pragma clang loop unroll_count({stmt.unroll})")
                    out.append(f"{pad}#endif")

                for_pre: list[str] = []
                v_ty = stmt.start.dtype.c_type
                c_var = self._cid(stmt.var)
                s_c = self._emit_expr(stmt.start, for_pre, pad)
                e_c = self._emit_expr(stmt.stop, for_pre, pad)
                step_c = self._emit_expr(stmt.step, for_pre, pad)
                out.extend(for_pre)
                cond_c = _format_c_for_cond(c_var, e_c, step_c, step_const)
                out.append(
                    f"{pad}for ({v_ty} {c_var} = {s_c}; "
                    f"{cond_c}; {c_var} += {step_c}) {{"
                )
                self._emit_block(
                    stmt.body,
                    out,
                    indent + 1,
                    in_parallel=in_parallel or stmt.parallel,
                    scope_kind="loop",
                )
                out.append(f"{pad}}}")

            elif isinstance(stmt, LIRIf):
                if_pre: list[str] = []
                cond_c = self._emit_expr(stmt.cond, if_pre, pad)
                out.extend(if_pre)
                out.append(f"{pad}if ({cond_c}) {{")
                self._emit_block(
                    stmt.then_body,
                    out,
                    indent + 1,
                    in_parallel=in_parallel,
                    scope_kind="block",
                )
                if stmt.else_body:
                    out.append(f"{pad}}} else {{")
                    self._emit_block(
                        stmt.else_body,
                        out,
                        indent + 1,
                        in_parallel=in_parallel,
                        scope_kind="block",
                    )
                out.append(f"{pad}}}")

            elif isinstance(stmt, LIRWhile):
                if stmt.name:
                    out.append(f"{pad}/* lir.while: {stmt.name} */")
                cond_pre: list[str] = []
                inner_pad = "    " * (indent + 1)
                cond_c = self._emit_expr(stmt.cond, cond_pre, inner_pad)
                if stmt.max_iters is None:
                    if cond_pre:
                        out.append(f"{pad}while (true) {{")
                        out.extend(cond_pre)
                        out.append(f"{inner_pad}if (!({cond_c})) break;")
                    else:
                        out.append(f"{pad}while ({cond_c}) {{")
                else:
                    iter_var = f"__while_iter_{self._while_counter}"
                    self._while_counter += 1
                    max_pre: list[str] = []
                    max_c = self._emit_expr(stmt.max_iters, max_pre, pad)
                    out.extend(max_pre)
                    if cond_pre:
                        out.append(
                            f"{pad}for (int64_t {iter_var} = 0LL; "
                            f"{iter_var} < ({max_c}); ++{iter_var}) {{"
                        )
                        out.extend(cond_pre)
                        out.append(f"{inner_pad}if (!({cond_c})) break;")
                    else:
                        out.append(
                            f"{pad}for (int64_t {iter_var} = 0LL; "
                            f"({iter_var} < ({max_c})) && ({cond_c}); "
                            f"++{iter_var}) {{"
                        )
                self._emit_block(
                    stmt.body,
                    out,
                    indent + 1,
                    in_parallel=in_parallel,
                    scope_kind="loop",
                )
                out.append(f"{pad}}}")

            elif isinstance(stmt, LIRKernelCall):
                call_pre: list[str] = []
                formatted_args: list[str] = []
                for a in stmt.args:
                    if isinstance(a, str):
                        ca = self._cid(a)
                        if (
                            a in self.scalar_dtypes
                            and self.scalar_dtypes[a].is_complex
                            and a not in self.buffer_shapes
                        ):
                            formatted_args.extend((f"{ca}_re", f"{ca}_im"))
                        else:
                            formatted_args.append(ca)
                    elif isinstance(a, LIRBufferSlice):
                        formatted_args.append(self._emit_buffer_slice(a, call_pre, pad))
                    elif a.dtype.is_complex:
                        are, aim = self._emit_complex_expr(a, call_pre, pad)
                        formatted_args.extend((are, aim))
                    else:
                        formatted_args.append(self._emit_expr(a, call_pre, pad))
                args_c = ", ".join(formatted_args)
                out.extend(call_pre)
                if stmt.is_outlined_region:
                    out.append(f"{pad}/* lir.outlined_call: {stmt.callee} */")
                if stmt.result is None:
                    out.append(f"{pad}{stmt.callee}({args_c});")
                elif stmt.result in self.scalar_allocs:
                    out.append(
                        f"{pad}{self._cid(stmt.result)} = {stmt.callee}({args_c});"
                    )
                else:
                    assert stmt.result_dtype is not None
                    self.scalar_dtypes[stmt.result] = stmt.result_dtype
                    out.append(
                        f"{pad}const {stmt.result_dtype.c_type} "
                        f"{self._cid(stmt.result)} = {stmt.callee}({args_c});"
                    )

            elif isinstance(stmt, LIRForeignCall):
                from loopty.ir.lir._foreign_c import emit_foreign_call_stmt

                fcall_pre: list[str] = []
                f_args: list[str] = []
                for fparam, a in zip(stmt.spec.params, stmt.args, strict=True):
                    if isinstance(a, str):
                        f_args.append(self._cid(a))
                    elif isinstance(a, LIRBufferSlice):
                        f_args.append(self._emit_buffer_slice(a, fcall_pre, pad))
                    elif isinstance(a, bytes):
                        f_args.append(str(a[0]))
                    elif fparam.is_char:
                        f_args.append(self._emit_expr(a, fcall_pre, pad))
                    elif a.dtype.is_complex:
                        are, aim = self._emit_complex_expr(a, fcall_pre, pad)
                        f_args.append(f"{are}, {aim}")
                    else:
                        f_args.append(self._emit_expr(a, fcall_pre, pad))
                out.extend(fcall_pre)
                res_is_alloc = (
                    stmt.result is not None and stmt.result in self.scalar_allocs
                )
                if stmt.result is not None and not res_is_alloc:
                    rdt = stmt.result_dtype or stmt.spec.return_type
                    assert rdt is not None
                    self.scalar_dtypes[stmt.result] = rdt
                out.extend(
                    emit_foreign_call_stmt(
                        stmt,
                        f_args,
                        dlopen_vars=self._dlopen_vars,
                        pad=pad,
                        fresh_tmp=self._fresh_ctmp,
                        result_is_alloc=res_is_alloc,
                        result_name=(
                            self._cid(stmt.result) if stmt.result is not None else None
                        ),
                    )
                )

            elif isinstance(stmt, LIRAffineRegion):
                if stmt.anchor_kind == "label":
                    out.append(f"{pad}/* @label: {stmt.name} */")
                    self._emit_block(
                        stmt.body,
                        out,
                        indent,
                        in_parallel=in_parallel,
                        scope_kind=None,
                    )
                else:
                    out.append(f"{pad}/* lir.affine_region: {stmt.name} */")
                    out.append(f"{pad}{{")
                    self._emit_block(
                        stmt.body,
                        out,
                        indent + 1,
                        in_parallel=in_parallel,
                        scope_kind="block",
                    )
                    out.append(f"{pad}}}")

            elif isinstance(stmt, LIRBarrier):
                out.append(f"{pad}/* lir.barrier({stmt.scope.value}) */")

            elif isinstance(stmt, LIRReturn):
                to_free = self._active_heap_allocs_for_return()
                if stmt.value is None:
                    for buf_name in to_free:
                        out.append(f"{pad}free({self._cid(buf_name)});")
                    out.append(f"{pad}return;")
                else:
                    ret_pre: list[str] = []
                    ret_c = self._emit_expr(stmt.value, ret_pre, pad)
                    out.extend(ret_pre)
                    if to_free:
                        ret_var = self._fresh_ctmp("__ret")
                        ret_ty = (self.kernel.return_type or stmt.value.dtype).c_type
                        out.append(f"{pad}const {ret_ty} {ret_var} = {ret_c};")
                        for buf_name in to_free:
                            out.append(f"{pad}free({self._cid(buf_name)});")
                        out.append(f"{pad}return {ret_var};")
                    else:
                        out.append(f"{pad}return {ret_c};")

            elif isinstance(stmt, LIRBreak):
                for buf_name in self._active_heap_allocs_for_loop_exit():
                    out.append(f"{pad}free({self._cid(buf_name)});")
                out.append(f"{pad}break;")

            elif isinstance(stmt, LIRContinue):
                for buf_name in self._active_heap_allocs_for_loop_exit():
                    out.append(f"{pad}free({self._cid(buf_name)});")
                out.append(f"{pad}continue;")

            else:
                raise TypeError(f"Unsupported LIRStmt in emit_c: {type(stmt).__name__}")


def emit_c(
    kernel: LIRKernel,
    *,
    openmp: bool = True,
    simd: bool = True,
    unroll_pragmas: bool = True,
    restrict: bool = True,
    callees: Sequence[LIRKernel] = (),
    emit_callee_defs: bool = False,
) -> str:
    """Emit standalone C99 source code for ``kernel`` with zero ``loopy`` deps."""
    return _CEmitter(
        kernel,
        openmp=openmp,
        simd=simd,
        unroll_pragmas=unroll_pragmas,
        restrict=restrict,
        callees=callees,
        emit_callee_defs=emit_callee_defs,
    ).emit()
