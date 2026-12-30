# SPDX-License-Identifier: MIT
"""WebAssembly Text (WAT) emitter consuming :class:`~loopty.ir.lir.LIRKernel`.

This module imports **no** ``loopy``, **no** ``islpy``, and **no** ``re``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from loopty.backends.lir_emitters.common import (
    LIRCapabilityError,
    _const_int_value,
    _require_valid_lir,
    analyze_kernel_features,
)
from loopty.ir.lir import (
    I64,
    U64,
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
# 4. WebAssembly Text (WAT) Emitter: emit_wasm_wat(kernel) -> str
# ---------------------------------------------------------------------------

_WAT_SCALAR_TYPE: dict[str, str] = {
    "f32": "f32",
    "f64": "f64",
    "i8": "i32",
    "i16": "i32",
    "i32": "i32",
    "i64": "i64",
    "u8": "i32",
    "u16": "i32",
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
            if e.dtype.scalar in ("u8", "u16", "u32"):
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
        if s in ("i64", "u64") and d in ("i32", "u8", "u16", "u32", "bool"):
            return f"(i32.wrap_i64 {inner})"
        if s in ("i32", "u8", "u16", "u32", "bool") and d in ("i64", "u64"):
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
            if op == "<<":
                return f"({wty}.shl {lhs} {rhs})"
            if op == ">>":
                sign = "s" if op_ty.is_signed else "u"
                return f"({wty}.shr_{sign} {lhs} {rhs})"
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
            if op in ("&", "|", "^"):
                bw_m = {"&": "and", "|": "or", "^": "xor"}[op]
                return f"({wty}.{bw_m} {lhs} {rhs})"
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
            if expr.dtype.is_bool or expr.dtype.scalar == "u8":
                return f"(i32.load8_u {addr})"
            if expr.dtype.scalar == "u16":
                return f"(i32.load16_u {addr})"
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
                    if elem_ty.is_bool or elem_ty.scalar == "u8":
                        store_op = "i32.store8"
                    elif elem_ty.scalar == "u16":
                        store_op = "i32.store16"
                    else:
                        store_op = f"{wty}.store"
                    out.append(f"{pad}({store_op} {addr} {val_w})")

            elif isinstance(stmt, LIRFor):
                v_ty = stmt.start.dtype
                wty = self._wat_type(v_ty)
                local_v = self._declare_local(stmt.var, v_ty)
                blk_lbl = self._fresh_label("break")
                loop_lbl = self._fresh_label("loop")
                ge_op = "ge_s" if v_ty.is_signed else "ge_u"
                le_op = "le_s" if v_ty.is_signed else "le_u"
                step_const = _const_int_value(stmt.step)
                stop_w = self._emit_expr(stmt.stop)
                step_w = self._emit_expr(stmt.step)
                out.append(
                    f"{pad}(local.set {local_v} {self._emit_expr(stmt.start)})"
                )
                out.append(f"{pad}(block {blk_lbl}")
                out.append(f"{pad}  (loop {loop_lbl}")
                if step_const is not None and step_const > 0:
                    exit_cond = f"({wty}.{ge_op} (local.get {local_v}) {stop_w})"
                elif step_const is not None and step_const < 0:
                    exit_cond = f"({wty}.{le_op} (local.get {local_v}) {stop_w})"
                else:
                    exit_cond = (
                        f"(select ({wty}.{ge_op} (local.get {local_v}) {stop_w}) "
                        f"(i32.or ({wty}.ge_s {step_w} ({wty}.const 0)) "
                        f"({wty}.{le_op} (local.get {local_v}) {stop_w})) "
                        f"({wty}.gt_s {step_w} ({wty}.const 0)))"
                    )
                out.append(f"{pad}    (br_if {blk_lbl} {exit_cond})")
                self._emit_block(stmt.body, out, indent + 2)
                out.append(
                    f"{pad}    (local.set {local_v} ({wty}.add "
                    f"(local.get {local_v}) {step_w}))"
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

            elif isinstance(stmt, (LIRBreak, LIRContinue)):
                raise LIRCapabilityError(
                    self.kernel.name,
                    "wasm-wat",
                    [
                        f"{type(stmt).__name__} is not supported in minimal WAT "
                        "emitter; use emit_wasm_c()"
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
