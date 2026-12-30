# SPDX-License-Identifier: MIT
"""Companion C99 runtime bounds-check emitter for AOT libraries.

When an AOT kernel has unwaived guarded or non-affine undecided ``in-bounds``
facts that cannot be represented as a flat 1D :class:`FastIndirectCheck`,
:func:`emit_aot_bounds_check_c` synthesizes a freestanding C99 companion
function ``<name>_loopty_bounds_check(...) -> int32_t`` with the exact same
parameter list as the exported kernel.

The companion function replays the kernel's control flow sequentially, checks
every array subscript ``0 <= idx < shape[axis]`` before any dereference, skips
stores to buffers that do not influence control flow or indices, and clones any
written buffer that does influence control flow or indices into a temporary
allocation freed on every exit path. This guarantees:

- Zero Python / ``loopy`` / ``islpy`` dependencies across processes or copied
  standalone ``.so`` files.
- Exact guarded-branch semantics (untaken branches do not falsely refuse valid
  calls).
- Zero bytes written to caller output buffers when an out-of-bounds access is
  detected (return code ``1``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from loopty.ir.lir._c_helpers import (
    _C_MATH_F32,
    _C_MATH_F64,
    emit_c_helper_defs,
    format_c_for_cond,
)
from loopty.ir.lir._c_ident import build_lir_c_ident_map
from loopty.ir.lir.affine import _eval_const_int
from loopty.ir.lir.emit_c import _CEmitter, _ScopeFrame
from loopty.ir.lir.nodes import (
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
    LIRForeignCall,
    LIRIf,
    LIRKernel,
    LIRKernelCall,
    LIRLet,
    LIRLoad,
    LIRParam,
    LIRReturn,
    LIRSelect,
    LIRStmt,
    LIRStore,
    LIRUnary,
    LIRVar,
    LIRWhile,
)
from loopty.ir.lir.types import AddressSpace

__all__ = [
    "AOTBoundsCheckC",
    "emit_aot_bounds_check_c",
]


@dataclass(frozen=True)
class AOTBoundsCheckC:
    """Generated companion C99 runtime bounds-check function."""

    fn_name: str
    c_signature: str
    c_source: str


def _has_unsupported_stmt(stmts: Sequence[LIRStmt]) -> bool:
    for st in stmts:
        if isinstance(st, (LIRKernelCall, LIRForeignCall, LIRBarrier)):
            return True
        if isinstance(st, (LIRFor, LIRWhile, LIRAffineRegion)):
            if _has_unsupported_stmt(st.body):
                return True
        elif isinstance(st, LIRIf):
            if _has_unsupported_stmt(st.then_body) or _has_unsupported_stmt(
                st.else_body
            ):
                return True
    return False


def _expr_has_load(expr: LIRExpr) -> bool:
    stack: list[LIRExpr] = [expr]
    while stack:
        cur = stack.pop()
        if isinstance(cur, LIRLoad):
            return True
        if isinstance(cur, LIRUnary):
            stack.append(cur.operand)
        elif isinstance(cur, LIRBinary):
            stack.append(cur.left)
            stack.append(cur.right)
        elif isinstance(cur, LIRSelect):
            stack.extend((cur.cond, cur.then_val, cur.else_val))
        elif isinstance(cur, LIRCall):
            stack.extend(cur.args)
        elif isinstance(cur, LIRCast):
            stack.append(cur.expr)
    return False


def _expr_refs(expr: LIRExpr) -> set[str]:
    refs: set[str] = set()
    stack: list[LIRExpr] = [expr]
    while stack:
        cur = stack.pop()
        if isinstance(cur, LIRVar):
            refs.add(cur.name)
        elif isinstance(cur, LIRLoad):
            refs.add(cur.buffer)
            stack.extend(cur.indices)
        elif isinstance(cur, LIRUnary):
            stack.append(cur.operand)
        elif isinstance(cur, LIRBinary):
            stack.append(cur.left)
            stack.append(cur.right)
        elif isinstance(cur, LIRSelect):
            stack.extend((cur.cond, cur.then_val, cur.else_val))
        elif isinstance(cur, LIRCall):
            stack.extend(cur.args)
        elif isinstance(cur, LIRCast):
            stack.append(cur.expr)
    return refs


def _seed_expr_taint(expr: LIRExpr, tainted: set[str]) -> None:
    stack: list[LIRExpr] = [expr]
    while stack:
        cur = stack.pop()
        if isinstance(cur, LIRLoad):
            for ix in cur.indices:
                tainted.update(_expr_refs(ix))
                stack.append(ix)
        elif isinstance(cur, LIRSelect):
            tainted.update(_expr_refs(cur.cond))
            stack.extend((cur.cond, cur.then_val, cur.else_val))
        elif isinstance(cur, LIRBinary):
            if cur.op in ("&&", "||") and _expr_has_load(cur.right):
                tainted.update(_expr_refs(cur.left))
            stack.append(cur.left)
            stack.append(cur.right)
        elif isinstance(cur, LIRUnary):
            stack.append(cur.operand)
        elif isinstance(cur, LIRCall):
            stack.extend(cur.args)
        elif isinstance(cur, LIRCast):
            stack.append(cur.expr)


def _analyze_taint(
    kernel: LIRKernel,
) -> tuple[set[str], set[str], set[str]]:
    """Return ``(tainted_names, written_buffers, all_names)``."""
    tainted: set[str] = set()
    written: set[str] = set()
    all_names: set[str] = {kernel.name}
    lets: list[tuple[str, LIRExpr]] = []
    allocs: list[LIRAlloc] = []
    stores: list[tuple[str, LIRExpr, str | None]] = []

    for p in kernel.params:
        all_names.add(p.name)
        for s in p.shape:
            tainted.update(_expr_refs(s))

    def _walk(stmts: Sequence[LIRStmt]) -> None:
        for st in stmts:
            if isinstance(st, LIRFor):
                all_names.add(st.var)
                tainted.add(st.var)
                tainted.update(_expr_refs(st.start))
                tainted.update(_expr_refs(st.stop))
                tainted.update(_expr_refs(st.step))
                _walk(st.body)
            elif isinstance(st, LIRIf):
                tainted.update(_expr_refs(st.cond))
                _seed_expr_taint(st.cond, tainted)
                _walk(st.then_body)
                _walk(st.else_body)
            elif isinstance(st, LIRWhile):
                tainted.update(_expr_refs(st.cond))
                _seed_expr_taint(st.cond, tainted)
                if st.max_iters is not None:
                    tainted.update(_expr_refs(st.max_iters))
                _walk(st.body)
            elif isinstance(st, LIRAffineRegion):
                _walk(st.body)
            elif isinstance(st, LIRLet):
                all_names.add(st.name)
                _seed_expr_taint(st.value, tainted)
                lets.append((st.name, st.value))
            elif isinstance(st, LIRAlloc):
                all_names.add(st.name)
                for s in st.shape:
                    tainted.update(_expr_refs(s))
                if st.init is not None:
                    _seed_expr_taint(st.init, tainted)
                allocs.append(st)
            elif isinstance(st, LIRStore):
                written.add(st.buffer)
                for ix in st.indices:
                    tainted.update(_expr_refs(ix))
                    _seed_expr_taint(ix, tainted)
                _seed_expr_taint(st.value, tainted)
                stores.append((st.buffer, st.value, None))
            elif isinstance(st, LIRAtomic):
                written.add(st.buffer)
                if st.result_var is not None:
                    all_names.add(st.result_var)
                for ix in st.indices:
                    tainted.update(_expr_refs(ix))
                    _seed_expr_taint(ix, tainted)
                _seed_expr_taint(st.value, tainted)
                stores.append((st.buffer, st.value, st.result_var))
            elif isinstance(st, LIRReturn):
                if st.value is not None:
                    _seed_expr_taint(st.value, tainted)

    _walk(kernel.body)

    changed = True
    while changed:
        changed = False
        before = len(tainted)
        for nm, val in lets:
            if nm in tainted:
                tainted.update(_expr_refs(val))
        for al in allocs:
            if al.name in tainted and al.init is not None:
                tainted.update(_expr_refs(al.init))
        for buf, val, res_var in stores:
            if buf in tainted or (res_var is not None and res_var in tainted):
                tainted.add(buf)
                tainted.update(_expr_refs(val))
        changed = len(tainted) > before

    return tainted, written, all_names


class _BoundsCheckCEmitter(_CEmitter):
    """Generates a sequential, non-mutating C99 runtime bounds-check function."""

    def __init__(
        self,
        kernel: LIRKernel,
        fn_name: str,
        tainted: set[str],
        cloned_params: Sequence[LIRParam],
        reserved: set[str],
        *,
        restrict: bool = True,
    ) -> None:
        super().__init__(
            kernel,
            openmp=False,
            simd=False,
            unroll_pragmas=False,
            restrict=restrict,
        )
        self._fn_name = fn_name
        self._tainted = tainted
        self._cloned_params = tuple(cloned_params)
        self._reserved = set(reserved) | set(self._c_names.values()) | {fn_name}
        self._bc_counter = 0
        self._used_done_label = False
        self._rc_var = self._fresh("loopty_bc_rc")
        self._done_label = self._fresh("loopty_bc_done")
        self._clone_vars: dict[str, str] = {
            p.name: self._fresh(f"loopty_bc_clone_{self._cid(p.name)}")
            for p in self._cloned_params
        }
        self._complex_tainted = False

    def _fresh(self, prefix: str) -> str:
        while True:
            cand = f"{prefix}_{self._bc_counter}"
            self._bc_counter += 1
            if cand not in self._reserved:
                self._reserved.add(cand)
                return cand

    def _buf_cid(self, name: str) -> str:
        if name in self._clone_vars:
            return self._clone_vars[name]
        return self._cid(name)

    def _bc_signature(self) -> str:
        c_names = build_lir_c_ident_map(self.kernel)
        sig_params: list[str] = []
        for p in self.kernel.params:
            cname = c_names.get(p.name, p.name)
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
        return f"int32_t {self._fn_name}({param_str})"

    def _emit_fail(self, out: list[str], pad: str, code: int = 1) -> None:
        self._used_done_label = True
        for buf_name in self._active_heap_allocs_for_return():
            out.append(f"{pad}free({self._buf_cid(buf_name)});")
        out.append(f"{pad}{self._rc_var} = {code};")
        out.append(f"{pad}goto {self._done_label};")

    def _emit_checked_indices(
        self,
        buf: str,
        indices: Sequence[LIRExpr],
        out: list[str],
        pad: str,
    ) -> list[str]:
        shape = self.buffer_shapes.get(buf, ())
        idx_vars: list[str] = []
        for axis, ix in enumerate(indices):
            ix_c = self._emit_checked_val(ix, out, pad)
            idx_v = self._fresh("loopty_bidx")
            if axis < len(shape):
                dim_c = self._emit_checked_val(shape[axis], out, pad)
                dim_v = self._fresh("loopty_bdim")
                if ix.dtype.scalar == "u64":
                    out.append(f"{pad}const uint64_t {idx_v} = (uint64_t)({ix_c});")
                    out.append(f"{pad}const int64_t {dim_v} = (int64_t)({dim_c});")
                    out.append(
                        f"{pad}if ({dim_v} <= 0LL || {idx_v} >= (uint64_t){dim_v}) {{"
                    )
                    self._emit_fail(out, pad + "    ", 1)
                    out.append(f"{pad}}}")
                    idx_vars.append(f"(int64_t){idx_v}")
                else:
                    out.append(f"{pad}const int64_t {idx_v} = (int64_t)({ix_c});")
                    out.append(f"{pad}const int64_t {dim_v} = (int64_t)({dim_c});")
                    out.append(
                        f"{pad}if ({idx_v} < 0LL || {idx_v} >= {dim_v}) {{"
                    )
                    self._emit_fail(out, pad + "    ", 1)
                    out.append(f"{pad}}}")
                    idx_vars.append(idx_v)
            else:
                out.append(f"{pad}const int64_t {idx_v} = (int64_t)({ix_c});")
                idx_vars.append(idx_v)
        return idx_vars

    def _flat_index_from_vars(
        self,
        buf: str,
        idx_vars: Sequence[str],
        out: list[str],
        pad: str,
    ) -> str:
        if len(idx_vars) == 1:
            return idx_vars[0]
        shape = self.buffer_shapes.get(buf, ())
        acc = idx_vars[0]
        for k in range(1, len(idx_vars)):
            if k < len(shape):
                st_c = self._emit_checked_val(shape[k], out, pad)
                acc = f"(({acc}) * (int64_t)({st_c}) + ({idx_vars[k]}))"
            else:
                acc = f"(({acc}) + ({idx_vars[k]}))"
        return acc

    def _emit_check_expr(self, expr: LIRExpr, out: list[str], pad: str) -> None:
        if isinstance(expr, (LIRConst, LIRVar)):
            return
        if isinstance(expr, LIRLoad):
            if expr.indices:
                self._emit_checked_indices(expr.buffer, expr.indices, out, pad)
            return
        if isinstance(expr, LIRSelect):
            cond_c = self._emit_checked_val(expr.cond, out, pad)
            out.append(f"{pad}if ({cond_c}) {{")
            self._emit_check_expr(expr.then_val, out, pad + "    ")
            out.append(f"{pad}}} else {{")
            self._emit_check_expr(expr.else_val, out, pad + "    ")
            out.append(f"{pad}}}")
            return
        if isinstance(expr, LIRBinary):
            if expr.op == "&&" and _expr_has_load(expr.right):
                lhs_c = self._emit_checked_val(expr.left, out, pad)
                out.append(f"{pad}if ({lhs_c}) {{")
                self._emit_check_expr(expr.right, out, pad + "    ")
                out.append(f"{pad}}}")
                return
            if expr.op == "||" and _expr_has_load(expr.right):
                lhs_c = self._emit_checked_val(expr.left, out, pad)
                out.append(f"{pad}if (!({lhs_c})) {{")
                self._emit_check_expr(expr.right, out, pad + "    ")
                out.append(f"{pad}}}")
                return
            self._emit_check_expr(expr.left, out, pad)
            self._emit_check_expr(expr.right, out, pad)
            return
        if isinstance(expr, LIRUnary):
            self._emit_check_expr(expr.operand, out, pad)
            return
        if isinstance(expr, LIRCall):
            for arg in expr.args:
                self._emit_check_expr(arg, out, pad)
            return
        if isinstance(expr, LIRCast):
            self._emit_check_expr(expr.expr, out, pad)
            return

    def _emit_checked_val(self, expr: LIRExpr, out: list[str], pad: str) -> str:
        if expr.dtype.is_complex:
            self._complex_tainted = True
            return "0"
        if isinstance(expr, LIRConst):
            return self._emit_const(expr)
        if isinstance(expr, LIRVar):
            return self._cid(expr.name)
        if isinstance(expr, LIRLoad):
            cb = self._buf_cid(expr.buffer)
            if not expr.indices:
                return cb
            idx_vars = self._emit_checked_indices(expr.buffer, expr.indices, out, pad)
            flat = self._flat_index_from_vars(expr.buffer, idx_vars, out, pad)
            val_v = self._fresh("loopty_bval")
            out.append(f"{pad}const {expr.dtype.c_type} {val_v} = {cb}[{flat}];")
            return val_v
        if isinstance(expr, LIRSelect):
            cond_c = self._emit_checked_val(expr.cond, out, pad)
            sel_v = self._fresh("loopty_bsel")
            out.append(f"{pad}{expr.dtype.c_type} {sel_v};")
            out.append(f"{pad}if ({cond_c}) {{")
            t_c = self._emit_checked_val(expr.then_val, out, pad + "    ")
            out.append(f"{pad}    {sel_v} = {t_c};")
            out.append(f"{pad}}} else {{")
            e_c = self._emit_checked_val(expr.else_val, out, pad + "    ")
            out.append(f"{pad}    {sel_v} = {e_c};")
            out.append(f"{pad}}}")
            return sel_v
        if isinstance(expr, LIRUnary):
            if expr.operand.dtype.is_complex:
                self._complex_tainted = True
                return "0"
            inner = self._emit_checked_val(expr.operand, out, pad)
            return f"({expr.op}({inner}))"
        if isinstance(expr, LIRBinary):
            if expr.left.dtype.is_complex or expr.right.dtype.is_complex:
                self._complex_tainted = True
                return "0"
            if expr.op == "&&" and _expr_has_load(expr.right):
                log_v = self._fresh("loopty_blog")
                lhs_c = self._emit_checked_val(expr.left, out, pad)
                out.append(f"{pad}bool {log_v} = (bool)({lhs_c});")
                out.append(f"{pad}if ({log_v}) {{")
                rhs_c = self._emit_checked_val(expr.right, out, pad + "    ")
                out.append(f"{pad}    {log_v} = (bool)({rhs_c});")
                out.append(f"{pad}}}")
                return log_v
            if expr.op == "||" and _expr_has_load(expr.right):
                log_v = self._fresh("loopty_blog")
                lhs_c = self._emit_checked_val(expr.left, out, pad)
                out.append(f"{pad}bool {log_v} = (bool)({lhs_c});")
                out.append(f"{pad}if (!{log_v}) {{")
                rhs_c = self._emit_checked_val(expr.right, out, pad + "    ")
                out.append(f"{pad}    {log_v} = (bool)({rhs_c});")
                out.append(f"{pad}}}")
                return log_v
            lhs = self._emit_checked_val(expr.left, out, pad)
            rhs = self._emit_checked_val(expr.right, out, pad)
            op = expr.op
            if op == "//":
                if expr.dtype.is_float:
                    fn = "floorf" if expr.dtype.scalar == "f32" else "floor"
                    return f"{fn}(({lhs}) / ({rhs}))"
                self.helpers.add("floordiv_i64")
                return f"loopty_floordiv_i64((int64_t)({lhs}), (int64_t)({rhs}))"
            if op == "%":
                if expr.dtype.is_float:
                    fn = "fmodf" if expr.dtype.scalar == "f32" else "fmod"
                    return f"{fn}({lhs}, {rhs})"
                self.helpers.add("mod_i64")
                return f"loopty_mod_i64((int64_t)({lhs}), (int64_t)({rhs}))"
            if op == "min":
                if expr.dtype.scalar == "f32":
                    return f"fminf({lhs}, {rhs})"
                if expr.dtype.scalar == "f64":
                    return f"fmin({lhs}, {rhs})"
                self.helpers.add("min_i64")
                return f"loopty_min_i64((int64_t)({lhs}), (int64_t)({rhs}))"
            if op == "max":
                if expr.dtype.scalar == "f32":
                    return f"fmaxf({lhs}, {rhs})"
                if expr.dtype.scalar == "f64":
                    return f"fmax({lhs}, {rhs})"
                self.helpers.add("max_i64")
                return f"loopty_max_i64((int64_t)({lhs}), (int64_t)({rhs}))"
            if op == "pow":
                fn = "powf" if expr.dtype.scalar == "f32" else "pow"
                return (
                    f"{fn}((double)({lhs}), (double)({rhs}))"
                    if fn == "pow"
                    else f"{fn}({lhs}, {rhs})"
                )
            return f"({lhs} {op} {rhs})"
        if isinstance(expr, LIRCall):
            if any(a.dtype.is_complex for a in expr.args):
                self._complex_tainted = True
                return "0"
            eval_args = [self._emit_checked_val(a, out, pad) for a in expr.args]
            args_c = ", ".join(eval_args)
            if expr.func == "abs":
                if expr.dtype.scalar == "f32":
                    return f"fabsf({args_c})"
                if expr.dtype.scalar == "f64":
                    return f"fabs({args_c})"
                if expr.dtype.scalar == "i64":
                    return f"llabs({args_c})"
                return f"abs({args_c})"
            if expr.dtype.scalar == "f32" and expr.func in _C_MATH_F32:
                return f"{_C_MATH_F32[expr.func]}({args_c})"
            if expr.func in _C_MATH_F64:
                return f"{_C_MATH_F64[expr.func]}({args_c})"
            return f"{expr.func}({args_c})"
        if isinstance(expr, LIRCast):
            if expr.expr.dtype.is_complex:
                self._complex_tainted = True
                return "0"
            inner = self._emit_checked_val(expr.expr, out, pad)
            return f"(({expr.dtype.c_type})({inner}))"
        raise TypeError(f"Unsupported LIRExpr in bounds check: {type(expr).__name__}")

    def _emit_bc_block(
        self,
        stmts: Sequence[LIRStmt],
        out: list[str],
        indent: int,
        *,
        scope_kind: str = "block",
    ) -> None:
        pad = "    " * indent
        frame = _ScopeFrame(kind=scope_kind)
        self._scope_stack.append(frame)
        try:
            for st in stmts:
                self._emit_bc_stmt(st, out, indent, pad)
            for buf_name in reversed(frame.heap_allocs):
                out.append(f"{pad}free({self._buf_cid(buf_name)});")
        finally:
            self._scope_stack.pop()

    def _emit_bc_stmt(
        self, stmt: LIRStmt, out: list[str], indent: int, pad: str
    ) -> None:
        if isinstance(stmt, LIRAlloc):
            if stmt.is_buffer:
                self.buffer_shapes[stmt.name] = stmt.shape
                self.buffer_dtypes[stmt.name] = stmt.dtype
                for s in stmt.shape:
                    self._emit_check_expr(s, out, pad)
                if stmt.name not in self._tainted:
                    if stmt.init is not None:
                        self._emit_check_expr(stmt.init, out, pad)
                    return
                if stmt.dtype.is_complex:
                    self._complex_tainted = True
                    return
                cname = self._cid(stmt.name)
                static_prod = self._static_positive_prod(stmt.shape)
                if self._can_stack_alloc(stmt, static_prod):
                    assert static_prod is not None
                    self._stack_alloc_bytes += static_prod * stmt.dtype.byte_width
                    out.append(f"{pad}{stmt.dtype.c_type} {cname}[{static_prod}];")
                    if stmt.init is not None:
                        init_c = self._emit_checked_val(stmt.init, out, pad)
                        iv = self._fresh("loopty_binit")
                        out.append(
                            f"{pad}for (int64_t {iv} = 0LL; {iv} < {static_prod}LL; "
                            f"++{iv}) {{ {cname}[{iv}] = {init_c}; }}"
                        )
                else:
                    self.helpers.add("heap_alloc")
                    cnt_v = self._fresh("loopty_bcnt")
                    out.append(f"{pad}size_t {cnt_v} = (size_t)1U;")
                    for s in stmt.shape:
                        s_c = self._emit_checked_val(s, out, pad)
                        out.append(
                            f"{pad}{cnt_v} = loopty_checked_mul_size({cnt_v}, "
                            f"loopty_dim_to_size((int64_t)({s_c})));"
                        )
                    nb_v = self._fresh("loopty_bnb")
                    out.append(
                        f"{pad}size_t {nb_v} = loopty_checked_mul_size({cnt_v}, "
                        f"sizeof({stmt.dtype.c_type}));"
                    )
                    out.append(
                        f"{pad}{stmt.dtype.c_type} *{cname} = "
                        f"({nb_v} > 0U) ? ({stmt.dtype.c_type} *)malloc({nb_v}) : NULL;"
                    )
                    out.append(f"{pad}if ({nb_v} > 0U && {cname} == NULL) {{")
                    self._emit_fail(out, pad + "    ", 2)
                    out.append(f"{pad}}}")
                    self._scope_stack[-1].heap_allocs.append(stmt.name)
                    if stmt.init is not None:
                        init_c = self._emit_checked_val(stmt.init, out, pad)
                        iv = self._fresh("loopty_binit")
                        out.append(
                            f"{pad}for (size_t {iv} = 0U; {iv} < {cnt_v}; ++{iv}) "
                            f"{{ {cname}[{iv}] = {init_c}; }}"
                        )
            else:
                self.scalar_dtypes[stmt.name] = stmt.dtype
                self.scalar_allocs.add(stmt.name)
                if stmt.name not in self._tainted:
                    if stmt.init is not None:
                        self._emit_check_expr(stmt.init, out, pad)
                    return
                if stmt.dtype.is_complex:
                    self._complex_tainted = True
                    return
                cname = self._cid(stmt.name)
                if stmt.init is not None:
                    init_c = self._emit_checked_val(stmt.init, out, pad)
                    out.append(f"{pad}{stmt.dtype.c_type} {cname} = {init_c};")
                else:
                    out.append(f"{pad}{stmt.dtype.c_type} {cname} = 0;")
            return

        if isinstance(stmt, LIRLet):
            self.scalar_dtypes[stmt.name] = stmt.resolved_dtype
            if stmt.name not in self._tainted:
                self._emit_check_expr(stmt.value, out, pad)
                return
            if stmt.resolved_dtype.is_complex:
                self._complex_tainted = True
                return
            val_c = self._emit_checked_val(stmt.value, out, pad)
            cname = self._cid(stmt.name)
            out.append(f"{pad}const {stmt.resolved_dtype.c_type} {cname} = {val_c};")
            return

        if isinstance(stmt, LIRStore):
            if stmt.indices:
                idx_vars = self._emit_checked_indices(
                    stmt.buffer, stmt.indices, out, pad
                )
            else:
                idx_vars = []
            if stmt.buffer not in self._tainted:
                self._emit_check_expr(stmt.value, out, pad)
                return
            val_c = self._emit_checked_val(stmt.value, out, pad)
            cb = self._buf_cid(stmt.buffer)
            lhs = (
                f"{cb}[{self._flat_index_from_vars(stmt.buffer, idx_vars, out, pad)}]"
                if idx_vars
                else cb
            )
            if stmt.op is None:
                out.append(f"{pad}{lhs} = {val_c};")
            elif stmt.op in ("+", "*", "-"):
                out.append(f"{pad}{lhs} {stmt.op}= {val_c};")
            elif stmt.op == "min":
                out.append(f"{pad}if (({val_c}) < ({lhs})) {lhs} = ({val_c});")
            elif stmt.op == "max":
                out.append(f"{pad}if (({val_c}) > ({lhs})) {lhs} = ({val_c});")
            return

        if isinstance(stmt, LIRAtomic):
            idx_vars = (
                self._emit_checked_indices(stmt.buffer, stmt.indices, out, pad)
                if stmt.indices
                else []
            )
            res_tainted = (
                stmt.result_var is not None and stmt.result_var in self._tainted
            )
            if stmt.buffer not in self._tainted and not res_tainted:
                self._emit_check_expr(stmt.value, out, pad)
                return
            val_c = self._emit_checked_val(stmt.value, out, pad)
            cb = self._buf_cid(stmt.buffer)
            lhs = (
                f"{cb}[{self._flat_index_from_vars(stmt.buffer, idx_vars, out, pad)}]"
                if idx_vars
                else cb
            )
            if res_tainted and stmt.result_var is not None:
                rc_nm = self._cid(stmt.result_var)
                out.append(f"{pad}const {stmt.value.dtype.c_type} {rc_nm} = {lhs};")
            if stmt.op == "add":
                out.append(f"{pad}{lhs} += {val_c};")
            elif stmt.op == "sub":
                out.append(f"{pad}{lhs} -= {val_c};")
            elif stmt.op == "min":
                out.append(f"{pad}if (({val_c}) < ({lhs})) {lhs} = ({val_c});")
            elif stmt.op == "max":
                out.append(f"{pad}if (({val_c}) > ({lhs})) {lhs} = ({val_c});")
            elif stmt.op == "xchg":
                out.append(f"{pad}{lhs} = {val_c};")
            return

        if isinstance(stmt, LIRFor):
            start_c = self._emit_checked_val(stmt.start, out, pad)
            stop_c = self._emit_checked_val(stmt.stop, out, pad)
            step_c = self._emit_checked_val(stmt.step, out, pad)
            vname = self._cid(stmt.var)
            cond = format_c_for_cond(
                vname, stop_c, step_c, _eval_const_int(stmt.step)
            )
            out.append(
                f"{pad}for (int64_t {vname} = {start_c}; {cond}; "
                f"{vname} += {step_c}) {{"
            )
            self._emit_bc_block(stmt.body, out, indent + 1, scope_kind="loop")
            out.append(f"{pad}}}")
            return

        if isinstance(stmt, LIRIf):
            cond_c = self._emit_checked_val(stmt.cond, out, pad)
            out.append(f"{pad}if ({cond_c}) {{")
            self._emit_bc_block(stmt.then_body, out, indent + 1, scope_kind="block")
            if stmt.else_body:
                out.append(f"{pad}}} else {{")
                self._emit_bc_block(
                    stmt.else_body, out, indent + 1, scope_kind="block"
                )
            out.append(f"{pad}}}")
            return

        if isinstance(stmt, LIRWhile):
            iter_v = self._fresh("loopty_bwiter")
            max_c = (
                self._emit_checked_val(stmt.max_iters, out, pad)
                if stmt.max_iters is not None
                else None
            )
            if max_c is not None:
                out.append(f"{pad}int64_t {iter_v} = 0LL;")
            out.append(f"{pad}for (;;) {{")
            inner_pad = pad + "    "
            if max_c is not None:
                out.append(f"{inner_pad}if ({iter_v} >= {max_c}) break;")
            cond_c = self._emit_checked_val(stmt.cond, out, inner_pad)
            out.append(f"{inner_pad}if (!({cond_c})) break;")
            if max_c is not None:
                out.append(f"{inner_pad}++{iter_v};")
            self._emit_bc_block(stmt.body, out, indent + 1, scope_kind="loop")
            out.append(f"{pad}}}")
            return

        if isinstance(stmt, LIRAffineRegion):
            for sub in stmt.body:
                self._emit_bc_stmt(sub, out, indent, pad)
            return

        if isinstance(stmt, LIRBreak):
            for buf_name in self._active_heap_allocs_for_loop_exit():
                out.append(f"{pad}free({self._buf_cid(buf_name)});")
            out.append(f"{pad}break;")
            return

        if isinstance(stmt, LIRContinue):
            for buf_name in self._active_heap_allocs_for_loop_exit():
                out.append(f"{pad}free({self._buf_cid(buf_name)});")
            out.append(f"{pad}continue;")
            return

        if isinstance(stmt, LIRReturn):
            if stmt.value is not None:
                self._emit_check_expr(stmt.value, out, pad)
            self._used_done_label = True
            for buf_name in self._active_heap_allocs_for_return():
                out.append(f"{pad}free({self._buf_cid(buf_name)});")
            out.append(f"{pad}goto {self._done_label};")
            return

    def emit_bounds_check(self) -> AOTBoundsCheckC | None:
        sig = self._bc_signature()
        body: list[str] = []
        pad = "    "
        for p in self.kernel.params:
            cname = self._cid(p.name)
            if not p.is_buffer and p.dtype.is_complex:
                body.append(f"{pad}(void){cname}_re;")
                body.append(f"{pad}(void){cname}_im;")
            else:
                body.append(f"{pad}(void){cname};")
        body.append(f"{pad}int32_t {self._rc_var} = 0;")

        # Declare & clone any written buffer parameter that feeds an index/guard.
        for p in self._cloned_params:
            if p.dtype.is_complex:
                return None
            clone_v = self._clone_vars[p.name]
            body.append(f"{pad}{p.dtype.c_type} *{clone_v} = NULL;")

        for p in self._cloned_params:
            self.helpers.add("heap_alloc")
            orig_c = self._cid(p.name)
            clone_v = self._clone_vars[p.name]
            cnt_v = self._fresh("loopty_bclcnt")
            nb_v = self._fresh("loopty_bclnb")
            iv = self._fresh("loopty_bcli")
            body.append(f"{pad}size_t {cnt_v} = (size_t)1U;")
            for s in p.shape:
                s_c = self._emit_checked_val(s, body, pad)
                body.append(
                    f"{pad}{cnt_v} = loopty_checked_mul_size({cnt_v}, "
                    f"loopty_dim_to_size((int64_t)({s_c})));"
                )
            body.append(
                f"{pad}size_t {nb_v} = loopty_checked_mul_size({cnt_v}, "
                f"sizeof({p.dtype.c_type}));"
            )
            body.append(f"{pad}if ({nb_v} > 0U) {{")
            body.append(
                f"{pad}    {clone_v} = ({p.dtype.c_type} *)malloc({nb_v});"
            )
            body.append(f"{pad}    if ({clone_v} == NULL) {{")
            self._used_done_label = True
            body.append(f"{pad}        {self._rc_var} = 2;")
            body.append(f"{pad}        goto {self._done_label};")
            body.append(f"{pad}    }}")
            body.append(
                f"{pad}    for (size_t {iv} = 0U; {iv} < {cnt_v}; ++{iv}) {{ "
                f"{clone_v}[{iv}] = {orig_c}[{iv}]; }}"
            )
            body.append(f"{pad}}}")

        self._emit_bc_block(self.kernel.body, body, indent=1, scope_kind="func")
        if self._complex_tainted:
            return None

        if self._used_done_label:
            body.append(f"{self._done_label}:")
        for p in reversed(self._cloned_params):
            body.append(f"{pad}free({self._clone_vars[p.name]});")
        body.append(f"{pad}return {self._rc_var};")

        lines: list[str] = []
        lines.extend(emit_c_helper_defs(self.helpers))
        lines.append(f"{sig} {{")
        lines.extend(body)
        lines.append("}")
        lines.append("")
        return AOTBoundsCheckC(
            fn_name=self._fn_name,
            c_signature=sig,
            c_source="\n".join(lines),
        )


def emit_aot_bounds_check_c(
    kernel: LIRKernel,
    *,
    callees: Sequence[LIRKernel] = (),
    restrict: bool = True,
) -> AOTBoundsCheckC | None:
    """Emit a freestanding C99 runtime bounds-check companion function for ``kernel``.

    Returns ``None`` if ``kernel`` contains unsupported control-flow constructs
    (subkernel/foreign calls, barriers, or complex-valued index/guard taint).
    """
    if callees or _has_unsupported_stmt(kernel.body):
        return None
    tainted, written, all_names = _analyze_taint(kernel)
    cloned_params = [
        p
        for p in kernel.params
        if p.is_buffer and p.name in written and p.name in tainted
    ]
    fn_name = f"{kernel.name}_loopty_bounds_check"
    emitter = _BoundsCheckCEmitter(
        kernel,
        fn_name=fn_name,
        tainted=tainted,
        cloned_params=cloned_params,
        reserved=all_names,
        restrict=restrict,
    )
    return emitter.emit_bounds_check()
