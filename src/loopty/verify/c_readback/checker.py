# SPDX-License-Identifier: MIT
"""Structural and semantic LIR-to-C99 readback correspondence checker."""

from __future__ import annotations

import math
from collections.abc import Sequence

from loopty.ir.lir import (
    AddressSpace,
    LIRAlloc,
    LIRAtomic,
    LIRBarrier,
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
    LIRParam,
    LIRSelect,
    LIRStmt,
    LIRStore,
    LIRType,
    LIRUnary,
    LIRVar,
)

from .analysis import (
    _analyze_lir_buffers,
    _analyze_parsed_kernel,
    _c_to_int_poly,
    _has_narrow_int_subexpr,
    _lir_to_int_poly,
)
from .types import (
    _FLOAT_SCALARS,
    _INT_SCALARS,
    _INT_WIDTHS,
    CAlloc,
    CAtomic,
    CBarrier,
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
    CParam,
    CSelect,
    CStmt,
    CStore,
    CUnary,
    CVar,
)

# ---------------------------------------------------------------------------
# Independent Semantic & Structural Correspondence Checker
# ---------------------------------------------------------------------------


class _LIRReadbackChecker:
    """Checks parsed :class:`CKernel` against a reference :class:`LIRKernel`."""

    def __init__(self, spec: LIRKernel, parsed: CKernel) -> None:
        from loopty.ir.lir._c_ident import build_lir_c_ident_map

        self.spec = spec
        self.parsed = parsed
        self.mismatches: list[str] = []
        self.c_names: dict[str, str] = build_lir_c_ident_map(spec)
        self.buffer_shapes: dict[str, tuple[LIRExpr, ...]] = {
            p.name: p.shape for p in spec.params if p.is_buffer
        }
        self.buffer_dtypes: dict[str, str] = {
            p.name: p.dtype.scalar for p in spec.params if p.is_buffer
        }

    def _cid(self, name: str) -> str:
        return self.c_names.get(name, name)

    def _fail(self, kind: str, msg: str, line: int | None = None) -> None:
        prefix = f"line {line}: " if line is not None else ""
        self.mismatches.append(f"[{kind}] {prefix}{msg}")

    def run(self) -> None:
        self._check_signature()
        self._check_block(self.spec.body, self.parsed.body, context="kernel body")
        # Independent read/write buffer set cross-check.
        spec_reads, spec_writes = _analyze_lir_buffers(self.spec)
        if self.c_names:
            spec_reads = tuple(sorted({self._cid(n) for n in spec_reads}))
            spec_writes = tuple(sorted({self._cid(n) for n in spec_writes}))
        c_reads, c_writes, _, _, _ = _analyze_parsed_kernel(self.parsed)
        if spec_reads != c_reads:
            self._fail(
                "read_write_set",
                f"read buffer set mismatch: spec={spec_reads}, parsed={c_reads}",
            )
        if spec_writes != c_writes:
            self._fail(
                "read_write_set",
                f"written buffer set mismatch: spec={spec_writes}, parsed={c_writes}",
            )

    def _check_signature(self) -> None:
        if self.parsed.name != self.spec.name:
            self._fail(
                "signature",
                f"kernel name mismatch: spec={self.spec.name!r}, "
                f"parsed={self.parsed.name!r}",
            )
        spec_ret = (
            None if self.spec.return_type is None else self.spec.return_type.scalar
        )
        if self.parsed.return_type != spec_ret:
            self._fail(
                "signature",
                f"return type mismatch: spec={spec_ret!r}, "
                f"parsed={self.parsed.return_type!r}",
            )
        if len(self.parsed.params) != len(self.spec.params):
            self._fail(
                "signature",
                f"parameter count mismatch: spec={len(self.spec.params)}, "
                f"parsed={len(self.parsed.params)}",
            )
            return
        for sp, cp in zip(self.spec.params, self.parsed.params, strict=True):
            self._check_param(sp, cp)

    def _check_param(self, sp: LIRParam, cp: CParam) -> None:
        expect_name = self._cid(sp.name)
        if expect_name != cp.name:
            self._fail(
                "signature",
                f"parameter name mismatch: spec={expect_name!r}, parsed={cp.name!r}",
                cp.line,
            )
        if sp.is_buffer != cp.is_pointer:
            self._fail(
                "signature",
                f"parameter {sp.name!r} pointer/scalar mismatch: "
                f"spec buffer={sp.is_buffer}, parsed pointer={cp.is_pointer}",
                cp.line,
            )
        if sp.dtype.scalar != cp.dtype:
            kind = (
                "integer_width"
                if sp.dtype.is_int and cp.dtype in _INT_SCALARS
                else "signature"
            )
            self._fail(
                kind,
                f"parameter {sp.name!r} type mismatch: "
                f"spec={sp.dtype.scalar}, parsed={cp.dtype}",
                cp.line,
            )
        if sp.is_buffer:
            expect_const = sp.readonly or sp.address_space is AddressSpace.CONSTANT
            if expect_const and not cp.is_const:
                self._fail(
                    "signature",
                    f"readonly buffer {sp.name!r} lost its const qualifier in C99",
                    cp.line,
                )
            if not expect_const and cp.is_const:
                self._fail(
                    "signature",
                    f"writable buffer {sp.name!r} unexpectedly marked const in C99",
                    cp.line,
                )

    def _linear_index_expr(self, buffer: str, indices: Sequence[LIRExpr]) -> LIRExpr:
        if len(indices) == 1:
            return indices[0]
        shape = self.buffer_shapes.get(buffer, ())
        acc: LIRExpr = indices[0]
        for k in range(1, len(indices)):
            dim_expr = shape[k] if k < len(shape) else LIRConst(1, LIRType.i64())
            prod = LIRBinary("*", acc, dim_expr, LIRType.i64())
            acc = LIRBinary("+", prod, indices[k], LIRType.i64())
        return acc

    def _buffer_total_size(self, shape: Sequence[LIRExpr]) -> LIRExpr:
        acc = shape[0]
        for dim in shape[1:]:
            acc = LIRBinary("*", acc, dim, LIRType.i64())
        return acc

    def _remap_poly(
        self, poly: dict[tuple[str, ...], int] | None
    ) -> dict[tuple[str, ...], int] | None:
        if poly is None or not self.c_names:
            return poly
        remapped: dict[tuple[str, ...], int] = {}
        for mono, coeff in poly.items():
            key = tuple(sorted(self._cid(v) for v in mono))
            remapped[key] = remapped.get(key, 0) + coeff
        return {k: v for k, v in remapped.items() if v != 0}

    @staticmethod
    def _poly_sub(
        a: dict[tuple[str, ...], int], b: dict[tuple[str, ...], int]
    ) -> dict[tuple[str, ...], int]:
        out = dict(a)
        for k, v in b.items():
            nv = out.get(k, 0) - v
            if nv == 0:
                out.pop(k, None)
            else:
                out[k] = nv
        return out

    @staticmethod
    def _poly_add_const(
        p: dict[tuple[str, ...], int], c: int
    ) -> dict[tuple[str, ...], int]:
        out = dict(p)
        nv = out.get((), 0) + c
        if nv == 0:
            out.pop((), None)
        else:
            out[()] = nv
        return out

    @staticmethod
    def _poly_vars(p: dict[tuple[str, ...], int]) -> set[str]:
        vs: set[str] = set()
        for mono in p:
            vs.update(mono)
        return vs

    def _lir_strict_pos_conjuncts(
        self, expr: LIRExpr
    ) -> list[dict[tuple[str, ...], int]] | None:
        """Decompose ``expr`` into polynomials ``P`` representing ``AND(P >= 1)``."""
        if isinstance(expr, LIRBinary):
            if expr.op == "&&":
                lhs = self._lir_strict_pos_conjuncts(expr.left)
                rhs = self._lir_strict_pos_conjuncts(expr.right)
                if lhs is None or rhs is None:
                    return None
                return [*lhs, *rhs]
            if expr.op in (">=", ">", "<=", "<"):
                lp = self._remap_poly(_lir_to_int_poly(expr.left))
                rp = self._remap_poly(_lir_to_int_poly(expr.right))
                if lp is None or rp is None:
                    return None
                if expr.op == ">=":
                    return [self._poly_add_const(self._poly_sub(lp, rp), 1)]
                if expr.op == ">":
                    return [self._poly_sub(lp, rp)]
                if expr.op == "<=":
                    return [self._poly_add_const(self._poly_sub(rp, lp), 1)]
                return [self._poly_sub(rp, lp)]
        return None

    def _c_strict_pos_conjuncts(
        self, expr: CExpr
    ) -> list[dict[tuple[str, ...], int]] | None:
        """Decompose parsed C ``expr`` into polynomials ``P`` for ``AND(P >= 1)``."""
        if isinstance(expr, CBinary):
            if expr.op == "&&":
                lhs = self._c_strict_pos_conjuncts(expr.left)
                rhs = self._c_strict_pos_conjuncts(expr.right)
                if lhs is None or rhs is None:
                    return None
                return [*lhs, *rhs]
            if expr.op in (">=", ">", "<=", "<"):
                lp = _c_to_int_poly(expr.left)
                rp = _c_to_int_poly(expr.right)
                if lp is None or rp is None:
                    return None
                if expr.op == ">=":
                    return [self._poly_add_const(self._poly_sub(lp, rp), 1)]
                if expr.op == ">":
                    return [self._poly_sub(lp, rp)]
                if expr.op == "<=":
                    return [self._poly_add_const(self._poly_sub(rp, lp), 1)]
                return [self._poly_sub(rp, lp)]
        return None

    def _lir_pure_loop_nest_ranges(
        self, stmts: Sequence[LIRStmt]
    ) -> list[dict[tuple[str, ...], int]]:
        """Return ``(stop - start)`` polynomials of a pure nested loop chain."""
        ranges: list[dict[tuple[str, ...], int]] = []
        outer_vars: set[str] = set()
        cur = stmts
        while len(cur) == 1:
            st = cur[0]
            if isinstance(st, LIRFor):
                step_p = _lir_to_int_poly(st.step)
                if (
                    step_p is None
                    or len(step_p) != 1
                    or () not in step_p
                    or step_p[()] <= 0
                ):
                    break
                sp = self._remap_poly(_lir_to_int_poly(st.start))
                ep = self._remap_poly(_lir_to_int_poly(st.stop))
                if sp is not None and ep is not None:
                    diff = self._poly_sub(ep, sp)
                    if self._poly_vars(diff).isdisjoint(outer_vars):
                        ranges.append(diff)
                outer_vars.add(self._cid(st.var))
                cur = st.body
            elif isinstance(st, LIRIf) and not st.else_body:
                cur = st.then_body
            else:
                break
        return ranges

    def _c_pure_loop_nest_ranges(
        self, stmts: Sequence[CStmt]
    ) -> list[dict[tuple[str, ...], int]]:
        """Return ``(stop - start)`` polynomials of a pure C nested loop chain."""
        ranges: list[dict[tuple[str, ...], int]] = []
        outer_vars: set[str] = set()
        cur = stmts
        while len(cur) == 1:
            st = cur[0]
            if isinstance(st, CLoop):
                step_p = _c_to_int_poly(st.step)
                if (
                    step_p is None
                    or len(step_p) != 1
                    or () not in step_p
                    or step_p[()] <= 0
                ):
                    break
                sp = _c_to_int_poly(st.start)
                ep = _c_to_int_poly(st.stop)
                if sp is not None and ep is not None:
                    if st.inclusive:
                        ep = self._poly_add_const(ep, 1)
                    diff = self._poly_sub(ep, sp)
                    if self._poly_vars(diff).isdisjoint(outer_vars):
                        ranges.append(diff)
                outer_vars.add(st.var)
                cur = st.body
            elif isinstance(st, CIf) and not st.else_body:
                cur = st.then_body
            else:
                break
        return ranges

    def _is_redundant_lir_guard(self, st: LIRStmt) -> bool:
        if not isinstance(st, LIRIf) or st.else_body:
            return False
        conj = self._lir_strict_pos_conjuncts(st.cond)
        if not conj:
            return False
        ranges = self._lir_pure_loop_nest_ranges(st.then_body)
        return bool(ranges) and all(p in ranges for p in conj)

    def _is_redundant_c_guard(self, st: CStmt) -> bool:
        if not isinstance(st, CIf) or st.else_body:
            return False
        conj = self._c_strict_pos_conjuncts(st.cond)
        if not conj:
            return False
        ranges = self._c_pure_loop_nest_ranges(st.then_body)
        return bool(ranges) and all(p in ranges for p in conj)

    def _check_block(
        self,
        spec_stmts: Sequence[LIRStmt],
        c_stmts: Sequence[CStmt],
        *,
        context: str,
    ) -> None:
        s_list = list(spec_stmts)
        c_list = list(c_stmts)
        si = 0
        ci = 0

        while si < len(s_list) and ci < len(c_list):
            s_stmt = s_list[si]
            c_stmt = c_list[ci]

            # Unwrap provably redundant loop-emptiness guards (e.g. ISL's
            # hoisted ``if (nrows >= 1 && ncols >= 1)`` vs Loopy's inner
            # ``if (-1 + ncols >= 0)``) only when the two sides disagree on
            # guard placement, preserving exact guard/loop-bound diagnostics
            # when both sides carry matching guards.
            if not isinstance(c_stmt, CIf) and self._is_redundant_lir_guard(s_stmt):
                assert isinstance(s_stmt, LIRIf)
                s_list[si : si + 1] = list(s_stmt.then_body)
                continue
            if not isinstance(s_stmt, LIRIf) and self._is_redundant_c_guard(c_stmt):
                assert isinstance(c_stmt, CIf)
                c_list[ci : ci + 1] = list(c_stmt.then_body)
                continue
            if (
                isinstance(s_stmt, LIRIf)
                and isinstance(c_stmt, CIf)
                and self._is_redundant_lir_guard(s_stmt)
                and self._is_redundant_c_guard(c_stmt)
            ):
                s_conj = self._lir_strict_pos_conjuncts(s_stmt.cond)
                c_conj = self._c_strict_pos_conjuncts(c_stmt.cond)
                if s_conj != c_conj:
                    s_list[si : si + 1] = list(s_stmt.then_body)
                    c_list[ci : ci + 1] = list(c_stmt.then_body)
                    continue

            # LIRAlloc(buffer, init=...) expands into CAlloc + init CLoop.
            if isinstance(s_stmt, LIRAlloc) and s_stmt.is_buffer:
                self.buffer_shapes[s_stmt.name] = s_stmt.shape
                self.buffer_dtypes[s_stmt.name] = s_stmt.dtype.scalar
                self._check_buffer_alloc(s_stmt, c_list, ci, context=context)
                si += 1
                ci += 2 if s_stmt.init is not None else 1
                continue

            # LIRAtomic with result_var expands into CLet + CAtomic.
            if isinstance(s_stmt, LIRAtomic) and s_stmt.result_var is not None:
                self._check_atomic_with_result(s_stmt, c_list, ci, context=context)
                si += 1
                ci += 2
                continue

            self._check_stmt(s_stmt, c_stmt, context=context)
            si += 1
            ci += 1

        if si < len(s_list):
            dropped = [type(x).__name__ for x in s_list[si:]]
            self._fail(
                "dropped_statement",
                f"in {context}: {len(s_list) - si} statement(s) missing "
                f"from C99 ({dropped})",
            )
        elif ci < len(c_list):
            extra = [type(x).__name__ for x in c_list[ci:]]
            self._fail(
                "extra_statement",
                f"in {context}: {len(c_list) - ci} unexpected extra statement(s) "
                f"in C99 ({extra})",
                getattr(c_list[ci], "line", None),
            )

    def _check_buffer_alloc(
        self,
        spec: LIRAlloc,
        c_stmts: Sequence[CStmt],
        ci: int,
        *,
        context: str,
    ) -> None:
        c_alloc = c_stmts[ci]
        if not isinstance(c_alloc, CAlloc) or c_alloc.size is None:
            self._fail(
                "statement_mismatch",
                f"in {context}: expected local array allocation for {spec.name!r}, "
                f"got {type(c_alloc).__name__}",
                getattr(c_alloc, "line", None),
            )
            return
        expect_name = self._cid(spec.name)
        if c_alloc.name != expect_name:
            self._fail(
                "alloc",
                f"local buffer name mismatch: spec={expect_name!r}, "
                f"parsed={c_alloc.name!r}",
                c_alloc.line,
            )
        if c_alloc.dtype != spec.dtype.scalar:
            self._fail(
                "alloc",
                f"local buffer {spec.name!r} dtype mismatch: "
                f"spec={spec.dtype.scalar}, parsed={c_alloc.dtype}",
                c_alloc.line,
            )
        expected_size = self._buffer_total_size(spec.shape)
        self._check_index_expr(
            expected_size,
            c_alloc.size,
            kind="alloc_size",
            label=f"size of local buffer {spec.name!r}",
            line=c_alloc.line,
        )
        if spec.init is not None:
            if ci + 1 >= len(c_stmts) or not isinstance(c_stmts[ci + 1], CLoop):
                self._fail(
                    "dropped_statement",
                    f"missing initialization loop for local buffer {spec.name!r}",
                    c_alloc.line,
                )
                return
            init_loop = c_stmts[ci + 1]
            assert isinstance(init_loop, CLoop)
            if init_loop.dtype not in ("i64", "u64"):
                self._fail(
                    "integer_width",
                    f"init loop for {spec.name!r} narrowed to {init_loop.dtype}",
                    init_loop.line,
                )
            self._check_index_expr(
                LIRConst(0, LIRType.i64()),
                init_loop.start,
                kind="loop_bound",
                label=f"init loop start for {spec.name!r}",
                line=init_loop.line,
                allow_const_i32=True,
            )
            self._check_index_expr(
                expected_size,
                init_loop.stop,
                kind="loop_bound",
                label=f"init loop stop for {spec.name!r}",
                line=init_loop.line,
            )
            self._check_index_expr(
                LIRConst(1, LIRType.i64()),
                init_loop.step,
                kind="loop_stride",
                label=f"init loop step for {spec.name!r}",
                line=init_loop.line,
            )
            if init_loop.inclusive:
                self._fail(
                    "loop_bound",
                    f"init loop for {spec.name!r} uses '<=' instead of '<'",
                    init_loop.line,
                )
            if len(init_loop.body) != 1 or not isinstance(init_loop.body[0], CStore):
                self._fail(
                    "alloc_init",
                    f"init loop for {spec.name!r} has malformed body",
                    init_loop.line,
                )
                return
            st = init_loop.body[0]
            if (
                st.buffer != expect_name
                or st.op is not None
                or not isinstance(st.index, CVar)
                or st.index.name != init_loop.var
            ):
                self._fail(
                    "alloc_init",
                    f"init loop store for {spec.name!r} does not initialize "
                    f"{spec.name}[{init_loop.var}]",
                    st.line,
                )
            self._check_expr(
                spec.init, st.value, label=f"init value of {spec.name!r}", line=st.line
            )

    def _check_atomic_with_result(
        self,
        spec: LIRAtomic,
        c_stmts: Sequence[CStmt],
        ci: int,
        *,
        context: str,
    ) -> None:
        if ci + 1 >= len(c_stmts):
            self._fail(
                "dropped_statement",
                f"in {context}: incomplete atomic with result_var {spec.result_var!r}",
                getattr(c_stmts[ci], "line", None),
            )
            return
        c_let = c_stmts[ci]
        c_atom = c_stmts[ci + 1]
        if not isinstance(c_let, CLet) or c_let.name != self._cid(
            spec.result_var or ""
        ):
            self._fail(
                "atomic",
                f"expected result capture const {spec.result_var!r} "
                f"before atomic_{spec.op}",
                getattr(c_let, "line", None),
            )
        else:
            expected_load = LIRLoad(spec.buffer, spec.indices, spec.value.dtype)
            self._check_expr(
                expected_load,
                c_let.value,
                label=f"atomic result load {spec.result_var!r}",
                line=c_let.line,
            )
        self._check_stmt(spec, c_atom, context=context)

    def _check_stmt(self, spec: LIRStmt, c_stmt: CStmt, *, context: str) -> None:
        line = getattr(c_stmt, "line", None)
        if isinstance(spec, LIRAlloc):
            if not isinstance(c_stmt, CAlloc) or c_stmt.size is not None:
                self._fail(
                    "statement_mismatch",
                    f"in {context}: expected scalar alloc {spec.name!r}, "
                    f"got {type(c_stmt).__name__}",
                    line,
                )
                return
            if c_stmt.name != self._cid(spec.name):
                self._fail(
                    "alloc",
                    f"scalar alloc name mismatch: spec={self._cid(spec.name)!r}, "
                    f"parsed={c_stmt.name!r}",
                    line,
                )
            if c_stmt.dtype != spec.dtype.scalar:
                self._fail(
                    "alloc",
                    f"scalar alloc {spec.name!r} dtype mismatch: "
                    f"spec={spec.dtype.scalar}, parsed={c_stmt.dtype}",
                    line,
                )
            if (spec.init is None) != (c_stmt.init is None):
                self._fail(
                    "alloc",
                    f"scalar alloc {spec.name!r} initializer presence mismatch",
                    line,
                )
            elif spec.init is not None and c_stmt.init is not None:
                self._check_expr(
                    spec.init, c_stmt.init, label=f"init of {spec.name!r}", line=line
                )
            return

        if isinstance(spec, LIRLet):
            if not isinstance(c_stmt, CLet):
                self._fail(
                    "statement_mismatch",
                    f"in {context}: expected const let {spec.name!r}, "
                    f"got {type(c_stmt).__name__}",
                    line,
                )
                return
            if c_stmt.name != self._cid(spec.name):
                self._fail(
                    "let",
                    f"let name mismatch: spec={self._cid(spec.name)!r}, "
                    f"parsed={c_stmt.name!r}",
                    line,
                )
            if c_stmt.dtype != spec.resolved_dtype.scalar:
                self._fail(
                    "let",
                    f"let {spec.name!r} dtype mismatch: "
                    f"spec={spec.resolved_dtype.scalar}, parsed={c_stmt.dtype}",
                    line,
                )
            self._check_expr(
                spec.value, c_stmt.value, label=f"let {spec.name!r}", line=line
            )
            return

        if isinstance(spec, LIRStore):
            if not isinstance(c_stmt, CStore):
                self._fail(
                    "statement_mismatch",
                    f"in {context}: expected store to {spec.buffer!r}, "
                    f"got {type(c_stmt).__name__}",
                    line,
                )
                return
            if c_stmt.buffer != self._cid(spec.buffer):
                self._fail(
                    "store_target",
                    f"store target mismatch: spec={self._cid(spec.buffer)!r}, "
                    f"parsed={c_stmt.buffer!r}",
                    line,
                )
            if c_stmt.op != spec.op:
                self._fail(
                    "operator",
                    f"store operator mismatch on {spec.buffer!r}: "
                    f"spec={spec.op or '='}, parsed={c_stmt.op or '='}",
                    line,
                )
            if bool(spec.indices) != (c_stmt.index is not None):
                self._fail(
                    "subscript",
                    f"store indexing mismatch on {spec.buffer!r}: "
                    f"spec indexed={bool(spec.indices)}, "
                    f"parsed indexed={c_stmt.index is not None}",
                    line,
                )
            elif spec.indices and c_stmt.index is not None:
                expected_idx = self._linear_index_expr(spec.buffer, spec.indices)
                self._check_index_expr(
                    expected_idx,
                    c_stmt.index,
                    kind="subscript",
                    label=f"store subscript on {spec.buffer!r}",
                    line=line,
                )
            self._check_expr(
                spec.value,
                c_stmt.value,
                label=f"store value to {spec.buffer!r}",
                line=line,
            )
            return

        if isinstance(spec, LIRAtomic):
            if not isinstance(c_stmt, CAtomic):
                self._fail(
                    "statement_mismatch",
                    f"in {context}: expected atomic_{spec.op} on {spec.buffer!r}, "
                    f"got {type(c_stmt).__name__}",
                    line,
                )
                return
            expect_buf = self._cid(spec.buffer)
            if c_stmt.buffer != expect_buf or c_stmt.op != spec.op:
                self._fail(
                    "atomic",
                    f"atomic mismatch: spec=atomic_{spec.op}({expect_buf}), "
                    f"parsed=atomic_{c_stmt.op}({c_stmt.buffer})",
                    line,
                )
            expected_idx = self._linear_index_expr(spec.buffer, spec.indices)
            self._check_index_expr(
                expected_idx,
                c_stmt.index,
                kind="subscript",
                label=f"atomic subscript on {spec.buffer!r}",
                line=line,
            )
            self._check_expr(
                spec.value,
                c_stmt.value,
                label=f"atomic value on {spec.buffer!r}",
                line=line,
            )
            return

        if isinstance(spec, LIRFor):
            if not isinstance(c_stmt, CLoop):
                self._fail(
                    "loop_nest",
                    f"in {context}: expected loop over {spec.var!r}, "
                    f"got {type(c_stmt).__name__}",
                    line,
                )
                return
            if c_stmt.var != self._cid(spec.var):
                self._fail(
                    "loop_nest",
                    f"loop variable mismatch: spec={self._cid(spec.var)!r}, "
                    f"parsed={c_stmt.var!r}",
                    c_stmt.line,
                )
            expect_ty = spec.start.dtype.scalar
            if c_stmt.dtype != expect_ty:
                self._fail(
                    "integer_width",
                    f"loop {spec.var!r} counter type mismatch: "
                    f"spec={expect_ty}, parsed={c_stmt.dtype}",
                    c_stmt.line,
                )
            self._check_index_expr(
                spec.start,
                c_stmt.start,
                kind="loop_bound",
                label=f"loop {spec.var!r} lower bound",
                line=c_stmt.line,
            )
            c_stop_exclusive: CExpr = (
                CBinary("+", c_stmt.stop, CConst(1, c_stmt.dtype), c_stmt.dtype)
                if c_stmt.inclusive
                else c_stmt.stop
            )
            self._check_index_expr(
                spec.stop,
                c_stop_exclusive,
                kind="loop_bound",
                label=f"loop {spec.var!r} upper bound",
                line=c_stmt.line,
            )
            self._check_index_expr(
                spec.step,
                c_stmt.step,
                kind="loop_stride",
                label=f"loop {spec.var!r} stride",
                line=c_stmt.line,
            )
            self._check_block(spec.body, c_stmt.body, context=f"loop {spec.var}")
            return

        if isinstance(spec, LIRIf):
            if not isinstance(c_stmt, CIf):
                self._fail(
                    "guard",
                    f"in {context}: expected if-guard, got {type(c_stmt).__name__}",
                    line,
                )
                return
            self._check_expr(
                spec.cond, c_stmt.cond, label="if condition", line=c_stmt.line
            )
            self._check_block(spec.then_body, c_stmt.then_body, context="if-then")
            self._check_block(spec.else_body, c_stmt.else_body, context="if-else")
            return

        if isinstance(spec, LIRBarrier):
            if not isinstance(c_stmt, CBarrier):
                self._fail(
                    "barrier",
                    f"in {context}: expected barrier({spec.scope.value}), "
                    f"got {type(c_stmt).__name__}",
                    line,
                )
                return
            if c_stmt.scope != spec.scope.value:
                self._fail(
                    "barrier",
                    f"barrier scope mismatch: spec={spec.scope.value!r}, "
                    f"parsed={c_stmt.scope!r}",
                    c_stmt.line,
                )
            return

        self._fail(
            "unsupported_spec_stmt",
            f"unsupported LIR statement {type(spec).__name__} in {context}",
            line,
        )

    def _check_index_expr(
        self,
        spec: LIRExpr,
        parsed: CExpr,
        *,
        kind: str,
        label: str,
        line: int | None,
        allow_const_i32: bool = False,
    ) -> None:
        """Verify integer bound/stride/subscript expression & integer width."""
        spec_bits, _ = _INT_WIDTHS.get(spec.dtype.scalar, (64, True))
        if not (allow_const_i32 and isinstance(parsed, CConst)):
            allowed_narrow: dict[str, int] = {}
            self._collect_spec_var_widths(spec, allowed_narrow)
            narrow = _has_narrow_int_subexpr(
                parsed, spec_bits, allowed_narrow_vars=allowed_narrow
            )
            if narrow is not None:
                self._fail("integer_width", f"{label}: {narrow}", line)
                return

        sp_poly = _lir_to_int_poly(spec)
        if sp_poly is not None and self.c_names:
            remapped: dict[tuple[str, ...], int] = {}
            for mono, coeff in sp_poly.items():
                key = tuple(sorted(self._cid(v) for v in mono))
                remapped[key] = remapped.get(key, 0) + coeff
            sp_poly = {k: v for k, v in remapped.items() if v != 0}
        cp_poly = _c_to_int_poly(parsed)
        if sp_poly is not None and cp_poly is not None:
            if sp_poly != cp_poly:
                self._fail(
                    kind,
                    f"{label} mismatch: spec polynomial={sp_poly}, "
                    f"parsed polynomial={cp_poly}",
                    line,
                )
            return

        # Non-polynomial index expression (e.g. //, %, min, max, indirect load):
        # fall back to exact structural check.
        self._check_expr(spec, parsed, label=label, line=line)

    def _collect_spec_var_widths(self, expr: LIRExpr, out: dict[str, int]) -> None:
        if isinstance(expr, LIRVar):
            bits, _ = _INT_WIDTHS.get(expr.dtype.scalar, (64, True))
            out[self._cid(expr.name)] = bits
        elif isinstance(expr, LIRUnary):
            self._collect_spec_var_widths(expr.operand, out)
        elif isinstance(expr, LIRBinary):
            self._collect_spec_var_widths(expr.left, out)
            self._collect_spec_var_widths(expr.right, out)
        elif isinstance(expr, LIRCast):
            self._collect_spec_var_widths(expr.expr, out)
        elif isinstance(expr, LIRSelect):
            self._collect_spec_var_widths(expr.cond, out)
            self._collect_spec_var_widths(expr.then_val, out)
            self._collect_spec_var_widths(expr.else_val, out)
        elif isinstance(expr, LIRLoad):
            for idx in expr.indices:
                self._collect_spec_var_widths(idx, out)
        elif isinstance(expr, LIRCall):
            for a in expr.args:
                self._collect_spec_var_widths(a, out)

    def _check_expr(
        self,
        spec: LIRExpr,
        parsed: CExpr,
        *,
        label: str,
        line: int | None,
    ) -> None:
        # Unwrap benign redundant same-type casts emitted by helper calls
        # (e.g. ((double)NAN), ((double)INFINITY), (int64_t)(x) where x is i64).
        if isinstance(spec, LIRConst):
            self._check_const(spec, parsed, label=label, line=line)
            return

        if isinstance(spec, LIRVar):
            expect_var = self._cid(spec.name)
            if not isinstance(parsed, CVar) or parsed.name != expect_var:
                self._fail(
                    "expression",
                    f"{label}: expected variable {expect_var!r}, got {parsed!r}",
                    line,
                )
                return
            if parsed.dtype != spec.dtype.scalar:
                self._fail(
                    "type",
                    f"{label}: variable {spec.name!r} dtype mismatch: "
                    f"spec={spec.dtype.scalar}, parsed={parsed.dtype}",
                    line,
                )
            return

        if isinstance(spec, LIRLoad):
            expect_buf = self._cid(spec.buffer)
            if not spec.indices:
                if not isinstance(parsed, CVar) or parsed.name != expect_buf:
                    self._fail(
                        "expression",
                        f"{label}: expected scalar load {expect_buf!r}, "
                        f"got {parsed!r}",
                        line,
                    )
                    return
                if parsed.dtype != spec.dtype.scalar:
                    self._fail(
                        "type",
                        f"{label}: scalar load {spec.buffer!r} dtype mismatch: "
                        f"spec={spec.dtype.scalar}, parsed={parsed.dtype}",
                        line,
                    )
                return
            if not isinstance(parsed, CLoad):
                self._fail(
                    "expression",
                    f"{label}: expected load from {expect_buf!r}, got {parsed!r}",
                    line,
                )
                return
            if parsed.buffer != expect_buf:
                self._fail(
                    "read_buffer",
                    f"{label}: load buffer mismatch: "
                    f"spec={expect_buf!r}, parsed={parsed.buffer!r}",
                    line,
                )
            if parsed.dtype != spec.dtype.scalar:
                self._fail(
                    "type",
                    f"{label}: load from {spec.buffer!r} dtype mismatch: "
                    f"spec={spec.dtype.scalar}, parsed={parsed.dtype}",
                    line,
                )
            expected_idx = self._linear_index_expr(spec.buffer, spec.indices)
            self._check_index_expr(
                expected_idx,
                parsed.index,
                kind="subscript",
                label=f"{label} subscript on {spec.buffer!r}",
                line=line,
            )
            return

        if isinstance(spec, LIRUnary):
            eff_parsed = parsed
            narrow_wrapped = (
                spec.dtype.scalar in ("i8", "i16", "u8", "u16")
                and spec.op in ("-", "~")
                and isinstance(parsed, CCast)
                and parsed.dtype == spec.dtype.scalar
                and isinstance(parsed.expr, CUnary)
                and parsed.expr.dtype == "i32"
            )
            if narrow_wrapped:
                assert isinstance(parsed, CCast)
                eff_parsed = parsed.expr
            if not isinstance(eff_parsed, CUnary) or eff_parsed.op != spec.op:
                self._fail(
                    "operator",
                    f"{label}: expected unary {spec.op!r}, got {parsed!r}",
                    line,
                )
                return
            if not narrow_wrapped and eff_parsed.dtype != spec.dtype.scalar:
                self._fail(
                    "type",
                    f"{label}: unary {spec.op!r} dtype mismatch: "
                    f"spec={spec.dtype.scalar}, parsed={eff_parsed.dtype}",
                    line,
                )
            self._check_expr(
                spec.operand, eff_parsed.operand, label=f"{label} operand", line=line
            )
            return

        if isinstance(spec, LIRBinary):
            self._check_binary(spec, parsed, label=label, line=line)
            return

        if isinstance(spec, LIRSelect):
            if not isinstance(parsed, CSelect):
                self._fail(
                    "expression",
                    f"{label}: expected ternary select, got {parsed!r}",
                    line,
                )
                return
            narrow_promoted = (
                spec.dtype.scalar in ("i8", "i16", "u8", "u16")
                and parsed.dtype == "i32"
                and parsed.then_expr.dtype == spec.dtype.scalar
                and parsed.else_expr.dtype == spec.dtype.scalar
            )
            if not narrow_promoted and parsed.dtype != spec.dtype.scalar:
                self._fail(
                    "type",
                    f"{label}: select dtype mismatch: "
                    f"spec={spec.dtype.scalar}, parsed={parsed.dtype}",
                    line,
                )
            self._check_expr(spec.cond, parsed.cond, label=f"{label} cond", line=line)
            self._check_expr(
                spec.then_val, parsed.then_expr, label=f"{label} then", line=line
            )
            self._check_expr(
                spec.else_val, parsed.else_expr, label=f"{label} else", line=line
            )
            return

        if isinstance(spec, LIRCast):
            if not isinstance(parsed, CCast) or parsed.dtype != spec.dtype.scalar:
                self._fail(
                    "cast",
                    f"{label}: expected cast to {spec.dtype.scalar}, got {parsed!r}",
                    line,
                )
                return
            self._check_expr(
                spec.expr, parsed.expr, label=f"{label} cast arg", line=line
            )
            return

        if isinstance(spec, LIRCall):
            if (
                spec.func == "abs"
                and len(spec.args) == 1
                and spec.dtype.scalar in ("u8", "u16", "u32", "u64")
                and not isinstance(parsed, CCall)
            ):
                # abs() on unsigned integer is an exact identity.
                self._check_expr(
                    spec.args[0], parsed, label=f"{label} arg[0]", line=line
                )
                return
            # LIRCall("fmin"/"fmax"/"pow", (a, b)) emits the same C99
            # math call as LIRBinary("min"/"max"/"pow", a, b).
            call_to_bin = {
                "fmin": "min",
                "min": "min",
                "fmax": "max",
                "max": "max",
                "pow": "pow",
            }
            if (
                spec.func in call_to_bin
                and len(spec.args) == 2
                and isinstance(parsed, CBinary)
                and parsed.op == call_to_bin[spec.func]
            ):
                if parsed.dtype != spec.dtype.scalar:
                    self._fail(
                        "type",
                        f"{label}: call {spec.func!r} dtype mismatch: "
                        f"spec={spec.dtype.scalar}, parsed={parsed.dtype}",
                        line,
                    )
                c_left = parsed.left
                c_right = parsed.right
                if spec.func == "pow" and spec.dtype.scalar == "f64":
                    c_left = _unwrap_exact_cast(
                        c_left, spec.args[0].dtype.scalar, "f64"
                    )
                    c_right = _unwrap_exact_cast(
                        c_right, spec.args[1].dtype.scalar, "f64"
                    )
                self._check_expr(
                    spec.args[0], c_left, label=f"{label} arg[0]", line=line
                )
                self._check_expr(
                    spec.args[1], c_right, label=f"{label} arg[1]", line=line
                )
                return
            if not isinstance(parsed, CCall):
                self._fail(
                    "call",
                    f"{label}: expected call to {spec.func!r}, got {parsed!r}",
                    line,
                )
                return
            canon_spec = (
                "abs"
                if spec.func == "fabs"
                else (
                    "popcount"
                    if spec.func in ("popcount32", "popcount64")
                    else ("clz" if spec.func in ("clz32", "clz64") else spec.func)
                )
            )
            if parsed.func != canon_spec:
                self._fail(
                    "call",
                    f"{label}: call function mismatch: "
                    f"spec={canon_spec!r}, parsed={parsed.func!r}",
                    line,
                )
            if parsed.dtype != spec.dtype.scalar:
                self._fail(
                    "type",
                    f"{label}: call {canon_spec!r} dtype mismatch: "
                    f"spec={spec.dtype.scalar}, parsed={parsed.dtype}",
                    line,
                )
            if len(parsed.args) != len(spec.args):
                self._fail(
                    "call",
                    f"{label}: call {canon_spec!r} arity mismatch: "
                    f"spec={len(spec.args)}, parsed={len(parsed.args)}",
                    line,
                )
                return
            for k, (sa, ca) in enumerate(zip(spec.args, parsed.args, strict=True)):
                if canon_spec == "abs" and sa.dtype.scalar in (
                    "i8",
                    "i16",
                    "i32",
                    "i64",
                ):
                    ca = _unwrap_exact_cast(ca, sa.dtype.scalar, sa.dtype.scalar)
                elif canon_spec in ("popcount", "clz") and sa.dtype.is_int:
                    while isinstance(ca, CCast) and ca.dtype in (
                        "u8",
                        "u16",
                        "u32",
                        "u64",
                    ):
                        ca = ca.expr
                self._check_expr(sa, ca, label=f"{label} arg[{k}]", line=line)
            return

        self._fail(
            "unsupported_spec_expr",
            f"{label}: unsupported LIRExpr {type(spec).__name__}",
            line,
        )

    def _check_const(
        self,
        spec: LIRConst,
        parsed: CExpr,
        *,
        label: str,
        line: int | None,
    ) -> None:
        sc = spec.dtype.scalar
        val = spec.value
        # Special float constants emitted as ((double)NAN) / ((double)-INFINITY).
        if sc in _FLOAT_SCALARS:
            fv = float(val)
            p_inner = parsed
            p_dtype = parsed.dtype
            if isinstance(p_inner, CCast) and p_inner.dtype == sc:
                p_dtype = p_inner.dtype
                p_inner = p_inner.expr
            if math.isnan(fv):
                if (
                    p_dtype == sc
                    and isinstance(p_inner, CConst)
                    and isinstance(p_inner.value, float)
                    and math.isnan(p_inner.value)
                ):
                    return
                self._fail(
                    "literal", f"{label}: expected {sc} NaN, got {parsed!r}", line
                )
                return
            if math.isinf(fv):
                if fv > 0:
                    if (
                        p_dtype == sc
                        and isinstance(p_inner, CConst)
                        and isinstance(p_inner.value, float)
                        and math.isinf(p_inner.value)
                        and p_inner.value > 0
                    ):
                        return
                else:
                    if (
                        p_dtype == sc
                        and isinstance(p_inner, CUnary)
                        and p_inner.op == "-"
                        and isinstance(p_inner.operand, CConst)
                        and isinstance(p_inner.operand.value, float)
                        and math.isinf(p_inner.operand.value)
                        and p_inner.operand.value > 0
                    ):
                        return
                self._fail(
                    "literal", f"{label}: expected {sc} {fv}, got {parsed!r}", line
                )
                return

        # Narrow integer literals emitted as ((uint8_t)(7U)) / ((int8_t)(7)).
        p_check: CExpr = parsed
        if (
            sc in ("i8", "i16", "u8", "u16")
            and isinstance(parsed, CCast)
            and parsed.dtype == sc
        ):
            p_check = parsed.expr

        # Negative numeric literal parsed as unary '-' on positive CConst.
        p_val: bool | int | float | None = None
        p_ty: str | None = None
        if isinstance(p_check, CConst):
            p_val = p_check.value
            p_ty = sc if p_check is not parsed else p_check.dtype
        elif (
            isinstance(p_check, CUnary)
            and p_check.op == "-"
            and isinstance(p_check.operand, CConst)
            and not isinstance(p_check.operand.value, bool)
        ):
            p_val = -p_check.operand.value
            p_ty = sc if p_check is not parsed else p_check.operand.dtype

        if p_val is None or p_ty is None:
            self._fail(
                "literal",
                f"{label}: expected literal {val!r} ({sc}), got {parsed!r}",
                line,
            )
            return
        if p_ty != sc:
            self._fail(
                "literal_type",
                f"{label}: literal type mismatch: "
                f"spec={sc} ({val!r}), parsed={p_ty} ({p_val!r})",
                line,
            )
            return
        if isinstance(val, bool) or isinstance(p_val, bool):
            if val is not p_val:
                self._fail(
                    "literal",
                    f"{label}: boolean literal mismatch: "
                    f"spec={val!r}, parsed={p_val!r}",
                    line,
                )
        elif val != p_val:
            self._fail(
                "literal",
                f"{label}: literal value mismatch: spec={val!r}, parsed={p_val!r}",
                line,
            )

    def _check_binary(
        self,
        spec: LIRBinary,
        parsed: CExpr,
        *,
        label: str,
        line: int | None,
    ) -> None:
        # Floating floor division: accept verified loopty_floordiv_f32/f64
        # (parsed as CBinary("//", ..., f32/f64)) or legacy floor(a / b).
        if spec.op == "//" and spec.dtype.is_float:
            if (
                isinstance(parsed, CCall)
                and parsed.func == "floor"
                and parsed.dtype == spec.dtype.scalar
                and len(parsed.args) == 1
                and isinstance(parsed.args[0], CBinary)
                and parsed.args[0].op == "/"
            ):
                div = parsed.args[0]
                self._check_expr(spec.left, div.left, label=f"{label} lhs", line=line)
                self._check_expr(spec.right, div.right, label=f"{label} rhs", line=line)
                return
            if not (isinstance(parsed, CBinary) and parsed.op == "//"):
                self._fail(
                    "operator",
                    f"{label}: expected float floor division, got {parsed!r}",
                    line,
                )
                return

        # Unwrap exact narrowing wrap casts emitted for C99 integer promotion
        # (e.g. ((uint8_t)(a + b))) or 64-bit helper results ((int32_t)(loopty_...)).
        narrow_wrap = False
        helper_wrap = False
        eff_parsed: CExpr = parsed
        if (
            isinstance(parsed, CCast)
            and parsed.dtype == spec.dtype.scalar
            and isinstance(parsed.expr, CBinary)
        ):
            inner_bin = parsed.expr
            if (
                spec.dtype.scalar in ("i8", "i16", "u8", "u16")
                and spec.op in ("+", "-", "*", "&", "|", "^")
                and inner_bin.dtype == "i32"
            ):
                narrow_wrap = True
                eff_parsed = inner_bin
            elif (
                spec.op in ("//", "%", "min", "max")
                and spec.dtype.scalar in ("i8", "i16", "i32", "u8", "u16", "u32")
                and inner_bin.dtype == ("i64" if spec.dtype.is_signed else "u64")
            ):
                helper_wrap = True
                eff_parsed = inner_bin

        # Normalized subtraction of a negative constant: x + (-k) emitted as x - k
        if (
            spec.op == "+"
            and isinstance(spec.right, LIRConst)
            and not isinstance(spec.right.value, bool)
            and spec.right.value < 0
            and isinstance(eff_parsed, CBinary)
            and eff_parsed.op == "-"
            and (narrow_wrap or eff_parsed.dtype == spec.dtype.scalar)
        ):
            pos_const = LIRConst(-spec.right.value, spec.right.dtype)
            self._check_expr(
                spec.left, eff_parsed.left, label=f"{label} lhs", line=line
            )
            self._check_const(
                pos_const, eff_parsed.right, label=f"{label} rhs", line=line
            )
            return

        if not isinstance(eff_parsed, CBinary):
            self._fail(
                "operator",
                f"{label}: expected binary {spec.op!r}, got {parsed!r}",
                line,
            )
            return

        if eff_parsed.op != spec.op:
            self._fail(
                "operator",
                f"{label}: binary operator mismatch: "
                f"spec={spec.op!r}, parsed={eff_parsed.op!r}",
                line,
            )
            return

        if not (narrow_wrap or helper_wrap) and eff_parsed.dtype != spec.dtype.scalar:
            self._fail(
                "type",
                f"{label}: binary {spec.op!r} dtype mismatch: "
                f"spec={spec.dtype.scalar}, parsed={eff_parsed.dtype}",
                line,
            )

        # Helper wrappers cast arguments when calling loopty_* helpers or pow.
        # Unwrap ONLY non-narrowing casts that match the spec operand type.
        c_left = eff_parsed.left
        c_right = eff_parsed.right
        if spec.op in ("//", "%", "min", "max") and spec.dtype.is_int:
            wide_ty = "i64" if spec.dtype.is_signed else "u64"
            c_left = _unwrap_exact_cast(c_left, spec.left.dtype.scalar, wide_ty)
            c_right = _unwrap_exact_cast(c_right, spec.right.dtype.scalar, wide_ty)
        elif spec.op in ("<<", ">>") and spec.dtype.is_int:
            c_left = _unwrap_exact_cast(
                c_left, spec.left.dtype.scalar, spec.dtype.scalar
            )
            c_right = _unwrap_exact_cast(c_right, spec.right.dtype.scalar, "u64")
        elif spec.op == "pow" and spec.dtype.scalar == "f64":
            c_left = _unwrap_exact_cast(c_left, spec.left.dtype.scalar, "f64")
            c_right = _unwrap_exact_cast(c_right, spec.right.dtype.scalar, "f64")

        self._check_expr(spec.left, c_left, label=f"{label} lhs", line=line)
        self._check_expr(spec.right, c_right, label=f"{label} rhs", line=line)


def _unwrap_exact_cast(expr: CExpr, expected_inner: str, cast_ty: str) -> CExpr:
    if (
        isinstance(expr, CCast)
        and expr.dtype == cast_ty
        and expr.expr.dtype == expected_inner
    ):
        return expr.expr
    return expr
