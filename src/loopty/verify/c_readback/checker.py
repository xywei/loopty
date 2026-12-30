# SPDX-License-Identifier: MIT
"""Structural LIR-to-C99 readback signature, block, and statement matcher.

Delegates declarative canonicalization/normalization rules to
:mod:`.canonicalize`, expression/index matching to :mod:`.expr_checker`,
polynomial/buffer analyses to :mod:`.analysis`, and structured diagnostic
formatting to :mod:`.reporting`.
"""

from __future__ import annotations

from collections.abc import Sequence

from loopty.ir.lir import (
    AddressSpace,
    LIRAlloc,
    LIRAtomic,
    LIRBarrier,
    LIRConst,
    LIRExpr,
    LIRFor,
    LIRIf,
    LIRLet,
    LIRLoad,
    LIRParam,
    LIRStmt,
    LIRStore,
    LIRType,
)

from .analysis import _analyze_lir_buffers, _analyze_parsed_kernel
from .canonicalize import (
    _unwrap_exact_cast as _unwrap_exact_cast,
)
from .canonicalize import unwrap_redundant_guard_step
from .expr_checker import _LIRExprCheckerBase
from .types import (
    _INT_SCALARS,
    CAlloc,
    CAtomic,
    CBarrier,
    CBinary,
    CConst,
    CExpr,
    CIf,
    CLet,
    CLoop,
    CParam,
    CStmt,
    CStore,
    CVar,
)


class _LIRReadbackChecker(_LIRExprCheckerBase):
    """Checks parsed :class:`CKernel` against a reference :class:`LIRKernel`."""

    def run(self) -> None:
        self._check_signature()
        self._check_block(self.spec.body, self.parsed.body, context="kernel body")
        self._check_read_write_sets()

    # --- Signature & Buffer-Set Checks ---

    def _check_read_write_sets(self) -> None:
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
            self.collector.fail_name(
                kind="signature",
                subject="kernel name",
                spec_name=self.spec.name,
                parsed_name=self.parsed.name,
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
            self.collector.fail_name(
                kind="signature",
                subject="parameter name",
                spec_name=expect_name,
                parsed_name=cp.name,
                line=cp.line,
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

    # --- Block & Statement Structural Matching ---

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

            new_s, new_c = unwrap_redundant_guard_step(s_stmt, c_stmt, self.c_names)
            if new_s is not None or new_c is not None:
                if new_s is not None:
                    s_list[si : si + 1] = new_s
                if new_c is not None:
                    c_list[ci : ci + 1] = new_c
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
            self.collector.fail_stmt_kind(
                kind="statement_mismatch",
                context=context,
                expected=f"local array allocation for {spec.name!r}",
                actual=c_alloc,
                line=getattr(c_alloc, "line", None),
            )
            return
        expect_name = self._cid(spec.name)
        if c_alloc.name != expect_name:
            self.collector.fail_name(
                kind="alloc",
                subject="local buffer name",
                spec_name=expect_name,
                parsed_name=c_alloc.name,
                line=c_alloc.line,
            )
        if c_alloc.dtype != spec.dtype.scalar:
            self.collector.fail_dtype(
                kind="alloc",
                subject=f"local buffer {spec.name!r}",
                spec_dtype=spec.dtype.scalar,
                parsed_dtype=c_alloc.dtype,
                line=c_alloc.line,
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
            self._check_buffer_init_loop(
                spec, c_stmts, ci + 1, expect_name, expected_size, c_alloc.line
            )

    def _check_buffer_init_loop(
        self,
        spec: LIRAlloc,
        c_stmts: Sequence[CStmt],
        loop_idx: int,
        expect_name: str,
        expected_size: LIRExpr,
        alloc_line: int,
    ) -> None:
        assert spec.init is not None
        if loop_idx >= len(c_stmts) or not isinstance(c_stmts[loop_idx], CLoop):
            self._fail(
                "dropped_statement",
                f"missing initialization loop for local buffer {spec.name!r}",
                alloc_line,
            )
            return
        init_loop = c_stmts[loop_idx]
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
                self.collector.fail_stmt_kind(
                    kind="statement_mismatch",
                    context=context,
                    expected=f"scalar alloc {spec.name!r}",
                    actual=c_stmt,
                    line=line,
                )
                return
            if c_stmt.name != self._cid(spec.name):
                self.collector.fail_name(
                    kind="alloc",
                    subject="scalar alloc name",
                    spec_name=self._cid(spec.name),
                    parsed_name=c_stmt.name,
                    line=line,
                )
            if c_stmt.dtype != spec.dtype.scalar:
                self.collector.fail_dtype(
                    kind="alloc",
                    subject=f"scalar alloc {spec.name!r}",
                    spec_dtype=spec.dtype.scalar,
                    parsed_dtype=c_stmt.dtype,
                    line=line,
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
                self.collector.fail_stmt_kind(
                    kind="statement_mismatch",
                    context=context,
                    expected=f"const let {spec.name!r}",
                    actual=c_stmt,
                    line=line,
                )
                return
            if c_stmt.name != self._cid(spec.name):
                self.collector.fail_name(
                    kind="let",
                    subject="let name",
                    spec_name=self._cid(spec.name),
                    parsed_name=c_stmt.name,
                    line=line,
                )
            if c_stmt.dtype != spec.resolved_dtype.scalar:
                self.collector.fail_dtype(
                    kind="let",
                    subject=f"let {spec.name!r}",
                    spec_dtype=spec.resolved_dtype.scalar,
                    parsed_dtype=c_stmt.dtype,
                    line=line,
                )
            self._check_expr(
                spec.value, c_stmt.value, label=f"let {spec.name!r}", line=line
            )
            return

        if isinstance(spec, LIRStore):
            if not isinstance(c_stmt, CStore):
                self.collector.fail_stmt_kind(
                    kind="statement_mismatch",
                    context=context,
                    expected=f"store to {spec.buffer!r}",
                    actual=c_stmt,
                    line=line,
                )
                return
            if c_stmt.buffer != self._cid(spec.buffer):
                self.collector.fail_name(
                    kind="store_target",
                    subject="store target",
                    spec_name=self._cid(spec.buffer),
                    parsed_name=c_stmt.buffer,
                    line=line,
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
                self.collector.fail_stmt_kind(
                    kind="statement_mismatch",
                    context=context,
                    expected=f"atomic_{spec.op} on {spec.buffer!r}",
                    actual=c_stmt,
                    line=line,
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
                self.collector.fail_stmt_kind(
                    kind="loop_nest",
                    context=context,
                    expected=f"loop over {spec.var!r}",
                    actual=c_stmt,
                    line=line,
                )
                return
            if c_stmt.var != self._cid(spec.var):
                self.collector.fail_name(
                    kind="loop_nest",
                    subject="loop variable",
                    spec_name=self._cid(spec.var),
                    parsed_name=c_stmt.var,
                    line=c_stmt.line,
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
                self.collector.fail_stmt_kind(
                    kind="guard",
                    context=context,
                    expected="if-guard",
                    actual=c_stmt,
                    line=line,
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
                self.collector.fail_stmt_kind(
                    kind="barrier",
                    context=context,
                    expected=f"barrier({spec.scope.value})",
                    actual=c_stmt,
                    line=line,
                )
                return
            if c_stmt.scope != spec.scope.value:
                self.collector.fail_name(
                    kind="barrier",
                    subject="barrier scope",
                    spec_name=spec.scope.value,
                    parsed_name=c_stmt.scope,
                    line=c_stmt.line,
                )
            return

        self._fail(
            "unsupported_spec_stmt",
            f"unsupported LIR statement {type(spec).__name__} in {context}",
            line,
        )
