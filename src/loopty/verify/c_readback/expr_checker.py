# SPDX-License-Identifier: MIT
"""Structural LIR-to-C99 expression and index-expression matcher."""

from __future__ import annotations

from collections.abc import Sequence

from loopty.ir.lir import (
    LIRBinary,
    LIRCall,
    LIRCast,
    LIRConst,
    LIRExpr,
    LIRKernel,
    LIRLoad,
    LIRSelect,
    LIRType,
    LIRUnary,
    LIRVar,
)

from .analysis import (
    _c_to_int_poly,
    _has_narrow_int_subexpr,
    _lir_to_int_poly,
    _remap_poly,
)
from .canonicalize import (
    canonicalize_call_name,
    extract_numeric_literal,
    is_narrow_select_promotion,
    is_unsigned_abs_identity,
    match_call_as_binary,
    match_legacy_float_floordiv,
    match_negative_const_addition,
    match_special_float_const,
    normalize_call_arg,
    normalize_helper_binary_args,
    unwrap_helper_binary_result_cast,
    unwrap_narrow_binary_wrap,
    unwrap_narrow_unary_wrap,
)
from .reporting import MismatchCollector
from .types import (
    _FLOAT_SCALARS,
    _INT_WIDTHS,
    CBinary,
    CCall,
    CCast,
    CConst,
    CExpr,
    CKernel,
    CLoad,
    CSelect,
    CUnary,
    CVar,
)


class _LIRExprCheckerBase:
    """Shared checker state and structural LIR <-> parsed-C expression matcher."""

    def __init__(self, spec: LIRKernel, parsed: CKernel) -> None:
        from loopty.ir.lir._c_ident import build_lir_c_ident_map

        self.spec = spec
        self.parsed = parsed
        self.collector = MismatchCollector()
        self.mismatches: list[str] = self.collector.messages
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
        self.collector.add(kind, msg, line)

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

    @staticmethod
    def _buffer_total_size(shape: Sequence[LIRExpr]) -> LIRExpr:
        acc = shape[0]
        for dim in shape[1:]:
            acc = LIRBinary("*", acc, dim, LIRType.i64())
        return acc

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

        sp_poly = _remap_poly(_lir_to_int_poly(spec), self.c_names)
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
        self, spec: LIRExpr, parsed: CExpr, *, label: str, line: int | None
    ) -> None:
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
                self.collector.fail_dtype(
                    kind="type",
                    subject=f"{label}: variable {spec.name!r}",
                    spec_dtype=spec.dtype.scalar,
                    parsed_dtype=parsed.dtype,
                    line=line,
                )
            return

        if isinstance(spec, LIRLoad):
            self._check_load(spec, parsed, label=label, line=line)
            return

        if isinstance(spec, LIRUnary):
            eff_parsed, narrow_wrapped = unwrap_narrow_unary_wrap(spec, parsed)
            if not isinstance(eff_parsed, CUnary) or eff_parsed.op != spec.op:
                self._fail(
                    "operator",
                    f"{label}: expected unary {spec.op!r}, got {parsed!r}",
                    line,
                )
                return
            if not narrow_wrapped and eff_parsed.dtype != spec.dtype.scalar:
                self.collector.fail_dtype(
                    kind="type",
                    subject=f"{label}: unary {spec.op!r}",
                    spec_dtype=spec.dtype.scalar,
                    parsed_dtype=eff_parsed.dtype,
                    line=line,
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
            if not is_narrow_select_promotion(spec, parsed) and (
                parsed.dtype != spec.dtype.scalar
            ):
                self.collector.fail_dtype(
                    kind="type",
                    subject=f"{label}: select",
                    spec_dtype=spec.dtype.scalar,
                    parsed_dtype=parsed.dtype,
                    line=line,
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
            self._check_call(spec, parsed, label=label, line=line)
            return

        self._fail(
            "unsupported_spec_expr",
            f"{label}: unsupported LIRExpr {type(spec).__name__}",
            line,
        )

    def _check_load(
        self, spec: LIRLoad, parsed: CExpr, *, label: str, line: int | None
    ) -> None:
        expect_buf = self._cid(spec.buffer)
        if not spec.indices:
            if not isinstance(parsed, CVar) or parsed.name != expect_buf:
                self._fail(
                    "expression",
                    f"{label}: expected scalar load {expect_buf!r}, got {parsed!r}",
                    line,
                )
                return
            if parsed.dtype != spec.dtype.scalar:
                self.collector.fail_dtype(
                    kind="type",
                    subject=f"{label}: scalar load {spec.buffer!r}",
                    spec_dtype=spec.dtype.scalar,
                    parsed_dtype=parsed.dtype,
                    line=line,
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
            self.collector.fail_name(
                kind="read_buffer",
                subject=f"{label}: load buffer",
                spec_name=expect_buf,
                parsed_name=parsed.buffer,
                line=line,
            )
        if parsed.dtype != spec.dtype.scalar:
            self.collector.fail_dtype(
                kind="type",
                subject=f"{label}: load from {spec.buffer!r}",
                spec_dtype=spec.dtype.scalar,
                parsed_dtype=parsed.dtype,
                line=line,
            )
        expected_idx = self._linear_index_expr(spec.buffer, spec.indices)
        self._check_index_expr(
            expected_idx,
            parsed.index,
            kind="subscript",
            label=f"{label} subscript on {spec.buffer!r}",
            line=line,
        )

    def _check_call(
        self, spec: LIRCall, parsed: CExpr, *, label: str, line: int | None
    ) -> None:
        if is_unsigned_abs_identity(spec, parsed):
            self._check_expr(spec.args[0], parsed, label=f"{label} arg[0]", line=line)
            return
        bin_match = match_call_as_binary(spec, parsed)
        if bin_match is not None:
            parsed_dtype, c_left, c_right = bin_match
            if parsed_dtype != spec.dtype.scalar:
                self.collector.fail_dtype(
                    kind="type",
                    subject=f"{label}: call {spec.func!r}",
                    spec_dtype=spec.dtype.scalar,
                    parsed_dtype=parsed_dtype,
                    line=line,
                )
            self._check_expr(spec.args[0], c_left, label=f"{label} arg[0]", line=line)
            self._check_expr(spec.args[1], c_right, label=f"{label} arg[1]", line=line)
            return
        if not isinstance(parsed, CCall):
            self._fail(
                "call",
                f"{label}: expected call to {spec.func!r}, got {parsed!r}",
                line,
            )
            return
        canon_spec = canonicalize_call_name(spec.func)
        if parsed.func != canon_spec:
            self.collector.fail_name(
                kind="call",
                subject=f"{label}: call function",
                spec_name=canon_spec,
                parsed_name=parsed.func,
                line=line,
            )
        if parsed.dtype != spec.dtype.scalar:
            self.collector.fail_dtype(
                kind="type",
                subject=f"{label}: call {canon_spec!r}",
                spec_dtype=spec.dtype.scalar,
                parsed_dtype=parsed.dtype,
                line=line,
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
            ca_norm = normalize_call_arg(canon_spec, sa, ca)
            self._check_expr(sa, ca_norm, label=f"{label} arg[{k}]", line=line)

    def _check_const(
        self, spec: LIRConst, parsed: CExpr, *, label: str, line: int | None
    ) -> None:
        sc = spec.dtype.scalar
        val = spec.value
        if sc in _FLOAT_SCALARS and isinstance(val, (int, float)):
            fv = float(val)
            special = match_special_float_const(sc, fv, parsed)
            if special is not None:
                if not special:
                    expected = "NaN" if fv != fv else f"{fv}"
                    self._fail(
                        "literal",
                        f"{label}: expected {sc} {expected}, got {parsed!r}",
                        line,
                    )
                return

        extracted = extract_numeric_literal(sc, parsed)
        if extracted is None:
            self._fail(
                "literal",
                f"{label}: expected literal {val!r} ({sc}), got {parsed!r}",
                line,
            )
            return
        p_val, p_ty = extracted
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
        self, spec: LIRBinary, parsed: CExpr, *, label: str, line: int | None
    ) -> None:
        if spec.op == "//" and spec.dtype.is_float:
            legacy = match_legacy_float_floordiv(spec, parsed)
            if legacy is not None:
                self._check_expr(spec.left, legacy[0], label=f"{label} lhs", line=line)
                self._check_expr(spec.right, legacy[1], label=f"{label} rhs", line=line)
                return
            if not (isinstance(parsed, CBinary) and parsed.op == "//"):
                self._fail(
                    "operator",
                    f"{label}: expected float floor division, got {parsed!r}",
                    line,
                )
                return

        eff_parsed, narrow_wrap = unwrap_narrow_binary_wrap(spec, parsed)
        helper_wrap = False
        if not narrow_wrap:
            eff_parsed, helper_wrap = unwrap_helper_binary_result_cast(spec, parsed)

        neg_const = match_negative_const_addition(
            spec, eff_parsed, narrow_wrap=narrow_wrap
        )
        if neg_const is not None:
            assert isinstance(eff_parsed, CBinary)
            self._check_expr(
                spec.left, eff_parsed.left, label=f"{label} lhs", line=line
            )
            self._check_const(
                neg_const, eff_parsed.right, label=f"{label} rhs", line=line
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
            self.collector.fail_name(
                kind="operator",
                subject=f"{label}: binary operator",
                spec_name=spec.op,
                parsed_name=eff_parsed.op,
                line=line,
            )
            return
        if not (narrow_wrap or helper_wrap) and eff_parsed.dtype != spec.dtype.scalar:
            self.collector.fail_dtype(
                kind="type",
                subject=f"{label}: binary {spec.op!r}",
                spec_dtype=spec.dtype.scalar,
                parsed_dtype=eff_parsed.dtype,
                line=line,
            )

        c_left, c_right = normalize_helper_binary_args(
            spec, eff_parsed.left, eff_parsed.right
        )
        self._check_expr(spec.left, c_left, label=f"{label} lhs", line=line)
        self._check_expr(spec.right, c_right, label=f"{label} rhs", line=line)
