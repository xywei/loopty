# SPDX-License-Identifier: MIT
"""Declarative canonicalization and normalization rules for C99 readback.

Every rule in this module is a pure, independently testable predicate or
rewriter with an explicit **Soundness invariant** justifying why the normalized
C99 form preserves the exact semantics of the LIR specification. No rule here
silently drops a semantic check, weakens integer-width enforcement, or commutes
floating-point operations.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from loopty.ir.lir import (
    LIRBinary,
    LIRCall,
    LIRConst,
    LIRExpr,
    LIRFor,
    LIRIf,
    LIRSelect,
    LIRStmt,
    LIRUnary,
)

from .analysis import (
    _c_to_int_poly,
    _lir_to_int_poly,
    _Poly,
    _poly_add_const,
    _poly_sub,
    _poly_vars,
    _remap_poly,
)
from .types import (
    CBinary,
    CCall,
    CCast,
    CConst,
    CExpr,
    CIf,
    CLoop,
    CSelect,
    CStmt,
    CUnary,
)

#: Sub-``int`` integer scalars subject to C99 default integer promotion to ``i32``.
NARROW_INT_SCALARS: frozenset[str] = frozenset({"i8", "i16", "u8", "u16"})

#: Integer scalars narrower than 64 bits that call 64-bit canonical helpers.
SUB64_INT_SCALARS: frozenset[str] = frozenset({"i8", "i16", "i32", "u8", "u16", "u32"})

#: Unsigned integer scalars.
UNSIGNED_INT_SCALARS: frozenset[str] = frozenset({"u8", "u16", "u32", "u64"})

#: Signed integer scalars.
SIGNED_INT_SCALARS: frozenset[str] = frozenset({"i8", "i16", "i32", "i64"})

#: LIR binary operators promoted to ``i32`` in C99 when applied to narrow ints.
NARROW_PROMOTED_BINARY_OPS: frozenset[str] = frozenset({"+", "-", "*", "&", "|", "^"})

#: LIR binary operators lowered via 64-bit canonical ``loopty_*`` helpers.
HELPER_WIDE_BINARY_OPS: frozenset[str] = frozenset({"//", "%", "min", "max"})

#: 2-argument ``LIRCall`` functions that emit the same C99 call as ``CBinary``.
CALL_TO_BINARY_OP: dict[str, str] = {
    "fmin": "min",
    "min": "min",
    "fmax": "max",
    "max": "max",
    "pow": "pow",
}

#: Canonical math/bit intrinsic aliases between LIR and parsed C99 calls.
CALL_NAME_ALIASES: dict[str, str] = {
    "fabs": "abs",
    "popcount32": "popcount",
    "popcount64": "popcount",
    "clz32": "clz",
    "clz64": "clz",
}


# ---------------------------------------------------------------------------
# Rule Group 1: Provably Redundant Loop-Emptiness Guard Unwrapping
# ---------------------------------------------------------------------------


def lir_strict_pos_conjuncts(
    expr: LIRExpr,
    c_names: Mapping[str, str] | None = None,
) -> list[_Poly] | None:
    """Decompose ``expr`` into polynomials ``P`` representing ``AND(P >= 1)``.

    Soundness invariant:
        Returns ``None`` unless ``expr`` is purely a conjunction of integer
        comparisons ``A >= B`` (``A - B + 1 >= 1``), ``A > B`` (``A - B >= 1``),
        ``A <= B`` (``B - A + 1 >= 1``), or ``A < B`` (``B - A >= 1``) over
        exact integer polynomials. Any non-polynomial or disjunctive guard
        refuses decomposition (returns ``None``).
    """
    if isinstance(expr, LIRBinary):
        if expr.op == "&&":
            lhs = lir_strict_pos_conjuncts(expr.left, c_names)
            rhs = lir_strict_pos_conjuncts(expr.right, c_names)
            if lhs is None or rhs is None:
                return None
            return [*lhs, *rhs]
        if expr.op in (">=", ">", "<=", "<"):
            lp = _remap_poly(_lir_to_int_poly(expr.left), c_names)
            rp = _remap_poly(_lir_to_int_poly(expr.right), c_names)
            if lp is None or rp is None:
                return None
            if expr.op == ">=":
                return [_poly_add_const(_poly_sub(lp, rp), 1)]
            if expr.op == ">":
                return [_poly_sub(lp, rp)]
            if expr.op == "<=":
                return [_poly_add_const(_poly_sub(rp, lp), 1)]
            return [_poly_sub(rp, lp)]
    return None


def c_strict_pos_conjuncts(expr: CExpr) -> list[_Poly] | None:
    """Decompose parsed C ``expr`` into polynomials ``P`` for ``AND(P >= 1)``.

    Soundness invariant:
        Exact C-AST mirror of :func:`lir_strict_pos_conjuncts`; rejects any
        non-polynomial, floating-point, or disjunctive condition.
    """
    if isinstance(expr, CBinary):
        if expr.op == "&&":
            lhs = c_strict_pos_conjuncts(expr.left)
            rhs = c_strict_pos_conjuncts(expr.right)
            if lhs is None or rhs is None:
                return None
            return [*lhs, *rhs]
        if expr.op in (">=", ">", "<=", "<"):
            lp = _c_to_int_poly(expr.left)
            rp = _c_to_int_poly(expr.right)
            if lp is None or rp is None:
                return None
            if expr.op == ">=":
                return [_poly_add_const(_poly_sub(lp, rp), 1)]
            if expr.op == ">":
                return [_poly_sub(lp, rp)]
            if expr.op == "<=":
                return [_poly_add_const(_poly_sub(rp, lp), 1)]
            return [_poly_sub(rp, lp)]
    return None


def lir_pure_loop_nest_ranges(
    stmts: Sequence[LIRStmt],
    c_names: Mapping[str, str] | None = None,
) -> list[_Poly]:
    """Return invariant ``(stop - start)`` polynomials of a pure LIR loop nest.

    Soundness invariant:
        Walks ONLY single-statement chains of ascending positive-constant-step
        ``LIRFor`` loops and ``else``-free ``LIRIf`` wrappers. Stops at any
        other statement, non-positive/non-constant step, or multi-statement
        block, and excludes any loop range referencing an enclosing loop
        variable. Hence if any returned polynomial ``P <= 0``, its loop executes
        zero iterations and the entire chain executes zero side effects.
    """
    ranges: list[_Poly] = []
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
            sp = _remap_poly(_lir_to_int_poly(st.start), c_names)
            ep = _remap_poly(_lir_to_int_poly(st.stop), c_names)
            if sp is not None and ep is not None:
                diff = _poly_sub(ep, sp)
                if _poly_vars(diff).isdisjoint(outer_vars):
                    ranges.append(diff)
            var_name = c_names.get(st.var, st.var) if c_names else st.var
            outer_vars.add(var_name)
            cur = st.body
        elif isinstance(st, LIRIf) and not st.else_body:
            cur = st.then_body
        else:
            break
    return ranges


def c_pure_loop_nest_ranges(stmts: Sequence[CStmt]) -> list[_Poly]:
    """Return invariant ``(stop - start)`` polynomials of a pure C loop nest.

    Soundness invariant:
        Exact C-AST mirror of :func:`lir_pure_loop_nest_ranges`, normalizing
        inclusive ``<=`` bounds via ``stop_exclusive = stop + 1``.
    """
    ranges: list[_Poly] = []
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
                    ep = _poly_add_const(ep, 1)
                diff = _poly_sub(ep, sp)
                if _poly_vars(diff).isdisjoint(outer_vars):
                    ranges.append(diff)
            outer_vars.add(st.var)
            cur = st.body
        elif isinstance(st, CIf) and not st.else_body:
            cur = st.then_body
        else:
            break
    return ranges


def is_redundant_lir_guard(
    stmt: LIRStmt,
    c_names: Mapping[str, str] | None = None,
) -> bool:
    """Return ``True`` iff ``stmt`` is a provably redundant LIR emptiness guard.

    Soundness invariant:
        An ``else``-free ``if (AND_k (P_k >= 1)) { S }`` where every ``P_k`` is
        an invariant ``(stop - start)`` trip-count polynomial of a positive-step
        loop in pure loop nest ``S`` is semantically identical to ``S``.
    """
    if not isinstance(stmt, LIRIf) or stmt.else_body:
        return False
    conj = lir_strict_pos_conjuncts(stmt.cond, c_names)
    if not conj:
        return False
    ranges = lir_pure_loop_nest_ranges(stmt.then_body, c_names)
    return bool(ranges) and all(p in ranges for p in conj)


def is_redundant_c_guard(stmt: CStmt) -> bool:
    """Return ``True`` iff ``stmt`` is a provably redundant C emptiness guard.

    Soundness invariant:
        Exact C-AST mirror of :func:`is_redundant_lir_guard`.
    """
    if not isinstance(stmt, CIf) or stmt.else_body:
        return False
    conj = c_strict_pos_conjuncts(stmt.cond)
    if not conj:
        return False
    ranges = c_pure_loop_nest_ranges(stmt.then_body)
    return bool(ranges) and all(p in ranges for p in conj)


def unwrap_redundant_guard_step(
    spec_stmt: LIRStmt,
    c_stmt: CStmt,
    c_names: Mapping[str, str] | None = None,
) -> tuple[list[LIRStmt] | None, list[CStmt] | None]:
    """Unwrap mismatched provably redundant loop-emptiness guards.

    Returns ``(new_spec_stmts, new_c_stmts)`` where a non-``None`` entry
    replaces that side's current statement with its ``then_body``.

    Soundness invariant:
        Only unwraps guards proved redundant by :func:`is_redundant_lir_guard` /
        :func:`is_redundant_c_guard`, and ONLY when the two sides disagree on
        guard presence or guard conjuncts (for example ISL's hoisted
        ``if (nrows >= 1 && ncols >= 1)`` vs Loopy's inner
        ``if (-1 + ncols >= 0)``). Matching guards remain intact so exact
        guard-condition checking still runs.
    """
    if not isinstance(c_stmt, CIf) and is_redundant_lir_guard(spec_stmt, c_names):
        assert isinstance(spec_stmt, LIRIf)
        return list(spec_stmt.then_body), None
    if not isinstance(spec_stmt, LIRIf) and is_redundant_c_guard(c_stmt):
        assert isinstance(c_stmt, CIf)
        return None, list(c_stmt.then_body)
    if (
        isinstance(spec_stmt, LIRIf)
        and isinstance(c_stmt, CIf)
        and is_redundant_lir_guard(spec_stmt, c_names)
        and is_redundant_c_guard(c_stmt)
    ):
        s_conj = lir_strict_pos_conjuncts(spec_stmt.cond, c_names)
        c_conj = c_strict_pos_conjuncts(c_stmt.cond)
        if s_conj != c_conj:
            return list(spec_stmt.then_body), list(c_stmt.then_body)
    return None, None


# ---------------------------------------------------------------------------
# Rule Group 2: C99 Narrow-Integer Promotion Rules (i8 / u8 / i16 / u16)
# ---------------------------------------------------------------------------


def unwrap_narrow_unary_wrap(spec: LIRUnary, parsed: CExpr) -> tuple[CExpr, bool]:
    """Unwrap ``(T)(op x)`` emitted to counter C99 ``i32`` promotion on narrow ints.

    Soundness invariant:
        C99 promotes ``i8``/``u8``/``i16``/``u16`` operands of unary ``-`` and
        ``~`` to ``int`` (``i32``). The outer ``CCast`` back to ``spec.dtype``
        restores exact ``T`` bit-width semantics. Unwrapping is sound iff
        ``spec.dtype`` is narrow, ``spec.op in ("-", "~")``, the outer cast
        matches ``spec.dtype`` exactly, and the inner ``CUnary`` has promoted
        type ``"i32"``.
    """
    if (
        spec.dtype.scalar in NARROW_INT_SCALARS
        and spec.op in ("-", "~")
        and isinstance(parsed, CCast)
        and parsed.dtype == spec.dtype.scalar
        and isinstance(parsed.expr, CUnary)
        and parsed.expr.dtype == "i32"
    ):
        return parsed.expr, True
    return parsed, False


def unwrap_narrow_binary_wrap(spec: LIRBinary, parsed: CExpr) -> tuple[CExpr, bool]:
    """Unwrap ``(T)(a op b)`` emitted to counter C99 ``i32`` promotion on narrow ints.

    Soundness invariant:
        C99 usual arithmetic conversions promote narrow integer operands
        (``i8``/``u8``/``i16``/``u16``) of ``+``, ``-``, ``*``, ``&``, ``|``,
        ``^`` to ``i32``. The outer ``(T)(...)`` cast enforces exact ``T``
        modulo-``2^w`` wraparound. Unwrapping is sound iff ``spec.dtype`` is
        narrow, ``spec.op`` is in :data:`NARROW_PROMOTED_BINARY_OPS`, the outer
        cast matches ``spec.dtype`` exactly, and the inner ``CBinary`` has
        promoted type ``"i32"``.
    """
    if (
        spec.dtype.scalar in NARROW_INT_SCALARS
        and spec.op in NARROW_PROMOTED_BINARY_OPS
        and isinstance(parsed, CCast)
        and parsed.dtype == spec.dtype.scalar
        and isinstance(parsed.expr, CBinary)
        and parsed.expr.dtype == "i32"
    ):
        return parsed.expr, True
    return parsed, False


def is_narrow_select_promotion(spec: LIRSelect, parsed: CSelect) -> bool:
    """Return ``True`` iff ``parsed`` is C99's ``i32`` promotion of a narrow ternary.

    Soundness invariant:
        In C99, ``cond ? a : b`` where both ``a`` and ``b`` have type
        ``T in {i8, u8, i16, u16}`` has usual-arithmetic-conversion type
        ``i32`` without altering the runtime values of ``a`` or ``b``. Accepted
        iff BOTH parsed arms carry the exact narrow type ``spec.dtype`` (and
        both arms are still recursively verified against ``spec``).
    """
    sc = spec.dtype.scalar
    return (
        sc in NARROW_INT_SCALARS
        and parsed.dtype == "i32"
        and parsed.then_expr.dtype == sc
        and parsed.else_expr.dtype == sc
    )


def unwrap_narrow_const_cast(spec_scalar: str, parsed: CExpr) -> tuple[CExpr, bool]:
    """Unwrap ``(T)(lit)`` emitted for narrow integer literals (e.g. ``(uint8_t)7U``).

    Soundness invariant:
        C99 has no 8-bit or 16-bit integer literal suffixes, so narrow constants
        must be cast explicitly. Accepted iff ``spec_scalar`` is narrow and the
        cast target equals ``spec_scalar`` exactly.
    """
    if (
        spec_scalar in NARROW_INT_SCALARS
        and isinstance(parsed, CCast)
        and parsed.dtype == spec_scalar
    ):
        return parsed.expr, True
    return parsed, False


# ---------------------------------------------------------------------------
# Rule Group 3: Helper Width-Extension & Argument-Cast Rules
# ---------------------------------------------------------------------------


def _unwrap_exact_cast(expr: CExpr, expected_inner: str, cast_ty: str) -> CExpr:
    """Strip ``(cast_ty)(inner)`` ONLY when types match ``expected_inner``/``cast_ty``.

    Soundness invariant:
        Never strips a cast whose target differs from ``cast_ty`` or whose
        operand differs from ``expected_inner``, preventing any narrowing or
        type-confused cast from being ignored.
    """
    if (
        isinstance(expr, CCast)
        and expr.dtype == cast_ty
        and expr.expr.dtype == expected_inner
    ):
        return expr.expr
    return expr


def unwrap_helper_binary_result_cast(
    spec: LIRBinary, parsed: CExpr
) -> tuple[CExpr, bool]:
    """Unwrap ``(T)(loopty_helper(...))`` for sub-64-bit integer helpers.

    Soundness invariant:
        Canonical 64-bit helpers (``loopty_floordiv_{i64,u64}``,
        ``loopty_mod_{i64,u64}``, ``loopty_min_{i64,u64}``,
        ``loopty_max_{i64,u64}``) compute exact mathematical results on widened
        operands of matching signedness (``i64`` for signed, ``u64`` for
        unsigned), and the outer ``(T)(...)`` cast restores the exact narrow
        result type ``T``. Signedness mismatch (e.g. ``u32`` calling ``i64``
        helper) is strictly refused.
    """
    wide_ty = "i64" if spec.dtype.is_signed else "u64"
    if (
        spec.op in HELPER_WIDE_BINARY_OPS
        and spec.dtype.scalar in SUB64_INT_SCALARS
        and isinstance(parsed, CCast)
        and parsed.dtype == spec.dtype.scalar
        and isinstance(parsed.expr, CBinary)
        and parsed.expr.dtype == wide_ty
    ):
        return parsed.expr, True
    return parsed, False


def normalize_helper_binary_args(
    spec: LIRBinary, c_left: CExpr, c_right: CExpr
) -> tuple[CExpr, CExpr]:
    """Unwrap exact ABI argument casts emitted at canonical helper / ``pow`` calls.

    Soundness invariant:
        Uses :func:`_unwrap_exact_cast` so ONLY exact non-narrowing or identity
        casts matching the declared helper signature (``i64``/``u64`` for
        ``//``/``%``/``min``/``max``, ``(T)`` + ``(u64)`` for ``<<``/``>>``,
        ``(f64)`` for ``pow``) are removed.
    """
    if spec.op in HELPER_WIDE_BINARY_OPS and spec.dtype.is_int:
        wide_ty = "i64" if spec.dtype.is_signed else "u64"
        return (
            _unwrap_exact_cast(c_left, spec.left.dtype.scalar, wide_ty),
            _unwrap_exact_cast(c_right, spec.right.dtype.scalar, wide_ty),
        )
    if spec.op in ("<<", ">>") and spec.dtype.is_int:
        return (
            _unwrap_exact_cast(c_left, spec.left.dtype.scalar, spec.dtype.scalar),
            _unwrap_exact_cast(c_right, spec.right.dtype.scalar, "u64"),
        )
    if spec.op == "pow" and spec.dtype.scalar == "f64":
        return (
            _unwrap_exact_cast(c_left, spec.left.dtype.scalar, "f64"),
            _unwrap_exact_cast(c_right, spec.right.dtype.scalar, "f64"),
        )
    return c_left, c_right


def normalize_call_arg(canon_func: str, spec_arg: LIRExpr, c_arg: CExpr) -> CExpr:
    """Unwrap exact ABI argument casts emitted for canonical helper calls.

    Soundness invariant:
        - Signed ``abs``: strips only an exact identity cast ``(T)(x: T)``.
        - ``popcount`` / ``clz`` on integer args: strips only unsigned width-
          adaptation casts ``(u8|u16|u32|u64)(...)`` emitted when passing an
          integer value to ``loopty_popcount_u{32,64}`` or ``loopty_clz_u*``.
    """
    if canon_func == "abs" and spec_arg.dtype.scalar in SIGNED_INT_SCALARS:
        return _unwrap_exact_cast(c_arg, spec_arg.dtype.scalar, spec_arg.dtype.scalar)
    if canon_func in ("popcount", "clz") and spec_arg.dtype.is_int:
        while isinstance(c_arg, CCast) and c_arg.dtype in UNSIGNED_INT_SCALARS:
            c_arg = c_arg.expr
    return c_arg


# ---------------------------------------------------------------------------
# Rule Group 4: Operator, Intrinsic, and Literal Canonicalization
# ---------------------------------------------------------------------------


def canonicalize_call_name(func: str) -> str:
    """Map LIR math/bit intrinsic spellings to canonical readback call names."""
    return CALL_NAME_ALIASES.get(func, func)


def is_unsigned_abs_identity(spec: LIRCall, parsed: CExpr) -> bool:
    """Return ``True`` iff ``spec`` is ``abs(u)`` on an unsigned integer scalar.

    Soundness invariant:
        Every unsigned integer satisfies ``u >= 0``, so ``abs(u) == u`` is an
        exact identity for all bit patterns.
    """
    return (
        spec.func == "abs"
        and len(spec.args) == 1
        and spec.dtype.scalar in UNSIGNED_INT_SCALARS
        and not isinstance(parsed, CCall)
    )


def match_call_as_binary(
    spec: LIRCall, parsed: CExpr
) -> tuple[str, CExpr, CExpr] | None:
    """Match 2-arg ``LIRCall`` (``fmin``/``fmax``/``pow``) to parsed ``CBinary``.

    Returns ``(parsed_dtype, c_left, c_right)`` or ``None`` if not applicable.

    Soundness invariant:
        ``LIRCall("fmin"/"fmax"/"pow", (a, b))`` emits the identical C99 math
        call (``fmin``/``fmax``/``pow``) that the parser lowers to ``CBinary``;
        both operands remain strictly type- and structure-checked (with only
        exact ``f64`` casts unwrapped for ``pow``).
    """
    target_op = CALL_TO_BINARY_OP.get(spec.func)
    if (
        target_op is None
        or len(spec.args) != 2
        or not isinstance(parsed, CBinary)
        or parsed.op != target_op
    ):
        return None
    c_left = parsed.left
    c_right = parsed.right
    if spec.func == "pow" and spec.dtype.scalar == "f64":
        c_left = _unwrap_exact_cast(c_left, spec.args[0].dtype.scalar, "f64")
        c_right = _unwrap_exact_cast(c_right, spec.args[1].dtype.scalar, "f64")
    return parsed.dtype, c_left, c_right


def match_legacy_float_floordiv(
    spec: LIRBinary, parsed: CExpr
) -> tuple[CExpr, CExpr] | None:
    """Match legacy ``floor(a / b)`` for floating-point ``LIRBinary('//', a, b)``.

    Soundness invariant:
        Accepts ``floor(a / b)`` ONLY when ``spec.op == "//"``, ``spec.dtype``
        is floating-point, the call is ``floor`` with exact matching float
        dtype, and its single argument is ``CBinary("/", a, b)``.
    """
    if (
        spec.op == "//"
        and spec.dtype.is_float
        and isinstance(parsed, CCall)
        and parsed.func == "floor"
        and parsed.dtype == spec.dtype.scalar
        and len(parsed.args) == 1
        and isinstance(parsed.args[0], CBinary)
        and parsed.args[0].op == "/"
    ):
        div = parsed.args[0]
        return div.left, div.right
    return None


def match_negative_const_addition(
    spec: LIRBinary,
    eff_parsed: CExpr,
    *,
    narrow_wrap: bool,
) -> LIRConst | None:
    """Match ``x + (-k)`` emitted as ``x - k`` and return positive ``LIRConst(k)``.

    Soundness invariant:
        For any non-boolean negative numeric literal ``-k`` where ``+k`` is
        representable in ``spec.right.dtype``, ``x + (-k) == x - k`` holds
        identically in two's-complement integer arithmetic and IEEE-754
        floating-point arithmetic. Matched ONLY when ``eff_parsed`` is
        ``CBinary("-", ...)`` with matching dtype (or verified ``narrow_wrap``).
    """
    if (
        spec.op == "+"
        and isinstance(spec.right, LIRConst)
        and isinstance(spec.right.value, (int, float))
        and not isinstance(spec.right.value, bool)
        and spec.right.value < 0
        and isinstance(eff_parsed, CBinary)
        and eff_parsed.op == "-"
        and (narrow_wrap or eff_parsed.dtype == spec.dtype.scalar)
    ):
        return LIRConst(-spec.right.value, spec.right.dtype)
    return None


def match_special_float_const(
    spec_scalar: str, value: float, parsed: CExpr
) -> bool | None:
    """Verify special IEEE-754 ``NaN`` / ``+inf`` / ``-inf`` constants.

    Returns ``None`` if ``value`` is finite, ``True`` if ``parsed`` matches
    exactly (with optional matching same-type cast such as ``((double)NAN)`` or
    ``((double)-INFINITY)``), or ``False`` if ``parsed`` contradicts ``value``.

    Soundness invariant:
        Distinguishes ``+inf``, ``-inf``, and ``NaN`` strictly and requires the
        outer dtype to equal ``spec_scalar`` (preventing ``f32``/``f64``
        precision confusion).
    """
    if not (math.isnan(value) or math.isinf(value)):
        return None
    p_inner = parsed
    p_dtype = parsed.dtype
    if isinstance(p_inner, CCast) and p_inner.dtype == spec_scalar:
        p_dtype = p_inner.dtype
        p_inner = p_inner.expr
    if math.isnan(value):
        return (
            p_dtype == spec_scalar
            and isinstance(p_inner, CConst)
            and isinstance(p_inner.value, float)
            and math.isnan(p_inner.value)
        )
    if value > 0:
        return (
            p_dtype == spec_scalar
            and isinstance(p_inner, CConst)
            and isinstance(p_inner.value, float)
            and math.isinf(p_inner.value)
            and p_inner.value > 0
        )
    return (
        p_dtype == spec_scalar
        and isinstance(p_inner, CUnary)
        and p_inner.op == "-"
        and isinstance(p_inner.operand, CConst)
        and isinstance(p_inner.operand.value, float)
        and math.isinf(p_inner.operand.value)
        and p_inner.operand.value > 0
    )


def extract_numeric_literal(
    spec_scalar: str, parsed: CExpr
) -> tuple[bool | int | float, str] | None:
    """Extract ``(value, scalar_dtype)`` from a parsed C literal expression.

    Handles narrow-integer cast wrappers (``(uint8_t)(7U)``) and unary-negated
    numeric literals (``-(CConst)``).

    Soundness invariant:
        Preserves exact literal dtype for all non-narrow types; for narrow types
        only accepts an explicit cast whose target equals ``spec_scalar``.
    """
    p_check, was_narrow_cast = unwrap_narrow_const_cast(spec_scalar, parsed)
    if isinstance(p_check, CConst):
        return p_check.value, (spec_scalar if was_narrow_cast else p_check.dtype)
    if (
        isinstance(p_check, CUnary)
        and p_check.op == "-"
        and isinstance(p_check.operand, CConst)
        and not isinstance(p_check.operand.value, bool)
    ):
        return (
            -p_check.operand.value,
            (spec_scalar if was_narrow_cast else p_check.operand.dtype),
        )
    return None
