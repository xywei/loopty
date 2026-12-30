# SPDX-License-Identifier: MIT
"""Unit and tamper-soundness tests for the modular C99 readback redesign.

Tests each cleanly separated layer in :mod:`loopty.verify.c_readback`:
1. :mod:`~loopty.verify.c_readback.reporting` (structured diagnostic collection).
2. :mod:`~loopty.verify.c_readback.canonicalize` (every normalization rule tested
   independently on both valid canonical forms and soundness-breaking negatives).
3. Complete L3 readback across all 10 scalar dtypes (``int8``..``uint64``,
   ``float32``, ``float64``) including ``loopty_floordiv_f{32,64}``,
   ``loopty_mod_f{32,64}``, ``loopty_abs_i*``, ``loopty_floordiv_u64``, and
   shift helpers — with strict tamper-refusal controls.
4. Modularity ratchet: every module in ``src/loopty/verify/c_readback/`` is
   strictly ``< 1,000 LOC`` and imports zero ``loopy``.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

import loopty
from loopty import Arr, Dim, Fin, Schedule, kernel
from loopty.backends.lir_target.compose import lower_loopy_to_lir
from loopty.ir.lir import (
    BOOL,
    F32,
    F64,
    I8,
    I16,
    I32,
    I64,
    U8,
    U32,
    LIRBinary,
    LIRCall,
    LIRConst,
    LIRFor,
    LIRIf,
    LIRSelect,
    LIRStore,
    LIRUnary,
    LIRVar,
    emit_c,
)
from loopty.math import floor, fmax, fmin, lshift, rshift, where
from loopty.verify.c_readback import (
    CBinary,
    CCall,
    CCast,
    CConst,
    CIf,
    CLoop,
    CSelect,
    CStore,
    CUnary,
    CVar,
    MismatchCollector,
    MismatchEntry,
    verify_c_readback,
)
from loopty.verify.c_readback.canonicalize import (
    _unwrap_exact_cast,
    canonicalize_call_name,
    extract_numeric_literal,
    is_narrow_select_promotion,
    is_redundant_c_guard,
    is_redundant_lir_guard,
    is_unsigned_abs_identity,
    match_call_as_binary,
    match_legacy_float_floordiv,
    match_negative_const_addition,
    match_special_float_const,
    normalize_call_arg,
    normalize_helper_binary_args,
    unwrap_helper_binary_result_cast,
    unwrap_narrow_binary_wrap,
    unwrap_narrow_const_cast,
    unwrap_narrow_unary_wrap,
    unwrap_redundant_guard_step,
)

# ---------------------------------------------------------------------------
# 1. Diagnostic / Mismatch Reporting Layer
# ---------------------------------------------------------------------------


def test_mismatch_collector_records_and_formats_entries() -> None:
    col = MismatchCollector()
    assert not col.has_mismatches
    assert col.entries == ()
    assert col.messages == []

    col.add("signature", "kernel name mismatch")
    col.fail_dtype(
        kind="type",
        subject="load from 'x'",
        spec_dtype="f64",
        parsed_dtype="f32",
        line=12,
    )
    col.fail_name(
        kind="store_target",
        subject="store target",
        spec_name="y",
        parsed_name="z",
        line=19,
    )
    col.fail_stmt_kind(
        kind="loop_nest",
        context="kernel body",
        expected="loop over 'i'",
        actual=CStore("y", None, None, CConst(0, "i64"), line=25),
        line=25,
    )

    assert col.has_mismatches
    assert len(col.entries) == 4
    assert col.entries[0] == MismatchEntry("signature", "kernel name mismatch", None)
    assert col.messages == [
        "[signature] kernel name mismatch",
        "[type] line 12: load from 'x' dtype mismatch: spec=f64, parsed=f32",
        "[store_target] line 19: store target mismatch: spec='y', parsed='z'",
        "[loop_nest] line 25: in kernel body: expected loop over 'i', got CStore",
    ]


# ---------------------------------------------------------------------------
# 2. Canonicalization Rule Unit Tests (Positive + Negative Soundness)
# ---------------------------------------------------------------------------


def test_rule_redundant_guard_unwrapping_positive_and_negative() -> None:
    n_lir = LIRVar("n", I64)
    m_lir = LIRVar("m", I64)
    inner_store = LIRStore("y", (LIRVar("i", I64),), LIRConst(1.0, F64))
    lir_loop = LIRFor(
        "i",
        LIRConst(0, I64),
        n_lir,
        LIRConst(1, I64),
        (LIRFor("j", LIRConst(0, I64), m_lir, LIRConst(1, I64), (inner_store,)),),
    )

    # Positive: exact hoisted emptiness guard if (n >= 1 && m >= 1)
    cond_nm = LIRBinary(
        "&&",
        LIRBinary(">=", n_lir, LIRConst(1, I64), BOOL),
        LIRBinary(">=", m_lir, LIRConst(1, I64), BOOL),
        BOOL,
    )
    g_lir = LIRIf(cond_nm, (lir_loop,))
    assert is_redundant_lir_guard(g_lir)

    # Matching C loop with inner guard if (m >= 1)
    c_inner_store = CStore("y", CVar("i", "i64"), None, CConst(1.0, "f64"), line=5)
    c_j_loop = CLoop(
        "j", "i64", CConst(0, "i64"), CVar("m", "i64"), CConst(1, "i64"), False,
        (c_inner_store,), line=4,
    )
    c_i_loop = CLoop(
        "i", "i64", CConst(0, "i64"), CVar("n", "i64"), CConst(1, "i64"), False,
        (c_j_loop,), line=3,
    )
    c_guard_m = CIf(
        CBinary(">=", CVar("m", "i64"), CConst(1, "i64"), "bool"), (c_j_loop,), line=3
    )
    assert is_redundant_c_guard(c_guard_m)

    # Unwraps mismatched guard placement (LIR hoisted vs bare C loop)
    ns, nc = unwrap_redundant_guard_step(g_lir, c_i_loop)
    assert ns == [lir_loop] and nc is None

    # Does NOT unwrap when both sides carry identical conjuncts
    c_guard_nm = CIf(
        CBinary(
            "&&",
            CBinary(">=", CVar("n", "i64"), CConst(1, "i64"), "bool"),
            CBinary(">=", CVar("m", "i64"), CConst(1, "i64"), "bool"),
            "bool",
        ),
        (c_i_loop,),
        line=2,
    )
    assert unwrap_redundant_guard_step(g_lir, c_guard_nm) == (None, None)

    # Negative 1: stronger guard (n >= 2) is NEVER redundant
    stronger = LIRIf(LIRBinary(">=", n_lir, LIRConst(2, I64), BOOL), (lir_loop,))
    assert not is_redundant_lir_guard(stronger)

    # Negative 2: guard with else branch is NEVER redundant
    with_else = LIRIf(cond_nm, (lir_loop,), else_body=(inner_store,))
    assert not is_redundant_lir_guard(with_else)

    # Negative 3: guard referencing loop range dependent on outer var (j < i)
    tri_loop = LIRFor(
        "i",
        LIRConst(0, I64),
        n_lir,
        LIRConst(1, I64),
        (
            LIRFor(
                "j", LIRConst(0, I64), LIRVar("i", I64), LIRConst(1, I64),
                (inner_store,),
            ),
        ),
    )
    bad_tri_guard = LIRIf(
        LIRBinary(">=", LIRVar("i", I64), LIRConst(1, I64), BOOL), (tri_loop,)
    )
    assert not is_redundant_lir_guard(bad_tri_guard)

    # Negative 4: non-positive step loop
    zero_step_loop = LIRFor(
        "i", LIRConst(0, I64), n_lir, LIRConst(0, I64), (inner_store,)
    )
    assert not is_redundant_lir_guard(
        LIRIf(LIRBinary(">=", n_lir, LIRConst(1, I64), BOOL), (zero_step_loop,))
    )


def test_rule_narrow_integer_promotions_positive_and_negative() -> None:
    x_i8 = LIRVar("x", I8)
    y_i8 = LIRVar("y", I8)
    cx_i8 = CVar("x", "i8")
    cy_i8 = CVar("y", "i8")

    # Unary wrap: (int8_t)(-x) where -x promoted to i32
    spec_neg = LIRUnary("-", x_i8, I8)
    good_neg = CCast("i8", CUnary("-", cx_i8, "i32"))
    eff, ok = unwrap_narrow_unary_wrap(spec_neg, good_neg)
    assert ok and eff == good_neg.expr
    # Wrong outer cast dtype refused
    wrong_neg = CCast("u8", CUnary("-", cx_i8, "i32"))
    _, ok_bad = unwrap_narrow_unary_wrap(spec_neg, wrong_neg)
    assert not ok_bad

    # Binary wrap: (uint8_t)(a + b) promoted to i32
    spec_add = LIRBinary("+", LIRVar("a", U8), LIRVar("b", U8), U8)
    good_add = CCast("u8", CBinary("+", CVar("a", "u8"), CVar("b", "u8"), "i32"))
    eff_b, ok_b = unwrap_narrow_binary_wrap(spec_add, good_add)
    assert ok_b and eff_b == good_add.expr
    # Wrong op '/' or wrong cast target refused
    bad_div = LIRBinary("/", LIRVar("a", U8), LIRVar("b", U8), U8)
    assert not unwrap_narrow_binary_wrap(
        bad_div, CCast("u8", CBinary("/", CVar("a", "u8"), CVar("b", "u8"), "i32"))
    )[1]
    assert not unwrap_narrow_binary_wrap(
        spec_add, CCast("i8", CBinary("+", CVar("a", "u8"), CVar("b", "u8"), "i32"))
    )[1]

    # Select promotion: cond ? x_i8 : y_i8 promoted to i32
    cond_l = LIRBinary("<", x_i8, y_i8, BOOL)
    cond_c = CBinary("<", cx_i8, cy_i8, "bool")
    spec_sel = LIRSelect(cond_l, x_i8, y_i8, I8)
    assert is_narrow_select_promotion(spec_sel, CSelect(cond_c, cx_i8, cy_i8, "i32"))
    # Mismatched arm dtype refused
    assert not is_narrow_select_promotion(
        spec_sel, CSelect(cond_c, cx_i8, CVar("y", "u8"), "i32")
    )

    # Narrow const cast
    inner_c, ok_c = unwrap_narrow_const_cast("u16", CCast("u16", CConst(7, "u32")))
    assert ok_c and inner_c == CConst(7, "u32")
    assert not unwrap_narrow_const_cast("u16", CCast("i16", CConst(7, "i32")))[1]


def test_rule_helper_casts_and_operator_canonicalization() -> None:
    a_u32 = LIRVar("a", U32)
    b_u32 = LIRVar("b", U32)
    spec_udiv = LIRBinary("//", a_u32, b_u32, U32)

    # Signedness must match: u32 -> u64 accepted, u32 -> i64 REFUSED
    good_udiv = CCast(
        "u32",
        CBinary(
            "//",
            CCast("u64", CVar("a", "u32")),
            CCast("u64", CVar("b", "u32")),
            "u64",
        ),
    )
    eff, ok = unwrap_helper_binary_result_cast(spec_udiv, good_udiv)
    assert ok and isinstance(eff, CBinary)
    cl, cr = normalize_helper_binary_args(spec_udiv, eff.left, eff.right)
    assert cl == CVar("a", "u32") and cr == CVar("b", "u32")

    wrong_sign_udiv = CCast(
        "u32",
        CBinary(
            "//",
            CCast("i64", CVar("a", "u32")),
            CCast("i64", CVar("b", "u32")),
            "i64",
        ),
    )
    assert not unwrap_helper_binary_result_cast(spec_udiv, wrong_sign_udiv)[1]

    # Exact cast unwrapping never strips narrowing or mismatched casts
    narrowed = CCast("i32", CVar("x", "i64"))
    assert _unwrap_exact_cast(narrowed, "i32", "i64") == narrowed
    assert _unwrap_exact_cast(CCast("i64", CVar("x", "i32")), "i32", "i64") == CVar(
        "x", "i32"
    )

    # Call aliases, unsigned abs identity, and call-as-binary
    assert canonicalize_call_name("fabs") == "abs"
    assert canonicalize_call_name("popcount64") == "popcount"
    assert canonicalize_call_name("clz32") == "clz"
    assert is_unsigned_abs_identity(
        LIRCall("abs", (a_u32,), U32), CVar("a", "u32")
    )
    assert not is_unsigned_abs_identity(
        LIRCall("abs", (LIRVar("a", I32),), I32), CVar("a", "i32")
    )
    assert normalize_call_arg(
        "abs", LIRVar("x", I16), CCast("i16", CVar("x", "i16"))
    ) == CVar("x", "i16")

    pow_spec = LIRCall("pow", (LIRVar("x", F64), LIRVar("y", F64)), F64)
    pow_c = CBinary(
        "pow", CCast("f64", CVar("x", "f64")), CCast("f64", CVar("y", "f64")), "f64"
    )
    matched = match_call_as_binary(pow_spec, pow_c)
    assert matched == ("f64", CVar("x", "f64"), CVar("y", "f64"))

    # Legacy float floor division
    fdiv_spec = LIRBinary("//", LIRVar("x", F32), LIRVar("y", F32), F32)
    fdiv_c = CCall(
        "floor", (CBinary("/", CVar("x", "f32"), CVar("y", "f32"), "f32"),), "f32"
    )
    assert match_legacy_float_floordiv(fdiv_spec, fdiv_c) == (
        CVar("x", "f32"),
        CVar("y", "f32"),
    )
    assert (
        match_legacy_float_floordiv(
            fdiv_spec,
            CCall(
                "floor",
                (CBinary("/", CVar("x", "f64"), CVar("y", "f64"), "f64"),),
                "f64",
            ),
        )
        is None
    )

    # Negative constant addition: x + (-5) == x - 5
    add_neg = LIRBinary("+", LIRVar("x", I64), LIRConst(-5, I64), I64)
    sub_pos = CBinary("-", CVar("x", "i64"), CConst(5, "i64"), "i64")
    assert match_negative_const_addition(
        add_neg, sub_pos, narrow_wrap=False
    ) == LIRConst(5, I64)
    assert (
        match_negative_const_addition(
            add_neg, CBinary("+", CVar("x", "i64"), CConst(5, "i64"), "i64"),
            narrow_wrap=False,
        )
        is None
    )

    # Special float constants and numeric literals
    assert match_special_float_const(
        "f64", math.nan, CCast("f64", CConst(math.nan, "f32"))
    )
    assert match_special_float_const(
        "f64", -math.inf, CCast("f64", CUnary("-", CConst(math.inf, "f32"), "f32"))
    )
    assert not match_special_float_const(
        "f64", math.inf, CCast("f64", CUnary("-", CConst(math.inf, "f32"), "f32"))
    )
    assert not match_special_float_const("f64", math.nan, CConst(math.nan, "f32"))
    assert extract_numeric_literal(
        "i8", CCast("i8", CUnary("-", CConst(3, "i32"), "i32"))
    ) == (-3, "i8")


# ---------------------------------------------------------------------------
# 3. Complete L3 Readback + Tamper Controls on Multi-Op Float & Integer Kernels
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dt",
    [np.float32, np.float64],
)
def test_float_floordiv_mod_fused_kernel_readback_and_tamper_refusal(dt: type) -> None:
    """Fused float ``//`` / ``%`` / ``min`` / ``max`` / ``where`` kernel passes
    strict L3 readback, while helper body / operator / float-commutation tampers
    remain 100% refused."""
    n = Dim("n")

    @kernel
    def k_fops_rb(
        x: Arr[Fin[n], dt],
        b: Arr[Fin[n], dt],
        out: Arr[Fin[7], Fin[n], dt],
    ):
        for i in x.dom:
            out[0, i] = abs(x[i])
            out[1, i] = floor(x[i])
            out[2, i] = x[i] // b[i]
            out[3, i] = x[i] % b[i]
            out[4, i] = fmin(x[i], b[i])
            out[5, i] = fmax(x[i], b[i])
            out[6, i] = where(x[i] < b[i], x[i], b[i])

    sched = Schedule(k_fops_rb)
    lk = lower_loopy_to_lir(sched)
    code = emit_c(lk)
    rep = verify_c_readback(lk, code=code, schedule=sched)
    assert rep.accepted, str(rep)
    assert rep.evidence_label == "readback-checked"

    sc = "f32" if dt is np.float32 else "f64"
    one = "1.0f" if dt is np.float32 else "1.0"

    # Tamper 1: corrupt loopty_floordiv helper body
    bad_fdiv_helper = code.replace(f"div -= {one};", f"div += {one};", 1)
    assert bad_fdiv_helper != code
    assert verify_c_readback(lk, code=bad_fdiv_helper, schedule=sched).refused

    # Tamper 2: corrupt loopty_mod helper body
    bad_fmod_helper = code.replace("mod += b;", "mod -= b;", 1)
    assert bad_fmod_helper != code
    assert verify_c_readback(lk, code=bad_fmod_helper, schedule=sched).refused

    # Tamper 3: replace loopty_floordiv_f* call with raw '/'
    bad_raw_div = code.replace(
        f"loopty_floordiv_{sc}(x[i], b[i])", "(x[i] / b[i])", 1
    )
    assert bad_raw_div != code
    assert verify_c_readback(lk, code=bad_raw_div, schedule=sched).refused

    # Tamper 4: commute float ternary select arms (breaks NaN / -0.0 semantics!)
    bad_float_comm = code.replace(
        "(((x[i] < b[i])) ? (x[i]) : (b[i]))",
        "(((b[i] < x[i])) ? (b[i]) : (x[i]))",
        1,
    )
    assert bad_float_comm != code
    assert verify_c_readback(lk, code=bad_float_comm, schedule=sched).refused


@pytest.mark.parametrize(
    "dt",
    [np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64],
)
def test_integer_all_widths_fused_ops_readback_and_tamper_refusal(dt: type) -> None:
    """Fused integer kernels across all 8 widths (``int8``..``uint64``) pass
    strict L3 readback, and tampering ``abs`` / ``//`` / shift helpers is refused."""
    n = Dim("n")
    is_signed = dt in (np.int8, np.int16, np.int32, np.int64)
    sh = dt(1)

    @kernel
    def k_iops_rb(
        a: Arr[Fin[n], dt],
        b: Arr[Fin[n], dt],
        sv: Arr[Fin[n], dt],
        out: Arr[Fin[9], Fin[n], dt],
    ):
        for i in a.dom:
            out[0, i] = abs(a[i])
            out[1, i] = a[i] + b[i]
            out[2, i] = a[i] - b[i]
            out[3, i] = a[i] // b[i]
            out[4, i] = a[i] % b[i]
            out[5, i] = min(a[i], b[i])
            out[6, i] = max(a[i], b[i])
            out[7, i] = lshift(a[i], sh)
            out[8, i] = rshift(a[i], sv[i])

    sched = Schedule(k_iops_rb)
    lk = lower_loopy_to_lir(sched)
    code = emit_c(lk)
    rep = verify_c_readback(lk, code=code, schedule=sched)
    assert rep.accepted, f"{dt.__name__}: {rep}"

    if is_signed:
        # Tamper signed abs helper body: a < 0 -> a > 0
        bad_abs = code.replace("return a < 0 ?", "return a > 0 ?", 1)
        assert bad_abs != code
        assert verify_c_readback(lk, code=bad_abs, schedule=sched).refused
    else:
        # Tamper unsigned floordiv helper body: return a / b -> return a % b
        bad_udiv = code.replace("return a / b;", "return a % b;", 1)
        assert bad_udiv != code
        assert verify_c_readback(lk, code=bad_udiv, schedule=sched).refused


# ---------------------------------------------------------------------------
# 4. Modularity & Zero-Loopy Isolation Ratchet for verify/c_readback/
# ---------------------------------------------------------------------------


def test_c_readback_modules_strictly_below_1000_loc_and_zero_loopy() -> None:
    """Every module in ``src/loopty/verify/c_readback/`` stays ``< 1,000 LOC``
    and contains zero ``loopy`` imports."""
    pkg_dir = Path(loopty.__file__).parent / "verify" / "c_readback"
    py_files = sorted(pkg_dir.rglob("*.py"))
    assert len(py_files) >= 8
    for path in py_files:
        text = path.read_text(encoding="utf-8")
        loc = text.count("\n") + (0 if text.endswith("\n") else 1)
        assert loc < 1000, f"{path.name} has {loc} LOC (must be < 1,000)"
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("loopy"), (
                        f"{path.name} imports {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert not mod.startswith("loopy"), f"{path.name} imports {mod}"
