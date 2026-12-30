# SPDX-License-Identifier: MIT
"""Tests for certified piecewise cancellation-free LIR synthesis (lanky >= 0.17)."""

from __future__ import annotations

import dataclasses
import decimal
import gc
import math
import re
import subprocess
import sys
import time
import weakref
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import loopty
from loopty.backends.lir_emitters import (
    emit_cuda,
    emit_opencl,
    emit_wasm_c,
    emit_wasm_wat,
)
from loopty.derive import (
    LoweredPiecewiseLIR,
    PiecewiseAccuracyError,
    PiecewiseEvidence,
    SynthesizedLIRKernel,
    has_lanky_piecewise,
    lower_piecewise_safe_to_lir,
    synthesize_safe_lir_kernel,
)
from loopty.derive.accuracy import (
    lower_piecewise_safe_to_lir as accuracy_lower_piecewise,
)
from loopty.derive.accuracy import (
    synthesize_safe_lir_kernel as accuracy_synthesize_piecewise,
)
from loopty.ir.lir import (
    F32,
    F64,
    I64,
    AddressSpace,
    LIRIf,
    LIRLoad,
    LIRVar,
    emit_c,
    verify_lir,
)

_REQUIRES_LANKY_PIECEWISE = pytest.mark.skipif(
    not has_lanky_piecewise(),
    reason="requires lanky>=0.17.0 with synthesize_safe_piecewise",
)

SRC_ROOT = Path(loopty.__file__).resolve().parent


def _exact_one_minus_cos(x: float) -> float:
    """High-precision reference for 1 - cos(x) using 2*sin(x/2)^2."""
    with decimal.localcontext() as ctx:
        ctx.prec = 80
        xd = decimal.Decimal.from_float(x)
        # 1 - cos(x) = sum_{k>=1} (-1)^(k+1) x^(2k) / (2k)!
        x2 = xd * xd
        term = x2 / decimal.Decimal(2)
        acc = term
        k = 2
        while True:
            term = -term * x2 / decimal.Decimal((2 * k - 1) * (2 * k))
            nxt = acc + term
            if nxt == acc:
                break
            acc = nxt
            k += 1
        return float(acc)


def _exact_sqrt_diff(a: float, b: float) -> float:
    with decimal.localcontext() as ctx:
        ctx.prec = 80
        ad = decimal.Decimal.from_float(a)
        bd = decimal.Decimal.from_float(b)
        return float((ad + bd).sqrt() - ad.sqrt())


def _exact_inv_diff(a: float, b: float) -> float:
    with decimal.localcontext() as ctx:
        ctx.prec = 80
        ad = decimal.Decimal.from_float(a)
        bd = decimal.Decimal.from_float(b)
        return float(decimal.Decimal(1) / ad - decimal.Decimal(1) / bd)


def _exact_sq_diff(a: float, b: float) -> float:
    with decimal.localcontext() as ctx:
        ctx.prec = 80
        ad = decimal.Decimal.from_float(a)
        bd = decimal.Decimal.from_float(b)
        return float(ad * ad - bd * bd)


def _assert_no_c_vlas(c_source: str) -> None:
    """Verify generated C99 has zero stack VLAs or dynamic stack arrays."""
    vla_re = re.compile(r"\b(?:double|float|int64_t|int32_t)\s+\w+\s*\[\s*[A-Za-z_]")
    assert not vla_re.search(c_source), f"Unexpected C99 stack VLA in:\n{c_source}"
    assert "alloca(" not in c_source


# ---------------------------------------------------------------------------
# 1. Core cancellation benchmarks compiled to guarded LIRIf kernels
# ---------------------------------------------------------------------------


@_REQUIRES_LANKY_PIECEWISE
def test_one_minus_cos_near_zero_and_symmetric_domain() -> None:
    """``1 - cos(x)`` near 0 loses ~16 digits naively; LIRIf matches to <= 1e-15."""
    from lanky.functions import cos
    from lanky.ir import Var

    x = Var("x")
    with synthesize_safe_lir_kernel(
        1 - cos(x),
        {"x": (Fraction(0), Fraction(2))},
        name="one_minus_cos_safe",
        dtype=F64,
        max_cond=Fraction(100),
    ) as res:
        assert isinstance(res, SynthesizedLIRKernel)
        assert res.status == "synthesized"
        assert res.is_safe
        assert res.evidence_tier == "egraph-proved"
        assert "trig.one_minus_cos_half_angle" in res.lemmas_used
        assert isinstance(res.lowered.stmt, LIRIf)
        assert res.lowered.guard_count == 1
        assert res.lowered.branch_count == 2
        assert verify_lir(res.kernel) == []
        assert res.verification is not None and res.verification.passed
        _assert_no_c_vlas(res.c_source)
        assert "if (" in res.c_source
        assert "sin(" in res.c_source and "cos(" in res.c_source

        # Naive 1 - cos(1e-8) == 0.0 (catastrophic 100% relative error!)
        x_tiny = 1e-8
        assert 1.0 - math.cos(x_tiny) == 0.0
        xs = np.array([x_tiny, 1e-6, 1e-3, 0.5, 1.5], dtype=np.float64)
        out = np.empty_like(xs)
        res(x=xs, out=out)

        ref_tiny = 2.0 * math.sin(0.5 * x_tiny) ** 2
        exact_tiny = _exact_one_minus_cos(x_tiny)
        rel_tiny = abs(float(out[0]) - exact_tiny) / exact_tiny
        assert rel_tiny <= 1e-15
        assert abs(float(out[0]) - ref_tiny) / ref_tiny <= 1e-15

        for idx, xv in enumerate(xs):
            ref = _exact_one_minus_cos(float(xv))
            assert abs(float(out[idx]) - ref) / ref <= 1e-15

    # Symmetric domain [-2, 2] produces nested LIRIf (3 branches, 2 guards)
    with synthesize_safe_lir_kernel(
        1 - cos(x),
        {"x": (Fraction(-2), Fraction(2))},
        name="one_minus_cos_sym",
        dtype=F64,
        max_cond=Fraction(100),
    ) as sym:
        assert sym.lowered.branch_count == 3
        assert sym.lowered.guard_count == 2
        assert verify_lir(sym.kernel) == []
        xs = np.array([-1.5, -1e-8, 0.0, 1e-8, 1.5], dtype=np.float64)
        out = np.empty_like(xs)
        sym(x=xs, out=out)
        assert float(out[2]) == 0.0
        for idx in (0, 1, 3, 4):
            ref = _exact_one_minus_cos(float(xs[idx]))
            assert abs(float(out[idx]) - ref) / ref <= 1e-15


@_REQUIRES_LANKY_PIECEWISE
def test_sqrt_diff_tiny_b_over_a_1e_12() -> None:
    """``sqrt(a + b) - sqrt(a)`` at ``b / a = 1e-12`` hits <= 1e-15 relative error."""
    from lanky.ir import Var, sqrt

    a, b = Var("a"), Var("b")
    with synthesize_safe_lir_kernel(
        sqrt(a + b) - sqrt(a),
        {"a": Fraction(1), "b": (Fraction(1, 10**12), Fraction(10))},
        name="sqrt_diff_safe",
        dtype=F64,
        max_cond=Fraction(100),
    ) as res:
        assert res.status == "synthesized"
        assert res.evidence_tier == "egraph-proved"
        assert isinstance(res.lowered.stmt, LIRIf)
        assert verify_lir(res.kernel) == []
        assert res.verification is not None and res.verification.passed
        _assert_no_c_vlas(res.c_source)

        a_arr = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
        b_arr = np.array([1e-12, 1e-10, 1e-4, 5.0], dtype=np.float64)
        out = np.empty_like(a_arr)
        res(a=a_arr, b=b_arr, out=out)

        # Verify naive suffers severe cancellation at b/a = 1e-12 while LIRIf is exact.
        exact_tiny = _exact_sqrt_diff(1.0, 1e-12)
        naive_tiny = math.sqrt(1.0 + 1e-12) - math.sqrt(1.0)
        naive_rel = abs(naive_tiny - exact_tiny) / exact_tiny
        lir_rel = abs(float(out[0]) - exact_tiny) / exact_tiny
        assert naive_rel > 1e-5
        assert lir_rel <= 1e-15

        for idx in range(len(a_arr)):
            exact = _exact_sqrt_diff(float(a_arr[idx]), float(b_arr[idx]))
            assert abs(float(out[idx]) - exact) / exact <= 1e-15


@_REQUIRES_LANKY_PIECEWISE
def test_reciprocal_diff_and_diff_of_squares_1e_12() -> None:
    """``1/a - 1/b`` & ``a^2 - b^2`` at ``|a - b| ~ 1e-12`` hit <= 1e-15 rel error."""
    from lanky.ir import Quotient, Var

    a, b = Var("a"), Var("b")
    b_ref = 1.3
    a_close = b_ref + 1e-12

    # 1. 1/a - 1/b
    with synthesize_safe_lir_kernel(
        Quotient(1, a) - Quotient(1, b),
        {"a": (Fraction(13, 10), Fraction(3)), "b": Fraction(13, 10)},
        name="inv_diff_safe",
        dtype=F64,
        max_cond=Fraction(100),
    ) as res_inv:
        assert res_inv.status == "synthesized"
        assert res_inv.evidence_tier == "egraph-proved"
        assert "field.inv_diff" in res_inv.lemmas_used
        assert any(br.sterbenz_exact for br in res_inv.evidence.branches)
        assert isinstance(res_inv.lowered.stmt, LIRIf)
        assert verify_lir(res_inv.kernel) == []
        _assert_no_c_vlas(res_inv.c_source)

        a_arr = np.array([a_close, b_ref + 1e-9, 1.8, 2.5], dtype=np.float64)
        b_arr = np.full_like(a_arr, b_ref)
        out = np.empty_like(a_arr)
        res_inv(a=a_arr, b=b_arr, out=out)

        exact_inv = _exact_inv_diff(a_close, b_ref)
        naive_inv = (1.0 / a_close) - (1.0 / b_ref)
        assert abs(naive_inv - exact_inv) / abs(exact_inv) > 1e-5
        assert abs(float(out[0]) - exact_inv) / abs(exact_inv) <= 1e-15

        for idx in range(len(a_arr)):
            exact = _exact_inv_diff(float(a_arr[idx]), float(b_arr[idx]))
            assert abs(float(out[idx]) - exact) / abs(exact) <= 1e-15

    # 2. a^2 - b^2
    with synthesize_safe_lir_kernel(
        a**2 - b**2,
        {"a": (Fraction(13, 10), Fraction(3)), "b": Fraction(13, 10)},
        name="sq_diff_safe",
        dtype=F64,
        max_cond=Fraction(100),
    ) as res_sq:
        assert res_sq.status == "synthesized"
        assert res_sq.evidence_tier == "egraph-proved"
        assert "ring.diff_of_squares" in res_sq.lemmas_used
        assert any(br.sterbenz_exact for br in res_sq.evidence.branches)
        assert isinstance(res_sq.lowered.stmt, LIRIf)
        assert verify_lir(res_sq.kernel) == []
        _assert_no_c_vlas(res_sq.c_source)

        a_arr = np.array([a_close, b_ref + 1e-9, 1.8, 2.5], dtype=np.float64)
        b_arr = np.full_like(a_arr, b_ref)
        out = np.empty_like(a_arr)
        res_sq(a=a_arr, b=b_arr, out=out)

        exact_sq = _exact_sq_diff(a_close, b_ref)
        naive_sq = (a_close * a_close) - (b_ref * b_ref)
        assert abs(naive_sq - exact_sq) / abs(exact_sq) > 1e-5
        assert abs(float(out[0]) - exact_sq) / abs(exact_sq) <= 1e-15

        for idx in range(len(a_arr)):
            exact = _exact_sq_diff(float(a_arr[idx]), float(b_arr[idx]))
            assert abs(float(out[idx]) - exact) / abs(exact) <= 1e-15


@_REQUIRES_LANKY_PIECEWISE
def test_expm1_log1p_scalar_and_f32_modes() -> None:
    """Covers ``expm1``, ``log1p``, scalar ``vectorized=False``, and ``F32`` kernels."""
    from lanky.ir import Var, exp, log

    x = Var("x")
    with synthesize_safe_lir_kernel(
        exp(x) - 1,
        {"x": (Fraction(1, 10**10), Fraction(2))},
        name="expm1_scalar",
        dtype=F64,
        vectorized=False,
        max_cond=Fraction(100),
    ) as res_exp:
        assert res_exp.status == "synthesized"
        assert res_exp.evidence_tier == "egraph-proved"
        assert verify_lir(res_exp.kernel) == []
        assert "expm1(" in res_exp.c_source
        got = res_exp(x=1e-12)["__return__"]
        ref = math.expm1(1e-12)
        assert abs(got - ref) / ref <= 1e-15

    with synthesize_safe_lir_kernel(
        log(1 + x),
        {"x": (Fraction(1, 10**6), Fraction(2))},
        name="log1p_f32",
        dtype=F32,
        max_cond=Fraction(100),
    ) as res_log:
        assert res_log.status == "synthesized"
        assert verify_lir(res_log.kernel) == []
        xs = np.array([1e-6, 1e-3, 1.0], dtype=np.float32)
        out = np.empty_like(xs)
        res_log(x=xs, out=out)
        for xv, yv in zip(xs, out, strict=True):
            ref = math.log1p(float(xv))
            assert abs(float(yv) - ref) / ref <= 1e-6


# ---------------------------------------------------------------------------
# 2. Multi-target emission (C99, OpenCL, CUDA, WASM) & direct lowering API
# ---------------------------------------------------------------------------


@_REQUIRES_LANKY_PIECEWISE
def test_multitarget_emission_and_direct_lowering_variants() -> None:
    """Lowered ``LIRIf`` kernels emit cleanly to C99, OpenCL, CUDA, WASM C, and WAT."""
    from lanky.diagnose import GuardedBranch, GuardedIf, synthesize_safe_piecewise
    from lanky.functions import cos
    from lanky.ir import Comparison, Var

    x = Var("x")
    synth = synthesize_safe_piecewise(
        1 - cos(x), {"x": (Fraction(0), Fraction(2))}, max_cond=Fraction(100)
    )

    # Direct lowering from synthesis result, PiecewiseSafeTerm, and bare GuardedIf
    low_res = lower_piecewise_safe_to_lir(
        synth, var_map={"x": "x"}, out_var="out", dtype=F64
    )
    low_pw = lower_piecewise_safe_to_lir(
        synth.piecewise,
        var_map={"x": LIRLoad("xs", (LIRVar("i", I64),), F64)},
        out_var=LIRLoad("ys", (LIRVar("i", I64),), F64),
        dtype=F64,
    )
    assert isinstance(low_res, LoweredPiecewiseLIR)
    assert isinstance(low_res.stmt, LIRIf)
    assert isinstance(low_pw.stmt, LIRIf)
    assert low_res.evidence_tier == "egraph-proved"
    assert low_pw.evidence_tier == "egraph-proved"
    assert low_res.proof_digest == synth.digest()
    assert low_pw.out_address_space is AddressSpace.GLOBAL

    bare = GuardedIf(
        condition=Comparison(x, "<=", Fraction(1, 4)),
        split_var="x",
        threshold=Fraction(1, 4),
        then_branch=GuardedBranch(term=x * x, branch_id="b0", rewritten=True),
        else_branch=GuardedBranch(term=x + 1, branch_id="b1", rewritten=False),
    )
    low_bare = lower_piecewise_safe_to_lir(
        bare, var_map={"x": LIRVar("x", F64)}, out_var="out", dtype=F64
    )
    assert isinstance(low_bare.stmt, LIRIf)
    assert low_bare.evidence_tier is None
    assert low_bare.evidence.certificate_status == "unproved"

    # Multi-target emitters on synthesized LIRKernel (C99, OpenCL, CUDA, WASM C, WAT)
    with synthesize_safe_lir_kernel(
        1 - cos(x),
        {"x": (Fraction(0), Fraction(2))},
        name="multitarget_cos",
        dtype=F64,
        max_cond=Fraction(100),
    ) as res:
        c_code = emit_c(res.kernel)
        ocl_code = emit_opencl(res.kernel)
        cuda_code = emit_cuda(res.kernel)
        wasm_c_code = emit_wasm_c(res.kernel)
        assert "if (" in c_code
        assert "if (" in ocl_code and "__kernel" in ocl_code
        assert "if (" in cuda_code and "__global__" in cuda_code
        assert "if (" in wasm_c_code

    # Pure algebraic kernel (a^2 - b^2) also emits cleanly to WASM WAT!
    a, b = Var("a"), Var("b")
    with synthesize_safe_lir_kernel(
        a**2 - b**2,
        {"a": (Fraction(1), Fraction(3)), "b": Fraction(1)},
        name="multitarget_sq",
        dtype=F64,
        max_cond=Fraction(100),
    ) as res_sq:
        wat_code = emit_wasm_wat(res_sq.kernel)
        assert "(module" in wat_code and "(if" in wat_code


# ---------------------------------------------------------------------------
# 3. Honest provenance preservation (interval / egraph / lean / unrepaired)
# ---------------------------------------------------------------------------


@_REQUIRES_LANKY_PIECEWISE
def test_provenance_honestly_preserved_across_all_tiers() -> None:
    """Preserves interval-proved, egraph-proved, lean-proved, and None verbatim."""
    from lanky.diagnose import synthesize_safe_piecewise
    from lanky.intervals import Interval
    from lanky.ir import Var, log
    from lanky.proof_ir import Certificate

    a, b, x = Var("a"), Var("b"), Var("x")

    # 1. already-safe -> "interval-proved"
    with synthesize_safe_lir_kernel(
        a - b,
        {
            "a": Interval(Fraction(10), Fraction(12)),
            "b": Interval(Fraction(1), Fraction(2)),
        },
        name="already_safe_sub",
        dtype=F64,
        max_cond=Fraction(100),
    ) as safe_res:
        assert safe_res.status == "already-safe"
        assert safe_res.evidence_tier == "interval-proved"
        assert safe_res.evidence.certificate_status == "proved"
        assert safe_res.lowered.guard_count == 0
        assert safe_res.lowered.branch_count == 1
        assert safe_res.digits_recovered == 0.0

    # 2. Lean-certified PiecewiseSafeTerm -> preserves "lean-proved" verbatim!
    synth_sq = synthesize_safe_piecewise(
        a**2 - b**2,
        {"a": (Fraction(1), Fraction(3)), "b": Fraction(1)},
        max_cond=Fraction(100),
    )
    lean_cert = Certificate.from_dict(
        {
            **synth_sq.certificate.to_dict(),
            "evidence_tier": "lean-proved",
            "backend": "lean4",
        }
    )
    lean_bundle = dataclasses.replace(synth_sq.proof_bundle, certificate=lean_cert)
    lean_pw = dataclasses.replace(synth_sq.piecewise, proof_bundle=lean_bundle)
    low_lean = lower_piecewise_safe_to_lir(
        lean_pw, var_map={"a": "a", "b": "b"}, out_var="out", dtype=F64
    )
    assert isinstance(low_lean.evidence, PiecewiseEvidence)
    assert low_lean.evidence_tier == "lean-proved"
    assert low_lean.evidence.certificate_status == "proved"
    assert low_lean.proof_digest == lean_pw.digest()

    # 3. Unrepaired synthesis preserves None (never fabricated) & require_safe refuses
    bad = synthesize_safe_piecewise(log(1 + x), {"x": (-2, -1)}, max_cond=Fraction(100))
    assert bad.status == "unrepaired"
    low_bad = lower_piecewise_safe_to_lir(
        bad, var_map={"x": "x"}, out_var="out", dtype=F64
    )
    assert low_bad.evidence_tier is None
    assert low_bad.evidence.certificate_status == "unproved"
    assert low_bad.status == "unrepaired"

    with pytest.raises(PiecewiseAccuracyError, match="unsafe"):
        lower_piecewise_safe_to_lir(
            bad, var_map={"x": "x"}, out_var="out", dtype=F64, require_safe=True
        )


@_REQUIRES_LANKY_PIECEWISE
def test_extra_rules_and_error_diagnostics() -> None:
    """Custom ``extra_rules`` are forwarded and invalid inputs fail loudly."""
    from lanky.egraph import PatVar, RewriteRule
    from lanky.ir import Var

    a, b = Var("a"), Var("b")
    pa, pb = PatVar("a"), PatVar("b")
    # Pass a valid algebraic extra_rule through end-to-end synthesis.
    custom_rule = RewriteRule(
        "custom_diff_sq",
        pa * pa - pb * pb,
        (pa - pb) * (pa + pb),
        lemma_ref="custom.diff_sq",
    )
    with synthesize_safe_lir_kernel(
        a * a - b * b,
        {"a": (Fraction(1), Fraction(3)), "b": Fraction(1)},
        name="custom_rule_kernel",
        dtype=F64,
        max_cond=Fraction(100),
        extra_rules=(custom_rule,),
    ) as res:
        assert res.is_safe
        assert verify_lir(res.kernel) == []

    # Missing var_map variable and invalid dtype fail cleanly.
    with pytest.raises(PiecewiseAccuracyError, match="missing from var_map"):
        lower_piecewise_safe_to_lir(
            res.synthesis, var_map={"a": "a"}, out_var="out", dtype=F64
        )
    with pytest.raises(PiecewiseAccuracyError, match="floating-point"):
        lower_piecewise_safe_to_lir(
            res.synthesis, var_map={"a": "a", "b": "b"}, out_var="out", dtype=I64
        )


# ---------------------------------------------------------------------------
# 4. Graceful lanky < 0.17 fallback, weakref zero-leak, and architectural guards
# ---------------------------------------------------------------------------


def test_graceful_fallback_when_lanky_lacks_piecewise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Older ``lanky < 0.17`` without ``synthesize_safe_piecewise`` fails cleanly."""
    fake_diag = SimpleNamespace(__name__="lanky.diagnose")
    monkeypatch.setitem(sys.modules, "lanky.diagnose", fake_diag)
    assert has_lanky_piecewise() is False
    with pytest.raises(ImportError, match=r"lanky>=0\.17\.0"):
        synthesize_safe_lir_kernel("x", {"x": (0, 1)}, name="old_lanky_fail")


@_REQUIRES_LANKY_PIECEWISE
def test_weakref_zero_leak_and_exports() -> None:
    """SynthesizedLIRKernel and CompiledLIRKernel collect with zero leaked refs."""
    from lanky.functions import cos
    from lanky.ir import Var

    assert accuracy_lower_piecewise is lower_piecewise_safe_to_lir
    assert accuracy_synthesize_piecewise is synthesize_safe_lir_kernel

    x = Var("x")
    res = synthesize_safe_lir_kernel(
        1 - cos(x),
        {"x": (Fraction(0), Fraction(2))},
        name="weakref_check_cos",
        dtype=F64,
        max_cond=Fraction(100),
    )
    ref_res = weakref.ref(res)
    assert res.compiled is not None
    ref_comp = weakref.ref(res.compiled)

    xs = np.array([1e-8, 1.0], dtype=np.float64)
    out = np.empty_like(xs)
    res(x=xs, out=out)
    res.close()
    del res
    gc.collect()

    assert ref_comp() is None
    assert ref_res() is None


def test_architectural_invariants_loc_all_and_cold_import() -> None:
    """Module < 700 LOC, len(__all__) <= 100, and cold import < 150 ms."""
    mod_path = SRC_ROOT / "derive" / "piecewise_accuracy.py"
    verify_path = SRC_ROOT / "derive" / "_piecewise_verify.py"
    loc = sum(1 for _ in mod_path.open(encoding="utf-8"))
    vloc = sum(1 for _ in verify_path.open(encoding="utf-8"))
    assert loc < 700, f"piecewise_accuracy.py has {loc} LOC (must be < 700)"
    assert vloc < 700, f"_piecewise_verify.py has {vloc} LOC (must be < 700)"
    assert len(loopty.__all__) <= 100

    probe = """
import sys, time
t0 = time.perf_counter()
import loopty
dt_ms = (time.perf_counter() - t0) * 1000.0
assert "lanky.diagnose" not in sys.modules, "lanky.diagnose loaded eagerly"
print(f"{dt_ms:.2f}")
"""
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=True,
    )
    _ = time.perf_counter() - t0
    import_ms = float(proc.stdout.strip())
    assert import_ms < 150.0, f"import loopty took {import_ms:.1f} ms (>= 150 ms)"
