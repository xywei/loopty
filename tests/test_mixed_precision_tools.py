"""Tests for Loopty mixed-precision specs, cast_precision, and stage tracing."""

from __future__ import annotations

import json
import math
import subprocess
import sys

import numpy as np
import pytest
from lanky.ledger import Status

from loopty import (
    Arr,
    Dim,
    DType,
    Fin,
    Pipeline,
    Real,
    Schedule,
    Stage,
    kernel,
    reduce_sum,
)
from loopty.verify.precision import (
    PRECISION_SPECS,
    FP8ScaledBlock,
    MixedPrecisionSchedule,
    NVFP4Block,
    PrecisionBudgetError,
    PrecisionPlan,
    PrecisionSpec,
    PrecisionTracer,
    PrecisionTraceReport,
    StagePrecisionStats,
    cast_precision,
    decode_fp8_e4m3,
    decode_nvfp4,
    encode_fp8_e4m3,
    encode_nvfp4,
    get_precision_spec,
    per_box_rescale,
    per_box_unscale,
    quantize_tensor,
    recommend_precision,
    trace_precision,
)

n = Dim("n")
m = Dim("m")
T = DType("T", default=Real, kind="inexact")


# {{{ shared test kernels


@kernel
def poly_axpy(
    x: Arr[Fin[n], T],
    y: Arr[Fin[n], T],
    a: T,
):
    for i in y.dom:
        y[i] += a * x[i]


@kernel
def poly_matvec(
    mat: Arr[Fin[m], Fin[n], T],
    x: Arr[Fin[n], T],
    out: Arr[Fin[m], T],
):
    for r in out.dom:
        out[r] = reduce_sum(mat[r, c] * x[c] for c in x.dom)


@kernel
def poly_add(
    x: Arr[Fin[n], T],
    y: Arr[Fin[n], T],
    out: Arr[Fin[n], T],
):
    for i in out.dom:
        out[i] = x[i] + y[i]


@kernel
def fixed_scale(
    x: Arr[Fin[n], Real],
    a: Real,
    out: Arr[Fin[n], Real],
):
    for i in out.dom:
        out[i] = a * x[i]


@kernel
def fixed_shift(
    x: Arr[Fin[n], Real],
    b: Real,
    out: Arr[Fin[n], Real],
):
    for i in out.dom:
        out[i] = x[i] + b


# }}}


# {{{ 1. Lazy import hygiene & specs


def test_precision_module_is_lazy_import_friendly() -> None:
    """Importing ``loopty.verify.precision`` pulls in no loopy, islpy, pyopencl, or
    lanky."""
    probe = """import sys
import loopty
import loopty.verify.precision
heavy = [m for m in ('loopy', 'islpy', 'pyopencl', 'lanky') if m in sys.modules]
assert not heavy, heavy
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


def test_precision_specs_cover_all_formats() -> None:
    expected = {
        "fp64",
        "fp32",
        "tf32",
        "fp16_fp32acc",
        "bf16_fp32acc",
        "fp8_e4m3_scaled",
        "nvfp4_scaled",
    }
    assert expected <= set(PRECISION_SPECS)
    assert PRECISION_SPECS["fp64"].unit_roundoff == 2.0**-53
    assert PRECISION_SPECS["fp32"].unit_roundoff == 2.0**-24
    assert PRECISION_SPECS["tf32"].unit_roundoff == 2.0**-11
    assert PRECISION_SPECS["fp16_fp32acc"].max_val == 65504.0
    assert PRECISION_SPECS["fp8_e4m3_scaled"].max_val == 448.0
    assert PRECISION_SPECS["nvfp4_scaled"].block_size == 16
    assert PRECISION_SPECS["nvfp4_scaled"].max_val == 6.0
    assert get_precision_spec(np.float32) is PRECISION_SPECS["fp32"]
    assert get_precision_spec("fp16") is PRECISION_SPECS["fp16_fp32acc"]
    assert get_precision_spec("nvfp4") is PRECISION_SPECS["nvfp4_scaled"]


# }}}


# {{{ 2. Exact NVFP4 & FP8 E4M3 pure-NumPy quantizers


def test_nvfp4_exact_e2m1_and_roundtrip_accuracy() -> None:
    # Exact E2M1 codebook values in a single block of 16 elements
    exact_vals = np.array(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ],
        dtype=np.float32,
    )
    blk = encode_nvfp4(exact_vals, block_size=16)
    assert isinstance(blk, NVFP4Block)
    assert blk.packed_data.dtype == np.uint8
    assert blk.packed_data.shape == (1, 8)  # 16 nibbles -> 8 bytes
    assert blk.block_scales_e4m3.dtype == np.uint8
    assert blk.block_scales_e4m3.shape == (1,)
    # 8B payload + 1B E4M3 scale + 4B FP32 tensor scale = 13 bytes
    assert blk.nbytes == 13
    decoded = decode_nvfp4(blk)
    assert decoded.shape == exact_vals.shape
    assert decoded.dtype == np.float32
    np.testing.assert_allclose(decoded, exact_vals, rtol=1e-6, atol=1e-6)

    # Multi-block 2D tensor with non-multiple-of-16 trailing dim & varied block scales
    rng = np.random.default_rng(42)
    raw = rng.standard_normal((4, 37)).astype(np.float64)
    # Give each row a distinct magnitude across 4 decades
    scales = np.array([[1e-2], [1.0], [25.0], [400.0]])
    x = raw * scales
    blk2 = encode_nvfp4(x, block_size=16)
    rec = blk2.decode()
    assert rec.shape == x.shape
    assert np.all(np.isfinite(rec))
    # Per-row relative L2 error bounded well below E2M1 worst-case u=0.25
    for row in range(x.shape[0]):
        rel_err = np.linalg.norm(rec[row] - x[row]) / np.linalg.norm(x[row])
        assert rel_err < 0.16, f"row {row} rel_l2_err={rel_err}"

    # All-zero tensor round-trips cleanly without NaN
    zeros = np.zeros((2, 16), dtype=np.float32)
    np.testing.assert_array_equal(decode_nvfp4(encode_nvfp4(zeros)), zeros)


def test_fp8_e4m3_exact_roundtrip_and_scaled_blocks() -> None:
    # Verify exact E4M3FN representable values (subnormals, normals, max=448.0)
    exact_e4m3 = np.array(
        [
            0.0,
            2.0**-9,  # smallest subnormal
            7.0 * 2.0**-9,  # largest subnormal
            2.0**-6,  # smallest normal
            1.0,
            1.125,
            1.875,
            -3.5,
            -240.0,
            448.0,
            -448.0,
        ],
        dtype=np.float32,
    )
    q_raw = quantize_tensor(exact_e4m3, "fp8_e4m3_scaled", unscaled_fp8=True)
    np.testing.assert_array_equal(q_raw, exact_e4m3)

    # Micro-scaled block-32 FP8 E4M3 across wide dynamic range (1e-8 .. 1e6)
    rng = np.random.default_rng(7)
    raw = rng.standard_normal((5, 70)).astype(np.float64)
    row_scales = np.array([[1e-8], [1e-3], [1.0], [500.0], [1e6]])
    x = raw * row_scales
    blk = encode_fp8_e4m3(x, block_size=32)
    assert isinstance(blk, FP8ScaledBlock)
    assert blk.codes.dtype == np.uint8
    assert blk.scales.dtype == np.float32
    rec = decode_fp8_e4m3(blk)
    assert rec.shape == x.shape
    assert np.all(np.isfinite(rec))
    for row in range(x.shape[0]):
        rel_err = np.linalg.norm(rec[row] - x[row]) / np.linalg.norm(x[row])
        assert rel_err < 0.04, f"row {row} rel_l2_err={rel_err}"


def test_bf16_and_tf32_pure_numpy_rounding() -> None:
    rng = np.random.default_rng(123)
    x = rng.standard_normal(512).astype(np.float64) * 100.0
    q_bf16 = quantize_tensor(x, "bf16_fp32acc")
    q_tf32 = quantize_tensor(x, "tf32")
    rel_bf16 = np.linalg.norm(q_bf16 - x) / np.linalg.norm(x)
    rel_tf32 = np.linalg.norm(q_tf32 - x) / np.linalg.norm(x)
    assert rel_bf16 < PRECISION_SPECS["bf16_fp32acc"].unit_roundoff
    assert rel_tf32 < PRECISION_SPECS["tf32"].unit_roundoff
    assert rel_tf32 < rel_bf16
    # Special values Inf and NaN survive intact
    special = np.array([0.0, -0.0, np.inf, -np.inf, np.nan], dtype=np.float32)
    for fmt in ("bf16_fp32acc", "tf32"):
        out = quantize_tensor(special, fmt)
        assert np.isposinf(out[2]) and np.isneginf(out[3]) and np.isnan(out[4])


# }}}


# {{{ 3. Adaptive selector (recommend_precision)


def test_recommend_precision_across_eps_and_ieee_toggle() -> None:
    # eps=1e-12 -> fp64
    p12 = recommend_precision(1e-12, n=64, cond_est=1.0, target="cuda")
    assert isinstance(p12, PrecisionPlan)
    assert p12.name == "fp64"
    assert p12.storage_fmt == "fp64" and p12.accum_fmt == "fp64"
    assert p12.fits_budget
    assert p12.fact.kind == "precision-budget"
    assert p12.fact.status == Status.DECIDED

    # eps=1e-5 -> fp32
    p5 = recommend_precision(1e-5, n=64, cond_est=1.0, target="cuda")
    assert p5.name == "fp32"
    assert p5.vram_savings_vs_fp64 == pytest.approx(0.5)
    assert p5.gpu_peak_multiplier == pytest.approx(2.0)

    # eps=1e-3 -> fp16_fp32acc (both IEEE-only and non-IEEE, since bf16 u ~ 3.9e-3)
    p3_ieee = recommend_precision(
        1e-3, n=64, cond_est=1.0, target="cuda", allow_non_ieee=False
    )
    p3_non = recommend_precision(
        1e-3, n=64, cond_est=1.0, target="cuda", allow_non_ieee=True
    )
    assert p3_ieee.name == "fp16_fp32acc"
    assert p3_ieee.per_box_scale is True
    assert p3_ieee.vram_savings_vs_fp64 == pytest.approx(0.75)
    assert p3_non.name == "fp16_fp32acc"

    # eps=1e-2: allow_non_ieee=False -> fp16_fp32acc; True -> bf16_fp32acc (no scaling)
    p2_ieee = recommend_precision(
        1e-2, n=64, cond_est=1.0, target="cuda", allow_non_ieee=False
    )
    p2_non = recommend_precision(
        1e-2, n=64, cond_est=1.0, target="cuda", allow_non_ieee=True
    )
    assert p2_ieee.name == "fp16_fp32acc"
    assert p2_ieee.spec.is_ieee is True
    assert p2_non.name == "bf16_fp32acc"
    assert p2_non.per_box_scale is False

    # eps=1e-1 with allow_non_ieee=True -> fp8_e4m3_scaled
    p1_non = recommend_precision(
        1e-1, n=64, cond_est=1.0, target="cuda", allow_non_ieee=True
    )
    assert p1_non.name == "fp8_e4m3_scaled"
    assert p1_non.per_box_scale is True
    assert p1_non.gpu_peak_multiplier == pytest.approx(32.0)
    assert p1_non.vram_savings_vs_fp64 > 0.85

    # eps=0.3 with allow_non_ieee=True and well-conditioned -> nvfp4_scaled
    p_nvfp4 = recommend_precision(
        0.3, n=64, cond_est=1.0, target="cuda", allow_non_ieee=True
    )
    assert p_nvfp4.name == "nvfp4_scaled"
    assert p_nvfp4.per_box_scale is True
    assert p_nvfp4.gpu_peak_multiplier == pytest.approx(64.0)
    assert p_nvfp4.vram_savings_vs_fp64 > 0.92

    # High cond_est REFUSES nvfp4_scaled (10 * 0.25 = 2.5 > 0.3) and fp8 (0.625 > 0.3)
    p_ill = recommend_precision(
        0.3, n=64, cond_est=10.0, target="cuda", allow_non_ieee=True
    )
    assert p_ill.name != "nvfp4_scaled"
    assert p_ill.name != "fp8_e4m3_scaled"
    assert p_ill.name == "bf16_fp32acc"
    assert p_ill.estimated_error <= 0.3

    # Very high cond_est promotes all the way to fp32/fp64
    p_very_ill = recommend_precision(
        1e-2, n=64, cond_est=1e4, target="cuda", allow_non_ieee=True
    )
    assert p_very_ill.name == "fp64"
    assert p_very_ill.estimated_error <= 1e-2

    # Summary & neutral JSON export
    md = p_nvfp4.summary()
    assert "nvfp4_scaled" in md and "SAFE" in md
    encoded = json.dumps(p_nvfp4.to_dict(), allow_nan=False)
    assert json.loads(encoded)["fact_kind"] == "precision-budget"


def test_recommend_precision_impossible_budget() -> None:
    plan = recommend_precision(1e-20, n=64, cond_est=1.0, strict=False)
    assert not plan.fits_budget
    assert plan.name == "fp64"
    assert plan.fact.status == Status.REFUTED
    with pytest.raises(PrecisionBudgetError):
        recommend_precision(1e-20, n=64, cond_est=1.0, strict=True)


# }}}


# {{{ 4. Live compiled C execution of cast_precision


def test_cast_precision_live_c_execution_fp64_fp32_fp16_fp32acc() -> None:
    rng = np.random.default_rng(2026)
    mat_ref = rng.standard_normal((16, 128)).astype(np.float64)
    x_ref = rng.standard_normal(128).astype(np.float64)
    expected = mat_ref @ x_ref

    # 1. FP64 specialization -> live compiled C
    mp64 = cast_precision(poly_matvec, storage="fp64", eps=1e-12, n=128)
    assert isinstance(mp64, MixedPrecisionSchedule)
    assert mp64.is_specialized and mp64.is_direct_compiled and mp64.budget_ok
    assert mp64.fact.kind == "precision-budget"
    assert mp64.fact.status == Status.DECIDED
    assert "double" in mp64.code()
    out64 = np.zeros(16, dtype=np.float64)
    mp64.compiled()(mat=mat_ref, x=x_ref, out=out64)
    rel64 = np.linalg.norm(out64 - expected) / np.linalg.norm(expected)
    assert rel64 < 1e-13

    # 2. FP32 specialization -> live compiled C
    mp32 = cast_precision(poly_matvec, storage="fp32", eps=1e-4, n=128)
    assert mp32.is_specialized and mp32.is_direct_compiled and mp32.budget_ok
    assert "float" in mp32.code()
    out32 = np.zeros(16, dtype=np.float32)
    mp32.compiled()(
        mat=mat_ref.astype(np.float32),
        x=x_ref.astype(np.float32),
        out=out32,
    )
    rel32 = np.linalg.norm(out32.astype(np.float64) - expected) / np.linalg.norm(
        expected
    )
    assert rel32 < 1e-5

    # 3. FP16 storage + FP32 accumulation -> live compiled C FP32 kernel!
    mp16 = cast_precision(poly_matvec, storage="fp16_fp32acc", eps=1e-3, n=128)
    assert mp16.is_specialized
    assert mp16.storage_fmt == "fp16" and mp16.accum_fmt == "fp32"
    assert "float" in mp16.code()
    out16 = np.zeros(16, dtype=np.float16)
    fn16 = mp16.compiled()
    fn16(mat=mat_ref.astype(np.float16), x=x_ref.astype(np.float16), out=out16)
    rel16 = np.linalg.norm(out16.astype(np.float64) - expected) / np.linalg.norm(
        expected
    )
    assert rel16 < 2e-3
    assert fn16.last_overflow_count == 0

    # 4. Also works with in-place accumulation kernel (poly_axpy) + float64 host arrays
    x_a = rng.standard_normal(64).astype(np.float64)
    y_a = rng.standard_normal(64).astype(np.float64)
    ref_y = y_a + 1.75 * x_a
    mp_axpy = cast_precision(poly_axpy, storage="fp16_fp32acc")
    y_run = y_a.copy()
    mp_axpy.compiled()(x=x_a, y=y_run, a=1.75)
    rel_axpy = np.linalg.norm(y_run - ref_y) / np.linalg.norm(ref_y)
    assert rel_axpy < 2e-3


def test_cast_precision_complex64_cuda_fp16_microscaled_and_non_poly() -> None:
    # Complex64 live compiled C
    mp_c64 = cast_precision(poly_add, storage="complex64")
    assert mp_c64.is_specialized and mp_c64.complex_mode
    x_c = np.array([1 + 2j, -3 + 0.5j, 4 - 1j], dtype=np.complex64)
    y_c = np.array([2 - 1j, 1 + 1.5j, -2 + 3j], dtype=np.complex64)
    out_c = np.zeros(3, dtype=np.complex64)
    mp_c64.compiled()(x=x_c, y=y_c, out=out_c)
    np.testing.assert_allclose(out_c, x_c + y_c, rtol=1e-6)

    # CUDA native FP16 code emission
    mp_cuda_h = cast_precision(
        poly_axpy, storage="fp16", accum="fp16", target="cuda"
    )
    cuda_src = mp_cuda_h.code()
    assert "__global__" in cuda_src

    # Micro-scaled FP8 and NVFP4 live compiled C execution via FP32 accumulation
    rng = np.random.default_rng(11)
    x = rng.standard_normal(64).astype(np.float32) * 500.0
    y = rng.standard_normal(64).astype(np.float32) * 500.0
    for fmt, tol in (("fp8_e4m3_scaled", 0.08), ("nvfp4_scaled", 0.25)):
        mp_q = cast_precision(poly_add, storage=fmt)
        out_q = np.zeros(64, dtype=np.float32)
        mp_q.compiled()(x=x, y=y, out=out_q)
        rel = np.linalg.norm(out_q - (x + y)) / np.linalg.norm(x + y)
        assert rel < tol, f"{fmt} rel={rel}"

    # Non-polymorphic @kernel wrapped cleanly with checked scaling
    x_np = rng.standard_normal(32).astype(np.float64) * 1e5
    out_np = np.zeros(32, dtype=np.float64)
    mp_nonpoly = cast_precision(
        fixed_scale, storage="fp16_fp32acc", per_block_scale=True
    )
    assert not mp_nonpoly.is_specialized
    mp_nonpoly.compiled()(x=x_np, a=2.0, out=out_np)
    rel_np = np.linalg.norm(out_np - 2.0 * x_np) / np.linalg.norm(2.0 * x_np)
    assert rel_np < 2e-3

    # Accepts Schedule and PrecisionPlan directly
    plan = recommend_precision(1e-5, n=32)
    sched = Schedule(poly_add, target="c")
    mp_from_plan = cast_precision(sched, storage=plan)
    assert mp_from_plan.storage_fmt == "fp32"
    assert json.loads(json.dumps(mp_from_plan.to_dict(), allow_nan=False))["budget_ok"]


def test_cast_precision_budget_and_overflow_checks() -> None:
    # Strict budget violation raises PrecisionBudgetError when cond_est * u > eps
    with pytest.raises(PrecisionBudgetError) as caught:
        cast_precision(
            poly_axpy,
            storage="fp16_fp32acc",
            eps=1e-4,
            cond_est=10.0,
            strict=True,
        )
    assert caught.value.fact is not None
    assert caught.value.fact.kind == "precision-budget"
    assert caught.value.fact.status == Status.REFUTED

    # Static dynamic-range overflow violation on unscaled FP16
    with pytest.raises(PrecisionBudgetError):
        cast_precision(
            poly_axpy,
            storage="fp16_fp32acc",
            per_block_scale=False,
            max_abs_est=1e5,
            strict=True,
        )

    # Enabling per_block_scale=True resolves the static overflow check
    mp_ok = cast_precision(
        poly_axpy,
        storage="fp16_fp32acc",
        per_block_scale=True,
        max_abs_est=1e5,
        strict=True,
    )
    assert mp_ok.budget_ok

    # strict=False records warning and REFUTED fact instead of raising
    mp_soft = cast_precision(
        poly_axpy,
        storage="nvfp4_scaled",
        eps=1e-3,
        cond_est=10.0,
        strict=False,
    )
    assert not mp_soft.budget_ok
    assert mp_soft.fact.status == Status.REFUTED
    assert mp_soft.warnings


# }}}


# {{{ 5. Stage-by-stage observability, tracing & culprit diagnosis


def test_trace_precision_fp16_1e5_overflow_and_per_box_rescale_fix() -> None:
    rng = np.random.default_rng(99)
    # 8 boxes x 32 entries, unit order of magnitude
    x0 = (rng.standard_normal((8, 32)) + 2.0).astype(np.float64)

    unscaled_stages = [
        ("scale_up", lambda x: x * 1e5),
        ("recover", lambda x: x * 1e-5),
    ]

    # (a) Unscaled FP16+FP32acc overflows 1e5 > 65504 at stage "scale_up"
    report_bad = trace_precision(
        unscaled_stages,
        x0,
        candidate_precision="fp16_fp32acc",
        reference_precision="fp64",
        tol=1e-3,
        auto_suggest_scaling=True,
    )
    assert isinstance(report_bad, PrecisionTraceReport)
    assert not report_bad.passed
    assert report_bad.culprit_stage == "scale_up"
    smap = report_bad.stage_map()
    assert smap["scale_up"].n_inf > 0
    assert smap["scale_up"].n_overflow_risk > 0
    assert math.isinf(smap["scale_up"].err_amplification)
    # Downstream stage inherited inf, so its own err_amplification is 1.0
    assert smap["recover"].err_amplification == pytest.approx(1.0)
    assert "per_box_scale" in smap["scale_up"].recommendations
    assert "per_box_scale" in report_bad.recommendations

    # Crisp Markdown summary and RFC-8259 safe neutral JSON export
    md = report_bad.summary()
    assert "## Precision Trace Report" in md
    assert "scale_up" in md
    assert "per_box_scale" in md
    json_str = json.dumps(report_bad.to_dict(), allow_nan=False)
    parsed = json.loads(json_str)
    assert parsed["culprit_stage"] == "scale_up"
    assert parsed["passed"] is False

    # (b) Direct per_box_rescale / per_box_unscale fixes the 1e5 FP16 overflow!
    y_big = x0 * 1e5
    y_scaled, scales = per_box_rescale(y_big, axis=-1, target_fmt="fp16")
    assert y_scaled.dtype == np.float16
    assert np.all(np.isfinite(y_scaled))
    assert float(np.max(np.abs(y_scaled))) <= 1.0 + 1e-3
    y_restored = per_box_unscale(y_scaled, scales, dtype=np.float64)
    rel_fix = np.linalg.norm(y_restored - y_big) / np.linalg.norm(y_big)
    assert rel_fix < 1e-3

    # And trace_precision with per_box_scale=True passes end-to-end!
    report_fixed = trace_precision(
        unscaled_stages,
        x0,
        candidate_precision="fp16_fp32acc",
        reference_precision="fp64",
        tol=1e-3,
        per_box_scale=True,
    )
    assert report_fixed.passed
    assert report_fixed.culprit_stage is None
    for st in report_fixed.stages:
        assert st.n_inf == 0
        assert st.n_nan == 0
        assert st.rel_l2_err < 1e-3


def test_trace_precision_pinpoints_ill_conditioned_vandermonde_culprit() -> None:
    # Build an ill-conditioned Vandermonde matrix (cond ~ 1e5)
    nodes = np.linspace(0.1, 1.0, 8, dtype=np.float64)
    vander = np.vander(nodes, increasing=True)
    cond = float(np.linalg.cond(vander))
    assert cond > 1e4

    # Ground-truth coefficients -> well-scaled RHS b = V @ c
    c_true = np.array([1.0, -0.5, 0.25, -0.1, 0.2, -0.15, 0.08, -0.04])
    b_in = vander @ c_true

    stages = {
        "prep": lambda x: 0.5 * x + 0.25,
        "vandermonde_solve": lambda x: np.linalg.solve(vander, x - 0.25),
        "postprocess": lambda x: 2.0 * x + 1.0,
    }

    report = trace_precision(
        stages,
        b_in,
        candidate_precision="fp16_fp32acc",
        reference_precision="fp64",
        tol=1e-2,
    )
    assert not report.passed
    assert report.culprit_stage == "vandermonde_solve"

    smap = report.stage_map()
    assert smap["prep"].err_amplification < 5.0
    assert smap["vandermonde_solve"].err_amplification > 50.0
    assert smap["postprocess"].err_amplification < 5.0
    assert "promote_stage_to_fp32" in smap["vandermonde_solve"].recommendations
    assert report.culprit_stats is not None
    assert report.culprit_stats.stage_name == "vandermonde_solve"

    # Promoting the computation to FP32 passes cleanly at tol=1e-2
    report_fp32 = trace_precision(
        stages,
        b_in,
        candidate_precision="fp32",
        reference_precision="fp64",
        tol=1e-2,
    )
    assert report_fp32.passed
    assert report_fp32.culprit_stage is None


def test_trace_precision_fp8_overflow_risk_underflow_and_fp16_accum() -> None:
    # FP8 overflow risk detection (> 0.5 * 448 = 224)
    x_fp8 = np.linspace(100.0, 400.0, 32, dtype=np.float64)
    rep_fp8 = trace_precision(
        [("mid", lambda x: x * 1.5)],
        x_fp8,
        candidate_precision="fp8_e4m3_scaled",
        tol=1e-2,
        unscaled_fp8=True,
    )
    st_fp8 = rep_fp8.stages[0]
    assert st_fp8.n_overflow_risk > 0
    assert "per_box_scale" in st_fp8.recommendations

    # Underflow-to-zero and subnormal telemetry in FP16
    x_tiny = np.array([1e-10, 1e-9, 1e-6, 1e-5, 1.0], dtype=np.float64)
    rep_tiny = trace_precision(
        [("tiny", lambda x: x)],
        x_tiny,
        candidate_precision="fp16_fp32acc",
        tol=1e-2,
    )
    st_tiny = rep_tiny.stages[0]
    assert st_tiny.n_underflow_to_zero == 2  # 1e-10 and 1e-9 flush to 0 in FP16
    assert st_tiny.n_subnormal >= 2  # 1e-6 and 1e-5 are subnormal in FP16 (< 6.1e-5)
    assert "per_box_scale" in st_tiny.recommendations

    # Custom FP16-accum spec triggers use_fp32_accum recommendation
    fp16_acc_spec = PrecisionSpec(
        name="fp16_fp16acc",
        storage_fmt="fp16",
        compute_fmt="fp16",
        accum_fmt="fp16",
        storage_bits=16,
        bytes_per_elem=2.0,
        exponent_bits=5,
        mantissa_bits=10,
        unit_roundoff=2.0**-11,
        accum_unit_roundoff=2.0**-11,
        max_val=65504.0,
        min_normal=2.0**-14,
        min_subnormal=2.0**-24,
        is_ieee=True,
    )
    tracer = PrecisionTracer(candidate_precision=fp16_acc_spec, tol=1e-3)
    ref = np.ones(16, dtype=np.float64)
    bad_cand = ref + 0.05
    st = tracer.record("accum_stage", bad_cand, ref)
    assert isinstance(st, StagePrecisionStats)
    assert "use_fp32_accum" in st.recommendations


def test_trace_precision_on_loopty_pipeline() -> None:
    pipe = Pipeline(
        "two_stage_scale_shift",
        stages=[
            Stage(
                fixed_scale,
                args={"x": "x", "a": "a", "out": "tmp"},
                name="scale_stage",
            ),
            Stage(
                fixed_shift,
                args={"x": "tmp", "b": "b", "out": "y"},
                name="shift_stage",
            ),
        ],
        inputs=("x", "a", "b"),
        outputs=("y",),
    )

    rng = np.random.default_rng(5)
    x = rng.standard_normal(32).astype(np.float64) + 2.0

    # Well-scaled Pipeline passes in FP16+FP32acc
    rep_ok = trace_precision(
        pipe,
        {"x": x, "a": 2.0, "b": 0.5},
        candidate_precision="fp16_fp32acc",
        tol=2e-3,
    )
    assert rep_ok.passed
    assert [s.stage_name for s in rep_ok.stages] == ["scale_stage", "shift_stage"]
    assert [s.tensor_name for s in rep_ok.stages] == ["tmp", "y"]

    # Overflowing Pipeline (a=5e4, x~2 -> tmp~1e5 > 65504) pinpoints "scale_stage"
    rep_ovf = trace_precision(
        pipe,
        {"x": x, "a": 5e4, "b": 1.0},
        candidate_precision="fp16_fp32acc",
        tol=1e-3,
    )
    assert not rep_ovf.passed
    assert rep_ovf.culprit_stage == "scale_stage"
    assert "per_box_scale" in rep_ovf.recommendations

    # Enabling per_box_scale=True fixes the Loopty Pipeline trace cleanly!
    rep_ovf_fixed = trace_precision(
        pipe,
        {"x": x, "a": 5e4, "b": 1.0},
        candidate_precision="fp16_fp32acc",
        tol=2e-3,
        per_box_scale=True,
    )
    assert rep_ovf_fixed.passed


# }}}


# {{{ 8. Exact-Fraction Higham roundoff & dynamic-range decision procedures


def test_exact_fraction_roundoff_and_dot_error_bound() -> None:
    """Exact Fraction unit_roundoff, gamma_n, and mixed vs homogeneous dot bounds."""
    from fractions import Fraction

    from loopty.verify.precision import dot_error_bound, gamma_n

    fp64 = PRECISION_SPECS["fp64"]
    fp32 = PRECISION_SPECS["fp32"]
    fp16 = PRECISION_SPECS["fp16_fp32acc"]

    assert fp64.exact_unit_roundoff == Fraction(1, 1 << 53)
    assert fp32.exact_unit_roundoff == Fraction(1, 1 << 24)
    assert fp16.exact_unit_roundoff == Fraction(1, 1 << 11)
    assert fp16.exact_machine_epsilon == Fraction(1, 1 << 10)
    assert fp16.exact_max_finite == Fraction(65504, 1)
    assert fp16.exact_min_normal == Fraction(1, 1 << 14)

    # gamma_n exact identity and divergence refusal
    assert gamma_n(0, Fraction(1, 16)) == Fraction(0)
    assert gamma_n(4, Fraction(1, 16)) == Fraction(1, 3)
    with pytest.raises(ValueError, match="diverges"):
        gamma_n(2048, fp16.exact_unit_roundoff)

    # Empty dot product has 0 bound
    assert dot_error_bound(0, "fp16", "fp32") == Fraction(0)

    # Mixed FP16->FP32 accumulation beats homogeneous FP16->FP16 dramatically
    b_mixed = dot_error_bound(128, "fp16", "fp32")
    b_homog = dot_error_bound(128, "fp16")
    assert isinstance(b_mixed, Fraction)
    assert isinstance(b_homog, Fraction)
    expected_mixed = Fraction(1, 1 << 11) + gamma_n(128, Fraction(1, 1 << 24))
    assert b_mixed == expected_mixed
    assert b_mixed < b_homog / 100


def test_dynamic_range_safe_decided_refuted_and_suggested_scale() -> None:
    """dynamic_range_safe emits exact DECIDED/REFUTED Facts and rescale factors."""
    from fractions import Fraction

    from loopty.verify.precision import dynamic_range_safe

    # Safe FP16 range
    f_ok = dynamic_range_safe(1024, Fraction(1, 1024), "fp16", name="qk_scores")
    assert f_ok.kind == "dynamic-range"
    assert f_ok.status.name == "DECIDED"
    assert f_ok.provenance["overflow"] is False
    assert f_ok.provenance["underflow"] is False
    assert f_ok.provenance["overflow_headroom"] == Fraction(65504, 1024)

    # Overflow in FP16 -> REFUTED with exact power-of-two suggested_scale that fixes it
    f_ovf = dynamic_range_safe(100_000, Fraction(1, 10), "fp16", name="big_field")
    assert f_ovf.status.name == "REFUTED"
    assert f_ovf.provenance["overflow"] is True
    assert f_ovf.provenance["rescaling_feasible"] is True
    s_fix = f_ovf.provenance["suggested_scale"]
    assert isinstance(s_fix, Fraction) and s_fix > 1
    f_fixed = dynamic_range_safe(
        100_000, Fraction(1, 10), "fp16", scale=s_fix, name="big_field"
    )
    assert f_fixed.status.name == "DECIDED"

    # Underflow in FP16 -> REFUTED with suggested_scale < 1
    f_und = dynamic_range_safe(Fraction(1, 100), Fraction(1, 1 << 20), "fp16")
    assert f_und.status.name == "REFUTED"
    assert f_und.provenance["underflow"] is True
    assert f_und.provenance["rescaling_feasible"] is True

    # Impossible dynamic range exceeding FP16's entire normal span -> infeasible witness
    f_imp = dynamic_range_safe(1e6, 1e-6, "fp16")
    assert f_imp.status.name == "REFUTED"
    assert f_imp.provenance["rescaling_feasible"] is False
    assert f_imp.provenance["suggested_scale"] is None


def test_check_precision_budget_and_select_minimal_precision() -> None:
    """check_precision_budget & select_minimal_precision certify Fraction pairs."""
    from fractions import Fraction

    from loopty.verify.precision import check_precision_budget, select_minimal_precision

    # Mixed FP16->FP32 passes 1e-3 at n=128; homogeneous FP16->FP16 fails
    f_pass = check_precision_budget(1e-3, n=128, fmt_in="fp16", fmt_acc="fp32")
    assert f_pass.kind == "precision-budget"
    assert f_pass.status.name == "DECIDED"
    assert isinstance(f_pass.provenance["headroom"], Fraction)

    f_fail = check_precision_budget(1e-3, n=128, fmt_in="fp16", fmt_acc="fp16")
    assert f_fail.status.name == "REFUTED"
    assert f_fail.provenance["diverged"] is False
    assert f_fail.provenance["violation_ratio"] > 1

    # Divergence witness instead of raising when n * u_acc >= 1
    f_div = check_precision_budget(1e-1, n=4096, fmt_in="fp16", fmt_acc="fp16")
    assert f_div.status.name == "REFUTED"
    assert f_div.provenance["diverged"] is True

    # select_minimal_precision picks narrowest safe pair across tolerances
    in_lo, acc_lo, fact_lo = select_minimal_precision(0.3, n=64)
    assert (in_lo.name, acc_lo.name) == ("nvfp4_scaled", "fp32")
    assert fact_lo.status.name == "DECIDED"

    in_fp8, acc_fp8, _ = select_minimal_precision(0.08, n=64)
    assert (in_fp8.name, acc_fp8.name) == ("fp8_e4m3_scaled", "fp32")

    in_bf16, acc_bf16, _ = select_minimal_precision(1e-2, n=64)
    assert (in_bf16.name, acc_bf16.name) == ("bf16_fp32acc", "fp32")

    in_fp16, acc_fp16, _ = select_minimal_precision(1e-3, n=64)
    assert (in_fp16.name, acc_fp16.name) == ("fp16_fp32acc", "fp32")

    in_fp32, acc_fp32, _ = select_minimal_precision(1e-5, n=64)
    assert (in_fp32.name, acc_fp32.name) == ("fp32", "fp32")

    in_fp64, acc_fp64, _ = select_minimal_precision(1e-12, n=64)
    assert (in_fp64.name, acc_fp64.name) == ("fp64", "fp64")

    # Custom candidate pair resolution by string alias + impossible budget refusal
    c_in, c_acc, c_fact = select_minimal_precision(
        1e-3, n=128, candidates=[("fp16", "fp16"), ("fp16", "fp32")]
    )
    assert (c_in.name, c_acc.name) == ("fp16_fp32acc", "fp32")
    assert c_fact.status.name == "DECIDED"

    with pytest.raises(ValueError, match="no candidate satisfies"):
        select_minimal_precision(1e-20, n=64)


# }}}
