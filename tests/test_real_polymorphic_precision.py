# ruff: noqa: F821
"""Tests for Real-polymorphic kernels/stdlib.ml and checked precision transforms."""

from __future__ import annotations

import json

import numpy as np
import pytest
from lanky.ledger import Status

from loopty import (
    Arr,
    Fin,
    PrecisionBudgetError,
    PrecisionReport,
    Real,
    Schedule,
    StagePrecisionReport,
    decided_facts,
    dims,
    emit_code,
    kernel,
    reduce_sum,
    trace_precision,
)
from loopty.backends.wasm import emit_wasm_c
from loopty.pipeline.arena import LoopStage, Pipeline, Stage
from loopty.stdlib import ml

# ---------------------------------------------------------------------------
# 1. Bare Real @kernel polymorphism (params, scalar Real, body-local Real)
# ---------------------------------------------------------------------------

_n, _k = dims("n k")


@kernel
def _bare_real_affine(
    x: Arr[Fin[_n], Fin[_k], Real],
    w: Arr[Fin[_k], Real],
    scale: Real,
    out: Arr[Fin[_n], Real],
):
    tmp: Arr[Fin[_n], Real]
    for i in out.dom:
        tmp[i] = reduce_sum(x[i, j] * w[j] for j in x.dom[i])
        out[i] = scale * tmp[i] + 0.5


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.float16])
def test_bare_real_kernel_runs_natively_on_fp64_fp32_fp16(dtype) -> None:
    rng = np.random.default_rng(11)
    x = rng.standard_normal((4, 6)).astype(dtype)
    w = rng.standard_normal((6,)).astype(dtype)
    out = np.zeros((4,), dtype=dtype)
    _bare_real_affine(x, w, 1.5, out)
    ref = (1.5 * (x.astype(np.float64) @ w.astype(np.float64)) + 0.5).astype(dtype)
    tol = 2e-2 if dtype is np.float16 else 1e-5
    np.testing.assert_allclose(out, ref, rtol=tol, atol=tol)
    assert out.dtype == np.dtype(dtype)


def test_bare_real_kernel_traces_cleanly_and_refines_across_targets() -> None:
    facts = decided_facts(_bare_real_affine.term)
    assert facts and all(f.status is not Status.REFUTED for f in facts)

    # Uniform fp32 lowering on C emits float-only code with zero double promotions
    s32 = Schedule(_bare_real_affine, target="c").precision(
        "fp32", bounds=(-5.0, 5.0), tol=1e-4, reduction_len=6
    )
    assert s32.precision_report().passed
    c32 = emit_code(s32)
    assert "float" in c32 and "double" not in c32

    x32 = np.array([[1.0, -2.0, 0.5], [0.25, 1.5, -1.0]], dtype=np.float32)
    w32 = np.array([0.5, -0.25, 1.0], dtype=np.float32)
    out32 = np.zeros(2, dtype=np.float32)
    s32.compiled()(x=x32, w=w32, scale=np.float32(2.0), out=out32)
    np.testing.assert_allclose(out32, 2.0 * (x32 @ w32) + 0.5, rtol=1e-5)

    # OpenCL and CUDA native fp16 storage + fp32 accumulation lowering
    ocl16 = Schedule(_bare_real_affine, target="opencl").precision(
        "fp16", accum="fp32", bounds=(-4.0, 4.0), tol=1e-2, reduction_len=6
    )
    ocl_c = emit_code(ocl16)
    assert "vload_half" in ocl_c and "vstore_half" in ocl_c

    cu16 = Schedule(_bare_real_affine, target="cuda").precision(
        "fp16", accum="fp32", bounds=(-4.0, 4.0), tol=1e-2, reduction_len=6
    )
    cu_c = emit_code(cu16)
    assert "__half2float" in cu_c


def test_kernel_refine_precision_caching_and_validation() -> None:
    k1 = _bare_real_affine.refine_precision("fp32", accum="fp64")
    k2 = _bare_real_affine.refine_precision(np.float32, accum=np.float64)
    assert k1 is k2
    assert k1.arg_types["x"].dtype is np.float32
    assert k1.local_types["tmp"].dtype is np.float32

    # Mixed per-array override
    km = _bare_real_affine.refine_precision({"x": "fp32", "out": "fp64"}, accum="fp64")
    assert km.arg_types["x"].dtype is np.float32
    assert km.arg_types["out"].dtype is np.float64

    # Unknown name refused
    with pytest.raises(KeyError, match="no parameter or local array"):
        _bare_real_affine.refine_precision({"does_not_exist": "fp32"})

    # Non-floating integer/index parameter refused
    with pytest.raises(TypeError, match="non-floating"):
        ml.embedding_lookup_i8.refine_precision({"token_ids": "fp16"})
    with pytest.raises(TypeError, match="non-floating"):
        ml.compact_rows.refine_precision({"keep_mask": "fp32"})


# ---------------------------------------------------------------------------
# 2. stdlib.ml Real polymorphism across fp64, fp32, fp16, bf16, and W7A8
# ---------------------------------------------------------------------------


def test_stdlib_ml_default_spec_is_real_and_preserves_exact_int_arrays() -> None:
    assert ml.linear.term.array_types["x"].dtype == Real
    assert ml.linear.term.array_types["out"].dtype == Real
    assert ml.layernorm.term.array_types["x"].dtype == Real
    assert ml.layernorm.local_types["mu"].dtype == Real
    assert ml.multi_head_attention.term.array_types["q"].dtype == Real
    assert ml.multi_head_attention.local_types["scores"].dtype == Real
    assert ml.gelu.term.array_types["x"].dtype == Real
    assert ml.pooler_tanh_classifier.term.array_types["probs"].dtype == Real

    # Exact integer / index arrays remain exact
    assert ml.embedding_lookup_i8.term.array_types["we_q"].dtype is np.int8
    assert ml.quant_row_i8.term.array_types["x_q"].dtype is np.int8
    assert ml.quant_row_i8.term.array_types["x_sum"].dtype is np.int32
    assert ml.top_k_mask.term.array_types["keep_mask"].dtype is np.int32


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.float16])
def test_stdlib_ml_native_polymorphism_fp64_fp32_fp16(dtype) -> None:
    rng = np.random.default_rng(77)
    tol = 3e-2 if dtype is np.float16 else 1e-5

    # ml.linear
    x = rng.standard_normal((3, 5)).astype(dtype)
    w = rng.standard_normal((4, 5)).astype(dtype)
    b = rng.standard_normal((4,)).astype(dtype)
    out = np.zeros((3, 4), dtype=dtype)
    ml.linear(x, w, b, out)
    ref = (x.astype(np.float64) @ w.astype(np.float64).T + b.astype(np.float64)).astype(
        dtype
    )
    np.testing.assert_allclose(out, ref, rtol=tol, atol=tol)

    # ml.layernorm
    d = 5
    wt = rng.standard_normal((d,)).astype(dtype)
    bs = rng.standard_normal((d,)).astype(dtype)
    ln_out = np.zeros_like(x)
    ml.layernorm(x, wt, bs, dtype(1.0 / d), dtype(1e-4), ln_out)
    xf = x.astype(np.float64)
    mu = xf.mean(axis=-1, keepdims=True)
    var = ((xf - mu) ** 2).mean(axis=-1, keepdims=True)
    ref_ln = (
        (xf - mu) / np.sqrt(var + 1e-4) * wt.astype(np.float64) + bs.astype(np.float64)
    ).astype(dtype)
    np.testing.assert_allclose(ln_out, ref_ln, rtol=tol, atol=tol)

    # ml.gelu
    g_out = np.zeros_like(x)
    ml.gelu(x, g_out)
    ref_g = (
        0.5 * xf * (1.0 + np.tanh(0.7978845608 * (xf + 0.044715 * (xf**3))))
    ).astype(dtype)
    np.testing.assert_allclose(g_out, ref_g, rtol=tol, atol=tol)

    # ml.multi_head_attention
    q = rng.standard_normal((3, 2, 4)).astype(dtype)
    k = rng.standard_normal((3, 2, 4)).astype(dtype)
    v = rng.standard_normal((3, 2, 4)).astype(dtype)
    mha_out = np.zeros_like(q)
    ml.multi_head_attention(q, k, v, dtype(1.0 / np.sqrt(4)), mha_out)
    sc = (
        np.einsum("ihd,jhd->hij", q.astype(np.float64), k.astype(np.float64))
        / np.sqrt(4)
    )
    sc -= sc.max(axis=-1, keepdims=True)
    pr = np.exp(sc)
    pr /= pr.sum(axis=-1, keepdims=True)
    ref_mha = np.einsum("hij,jhd->ihd", pr, v.astype(np.float64)).astype(dtype)
    np.testing.assert_allclose(mha_out, ref_mha, rtol=tol, atol=tol)


def test_stdlib_ml_lowered_fp64_fp32_fp16_fp32acc_bf16_and_w7a8() -> None:
    rng = np.random.default_rng(123)
    nt, k, m = 4, 16, 8
    x64 = (rng.standard_normal((nt, k)) * 0.5).astype(np.float64)
    w64 = (rng.standard_normal((m, k)) * 0.5).astype(np.float64)
    b64 = (rng.standard_normal((m,)) * 0.1).astype(np.float64)
    ref = x64 @ w64.T + b64[None, :]
    bnds = {"x": (-4.0, 4.0), "w": (-4.0, 4.0), "b": (-1.0, 1.0)}

    # fp64
    s64 = Schedule(ml.linear, target="c").precision(
        "fp64", bounds=bnds, tol=1e-12, reduction_len=k
    )
    out64 = np.zeros((nt, m), dtype=np.float64)
    s64.compiled()(x=x64, w=w64, b=b64, out=out64)
    np.testing.assert_allclose(out64, ref, rtol=1e-12, atol=1e-12)
    assert s64.precision_report().memory_savings_vs_fp64 == pytest.approx(0.0)

    # fp32
    s32 = Schedule(ml.linear, target="c").precision(
        "fp32", bounds=bnds, tol=1e-4, reduction_len=k
    )
    out32 = np.zeros((nt, m), dtype=np.float32)
    s32.compiled()(
        x=x64.astype(np.float32),
        w=w64.astype(np.float32),
        b=b64.astype(np.float32),
        out=out32,
    )
    np.testing.assert_allclose(out32, ref, rtol=1e-5, atol=1e-5)
    assert s32.precision_report().memory_savings_vs_fp64 == pytest.approx(0.5)

    # fp16 + fp32-accum
    s16 = Schedule(ml.linear, target="c").precision(
        "fp16", accum="fp32", bounds=bnds, tol=1e-2, reduction_len=k
    )
    out16 = np.zeros((nt, m), dtype=np.float32)
    s16.compiled()(
        x=x64.astype(np.float32),
        w=w64.astype(np.float32),
        b=b64.astype(np.float32),
        out=out16,
    )
    np.testing.assert_allclose(out16, ref, rtol=1e-2, atol=1e-2)
    rep16 = s16.precision_report()
    assert rep16.storage_fmt == "fp16"
    assert rep16.accum_fmt == "fp32"
    assert rep16.memory_savings_vs_fp64 == pytest.approx(0.75)

    # bf16 + fp32-accum
    sbf = Schedule(ml.linear, target="c").precision(
        "bf16", accum="fp32", bounds=bnds, tol=5e-2, reduction_len=k
    )
    out_bf = np.zeros((nt, m), dtype=np.float32)
    sbf.compiled()(
        x=x64.astype(np.float32),
        w=w64.astype(np.float32),
        b=b64.astype(np.float32),
        out=out_bf,
    )
    np.testing.assert_allclose(out_bf, ref, rtol=5e-2, atol=5e-2)

    # W7A8 quantization still composes cleanly on polymorphic ml.linear
    qsched = Schedule(ml.linear, target="wasm").quantize("w", "W7A8", k_tile=16)
    assert qsched.schedule.buildable == (True, "")
    assert "void linear_w7a8(" in emit_wasm_c(qsched.schedule)


def test_layernorm_and_mha_precision_lowering_and_schedule_chaining() -> None:
    rng = np.random.default_rng(42)
    # LayerNorm in fp16 + fp32-accum
    s_ln = Schedule(ml.layernorm, target="c").precision(
        "fp16", accum="fp32", bounds=(-3.0, 3.0), tol=1e-2, reduction_len=8
    )
    assert s_ln.precision_report().passed
    x = rng.standard_normal((3, 8)).astype(np.float32)
    wt = np.ones(8, dtype=np.float32)
    bs = np.zeros(8, dtype=np.float32)
    out = np.zeros_like(x)
    s_ln.compiled()(
        x=x,
        weight=wt,
        bias=bs,
        inv_d=np.float32(1.0 / 8.0),
        eps=np.float32(1e-5),
        out=out,
    )
    ref = (x - x.mean(axis=-1, keepdims=True)) / np.sqrt(
        x.var(axis=-1, keepdims=True) + 1e-5
    )
    np.testing.assert_allclose(out, ref, rtol=2e-2, atol=2e-2)

    # MHA fused + contracted + precision("fp32") and precision("fp16", accum="fp32")
    mha32 = ml.schedule_mha(ml.multi_head_attention, target="c").precision(
        "fp32", bounds=(-2.0, 2.0), tol=1e-4, reduction_len=8
    )
    assert mha32.buildable == (True, "")
    assert mha32.precision_report().passed
    q = rng.standard_normal((4, 2, 8)).astype(np.float32)
    k = rng.standard_normal((4, 2, 8)).astype(np.float32)
    v = rng.standard_normal((4, 2, 8)).astype(np.float32)
    mha_out = np.zeros_like(q)
    mha32.compiled()(
        q=q, k=k, v=v, inv_sqrt_d=np.float32(1.0 / np.sqrt(8)), out=mha_out
    )
    assert np.all(np.isfinite(mha_out))

    # Tiling before OR after .precision(...) works identically
    s_before = (
        Schedule(ml.linear, target="c")
        .tile(ml.linear.p, ml.linear.o, 2, 2)
        .precision("fp32", bounds=(-2.0, 2.0), tol=1e-4, reduction_len=8)
    )
    s_after = (
        Schedule(ml.linear, target="c")
        .precision("fp32", bounds=(-2.0, 2.0), tol=1e-4, reduction_len=8)
        .tile(ml.linear.p, ml.linear.o, 2, 2)
    )
    assert s_before.buildable == (True, "")
    assert s_after.buildable == (True, "")


def test_mixed_per_array_precision_and_auto_selection() -> None:
    # Per-array mixed precision: fp16 inputs/weights, fp32 bias/output, fp32 accum
    s_mix = Schedule(ml.linear, target="c").precision(
        {"x": "fp16", "w": "fp16", "b": "fp32", "out": "fp32"},
        accum="fp32",
        bounds={"x": (-4.0, 4.0), "w": (-2.0, 2.0), "b": (-1.0, 1.0)},
        tol=1e-2,
        reduction_len=16,
    )
    rep = s_mix.precision_report()
    assert rep.passed
    assert rep.storage_fmt == "mixed"
    assert rep.accum_fmt == "fp32"
    assert rep.stages[0].array_formats == {
        "x": "fp16",
        "w": "fp16",
        "b": "fp32",
        "out": "fp32",
    }

    # Tolerance-driven auto-selection
    s_tight = Schedule(ml.linear, target="c").precision(
        "auto", tol=1e-12, bounds=(-5.0, 5.0), reduction_len=64
    )
    assert s_tight.precision_report().storage_fmt == "fp64"

    s_med = Schedule(ml.linear, target="c").precision(
        "auto", tol=1e-5, bounds=(-5.0, 5.0), reduction_len=64
    )
    assert s_med.precision_report().storage_fmt == "fp32"

    s_loose = Schedule(ml.linear, target="c").precision(
        "auto", tol=1e-2, bounds=(-5.0, 5.0), reduction_len=64
    )
    assert s_loose.precision_report().storage_fmt == "fp16"
    assert s_loose.precision_report().accum_fmt == "fp32"

    # Large dynamic range forces auto-selection to skip fp16 even with loose tol
    s_wide = Schedule(ml.linear, target="c").precision(
        "auto", tol=1e-2, bounds=(-1e5, 1e5), reduction_len=16
    )
    assert s_wide.precision_report().storage_fmt == "fp32"

    # auto without tol raises ValueError
    with pytest.raises(ValueError, match="tol"):
        Schedule(ml.linear, target="c").precision("auto")


# ---------------------------------------------------------------------------
# 3. Negative soundness tests: unsafe precision drops MUST be refused!
# ---------------------------------------------------------------------------


def test_refuses_fp16_dynamic_range_overflow() -> None:
    with pytest.raises(PrecisionBudgetError, match="overflow"):
        Schedule(ml.linear, target="c").precision(
            "fp16", accum="fp32", bounds=(-1e5, 1e5), reduction_len=16
        )


def test_refuses_fp16_interval_propagated_dot_product_overflow() -> None:
    # Each input fits in fp16 (<= 100), but sum of 128 products reaches 1.28e6 > 65504!
    with pytest.raises(PrecisionBudgetError, match="overflow"):
        Schedule(ml.linear, target="c").precision(
            "fp16",
            accum="fp32",
            bounds={"x": (-100.0, 100.0), "w": (-100.0, 100.0), "b": (-1.0, 1.0)},
            reduction_len=128,
        )

    # Keeping out in fp32 while inputs are fp16 succeeds because inputs fit in fp16
    # and output is stored in fp32!
    s_ok = Schedule(ml.linear, target="c").precision(
        {"x": "fp16", "w": "fp16", "b": "fp32", "out": "fp32"},
        accum="fp32",
        bounds={"x": (-100.0, 100.0), "w": (-100.0, 100.0), "b": (-1.0, 1.0)},
        reduction_len=128,
        tol=1e-2,
    )
    assert s_ok.precision_report().passed


def test_refuses_fp16_underflow_into_subnormals() -> None:
    # 1e-7 < fp16 min_normal (2^-14 ~= 6.1e-5)
    with pytest.raises(PrecisionBudgetError, match="underflow"):
        Schedule(ml.gelu, target="c").precision("fp16", bounds=(1e-7, 1e-6))


def test_refuses_narrow_fp16_reduction_accumulator() -> None:
    # Catastrophic divergence: K=4096 * u_fp16 (2^-11) = 2.0 >= 1
    with pytest.raises(PrecisionBudgetError, match="fp32"):
        Schedule(ml.linear, target="c").precision(
            "fp16", accum="fp16", reduction_len=4096
        )

    # Exceeds tolerance: K=256 * eps_fp16 = 0.25 > tol=1e-2
    with pytest.raises(PrecisionBudgetError, match="fp32"):
        Schedule(ml.linear, target="c").precision(
            "fp16", accum="fp16", reduction_len=256, tol=1e-2
        )

    # Same K=256, tol=1e-2 with accum="fp32" succeeds!
    s_safe = Schedule(ml.linear, target="c").precision(
        "fp16", accum="fp32", reduction_len=256, tol=1e-2
    )
    assert s_safe.precision_report().passed
    assert any(
        f.kind == "reduction-accum-width" and f.status is Status.DECIDED
        for f in s_safe.facts()
    )


def test_refuses_precision_exceeding_tol_and_non_strict_inspection() -> None:
    with pytest.raises(PrecisionBudgetError):
        Schedule(ml.linear, target="c").precision(
            "fp16", accum="fp32", tol=1e-5, reduction_len=64
        )

    # Non-strict mode returns a report with passed=False and REFUTED facts
    s_ns = Schedule(ml.linear, target="c").precision(
        "fp16", accum="fp32", tol=1e-5, reduction_len=64, strict=False
    )
    rep = s_ns.precision_report()
    assert not rep.passed
    assert any(f.status is Status.REFUTED for f in rep.facts)
    assert rep.recommendations


# ---------------------------------------------------------------------------
# 4. Pipeline.precision(...), PrecisionReport, and trace_precision(...)
# ---------------------------------------------------------------------------


def _make_ml_pipeline() -> Pipeline:
    return Pipeline(
        "mlp_block",
        [
            Stage(
                Schedule(ml.linear, target="c"),
                args={"x": "x", "w": "w", "b": "b", "out": "h"},
                name="proj",
            ),
            Stage(
                Schedule(ml.layernorm, target="c"),
                args={
                    "x": "h",
                    "weight": "ln_w",
                    "bias": "ln_b",
                    "inv_d": 1.0 / 8.0,
                    "eps": 1e-5,
                    "out": "h_ln",
                },
                name="norm",
            ),
            Stage(
                Schedule(ml.gelu, target="c"),
                args={"x": "h_ln", "out": "y"},
                name="act",
            ),
        ],
        inputs=("x", "w", "b", "ln_w", "ln_b"),
        outputs=("y",),
        size_hints={"nt": 4, "k": 16, "m": 8, "d": 8},
    )


def test_pipeline_precision_uniform_mixed_auto_and_report() -> None:
    pipe = _make_ml_pipeline()
    bnds = {
        "x": (-2.0, 2.0),
        "w": (-1.0, 1.0),
        "b": (-0.5, 0.5),
        "ln_w": (-2.0, 2.0),
        "ln_b": (-0.5, 0.5),
    }

    # Default report before calling .precision(...)
    rep0 = pipe.precision_report()
    assert isinstance(rep0, PrecisionReport)
    assert rep0.storage_fmt == "fp64"
    assert len(rep0.stages) == 3

    # Uniform fp32
    p32 = pipe.precision("fp32", bounds=bnds, tol=1e-4)
    rep32 = p32.precision_report()
    assert rep32.passed
    assert rep32.storage_fmt == "fp32"
    assert rep32.memory_savings_vs_fp64 == pytest.approx(0.5)
    assert rep32.stage_map()["proj"].reduction_length == 16
    assert rep32.stage_map()["act"].reduction_length == 1
    assert "VERIFIED" in rep32.summary()
    # JSON round-trip
    payload = json.loads(json.dumps(rep32.to_dict()))
    assert payload["passed"] is True
    assert len(payload["stages"]) == 3

    # Per-stage mixed precision (norm stays fp32, proj/act use fp16 + fp32 accum)
    pmix = pipe.precision(
        {"norm": "fp32", "*": "fp16"}, accum="fp32", bounds=bnds, tol=1e-2
    )
    repmix = pmix.precision_report()
    assert repmix.passed
    assert repmix.storage_fmt == "mixed"
    assert repmix.stage_map()["proj"].storage_fmt == "fp16"
    assert repmix.stage_map()["norm"].storage_fmt == "fp32"
    assert repmix.stage_map()["act"].storage_fmt == "fp16"

    # Auto selection
    pauto = pipe.precision("auto", tol=1e-5, bounds=bnds)
    assert pauto.precision_report().passed
    assert pauto.precision_report().storage_fmt == "fp32"


def test_pipeline_precision_refuses_downstream_overflow() -> None:
    pipe = Pipeline(
        "two_linears",
        [
            Stage(
                Schedule(ml.linear, target="c"),
                args={"x": "x", "w": "w1", "b": "b1", "out": "h"},
                name="lin1",
            ),
            Stage(
                Schedule(ml.linear, target="c"),
                args={"x": "h", "w": "w2", "b": "b2", "out": "y"},
                name="lin2",
            ),
        ],
        inputs=("x", "w1", "b1", "w2", "b2"),
        outputs=("y",),
        size_hints={"nt": 2, "k": 32, "m": 32},
    )
    # Stage 1 output h reaches 32 * 20 * 20 = 12800 (fits in fp16),
    # but Stage 2 output y reaches 32 * 12800 * 10 = 4.096e6 > 65504 -> REFUSED!
    with pytest.raises(PrecisionBudgetError, match="lin2"):
        pipe.precision(
            "fp16",
            accum="fp32",
            bounds={
                "x": (-20.0, 20.0),
                "w1": (-20.0, 20.0),
                "b1": (-1.0, 1.0),
                "w2": (-10.0, 10.0),
                "b2": (-1.0, 1.0),
            },
        )


def test_pipeline_precision_with_loop_stage_and_trace_precision() -> None:
    pipe = Pipeline(
        "loop_gelu",
        [
            LoopStage(
                "r",
                2,
                [
                    Stage(
                        Schedule(ml.gelu, target="c"),
                        args={"x": "x", "out": "y"},
                        name="gelu_step",
                    )
                ],
                name="repeat",
            )
        ],
        inputs=("x",),
        outputs=("y",),
        size_hints={"nt": 3, "k": 4},
    )
    p16 = pipe.precision("fp16", bounds=(-3.0, 3.0), tol=1e-2)
    rep = p16.precision_report()
    assert rep.passed
    assert isinstance(rep.stages[0], StagePrecisionReport)

    # trace_precision on single kernel, Schedule, and Pipeline
    rng = np.random.default_rng(9)
    x = rng.standard_normal((4, 8)).astype(np.float64)
    w = rng.standard_normal((6, 8)).astype(np.float64)
    b = rng.standard_normal((6,)).astype(np.float64)
    out = np.zeros((4, 6), dtype=np.float64)

    tr_k = trace_precision(
        ml.linear,
        {"x": x, "w": w, "b": b, "out": out},
        candidate_precision="fp16",
        tol=1e-2,
    )
    assert tr_k.passed

    tr_s = trace_precision(
        Schedule(ml.linear, target="c"),
        {"x": x, "w": w, "b": b, "out": out},
        candidate_precision="fp16",
        tol=1e-2,
    )
    assert tr_s.passed
