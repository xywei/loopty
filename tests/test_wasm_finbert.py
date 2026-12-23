"""Tests for the verified Wasm Relaxed-SIMD 12-layer FinBERT edge sentiment engine."""

from __future__ import annotations

import shutil

import numpy as np
import pytest

from loopty.backends.wasm import detect_wasm_toolchain, inspect_wasm_binary

HAS_TOOLCHAIN = detect_wasm_toolchain() is not None
HAS_NODE = shutil.which("node") is not None


def test_finbert_formal_verification_zero_refuted() -> None:
    """All 11 FinBERT / MiniLM-L12-H384 kernels check with 0 REFUTED."""
    from examples import wasm_finbert_worker as fb

    summary = fb.verification_summary()
    assert summary.get("REFUTED", 0) == 0
    assert summary.get("ASSUMED", 0) + summary.get("DECIDED", 0) > 0


def test_finbert_cls_only_layer12_exactness_numpy() -> None:
    """Exact [CLS]-only Layer 12 matches full-sequence Layer 12 to < 1e-6."""
    from examples import wasm_finbert_worker as fb

    for cfg in (fb.TINY_FINBERT_Q4, fb.TINY_FINBERT_Q8):
        model = fb.init_random_finbert(cfg, seed=21)
        for seq_len in (5, 11, 12, 16):
            toks = [1] + [10 + i for i in range(seq_len - 2)] + [2]
            logits_full, probs_full = fb.finbert_classify_numpy(
                model, toks, cls_only_last=False
            )
            logits_cls, probs_cls = fb.finbert_classify_numpy(
                model, toks, cls_only_last=True
            )
            np.testing.assert_allclose(logits_cls, logits_full, rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(probs_cls, probs_full, rtol=1e-6, atol=1e-6)


def test_finbert_wordpiece_and_market_impact_score() -> None:
    """WordPiece tokenization and -100..+100 market impact score work cleanly."""
    from examples import wasm_finbert_worker as fb

    vocab = {
        "[UNK]": 100,
        "[CLS]": 101,
        "[SEP]": 102,
        "nvidia": 200,
        "beats": 201,
        "rev": 202,
        "##enue": 203,
    }
    assert fb.wordpiece_tokenize("NVIDIA beats revenue!", vocab) == [
        101,
        200,
        201,
        202,
        203,
        100,
        102,
    ]
    pos = fb.market_impact_score(np.array([0.05, 0.20, 0.75], dtype=np.float32))
    assert pos["label"] == "positive"
    assert pos["score"] == 70
    neg = fb.market_impact_score(np.array([0.82, 0.13, 0.05], dtype=np.float32))
    assert neg["label"] == "negative"
    assert neg["score"] == -77


def test_finbert_declarative_surgery_plan() -> None:
    """Declarative FinBERT surgery proves ISL [CLS] slicing + 10ms budget fit."""
    from examples import wasm_finbert_worker as fb

    surgery = fb.build_finbert_surgery_plan(
        seq_len=14, max_ms=10.0, max_mem_mb=128.0, cls_only_last=True
    )
    bp = surgery["budget_plan"]
    sr = surgery["slice_report"]
    wf = surgery["waterfall_schedule"]
    ap = surgery["arena_plan"]
    assert bp.fits
    assert bp.est_ms <= 10.0
    assert bp.est_mem_mb <= 128.0
    assert sr is not None and sr.verified and sr.flop_reduction_ratio > 0.0
    assert ap.arena_bytes < ap.naive_scratch_bytes
    assert wf.partition_fact.status.name == "DECIDED"
    assert wf.disjoint_fact.status.name == "DECIDED"


@pytest.mark.skipif(
    not (HAS_TOOLCHAIN and HAS_NODE),
    reason="Requires wasm32 toolchain and Node.js",
)
@pytest.mark.parametrize("relaxed_simd", [True, False])
def test_finbert_kbatch_gemm_parity_all_token_counts(relaxed_simd: bool) -> None:
    """Auto-fused kbatch Q4/Q8 GEMMs match NumPy across all tile/tail token counts."""
    from examples import wasm_finbert_worker as fb

    mod = fb.compile_finbert_wasm(
        simd128=True, relaxed_simd=relaxed_simd, fast_math=True
    )
    assert "loopty_wasm_dot4_u4_i8_32_kbatch(" in mod.c_source
    assert "loopty_wasm_dot4_i8_32_kbatch(" in mod.c_source

    rng = np.random.default_rng(7)
    m4, nb = 8, 4
    wq4 = rng.integers(0, 256, size=(m4, nb, 4, 16), dtype=np.uint8)
    wq8 = rng.integers(-127, 127, size=(m4, nb, 4, 32), dtype=np.int8)
    ws = rng.standard_normal((m4, nb, 4)).astype(np.float32) * 0.05
    bias = rng.standard_normal((m4, 4)).astype(np.float32) * 0.05

    w4_lo = (wq4 & np.uint8(15)).astype(np.int32) - 8
    w4_hi = (wq4 >> np.uint8(4)).astype(np.int32) - 8
    w4_f = (
        np.concatenate([w4_lo, w4_hi], axis=-1).astype(np.float32) * ws[:, :, :, None]
    )
    w8_f = wq8.astype(np.float32) * ws[:, :, :, None]

    # Exercise every kbatch branch: tail(3), KB4(4), KB8(8), 9..15, 2xKB8(16), tail(19)
    for nt in (3, 4, 8, 11, 12, 16, 19):
        xq = rng.integers(-127, 127, size=(nb, nt, 32), dtype=np.int8)
        xs = rng.uniform(0.005, 0.05, size=(nb, nt)).astype(np.float32)
        xsum = xq.astype(np.int32).sum(axis=-1)
        xf = xq.astype(np.float32) * xs[:, :, None]

        got4 = mod.run(
            "q4_q8_gemm_dyn_bias",
            w_q4=wq4,
            w_scale=ws,
            bias=bias,
            x_q=xq,
            x_scale=xs,
            x_sum=xsum,
        )["out"]
        ref4 = np.einsum("tbrj,bpj->ptr", w4_f, xf) + bias[None, :, :]
        np.testing.assert_allclose(got4, ref4, rtol=1e-4, atol=1e-4)

        got8 = mod.run(
            "q8_q8_gemm_dyn_bias",
            w_q=wq8,
            w_scale=ws,
            bias=bias,
            x_q=xq,
            x_scale=xs,
        )["out"]
        ref8 = np.einsum("tbrj,bpj->ptr", w8_f, xf) + bias[None, :, :]
        np.testing.assert_allclose(got8, ref8, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(
    not (HAS_TOOLCHAIN and HAS_NODE),
    reason="Requires wasm32 toolchain and Node.js",
)
def test_finbert_wasm_compile_and_live_v8_parity() -> None:
    """Compile FinBERT to ~26.5 KiB .wasm and verify V8 parity & [CLS] exactness."""
    from examples import wasm_finbert_worker as fb

    mod = fb.compile_finbert_wasm(simd128=True, relaxed_simd=True, fast_math=True)
    assert mod.size_bytes < 32_000
    assert mod.simd_opcode_count >= 1000
    bd = mod.simd_opcode_breakdown
    assert bd.get("i16x8.relaxed_dot_i8x16_i7x16_s", 0) >= 64
    assert bd.get("i32x4.dot_i16x8_s", 0) >= 32
    assert bd.get("f32x4.relaxed_madd", 0) >= 16

    info = inspect_wasm_binary(mod.wasm_bytes)
    for fn in ("classify_finbert_q4", "classify_finbert_q8"):
        assert fn in info["exports"]

    # Non-multiple-of-4 sequence length (11 tokens) exercises dynamic single-pass path
    toks = [1, 7, 15, 23, 31, 42, 55, 63, 71, 89, 2]
    for cfg in (fb.TINY_FINBERT_Q4, fb.TINY_FINBERT_Q8):
        model = fb.init_random_finbert(cfg, seed=19)
        ref_logits, ref_probs = fb.finbert_classify_numpy(
            model, toks, cls_only_last=True
        )
        res_cls = fb.run_finbert_wasm_node(mod, model, [toks], cls_only_last=True)
        res_full = fb.run_finbert_wasm_node(mod, model, [toks], cls_only_last=False)
        got_logits = np.asarray(res_cls["outputs"][0]["logits"], dtype=np.float32)
        got_probs = np.asarray(res_cls["outputs"][0]["probs"], dtype=np.float32)
        full_logits = np.asarray(res_full["outputs"][0]["logits"], dtype=np.float32)

        np.testing.assert_allclose(got_logits, ref_logits, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(got_probs, ref_probs, rtol=1e-4, atol=1e-4)
        # Live V8 [CLS]-only Layer 12 matches Full Layer 12 to < 1e-6!
        np.testing.assert_allclose(got_logits, full_logits, rtol=1e-6, atol=1e-6)
