"""Tests for the verified Wasm Relaxed-SIMD all-MiniLM-L6-v2 & Jev-API showcase."""

from __future__ import annotations

import shutil

import numpy as np
import pytest

from loopty.backends.wasm import detect_wasm_toolchain, inspect_wasm_binary

HAS_TOOLCHAIN = detect_wasm_toolchain() is not None
HAS_NODE = shutil.which("node") is not None


def test_jev_minilm_formal_verification_zero_refuted() -> None:
    """All 9 BERT / all-MiniLM-L6-v2 + Jev-API kernels check with 0 REFUTED."""
    from examples import wasm_jev_decision as jev

    summary = jev.verification_summary()
    assert summary.get("REFUTED", 0) == 0
    assert summary.get("ASSUMED", 0) + summary.get("DECIDED", 0) > 0


def test_jev_wordpiece_and_decision_schema_math() -> None:
    """WordPiece tokenization and Jev-API noul/choice/score math work cleanly."""
    from examples import wasm_jev_decision as jev

    vocab = {
        "[UNK]": 100,
        "[CLS]": 101,
        "[SEP]": 102,
        "help": 200,
        "pay": 201,
        "##outs": 202,
        "failing": 203,
    }
    ids = jev.wordpiece_tokenize("Help! payouts failing", vocab)
    assert ids == [101, 200, 100, 201, 202, 203, 102]

    # Orthogonal synthetic unit vectors verify calibrated noul, choice, score outputs
    e_bill = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    e_tech = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    e_sale = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    e_low = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    state = np.array([0.96, 0.2, 0.1, 0.0], dtype=np.float32)
    state /= np.linalg.norm(state)

    table = {
        "pos": e_bill,
        "neg": e_low,
        "billing": e_bill,
        "technical": e_tech,
        "sales": e_sale,
        "low: cosmetic": e_low,
        "medium: slowdown": e_tech,
        "high: blocked": e_bill,
    }
    questions = {
        "is_urgent": {"type": "noul", "positive": "pos", "negative": "neg"},
        "department": {
            "type": "choice",
            "criteria": {
                "billing": "billing",
                "technical": "technical",
                "sales": "sales",
            },
        },
        "severity": {
            "type": "score",
            "scale": ["low: cosmetic", "medium: slowdown", "high: blocked"],
        },
    }
    out = jev.jev_decide_from_embeddings(state, questions, lambda t: table[t])
    assert out["is_urgent"]["value"] is True
    assert out["is_urgent"]["probability"] > 0.99
    assert out["department"]["value"] == "billing"
    assert abs(sum(out["department"]["probabilities"].values()) - 1.0) < 1e-3
    assert out["severity"]["value"] == "high"
    assert out["severity"]["expected_score"] > 0.95


def test_jev_declarative_surgery_plan() -> None:
    """Declarative encoder_stack + fit_budget + quantize + tile_waterfall works."""
    from examples import wasm_jev_decision as jev

    surgery = jev.build_jev_surgery_plan(seq_len=16, max_ms=10.0, max_mem_mb=128.0)
    bp = surgery["budget_plan"]
    wf = surgery["waterfall_schedule"]
    ap = surgery["arena_plan"]
    assert bp.fits
    assert bp.est_ms <= 10.0
    assert bp.est_mem_mb <= 128.0
    assert ap.arena_bytes < ap.naive_scratch_bytes
    assert wf.partition_fact.status.name == "DECIDED"
    assert wf.disjoint_fact.status.name == "DECIDED"


@pytest.mark.skipif(
    not (HAS_TOOLCHAIN and HAS_NODE),
    reason="Requires wasm32 toolchain and Node.js",
)
def test_jev_minilm_wasm_compile_and_live_v8_parity() -> None:
    """Compile all-MiniLM-L6-v2 + Jev-API to ~18 KB .wasm and verify V8 parity."""
    from examples import wasm_jev_decision as jev

    mod = jev.compile_jev_minilm_wasm(simd128=True, relaxed_simd=True, fast_math=True)
    assert mod.size_bytes < 25_000
    assert mod.simd_opcode_count >= 500
    bd = mod.simd_opcode_breakdown
    assert bd.get("i16x8.relaxed_dot_i8x16_i7x16_s", 0) >= 16
    assert bd.get("i32x4.dot_i16x8_s", 0) >= 32
    assert bd.get("f32x4.relaxed_madd", 0) >= 8

    info = inspect_wasm_binary(mod.wasm_bytes)
    for fn in ("encode_tokens_q8", "encode_tokens_q4", "score_jev"):
        assert fn in info["exports"]

    # Live V8 parity for Q8_0 and Q4_0 2-layer encoders (non-multiple-of-4 seq_len)
    toks = [101, 23, 7, 42, 19, 88, 5, 11, 14, 102]  # seq_len = 10 -> 3 padded chunks
    for cfg in (jev.TINY_ENCODER_Q8, jev.TINY_ENCODER_Q4):
        model = jev.init_random_encoder(cfg, seed=13)
        ref_emb = jev.encode_numpy(model, toks)
        wasm_emb, _ms = jev.encode_wasm_v8(mod, model, toks)
        np.testing.assert_allclose(wasm_emb, ref_emb, rtol=1e-4, atol=1e-4)
        assert float(np.dot(wasm_emb, ref_emb)) > 0.99999

    # Live V8 parity for jev_score_head
    rng = np.random.default_rng(5)
    state_emb = rng.standard_normal(384).astype(np.float32)
    state_emb /= np.linalg.norm(state_emb)
    crit_embs = rng.standard_normal((8, 384)).astype(np.float32)
    crit_embs /= np.linalg.norm(crit_embs, axis=-1, keepdims=True)
    temps = np.full(8, 12.0, dtype=np.float32)
    biases = rng.standard_normal(8).astype(np.float32) * 0.1
    got = mod.run(
        "jev_score_head",
        state_emb=state_emb,
        crit_embs=crit_embs,
        temps=temps,
        biases=biases,
    )["logits"]
    ref = (temps * (crit_embs @ state_emb) + biases).astype(np.float32)
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)
