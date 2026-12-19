"""Tests for Passes #1 (ISL demand slicing), #4 (budget advisor), and #5 (blocks)."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
from lanky.ledger import Status

import loopty
from loopty import (
    Arr,
    BudgetPlan,
    Dim,
    LoopStage,
    Pipeline,
    SliceReport,
    Stage,
    attention_block,
    compile_pipeline,
    emit_pipeline_c,
    encoder_stack,
    fit_budget,
    kernel,
    linear_block,
    mlp_block,
    reduce_sum,
    residual_norm_block,
)
from loopty.pipeline import BufferSpec, ScratchBuffer, SliceRef

T, D, D_OUT = Dim("T"), Dim("D"), Dim("D_OUT")


# {{{ Helper kernels & pure-NumPy reference for encoder_stack


@kernel
def _scale_2d(
    x: Arr[T, D, np.float32],
    out: Arr[T, D, np.float32],
):
    for t, d in out.dom:
        out[t, d] = x[t, d] * np.float32(1.5) + np.float32(0.25)


@kernel
def _relu_2d(
    x: Arr[T, D, np.float32],
    out: Arr[T, D, np.float32],
):
    for t, d in out.dom:
        out[t, d] = x[t, d] * (x[t, d] > np.float32(0.0))


@kernel
def _proj_2d(
    x: Arr[T, D, np.float32],
    w: Arr[D_OUT, D, np.float32],
    out: Arr[T, D_OUT, np.float32],
):
    for t, o in out.dom:
        out[t, o] = reduce_sum(x[t, k] * w[o, k] for k in x.dom[t])


@kernel
def _copy_2d(
    src: Arr[T, D, np.float32],
    dst: Arr[T, D, np.float32],
):
    for t, d in dst.dom:
        dst[t, d] = src[t, d]


def _np_layernorm(
    x: np.ndarray, g: np.ndarray, b: np.ndarray, eps: float = 1e-5
) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + np.float32(eps))) * g + b


def _np_rmsnorm(x: np.ndarray, g: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    ms = (x * x).mean(axis=-1, keepdims=True)
    return (x / np.sqrt(ms + np.float32(eps))) * g


def _np_gelu(x: np.ndarray) -> np.ndarray:
    return (
        np.float32(0.5)
        * x
        * (
            np.float32(1.0)
            + np.tanh(
                np.float32(0.79788456)
                * (x + np.float32(0.044715) * x * x * x)
            )
        )
    )


def _np_silu(x: np.ndarray) -> np.ndarray:
    return x / (np.float32(1.0) + np.exp(-x))


def _np_softmax(s: np.ndarray) -> np.ndarray:
    m = s.max(axis=-1, keepdims=True)
    e = np.exp(s - m)
    return e / e.sum(axis=-1, keepdims=True)


def _np_encoder_reference(
    h_in: np.ndarray,
    weights: dict[str, np.ndarray],
    *,
    norm: str,
    activation: str,
    pre_norm: bool,
    eps: float = 1e-5,
) -> np.ndarray:
    h = h_in.astype(np.float32).copy()
    n_layers = weights["w_q"].shape[0]
    d_model = h.shape[1]
    inv_sqrt_d = np.float32(1.0 / np.sqrt(float(d_model)))
    act_fn = _np_gelu if activation == "gelu" else _np_silu

    for layer in range(n_layers):
        if pre_norm:
            if norm == "layernorm":
                x_n = _np_layernorm(
                    h, weights["ln1_g"][layer], weights["ln1_b"][layer], eps
                )
            else:
                x_n = _np_rmsnorm(h, weights["ln1_g"][layer], eps)
            q = x_n @ weights["w_q"][layer].T
            k = x_n @ weights["w_k"][layer].T
            v = x_n @ weights["w_v"][layer].T
            probs = _np_softmax((q @ k.T) * inv_sqrt_d)
            attn_out = (probs @ v) @ weights["w_o"][layer].T
            mid = h + attn_out
            if norm == "layernorm":
                x_n2 = _np_layernorm(
                    mid, weights["ln2_g"][layer], weights["ln2_b"][layer], eps
                )
            else:
                x_n2 = _np_rmsnorm(mid, weights["ln2_g"][layer], eps)
            ffn_hid = act_fn(x_n2 @ weights["w_up"][layer].T)
            ffn_out = ffn_hid @ weights["w_down"][layer].T
            h = mid + ffn_out
        else:
            q = h @ weights["w_q"][layer].T
            k = h @ weights["w_k"][layer].T
            v = h @ weights["w_v"][layer].T
            probs = _np_softmax((q @ k.T) * inv_sqrt_d)
            attn_out = (probs @ v) @ weights["w_o"][layer].T
            if norm == "layernorm":
                mid = _np_layernorm(
                    attn_out + h, weights["ln1_g"][layer], weights["ln1_b"][layer], eps
                )
            else:
                mid = _np_rmsnorm(attn_out + h, weights["ln1_g"][layer], eps)
            ffn_hid = act_fn(mid @ weights["w_up"][layer].T)
            ffn_out = ffn_hid @ weights["w_down"][layer].T
            if norm == "layernorm":
                h = _np_layernorm(
                    ffn_out + mid, weights["ln2_g"][layer], weights["ln2_b"][layer], eps
                )
            else:
                h = _np_rmsnorm(ffn_out + mid, weights["ln2_g"][layer], eps)
    return h


def _make_encoder_weights(
    rng: np.random.Generator,
    n_layers: int,
    d_model: int,
    d_ff: int,
    *,
    norm: str,
) -> dict[str, np.ndarray]:
    scale = np.float32(0.15)
    weights: dict[str, np.ndarray] = {
        "w_q": (rng.standard_normal((n_layers, d_model, d_model)) * scale).astype(
            np.float32
        ),
        "w_k": (rng.standard_normal((n_layers, d_model, d_model)) * scale).astype(
            np.float32
        ),
        "w_v": (rng.standard_normal((n_layers, d_model, d_model)) * scale).astype(
            np.float32
        ),
        "w_o": (rng.standard_normal((n_layers, d_model, d_model)) * scale).astype(
            np.float32
        ),
        "w_up": (rng.standard_normal((n_layers, d_ff, d_model)) * scale).astype(
            np.float32
        ),
        "w_down": (rng.standard_normal((n_layers, d_model, d_ff)) * scale).astype(
            np.float32
        ),
        "ln1_g": (1.0 + 0.1 * rng.standard_normal((n_layers, d_model))).astype(
            np.float32
        ),
        "ln2_g": (1.0 + 0.1 * rng.standard_normal((n_layers, d_model))).astype(
            np.float32
        ),
    }
    if norm == "layernorm":
        weights["ln1_b"] = (0.05 * rng.standard_normal((n_layers, d_model))).astype(
            np.float32
        )
        weights["ln2_b"] = (0.05 * rng.standard_normal((n_layers, d_model))).astype(
            np.float32
        )
    return weights


# }}}


# {{{ 1. Lazy top-level exports


def test_lazy_exports_stay_lightweight() -> None:
    assert loopty.SliceReport is SliceReport
    assert loopty.BudgetPlan is BudgetPlan
    assert loopty.fit_budget is fit_budget
    assert loopty.encoder_stack is encoder_stack
    assert loopty.linear_block is linear_block
    assert loopty.mlp_block is mlp_block
    assert loopty.residual_norm_block is residual_norm_block
    assert loopty.attention_block is attention_block

    probe = """import sys
import loopty
for name in (
    'BudgetPlan', 'fit_budget', 'encoder_stack', 'linear_block',
    'mlp_block', 'residual_norm_block', 'attention_block',
):
    getattr(loopty, name)
bad = [m for m in ('loopy', 'islpy', 'pyopencl') if m in sys.modules]
assert not bad, bad
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


# }}}


# {{{ 2. Pass #1 — ISL Backward Demand Slicing


def test_prune_dead_slices_3_stage_exact_parity_and_isl_fact() -> None:
    pipe = Pipeline(
        "row_indep_chain",
        [
            Stage(_scale_2d, args={"x": "H_in", "out": "t1"}, name="scale"),
            Stage(_relu_2d, args={"x": "t1", "out": "t2"}, name="relu"),
            Stage(_proj_2d, args={"x": "t2", "w": "W", "out": "H_out"}, name="proj"),
        ],
        inputs={
            "H_in": BufferSpec("H_in", shape=("T", 8), dtype=np.float32),
            "W": BufferSpec("W", shape=(6, 8), dtype=np.float32),
        },
        outputs={"H_out": BufferSpec("H_out", shape=("T", 6), dtype=np.float32)},
        scratch={
            "t1": ScratchBuffer("t1", shape=("T", 8), dtype=np.float32),
            "t2": ScratchBuffer("t2", shape=("T", 8), dtype=np.float32),
        },
        size_hints={"T": 16},
    )

    pruned, report = pipe.prune_dead_slices({"H_out": {"t": 0}})
    assert isinstance(report, SliceReport)
    assert report.verified is True
    assert report.pruned_stages == ("scale", "relu", "proj")
    assert report.preserved_stages == ()
    assert report.flop_reduction_ratio == pytest.approx(15.0 / 16.0, rel=1e-4)
    assert len(report.facts) == 1
    assert report.facts[0].status is Status.DECIDED
    assert report.facts[0].decided_by == "isl"
    assert "93.8%" in report.summary()

    # Compile both unpruned & pruned pipelines and verify 0.0 exact diff on H_out[0]
    c_full = compile_pipeline(pipe, target="c")
    c_pruned = compile_pipeline(pruned, target="c")
    rng = np.random.default_rng(11)
    h_in = rng.standard_normal((16, 8)).astype(np.float32)
    w = rng.standard_normal((6, 8)).astype(np.float32)
    out_full = np.zeros((16, 6), dtype=np.float32)
    out_pruned = np.zeros((16, 6), dtype=np.float32)
    c_full(H_in=h_in, W=w, H_out=out_full)
    c_pruned(H_in=h_in, W=w, H_out=out_pruned)

    assert np.array_equal(out_pruned[0], out_full[0])  # 0.0 bit-identical!
    assert np.all(out_pruned[1:] == 0.0)  # dead tokens never computed!

    # Range slice (0, 2) computes tokens 0 and 1 bit-identically
    pruned2, rep2 = pipe.prune_dead_slices({"H_out": {"t": (0, 2)}})
    assert rep2.verified is True
    assert rep2.flop_reduction_ratio == pytest.approx(14.0 / 16.0, rel=1e-4)
    out_pruned2 = np.zeros((16, 6), dtype=np.float32)
    compile_pipeline(pruned2, target="c")(H_in=h_in, W=w, H_out=out_pruned2)
    assert np.array_equal(out_pruned2[:2], out_full[:2])
    assert np.all(out_pruned2[2:] == 0.0)


def test_prune_dead_slices_peels_final_encoder_layer_with_bit_exact_cls() -> None:
    pipe = encoder_stack(
        "cls_encoder",
        n_layers=3,
        d_model=12,
        d_ff=24,
        seq_len=10,
        norm="layernorm",
        activation="gelu",
        pre_norm=False,
    )

    pruned, report = pipe.prune_dead_slices({"H_out": {"t": 0}})
    assert report.verified is True
    assert report.facts[0].status is Status.DECIDED
    assert report.facts[0].decided_by == "isl"
    # Final layer peeled out of encoder_layers loop!
    assert "encoder_layers" in report.peeled_loops
    # Earlier layers run for 2 iterations (layer = 0, 1); layer 2 is peeled!
    loop_nodes = [n for n in pruned.stages if isinstance(n, LoopStage)]
    assert len(loop_nodes) == 1
    assert loop_nodes[0].count == 2

    # In the peeled final layer: Q proj, QK scores, softmax, SV, O proj, norms, FFN
    # are all narrowed to t=0, while K proj and V proj stay full 0..T-1!
    pruned_set = set(report.pruned_stages)
    preserved_set = set(report.preserved_stages)
    for must_prune in (
        "attn_q_proj",
        "attn_qk_scores",
        "attn_softmax",
        "attn_sv_proj",
        "attn_o_proj",
        "attn_add_norm",
        "ffn_up",
        "ffn_gelu",
        "ffn_down",
        "ffn_add_norm",
        "out_copy",
    ):
        assert must_prune in pruned_set, (must_prune, pruned_set)
    assert "attn_k_proj" in preserved_set
    assert "attn_v_proj" in preserved_set
    assert report.flop_reduction_ratio > 0.20

    # Live compiled C parity: 0.0 bit-identical on H_out[0, :]!
    rng = np.random.default_rng(42)
    h_in = rng.standard_normal((10, 12)).astype(np.float32)
    weights = _make_encoder_weights(rng, 3, 12, 24, norm="layernorm")
    out_full = np.zeros((10, 12), dtype=np.float32)
    out_pruned = np.zeros((10, 12), dtype=np.float32)

    compile_pipeline(pipe, target="c")(H_in=h_in, H_out=out_full, **weights)
    compile_pipeline(pruned, target="c")(H_in=h_in, H_out=out_pruned, **weights)

    max_diff = float(np.max(np.abs(out_pruned[0] - out_full[0])))
    assert max_diff == 0.0, f"expected 0.0 exact parity on [CLS], got {max_diff}"
    assert np.all(out_pruned[1:] == 0.0)


def test_prune_dead_slices_narrows_entire_elementwise_loop_stage() -> None:
    pipe = Pipeline(
        "pure_row_loop",
        [
            Stage(_copy_2d, args={"src": "H_in", "dst": "cur"}, name="init"),
            LoopStage(
                "layer",
                3,
                [
                    Stage(
                        _proj_2d,
                        args={
                            "x": "cur",
                            "w": SliceRef("W", "layer * 64"),
                            "out": "tmp",
                        },
                        name="lin",
                    ),
                    Stage(_relu_2d, args={"x": "tmp", "out": "cur"}, name="act"),
                ],
                name="mlp_loop",
            ),
            Stage(_copy_2d, args={"src": "cur", "dst": "H_out"}, name="finish"),
        ],
        inputs={
            "H_in": BufferSpec("H_in", shape=("T", 8), dtype=np.float32),
            "W": BufferSpec("W", shape=(3, 8, 8), dtype=np.float32),
        },
        outputs={"H_out": BufferSpec("H_out", shape=("T", 8), dtype=np.float32)},
        scratch={
            "cur": ScratchBuffer("cur", shape=("T", 8), dtype=np.float32),
            "tmp": ScratchBuffer("tmp", shape=("T", 8), dtype=np.float32),
        },
        size_hints={"T": 8},
    )

    pruned, report = pipe.prune_dead_slices({"H_out": {"t": 0}})
    assert report.verified is True
    # No peeling needed because backward demand stays closed at t=0 across all layers!
    assert report.peeled_loops == ()
    assert report.flop_reduction_ratio == pytest.approx(7.0 / 8.0, rel=1e-4)

    rng = np.random.default_rng(7)
    h_in = rng.standard_normal((8, 8)).astype(np.float32)
    w = (0.2 * rng.standard_normal((3, 8, 8))).astype(np.float32)
    out_full = np.zeros((8, 8), dtype=np.float32)
    out_pruned = np.zeros((8, 8), dtype=np.float32)
    compile_pipeline(pipe, target="c")(H_in=h_in, W=w, H_out=out_full)
    compile_pipeline(pruned, target="c")(H_in=h_in, W=w, H_out=out_pruned)
    assert np.array_equal(out_pruned[0], out_full[0])


# }}}


# {{{ 3. Pass #4 — Declarative Hardware-Budget Advisor


def test_fit_budget_pareto_precision_slicing_and_infeasible_diagnostics() -> None:
    # 12-layer FinBERT-scale encoder (768 hidden, 3072 FFN, T=32)
    pipe = encoder_stack(
        "finbert_12l",
        n_layers=12,
        d_model=768,
        d_ff=3072,
        seq_len=32,
        norm="layernorm",
        activation="gelu",
        pre_norm=False,
    )

    # 1. Generous budget -> selects all-Q8_0 (highest accuracy)
    plan_q8 = pipe.fit_budget(
        max_ms=120.0,
        max_mem_mb=256.0,
        device="wasm_relaxed_simd",
    )
    assert isinstance(plan_q8, BudgetPlan)
    assert plan_q8.fits is True
    weighted_precs = {
        row["precision"]
        for row in plan_q8.stage_breakdown
        if row["weight_mb"] > 0.0
    }
    assert weighted_precs == {"Q8_0"}
    assert plan_q8.tile_widths in ((8, 4, 1), (12, 4, 1), (4, 1))

    # 2. Tight memory budget (between mixed Q8+Q4 and all-Q8):
    #    picks mixed Q8 attn + Q4 ffn!
    # Compute exact Q8 vs Q4 memory so we pick a budget strictly between them.
    plan_all_q4 = fit_budget(
        pipe,
        max_ms=120.0,
        max_mem_mb=128.0,
        device="wasm_relaxed_simd",
        precision_candidates=("Q4_0",),
    )
    assert plan_all_q4.fits is True
    assert plan_all_q4.est_mem_mb < plan_q8.est_mem_mb

    mid_mem_mb = 0.5 * (plan_all_q4.est_mem_mb + plan_q8.est_mem_mb)
    plan_mixed = pipe.fit_budget(
        max_ms=120.0,
        max_mem_mb=mid_mem_mb,
        device="wasm_relaxed_simd",
        precision_candidates=("Q8_0", "Q4_0"),
    )
    assert plan_mixed.fits is True
    attn_precs = {
        row["precision"]
        for row in plan_mixed.stage_breakdown
        if row["role"] == "attention" and row["weight_mb"] > 0.0
    }
    ffn_precs = {
        row["precision"]
        for row in plan_mixed.stage_breakdown
        if row["role"] == "ffn" and row["weight_mb"] > 0.0
    }
    assert attn_precs == {"Q8_0"}
    assert ffn_precs == {"Q4_0"}

    # 3. With output_demand={"H_out": {"t": 0}}, pruning lowers latency!
    plan_sliced = pipe.fit_budget(
        max_ms=120.0,
        max_mem_mb=128.0,
        device="wasm_relaxed_simd",
        output_demand={"H_out": {"t": 0}},
    )
    assert plan_sliced.fits is True
    assert len(plan_sliced.pruned_stages) > 0
    assert plan_sliced.slice_report is not None
    assert plan_sliced.slice_report.verified is True
    plan_unsliced_q4 = pipe.fit_budget(
        max_ms=120.0,
        max_mem_mb=128.0,
        device="wasm_relaxed_simd",
        precision_candidates=("Q4_0",),
    )
    plan_sliced_q4 = pipe.fit_budget(
        max_ms=120.0,
        max_mem_mb=128.0,
        device="wasm_relaxed_simd",
        precision_candidates=("Q4_0",),
        output_demand={"H_out": {"t": 0}},
    )
    assert plan_sliced_q4.est_ms < plan_unsliced_q4.est_ms

    # 4. Crisp Markdown summary
    md = plan_sliced.summary()
    assert "BudgetPlan (wasm_relaxed_simd): FITS" in md
    assert "Latency:" in md and "Memory:" in md
    assert "Pruned stages" in md
    assert "| Stage | Role | Precision |" in md

    # 5. Physically impossible budget -> fits=False + concrete bottlenecks
    plan_impossible = pipe.fit_budget(
        max_ms=0.05,
        max_mem_mb=1.0,
        device="wasm_relaxed_simd",
    )
    assert plan_impossible.fits is False
    assert len(plan_impossible.bottlenecks) == 2
    assert any("latency" in b for b in plan_impossible.bottlenecks)
    assert any("memory" in b for b in plan_impossible.bottlenecks)
    assert "EXCEEDS BUDGET" in plan_impossible.summary()


# }}}


# {{{ 4. Pass #5 — Orthogonal Composable Verified Blocks


@pytest.mark.parametrize(
    ("norm", "activation", "pre_norm"),
    [
        ("layernorm", "gelu", False),  # BERT / FinBERT style
        ("rmsnorm", "silu", True),  # Llama / Qwen style
        ("layernorm", "silu", True),  # Hybrid pre-norm
    ],
)
def test_encoder_stack_matches_numpy_and_composes_orthogonally(
    norm: str,
    activation: str,
    pre_norm: bool,
) -> None:
    n_layers, seq_len, d_model, d_ff = 2, 6, 16, 32
    pipe = encoder_stack(
        f"enc_{norm}_{activation}_{int(pre_norm)}",
        n_layers=n_layers,
        d_model=d_model,
        d_ff=d_ff,
        seq_len=seq_len,
        norm=norm,
        activation=activation,
        pre_norm=pre_norm,
    )

    # Arena coloring verifies zero live-overlap collisions
    arena = pipe.arena_plan()
    assert arena.verify_disjoint() is True
    assert arena.arena_bytes < arena.naive_scratch_bytes

    # Compile and execute full encoder stack on C target vs pure-NumPy reference
    rng = np.random.default_rng(123 + int(pre_norm))
    h_in = rng.standard_normal((seq_len, d_model)).astype(np.float32)
    weights = _make_encoder_weights(rng, n_layers, d_model, d_ff, norm=norm)
    ref = _np_encoder_reference(
        h_in, weights, norm=norm, activation=activation, pre_norm=pre_norm
    )

    out = np.zeros_like(h_in)
    compiled = compile_pipeline(pipe, target="c")
    compiled(H_in=h_in, H_out=out, **weights)
    np.testing.assert_allclose(out, ref, rtol=1e-4, atol=1e-4)

    # Orthogonal composition: prune_dead_slices + fit_budget + compile_pipeline!
    plan = pipe.fit_budget(
        max_ms=10.0,
        max_mem_mb=128.0,
        device="wasm_relaxed_simd",
        output_demand={"H_out": {"t": 0}},
    )
    assert plan.fits is True
    assert plan.slice_report is not None and plan.slice_report.verified is True
    out_cls = np.zeros_like(h_in)
    compile_pipeline(plan.pruned_pipeline, target="c")(
        H_in=h_in, H_out=out_cls, **weights
    )
    assert np.array_equal(out_cls[0], out[0])  # 0.0 exact parity with full C run!
    np.testing.assert_allclose(out_cls[0], ref[0], rtol=1e-4, atol=1e-4)


def test_standalone_block_helpers_compose_custom_pipeline() -> None:
    stages = [
        *residual_norm_block(
            "pre_rms", x="H_in", out="h_norm", gamma="g", norm="rmsnorm", d_model=8
        ),
        *attention_block(
            "self_attn",
            x="h_norm",
            w_q="wq",
            w_k="wk",
            w_v="wv",
            w_o="wo",
            out="h_attn",
            scratch_q="q",
            scratch_k="k",
            scratch_v="v",
            scratch_scores="sc",
            scratch_probs="pr",
            scratch_attn="sv",
            inv_sqrt_d=1.0 / np.sqrt(8.0),
        ),
        *mlp_block(
            "swiglu_mlp",
            x="h_attn",
            w_up="w_up",
            w_gate="w_gate",
            w_down="w_down",
            out="h_mlp",
            scratch_hid="up_buf",
            scratch_gate="gate_buf",
            scratch_act="act_buf",
            activation="silu",
        ),
        *linear_block("head", x="h_mlp", w="w_head", out="H_out"),
    ]
    pipe = Pipeline(
        "custom_swiglu_block",
        stages,
        inputs={
            "H_in": BufferSpec("H_in", shape=("T", 8), dtype=np.float32),
            "g": BufferSpec("g", shape=(8,), dtype=np.float32),
            "wq": BufferSpec("wq", shape=(8, 8), dtype=np.float32),
            "wk": BufferSpec("wk", shape=(8, 8), dtype=np.float32),
            "wv": BufferSpec("wv", shape=(8, 8), dtype=np.float32),
            "wo": BufferSpec("wo", shape=(8, 8), dtype=np.float32),
            "w_up": BufferSpec("w_up", shape=(16, 8), dtype=np.float32),
            "w_gate": BufferSpec("w_gate", shape=(16, 8), dtype=np.float32),
            "w_down": BufferSpec("w_down", shape=(8, 16), dtype=np.float32),
            "w_head": BufferSpec("w_head", shape=(4, 8), dtype=np.float32),
        },
        outputs={"H_out": BufferSpec("H_out", shape=("T", 4), dtype=np.float32)},
        scratch={
            "h_norm": ScratchBuffer("h_norm", shape=("T", 8), dtype=np.float32),
            "q": ScratchBuffer("q", shape=("T", 8), dtype=np.float32),
            "k": ScratchBuffer("k", shape=("T", 8), dtype=np.float32),
            "v": ScratchBuffer("v", shape=("T", 8), dtype=np.float32),
            "sc": ScratchBuffer("sc", shape=("T", "T"), dtype=np.float32),
            "pr": ScratchBuffer("pr", shape=("T", "T"), dtype=np.float32),
            "sv": ScratchBuffer("sv", shape=("T", 8), dtype=np.float32),
            "h_attn": ScratchBuffer("h_attn", shape=("T", 8), dtype=np.float32),
            "up_buf": ScratchBuffer("up_buf", shape=("T", 16), dtype=np.float32),
            "gate_buf": ScratchBuffer("gate_buf", shape=("T", 16), dtype=np.float32),
            "act_buf": ScratchBuffer("act_buf", shape=("T", 16), dtype=np.float32),
            "h_mlp": ScratchBuffer("h_mlp", shape=("T", 8), dtype=np.float32),
        },
        size_hints={"T": 6},
    )

    c_src = emit_pipeline_c(pipe, target="c")
    assert "void custom_swiglu_block(" in c_src

    pruned, rep = pipe.prune_dead_slices({"H_out": {"t": 0}})
    assert rep.verified is True
    assert "head" in rep.pruned_stages
    assert "swiglu_mlp_swiglu" in rep.pruned_stages
    assert "self_attn_q_proj" in rep.pruned_stages
    assert "self_attn_k_proj" in rep.preserved_stages
    assert "self_attn_v_proj" in rep.preserved_stages


def test_fit_budget_discovers_w7a8_on_t30_wasm_relaxed_simd() -> None:
    """On a T=30 encoder with tight 10 ms budget, fit_budget discovers W7A8."""
    pipe = encoder_stack(
        "finviz_t30_11l",
        n_layers=11,
        d_model=512,
        d_ff=2048,
        seq_len=30,
        norm="layernorm",
        activation="gelu",
        pre_norm=False,
    )

    # Compare single-precision baselines at T=30 on wasm_relaxed_simd
    plan_q8 = fit_budget(
        pipe,
        max_ms=100.0,
        max_mem_mb=128.0,
        device="wasm_relaxed_simd",
        precision_candidates=("Q8_0",),
    )
    plan_q4 = fit_budget(
        pipe,
        max_ms=100.0,
        max_mem_mb=128.0,
        device="wasm_relaxed_simd",
        precision_candidates=("Q4_0",),
    )
    plan_w7 = fit_budget(
        pipe,
        max_ms=100.0,
        max_mem_mb=128.0,
        device="wasm_relaxed_simd",
        precision_candidates=("w7a8",),
    )
    # W7A8 is ~2.1x faster than Q8_0, faster than Q4_0, and smaller than Q8_0
    assert plan_w7.est_ms < plan_q8.est_ms / 1.9
    assert plan_w7.est_ms < plan_q4.est_ms
    assert plan_w7.est_mem_mb < plan_q8.est_mem_mb

    # At max_ms=10.0 on wasm_relaxed_simd, neither Q8_0 nor Q4_0 fits,
    # so default fit_budget automatically discovers W7A8!
    assert plan_q8.est_ms > 10.0
    assert plan_q4.est_ms > 10.0
    assert plan_w7.est_ms <= 10.0

    plan_auto = fit_budget(
        pipe,
        max_ms=10.0,
        max_mem_mb=128.0,
        device="wasm_relaxed_simd",
    )
    assert plan_auto.fits is True
    assert plan_auto.est_ms <= 10.0
    weighted_precs = {
        row["precision"]
        for row in plan_auto.stage_breakdown
        if row["weight_mb"] > 0.0
    }
    assert weighted_precs == {"W7A8"}
    assert "W7A8" in plan_auto.summary()


# }}}
