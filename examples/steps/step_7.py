"""Compile a verified transformer classifier to freestanding WebAssembly.

python step_7.py
python step_7.py --emit-driver
python step_7.py --save dist/mini_cls
Requires Loopty, Lanky, and NumPy. Install ``pip install "loopty[wasm]"``
(or clang + wasm-ld / zig) to compile and execute the standalone .wasm binary.
"""

from __future__ import annotations

import argparse
import gzip
from pathlib import Path
from typing import Any

import numpy as np
from lanky.ledger import Status

from loopty import IslOracle, Pipeline, Schedule, facts_for
from loopty.backends.wasm import detect_wasm_runtime, detect_wasm_toolchain
from loopty.pipeline import (
    BufferSpec,
    IndexView,
    ReshapeView,
    SliceReport,
    Stage,
    emit_wasm_pipeline_driver,
)
from loopty.pipeline.blocks import encoder_stack
from loopty.stdlib import ml

# Compact transformer dimensions for fast, self-contained verification.
# Every kernel in loopty.stdlib.ml is shape-polymorphic; these constants
# parameterize only the pipeline's input buffer specs.
N_HEADS = 2
HEAD_DIM = 8
DIM = N_HEADS * HEAD_DIM  # 16 (divisible by 4 and 16 for W7A8 packing)
FFN_DIM = 32
N_CLASSES = 3


def contracted_mha_schedule() -> Schedule:
    """Fuse (head, query) loops and contract O(nh * seq^2) attention scratch."""
    knl = ml.multi_head_attention
    return (
        Schedule(knl, target="wasm")
        .fuse(knl.i1, knl.i2, knl.i3)
        .contract(knl.scores)
        .contract(knl.m_buf)
        .contract(knl.exps)
        .contract(knl.inv_l)
        .contract(knl.probs)
    )


def walkthrough():
    """Trace query rows 0 and 1 reusing slot 3 of the contracted score buffer."""
    plan = contracted_mha_schedule()
    for qrow in (0, 1):
        yield plan.explain(
            point={"h1": 0, "i1": qrow, "j1": 3},
            sizes={"nh": N_HEADS, "seq": 6, "hd": HEAD_DIM},
            of=ml.multi_head_attention.scores,
        )


def build_mini_classifier_pipeline(
    seq_len: int = 6,
) -> tuple[Pipeline, SliceReport]:
    """Compose, fuse, and ISL-slice a Transformer classifier using stdlib.ml."""
    d4, f4 = DIM // 4, FFN_DIM // 4
    dk, fk = DIM // 16, FFN_DIM // 16
    inv_sqrt_d = np.float32(1.0 / np.sqrt(HEAD_DIM))
    inv_d = np.float32(1.0 / DIM)
    eps = np.float32(1e-12)

    lin_q = Schedule(ml.linear, target="wasm").quantize("w", "W7A8", k_tile=16)
    mha_sched = ml.schedule_mha(ml.multi_head_attention, target="wasm")
    qrow_w = Schedule(ml.quant_row_i8, target="wasm")
    rln_w = Schedule(ml.residual_layernorm, target="wasm")
    gelu_w = Schedule(ml.gelu, target="wasm")
    cls_w = Schedule(ml.pooler_tanh_classifier, target="wasm")

    xq_view = ReshapeView("x_q", ("T", dk, 16))

    pipe = Pipeline(
        "mini_transformer_classifier",
        stages=[
            Stage(
                qrow_w,
                name="q_in",
                args={"x": "h_in", "x_q": "x_q", "x_scale": "x_s", "x_sum": "x_sum"},
            ),
            Stage(
                lin_q,
                name="q_proj",
                args={
                    "w_u7": "wq_u7",
                    "w_scale": "wq_s",
                    "b": "wq_b",
                    "x_q": xq_view,
                    "x_scale": "x_s",
                    "x_sum": "x_sum",
                    "out": ReshapeView("q_flat", ("T", d4, 4)),
                },
            ),
            Stage(
                lin_q,
                name="k_proj",
                args={
                    "w_u7": "wk_u7",
                    "w_scale": "wk_s",
                    "b": "wk_b",
                    "x_q": xq_view,
                    "x_scale": "x_s",
                    "x_sum": "x_sum",
                    "out": ReshapeView("k_flat", ("T", d4, 4)),
                },
            ),
            Stage(
                lin_q,
                name="v_proj",
                args={
                    "w_u7": "wv_u7",
                    "w_scale": "wv_s",
                    "b": "wv_b",
                    "x_q": xq_view,
                    "x_scale": "x_s",
                    "x_sum": "x_sum",
                    "out": ReshapeView("v_flat", ("T", d4, 4)),
                },
            ),
            Stage(
                mha_sched,
                name="mha",
                args={
                    "q": ReshapeView("q_flat", ("T", N_HEADS, HEAD_DIM)),
                    "k": ReshapeView("k_flat", ("T", N_HEADS, HEAD_DIM)),
                    "v": ReshapeView("v_flat", ("T", N_HEADS, HEAD_DIM)),
                    "inv_sqrt_d": inv_sqrt_d,
                    "out": "attn_3d",
                },
            ),
            Stage(
                qrow_w,
                name="q_attn",
                args={
                    "x": ReshapeView("attn_3d", ("T", DIM)),
                    "x_q": "a_q",
                    "x_scale": "a_s",
                    "x_sum": "a_sum",
                },
            ),
            Stage(
                lin_q,
                name="o_proj",
                args={
                    "w_u7": "wo_u7",
                    "w_scale": "wo_s",
                    "b": "wo_b",
                    "x_q": ReshapeView("a_q", ("T", dk, 16)),
                    "x_scale": "a_s",
                    "x_sum": "a_sum",
                    "out": ReshapeView("o_out", ("T", d4, 4)),
                },
            ),
            Stage(
                rln_w,
                name="rln1",
                args={
                    "x": "h_in",
                    "residual": ReshapeView("o_out", ("T", DIM)),
                    "weight": "ln1_g",
                    "bias": "ln1_b",
                    "inv_d": inv_d,
                    "eps": eps,
                    "out": "h_mid",
                },
            ),
            Stage(
                qrow_w,
                name="q_rln1",
                args={"x": "h_mid", "x_q": "m_q", "x_scale": "m_s", "x_sum": "m_sum"},
            ),
            Stage(
                lin_q,
                name="fc1",
                args={
                    "w_u7": "w1_u7",
                    "w_scale": "w1_s",
                    "b": "w1_b",
                    "x_q": ReshapeView("m_q", ("T", dk, 16)),
                    "x_scale": "m_s",
                    "x_sum": "m_sum",
                    "out": ReshapeView("ffn_h", ("T", f4, 4)),
                },
            ),
            Stage(
                gelu_w,
                name="gelu",
                args={"x": ReshapeView("ffn_h", ("T", FFN_DIM)), "out": "ffn_act"},
            ),
            Stage(
                qrow_w,
                name="q_ffn",
                args={"x": "ffn_act", "x_q": "f_q", "x_scale": "f_s", "x_sum": "f_sum"},
            ),
            Stage(
                lin_q,
                name="fc2",
                args={
                    "w_u7": "w2_u7",
                    "w_scale": "w2_s",
                    "b": "w2_b",
                    "x_q": ReshapeView("f_q", ("T", fk, 16)),
                    "x_scale": "f_s",
                    "x_sum": "f_sum",
                    "out": ReshapeView("ffn_out", ("T", d4, 4)),
                },
            ),
            Stage(
                rln_w,
                name="rln2",
                args={
                    "x": "h_mid",
                    "residual": ReshapeView("ffn_out", ("T", DIM)),
                    "weight": "ln2_g",
                    "bias": "ln2_b",
                    "inv_d": inv_d,
                    "eps": eps,
                    "out": "h_out",
                },
            ),
            Stage(
                qrow_w,
                name="q_rln2",
                args={"x": "h_out", "x_q": "h_q", "x_scale": "h_s", "x_sum": "h_sum"},
            ),
            Stage(
                lin_q,
                name="pooler",
                args={
                    "w_u7": "pool_u7",
                    "w_scale": "pool_s",
                    "b": "pool_b",
                    "x_q": ReshapeView("h_q", ("T", dk, 16)),
                    "x_scale": "h_s",
                    "x_sum": "h_sum",
                    "out": ReshapeView("pool_pre", ("T", d4, 4)),
                },
            ),
            Stage(
                cls_w,
                name="classifier",
                args={
                    "pool_pre": IndexView("pool_pre", 0),
                    "cls_w": "cls_w",
                    "cls_b": "cls_b",
                    "logits": "logits",
                    "probs": "probs",
                },
            ),
        ],
        inputs={
            "h_in": BufferSpec(np.float32, ("T", DIM)),
            "wq_u7": BufferSpec(np.uint8, (d4, dk, 4, 16)),
            "wq_s": BufferSpec(np.float32, (d4, 4)),
            "wq_b": BufferSpec(np.float32, (d4, 4)),
            "wk_u7": BufferSpec(np.uint8, (d4, dk, 4, 16)),
            "wk_s": BufferSpec(np.float32, (d4, 4)),
            "wk_b": BufferSpec(np.float32, (d4, 4)),
            "wv_u7": BufferSpec(np.uint8, (d4, dk, 4, 16)),
            "wv_s": BufferSpec(np.float32, (d4, 4)),
            "wv_b": BufferSpec(np.float32, (d4, 4)),
            "wo_u7": BufferSpec(np.uint8, (d4, dk, 4, 16)),
            "wo_s": BufferSpec(np.float32, (d4, 4)),
            "wo_b": BufferSpec(np.float32, (d4, 4)),
            "ln1_g": BufferSpec(np.float32, (DIM,)),
            "ln1_b": BufferSpec(np.float32, (DIM,)),
            "w1_u7": BufferSpec(np.uint8, (f4, dk, 4, 16)),
            "w1_s": BufferSpec(np.float32, (f4, 4)),
            "w1_b": BufferSpec(np.float32, (f4, 4)),
            "w2_u7": BufferSpec(np.uint8, (d4, fk, 4, 16)),
            "w2_s": BufferSpec(np.float32, (d4, 4)),
            "w2_b": BufferSpec(np.float32, (d4, 4)),
            "ln2_g": BufferSpec(np.float32, (DIM,)),
            "ln2_b": BufferSpec(np.float32, (DIM,)),
            "pool_u7": BufferSpec(np.uint8, (d4, dk, 4, 16)),
            "pool_s": BufferSpec(np.float32, (d4, 4)),
            "pool_b": BufferSpec(np.float32, (d4, 4)),
            "cls_w": BufferSpec(np.float32, (N_CLASSES, DIM)),
            "cls_b": BufferSpec(np.float32, (N_CLASSES,)),
        },
        outputs={
            "logits": BufferSpec(np.float32, (N_CLASSES,)),
            "probs": BufferSpec(np.float32, (N_CLASSES,)),
        },
        buffers={"pool_pre": BufferSpec(np.float32, ("T", DIM))},
        size_hints={"T": seq_len},
        alignment=16,
    )

    fused = (
        pipe.fuse_stages(
            ["rln1", "q_rln1"],
            name="rln1_q",
            keep_intermediates=True,
            contract_intermediates=False,
        )
        .fuse_stages(
            ["gelu", "q_ffn"],
            name="gelu_q",
            contract_intermediates=False,
        )
        .fuse_stages(
            ["rln2", "q_rln2"],
            name="rln2_q",
            keep_intermediates=True,
            contract_intermediates=False,
        )
    )
    return fused.prune_dead_slices({"probs": {0: (0, N_CLASSES)}})


def sample_inputs(seq_len: int = 6, seed: int = 7) -> dict[str, Any]:
    """Deterministic synthetic hidden states and W7A8-packed weights."""
    rng = np.random.default_rng(seed)
    lin_q = Schedule(ml.linear, target="wasm").quantize("w", "W7A8", k_tile=16)

    def pack_layer(out_dim: int, in_dim: int) -> dict[str, np.ndarray]:
        w_fp32 = (rng.standard_normal((out_dim, in_dim)) * 0.35).astype(np.float32)
        b_fp32 = (rng.standard_normal((out_dim,)) * 0.05).astype(np.float32)
        pw = lin_q.pack_weights(w_fp32)
        return {
            "w_fp32": w_fp32,
            "b_fp32": b_fp32,
            "u7": pw.w_q,
            "s": pw.w_scale,
            "b": np.ascontiguousarray(b_fp32.reshape(out_dim // 4, 4)),
        }

    layers = {
        "wq": pack_layer(DIM, DIM),
        "wk": pack_layer(DIM, DIM),
        "wv": pack_layer(DIM, DIM),
        "wo": pack_layer(DIM, DIM),
        "w1": pack_layer(FFN_DIM, DIM),
        "w2": pack_layer(DIM, FFN_DIM),
        "pool": pack_layer(DIM, DIM),
    }
    return {
        "h_in": (rng.standard_normal((seq_len, DIM)) * 0.5).astype(np.float32),
        "layers": layers,
        "ln1_g": (1.0 + rng.standard_normal((DIM,)) * 0.1).astype(np.float32),
        "ln1_b": (rng.standard_normal((DIM,)) * 0.05).astype(np.float32),
        "ln2_g": (1.0 + rng.standard_normal((DIM,)) * 0.1).astype(np.float32),
        "ln2_b": (rng.standard_normal((DIM,)) * 0.05).astype(np.float32),
        "cls_w": (rng.standard_normal((N_CLASSES, DIM)) * 0.3).astype(np.float32),
        "cls_b": (rng.standard_normal((N_CLASSES,)) * 0.1).astype(np.float32),
    }


def reference_mini_classifier(
    data: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Run the full unpruned sequence natively through stdlib.ml kernels."""
    lin_q = Schedule(ml.linear, target="wasm").quantize("w", "W7A8", k_tile=16)
    h_in = data["h_in"]
    seq_len = h_in.shape[0]
    inv_sqrt_d = np.float32(1.0 / np.sqrt(HEAD_DIM))
    inv_d = np.float32(1.0 / DIM)
    eps = np.float32(1e-12)

    def q_linear(x: np.ndarray, key: str) -> np.ndarray:
        layer = data["layers"][key]
        m4, nk, _, _ = layer["u7"].shape
        x_q = np.empty((seq_len, nk * 16), dtype=np.int8)
        x_s = np.empty((seq_len,), dtype=np.float32)
        x_sum = np.empty((seq_len,), dtype=np.int32)
        ml.quant_row_i8(x, x_q, x_s, x_sum)
        out = np.empty((seq_len, m4, 4), dtype=np.float32)
        lin_q.kernel(
            layer["u7"],
            layer["s"],
            layer["b"],
            x_q.reshape(seq_len, nk, 16),
            x_s,
            x_sum,
            out,
        )
        return out.reshape(seq_len, m4 * 4)

    q = q_linear(h_in, "wq").reshape(seq_len, N_HEADS, HEAD_DIM)
    k = q_linear(h_in, "wk").reshape(seq_len, N_HEADS, HEAD_DIM)
    v = q_linear(h_in, "wv").reshape(seq_len, N_HEADS, HEAD_DIM)
    attn = np.empty_like(q)
    ml.multi_head_attention(q, k, v, inv_sqrt_d, attn)

    o_out = q_linear(attn.reshape(seq_len, DIM), "wo")
    h_mid = np.empty_like(h_in)
    ml.residual_layernorm(h_in, o_out, data["ln1_g"], data["ln1_b"], inv_d, eps, h_mid)

    ffn_h = q_linear(h_mid, "w1")
    ffn_act = np.empty_like(ffn_h)
    ml.gelu(ffn_h, ffn_act)
    ffn_out = q_linear(ffn_act, "w2")

    h_out = np.empty_like(h_in)
    ml.residual_layernorm(
        h_mid, ffn_out, data["ln2_g"], data["ln2_b"], inv_d, eps, h_out
    )
    pool_pre = q_linear(h_out, "pool")

    logits = np.full((N_CLASSES,), np.nan, dtype=np.float32)
    probs = np.full((N_CLASSES,), np.nan, dtype=np.float32)
    ml.pooler_tanh_classifier(pool_pre[0], data["cls_w"], data["cls_b"], logits, probs)
    return logits, probs


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--seq", type=int, default=6, help="sequence length for the small check"
    )
    cli.add_argument(
        "--emit-driver",
        action="store_true",
        help="print the synthesized zero-glue freestanding Wasm C driver",
    )
    cli.add_argument(
        "--save",
        type=Path,
        help="directory to write .wasm, .layout.json, .mjs, and Worker files",
    )
    args = cli.parse_args()

    # 1. Verify six textbook stdlib.ml kernels under IslOracle (0 custom @kernels)
    primitives = (
        ml.linear,
        ml.multi_head_attention,
        ml.residual_layernorm,
        ml.gelu,
        ml.quant_row_i8,
        ml.pooler_tanh_classifier,
    )
    total_facts = 0
    for knl in primitives:
        facts = facts_for(knl.term, IslOracle())
        refuted = [f for f in facts if f.status is Status.REFUTED]
        assert not refuted, (knl.term.name, refuted)
        total_facts += len(facts)
    print(f"Verified 6 stdlib.ml kernels: {total_facts} ISL obligations, 0 REFUTED")

    # 2. Check fused + contracted MHA schedule and W7A8 quantization of ml.linear
    mha_sched = ml.schedule_mha(ml.multi_head_attention, target="wasm")
    assert not [f for f in mha_sched.facts() if f.status is Status.REFUTED]

    lin_q = Schedule(ml.linear, target="wasm").quantize("w", "W7A8", k_tile=16)
    assert not [f for f in lin_q.facts() if f.status is Status.REFUTED]

    data = sample_inputs(seq_len=args.seq)
    pool_layer = data["layers"]["pool"]
    assert int(pool_layer["u7"].min()) >= 0 and int(pool_layer["u7"].max()) <= 127

    x_q = np.empty((args.seq, DIM), dtype=np.int8)
    x_s = np.empty((args.seq,), dtype=np.float32)
    x_sum = np.empty((args.seq,), dtype=np.int32)
    ml.quant_row_i8(data["h_in"], x_q, x_s, x_sum)
    w_u7_2d = pool_layer["u7"].transpose(0, 2, 1, 3).reshape(DIM, DIM).astype(np.int32)
    np.testing.assert_array_equal(
        x_q.astype(np.int32) @ w_u7_2d.T - 64 * x_sum[:, None],
        x_q.astype(np.int32) @ (w_u7_2d - 64).T,
    )
    y_q = np.empty((args.seq, DIM // 4, 4), dtype=np.float32)
    lin_q.kernel(
        pool_layer["u7"],
        pool_layer["s"],
        pool_layer["b"],
        x_q.reshape(args.seq, DIM // 16, 16),
        x_s,
        x_sum,
        y_q,
    )
    y_fp32 = (
        data["h_in"] @ pool_layer["w_fp32"].T + pool_layer["b_fp32"]
    ).astype(np.float32)
    cos = float(
        np.dot(y_q.ravel(), y_fp32.ravel())
        / (np.linalg.norm(y_q) * np.linalg.norm(y_fp32))
    )
    assert cos > 0.999
    print(f"W7A8 shifted identity exact | cosine vs FP32: {cos:.6f}")

    # 3. Compose, fuse, and ISL-slice the mini Transformer classifier pipeline
    pruned, slice_rep = build_mini_classifier_pipeline(seq_len=args.seq)
    assert slice_rep.verified
    print(
        f"Mini classifier ISL [CLS] slice: {len(slice_rep.pruned_stages)} "
        f"stages pruned ({', '.join(slice_rep.pruned_stages)})"
    )

    # 4. Full 6-layer MiniLM-L6 stack: ISL [CLS] demand slicing + roofline budget
    stack = encoder_stack(
        "minilm_l6",
        n_layers=6,
        d_model=384,
        d_ff=1536,
        seq_len=28,
        norm="layernorm",
        activation="gelu",
        pre_norm=False,
        eps=1e-12,
    )
    out_name = stack.outputs[-1]
    pruned_6l, rep_6l = stack.prune_dead_slices(
        {out_name: {0: (0, 1)}},
        size_hints={"T": 28, "D": 384, "D_ff": 1536},
    )
    flop_cut_pct = round(100.0 * rep_6l.flop_reduction_ratio, 2)
    assert len(rep_6l.pruned_stages) == 11
    assert flop_cut_pct == 14.09
    budget = pruned_6l.fit_budget(
        max_ms=10.0,
        max_mem_mb=128.0,
        device="wasm_relaxed_simd",
        shape_hints={"T": 28, "D": 384, "D_ff": 1536},
        precision_candidates=("Q8_0", "Q4_0"),
        output_demand={out_name: {0: (0, 1)}},
    )
    assert budget.fits
    print(
        f"MiniLM-L6 ISL [CLS] slice: {flop_cut_pct:.2f}% FLOP cut | "
        f"roofline: {budget.est_ms:.2f} ms, {budget.est_mem_mb:.2f} MB"
    )

    # 5. Zero-glue Wasm arena + compilation & live V8 parity check
    _, driver_c, layout = emit_wasm_pipeline_driver(
        pruned,
        entry_name="classify_mini",
        alignment=16,
        weight_table_arg=False,
    )
    layout.verify()
    assert layout.scratch_bytes < layout.naive_scratch_bytes
    print(
        f"Arena: {layout.total_bytes} B total, "
        f"{layout.scratch_bytes} B scratch vs {layout.naive_scratch_bytes} B naive"
    )
    if args.emit_driver:
        print(driver_c)

    if detect_wasm_toolchain() is not None:
        mod = pruned.compile_wasm(
            entry_name="classify_mini",
            alignment=16,
            weight_table_arg=False,
            relaxed_simd=True,
            fast_math=True,
        )
        assert mod.verify_layout()
        oracle = IslOracle()
        compiled_facts = 0
        for sched in mod.unique_schedules.values():
            all_f = list(facts_for(sched.term, oracle)) + list(sched.facts())
            assert not [f for f in all_f if f.status is Status.REFUTED]
            compiled_facts += len(all_f)
        gz = len(gzip.compress(mod.wasm_bytes, 9))
        rdot = mod.simd_opcode_breakdown.get("i32x4.relaxed_dot_i8x16_i7x16_add_s", 0)
        rmadd = mod.simd_opcode_breakdown.get("f32x4.relaxed_madd", 0)
        assert rdot > 0 and rmadd > 0
        print(
            f"Wasm: {mod.size_bytes} B raw / {gz} B gz | "
            f"{mod.simd_opcode_count} v128 ops "
            f"(relaxed_dot={rdot}, relaxed_madd={rmadd}) | "
            f"{compiled_facts} obligations, 0 REFUTED"
        )
        if args.save:
            mod.save(args.save, name="classify_mini")
        if detect_wasm_runtime() is not None:
            logits_ref, probs_ref = reference_mini_classifier(data)
            run_kwargs: dict[str, Any] = {
                "h_in": data["h_in"],
                "ln1_g": data["ln1_g"],
                "ln1_b": data["ln1_b"],
                "ln2_g": data["ln2_g"],
                "ln2_b": data["ln2_b"],
                "cls_w": data["cls_w"],
                "cls_b": data["cls_b"],
                "T": args.seq,
            }
            for key, layer in data["layers"].items():
                run_kwargs[f"{key}_u7"] = layer["u7"]
                run_kwargs[f"{key}_s"] = layer["s"]
                run_kwargs[f"{key}_b"] = layer["b"]
            res = mod.run(**run_kwargs)
            np.testing.assert_allclose(res["logits"], logits_ref, atol=1e-4, rtol=1e-4)
            np.testing.assert_allclose(res["probs"], probs_ref, atol=1e-4, rtol=1e-4)
            err = float(np.max(np.abs(res["probs"] - probs_ref)))
            print(f"Live Wasm parity OK (max_abs_err={err:.2e})")


if __name__ == "__main__":
    main()
