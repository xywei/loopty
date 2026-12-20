"""Compile a verified transformer classifier to freestanding WebAssembly.

python step_7.py
python step_7.py --emit-driver
python step_7.py --save dist/mini_cls
Requires Loopty, Lanky, and NumPy. Install ``pip install "loopty[wasm]"``
(or clang + wasm-ld / zig) to compile and execute the standalone .wasm binary.
"""

# ruff: noqa: F821
from __future__ import annotations

import argparse
import gzip
from pathlib import Path

import numpy as np
from lanky.ledger import Status
from lanky.terms import dims

from loopty import (
    Arr,
    Fin,
    IslOracle,
    Pipeline,
    Schedule,
    facts_for,
    kernel,
    reduce_max,
    reduce_sum,
)
from loopty.blocks import encoder_stack, pack_w7a8_r4k16
from loopty.math import abs as l_abs
from loopty.math import exp, fmax, fmin, rint, tanh
from loopty.pipeline import Stage, emit_wasm_pipeline_driver
from loopty.wasm import detect_wasm_runtime, detect_wasm_toolchain

# Compact transformer dimensions for fast, self-contained verification.
N_HEADS = 2
HEAD_DIM = 8
DIM = N_HEADS * HEAD_DIM  # 16 (divisible by 4 and 16 for W7A8 packing)
N_CLASSES = 3

seq, d, nc, nt, k, m4, nk = dims("seq d nc nt k m4 nk")


@kernel
def cls_only_mha(
    q0: Arr[Fin[1], Fin[DIM], np.float32],
    kv: Arr[Fin[seq], Fin[2 * DIM], np.float32],
    inv_sqrt_d: np.float32,
    out0: Arr[Fin[1], Fin[DIM], np.float32],
):
    """Exact [CLS]-only multi-head attention (row 0 of [seq, seq])."""
    s: Arr[Fin[N_HEADS], Fin[seq], np.float32]
    m_buf: Arr[Fin[N_HEADS], np.float32]
    p: Arr[Fin[N_HEADS], Fin[seq], np.float32]
    l_buf: Arr[Fin[N_HEADS], np.float32]
    for h, j in s.dom:
        s[h, j] = inv_sqrt_d * reduce_sum(
            q0[0, h * HEAD_DIM + e] * kv[j, h * HEAD_DIM + e] for e in Fin[HEAD_DIM]
        )
    for h in m_buf.dom:
        if s.dom[h].size > 0:
            m_buf[h] = reduce_max(s[h, j] for j in s.dom[h])
    for h, j in p.dom:
        p[h, j] = exp(s[h, j] - m_buf[h])
    for h in l_buf.dom:
        if p.dom[h].size > 0:
            l_buf[h] = np.float32(1.0) / reduce_sum(p[h, j] for j in p.dom[h])
    for h in l_buf.dom:
        for e in Fin[HEAD_DIM]:
            out0[0, h * HEAD_DIM + e] = np.float32(0.0)
    for h, j in p.dom:
        for e in Fin[HEAD_DIM]:
            if p.dom[h].size > 0:
                out0[0, h * HEAD_DIM + e] += (p[h, j] * l_buf[h]) * kv[
                    j, DIM + h * HEAD_DIM + e
                ]


@kernel
def pooler_tanh_classifier(
    pool_pre: Arr[Fin[1], Fin[d], np.float32],
    cls_w: Arr[Fin[nc], Fin[d], np.float32],
    cls_b: Arr[Fin[nc], np.float32],
    logits: Arr[Fin[nc], np.float32],
    probs: Arr[Fin[nc], np.float32],
):
    """Fused BERT [CLS] tanh pooler, linear head, and softmax."""
    pooled: Arr[Fin[d], np.float32]
    max_l: Arr[Fin[1], np.float32]
    exps: Arr[Fin[nc], np.float32]
    inv_s: Arr[Fin[1], np.float32]
    for e in pooled.dom:
        pooled[e] = tanh(pool_pre[0, e])
    for c in logits.dom:
        logits[c] = (
            reduce_sum(pooled[e] * cls_w[c, e] for e in pooled.dom) + cls_b[c]
        )
    for k0 in max_l.dom:
        if logits.dom.size > 0:
            max_l[k0] = reduce_max(logits[c] for c in logits.dom)
    for c in exps.dom:
        exps[c] = exp(logits[c] - max_l[0])
    for k0 in inv_s.dom:
        if exps.dom.size > 0:
            inv_s[k0] = np.float32(1.0) / reduce_sum(exps[c] for c in exps.dom)
    for c in probs.dom:
        probs[c] = exps[c] * inv_s[0]


@kernel
def quant_row_i8(
    x: Arr[Fin[nt], Fin[k], np.float32],
    x_q: Arr[Fin[nt], Fin[k], np.int8],
    x_scale: Arr[Fin[nt], np.float32],
    x_sum: Arr[Fin[nt], np.int32],
):
    """Per-row dynamic symmetric int8 quantization and int32 row sum."""
    amax: Arr[Fin[nt], np.float32]
    inv_s: Arr[Fin[nt], np.float32]
    for p in x_scale.dom:
        amax[p] = np.float32(0.0)
        for j1 in x.dom[p]:
            amax[p] = fmax(amax[p], l_abs(x[p, j1]))
        x_scale[p] = fmax(amax[p] / np.float32(127.0), np.float32(1e-30))
        inv_s[p] = np.float32(1.0) / x_scale[p]
        for j2 in x_q.dom[p]:
            x_q[p, j2] = np.int8(0) + rint(
                fmin(
                    fmax(x[p, j2] * inv_s[p], np.float32(-127.0)),
                    np.float32(127.0),
                )
            )
        x_sum[p] = reduce_sum(np.int32(0) + x_q[p, j3] for j3 in x_q.dom[p])


@kernel
def w7a8_gemm(
    w_u7: Arr[Fin[m4], Fin[nk], Fin[4], Fin[16], np.uint8],
    w_scale: Arr[Fin[m4], Fin[4], np.float32],
    bias: Arr[Fin[m4], Fin[4], np.float32],
    x_q: Arr[Fin[nt], Fin[16 * nk], np.int8],
    x_scale: Arr[Fin[nt], np.float32],
    x_sum: Arr[Fin[nt], np.int32],
    out: Arr[Fin[nt], Fin[4 * m4], np.float32],
):
    """Shifted 7-bit weight x int8 activation GEMM on 4x16 packed tiles."""
    for t in w_scale.dom:
        for p in x_scale.dom:
            for r in w_scale.dom[t]:
                out[p, 4 * t + r] = bias[t, r] + (
                    w_scale[t, r]
                    * x_scale[p]
                    * (
                        reduce_sum(
                            (np.int32(0) + w_u7[t, kb, r, j])
                            * (np.int32(0) + x_q[p, 16 * kb + j])
                            for kb in w_u7.dom[t]
                            for j in w_u7.dom[t, kb, r]
                        )
                        - np.int32(64) * x_sum[p]
                    )
                )


def contracted_cls_schedule() -> Schedule:
    """Fuse head loops and contract per-head scratch to one head's footprint."""
    kc = cls_only_mha
    return (
        Schedule(kc, target="wasm")
        .fuse(kc.h[0], kc.h[1], kc.h[2], kc.h[3], kc.h[4], kc.h[5])
        .contract(kc.s, lambda h, j: j)
        .contract(kc.m_buf, lambda h: 0)
        .contract(kc.p, lambda h, j: j)
        .contract(kc.l_buf, lambda h: 0)
    )


def walkthrough():
    """Trace head 0 and head 1 reusing slot 3 of the contracted score array."""
    plan = contracted_cls_schedule()
    for head in (0, 1):
        yield plan.explain(
            point={"h": head, "j": 3},
            sizes={"seq": 6},
            of=cls_only_mha.s,
        )


def build_mini_pipeline() -> Pipeline:
    """Assemble a four-stage [CLS] attention + W7A8 pooler + classifier pipeline."""
    s_cls = contracted_cls_schedule().vectorize(cls_only_mha.p.j)
    s_pool = Schedule(pooler_tanh_classifier, target="wasm").vectorize(
        pooler_tanh_classifier.pooled.e
    )
    return Pipeline(
        "mini_cls_classifier",
        stages=[
            Stage(
                s_cls,
                args={
                    "q0": "q0",
                    "kv": "kv",
                    "inv_sqrt_d": "inv_sqrt_d",
                    "out0": "attn_out",
                },
                name="cls_attn",
            ),
            Stage(
                Schedule(quant_row_i8, target="wasm"),
                args={
                    "x": "attn_out",
                    "x_q": "act_q",
                    "x_scale": "act_scale",
                    "x_sum": "act_sum",
                },
                name="quant_attn",
            ),
            Stage(
                Schedule(w7a8_gemm, target="wasm"),
                args={
                    "w_u7": "pool_w_u7",
                    "w_scale": "pool_w_scale",
                    "bias": "pool_b",
                    "x_q": "act_q",
                    "x_scale": "act_scale",
                    "x_sum": "act_sum",
                    "out": "pool_pre",
                },
                name="pool_dense",
            ),
            Stage(
                s_pool,
                args={
                    "pool_pre": "pool_pre",
                    "cls_w": "cls_w",
                    "cls_b": "cls_b",
                    "logits": "logits",
                    "probs": "probs",
                },
                name="head",
            ),
        ],
        inputs=("q0", "kv", "pool_w_u7", "pool_w_scale", "pool_b", "cls_w", "cls_b"),
        outputs=("logits", "probs"),
        alignment=16,
    )


def sample_inputs(seq_len: int = 6, seed: int = 7) -> dict[str, np.ndarray]:
    """Deterministic synthetic inputs for numerical verification."""
    rng = np.random.default_rng(seed)
    q0 = (rng.standard_normal((1, DIM)) * 0.5).astype(np.float32)
    kv = (rng.standard_normal((seq_len, 2 * DIM)) * 0.5).astype(np.float32)
    w_fp32 = (rng.standard_normal((DIM, DIM)) * 0.4).astype(np.float32)
    b_fp32 = (rng.standard_normal((DIM,)) * 0.05).astype(np.float32)
    w_u7, w_scale = pack_w7a8_r4k16(w_fp32)
    b_r4 = np.ascontiguousarray(b_fp32.reshape(DIM // 4, 4))
    cls_w = (rng.standard_normal((N_CLASSES, DIM)) * 0.3).astype(np.float32)
    cls_b = (rng.standard_normal((N_CLASSES,)) * 0.1).astype(np.float32)
    return {
        "q0": q0,
        "kv": kv,
        "w_fp32": w_fp32,
        "b_fp32": b_fp32,
        "w_u7": w_u7,
        "w_scale": w_scale,
        "b_r4": b_r4,
        "cls_w": cls_w,
        "cls_b": cls_b,
    }


def reference_cls_mha(
    q0: np.ndarray, kv: np.ndarray, inv_sqrt_d: np.float32
) -> np.ndarray:
    """Independent NumPy reference for [CLS]-only multi-head attention."""
    seq_len = kv.shape[0]
    qh = q0.reshape(N_HEADS, HEAD_DIM)
    kh = kv[:, :DIM].reshape(seq_len, N_HEADS, HEAD_DIM).transpose(1, 0, 2)
    vh = kv[:, DIM:].reshape(seq_len, N_HEADS, HEAD_DIM).transpose(1, 0, 2)
    scores = np.einsum("hd,hjd->hj", qh, kh) * inv_sqrt_d
    scores -= scores.max(axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs /= probs.sum(axis=-1, keepdims=True)
    return np.einsum("hj,hjd->hd", probs, vh).reshape(1, DIM).astype(np.float32)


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

    # 1. Formal ISL verification on all four kernels
    total_facts = 0
    for knl in (cls_only_mha, pooler_tanh_classifier, quant_row_i8, w7a8_gemm):
        facts = facts_for(knl.term, IslOracle())
        refuted = [f for f in facts if f.status is Status.REFUTED]
        assert not refuted, (knl.term.name, refuted)
        total_facts += len(facts)
    print(f"Verified 4 kernels: {total_facts} ISL obligations, 0 REFUTED")

    # 2. Native Python check + contraction check
    data = sample_inputs(seq_len=args.seq)
    inv_sqrt_d = np.float32(1.0 / np.sqrt(HEAD_DIM))
    out0 = np.full((1, DIM), np.nan, dtype=np.float32)
    cls_only_mha(data["q0"], data["kv"], inv_sqrt_d, out0)
    np.testing.assert_allclose(
        out0, reference_cls_mha(data["q0"], data["kv"], inv_sqrt_d), atol=1e-5
    )

    s_cls = contracted_cls_schedule().vectorize(cls_only_mha.p.j)
    assert not [f for f in s_cls.facts() if f.status is Status.REFUTED]

    # 3. Shifted W7A8 identity & parity against FP32
    x_q = np.empty((1, DIM), dtype=np.int8)
    x_scale = np.empty((1,), dtype=np.float32)
    x_sum = np.empty((1,), dtype=np.int32)
    quant_row_i8(out0, x_q, x_scale, x_sum)
    w_u7_2d = data["w_u7"].transpose(0, 2, 1, 3).reshape(DIM, DIM).astype(np.int32)
    np.testing.assert_array_equal(
        x_q.astype(np.int32) @ w_u7_2d.T - 64 * x_sum[:, None],
        x_q.astype(np.int32) @ (w_u7_2d - 64).T,
    )
    pool_pre = np.empty((1, DIM), dtype=np.float32)
    w7a8_gemm(
        data["w_u7"], data["w_scale"], data["b_r4"], x_q, x_scale, x_sum, pool_pre
    )
    pool_ref = (out0 @ data["w_fp32"].T + data["b_fp32"]).astype(np.float32)
    cos = float(
        np.dot(pool_pre.ravel(), pool_ref.ravel())
        / (np.linalg.norm(pool_pre) * np.linalg.norm(pool_ref))
    )
    assert cos > 0.999
    logits_ref = np.full((N_CLASSES,), np.nan, dtype=np.float32)
    probs_ref = np.full((N_CLASSES,), np.nan, dtype=np.float32)
    pooler_tanh_classifier(
        pool_pre, data["cls_w"], data["cls_b"], logits_ref, probs_ref
    )
    print(f"W7A8 cosine vs FP32: {cos:.6f} | probs: {np.round(probs_ref, 4)}")

    # 4. 6-layer MiniLM-L6 stack: ISL [CLS] demand slicing + roofline budget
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
    pruned, slice_report = stack.prune_dead_slices(
        {out_name: {0: (0, 1)}},
        size_hints={"T": 28, "D": 384, "D_ff": 1536},
    )
    flop_cut_pct = round(100.0 * slice_report.flop_reduction_ratio, 2)
    assert len(slice_report.pruned_stages) == 11
    assert flop_cut_pct == 14.09
    budget = pruned.fit_budget(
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

    # 5. Zero-glue Wasm arena + optional compilation & live runtime check
    mini_pipe = build_mini_pipeline()
    hints = {
        "seq": args.seq,
        "nt": 1,
        "k": DIM,
        "m4": DIM // 4,
        "nk": DIM // 16,
        "d": DIM,
        "nc": N_CLASSES,
    }
    _, driver_c, layout = emit_wasm_pipeline_driver(
        mini_pipe,
        entry_name="classify_mini",
        shape_hints=hints,
        alignment=16,
        weight_table_arg=False,
    )
    layout.verify()
    print(
        f"Arena: {layout.total_bytes} B total, "
        f"{layout.scratch_bytes} B scratch vs {layout.naive_scratch_bytes} B naive"
    )
    if args.emit_driver:
        print(driver_c)

    if detect_wasm_toolchain() is not None:
        mod = mini_pipe.compile_wasm(
            entry_name="classify_mini",
            shape_hints=hints,
            alignment=16,
            weight_table_arg=False,
            relaxed_simd=True,
        )
        assert mod.verify_layout()
        gz = len(gzip.compress(mod.wasm_bytes, 9))
        rdot = mod.simd_opcode_breakdown.get("i32x4.relaxed_dot_i8x16_i7x16_add_s", 0)
        rmadd = mod.simd_opcode_breakdown.get("f32x4.relaxed_madd", 0)
        print(
            f"Wasm: {mod.size_bytes} B raw / {gz} B gz | "
            f"{mod.simd_opcode_count} v128 ops "
            f"(relaxed_dot={rdot}, relaxed_madd={rmadd})"
        )
        if args.save:
            mod.save(args.save, name="classify_mini")
        if detect_wasm_runtime() is not None:
            res = mod.run(
                q0=data["q0"],
                kv=data["kv"],
                pool_w_u7=data["w_u7"],
                pool_w_scale=data["w_scale"],
                pool_b=data["b_r4"],
                cls_w=data["cls_w"],
                cls_b=data["cls_b"],
                inv_sqrt_d=inv_sqrt_d,
                seq=args.seq,
                nt=1,
                k=DIM,
                m4=DIM // 4,
                nk=DIM // 16,
                d=DIM,
                nc=N_CLASSES,
            )
            np.testing.assert_allclose(res["logits"], logits_ref, atol=1e-4, rtol=1e-4)
            np.testing.assert_allclose(res["probs"], probs_ref, atol=1e-4, rtol=1e-4)
            err = float(np.max(np.abs(res["probs"] - probs_ref)))
            print(f"Live Wasm parity OK (max_abs_err={err:.2e})")


if __name__ == "__main__":
    main()
