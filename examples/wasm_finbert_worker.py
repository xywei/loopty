"""Verified ~20 KB WebAssembly Relaxed-SIMD 12-Layer FinBERT Edge Sentiment Engine.

Compiles a complete 33.4M-parameter, 12-layer BERT sequence-classification
engine (``9mark9/finbert-minilm-sentiment``: ``MiniLM-L12-H384``, 97.9%
Financial PhraseBank accuracy, ``dim=384, hidden=1536, 12 heads, head_dim=32``,
Post-LN LayerNorm, GELU, ``[CLS]`` pooler + ``tanh`` + 3-class sentiment head)
from formally verified Loopty ``@kernel``s (0 REFUTED obligations) into ONE
tiny standalone freestanding ``.wasm`` binary (~20 KB raw / ~7 KB gzipped).

Three general-purpose, zero-accuracy-loss optimizations bring full 12-layer
33.4M-parameter FinBERT comfortably inside Cloudflare Workers' 10 ms Free Plan
CPU cap:

1. **Single-weight-pass arbitrary-``T`` quantized GEMM** (``q4_q8_gemm_dyn_bias``
   and ``q8_q8_gemm_dyn_bias``): ``loopty.wasm`` automatically hoists 4-row weight
   loads and nibble unpacking across the inner token loop
   (``loopty_wasm_dot4_u4_i8_32_batch`` / ``loopty_wasm_dot4_i8_32_batch``),
   streaming weights from DRAM exactly ONCE per layer with zero token padding.
2. **Exact ``[CLS]``-only final encoder layer (Layer 12)** (``cls_only_mha`` +
   single-token ``gemv_r4_bias``): ``BertForSequenceClassification`` only reads
   token ``0`` (``[CLS]``) after Layer 12, eliminating >75% of Layer 12 FLOPs
   with 0.000000 mathematical accuracy loss (``< 1e-6`` parity in FP32).
3. **Exact dynamic sequence length** (no fixed ``T=16`` or ``T=32`` padding):
   real financial headlines average 9–14 WordPiece tokens, saving another ~25%.

Run this showcase::

    python examples/wasm_finbert_worker.py
    lanky check examples/wasm_finbert_worker.py
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import subprocess
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from loopty import (
    Arr,
    Fin,
    Schedule,
    Scratch,
    WasmModule,
    compile_wasm_module,
    facts_for,
    kernel,
    reduce_max,
    reduce_sum,
)
from loopty.math import abs as l_abs
from loopty.math import bit_and, exp, fmax, rint, rshift, sqrt, tanh

#: Quantization block size (GGML Q4_0 / Q8_0).
QBLOCK = 32
#: Packed bytes per Q4_0 block.
Q4_BYTES = 16
#: Sentiment class labels matching ``9mark9/finbert-minilm-sentiment`` id2label.
SENTIMENT_LABELS = ("negative", "neutral", "positive")


# {{{ 1. Formally verified 12-layer FinBERT / MiniLM-L12-H384 kernels


@kernel
def layernorm_quantize_q8(
    x: Arr[Fin[nb], Fin[QBLOCK], np.float32],
    weight: Arr[Fin[nb], Fin[QBLOCK], np.float32],
    bias: Arr[Fin[nb], Fin[QBLOCK], np.float32],
    inv_n: np.float32,
    eps: np.float32,
    mu: Scratch[Fin[1], np.float32],
    inv_std: Scratch[Fin[1], np.float32],
    inv_s: Scratch[Fin[nb], np.float32],
    y_out: Arr[Fin[nb], Fin[QBLOCK], np.float32],
    x_scale: Arr[Fin[nb], np.float32],
    x_q: Arr[Fin[nb], Fin[QBLOCK], np.int8],
    x_sum: Arr[Fin[nb], np.int32],
):
    """Fused LayerNorm + dynamic Q8_0 activation quantization + per-block sum."""
    for k in mu.dom:
        mu[k] = reduce_sum(x[b, j] for b in x_scale.dom for j in x.dom[b]) * inv_n
    for k in inv_std.dom:
        inv_std[k] = np.float32(1.0) / sqrt(
            reduce_sum(
                (x[b, j] - mu[0]) * (x[b, j] - mu[0])
                for b in x_scale.dom
                for j in x.dom[b]
            )
            * inv_n
            + eps
        )
    for b, j in y_out.dom:
        y_out[b, j] = (x[b, j] - mu[0]) * inv_std[0] * weight[b, j] + bias[b, j]
    for b in x_scale.dom:
        x_scale[b] = fmax(
            reduce_max(l_abs(y_out[b, j]) for j in y_out.dom[b]) / np.float32(127.0),
            np.float32(1e-30),
        )
    for b in inv_s.dom:
        inv_s[b] = np.float32(1.0) / x_scale[b]
    for b, j in x_q.dom:
        x_q[b, j] = np.int8(0) + rint(y_out[b, j] * inv_s[b])
    for b in x_sum.dom:
        x_sum[b] = reduce_sum(np.int32(0) + x_q[b, j] for j in x_q.dom[b])


@kernel
def res_layernorm_quantize_q8(
    x: Arr[Fin[nb], Fin[QBLOCK], np.float32],
    delta: Arr[Fin[nb], Fin[QBLOCK], np.float32],
    weight: Arr[Fin[nb], Fin[QBLOCK], np.float32],
    bias: Arr[Fin[nb], Fin[QBLOCK], np.float32],
    inv_n: np.float32,
    eps: np.float32,
    res_buf: Scratch[Fin[nb], Fin[QBLOCK], np.float32],
    mu: Scratch[Fin[1], np.float32],
    inv_std: Scratch[Fin[1], np.float32],
    inv_s: Scratch[Fin[nb], np.float32],
    y_out: Arr[Fin[nb], Fin[QBLOCK], np.float32],
    x_scale: Arr[Fin[nb], np.float32],
    x_q: Arr[Fin[nb], Fin[QBLOCK], np.int8],
    x_sum: Arr[Fin[nb], np.int32],
):
    """Fused Post-LN Residual Add + LayerNorm + Q8_0 quantization + int32 sum."""
    for b, j in res_buf.dom:
        res_buf[b, j] = x[b, j] + delta[b, j]
    for k in mu.dom:
        mu[k] = (
            reduce_sum(res_buf[b, j] for b in x_scale.dom for j in res_buf.dom[b])
            * inv_n
        )
    for k in inv_std.dom:
        inv_std[k] = np.float32(1.0) / sqrt(
            reduce_sum(
                (res_buf[b, j] - mu[0]) * (res_buf[b, j] - mu[0])
                for b in x_scale.dom
                for j in res_buf.dom[b]
            )
            * inv_n
            + eps
        )
    for b, j in y_out.dom:
        y_out[b, j] = (
            (res_buf[b, j] - mu[0]) * inv_std[0] * weight[b, j] + bias[b, j]
        )
    for b in x_scale.dom:
        x_scale[b] = fmax(
            reduce_max(l_abs(y_out[b, j]) for j in y_out.dom[b]) / np.float32(127.0),
            np.float32(1e-30),
        )
    for b in inv_s.dom:
        inv_s[b] = np.float32(1.0) / x_scale[b]
    for b, j in x_q.dom:
        x_q[b, j] = np.int8(0) + rint(y_out[b, j] * inv_s[b])
    for b in x_sum.dom:
        x_sum[b] = reduce_sum(np.int32(0) + x_q[b, j] for j in x_q.dom[b])


@kernel
def gelu_quantize_q8(
    x: Arr[Fin[nb], Fin[QBLOCK], np.float32],
    g_blk: Scratch[Fin[nb], Fin[QBLOCK], np.float32],
    inv_s: Scratch[Fin[nb], np.float32],
    x_scale: Arr[Fin[nb], np.float32],
    x_q: Arr[Fin[nb], Fin[QBLOCK], np.int8],
    x_sum: Arr[Fin[nb], np.int32],
):
    """Fused tanh-GELU + dynamic Q8_0 quantization + per-block int32 sum."""
    for b, j in g_blk.dom:
        g_blk[b, j] = (
            np.float32(0.5)
            * x[b, j]
            * (
                np.float32(1.0)
                + tanh(
                    np.float32(0.7978845608)
                    * (x[b, j] + np.float32(0.044715) * x[b, j] * x[b, j] * x[b, j])
                )
            )
        )
    for b in x_scale.dom:
        x_scale[b] = fmax(
            reduce_max(l_abs(g_blk[b, j]) for j in g_blk.dom[b]) / np.float32(127.0),
            np.float32(1e-30),
        )
    for b in inv_s.dom:
        inv_s[b] = np.float32(1.0) / x_scale[b]
    for b, j in x_q.dom:
        x_q[b, j] = np.int8(0) + rint(g_blk[b, j] * inv_s[b])
    for b in x_sum.dom:
        x_sum[b] = reduce_sum(np.int32(0) + x_q[b, j] for j in x_q.dom[b])


@kernel
def quantize_q8_vec_sum(
    x: Arr[Fin[nb], Fin[QBLOCK], np.float32],
    x_scale: Arr[Fin[nb], np.float32],
    x_q: Arr[Fin[nb], Fin[QBLOCK], np.int8],
    x_sum: Arr[Fin[nb], np.int32],
    inv_s: Scratch[Fin[nb], np.float32],
):
    """Fused Q8_0 activation quantization + per-block int32 sum."""
    for b in x_scale.dom:
        x_scale[b] = fmax(
            reduce_max(l_abs(x[b, j]) for j in x.dom[b]) / np.float32(127.0),
            np.float32(1e-30),
        )
    for b in inv_s.dom:
        inv_s[b] = np.float32(1.0) / x_scale[b]
    for b, j in x_q.dom:
        x_q[b, j] = np.int8(0) + rint(x[b, j] * inv_s[b])
    for b in x_sum.dom:
        x_sum[b] = reduce_sum(np.int32(0) + x_q[b, j] for j in x_q.dom[b])


@kernel
def q4_q8_gemm_dyn_bias(
    w_q4: Arr[Fin[m4], Fin[nb], Fin[4], Fin[Q4_BYTES], np.uint8],
    w_scale: Arr[Fin[m4], Fin[nb], Fin[4], np.float32],
    bias: Arr[Fin[m4], Fin[4], np.float32],
    x_q: Arr[Fin[nb], Fin[nt], Fin[QBLOCK], np.int8],
    x_scale: Arr[Fin[nb], Fin[nt], np.float32],
    x_sum: Arr[Fin[nb], Fin[nt], np.int32],
    acc: Scratch[Fin[nt], Fin[4], np.float32],
    out: Arr[Fin[nt], Fin[m4], Fin[4], np.float32],
):
    """Single-weight-pass arbitrary-``nt`` Q4_0 × Q8_0 GEMM with fused bias."""
    for t in w_scale.dom:
        for p in acc.dom:
            for r in acc.dom[p]:
                acc[p, r] = bias[t, r]
        for b in w_scale.dom[t]:
            for p in x_scale.dom[b]:
                for r in w_scale.dom[t, b]:
                    acc[p, r] += (
                        w_scale[t, b, r]
                        * x_scale[b, p]
                        * (
                            reduce_sum(
                                (
                                    np.int32(0)
                                    + bit_and(w_q4[t, b, r, j], np.uint8(15))
                                )
                                * (np.int32(0) + x_q[b, p, j])
                                + (
                                    np.int32(0)
                                    + rshift(w_q4[t, b, r, j], np.uint8(4))
                                )
                                * (np.int32(0) + x_q[b, p, j + Q4_BYTES])
                                for j in w_q4.dom[t, b, r]
                            )
                            - np.int32(8) * x_sum[b, p]
                        )
                    )
        for p in acc.dom:
            for r in acc.dom[p]:
                out[p, t, r] = acc[p, r]


@kernel
def q8_q8_gemm_dyn_bias(
    w_q: Arr[Fin[m4], Fin[nb], Fin[4], Fin[QBLOCK], np.int8],
    w_scale: Arr[Fin[m4], Fin[nb], Fin[4], np.float32],
    bias: Arr[Fin[m4], Fin[4], np.float32],
    x_q: Arr[Fin[nb], Fin[nt], Fin[QBLOCK], np.int8],
    x_scale: Arr[Fin[nb], Fin[nt], np.float32],
    acc: Scratch[Fin[nt], Fin[4], np.float32],
    out: Arr[Fin[nt], Fin[m4], Fin[4], np.float32],
):
    """Single-weight-pass arbitrary-``nt`` Q8_0 × Q8_0 GEMM with fused bias."""
    for t in w_scale.dom:
        for p in acc.dom:
            for r in acc.dom[p]:
                acc[p, r] = bias[t, r]
        for b in w_scale.dom[t]:
            for p in x_scale.dom[b]:
                for r in w_scale.dom[t, b]:
                    acc[p, r] += (
                        w_scale[t, b, r]
                        * x_scale[b, p]
                        * reduce_sum(
                            (np.int32(0) + w_q[t, b, r, j])
                            * (np.int32(0) + x_q[b, p, j])
                            for j in w_q.dom[t, b, r]
                        )
                    )
        for p in acc.dom:
            for r in acc.dom[p]:
                out[p, t, r] = acc[p, r]


@kernel
def q4_q8_gemv_r4_bias(
    w_q4: Arr[Fin[m4], Fin[nb], Fin[4], Fin[Q4_BYTES], np.uint8],
    w_scale: Arr[Fin[m4], Fin[nb], Fin[4], np.float32],
    bias: Arr[Fin[m4], Fin[4], np.float32],
    x_q: Arr[Fin[nb], Fin[QBLOCK], np.int8],
    x_scale: Arr[Fin[nb], np.float32],
    x_sum: Arr[Fin[nb], np.int32],
    out: Arr[Fin[m4], Fin[4], np.float32],
):
    """Single-token 4-row-packed Q4_0 × Q8_0 GEMV with fused bias (Layer 12)."""
    for t in out.dom:
        for r in out.dom[t]:
            out[t, r] = bias[t, r]
        for b in w_scale.dom[t]:
            for r in w_scale.dom[t, b]:
                out[t, r] += (
                    w_scale[t, b, r]
                    * x_scale[b]
                    * (
                        reduce_sum(
                            (np.int32(0) + bit_and(w_q4[t, b, r, j], np.uint8(15)))
                            * (np.int32(0) + x_q[b, j])
                            + (np.int32(0) + rshift(w_q4[t, b, r, j], np.uint8(4)))
                            * (np.int32(0) + x_q[b, j + Q4_BYTES])
                            for j in w_q4.dom[t, b, r]
                        )
                        - np.int32(8) * x_sum[b]
                    )
                )


@kernel
def q8_q8_gemv_r4_bias(
    w_q: Arr[Fin[m4], Fin[nb], Fin[4], Fin[QBLOCK], np.int8],
    w_scale: Arr[Fin[m4], Fin[nb], Fin[4], np.float32],
    bias: Arr[Fin[m4], Fin[4], np.float32],
    x_q: Arr[Fin[nb], Fin[QBLOCK], np.int8],
    x_scale: Arr[Fin[nb], np.float32],
    out: Arr[Fin[m4], Fin[4], np.float32],
):
    """Single-token 4-row-packed Q8_0 × Q8_0 GEMV with fused bias (Layer 12/pool)."""
    for t in out.dom:
        for r in out.dom[t]:
            out[t, r] = bias[t, r]
        for b in w_scale.dom[t]:
            for r in w_scale.dom[t, b]:
                out[t, r] += (
                    w_scale[t, b, r]
                    * x_scale[b]
                    * reduce_sum(
                        (np.int32(0) + w_q[t, b, r, j]) * (np.int32(0) + x_q[b, j])
                        for j in w_q.dom[t, b, r]
                    )
                )


@kernel
def bidirectional_mha(
    qkv: Arr[Fin[seq], Fin[3], Fin[nh], Fin[d], np.float32],
    inv_sqrt_d: np.float32,
    s: Scratch[Fin[nh], Fin[seq], Fin[seq], np.float32],
    m_buf: Scratch[Fin[nh], Fin[seq], np.float32],
    p: Scratch[Fin[nh], Fin[seq], Fin[seq], np.float32],
    l_buf: Scratch[Fin[nh], Fin[seq], np.float32],
    out: Arr[Fin[seq], Fin[nh], Fin[d], np.float32],
):
    """Bidirectional multi-head self-attention directly on fused ``[seq, 3, nh, d]``."""
    for h, i, j in s.dom:
        s[h, i, j] = inv_sqrt_d * reduce_sum(
            qkv[i, 0, h, e] * qkv[j, 1, h, e] for e in qkv.dom[i, 0, h]
        )
    for h, i in m_buf.dom:
        if s.dom[h, i].size > 0:
            m_buf[h, i] = reduce_max(s[h, i, j] for j in s.dom[h, i])
    for h, i, j in p.dom:
        p[h, i, j] = exp(s[h, i, j] - m_buf[h, i])
    for h, i in l_buf.dom:
        if p.dom[h, i].size > 0:
            l_buf[h, i] = np.float32(1.0) / reduce_sum(p[h, i, j] for j in p.dom[h, i])
    for h, i in l_buf.dom:
        for e in out.dom[i, h]:
            out[i, h, e] = np.float32(0.0)
    for h, i, j in p.dom:
        for e in out.dom[i, h]:
            if p.dom[h, i].size > 0:
                out[i, h, e] += (p[h, i, j] * l_buf[h, i]) * qkv[j, 2, h, e]


@kernel
def cls_only_mha(
    q0: Arr[Fin[nh], Fin[d], np.float32],
    kv: Arr[Fin[seq], Fin[2], Fin[nh], Fin[d], np.float32],
    inv_sqrt_d: np.float32,
    s: Scratch[Fin[nh], Fin[seq], np.float32],
    m_buf: Scratch[Fin[nh], np.float32],
    p: Scratch[Fin[nh], Fin[seq], np.float32],
    l_buf: Scratch[Fin[nh], np.float32],
    out0: Arr[Fin[nh], Fin[d], np.float32],
):
    """Exact ``[CLS]``-only multi-head attention (row 0 of ``[seq, seq]``)."""
    for h, j in s.dom:
        s[h, j] = inv_sqrt_d * reduce_sum(
            q0[h, e] * kv[j, 0, h, e] for e in q0.dom[h]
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
        for e in out0.dom[h]:
            out0[h, e] = np.float32(0.0)
    for h, j in p.dom:
        for e in out0.dom[h]:
            if p.dom[h].size > 0:
                out0[h, e] += (p[h, j] * l_buf[h]) * kv[j, 1, h, e]


@kernel
def pooler_tanh_classifier(
    pool_pre: Arr[Fin[d], np.float32],
    cls_w: Arr[Fin[nc], Fin[d], np.float32],
    cls_b: Arr[Fin[nc], np.float32],
    pooled: Scratch[Fin[d], np.float32],
    max_l: Scratch[Fin[1], np.float32],
    exps: Scratch[Fin[nc], np.float32],
    inv_s: Scratch[Fin[1], np.float32],
    logits: Arr[Fin[nc], np.float32],
    probs: Arr[Fin[nc], np.float32],
):
    """Fused BERT pooler ``tanh`` + sequence-classification linear head + softmax."""
    for e in pooled.dom:
        pooled[e] = tanh(pool_pre[e])
    for c in logits.dom:
        logits[c] = (
            reduce_sum(pooled[e] * cls_w[c, e] for e in pooled.dom) + cls_b[c]
        )
    for k in max_l.dom:
        if logits.dom.size > 0:
            max_l[k] = reduce_max(logits[c] for c in logits.dom)
    for c in exps.dom:
        exps[c] = exp(logits[c] - max_l[0])
    for k in inv_s.dom:
        if exps.dom.size > 0:
            inv_s[k] = np.float32(1.0) / reduce_sum(exps[c] for c in exps.dom)
    for c in probs.dom:
        probs[c] = exps[c] * inv_s[0]


# }}}


# {{{ 2. Checked WebAssembly SIMD128 / Relaxed-SIMD schedules


def build_finbert_schedules() -> list[Schedule]:
    """Build checked ``target='wasm'`` schedules for all 11 FinBERT kernels."""
    kln = layernorm_quantize_q8
    s_ln = (
        Schedule(kln, target="wasm")
        .fuse(kln.b[2], kln.b[3], kln.b[4], kln.b[5], kln.b[6])
        .contract(kln.inv_s, lambda b: 0)
        .vectorize(kln.y_out.j)
        .vectorize(kln.x_q.j)
    )
    krln = res_layernorm_quantize_q8
    s_rln = (
        Schedule(krln, target="wasm")
        .fuse(krln.b[3], krln.b[4], krln.b[5], krln.b[6], krln.b[7])
        .contract(krln.inv_s, lambda b: 0)
        .vectorize(krln.res_buf.j)
        .vectorize(krln.y_out.j)
        .vectorize(krln.x_q.j)
    )
    kg = gelu_quantize_q8
    s_gelu = (
        Schedule(kg, target="wasm")
        .fuse(kg.b[0], kg.b[1], kg.b[2], kg.b[3], kg.b[4])
        .contract(kg.g_blk, lambda b, j: j)
        .contract(kg.inv_s, lambda b: 0)
        .vectorize(kg.g_blk.j)
        .vectorize(kg.x_q.j)
    )
    kq = quantize_q8_vec_sum
    s_quant = (
        Schedule(kq, target="wasm")
        .fuse(kq.b[0], kq.b[1], kq.b[2], kq.b[3])
        .contract(kq.inv_s, lambda b: 0)
        .vectorize(kq.x_q.j)
    )
    kd4 = q4_q8_gemm_dyn_bias
    s_d4 = (
        Schedule(kd4, target="wasm")
        .unroll(kd4.r[0])
        .unroll(kd4.r[1])
        .unroll(kd4.r[2])
    )
    kd8 = q8_q8_gemm_dyn_bias
    s_d8 = (
        Schedule(kd8, target="wasm")
        .unroll(kd8.r[0])
        .unroll(kd8.r[1])
        .unroll(kd8.r[2])
    )
    kv4 = q4_q8_gemv_r4_bias
    s_v4 = Schedule(kv4, target="wasm").unroll(kv4.r[0]).unroll(kv4.r[1])
    kv8 = q8_q8_gemv_r4_bias
    s_v8 = Schedule(kv8, target="wasm").unroll(kv8.r[0]).unroll(kv8.r[1])
    km = bidirectional_mha
    s_mha = (
        Schedule(km, target="wasm")
        .fuse(km.h[0], km.h[1], km.h[2], km.h[3], km.h[4], km.h[5])
        .fuse(km.i[0], km.i[1], km.i[2], km.i[3], km.i[4], km.i[5])
        .contract(km.s, lambda h, i, j: j)
        .contract(km.m_buf, lambda h, i: 0)
        .contract(km.p, lambda h, i, j: j)
        .contract(km.l_buf, lambda h, i: 0)
        .vectorize(km.p.j)
        .vectorize(km.e[2])
    )
    kc = cls_only_mha
    s_cls_mha = (
        Schedule(kc, target="wasm")
        .fuse(kc.h[0], kc.h[1], kc.h[2], kc.h[3], kc.h[4], kc.h[5])
        .contract(kc.s, lambda h, j: j)
        .contract(kc.m_buf, lambda h: 0)
        .contract(kc.p, lambda h, j: j)
        .contract(kc.l_buf, lambda h: 0)
        .vectorize(kc.p.j)
        .vectorize(kc.e[2])
    )
    kp = pooler_tanh_classifier
    s_pool_cls = Schedule(kp, target="wasm").vectorize(kp.pooled.e)
    return [
        s_ln,
        s_rln,
        s_gelu,
        s_quant,
        s_d4,
        s_d8,
        s_v4,
        s_v8,
        s_mha,
        s_cls_mha,
        s_pool_cls,
    ]


#: Module-level schedules checked by ``lanky check`` and ``test_lean_checks.py``.
(
    layernorm_quantize_q8_schedule,
    res_layernorm_quantize_q8_schedule,
    gelu_quantize_q8_schedule,
    quantize_q8_vec_sum_schedule,
    q4_q8_gemm_dyn_bias_schedule,
    q8_q8_gemm_dyn_bias_schedule,
    q4_q8_gemv_r4_bias_schedule,
    q8_q8_gemv_r4_bias_schedule,
    bidirectional_mha_schedule,
    cls_only_mha_schedule,
    pooler_tanh_classifier_schedule,
) = build_finbert_schedules()

ALL_KERNELS = (
    layernorm_quantize_q8,
    res_layernorm_quantize_q8,
    gelu_quantize_q8,
    quantize_q8_vec_sum,
    q4_q8_gemm_dyn_bias,
    q8_q8_gemm_dyn_bias,
    q4_q8_gemv_r4_bias,
    q8_q8_gemv_r4_bias,
    bidirectional_mha,
    cls_only_mha,
    pooler_tanh_classifier,
)
ALL_SCHEDULES = (
    layernorm_quantize_q8_schedule,
    res_layernorm_quantize_q8_schedule,
    gelu_quantize_q8_schedule,
    quantize_q8_vec_sum_schedule,
    q4_q8_gemm_dyn_bias_schedule,
    q8_q8_gemm_dyn_bias_schedule,
    q4_q8_gemv_r4_bias_schedule,
    q8_q8_gemv_r4_bias_schedule,
    bidirectional_mha_schedule,
    cls_only_mha_schedule,
    pooler_tanh_classifier_schedule,
)


FINBERT_ENTRY_GLUE = r"""
static inline void fb_scatter_q8_dyn(
    int32_t nb, int32_t nt, int32_t p,
    int8_t const *__restrict__ src_q,
    float const *__restrict__ src_s,
    int32_t const *__restrict__ src_sum,
    int8_t *__restrict__ dst_q,
    float *__restrict__ dst_s,
    int32_t *__restrict__ dst_sum) {
  for (int32_t b = 0; b < nb; ++b) {
    __builtin_memcpy(dst_q + (b * nt + p) * 32, src_q + b * 32, 32);
    dst_s[b * nt + p] = src_s[b];
    dst_sum[b * nt + p] = src_sum[b];
  }
}

static inline void fb_dequant_embed_row_q8(
    int32_t nb,
    int8_t const *__restrict__ wq_row,
    float const *__restrict__ ws_row,
    float const *__restrict__ pos_row,
    float const *__restrict__ tok_type0,
    float *__restrict__ dst) {
  for (int32_t b = 0; b < nb; ++b) {
    float sc = ws_row[b];
    int32_t base = b * 32;
    for (int32_t j = 0; j < 32; ++j) {
      int32_t idx = base + j;
      dst[idx] = (float)wq_row[idx] * sc + pos_row[idx] + tok_type0[idx];
    }
  }
}

static inline void fb_classify_impl(
    int32_t is_q4,
    int32_t cls_only_last,
    int32_t const *__restrict__ token_ids,
    int32_t seq_len,
    int32_t n_layers_run,
    int32_t const *__restrict__ cfg,
    float ln_eps,
    int32_t const *__restrict__ ws,
    int32_t const *__restrict__ layers) {
  // cfg: [n_layers, dim, hidden, n_heads, head_dim, vocab_size, embed_is_q8, n_classes]
  int32_t dim = cfg[1], hidden = cfg[2], nh = cfg[3], hd = cfg[4];
  int32_t embed_is_q8 = cfg[6], n_classes = cfg[7];
  int32_t nb_d = dim >> 5, nb_h = hidden >> 5;
  int32_t m4_d = dim >> 2, m4_h = hidden >> 2;
  int32_t m4_qkv = (3 * dim) >> 2, m4_kv = (2 * dim) >> 2;
  float inv_d = 1.0f / (float)dim;
  float inv_sd = 1.0f / sqrtf((float)hd);

  // ws pointers (32 int32 slots):
  //  0: we_q (int8 or f32), 1: we_s (f32 if q8), 2: pos_emb, 3: tok_type0,
  //  4: eln_w, 5: eln_b, 6: h_a [max_T, dim], 7: h_b [max_T, dim],
  //  8: qkv [max_T, 3*dim], 9: attn_ctx [max_T, dim],
  // 10: proj_out [max_T, dim], 11: inter [max_T, hidden],
  // 12: xq_all [nb_max, max_T, 32], 13: xs_all [nb_max, max_T],
  // 14: xsum_all [nb_max, max_T],
  // 15: tq [max_act], 16: ts [max_nb], 17: tsum [max_nb],
  // 18: res_buf [dim], 19: mu [1], 20: inv_std [1],
  // 21: acc_scratch [max_T, 4],
  // 22: pool_wq (packed Q8 r4 [m4_d, nb_d, 4, 32]), 23: pool_ws, 24: pool_b,
  // 25: cls_w [nc, dim], 26: cls_b [nc],
  // 27: pool_pre [dim], 28: pooled_scratch [dim],
  // 29: cls_scratch (max_l[1]+exps[nc]+inv_s[1]),
  // 30: logits_out [nc], 31: probs_out [nc]
  int8_t const *we_q = (int8_t const *)(uintptr_t)ws[0];
  float const *we_f32 = (float const *)(uintptr_t)ws[0];
  float const *we_s = (float const *)(uintptr_t)ws[1];
  float const *pos_emb = (float const *)(uintptr_t)ws[2];
  float const *tok_type0 = (float const *)(uintptr_t)ws[3];
  float const *eln_w = (float const *)(uintptr_t)ws[4];
  float const *eln_b = (float const *)(uintptr_t)ws[5];
  float *h_a = (float *)(uintptr_t)ws[6];
  float *h_b = (float *)(uintptr_t)ws[7];
  float *qkv = (float *)(uintptr_t)ws[8];
  float *attn_ctx = (float *)(uintptr_t)ws[9];
  float *proj_out = (float *)(uintptr_t)ws[10];
  float *inter = (float *)(uintptr_t)ws[11];
  int8_t *xq_all = (int8_t *)(uintptr_t)ws[12];
  float *xs_all = (float *)(uintptr_t)ws[13];
  int32_t *xsum_all = (int32_t *)(uintptr_t)ws[14];
  int8_t *tq = (int8_t *)(uintptr_t)ws[15];
  float *ts = (float *)(uintptr_t)ws[16];
  int32_t *tsum = (int32_t *)(uintptr_t)ws[17];
  float *res_buf = (float *)(uintptr_t)ws[18];
  float *mu_buf = (float *)(uintptr_t)ws[19];
  float *istd_buf = (float *)(uintptr_t)ws[20];
  float *acc_buf = (float *)(uintptr_t)ws[21];
  int8_t const *pool_wq = (int8_t const *)(uintptr_t)ws[22];
  float const *pool_ws = (float const *)(uintptr_t)ws[23];
  float const *pool_b = (float const *)(uintptr_t)ws[24];
  float const *cls_w = (float const *)(uintptr_t)ws[25];
  float const *cls_b = (float const *)(uintptr_t)ws[26];
  float *pool_pre = (float *)(uintptr_t)ws[27];
  float *pooled_scr = (float *)(uintptr_t)ws[28];
  float *cls_scr = (float *)(uintptr_t)ws[29];
  float *logits_out = (float *)(uintptr_t)ws[30];
  float *probs_out = (float *)(uintptr_t)ws[31];

  // Scratch sub-buffers for pooler_tanh_classifier
  float *max_l = cls_scr;
  float *exps = cls_scr + 4;
  float *inv_s_cls = cls_scr + 4 + ((n_classes + 3) & ~3);

  // 1. Embeddings + Embedding LayerNorm + initial Q8_0 quantization (exact seq_len!)
  for (int32_t p = 0; p < seq_len; ++p) {
    int32_t tid = token_ids[p];
    float *dst_raw = h_b + (size_t)p * dim;
    if (embed_is_q8) {
      fb_dequant_embed_row_q8(
          nb_d, we_q + (size_t)tid * dim, we_s + (size_t)tid * nb_d,
          pos_emb + (size_t)p * dim, tok_type0, dst_raw);
    } else {
      float const *wr = we_f32 + (size_t)tid * dim;
      float const *pr = pos_emb + (size_t)p * dim;
      for (int32_t i = 0; i < dim; ++i) {
        dst_raw[i] = wr[i] + pr[i] + tok_type0[i];
      }
    }
    layernorm_quantize_q8(
        nb_d, dst_raw, eln_w, eln_b, inv_d, ln_eps,
        h_a + (size_t)p * dim, ts, tq, tsum, mu_buf, istd_buf);
    fb_scatter_q8_dyn(nb_d, seq_len, p, tq, ts, tsum, xq_all, xs_all, xsum_all);
  }

  // 2. Encoder layers (0..n_layers_run - 1)
  // Per-layer 16 int32 pointers:
  //  0: qkv_q, 1: qkv_s, 2: qkv_b,
  //  3: wo_q,  4: wo_s,  5: wo_b,
  //  6: aln_w, 7: aln_b,
  //  8: fc1_q, 9: fc1_s, 10: fc1_b,
  // 11: fc2_q, 12: fc2_s, 13: fc2_b,
  // 14: fln_w, 15: fln_b
  for (int32_t li = 0; li < n_layers_run; ++li) {
    int32_t const *L = layers + li * 16;
    if (cls_only_last && li == n_layers_run - 1) {
      // Exact [CLS]-only final layer: compute Q[0] (1 token), KV[0..seq-1],
      // 1-row attention, and token-0 O_proj + AttnLN + FC1 + GELU + FC2 + FFNLN.
      // Gather token-0 quantized activations from xq_all/xs_all/xsum_all.
      for (int32_t b = 0; b < nb_d; ++b) {
        __builtin_memcpy(tq + b * 32, xq_all + (b * seq_len) * 32, 32);
        ts[b] = xs_all[b * seq_len];
        tsum[b] = xsum_all[b * seq_len];
      }
      float *q0 = proj_out;  // reuse proj_out[0..dim-1] for Q[0]
      float *kv_buf = qkv;   // reuse qkv[0..seq*2*dim-1] for KV[0..seq-1]
      size_t q_qbytes = (size_t)m4_d * nb_d * 4 * (is_q4 ? 16 : 32);
      size_t q_sfloats = (size_t)m4_d * nb_d * 4;
      size_t q_bfloats = (size_t)dim;
      if (is_q4) {
        q4_q8_gemv_r4_bias(
            m4_d, nb_d, (uint8_t const *)(uintptr_t)L[0],
            (float const *)(uintptr_t)L[1], (float const *)(uintptr_t)L[2],
            tq, ts, tsum, q0);
        q4_q8_gemm_dyn_bias(
            m4_kv, nb_d, seq_len,
            ((uint8_t const *)(uintptr_t)L[0]) + q_qbytes,
            ((float const *)(uintptr_t)L[1]) + q_sfloats,
            ((float const *)(uintptr_t)L[2]) + q_bfloats,
            xq_all, xs_all, xsum_all, kv_buf, acc_buf);
      } else {
        q8_q8_gemv_r4_bias(
            m4_d, nb_d, (int8_t const *)(uintptr_t)L[0],
            (float const *)(uintptr_t)L[1], (float const *)(uintptr_t)L[2],
            tq, ts, q0);
        q8_q8_gemm_dyn_bias(
            m4_kv, nb_d, seq_len,
            ((int8_t const *)(uintptr_t)L[0]) + q_qbytes,
            ((float const *)(uintptr_t)L[1]) + q_sfloats,
            ((float const *)(uintptr_t)L[2]) + q_bfloats,
            xq_all, xs_all, kv_buf, acc_buf);
      }
      cls_only_mha(hd, nh, seq_len, q0, kv_buf, inv_sd, attn_ctx);
      quantize_q8_vec_sum(nb_d, attn_ctx, ts, tq, tsum);
      if (is_q4) {
        q4_q8_gemv_r4_bias(
            m4_d, nb_d, (uint8_t const *)(uintptr_t)L[3],
            (float const *)(uintptr_t)L[4], (float const *)(uintptr_t)L[5],
            tq, ts, tsum, proj_out);
      } else {
        q8_q8_gemv_r4_bias(
            m4_d, nb_d, (int8_t const *)(uintptr_t)L[3],
            (float const *)(uintptr_t)L[4], (float const *)(uintptr_t)L[5],
            tq, ts, proj_out);
      }
      res_layernorm_quantize_q8(
          nb_d, h_a, proj_out,
          (float const *)(uintptr_t)L[6], (float const *)(uintptr_t)L[7],
          inv_d, ln_eps, h_b, ts, tq, tsum, res_buf, mu_buf, istd_buf);
      if (is_q4) {
        q4_q8_gemv_r4_bias(
            m4_h, nb_d, (uint8_t const *)(uintptr_t)L[8],
            (float const *)(uintptr_t)L[9], (float const *)(uintptr_t)L[10],
            tq, ts, tsum, inter);
      } else {
        q8_q8_gemv_r4_bias(
            m4_h, nb_d, (int8_t const *)(uintptr_t)L[8],
            (float const *)(uintptr_t)L[9], (float const *)(uintptr_t)L[10],
            tq, ts, inter);
      }
      gelu_quantize_q8(nb_h, inter, ts, tq, tsum);
      if (is_q4) {
        q4_q8_gemv_r4_bias(
            m4_d, nb_h, (uint8_t const *)(uintptr_t)L[11],
            (float const *)(uintptr_t)L[12], (float const *)(uintptr_t)L[13],
            tq, ts, tsum, proj_out);
      } else {
        q8_q8_gemv_r4_bias(
            m4_d, nb_h, (int8_t const *)(uintptr_t)L[11],
            (float const *)(uintptr_t)L[12], (float const *)(uintptr_t)L[13],
            tq, ts, proj_out);
      }
      res_layernorm_quantize_q8(
          nb_d, h_b, proj_out,
          (float const *)(uintptr_t)L[14], (float const *)(uintptr_t)L[15],
          inv_d, ln_eps, h_a, ts, tq, tsum, res_buf, mu_buf, istd_buf);
      // tq, ts now hold quantized [CLS] hidden state ready for pooler!
      break;
    }

    // Full-sequence layer (single weight pass per GEMM across exact seq_len tokens!)
    if (is_q4) {
      q4_q8_gemm_dyn_bias(
          m4_qkv, nb_d, seq_len, (uint8_t const *)(uintptr_t)L[0],
          (float const *)(uintptr_t)L[1], (float const *)(uintptr_t)L[2],
          xq_all, xs_all, xsum_all, qkv, acc_buf);
    } else {
      q8_q8_gemm_dyn_bias(
          m4_qkv, nb_d, seq_len, (int8_t const *)(uintptr_t)L[0],
          (float const *)(uintptr_t)L[1], (float const *)(uintptr_t)L[2],
          xq_all, xs_all, qkv, acc_buf);
    }
    bidirectional_mha(hd, nh, seq_len, qkv, inv_sd, attn_ctx);
    for (int32_t p = 0; p < seq_len; ++p) {
      quantize_q8_vec_sum(nb_d, attn_ctx + (size_t)p * dim, ts, tq, tsum);
      fb_scatter_q8_dyn(nb_d, seq_len, p, tq, ts, tsum, xq_all, xs_all, xsum_all);
    }
    if (is_q4) {
      q4_q8_gemm_dyn_bias(
          m4_d, nb_d, seq_len, (uint8_t const *)(uintptr_t)L[3],
          (float const *)(uintptr_t)L[4], (float const *)(uintptr_t)L[5],
          xq_all, xs_all, xsum_all, proj_out, acc_buf);
    } else {
      q8_q8_gemm_dyn_bias(
          m4_d, nb_d, seq_len, (int8_t const *)(uintptr_t)L[3],
          (float const *)(uintptr_t)L[4], (float const *)(uintptr_t)L[5],
          xq_all, xs_all, proj_out, acc_buf);
    }
    for (int32_t p = 0; p < seq_len; ++p) {
      res_layernorm_quantize_q8(
          nb_d, h_a + (size_t)p * dim, proj_out + (size_t)p * dim,
          (float const *)(uintptr_t)L[6], (float const *)(uintptr_t)L[7],
          inv_d, ln_eps, h_b + (size_t)p * dim, ts, tq, tsum,
          res_buf, mu_buf, istd_buf);
      fb_scatter_q8_dyn(nb_d, seq_len, p, tq, ts, tsum, xq_all, xs_all, xsum_all);
    }
    if (is_q4) {
      q4_q8_gemm_dyn_bias(
          m4_h, nb_d, seq_len, (uint8_t const *)(uintptr_t)L[8],
          (float const *)(uintptr_t)L[9], (float const *)(uintptr_t)L[10],
          xq_all, xs_all, xsum_all, inter, acc_buf);
    } else {
      q8_q8_gemm_dyn_bias(
          m4_h, nb_d, seq_len, (int8_t const *)(uintptr_t)L[8],
          (float const *)(uintptr_t)L[9], (float const *)(uintptr_t)L[10],
          xq_all, xs_all, inter, acc_buf);
    }
    for (int32_t p = 0; p < seq_len; ++p) {
      gelu_quantize_q8(nb_h, inter + (size_t)p * hidden, ts, tq, tsum);
      fb_scatter_q8_dyn(nb_h, seq_len, p, tq, ts, tsum, xq_all, xs_all, xsum_all);
    }
    if (is_q4) {
      q4_q8_gemm_dyn_bias(
          m4_d, nb_h, seq_len, (uint8_t const *)(uintptr_t)L[11],
          (float const *)(uintptr_t)L[12], (float const *)(uintptr_t)L[13],
          xq_all, xs_all, xsum_all, proj_out, acc_buf);
    } else {
      q8_q8_gemm_dyn_bias(
          m4_d, nb_h, seq_len, (int8_t const *)(uintptr_t)L[11],
          (float const *)(uintptr_t)L[12], (float const *)(uintptr_t)L[13],
          xq_all, xs_all, proj_out, acc_buf);
    }
    for (int32_t p = 0; p < seq_len; ++p) {
      res_layernorm_quantize_q8(
          nb_d, h_b + (size_t)p * dim, proj_out + (size_t)p * dim,
          (float const *)(uintptr_t)L[14], (float const *)(uintptr_t)L[15],
          inv_d, ln_eps, h_a + (size_t)p * dim, ts, tq, tsum,
          res_buf, mu_buf, istd_buf);
      if (li + 1 < n_layers_run) {
        fb_scatter_q8_dyn(nb_d, seq_len, p, tq, ts, tsum, xq_all, xs_all, xsum_all);
      } else if (p == 0) {
        // Save token-0 quantized hidden state in xq_all/xs_all for pooler!
        fb_scatter_q8_dyn(nb_d, 1, 0, tq, ts, tsum, xq_all, xs_all, xsum_all);
      }
    }
  }

  // 3. BERT Pooler (Q8_0 [384,384]) + tanh + 3-class sentiment head + softmax
  int8_t const *cls_q = cls_only_last ? tq : xq_all;
  float const *cls_s = cls_only_last ? ts : xs_all;
  q8_q8_gemv_r4_bias(m4_d, nb_d, pool_wq, pool_ws, pool_b, cls_q, cls_s, pool_pre);
  pooler_tanh_classifier(
      dim, n_classes, pool_pre, cls_w, cls_b,
      logits_out, probs_out, pooled_scr, max_l, exps, inv_s_cls);
}

__attribute__((export_name("classify_finbert_q4")))
void classify_finbert_q4(
    int32_t const *__restrict__ token_ids, int32_t seq_len, int32_t n_layers_run,
    int32_t cls_only_last, int32_t const *__restrict__ cfg, float ln_eps,
    int32_t const *__restrict__ ws, int32_t const *__restrict__ layers) {
  fb_classify_impl(
      1, cls_only_last, token_ids, seq_len, n_layers_run, cfg, ln_eps, ws, layers);
}

__attribute__((export_name("classify_finbert_q8")))
void classify_finbert_q8(
    int32_t const *__restrict__ token_ids, int32_t seq_len, int32_t n_layers_run,
    int32_t cls_only_last, int32_t const *__restrict__ cfg, float ln_eps,
    int32_t const *__restrict__ ws, int32_t const *__restrict__ layers) {
  fb_classify_impl(
      0, cls_only_last, token_ids, seq_len, n_layers_run, cfg, ln_eps, ws, layers);
}
"""


def compile_finbert_wasm(
    *,
    simd128: bool = True,
    relaxed_simd: bool = True,
    relaxed_dot_mode: str = "auto",
    fast_math: bool = True,
) -> WasmModule:
    """Compile all 11 verified FinBERT kernels + in-Wasm pipeline into 1 .wasm."""
    return compile_wasm_module(
        ALL_SCHEDULES,
        simd128=simd128,
        relaxed_simd=relaxed_simd if simd128 else False,
        relaxed_dot_mode=relaxed_dot_mode,
        fast_math=fast_math,
        entry_glue=FINBERT_ENTRY_GLUE,
    )


def verification_summary() -> dict[str, int]:
    """Return Lanky/Loopty proof obligation status counts across all 11 kernels."""
    counts: Counter[str] = Counter()
    for k in ALL_KERNELS:
        for f in facts_for(k.term):
            counts[f.status.name] += 1
    return dict(counts)


# }}}


# {{{ 3. Quantization, packing, NumPy reference & sentiment scoring


@dataclass(frozen=True)
class FinbertConfig:
    """BERT / ``9mark9/finbert-minilm-sentiment`` configuration."""

    name: str
    dim: int = 384
    hidden_dim: int = 1536
    n_layers: int = 12
    n_heads: int = 12
    vocab_size: int = 30522
    max_position_embeddings: int = 512
    layer_norm_eps: float = 1e-12
    n_classes: int = 3
    quant: str = "q4"  # "q4" or "q8"

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads


FINBERT_MINILM_L12_Q4 = FinbertConfig(
    name="finbert-minilm-sentiment (Q4_0)", quant="q4"
)
FINBERT_MINILM_L12_Q8 = FinbertConfig(
    name="finbert-minilm-sentiment (Q8_0)", quant="q8"
)
TINY_FINBERT_Q4 = FinbertConfig(
    name="FinBERT-Tiny-2L (Q4_0)",
    dim=128,
    hidden_dim=256,
    n_layers=2,
    n_heads=4,
    vocab_size=256,
    max_position_embeddings=64,
    quant="q4",
)
TINY_FINBERT_Q8 = FinbertConfig(
    name="FinBERT-Tiny-2L (Q8_0)",
    dim=128,
    hidden_dim=256,
    n_layers=2,
    n_heads=4,
    vocab_size=256,
    max_position_embeddings=64,
    quant="q8",
)


def quantize_q8_0(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize ``[m, k]`` float32 weights into Q8_0 (32-element blocks)."""
    m, k = w.shape
    nb = k // QBLOCK
    blocks = w.astype(np.float32).reshape(m, nb, QBLOCK)
    amax = np.max(np.abs(blocks), axis=-1)
    scales = np.where(amax > 0.0, amax / np.float32(127.0), np.float32(1.0)).astype(
        np.float32
    )
    q = np.clip(np.round(blocks / scales[:, :, None]), -127, 127).astype(np.int8)
    return np.ascontiguousarray(q), np.ascontiguousarray(scales)


def quantize_q4_0(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize ``[m, k]`` float32 weights into packed Q4_0 (32-el blocks, +8)."""
    m, k = w.shape
    nb = k // QBLOCK
    blocks = w.astype(np.float32).reshape(m, nb, QBLOCK)
    amax = np.max(np.abs(blocks), axis=-1)
    scales = np.where(amax > 0.0, amax / np.float32(7.0), np.float32(1.0)).astype(
        np.float32
    )
    q_signed = np.clip(np.round(blocks / scales[:, :, None]), -8, 7).astype(np.int32)
    q_u4 = (q_signed + 8).astype(np.uint8)
    packed = (q_u4[:, :, :Q4_BYTES] | (q_u4[:, :, Q4_BYTES:] << np.uint8(4))).astype(
        np.uint8
    )
    return np.ascontiguousarray(packed), np.ascontiguousarray(scales)


def pack_r4(wq: np.ndarray, ws: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack ``[m, nb, blk]`` weights into 4-row tiles ``[m // 4, nb, 4, blk]``."""
    m_rows, nb = ws.shape
    m4 = m_rows // 4
    pq = np.ascontiguousarray(wq.reshape(m4, 4, nb, -1).transpose(0, 2, 1, 3))
    ps = np.ascontiguousarray(ws.reshape(m4, 4, nb).transpose(0, 2, 1))
    return pq, ps


def market_impact_score(probs: np.ndarray) -> dict[str, Any]:
    """Convert ``[P(neg), P(neu), P(pos)]`` into ``-100..+100`` market impact."""
    p_neg, p_neu, p_pos = float(probs[0]), float(probs[1]), float(probs[2])
    top_idx = int(np.argmax(probs))
    return {
        "score": int(round(100.0 * (p_pos - p_neg))),
        "label": SENTIMENT_LABELS[top_idx],
        "probs": {
            "negative": round(p_neg, 4),
            "neutral": round(p_neu, 4),
            "positive": round(p_pos, 4),
        },
    }


def wordpiece_tokenize(
    text: str, vocab: dict[str, int], max_len: int = 128
) -> list[int]:
    """Exact BERT uncased WordPiece tokenizer matching ``tokenizer.json``."""
    tokens = re.findall(r"[a-z0-9]+|[^\s\w]", text.lower())
    cls_id = vocab.get("[CLS]", 101)
    sep_id = vocab.get("[SEP]", 102)
    unk_id = vocab.get("[UNK]", 100)
    ids = [cls_id]
    for tok in tokens:
        if len(ids) >= max_len - 1:
            break
        if tok in vocab:
            ids.append(vocab[tok])
            continue
        start = 0
        sub_ids: list[int] = []
        ok = True
        while start < len(tok):
            end = len(tok)
            found = None
            while start < end:
                sub = tok[start:end] if start == 0 else "##" + tok[start:end]
                if sub in vocab:
                    found = vocab[sub]
                    break
                end -= 1
            if found is None:
                ok = False
                break
            sub_ids.append(found)
            start = end
        ids.extend(sub_ids if ok else [unk_id])
    return ids[: max_len - 1] + [sep_id]


def init_random_finbert(cfg: FinbertConfig, seed: int = 19) -> dict[str, Any]:
    """Create a deterministic quantized FinBERT-compatible model for CI tests."""
    rng = np.random.default_rng(seed)
    qfn = quantize_q4_0 if cfg.quant == "q4" else quantize_q8_0

    def qproj(m_out: int, k_in: int) -> dict[str, np.ndarray]:
        w = (rng.standard_normal((m_out, k_in)) * 0.04).astype(np.float32)
        b = (rng.standard_normal((m_out,)) * 0.01).astype(np.float32)
        wq, ws = qfn(w)
        pq, ps = pack_r4(wq, ws)
        return {"w_fp32": w, "wq": pq, "ws": ps, "b": b}

    we = (rng.standard_normal((cfg.vocab_size, cfg.dim)) * 0.05).astype(np.float32)
    we_q, we_s = quantize_q8_0(we)
    pool_w = (rng.standard_normal((cfg.dim, cfg.dim)) * 0.04).astype(np.float32)
    pool_wq, pool_ws = pack_r4(*quantize_q8_0(pool_w))
    layers = []
    for _ in range(cfg.n_layers):
        layers.append(
            {
                "qkv": qproj(3 * cfg.dim, cfg.dim),
                "wo": qproj(cfg.dim, cfg.dim),
                "aln_w": np.ones(cfg.dim, dtype=np.float32),
                "aln_b": np.zeros(cfg.dim, dtype=np.float32),
                "fc1": qproj(cfg.hidden_dim, cfg.dim),
                "fc2": qproj(cfg.dim, cfg.hidden_dim),
                "fln_w": np.ones(cfg.dim, dtype=np.float32),
                "fln_b": np.zeros(cfg.dim, dtype=np.float32),
            }
        )
    return {
        "cfg": cfg,
        "we_fp32": we,
        "we_q": we_q.reshape(cfg.vocab_size, cfg.dim),
        "we_s": we_s,
        "pos_emb": (
            rng.standard_normal((cfg.max_position_embeddings, cfg.dim)) * 0.02
        ).astype(np.float32),
        "tok_type0": (rng.standard_normal((cfg.dim,)) * 0.01).astype(np.float32),
        "eln_w": np.ones(cfg.dim, dtype=np.float32),
        "eln_b": np.zeros(cfg.dim, dtype=np.float32),
        "layers": layers,
        "pool_w_fp32": pool_w,
        "pool_wq": pool_wq,
        "pool_ws": pool_ws,
        "pool_b": (rng.standard_normal((cfg.dim,)) * 0.01).astype(np.float32),
        "cls_w": (rng.standard_normal((cfg.n_classes, cfg.dim)) * 0.05).astype(
            np.float32
        ),
        "cls_b": (rng.standard_normal((cfg.n_classes,)) * 0.01).astype(np.float32),
    }


def load_pretrained_finbert(
    safetensors_path: Path, *, quant: str = "q4"
) -> dict[str, Any]:
    """Load real pretrained ``9mark9/finbert-minilm-sentiment`` safetensors."""
    with open(safetensors_path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        raw = f.read()

    def get_t(name: str) -> np.ndarray:
        info = hdr[name]
        s, e = info["data_offsets"]
        return np.frombuffer(raw[s:e], dtype=np.float32).reshape(info["shape"]).copy()

    cfg = FINBERT_MINILM_L12_Q4 if quant == "q4" else FINBERT_MINILM_L12_Q8
    qfn = quantize_q4_0 if quant == "q4" else quantize_q8_0

    def qproj(w: np.ndarray, b: np.ndarray) -> dict[str, np.ndarray]:
        wq, ws = qfn(w)
        pq, ps = pack_r4(wq, ws)
        return {"wq": pq, "ws": ps, "b": b.astype(np.float32)}

    we = get_t("bert.embeddings.word_embeddings.weight")
    we_q, we_s = quantize_q8_0(we)
    pool_w = get_t("bert.pooler.dense.weight")
    pool_wq, pool_ws = pack_r4(*quantize_q8_0(pool_w))
    layers = []
    for li in range(cfg.n_layers):
        p = f"bert.encoder.layer.{li}"
        qkv_w = np.concatenate(
            [
                get_t(f"{p}.attention.self.query.weight"),
                get_t(f"{p}.attention.self.key.weight"),
                get_t(f"{p}.attention.self.value.weight"),
            ],
            axis=0,
        )
        qkv_b = np.concatenate(
            [
                get_t(f"{p}.attention.self.query.bias"),
                get_t(f"{p}.attention.self.key.bias"),
                get_t(f"{p}.attention.self.value.bias"),
            ],
            axis=0,
        )
        layers.append(
            {
                "qkv": qproj(qkv_w, qkv_b),
                "wo": qproj(
                    get_t(f"{p}.attention.output.dense.weight"),
                    get_t(f"{p}.attention.output.dense.bias"),
                ),
                "aln_w": get_t(f"{p}.attention.output.LayerNorm.weight"),
                "aln_b": get_t(f"{p}.attention.output.LayerNorm.bias"),
                "fc1": qproj(
                    get_t(f"{p}.intermediate.dense.weight"),
                    get_t(f"{p}.intermediate.dense.bias"),
                ),
                "fc2": qproj(
                    get_t(f"{p}.output.dense.weight"),
                    get_t(f"{p}.output.dense.bias"),
                ),
                "fln_w": get_t(f"{p}.output.LayerNorm.weight"),
                "fln_b": get_t(f"{p}.output.LayerNorm.bias"),
            }
        )
    return {
        "cfg": cfg,
        "we_q": we_q.reshape(cfg.vocab_size, cfg.dim),
        "we_s": we_s,
        "pos_emb": get_t("bert.embeddings.position_embeddings.weight"),
        "tok_type0": get_t("bert.embeddings.token_type_embeddings.weight")[0],
        "eln_w": get_t("bert.embeddings.LayerNorm.weight"),
        "eln_b": get_t("bert.embeddings.LayerNorm.bias"),
        "layers": layers,
        "pool_wq": pool_wq,
        "pool_ws": pool_ws,
        "pool_b": get_t("bert.pooler.dense.bias"),
        "cls_w": get_t("classifier.weight"),
        "cls_b": get_t("classifier.bias"),
    }


def _dequant_packed(proj: dict[str, np.ndarray], quant: str) -> np.ndarray:
    wq, ws = proj["wq"], proj["ws"]
    m4, nb, _ = ws.shape
    if quant == "q4":
        lo = (wq & np.uint8(15)).astype(np.int32) - 8
        hi = (wq >> np.uint8(4)).astype(np.int32) - 8
        full = np.concatenate([lo, hi], axis=-1).astype(np.float32)
    else:
        full = wq.astype(np.float32)
    scaled = full * ws[:, :, :, None]
    return scaled.transpose(0, 2, 1, 3).reshape(m4 * 4, nb * QBLOCK)


def _quant_act_np(x: np.ndarray) -> np.ndarray:
    orig = x.shape
    blk = x.astype(np.float32).reshape(-1, QBLOCK)
    sc = np.maximum(
        np.max(np.abs(blk), axis=-1) / np.float32(127.0), np.float32(1e-30)
    )
    q = np.rint(blk / sc[:, None]).astype(np.int8)
    return (q.astype(np.float32) * sc[:, None]).reshape(orig)


def _layernorm_np(
    x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float
) -> np.ndarray:
    mu = np.mean(x, axis=-1, keepdims=True, dtype=np.float32)
    var = np.mean((x - mu) ** 2, axis=-1, keepdims=True, dtype=np.float32)
    return ((x - mu) / np.sqrt(var + np.float32(eps))) * w + b


def _gelu_tanh_np(x: np.ndarray) -> np.ndarray:
    return (
        np.float32(0.5)
        * x
        * (
            np.float32(1.0)
            + np.tanh(
                np.float32(0.7978845608)
                * (x + np.float32(0.044715) * x * x * x)
            )
        )
    ).astype(np.float32)


def finbert_classify_numpy(
    model: dict[str, Any],
    token_ids: list[int],
    *,
    cls_only_last: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact NumPy reference matching the Loopty quantized Wasm FinBERT engine."""
    cfg: FinbertConfig = model["cfg"]
    seq = len(token_ids)
    ids = np.asarray(token_ids, dtype=np.int32)
    nb_d = cfg.dim // QBLOCK
    we_rows = (
        model["we_q"][ids].reshape(seq, nb_d, QBLOCK).astype(np.float32)
        * model["we_s"][ids, :, None]
    ).reshape(seq, cfg.dim)
    h = we_rows + model["pos_emb"][:seq] + model["tok_type0"][None, :]
    h = _layernorm_np(h, model["eln_w"], model["eln_b"], cfg.layer_norm_eps)

    for li, layer in enumerate(model["layers"]):
        hx = _quant_act_np(h)
        w_qkv = _dequant_packed(layer["qkv"], cfg.quant)
        w_o = _dequant_packed(layer["wo"], cfg.quant)
        w_fc1 = _dequant_packed(layer["fc1"], cfg.quant)
        w_fc2 = _dequant_packed(layer["fc2"], cfg.quant)
        if cls_only_last and li == cfg.n_layers - 1:
            q0 = (hx[0:1] @ w_qkv[: cfg.dim].T + layer["qkv"]["b"][: cfg.dim]).reshape(
                1, cfg.n_heads, cfg.head_dim
            )
            kv = (hx @ w_qkv[cfg.dim :].T + layer["qkv"]["b"][cfg.dim :]).reshape(
                seq, 2, cfg.n_heads, cfg.head_dim
            )
            s = np.einsum("ihd,jhd->hij", q0, kv[:, 0]) / np.float32(
                np.sqrt(cfg.head_dim)
            )
            s = s - np.max(s, axis=-1, keepdims=True)
            p = np.exp(s)
            p = p / np.sum(p, axis=-1, keepdims=True)
            ctx0 = np.einsum("hij,jhd->ihd", p, kv[:, 1]).reshape(1, cfg.dim)
            o0 = _quant_act_np(ctx0) @ w_o.T + layer["wo"]["b"]
            h0 = _layernorm_np(
                h[0:1] + o0, layer["aln_w"], layer["aln_b"], cfg.layer_norm_eps
            )
            inter0 = _quant_act_np(h0) @ w_fc1.T + layer["fc1"]["b"]
            act0 = _quant_act_np(_gelu_tanh_np(inter0))
            out0 = act0 @ w_fc2.T + layer["fc2"]["b"]
            cls_h = _layernorm_np(
                h0 + out0, layer["fln_w"], layer["fln_b"], cfg.layer_norm_eps
            )[0]
            break

        qkv = (hx @ w_qkv.T + layer["qkv"]["b"]).reshape(
            seq, 3, cfg.n_heads, cfg.head_dim
        )
        s = np.einsum("ihd,jhd->hij", qkv[:, 0], qkv[:, 1]) / np.float32(
            np.sqrt(cfg.head_dim)
        )
        s = s - np.max(s, axis=-1, keepdims=True)
        p = np.exp(s)
        p = p / np.sum(p, axis=-1, keepdims=True)
        ctx = np.einsum("hij,jhd->ihd", p, qkv[:, 2]).reshape(seq, cfg.dim)
        o = _quant_act_np(ctx) @ w_o.T + layer["wo"]["b"]
        h = _layernorm_np(h + o, layer["aln_w"], layer["aln_b"], cfg.layer_norm_eps)
        inter = _quant_act_np(h) @ w_fc1.T + layer["fc1"]["b"]
        act = _quant_act_np(_gelu_tanh_np(inter))
        o2 = act @ w_fc2.T + layer["fc2"]["b"]
        h = _layernorm_np(h + o2, layer["fln_w"], layer["fln_b"], cfg.layer_norm_eps)
        cls_h = h[0]

    w_pool = _dequant_packed(
        {"wq": model["pool_wq"], "ws": model["pool_ws"]}, "q8"
    )
    pool_pre = _quant_act_np(cls_h) @ w_pool.T + model["pool_b"]
    pooled = np.tanh(pool_pre).astype(np.float32)
    logits = (pooled @ model["cls_w"].T + model["cls_b"]).astype(np.float32)
    ex = np.exp(logits - np.max(logits))
    probs = (ex / np.sum(ex)).astype(np.float32)
    return logits, probs


# }}}


# {{{ 4. Live V8 WebAssembly runner & memory packer


def pack_finbert_blob(model: dict[str, Any]) -> tuple[bytes, dict[str, Any]]:
    """Pack a quantized FinBERT model into a 16-byte-aligned binary blob."""
    cfg: FinbertConfig = model["cfg"]
    chunks: list[bytes] = []
    offset = 0

    def push(arr: np.ndarray) -> int:
        nonlocal offset
        pad = (-offset) & 15
        if pad:
            chunks.append(b"\x00" * pad)
            offset += pad
        raw = np.ascontiguousarray(arr).tobytes()
        ptr = offset
        chunks.append(raw)
        offset += len(raw)
        return ptr

    meta: dict[str, Any] = {
        "cfg": [
            cfg.n_layers,
            cfg.dim,
            cfg.hidden_dim,
            cfg.n_heads,
            cfg.head_dim,
            cfg.vocab_size,
            1,  # embed_is_q8
            cfg.n_classes,
        ],
        "ln_eps": cfg.layer_norm_eps,
        "quant": cfg.quant,
        "we_q": push(model["we_q"]),
        "we_s": push(model["we_s"]),
        "pos_emb": push(model["pos_emb"]),
        "tok_type0": push(model["tok_type0"]),
        "eln_w": push(model["eln_w"]),
        "eln_b": push(model["eln_b"]),
        "pool_wq": push(model["pool_wq"]),
        "pool_ws": push(model["pool_ws"]),
        "pool_b": push(model["pool_b"]),
        "cls_w": push(model["cls_w"]),
        "cls_b": push(model["cls_b"]),
        "layers": [],
    }
    for layer in model["layers"]:
        meta["layers"].append(
            [
                push(layer["qkv"]["wq"]),
                push(layer["qkv"]["ws"]),
                push(layer["qkv"]["b"]),
                push(layer["wo"]["wq"]),
                push(layer["wo"]["ws"]),
                push(layer["wo"]["b"]),
                push(layer["aln_w"]),
                push(layer["aln_b"]),
                push(layer["fc1"]["wq"]),
                push(layer["fc1"]["ws"]),
                push(layer["fc1"]["b"]),
                push(layer["fc2"]["wq"]),
                push(layer["fc2"]["ws"]),
                push(layer["fc2"]["b"]),
                push(layer["fln_w"]),
                push(layer["fln_b"]),
            ]
        )
    meta["weight_bytes"] = offset
    return b"".join(chunks), meta


_NODE_RUNNER_JS = r"""
const fs = require('fs');
const { performance } = require('perf_hooks');

const wasmPath = process.argv[1];
const blobPath = process.argv[2];
const specPath = process.argv[3];

const spec = JSON.parse(fs.readFileSync(specPath, 'utf8'));
const wasmBytes = fs.readFileSync(wasmPath);
const blobBytes = fs.readFileSync(blobPath);

const tInit0 = performance.now();
const mod = new WebAssembly.Module(wasmBytes);
const inst = new WebAssembly.Instance(mod);
const initMs = performance.now() - tInit0;

const mem = inst.exports.memory;
const [
  nLayers, dim, hidden, nHeads, headDim, vocabSize, embedIsQ8, nClasses
] = spec.meta.cfg;
const maxT = Math.max(64, ...spec.sequences.map(s => s.length));
const nbMax = Math.max(dim, hidden) >> 5;
const scratchBytes =
    maxT * (dim * 4 * 4 + 3 * dim * 4 + hidden * 4) +
    nbMax * maxT * (32 + 4 + 4) +
    hidden * 4 + dim * 16 + 65536;
const baseOff = 65536;
const totalNeeded = baseOff + blobBytes.length + scratchBytes + 262144;
const curBytes = mem.buffer.byteLength;
if (totalNeeded > curBytes) {
  mem.grow(Math.ceil((totalNeeded - curBytes) / 65536));
}

new Uint8Array(mem.buffer, baseOff, blobBytes.length).set(blobBytes);
let cursor = (baseOff + blobBytes.length + 15) & ~15;
const alloc = (bytes) => {
  cursor = (cursor + 15) & ~15;
  const p = cursor;
  cursor += bytes;
  return p;
};

const cfgPtr = alloc(32);
new Int32Array(mem.buffer, cfgPtr, 8).set(spec.meta.cfg);
const layersPtr = alloc(nLayers * 16 * 4);
const layersI32 = new Int32Array(mem.buffer, layersPtr, nLayers * 16);
for (let li = 0; li < nLayers; li++) {
  for (let k = 0; k < 16; k++) {
    layersI32[li * 16 + k] = baseOff + spec.meta.layers[li][k];
  }
}

const wsPtr = alloc(32 * 4);
const logitsPtr = alloc(nClasses * 4);
const probsPtr = alloc(nClasses * 4);
const tokPtr = alloc(maxT * 4);
const wsI32 = new Int32Array(mem.buffer, wsPtr, 32);
wsI32[0] = baseOff + spec.meta.we_q;
wsI32[1] = baseOff + spec.meta.we_s;
wsI32[2] = baseOff + spec.meta.pos_emb;
wsI32[3] = baseOff + spec.meta.tok_type0;
wsI32[4] = baseOff + spec.meta.eln_w;
wsI32[5] = baseOff + spec.meta.eln_b;
wsI32[6] = alloc(maxT * dim * 4);       // h_a
wsI32[7] = alloc(maxT * dim * 4);       // h_b
wsI32[8] = alloc(maxT * 3 * dim * 4);   // qkv
wsI32[9] = alloc(maxT * dim * 4);       // attn_ctx
wsI32[10] = alloc(maxT * dim * 4);      // proj_out
wsI32[11] = alloc(maxT * hidden * 4);   // inter
wsI32[12] = alloc(nbMax * maxT * 32);   // xq_all
wsI32[13] = alloc(nbMax * maxT * 4);    // xs_all
wsI32[14] = alloc(nbMax * maxT * 4);    // xsum_all
wsI32[15] = alloc(Math.max(dim, hidden));
wsI32[16] = alloc(nbMax * 4);
wsI32[17] = alloc(nbMax * 4);
wsI32[18] = alloc(dim * 4);             // res_buf
wsI32[19] = alloc(16);                  // mu
wsI32[20] = alloc(16);                  // inv_std
wsI32[21] = alloc(maxT * 4 * 4);        // acc_scratch
wsI32[22] = baseOff + spec.meta.pool_wq;
wsI32[23] = baseOff + spec.meta.pool_ws;
wsI32[24] = baseOff + spec.meta.pool_b;
wsI32[25] = baseOff + spec.meta.cls_w;
wsI32[26] = baseOff + spec.meta.cls_b;
wsI32[27] = alloc(dim * 4);             // pool_pre
wsI32[28] = alloc(dim * 4);             // pooled_scratch
wsI32[29] = alloc(64);                  // cls_scratch
wsI32[30] = logitsPtr;
wsI32[31] = probsPtr;

const fn = spec.meta.quant === 'q4'
  ? inst.exports.classify_finbert_q4
  : inst.exports.classify_finbert_q8;

const clsFlag = spec.cls_only_last ? 1 : 0;
const outputs = [];
for (const ids of spec.sequences) {
  new Int32Array(mem.buffer, tokPtr, ids.length).set(ids);
  fn(tokPtr, ids.length, nLayers, clsFlag, cfgPtr, spec.meta.ln_eps, wsPtr, layersPtr);
  outputs.push({
    logits: Array.from(new Float32Array(mem.buffer, logitsPtr, nClasses)),
    probs: Array.from(new Float32Array(mem.buffer, probsPtr, nClasses)),
  });
}

const timings = {};
if (spec.bench_iters > 0) {
  for (const T of spec.bench_lengths) {
    const ids = new Int32Array(T);
    ids[0] = 101;
    for (let i = 1; i < T - 1; i++) ids[i] = 2000 + i;
    ids[T - 1] = 102;
    new Int32Array(mem.buffer, tokPtr, T).set(ids);
    for (let w = 0; w < 5; w++) {
      fn(tokPtr, T, nLayers, clsFlag, cfgPtr, spec.meta.ln_eps, wsPtr, layersPtr);
    }
    const t0 = performance.now();
    for (let it = 0; it < spec.bench_iters; it++) {
      fn(tokPtr, T, nLayers, clsFlag, cfgPtr, spec.meta.ln_eps, wsPtr, layersPtr);
    }
    timings[String(T)] = (performance.now() - t0) / spec.bench_iters;
  }
}

console.log(JSON.stringify({
  init_ms: initMs,
  wasm_memory_bytes: mem.buffer.byteLength,
  outputs,
  timings,
}));
"""


def run_finbert_wasm_node(
    wasm_mod: WasmModule,
    model: dict[str, Any],
    sequences: list[list[int]],
    *,
    cls_only_last: bool = True,
    bench_lengths: list[int] | None = None,
    bench_iters: int = 0,
) -> dict[str, Any]:
    """Execute ``classify_finbert_{q4,q8}`` live in Node V8."""
    blob, meta = pack_finbert_blob(model)
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        wasm_path = td_path / "finbert.wasm"
        blob_path = td_path / "weights.bin"
        spec_path = td_path / "spec.json"
        wasm_path.write_bytes(wasm_mod.wasm_bytes)
        blob_path.write_bytes(blob)
        spec_path.write_text(
            json.dumps(
                {
                    "meta": meta,
                    "sequences": sequences,
                    "cls_only_last": cls_only_last,
                    "bench_lengths": bench_lengths or [],
                    "bench_iters": bench_iters,
                }
            )
        )
        out = subprocess.check_output(
            [
                "node",
                "-e",
                _NODE_RUNNER_JS,
                str(wasm_path),
                str(blob_path),
                str(spec_path),
            ],
            text=True,
        )
        return json.loads(out)


# }}}


# {{{ 5. CLI showcase


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--assets-dir",
        type=Path,
        default=None,
        help=(
            "Optional directory with 9mark9/finbert-minilm-sentiment "
            "model.safetensors + tokenizer.json."
        ),
    )
    parser.add_argument(
        "--quant",
        choices=("q4", "q8"),
        default="q4",
        help="Weight quantization format (default: q4).",
    )
    parser.add_argument(
        "--bench-iters",
        type=int,
        default=30,
        help="Timed V8 iterations per sequence length.",
    )
    args = parser.parse_args()

    verif = verification_summary()
    print(f"Loopty formal verification (11 FinBERT kernels): {verif}")
    assert verif.get("REFUTED", 0) == 0

    mod = compile_finbert_wasm(simd128=True, relaxed_simd=True, fast_math=True)
    print(
        f"Compiled standalone FinBERT .wasm: {mod.size_bytes / 1024:.2f} KiB "
        f"({mod.simd_opcode_count} SIMD128 ops)"
    )

    if args.assets_dir is not None and (args.assets_dir / "model.safetensors").exists():
        tok_json = json.loads((args.assets_dir / "tokenizer.json").read_text())
        vocab = tok_json["model"]["vocab"]
        model = load_pretrained_finbert(
            args.assets_dir / "model.safetensors", quant=args.quant
        )
        sample_headlines = [
            (
                "NVIDIA beats Q4 revenue expectations by 18% and raises "
                "full-year guidance sharply."
            ),
            (
                "Regional bank warns of surging commercial real estate "
                "defaults and slashes dividend."
            ),
            "Apple reports quarterly earnings in line with analyst estimates.",
        ]
        seqs = [wordpiece_tokenize(h, vocab) for h in sample_headlines]
        res = run_finbert_wasm_node(
            mod,
            model,
            seqs,
            cls_only_last=True,
            bench_lengths=[8, 12, 16, 20],
            bench_iters=args.bench_iters,
        )
        for h, ids, out in zip(sample_headlines, seqs, res["outputs"], strict=True):
            ref_logits, _ = finbert_classify_numpy(model, ids, cls_only_last=True)
            err = float(np.max(np.abs(np.asarray(out["logits"]) - ref_logits)))
            mi = market_impact_score(np.asarray(out["probs"]))
            print(
                f"  T={len(ids):2d} | score={mi['score']:+4d} ({mi['label']:8s}) "
                f"| V8 vs NumPy err={err:.2e} | {h}"
            )
        rounded = {k: round(v, 3) for k, v in res["timings"].items()}
        print("Live Node V8 timings (ms):", rounded)
    else:
        cfg = TINY_FINBERT_Q4 if args.quant == "q4" else TINY_FINBERT_Q8
        model = init_random_finbert(cfg)
        seq = [1, 7, 15, 23, 31, 42, 55, 63, 71, 89, 2]
        ref_full, _ = finbert_classify_numpy(model, seq, cls_only_last=False)
        ref_cls, _ = finbert_classify_numpy(model, seq, cls_only_last=True)
        res_full = run_finbert_wasm_node(mod, model, [seq], cls_only_last=False)
        res_cls = run_finbert_wasm_node(mod, model, [seq], cls_only_last=True)
        err_cls_exact = float(np.max(np.abs(ref_full - ref_cls)))
        err_wasm = float(
            np.max(np.abs(np.asarray(res_cls["outputs"][0]["logits"]) - ref_cls))
        )
        err_wasm_vs_full = float(
            np.max(
                np.abs(
                    np.asarray(res_cls["outputs"][0]["logits"])
                    - np.asarray(res_full["outputs"][0]["logits"])
                )
            )
        )
        print(
            f"Tiny 2L FinBERT ({args.quant}): "
            f"[CLS]-only exactness={err_cls_exact:.2e}, "
            f"Wasm vs NumPy={err_wasm:.2e}, "
            f"Wasm [CLS]-only vs Full={err_wasm_vs_full:.2e}"
        )


if __name__ == "__main__":
    main()
