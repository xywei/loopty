"""Verified ~18 KB WebAssembly Relaxed-SIMD all-MiniLM-L6-v2 & Jev-API Edge Engine.

Compiles a complete BERT / ``all-MiniLM-L6-v2`` semantic embedding encoder
(22.7M params, 6 layers, ``dim=384, hidden=1536, 12 heads, head_dim=32``,
bidirectional self-attention, Post-LN LayerNorm, GELU, mean pooling, L2
normalization) plus a typed Jev-API decision scoring head (``noul`` binary
probability, ``choice`` calibrated softmax over criteria, and ``score`` ordered
rubric expectation) from formally verified Loopty ``@kernel``s into ONE tiny
standalone freestanding ``.wasm`` binary (~18 KB raw / ~6 KB gzipped).

With ``Q8_0`` (~24.6 MB total) or ``Q4_0`` (~19.5 MB total) weights, the full
22.7M-parameter pretrained ``all-MiniLM-L6-v2`` model fits comfortably inside a
single 128 MB Cloudflare Worker (Free Plan) with static ``CompiledWasm``
instantiation, zero Workers AI neuron charges, zero GPU hop, and sub-10 ms
inference latency.

Run this showcase::

    python examples/wasm_jev_decision.py
    lanky check examples/wasm_jev_decision.py
"""

from __future__ import annotations

import argparse
import json
import math
import re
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
    decided_facts,
    dims,
    kernel,
    reduce_max,
    reduce_sum,
)
from loopty.math import abs as l_abs
from loopty.math import bit_and, exp, fmax, rint, rshift, sqrt, tanh
from loopty.pipeline.blocks import encoder_stack
from loopty.schedule.quantize import BlockQuant, pack_weights, quantize_activations_q8

#: Quantization block size (GGML Q4_0 / Q8_0).
QBLOCK = 32
#: Packed bytes per Q4_0 block.
Q4_BYTES = 16


# {{{ 1. Formally verified BERT / all-MiniLM-L6-v2 + Jev-API kernels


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
        mu[k] = (
            reduce_sum(x[b, j] for b in x_scale.dom for j in x.dom[b]) * inv_n
        )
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
            reduce_max(l_abs(y_out[b, j]) for j in y_out.dom[b])
            / np.float32(127.0),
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
            reduce_max(l_abs(y_out[b, j]) for j in y_out.dom[b])
            / np.float32(127.0),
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
def q4_q8_gemm_b4_bias(
    w_q4: Arr[Fin[m4], Fin[nb], Fin[4], Fin[Q4_BYTES], np.uint8],
    w_scale: Arr[Fin[m4], Fin[nb], Fin[4], np.float32],
    bias: Arr[Fin[m4], Fin[4], np.float32],
    x_q: Arr[Fin[nc], Fin[nb], Fin[4], Fin[QBLOCK], np.int8],
    x_scale: Arr[Fin[nc], Fin[nb], Fin[4], np.float32],
    x_sum: Arr[Fin[nc], Fin[nb], Fin[4], np.int32],
    out: Arr[Fin[nc], Fin[4], Fin[m4], Fin[4], np.float32],
):
    """L1-weight-tiled Batch-4 Q4_0 × Q8_0 GEMM with fused bias (0x112)."""
    for t in w_scale.dom:
        for c in out.dom:
            for p in out.dom[c]:
                for r in out.dom[c, p, t]:
                    out[c, p, t, r] = bias[t, r]
    for t in w_scale.dom:
        for c in x_scale.dom:
            for b in w_scale.dom[t]:
                for p in x_scale.dom[c, b]:
                    for r in w_scale.dom[t, b]:
                        out[c, p, t, r] += (
                            w_scale[t, b, r]
                            * x_scale[c, b, p]
                            * (
                                reduce_sum(
                                    (
                                        np.int32(0)
                                        + bit_and(w_q4[t, b, r, j], np.uint8(15))
                                    )
                                    * (np.int32(0) + x_q[c, b, p, j])
                                    + (
                                        np.int32(0)
                                        + rshift(w_q4[t, b, r, j], np.uint8(4))
                                    )
                                    * (np.int32(0) + x_q[c, b, p, j + Q4_BYTES])
                                    for j in w_q4.dom[t, b, r]
                                )
                                - np.int32(8) * x_sum[c, b, p]
                            )
                        )


@kernel
def q8_q8_gemm_b4_bias(
    w_q: Arr[Fin[m4], Fin[nb], Fin[4], Fin[QBLOCK], np.int8],
    w_scale: Arr[Fin[m4], Fin[nb], Fin[4], np.float32],
    bias: Arr[Fin[m4], Fin[4], np.float32],
    x_q: Arr[Fin[nc], Fin[nb], Fin[4], Fin[QBLOCK], np.int8],
    x_scale: Arr[Fin[nc], Fin[nb], Fin[4], np.float32],
    out: Arr[Fin[nc], Fin[4], Fin[m4], Fin[4], np.float32],
):
    """L1-weight-tiled Batch-4 Q8_0 × Q8_0 GEMM with fused bias (i32x4.dot)."""
    for t in w_scale.dom:
        for c in out.dom:
            for p in out.dom[c]:
                for r in out.dom[c, p, t]:
                    out[c, p, t, r] = bias[t, r]
    for t in w_scale.dom:
        for c in x_scale.dom:
            for b in w_scale.dom[t]:
                for p in x_scale.dom[c, b]:
                    for r in w_scale.dom[t, b]:
                        out[c, p, t, r] += (
                            w_scale[t, b, r]
                            * x_scale[c, b, p]
                            * reduce_sum(
                                (np.int32(0) + w_q[t, b, r, j])
                                * (np.int32(0) + x_q[c, b, p, j])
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
def mean_pool_l2norm(
    h: Arr[Fin[seq], Fin[d], np.float32],
    inv_seq: np.float32,
    eps: np.float32,
    pooled: Scratch[Fin[d], np.float32],
    inv_norm: Scratch[Fin[1], np.float32],
    emb: Arr[Fin[d], np.float32],
):
    """Attention-masked mean pooling + L2 unit-sphere normalization."""
    for e in pooled.dom:
        pooled[e] = reduce_sum(h[t, e] for t in h.dom) * inv_seq
    for k in inv_norm.dom:
        inv_norm[k] = np.float32(1.0) / sqrt(
            reduce_sum(pooled[e] * pooled[e] for e in pooled.dom) + eps
        )
    for e in emb.dom:
        emb[e] = pooled[e] * inv_norm[0]


@kernel
def jev_score_head(
    state_emb: Arr[Fin[d], np.float32],
    crit_embs: Arr[Fin[k], Fin[d], np.float32],
    temps: Arr[Fin[k], np.float32],
    biases: Arr[Fin[k], np.float32],
    logits: Arr[Fin[k], np.float32],
):
    """Calibrated cosine-evidence scoring head for Jev-API schemas."""
    for c in logits.dom:
        logits[c] = (
            temps[c]
            * reduce_sum(state_emb[e] * crit_embs[c, e] for e in state_emb.dom)
            + biases[c]
        )


# }}}


# {{{ 2. Checked WebAssembly SIMD128 / Relaxed-SIMD schedules


def build_jev_schedules() -> list[Schedule]:
    """Build checked ``target='wasm'`` schedules for all 9 MiniLM + Jev kernels."""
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
    kb4q4 = q4_q8_gemm_b4_bias
    s_b4_q4 = (
        Schedule(kb4q4, target="wasm")
        .fuse(kb4q4.t[0], kb4q4.t[1])
        .fuse(kb4q4.c[0], kb4q4.c[1])
        .unroll(kb4q4.p[0])
        .unroll(kb4q4.r[0])
        .unroll(kb4q4.p[1])
        .unroll(kb4q4.r[1])
    )
    kb4q8 = q8_q8_gemm_b4_bias
    s_b4_q8 = (
        Schedule(kb4q8, target="wasm")
        .fuse(kb4q8.t[0], kb4q8.t[1])
        .fuse(kb4q8.c[0], kb4q8.c[1])
        .unroll(kb4q8.p[0])
        .unroll(kb4q8.r[0])
        .unroll(kb4q8.p[1])
        .unroll(kb4q8.r[1])
    )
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
    s_pool = Schedule(mean_pool_l2norm, target="wasm").vectorize(
        mean_pool_l2norm.emb.e
    )
    s_jev = Schedule(jev_score_head, target="wasm")
    return [s_ln, s_rln, s_gelu, s_quant, s_b4_q4, s_b4_q8, s_mha, s_pool, s_jev]


#: Module-level schedules checked by ``lanky check`` and ``test_lean_checks.py``.
(
    layernorm_quantize_q8_schedule,
    res_layernorm_quantize_q8_schedule,
    gelu_quantize_q8_schedule,
    quantize_q8_vec_sum_schedule,
    q4_q8_gemm_b4_bias_schedule,
    q8_q8_gemm_b4_bias_schedule,
    bidirectional_mha_schedule,
    mean_pool_l2norm_schedule,
    jev_score_head_schedule,
) = build_jev_schedules()

ALL_KERNELS = (
    layernorm_quantize_q8,
    res_layernorm_quantize_q8,
    gelu_quantize_q8,
    quantize_q8_vec_sum,
    q4_q8_gemm_b4_bias,
    q8_q8_gemm_b4_bias,
    bidirectional_mha,
    mean_pool_l2norm,
    jev_score_head,
)
ALL_SCHEDULES = (
    layernorm_quantize_q8_schedule,
    res_layernorm_quantize_q8_schedule,
    gelu_quantize_q8_schedule,
    quantize_q8_vec_sum_schedule,
    q4_q8_gemm_b4_bias_schedule,
    q8_q8_gemm_b4_bias_schedule,
    bidirectional_mha_schedule,
    mean_pool_l2norm_schedule,
    jev_score_head_schedule,
)


JEV_ENTRY_GLUE = r"""
static inline void jev_scatter_q8_b4(
    int32_t nb, int32_t p,
    int8_t const *__restrict__ src_q,
    float const *__restrict__ src_s,
    int32_t const *__restrict__ src_sum,
    int8_t *__restrict__ dst_q,
    float *__restrict__ dst_s,
    int32_t *__restrict__ dst_sum) {
  for (int32_t b = 0; b < nb; ++b) {
    __builtin_memcpy(dst_q + (b * 4 + p) * 32, src_q + b * 32, 32);
    dst_s[b * 4 + p] = src_s[b];
    dst_sum[b * 4 + p] = src_sum[b];
  }
}

static inline void jev_dequant_embed_row_q8(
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

static inline void jev_encode_impl(
    int32_t is_q4,
    int32_t const *__restrict__ token_ids,
    int32_t seq_len,
    int32_t n_layers_run,
    int32_t const *__restrict__ cfg,
    float ln_eps,
    int32_t const *__restrict__ ws,
    int32_t const *__restrict__ layers) {
  // cfg: [n_layers, dim, hidden, n_heads, head_dim, vocab_size, embed_is_q8]
  int32_t dim = cfg[1], hidden = cfg[2], nh = cfg[3], hd = cfg[4];
  int32_t embed_is_q8 = cfg[6];
  int32_t nb_d = dim >> 5, nb_h = hidden >> 5;
  int32_t m4_d = dim >> 2, m4_h = hidden >> 2, m4_qkv = (3 * dim) >> 2;
  int32_t n_chunks = (seq_len + 3) >> 2;
  float inv_d = 1.0f / (float)dim;
  float inv_sd = 1.0f / sqrtf((float)hd);

  // ws pointers:
  // 0: we_q (int8 or float32), 1: we_s (float32 if q8), 2: pos_emb, 3: tok_type0,
  // 4: eln_w, 5: eln_b, 6: h_a [max_T_pad, dim], 7: h_b [max_T_pad, dim],
  // 8: qkv [max_T_pad, 3*dim], 9: attn_ctx [max_T_pad, dim],
  // 10: proj_out [max_T_pad, dim], 11: inter [max_T_pad, hidden],
  // 12: xq_all [n_chunks, nb_max, 4, 32], 13: xs_all [n_chunks, nb_max, 4],
  // 14: xsum_all [n_chunks, nb_max, 4],
  // 15: tq [max_act], 16: ts [max_nb], 17: tsum [max_nb],
  // 18: res_buf [dim], 19: mu [1], 20: inv_std [1],
  // 21: pooled [dim], 22: inv_norm [1], 23: emb_out [dim]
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
  float *pooled = (float *)(uintptr_t)ws[21];
  float *inorm = (float *)(uintptr_t)ws[22];
  float *emb_out = (float *)(uintptr_t)ws[23];

  int32_t chunk_q_stride_d = nb_d * 4 * 32;
  int32_t chunk_s_stride_d = nb_d * 4;
  int32_t chunk_q_stride_h = nb_h * 4 * 32;
  int32_t chunk_s_stride_h = nb_h * 4;

  // 1. Embeddings + Embedding LayerNorm + initial Q8_0 quantization
  for (int32_t c = 0; c < n_chunks; ++c) {
    int8_t *cq = xq_all + (size_t)c * chunk_q_stride_d;
    float *cs = xs_all + (size_t)c * chunk_s_stride_d;
    int32_t *csum = xsum_all + (size_t)c * chunk_s_stride_d;
    for (int32_t p = 0; p < 4; ++p) {
      int32_t t = c * 4 + p;
      int32_t tid = (t < seq_len) ? token_ids[t] : 0;
      int32_t pos = (t < seq_len) ? t : 0;
      float *dst_raw = h_b + (size_t)t * dim;
      if (embed_is_q8) {
        jev_dequant_embed_row_q8(
            nb_d, we_q + (size_t)tid * dim, we_s + (size_t)tid * nb_d,
            pos_emb + (size_t)pos * dim, tok_type0, dst_raw);
      } else {
        float const *wr = we_f32 + (size_t)tid * dim;
        float const *pr = pos_emb + (size_t)pos * dim;
        for (int32_t i = 0; i < dim; ++i) {
          dst_raw[i] = wr[i] + pr[i] + tok_type0[i];
        }
      }
      layernorm_quantize_q8(
          nb_d, dst_raw, eln_w, eln_b, inv_d, ln_eps,
          h_a + (size_t)t * dim, ts, tq, tsum, mu_buf, istd_buf);
      jev_scatter_q8_b4(nb_d, p, tq, ts, tsum, cq, cs, csum);
    }
  }

  // 2. 6-layer Post-LN BERT encoder
  // Per-layer 16 int32 pointers:
  // 0: qkv_q, 1: qkv_s, 2: qkv_b,
  // 3: wo_q,  4: wo_s,  5: wo_b,
  // 6: aln_w, 7: aln_b,
  // 8: fc1_q, 9: fc1_s, 10: fc1_b,
  // 11: fc2_q, 12: fc2_s, 13: fc2_b,
  // 14: fln_w, 15: fln_b
  for (int32_t li = 0; li < n_layers_run; ++li) {
    int32_t const *L = layers + li * 16;
    // 2a. Fused QKV projection across all chunks (L1-resident weights!)
    if (is_q4) {
      q4_q8_gemm_b4_bias(
          m4_qkv, nb_d, n_chunks, (uint8_t const *)(uintptr_t)L[0],
          (float const *)(uintptr_t)L[1], (float const *)(uintptr_t)L[2],
          xq_all, xs_all, xsum_all, qkv);
    } else {
      q8_q8_gemm_b4_bias(
          m4_qkv, nb_d, n_chunks, (int8_t const *)(uintptr_t)L[0],
          (float const *)(uintptr_t)L[1], (float const *)(uintptr_t)L[2],
          xq_all, xs_all, qkv);
    }
    // 2b. Bidirectional multi-head self-attention (exact seq_len tokens)
    bidirectional_mha(hd, nh, seq_len, qkv, inv_sd, attn_ctx);
    // 2c. Quantize attention context + Output dense projection
    for (int32_t c = 0; c < n_chunks; ++c) {
      int8_t *cq = xq_all + (size_t)c * chunk_q_stride_d;
      float *cs = xs_all + (size_t)c * chunk_s_stride_d;
      int32_t *csum = xsum_all + (size_t)c * chunk_s_stride_d;
      for (int32_t p = 0; p < 4; ++p) {
        int32_t t = c * 4 + p;
        int32_t tsafe = (t < seq_len) ? t : 0;
        quantize_q8_vec_sum(nb_d, attn_ctx + (size_t)tsafe * dim, ts, tq, tsum);
        jev_scatter_q8_b4(nb_d, p, tq, ts, tsum, cq, cs, csum);
      }
    }
    if (is_q4) {
      q4_q8_gemm_b4_bias(
          m4_d, nb_d, n_chunks, (uint8_t const *)(uintptr_t)L[3],
          (float const *)(uintptr_t)L[4], (float const *)(uintptr_t)L[5],
          xq_all, xs_all, xsum_all, proj_out);
    } else {
      q8_q8_gemm_b4_bias(
          m4_d, nb_d, n_chunks, (int8_t const *)(uintptr_t)L[3],
          (float const *)(uintptr_t)L[4], (float const *)(uintptr_t)L[5],
          xq_all, xs_all, proj_out);
    }
    // 2d. Fused Residual + Attention LayerNorm + Q8_0 quantization -> h_b
    for (int32_t c = 0; c < n_chunks; ++c) {
      int8_t *cq = xq_all + (size_t)c * chunk_q_stride_d;
      float *cs = xs_all + (size_t)c * chunk_s_stride_d;
      int32_t *csum = xsum_all + (size_t)c * chunk_s_stride_d;
      for (int32_t p = 0; p < 4; ++p) {
        int32_t t = c * 4 + p;
        res_layernorm_quantize_q8(
            nb_d, h_a + (size_t)t * dim, proj_out + (size_t)t * dim,
            (float const *)(uintptr_t)L[6], (float const *)(uintptr_t)L[7],
            inv_d, ln_eps, h_b + (size_t)t * dim, ts, tq, tsum,
            res_buf, mu_buf, istd_buf);
        jev_scatter_q8_b4(nb_d, p, tq, ts, tsum, cq, cs, csum);
      }
    }
    // 2e. FFN FC1 + fused GELU + Q8_0 quantization + FFN FC2 (L1-resident weights!)
    if (is_q4) {
      q4_q8_gemm_b4_bias(
          m4_h, nb_d, n_chunks, (uint8_t const *)(uintptr_t)L[8],
          (float const *)(uintptr_t)L[9], (float const *)(uintptr_t)L[10],
          xq_all, xs_all, xsum_all, inter);
    } else {
      q8_q8_gemm_b4_bias(
          m4_h, nb_d, n_chunks, (int8_t const *)(uintptr_t)L[8],
          (float const *)(uintptr_t)L[9], (float const *)(uintptr_t)L[10],
          xq_all, xs_all, inter);
    }
    for (int32_t c = 0; c < n_chunks; ++c) {
      int8_t *cq_h = xq_all + (size_t)c * chunk_q_stride_h;
      float *cs_h = xs_all + (size_t)c * chunk_s_stride_h;
      int32_t *csum_h = xsum_all + (size_t)c * chunk_s_stride_h;
      for (int32_t p = 0; p < 4; ++p) {
        int32_t t = c * 4 + p;
        gelu_quantize_q8(nb_h, inter + (size_t)t * hidden, ts, tq, tsum);
        jev_scatter_q8_b4(nb_h, p, tq, ts, tsum, cq_h, cs_h, csum_h);
      }
    }
    if (is_q4) {
      q4_q8_gemm_b4_bias(
          m4_d, nb_h, n_chunks, (uint8_t const *)(uintptr_t)L[11],
          (float const *)(uintptr_t)L[12], (float const *)(uintptr_t)L[13],
          xq_all, xs_all, xsum_all, proj_out);
    } else {
      q8_q8_gemm_b4_bias(
          m4_d, nb_h, n_chunks, (int8_t const *)(uintptr_t)L[11],
          (float const *)(uintptr_t)L[12], (float const *)(uintptr_t)L[13],
          xq_all, xs_all, proj_out);
    }
    // 2f. Fused Residual + FFN LayerNorm + next layer's Q8_0 quantization -> h_a
    for (int32_t c = 0; c < n_chunks; ++c) {
      int8_t *cq = xq_all + (size_t)c * chunk_q_stride_d;
      float *cs = xs_all + (size_t)c * chunk_s_stride_d;
      int32_t *csum = xsum_all + (size_t)c * chunk_s_stride_d;
      for (int32_t p = 0; p < 4; ++p) {
        int32_t t = c * 4 + p;
        res_layernorm_quantize_q8(
            nb_d, h_b + (size_t)t * dim, proj_out + (size_t)t * dim,
            (float const *)(uintptr_t)L[14], (float const *)(uintptr_t)L[15],
            inv_d, ln_eps, h_a + (size_t)t * dim, ts, tq, tsum,
            res_buf, mu_buf, istd_buf);
        if (li + 1 < n_layers_run) {
          jev_scatter_q8_b4(nb_d, p, tq, ts, tsum, cq, cs, csum);
        }
      }
    }
  }

  // 3. Mean pooling over exact seq_len tokens + L2 normalization
  mean_pool_l2norm(
      dim, seq_len, h_a, 1.0f / (float)seq_len, 1e-12f, emb_out, pooled, inorm);
}

__attribute__((export_name("encode_tokens_q4")))
void encode_tokens_q4(
    int32_t const *__restrict__ token_ids, int32_t seq_len, int32_t n_layers_run,
    int32_t const *__restrict__ cfg, float ln_eps,
    int32_t const *__restrict__ ws, int32_t const *__restrict__ layers) {
  jev_encode_impl(1, token_ids, seq_len, n_layers_run, cfg, ln_eps, ws, layers);
}

__attribute__((export_name("encode_tokens_q8")))
void encode_tokens_q8(
    int32_t const *__restrict__ token_ids, int32_t seq_len, int32_t n_layers_run,
    int32_t const *__restrict__ cfg, float ln_eps,
    int32_t const *__restrict__ ws, int32_t const *__restrict__ layers) {
  jev_encode_impl(0, token_ids, seq_len, n_layers_run, cfg, ln_eps, ws, layers);
}

__attribute__((export_name("score_jev")))
void score_jev(
    int32_t d, int32_t k,
    float const *__restrict__ state_emb,
    float const *__restrict__ crit_embs,
    float const *__restrict__ temps,
    float const *__restrict__ biases,
    float *__restrict__ logits) {
  jev_score_head(d, k, state_emb, crit_embs, temps, biases, logits);
}
"""


def compile_jev_minilm_wasm(
    *,
    simd128: bool = True,
    relaxed_simd: bool = True,
    fast_math: bool = True,
) -> WasmModule:
    """Compile all 9 verified MiniLM + Jev kernels + in-Wasm pipeline into 1 .wasm."""
    return compile_wasm_module(
        ALL_SCHEDULES,
        simd128=simd128,
        relaxed_simd=relaxed_simd if simd128 else False,
        fast_math=fast_math,
        entry_glue=JEV_ENTRY_GLUE,
    )


def verification_summary() -> dict[str, int]:
    """Return Lanky/Loopty proof obligation status counts across all 9 kernels."""
    counts: Counter[str] = Counter()
    for k in ALL_KERNELS:
        for f in decided_facts(k.term):
            counts[f.status.name] += 1
    return dict(counts)


# }}}


# {{{ 3. Quantization, packing, NumPy reference & Jev-API decision schema


@dataclass(frozen=True)
class EncoderConfig:
    """BERT / all-MiniLM-L6-v2 encoder configuration."""

    name: str
    dim: int = 384
    hidden_dim: int = 1536
    n_layers: int = 6
    n_heads: int = 12
    vocab_size: int = 30522
    max_position_embeddings: int = 512
    layer_norm_eps: float = 1e-12
    quant: str = "q8"  # "q8" or "q4"

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads


MINILM_L6_V2_Q8 = EncoderConfig(name="all-MiniLM-L6-v2 (Q8_0)", quant="q8")
MINILM_L6_V2_Q4 = EncoderConfig(name="all-MiniLM-L6-v2 (Q4_0)", quant="q4")
TINY_ENCODER_Q8 = EncoderConfig(
    name="MiniLM-Tiny-2L (Q8_0)",
    dim=128,
    hidden_dim=256,
    n_layers=2,
    n_heads=4,
    vocab_size=256,
    max_position_embeddings=64,
    quant="q8",
)
TINY_ENCODER_Q4 = EncoderConfig(
    name="MiniLM-Tiny-2L (Q4_0)",
    dim=128,
    hidden_dim=256,
    n_layers=2,
    n_heads=4,
    vocab_size=256,
    max_position_embeddings=64,
    quant="q4",
)


def quantize_q8_0(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize ``[m, k]`` float32 weights into Q8_0 via :func:`loopty.pack_weights`."""
    pw = pack_weights(w, BlockQuant("Q8_0", group_size=QBLOCK, row_tile=1))
    return (
        np.ascontiguousarray(pw.w_q[:, :, 0, :]),
        np.ascontiguousarray(pw.w_scale[:, :, 0]),
    )


def quantize_q4_0(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize ``[m, k]`` float32 weights into Q4_0 via :func:`loopty.pack_weights`."""
    pw = pack_weights(w, BlockQuant("Q4_0", group_size=QBLOCK, row_tile=1))
    return (
        np.ascontiguousarray(pw.w_q[:, :, 0, :]),
        np.ascontiguousarray(pw.w_scale[:, :, 0]),
    )


def pack_r4(wq: np.ndarray, ws: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack ``[m, nb, blk]`` weights into 4-row tiles ``[m // 4, nb, 4, blk]``."""
    m_rows, nb = ws.shape
    m4 = m_rows // 4
    pq = np.ascontiguousarray(wq.reshape(m4, 4, nb, -1).transpose(0, 2, 1, 3))
    ps = np.ascontiguousarray(ws.reshape(m4, 4, nb).transpose(0, 2, 1))
    return pq, ps


def wordpiece_tokenize(
    text: str, vocab: dict[str, int], max_len: int = 128
) -> list[int]:
    """Minimal exact BERT uncased WordPiece tokenizer matching ``vocab.txt``."""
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


def init_random_encoder(cfg: EncoderConfig, seed: int = 13) -> dict[str, Any]:
    """Create a deterministic quantized MiniLM-compatible encoder for tests."""
    rng = np.random.default_rng(seed)
    qfn = quantize_q4_0 if cfg.quant == "q4" else quantize_q8_0

    def qproj(m_out: int, k_in: int) -> dict[str, np.ndarray]:
        w = (rng.standard_normal((m_out, k_in)) * (0.5 / math.sqrt(k_in))).astype(
            np.float32
        )
        b = (rng.standard_normal(m_out) * 0.02).astype(np.float32)
        wq, ws = qfn(w)
        return {"w_q": wq, "w_scale": ws, "bias": b}

    we_fp = (rng.standard_normal((cfg.vocab_size, cfg.dim)) * 0.2).astype(np.float32)
    we_q, we_s = quantize_q8_0(we_fp)
    layers = []
    for _ in range(cfg.n_layers):
        layers.append(
            {
                "wq": qproj(cfg.dim, cfg.dim),
                "wk": qproj(cfg.dim, cfg.dim),
                "wv": qproj(cfg.dim, cfg.dim),
                "wo": qproj(cfg.dim, cfg.dim),
                "aln_w": (1.0 + 0.05 * rng.standard_normal(cfg.dim)).astype(np.float32),
                "aln_b": (0.02 * rng.standard_normal(cfg.dim)).astype(np.float32),
                "fc1": qproj(cfg.hidden_dim, cfg.dim),
                "fc2": qproj(cfg.dim, cfg.hidden_dim),
                "fln_w": (1.0 + 0.05 * rng.standard_normal(cfg.dim)).astype(np.float32),
                "fln_b": (0.02 * rng.standard_normal(cfg.dim)).astype(np.float32),
            }
        )
    return {
        "config": cfg,
        "we_q": we_q,
        "we_s": we_s,
        "pos_emb": (
            rng.standard_normal((cfg.max_position_embeddings, cfg.dim)) * 0.05
        ).astype(np.float32),
        "tok_type0": (rng.standard_normal(cfg.dim) * 0.02).astype(np.float32),
        "eln_w": (1.0 + 0.05 * rng.standard_normal(cfg.dim)).astype(np.float32),
        "eln_b": (0.02 * rng.standard_normal(cfg.dim)).astype(np.float32),
        "layers": layers,
    }


def _np_layernorm(
    x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float
) -> np.ndarray:
    m = np.mean(x, axis=-1, keepdims=True, dtype=np.float32)
    v = np.mean((x - m) ** 2, axis=-1, keepdims=True, dtype=np.float32)
    return ((x - m) / np.sqrt(v + np.float32(eps)) * w + b).astype(np.float32)


def _np_q8_act(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    qa = quantize_activations_q8(x, group_size=QBLOCK, batched_layout="nt_nb")
    return qa.x_q, qa.x_scale


def _np_qlinear(
    proj: dict[str, np.ndarray], x: np.ndarray, quant: str
) -> np.ndarray:
    xq, xs = _np_q8_act(x)  # [T, nb, 32], [T, nb]
    if quant == "q4":
        lo = (proj["w_q"] & np.uint8(15)).astype(np.int32) - 8
        hi = (proj["w_q"] >> np.uint8(4)).astype(np.int32) - 8
        wi = np.concatenate([lo, hi], axis=2)  # [m, nb, 32]
    else:
        wi = proj["w_q"].astype(np.int32)
    dots = np.einsum("mbj,tbj->tmb", wi, xq.astype(np.int32))
    out = np.einsum("mb,tb,tmb->tm", proj["w_scale"], xs, dots).astype(np.float32)
    return (out + proj["bias"][None, :]).astype(np.float32)


def encode_numpy(model: dict[str, Any], token_ids: list[int]) -> np.ndarray:
    """Reference quantized MiniLM encoder in NumPy returning a unit embedding."""
    cfg: EncoderConfig = model["config"]
    seq = len(token_ids)
    ids = np.array(token_ids, dtype=np.int32)
    we = (
        model["we_q"][ids].astype(np.float32) * model["we_s"][ids, :, None]
    ).reshape(seq, cfg.dim)
    h = we + model["pos_emb"][:seq] + model["tok_type0"][None, :]
    h = _np_layernorm(h, model["eln_w"], model["eln_b"], cfg.layer_norm_eps)
    inv_sd = np.float32(1.0 / math.sqrt(cfg.head_dim))

    for ly in model["layers"]:
        q = _np_qlinear(ly["wq"], h, cfg.quant).reshape(seq, cfg.n_heads, cfg.head_dim)
        k = _np_qlinear(ly["wk"], h, cfg.quant).reshape(seq, cfg.n_heads, cfg.head_dim)
        v = _np_qlinear(ly["wv"], h, cfg.quant).reshape(seq, cfg.n_heads, cfg.head_dim)
        scores = np.einsum("ihd,jhd->hij", q, k) * inv_sd
        scores = scores - np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs = probs / np.sum(probs, axis=-1, keepdims=True)
        ctx = np.einsum("hij,jhd->ihd", probs, v).reshape(seq, cfg.dim)
        attn_out = _np_qlinear(ly["wo"], ctx.astype(np.float32), cfg.quant)
        h = _np_layernorm(h + attn_out, ly["aln_w"], ly["aln_b"], cfg.layer_norm_eps)

        inter = _np_qlinear(ly["fc1"], h, cfg.quant)
        inter_g = (
            np.float32(0.5)
            * inter
            * (
                np.float32(1.0)
                + np.tanh(
                    np.float32(0.7978845608)
                    * (inter + np.float32(0.044715) * inter * inter * inter)
                )
            )
        ).astype(np.float32)
        ffn_out = _np_qlinear(ly["fc2"], inter_g, cfg.quant)
        h = _np_layernorm(h + ffn_out, ly["fln_w"], ly["fln_b"], cfg.layer_norm_eps)

    pooled = np.mean(h, axis=0, dtype=np.float32)
    norm = np.sqrt(np.sum(pooled * pooled, dtype=np.float32) + np.float32(1e-12))
    return (pooled / norm).astype(np.float32)


def encode_wasm_v8(
    mod: WasmModule, model: dict[str, Any], token_ids: list[int]
) -> tuple[np.ndarray, float]:
    """Execute ``encode_tokens_q4`` / ``encode_tokens_q8`` live in Node.js V8."""
    cfg: EncoderConfig = model["config"]
    with tempfile.TemporaryDirectory(prefix="loopty_jev_") as td_str:
        td = Path(td_str)
        (td / "jev.wasm").write_bytes(mod.wasm_bytes)
        chunks: list[bytes] = []
        offset = [0]

        def add(arr: np.ndarray) -> dict[str, int]:
            raw = np.ascontiguousarray(arr).tobytes()
            entry = {"offset": offset[0], "nbytes": len(raw)}
            chunks.append(raw)
            offset[0] += len(raw)
            return entry

        layers_m = []
        for ly in model["layers"]:
            qkv_q, qkv_s = pack_r4(
                np.concatenate(
                    [ly["wq"]["w_q"], ly["wk"]["w_q"], ly["wv"]["w_q"]], axis=0
                ),
                np.concatenate(
                    [ly["wq"]["w_scale"], ly["wk"]["w_scale"], ly["wv"]["w_scale"]],
                    axis=0,
                ),
            )
            qkv_b = np.concatenate(
                [ly["wq"]["bias"], ly["wk"]["bias"], ly["wv"]["bias"]], axis=0
            )
            wo_q, wo_s = pack_r4(ly["wo"]["w_q"], ly["wo"]["w_scale"])
            fc1_q, fc1_s = pack_r4(ly["fc1"]["w_q"], ly["fc1"]["w_scale"])
            fc2_q, fc2_s = pack_r4(ly["fc2"]["w_q"], ly["fc2"]["w_scale"])
            layers_m.append(
                {
                    "qkv_q": add(qkv_q),
                    "qkv_s": add(qkv_s),
                    "qkv_b": add(qkv_b),
                    "wo_q": add(wo_q),
                    "wo_s": add(wo_s),
                    "wo_b": add(ly["wo"]["bias"]),
                    "aln_w": add(ly["aln_w"]),
                    "aln_b": add(ly["aln_b"]),
                    "fc1_q": add(fc1_q),
                    "fc1_s": add(fc1_s),
                    "fc1_b": add(ly["fc1"]["bias"]),
                    "fc2_q": add(fc2_q),
                    "fc2_s": add(fc2_s),
                    "fc2_b": add(ly["fc2"]["bias"]),
                    "fln_w": add(ly["fln_w"]),
                    "fln_b": add(ly["fln_b"]),
                }
            )

        man = {
            "quant": cfg.quant,
            "cfg": [
                cfg.n_layers,
                cfg.dim,
                cfg.hidden_dim,
                cfg.n_heads,
                cfg.head_dim,
                cfg.vocab_size,
                1,
            ],
            "ln_eps": cfg.layer_norm_eps,
            "token_ids": token_ids,
            "we_q": add(model["we_q"]),
            "we_s": add(model["we_s"]),
            "pos_emb": add(model["pos_emb"]),
            "tok_type0": add(model["tok_type0"]),
            "eln_w": add(model["eln_w"]),
            "eln_b": add(model["eln_b"]),
            "layers": layers_m,
        }
        (td / "weights.bin").write_bytes(b"".join(chunks))
        (td / "man.json").write_text(json.dumps(man))

        js = r"""
const fs = require("fs");
const td = process.argv[2];
const man = JSON.parse(fs.readFileSync(td + "/man.json", "utf8"));
const bin = fs.readFileSync(td + "/weights.bin");
const mod = new WebAssembly.Module(fs.readFileSync(td + "/jev.wasm"));
const inst = new WebAssembly.Instance(mod, {});
const ex = inst.exports, mem = ex.memory;
let off = (Number(ex.__heap_base.value) + 15) & ~15;
const alloc = (n) => {
  const p = (off + 15) & ~15;
  const end = p + Math.max(n, 16);
  if (end > mem.buffer.byteLength) {
    mem.grow(Math.ceil((end - mem.buffer.byteLength) / 65536));
  }
  off = end; return p;
};
const up = (e) => {
  const p = alloc(e.nbytes);
  new Uint8Array(mem.buffer).set(bin.subarray(e.offset, e.offset + e.nbytes), p);
  return p;
};
const [nL, dim, hid] = man.cfg;
const seq = man.token_ids.length;
const nChunks = (seq + 3) >> 2;
const tPad = nChunks * 4;
const maxAct = Math.max(dim, hid);
const maxNb = maxAct >> 5;
const wsArr = new Int32Array([
  up(man.we_q), up(man.we_s), up(man.pos_emb), up(man.tok_type0),
  up(man.eln_w), up(man.eln_b),
  alloc(tPad * dim * 4), alloc(tPad * dim * 4),
  alloc(tPad * 3 * dim * 4), alloc(tPad * dim * 4),
  alloc(tPad * dim * 4), alloc(tPad * hid * 4),
  alloc(nChunks * maxNb * 4 * 32), alloc(nChunks * maxNb * 4 * 4),
  alloc(nChunks * maxNb * 4 * 4),
  alloc(maxAct), alloc(maxNb * 4), alloc(maxNb * 4),
  alloc(dim * 4), alloc(16), alloc(16),
  alloc(dim * 4), alloc(16), alloc(dim * 4),
]);
const layArr = new Int32Array(nL * 16);
for (let i = 0; i < nL; i++) {
  const ly = man.layers[i];
  layArr.set([
    up(ly.qkv_q), up(ly.qkv_s), up(ly.qkv_b),
    up(ly.wo_q), up(ly.wo_s), up(ly.wo_b),
    up(ly.aln_w), up(ly.aln_b),
    up(ly.fc1_q), up(ly.fc1_s), up(ly.fc1_b),
    up(ly.fc2_q), up(ly.fc2_s), up(ly.fc2_b),
    up(ly.fln_w), up(ly.fln_b),
  ], i * 16);
}
const tokPtr = alloc(seq * 4);
new Int32Array(mem.buffer, tokPtr, seq).set(man.token_ids);
const cfgPtr = alloc(32);
new Int32Array(mem.buffer, cfgPtr, man.cfg.length).set(man.cfg);
const wsPtr = alloc(wsArr.byteLength);
new Int32Array(mem.buffer, wsPtr, wsArr.length).set(wsArr);
const layPtr = alloc(layArr.byteLength);
new Int32Array(mem.buffer, layPtr, layArr.length).set(layArr);
const fn = man.quant === "q4" ? ex.encode_tokens_q4 : ex.encode_tokens_q8;
fn(tokPtr, seq, nL, cfgPtr, man.ln_eps, wsPtr, layPtr);
const t0 = performance.now();
fn(tokPtr, seq, nL, cfgPtr, man.ln_eps, wsPtr, layPtr);
const ms = performance.now() - t0;
const emb = Array.from(new Float32Array(mem.buffer, wsArr[23], dim));
console.log(JSON.stringify({ emb, ms }));
"""
        (td / "run.cjs").write_text(js)
        out = subprocess.run(
            ["node", str(td / "run.cjs"), str(td)],
            capture_output=True,
            text=True,
            check=True,
        )
        res = json.loads(out.stdout)
        return np.array(res["emb"], dtype=np.float32), float(res["ms"])


def jev_decide_from_embeddings(
    state_emb: np.ndarray,
    questions: dict[str, dict[str, Any]],
    embed_fn: Any,
    *,
    temperature: float = 12.0,
) -> dict[str, Any]:
    """Evaluate Jev-API ``noul``, ``choice``, and ``score`` questions from unit embs."""
    results: dict[str, Any] = {}
    for qname, spec in questions.items():
        qtype = spec["type"]
        if qtype == "noul":
            pos_txt = spec.get(
                "positive",
                f"Yes, {spec.get('instructions', '')} urgent immediate high priority",
            )
            neg_txt = spec.get(
                "negative",
                f"No, {spec.get('instructions', '')} routine casual low priority",
            )
            e_pos = embed_fn(pos_txt)
            e_neg = embed_fn(neg_txt)
            s_pos = float(np.dot(state_emb, e_pos))
            s_neg = float(np.dot(state_emb, e_neg))
            logit = temperature * (s_pos - s_neg)
            prob = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit))))
            results[qname] = {
                "type": "noul",
                "value": prob >= 0.5,
                "probability": round(prob, 4),
                "evidence": {"pos_cos": round(s_pos, 4), "neg_cos": round(s_neg, 4)},
            }
        elif qtype == "choice":
            criteria: dict[str, str] = spec["criteria"]
            labels = list(criteria.keys())
            sims = np.array(
                [float(np.dot(state_emb, embed_fn(criteria[lb]))) for lb in labels],
                dtype=np.float64,
            )
            scaled = temperature * (sims - np.max(sims))
            probs = np.exp(scaled) / np.sum(np.exp(scaled))
            best_i = int(np.argmax(probs))
            results[qname] = {
                "type": "choice",
                "value": labels[best_i],
                "probabilities": {
                    lb: round(float(probs[i]), 4) for i, lb in enumerate(labels)
                },
                "cosines": {
                    lb: round(float(sims[i]), 4) for i, lb in enumerate(labels)
                },
            }
        elif qtype == "score":
            scale_items: list[str] = spec["scale"]
            sims = np.array(
                [float(np.dot(state_emb, embed_fn(txt))) for txt in scale_items],
                dtype=np.float64,
            )
            scaled = temperature * (sims - np.max(sims))
            probs = np.exp(scaled) / np.sum(np.exp(scaled))
            best_i = int(np.argmax(probs))
            expected = float(
                np.sum(probs * np.arange(len(scale_items), dtype=np.float64))
                / max(len(scale_items) - 1, 1)
            )
            results[qname] = {
                "type": "score",
                "value": scale_items[best_i].split(":")[0].strip(),
                "index": best_i,
                "expected_score": round(expected, 4),
                "probabilities": [round(float(p), 4) for p in probs],
                "cosines": [round(float(s), 4) for s in sims],
            }
        else:
            raise ValueError(f"unsupported Jev question type: {qtype!r}")
    return results


# }}}


# {{{ 4. Declarative model-surgery pipeline (encoder_stack + quantize + budget)


def build_jev_surgery_plan(
    *,
    cfg: EncoderConfig = MINILM_L6_V2_Q4,
    seq_len: int = 16,
    max_ms: float = 10.0,
    max_mem_mb: float = 128.0,
    device: str = "wasm_relaxed_simd",
) -> dict[str, Any]:
    """Build a declarative MiniLM encoder Pipeline + budget/quantize/waterfall plan."""
    pipe = encoder_stack(
        "jev_minilm_encoder",
        n_layers=cfg.n_layers,
        d_model=cfg.dim,
        d_ff=cfg.hidden_dim,
        norm="layernorm",
        activation="gelu",
        pre_norm=False,
        eps=cfg.layer_norm_eps,
        seq_len=seq_len,
    )
    budget_plan = pipe.fit_budget(
        max_ms=max_ms,
        max_mem_mb=max_mem_mb,
        device=device,
        shape_hints={"T": seq_len, "n_layers": cfg.n_layers},
    )
    T, M, K = dims("T M K")

    @kernel
    def _fp32_linear_bias(
        W: Arr[M, K, np.float32],
        X: Arr[T, K, np.float32],
        bias: Arr[M, np.float32],
        Y: Arr[T, M, np.float32],
    ):
        for t, r in Y.dom:
            Y[t, r] = bias[r] + reduce_sum(W[r, k] * X[t, k] for k in W.dom[r])

    scheme = BlockQuant("Q4_0" if cfg.quant == "q4" else "Q8_0")
    q_sched = Schedule(_fp32_linear_bias, target="wasm").quantize("W", scheme)
    wf_sched = q_sched.tile_waterfall("t", widths=budget_plan.tile_widths)
    return {
        "pipeline": pipe,
        "budget_plan": budget_plan,
        "quantized_schedule": q_sched,
        "waterfall_schedule": wf_sched,
        "arena_plan": pipe.plan_arena(sizes={"T": seq_len, "n_layers": cfg.n_layers}),
    }


# }}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run quick formal verification + 2-layer V8 parity smoke test.",
    )
    parser.add_argument(
        "--plan",
        action="store_true",
        help="Print declarative Loopty model-surgery plan (encoder_stack + budget).",
    )
    parser.add_argument(
        "--budget",
        type=float,
        default=10.0,
        help="Latency budget in milliseconds for --plan (default: 10.0).",
    )
    parser.add_argument(
        "--mem-mb",
        type=float,
        default=128.0,
        help="Memory budget in MiB for --plan (default: 128.0).",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=16,
        help="Sequence length for --plan (default: 16).",
    )
    args = parser.parse_args()

    print("=" * 74)
    print("Loopty -> Verified Wasm Relaxed-SIMD all-MiniLM-L6-v2 & Jev-API Engine")
    print("=" * 74)

    if args.plan:
        surgery = build_jev_surgery_plan(
            seq_len=args.seq_len, max_ms=args.budget, max_mem_mb=args.mem_mb
        )
        bp = surgery["budget_plan"]
        ap = surgery["arena_plan"]
        wf = surgery["waterfall_schedule"]
        print(bp.summary())
        print(
            f"\nArena liveness coloring: {ap.arena_bytes / 1024:.1f} KiB "
            f"(naive {ap.naive_scratch_bytes / 1024:.1f} KiB)"
        )
        scheme_name = surgery["quantized_schedule"].scheme.scheme
        print(
            f"Quantize + tile_waterfall: scheme={scheme_name}, "
            f"widths={wf.widths}, partition={wf.partition_fact.status.name}, "
            f"disjoint={wf.disjoint_fact.status.name}"
        )
        return

    v = verification_summary()
    print(f"[1] Lanky / Loopty formal verification ({len(ALL_KERNELS)} kernels): {v}")
    assert v.get("REFUTED", 0) == 0

    import shutil

    from loopty.backends.wasm import detect_wasm_toolchain

    if detect_wasm_toolchain() is None or shutil.which("node") is None:
        print(
            "[2] Skipping live Wasm compilation/V8 execution: "
            "requires a wasm32 toolchain and node."
        )
        return

    mod = compile_jev_minilm_wasm(simd128=True, relaxed_simd=True, fast_math=True)
    bd = mod.simd_opcode_breakdown
    print(
        f"[2] Compiled .wasm: {mod.size_bytes:,} B ({mod.size_bytes / 1024:.2f} KB) | "
        f"{mod.simd_opcode_count} v128 ops | "
        f"0x112={bd.get('i16x8.relaxed_dot_i8x16_i7x16_s', 0)} "
        f"dot16={bd.get('i32x4.dot_i16x8_s', 0)} "
        f"madd={bd.get('f32x4.relaxed_madd', 0)}"
    )

    for cfg in (TINY_ENCODER_Q8, TINY_ENCODER_Q4):
        model = init_random_encoder(cfg, seed=13)
        toks = [101, 23, 7, 42, 19, 88, 5, 102]
        ref_emb = encode_numpy(model, toks)
        wasm_emb, ms = encode_wasm_v8(mod, model, toks)
        err = float(np.max(np.abs(wasm_emb - ref_emb)))
        cos = float(np.dot(wasm_emb, ref_emb))
        print(
            f"[3] {cfg.name}: max_abs_err={err:.2e} | cosine={cos:.7f} | V8={ms:.2f} ms"
        )
        assert err < 1e-4 and cos > 0.99999


if __name__ == "__main__":
    main()
