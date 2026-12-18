"""Verified ~9 KB WebAssembly SIMD128 Edge-LLM engine for Browsers & Cloudflare Workers.

Compiles a complete Llama / SmolLM2-135M / Qwen2.5-compatible Transformer
decoder — RMSNorm, NeoX RoPE, Q8_0/Q4_0 GEMV (both Gen-1 FP32 dequant and
Gen-2 ``Q4_0 × Q8_0`` / ``Q8_0 × Q8_0`` integer ``i32x4.dot_i16x8_s`` with
multi-row ``x``-reuse blocking), SwiGLU MLP, residual add, and fused
unit-stride GQA decode attention — from formally verified Loopty ``@kernel``s
into a single ~9 KB freestanding ``.wasm`` binary.

With 4-bit block quantization (``Q4_0``, 32-element blocks, ~0.56 B/param), a
135M-parameter model such as SmolLM2-135M occupies ~72 MB (~96 MB including KV
cache) — fitting comfortably inside a single 128 MB Cloudflare Worker with
static ``CompiledWasm`` instantiation, zero C++ runtime, zero Emscripten, and
zero PyTorch.

Run this showcase::

    python examples/wasm_edge_llm.py
    python examples/wasm_edge_llm.py --quick
    python examples/wasm_edge_llm.py --export-worker /tmp/edge-llm-worker
    lanky check examples/wasm_edge_llm.py
"""

from __future__ import annotations

import argparse
import json
import shutil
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
from loopty.math import bit_and, exp, fmax, rint, rshift, sqrt, where

#: Elements per quantization group (GGML Q4_0 / Q8_0 block size).
QBLOCK = 32
#: Packed bytes per Q4_0 block (two 4-bit weights per byte).
Q4_BYTES = 16
#: Query heads per KV head (SmolLM2-135M: 9 query heads / 3 KV heads = 3).
GQA_GROUP = 3


# {{{ 1. Formally verified Transformer kernels (Gen-1 FP32 + Gen-2 i32x4.dot_i16x8_s)


@kernel
def rmsnorm(
    x: Arr[Fin[n], np.float32],
    weight: Arr[Fin[n], np.float32],
    inv_n: np.float32,
    eps: np.float32,
    scale: Scratch[Fin[1], np.float32],
    out: Arr[Fin[n], np.float32],
):
    """RMSNorm: ``out[i] = x[i] * weight[i] / sqrt(mean(x^2) + eps)``."""
    for k in scale.dom:
        scale[k] = np.float32(1.0) / sqrt(
            reduce_sum(x[j] * x[j] for j in x.dom) * inv_n + eps
        )
    for i in out.dom:
        out[i] = x[i] * scale[0] * weight[i]


@kernel
def apply_rope(
    x: Arr[Fin[nh], Fin[2], Fin[hd2], np.float32],
    cos_row: Arr[Fin[hd2], np.float32],
    sin_row: Arr[Fin[hd2], np.float32],
    out: Arr[Fin[nh], Fin[2], Fin[hd2], np.float32],
):
    """NeoX / Llama rotary position embedding on ``[n_heads, 2, head_dim // 2]``."""
    for h, p, d in out.dom:
        out[h, p, d] = where(
            p == 0,
            x[h, 0, d] * cos_row[d] - x[h, 1, d] * sin_row[d],
            x[h, 1, d] * cos_row[d] + x[h, 0, d] * sin_row[d],
        )


@kernel
def quantize_q8_vec(
    x: Arr[Fin[nb], Fin[QBLOCK], np.float32],
    x_scale: Arr[Fin[nb], np.float32],
    x_q: Arr[Fin[nb], Fin[QBLOCK], np.int8],
):
    """Dynamic symmetric Q8_0 activation quantization (32-element blocks)."""
    for b in x_scale.dom:
        x_scale[b] = fmax(
            reduce_max(l_abs(x[b, j]) for j in x.dom[b]) / np.float32(127.0),
            np.float32(1e-30),
        )
    for b, j in x_q.dom:
        x_q[b, j] = np.int8(0) + rint(x[b, j] / x_scale[b])


@kernel
def q8_gemv(
    w_q: Arr[Fin[m], Fin[nb], Fin[QBLOCK], np.int8],
    w_scale: Arr[Fin[m], Fin[nb], np.float32],
    x: Arr[Fin[nb], Fin[QBLOCK], np.float32],
    out: Arr[Fin[m], np.float32],
):
    """Gen-1 Q8_0 × FP32 matrix-vector product (32-element blocks)."""
    for r in out.dom:
        out[r] = reduce_sum(
            w_scale[r, b]
            * reduce_sum(w_q[r, b, j] * x[b, j] for j in w_q.dom[r, b])
            for b in w_scale.dom[r]
        )


@kernel
def q4_gemv(
    w_q4: Arr[Fin[m], Fin[nb], Fin[Q4_BYTES], np.uint8],
    w_scale: Arr[Fin[m], Fin[nb], np.float32],
    x: Arr[Fin[nb], Fin[QBLOCK], np.float32],
    out: Arr[Fin[m], np.float32],
):
    """Gen-1 Q4_0 × FP32 matrix-vector product (32-element blocks, offset +8)."""
    for r in out.dom:
        out[r] = reduce_sum(
            w_scale[r, b]
            * reduce_sum(
                (bit_and(w_q4[r, b, j], np.uint8(15)) - np.float32(8.0)) * x[b, j]
                + (rshift(w_q4[r, b, j], np.uint8(4)) - np.float32(8.0))
                * x[b, j + Q4_BYTES]
                for j in w_q4.dom[r, b]
            )
            for b in w_scale.dom[r]
        )


@kernel
def q8_q8_gemv(
    w_q: Arr[Fin[m], Fin[nb], Fin[QBLOCK], np.int8],
    w_scale: Arr[Fin[m], Fin[nb], np.float32],
    x_q: Arr[Fin[nb], Fin[QBLOCK], np.int8],
    x_scale: Arr[Fin[nb], np.float32],
    out: Arr[Fin[m], np.float32],
):
    """Gen-2 Q8_0 × Q8_0 integer dot-product GEMV (lowers to ``i32x4.dot_i16x8_s``)."""
    for r in out.dom:
        out[r] = np.float32(0.0)
    for r, b in w_scale.dom:
        out[r] += (
            w_scale[r, b]
            * x_scale[b]
            * reduce_sum(
                (np.int32(0) + w_q[r, b, j]) * (np.int32(0) + x_q[b, j])
                for j in w_q.dom[r, b]
            )
        )


@kernel
def q4_q8_gemv(
    w_q4: Arr[Fin[m], Fin[nb], Fin[Q4_BYTES], np.uint8],
    w_scale: Arr[Fin[m], Fin[nb], np.float32],
    x_q: Arr[Fin[nb], Fin[QBLOCK], np.int8],
    x_scale: Arr[Fin[nb], np.float32],
    out: Arr[Fin[m], np.float32],
):
    """Gen-2 Q4_0 × Q8_0 integer dot-product GEMV (``int16`` exact, ``f32`` acc)."""
    for r in out.dom:
        out[r] = np.float32(0.0)
    for r, b in w_scale.dom:
        out[r] += (
            w_scale[r, b]
            * x_scale[b]
            * reduce_sum(
                (np.int16(-8) + bit_and(w_q4[r, b, j], np.uint8(15)))
                * (np.int16(0) + x_q[b, j])
                + (np.int16(-8) + rshift(w_q4[r, b, j], np.uint8(4)))
                * (np.int16(0) + x_q[b, j + Q4_BYTES])
                for j in w_q4.dom[r, b]
            )
        )


@kernel
def swiglu_mul(
    gate: Arr[Fin[n], np.float32],
    up: Arr[Fin[n], np.float32],
    out: Arr[Fin[n], np.float32],
):
    """SwiGLU activation: ``SiLU(gate) * up`` with freestanding branchless ``expf``."""
    for i in out.dom:
        out[i] = (gate[i] / (np.float32(1.0) + exp(-gate[i]))) * up[i]


@kernel
def gqa_decode_attention(
    q: Arr[Fin[GQA_GROUP * nkv], Fin[d], np.float32],
    k_cache: Arr[Fin[nkv], Fin[seq], Fin[d], np.float32],
    v_cache: Arr[Fin[nkv], Fin[seq], Fin[d], np.float32],
    inv_sqrt_d: np.float32,
    s: Scratch[Fin[GQA_GROUP * nkv], Fin[seq], np.float32],
    m_buf: Scratch[Fin[GQA_GROUP * nkv], np.float32],
    p: Scratch[Fin[GQA_GROUP * nkv], Fin[seq], np.float32],
    l_buf: Scratch[Fin[GQA_GROUP * nkv], np.float32],
    out: Arr[Fin[GQA_GROUP * nkv], Fin[d], np.float32],
):
    """Grouped-Query Attention decode with unit-stride vectorized V accumulation."""
    for h, j in s.dom:
        s[h, j] = inv_sqrt_d * reduce_sum(
            q[h, e] * k_cache[h // GQA_GROUP, j, e] for e in q.dom[h]
        )
    for h in m_buf.dom:
        if s.dom[h].size > 0:
            m_buf[h] = reduce_max(s[h, j] for j in s.dom[h])
    for h, j in p.dom:
        p[h, j] = exp(s[h, j] - m_buf[h])
    for h in l_buf.dom:
        if p.dom[h].size > 0:
            l_buf[h] = np.float32(1.0) / reduce_sum(p[h, j] for j in p.dom[h])
    for h, e in out.dom:
        out[h, e] = np.float32(0.0)
    for h, j in p.dom:
        for e in q.dom[h]:
            if p.dom[h].size > 0:
                out[h, e] += (p[h, j] * l_buf[h]) * v_cache[h // GQA_GROUP, j, e]


@kernel
def residual_add(
    x: Arr[Fin[n], np.float32],
    y: Arr[Fin[n], np.float32],
    out: Arr[Fin[n], np.float32],
):
    """Residual stream addition: ``out[i] = x[i] + y[i]``."""
    for i in out.dom:
        out[i] = x[i] + y[i]


# }}}


# {{{ 2. Checked WebAssembly SIMD128 schedules


def build_schedules() -> list[Schedule]:
    """Build checked ``target='wasm'`` schedules for all 10 Transformer kernels."""
    s_rms = Schedule(rmsnorm, target="wasm").vectorize(rmsnorm.out.i)
    s_rope = (
        Schedule(apply_rope, target="wasm")
        .unroll(apply_rope.out.p)
        .vectorize(apply_rope.out.d)
    )
    s_quant = Schedule(quantize_q8_vec, target="wasm").vectorize(quantize_q8_vec.x_q.j)
    s_q8 = Schedule(q8_gemv, target="wasm")
    s_q4 = Schedule(q4_gemv, target="wasm")
    # Gen-2 schedules: multi-row x-reuse blocking (interchange b outside r_inner,
    # unroll r_inner) so x_q[b] is loaded & sign-extended ONCE across 4/8 rows!
    s_q8_q8 = (
        Schedule(q8_q8_gemv, target="wasm")
        .assume(q8_q8_gemv.m % 4 == 0)
        .split(q8_q8_gemv.r[1], 4)
        .interchange(q8_q8_gemv.b, q8_q8_gemv.r[1].inner)
        .unroll(q8_q8_gemv.r[1].inner)
    )
    s_q4_q8 = (
        Schedule(q4_q8_gemv, target="wasm")
        .assume(q4_q8_gemv.m % 8 == 0)
        .split(q4_q8_gemv.r[1], 8)
        .interchange(q4_q8_gemv.b, q4_q8_gemv.r[1].inner)
        .unroll(q4_q8_gemv.r[1].inner)
    )
    s_swiglu = Schedule(swiglu_mul, target="wasm").vectorize(swiglu_mul.out.i)
    # Fuse all 6 per-head stages and contract every scratch buffer per head:
    # exp(s - m) runs ONCE per key (vectorized) and V accumulation is unit-stride!
    k = gqa_decode_attention
    s_attn = (
        Schedule(k, target="wasm")
        .fuse(k.h[0], k.h[1], k.h[2], k.h[3], k.h[4], k.h[5])
        .contract(k.s, lambda h, j: j)
        .contract(k.m_buf, lambda h: 0)
        .contract(k.p, lambda h, j: j)
        .contract(k.l_buf, lambda h: 0)
        .vectorize(k.p.j)
        .vectorize(k.e[2])
    )
    s_res = Schedule(residual_add, target="wasm").vectorize(residual_add.out.i)
    return [
        s_rms,
        s_rope,
        s_quant,
        s_q8,
        s_q4,
        s_q8_q8,
        s_q4_q8,
        s_swiglu,
        s_attn,
        s_res,
    ]


#: Module-level schedules checked by ``lanky check`` and ``test_lean_checks.py``.
(
    rmsnorm_schedule,
    rope_schedule,
    quantize_q8_vec_schedule,
    q8_gemv_schedule,
    q4_gemv_schedule,
    q8_q8_gemv_schedule,
    q4_q8_gemv_schedule,
    swiglu_schedule,
    gqa_decode_attention_schedule,
    residual_add_schedule,
) = build_schedules()

ALL_KERNELS = (
    rmsnorm,
    apply_rope,
    quantize_q8_vec,
    q8_gemv,
    q4_gemv,
    q8_q8_gemv,
    q4_q8_gemv,
    swiglu_mul,
    gqa_decode_attention,
    residual_add,
)
ALL_SCHEDULES = (
    rmsnorm_schedule,
    rope_schedule,
    quantize_q8_vec_schedule,
    q8_gemv_schedule,
    q4_gemv_schedule,
    q8_q8_gemv_schedule,
    q4_q8_gemv_schedule,
    swiglu_schedule,
    gqa_decode_attention_schedule,
    residual_add_schedule,
)

GEN2_SCHEDULES = (
    rmsnorm_schedule,
    rope_schedule,
    quantize_q8_vec_schedule,
    q8_q8_gemv_schedule,
    q4_q8_gemv_schedule,
    swiglu_schedule,
    gqa_decode_attention_schedule,
    residual_add_schedule,
)


def compile_edge_llm_wasm(
    *,
    simd128: bool = True,
    fast_math: bool = True,
    include_gen1: bool = True,
) -> WasmModule:
    """Compile verified Transformer kernels into ONE standalone ``.wasm`` binary."""
    scheds = ALL_SCHEDULES if include_gen1 else GEN2_SCHEDULES
    return compile_wasm_module(scheds, simd128=simd128, fast_math=fast_math)


# }}}


# {{{ 3. GGML-compatible Q4_0 / Q8_0 quantization & Transformer model


@dataclass(frozen=True)
class ModelConfig:
    """Llama / SmolLM2-compatible decoder configuration."""

    name: str
    dim: int
    hidden_dim: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    vocab_size: int
    max_seq_len: int = 256
    rms_eps: float = 1e-5
    rope_theta: float = 10000.0
    quant: str = "q4"  # "q4" (Q4_0) or "q8" (Q8_0)

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    @property
    def n_params(self) -> int:
        embed = self.vocab_size * self.dim
        per_layer = (
            self.dim * self.dim
            + self.kv_dim * self.dim
            + self.kv_dim * self.dim
            + self.dim * self.dim
            + 3 * self.hidden_dim * self.dim
            + 2 * self.dim
        )
        return embed + self.n_layers * per_layer + self.dim

    def memory_budget_mb(self) -> dict[str, float]:
        """Exact Cloudflare Worker (128 MB) memory budget breakdown."""
        bytes_per_param = 18.0 / 32.0 if self.quant == "q4" else 34.0 / 32.0
        weights_mb = self.n_params * bytes_per_param / (1024 * 1024)
        kv_bytes = (
            2 * self.n_layers * self.n_kv_heads * self.max_seq_len * self.head_dim * 4
        )
        kv_mb = kv_bytes / (1024 * 1024)
        activations_mb = 1.5
        total_mb = weights_mb + kv_mb + activations_mb
        return {
            "weights_mb": weights_mb,
            "kv_cache_mb": kv_mb,
            "activations_mb": activations_mb,
            "total_mb": total_mb,
            "cf_worker_headroom_mb": 128.0 - total_mb,
        }


SMOLLM2_135M = ModelConfig(
    name="SmolLM2-135M (Q4_0)",
    dim=576,
    hidden_dim=1536,
    n_layers=30,
    n_heads=9,
    n_kv_heads=3,
    vocab_size=49152,
    max_seq_len=512,
    quant="q4",
)

STORIES_15M = ModelConfig(
    name="Stories-15M (Q8_0)",
    dim=288,
    hidden_dim=768,
    n_layers=6,
    n_heads=6,
    n_kv_heads=2,
    vocab_size=32000,
    max_seq_len=256,
    quant="q8",
)

LIVE_TEST_MODEL = ModelConfig(
    name="EdgeLLM-Tiny-2L (Q4_0, live parity)",
    dim=192,
    hidden_dim=512,
    n_layers=2,
    n_heads=6,
    n_kv_heads=2,
    vocab_size=256,
    max_seq_len=32,
    quant="q4",
)


def quantize_q8_0(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize a 2D float32 weight matrix ``[m, k]`` to Q8_0 (32-element blocks)."""
    m, k = w.shape
    assert k % QBLOCK == 0
    nb = k // QBLOCK
    blocks = w.astype(np.float32).reshape(m, nb, QBLOCK)
    amax = np.max(np.abs(blocks), axis=-1)
    scales = np.where(amax > 0.0, amax / np.float32(127.0), np.float32(1.0)).astype(
        np.float32
    )
    q = np.clip(np.round(blocks / scales[:, :, None]), -127, 127).astype(np.int8)
    return np.ascontiguousarray(q), np.ascontiguousarray(scales)


def quantize_q4_0(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize a 2D float32 weight matrix ``[m, k]`` to packed Q4_0 (32-el blocks)."""
    m, k = w.shape
    assert k % QBLOCK == 0
    nb = k // QBLOCK
    blocks = w.astype(np.float32).reshape(m, nb, QBLOCK)
    amax = np.max(np.abs(blocks), axis=-1)
    scales = np.where(amax > 0.0, amax / np.float32(7.0), np.float32(1.0)).astype(
        np.float32
    )
    q_signed = np.clip(np.round(blocks / scales[:, :, None]), -8, 7).astype(np.int32)
    q_u4 = (q_signed + 8).astype(np.uint8)
    lo = q_u4[:, :, :Q4_BYTES]
    hi = q_u4[:, :, Q4_BYTES:]
    packed = (lo | (hi << np.uint8(4))).astype(np.uint8)
    return np.ascontiguousarray(packed), np.ascontiguousarray(scales)


def dequantize_q4_0(w_q4: np.ndarray, w_scale: np.ndarray) -> np.ndarray:
    """Dequantize packed Q4_0 weights back to ``[m, k]`` float32."""
    lo = (w_q4 & np.uint8(15)).astype(np.float32) - np.float32(8.0)
    hi = (w_q4 >> np.uint8(4)).astype(np.float32) - np.float32(8.0)
    blocks = np.concatenate([lo, hi], axis=2) * w_scale[:, :, None]
    return blocks.reshape(w_q4.shape[0], -1).astype(np.float32)


def dequantize_q8_0(w_q: np.ndarray, w_scale: np.ndarray) -> np.ndarray:
    """Dequantize Q8_0 weights back to ``[m, k]`` float32."""
    blocks = w_q.astype(np.float32) * w_scale[:, :, None]
    return blocks.reshape(w_q.shape[0], -1).astype(np.float32)


def quantize_vec_q8_0(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize a 1D activation vector ``[k]`` to Q8_0 blocks ``([nb, 32], [nb])``."""
    nb = x.shape[0] // QBLOCK
    blocks = x.astype(np.float32).reshape(nb, QBLOCK)
    scales = np.maximum(
        np.max(np.abs(blocks), axis=-1) / np.float32(127.0), np.float32(1e-30)
    ).astype(np.float32)
    xq = np.rint(blocks / scales[:, None]).astype(np.int8)
    return np.ascontiguousarray(xq), np.ascontiguousarray(scales)


def make_rope_tables(
    max_seq_len: int, head_dim: int, theta: float = 10000.0
) -> tuple[np.ndarray, np.ndarray]:
    """Compute float32 RoPE cosine and sine tables ``[max_seq_len, head_dim // 2]``."""
    hd2 = head_dim // 2
    freqs = 1.0 / (theta ** (np.arange(0, hd2, dtype=np.float64) * 2.0 / head_dim))
    pos = np.arange(max_seq_len, dtype=np.float64)
    angles = np.outer(pos, freqs)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def init_random_model(cfg: ModelConfig, seed: int = 7) -> dict[str, Any]:
    """Create a deterministic quantized Transformer weight dictionary."""
    rng = np.random.default_rng(seed)
    qfn = quantize_q4_0 if cfg.quant == "q4" else quantize_q8_0

    def qproj(out_d: int, in_d: int) -> dict[str, np.ndarray]:
        w = (rng.standard_normal((out_d, in_d)) * (1.0 / np.sqrt(in_d))).astype(
            np.float32
        )
        wq, ws = qfn(w)
        return {"w_q": wq, "w_scale": ws}

    layers = []
    for _ in range(cfg.n_layers):
        layers.append(
            {
                "attn_norm": (1.0 + 0.05 * rng.standard_normal(cfg.dim)).astype(
                    np.float32
                ),
                "ffn_norm": (1.0 + 0.05 * rng.standard_normal(cfg.dim)).astype(
                    np.float32
                ),
                "wq": qproj(cfg.dim, cfg.dim),
                "wk": qproj(cfg.kv_dim, cfg.dim),
                "wv": qproj(cfg.kv_dim, cfg.dim),
                "wo": qproj(cfg.dim, cfg.dim),
                "w_gate": qproj(cfg.hidden_dim, cfg.dim),
                "w_up": qproj(cfg.hidden_dim, cfg.dim),
                "w_down": qproj(cfg.dim, cfg.hidden_dim),
            }
        )
    cos_tab, sin_tab = make_rope_tables(cfg.max_seq_len, cfg.head_dim, cfg.rope_theta)
    return {
        "config": cfg,
        "tok_emb": (rng.standard_normal((cfg.vocab_size, cfg.dim)) * 0.2).astype(
            np.float32
        ),
        "final_norm": (1.0 + 0.05 * rng.standard_normal(cfg.dim)).astype(np.float32),
        "lm_head": qproj(cfg.vocab_size, cfg.dim),
        "layers": layers,
        "cos": cos_tab,
        "sin": sin_tab,
    }


def _np_rmsnorm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    inv = np.float32(1.0) / np.sqrt(
        np.mean(x * x, dtype=np.float32) + np.float32(eps)
    )
    return (x * inv * w).astype(np.float32)


def _np_rope(
    x: np.ndarray, cos_row: np.ndarray, sin_row: np.ndarray
) -> np.ndarray:
    nh = x.shape[0]
    hd2 = cos_row.shape[0]
    xr = x.reshape(nh, 2, hd2)
    out = np.empty_like(xr)
    out[:, 0, :] = xr[:, 0, :] * cos_row - xr[:, 1, :] * sin_row
    out[:, 1, :] = xr[:, 1, :] * cos_row + xr[:, 0, :] * sin_row
    return out.reshape(nh, 2 * hd2)


def _np_qgemv(
    proj: dict[str, np.ndarray],
    x: np.ndarray,
    quant: str,
    *,
    quantize_act: bool = False,
) -> np.ndarray:
    if quantize_act:
        xq, xs = quantize_vec_q8_0(x)
        if quant == "q4":
            lo = (proj["w_q"] & np.uint8(15)).astype(np.int32) - 8
            hi = (proj["w_q"] >> np.uint8(4)).astype(np.int32) - 8
            wi = np.concatenate([lo, hi], axis=2)
        else:
            wi = proj["w_q"].astype(np.int32)
        dots = np.sum(wi * xq[None, :, :].astype(np.int32), axis=-1)
        return np.sum(proj["w_scale"] * xs[None, :] * dots, axis=-1).astype(np.float32)
    w = (
        dequantize_q4_0(proj["w_q"], proj["w_scale"])
        if quant == "q4"
        else dequantize_q8_0(proj["w_q"], proj["w_scale"])
    )
    return (w @ x).astype(np.float32)


def forward_numpy(
    model: dict[str, Any],
    token_ids: list[int],
    *,
    quantize_act: bool = True,
) -> np.ndarray:
    """Run autoregressive Transformer decoding in NumPy and return final logits."""
    cfg: ModelConfig = model["config"]
    k_caches = [
        np.zeros((cfg.n_kv_heads, cfg.max_seq_len, cfg.head_dim), dtype=np.float32)
        for _ in range(cfg.n_layers)
    ]
    v_caches = [
        np.zeros((cfg.n_kv_heads, cfg.max_seq_len, cfg.head_dim), dtype=np.float32)
        for _ in range(cfg.n_layers)
    ]
    logits = np.zeros(cfg.vocab_size, dtype=np.float32)
    inv_sqrt_d = np.float32(1.0 / np.sqrt(cfg.head_dim))
    group = cfg.n_heads // cfg.n_kv_heads

    for pos, tok in enumerate(token_ids):
        x = model["tok_emb"][tok].copy()
        cos_row = model["cos"][pos]
        sin_row = model["sin"][pos]
        seq = pos + 1

        for li, layer in enumerate(model["layers"]):
            xn = _np_rmsnorm(x, layer["attn_norm"], cfg.rms_eps)
            q = _np_qgemv(
                layer["wq"], xn, cfg.quant, quantize_act=quantize_act
            ).reshape(cfg.n_heads, cfg.head_dim)
            k = _np_qgemv(
                layer["wk"], xn, cfg.quant, quantize_act=quantize_act
            ).reshape(cfg.n_kv_heads, cfg.head_dim)
            v = _np_qgemv(
                layer["wv"], xn, cfg.quant, quantize_act=quantize_act
            ).reshape(cfg.n_kv_heads, cfg.head_dim)
            q = _np_rope(q, cos_row, sin_row)
            k = _np_rope(k, cos_row, sin_row)
            k_caches[li][:, pos, :] = k
            v_caches[li][:, pos, :] = v

            k_rep = np.repeat(k_caches[li][:, :seq, :], group, axis=0)
            v_rep = np.repeat(v_caches[li][:, :seq, :], group, axis=0)
            scores = np.einsum("he,hje->hj", q, k_rep) * inv_sqrt_d
            scores = scores - np.max(scores, axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs = probs / np.sum(probs, axis=-1, keepdims=True)
            attn_out = np.einsum("hj,hje->he", probs, v_rep).reshape(cfg.dim)
            x = x + _np_qgemv(
                layer["wo"],
                attn_out.astype(np.float32),
                cfg.quant,
                quantize_act=quantize_act,
            )

            xn2 = _np_rmsnorm(x, layer["ffn_norm"], cfg.rms_eps)
            gate = _np_qgemv(
                layer["w_gate"], xn2, cfg.quant, quantize_act=quantize_act
            )
            up = _np_qgemv(layer["w_up"], xn2, cfg.quant, quantize_act=quantize_act)
            ffn = (gate / (np.float32(1.0) + np.exp(-gate))) * up
            x = x + _np_qgemv(
                layer["w_down"],
                ffn.astype(np.float32),
                cfg.quant,
                quantize_act=quantize_act,
            )

        x_final = _np_rmsnorm(x, model["final_norm"], cfg.rms_eps)
        logits = _np_qgemv(
            model["lm_head"], x_final, cfg.quant, quantize_act=quantize_act
        )
    return logits


# }}}


# {{{ 4. Live V8 WebAssembly multi-layer Transformer runner & workerd CompiledWasm


def _build_engine_js() -> str:
    """Zero-dependency JS Transformer engine + Cloudflare workerd handler."""
    return r"""
// Zero-dependency Transformer decoder engine over Loopty's ~9 KB Wasm SIMD128 binary.
// Runs identically in Cloudflare Workers (workerd CompiledWasm), Browsers, Node, Bun.

export class EdgeLLMEngine {
  constructor(instance, config, { useGen2 = true } = {}) {
    this.instance = instance;
    this.exports = instance.exports;
    this.memory = this.exports.memory;
    this.config = config;
    this.useGen2 =
      useGen2 &&
      typeof this.exports.quantize_q8_vec === "function" &&
      typeof this.exports.q4_q8_gemv === "function";
    const heapBase = this.exports.__heap_base
      ? Number(this.exports.__heap_base.value)
      : 65536;
    this.offset = (heapBase + 15) & ~15;
    this.weights = null;
  }

  _ensure(endByte) {
    const cur = this.memory.buffer.byteLength;
    if (endByte > cur) {
      this.memory.grow(Math.ceil((endByte - cur) / 65536));
    }
  }

  alloc(nbytes) {
    const ptr = (this.offset + 15) & ~15;
    const end = ptr + Math.max(nbytes, 16);
    this._ensure(end);
    this.offset = end;
    return ptr;
  }

  uploadBytes(u8) {
    const ptr = this.alloc(u8.byteLength);
    new Uint8Array(this.memory.buffer).set(u8, ptr);
    return ptr;
  }

  loadFromBinary(binBuf, manifest) {
    const loadArr = (entry) =>
      this.uploadBytes(binBuf.subarray(entry.offset, entry.offset + entry.nbytes));
    const loadProj = (p) => ({
      w_q: loadArr(p.w_q),
      w_scale: loadArr(p.w_scale),
      m: p.m,
      nb: p.nb,
    });
    const layers = manifest.layers.map((ly) => ({
      attn_norm: loadArr(ly.attn_norm),
      ffn_norm: loadArr(ly.ffn_norm),
      wq: loadProj(ly.wq),
      wk: loadProj(ly.wk),
      wv: loadProj(ly.wv),
      wo: loadProj(ly.wo),
      w_gate: loadProj(ly.w_gate),
      w_up: loadProj(ly.w_up),
      w_down: loadProj(ly.w_down),
    }));
    const cfg = this.config;
    const kvBytes = cfg.n_kv_heads * cfg.max_seq_len * cfg.head_dim * 4;
    const maxAct = Math.max(cfg.dim, cfg.hidden_dim);
    const kCaches = [];
    const vCaches = [];
    for (let i = 0; i < cfg.n_layers; i++) {
      kCaches.push(this.alloc(kvBytes));
      vCaches.push(this.alloc(kvBytes));
    }
    this.weights = {
      tok_emb: loadArr(manifest.tok_emb),
      final_norm: loadArr(manifest.final_norm),
      lm_head: loadProj(manifest.lm_head),
      cos: loadArr(manifest.cos),
      sin: loadArr(manifest.sin),
      layers,
      kCaches,
      vCaches,
      x: this.alloc(cfg.dim * 4),
      xn: this.alloc(cfg.dim * 4),
      xq: this.alloc(maxAct),
      xs: this.alloc((maxAct >> 5) * 4),
      q: this.alloc(cfg.dim * 4),
      qRot: this.alloc(cfg.dim * 4),
      k: this.alloc(cfg.kv_dim * 4),
      kRot: this.alloc(cfg.kv_dim * 4),
      v: this.alloc(cfg.kv_dim * 4),
      attnOut: this.alloc(cfg.dim * 4),
      projOut: this.alloc(cfg.dim * 4),
      gate: this.alloc(cfg.hidden_dim * 4),
      up: this.alloc(cfg.hidden_dim * 4),
      ffn: this.alloc(cfg.hidden_dim * 4),
      logits: this.alloc(cfg.vocab_size * 4),
      rmsScale: this.alloc(16),
      kSlice: this.alloc(kvBytes),
      vSlice: this.alloc(kvBytes),
    };
  }

  _quantAct(xPtr, nb) {
    this.exports.quantize_q8_vec(nb, xPtr, this.weights.xs, this.weights.xq);
  }

  _gemvQuantized(proj, outPtr) {
    const w = this.weights;
    if (this.config.quant === "q4") {
      this.exports.q4_q8_gemv(
        proj.m,
        proj.nb,
        proj.w_q,
        proj.w_scale,
        w.xq,
        w.xs,
        outPtr
      );
    } else {
      this.exports.q8_q8_gemv(
        proj.m,
        proj.nb,
        proj.w_q,
        proj.w_scale,
        w.xq,
        w.xs,
        outPtr
      );
    }
  }

  _gemvGen1(proj, xPtr, outPtr) {
    if (this.config.quant === "q4") {
      this.exports.q4_gemv(proj.m, proj.nb, proj.w_q, proj.w_scale, xPtr, outPtr);
    } else {
      this.exports.q8_gemv(proj.m, proj.nb, proj.w_q, proj.w_scale, xPtr, outPtr);
    }
  }

  forwardToken(tokenId, pos) {
    const cfg = this.config;
    const w = this.weights;
    const ex = this.exports;
    const f32 = new Float32Array(this.memory.buffer);
    const dim = cfg.dim;
    const hd = cfg.head_dim;
    const hd2 = hd >> 1;
    const seq = pos + 1;
    const invDim = 1.0 / dim;
    const invSqrtD = 1.0 / Math.sqrt(hd);
    const nbDim = dim >> 5;
    const nbHid = cfg.hidden_dim >> 5;

    const embOff = (w.tok_emb >> 2) + tokenId * dim;
    f32.copyWithin(w.x >> 2, embOff, embOff + dim);

    const cosPtr = w.cos + pos * hd2 * 4;
    const sinPtr = w.sin + pos * hd2 * 4;

    for (let li = 0; li < cfg.n_layers; li++) {
      const ly = w.layers[li];
      ex.rmsnorm(dim, w.x, ly.attn_norm, invDim, cfg.rms_eps, w.xn, w.rmsScale);
      if (this.useGen2) {
        // Quantize xn ONCE, reuse across Q, K, V projections!
        this._quantAct(w.xn, nbDim);
        this._gemvQuantized(ly.wq, w.q);
        this._gemvQuantized(ly.wk, w.k);
        this._gemvQuantized(ly.wv, w.v);
      } else {
        this._gemvGen1(ly.wq, w.xn, w.q);
        this._gemvGen1(ly.wk, w.xn, w.k);
        this._gemvGen1(ly.wv, w.xn, w.v);
      }

      ex.apply_rope(hd2, cfg.n_heads, w.q, cosPtr, sinPtr, w.qRot);
      ex.apply_rope(hd2, cfg.n_kv_heads, w.k, cosPtr, sinPtr, w.kRot);

      const kCacheOff = w.kCaches[li] >> 2;
      const vCacheOff = w.vCaches[li] >> 2;
      const kRotOff = w.kRot >> 2;
      const vOff = w.v >> 2;
      const kSliceOff = w.kSlice >> 2;
      const vSliceOff = w.vSlice >> 2;
      for (let h = 0; h < cfg.n_kv_heads; h++) {
        const dstPos = (h * cfg.max_seq_len + pos) * hd;
        f32.copyWithin(kCacheOff + dstPos, kRotOff + h * hd, kRotOff + (h + 1) * hd);
        f32.copyWithin(vCacheOff + dstPos, vOff + h * hd, vOff + (h + 1) * hd);
        const srcBase = kCacheOff + h * cfg.max_seq_len * hd;
        const vSrcBase = vCacheOff + h * cfg.max_seq_len * hd;
        f32.copyWithin(kSliceOff + h * seq * hd, srcBase, srcBase + seq * hd);
        f32.copyWithin(vSliceOff + h * seq * hd, vSrcBase, vSrcBase + seq * hd);
      }

      ex.gqa_decode_attention(
        hd,
        cfg.n_kv_heads,
        seq,
        w.qRot,
        w.kSlice,
        w.vSlice,
        invSqrtD,
        w.attnOut
      );
      if (this.useGen2) {
        this._quantAct(w.attnOut, nbDim);
        this._gemvQuantized(ly.wo, w.projOut);
      } else {
        this._gemvGen1(ly.wo, w.attnOut, w.projOut);
      }
      ex.residual_add(dim, w.x, w.projOut, w.x);

      ex.rmsnorm(dim, w.x, ly.ffn_norm, invDim, cfg.rms_eps, w.xn, w.rmsScale);
      if (this.useGen2) {
        // Quantize xn ONCE, reuse across Gate and Up projections!
        this._quantAct(w.xn, nbDim);
        this._gemvQuantized(ly.w_gate, w.gate);
        this._gemvQuantized(ly.w_up, w.up);
      } else {
        this._gemvGen1(ly.w_gate, w.xn, w.gate);
        this._gemvGen1(ly.w_up, w.xn, w.up);
      }
      ex.swiglu_mul(cfg.hidden_dim, w.gate, w.up, w.ffn);
      if (this.useGen2) {
        this._quantAct(w.ffn, nbHid);
        this._gemvQuantized(ly.w_down, w.projOut);
      } else {
        this._gemvGen1(ly.w_down, w.ffn, w.projOut);
      }
      ex.residual_add(dim, w.x, w.projOut, w.x);
    }

    ex.rmsnorm(dim, w.x, w.final_norm, invDim, cfg.rms_eps, w.xn, w.rmsScale);
    if (this.useGen2) {
      this._quantAct(w.xn, nbDim);
      this._gemvQuantized(w.lm_head, w.logits);
    } else {
      this._gemvGen1(w.lm_head, w.xn, w.logits);
    }
    return new Float32Array(this.memory.buffer, w.logits, cfg.vocab_size).slice();
  }
}

export function instantiateEngineSync(wasmModule, weightsBuffer, manifest) {
  const instance = new WebAssembly.Instance(wasmModule, {});
  const engine = new EdgeLLMEngine(instance, manifest.config);
  engine.loadFromBinary(weightsBuffer, manifest);
  return engine;
}

export async function createEngine(weightsBuffer, manifest, wasmSource) {
  if (wasmSource instanceof WebAssembly.Module) {
    return instantiateEngineSync(wasmSource, weightsBuffer, manifest);
  }
  const res = await WebAssembly.instantiate(wasmSource, {});
  const engine = new EdgeLLMEngine(res.instance, manifest.config);
  engine.loadFromBinary(weightsBuffer, manifest);
  return engine;
}

export function createEdgeLLMWorker(wasmSource, meta = {}) {
  let cachedEngine = null;
  return {
    async fetch(request, env = {}, ctx = {}) {
      const url = new URL(request.url);
      if (request.method === "GET" && url.pathname === "/health") {
        return Response.json({
          status: "ok",
          engine: "loopty-wasm-edge-llm",
          wasmBytes: meta.wasmBytes ?? 0,
          simd128: meta.simd128 ?? true,
          simdOpcodeCount: meta.simdOpcodeCount ?? 0,
          dotI16x8Count: meta.dotI16x8Count ?? 0,
          kernels: meta.kernels ?? [],
          cfWorkerMemoryLimitMB: 128,
        });
      }
      if (request.method === "POST" && url.pathname === "/forward") {
        const body = await request.json();
        const tokens = body.tokens || [1, 2, 3];
        if (!cachedEngine && env && env.WEIGHTS_BIN && env.MANIFEST) {
          const src = (env && env.WASM_MODULE) || wasmSource;
          cachedEngine = await createEngine(env.WEIGHTS_BIN, env.MANIFEST, src);
        }
        if (!cachedEngine) {
          return Response.json(
            { error: "Model weights not bound in env (bind R2/KV)" },
            { status: 503 }
          );
        }
        const t0 = performance.now();
        let logits = null;
        for (let i = 0; i < tokens.length; i++) {
          logits = cachedEngine.forwardToken(tokens[i], i);
        }
        const elapsedMs = performance.now() - t0;
        let topToken = 0;
        let topVal = -Infinity;
        for (let i = 0; i < logits.length; i++) {
          if (logits[i] > topVal) {
            topVal = logits[i];
            topToken = i;
          }
        }
        return Response.json({
          tokensProcessed: tokens.length,
          nextToken: topToken,
          topLogit: topVal,
          elapsedMs,
          memoryBytes: cachedEngine.memory.buffer.byteLength,
        });
      }
      return Response.json({
        service: "loopty-wasm-edge-llm",
        wasmBytes: meta.wasmBytes ?? 0,
        simdOpcodeCount: meta.simdOpcodeCount ?? 0,
        endpoints: ["GET /health", "POST /forward"],
      });
    },
  };
}
"""


def serialize_model_weights(model: dict[str, Any]) -> tuple[bytes, dict[str, Any]]:
    """Pack model weights into a single flat binary buffer + JSON manifest."""
    chunks: list[bytes] = []
    offset = 0

    def add(arr: np.ndarray) -> dict[str, int]:
        nonlocal offset
        raw = np.ascontiguousarray(arr).tobytes(order="C")
        entry = {"offset": offset, "nbytes": len(raw)}
        chunks.append(raw)
        offset += len(raw)
        return entry

    def add_proj(proj: dict[str, np.ndarray]) -> dict[str, Any]:
        return {
            "w_q": add(proj["w_q"]),
            "w_scale": add(proj["w_scale"]),
            "m": int(proj["w_scale"].shape[0]),
            "nb": int(proj["w_scale"].shape[1]),
        }

    cfg: ModelConfig = model["config"]
    manifest: dict[str, Any] = {
        "config": {
            "name": cfg.name,
            "dim": cfg.dim,
            "hidden_dim": cfg.hidden_dim,
            "n_layers": cfg.n_layers,
            "n_heads": cfg.n_heads,
            "n_kv_heads": cfg.n_kv_heads,
            "head_dim": cfg.head_dim,
            "kv_dim": cfg.kv_dim,
            "vocab_size": cfg.vocab_size,
            "max_seq_len": cfg.max_seq_len,
            "rms_eps": cfg.rms_eps,
            "quant": cfg.quant,
        },
        "tok_emb": add(model["tok_emb"]),
        "final_norm": add(model["final_norm"]),
        "lm_head": add_proj(model["lm_head"]),
        "cos": add(model["cos"]),
        "sin": add(model["sin"]),
        "layers": [
            {
                "attn_norm": add(ly["attn_norm"]),
                "ffn_norm": add(ly["ffn_norm"]),
                "wq": add_proj(ly["wq"]),
                "wk": add_proj(ly["wk"]),
                "wv": add_proj(ly["wv"]),
                "wo": add_proj(ly["wo"]),
                "w_gate": add_proj(ly["w_gate"]),
                "w_up": add_proj(ly["w_up"]),
                "w_down": add_proj(ly["w_down"]),
            }
            for ly in model["layers"]
        ],
    }
    return b"".join(chunks), manifest


def forward_wasm_v8(
    mod: WasmModule,
    model: dict[str, Any],
    token_ids: list[int],
    *,
    use_gen2: bool = True,
) -> tuple[np.ndarray, float]:
    """Execute full multi-layer Transformer decoding LIVE inside V8 (Node.js)."""
    node_bin = shutil.which("node") or shutil.which("bun")
    if node_bin is None:
        raise RuntimeError("node or bun is required for live V8 execution")
    weights_bin, manifest = serialize_model_weights(model)
    with tempfile.TemporaryDirectory(prefix="loopty_edge_llm_") as tmpdir:
        tmp = Path(tmpdir)
        wasm_path = tmp / "edge_llm.wasm"
        engine_path = tmp / "engine.mjs"
        weights_path = tmp / "weights.bin"
        manifest_path = tmp / "manifest.json"
        out_path = tmp / "logits.bin"
        driver_path = tmp / "driver.mjs"

        wasm_path.write_bytes(mod.wasm_bytes)
        engine_path.write_text(_build_engine_js())
        weights_path.write_bytes(weights_bin)
        manifest_path.write_text(json.dumps(manifest))
        use_gen2_js = "true" if use_gen2 else "false"
        driver_path.write_text(
            f"""\
import {{ readFileSync, writeFileSync }} from "node:fs";
import {{ EdgeLLMEngine }} from "./engine.mjs";

const wasmBytes = readFileSync({str(wasm_path)!r});
const weightsBin = readFileSync({str(weights_path)!r});
const manifest = JSON.parse(readFileSync({str(manifest_path)!r}, "utf8"));
const tokens = {json.dumps(token_ids)};

const {{ instance }} = await WebAssembly.instantiate(wasmBytes, {{}});
const opts = {{ useGen2: {use_gen2_js} }};
const engine = new EdgeLLMEngine(instance, manifest.config, opts);
engine.loadFromBinary(weightsBin, manifest);

const t0 = performance.now();
let logits = null;
for (let pos = 0; pos < tokens.length; pos++) {{
  logits = engine.forwardToken(tokens[pos], pos);
}}
const elapsedMs = performance.now() - t0;
writeFileSync({str(out_path)!r}, Buffer.from(logits.buffer));
console.log(JSON.stringify({{ elapsedMs, memBytes: engine.memory.buffer.byteLength }}));
"""
        )
        proc = subprocess.run(
            [node_bin, str(driver_path)], capture_output=True, text=True
        )
        if proc.returncode != 0:
            raise RuntimeError(f"V8 Edge-LLM execution failed:\n{proc.stderr}")
        stats = json.loads(proc.stdout.strip())
        logits = np.frombuffer(out_path.read_bytes(), dtype=np.float32).copy()
        return logits, float(stats["elapsedMs"])


def export_cloudflare_worker(
    out_dir: str | Path,
    mod: WasmModule,
    model: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Export a Cloudflare ``workerd`` ``CompiledWasm`` Worker bundle."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    saved = mod.save(target, name="edge_llm")
    engine_path = target / "engine.mjs"
    engine_path.write_text(_build_engine_js())

    meta = {
        "wasmBytes": mod.size_bytes,
        "simd128": mod.simd128,
        "simdOpcodeCount": mod.simd_opcode_count,
        "dotI16x8Count": mod.simd_opcode_breakdown.get("i32x4.dot_i16x8_s", 0),
        "kernels": sorted(mod.exports),
    }
    worker_path = target / "worker.js"
    worker_path.write_text(
        f"""\
// Ready-to-deploy Cloudflare Worker (workerd CompiledWasm)
// Loopty Wasm SIMD128 Edge-LLM ({mod.size_bytes} B, {mod.simd_opcode_count} v128 ops)

import wasmModule from "./edge_llm.wasm";
import {{ createEdgeLLMWorker }} from "./engine.mjs";

export default createEdgeLLMWorker(wasmModule, {json.dumps(meta)});
"""
    )

    wrangler_path = target / "wrangler.toml"
    wrangler_path.write_text(
        """\
name = "loopty-wasm-edge-llm"
main = "worker.js"
compatibility_date = "2025-01-01"

[[rules]]
type = "CompiledWasm"
globs = ["**/*.wasm"]
fallthrough = true

[observability]
enabled = true
"""
    )

    out_paths = {
        "wasm": saved["wasm"],
        "mjs": saved["mjs"],
        "engine": engine_path,
        "worker": worker_path,
        "wrangler": wrangler_path,
    }
    if model is not None:
        wbin, manifest = serialize_model_weights(model)
        (target / "demo_weights.bin").write_bytes(wbin)
        (target / "demo_manifest.json").write_text(json.dumps(manifest))
        out_paths["weights"] = target / "demo_weights.bin"
        out_paths["manifest"] = target / "demo_manifest.json"
    return out_paths


# }}}


# {{{ 5. Formal verification summary & real-dimension V8 SIMD128 benchmarks


def verification_summary() -> dict[str, int]:
    """Count lanky/Loopty obligation statuses across all 10 kernels & schedules."""
    counts: Counter[str] = Counter()
    for fn in ALL_KERNELS:
        for fact in facts_for(fn.term):
            counts[str(fact.status.value).upper()] += 1
    for sched in ALL_SCHEDULES:
        for fact in sched.facts():
            counts[str(fact.status.value).upper()] += 1
    return dict(counts)


def benchmark_model_layer(
    mod_simd: WasmModule,
    mod_scalar: WasmModule,
    cfg: ModelConfig,
    *,
    seq_len: int = 64,
    warmup: int = 10,
    iters: int = 100,
    use_gen2: bool = True,
) -> dict[str, Any]:
    """Measure live V8 SIMD128 vs scalar latency for one full Transformer layer."""
    rng = np.random.default_rng(123)
    dim = cfg.dim
    hidden = cfg.hidden_dim
    n_heads = cfg.n_heads
    n_kv = cfg.n_kv_heads
    hd = cfg.head_dim
    nb_dim = dim // QBLOCK
    nb_hid = hidden // QBLOCK

    x = rng.standard_normal(dim).astype(np.float32)
    w_norm = np.ones(dim, dtype=np.float32)
    x_blk = x.reshape(nb_dim, QBLOCK)
    h_blk = rng.standard_normal((nb_hid, QBLOCK)).astype(np.float32)
    xq_d, xs_d = quantize_vec_q8_0(x)
    xq_h, xs_h = quantize_vec_q8_0(h_blk.reshape(-1))

    def bench_proj(
        m: int, nb: int, x_in: np.ndarray, xq: np.ndarray, xs: np.ndarray
    ) -> tuple[float, float]:
        w_sc = (rng.standard_normal((m, nb)) * 0.02).astype(np.float32)
        if cfg.quant == "q4":
            wq = rng.integers(0, 256, size=(m, nb, Q4_BYTES), dtype=np.uint8)
            kname = "q4_q8_gemv" if use_gen2 else "q4_gemv"
            kw = (
                {"w_q4": wq, "w_scale": w_sc, "x_q": xq, "x_scale": xs}
                if use_gen2
                else {"w_q4": wq, "w_scale": w_sc, "x": x_in}
            )
        else:
            wq = rng.integers(-127, 128, size=(m, nb, QBLOCK), dtype=np.int8)
            kname = "q8_q8_gemv" if use_gen2 else "q8_gemv"
            kw = (
                {"w_q": wq, "w_scale": w_sc, "x_q": xq, "x_scale": xs}
                if use_gen2
                else {"w_q": wq, "w_scale": w_sc, "x": x_in}
            )
        _, ms_s = mod_simd.benchmark(
            kname, warmup=warmup, iters=iters, out=np.zeros(m, dtype=np.float32), **kw
        )
        _, ms_0 = mod_scalar.benchmark(
            kname, warmup=warmup, iters=iters, out=np.zeros(m, dtype=np.float32), **kw
        )
        return ms_s, ms_0

    q_s, q_0 = bench_proj(dim, nb_dim, x_blk, xq_d, xs_d)
    kv_s, kv_0 = bench_proj(cfg.kv_dim, nb_dim, x_blk, xq_d, xs_d)
    gu_s, gu_0 = bench_proj(hidden, nb_dim, x_blk, xq_d, xs_d)
    dn_s, dn_0 = bench_proj(dim, nb_hid, h_blk, xq_h, xs_h)

    quant_s = quant_0 = 0.0
    if use_gen2:
        _, qd_s = mod_simd.benchmark(
            "quantize_q8_vec",
            warmup=warmup,
            iters=iters,
            x=x_blk,
            x_scale=np.zeros(nb_dim, dtype=np.float32),
            x_q=np.zeros((nb_dim, QBLOCK), dtype=np.int8),
        )
        _, qd_0 = mod_scalar.benchmark(
            "quantize_q8_vec",
            warmup=warmup,
            iters=iters,
            x=x_blk,
            x_scale=np.zeros(nb_dim, dtype=np.float32),
            x_q=np.zeros((nb_dim, QBLOCK), dtype=np.int8),
        )
        _, qh_s = mod_simd.benchmark(
            "quantize_q8_vec",
            warmup=warmup,
            iters=iters,
            x=h_blk,
            x_scale=np.zeros(nb_hid, dtype=np.float32),
            x_q=np.zeros((nb_hid, QBLOCK), dtype=np.int8),
        )
        _, qh_0 = mod_scalar.benchmark(
            "quantize_q8_vec",
            warmup=warmup,
            iters=iters,
            x=h_blk,
            x_scale=np.zeros(nb_hid, dtype=np.float32),
            x_q=np.zeros((nb_hid, QBLOCK), dtype=np.int8),
        )
        # 3 dim-quantizations (attn_in, attn_out, ffn_in) + 1 hidden-quantization
        quant_s = 3 * qd_s + qh_s
        quant_0 = 3 * qd_0 + qh_0

    _, rms_s = mod_simd.benchmark(
        "rmsnorm",
        warmup=warmup,
        iters=iters,
        x=x,
        weight=w_norm,
        inv_n=np.float32(1.0 / dim),
        eps=np.float32(cfg.rms_eps),
        out=np.zeros(dim, dtype=np.float32),
    )
    _, rms_0 = mod_scalar.benchmark(
        "rmsnorm",
        warmup=warmup,
        iters=iters,
        x=x,
        weight=w_norm,
        inv_n=np.float32(1.0 / dim),
        eps=np.float32(cfg.rms_eps),
        out=np.zeros(dim, dtype=np.float32),
    )

    gate_v = rng.standard_normal(hidden).astype(np.float32)
    up_v = rng.standard_normal(hidden).astype(np.float32)
    _, swi_s = mod_simd.benchmark(
        "swiglu_mul",
        warmup=warmup,
        iters=iters,
        gate=gate_v,
        up=up_v,
        out=np.zeros(hidden, dtype=np.float32),
    )
    _, swi_0 = mod_scalar.benchmark(
        "swiglu_mul",
        warmup=warmup,
        iters=iters,
        gate=gate_v,
        up=up_v,
        out=np.zeros(hidden, dtype=np.float32),
    )

    q_t = rng.standard_normal((n_heads, hd)).astype(np.float32) * 0.5
    kc = rng.standard_normal((n_kv, seq_len, hd)).astype(np.float32) * 0.5
    vc = rng.standard_normal((n_kv, seq_len, hd)).astype(np.float32) * 0.5
    _, att_s = mod_simd.benchmark(
        "gqa_decode_attention",
        warmup=warmup,
        iters=iters,
        q=q_t,
        k_cache=kc,
        v_cache=vc,
        inv_sqrt_d=np.float32(1.0 / np.sqrt(hd)),
        out=np.zeros((n_heads, hd), dtype=np.float32),
    )
    _, att_0 = mod_scalar.benchmark(
        "gqa_decode_attention",
        warmup=warmup,
        iters=iters,
        q=q_t,
        k_cache=kc,
        v_cache=vc,
        inv_sqrt_d=np.float32(1.0 / np.sqrt(hd)),
        out=np.zeros((n_heads, hd), dtype=np.float32),
    )

    layer_simd_ms = (
        2 * q_s + 2 * kv_s + 2 * gu_s + dn_s + 2 * rms_s + swi_s + att_s + quant_s
    )
    layer_scal_ms = (
        2 * q_0 + 2 * kv_0 + 2 * gu_0 + dn_0 + 2 * rms_0 + swi_0 + att_0 + quant_0
    )
    tok_simd_ms = layer_simd_ms * cfg.n_layers
    tok_scal_ms = layer_scal_ms * cfg.n_layers

    return {
        "model": cfg.name,
        "quant": cfg.quant.upper(),
        "mode": "gen2_i32x4_dot" if use_gen2 else "gen1_fp32_deq",
        "n_layers": cfg.n_layers,
        "seq_len": seq_len,
        "layer_simd_ms": layer_simd_ms,
        "layer_scalar_ms": layer_scal_ms,
        "speedup": layer_scal_ms / layer_simd_ms,
        "tok_per_sec_simd": 1000.0 / tok_simd_ms,
        "tok_per_sec_scalar": 1000.0 / tok_scal_ms,
        "gemv_gate_simd_ms": gu_s,
        "gemv_gate_scalar_ms": gu_0,
        "attn_simd_ms": att_s,
        "memory_mb": cfg.memory_budget_mb(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run fast smoke verification and fewer benchmark iterations.",
    )
    parser.add_argument(
        "--export-worker",
        type=Path,
        default=None,
        help="Export a Cloudflare workerd CompiledWasm Worker bundle to this dir.",
    )
    args = parser.parse_args()

    print("=" * 74)
    print("Loopty -> Standalone WebAssembly SIMD128 Gen-2 Edge-LLM Showcase")
    print("=" * 74)

    v_counts = verification_summary()
    refuted = v_counts.get("REFUTED", 0)
    print(f"\n[1] Lanky / Loopty formal verification across 10 kernels: {v_counts}")
    assert refuted == 0, f"Unexpected REFUTED obligations: {v_counts}"

    mod_simd = compile_edge_llm_wasm(simd128=True, fast_math=True, include_gen1=True)
    mod_gen2_only = compile_edge_llm_wasm(
        simd128=True, fast_math=True, include_gen1=False
    )
    mod_scalar = compile_edge_llm_wasm(simd128=False, fast_math=True, include_gen1=True)
    dot_ops = mod_gen2_only.simd_opcode_breakdown.get("i32x4.dot_i16x8_s", 0)
    top_ops = dict(list(mod_gen2_only.simd_opcode_breakdown.items())[:8])
    print("\n[2] Standalone .wasm binary (Gen-2 Transformer engine):")
    kb2 = mod_gen2_only.size_bytes / 1024
    print(
        f"    Gen-2 SIMD128: {mod_gen2_only.size_bytes:,} B ({kb2:.2f} KB) | "
        f"{mod_gen2_only.simd_opcode_count} v128 ops "
        f"(i32x4.dot_i16x8_s: {dot_ops}) | toolchain={mod_gen2_only.toolchain}"
    )
    print(
        f"    Scalar:        {mod_scalar.size_bytes:,} B "
        f"({mod_scalar.size_bytes / 1024:.2f} KB) | "
        f"{mod_scalar.simd_opcode_count} v128 ops"
    )
    print(f"    Top v128 opcodes: {top_ops}")

    model = init_random_model(LIVE_TEST_MODEL, seed=7)
    prompt_tokens = [3, 17, 42, 7]
    ref_logits = forward_numpy(model, prompt_tokens, quantize_act=True)
    wasm_logits, v8_ms = forward_wasm_v8(mod_simd, model, prompt_tokens, use_gen2=True)
    max_err = float(np.max(np.abs(wasm_logits - ref_logits)))
    top_ref = int(np.argmax(ref_logits))
    top_wasm = int(np.argmax(wasm_logits))
    print(
        f"\n[3] Live V8 WebAssembly Gen-2 2-layer Q4_0xQ8_0 decode "
        f"({len(prompt_tokens)} tokens):"
    )
    print(
        f"    max_abs_err vs NumPy = {max_err:.2e} | "
        f"argmax token: wasm={top_wasm} ref={top_ref} | V8 time={v8_ms:.2f} ms"
    )
    assert max_err < 1e-4, f"Parity error too high: {max_err}"
    assert top_wasm == top_ref

    warmup = 5 if args.quick else 15
    iters = 20 if args.quick else 120
    print("\n[4] Live V8 WebAssembly Gen-2 SIMD128 vs Scalar decode benchmarks:")
    for cfg in (SMOLLM2_135M, STORIES_15M):
        res = benchmark_model_layer(
            mod_simd,
            mod_scalar,
            cfg,
            seq_len=64,
            warmup=warmup,
            iters=iters,
            use_gen2=True,
        )
        mem = res["memory_mb"]
        print(
            f"    {res['model']} ({cfg.n_layers}L, dim={cfg.dim}, "
            f"hidden={cfg.hidden_dim}, {cfg.n_heads}Q/{cfg.n_kv_heads}KV):"
        )
        print(
            f"      Layer latency: SIMD128={res['layer_simd_ms']:.2f} ms vs "
            f"Scalar={res['layer_scalar_ms']:.2f} ms ({res['speedup']:.2f}x speedup)"
        )
        print(
            f"      Projected V8 decode (transformer stack): "
            f"{res['tok_per_sec_simd']:.1f} tok/s SIMD128 vs "
            f"{res['tok_per_sec_scalar']:.1f} tok/s Scalar"
        )
        print(
            f"      CF Worker 128 MB budget: weights={mem['weights_mb']:.1f} MB + "
            f"KV={mem['kv_cache_mb']:.1f} MB + act={mem['activations_mb']:.1f} MB = "
            f"{mem['total_mb']:.1f} MB ({mem['cf_worker_headroom_mb']:.1f} MB free)"
        )

    if args.export_worker is not None:
        paths = export_cloudflare_worker(
            args.export_worker, mod_gen2_only, model=model
        )
        print(f"\n[5] Exported Cloudflare Worker bundle to {args.export_worker}:")
        for label, p in paths.items():
            print(f"    {label:10s}: {p} ({p.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
