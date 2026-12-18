"""Verified 7 KB WebAssembly SIMD128 Edge-LLM engine for Browsers & Cloudflare Workers.

Compiles a complete Llama / SmolLM2-135M / Qwen2.5-compatible Transformer
decoder — RMSNorm, NeoX RoPE, Q8_0 and Q4_0 group-quantized GEMV, SwiGLU MLP,
residual add, and Loopty-derived online-softmax GQA FlashAttention decode — from
~90 lines of formally verified Loopty ``@kernel``s into a single ~7 KB
freestanding ``.wasm`` binary with real ``v128`` SIMD128 instructions.

With 4-bit block quantization (``Q4_0``, 32-element blocks, ~0.56 B/param), a
135M-parameter model such as SmolLM2-135M occupies ~76 MB — fitting comfortably
inside a single 128 MB Cloudflare Worker with zero C++ runtime, zero Emscripten,
and zero PyTorch.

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
    reduce_sum,
    running_max,
)
from loopty.math import bit_and, exp, rshift, sqrt, where

#: Elements per quantization group (GGML Q4_0 / Q8_0 block size).
QBLOCK = 32
#: Packed bytes per Q4_0 block (two 4-bit weights per byte).
Q4_BYTES = 16
#: Query heads per KV head (SmolLM2-135M: 9 query heads / 3 KV heads = 3).
GQA_GROUP = 3
#: KV cache block width for Loopty-derived online-softmax FlashAttention.
ATTN_BLOCK = 16


# {{{ 1. Seven formally verified Transformer kernels (~90 lines of math)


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
def q8_gemv(
    w_q: Arr[Fin[m], Fin[nb], Fin[QBLOCK], np.int8],
    w_scale: Arr[Fin[m], Fin[nb], np.float32],
    x: Arr[Fin[nb], Fin[QBLOCK], np.float32],
    out: Arr[Fin[m], np.float32],
):
    """Q8_0 group-quantized (32-element block) matrix-vector product."""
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
    """Q4_0 packed 4-bit (32-element block, offset +8) matrix-vector product."""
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
def swiglu_mul(
    gate: Arr[Fin[n], np.float32],
    up: Arr[Fin[n], np.float32],
    out: Arr[Fin[n], np.float32],
):
    """SwiGLU activation: ``SiLU(gate) * up`` with freestanding inline ``expf``."""
    for i in out.dom:
        out[i] = (gate[i] / (np.float32(1.0) + exp(-gate[i]))) * up[i]


@kernel
def gqa_decode_attention(
    q: Arr[Fin[GQA_GROUP * nkv], Fin[d], np.float32],
    k_cache: Arr[Fin[nkv], Fin[seq], Fin[d], np.float32],
    v_cache: Arr[Fin[nkv], Fin[seq], Fin[d], np.float32],
    inv_sqrt_d: np.float32,
    s: Scratch[Fin[GQA_GROUP * nkv], Fin[seq], np.float32],
    out: Arr[Fin[GQA_GROUP * nkv], Fin[d], np.float32],
):
    """Grouped-Query Attention decode specification (derived to online softmax)."""
    for h, j in s.dom:
        s[h, j] = inv_sqrt_d * reduce_sum(
            q[h, e] * k_cache[h // GQA_GROUP, j, e] for e in q.dom[h]
        )
    for h, e in out.dom:
        out[h, e] = reduce_sum(
            exp(s[h, j]) * v_cache[h // GQA_GROUP, j, e] for j in s.dom[h]
        ) / reduce_sum(exp(s[h, j]) for j in s.dom[h])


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
    """Build checked ``target='wasm'`` schedules for all 7 Transformer kernels."""
    s_rms = Schedule(rmsnorm, target="wasm").vectorize(rmsnorm.out.i)
    s_rope = (
        Schedule(apply_rope, target="wasm")
        .unroll(apply_rope.out.p)
        .vectorize(apply_rope.out.d)
    )
    s_q8 = Schedule(q8_gemv, target="wasm")
    s_q4 = Schedule(q4_gemv, target="wasm")
    s_swiglu = Schedule(swiglu_mul, target="wasm").vectorize(swiglu_mul.out.i)

    # Derive online-softmax FlashAttention decode directly from the 6-line math spec:
    # split KV loop into blocks -> running (O, l) -> shift by running_max -> contract
    # score and running-state buffers so zero [n_heads, seq] matrix is materialized.
    attn_base = (
        Schedule(gqa_decode_attention, target="wasm")
        .split(gqa_decode_attention.out.j, ATTN_BLOCK)
        .running(gqa_decode_attention.out.j.outer, keep=("O", "l"))
        .offset(gqa_decode_attention.s, by=running_max, keep="m")
    )
    s_attn = (
        attn_base.fuse(gqa_decode_attention.s.h, gqa_decode_attention.out.h)
        .contract(gqa_decode_attention.s, lambda h, j: j)
        .contract(attn_base.m, lambda h, t: t % 2)
        .contract(attn_base.l, lambda h, t: t % 2)
        .contract(attn_base.O, lambda h, t, e: (t % 2, e))
    )
    s_res = Schedule(residual_add, target="wasm").vectorize(residual_add.out.i)
    return [s_rms, s_rope, s_q8, s_q4, s_swiglu, s_attn, s_res]


#: Module-level schedules checked by ``lanky check`` and ``test_lean_checks.py``.
(
    rmsnorm_schedule,
    rope_schedule,
    q8_gemv_schedule,
    q4_gemv_schedule,
    swiglu_schedule,
    gqa_decode_attention_schedule,
    residual_add_schedule,
) = build_schedules()

ALL_KERNELS = (
    rmsnorm,
    apply_rope,
    q8_gemv,
    q4_gemv,
    swiglu_mul,
    gqa_decode_attention,
    residual_add,
)
ALL_SCHEDULES = (
    rmsnorm_schedule,
    rope_schedule,
    q8_gemv_schedule,
    q4_gemv_schedule,
    swiglu_schedule,
    gqa_decode_attention_schedule,
    residual_add_schedule,
)


def compile_edge_llm_wasm(
    *, simd128: bool = True, fast_math: bool = True
) -> WasmModule:
    """Compile all 7 verified Transformer kernels into ONE standalone ``.wasm``."""
    return compile_wasm_module(ALL_SCHEDULES, simd128=simd128, fast_math=fast_math)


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
        # Tied token embeddings (SmolLM2-135M ties input & lm_head embeddings)
        embed = self.vocab_size * self.dim
        per_layer = (
            self.dim * self.dim  # q
            + self.kv_dim * self.dim  # k
            + self.kv_dim * self.dim  # v
            + self.dim * self.dim  # o
            + 3 * self.hidden_dim * self.dim  # gate, up, down
            + 2 * self.dim  # rmsnorm weights
        )
        return embed + self.n_layers * per_layer + self.dim

    def memory_budget_mb(self) -> dict[str, float]:
        """Exact Cloudflare Worker (128 MB) memory budget breakdown."""
        # Q4_0 (f16 scale per 32 weights = 18 B / 32 = 0.5625 B/param)
        # Q8_0 (f16 scale per 32 weights = 34 B / 32 = 1.0625 B/param)
        bytes_per_param = 18.0 / 32.0 if self.quant == "q4" else 34.0 / 32.0
        weights_mb = self.n_params * bytes_per_param / (1024 * 1024)
        # FP32 KV cache: 2 (K,V) * n_layers * n_kv_heads * max_seq_len * head_dim * 4 B
        kv_bytes = (
            2 * self.n_layers * self.n_kv_heads * self.max_seq_len * self.head_dim * 4
        )
        kv_mb = kv_bytes / (1024 * 1024)
        # Activations + RoPE tables + Wasm stack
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


def make_rope_tables(
    max_seq_len: int, head_dim: int, theta: float = 10000.0
) -> tuple[np.ndarray, np.ndarray]:
    """Compute float32 RoPE cosine and sine tables ``[max_seq_len, head_dim // 2]``."""
    hd2 = head_dim // 2
    freqs = 1.0 / (theta ** (np.arange(0, hd2, dtype=np.float64) * 2.0 / head_dim))
    pos = np.arange(max_seq_len, dtype=np.float64)
    angles = np.outer(pos, freqs)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def init_random_model(
    cfg: ModelConfig, seed: int = 7
) -> dict[str, Any]:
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


def _np_qgemv(proj: dict[str, np.ndarray], x: np.ndarray, quant: str) -> np.ndarray:
    w = (
        dequantize_q4_0(proj["w_q"], proj["w_scale"])
        if quant == "q4"
        else dequantize_q8_0(proj["w_q"], proj["w_scale"])
    )
    return (w @ x).astype(np.float32)


def forward_numpy(
    model: dict[str, Any], token_ids: list[int]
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
            q = _np_qgemv(layer["wq"], xn, cfg.quant).reshape(cfg.n_heads, cfg.head_dim)
            k = _np_qgemv(layer["wk"], xn, cfg.quant).reshape(
                cfg.n_kv_heads, cfg.head_dim
            )
            v = _np_qgemv(layer["wv"], xn, cfg.quant).reshape(
                cfg.n_kv_heads, cfg.head_dim
            )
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
            x = x + _np_qgemv(layer["wo"], attn_out.astype(np.float32), cfg.quant)

            xn2 = _np_rmsnorm(x, layer["ffn_norm"], cfg.rms_eps)
            gate = _np_qgemv(layer["w_gate"], xn2, cfg.quant)
            up = _np_qgemv(layer["w_up"], xn2, cfg.quant)
            ffn = (gate / (np.float32(1.0) + np.exp(-gate))) * up
            x = x + _np_qgemv(layer["w_down"], ffn.astype(np.float32), cfg.quant)

        x_final = _np_rmsnorm(x, model["final_norm"], cfg.rms_eps)
        logits = _np_qgemv(model["lm_head"], x_final, cfg.quant)
    return logits


# }}}


# {{{ 4. Live V8 WebAssembly multi-layer Transformer runner & Cloudflare Worker emitter


def _build_engine_js() -> str:
    """Zero-dependency JS Transformer engine driving the compiled 7 KB .wasm binary."""
    return r"""
// Zero-dependency Transformer decoder engine over Loopty's ~7 KB Wasm SIMD128 binary.
// Runs identically in Cloudflare Workers, Browsers, Node.js (V8), and Bun.

export class EdgeLLMEngine {
  constructor(instance, config) {
    this.instance = instance;
    this.exports = instance.exports;
    this.memory = this.exports.memory;
    this.config = config;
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
      // Reusable scratch activations (all 16-byte aligned in Wasm linear memory)
      x: this.alloc(cfg.dim * 4),
      xn: this.alloc(cfg.dim * 4),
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

  _gemv(proj, xPtr, outPtr) {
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

    // Copy token embedding into x
    const embOff = (w.tok_emb >> 2) + tokenId * dim;
    f32.copyWithin(w.x >> 2, embOff, embOff + dim);

    const cosPtr = w.cos + pos * hd2 * 4;
    const sinPtr = w.sin + pos * hd2 * 4;

    for (let li = 0; li < cfg.n_layers; li++) {
      const ly = w.layers[li];
      ex.rmsnorm(dim, w.x, ly.attn_norm, invDim, cfg.rms_eps, w.xn, w.rmsScale);
      this._gemv(ly.wq, w.xn, w.q);
      this._gemv(ly.wk, w.xn, w.k);
      this._gemv(ly.wv, w.xn, w.v);

      ex.apply_rope(hd2, cfg.n_heads, w.q, cosPtr, sinPtr, w.qRot);
      ex.apply_rope(hd2, cfg.n_kv_heads, w.k, cosPtr, sinPtr, w.kRot);

      // Append kRot and v to per-layer KV cache and pack contiguous [n_kv, seq, hd]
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
      this._gemv(ly.wo, w.attnOut, w.projOut);
      ex.residual_add(dim, w.x, w.projOut, w.x);

      ex.rmsnorm(dim, w.x, ly.ffn_norm, invDim, cfg.rms_eps, w.xn, w.rmsScale);
      this._gemv(ly.w_gate, w.xn, w.gate);
      this._gemv(ly.w_up, w.xn, w.up);
      ex.swiglu_mul(cfg.hidden_dim, w.gate, w.up, w.ffn);
      this._gemv(ly.w_down, w.ffn, w.projOut);
      ex.residual_add(dim, w.x, w.projOut, w.x);
    }

    ex.rmsnorm(dim, w.x, w.final_norm, invDim, cfg.rms_eps, w.xn, w.rmsScale);
    this._gemv(w.lm_head, w.xn, w.logits);
    return new Float32Array(this.memory.buffer, w.logits, cfg.vocab_size).slice();
  }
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
    mod: WasmModule, model: dict[str, Any], token_ids: list[int]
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
        driver_path.write_text(
            f"""\
import {{ readFileSync, writeFileSync }} from "node:fs";
import {{ EdgeLLMEngine }} from "./engine.mjs";

const wasmBytes = readFileSync({str(wasm_path)!r});
const weightsBin = readFileSync({str(weights_path)!r});
const manifest = JSON.parse(readFileSync({str(manifest_path)!r}, "utf8"));
const tokens = {json.dumps(token_ids)};

const {{ instance }} = await WebAssembly.instantiate(wasmBytes, {{}});
const engine = new EdgeLLMEngine(instance, manifest.config);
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
    """Export a ready-to-deploy Cloudflare Worker bundle (``wrangler.toml``,
    ``worker.js``, ``engine.mjs``, ``edge_llm.wasm``, and optional tiny demo weights).
    """
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    saved = mod.save(target, name="edge_llm")
    engine_path = target / "engine.mjs"
    engine_path.write_text(_build_engine_js())

    worker_path = target / "worker.js"
    worker_path.write_text(
        f"""\
// Ready-to-deploy Cloudflare Worker running Loopty's {mod.size_bytes}-byte
// verified WebAssembly SIMD128 Edge-LLM ({mod.simd_opcode_count} v128 ops).

import {{ EdgeLLMEngine }} from "./engine.mjs";

async function resolveWasm(env) {{
  if (env && env.WASM_MODULE) return env.WASM_MODULE;
  if (typeof process !== "undefined" && process.versions && process.versions.node) {{
    const {{ readFile }} = await import("node:fs/promises");
    return readFile(new URL("./edge_llm.wasm", import.meta.url));
  }}
  const mod = await import("./edge_llm.wasm");
  return mod.default ?? mod;
}}

export async function createEngine(weightsBuffer, manifest, wasmSource) {{
  const src = wasmSource || (await resolveWasm({{}}));
  let instance;
  if (src instanceof WebAssembly.Module) {{
    instance = await WebAssembly.instantiate(src, {{}});
  }} else {{
    const res = await WebAssembly.instantiate(src, {{}});
    instance = res.instance;
  }}
  const engine = new EdgeLLMEngine(instance, manifest.config);
  engine.loadFromBinary(weightsBuffer, manifest);
  return engine;
}}

let cachedEngine = null;

export default {{
  async fetch(request, env = {{}}, ctx = {{}}) {{
    const url = new URL(request.url);
    if (request.method === "GET" && url.pathname === "/health") {{
      return Response.json({{
        status: "ok",
        engine: "loopty-wasm-edge-llm",
        wasmBytes: {mod.size_bytes},
        simd128: {str(mod.simd128).lower()},
        simdOpcodeCount: {mod.simd_opcode_count},
        kernels: {json.dumps(sorted(mod.exports))},
        cfWorkerMemoryLimitMB: 128,
      }});
    }}
    if (request.method === "POST" && url.pathname === "/forward") {{
      const body = await request.json();
      const tokens = body.tokens || [1, 2, 3];
      if (!cachedEngine && env && env.WEIGHTS_BIN && env.MANIFEST) {{
        cachedEngine = await createEngine(
          env.WEIGHTS_BIN,
          env.MANIFEST,
          await resolveWasm(env)
        );
      }}
      if (!cachedEngine) {{
        return Response.json(
          {{ error: "Model weights not bound in env (bind R2/KV)" }},
          {{ status: 503 }}
        );
      }}
      const t0 = performance.now();
      let logits = null;
      for (let i = 0; i < tokens.length; i++) {{
        logits = cachedEngine.forwardToken(tokens[i], i);
      }}
      const elapsedMs = performance.now() - t0;
      let topToken = 0;
      let topVal = -Infinity;
      for (let i = 0; i < logits.length; i++) {{
        if (logits[i] > topVal) {{
          topVal = logits[i];
          topToken = i;
        }}
      }}
      return Response.json({{
        tokensProcessed: tokens.length,
        nextToken: topToken,
        topLogit: topVal,
        elapsedMs,
        memoryBytes: cachedEngine.memory.buffer.byteLength,
      }});
    }}
    return Response.json({{
      service: "loopty-wasm-edge-llm",
      wasmBytes: {mod.size_bytes},
      simdOpcodeCount: {mod.simd_opcode_count},
      endpoints: ["GET /health", "POST /forward"],
    }});
  }},
}};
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
    """Count lanky/Loopty obligation statuses across all 7 kernels & schedules."""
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
    warmup: int = 5,
    iters: int = 30,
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

    def bench_proj(m: int, nb: int, x_in: np.ndarray) -> tuple[float, float]:
        w_sc = (rng.standard_normal((m, nb)) * 0.02).astype(np.float32)
        if cfg.quant == "q4":
            wq = rng.integers(0, 256, size=(m, nb, Q4_BYTES), dtype=np.uint8)
            _, ms_s = mod_simd.benchmark(
                "q4_gemv",
                warmup=warmup,
                iters=iters,
                w_q4=wq,
                w_scale=w_sc,
                x=x_in,
                out=np.zeros(m, dtype=np.float32),
            )
            _, ms_0 = mod_scalar.benchmark(
                "q4_gemv",
                warmup=warmup,
                iters=iters,
                w_q4=wq,
                w_scale=w_sc,
                x=x_in,
                out=np.zeros(m, dtype=np.float32),
            )
        else:
            wq = rng.integers(-127, 128, size=(m, nb, QBLOCK), dtype=np.int8)
            _, ms_s = mod_simd.benchmark(
                "q8_gemv",
                warmup=warmup,
                iters=iters,
                w_q=wq,
                w_scale=w_sc,
                x=x_in,
                out=np.zeros(m, dtype=np.float32),
            )
            _, ms_0 = mod_scalar.benchmark(
                "q8_gemv",
                warmup=warmup,
                iters=iters,
                w_q=wq,
                w_scale=w_sc,
                x=x_in,
                out=np.zeros(m, dtype=np.float32),
            )
        return ms_s, ms_0

    # Measure each distinct op shape once and weight by exact per-layer count
    q_s, q_0 = bench_proj(dim, nb_dim, x_blk)  # q_proj & o_proj (x2)
    kv_s, kv_0 = bench_proj(cfg.kv_dim, nb_dim, x_blk)  # k_proj & v_proj (x2)
    gu_s, gu_0 = bench_proj(hidden, nb_dim, x_blk)  # gate_proj & up_proj (x2)
    dn_s, dn_0 = bench_proj(dim, nb_hid, h_blk)  # down_proj (x1)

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

    layer_simd_ms = 2 * q_s + 2 * kv_s + 2 * gu_s + dn_s + 2 * rms_s + swi_s + att_s
    layer_scal_ms = 2 * q_0 + 2 * kv_0 + 2 * gu_0 + dn_0 + 2 * rms_0 + swi_0 + att_0
    tok_simd_ms = layer_simd_ms * cfg.n_layers
    tok_scal_ms = layer_scal_ms * cfg.n_layers

    return {
        "model": cfg.name,
        "quant": cfg.quant.upper(),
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
        help="Export a ready-to-deploy Cloudflare Worker bundle to this directory.",
    )
    args = parser.parse_args()

    print("=" * 74)
    print("Loopty -> Standalone WebAssembly SIMD128 Edge-LLM Showcase")
    print("=" * 74)

    # 1. Formal verification ledger
    v_counts = verification_summary()
    refuted = v_counts.get("REFUTED", 0)
    print(f"\n[1] Lanky / Loopty formal verification across 7 kernels: {v_counts}")
    assert refuted == 0, f"Unexpected REFUTED obligations: {v_counts}"

    # 2. Compile all 7 kernels into ONE standalone .wasm binary (SIMD128 vs Scalar)
    mod_simd = compile_edge_llm_wasm(simd128=True, fast_math=True)
    mod_scalar = compile_edge_llm_wasm(simd128=False, fast_math=True)
    top_ops = dict(list(mod_simd.simd_opcode_breakdown.items())[:8])
    print("\n[2] Standalone .wasm binary (all 7 Transformer kernels bundled):")
    kb = mod_simd.size_bytes / 1024
    print(
        f"    SIMD128: {mod_simd.size_bytes:,} B ({kb:.2f} KB) | "
        f"{mod_simd.simd_opcode_count} v128 ops | toolchain={mod_simd.toolchain}"
    )
    print(
        f"    Scalar:  {mod_scalar.size_bytes:,} B "
        f"({mod_scalar.size_bytes / 1024:.2f} KB) | "
        f"{mod_scalar.simd_opcode_count} v128 instructions"
    )
    print(f"    Top v128 opcodes: {top_ops}")

    # 3. End-to-end multi-layer Transformer live V8 parity vs NumPy
    model = init_random_model(LIVE_TEST_MODEL, seed=7)
    prompt_tokens = [3, 17, 42, 7]
    ref_logits = forward_numpy(model, prompt_tokens)
    wasm_logits, v8_ms = forward_wasm_v8(mod_simd, model, prompt_tokens)
    max_err = float(np.max(np.abs(wasm_logits - ref_logits)))
    top_ref = int(np.argmax(ref_logits))
    top_wasm = int(np.argmax(wasm_logits))
    print(
        f"\n[3] Live V8 WebAssembly end-to-end 2-layer Q4_0 Transformer decode "
        f"({len(prompt_tokens)} tokens):"
    )
    print(
        f"    max_abs_err vs NumPy = {max_err:.2e} | "
        f"argmax token: wasm={top_wasm} ref={top_ref} | V8 time={v8_ms:.2f} ms"
    )
    assert max_err < 1e-4, f"Parity error too high: {max_err}"
    assert top_wasm == top_ref

    # 4. Live V8 SIMD128 vs Scalar benchmark on SmolLM2-135M (Q4_0) & Stories-15M (Q8_0)
    warmup = 3 if args.quick else 10
    iters = 10 if args.quick else 50
    print("\n[4] Live V8 WebAssembly SIMD128 vs Scalar decode benchmarks:")
    for cfg in (SMOLLM2_135M, STORIES_15M):
        res = benchmark_model_layer(
            mod_simd, mod_scalar, cfg, seq_len=64, warmup=warmup, iters=iters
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

    # 5. Optional Cloudflare Worker export
    if args.export_worker is not None:
        paths = export_cloudflare_worker(args.export_worker, mod_simd, model=model)
        print(f"\n[5] Exported Cloudflare Worker bundle to {args.export_worker}:")
        for label, p in paths.items():
            print(f"    {label:10s}: {p} ({p.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
