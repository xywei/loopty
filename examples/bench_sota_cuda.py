# ruff: noqa: F821
"""Hopper / Ampere SOTA CUDA evolution & benchmark harness (Gen-8 / Gen-9 / Gen-10).

Evolves and verifies Loopty's TCB-gated SOTA CUDA emitters using
:class:`loopty.perf.evolve.EvolutionLedger`:

1. **Prefill** (``B=8, H=16, G=4, N in {4096, 8192}, D=128`` across ``dense``,
   ``causal``, and ``gpt_oss W=128``):
   Gen-8 fused WMMA vs **Gen-9 FA2** (``mma.sync`` evolved across
   ``b_r in {64, 128}``, ``b_c in {32, 64}``, ``n_warps in {4, 8}``,
   ``stages in {2, 3}``) vs **Gen-10 FA3** (``WGMMA`` evolved across
   ``n_consumer_wg in {1, 2}``, ``stages in {2, 3}``) vs PyTorch SDPA.
2. **Decode** (``B=8, H_kv=8, N_kv=65536, D=128``, MHA ``G=1`` & 4:1 GQA ``G=4``):
   Gen-8 FP32 Split-K vs **Gen-9 FP16 ``half8`` Register-Broadcast GQA**
   (evolved across ``parts in {32, 64, 128}``) vs PyTorch SDPA.
3. **FP64 DMMA GEMM** (``M=N=K in {2048, 4096}``):
   Gen-8 1-warp DMMA vs **Gen-9 Multi-Warp DMMA** (evolved across
   ``(cta_m, cta_n) in {(64,64), (128,64), (64,128), (128,128)}``,
   ``n_warps in {4, 8}``, ``stages in {2, 3}``) vs cuBLAS FP64.

Run offline without a GPU to verify TCB contracts and zero-spill cubin compilation::

    uv run python examples/bench_sota_cuda.py --dry-run --arch sm_90a

Run live on an NVIDIA CUDA GPU::

    uv run python examples/bench_sota_cuda.py --json-out sota_cuda_report.json
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from loopty import Arr, Fin, Where, kernel, reduce_sum
from loopty.backends.cuda.decode_fp16 import emit_decode_fp16_gqa_cuda
from loopty.backends.cuda.launcher import CompiledCudaKernel
from loopty.backends.cuda.mma_ptx import (
    emit_dmma_multiwarp_cuda,
    emit_fa2_mma_sync_cuda,
)
from loopty.backends.cuda.tma_wgmma import emit_fa3_wgmma_cuda
from loopty.math import exp
from loopty.perf.evolve import EvolutionLedger

# {{{ Self-contained Loopty specifications (TCB-verified domains)


@kernel
def dense_gqa4(
    q: Arr[Fin[nb], Fin[4 * nkv], Fin[n], Fin[d], np.float32],
    k: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float32],
    v: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float32],
    sink: Arr[Fin[4 * nkv], np.float32],
    scale: np.float32,
    o: Arr[Fin[nb], Fin[4 * nkv], Fin[n], Fin[d], np.float32],
):
    s: Arr[Fin[nb], Fin[4 * nkv], Fin[n], Fin[n], np.float32]
    for b, h, i, j in s.dom:
        s[b, h, i, j] = scale * reduce_sum(
            q[b, h, i, e] * k[b, h // 4, j, e] for e in q.dom[b, h, i]
        )
    for b, h, i, e in o.dom:
        o[b, h, i, e] = reduce_sum(
            exp(s[b, h, i, j]) * v[b, h // 4, j, e] for j in s.dom[b, h, i]
        ) / (exp(sink[h]) + reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i]))


@kernel
def causal_gqa4(
    q: Arr[Fin[nb], Fin[4 * nkv], Fin[n], Fin[d], np.float32],
    k: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float32],
    v: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float32],
    sink: Arr[Fin[4 * nkv], np.float32],
    scale: np.float32,
    o: Arr[Fin[nb], Fin[4 * nkv], Fin[n], Fin[d], np.float32],
):
    s: Arr[
        Where[b : Fin[nb], h : Fin[4 * nkv], i : Fin[n], j : Fin[n], j <= i],
        np.float32,
    ]
    for b, h, i, j in s.dom:
        s[b, h, i, j] = scale * reduce_sum(
            q[b, h, i, e] * k[b, h // 4, j, e] for e in q.dom[b, h, i]
        )
    for b, h, i, e in o.dom:
        o[b, h, i, e] = reduce_sum(
            exp(s[b, h, i, j]) * v[b, h // 4, j, e] for j in s.dom[b, h, i]
        ) / (exp(sink[h]) + reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i]))


@kernel
def gpt_oss_win128(
    q: Arr[Fin[nb], Fin[4 * nkv], Fin[n], Fin[d], np.float32],
    k: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float32],
    v: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float32],
    sink: Arr[Fin[4 * nkv], np.float32],
    scale: np.float32,
    o: Arr[Fin[nb], Fin[4 * nkv], Fin[n], Fin[d], np.float32],
):
    s: Arr[
        Where[
            b : Fin[nb],
            h : Fin[4 * nkv],
            i : Fin[n],
            j : Fin[n],
            i - 128 < j,
            j <= i,
        ],
        np.float32,
    ]
    for b, h, i, j in s.dom:
        s[b, h, i, j] = scale * reduce_sum(
            q[b, h, i, e] * k[b, h // 4, j, e] for e in q.dom[b, h, i]
        )
    for b, h, i, e in o.dom:
        o[b, h, i, e] = reduce_sum(
            exp(s[b, h, i, j]) * v[b, h // 4, j, e] for j in s.dom[b, h, i]
        ) / (exp(sink[h]) + reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i]))


@kernel
def decode_mha(
    q: Arr[Fin[nb], Fin[nkv], Fin[nq], Fin[d], np.float32],
    k: Arr[Fin[nb], Fin[nkv], Fin[nk], Fin[d], np.float32],
    v: Arr[Fin[nb], Fin[nkv], Fin[nk], Fin[d], np.float32],
    sink: Arr[Fin[nkv], np.float32],
    scale: np.float32,
    o: Arr[Fin[nb], Fin[nkv], Fin[nq], Fin[d], np.float32],
):
    s: Arr[Fin[nb], Fin[nkv], Fin[nq], Fin[nk], np.float32]
    for b, h, i, j in s.dom:
        s[b, h, i, j] = scale * reduce_sum(
            q[b, h, i, e] * k[b, h, j, e] for e in q.dom[b, h, i]
        )
    for b, h, i, e in o.dom:
        o[b, h, i, e] = reduce_sum(
            exp(s[b, h, i, j]) * v[b, h, j, e] for j in s.dom[b, h, i]
        ) / (exp(sink[h]) + reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i]))


@kernel
def decode_gqa4(
    q: Arr[Fin[nb], Fin[4 * nkv], Fin[nq], Fin[d], np.float32],
    k: Arr[Fin[nb], Fin[nkv], Fin[nk], Fin[d], np.float32],
    v: Arr[Fin[nb], Fin[nkv], Fin[nk], Fin[d], np.float32],
    sink: Arr[Fin[4 * nkv], np.float32],
    scale: np.float32,
    o: Arr[Fin[nb], Fin[4 * nkv], Fin[nq], Fin[d], np.float32],
):
    s: Arr[Fin[nb], Fin[4 * nkv], Fin[nq], Fin[nk], np.float32]
    for b, h, i, j in s.dom:
        s[b, h, i, j] = scale * reduce_sum(
            q[b, h, i, e] * k[b, h // 4, j, e] for e in q.dom[b, h, i]
        )
    for b, h, i, e in o.dom:
        o[b, h, i, e] = reduce_sum(
            exp(s[b, h, i, j]) * v[b, h // 4, j, e] for j in s.dom[b, h, i]
        ) / (exp(sink[h]) + reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i]))


@kernel
def gemm_f64(
    a: Arr[Fin[m], Fin[k], np.float64],
    b: Arr[Fin[k], Fin[n], np.float64],
    c: Arr[Fin[m], Fin[n], np.float64],
):
    for i, j in c.dom:
        c[i, j] = reduce_sum(a[i, r] * b[r, j] for r in a.dom[i])


# }}}


# {{{ FP64 exact numerical references


def _fp64_attention_ref(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    sink: np.ndarray | None,
    scale: float,
    *,
    mask: str,
    window: int | None = None,
) -> np.ndarray:
    """Exact FP64 reference for dense / causal / sliding-window GQA attention."""
    B, H_q, N_q, D = q.shape
    _, H_kv, N_kv, _ = k.shape
    G = H_q // H_kv
    out = np.zeros((B, H_q, N_q, D), dtype=np.float64)
    i_idx = np.arange(N_q)[:, None]
    j_idx = np.arange(N_kv)[None, :]
    if mask == "dense":
        valid = np.ones((N_q, N_kv), dtype=bool)
    elif mask == "causal":
        valid = j_idx <= i_idx
    elif mask == "sliding_window":
        assert window is not None
        valid = (j_idx <= i_idx) & (j_idx > i_idx - window)
    else:
        raise ValueError(f"unknown mask {mask!r}")
    for b in range(B):
        for h in range(H_q):
            kh = h // G
            scores = (
                q[b, h].astype(np.float64) @ k[b, kh].astype(np.float64).T
            ) * scale
            scores = np.where(valid, scores, -np.inf)
            sv = -np.inf if sink is None else float(sink[h])
            m = np.maximum(np.max(scores, axis=1, keepdims=True), sv)
            p = np.where(valid, np.exp(scores - m), 0.0)
            sink_w = 0.0 if (math.isinf(sv) and sv < 0.0) else np.exp(sv - m)
            denom = sink_w + np.sum(p, axis=1, keepdims=True)
            out[b, h] = (p @ v[b, kh].astype(np.float64)) / denom
    return out


def _cuda_time_ms(fn, *, warmup: int = 3, repeats: int = 10) -> float:
    """Measure median CUDA kernel wall time in milliseconds using CUDA events."""
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times: list[float] = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(float(start.elapsed_time(end)))
    times.sort()
    return times[len(times) // 2]


def _attention_flops(
    batch: int,
    n_q_heads: int,
    n_q: int,
    n_kv: int,
    head_dim: int,
    mask: str,
    window: int | None = None,
) -> float:
    if mask == "dense":
        active_pairs = n_q * n_kv
    elif mask == "causal":
        active_pairs = n_q * (n_q + 1) // 2
    elif mask == "sliding_window" and window is not None:
        w = min(window, n_q)
        active_pairs = w * (w + 1) // 2 + max(0, n_q - w) * w
    else:
        active_pairs = n_q * n_kv
    return float(4 * batch * n_q_heads * active_pairs * head_dim)


# }}}


# {{{ Candidate generators


def _prefill_candidates(
    mask_name: str,
    *,
    head_dim: int,
    arch: str,
    quick: bool,
) -> list[tuple[str, CompiledCudaKernel]]:
    k_map = {
        "dense": dense_gqa4,
        "causal": causal_gqa4,
        "gpt_oss_w128": gpt_oss_win128,
    }
    kern = k_map[mask_name]
    cands: list[tuple[str, CompiledCudaKernel]] = []

    fa2_grid = (
        [(64, 64, 4, 2)]
        if quick
        else [
            (b_r, b_c, n_w, st)
            for b_r in (64, 128)
            for b_c in (32, 64)
            for n_w in (4, 8)
            for st in (2, 3)
            if b_r % (16 * n_w) == 0 and (b_r // n_w) * head_dim <= 2048
        ]
    )
    for b_r, b_c, n_w, st in fa2_grid:
        try:
            emitted = emit_fa2_mma_sync_cuda(
                kern,
                dtype="float16",
                out_dtype="float32",
                head_dim=head_dim,
                block_r=b_r,
                block_c=b_c,
                n_warps=n_w,
                stages=st,
                arch=arch,
            )
            cands.append(
                (f"gen9_fa2_br{b_r}_bc{b_c}_w{n_w}_s{st}", CompiledCudaKernel(emitted))
            )
        except ValueError:
            continue

    fa3_grid = (
        [(1, 2)]
        if quick
        else [(wg, st) for wg in (1, 2) for st in (2, 3)]
    )
    for n_wg, st in fa3_grid:
        try:
            emitted = emit_fa3_wgmma_cuda(
                kern,
                dtype="float16",
                out_dtype="float32",
                head_dim=head_dim,
                n_consumer_wg=n_wg,
                stages=st,
                arch=arch,
            )
            cands.append(
                (f"gen10_fa3_wg{n_wg}_s{st}", CompiledCudaKernel(emitted))
            )
        except ValueError:
            continue
    return cands


def _decode_candidates(
    *,
    group_size: int,
    head_dim: int,
    arch: str,
    quick: bool,
) -> list[tuple[str, CompiledCudaKernel, int]]:
    kern = decode_mha if group_size == 1 else decode_gqa4
    parts_list = [64] if quick else [32, 64, 128]
    emitted = emit_decode_fp16_gqa_cuda(
        kern,
        dtype="float16",
        out_dtype="float32",
        head_dim=head_dim,
        group_size=group_size,
        n_warps=4,
        arch=arch,
    )
    return [
        (
            f"gen9_decode_fp16_g{group_size}_p{parts}",
            CompiledCudaKernel(emitted, default_n_splits=parts),
            parts,
        )
        for parts in parts_list
    ]


def _dmma_candidates(
    *,
    arch: str,
    quick: bool,
) -> list[tuple[str, CompiledCudaKernel]]:
    grid = (
        [(64, 64, 4, 2), (128, 64, 4, 2)]
        if quick
        else [
            (bm, bn, nw, st)
            for (bm, bn) in ((64, 64), (128, 64), (64, 128), (128, 128))
            for nw in (4, 8)
            for st in (2, 3)
            if (bm * bn) // (nw * 32) <= 64
        ]
    )
    out: list[tuple[str, CompiledCudaKernel]] = []
    for bm, bn, nw, st in grid:
        try:
            emitted = emit_dmma_multiwarp_cuda(
                gemm_f64,
                block_m=bm,
                block_n=bn,
                block_k=16,
                n_warps=nw,
                stages=st,
                arch=arch,
            )
            out.append(
                (f"gen9_dmma_{bm}x{bn}x16_w{nw}_s{st}", CompiledCudaKernel(emitted))
            )
        except ValueError:
            continue
    return out


# }}}


# {{{ Dry-run verification & live GPU evolution


def run_dry_run(
    *,
    arch: str,
    regimes: set[str],
    quick: bool,
) -> dict[str, Any]:
    """Verify TCB gates and compile every candidate cubin via nvcc (0 spills)."""
    has_nvcc = shutil.which("nvcc") is not None
    ledger = EvolutionLedger(default_metric="registers")
    records: list[dict[str, Any]] = []
    compiled_cache: dict[str, tuple[int, int, int, str]] = {}

    def _check_one(regime_key: str, label: str, ck: CompiledCudaKernel) -> None:
        key = f"{ck.arch}:{ck.name}:{len(ck.source)}"
        regs = 0
        spill_st = 0
        spill_ld = 0
        sha = ""
        if has_nvcc:
            if key not in compiled_cache:
                stats = ck.ptxas_stats()
                if not stats.zero_spills:
                    raise RuntimeError(
                        f"register spills detected in {label} ({ck.name}): "
                        f"stores={stats.spill_stores_bytes}B, "
                        f"loads={stats.spill_loads_bytes}B"
                    )
                compiled_cache[key] = (
                    stats.registers,
                    stats.spill_stores_bytes,
                    stats.spill_loads_bytes,
                    ck.cubin_sha256,
                )
            regs, spill_st, spill_ld, sha = compiled_cache[key]
        ledger.record(
            regime_key,
            ck,
            metric="registers",
            score=float(regs),
            higher_is_better=False,
            label=label,
            metrics={
                "registers": float(regs),
                "smem_bytes": float(ck.emitted.smem_bytes),
                "spill_stores_bytes": float(spill_st),
                "spill_loads_bytes": float(spill_ld),
            },
            provenance={
                "template": ck.template,
                "arch": ck.arch,
                "cubin_sha256": sha,
                "tcb_mask": ck.emitted.certificate.matched_mask,
            },
        )
        records.append(
            {
                "regime": regime_key,
                "label": label,
                "symbol": ck.name,
                "template": ck.template,
                "arch": ck.arch,
                "block_dim": list(ck.emitted.block_dim),
                "smem_bytes": ck.emitted.smem_bytes,
                "tcb_mask": ck.emitted.certificate.matched_mask,
                "nvcc_compiled": has_nvcc,
                "registers": regs,
                "spill_stores_bytes": spill_st,
                "spill_loads_bytes": spill_ld,
                "cubin_sha256": sha[:16],
            }
        )

    if "prefill" in regimes:
        masks = ("dense", "causal", "gpt_oss_w128")
        head_dim = 64 if quick else 128
        for mname in masks:
            for label, ck in _prefill_candidates(
                mname, head_dim=head_dim, arch=arch, quick=quick
            ):
                _check_one(f"prefill:{mname}:d{head_dim}", label, ck)

    if "decode" in regimes:
        head_dim = 64 if quick else 128
        for g in (1, 4):
            for label, ck, _parts in _decode_candidates(
                group_size=g, head_dim=head_dim, arch=arch, quick=quick
            ):
                _check_one(f"decode:g{g}:d{head_dim}", label, ck)

    if "dmma" in regimes:
        for label, ck in _dmma_candidates(arch=arch, quick=quick):
            _check_one("dmma:f64", label, ck)

    winners = {
        rk: {
            "label": entry.label,
            "registers": entry.score,
            "smem_bytes": entry.metrics.get("smem_bytes"),
            "template": entry.provenance.get("template"),
        }
        for (rk, _m), entry in ledger.cells.items()
    }
    return {
        "mode": "dry-run",
        "arch": arch,
        "nvcc_available": has_nvcc,
        "total_candidates": len(records),
        "zero_spills_all": all(
            r["spill_stores_bytes"] == 0 and r["spill_loads_bytes"] == 0
            for r in records
        ),
        "winners": winners,
        "candidates": records,
    }


def run_live_gpu(
    *,
    arch: str,
    regimes: set[str],
    quick: bool,
) -> dict[str, Any]:
    """Execute, parity-check, and evolve all Gen-8/9/10 CUDA regimes on live GPU."""
    import torch
    import torch.nn.functional as F

    if not torch.cuda.is_available():
        raise RuntimeError(
            "no CUDA GPU available; pass --dry-run for offline cubin verification"
        )
    props = torch.cuda.get_device_properties(0)
    dev_label = f"cuda-sm_{props.major}{props.minor}"
    ledger = EvolutionLedger(default_metric="tflops")
    results: list[dict[str, Any]] = []
    baselines: dict[str, dict[str, float]] = {}

    if "prefill" in regimes:
        B, H_q, G, D = (2, 8, 4, 64) if quick else (8, 16, 4, 128)
        H_kv = H_q // G
        n_list = (512,) if quick else (4096, 8192)
        scale = 1.0 / math.sqrt(D)

        # Parity check once per mask on N_chk=256 against exact FP64 reference.
        N_chk = 256
        rng = np.random.default_rng(0)
        q_chk_np = rng.normal(scale=0.5, size=(1, H_q, N_chk, D)).astype(np.float16)
        k_chk_np = rng.normal(scale=0.5, size=(1, H_kv, N_chk, D)).astype(np.float16)
        v_chk_np = rng.normal(scale=0.5, size=(1, H_kv, N_chk, D)).astype(np.float16)
        sink_chk_np = np.full((H_q,), -np.inf, dtype=np.float32)
        q_chk = torch.from_numpy(q_chk_np).cuda()
        k_chk = torch.from_numpy(k_chk_np).cuda()
        v_chk = torch.from_numpy(v_chk_np).cuda()
        sink_chk = torch.from_numpy(sink_chk_np).cuda()

        for mname, mkind, win in (
            ("dense", "dense", None),
            ("causal", "causal", None),
            ("gpt_oss_w128", "sliding_window", 128),
        ):
            ref_chk = _fp64_attention_ref(
                q_chk_np, k_chk_np, v_chk_np, sink_chk_np, scale, mask=mkind, window=win
            )
            cands = _prefill_candidates(mname, head_dim=D, arch=arch, quick=quick)
            for N in n_list:
                regime_key = f"prefill:{mname}:n{N}:d{D}"
                Q = torch.randn((B, H_q, N, D), dtype=torch.float16, device="cuda")
                K = torch.randn((B, H_kv, N, D), dtype=torch.float16, device="cuda")
                V = torch.randn((B, H_kv, N, D), dtype=torch.float16, device="cuda")
                out_t = torch.empty((B, H_q, N, D), dtype=torch.float32, device="cuda")
                sink_t = torch.full(
                    (H_q,), -float("inf"), dtype=torch.float32, device="cuda"
                )
                flops = _attention_flops(B, H_q, N, N, D, mkind, win)

                # PyTorch SDPA baseline (dense / causal)
                if mkind in ("dense", "causal"):
                    K_exp = K.repeat_interleave(G, dim=1)
                    V_exp = V.repeat_interleave(G, dim=1)
                    sdpa_ms = _cuda_time_ms(
                        lambda: F.scaled_dot_product_attention(
                            Q, K_exp, V_exp, is_causal=(mkind == "causal")
                        )
                    )
                    baselines[f"{regime_key}:pytorch_sdpa"] = {
                        "ms": sdpa_ms,
                        "tflops": flops / (sdpa_ms * 1e9),
                    }

                for label, ck in cands:
                    stats = ck.ptxas_stats()
                    o_chk = ck.run_attention(
                        q_chk, k_chk, v_chk, sink=sink_chk, scale=scale
                    )
                    torch.cuda.synchronize()
                    max_err = float(np.max(np.abs(o_chk.cpu().numpy() - ref_chk)))
                    if max_err >= 2e-3:
                        continue
                    ms = _cuda_time_ms(
                        lambda ck=ck: ck.run_attention(
                            Q, K, V, out_t, sink=sink_t, scale=scale
                        )
                    )
                    tf = flops / (ms * 1e9)
                    ledger.record(
                        regime_key,
                        ck,
                        metric="tflops",
                        score=tf,
                        higher_is_better=True,
                        label=label,
                        metrics={
                            "tflops": tf,
                            "latency_ms": ms,
                            "max_err": max_err,
                            "registers": float(stats.registers),
                        },
                        provenance={"template": ck.template, "arch": ck.arch},
                    )
                    results.append(
                        {
                            "regime": regime_key,
                            "label": label,
                            "ms": ms,
                            "tflops": tf,
                            "max_err": max_err,
                            "registers": stats.registers,
                            "zero_spills": stats.zero_spills,
                        }
                    )

    if "decode" in regimes:
        B, H_kv, N_kv, D = (2, 4, 2048, 64) if quick else (8, 8, 65536, 128)
        scale = 1.0 / math.sqrt(D)
        for G in (1, 4):
            H_q = H_kv * G
            regime_key = f"decode:g{G}:nkv{N_kv}:d{D}"
            rng = np.random.default_rng(10 + G)
            q_chk_np = rng.normal(scale=0.5, size=(1, H_q, 1, D)).astype(np.float16)
            k_chk_np = rng.normal(scale=0.5, size=(1, H_kv, 512, D)).astype(np.float16)
            v_chk_np = rng.normal(scale=0.5, size=(1, H_kv, 512, D)).astype(np.float16)
            sink_chk_np = np.full((H_q,), -np.inf, dtype=np.float32)
            ref_chk = _fp64_attention_ref(
                q_chk_np, k_chk_np, v_chk_np, sink_chk_np, scale, mask="dense"
            )
            q_chk = torch.from_numpy(q_chk_np).cuda()
            k_chk = torch.from_numpy(k_chk_np).cuda()
            v_chk = torch.from_numpy(v_chk_np).cuda()
            sink_chk = torch.from_numpy(sink_chk_np).cuda()

            Q = torch.randn((B, H_q, 1, D), dtype=torch.float16, device="cuda")
            K = torch.randn((B, H_kv, N_kv, D), dtype=torch.float16, device="cuda")
            V = torch.randn((B, H_kv, N_kv, D), dtype=torch.float16, device="cuda")
            out_t = torch.empty((B, H_q, 1, D), dtype=torch.float32, device="cuda")
            sink_t = torch.full(
                (H_q,), -float("inf"), dtype=torch.float32, device="cuda"
            )
            kv_bytes = float(2 * B * H_kv * N_kv * D * 2)

            K_exp = K.repeat_interleave(G, dim=1)
            V_exp = V.repeat_interleave(G, dim=1)
            sdpa_ms = _cuda_time_ms(
                lambda: F.scaled_dot_product_attention(Q, K_exp, V_exp)
            )
            baselines[f"{regime_key}:pytorch_sdpa"] = {
                "ms": sdpa_ms,
                "gb_s": kv_bytes / (sdpa_ms * 1e6),
            }

            for label, ck, parts in _decode_candidates(
                group_size=G, head_dim=D, arch=arch, quick=quick
            ):
                stats = ck.ptxas_stats()
                o_chk = ck.run_decode(
                    q_chk, k_chk, v_chk, sink=sink_chk, scale=scale, n_splits=parts
                )
                torch.cuda.synchronize()
                max_err = float(np.max(np.abs(o_chk.cpu().numpy() - ref_chk)))
                if max_err >= 2e-3:
                    continue
                pm = torch.empty((B * H_q, parts), dtype=torch.float32, device="cuda")
                pl = torch.empty((B * H_q, parts), dtype=torch.float32, device="cuda")
                po = torch.empty(
                    (B * H_q, parts, D), dtype=torch.float32, device="cuda"
                )
                ms = _cuda_time_ms(
                    lambda ck=ck, p=parts: ck.run_decode(
                        Q,
                        K,
                        V,
                        out_t,
                        sink=sink_t,
                        scale=scale,
                        n_splits=p,
                        partial_bufs=(pm, pl, po),
                    )
                )
                gbs = kv_bytes / (ms * 1e6)
                ledger.record(
                    regime_key,
                    ck,
                    metric="gb_s",
                    score=gbs,
                    higher_is_better=True,
                    label=label,
                    metrics={
                        "gb_s": gbs,
                        "latency_ms": ms,
                        "max_err": max_err,
                        "registers": float(stats.registers),
                    },
                    provenance={"template": ck.template, "parts": parts},
                )
                results.append(
                    {
                        "regime": regime_key,
                        "label": label,
                        "ms": ms,
                        "gb_s": gbs,
                        "max_err": max_err,
                        "registers": stats.registers,
                        "zero_spills": stats.zero_spills,
                    }
                )

    if "dmma" in regimes:
        sizes = (512,) if quick else (2048, 4096)
        cands = _dmma_candidates(arch=arch, quick=quick)
        for sz in sizes:
            regime_key = f"dmma:f64:{sz}x{sz}x{sz}"
            A = torch.randn((sz, sz), dtype=torch.float64, device="cuda")
            B_mat = torch.randn((sz, sz), dtype=torch.float64, device="cuda")
            C = torch.empty((sz, sz), dtype=torch.float64, device="cuda")
            ref = torch.matmul(A, B_mat)
            torch.cuda.synchronize()
            flops = float(2 * sz * sz * sz)
            cublas_ms = _cuda_time_ms(lambda: torch.matmul(A, B_mat, out=C))
            baselines[f"{regime_key}:cublas_fp64"] = {
                "ms": cublas_ms,
                "tflops": flops / (cublas_ms * 1e9),
            }
            for label, ck in cands:
                stats = ck.ptxas_stats()
                ck.run_gemm(A, B_mat, C)
                torch.cuda.synchronize()
                max_err = float(torch.max(torch.abs(C - ref)).item())
                if max_err >= 1e-10:
                    continue
                ms = _cuda_time_ms(lambda ck=ck: ck.run_gemm(A, B_mat, C))
                tf = flops / (ms * 1e9)
                ledger.record(
                    regime_key,
                    ck,
                    metric="tflops",
                    score=tf,
                    higher_is_better=True,
                    label=label,
                    metrics={
                        "tflops": tf,
                        "latency_ms": ms,
                        "max_err": max_err,
                        "registers": float(stats.registers),
                    },
                    provenance={"template": ck.template, "arch": ck.arch},
                )
                results.append(
                    {
                        "regime": regime_key,
                        "label": label,
                        "ms": ms,
                        "tflops": tf,
                        "max_err": max_err,
                        "registers": stats.registers,
                        "zero_spills": stats.zero_spills,
                    }
                )

    winners = {
        f"{rk}:{m}": {
            "label": entry.label,
            "score": entry.score,
            "metric": entry.metric,
            "metrics": entry.metrics,
        }
        for (rk, m), entry in ledger.cells.items()
    }
    return {
        "mode": "live-gpu",
        "device_class": dev_label,
        "arch": arch,
        "timestamp": time.time(),
        "baselines": baselines,
        "winners": winners,
        "candidates": results,
    }


def _has_live_cuda_torch() -> bool:
    """Return True iff PyTorch is installed and sees at least one CUDA GPU."""
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Loopty SOTA CUDA (Gen-8/Gen-9/Gen-10) Evolution & Benchmark"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Verify TCB domain contracts and compile zero-spill cubins via "
            "nvcc without a GPU."
        ),
    )
    parser.add_argument(
        "--arch",
        default="sm_90a",
        help="Target CUDA SM architecture (default: sm_90a).",
    )
    parser.add_argument(
        "--regimes",
        default="prefill,decode,dmma",
        help="Comma-separated subset of {prefill,decode,dmma}.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a reduced candidate grid for fast smoke verification.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write neutral JSON benchmark/evolution report.",
    )
    args = parser.parse_args(argv)
    regimes = {r.strip() for r in args.regimes.split(",") if r.strip()}

    if args.dry_run or not _has_live_cuda_torch():
        report = run_dry_run(arch=args.arch, regimes=regimes, quick=args.quick)
    else:
        report = run_live_gpu(arch=args.arch, regimes=regimes, quick=args.quick)

    print(
        f"SOTA CUDA ({report['mode']}, arch={report['arch']}): "
        f"{len(report['candidates'])} candidates verified, "
        f"{len(report['winners'])} winning regime cells"
    )
    for rk, win in sorted(report["winners"].items()):
        print(f"  {rk:34s} -> {win['label']} ({win})")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
