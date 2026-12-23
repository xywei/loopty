"""Head-to-head attention benchmark harness: Loopty vs SDPA, flash_attn, FlashInfer.

Benchmarks Loopty's derived and evolved FlashAttention-2 / Split-K FlashDecoding
kernels (OpenCL, CUDA, and Host C) against available third-party baselines across
four regimes:

* ``fp32_prefill``  — Dense FP32 2D cooperative FlashAttention-2
* ``gpt_oss_fused`` — Sliding-window GQA + per-head ``sink[h]`` FlashAttention-2
* ``splitk_decode`` — Autoregressive Split-K FlashDecoding (2-kernel ``LaunchPlan``)
* ``cpu_streaming`` — Host C threaded streaming attention

Baselines (each gracefully skipped when unavailable or unsupported for the
regime's device/dtype/mask):
* Loopty ``target="cuda"`` (warp-shuffle Split-K & CUDA FA2 when ``nvcc`` exists)
* PyTorch SDPA (``flash``, ``cudnn``, ``efficient``, ``math``)
* ``flash_attn`` (FA2 / FA3)
* ``flashinfer`` (SGLang/vLLM production single-decode & single-prefill kernels)
* Inline Triton FlashAttention-2 reference (on CUDA when ``triton`` is installed)

Reports wall-clock ms, TFLOP/s, effective HBM GB/s, speedup vs each baseline,
max abs/rel error vs float64 NumPy reference, and peak memory footprint, using
strictly neutral hardware labels.

Note on OpenCL + Triton coexistence on Linux GPU hosts:
When both a GPU OpenCL ICD (e.g. NVIDIA) and an LLVM-based CPU OpenCL ICD
(PoCL / Intel SYCL CPU) are installed simultaneously, ``pyopencl.get_platforms()``
loads the CPU ICD's LLVM into the process symbol table, which can collide with
``libtriton.so``'s bundled LLVM on ``import triton``. Set ``OCL_ICD_VENDORS``
to a directory containing only the GPU vendor ``.icd`` file (e.g.
``OCL_ICD_VENDORS=/etc/OpenCL/vendors/nvidia.icd`` or a GPU-only vendor dir)
so ``pyopencl``, ``torch.cuda``, and ``triton`` coexist cleanly.

Usage::

    python examples/bench_attention.py --device cpu --quick
    OCL_ICD_VENDORS=/path/to/gpu-icd-dir python examples/bench_attention.py --device gpu
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import statistics
import sys
import time
import tracemalloc
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

_EXAMPLES_DIR = str(Path(__file__).resolve().parent)
if _EXAMPLES_DIR not in sys.path:
    sys.path.insert(0, _EXAMPLES_DIR)

from evolve_attention import (  # noqa: E402
    ALL_REGIMES,
    GROUP,
    WINDOW,
    ScheduleGenome,
    _make_regime_inputs,
    _neutral_device_label,
    _opencl_queue,
    _to_device,
    build_schedule,
)

from loopty import Arr  # noqa: E402
from loopty.perf.tools import PerformanceWarning  # noqa: E402

# {{{ Reference & workload metrics


def _active_pairs(nq: int, nk: int, mask: str) -> int:
    i, j = np.indices((nq, nk))
    if mask == "sliding_window":
        return int(np.count_nonzero((j <= i) & (i - WINDOW < j)))
    if mask == "causal":
        return int(np.count_nonzero(j <= i))
    return nq * nk


def _regime_mask(regime: str) -> str:
    return "sliding_window" if regime in ("gpt_oss_fused", "cpu_streaming") else "dense"


def _reference_fp64(data: dict[str, Any], mask: str) -> np.ndarray:
    q, k, v = (np.asarray(data[name].numpy(), dtype=np.float64) for name in "qkv")
    sink = np.asarray(data["sink"].numpy(), dtype=np.float64)
    scale = float(data["scale"])
    nq, nk = q.shape[2], k.shape[2]
    i, j = np.indices((nq, nk))
    seen = (j <= i) & (i - WINDOW < j) if mask == "sliding_window" else (j >= 0)
    k_rep, v_rep = np.repeat(k, GROUP, axis=1), np.repeat(v, GROUP, axis=1)
    scores = np.where(seen, scale * np.einsum("bhie,bhje->bhij", q, k_rep), -np.inf)
    top = np.maximum(scores.max(axis=-1), sink[None, :, None])
    weights = np.exp(scores - top[..., None])
    total = np.exp(sink[None, :, None] - top) + weights.sum(axis=-1)
    return np.einsum("bhij,bhje->bhie", weights, v_rep) / total[..., None]


def _workload_flops_and_bytes(data: dict[str, Any], mask: str) -> tuple[float, float]:
    q = data["q"].numpy()
    k = data["k"].numpy()
    nb, nh, nq, d = q.shape
    nkv = k.shape[1]
    nk = k.shape[2]
    elem = q.dtype.itemsize
    nnz = _active_pairs(nq, nk, mask)
    # 2*d FLOPs per score dot + 2*d FLOPs per weighted value accumulation
    flops = float(4 * nb * nh * nnz * d)
    # Algorithmic HBM floor: read Q, K, V, sink; write O
    bytes_moved = float(
        (nb * nh * nq * d * 2 + nb * nkv * nk * d * 2 + nh) * elem
    )
    return flops, bytes_moved


def _error_metrics(got: np.ndarray, ref: np.ndarray) -> tuple[float, float]:
    got64 = np.asarray(got, dtype=np.float64)
    diff = np.abs(got64 - ref)
    max_abs = float(np.max(diff))
    denom = np.maximum(np.abs(ref), 1e-12)
    max_rel = float(np.max(diff / denom))
    return max_abs, max_rel


def _time_callable(
    fn: Callable[[], Any],
    *,
    sync: Callable[[], None] | None,
    warmup: int,
    repeat: int,
) -> tuple[float, float, float]:
    for _ in range(warmup):
        fn()
    if sync is not None:
        sync()
    samples: list[float] = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        if sync is not None:
            sync()
        samples.append((time.perf_counter() - t0) * 1e3)
    return (
        float(statistics.median(samples)),
        float(min(samples)),
        float(max(samples)),
    )


# }}}


# {{{ Loopty runner


def _default_genome(regime: str, *, d: int) -> ScheduleGenome:
    if regime == "cpu_streaming":
        return ScheduleGenome(
            regime, B_r=1, B_c=4, vectorize=True, exactness="approx"
        )
    if regime == "splitk_decode":
        return ScheduleGenome(
            regime,
            B_r=1,
            B_c=4,
            split_k=4,
            warp_coalesced=True,
            gqa_share=True,
            par_j=True,
            exactness="approx",
        )
    if regime == "gpt_oss_fused":
        return ScheduleGenome(
            regime,
            B_r=4,
            B_c=d,
            R_r=2 if d % 2 == 0 and d >= 4 else 1,
            R_d=2 if d % 2 == 0 and d >= 4 else 1,
            pad=(0, 1),
            cache_local="kv",
            alias_sp=True,
            exactness="approx",
        )
    return ScheduleGenome(
        regime,
        B_r=d,
        B_c=d,
        pad=(0, 1),
        cache_local="k",
        alias_sp=False,
        exactness="approx",
    )


def _bench_loopty(
    label: str,
    genome: ScheduleGenome,
    data: dict[str, Any],
    ref: np.ndarray,
    *,
    queue: Any,
    d: int,
    mask: str,
    warmup: int,
    repeat: int,
) -> dict[str, Any]:
    if queue is None and genome.regime in ("fp32_prefill", "gpt_oss_fused"):
        return {
            "backend": label,
            "status": "skipped: requires OpenCL",
        }
    target = "c" if (genome.regime == "cpu_streaming" or queue is None) else "opencl"
    flops, nbytes = _workload_flops_and_bytes(data, mask)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PerformanceWarning)
            sched, plan = build_schedule(genome, d=d, target=target)
            runnable = plan if plan is not None else sched
            compiled = (
                runnable.compiled(queue)
                if target == "opencl"
                else runnable.compiled()
            )

        if target == "opencl":
            dev_inputs = _to_device(queue, data)
            buf_bytes = sum(
                v.nbytes for v in dev_inputs.values() if hasattr(v, "nbytes")
            )
            median_ms, min_ms, max_ms = _time_callable(
                lambda: compiled(**dev_inputs),
                sync=queue.finish,
                warmup=warmup,
                repeat=repeat,
            )
            out = dev_inputs["o"].get()
            peak_mb = buf_bytes / (1024.0 * 1024.0)
        else:
            host_inputs = {
                k: (Arr.from_numpy(v.numpy().copy()) if isinstance(v, Arr) else v)
                for k, v in data.items()
            }
            tracemalloc.start()
            median_ms, min_ms, max_ms = _time_callable(
                lambda: compiled(**host_inputs),
                sync=None,
                warmup=warmup,
                repeat=repeat,
            )
            _cur, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            out = host_inputs["o"].numpy()
            peak_mb = peak / (1024.0 * 1024.0)

        max_abs, max_rel = _error_metrics(out, ref)
        sec = median_ms / 1e3
        return {
            "backend": label,
            "status": "ok",
            "median_ms": round(median_ms, 4),
            "min_ms": round(min_ms, 4),
            "max_ms": round(max_ms, 4),
            "tflops": round(flops / (sec * 1e12), 6) if sec > 0 else 0.0,
            "hbm_gbs": round(nbytes / (sec * 1e9), 4) if sec > 0 else 0.0,
            "max_abs_err": max_abs,
            "max_rel_err": max_rel,
            "peak_mem_mb": round(peak_mb, 3),
            "genome": genome.to_dict(),
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "backend": label,
            "status": f"error: {str(exc).splitlines()[0]}",
        }


def _bench_loopty_cuda(
    genome: ScheduleGenome,
    data: dict[str, Any],
    ref: np.ndarray,
    *,
    device_pref: str,
    d: int,
    mask: str,
    warmup: int,
    repeat: int,
) -> dict[str, Any]:
    if device_pref != "gpu" or genome.regime == "cpu_streaming":
        return {"backend": "loopty_cuda", "status": "skipped: requires CUDA GPU"}
    if shutil.which("nvcc") is None:
        return {"backend": "loopty_cuda", "status": "skipped: nvcc not found"}
    if importlib.util.find_spec("cuda") is None:
        return {"backend": "loopty_cuda", "status": "skipped: cuda.core not installed"}
    try:
        import torch
    except ImportError:
        return {"backend": "loopty_cuda", "status": "skipped: torch not installed"}
    if not torch.cuda.is_available():
        return {"backend": "loopty_cuda", "status": "skipped: CUDA unavailable"}

    flops, nbytes = _workload_flops_and_bytes(data, mask)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PerformanceWarning)
            sched, plan = build_schedule(genome, d=d, target="cuda")
            runnable = plan if plan is not None else sched
            compiled = runnable.compiled()

        cuda_inputs = {
            name: (
                torch.tensor(val.numpy(), device="cuda")
                if isinstance(val, Arr)
                else val
            )
            for name, val in data.items()
        }
        torch.cuda.reset_peak_memory_stats()
        median_ms, min_ms, max_ms = _time_callable(
            lambda: compiled(**cuda_inputs),
            sync=torch.cuda.synchronize,
            warmup=warmup,
            repeat=repeat,
        )
        peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        out = cuda_inputs["o"].detach().cpu().numpy()
        max_abs, max_rel = _error_metrics(out, ref)
        sec = median_ms / 1e3
        return {
            "backend": "loopty_cuda",
            "status": "ok",
            "median_ms": round(median_ms, 4),
            "min_ms": round(min_ms, 4),
            "max_ms": round(max_ms, 4),
            "tflops": round(flops / (sec * 1e12), 6) if sec > 0 else 0.0,
            "hbm_gbs": round(nbytes / (sec * 1e9), 4) if sec > 0 else 0.0,
            "max_abs_err": max_abs,
            "max_rel_err": max_rel,
            "peak_mem_mb": round(peak_mb, 3),
            "genome": genome.to_dict(),
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "backend": "loopty_cuda",
            "status": f"skipped: {str(exc).splitlines()[0][:80]}",
        }


# }}}


# {{{ Optional third-party baselines (PyTorch SDPA, flash_attn, FlashInfer, Triton FA2)


def _bench_pytorch_sdpa(
    data: dict[str, Any],
    ref: np.ndarray,
    *,
    device_pref: str,
    mask: str,
    warmup: int,
    repeat: int,
) -> list[dict[str, Any]]:
    try:
        import torch
        import torch.nn.functional as F
        from torch.nn.attention import SDPBackend, sdpa_kernel
    except ImportError:
        return [
            {
                "backend": f"pytorch_sdpa_{name}",
                "status": "skipped: torch not installed",
            }
            for name in ("flash", "cudnn", "efficient", "math")
        ]

    use_cuda = device_pref == "gpu" and torch.cuda.is_available()
    tdev = torch.device("cuda" if use_cuda else "cpu")
    sync = torch.cuda.synchronize if use_cuda else None
    flops, nbytes = _workload_flops_and_bytes(data, mask)

    # Prepare tensors with GQA expanded and sink modeled as an extra zero-value
    # key column so PyTorch SDPA computes the exact same mathematical function.
    q_np = data["q"].numpy()
    k_np = np.repeat(data["k"].numpy(), GROUP, axis=1)
    v_np = np.repeat(data["v"].numpy(), GROUP, axis=1)
    sink_np = data["sink"].numpy()
    scale = float(data["scale"])
    nb, nh, nq, d = q_np.shape
    nk = k_np.shape[2]

    q_t = torch.tensor(q_np, device=tdev)
    k_zero = np.zeros((nb, nh, 1, d), dtype=q_np.dtype)
    v_zero = np.zeros((nb, nh, 1, d), dtype=q_np.dtype)
    k_t = torch.tensor(np.concatenate([k_np, k_zero], axis=2), device=tdev)
    v_t = torch.tensor(np.concatenate([v_np, v_zero], axis=2), device=tdev)

    # Additive bias encodes both the window mask and the exact sink logit.
    i_idx, j_idx = np.indices((nq, nk))
    seen = (
        (j_idx <= i_idx) & (i_idx - WINDOW < j_idx)
        if mask == "sliding_window"
        else np.ones((nq, nk), dtype=bool)
    )
    bias = np.zeros((nb, nh, nq, nk + 1), dtype=q_np.dtype)
    bias[:, :, :, :nk] = np.where(seen, 0.0, -np.inf).astype(q_np.dtype)
    bias[:, :, :, nk] = sink_np[None, :, None].astype(q_np.dtype)
    attn_mask = torch.tensor(bias, device=tdev)

    backends = [
        ("flash", SDPBackend.FLASH_ATTENTION),
        ("cudnn", SDPBackend.CUDNN_ATTENTION),
        ("efficient", SDPBackend.EFFICIENT_ATTENTION),
        ("math", SDPBackend.MATH),
    ]
    rows: list[dict[str, Any]] = []
    for bname, backend_enum in backends:
        label = f"pytorch_sdpa_{bname}"
        try:
            def _run(be=backend_enum):
                with sdpa_kernel(be):
                    return F.scaled_dot_product_attention(
                        q_t, k_t, v_t, attn_mask=attn_mask, scale=scale
                    )

            if use_cuda:
                torch.cuda.reset_peak_memory_stats(tdev)
            else:
                tracemalloc.start()
            out_t = _run()
            median_ms, min_ms, max_ms = _time_callable(
                _run, sync=sync, warmup=warmup, repeat=repeat
            )
            if use_cuda:
                peak_mb = torch.cuda.max_memory_allocated(tdev) / (1024.0 * 1024.0)
            else:
                _cur, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                peak_mb = peak / (1024.0 * 1024.0)
            max_abs, max_rel = _error_metrics(out_t.detach().cpu().numpy(), ref)
            sec = median_ms / 1e3
            rows.append(
                {
                    "backend": label,
                    "status": "ok",
                    "median_ms": round(median_ms, 4),
                    "min_ms": round(min_ms, 4),
                    "max_ms": round(max_ms, 4),
                    "tflops": round(flops / (sec * 1e12), 6) if sec > 0 else 0.0,
                    "hbm_gbs": round(nbytes / (sec * 1e9), 4) if sec > 0 else 0.0,
                    "max_abs_err": max_abs,
                    "max_rel_err": max_rel,
                    "peak_mem_mb": round(peak_mb, 3),
                }
            )
        except Exception as exc:  # noqa: BLE001
            if not use_cuda and tracemalloc.is_tracing():
                tracemalloc.stop()
            rows.append(
                {
                    "backend": label,
                    "status": f"skipped: {str(exc).splitlines()[0][:80]}",
                }
            )
    return rows


def _bench_flash_attn(
    data: dict[str, Any],
    ref: np.ndarray,
    *,
    device_pref: str,
    mask: str,
    warmup: int,
    repeat: int,
) -> dict[str, Any]:
    if device_pref != "gpu":
        return {"backend": "flash_attn", "status": "skipped: requires CUDA GPU"}
    try:
        import torch
        from flash_attn import flash_attn_func
    except ImportError:
        return {"backend": "flash_attn", "status": "skipped: flash_attn not installed"}
    if not torch.cuda.is_available():
        return {"backend": "flash_attn", "status": "skipped: CUDA unavailable"}
    # flash_attn requires fp16/bf16 and has no native per-head sink logit support.
    if data["q"].numpy().dtype == np.float32:
        return {"backend": "flash_attn", "status": "skipped: requires fp16/bf16"}
    try:
        flops, nbytes = _workload_flops_and_bytes(data, mask)
        q_t = (
            torch.tensor(data["q"].numpy(), device="cuda")
            .transpose(1, 2)
            .contiguous()
        )
        k_t = (
            torch.tensor(data["k"].numpy(), device="cuda")
            .transpose(1, 2)
            .contiguous()
        )
        v_t = (
            torch.tensor(data["v"].numpy(), device="cuda")
            .transpose(1, 2)
            .contiguous()
        )
        win = (WINDOW - 1, 0) if mask == "sliding_window" else (-1, -1)
        scale = float(data["scale"])
        is_causal = mask != "dense"
        torch.cuda.reset_peak_memory_stats()
        out_t = flash_attn_func(
            q_t, k_t, v_t, softmax_scale=scale, causal=is_causal, window_size=win
        )
        median_ms, min_ms, max_ms = _time_callable(
            lambda: flash_attn_func(
                q_t,
                k_t,
                v_t,
                softmax_scale=scale,
                causal=is_causal,
                window_size=win,
            ),
            sync=torch.cuda.synchronize,
            warmup=warmup,
            repeat=repeat,
        )
        peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        got_np = out_t.transpose(1, 2).detach().cpu().numpy()
        max_abs, max_rel = _error_metrics(got_np, ref)
        sec = median_ms / 1e3
        return {
            "backend": "flash_attn",
            "status": "ok",
            "median_ms": round(median_ms, 4),
            "min_ms": round(min_ms, 4),
            "max_ms": round(max_ms, 4),
            "tflops": round(flops / (sec * 1e12), 6) if sec > 0 else 0.0,
            "hbm_gbs": round(nbytes / (sec * 1e9), 4) if sec > 0 else 0.0,
            "max_abs_err": max_abs,
            "max_rel_err": max_rel,
            "peak_mem_mb": round(peak_mb, 3),
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "backend": "flash_attn",
            "status": f"skipped: {str(exc).splitlines()[0][:80]}",
        }


def _bench_flashinfer(
    data: dict[str, Any],
    ref: np.ndarray,
    *,
    regime: str,
    device_pref: str,
    mask: str,
    warmup: int,
    repeat: int,
) -> dict[str, Any]:
    if device_pref != "gpu" or regime == "cpu_streaming":
        return {"backend": "flashinfer", "status": "skipped: requires CUDA GPU"}
    try:
        import flashinfer
        import torch
    except ImportError:
        return {"backend": "flashinfer", "status": "skipped: flashinfer not installed"}
    if not torch.cuda.is_available():
        return {"backend": "flashinfer", "status": "skipped: CUDA unavailable"}
    q_np = data["q"].numpy()
    if q_np.dtype == np.float32:
        return {"backend": "flashinfer", "status": "skipped: requires fp16/bf16"}
    nb, _nh, nq, _d = q_np.shape
    if nb != 1:
        return {
            "backend": "flashinfer",
            "status": "skipped: single-request helper expects nb=1",
        }
    try:
        flops, nbytes = _workload_flops_and_bytes(data, mask)
        scale = float(data["scale"])
        k_t = torch.tensor(data["k"].numpy()[0], device="cuda").contiguous()
        v_t = torch.tensor(data["v"].numpy()[0], device="cuda").contiguous()
        if regime == "splitk_decode" and nq == 1:
            q_t = torch.tensor(q_np[0, :, 0, :], device="cuda").contiguous()

            def _run():
                return flashinfer.single_decode_with_kv_cache(
                    q_t, k_t, v_t, kv_layout="HND", sm_scale=scale
                )

        else:
            q_t = (
                torch.tensor(q_np[0], device="cuda")
                .transpose(0, 1)
                .contiguous()
            )
            is_causal = mask != "dense"
            win_left = WINDOW - 1 if mask == "sliding_window" else -1

            def _run():
                return flashinfer.single_prefill_with_kv_cache(
                    q_t,
                    k_t,
                    v_t,
                    causal=is_causal,
                    kv_layout="HND",
                    window_left=win_left,
                    sm_scale=scale,
                )

        torch.cuda.reset_peak_memory_stats()
        out_t = _run()
        median_ms, min_ms, max_ms = _time_callable(
            _run, sync=torch.cuda.synchronize, warmup=warmup, repeat=repeat
        )
        peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        if regime == "splitk_decode" and nq == 1:
            got_np = out_t.detach().cpu().numpy()[None, :, None, :]
        else:
            got_np = out_t.transpose(0, 1).detach().cpu().numpy()[None, ...]
        max_abs, max_rel = _error_metrics(got_np, ref)
        sec = median_ms / 1e3
        return {
            "backend": "flashinfer",
            "status": "ok",
            "median_ms": round(median_ms, 4),
            "min_ms": round(min_ms, 4),
            "max_ms": round(max_ms, 4),
            "tflops": round(flops / (sec * 1e12), 6) if sec > 0 else 0.0,
            "hbm_gbs": round(nbytes / (sec * 1e9), 4) if sec > 0 else 0.0,
            "max_abs_err": max_abs,
            "max_rel_err": max_rel,
            "peak_mem_mb": round(peak_mb, 3),
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "backend": "flashinfer",
            "status": f"skipped: {str(exc).splitlines()[0][:80]}",
        }


def _bench_triton_fa2(
    data: dict[str, Any],
    ref: np.ndarray,
    *,
    device_pref: str,
    mask: str,
    warmup: int,
    repeat: int,
) -> dict[str, Any]:
    if device_pref != "gpu":
        return {"backend": "triton_fa2", "status": "skipped: requires CUDA GPU"}
    try:
        import torch
        import triton
        import triton.language as tl
    except ImportError:
        return {
            "backend": "triton_fa2",
            "status": "skipped: triton/torch not installed",
        }
    if not torch.cuda.is_available():
        return {"backend": "triton_fa2", "status": "skipped: CUDA unavailable"}

    @triton.jit
    def _triton_fa2_kernel(
        Q, K, V, SINK, OUT,
        stride_qb, stride_qh, stride_qm, stride_qd,
        stride_kb, stride_kh, stride_kn, stride_kd,
        scale, NQ, NK,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr,
        IS_WINDOW: tl.constexpr, WIN: tl.constexpr, GROUP_SZ: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        pid_b = tl.program_id(2)
        kv_h = pid_h // GROUP_SZ
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        q_base = Q + pid_b * stride_qb + pid_h * stride_qh
        q_ptrs = q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
        q = tl.load(q_ptrs, mask=offs_m[:, None] < NQ, other=0.0)
        sink_val = tl.load(SINK + pid_h)
        m_i = tl.full([BLOCK_M], sink_val, dtype=tl.float32)
        l_i = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
        k_base = K + pid_b * stride_kb + kv_h * stride_kh
        v_base = V + pid_b * stride_kb + kv_h * stride_kh
        for start_n in range(0, NK, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            k_ptrs = k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd
            v_ptrs = v_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd
            k = tl.load(k_ptrs, mask=offs_n[:, None] < NK, other=0.0)
            v = tl.load(v_ptrs, mask=offs_n[:, None] < NK, other=0.0)
            qk = tl.dot(q, tl.trans(k)) * scale
            valid = (offs_m[:, None] < NQ) & (offs_n[None, :] < NK)
            if IS_WINDOW:
                in_win = (offs_n[None, :] <= offs_m[:, None]) & (
                    offs_m[:, None] - WIN < offs_n[None, :]
                )
                valid = valid & in_win
            qk = tl.where(valid, qk, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(qk, 1))
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(qk - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_new
        out = acc / l_i[:, None]
        o_base = OUT + pid_b * stride_qb + pid_h * stride_qh
        o_ptrs = o_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
        tl.store(o_ptrs, out, mask=offs_m[:, None] < NQ)

    try:
        q_t = torch.tensor(data["q"].numpy(), device="cuda")
        k_t = torch.tensor(data["k"].numpy(), device="cuda")
        v_t = torch.tensor(data["v"].numpy(), device="cuda")
        sink_t = torch.tensor(data["sink"].numpy(), device="cuda")
        o_t = torch.empty_like(q_t)
        nb, nh, nq, d = q_t.shape
        nk = k_t.shape[2]
        if d < 16 or (d & (d - 1)) != 0:
            return {
                "backend": "triton_fa2",
                "status": f"skipped: tl.dot needs power-of-2 head_dim >= 16 (got {d})",
            }
        flops, nbytes = _workload_flops_and_bytes(data, mask)
        bm, bn = 16, 16
        grid = (triton.cdiv(nq, bm), nh, nb)

        def _launch():
            _triton_fa2_kernel[grid](
                q_t, k_t, v_t, sink_t, o_t,
                q_t.stride(0), q_t.stride(1), q_t.stride(2), q_t.stride(3),
                k_t.stride(0), k_t.stride(1), k_t.stride(2), k_t.stride(3),
                float(data["scale"]), nq, nk,
                BLOCK_M=bm, BLOCK_N=bn, HEAD_DIM=d,
                IS_WINDOW=(mask == "sliding_window"), WIN=WINDOW, GROUP_SZ=GROUP,
            )

        torch.cuda.reset_peak_memory_stats()
        _launch()
        median_ms, min_ms, max_ms = _time_callable(
            _launch, sync=torch.cuda.synchronize, warmup=warmup, repeat=repeat
        )
        peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        max_abs, max_rel = _error_metrics(o_t.detach().cpu().numpy(), ref)
        sec = median_ms / 1e3
        return {
            "backend": "triton_fa2",
            "status": "ok",
            "median_ms": round(median_ms, 4),
            "min_ms": round(min_ms, 4),
            "max_ms": round(max_ms, 4),
            "tflops": round(flops / (sec * 1e12), 6) if sec > 0 else 0.0,
            "hbm_gbs": round(nbytes / (sec * 1e9), 4) if sec > 0 else 0.0,
            "max_abs_err": max_abs,
            "max_rel_err": max_rel,
            "peak_mem_mb": round(peak_mb, 3),
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "backend": "triton_fa2",
            "status": f"skipped: {str(exc).splitlines()[0][:80]}",
        }


# }}}


# {{{ CLI & reporting


def _warn_opencl_triton_coexistence(device_pref: str) -> None:
    """Emit an actionable hint if GPU OpenCL + Triton may collide on LLVM ICDs."""
    if device_pref != "gpu" or os.environ.get("OCL_ICD_VENDORS"):
        return
    if importlib.util.find_spec("triton") is None:
        return
    vendor_dir = Path("/etc/OpenCL/vendors")
    if not vendor_dir.is_dir():
        return
    icds = sorted(p.name for p in vendor_dir.glob("*.icd"))
    has_cpu_llvm = any(
        any(tok in name.lower() for tok in ("pocl", "intel", "cpu"))
        for name in icds
    )
    has_gpu = any(
        any(tok in name.lower() for tok in ("nvidia", "amd", "rocm"))
        for name in icds
    )
    if has_cpu_llvm and has_gpu:
        print(
            "NOTE: Both GPU and CPU LLVM-based OpenCL ICDs detected while "
            "triton is installed and OCL_ICD_VENDORS is unset. If importing "
            "triton segfaults after pyopencl.get_platforms(), set "
            "OCL_ICD_VENDORS to a directory containing only the GPU .icd file."
        )


def _print_regime_table(regime: str, rows: list[dict[str, Any]]) -> None:
    print(f"\n=== Regime: {regime} ===")
    header = (
        f"{'Backend':24} | {'Status':10} | {'Med ms':>8} | {'TFLOP/s':>9} | "
        f"{'HBM GB/s':>9} | {'Speedup':>8} | {'MaxAbs':>9} | "
        f"{'MaxRel':>9} | {'Mem MB':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        if r["status"] != "ok":
            print(f"{r['backend']:24} | {r['status']}")
            continue
        sp = (
            f"{r['loopty_speedup']:.2f}x"
            if r.get("loopty_speedup") is not None
            else "-"
        )
        print(
            f"{r['backend']:24} | {'ok':10} | {r['median_ms']:8.3f} | "
            f"{r['tflops']:9.5f} | {r['hbm_gbs']:9.3f} | {sp:>8} | "
            f"{r['max_abs_err']:9.2e} | {r['max_rel_err']:9.2e} | "
            f"{r['peak_mem_mb']:7.3f}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Head-to-head attention benchmark harness "
            "(Loopty vs PyTorch/flash_attn/Triton)."
        )
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "gpu"),
        default="cpu",
        help="Target device class (default: cpu).",
    )
    parser.add_argument(
        "--regimes",
        nargs="+",
        choices=ALL_REGIMES,
        default=list(ALL_REGIMES),
        help="Regimes to benchmark.",
    )
    parser.add_argument(
        "--evolved-json",
        type=Path,
        default=None,
        help="Optional JSON produced by examples/evolve_attention.py.",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Optional path to save benchmark JSON report.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=2,
        help="Warm-up launches per backend (default: 2).",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=5,
        help="Timed launches per backend (default: 5).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Compact shapes and minimal repeats for quick local verification.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    warmup = 1 if args.quick else args.warmup
    repeat = 2 if args.quick else args.repeat
    evolved_map: dict[str, Any] = {}
    if args.evolved_json is not None and args.evolved_json.exists():
        raw = json.loads(args.evolved_json.read_text())
        evolved_map = raw.get("regimes", {})

    _warn_opencl_triton_coexistence(args.device)
    queue = _opencl_queue(args.device)
    device_label = _neutral_device_label(queue, args.device)
    print(
        f"Loopty Attention Benchmark Harness | device_class={device_label} "
        f"| quick={args.quick} | evolved={args.evolved_json}"
    )

    report: dict[str, Any] = {
        "device_class": device_label,
        "quick": args.quick,
        "regimes": {},
    }
    ok = True

    for regime in args.regimes:
        mask = _regime_mask(regime)
        evolved_entry = evolved_map.get(regime, {})
        default_d = (
            4
            if (
                args.quick
                or regime in ("splitk_decode", "cpu_streaming", "gpt_oss_fused")
            )
            else 6
        )
        d = int(evolved_entry.get("head_dim", default_d))
        data = _make_regime_inputs(regime, quick=args.quick, d=d)
        ref = _reference_fp64(data, mask)

        rows: list[dict[str, Any]] = []
        derived_genome = _default_genome(regime, d=d)
        derived_row = _bench_loopty(
            "loopty_derived",
            derived_genome,
            data,
            ref,
            queue=queue,
            d=d,
            mask=mask,
            warmup=warmup,
            repeat=repeat,
        )
        rows.append(derived_row)
        if not derived_row["status"].startswith("skipped"):
            ok = (
                ok
                and derived_row["status"] == "ok"
                and derived_row["max_abs_err"] < 1e-3
            )

        best_ev = evolved_entry.get("best")
        if best_ev and best_ev.get("genome"):
            ev_g = ScheduleGenome(
                **{**best_ev["genome"], "pad": tuple(best_ev["genome"]["pad"])}
            )
            ev_row = _bench_loopty(
                "loopty_evolved",
                ev_g,
                data,
                ref,
                queue=queue,
                d=d,
                mask=mask,
                warmup=warmup,
                repeat=repeat,
            )
            rows.append(ev_row)
            if not ev_row["status"].startswith("skipped"):
                ok = (
                    ok
                    and ev_row["status"] == "ok"
                    and ev_row["max_abs_err"] < 1e-3
                )

        rows.append(
            _bench_loopty_cuda(
                derived_genome,
                data,
                ref,
                device_pref=args.device,
                d=d,
                mask=mask,
                warmup=warmup,
                repeat=repeat,
            )
        )
        rows.extend(
            _bench_pytorch_sdpa(
                data,
                ref,
                device_pref=args.device,
                mask=mask,
                warmup=warmup,
                repeat=repeat,
            )
        )
        rows.append(
            _bench_flash_attn(
                data,
                ref,
                device_pref=args.device,
                mask=mask,
                warmup=warmup,
                repeat=repeat,
            )
        )
        rows.append(
            _bench_flashinfer(
                data,
                ref,
                regime=regime,
                device_pref=args.device,
                mask=mask,
                warmup=warmup,
                repeat=repeat,
            )
        )
        rows.append(
            _bench_triton_fa2(
                data,
                ref,
                device_pref=args.device,
                mask=mask,
                warmup=warmup,
                repeat=repeat,
            )
        )

        # Compute Loopty speedup vs every ok baseline
        loopty_ok = [
            r["median_ms"]
            for r in rows
            if r["backend"].startswith("loopty_") and r["status"] == "ok"
        ]
        best_loopty_ms = min(loopty_ok) if loopty_ok else None
        for r in rows:
            if r["status"] == "ok" and best_loopty_ms and best_loopty_ms > 0:
                r["loopty_speedup"] = round(r["median_ms"] / best_loopty_ms, 3)

        _print_regime_table(regime, rows)
        report["regimes"][regime] = {
            "mask": mask,
            "head_dim": d,
            "results": rows,
        }

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n")
        print(f"\nSaved benchmark report to {args.out_json}")

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
