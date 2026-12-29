# SPDX-License-Identifier: MIT
# ruff: noqa: F821
"""Verified FlashAttention-2 (tiled online softmax) in Loopty v0.19.0.

Implements FlashAttention-2 over ``Q, K, V, O`` with shape ``[B, H, N, D]``
for both non-causal (dense) and causal masks, showcasing Loopty ``v0.19.0``'s
two complementary compilation layers:

1. **Safe-by-default polyhedral derivation (``@kernel`` + ``Schedule``)**:
   - Minimal 8-line mathematical ``@kernel`` specifications
     (:func:`make_flash_attention_dense_kernel`,
     :func:`make_flash_attention_causal_kernel`) with zero hand-tiling inside
     the kernel body and ``0 REFUTED`` / ``0 UNDECIDED`` ISL obligations.
   - Checked ``Schedule`` derivation (``split`` + ``running`` + ``offset`` +
     ``expand_reduction`` + ``fuse`` + ``contract`` + ``parallel`` + ``simd``)
     lowering from the exact same math spec to:
     - CPU OpenMP + host-ISA SIMD (``target="c"``),
     - OpenCL 2D cooperative tiled SRAM (``target="opencl"``),
     - CUDA Hopper/Ampere shared-memory + ``exp2f`` (``target="cuda:sm_90a"``),
     - Checked CUDA Tensor-Core WMMA tile schedules (``Schedule.mma_tile`` ->
       ``#include <mma.h>`` / ``wmma::mma_sync``), and
     - Freestanding WebAssembly C source (``loopty.backends.wasm.emit_wasm_c``).

2. **Multi-layer ``LIRSchedule`` warp-role double-buffered pipeline**:
   - Batched ``[B, H, N, D]`` tiled online-softmax kernel
     (:func:`make_flash_attention_pipelined_kernel`) with explicit
     ``with region("kv_tma_producer"):`` and
     ``with region("mma_softmax_consumer"):`` regions.
   - Scheduled via ``v0.19.0``'s multi-layer transforms
     (:func:`flash_attention_pipelined_lir_schedule`):
     ``double_buffer(..., stages=2)`` ping-pong KV staging,
     ``split_roles(..., producer="kv_tma_producer",
     consumer="mma_softmax_consumer", barrier_stages=2)``
     shared acquire/release barriers with Region Lineage DAG tracking and
     static write-write race refusal, plus ``parallelize_disjoint`` for
     multi-core OpenMP execution.

All heavy compiler imports (``loopy``, ``islpy``, ``lanky``) are strictly lazy
so importing :mod:`loopty.methods.flash_attention` remains lightweight.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from loopty import Schedule

__all__ = [
    "FlashAttentionMetrics",
    "ObligationSummary",
    "analyze_attention_complexity",
    "flash_attention_cpu_schedule",
    "flash_attention_cuda_wmma_schedules",
    "flash_attention_forward",
    "flash_attention_gpu_schedule",
    "flash_attention_pipelined_lir_schedule",
    "flash_attention_wasm_c_source",
    "make_flash_attention_causal_kernel",
    "make_flash_attention_dense_kernel",
    "make_flash_attention_pipelined_kernel",
    "make_wmma_pv_tile_kernel",
    "make_wmma_qk_tile_kernel",
    "one_slot_refusal_schedule",
    "reference_attention",
    "verify_polyhedral_obligations",
]


# ---------------------------------------------------------------------------
# 1. Complexity, Memory-Traffic & Obligation Summary Data Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FlashAttentionMetrics:
    """Analytical FLOP, memory-traffic, and peak-workspace metrics."""

    batch: int
    heads: int
    seq_len: int
    head_dim: int
    causal: bool
    elem_bytes: int
    br: int
    bc: int
    active_pairs: int
    flops: float
    flash_hbm_bytes: float
    naive_hbm_bytes: float
    flash_arithmetic_intensity: float
    naive_arithmetic_intensity: float
    flash_scratch_bytes: int
    naive_materialized_bytes: int

    @property
    def traffic_reduction(self) -> float:
        """Ratio of naive dense HBM traffic to FlashAttention-2 HBM traffic."""
        return self.naive_hbm_bytes / max(self.flash_hbm_bytes, 1.0)

    @property
    def workspace_reduction(self) -> float:
        """Ratio of naive O(N^2) workspace to O(Br*Bc + Bc*D) tile scratch."""
        return self.naive_materialized_bytes / max(self.flash_scratch_bytes, 1)


@dataclass(frozen=True)
class ObligationSummary:
    """Summary of ISL / proof-ledger obligation statuses."""

    total: int
    decided: int
    proved: int
    tested: int
    assumed: int
    refuted: int
    undecided: int
    other: int

    @property
    def is_clean(self) -> bool:
        """True iff 0 obligations are refuted and 0 are undecided."""
        return self.refuted == 0 and self.undecided == 0


def analyze_attention_complexity(
    batch: int,
    heads: int,
    seq_len: int,
    head_dim: int,
    *,
    causal: bool = False,
    elem_bytes: int = 4,
    br: int = 4,
    bc: int = 32,
) -> FlashAttentionMetrics:
    """Compute exact FLOPs, HBM traffic, arithmetic intensity, and scratch memory.

    * FLOPs count ``2*D`` FMA ops per active ``(i, j)`` score dot product plus
      ``2*D`` FMA ops per weighted value accumulation (``4 * B * H * nnz * D``).
    * FlashAttention-2 algorithmic HBM traffic floor reads ``Q, K, V`` and
      writes ``O`` once per tile pass (``4 * B * H * N * D * elem_bytes`` for
      ideal on-chip KV reuse, plus ``O(N^2 * D / (Br * M_sram))`` streaming
      passes; here we report the standard IO-complexity floor
      ``4 * B * H * N * D * elem_bytes`` alongside the exact ``O(N^2)``
      materialized score + probability traffic of naive dense attention).
    * Naive dense attention additionally writes and reads the ``[B, H, N, N]``
      score matrix and softmax probability matrix (``4 * B * H * N^2 * elem_bytes``
      extra traffic, ``2 * B * H * N^2 * elem_bytes`` peak workspace).
    """
    nnz = (seq_len * (seq_len + 1)) // 2 if causal else seq_len * seq_len
    flops = float(4 * batch * heads * nnz * head_dim)
    io_qkv_o = float(4 * batch * heads * seq_len * head_dim * elem_bytes)
    naive_extra_hbm = float(4 * batch * heads * seq_len * seq_len * elem_bytes)
    flash_hbm = io_qkv_o
    naive_hbm = io_qkv_o + naive_extra_hbm
    # Per-worker on-chip tile buffers: S[Br, Bc], P[Br, Bc], K[2, Bc, D],
    # V[2, Bc, D], O_acc[Br, 2, D], m[Br, 2], l[Br, 2]
    flash_scratch = int(
        (2 * br * bc + 4 * bc * head_dim + 2 * br * head_dim + 4 * br) * elem_bytes
    )
    # Naive dense materializes S[B, H, N, N] + P[B, H, N, N]
    naive_mat = int(2 * batch * heads * seq_len * seq_len * elem_bytes)
    return FlashAttentionMetrics(
        batch=batch,
        heads=heads,
        seq_len=seq_len,
        head_dim=head_dim,
        causal=causal,
        elem_bytes=elem_bytes,
        br=br,
        bc=bc,
        active_pairs=nnz,
        flops=flops,
        flash_hbm_bytes=flash_hbm,
        naive_hbm_bytes=naive_hbm,
        flash_arithmetic_intensity=flops / max(flash_hbm, 1.0),
        naive_arithmetic_intensity=flops / max(naive_hbm, 1.0),
        flash_scratch_bytes=flash_scratch,
        naive_materialized_bytes=naive_mat,
    )


# ---------------------------------------------------------------------------
# 2. Independent Dense NumPy Reference Oracle (FP64 / FP32)
# ---------------------------------------------------------------------------


def reference_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    scale: float | None = None,
    causal: bool = False,
    dtype: Any = np.float64,
) -> np.ndarray:
    """Compute exact dense scaled dot-product attention in ``dtype`` (default FP64).

    Parameters
    ----------
    q, k, v:
        Arrays of shape ``(B, H, N, D)``.
    scale:
        Optional attention scaling factor; defaults to ``1 / sqrt(D)``.
    causal:
        If ``True``, mask keys ``j > i`` with ``-inf``.
    dtype:
        Compute and output floating dtype (``np.float64`` for gold reference).
    """
    q_arr = np.asarray(q, dtype=dtype)
    k_arr = np.asarray(k, dtype=dtype)
    v_arr = np.asarray(v, dtype=dtype)
    if q_arr.ndim != 4 or k_arr.shape != q_arr.shape or v_arr.shape != q_arr.shape:
        raise ValueError(
            "q, k, v must all have matching 4D shape (B, H, N, D); "
            f"got {q_arr.shape}, {k_arr.shape}, {v_arr.shape}"
        )
    seq_len = q_arr.shape[2]
    head_dim = q_arr.shape[3]
    sc = (1.0 / math.sqrt(head_dim)) if scale is None else float(scale)
    scores = np.matmul(q_arr, np.swapaxes(k_arr, -1, -2)) * sc
    if causal:
        upper = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)
        scores = np.where(upper, -np.inf, scores)
    peak = np.max(scores, axis=-1, keepdims=True)
    weights = np.exp(scores - peak)
    probs = weights / np.sum(weights, axis=-1, keepdims=True)
    return np.matmul(probs, v_arr).astype(dtype, copy=False)


# ---------------------------------------------------------------------------
# 3. Safe-by-Default Polyhedral @kernel Specifications (Zero Hand-Tiling)
# ---------------------------------------------------------------------------


def _normalize_dtype_name(dtype: str | np.dtype[Any] | type[Any]) -> str:
    if isinstance(dtype, str):
        name = dtype.lower()
    else:
        name = np.dtype(dtype).name
    if name in ("float64", "fp64", "f64", "real"):
        return "float64"
    if name in ("float32", "fp32", "f32"):
        return "float32"
    if name in ("float16", "fp16", "f16"):
        return "float16"
    if name in ("bfloat16", "bf16"):
        return "bfloat16"
    raise ValueError(f"Unsupported FlashAttention dtype: {dtype!r}")


def _loopty_scalar_type(dtype_name: str) -> Any:
    from loopty import Real

    if dtype_name == "float64":
        return Real
    if dtype_name == "float32":
        return np.float32
    if dtype_name == "float16":
        return np.float16
    raise ValueError(f"Unsupported scalar annotation dtype: {dtype_name!r}")


@lru_cache(maxsize=4)
def make_flash_attention_dense_kernel(dtype: str = "float64") -> Any:
    """Return the safe-by-default polyhedral non-causal attention ``@kernel``.

    Written strictly as the mathematical specification over ``Q, K, V, O``
    of shape ``[B, H, N, D]`` — zero manual tiling, packing, or loop ordering.
    """
    from loopty import Arr, Fin, dims, kernel, reduce_sum
    from loopty.math import exp

    dt_name = _normalize_dtype_name(dtype)
    T = _loopty_scalar_type(dt_name)
    nb, nh, n, d = dims("nb nh n d")

    @kernel
    def flash_attention_dense(
        q: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], T],
        k: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], T],
        v: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], T],
        scale: T,
        o: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], T],
    ):
        """Non-causal multi-head scaled dot-product attention."""
        s: Arr[Fin[nb], Fin[nh], Fin[n], Fin[n], T]
        for b, h, i, j in s.dom:
            s[b, h, i, j] = scale * reduce_sum(
                q[b, h, i, e] * k[b, h, j, e] for e in q.dom[b, h, i]
            )
        for b, h, i, e in o.dom:
            o[b, h, i, e] = reduce_sum(
                exp(s[b, h, i, j]) * v[b, h, j, e] for j in s.dom[b, h, i]
            ) / reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i])

    return flash_attention_dense


@lru_cache(maxsize=4)
def make_flash_attention_causal_kernel(dtype: str = "float64") -> Any:
    """Return the safe-by-default polyhedral causal attention ``@kernel``.

    Causal masking is expressed purely in the score index domain
    ``Where[b: Fin[nb], h: Fin[nh], i: Fin[n], j: Fin[n], j <= i]``.
    """
    from loopty import Arr, Fin, Where, dims, kernel, reduce_sum
    from loopty.math import exp

    dt_name = _normalize_dtype_name(dtype)
    T = _loopty_scalar_type(dt_name)
    nb, nh, n, d = dims("nb nh n d")

    @kernel
    def flash_attention_causal(
        q: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], T],
        k: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], T],
        v: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], T],
        scale: T,
        o: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], T],
    ):
        """Causal multi-head scaled dot-product attention (``j <= i``)."""
        s: Arr[Where[b : Fin[nb], h : Fin[nh], i : Fin[n], j : Fin[n], j <= i], T]
        for b, h, i, j in s.dom:
            s[b, h, i, j] = scale * reduce_sum(
                q[b, h, i, e] * k[b, h, j, e] for e in q.dom[b, h, i]
            )
        for b, h, i, e in o.dom:
            o[b, h, i, e] = reduce_sum(
                exp(s[b, h, i, j]) * v[b, h, j, e] for j in s.dom[b, h, i]
            ) / reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i])

    return flash_attention_causal


@lru_cache(maxsize=4)
def make_wmma_qk_tile_kernel(dtype: str = "float16") -> Any:
    """Return the polyhedral ``S_tile = Q_tile @ K_tile^T`` GEMM kernel for WMMA."""
    from loopty import Arr, Fin, dims, kernel, reduce_sum

    dt_name = _normalize_dtype_name(dtype)
    in_t = np.float16 if dt_name == "float16" else np.float32
    br_dim, bc_dim, d_dim = dims("br_dim bc_dim d_dim")

    @kernel
    def fa_wmma_qk_tile(
        q_tile: Arr[Fin[br_dim], Fin[d_dim], in_t],
        k_t_tile: Arr[Fin[d_dim], Fin[bc_dim], in_t],
        s_tile: Arr[Fin[br_dim], Fin[bc_dim], np.float32],
    ):
        """Score tile GEMM ``S = Q_tile @ K_tile^T`` accumulating in FP32."""
        for i, j in s_tile.dom:
            s_tile[i, j] = reduce_sum(
                q_tile[i, r] * k_t_tile[r, j] for r in q_tile.dom[i]
            )

    return fa_wmma_qk_tile


@lru_cache(maxsize=4)
def make_wmma_pv_tile_kernel(dtype: str = "float16") -> Any:
    """Return the polyhedral ``O_tile = P_tile @ V_tile`` GEMM kernel for WMMA."""
    from loopty import Arr, Fin, dims, kernel, reduce_sum

    dt_name = _normalize_dtype_name(dtype)
    in_t = np.float16 if dt_name == "float16" else np.float32
    br_dim, bc_dim, d_dim = dims("br_dim bc_dim d_dim")

    @kernel
    def fa_wmma_pv_tile(
        p_tile: Arr[Fin[br_dim], Fin[bc_dim], in_t],
        v_tile: Arr[Fin[bc_dim], Fin[d_dim], in_t],
        o_tile: Arr[Fin[br_dim], Fin[d_dim], np.float32],
    ):
        """Value accumulation GEMM ``O = P_tile @ V_tile`` accumulating in FP32."""
        for i, e in o_tile.dom:
            o_tile[i, e] = reduce_sum(
                p_tile[i, j] * v_tile[j, e] for j in p_tile.dom[i]
            )

    return fa_wmma_pv_tile


# ---------------------------------------------------------------------------
# 4. ISL Obligation Verification
# ---------------------------------------------------------------------------


def verify_polyhedral_obligations(obj: Any) -> ObligationSummary:
    """Inspect ISL / proof-ledger obligations on a ``@kernel`` or ``Schedule``.

    Accepts either a Loopty ``@kernel`` (runs ``decided_facts(knl.term)``) or
    a ``Schedule`` (reads ``sched.facts()``).
    """
    from loopty import decided_facts

    if hasattr(obj, "facts") and callable(obj.facts) and hasattr(obj, "buildable"):
        facts = obj.facts()
    elif hasattr(obj, "term"):
        facts = decided_facts(obj.term)
    else:
        raise TypeError(
            "verify_polyhedral_obligations expects a Loopty @kernel or Schedule"
        )
    counts = Counter(f.status.value for f in facts)
    known = {"decided", "proved", "tested", "assumed", "refuted", "undecided"}
    other = sum(v for k, v in counts.items() if k not in known)
    return ObligationSummary(
        total=len(facts),
        decided=counts.get("decided", 0),
        proved=counts.get("proved", 0),
        tested=counts.get("tested", 0),
        assumed=counts.get("assumed", 0),
        refuted=counts.get("refuted", 0),
        undecided=counts.get("undecided", 0),
        other=other,
    )


# ---------------------------------------------------------------------------
# 5. Checked Polyhedral Multi-Target Schedules (C / OpenCL / CUDA / Wasm)
# ---------------------------------------------------------------------------


@lru_cache(maxsize=32)
def flash_attention_cpu_schedule(
    *,
    causal: bool = False,
    dtype: str = "float64",
    br: int = 4,
    bc: int = 32,
    parallel_rows: bool = True,
    exactness: str = "reassoc",
) -> Schedule:
    """Derive a tiled, L1-contracted, OpenMP + SIMD CPU FlashAttention-2 ``Schedule``.

    * For non-causal (rectangular) attention with ``br > 1``, applies multi-row
      query blocking (``split(o.i, br)`` + ``interchange(o.j.outer, o.i.inner)``)
      and contracts ``s, P, alpha, m, l, O`` into ``O(br * bc + br * d)``
      thread-private L1 buffers.
    * For causal attention (``j <= i``), contracts per-head streaming tiles
      ``(h, j % bc)`` and two-slot running state ``(h, t % 2, e)`` with OpenMP
      head parallelism and unit-stride SIMD on all inner ``e`` loops.
    """
    from loopty import Schedule, running_max

    dt_name = _normalize_dtype_name(dtype)
    np_dt = np.float64 if dt_name == "float64" else np.float32
    knl = (
        make_flash_attention_causal_kernel(dt_name)
        if causal
        else make_flash_attention_dense_kernel(dt_name)
    )
    if br < 1 or bc < 1:
        raise ValueError(f"Tile sizes must be positive, got br={br}, bc={bc}")

    st = (
        Schedule(knl, target="c")
        .split(knl.o.j, bc)
        .running(knl.o.j.outer, keep=("O", "l"))
        .offset(
            knl.s,
            by=running_max,
            keep="m",
            weights="P",
            rescale="alpha",
            dtype=np_dt,
        )
    )
    st = st.expand_reduction(st.O, over=knl.o.e)
    st = (
        st.fuse(knl.s.i, knl.o.i)
        .split(knl.s.j, bc)
        .fuse(knl.s.j.outer, knl.o.j.outer)
        .split(st.P.j, bc)
    )
    use_br = br > 1 and not causal
    if use_br:
        st = st.split(knl.o.i, br).interchange(knl.o.j.outer, knl.o.i.inner)
        if parallel_rows:
            st = (
                st.contract(
                    knl.s, lambda b, h, i, j: (i % br, j % bc), memory="private"
                )
                .contract(st.P, lambda b, h, i, j: (i % br, j % bc), memory="private")
                .contract(st.alpha, lambda b, h, i, t: i % br, memory="private")
                .contract(st.m, lambda b, h, i, t: (i % br, t % 2), memory="private")
                .contract(st.l, lambda b, h, i, t: (i % br, t % 2), memory="private")
                .contract(
                    st.O, lambda b, h, i, t, e: (i % br, t % 2, e), memory="private"
                )
                .parallel(knl.o.i.outer)
            )
        else:
            st = (
                st.contract(knl.s, lambda b, h, i, j: (h, i % br, j % bc))
                .contract(st.P, lambda b, h, i, j: (h, i % br, j % bc))
                .contract(st.alpha, lambda b, h, i, t: (h, i % br))
                .contract(st.m, lambda b, h, i, t: (h, i % br, t % 2))
                .contract(st.l, lambda b, h, i, t: (h, i % br, t % 2))
                .contract(st.O, lambda b, h, i, t, e: (h, i % br, t % 2, e))
                .parallel(knl.o.h)
            )
    else:
        st = (
            st.contract(knl.s, lambda b, h, i, j: (h, j % bc))
            .contract(st.P, lambda b, h, i, j: (h, j % bc))
            .contract(st.alpha, lambda b, h, i, t: h)
            .contract(st.m, lambda b, h, i, t: (h, t % 2))
            .contract(st.l, lambda b, h, i, t: (h, t % 2))
            .contract(st.O, lambda b, h, i, t, e: (h, t % 2, e))
            .parallel(knl.o.h)
        )
    st = (
        st.simd(knl.s.e)
        .simd(st.loops.e_acc)
        .simd(st.loops.e_zero)
        .simd(knl.o.e)
        .with_host_isa()
    )
    if exactness == "approx":
        st = st.realize(knl.o, exactness="approx")
    return st


@lru_cache(maxsize=16)
def flash_attention_gpu_schedule(
    *,
    target: str = "cuda:sm_90a",
    causal: bool = False,
    dtype: str = "float32",
    br: int = 8,
    bc: int = 16,
    d: int = 32,
    cache_k: bool = True,
    cache_v: bool = True,
    pad: tuple[int, int] = (0, 1),
    exactness: str = "approx",
) -> Schedule:
    """Derive a 2D cooperative GPU FlashAttention-2 ``Schedule`` (CUDA / OpenCL).

    Maps ``e`` onto ``l.0`` (warp-coalesced global memory transactions) and
    query rows ``i.inner`` onto ``l.1``, stages ``K`` and ``V`` into
    bank-conflict-padded ``__shared__`` / ``__local`` SRAM, contracts ``s``
    and ``P`` to ``(br, bc)`` shared tiles, keeps ``(m, l, alpha, O)`` in
    registers (private memory), and rewrites ``exp`` via ``exp_as_exp2``.
    """
    from loopty import Schedule, running_max
    from loopty.stdlib.identities import exp_as_exp2

    dt_name = _normalize_dtype_name(dtype)
    np_dt = np.float64 if dt_name == "float64" else np.float32
    knl = (
        make_flash_attention_causal_kernel(dt_name)
        if causal
        else make_flash_attention_dense_kernel(dt_name)
    )
    if br < 1 or bc < 1 or d < 1:
        raise ValueError(f"Tile/head dims must be positive: br={br}, bc={bc}, d={d}")
    if bc % br != 0 and br > bc:
        raise ValueError(f"Expected bc >= br with bc % br == 0; got br={br}, bc={bc}")

    base = (
        Schedule(knl, target=target)
        .split(knl.o.j, bc)
        .running(knl.o.j.outer, keep=("O", "l"))
        .offset(
            knl.s,
            by=running_max,
            keep="m",
            weights="P",
            rescale="alpha",
            dtype=np_dt,
        )
    )
    s1 = (
        base.rewrite(base.P, by=exp_as_exp2)
        .rewrite(base.alpha, by=exp_as_exp2)
        .assume(knl.n % br == 0)
        .assume(knl.n % bc == 0)
        .assume(knl.d == d)
        .fuse(knl.s.i, knl.o.i)
        .split(knl.s.j, bc)
        .fuse(knl.s.j.outer, knl.o.j.outer)
        .split(knl.o.i, br)
        .interchange(knl.o.j.outer, knl.o.i.inner)
        .split(base.P.j, bc)
    )
    if cache_k:
        s1 = s1.cache_local(knl.k, at=knl.o.j.outer, name="k_loc", pad=pad)
    if cache_v:
        s1 = s1.cache_local(knl.v, at=knl.o.j.outer, name="v_loc", pad=pad)

    tag_map: dict[Any, str] = {
        knl.o.b: "g.2",
        knl.o.h: "g.1",
        knl.o.i.outer: "g.0",
        knl.o.i.inner: "l.1",
        knl.o.e: "l.0",
    }
    if bc > d and bc % d == 0:
        s1 = s1.split(knl.s.j.inner, d).split(base.P.j.inner, d)
        tag_map[knl.s.j.inner.inner] = "l.0"
        tag_map[knl.s.j.inner.outer] = "unr"
        tag_map[base.P.j.inner.inner] = "l.0"
        tag_map[base.P.j.inner.outer] = "unr"
    else:
        tag_map[knl.s.j.inner] = "l.0"
        tag_map[base.P.j.inner] = "l.0"

    if cache_k:
        if bc > br and bc % br == 0:
            s1 = s1.split(s1.k_loc.j, br)
            tag_map[s1.k_loc.j.inner] = "l.1"
        else:
            tag_map[s1.k_loc.j] = "l.1"
        tag_map[s1.k_loc.e] = "l.0"
    if cache_v:
        if bc > br and bc % br == 0:
            s1 = s1.split(s1.v_loc.j, br)
            tag_map[s1.v_loc.j.inner] = "l.1"
        else:
            tag_map[s1.v_loc.j] = "l.1"
        tag_map[s1.v_loc.e] = "l.0"

    s2 = (
        s1.contract(
            knl.s,
            lambda b, h, i, j: (i % br, j % bc),
            memory="local",
            pad=pad,
        )
        .contract(
            base.P,
            lambda b, h, i, j: (i % br, j % bc),
            memory="local",
            pad=pad,
        )
        .contract(base.m, memory="private")
        .contract(base.l, memory="private")
        .contract(base.alpha, memory="private")
        .contract(base.O, memory="private")
        .tag(tag_map)
    )
    if exactness == "approx":
        s2 = s2.realize(knl.o, exactness="approx")
    return s2


@lru_cache(maxsize=8)
def flash_attention_cuda_wmma_schedules(
    *,
    arch: str = "sm_90a",
    dtype: str = "float16",
) -> tuple[Schedule, Schedule]:
    """Build checked CUDA Tensor-Core WMMA ``Schedule``s for ``Q @ K^T`` and ``P @ V``.

    Uses ``Schedule.mma_tile(..., m=16, n=16, k=16, dtype=...)`` to verify
    tile-divisibility and SM architecture contracts statically (``wmma-contract``
    DECIDED, ``0 REFUTED``) before emitting ``#include <mma.h>`` and
    ``wmma::mma_sync`` CUDA C++ source.
    """
    from loopty import Schedule

    dt_name = _normalize_dtype_name(dtype)
    if dt_name not in ("float16", "bfloat16"):
        raise ValueError(f"WMMA dtype must be 'float16' or 'bfloat16', got {dtype!r}")
    in_dt = "float16" if dt_name == "float16" else "float32"
    qk = make_wmma_qk_tile_kernel(in_dt)
    pv = make_wmma_pv_tile_kernel(in_dt)
    target = f"cuda:{arch}"

    s_qk = (
        Schedule(qk, target=target)
        .assume(qk.br_dim % 16 == 0)
        .assume(qk.bc_dim % 16 == 0)
        .assume(qk.d_dim % 16 == 0)
        .mma_tile(qk.s_tile, m=16, n=16, k=16, dtype=dt_name)
    )
    s_pv = (
        Schedule(pv, target=target)
        .assume(pv.br_dim % 16 == 0)
        .assume(pv.bc_dim % 16 == 0)
        .assume(pv.d_dim % 16 == 0)
        .mma_tile(pv.o_tile, m=16, n=16, k=16, dtype=dt_name)
    )
    return s_qk, s_pv


def flash_attention_wasm_c_source(
    *,
    causal: bool = False,
    dtype: str = "float32",
    bc: int = 16,
) -> str:
    """Emit freestanding WebAssembly C source from the tiled polyhedral ``Schedule``."""
    from loopty import Schedule, running_max
    from loopty.backends.wasm import emit_wasm_c

    dt_name = _normalize_dtype_name(dtype)
    np_dt = np.float64 if dt_name == "float64" else np.float32
    knl = (
        make_flash_attention_causal_kernel(dt_name)
        if causal
        else make_flash_attention_dense_kernel(dt_name)
    )
    st = (
        Schedule(knl, target="c")
        .split(knl.o.j, bc)
        .running(knl.o.j.outer, keep=("O", "l"))
        .offset(
            knl.s,
            by=running_max,
            keep="m",
            weights="P",
            rescale="alpha",
            dtype=np_dt,
        )
    )
    st = st.expand_reduction(st.O, over=knl.o.e)
    st = (
        st.fuse(knl.s.i, knl.o.i)
        .split(knl.s.j, bc)
        .fuse(knl.s.j.outer, knl.o.j.outer)
        .split(st.P.j, bc)
        .contract(knl.s, lambda b, h, i, j: (h, j % bc))
        .contract(st.P, lambda b, h, i, j: (h, j % bc))
        .contract(st.alpha, lambda b, h, i, t: h)
        .contract(st.m, lambda b, h, i, t: (h, t % 2))
        .contract(st.l, lambda b, h, i, t: (h, t % 2))
        .contract(st.O, lambda b, h, i, t, e: (h, t % 2, e))
    )
    return emit_wasm_c(st)


def one_slot_refusal_schedule(
    *,
    causal: bool = False,
    dtype: str = "float64",
    bc: int = 16,
) -> Schedule:
    """Intentionally invalid 1-slot contraction: ISL refuses with overwrite witness."""
    from loopty import Schedule, running_max

    dt_name = _normalize_dtype_name(dtype)
    np_dt = np.float64 if dt_name == "float64" else np.float32
    knl = (
        make_flash_attention_causal_kernel(dt_name)
        if causal
        else make_flash_attention_dense_kernel(dt_name)
    )
    st = (
        Schedule(knl, target="c")
        .split(knl.o.j, bc)
        .running(knl.o.j.outer, keep=("O", "l"))
        .offset(knl.s, by=running_max, keep="m", dtype=np_dt)
    )
    return st.contract(st.m, lambda b, h, i, t: h)


# ---------------------------------------------------------------------------
# 6. Multi-Layer LIRSchedule Warp-Role Double-Buffered FlashAttention-2
# ---------------------------------------------------------------------------


@lru_cache(maxsize=4)
def make_flash_attention_pipelined_kernel(dtype: str = "float64") -> Any:
    """Return a batched ``[B, H, N, D]`` tiled ``@kernel(non_polyhedral=True)``.

    Explicitly separates the KV tile staging region (``kv_tma_producer``) from
    the online-softmax + output-accumulation region (``mma_softmax_consumer``)
    so :func:`flash_attention_pipelined_lir_schedule` can apply ``v0.19.0``'s
    checked ``double_buffer`` + ``split_roles`` + ``parallelize_disjoint``
    transforms. Supports arbitrary ``(B, H, N, D)``, arbitrary ``(br, bc)``
    including partial trailing tiles, and runtime ``is_causal`` (0 or 1).
    """
    from lanky.prelude import Sort

    from loopty import Arr, Fin, Nat, Real, kernel, region
    from loopty.math import exp

    dt_name = _normalize_dtype_name(dtype)
    T = Real if dt_name == "float64" else Sort("float32")

    @kernel(non_polyhedral=True)
    def flash_attention_pipelined_bh(
        n_bh: Nat,
        n_seq: Nat,
        d_head: Nat,
        br: Nat,
        bc: Nat,
        is_causal: Nat,
        q: Arr[Fin[n_bh], Fin[n_seq], Fin[d_head], T],  # noqa: F821
        k: Arr[Fin[n_bh], Fin[n_seq], Fin[d_head], T],  # noqa: F821
        v: Arr[Fin[n_bh], Fin[n_seq], Fin[d_head], T],  # noqa: F821
        scale: T,
        o: Arr[Fin[n_bh], Fin[n_seq], Fin[d_head], T],  # noqa: F821
    ) -> None:
        """Batched tiled online-softmax FlashAttention with KV tile regions."""
        k_smem: Arr[Fin[n_bh], Fin[bc], Fin[d_head], T]  # noqa: F821
        v_smem: Arr[Fin[n_bh], Fin[bc], Fin[d_head], T]  # noqa: F821
        s_tile: Arr[Fin[n_bh], Fin[br], Fin[bc], T]  # noqa: F821
        m_state: Arr[Fin[n_bh], Fin[n_seq], T]  # noqa: F821
        l_state: Arr[Fin[n_bh], Fin[n_seq], T]  # noqa: F821
        n_q_tiles = (n_seq + br - 1) // br
        n_k_tiles = (n_seq + bc - 1) // bc
        # Non-polyhedral opt-in anchor (dynamic causal tile bounds & variable tiles).
        guard = 0
        while guard < 1:
            guard += 1
        for bh_init in Fin[n_bh]:
            for i_init in Fin[n_seq]:
                m_state[bh_init, i_init] = -1e30
                l_state[bh_init, i_init] = 0.0
                for e_init in Fin[d_head]:
                    o[bh_init, i_init, e_init] = 0.0
        for k_tile in Fin[n_k_tiles]:
            col0 = k_tile * bc
            k_cols = bc
            if col0 + k_cols > n_seq:
                k_cols = n_seq - col0
            with region("kv_tma_producer"):
                for bh_p in Fin[n_bh]:
                    for j in Fin[bc]:
                        if col0 + j < n_seq:
                            for e in Fin[d_head]:
                                k_smem[bh_p, j, e] = k[bh_p, col0 + j, e]
                                v_smem[bh_p, j, e] = v[bh_p, col0 + j, e]
                        else:
                            for e in Fin[d_head]:
                                k_smem[bh_p, j, e] = 0.0
                                v_smem[bh_p, j, e] = 0.0
            with region("mma_softmax_consumer"):
                for bh_c in Fin[n_bh]:
                    for q_tile in Fin[n_q_tiles]:
                        row0 = q_tile * br
                        q_rows = br
                        if row0 + q_rows > n_seq:
                            q_rows = n_seq - row0
                        # Skip strictly upper-triangular Q-tiles under causal mask.
                        skip_tile = 0
                        if is_causal > 0:
                            if row0 + q_rows - 1 < col0:
                                skip_tile = 1
                        if skip_tile == 0:
                            for ri in Fin[q_rows]:
                                i_global = row0 + ri
                                eff_cols = k_cols
                                if is_causal > 0:
                                    if i_global + 1 < col0 + eff_cols:
                                        if i_global + 1 <= col0:
                                            eff_cols = 0
                                        else:
                                            eff_cols = i_global + 1 - col0
                                if eff_cols > 0:
                                    m_old = m_state[bh_c, i_global]
                                    m_new = m_old
                                    for j in Fin[eff_cols]:
                                        dot = 0.0
                                        for e in Fin[d_head]:
                                            dot = (
                                                dot
                                                + q[bh_c, i_global, e]
                                                * k_smem[bh_c, j, e]
                                            )
                                        sv = scale * dot
                                        s_tile[bh_c, ri, j] = sv
                                        if sv > m_new:
                                            m_new = sv
                                    alpha = 0.0
                                    if l_state[bh_c, i_global] > 0.0:
                                        alpha = exp(m_old - m_new)
                                    l_new = alpha * l_state[bh_c, i_global]
                                    for e in Fin[d_head]:
                                        o[bh_c, i_global, e] = (
                                            alpha * o[bh_c, i_global, e]
                                        )
                                    for j in Fin[eff_cols]:
                                        w = exp(s_tile[bh_c, ri, j] - m_new)
                                        l_new = l_new + w
                                        for e in Fin[d_head]:
                                            o[bh_c, i_global, e] = (
                                                o[bh_c, i_global, e]
                                                + w * v_smem[bh_c, j, e]
                                            )
                                    m_state[bh_c, i_global] = m_new
                                    l_state[bh_c, i_global] = l_new
        for bh_fin in Fin[n_bh]:
            for i_fin in Fin[n_seq]:
                inv_l = 1.0 / l_state[bh_fin, i_fin]
                for e_fin in Fin[d_head]:
                    o[bh_fin, i_fin, e_fin] = o[bh_fin, i_fin, e_fin] * inv_l

    return flash_attention_pipelined_bh


@lru_cache(maxsize=16)
def flash_attention_pipelined_lir_schedule(
    *,
    dtype: str = "float64",
    stages: int = 2,
    parallel: bool = True,
) -> Schedule:
    """Build the ``v0.19.0`` multi-layer ``LIRSchedule`` for FlashAttention-2.

    Applies:
    1. ``double_buffer("k_tile", "k_smem", stages=stages)``
    2. ``double_buffer("k_tile", "v_smem", stages=stages)``
    3. ``split_roles("k_tile", producer="kv_tma_producer",
       consumer="mma_softmax_consumer", barrier_stages=stages)``
    4. Optional ``parallelize_disjoint("bh_c")`` across ``B * H`` independent heads.
    """
    from loopty import Schedule

    knl = make_flash_attention_pipelined_kernel(_normalize_dtype_name(dtype))
    sched = (
        Schedule(knl)
        .double_buffer("k_tile", "k_smem", stages=stages)
        .double_buffer("k_tile", "v_smem", stages=stages)
        .split_roles(
            "k_tile",
            producer="kv_tma_producer",
            consumer="mma_softmax_consumer",
            barrier_stages=stages,
        )
    )
    if parallel:
        sched = sched.parallelize_disjoint("bh_c")
    return sched


@lru_cache(maxsize=32)
def _compiled_polyhedral_cpu(
    causal: bool,
    dtype_name: str,
    br: int,
    bc: int,
    parallel_rows: bool,
    exactness: str,
) -> Any:
    sched = flash_attention_cpu_schedule(
        causal=causal,
        dtype=dtype_name,
        br=br,
        bc=bc,
        parallel_rows=parallel_rows,
        exactness=exactness,
    )
    return sched.compiled()


@lru_cache(maxsize=8)
def _compiled_lir_pipelined(dtype_name: str, stages: int, parallel: bool) -> Any:
    sched = flash_attention_pipelined_lir_schedule(
        dtype=dtype_name, stages=stages, parallel=parallel
    )
    return sched.compile("c", preset="cpu_fast")


def flash_attention_forward(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    scale: float | None = None,
    causal: bool = False,
    br: int = 4,
    bc: int = 32,
    mode: str = "polyhedral",
    parallel: bool = True,
    stages: int = 2,
    exactness: str = "reassoc",
) -> np.ndarray:
    """Run compiled Loopty FlashAttention-2 on CPU for ``(B, H, N, D)`` inputs.

    Parameters
    ----------
    q, k, v:
        Floating arrays of shape ``(B, H, N, D)`` in ``float64`` or ``float32``.
    scale:
        Attention scale factor (defaults to ``1 / sqrt(D)``).
    causal:
        If ``True``, apply causal mask ``j <= i``.
    br, bc:
        Query row tile size ``Br`` and key/value column tile size ``Bc``.
    mode:
        ``"polyhedral"`` executes the ISL-derived polyhedral ``Schedule``
        (:func:`flash_attention_cpu_schedule`); ``"lir_pipelined"`` executes
        the multi-layer ``LIRSchedule`` with ``double_buffer`` + ``split_roles``
        (:func:`flash_attention_pipelined_lir_schedule`).
    """
    q_arr = np.ascontiguousarray(q)
    if q_arr.dtype not in (np.float32, np.float64):
        q_arr = q_arr.astype(np.float64)
    dt = q_arr.dtype
    dt_name = _normalize_dtype_name(dt)
    k_arr = np.ascontiguousarray(k, dtype=dt)
    v_arr = np.ascontiguousarray(v, dtype=dt)
    if q_arr.ndim != 4 or k_arr.shape != q_arr.shape or v_arr.shape != q_arr.shape:
        raise ValueError(
            "q, k, v must all have matching 4D shape (B, H, N, D); "
            f"got {q_arr.shape}, {k_arr.shape}, {v_arr.shape}"
        )
    batch, heads, seq_len, head_dim = q_arr.shape
    sc = (1.0 / math.sqrt(head_dim)) if scale is None else float(scale)
    out = np.full_like(q_arr, np.nan)

    if mode == "polyhedral":
        fn = _compiled_polyhedral_cpu(
            causal, dt_name, br, bc, parallel, exactness
        )
        fn(q=q_arr, k=k_arr, v=v_arr, scale=dt.type(sc), o=out)
        return out

    if mode == "lir_pipelined":
        fn = _compiled_lir_pipelined(dt_name, stages, parallel)
        n_bh = batch * heads
        q3 = q_arr.reshape(n_bh, seq_len, head_dim)
        k3 = k_arr.reshape(n_bh, seq_len, head_dim)
        v3 = v_arr.reshape(n_bh, seq_len, head_dim)
        o3 = out.reshape(n_bh, seq_len, head_dim)
        fn(
            n_bh,
            seq_len,
            head_dim,
            br,
            bc,
            1 if causal else 0,
            q3,
            k3,
            v3,
            dt.type(sc),
            o3,
        )
        return out

    raise ValueError(
        f"mode must be 'polyhedral' or 'lir_pipelined', got {mode!r}"
    )
