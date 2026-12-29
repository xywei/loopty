# ruff: noqa: F821
"""Comprehensive offline verification for Loopty's SOTA CUDA PTX primitives.

Covers:
1. Lazy-import boundary (zero heavy top-level imports for all new CUDA modules).
2. Checked CuTe XOR swizzle layouts (exact involution/bijection + 32-bank
   conflict checking + CUDA helper emission + ``loopty.backends.cuda.hw_layout`` proof).
3. Bit-exact Python hardware simulation against FP64 NumPy references (< 1e-4):
   - Multi-warp ``mma.sync.m16n8k16`` + ``ldmatrix.x4`` + XOR-swizzled SMEM +
     warp-quad online softmax + in-register ``P``-pack + ``ldmatrix.x4.trans``
     across ``dense``, ``causal``, ``sliding_window(W=128)``, and ``sink[h]``.
   - Multi-warp FP64 ``mma.sync.m8n8k4`` DMMA GEMM (``NN`` and ``NT``).
   - Hopper ``sm_90a`` 64-bit shared-memory matrix descriptor bitfields,
     128-thread ``wgmma.m64n64k16`` SS/RS attention simulation, and formal
     ``mbarrier`` circular buffer protocol safety (zero RAW/WAR/deadlock).
   - FP16/BF16 ``half8`` (128-bit ``uint4``) Split-K Decode + Register-Broadcast
     GQA (Stage 1 + Stage 2) across ``group_size in (1, 2, 4, 8)``,
     ``dense`` & ``sliding_window(W=128)``, and ``sink[h]``.
4. Unconditional TCB default-deny domain-contract gate refusals on EVERY emitter
   (even with ``verify=False``).
5. Emitted CUDA C++ syntax, PTX instruction presence, automatic ``sm_90a``
   fallback, and optional ``nvcc --ptx`` compilation when ``nvcc`` is present.
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from loopty import Arr, Dim, Fin, Nat, Sigma, Where, kernel, reduce_sum
from loopty.backends.cuda import (
    SwizzleLayout,
    cp_async_swizzle_preamble,
    decode_smem_desc,
    dmma_m8n8k4_coords,
    emit_decode_fp16_gqa_cuda,
    emit_dmma_multiwarp_cuda,
    emit_fa2_mma_sync_cuda,
    emit_fa3_wgmma_cuda,
    encode_smem_desc,
    ldmatrix_x4_a_addr_coords,
    ldmatrix_x4_k_addr_coords,
    mma_m16n8k16_a_coords,
    mma_m16n8k16_b_coords,
    mma_m16n8k16_c_coords,
    supports_wgmma_arch,
    swizzle_cuda_preamble,
    verify_mbarrier_ring_protocol,
    wgmma_m64n64k16_c_coords,
    wgmma_ptx_preamble,
)
from loopty.math import exp
from loopty.verify.tcb_gate import UnsupportedTemplateLowering

B = Dim("B")
H = Dim("H")
N = Dim("N")
M = Dim("M")
K = Dim("K")
D = Dim("D")
WIN_CONST = 128


# {{{ Test kernels (canonical & adversarial masks)


@kernel
def _dense_attn(
    q: Arr[Fin[B], Fin[4 * H], Fin[N], Fin[D], np.float32],
    k: Arr[Fin[B], Fin[H], Fin[N], Fin[D], np.float32],
    v: Arr[Fin[B], Fin[H], Fin[N], Fin[D], np.float32],
    sink: Arr[Fin[4 * H], np.float32],
    scale: np.float32,
    o: Arr[Fin[B], Fin[4 * H], Fin[N], Fin[D], np.float32],
):
    s: Arr[Fin[B], Fin[4 * H], Fin[N], Fin[N], np.float32]
    for b, h, i, j in s.dom:
        s[b, h, i, j] = scale * reduce_sum(
            q[b, h, i, e] * k[b, h // 4, j, e] for e in q.dom[b, h, i]
        )
    for b, h, i, e in o.dom:
        o[b, h, i, e] = reduce_sum(
            exp(s[b, h, i, j]) * v[b, h // 4, j, e] for j in s.dom[b, h, i]
        ) / (exp(sink[h]) + reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i]))


@kernel
def _causal_attn(
    q: Arr[Fin[B], Fin[4 * H], Fin[N], Fin[D], np.float32],
    k: Arr[Fin[B], Fin[H], Fin[N], Fin[D], np.float32],
    v: Arr[Fin[B], Fin[H], Fin[N], Fin[D], np.float32],
    sink: Arr[Fin[4 * H], np.float32],
    scale: np.float32,
    o: Arr[Fin[B], Fin[4 * H], Fin[N], Fin[D], np.float32],
):
    s: Arr[
        Where[b : Fin[B], h : Fin[4 * H], i : Fin[N], j : Fin[N], j <= i],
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
def _sliding_window_attn(
    q: Arr[Fin[B], Fin[4 * H], Fin[N], Fin[D], np.float32],
    k: Arr[Fin[B], Fin[H], Fin[N], Fin[D], np.float32],
    v: Arr[Fin[B], Fin[H], Fin[N], Fin[D], np.float32],
    sink: Arr[Fin[4 * H], np.float32],
    scale: np.float32,
    o: Arr[Fin[B], Fin[4 * H], Fin[N], Fin[D], np.float32],
):
    s: Arr[
        Where[
            b : Fin[B],
            h : Fin[4 * H],
            i : Fin[N],
            j : Fin[N],
            i - WIN_CONST < j,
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
def _dense_gemm_f64(
    a: Arr[Fin[M], Fin[K], np.float64],
    b: Arr[Fin[K], Fin[N], np.float64],
    c: Arr[Fin[M], Fin[N], np.float64],
):
    for i, j in c.dom:
        c[i, j] = reduce_sum(a[i, r] * b[r, j] for r in a.dom[i])


@kernel
def _batched_gemm_nt_f64(
    a: Arr[Fin[B], Fin[M], Fin[K], np.float64],
    b: Arr[Fin[B], Fin[N], Fin[K], np.float64],
    c: Arr[Fin[B], Fin[M], Fin[N], np.float64],
):
    for t, i, j in c.dom:
        c[t, i, j] = reduce_sum(a[t, i, r] * b[t, j, r] for r in a.dom[t, i])


@kernel
def _bad_upper_tri(
    a: Arr[Where[i : Fin[N], j : Fin[N], j >= i], np.float32],
    out: Arr[Fin[N], np.float32],
):
    for i in out.dom:
        out[i] = reduce_sum(a[i, j] for j in a.dom[i])


@kernel
def _bad_even_cols(
    a: Arr[Where[i : Fin[N], j : Fin[N], j % 2 == 0], np.float32],
    out: Arr[Fin[N], np.float32],
):
    for i in out.dom:
        out[i] = reduce_sum(a[i, j] for j in a.dom[i])


@kernel
def _bad_bidir_window(
    a: Arr[Where[i : Fin[N], j : Fin[N], i - 8 < j, j < i + 8], np.float32],
    out: Arr[Fin[N], np.float32],
):
    for i in out.dom:
        out[i] = reduce_sum(a[i, j] for j in a.dom[i])


@kernel
def _bad_sigma_ragged(
    a: Arr[Sigma[i : Fin[N], Fin[2 * i + 1]], np.float32],
    out: Arr[Fin[N], np.float32],
):
    for i in out.dom:
        out[i] = reduce_sum(a[i, j] for j in a.dom[i])


@kernel
def _bad_data_ragged(
    cnt: Arr[Fin[N], Nat],
    val: Arr[Fin[N], Fin[cnt], np.float32],
    out: Arr[Fin[N], np.float32],
):
    for i in out.dom:
        out[i] = reduce_sum(val[i, j] for j in val.dom[i])


@kernel
def _bad_stmt_guard(
    a: Arr[Fin[N], Fin[N], np.float32],
    b: Arr[Fin[N], Fin[N], np.float32],
):
    for i, j in b.dom:
        if i != j:
            b[i, j] = a[i, j]


@kernel
def _bad_red_guard(
    a: Arr[Fin[N], Fin[N], np.float32],
    out: Arr[Fin[N], np.float32],
):
    for i in out.dom:
        out[i] = reduce_sum(a[i, j] for j in a.dom[i] if j % 2 == 0)


# }}}


# {{{ 1. Lazy-import boundary


def test_sota_cuda_modules_zero_heavy_top_level_imports() -> None:
    """Importing the new CUDA modules must never pull in heavy dependencies."""
    probe = """import sys
import loopty.backends.cuda
import loopty.backends.cuda.swizzle
import loopty.backends.cuda.mma_ptx
import loopty.backends.cuda.tma_wgmma
import loopty.backends.cuda.decode_fp16
bad = [m for m in ("numpy", "islpy", "loopy", "pyopencl", "lanky") if m in sys.modules]
assert not bad, bad
for sym in (
    "SwizzleLayout",
    "emit_fa2_mma_sync_cuda",
    "emit_dmma_multiwarp_cuda",
    "emit_fa3_wgmma_cuda",
    "emit_decode_fp16_gqa_cuda",
    "encode_smem_desc",
    "verify_mbarrier_ring_protocol",
):
    assert hasattr(loopty.backends.cuda, sym), sym
bad2 = [m for m in ("numpy", "islpy", "loopy", "pyopencl", "lanky") if m in sys.modules]
assert not bad2, bad2
"""
    env = dict(os.environ)
    src_root = str(Path(__file__).resolve().parents[1] / "src")
    env["PYTHONPATH"] = (
        f"{src_root}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_root
    )
    subprocess.run([sys.executable, "-c", probe], check=True, env=env)


# }}}


# {{{ 2. Checked CuTe XOR Swizzle


def test_swizzle_layout_bijection_and_bank_conflicts() -> None:
    # Unswizzled 64-col FP16 tile has 8-way bank conflicts on 8-row ldmatrix reads.
    unswizzled = SwizzleLayout(bits=0, base=3, shift=0, cols=64, elem_bytes=2)
    assert unswizzled.check_bijection(64)
    unsw_banks = unswizzled.check_bank_conflicts(64)
    assert unsw_banks["row_ways"] == 1
    assert unsw_banks["col_ways"] == 8
    assert unsw_banks["conflict_free"] is False

    # All standard CuTe swizzles must be exact involutions and 1-way bank-conflict-free.
    for layout in (
        SwizzleLayout.smem_128b_f16(64),
        SwizzleLayout.smem_128b_f16(128),
        SwizzleLayout.smem_64b_f16(32),
        SwizzleLayout.smem_32b_f16(16),
        SwizzleLayout.smem_fp64(16),
    ):
        assert layout.check_bijection(64), layout
        banks = layout.check_bank_conflicts(64)
        assert banks["row_ways"] == 1, (layout, banks)
        assert banks["col_ways"] == 1, (layout, banks)
        assert banks["conflict_free"] is True, (layout, banks)

    # Emitted CUDA helpers contain swizzle_offset_<B>_<M>_<S> & cp.async primitives.
    sw128 = SwizzleLayout.smem_128b_f16(64)
    _, sw_code = swizzle_cuda_preamble(sw128)
    expected_sig = (
        "__device__ __forceinline__ int swizzle_offset_3_3_3(int row, int col)"
    )
    assert expected_sig in sw_code

    _, cp_code = cp_async_swizzle_preamble(sw128)
    assert "cp.async.cg.shared.global" in cp_code
    assert "cp_async_commit_group()" in cp_code
    assert "cp_async_wait_group()" in cp_code
    assert "cp_async_load_tile_swizzled_3_3_3" in cp_code


def test_swizzle_hw_layout_verification() -> None:
    sw = SwizzleLayout.smem_128b_f16(64)
    spec = sw.to_spec()
    assert (spec.bits, spec.base, spec.shift) == (3, 4, 7)
    assert sw.check_bijection(64) is True
    res = sw.check_bank_conflicts(64)
    assert res["spec"] == spec
    assert res["row_ways"] == 1
    assert res["col_ways"] == 1
    assert res["max_ways"] == 1
    assert res["conflict_free"] is True
    assert res["bank_fact"].status.name == "DECIDED"


# }}}


# {{{ 3. Bit-Exact Python Hardware Simulations vs FP64 NumPy Reference


def _np_reference_attention_f64(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    scale: float,
    mask: str,
    window: int | None = None,
    sink: float = -math.inf,
) -> np.ndarray:
    """Exact FP64 reference attention with dense/causal/sliding_window and sink."""
    q64 = q.astype(np.float64)
    k64 = k.astype(np.float64)
    v64 = v.astype(np.float64)
    n_q, _d = q64.shape
    n_kv = k64.shape[0]
    scores = (q64 @ k64.T) * float(scale)

    row_idx = np.arange(n_q)[:, None]
    col_idx = np.arange(n_kv)[None, :]
    if mask == "dense":
        valid = np.ones((n_q, n_kv), dtype=bool)
    elif mask == "causal":
        valid = col_idx <= row_idx
    elif mask == "sliding_window":
        assert window is not None
        valid = (col_idx <= row_idx) & (col_idx > row_idx - window)
    else:
        raise ValueError(mask)

    scores_masked = np.where(valid, scores, -np.inf)
    row_max = np.max(scores_masked, axis=1)
    if not (math.isinf(sink) and sink < 0):
        row_max = np.maximum(row_max, sink)

    probs = np.where(valid, np.exp(scores_masked - row_max[:, None]), 0.0)
    denom = np.sum(probs, axis=1)
    if not (math.isinf(sink) and sink < 0):
        denom = denom + np.exp(sink - row_max)

    out = np.zeros_like(q64)
    nz = denom > 0.0
    out[nz] = (probs[nz] @ v64) / denom[nz, None]
    return out


def _sim_ldmatrix_x4(
    smem: np.ndarray,
    lane_ptrs: list[int],
    *,
    trans: bool = False,
) -> np.ndarray:
    """Bit-exact simulation of ``ldmatrix.sync.aligned.m8n8.x4[.trans].shared.b16``.

    ``smem`` is a flat 1D FP16 array; ``lane_ptrs[lane]`` is the starting element
    offset of the 8-element (16B) row supplied by ``lane in 0..31``.
    Returns shape ``(32, 4, 2)`` (lane, reg_idx 0..3, pair_idx 0..1).
    """
    mats = np.zeros((4, 8, 8), dtype=np.float16)
    for m in range(4):
        for r in range(8):
            ptr = lane_ptrs[m * 8 + r]
            mats[m, r, :] = smem[ptr : ptr + 8]
    if trans:
        mats = np.transpose(mats, (0, 2, 1))
    regs = np.zeros((32, 4, 2), dtype=np.float16)
    for lane in range(32):
        g = lane >> 2
        t = lane & 3
        for m in range(4):
            regs[lane, m, 0] = mats[m, g, t * 2]
            regs[lane, m, 1] = mats[m, g, t * 2 + 1]
    return regs


def _sim_mma_m16n8k16(
    a_regs: np.ndarray,
    b_regs: np.ndarray,
    c_regs: np.ndarray,
) -> np.ndarray:
    """Bit-exact simulation of ``mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32``."""
    a_mat = np.zeros((16, 16), dtype=np.float32)
    b_mat = np.zeros((16, 8), dtype=np.float32)
    c_mat = np.zeros((16, 8), dtype=np.float32)
    for lane in range(32):
        for r_idx, ((r0, c0), (r1, c1)) in enumerate(mma_m16n8k16_a_coords(lane)):
            a_mat[r0, c0] = float(a_regs[lane, r_idx, 0])
            a_mat[r1, c1] = float(a_regs[lane, r_idx, 1])
        for r_idx, ((k0, n0), (k1, n1)) in enumerate(mma_m16n8k16_b_coords(lane)):
            b_mat[k0, n0] = float(b_regs[lane, r_idx, 0])
            b_mat[k1, n1] = float(b_regs[lane, r_idx, 1])
        for r_idx, (cr, cc) in enumerate(mma_m16n8k16_c_coords(lane)):
            c_mat[cr, cc] = float(c_regs[lane, r_idx])
    d_mat = (a_mat @ b_mat + c_mat).astype(np.float32)
    d_regs = np.zeros((32, 4), dtype=np.float32)
    for lane in range(32):
        for r_idx, (cr, cc) in enumerate(mma_m16n8k16_c_coords(lane)):
            d_regs[lane, r_idx] = d_mat[cr, cc]
    return d_regs


def _sim_fa2_mma_sync_cta(
    q_f16: np.ndarray,
    k_f16: np.ndarray,
    v_f16: np.ndarray,
    *,
    scale: float,
    mask: str,
    window: int | None = None,
    sink: float = -math.inf,
    block_r: int = 64,
    block_c: int = 32,
    n_warps: int = 4,
) -> np.ndarray:
    """Bit-exact Python simulation of ``emit_fa2_mma_sync_cuda``."""
    n_q, d = q_f16.shape
    n_kv = k_f16.shape[0]
    swizzle = SwizzleLayout.smem_128b_f16(cols=d)
    warp_m_tiles = block_r // (16 * n_warps)
    d_tiles_16 = d // 16
    d_tiles_8 = d // 8
    bc_tiles_16 = block_c // 16
    bc_tiles_8 = block_c // 8
    log2e = np.float32(1.4426950408889634)

    out = np.zeros((n_q, d), dtype=np.float32)

    for q_row_base in range(0, n_q, block_r):
        # Stage Q into XOR-swizzled shared memory.
        q_smem = np.zeros(block_r * d, dtype=np.float16)
        for r in range(block_r):
            if q_row_base + r < n_q:
                for c in range(0, d, 8):
                    off = swizzle.offset(r, c)
                    q_smem[off : off + 8] = q_f16[q_row_base + r, c : c + 8]

        # Compute exact KV tile bounds matching emitted CUDA.
        n_blocks = (n_kv + block_c - 1) // block_c
        if mask == "dense":
            blk_start, blk_end = 0, n_blocks
        elif mask == "causal":
            blk_start = 0
            blk_end = min(n_blocks, (q_row_base + block_r - 1) // block_c + 1)
        else:
            assert window is not None
            min_col = q_row_base - window + 1
            blk_start = (min_col // block_c) if min_col > 0 else 0
            blk_end = min(n_blocks, (q_row_base + block_r - 1) // block_c + 1)

        # Simulate each warp independently (matching warp-level registers).
        for warp_id in range(n_warps):
            warp_row_base = warp_id * warp_m_tiles * 16
            q_reg = np.zeros((warp_m_tiles, d_tiles_16, 32, 4, 2), dtype=np.float16)
            for wm in range(warp_m_tiles):
                for dt in range(d_tiles_16):
                    ptrs = []
                    for lane in range(32):
                        lr, lc = ldmatrix_x4_a_addr_coords(lane)
                        ptrs.append(
                            swizzle.offset(warp_row_base + wm * 16 + lr, dt * 16 + lc)
                        )
                    q_reg[wm, dt] = _sim_ldmatrix_x4(q_smem, ptrs, trans=False)

            o_reg = np.zeros((warp_m_tiles, d_tiles_8, 32, 4), dtype=np.float32)
            m_top = np.full((warp_m_tiles, 32), sink, dtype=np.float32)
            m_bot = np.full((warp_m_tiles, 32), sink, dtype=np.float32)
            l_init = 0.0 if (math.isinf(sink) and sink < 0) else 1.0
            l_top = np.full((warp_m_tiles, 32), l_init, dtype=np.float32)
            l_bot = np.full((warp_m_tiles, 32), l_init, dtype=np.float32)

            for blk in range(blk_start, blk_end):
                kv_row = blk * block_c
                k_smem = np.zeros(block_c * d, dtype=np.float16)
                v_smem = np.zeros(block_c * d, dtype=np.float16)
                for r in range(block_c):
                    if kv_row + r < n_kv:
                        for c in range(0, d, 8):
                            off = swizzle.offset(r, c)
                            k_smem[off : off + 8] = k_f16[kv_row + r, c : c + 8]
                            v_smem[off : off + 8] = v_f16[kv_row + r, c : c + 8]

                # Phase 1: S = Q @ K^T
                s_reg = np.zeros((warp_m_tiles, bc_tiles_8, 32, 4), dtype=np.float32)
                for dt in range(d_tiles_16):
                    for nb2 in range(bc_tiles_16):
                        ptrs = []
                        for lane in range(32):
                            kr, kc = ldmatrix_x4_k_addr_coords(lane)
                            ptrs.append(
                                swizzle.offset(nb2 * 16 + kr, dt * 16 + kc)
                            )
                        kb = _sim_ldmatrix_x4(k_smem, ptrs, trans=False)
                        for wm in range(warp_m_tiles):
                            s_reg[wm, 2 * nb2] = _sim_mma_m16n8k16(
                                q_reg[wm, dt], kb[:, 0:2, :], s_reg[wm, 2 * nb2]
                            )
                            s_reg[wm, 2 * nb2 + 1] = _sim_mma_m16n8k16(
                                q_reg[wm, dt], kb[:, 2:4, :], s_reg[wm, 2 * nb2 + 1]
                            )

                # Phase 2: Warp-quad online softmax + in-register P packing
                p_reg = np.zeros(
                    (warp_m_tiles, bc_tiles_16, 32, 4, 2), dtype=np.float16
                )
                for wm in range(warp_m_tiles):
                    m_tile_top = np.full(32, -np.inf, dtype=np.float32)
                    m_tile_bot = np.full(32, -np.inf, dtype=np.float32)
                    for lane in range(32):
                        g = lane >> 2
                        t = lane & 3
                        r_top = q_row_base + warp_row_base + wm * 16 + g
                        r_bot = r_top + 8
                        for nt in range(bc_tiles_8):
                            for pair_off, idx_t, idx_b in ((0, 0, 2), (1, 1, 3)):
                                cg = kv_row + nt * 8 + t * 2 + pair_off
                                if mask == "dense":
                                    vt = cg < n_kv
                                    vb = cg < n_kv
                                elif mask == "causal":
                                    vt = cg <= r_top and cg < n_kv
                                    vb = cg <= r_bot and cg < n_kv
                                else:
                                    assert window is not None
                                    vt = (
                                        cg <= r_top
                                        and cg > r_top - window
                                        and cg < n_kv
                                    )
                                    vb = (
                                        cg <= r_bot
                                        and cg > r_bot - window
                                        and cg < n_kv
                                    )
                                s_reg[wm, nt, lane, idx_t] = (
                                    np.float32(s_reg[wm, nt, lane, idx_t] * scale)
                                    if vt
                                    else np.float32(-np.inf)
                                )
                                if vt:
                                    m_tile_top[lane] = max(
                                        m_tile_top[lane], s_reg[wm, nt, lane, idx_t]
                                    )
                                s_reg[wm, nt, lane, idx_b] = (
                                    np.float32(s_reg[wm, nt, lane, idx_b] * scale)
                                    if vb
                                    else np.float32(-np.inf)
                                )
                                if vb:
                                    m_tile_bot[lane] = max(
                                        m_tile_bot[lane], s_reg[wm, nt, lane, idx_b]
                                    )

                    # Exact 2-step warp-quad butterfly __shfl_xor_sync(..., 1), (..., 2)
                    for xor_step in (1, 2):
                        m_tile_top = np.maximum(
                            m_tile_top, m_tile_top[np.arange(32) ^ xor_step]
                        )
                        m_tile_bot = np.maximum(
                            m_tile_bot, m_tile_bot[np.arange(32) ^ xor_step]
                        )

                    m_new_top = np.maximum(m_top[wm], m_tile_top)
                    m_new_bot = np.maximum(m_bot[wm], m_tile_bot)
                    with np.errstate(invalid="ignore"):
                        alpha_top = np.where(
                            m_new_top > m_top[wm],
                            np.exp2((m_top[wm] - m_new_top) * log2e),
                            np.float32(1.0),
                        ).astype(np.float32)
                        alpha_bot = np.where(
                            m_new_bot > m_bot[wm],
                            np.exp2((m_bot[wm] - m_new_bot) * log2e),
                            np.float32(1.0),
                        ).astype(np.float32)

                    o_reg[wm, :, :, 0] *= alpha_top[None, :]
                    o_reg[wm, :, :, 1] *= alpha_top[None, :]
                    o_reg[wm, :, :, 2] *= alpha_bot[None, :]
                    o_reg[wm, :, :, 3] *= alpha_bot[None, :]

                    l_tile_top = np.zeros(32, dtype=np.float32)
                    l_tile_bot = np.zeros(32, dtype=np.float32)
                    for ks in range(bc_tiles_16):
                        nt0, nt1 = 2 * ks, 2 * ks + 1
                        with np.errstate(invalid="ignore"):
                            p00 = np.where(
                                np.isfinite(s_reg[wm, nt0, :, 0]),
                                np.exp2((s_reg[wm, nt0, :, 0] - m_new_top) * log2e),
                                0.0,
                            ).astype(np.float32)
                            p01 = np.where(
                                np.isfinite(s_reg[wm, nt0, :, 1]),
                                np.exp2((s_reg[wm, nt0, :, 1] - m_new_top) * log2e),
                                0.0,
                            ).astype(np.float32)
                            p02 = np.where(
                                np.isfinite(s_reg[wm, nt0, :, 2]),
                                np.exp2((s_reg[wm, nt0, :, 2] - m_new_bot) * log2e),
                                0.0,
                            ).astype(np.float32)
                            p03 = np.where(
                                np.isfinite(s_reg[wm, nt0, :, 3]),
                                np.exp2((s_reg[wm, nt0, :, 3] - m_new_bot) * log2e),
                                0.0,
                            ).astype(np.float32)
                            p10 = np.where(
                                np.isfinite(s_reg[wm, nt1, :, 0]),
                                np.exp2((s_reg[wm, nt1, :, 0] - m_new_top) * log2e),
                                0.0,
                            ).astype(np.float32)
                            p11 = np.where(
                                np.isfinite(s_reg[wm, nt1, :, 1]),
                                np.exp2((s_reg[wm, nt1, :, 1] - m_new_top) * log2e),
                                0.0,
                            ).astype(np.float32)
                            p12 = np.where(
                                np.isfinite(s_reg[wm, nt1, :, 2]),
                                np.exp2((s_reg[wm, nt1, :, 2] - m_new_bot) * log2e),
                                0.0,
                            ).astype(np.float32)
                            p13 = np.where(
                                np.isfinite(s_reg[wm, nt1, :, 3]),
                                np.exp2((s_reg[wm, nt1, :, 3] - m_new_bot) * log2e),
                                0.0,
                            ).astype(np.float32)

                        l_tile_top += p00 + p01 + p10 + p11
                        l_tile_bot += p02 + p03 + p12 + p13

                        p_reg[wm, ks, :, 0, 0] = p00.astype(np.float16)
                        p_reg[wm, ks, :, 0, 1] = p01.astype(np.float16)
                        p_reg[wm, ks, :, 1, 0] = p02.astype(np.float16)
                        p_reg[wm, ks, :, 1, 1] = p03.astype(np.float16)
                        p_reg[wm, ks, :, 2, 0] = p10.astype(np.float16)
                        p_reg[wm, ks, :, 2, 1] = p11.astype(np.float16)
                        p_reg[wm, ks, :, 3, 0] = p12.astype(np.float16)
                        p_reg[wm, ks, :, 3, 1] = p13.astype(np.float16)

                    for xor_step in (1, 2):
                        l_tile_top = l_tile_top + l_tile_top[np.arange(32) ^ xor_step]
                        l_tile_bot = l_tile_bot + l_tile_bot[np.arange(32) ^ xor_step]

                    m_top[wm] = m_new_top
                    m_bot[wm] = m_new_bot
                    l_top[wm] = l_top[wm] * alpha_top + l_tile_top
                    l_bot[wm] = l_bot[wm] * alpha_bot + l_tile_bot

                # Phase 3: O += P @ V via ldmatrix.x4.trans
                for ks in range(bc_tiles_16):
                    for dt2 in range(d_tiles_16):
                        ptrs = []
                        for lane in range(32):
                            vr, vc = ldmatrix_x4_a_addr_coords(lane)
                            ptrs.append(
                                swizzle.offset(ks * 16 + vr, dt2 * 16 + vc)
                            )
                        vb = _sim_ldmatrix_x4(v_smem, ptrs, trans=True)
                        for wm in range(warp_m_tiles):
                            o_reg[wm, 2 * dt2] = _sim_mma_m16n8k16(
                                p_reg[wm, ks], vb[:, 0:2, :], o_reg[wm, 2 * dt2]
                            )
                            o_reg[wm, 2 * dt2 + 1] = _sim_mma_m16n8k16(
                                p_reg[wm, ks], vb[:, 2:4, :], o_reg[wm, 2 * dt2 + 1]
                            )

            # Direct register-to-global epilogue
            for wm in range(warp_m_tiles):
                for lane in range(32):
                    g = lane >> 2
                    t = lane & 3
                    r_top = q_row_base + warp_row_base + wm * 16 + g
                    r_bot = r_top + 8
                    inv_t = (1.0 / l_top[wm, lane]) if l_top[wm, lane] > 0 else 0.0
                    inv_b = (1.0 / l_bot[wm, lane]) if l_bot[wm, lane] > 0 else 0.0
                    for dt in range(d_tiles_8):
                        col = dt * 8 + t * 2
                        if r_top < n_q:
                            out[r_top, col] = o_reg[wm, dt, lane, 0] * inv_t
                            out[r_top, col + 1] = o_reg[wm, dt, lane, 1] * inv_t
                        if r_bot < n_q:
                            out[r_bot, col] = o_reg[wm, dt, lane, 2] * inv_b
                            out[r_bot, col + 1] = o_reg[wm, dt, lane, 3] * inv_b

    return out


@pytest.mark.parametrize(
    "mask,window,sink",
    [
        ("dense", None, -math.inf),
        ("causal", None, -math.inf),
        ("causal", None, 0.5),
        ("sliding_window", 128, -math.inf),
        ("sliding_window", 128, -0.25),
    ],
)
def test_bit_exact_fa2_mma_sync_simulation(
    mask: str, window: int | None, sink: float
) -> None:
    """Bit-exact mma.sync.m16n8k16 + ldmatrix.x4 + swizzle FA2 matches FP64 < 1e-4."""
    rng = np.random.default_rng(42)
    n_seq, d = 192, 64
    scale = 1.0 / math.sqrt(d)
    # Use FP16-quantized realistic activations so numerical diff measures only
    # online-softmax / FP16-P rounding, verifying zero indexing/layout bugs.
    q = (rng.standard_normal((n_seq, d)) * 0.25).astype(np.float16)
    k = (rng.standard_normal((n_seq, d)) * 0.25).astype(np.float16)
    v = (rng.standard_normal((n_seq, d)) * 0.25).astype(np.float16)

    ref = _np_reference_attention_f64(
        q, k, v, scale=scale, mask=mask, window=window, sink=sink
    )
    sim = _sim_fa2_mma_sync_cta(
        q,
        k,
        v,
        scale=scale,
        mask=mask,
        window=window,
        sink=sink,
        block_r=64,
        block_c=32,
        n_warps=4,
    )
    err = float(np.max(np.abs(sim.astype(np.float64) - ref)))
    assert np.all(np.isfinite(sim))
    assert err < 1e-4, f"FA2 sim error {err:.2e} for mask={mask}, sink={sink}"


@pytest.mark.parametrize("trans_b", [False, True])
def test_bit_exact_dmma_m8n8k4_simulation(trans_b: bool) -> None:
    """Bit-exact multi-warp FP64 mma.sync.m8n8k4 DMMA GEMM matches FP64 < 1e-12."""
    rng = np.random.default_rng(7)
    m_dim, n_dim, k_dim = 64, 64, 32
    a = rng.standard_normal((m_dim, k_dim)).astype(np.float64)
    b = (
        rng.standard_normal((n_dim, k_dim)).astype(np.float64)
        if trans_b
        else rng.standard_normal((k_dim, n_dim)).astype(np.float64)
    )
    ref = a @ b.T if trans_b else a @ b

    # Simulate 2x2 warps owning 32x32 tiles (4x4 m8n8k4 tiles per warp), block_k=16.
    block_k = 16
    a_stride = block_k + 2
    b_stride = (block_k + 2) if trans_b else (n_dim + 2)
    c_out = np.zeros((m_dim, n_dim), dtype=np.float64)

    for warp_id in range(4):
        wm_base = (warp_id // 2) * 32
        wn_base = (warp_id % 2) * 32
        c_reg = np.zeros((4, 4, 32, 2), dtype=np.float64)

        for k0 in range(0, k_dim, block_k):
            a_smem = np.zeros((m_dim, a_stride), dtype=np.float64)
            a_smem[:, :block_k] = a[:, k0 : k0 + block_k]
            if trans_b:
                b_smem = np.zeros((n_dim, b_stride), dtype=np.float64)
                b_smem[:, :block_k] = b[:, k0 : k0 + block_k]
            else:
                b_smem = np.zeros((block_k, b_stride), dtype=np.float64)
                b_smem[:, :n_dim] = b[k0 : k0 + block_k, :]

            for ks in range(block_k // 4):
                for wm in range(4):
                    for wn in range(4):
                        # Build exact 8x4 A and 4x8 B from per-lane registers.
                        a_tile = np.zeros((8, 4), dtype=np.float64)
                        b_tile = np.zeros((4, 8), dtype=np.float64)
                        c_tile = np.zeros((8, 8), dtype=np.float64)
                        for lane in range(32):
                            (ar, ak), (bk, bn), ((cr0, cc0), (cr1, cc1)) = (
                                dmma_m8n8k4_coords(lane)
                            )
                            a_val = a_smem[wm_base + wm * 8 + ar, ks * 4 + ak]
                            b_val = (
                                b_smem[wn_base + wn * 8 + bn, ks * 4 + bk]
                                if trans_b
                                else b_smem[ks * 4 + bk, wn_base + wn * 8 + bn]
                            )
                            a_tile[ar, ak] = a_val
                            b_tile[bk, bn] = b_val
                            c_tile[cr0, cc0] = c_reg[wm, wn, lane, 0]
                            c_tile[cr1, cc1] = c_reg[wm, wn, lane, 1]
                        d_tile = a_tile @ b_tile + c_tile
                        for lane in range(32):
                            _, _, ((cr0, cc0), (cr1, cc1)) = dmma_m8n8k4_coords(lane)
                            c_reg[wm, wn, lane, 0] = d_tile[cr0, cc0]
                            c_reg[wm, wn, lane, 1] = d_tile[cr1, cc1]

        for wm in range(4):
            for wn in range(4):
                for lane in range(32):
                    _, _, ((cr0, cc0), (cr1, cc1)) = dmma_m8n8k4_coords(lane)
                    c_out[wm_base + wm * 8 + cr0, wn_base + wn * 8 + cc0] = c_reg[
                        wm, wn, lane, 0
                    ]
                    c_out[wm_base + wm * 8 + cr1, wn_base + wn * 8 + cc1] = c_reg[
                        wm, wn, lane, 1
                    ]

    err = float(np.max(np.abs(c_out - ref)))
    assert err < 1e-12, f"DMMA m8n8k4 sim error {err:.2e} (trans_b={trans_b})"


def test_hopper_smem_desc_wgmma_layout_and_mbarrier_ring() -> None:
    # 1. Exact 64-bit Hopper shared-memory matrix descriptor bitfields.
    addr = 0x4000  # 16384B (1024B aligned)
    desc = encode_smem_desc(
        addr, lbo_bytes=16, sbo_bytes=1024, base_offset=0, swizzle_mode=1
    )
    dec = decode_smem_desc(desc)
    assert dec["start_addr_shr4"] == (addr >> 4)
    assert dec["start_addr_bytes"] == addr
    assert dec["lbo_shr4"] == 1
    assert dec["lbo_bytes"] == 16
    assert dec["sbo_shr4"] == 64
    assert dec["sbo_bytes"] == 1024
    assert dec["base_offset"] == 0
    assert dec["swizzle_mode"] == 1
    # Verify exact bit positions directly on the raw uint64 integer.
    assert (desc & 0x3FFF) == (addr >> 4)
    assert ((desc >> 16) & 0x3FFF) == 1
    assert ((desc >> 32) & 0x3FFF) == 64
    assert ((desc >> 62) & 0x3) == 1

    # 2. Exact bijective 128-thread warpgroup accumulator coverage of 64x64 tile.
    covered: set[tuple[int, int]] = set()
    for tid in range(128):
        coords = wgmma_m64n64k16_c_coords(tid)
        assert len(coords) == 32
        for rc in coords:
            assert rc not in covered, f"duplicate WGMMA coord {rc}"
            covered.add(rc)
    assert len(covered) == 64 * 64

    # 3. Formal mbarrier circular buffer safety across stages, consumer WGs, and counts.
    for stages in (2, 3):
        for n_wg in (1, 2):
            for n_blocks in (0, 1, 2, 3, 4, 5, 13):
                proof = verify_mbarrier_ring_protocol(
                    stages, n_blocks, n_consumer_wg=n_wg
                )
                assert proof["verified"] is True
                assert proof["raw_hazards"] == 0
                assert proof["war_hazards"] == 0
                assert proof["deadlocks"] == 0

    # 4. Bit-exact 128-thread WGMMA m64n64k16 attention simulation (SS + RS, 128B).
    rng = np.random.default_rng(123)
    n_seq, d = 192, 64
    scale = 1.0 / math.sqrt(d)
    q_f16 = (rng.standard_normal((n_seq, d)) * 0.25).astype(np.float16)
    k_f16 = (rng.standard_normal((n_seq, d)) * 0.25).astype(np.float16)
    v_f16 = (rng.standard_normal((n_seq, d)) * 0.25).astype(np.float16)
    sw128 = SwizzleLayout.smem_128b_f16(cols=64)
    log2e = np.float32(1.4426950408889634)

    def _hardware_read_128b_swizzled(
        smem: np.ndarray, desc_val: int, rows: int, cols: int
    ) -> np.ndarray:
        """Read a logical (rows, cols) slice using 128B swizzle descriptor math."""
        dinfo = decode_smem_desc(desc_val)
        assert dinfo["swizzle_mode"] == 1
        assert dinfo["sbo_bytes"] == 1024
        start_elem = dinfo["start_addr_bytes"] // 2
        base_row = start_elem // 64
        base_col = start_elem % 64
        mat = np.zeros((rows, cols), dtype=np.float32)
        for r in range(rows):
            for c in range(cols):
                mat[r, c] = float(smem[sw128.offset(base_row + r, base_col + c)])
        return mat

    for mask, win, sink in (
        ("dense", None, -math.inf),
        ("causal", None, 0.35),
        ("sliding_window", 128, -math.inf),
    ):
        ref = _np_reference_attention_f64(
            q_f16, k_f16, v_f16, scale=scale, mask=mask, window=win, sink=sink
        )
        out = np.zeros((n_seq, d), dtype=np.float32)
        for q_row_base in range(0, n_seq, 64):
            q_smem = np.zeros(64 * 64, dtype=np.float16)
            for r in range(64):
                for c in range(0, 64, 8):
                    off = sw128.offset(r, c)
                    q_smem[off : off + 8] = q_f16[q_row_base + r, c : c + 8]

            o_reg = np.zeros((128, 32), dtype=np.float32)
            m_top = np.full(128, sink, dtype=np.float32)
            m_bot = np.full(128, sink, dtype=np.float32)
            l_init = 0.0 if (math.isinf(sink) and sink < 0) else 1.0
            l_top = np.full(128, l_init, dtype=np.float32)
            l_bot = np.full(128, l_init, dtype=np.float32)

            desc_q_base = encode_smem_desc(
                0, lbo_bytes=16, sbo_bytes=1024, swizzle_mode=1
            )
            desc_k_base = encode_smem_desc(
                0, lbo_bytes=16, sbo_bytes=1024, swizzle_mode=1
            )
            desc_v_base = encode_smem_desc(
                0, lbo_bytes=16, sbo_bytes=1024, swizzle_mode=1
            )

            for blk in range(n_seq // 64):
                kv_row = blk * 64
                k_smem = np.zeros(64 * 64, dtype=np.float16)
                v_smem = np.zeros(64 * 64, dtype=np.float16)
                for r in range(64):
                    for c in range(0, 64, 8):
                        off = sw128.offset(r, c)
                        k_smem[off : off + 8] = k_f16[kv_row + r, c : c + 8]
                        v_smem[off : off + 8] = v_f16[kv_row + r, c : c + 8]

                # SS-mode WGMMA: S[64, 64] = sum_{ks=0..3} Q_slice @ K_slice^T
                s_mat = np.zeros((64, 64), dtype=np.float32)
                for ks in range(4):
                    q_sl = _hardware_read_128b_swizzled(
                        q_smem, desc_q_base + ks * 2, 64, 16
                    )
                    k_sl = _hardware_read_128b_swizzled(
                        k_smem, desc_k_base + ks * 2, 64, 16
                    )
                    s_mat += q_sl @ k_sl.T

                s_reg = np.zeros((128, 32), dtype=np.float32)
                for tid in range(128):
                    for idx, (rr, cc) in enumerate(wgmma_m64n64k16_c_coords(tid)):
                        s_reg[tid, idx] = s_mat[rr, cc]

                # Warp-quad softmax in d[0..31] + P packing
                p_mat = np.zeros((64, 64), dtype=np.float16)
                for w in range(4):
                    base_t = w * 32
                    m_tt = np.full(32, -np.inf, dtype=np.float32)
                    m_tb = np.full(32, -np.inf, dtype=np.float32)
                    for lane in range(32):
                        tid = base_t + lane
                        g = lane >> 2
                        t = lane & 3
                        r_t = q_row_base + w * 16 + g
                        r_b = r_t + 8
                        for nb in range(8):
                            for po, it, ib in ((0, 0, 2), (1, 1, 3)):
                                cg = kv_row + nb * 8 + t * 2 + po
                                if mask == "dense":
                                    vt = vb = True
                                elif mask == "causal":
                                    vt = cg <= r_t
                                    vb = cg <= r_b
                                else:
                                    assert win is not None
                                    vt = cg <= r_t and cg > r_t - win
                                    vb = cg <= r_b and cg > r_b - win
                                s_reg[tid, 4 * nb + it] = (
                                    np.float32(s_reg[tid, 4 * nb + it] * scale)
                                    if vt
                                    else np.float32(-np.inf)
                                )
                                if vt:
                                    m_tt[lane] = max(
                                        m_tt[lane], s_reg[tid, 4 * nb + it]
                                    )
                                s_reg[tid, 4 * nb + ib] = (
                                    np.float32(s_reg[tid, 4 * nb + ib] * scale)
                                    if vb
                                    else np.float32(-np.inf)
                                )
                                if vb:
                                    m_tb[lane] = max(
                                        m_tb[lane], s_reg[tid, 4 * nb + ib]
                                    )
                    for xor_s in (1, 2):
                        m_tt = np.maximum(m_tt, m_tt[np.arange(32) ^ xor_s])
                        m_tb = np.maximum(m_tb, m_tb[np.arange(32) ^ xor_s])
                    sl = slice(base_t, base_t + 32)
                    mn_t = np.maximum(m_top[sl], m_tt)
                    mn_b = np.maximum(m_bot[sl], m_tb)
                    with np.errstate(invalid="ignore"):
                        a_t = np.where(
                            mn_t > m_top[sl],
                            np.exp2((m_top[sl] - mn_t) * log2e),
                            np.float32(1.0),
                        ).astype(np.float32)
                        a_b = np.where(
                            mn_b > m_bot[sl],
                            np.exp2((m_bot[sl] - mn_b) * log2e),
                            np.float32(1.0),
                        ).astype(np.float32)
                    for nb in range(8):
                        o_reg[sl, 4 * nb + 0] *= a_t
                        o_reg[sl, 4 * nb + 1] *= a_t
                        o_reg[sl, 4 * nb + 2] *= a_b
                        o_reg[sl, 4 * nb + 3] *= a_b
                    lt = np.zeros(32, dtype=np.float32)
                    lb = np.zeros(32, dtype=np.float32)
                    for lane in range(32):
                        tid = base_t + lane
                        for idx, (rr, cc) in enumerate(wgmma_m64n64k16_c_coords(tid)):
                            is_bot = (idx % 4) >= 2
                            sv = s_reg[tid, idx]
                            mv = mn_b[lane] if is_bot else mn_t[lane]
                            pv = (
                                float(np.exp2(np.float32(sv - mv) * log2e))
                                if math.isfinite(sv)
                                else 0.0
                            )
                            if is_bot:
                                lb[lane] += pv
                            else:
                                lt[lane] += pv
                            p_mat[rr, cc] = np.float16(pv)
                    for xor_s in (1, 2):
                        lt = lt + lt[np.arange(32) ^ xor_s]
                        lb = lb + lb[np.arange(32) ^ xor_s]
                    m_top[sl] = mn_t
                    m_bot[sl] = mn_b
                    l_top[sl] = l_top[sl] * a_t + lt
                    l_bot[sl] = l_bot[sl] * a_b + lb

                # RS-mode WGMMA (tnspB=1): O += sum_ks P[:, ks*16:(ks+1)*16] @ V_slice
                o_delta = np.zeros((64, 64), dtype=np.float32)
                for ks in range(4):
                    v_sl = _hardware_read_128b_swizzled(
                        v_smem, desc_v_base + ks * 128, 16, 64
                    )
                    p_sl = p_mat[:, ks * 16 : (ks + 1) * 16].astype(np.float32)
                    o_delta += p_sl @ v_sl
                for tid in range(128):
                    for idx, (rr, cc) in enumerate(wgmma_m64n64k16_c_coords(tid)):
                        o_reg[tid, idx] += o_delta[rr, cc]

            for tid in range(128):
                inv_t = (1.0 / l_top[tid]) if l_top[tid] > 0 else 0.0
                inv_b = (1.0 / l_bot[tid]) if l_bot[tid] > 0 else 0.0
                for idx, (rr, cc) in enumerate(wgmma_m64n64k16_c_coords(tid)):
                    inv = inv_b if (idx % 4) >= 2 else inv_t
                    out[q_row_base + rr, cc] = o_reg[tid, idx] * inv

        err = float(np.max(np.abs(out.astype(np.float64) - ref)))
        assert err < 1e-4, f"WGMMA FA3 sim error {err:.2e} for mask={mask}, sink={sink}"


@pytest.mark.parametrize("group_size", [1, 2, 4, 8])
@pytest.mark.parametrize(
    "mask,window,sink_vals",
    [
        ("dense", None, None),
        ("dense", None, 0.4),
        ("sliding_window", 128, None),
        ("sliding_window", 128, -0.3),
    ],
)
def test_bit_exact_decode_fp16_half8_broadcast_gqa_simulation(
    group_size: int,
    mask: str,
    window: int | None,
    sink_vals: float | None,
) -> None:
    """Bit-exact Stage-1 half8 GQA + Stage-2 Split-K LogSumExp matches FP64 < 1e-4."""
    rng = np.random.default_rng(99 + group_size)
    n_kv = 259  # intentionally non-multiple of n_splits & n_slots
    d = 64
    n_splits = 7
    n_slots = 16  # 4 warps x 4 toks/warp for D=64
    scale = 1.0 / math.sqrt(d)
    log2e = np.float32(1.4426950408889634)

    q_f16 = (rng.standard_normal((group_size, d)) * 0.3).astype(np.float16)
    k_f16 = (rng.standard_normal((n_kv, d)) * 0.3).astype(np.float16)
    v_f16 = (rng.standard_normal((n_kv, d)) * 0.3).astype(np.float16)
    sinks = (
        np.full(group_size, -np.inf, dtype=np.float32)
        if sink_vals is None
        else np.linspace(sink_vals - 0.2, sink_vals + 0.2, group_size, dtype=np.float32)
    )

    kv_win_start = (
        max(0, n_kv - window)
        if (mask == "sliding_window" and window is not None)
        else 0
    )
    active_kv = n_kv - kv_win_start
    kv_per_split = (active_kv + n_splits - 1) // n_splits

    # Stage 1: Simulate 128-bit uint4 (half8) K/V loads broadcast to GROUP Q heads.
    partial_m = np.full((group_size, n_splits), -np.inf, dtype=np.float32)
    partial_l = np.zeros((group_size, n_splits), dtype=np.float32)
    partial_o = np.zeros((group_size, n_splits, d), dtype=np.float32)
    kv_loads = 0

    for sp in range(n_splits):
        kv_start = kv_win_start + sp * kv_per_split
        kv_end = min(n_kv, kv_start + kv_per_split)
        slot_m = np.full((group_size, n_slots), -np.inf, dtype=np.float32)
        slot_l = np.zeros((group_size, n_slots), dtype=np.float32)
        slot_o = np.zeros((group_size, n_slots, d), dtype=np.float32)

        for slot_id in range(n_slots):
            for j in range(kv_start + slot_id, kv_end, n_slots):
                # Each KV token loaded ONCE (half8 uint4) for ALL group_size heads.
                k_f32 = k_f16[j].astype(np.float32)
                v_f32 = v_f16[j].astype(np.float32)
                kv_loads += 1
                for g in range(group_size):
                    q_f32 = q_f16[g].astype(np.float32)
                    # Sub-warp 8-element half8 chunks summed via butterfly reduction
                    chunk_dots = np.sum(
                        (q_f32 * k_f32).reshape(d // 8, 8), axis=1
                    ).astype(np.float32)
                    score = np.float32(np.sum(chunk_dots) * scale)
                    m_old = slot_m[g, slot_id]
                    m_new = np.float32(max(float(m_old), float(score)))
                    alpha = (
                        np.exp2(np.float32(m_old - m_new) * log2e)
                        if m_new > m_old
                        else np.float32(1.0)
                    )
                    p = np.exp2(np.float32(score - m_new) * log2e)
                    slot_o[g, slot_id] = slot_o[g, slot_id] * alpha + p * v_f32
                    slot_m[g, slot_id] = m_new
                    slot_l[g, slot_id] = slot_l[g, slot_id] * alpha + p

        for g in range(group_size):
            valid_slots = slot_l[g] > 0.0
            if np.any(valid_slots):
                m_blk = np.max(slot_m[g, valid_slots])
                w = np.where(
                    valid_slots,
                    np.exp2((slot_m[g] - m_blk) * log2e),
                    np.float32(0.0),
                )
                partial_m[g, sp] = m_blk
                partial_l[g, sp] = np.sum(slot_l[g] * w)
                partial_o[g, sp] = np.sum(slot_o[g] * w[:, None], axis=0)

    # Confirm Register-Broadcast GQA loaded each active KV token exactly ONCE.
    assert kv_loads == active_kv

    # Stage 2: Exact LogSumExp reduce across splits + sink[h].
    out = np.zeros((group_size, d), dtype=np.float32)
    for g in range(group_size):
        sv = float(sinks[g])
        has_sink = not (math.isinf(sv) and sv < 0)
        valid_sp = partial_l[g] > 0.0
        m_glob = sv if has_sink else -math.inf
        if np.any(valid_sp):
            m_glob = max(m_glob, float(np.max(partial_m[g, valid_sp])))
        l_glob = (
            float(np.exp2(np.float32(sv - m_glob) * log2e)) if has_sink else 0.0
        )
        o_acc = np.zeros(d, dtype=np.float32)
        for sp in range(n_splits):
            if partial_l[g, sp] > 0.0:
                w = np.exp2(np.float32(partial_m[g, sp] - m_glob) * log2e)
                l_glob += float(partial_l[g, sp] * w)
                o_acc += partial_o[g, sp] * w
        out[g] = (o_acc / l_glob) if l_glob > 0.0 else 0.0

    # Compare against exact FP64 reference per query head.
    k_active = k_f16[kv_win_start:].astype(np.float64)
    v_active = v_f16[kv_win_start:].astype(np.float64)
    for g in range(group_size):
        ref = _np_reference_attention_f64(
            q_f16[g : g + 1],
            k_active,
            v_active,
            scale=scale,
            mask="dense",
            sink=float(sinks[g]),
        )[0]
        err = float(np.max(np.abs(out[g].astype(np.float64) - ref)))
        assert err < 1e-4, (
            f"Decode sim error {err:.2e} (group={group_size}, mask={mask})"
        )


# }}}


# {{{ 4. Unconditional TCB Domain-Contract Gate Refusals


@pytest.mark.parametrize(
    "bad_kernel,label",
    [
        (_bad_upper_tri, "j >= i"),
        (_bad_even_cols, "j % 2 == 0"),
        (_bad_bidir_window, "bidirectional window"),
        (_bad_sigma_ragged, "non-canonical Sigma ragged"),
        (_bad_data_ragged, "data-dependent ragged Fin[cnt]"),
        (_bad_stmt_guard, "statement guard i != j"),
        (_bad_red_guard, "reduction guard j % 2 == 0"),
    ],
)
@pytest.mark.parametrize("verify_flag", [True, False])
def test_tcb_gate_unconditionally_refuses_all_four_emitters(
    bad_kernel, label: str, verify_flag: bool
) -> None:
    """EVERY new CUDA emitter refuses unsupported domains/guards (even verify=False)."""
    with pytest.raises(UnsupportedTemplateLowering) as exc1:
        emit_fa2_mma_sync_cuda(bad_kernel, verify=verify_flag)
    assert "fa2_mma_sync" in str(exc1.value), label

    with pytest.raises(UnsupportedTemplateLowering) as exc2:
        emit_dmma_multiwarp_cuda(bad_kernel, verify=verify_flag)
    assert "dmma_multiwarp" in str(exc2.value), label

    with pytest.raises(UnsupportedTemplateLowering) as exc3:
        emit_fa3_wgmma_cuda(bad_kernel, verify=verify_flag)
    assert "fa3_wgmma" in str(exc3.value), label

    with pytest.raises(UnsupportedTemplateLowering) as exc4:
        emit_decode_fp16_gqa_cuda(bad_kernel, verify=verify_flag)
    assert "decode_fp16_gqa" in str(exc4.value), label


def test_tcb_gate_refuses_cross_mask_mismatches() -> None:
    """Templates refuse canonical masks they do not implement or that contradict IR."""
    # DMMA only supports dense; causal & sliding_window must be refused.
    for knl in (_causal_attn, _sliding_window_attn):
        with pytest.raises(UnsupportedTemplateLowering):
            emit_dmma_multiwarp_cuda(knl, verify=False)

    # Decode only supports dense & sliding_window; causal must be refused.
    with pytest.raises(UnsupportedTemplateLowering):
        emit_decode_fp16_gqa_cuda(_causal_attn, verify=False)

    # Requesting mask='dense' on a causal kernel must be refused loudly!
    with pytest.raises(UnsupportedTemplateLowering):
        emit_fa2_mma_sync_cuda(_causal_attn, mask="dense", verify=False)
    with pytest.raises(UnsupportedTemplateLowering):
        emit_fa3_wgmma_cuda(_causal_attn, mask="dense", verify=False)

    # Requesting wrong sliding window width must be refused loudly!
    with pytest.raises(UnsupportedTemplateLowering):
        emit_fa2_mma_sync_cuda(_sliding_window_attn, window=64, verify=False)
    with pytest.raises(UnsupportedTemplateLowering):
        emit_decode_fp16_gqa_cuda(_sliding_window_attn, window=64, verify=False)


# }}}


# {{{ 5. Emitted CUDA Syntax, PTX Presence, Fallback, & Optional nvcc --ptx


def test_emitted_ptx_instructions_and_wgmma_fallback() -> None:
    # FA2 mma.sync (FP16 causal, 4 warps, 2 stages)
    fa2 = emit_fa2_mma_sync_cuda(
        _causal_attn,
        dtype="float16",
        head_dim=64,
        block_r=64,
        block_c=64,
        n_warps=4,
        stages=2,
        arch="sm_80",
    )
    assert fa2.certificate.matched_mask == "causal"
    assert fa2.block_dim == (128, 1, 1)
    assert "ldmatrix.sync.aligned.m8n8.x4.shared.b16" in fa2.source
    assert "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16" in fa2.source
    assert "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32" in fa2.source
    assert "cp.async.cg.shared.global" in fa2.source
    assert "swizzle_offset_3_3_3" in fa2.source
    assert "__shfl_xor_sync(0xffffffffu," in fa2.source

    # FA2 BF16 sliding_window=128, 8 warps, 3 stages, D=128
    fa2_bf16 = emit_fa2_mma_sync_cuda(
        _sliding_window_attn,
        dtype="bfloat16",
        head_dim=128,
        block_r=128,
        block_c=64,
        n_warps=8,
        stages=3,
        arch="sm_80",
    )
    assert fa2_bf16.certificate.matched_mask == "sliding_window"
    assert fa2_bf16.metadata["window"] == 128
    assert fa2_bf16.block_dim == (256, 1, 1)
    assert "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32" in fa2_bf16.source
    assert "swizzle_offset_3_3_4" in fa2_bf16.source

    # Multi-warp FP64 DMMA
    dmma = emit_dmma_multiwarp_cuda(
        _batched_gemm_nt_f64,
        block_m=128,
        block_n=64,
        block_k=16,
        n_warps=8,
        stages=2,
        trans_b=True,
        batched=True,
        arch="sm_80",
    )
    assert dmma.block_dim == (256, 1, 1)
    assert "mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64" in dmma.source
    assert "cp.async.cg.shared.global" in dmma.source

    # Hopper sm_90a WGMMA FA3 (1 producer warp + 1 or 2 consumer warpgroups)
    assert supports_wgmma_arch("sm_90a") is True
    assert supports_wgmma_arch("sm_90") is False
    assert supports_wgmma_arch("sm_80") is False
    _, wgmma_pre = wgmma_ptx_preamble("float16")
    assert "make_smem_desc_128b" in wgmma_pre

    fa3 = emit_fa3_wgmma_cuda(
        _causal_attn,
        dtype="float16",
        head_dim=64,
        n_consumer_wg=1,
        stages=2,
        arch="sm_90a",
    )
    assert fa3.block_dim == (160, 1, 1)
    assert fa3.metadata["fallback"] is None
    assert "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16" in fa3.source
    assert "wgmma.fence.sync.aligned;" in fa3.source
    assert "wgmma.commit_group.sync.aligned;" in fa3.source
    assert "wgmma.wait_group.sync.aligned" in fa3.source
    assert "mbarrier.init.shared.b64" in fa3.source
    assert "cp.async.mbarrier.arrive.shared.b64" in fa3.source
    assert "mbarrier.try_wait.parity.shared.b64" in fa3.source
    assert "mbarrier.arrive.shared.b64" in fa3.source

    fa3_2wg = emit_fa3_wgmma_cuda(
        _dense_attn,
        dtype="bfloat16",
        head_dim=128,
        n_consumer_wg=2,
        stages=3,
        arch="sm_90a",
    )
    assert fa3_2wg.block_dim == (288, 1, 1)
    assert "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16" in fa3_2wg.source

    # Automatic fallback to FA2 mma.sync when arch < sm_90a
    fa3_fb = emit_fa3_wgmma_cuda(
        _causal_attn, dtype="float16", head_dim=64, n_consumer_wg=1, arch="sm_80"
    )
    assert fa3_fb.metadata["fallback"] == "fa2_mma_sync"
    assert "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32" in fa3_fb.source
    assert "wgmma.mma_async" not in fa3_fb.source

    # Decode FP16 half8 Broadcast-GQA
    dec = emit_decode_fp16_gqa_cuda(
        _sliding_window_attn,
        dtype="float16",
        head_dim=128,
        group_size=4,
        n_warps=4,
        arch="sm_80",
    )
    assert dec.certificate.matched_mask == "sliding_window"
    assert dec.metadata["window"] == 128
    assert "__ldg(reinterpret_cast<const uint4 *>" in dec.source
    assert dec.metadata["stage1_name"] in dec.source
    assert dec.metadata["stage2_name"] in dec.source


def _find_nvcc_and_include() -> tuple[str, list[str]] | None:
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        return None
    # Probe default includes first, then common profile/toolkit include dirs.
    nvcc_dir = Path(nvcc).resolve().parent
    cand_inc = [
        nvcc_dir.parent / "include",
        Path(nvcc).parent.parent / "include",
    ]
    extra_flags: list[str] = []
    for inc in cand_inc:
        if (inc / "cuda_runtime.h").is_file():
            extra_flags.extend(["-I", str(inc)])
            break
    return nvcc, extra_flags


def test_nvcc_ptx_compilation_if_available(tmp_path: Path) -> None:
    """Compile all four SOTA CUDA emitters with ``nvcc --ptx`` when available."""
    found = _find_nvcc_and_include()
    if found is None:
        pytest.skip("nvcc not available locally")
    nvcc, extra_inc = found

    kernels = [
        (
            "fa2_sm80",
            emit_fa2_mma_sync_cuda(
                _causal_attn,
                dtype="float16",
                head_dim=64,
                block_r=64,
                block_c=64,
                n_warps=4,
                stages=2,
                arch="sm_80",
            ),
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32",
        ),
        (
            "dmma_sm80",
            emit_dmma_multiwarp_cuda(
                _dense_gemm_f64,
                block_m=64,
                block_n=64,
                block_k=16,
                n_warps=4,
                stages=2,
                arch="sm_80",
            ),
            "mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64",
        ),
        (
            "fa3_wgmma_sm90a",
            emit_fa3_wgmma_cuda(
                _causal_attn,
                dtype="float16",
                head_dim=64,
                n_consumer_wg=1,
                stages=2,
                arch="sm_90a",
            ),
            "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16",
        ),
        (
            "decode_gqa_sm80",
            emit_decode_fp16_gqa_cuda(
                _dense_attn,
                dtype="float16",
                head_dim=64,
                group_size=4,
                n_warps=4,
                arch="sm_80",
            ),
            "ld.global.nc.v4.u32",
        ),
    ]

    for label, emitted, expected_ptx in kernels:
        cu_path = tmp_path / f"{label}.cu"
        ptx_path = tmp_path / f"{label}.ptx"
        cu_path.write_text(emitted.source)
        cmd = [
            nvcc,
            "--ptx",
            "-std=c++17",
            "-O3",
            f"-arch={emitted.arch}",
            *extra_inc,
            str(cu_path),
            "-o",
            str(ptx_path),
        ]
        done = subprocess.run(cmd, capture_output=True, text=True)
        if done.returncode != 0 and "cuda_runtime.h" in done.stderr:
            pytest.skip("nvcc found but CUDA toolkit headers unavailable")
        assert done.returncode == 0, f"nvcc failed for {label}:\n{done.stderr}"
        ptx_text = ptx_path.read_text()
        assert expected_ptx in ptx_text, f"missing {expected_ptx!r} in {label} PTX"


# }}}
