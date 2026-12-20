"""Multi-warp PTX ``mma.sync`` + ``ldmatrix`` FlashAttention-2 & FP64 DMMA emitters.

All specialized emitters in this module unconditionally enforce Loopty's
TCB default-deny domain-contract gate
(:func:`loopty.tcb_gate.verify_template_domain_contract`) before emitting any
CUDA source, even if ``verify=False`` is requested.

Primitives provided:

* :func:`emit_fa2_mma_sync_cuda`: Multi-warp (4 or 8 warps/CTA) FlashAttention-2
  using XOR-swizzled ``cp.async`` multi-stage ``__shared__`` staging,
  ``ldmatrix.sync.aligned.m8n8.x4`` (and ``.trans`` for ``V``),
  ``mma.sync.aligned.m16n8k16.row.col.f32.{f16,bf16}.{f16,bf16}.f32``,
  100% register-resident ``Q``/``S``/``P``/``O``, warp-quad ``__shfl_xor_sync``
  online softmax, and NaN-safe ``sink[h]`` handling.
* :func:`emit_dmma_multiwarp_cuda`: Multi-warp (4 or 8 warps/CTA) FP64 Tensor-Core
  GEMM using ``cp.async`` multi-stage ``+2``-padded ``__shared__`` staging and
  register-tiled ``mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64``.

Zero heavy top-level imports: importing this module never pulls in ``numpy``,
``islpy``, ``loopy``, or ``pyopencl``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from loopty.cuda.swizzle import SwizzleLayout, cp_async_swizzle_preamble
from loopty.tcb_gate import (
    DomainContractCertificate,
    UnsupportedTemplateLowering,
    verify_template_domain_contract,
)

__all__ = [
    "EmittedCudaKernel",
    "dmma_m8n8k4_coords",
    "emit_dmma_multiwarp_cuda",
    "emit_fa2_mma_sync_cuda",
    "ldmatrix_x4_a_addr_coords",
    "ldmatrix_x4_k_addr_coords",
    "mma_m16n8k16_a_coords",
    "mma_m16n8k16_b_coords",
    "mma_m16n8k16_c_coords",
]


@dataclass(frozen=True)
class EmittedCudaKernel:
    """Verified, self-contained CUDA C++ kernel bundle produced by an emitter."""

    name: str
    source: str
    arch: str
    certificate: DomainContractCertificate
    block_dim: tuple[int, int, int]
    smem_bytes: int
    metadata: dict[str, Any] = field(default_factory=dict)


def _parse_sm(arch: str) -> int:
    match = re.fullmatch(r"sm_([0-9]+)[a-z]?", arch)
    if match is None:
        raise ValueError(f"invalid CUDA architecture {arch!r}")
    return int(match.group(1))


# {{{ Exact PTX fragment coordinate maps (verified against PTX ISA 8.x)


def mma_m16n8k16_a_coords(
    lane: int,
) -> tuple[
    tuple[tuple[int, int], tuple[int, int]],
    tuple[tuple[int, int], tuple[int, int]],
    tuple[tuple[int, int], tuple[int, int]],
    tuple[tuple[int, int], tuple[int, int]],
]:
    """Exact ``(row, col)`` pairs for ``a0..a3`` of ``mma.sync.m16n8k16``.

    Each register packs two 16-bit elements ``(low16, high16)``.
    """
    if not 0 <= lane < 32:
        raise ValueError(f"lane must be in [0, 32), got {lane}")
    g = lane >> 2
    t = lane & 3
    return (
        ((g, t * 2), (g, t * 2 + 1)),
        ((g + 8, t * 2), (g + 8, t * 2 + 1)),
        ((g, t * 2 + 8), (g, t * 2 + 9)),
        ((g + 8, t * 2 + 8), (g + 8, t * 2 + 9)),
    )


def mma_m16n8k16_b_coords(
    lane: int,
) -> tuple[
    tuple[tuple[int, int], tuple[int, int]],
    tuple[tuple[int, int], tuple[int, int]],
]:
    """Exact ``(k, n)`` pairs for the 2 registers ``b0..b1`` of ``mma.sync.m16n8k16``.

    For col-major ``B[k, n]`` (equivalently row-major ``K[n, k]``), each
    register packs two consecutive ``k`` elements ``(low16, high16)``.
    """
    if not 0 <= lane < 32:
        raise ValueError(f"lane must be in [0, 32), got {lane}")
    g = lane >> 2
    t = lane & 3
    return (
        ((t * 2, g), (t * 2 + 1, g)),
        ((t * 2 + 8, g), (t * 2 + 9, g)),
    )


def mma_m16n8k16_c_coords(
    lane: int,
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int]]:
    """Exact ``(row, col)`` coordinates for ``c0..c3`` of ``mma.sync.m16n8k16``."""
    if not 0 <= lane < 32:
        raise ValueError(f"lane must be in [0, 32), got {lane}")
    g = lane >> 2
    t = lane & 3
    return (
        (g, t * 2),
        (g, t * 2 + 1),
        (g + 8, t * 2),
        (g + 8, t * 2 + 1),
    )


def ldmatrix_x4_a_addr_coords(lane: int) -> tuple[int, int]:
    """Row-pointer ``(row, col)`` for ``ldmatrix.m8n8.x4`` on a ``16x16`` tile.

    Used both for row-major ``Q[16, 16]`` (non-transposed) and row-major
    ``V[16, 16]`` (with ``.trans`` producing two ``16x8`` col-major B fragments).
    """
    if not 0 <= lane < 32:
        raise ValueError(f"lane must be in [0, 32), got {lane}")
    return (lane & 15, (lane >> 4) * 8)


def ldmatrix_x4_k_addr_coords(lane: int) -> tuple[int, int]:
    """Row-pointer ``(row, col)`` for ``ldmatrix.m8n8.x4`` on ``K[16, 16]``.

    Produces ``{b0_0, b0_1, b1_0, b1_1}`` for two adjacent ``N=8`` tiles of
    ``K[0..7, 0..15]`` and ``K[8..15, 0..15]``.
    """
    if not 0 <= lane < 32:
        raise ValueError(f"lane must be in [0, 32), got {lane}")
    return (((lane >> 4) * 8) + (lane & 7), ((lane >> 3) & 1) * 8)


def dmma_m8n8k4_coords(
    lane: int,
) -> tuple[
    tuple[int, int],
    tuple[int, int],
    tuple[tuple[int, int], tuple[int, int]],
]:
    """Exact ``(a_coord, b_coord, (c0_coord, c1_coord))`` for ``mma.sync.m8n8k4.f64``.

    * ``a_coord``: ``(row, k)`` in ``A[8, 4]`` (row-major).
    * ``b_coord``: ``(k, col)`` in ``B[4, 8]`` (col-major, i.e., ``B_T[col, k]``).
    * ``c0_coord, c1_coord``: ``(row, col)`` in ``C[8, 8]``.
    """
    if not 0 <= lane < 32:
        raise ValueError(f"lane must be in [0, 32), got {lane}")
    g = lane >> 2
    t = lane & 3
    return (
        (g, t),
        (t, g),
        ((g, t * 2), (g, t * 2 + 1)),
    )


# }}}


# {{{ PTX inline helper codegen


def _fa2_dtype_info(dtype: str) -> tuple[str, str, str, str, str]:
    norm = dtype.strip().lower()
    if norm in ("float16", "fp16", "f16", "half"):
        return (
            "float16",
            "#include <cuda_fp16.h>",
            "half",
            "f16",
            "__floats2half2_rn",
        )
    if norm in ("bfloat16", "bf16"):
        return (
            "bfloat16",
            "#include <cuda_bf16.h>",
            "__nv_bfloat16",
            "bf16",
            "__floats2bfloat162_rn",
        )
    raise ValueError(
        f"unsupported FA2 mma.sync dtype {dtype!r}; expected 'float16' or 'bfloat16'"
    )


def _out_dtype_info(out_dtype: str) -> tuple[str, str, str]:
    norm = out_dtype.strip().lower()
    if norm in ("float32", "fp32", "f32", "float"):
        return ("float32", "float", "")
    if norm in ("float16", "fp16", "f16", "half"):
        return ("float16", "half", "#include <cuda_fp16.h>")
    if norm in ("bfloat16", "bf16"):
        return ("bfloat16", "__nv_bfloat16", "#include <cuda_bf16.h>")
    raise ValueError(
        f"unsupported output dtype {out_dtype!r}; "
        "expected 'float32', 'float16', or 'bfloat16'"
    )


def _reconcile_mask_and_window(
    cert: DomainContractCertificate,
    *,
    template_name: str,
    mask: str | None,
    window: int | None,
) -> tuple[str, int | None]:
    eff_mask = cert.matched_mask
    if mask is not None and mask != eff_mask:
        raise UnsupportedTemplateLowering(
            f"TCB domain-contract mismatch for {template_name!r}: kernel domain "
            f"matched {eff_mask!r} but caller requested mask={mask!r}",
            template_name=template_name,
            stmt_id=",".join(cert.checked_stmts),
            constraint=f"matched={eff_mask}, requested={mask}",
        )
    if eff_mask != "sliding_window":
        if window is not None:
            raise ValueError(
                f"mask={eff_mask!r} does not accept window={window!r}"
            )
        return eff_mask, None

    meta_win = cert.details.get("mask_meta", {}).get("window")
    if isinstance(meta_win, int):
        if window is not None and window != meta_win:
            raise UnsupportedTemplateLowering(
                f"TCB domain-contract mismatch for {template_name!r}: kernel "
                f"sliding_window width is {meta_win} but caller requested "
                f"window={window}",
                template_name=template_name,
                stmt_id=",".join(cert.checked_stmts),
                constraint=f"window={meta_win} != {window}",
            )
        eff_win: int | None = meta_win
    else:
        eff_win = window

    if not isinstance(eff_win, int) or isinstance(eff_win, bool) or eff_win < 1:
        raise ValueError(
            f"mask='sliding_window' requires a positive integer window, "
            f"got {eff_win!r}"
        )
    return eff_mask, eff_win


# }}}


# {{{ A. Multi-Warp FlashAttention-2 (mma.sync.m16n8k16 + ldmatrix.x4)


def emit_fa2_mma_sync_cuda(
    term_or_sched: Any,
    *,
    dtype: str = "float16",
    out_dtype: str = "float32",
    head_dim: int = 64,
    block_r: int = 64,
    block_c: int = 64,
    n_warps: int = 4,
    stages: int = 2,
    mask: str | None = None,
    window: int | None = None,
    arch: str = "sm_80",
    kernel_name: str | None = None,
    verify: bool = True,
) -> EmittedCudaKernel:
    """Emit a multi-warp PTX ``mma.sync.m16n8k16`` + ``ldmatrix.x4`` FA2 kernel.

    Unconditionally runs :func:`loopty.tcb_gate.verify_template_domain_contract`
    (even when ``verify=False``) so any unsupported ``Where`` predicate, ragged
    domain, or guard raises :class:`UnsupportedTemplateLowering`.

    Parameters
    ----------
    term_or_sched:
        A Loopty ``Term``, ``Kernel``, or ``Schedule`` whose domains are checked.
    dtype:
        Input ``Q``/``K``/``V`` element type: ``"float16"`` or ``"bfloat16"``.
    out_dtype:
        Output ``O`` element type: ``"float32"`` (default), ``"float16"``, or
        ``"bfloat16"``.
    head_dim:
        Head dimension ``D`` in ``(64, 128)``.
    block_r:
        Query rows per CTA ``B_r`` in ``(64, 128)``.
    block_c:
        KV rows per CTA tile ``B_c`` in ``(32, 64)``.
    n_warps:
        Warps per CTA in ``(4, 8)`` (128 or 256 threads/CTA). ``block_r`` must
        be a multiple of ``16 * n_warps``.
    stages:
        ``cp.async`` shared-memory pipeline depth in ``(2, 3)``.
    mask:
        Optional explicit mask assertion (``"dense"``, ``"causal"``, or
        ``"sliding_window"``); defaults to the TCB-verified mask.
    window:
        Positive integer sliding-window width (inferred automatically from
        constant ``Where`` domains when omitted).
    arch:
        Target CUDA SM architecture (must be ``sm_80`` or newer).
    kernel_name:
        Optional custom ``extern "C" __global__`` symbol name.
    verify:
        Retained for API consistency; the TCB domain-contract gate always runs
        unconditionally regardless of ``verify``.
    """
    _ = verify  # TCB domain-contract gate is permanent and unconditional.
    cert = verify_template_domain_contract(
        term_or_sched,
        template_name="fa2_mma_sync",
        supported_masks=("dense", "causal", "sliding_window"),
        allow_guards=False,
    )
    eff_mask, eff_window = _reconcile_mask_and_window(
        cert,
        template_name="fa2_mma_sync",
        mask=mask,
        window=window,
    )

    sm = _parse_sm(arch)
    if sm < 80:
        raise ValueError(
            f"fa2_mma_sync requires sm_80 or newer (cp.async + mma.sync.m16n8k16), "
            f"got {arch!r}"
        )
    if block_r not in (64, 128):
        raise ValueError(f"block_r must be in (64, 128), got {block_r}")
    if block_c not in (32, 64):
        raise ValueError(f"block_c must be in (32, 64), got {block_c}")
    if n_warps not in (4, 8):
        raise ValueError(f"n_warps must be in (4, 8), got {n_warps}")
    if block_r % (16 * n_warps) != 0:
        raise ValueError(
            f"block_r={block_r} must be a multiple of 16 * n_warps={16 * n_warps}"
        )
    if head_dim not in (64, 128):
        raise ValueError(f"head_dim must be in (64, 128), got {head_dim}")
    if stages not in (2, 3):
        raise ValueError(f"stages must be in (2, 3), got {stages}")

    norm_dtype, type_hdr, elem_type, ptx_dtype, pack_fn = _fa2_dtype_info(dtype)
    norm_out, out_c_type, out_hdr = _out_dtype_info(out_dtype)

    swizzle = SwizzleLayout.smem_128b_f16(cols=head_dim)
    assert swizzle.check_bijection(max(block_r, block_c))
    bank_info = swizzle.check_bank_conflicts(rows=max(block_r, block_c))
    assert bank_info["conflict_free"], bank_info
    _, swizzle_cp_code = cp_async_swizzle_preamble(swizzle)
    sw_fn = swizzle.c_func_name
    cp_load_fn = (
        f"cp_async_load_tile_swizzled_{swizzle.bits}_{swizzle.base}_{swizzle.shift}"
    )

    n_threads = n_warps * 32
    warp_m_tiles = block_r // (16 * n_warps)
    d_tiles_16 = head_dim // 16
    d_tiles_8 = head_dim // 8
    bc_tiles_16 = block_c // 16
    bc_tiles_8 = block_c // 8

    # Dynamic __shared__ reuses Q staging buffer for K/V pipeline after prologue.
    q_smem_bytes = block_r * head_dim * 2
    kv_stage_elems = block_c * head_dim
    kv_smem_bytes = 2 * stages * kv_stage_elems * 2
    smem_bytes = max(q_smem_bytes, kv_smem_bytes)

    mask_tag = f"win{eff_window}" if eff_mask == "sliding_window" else eff_mask
    fn_name = kernel_name or (
        f"loopty_fa2_mma_{ptx_dtype}_br{block_r}_bc{block_c}_w{n_warps}"
        f"_d{head_dim}_s{stages}_{mask_tag}"
    )

    extra_hdr = f"{out_hdr}\n" if out_hdr and out_hdr != type_hdr else ""

    if eff_mask == "dense":
        blk_bounds = f"""    const int n_blocks = (n_kv + {block_c} - 1) / {block_c};
    const int blk_start = 0;
    const int blk_end = n_blocks;"""
        valid_expr = "(c_global < n_kv)"
    elif eff_mask == "causal":
        blk_bounds = f"""    const int n_blocks = (n_kv + {block_c} - 1) / {block_c};
    const int blk_start = 0;
    int blk_end = (q_row_base + {block_r} - 1) / {block_c} + 1;
    if (blk_end > n_blocks) blk_end = n_blocks;"""
        valid_expr = "(c_global <= r_global && c_global < n_kv)"
    else:
        blk_bounds = f"""    constexpr int WINDOW = {eff_window};
    const int n_blocks = (n_kv + {block_c} - 1) / {block_c};
    const int min_col = q_row_base - WINDOW + 1;
    const int blk_start = (min_col > 0) ? (min_col / {block_c}) : 0;
    int blk_end = (q_row_base + {block_r} - 1) / {block_c} + 1;
    if (blk_end > n_blocks) blk_end = n_blocks;"""
        valid_expr = (
            "(c_global <= r_global && c_global > r_global - WINDOW && c_global < n_kv)"
        )

    if stages == 2:
        pipeline_prologue = f"""    if (blk_start < blk_end) {{
        const int kv_row = blk_start * {block_c};
        const int valid_kv = n_kv - kv_row;
        {cp_load_fn}(
            k_smem, k_head + kv_row * D, {block_c}, D, valid_kv, tid, N_THREADS);
        {cp_load_fn}(
            v_smem, v_head + kv_row * D, {block_c}, D, valid_kv, tid, N_THREADS);
        cp_async_commit_group();
    }}"""
        pipeline_step = f"""        const int iter_idx = blk - blk_start;
        const int cur_stage = iter_idx & 1;
        const int nxt_stage = cur_stage ^ 1;
        if (blk + 1 < blk_end) {{
            const int nxt_kv_row = (blk + 1) * {block_c};
            const int valid_kv = n_kv - nxt_kv_row;
            {cp_load_fn}(
                k_smem + nxt_stage * KV_STAGE_ELEMS,
                k_head + nxt_kv_row * D,
                {block_c}, D, valid_kv, tid, N_THREADS);
            {cp_load_fn}(
                v_smem + nxt_stage * KV_STAGE_ELEMS,
                v_head + nxt_kv_row * D,
                {block_c}, D, valid_kv, tid, N_THREADS);
            cp_async_commit_group();
            cp_async_wait_group<1>();
        }} else {{
            cp_async_wait_all();
        }}
        __syncthreads();"""
    else:
        pipeline_prologue = f"""    #pragma unroll
    for (int st = 0; st < 2; ++st) {{
        const int pf_blk = blk_start + st;
        if (pf_blk < blk_end) {{
            const int kv_row = pf_blk * {block_c};
            const int valid_kv = n_kv - kv_row;
            {cp_load_fn}(
                k_smem + st * KV_STAGE_ELEMS,
                k_head + kv_row * D,
                {block_c}, D, valid_kv, tid, N_THREADS);
            {cp_load_fn}(
                v_smem + st * KV_STAGE_ELEMS,
                v_head + kv_row * D,
                {block_c}, D, valid_kv, tid, N_THREADS);
            cp_async_commit_group();
        }}
    }}"""
        pipeline_step = f"""        const int iter_idx = blk - blk_start;
        const int cur_stage = iter_idx % 3;
        if (blk + 2 < blk_end) {{
            const int pf_stage = (iter_idx + 2) % 3;
            const int pf_kv_row = (blk + 2) * {block_c};
            const int valid_kv = n_kv - pf_kv_row;
            {cp_load_fn}(
                k_smem + pf_stage * KV_STAGE_ELEMS,
                k_head + pf_kv_row * D,
                {block_c}, D, valid_kv, tid, N_THREADS);
            {cp_load_fn}(
                v_smem + pf_stage * KV_STAGE_ELEMS,
                v_head + pf_kv_row * D,
                {block_c}, D, valid_kv, tid, N_THREADS);
            cp_async_commit_group();
            cp_async_wait_group<2>();
        }} else if (blk + 1 < blk_end) {{
            cp_async_wait_group<1>();
        }} else {{
            cp_async_wait_all();
        }}
        __syncthreads();"""

    if norm_out == "float32":
        epilogue_store = """                if (r_top < n_q) {
                    *reinterpret_cast<float2 *>(o_head + r_top * D + col_off) =
                        make_float2(o_reg[wm][dt][0] * inv_l_top,
                                    o_reg[wm][dt][1] * inv_l_top);
                }
                if (r_bot < n_q) {
                    *reinterpret_cast<float2 *>(o_head + r_bot * D + col_off) =
                        make_float2(o_reg[wm][dt][2] * inv_l_bot,
                                    o_reg[wm][dt][3] * inv_l_bot);
                }"""
    elif norm_out == "float16":
        epilogue_store = """                if (r_top < n_q) {
                    *reinterpret_cast<__half2 *>(o_head + r_top * D + col_off) =
                        __floats2half2_rn(o_reg[wm][dt][0] * inv_l_top,
                                          o_reg[wm][dt][1] * inv_l_top);
                }
                if (r_bot < n_q) {
                    *reinterpret_cast<__half2 *>(o_head + r_bot * D + col_off) =
                        __floats2half2_rn(o_reg[wm][dt][2] * inv_l_bot,
                                          o_reg[wm][dt][3] * inv_l_bot);
                }"""
    else:
        epilogue_store = """                if (r_top < n_q) {
                    *reinterpret_cast<__nv_bfloat162 *>(o_head + r_top * D + col_off) =
                        __floats2bfloat162_rn(o_reg[wm][dt][0] * inv_l_top,
                                              o_reg[wm][dt][1] * inv_l_top);
                }
                if (r_bot < n_q) {
                    *reinterpret_cast<__nv_bfloat162 *>(o_head + r_bot * D + col_off) =
                        __floats2bfloat162_rn(o_reg[wm][dt][2] * inv_l_bot,
                                              o_reg[wm][dt][3] * inv_l_bot);
                }"""

    pack_cast = (
        "__half2" if norm_dtype == "float16" else "__nv_bfloat162"
    )

    source = f"""{type_hdr}
{extra_hdr}#include <cstdint>
#include <math.h>

{swizzle_cp_code}

__device__ __forceinline__ uint32_t _loopty_pack_pair_{ptx_dtype}(float a, float b)
{{
    {pack_cast} h2 = {pack_fn}(a, b);
    return *reinterpret_cast<const uint32_t *>(&h2);
}}

__device__ __forceinline__ void _loopty_ldmatrix_x4(
    uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3,
    const void *smem_ptr)
{{
    unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%0, %1, %2, %3}}, [%4];\\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}}

__device__ __forceinline__ void _loopty_ldmatrix_x4_trans(
    uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3,
    const void *smem_ptr)
{{
    unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%0, %1, %2, %3}}, [%4];\\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}}

__device__ __forceinline__ void _loopty_mma_m16n8k16_{ptx_dtype}(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3)
{{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.{ptx_dtype}.{ptx_dtype}.f32 "
        "{{%0, %1, %2, %3}}, "
        "{{%4, %5, %6, %7}}, "
        "{{%8, %9}}, "
        "{{%10, %11, %12, %13}};\\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}}

extern "C" __global__ __launch_bounds__({n_threads}) void {fn_name}(
    {out_c_type} *__restrict__ O,
    const {elem_type} *__restrict__ Q,
    const {elem_type} *__restrict__ K,
    const {elem_type} *__restrict__ V,
    const float *__restrict__ sink,
    float scale,
    int n_q_heads,
    int group_size,
    int n_q,
    int n_kv)
{{
    constexpr int B_R = {block_r};
    constexpr int B_C = {block_c};
    constexpr int D = {head_dim};
    constexpr int N_THREADS = {n_threads};
    constexpr int WARP_M_TILES = {warp_m_tiles};
    constexpr int D_TILES_16 = {d_tiles_16};
    constexpr int D_TILES_8 = {d_tiles_8};
    constexpr int BC_TILES_16 = {bc_tiles_16};
    constexpr int BC_TILES_8 = {bc_tiles_8};
    constexpr int STAGES = {stages};
    constexpr int KV_STAGE_ELEMS = {kv_stage_elems};
    constexpr float LOG2E = 1.4426950408889634f;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_group = lane & 3;

    const int q_block = static_cast<int>(blockIdx.x);
    const int bh_q = static_cast<int>(blockIdx.y);
    const int bh_kv = bh_q / group_size;
    const int q_row_base = q_block * B_R;
    const int warp_row_base = warp_id * (WARP_M_TILES * 16);

    const {elem_type} *q_head = Q + static_cast<size_t>(bh_q) * n_q * D;
    const {elem_type} *k_head = K + static_cast<size_t>(bh_kv) * n_kv * D;
    const {elem_type} *v_head = V + static_cast<size_t>(bh_kv) * n_kv * D;
    {out_c_type} *o_head = O + static_cast<size_t>(bh_q) * n_q * D;

    extern __shared__ unsigned char smem_raw[];
    {elem_type} *q_smem = reinterpret_cast<{elem_type} *>(smem_raw);

    // Stage Q[B_r, D] into XOR-swizzled __shared__ and load once into warp registers.
    {cp_load_fn}(
        q_smem,
        q_head + q_row_base * D,
        B_R, D, n_q - q_row_base, tid, N_THREADS);
    cp_async_commit_group();
    cp_async_wait_all();
    __syncthreads();

    uint32_t q_reg[WARP_M_TILES][D_TILES_16][4];
    #pragma unroll
    for (int wm = 0; wm < WARP_M_TILES; ++wm) {{
        const int qr = warp_row_base + wm * 16 + (lane & 15);
        #pragma unroll
        for (int dt = 0; dt < D_TILES_16; ++dt) {{
            const int qc = dt * 16 + ((lane >> 4) * 8);
            _loopty_ldmatrix_x4(
                q_reg[wm][dt][0], q_reg[wm][dt][1],
                q_reg[wm][dt][2], q_reg[wm][dt][3],
                q_smem + {sw_fn}(qr, qc));
        }}
    }}
    __syncthreads();

    // Repurpose dynamic __shared__ for STAGES-deep XOR-swizzled K & V ring buffers.
    {elem_type} *k_smem = reinterpret_cast<{elem_type} *>(smem_raw);
    {elem_type} *v_smem = k_smem + STAGES * KV_STAGE_ELEMS;

    // 100% register-resident O accumulators and online softmax state.
    float o_reg[WARP_M_TILES][D_TILES_8][4];
    float m_top[WARP_M_TILES];
    float m_bot[WARP_M_TILES];
    float l_top[WARP_M_TILES];
    float l_bot[WARP_M_TILES];

    const float sink_val =
        (sink != nullptr) ? sink[bh_q % n_q_heads] : (-INFINITY);
    const float l_init =
        (isinf(sink_val) && sink_val < 0.0f) ? 0.0f : 1.0f;

    #pragma unroll
    for (int wm = 0; wm < WARP_M_TILES; ++wm) {{
        m_top[wm] = sink_val;
        m_bot[wm] = sink_val;
        l_top[wm] = l_init;
        l_bot[wm] = l_init;
        #pragma unroll
        for (int dt = 0; dt < D_TILES_8; ++dt) {{
            o_reg[wm][dt][0] = 0.0f;
            o_reg[wm][dt][1] = 0.0f;
            o_reg[wm][dt][2] = 0.0f;
            o_reg[wm][dt][3] = 0.0f;
        }}
    }}

{blk_bounds}
{pipeline_prologue}

    for (int blk = blk_start; blk < blk_end; ++blk) {{
{pipeline_step}
        const {elem_type} *k_cur = k_smem + cur_stage * KV_STAGE_ELEMS;
        const {elem_type} *v_cur = v_smem + cur_stage * KV_STAGE_ELEMS;

        // Phase 1: S[B_r, B_c] = Q[B_r, D] @ K[B_c, D]^T directly in FP32 warp regs.
        float s_reg[WARP_M_TILES][BC_TILES_8][4];
        #pragma unroll
        for (int wm = 0; wm < WARP_M_TILES; ++wm) {{
            #pragma unroll
            for (int nt = 0; nt < BC_TILES_8; ++nt) {{
                s_reg[wm][nt][0] = 0.0f;
                s_reg[wm][nt][1] = 0.0f;
                s_reg[wm][nt][2] = 0.0f;
                s_reg[wm][nt][3] = 0.0f;
            }}
        }}

        #pragma unroll
        for (int dt = 0; dt < D_TILES_16; ++dt) {{
            #pragma unroll
            for (int nb2 = 0; nb2 < BC_TILES_16; ++nb2) {{
                const int kr = nb2 * 16 + ((lane >> 4) * 8) + (lane & 7);
                const int kc = dt * 16 + (((lane >> 3) & 1) * 8);
                uint32_t kb0, kb1, kb2, kb3;
                _loopty_ldmatrix_x4(kb0, kb1, kb2, kb3, k_cur + {sw_fn}(kr, kc));
                #pragma unroll
                for (int wm = 0; wm < WARP_M_TILES; ++wm) {{
                    _loopty_mma_m16n8k16_{ptx_dtype}(
                        s_reg[wm][2 * nb2][0], s_reg[wm][2 * nb2][1],
                        s_reg[wm][2 * nb2][2], s_reg[wm][2 * nb2][3],
                        q_reg[wm][dt][0], q_reg[wm][dt][1],
                        q_reg[wm][dt][2], q_reg[wm][dt][3],
                        kb0, kb1,
                        s_reg[wm][2 * nb2][0], s_reg[wm][2 * nb2][1],
                        s_reg[wm][2 * nb2][2], s_reg[wm][2 * nb2][3]);
                    _loopty_mma_m16n8k16_{ptx_dtype}(
                        s_reg[wm][2 * nb2 + 1][0], s_reg[wm][2 * nb2 + 1][1],
                        s_reg[wm][2 * nb2 + 1][2], s_reg[wm][2 * nb2 + 1][3],
                        q_reg[wm][dt][0], q_reg[wm][dt][1],
                        q_reg[wm][dt][2], q_reg[wm][dt][3],
                        kb2, kb3,
                        s_reg[wm][2 * nb2 + 1][0], s_reg[wm][2 * nb2 + 1][1],
                        s_reg[wm][2 * nb2 + 1][2], s_reg[wm][2 * nb2 + 1][3]);
                }}
            }}
        }}

        // Phase 2: In-register warp-quad online softmax + in-register P pack.
        const int kv_col_base = blk * B_C;
        uint32_t p_reg[WARP_M_TILES][BC_TILES_16][4];
        #pragma unroll
        for (int wm = 0; wm < WARP_M_TILES; ++wm) {{
            const int r_top = q_row_base + warp_row_base + wm * 16 + group_id;
            const int r_bot = r_top + 8;
            float m_tile_top = -INFINITY;
            float m_tile_bot = -INFINITY;

            #pragma unroll
            for (int nt = 0; nt < BC_TILES_8; ++nt) {{
                const int c0 = kv_col_base + nt * 8 + tid_in_group * 2;
                const int c1 = c0 + 1;
                {{
                    const int r_global = r_top;
                    int c_global = c0;
                    const bool v0 = {valid_expr};
                    s_reg[wm][nt][0] = v0 ? (s_reg[wm][nt][0] * scale) : (-INFINITY);
                    if (v0) m_tile_top = fmaxf(m_tile_top, s_reg[wm][nt][0]);
                    c_global = c1;
                    const bool v1 = {valid_expr};
                    s_reg[wm][nt][1] = v1 ? (s_reg[wm][nt][1] * scale) : (-INFINITY);
                    if (v1) m_tile_top = fmaxf(m_tile_top, s_reg[wm][nt][1]);
                }}
                {{
                    const int r_global = r_bot;
                    int c_global = c0;
                    const bool v2 = {valid_expr};
                    s_reg[wm][nt][2] = v2 ? (s_reg[wm][nt][2] * scale) : (-INFINITY);
                    if (v2) m_tile_bot = fmaxf(m_tile_bot, s_reg[wm][nt][2]);
                    c_global = c1;
                    const bool v3 = {valid_expr};
                    s_reg[wm][nt][3] = v3 ? (s_reg[wm][nt][3] * scale) : (-INFINITY);
                    if (v3) m_tile_bot = fmaxf(m_tile_bot, s_reg[wm][nt][3]);
                }}
            }}

            // 2-instruction warp-quad max butterfly reduction.
            m_tile_top = fmaxf(m_tile_top, __shfl_xor_sync(0xffffffffu, m_tile_top, 1));
            m_tile_top = fmaxf(m_tile_top, __shfl_xor_sync(0xffffffffu, m_tile_top, 2));
            m_tile_bot = fmaxf(m_tile_bot, __shfl_xor_sync(0xffffffffu, m_tile_bot, 1));
            m_tile_bot = fmaxf(m_tile_bot, __shfl_xor_sync(0xffffffffu, m_tile_bot, 2));

            const float m_new_top = fmaxf(m_top[wm], m_tile_top);
            const float m_new_bot = fmaxf(m_bot[wm], m_tile_bot);
            const float alpha_top =
                (m_new_top > m_top[wm]) ? exp2f((m_top[wm] - m_new_top) * LOG2E) : 1.0f;
            const float alpha_bot =
                (m_new_bot > m_bot[wm]) ? exp2f((m_bot[wm] - m_new_bot) * LOG2E) : 1.0f;

            #pragma unroll
            for (int dt = 0; dt < D_TILES_8; ++dt) {{
                o_reg[wm][dt][0] *= alpha_top;
                o_reg[wm][dt][1] *= alpha_top;
                o_reg[wm][dt][2] *= alpha_bot;
                o_reg[wm][dt][3] *= alpha_bot;
            }}

            float l_tile_top = 0.0f;
            float l_tile_bot = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < BC_TILES_16; ++ks) {{
                const int nt0 = 2 * ks;
                const int nt1 = 2 * ks + 1;
                const float p00 = isfinite(s_reg[wm][nt0][0])
                    ? exp2f((s_reg[wm][nt0][0] - m_new_top) * LOG2E) : 0.0f;
                const float p01 = isfinite(s_reg[wm][nt0][1])
                    ? exp2f((s_reg[wm][nt0][1] - m_new_top) * LOG2E) : 0.0f;
                const float p02 = isfinite(s_reg[wm][nt0][2])
                    ? exp2f((s_reg[wm][nt0][2] - m_new_bot) * LOG2E) : 0.0f;
                const float p03 = isfinite(s_reg[wm][nt0][3])
                    ? exp2f((s_reg[wm][nt0][3] - m_new_bot) * LOG2E) : 0.0f;
                const float p10 = isfinite(s_reg[wm][nt1][0])
                    ? exp2f((s_reg[wm][nt1][0] - m_new_top) * LOG2E) : 0.0f;
                const float p11 = isfinite(s_reg[wm][nt1][1])
                    ? exp2f((s_reg[wm][nt1][1] - m_new_top) * LOG2E) : 0.0f;
                const float p12 = isfinite(s_reg[wm][nt1][2])
                    ? exp2f((s_reg[wm][nt1][2] - m_new_bot) * LOG2E) : 0.0f;
                const float p13 = isfinite(s_reg[wm][nt1][3])
                    ? exp2f((s_reg[wm][nt1][3] - m_new_bot) * LOG2E) : 0.0f;

                l_tile_top += (p00 + p01) + (p10 + p11);
                l_tile_bot += (p02 + p03) + (p12 + p13);

                // Bit-exact mma.sync.m16n8k16 A-fragment register packing (zero SMEM!).
                p_reg[wm][ks][0] = _loopty_pack_pair_{ptx_dtype}(p00, p01);
                p_reg[wm][ks][1] = _loopty_pack_pair_{ptx_dtype}(p02, p03);
                p_reg[wm][ks][2] = _loopty_pack_pair_{ptx_dtype}(p10, p11);
                p_reg[wm][ks][3] = _loopty_pack_pair_{ptx_dtype}(p12, p13);
            }}

            l_tile_top += __shfl_xor_sync(0xffffffffu, l_tile_top, 1);
            l_tile_top += __shfl_xor_sync(0xffffffffu, l_tile_top, 2);
            l_tile_bot += __shfl_xor_sync(0xffffffffu, l_tile_bot, 1);
            l_tile_bot += __shfl_xor_sync(0xffffffffu, l_tile_bot, 2);

            m_top[wm] = m_new_top;
            m_bot[wm] = m_new_bot;
            l_top[wm] = l_top[wm] * alpha_top + l_tile_top;
            l_bot[wm] = l_bot[wm] * alpha_bot + l_tile_bot;
        }}

        // Phase 3: O[B_r, D] += P[B_r, B_c] @ V[B_c, D] via ldmatrix.x4.trans.
        #pragma unroll
        for (int ks = 0; ks < BC_TILES_16; ++ks) {{
            const int vr = ks * 16 + (lane & 15);
            #pragma unroll
            for (int dt2 = 0; dt2 < D_TILES_16; ++dt2) {{
                const int vc = dt2 * 16 + ((lane >> 4) * 8);
                uint32_t vb0, vb1, vb2, vb3;
                _loopty_ldmatrix_x4_trans(vb0, vb1, vb2, vb3, v_cur + {sw_fn}(vr, vc));
                #pragma unroll
                for (int wm = 0; wm < WARP_M_TILES; ++wm) {{
                    _loopty_mma_m16n8k16_{ptx_dtype}(
                        o_reg[wm][2 * dt2][0], o_reg[wm][2 * dt2][1],
                        o_reg[wm][2 * dt2][2], o_reg[wm][2 * dt2][3],
                        p_reg[wm][ks][0], p_reg[wm][ks][1],
                        p_reg[wm][ks][2], p_reg[wm][ks][3],
                        vb0, vb1,
                        o_reg[wm][2 * dt2][0], o_reg[wm][2 * dt2][1],
                        o_reg[wm][2 * dt2][2], o_reg[wm][2 * dt2][3]);
                    _loopty_mma_m16n8k16_{ptx_dtype}(
                        o_reg[wm][2 * dt2 + 1][0], o_reg[wm][2 * dt2 + 1][1],
                        o_reg[wm][2 * dt2 + 1][2], o_reg[wm][2 * dt2 + 1][3],
                        p_reg[wm][ks][0], p_reg[wm][ks][1],
                        p_reg[wm][ks][2], p_reg[wm][ks][3],
                        vb2, vb3,
                        o_reg[wm][2 * dt2 + 1][0], o_reg[wm][2 * dt2 + 1][1],
                        o_reg[wm][2 * dt2 + 1][2], o_reg[wm][2 * dt2 + 1][3]);
                }}
            }}
        }}
        __syncthreads();
    }}

    // Direct register-to-global epilogue store (zero SMEM round-trip).
    #pragma unroll
    for (int wm = 0; wm < WARP_M_TILES; ++wm) {{
        const int r_top = q_row_base + warp_row_base + wm * 16 + group_id;
        const int r_bot = r_top + 8;
        const float inv_l_top = (l_top[wm] > 0.0f) ? (1.0f / l_top[wm]) : 0.0f;
        const float inv_l_bot = (l_bot[wm] > 0.0f) ? (1.0f / l_bot[wm]) : 0.0f;
        #pragma unroll
        for (int dt = 0; dt < D_TILES_8; ++dt) {{
            const int col_off = dt * 8 + tid_in_group * 2;
{epilogue_store}
        }}
    }}
}}
"""
    return EmittedCudaKernel(
        name=fn_name,
        source=source,
        arch=arch,
        certificate=cert,
        block_dim=(n_threads, 1, 1),
        smem_bytes=smem_bytes,
        metadata={
            "template": "fa2_mma_sync",
            "dtype": norm_dtype,
            "out_dtype": norm_out,
            "head_dim": head_dim,
            "block_r": block_r,
            "block_c": block_c,
            "n_warps": n_warps,
            "stages": stages,
            "mask": eff_mask,
            "window": eff_window,
            "swizzle": swizzle,
            "bank_conflicts": bank_info,
        },
    )


# }}}


# {{{ B. Multi-Warp FP64 Tensor-Core DMMA GEMM (mma.sync.m8n8k4)


def _select_dmma_warp_grid(
    block_m: int, block_n: int, n_warps: int
) -> tuple[int, int]:
    """Choose ``(warps_m, warps_n)`` partitioning ``(block_m, block_n)``."""
    candidates: dict[tuple[int, int, int], tuple[int, int]] = {
        (64, 64, 4): (2, 2),
        (128, 64, 4): (2, 2),
        (64, 128, 4): (2, 2),
        (128, 64, 8): (4, 2),
        (64, 128, 8): (2, 4),
        (128, 128, 8): (4, 2),
    }
    grid = candidates.get((block_m, block_n, n_warps))
    if grid is None:
        raise ValueError(
            f"unsupported DMMA CTA geometry (block_m={block_m}, block_n={block_n}, "
            f"n_warps={n_warps}); supported: {sorted(candidates)}"
        )
    return grid


def emit_dmma_multiwarp_cuda(
    term_or_sched: Any,
    *,
    block_m: int = 64,
    block_n: int = 64,
    block_k: int = 16,
    n_warps: int = 4,
    stages: int = 2,
    trans_b: bool = False,
    batched: bool = False,
    arch: str = "sm_80",
    kernel_name: str | None = None,
    verify: bool = True,
) -> EmittedCudaKernel:
    """Emit a multi-warp FP64 ``mma.sync.aligned.m8n8k4`` Tensor-Core GEMM kernel.

    Unconditionally runs :func:`loopty.tcb_gate.verify_template_domain_contract`
    with ``supported_masks=("dense",)`` and ``allow_guards=False`` (even when
    ``verify=False``).

    Features:
    * 64x64x16 / 128x64x16 / 64x128x16 / 128x128x16 CTA tiles (4 or 8 warps).
    * ``cp.async.cg.shared.global`` 16-byte (``double2``) multi-stage pipeline
      into ``+2`` double-padded (16B-aligned, bank-conflict-free) ``__shared__``.
    * Register-tiled ``4x4`` (or ``4x8`` / ``8x4``) warp outer-product of
      ``mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64`` instructions.
    """
    _ = verify  # TCB domain-contract gate is permanent and unconditional.
    cert = verify_template_domain_contract(
        term_or_sched,
        template_name="dmma_multiwarp",
        supported_masks=("dense",),
        allow_guards=False,
    )

    sm = _parse_sm(arch)
    if sm < 80:
        raise ValueError(
            f"dmma_multiwarp requires sm_80 or newer (FP64 Tensor Cores), got {arch!r}"
        )
    if block_k not in (8, 16):
        raise ValueError(f"block_k must be in (8, 16), got {block_k}")
    if stages not in (2, 3):
        raise ValueError(f"stages must be in (2, 3), got {stages}")

    warps_m, warps_n = _select_dmma_warp_grid(block_m, block_n, n_warps)
    n_threads = n_warps * 32
    warp_m = block_m // warps_m
    warp_n = block_n // warps_n
    wm_tiles = warp_m // 8
    wn_tiles = warp_n // 8
    k_steps = block_k // 4

    # +2 double (16B) bank-conflict-free padding preserving 16B cp.async alignment.
    a_stride = block_k + 2
    a_stage_elems = block_m * a_stride
    if trans_b:
        # B stored row-major as [N, K]: tile is [block_n, block_k].
        b_rows = block_n
        b_cols = block_k
        b_stride = block_k + 2
        b_elem_expr = (
            "b_cur[(warp_n_base + wn * 8 + group_id) * B_STRIDE "
            "+ (ks * 4 + tid_in_group)]"
        )
        b_gmem_load = (
            f"    for (int v = tid; v < ({b_rows} * {b_cols}) / 2;"
            " v += N_THREADS) {\n"
            f"""        const int br = v / ({b_cols} / 2);
        const int bc = (v % ({b_cols} / 2)) * 2;
        const int gn = n_base + br;
        const int gk = k_off + bc;
        double *dst = b_stage + br * B_STRIDE + bc;
        if (gn < N && gk + 1 < K) {{
            cp_async_cg_16(dst, b_batch + static_cast<size_t>(gn) * ldb + gk);
        }} else {{
            *reinterpret_cast<double2 *>(dst) = make_double2(0.0, 0.0);
        }}
    }}"""
        )
    else:
        # B stored row-major as [K, N]: tile is [block_k, block_n].
        b_rows = block_k
        b_cols = block_n
        b_stride = block_n + 2
        b_elem_expr = (
            "b_cur[(ks * 4 + tid_in_group) * B_STRIDE "
            "+ (warp_n_base + wn * 8 + group_id)]"
        )
        b_gmem_load = (
            f"    for (int v = tid; v < ({b_rows} * {b_cols}) / 2;"
            " v += N_THREADS) {\n"
            f"""        const int br = v / ({b_cols} / 2);
        const int bc = (v % ({b_cols} / 2)) * 2;
        const int gk = k_off + br;
        const int gn = n_base + bc;
        double *dst = b_stage + br * B_STRIDE + bc;
        if (gk < K && gn + 1 < N) {{
            cp_async_cg_16(dst, b_batch + static_cast<size_t>(gk) * ldb + gn);
        }} else {{
            *reinterpret_cast<double2 *>(dst) = make_double2(0.0, 0.0);
        }}
    }}"""
        )

    b_stage_elems = b_rows * b_stride
    smem_bytes = stages * (a_stage_elems + b_stage_elems) * 8

    layout_tag = "nt" if trans_b else "nn"
    batch_tag = "_batched" if batched else ""
    fn_name = kernel_name or (
        f"loopty_dmma_f64_{layout_tag}{batch_tag}_{block_m}x{block_n}x{block_k}"
        f"_w{n_warps}_s{stages}"
    )

    if stages == 2:
        pipe_prologue = """    if (n_k_tiles > 0) {
        _stage_ab(a_smem, b_smem, a_batch, b_batch, m_base, n_base, 0,
                  M, N, K, lda, ldb, tid);
        cp_async_commit_group();
    }"""
        pipe_step = """        const int cur = kt & 1;
        const int nxt = cur ^ 1;
        if (kt + 1 < n_k_tiles) {
            _stage_ab(
                a_smem + nxt * A_STAGE_ELEMS,
                b_smem + nxt * B_STAGE_ELEMS,
                a_batch, b_batch, m_base, n_base, (kt + 1) * BLOCK_K,
                M, N, K, lda, ldb, tid);
            cp_async_commit_group();
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_all();
        }
        __syncthreads();"""
    else:
        pipe_prologue = """    #pragma unroll
    for (int st = 0; st < 2; ++st) {
        if (st < n_k_tiles) {
            _stage_ab(
                a_smem + st * A_STAGE_ELEMS,
                b_smem + st * B_STAGE_ELEMS,
                a_batch, b_batch, m_base, n_base, st * BLOCK_K,
                M, N, K, lda, ldb, tid);
            cp_async_commit_group();
        }
    }"""
        pipe_step = """        const int cur = kt % 3;
        if (kt + 2 < n_k_tiles) {
            const int pf = (kt + 2) % 3;
            _stage_ab(
                a_smem + pf * A_STAGE_ELEMS,
                b_smem + pf * B_STAGE_ELEMS,
                a_batch, b_batch, m_base, n_base, (kt + 2) * BLOCK_K,
                M, N, K, lda, ldb, tid);
            cp_async_commit_group();
            cp_async_wait_group<2>();
        } else if (kt + 1 < n_k_tiles) {
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_all();
        }
        __syncthreads();"""

    batch_params = (
        ",\n    long long stride_a,\n    long long stride_b,\n    long long stride_c"
        if batched
        else ""
    )
    batch_offset = (
        """    const long long b_idx = static_cast<long long>(blockIdx.z);
    const double *a_batch = A + b_idx * stride_a;
    const double *b_batch = B + b_idx * stride_b;
    double *c_batch = C + b_idx * stride_c;"""
        if batched
        else """    const double *a_batch = A;
    const double *b_batch = B;
    double *c_batch = C;"""
    )

    source = f"""#include <cstdint>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void cp_async_cg_16(
    void *smem_ptr, const void *gmem_ptr)
{{
    unsigned smem_addr = static_cast<unsigned>(
        __cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\\n"
                 :: "r"(smem_addr), "l"(gmem_ptr));
}}

__device__ __forceinline__ void cp_async_commit_group()
{{
    asm volatile("cp.async.commit_group;\\n" ::: "memory");
}}

template <int N>
__device__ __forceinline__ void cp_async_wait_group()
{{
    asm volatile("cp.async.wait_group %0;\\n" :: "n"(N) : "memory");
}}

__device__ __forceinline__ void cp_async_wait_all()
{{
    asm volatile("cp.async.wait_all;\\n" ::: "memory");
}}

__device__ __forceinline__ void _loopty_dmma_m8n8k4(
    double &d0, double &d1,
    double a, double b,
    double c0, double c1)
{{
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 "
        "{{%0, %1}}, {{%2}}, {{%3}}, {{%4, %5}};\\n"
        : "=d"(d0), "=d"(d1)
        : "d"(a), "d"(b), "d"(c0), "d"(c1));
}}
#else
__device__ __forceinline__ void cp_async_cg_16(
    void *smem_ptr, const void *gmem_ptr)
{{
    *reinterpret_cast<uint4 *>(smem_ptr) =
        *reinterpret_cast<const uint4 *>(gmem_ptr);
}}
__device__ __forceinline__ void cp_async_commit_group() {{}}
template <int N>
__device__ __forceinline__ void cp_async_wait_group() {{}}
__device__ __forceinline__ void cp_async_wait_all() {{}}
#endif

static __device__ __forceinline__ void _stage_ab(
    double *__restrict__ a_stage,
    double *__restrict__ b_stage,
    const double *__restrict__ a_batch,
    const double *__restrict__ b_batch,
    int m_base, int n_base, int k_off,
    int M, int N, int K, int lda, int ldb,
    int tid)
{{
    constexpr int N_THREADS = {n_threads};
    constexpr int A_STRIDE = {a_stride};
    constexpr int B_STRIDE = {b_stride};
    for (int v = tid; v < ({block_m} * {block_k}) / 2; v += N_THREADS) {{
        const int ar = v / ({block_k} / 2);
        const int ac = (v % ({block_k} / 2)) * 2;
        const int gm = m_base + ar;
        const int gk = k_off + ac;
        double *dst = a_stage + ar * A_STRIDE + ac;
        if (gm < M && gk + 1 < K) {{
            cp_async_cg_16(dst, a_batch + static_cast<size_t>(gm) * lda + gk);
        }} else {{
            *reinterpret_cast<double2 *>(dst) = make_double2(0.0, 0.0);
        }}
    }}
{b_gmem_load}
}}

extern "C" __global__ __launch_bounds__({n_threads}) void {fn_name}(
    double *__restrict__ C,
    const double *__restrict__ A,
    const double *__restrict__ B,
    int M, int N, int K,
    int lda, int ldb, int ldc{batch_params})
{{
    constexpr int BLOCK_M = {block_m};
    constexpr int BLOCK_N = {block_n};
    constexpr int BLOCK_K = {block_k};
    constexpr int WARPS_N = {warps_n};
    constexpr int WARP_M = {warp_m};
    constexpr int WARP_N = {warp_n};
    constexpr int WM_TILES = {wm_tiles};
    constexpr int WN_TILES = {wn_tiles};
    constexpr int K_STEPS = {k_steps};
    constexpr int STAGES = {stages};
    constexpr int A_STRIDE = {a_stride};
    constexpr int B_STRIDE = {b_stride};
    constexpr int A_STAGE_ELEMS = {a_stage_elems};
    constexpr int B_STAGE_ELEMS = {b_stage_elems};

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_group = lane & 3;

    const int warp_m_id = warp_id / WARPS_N;
    const int warp_n_id = warp_id % WARPS_N;
    const int warp_m_base = warp_m_id * WARP_M;
    const int warp_n_base = warp_n_id * WARP_N;

    const int m_base = static_cast<int>(blockIdx.y) * BLOCK_M;
    const int n_base = static_cast<int>(blockIdx.x) * BLOCK_N;

{batch_offset}

    extern __shared__ double smem_f64[];
    double *a_smem = smem_f64;
    double *b_smem = smem_f64 + STAGES * A_STAGE_ELEMS;

    double c_reg[WM_TILES][WN_TILES][2];
    #pragma unroll
    for (int wm = 0; wm < WM_TILES; ++wm) {{
        #pragma unroll
        for (int wn = 0; wn < WN_TILES; ++wn) {{
            c_reg[wm][wn][0] = 0.0;
            c_reg[wm][wn][1] = 0.0;
        }}
    }}

    const int n_k_tiles = (K + BLOCK_K - 1) / BLOCK_K;
{pipe_prologue}

    for (int kt = 0; kt < n_k_tiles; ++kt) {{
{pipe_step}
        const double *a_cur = a_smem + cur * A_STAGE_ELEMS;
        const double *b_cur = b_smem + cur * B_STAGE_ELEMS;

        #pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {{
            double a_frag[WM_TILES];
            double b_frag[WN_TILES];
            #pragma unroll
            for (int wm = 0; wm < WM_TILES; ++wm) {{
                a_frag[wm] = a_cur[
                    (warp_m_base + wm * 8 + group_id) * A_STRIDE
                    + (ks * 4 + tid_in_group)];
            }}
            #pragma unroll
            for (int wn = 0; wn < WN_TILES; ++wn) {{
                b_frag[wn] = {b_elem_expr};
            }}
            #pragma unroll
            for (int wm = 0; wm < WM_TILES; ++wm) {{
                #pragma unroll
                for (int wn = 0; wn < WN_TILES; ++wn) {{
                    _loopty_dmma_m8n8k4(
                        c_reg[wm][wn][0], c_reg[wm][wn][1],
                        a_frag[wm], b_frag[wn],
                        c_reg[wm][wn][0], c_reg[wm][wn][1]);
                }}
            }}
        }}
        __syncthreads();
    }}

    // Coalesced 128-bit double2 epilogue store.
    #pragma unroll
    for (int wm = 0; wm < WM_TILES; ++wm) {{
        const int gm = m_base + warp_m_base + wm * 8 + group_id;
        if (gm < M) {{
            #pragma unroll
            for (int wn = 0; wn < WN_TILES; ++wn) {{
                const int gn = n_base + warp_n_base + wn * 8 + tid_in_group * 2;
                if (gn + 1 < N) {{
                    *reinterpret_cast<double2 *>(
                        c_batch + static_cast<size_t>(gm) * ldc + gn) =
                        make_double2(c_reg[wm][wn][0], c_reg[wm][wn][1]);
                }} else if (gn < N) {{
                    c_batch[static_cast<size_t>(gm) * ldc + gn] = c_reg[wm][wn][0];
                }}
            }}
        }}
    }}
}}
"""
    return EmittedCudaKernel(
        name=fn_name,
        source=source,
        arch=arch,
        certificate=cert,
        block_dim=(n_threads, 1, 1),
        smem_bytes=smem_bytes,
        metadata={
            "template": "dmma_multiwarp",
            "dtype": "float64",
            "block_m": block_m,
            "block_n": block_n,
            "block_k": block_k,
            "n_warps": n_warps,
            "warp_grid": (warps_m, warps_n),
            "warp_tile": (warp_m, warp_n),
            "stages": stages,
            "trans_b": trans_b,
            "batched": batched,
        },
    )


# }}}
