"""Multi-warp PTX ``mma.sync`` + ``ldmatrix`` FA2 & FP64 DMMA emitters.

All emitters unconditionally enforce
:func:`loopty.verify.tcb_gate.verify_template_domain_contract` and compare the
statements of the kernel with the ones their template computes.
Zero heavy top-level imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from loopty.backends.cuda._ptx_common import (
    attention_mask_bounds,
    cp_async_ptx_helpers,
    emit_cp_async_ring_pipeline,
    emit_pair_epilogue_store,
    emit_warp_quad_softmax,
    resolve_half_dtype,
    resolve_out_dtype,
    validate_in,
)
from loopty.backends.cuda._ptx_common import (
    reconcile_mask_and_window as _reconcile_mask_and_window,
)
from loopty.backends.cuda._template_match import match_attention, match_gemm
from loopty.backends.cuda.build import parse_cuda_sm as _parse_sm
from loopty.backends.cuda.swizzle import SwizzleLayout, cp_async_swizzle_preamble
from loopty.verify.tcb_gate import (
    DomainContractCertificate,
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


def _check_lane(lane: int) -> None:
    if not 0 <= lane < 32:
        raise ValueError(f"lane must be in [0, 32), got {lane}")


def mma_m16n8k16_a_coords(lane: int) -> tuple[Any, ...]:
    """Exact ``(row, col)`` pairs for ``a0..a3`` of ``mma.sync.m16n8k16``."""
    from loopty.backends.cuda import hw_layout

    _check_lane(lane)
    flat = hw_layout.lane_coords(hw_layout.MMA_M16N8K16_F16, lane, operand="A")
    return (
        (flat[0], flat[1]),
        (flat[2], flat[3]),
        (flat[4], flat[5]),
        (flat[6], flat[7]),
    )


def mma_m16n8k16_b_coords(lane: int) -> tuple[Any, ...]:
    """Exact ``(k, n)`` pairs for ``b0..b1`` of ``mma.sync.m16n8k16``."""
    from loopty.backends.cuda import hw_layout

    _check_lane(lane)
    flat = hw_layout.lane_coords(hw_layout.MMA_M16N8K16_F16, lane, operand="B")
    return ((flat[0], flat[1]), (flat[2], flat[3]))


def mma_m16n8k16_c_coords(
    lane: int,
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int]]:
    """Exact ``(row, col)`` coordinates for ``c0..c3`` of ``mma.sync.m16n8k16``."""
    from loopty.backends.cuda import hw_layout

    _check_lane(lane)
    c0, c1, c2, c3 = hw_layout.lane_coords(
        hw_layout.MMA_M16N8K16_F16, lane, operand="D"
    )
    return (c0, c1, c2, c3)


def ldmatrix_x4_a_addr_coords(lane: int) -> tuple[int, int]:
    """Row-pointer ``(row, col)`` for ``ldmatrix.m8n8.x4`` on a ``16x16`` tile."""
    _check_lane(lane)
    return (lane & 15, (lane >> 4) * 8)


def ldmatrix_x4_k_addr_coords(lane: int) -> tuple[int, int]:
    """Row-pointer ``(row, col)`` for ``ldmatrix.m8n8.x4`` on ``K[16, 16]``."""
    _check_lane(lane)
    return (((lane >> 4) * 8) + (lane & 7), ((lane >> 3) & 1) * 8)


def dmma_m8n8k4_coords(
    lane: int,
) -> tuple[tuple[int, int], tuple[int, int], tuple[tuple[int, int], tuple[int, int]]]:
    """Exact ``(a, b, (c0, c1))`` lane coordinates for ``mma.sync.m8n8k4.f64``."""
    from loopty.backends.cuda import hw_layout

    _check_lane(lane)
    (a_coord,) = hw_layout.lane_coords(hw_layout.DMMA_M8N8K4_F64, lane, operand="A")
    (b_coord,) = hw_layout.lane_coords(hw_layout.DMMA_M8N8K4_F64, lane, operand="B")
    c0, c1 = hw_layout.lane_coords(hw_layout.DMMA_M8N8K4_F64, lane, operand="D")
    return (a_coord, b_coord, (c0, c1))


def _fa2_dtype_info(dtype: str) -> tuple[str, str, str, str, str]:
    s = resolve_half_dtype(dtype, context="FA2 mma.sync")
    return (s.name, s.header, s.c_type, s.ptx_tag, s.pack_f32x2)


def _out_dtype_info(out_dtype: str) -> tuple[str, str, str]:
    s = resolve_out_dtype(out_dtype)
    return (s.name, s.c_type, s.header)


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
    """Emit a multi-warp PTX ``mma.sync.m16n8k16`` + ``ldmatrix.x4`` FA2 kernel."""
    _ = verify  # TCB domain-contract gate is permanent and unconditional.
    cert = verify_template_domain_contract(
        term_or_sched,
        template_name="fa2_mma_sync",
        supported_masks=("dense", "causal", "sliding_window"),
        allow_guards=False,
    )
    eff_mask, eff_window = _reconcile_mask_and_window(
        cert, template_name="fa2_mma_sync", mask=mask, window=window
    )
    given = match_attention(
        term_or_sched,
        template_name="fa2_mma_sync",
        mask=eff_mask,
        window=eff_window,
        head_dim=head_dim,
    )

    if _parse_sm(arch) < 80:
        raise ValueError(
            "fa2_mma_sync requires sm_80 or newer (cp.async + mma.sync.m16n8k16), "
            f"got {arch!r}"
        )
    validate_in("block_r", block_r, (64, 128))
    validate_in("block_c", block_c, (32, 64))
    validate_in("n_warps", n_warps, (4, 8))
    if block_r % (16 * n_warps) != 0:
        raise ValueError(
            f"block_r={block_r} must be a multiple of 16 * n_warps={16 * n_warps}"
        )
    validate_in("head_dim", head_dim, (64, 128))
    validate_in("stages", stages, (2, 3))

    in_spec = resolve_half_dtype(dtype, context="FA2 mma.sync")
    out_spec = resolve_out_dtype(out_dtype)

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
    d_tiles_16, d_tiles_8 = head_dim // 16, head_dim // 8
    bc_tiles_16, bc_tiles_8 = block_c // 16, block_c // 8
    kv_stage_elems = block_c * head_dim
    smem_bytes = max(block_r * head_dim * 2, 2 * stages * kv_stage_elems * 2)

    mask_tag, blk_bounds, valid_expr = attention_mask_bounds(
        eff_mask, eff_window, block_r=block_r, block_c=block_c, clamp_n_kv=True
    )
    fn_name = kernel_name or (
        f"loopty_fa2_mma_{in_spec.ptx_tag}_br{block_r}_bc{block_c}_w{n_warps}"
        f"_d{head_dim}_s{stages}_{mask_tag}"
    )
    extra_hdr = (
        f"{out_spec.header}\n"
        if out_spec.header and out_spec.header != in_spec.header
        else ""
    )

    def _stage_kv(stage_expr: str, blk_expr: str, ind: str) -> str:
        off = "" if stage_expr == "0" else f" + {stage_expr} * KV_STAGE_ELEMS"
        return (
            f"{ind}const int _kv_row = {blk_expr} * {block_c};\n"
            f"{ind}const int _valid_kv = n_kv - _kv_row;\n"
            f"{ind}{cp_load_fn}(k_smem{off}, k_head + (size_t)_kv_row * D,\n"
            f"{ind}    {block_c}, D, _valid_kv, tid, N_THREADS);\n"
            f"{ind}{cp_load_fn}(v_smem{off}, v_head + (size_t)_kv_row * D,\n"
            f"{ind}    {block_c}, D, _valid_kv, tid, N_THREADS);"
        )

    pipeline_prologue, pipeline_step = emit_cp_async_ring_pipeline(
        stages,
        iter_var="blk",
        start_var="blk_start",
        end_var="blk_end",
        stage_stmt=_stage_kv,
    )
    o_rescale = (
        "            #pragma unroll\n"
        "            for (int dt = 0; dt < D_TILES_8; ++dt) {\n"
        "                o_reg[wm][dt][0] *= alpha_top;\n"
        "                o_reg[wm][dt][1] *= alpha_top;\n"
        "                o_reg[wm][dt][2] *= alpha_bot;\n"
        "                o_reg[wm][dt][3] *= alpha_bot;\n"
        "            }"
    )
    softmax_body = emit_warp_quad_softmax(
        valid_expr=valid_expr,
        pack_fn=f"_loopty_pack_pair_{in_spec.ptx_tag}",
        n_tiles_8="BC_TILES_8",
        n_tiles_16="BC_TILES_16",
        s_elem=lambda nt, k: f"s_reg[wm][{nt}][{k}]",
        p_elem=lambda ks, k: f"p_reg[wm][{ks}][{k}]",
        m_top="m_top[wm]",
        m_bot="m_bot[wm]",
        l_top="l_top[wm]",
        l_bot="l_bot[wm]",
        o_rescale_code=o_rescale,
        indent=" " * 12,
    )
    epilogue_store = emit_pair_epilogue_store(
        out_spec,
        "o_reg[wm][dt][0]",
        "o_reg[wm][dt][1]",
        "o_reg[wm][dt][2]",
        "o_reg[wm][dt][3]",
    )

    source = f"""{in_spec.header}
{extra_hdr}#include <cstdint>
#include <math.h>

{swizzle_cp_code}

__device__ __forceinline__ uint32_t _loopty_pack_pair_{in_spec.ptx_tag}(
    float a, float b)
{{
    {in_spec.vec2_type} h2 = {in_spec.pack_f32x2}(a, b);
    return *reinterpret_cast<const uint32_t *>(&h2);
}}

__device__ __forceinline__ void _loopty_ldmatrix_x4(
    uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *smem_ptr)
{{
    unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 "
                 "{{%0, %1, %2, %3}}, [%4];\\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr));
}}

__device__ __forceinline__ void _loopty_ldmatrix_x4_trans(
    uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *smem_ptr)
{{
    unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 "
                 "{{%0, %1, %2, %3}}, [%4];\\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr));
}}

__device__ __forceinline__ void _loopty_mma_m16n8k16_{in_spec.ptx_tag}(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3)
{{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.{in_spec.ptx_tag}.{in_spec.ptx_tag}.f32 "
        "{{%0, %1, %2, %3}}, {{%4, %5, %6, %7}}, {{%8, %9}}, {{%10, %11, %12, %13}};\\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}}

extern "C" __global__ __launch_bounds__({n_threads}) void {fn_name}(
    {out_spec.c_type} *__restrict__ O,
    const {in_spec.c_type} *__restrict__ Q,
    const {in_spec.c_type} *__restrict__ K,
    const {in_spec.c_type} *__restrict__ V,
    const float *__restrict__ sink,
    float scale, int n_q_heads, int group_size, int n_q, int n_kv)
{{
    constexpr int B_R = {block_r}, B_C = {block_c};
    constexpr int D = {head_dim}, N_THREADS = {n_threads};
    constexpr int WARP_M_TILES = {warp_m_tiles};
    constexpr int D_TILES_16 = {d_tiles_16}, D_TILES_8 = {d_tiles_8};
    constexpr int BC_TILES_16 = {bc_tiles_16}, BC_TILES_8 = {bc_tiles_8};
    constexpr int STAGES = {stages}, KV_STAGE_ELEMS = {kv_stage_elems};
    constexpr float LOG2E = 1.4426950408889634f;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5, lane = tid & 31;
    const int group_id = lane >> 2, tid_in_group = lane & 3;
    const int q_block = static_cast<int>(blockIdx.x);
    const int bh_q = static_cast<int>(blockIdx.y), bh_kv = bh_q / group_size;
    const int q_row_base = q_block * B_R;
    const int warp_row_base = warp_id * (WARP_M_TILES * 16);

    const {in_spec.c_type} *q_head = Q + static_cast<size_t>(bh_q) * n_q * D;
    const {in_spec.c_type} *k_head = K + static_cast<size_t>(bh_kv) * n_kv * D;
    const {in_spec.c_type} *v_head = V + static_cast<size_t>(bh_kv) * n_kv * D;
    {out_spec.c_type} *o_head = O + static_cast<size_t>(bh_q) * n_q * D;

    extern __shared__ unsigned char smem_raw[];
    {in_spec.c_type} *q_smem = reinterpret_cast<{in_spec.c_type} *>(smem_raw);

    {cp_load_fn}(q_smem, q_head + static_cast<size_t>(q_row_base) * D, B_R, D,
                 n_q - q_row_base, tid, N_THREADS);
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

    {in_spec.c_type} *k_smem = reinterpret_cast<{in_spec.c_type} *>(smem_raw);
    {in_spec.c_type} *v_smem = k_smem + STAGES * KV_STAGE_ELEMS;

    float o_reg[WARP_M_TILES][D_TILES_8][4];
    float m_top[WARP_M_TILES], m_bot[WARP_M_TILES];
    float l_top[WARP_M_TILES], l_bot[WARP_M_TILES];
    const float sink_val = (sink != nullptr) ? sink[bh_q % n_q_heads] : (-INFINITY);
    const float l_init = (isinf(sink_val) && sink_val < 0.0f) ? 0.0f : 1.0f;

    #pragma unroll
    for (int wm = 0; wm < WARP_M_TILES; ++wm) {{
        m_top[wm] = sink_val; m_bot[wm] = sink_val;
        l_top[wm] = l_init; l_bot[wm] = l_init;
        #pragma unroll
        for (int dt = 0; dt < D_TILES_8; ++dt) {{
            o_reg[wm][dt][0] = o_reg[wm][dt][1] = 0.0f;
            o_reg[wm][dt][2] = o_reg[wm][dt][3] = 0.0f;
        }}
    }}

{blk_bounds}
{pipeline_prologue}

    for (int blk = blk_start; blk < blk_end; ++blk) {{
{pipeline_step}
        const {in_spec.c_type} *k_cur = k_smem + cur_stage * KV_STAGE_ELEMS;
        const {in_spec.c_type} *v_cur = v_smem + cur_stage * KV_STAGE_ELEMS;

        float s_reg[WARP_M_TILES][BC_TILES_8][4];
        #pragma unroll
        for (int wm = 0; wm < WARP_M_TILES; ++wm)
            #pragma unroll
            for (int nt = 0; nt < BC_TILES_8; ++nt) {{
                s_reg[wm][nt][0] = s_reg[wm][nt][1] = 0.0f;
                s_reg[wm][nt][2] = s_reg[wm][nt][3] = 0.0f;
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
                    _loopty_mma_m16n8k16_{in_spec.ptx_tag}(
                        s_reg[wm][2 * nb2][0], s_reg[wm][2 * nb2][1],
                        s_reg[wm][2 * nb2][2], s_reg[wm][2 * nb2][3],
                        q_reg[wm][dt][0], q_reg[wm][dt][1],
                        q_reg[wm][dt][2], q_reg[wm][dt][3],
                        kb0, kb1,
                        s_reg[wm][2 * nb2][0], s_reg[wm][2 * nb2][1],
                        s_reg[wm][2 * nb2][2], s_reg[wm][2 * nb2][3]);
                    _loopty_mma_m16n8k16_{in_spec.ptx_tag}(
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

        const int kv_col_base = blk * B_C;
        uint32_t p_reg[WARP_M_TILES][BC_TILES_16][4];
        #pragma unroll
        for (int wm = 0; wm < WARP_M_TILES; ++wm) {{
            const int r_top = q_row_base + warp_row_base + wm * 16 + group_id;
            const int r_bot = r_top + 8;
{softmax_body}
        }}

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
                    _loopty_mma_m16n8k16_{in_spec.ptx_tag}(
                        o_reg[wm][2 * dt2][0], o_reg[wm][2 * dt2][1],
                        o_reg[wm][2 * dt2][2], o_reg[wm][2 * dt2][3],
                        p_reg[wm][ks][0], p_reg[wm][ks][1],
                        p_reg[wm][ks][2], p_reg[wm][ks][3],
                        vb0, vb1,
                        o_reg[wm][2 * dt2][0], o_reg[wm][2 * dt2][1],
                        o_reg[wm][2 * dt2][2], o_reg[wm][2 * dt2][3]);
                    _loopty_mma_m16n8k16_{in_spec.ptx_tag}(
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
            "sink": given.sink is not None,
            "dtype": in_spec.name,
            "out_dtype": out_spec.name,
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


_DMMA_WARP_GRIDS: dict[tuple[int, int, int], tuple[int, int]] = {
    (64, 64, 4): (2, 2),
    (128, 64, 4): (2, 2),
    (64, 128, 4): (2, 2),
    (128, 64, 8): (4, 2),
    (64, 128, 8): (2, 4),
    (128, 128, 8): (4, 2),
}


def _select_dmma_warp_grid(block_m: int, block_n: int, n_warps: int) -> tuple[int, int]:
    """Choose ``(warps_m, warps_n)`` partitioning ``(block_m, block_n)``."""
    grid = _DMMA_WARP_GRIDS.get((block_m, block_n, n_warps))
    if grid is None:
        raise ValueError(
            f"unsupported DMMA CTA geometry (block_m={block_m}, block_n={block_n}, "
            f"n_warps={n_warps}); supported: {sorted(_DMMA_WARP_GRIDS)}"
        )
    return grid


def _emit_f64_stage_loop(
    *,
    rows: int,
    cols: int,
    dst_ptr: str,
    dst_stride: str,
    src_ptr: str,
    src_ld: str,
    row_base: str,
    col_base: str,
    row_lim: str,
    col_lim: str,
) -> str:
    return (
        f"    for (int v = tid; v < ({rows} * {cols}) / 2; v += N_THREADS) {{\n"
        f"        const int r = v / ({cols} / 2), c = (v % ({cols} / 2)) * 2;\n"
        f"        const int gr = {row_base} + r, gc = {col_base} + c;\n"
        f"        double *dst = {dst_ptr} + r * {dst_stride} + c;\n"
        f"        if (gr < {row_lim} && gc + 1 < {col_lim}) {{\n"
        f"            cp_async_cg_16(\n"
        f"                dst, {src_ptr} + static_cast<size_t>(gr) * {src_ld} + gc);\n"
        f"        }} else {{\n"
        f"            *reinterpret_cast<double2 *>(dst) = make_double2(0.0, 0.0);\n"
        f"        }}\n"
        f"    }}"
    )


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
    """Emit a multi-warp FP64 ``mma.sync.aligned.m8n8k4`` Tensor-Core GEMM kernel."""
    _ = verify  # TCB domain-contract gate is permanent and unconditional.
    cert = verify_template_domain_contract(
        term_or_sched,
        template_name="dmma_multiwarp",
        supported_masks=("dense",),
        allow_guards=False,
    )
    match_gemm(
        term_or_sched,
        template_name="dmma_multiwarp",
        trans_b=trans_b,
        batched=batched,
    )

    if _parse_sm(arch) < 80:
        raise ValueError(
            f"dmma_multiwarp requires sm_80 or newer (FP64 Tensor Cores), got {arch!r}"
        )
    validate_in("block_k", block_k, (8, 16))
    validate_in("stages", stages, (2, 3))

    warps_m, warps_n = _select_dmma_warp_grid(block_m, block_n, n_warps)
    n_threads = n_warps * 32
    warp_m, warp_n = block_m // warps_m, block_n // warps_n
    wm_tiles, wn_tiles, k_steps = warp_m // 8, warp_n // 8, block_k // 4

    a_stride = block_k + 2
    a_stage_elems = block_m * a_stride
    a_gmem_load = _emit_f64_stage_loop(
        rows=block_m,
        cols=block_k,
        dst_ptr="a_stage",
        dst_stride="A_STRIDE",
        src_ptr="a_batch",
        src_ld="lda",
        row_base="m_base",
        col_base="k_off",
        row_lim="M",
        col_lim="K",
    )
    if trans_b:
        b_rows, b_cols = block_n, block_k
        b_elem_expr = (
            "b_cur[(warp_n_base + wn * 8 + group_id) * B_STRIDE "
            "+ (ks * 4 + tid_in_group)]"
        )
        b_gmem_load = _emit_f64_stage_loop(
            rows=b_rows,
            cols=b_cols,
            dst_ptr="b_stage",
            dst_stride="B_STRIDE",
            src_ptr="b_batch",
            src_ld="ldb",
            row_base="n_base",
            col_base="k_off",
            row_lim="N",
            col_lim="K",
        )
    else:
        b_rows, b_cols = block_k, block_n
        b_elem_expr = (
            "b_cur[(ks * 4 + tid_in_group) * B_STRIDE "
            "+ (warp_n_base + wn * 8 + group_id)]"
        )
        b_gmem_load = _emit_f64_stage_loop(
            rows=b_rows,
            cols=b_cols,
            dst_ptr="b_stage",
            dst_stride="B_STRIDE",
            src_ptr="b_batch",
            src_ld="ldb",
            row_base="k_off",
            col_base="n_base",
            row_lim="K",
            col_lim="N",
        )

    b_stride = b_cols + 2
    b_stage_elems = b_rows * b_stride
    smem_bytes = stages * (a_stage_elems + b_stage_elems) * 8

    layout_tag = "nt" if trans_b else "nn"
    batch_tag = "_batched" if batched else ""
    fn_name = kernel_name or (
        f"loopty_dmma_f64_{layout_tag}{batch_tag}_{block_m}x{block_n}x{block_k}"
        f"_w{n_warps}_s{stages}"
    )

    def _stage_ab(stage_expr: str, blk_expr: str, ind: str) -> str:
        a_dst = (
            "a_smem"
            if stage_expr == "0"
            else f"a_smem + {stage_expr} * A_STAGE_ELEMS"
        )
        b_dst = (
            "b_smem"
            if stage_expr == "0"
            else f"b_smem + {stage_expr} * B_STAGE_ELEMS"
        )
        k_off = "0" if blk_expr == "0" else f"{blk_expr} * BLOCK_K"
        return (
            f"{ind}_stage_ab({a_dst}, {b_dst}, a_batch, b_batch, m_base, n_base, "
            f"{k_off}, M, N, K, lda, ldb, tid);"
        )

    pipe_prologue, pipe_step = emit_cp_async_ring_pipeline(
        stages,
        iter_var="kt",
        start_var="0",
        end_var="n_k_tiles",
        stage_stmt=_stage_ab,
        cur_var="cur",
        nxt_var="nxt",
    )

    batch_params = (
        ",\n    long long stride_a, long long stride_b, long long stride_c"
        if batched
        else ""
    )
    batch_offset = (
        "    const long long b_idx = static_cast<long long>(blockIdx.z);\n"
        "    const double *a_batch = A + b_idx * stride_a;\n"
        "    const double *b_batch = B + b_idx * stride_b;\n"
        "    double *c_batch = C + b_idx * stride_c;"
        if batched
        else "    const double *a_batch = A, *b_batch = B;\n    double *c_batch = C;"
    )

    source = f"""#include <cstdint>

{cp_async_ptx_helpers()}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void _loopty_dmma_m8n8k4(
    double &d0, double &d1, double a, double b, double c0, double c1)
{{
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 "
        "{{%0, %1}}, {{%2}}, {{%3}}, {{%4, %5}};\\n"
        : "=d"(d0), "=d"(d1) : "d"(a), "d"(b), "d"(c0), "d"(c1));
}}
#endif

static __device__ __forceinline__ void _stage_ab(
    double *__restrict__ a_stage, double *__restrict__ b_stage,
    const double *__restrict__ a_batch, const double *__restrict__ b_batch,
    int m_base, int n_base, int k_off,
    int M, int N, int K, int lda, int ldb, int tid)
{{
    constexpr int N_THREADS = {n_threads}, A_STRIDE = {a_stride}, B_STRIDE = {b_stride};
{a_gmem_load}
{b_gmem_load}
}}

extern "C" __global__ __launch_bounds__({n_threads}) void {fn_name}(
    double *__restrict__ C,
    const double *__restrict__ A,
    const double *__restrict__ B,
    int M, int N, int K, int lda, int ldb, int ldc{batch_params})
{{
    constexpr int BLOCK_M = {block_m}, BLOCK_N = {block_n}, BLOCK_K = {block_k};
    constexpr int WARPS_N = {warps_n}, WARP_M = {warp_m}, WARP_N = {warp_n};
    constexpr int WM_TILES = {wm_tiles}, WN_TILES = {wn_tiles}, K_STEPS = {k_steps};
    constexpr int STAGES = {stages}, A_STRIDE = {a_stride}, B_STRIDE = {b_stride};
    constexpr int A_STAGE_ELEMS = {a_stage_elems}, B_STAGE_ELEMS = {b_stage_elems};

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5, lane = tid & 31;
    const int group_id = lane >> 2, tid_in_group = lane & 3;
    const int warp_m_base = (warp_id / WARPS_N) * WARP_M;
    const int warp_n_base = (warp_id % WARPS_N) * WARP_N;
    const int m_base = static_cast<int>(blockIdx.y) * BLOCK_M;
    const int n_base = static_cast<int>(blockIdx.x) * BLOCK_N;

{batch_offset}

    extern __shared__ double smem_f64[];
    double *a_smem = smem_f64;
    double *b_smem = smem_f64 + STAGES * A_STAGE_ELEMS;

    double c_reg[WM_TILES][WN_TILES][2];
    #pragma unroll
    for (int wm = 0; wm < WM_TILES; ++wm)
        #pragma unroll
        for (int wn = 0; wn < WN_TILES; ++wn)
            c_reg[wm][wn][0] = c_reg[wm][wn][1] = 0.0;

    const int n_k_tiles = (K + BLOCK_K - 1) / BLOCK_K;
{pipe_prologue}

    for (int kt = 0; kt < n_k_tiles; ++kt) {{
{pipe_step}
        const double *a_cur = a_smem + cur * A_STAGE_ELEMS;
        const double *b_cur = b_smem + cur * B_STAGE_ELEMS;

        #pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {{
            double a_frag[WM_TILES], b_frag[WN_TILES];
            #pragma unroll
            for (int wm = 0; wm < WM_TILES; ++wm)
                a_frag[wm] = a_cur[
                    (warp_m_base + wm * 8 + group_id) * A_STRIDE
                    + (ks * 4 + tid_in_group)];
            #pragma unroll
            for (int wn = 0; wn < WN_TILES; ++wn)
                b_frag[wn] = {b_elem_expr};
            #pragma unroll
            for (int wm = 0; wm < WM_TILES; ++wm)
                #pragma unroll
                for (int wn = 0; wn < WN_TILES; ++wn)
                    _loopty_dmma_m8n8k4(
                        c_reg[wm][wn][0], c_reg[wm][wn][1],
                        a_frag[wm], b_frag[wn],
                        c_reg[wm][wn][0], c_reg[wm][wn][1]);
        }}
        __syncthreads();
    }}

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
