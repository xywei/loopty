"""SOTA FP16/BF16 ``half8`` (128-bit) Split-K Decode + Register-Broadcast GQA Emitter.

Unconditionally enforces :func:`loopty.verify.tcb_gate.verify_template_domain_contract`.
Zero heavy top-level imports.
"""

from __future__ import annotations

from typing import Any

from loopty.backends.cuda._ptx_common import (
    reconcile_mask_and_window,
    resolve_half_dtype,
    resolve_out_dtype,
    validate_in,
)
from loopty.backends.cuda._template_match import match_attention
from loopty.backends.cuda.arch import resolve_cuda_arch
from loopty.backends.cuda.mma_ptx import EmittedCudaKernel
from loopty.verify.tcb_gate import verify_template_domain_contract

__all__ = ["emit_decode_fp16_gqa_cuda"]


def emit_decode_fp16_gqa_cuda(
    term_or_sched: Any,
    *,
    dtype: str = "float16",
    out_dtype: str = "float32",
    head_dim: int = 64,
    group_size: int = 4,
    n_warps: int = 4,
    mask: str | None = None,
    window: int | None = None,
    arch: str = "sm_80",
    kernel_name: str | None = None,
    verify: bool = True,
) -> EmittedCudaKernel:
    """Emit a two-stage FP16/BF16 ``half8`` (128-bit) Split-K GQA Decode kernel."""
    _ = verify  # TCB domain-contract gate is permanent and unconditional.
    cert = verify_template_domain_contract(
        term_or_sched,
        template_name="decode_fp16_gqa",
        supported_masks=("dense", "sliding_window"),
        allow_guards=False,
    )
    eff_mask, eff_window = reconcile_mask_and_window(
        cert, template_name="decode_fp16_gqa", mask=mask, window=window
    )
    # The template computes one row of the kernel: the last one under a window.
    given = match_attention(
        term_or_sched,
        template_name="decode_fp16_gqa",
        mask=eff_mask,
        window=eff_window,
        head_dim=head_dim,
        group=group_size,
    )

    in_spec = resolve_half_dtype(dtype, context="decode")
    arch_spec = resolve_cuda_arch(arch)
    arch_spec.require(
        "bf16" if in_spec.name == "bfloat16" else "fp16",
        context=f"decode_fp16_gqa ({in_spec.name})",
    )
    validate_in("head_dim", head_dim, (64, 128, 256))
    validate_in("group_size", group_size, (1, 2, 4, 8))
    validate_in("n_warps", n_warps, (2, 4, 8))

    out_spec = resolve_out_dtype(out_dtype)
    if out_spec.name in ("float16", "bfloat16"):
        arch_spec.require(
            "bf16" if out_spec.name == "bfloat16" else "fp16",
            context=f"decode_fp16_gqa (out_dtype={out_spec.name})",
        )
    extra_hdr = (
        f"{out_spec.header}\n"
        if out_spec.header and out_spec.header != in_spec.header
        else ""
    )

    n_threads = n_warps * 32
    lanes_per_tok = head_dim // 8
    toks_per_warp = 32 // lanes_per_tok
    n_slots = n_warps * toks_per_warp
    smem_bytes = (2 * n_slots + n_slots * head_dim) * 4

    mask_tag = f"win{eff_window}" if eff_mask == "sliding_window" else "dense"
    base_name = kernel_name or (
        f"loopty_decode_{in_spec.ptx_tag}_g{group_size}_d{head_dim}_w{n_warps}_{mask_tag}"
    )
    stage1_name, stage2_name = f"{base_name}_stage1", f"{base_name}_stage2"

    shfl_steps: list[str] = []
    step = 1
    while step < lanes_per_tok:
        shfl_steps.append(
            f"            qk += __shfl_xor_sync(0xffffffffu, qk, {step});"
        )
        step <<= 1
    shfl_code = "\n".join(shfl_steps)

    window_clamp = (
        "    const int kv_win_start = 0;"
        if eff_mask == "dense"
        else f"    constexpr int WINDOW = {eff_window};\n"
        "    const int kv_win_start = (n_kv > WINDOW) ? (n_kv - WINDOW) : 0;"
    )
    stage2_cast = f"{out_spec.from_f32}(out_val)" if out_spec.from_f32 else "out_val"

    source = f"""{in_spec.header}
{extra_hdr}#include <cstdint>
#include <math.h>

__device__ __forceinline__ void _loopty_ldg_half8_{in_spec.ptx_tag}(
    float dst[8], const {in_spec.c_type} *__restrict__ ptr)
{{
    const uint4 raw = __ldg(reinterpret_cast<const uint4 *>(ptr));
    const float2 f0 = {in_spec.vec2_to_f32x2}(
        *reinterpret_cast<const {in_spec.vec2_type} *>(&raw.x));
    const float2 f1 = {in_spec.vec2_to_f32x2}(
        *reinterpret_cast<const {in_spec.vec2_type} *>(&raw.y));
    const float2 f2 = {in_spec.vec2_to_f32x2}(
        *reinterpret_cast<const {in_spec.vec2_type} *>(&raw.z));
    const float2 f3 = {in_spec.vec2_to_f32x2}(
        *reinterpret_cast<const {in_spec.vec2_type} *>(&raw.w));
    dst[0] = f0.x; dst[1] = f0.y; dst[2] = f1.x; dst[3] = f1.y;
    dst[4] = f2.x; dst[5] = f2.y; dst[6] = f3.x; dst[7] = f3.y;
}}

extern "C" __global__ __launch_bounds__({n_threads}, 1) void {stage1_name}(
    float *__restrict__ partial_m, float *__restrict__ partial_l,
    float *__restrict__ partial_o,
    const {in_spec.c_type} *__restrict__ Q,
    const {in_spec.c_type} *__restrict__ K,
    const {in_spec.c_type} *__restrict__ V,
    float scale, int n_kv_heads, int n_kv, int n_splits)
{{
    constexpr int D = {head_dim}, GROUP = {group_size};
    constexpr int LANES_PER_TOK = {lanes_per_tok}, N_SLOTS = {n_slots};
    constexpr float LOG2E = 1.4426950408889634f;

    const int split_idx = static_cast<int>(blockIdx.x);
    const int kv_head = static_cast<int>(blockIdx.y);
    const int batch_idx = static_cast<int>(blockIdx.z);
    const long long bh_kv = static_cast<long long>(batch_idx) * n_kv_heads + kv_head;
    const long long bh_q_base = bh_kv * GROUP;
    const int tid = static_cast<int>(threadIdx.x);
    const int slot_id = tid / LANES_PER_TOK, lane_in_tok = tid % LANES_PER_TOK;
    const int d_off = lane_in_tok * 8;

{window_clamp}
    const long long active_kv = n_kv - kv_win_start;
    const long long kv_per_split = (active_kv + n_splits - 1) / n_splits;
    const long long kv_start = kv_win_start + split_idx * kv_per_split;
    long long kv_end = kv_start + kv_per_split;
    if (kv_end > n_kv) kv_end = n_kv;

    float q_reg[GROUP][8], o_reg[GROUP][8], m_reg[GROUP], l_reg[GROUP];
    #pragma unroll
    for (int g = 0; g < GROUP; ++g) {{
        _loopty_ldg_half8_{in_spec.ptx_tag}(
            q_reg[g], Q + static_cast<size_t>(bh_q_base + g) * D + d_off);
        m_reg[g] = -INFINITY; l_reg[g] = 0.0f;
        #pragma unroll
        for (int u = 0; u < 8; ++u) o_reg[g][u] = 0.0f;
    }}

    const {in_spec.c_type} *k_base = K + static_cast<size_t>(bh_kv) * n_kv * D + d_off;
    const {in_spec.c_type} *v_base = V + static_cast<size_t>(bh_kv) * n_kv * D + d_off;

    for (long long j = kv_start + slot_id; j < kv_end; j += N_SLOTS) {{
        float k_vec[8], v_vec[8];
        _loopty_ldg_half8_{in_spec.ptx_tag}(k_vec, k_base + static_cast<size_t>(j) * D);
        _loopty_ldg_half8_{in_spec.ptx_tag}(v_vec, v_base + static_cast<size_t>(j) * D);
        #pragma unroll
        for (int g = 0; g < GROUP; ++g) {{
            float qk = 0.0f;
            #pragma unroll
            for (int u = 0; u < 8; ++u) qk += q_reg[g][u] * k_vec[u];
{shfl_code}
            const float score = qk * scale, m_old = m_reg[g];
            const float m_new = fmaxf(m_old, score);
            const float alpha =
                (m_new > m_old) ? exp2f((m_old - m_new) * LOG2E) : 1.0f;
            const float p = exp2f((score - m_new) * LOG2E);
            #pragma unroll
            for (int u = 0; u < 8; ++u)
                o_reg[g][u] = o_reg[g][u] * alpha + p * v_vec[u];
            m_reg[g] = m_new;
            l_reg[g] = l_reg[g] * alpha + p;
        }}
    }}

    extern __shared__ float smem_red[];
    float *smem_m = smem_red, *smem_l = smem_m + N_SLOTS, *smem_o = smem_l + N_SLOTS;

    #pragma unroll
    for (int g = 0; g < GROUP; ++g) {{
        if (lane_in_tok == 0) {{
            smem_m[slot_id] = m_reg[g]; smem_l[slot_id] = l_reg[g];
        }}
        #pragma unroll
        for (int u = 0; u < 8; ++u) smem_o[slot_id * D + d_off + u] = o_reg[g][u];
        __syncthreads();

        if (slot_id == 0) {{
            float m_blk = -INFINITY;
            #pragma unroll
            for (int s = 0; s < N_SLOTS; ++s)
                if (smem_l[s] > 0.0f) m_blk = fmaxf(m_blk, smem_m[s]);
            float l_blk = 0.0f;
            float o_blk[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
            #pragma unroll
            for (int s = 0; s < N_SLOTS; ++s) {{
                const float ls = smem_l[s];
                if (ls > 0.0f) {{
                    const float w = exp2f((smem_m[s] - m_blk) * LOG2E);
                    l_blk += ls * w;
                    #pragma unroll
                    for (int u = 0; u < 8; ++u)
                        o_blk[u] += smem_o[s * D + d_off + u] * w;
                }}
            }}
            const size_t part_idx =
                static_cast<size_t>(bh_q_base + g) * n_splits + split_idx;
            if (lane_in_tok == 0) {{
                partial_m[part_idx] = m_blk; partial_l[part_idx] = l_blk;
            }}
            float *po_dst = partial_o + part_idx * D + d_off;
            #pragma unroll
            for (int u = 0; u < 8; ++u) po_dst[u] = o_blk[u];
        }}
        __syncthreads();
    }}
}}

extern "C" __global__ __launch_bounds__({head_dim}) void {stage2_name}(
    {out_spec.c_type} *__restrict__ O,
    const float *__restrict__ partial_m,
    const float *__restrict__ partial_l,
    const float *__restrict__ partial_o,
    const float *__restrict__ sink,
    int n_q_heads, int n_splits)
{{
    constexpr int D = {head_dim};
    constexpr float LOG2E = 1.4426950408889634f;
    const int h_idx = static_cast<int>(blockIdx.x);
    const int batch_idx = static_cast<int>(blockIdx.y);
    const long long bh_q = static_cast<long long>(batch_idx) * n_q_heads + h_idx;
    const int d = static_cast<int>(threadIdx.x);
    if (d >= D) return;

    const float sink_val = (sink != nullptr) ? sink[h_idx] : (-INFINITY);
    const bool has_sink = !(isinf(sink_val) && sink_val < 0.0f);
    float m_global = has_sink ? sink_val : (-INFINITY);
    const size_t base_split = static_cast<size_t>(bh_q) * n_splits;
    for (int s = 0; s < n_splits; ++s)
        if (partial_l[base_split + s] > 0.0f)
            m_global = fmaxf(m_global, partial_m[base_split + s]);

    float l_global = has_sink ? exp2f((sink_val - m_global) * LOG2E) : 0.0f;
    float o_acc = 0.0f;
    for (int s = 0; s < n_splits; ++s) {{
        const float ls = partial_l[base_split + s];
        if (ls > 0.0f) {{
            const float w = exp2f((partial_m[base_split + s] - m_global) * LOG2E);
            l_global += ls * w;
            o_acc += partial_o[(base_split + s) * D + d] * w;
        }}
    }}
    const float out_val = (l_global > 0.0f) ? (o_acc / l_global) : 0.0f;
    O[static_cast<size_t>(bh_q) * D + d] = {stage2_cast};
}}
"""
    return EmittedCudaKernel(
        name=base_name,
        source=source,
        arch=arch,
        certificate=cert,
        block_dim=(n_threads, 1, 1),
        smem_bytes=smem_bytes,
        metadata={
            "template": "decode_fp16_gqa",
            "sink": given.sink is not None,
            "stage1_name": stage1_name,
            "stage2_name": stage2_name,
            "stage2_block_dim": (head_dim, 1, 1),
            "dtype": in_spec.name,
            "out_dtype": out_spec.name,
            "head_dim": head_dim,
            "group_size": group_size,
            "n_warps": n_warps,
            "lanes_per_tok": lanes_per_tok,
            "toks_per_warp": toks_per_warp,
            "n_slots": n_slots,
            "mask": eff_mask,
            "window": eff_window,
        },
    )
