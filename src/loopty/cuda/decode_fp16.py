"""SOTA FP16/BF16 ``half8`` (128-bit) Split-K Decode + Register-Broadcast GQA Emitter.

Provides :func:`emit_decode_fp16_gqa_cuda`, which unconditionally enforces
Loopty's TCB domain-contract gate (``supported_masks=("dense", "sliding_window")``,
``allow_guards=False``) and emits a two-stage Split-K CUDA decode kernel:

* **Stage 1 (Split-K KV Scan + Register-Broadcast GQA)**:
  Loads all ``group_size`` query heads sharing one KV head into registers once,
  streams each ``K`` and ``V`` token ONCE from HBM using 128-bit ``uint4``
  (``8 x __half`` / ``8 x __nv_bfloat16`` = ``half8``) coalesced vector loads
  (``__ldg``), and maintains FP32 online-softmax accumulators across all
  ``group_size`` query heads in registers (giving up to ``group_size``x HBM
  bandwidth amplification on GQA).
* **Stage 2 (LogSumExp Reduce)**:
  Combines Split-K partial ``(partial_m, partial_l, partial_o)`` across
  ``n_splits`` with exact NaN-safe ``sink[h]`` handling.

Zero heavy top-level imports: importing this module never pulls in ``numpy``,
``islpy``, ``loopy``, or ``pyopencl``.
"""

from __future__ import annotations

from typing import Any

from loopty.cuda.build import parse_cuda_sm as _parse_sm
from loopty.cuda.mma_ptx import (
    EmittedCudaKernel,
    _out_dtype_info,
    _reconcile_mask_and_window,
)
from loopty.tcb_gate import verify_template_domain_contract

__all__ = ["emit_decode_fp16_gqa_cuda"]


def _decode_dtype_info(dtype: str) -> tuple[str, str, str, str, str, str]:
    norm = dtype.strip().lower()
    if norm in ("float16", "fp16", "f16", "half"):
        return (
            "float16",
            "#include <cuda_fp16.h>",
            "half",
            "__half2",
            "__half22float2",
            "f16",
        )
    if norm in ("bfloat16", "bf16"):
        return (
            "bfloat16",
            "#include <cuda_bf16.h>",
            "__nv_bfloat16",
            "__nv_bfloat162",
            "__bfloat1622float2",
            "bf16",
        )
    raise ValueError(
        f"unsupported decode dtype {dtype!r}; expected 'float16' or 'bfloat16'"
    )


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
    """Emit a two-stage FP16/BF16 ``half8`` (128-bit) Split-K GQA Decode kernel.

    Unconditionally runs :func:`loopty.tcb_gate.verify_template_domain_contract`
    with ``supported_masks=("dense", "sliding_window")`` and ``allow_guards=False``
    (even when ``verify=False``).

    Parameters
    ----------
    term_or_sched:
        A Loopty ``Term``, ``Kernel``, or ``Schedule`` whose domains are checked.
    dtype:
        KV-cache and query storage dtype: ``"float16"`` or ``"bfloat16"``.
    out_dtype:
        Final Stage-2 output dtype: ``"float32"``, ``"float16"``, or ``"bfloat16"``.
    head_dim:
        Head dimension ``D`` in ``(64, 128, 256)``.
    group_size:
        GQA query-heads-per-KV-head ratio in ``(1, 2, 4, 8)``.
    n_warps:
        Warps per CTA in Stage 1, in ``(2, 4, 8)``.
    mask:
        Optional explicit mask assertion (``"dense"`` or ``"sliding_window"``).
    window:
        Positive integer sliding-window width (required when
        ``mask == "sliding_window"`` unless inferred from constant ``Where``).
    arch:
        Target CUDA SM architecture (``sm_70`` or newer; ``sm_80+`` for BF16).
    kernel_name:
        Base symbol prefix; emits ``{kernel_name}_stage1`` and
        ``{kernel_name}_stage2``.
    verify:
        Retained for API consistency; the TCB gate always runs unconditionally.
    """
    _ = verify  # TCB domain-contract gate is permanent and unconditional.
    cert = verify_template_domain_contract(
        term_or_sched,
        template_name="decode_fp16_gqa",
        supported_masks=("dense", "sliding_window"),
        allow_guards=False,
    )
    eff_mask, eff_window = _reconcile_mask_and_window(
        cert,
        template_name="decode_fp16_gqa",
        mask=mask,
        window=window,
    )

    sm = _parse_sm(arch)
    norm_dtype, type_hdr, elem_type, vec2_type, to_f2_fn, tag = _decode_dtype_info(
        dtype
    )
    min_sm = 80 if norm_dtype == "bfloat16" else 70
    if sm < min_sm:
        raise ValueError(
            f"decode_fp16_gqa ({norm_dtype}) requires sm_{min_sm}+, got {arch!r}"
        )
    if head_dim not in (64, 128, 256):
        raise ValueError(f"head_dim must be in (64, 128, 256), got {head_dim}")
    if group_size not in (1, 2, 4, 8):
        raise ValueError(f"group_size must be in (1, 2, 4, 8), got {group_size}")
    if n_warps not in (2, 4, 8):
        raise ValueError(f"n_warps must be in (2, 4, 8), got {n_warps}")

    norm_out, out_c_type, out_hdr = _out_dtype_info(out_dtype)
    extra_hdr = f"{out_hdr}\n" if out_hdr and out_hdr != type_hdr else ""

    n_threads = n_warps * 32
    lanes_per_tok = head_dim // 8  # 8 (D=64), 16 (D=128), 32 (D=256)
    toks_per_warp = 32 // lanes_per_tok  # 4, 2, 1
    n_slots = n_warps * toks_per_warp

    # Shared memory for Stage-1 CTA reduction (one head g at a time).
    smem_bytes = (2 * n_slots + n_slots * head_dim) * 4

    mask_tag = f"win{eff_window}" if eff_mask == "sliding_window" else "dense"
    base_name = kernel_name or (
        f"loopty_decode_{tag}_g{group_size}_d{head_dim}_w{n_warps}_{mask_tag}"
    )
    stage1_name = f"{base_name}_stage1"
    stage2_name = f"{base_name}_stage2"

    # Sub-warp butterfly xor reduction offsets for lanes_per_tok in {8, 16, 32}.
    shfl_steps = []
    step = 1
    while step < lanes_per_tok:
        shfl_steps.append(
            f"            qk += __shfl_xor_sync(0xffffffffu, qk, {step});"
        )
        step <<= 1
    shfl_code = "\n".join(shfl_steps)

    if eff_mask == "dense":
        window_clamp = """    const int kv_win_start = 0;"""
    else:
        window_clamp = f"""    constexpr int WINDOW = {eff_window};
    const int kv_win_start = (n_kv > WINDOW) ? (n_kv - WINDOW) : 0;"""

    if norm_out == "float32":
        stage2_cast = "out_val"
    elif norm_out == "float16":
        stage2_cast = "__float2half_rn(out_val)"
    else:
        stage2_cast = "__float2bfloat16(out_val)"

    source = f"""{type_hdr}
{extra_hdr}#include <cstdint>
#include <math.h>

__device__ __forceinline__ void _loopty_ldg_half8_{tag}(
    float dst[8], const {elem_type} *__restrict__ ptr)
{{
    const uint4 raw = __ldg(reinterpret_cast<const uint4 *>(ptr));
    const float2 f0 = {to_f2_fn}(*reinterpret_cast<const {vec2_type} *>(&raw.x));
    const float2 f1 = {to_f2_fn}(*reinterpret_cast<const {vec2_type} *>(&raw.y));
    const float2 f2 = {to_f2_fn}(*reinterpret_cast<const {vec2_type} *>(&raw.z));
    const float2 f3 = {to_f2_fn}(*reinterpret_cast<const {vec2_type} *>(&raw.w));
    dst[0] = f0.x; dst[1] = f0.y;
    dst[2] = f1.x; dst[3] = f1.y;
    dst[4] = f2.x; dst[5] = f2.y;
    dst[6] = f3.x; dst[7] = f3.y;
}}

// Stage 1: Split-K KV scan with 128-bit uint4 (half8) loads + register-broadcast GQA.
// Grid: (n_splits, n_kv_heads, batch), Block: ({n_threads}, 1, 1).
extern "C" __global__ __launch_bounds__({n_threads}, 1) void {stage1_name}(
    float *__restrict__ partial_m,
    float *__restrict__ partial_l,
    float *__restrict__ partial_o,
    const {elem_type} *__restrict__ Q,
    const {elem_type} *__restrict__ K,
    const {elem_type} *__restrict__ V,
    float scale,
    int n_kv_heads,
    int n_kv,
    int n_splits)
{{
    constexpr int D = {head_dim};
    constexpr int GROUP = {group_size};
    constexpr int LANES_PER_TOK = {lanes_per_tok};
    constexpr int N_SLOTS = {n_slots};
    constexpr float LOG2E = 1.4426950408889634f;

    const int split_idx = static_cast<int>(blockIdx.x);
    const int kv_head = static_cast<int>(blockIdx.y);
    const int batch_idx = static_cast<int>(blockIdx.z);
    const int bh_kv = batch_idx * n_kv_heads + kv_head;
    const int bh_q_base = bh_kv * GROUP;

    const int tid = static_cast<int>(threadIdx.x);
    const int slot_id = tid / LANES_PER_TOK;
    const int lane_in_tok = tid % LANES_PER_TOK;
    const int d_off = lane_in_tok * 8;

{window_clamp}
    const int active_kv = n_kv - kv_win_start;
    const int kv_per_split = (active_kv + n_splits - 1) / n_splits;
    const int kv_start = kv_win_start + split_idx * kv_per_split;
    int kv_end = kv_start + kv_per_split;
    if (kv_end > n_kv) kv_end = n_kv;

    // Load all GROUP query heads sharing this KV head into registers ONCE.
    float q_reg[GROUP][8];
    float o_reg[GROUP][8];
    float m_reg[GROUP];
    float l_reg[GROUP];

    #pragma unroll
    for (int g = 0; g < GROUP; ++g) {{
        const {elem_type} *q_ptr =
            Q + static_cast<size_t>(bh_q_base + g) * D + d_off;
        _loopty_ldg_half8_{tag}(q_reg[g], q_ptr);
        m_reg[g] = -INFINITY;
        l_reg[g] = 0.0f;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {{
            o_reg[g][u] = 0.0f;
        }}
    }}

    const {elem_type} *k_base = K + static_cast<size_t>(bh_kv) * n_kv * D + d_off;
    const {elem_type} *v_base = V + static_cast<size_t>(bh_kv) * n_kv * D + d_off;

    // Stream each K/V token ONCE via 128-bit uint4 (half8), broadcast to GROUP heads.
    for (int j = kv_start + slot_id; j < kv_end; j += N_SLOTS) {{
        float k_vec[8];
        float v_vec[8];
        _loopty_ldg_half8_{tag}(k_vec, k_base + static_cast<size_t>(j) * D);
        _loopty_ldg_half8_{tag}(v_vec, v_base + static_cast<size_t>(j) * D);

        #pragma unroll
        for (int g = 0; g < GROUP; ++g) {{
            float qk = 0.0f;
            #pragma unroll
            for (int u = 0; u < 8; ++u) {{
                qk += q_reg[g][u] * k_vec[u];
            }}
{shfl_code}
            const float score = qk * scale;
            const float m_old = m_reg[g];
            const float m_new = fmaxf(m_old, score);
            const float alpha =
                (m_new > m_old) ? exp2f((m_old - m_new) * LOG2E) : 1.0f;
            const float p = exp2f((score - m_new) * LOG2E);

            #pragma unroll
            for (int u = 0; u < 8; ++u) {{
                o_reg[g][u] = o_reg[g][u] * alpha + p * v_vec[u];
            }}
            m_reg[g] = m_new;
            l_reg[g] = l_reg[g] * alpha + p;
        }}
    }}

    // Reduce N_SLOTS partial streams per query head in shared memory.
    extern __shared__ float smem_red[];
    float *smem_m = smem_red;
    float *smem_l = smem_m + N_SLOTS;
    float *smem_o = smem_l + N_SLOTS;

    #pragma unroll
    for (int g = 0; g < GROUP; ++g) {{
        if (lane_in_tok == 0) {{
            smem_m[slot_id] = m_reg[g];
            smem_l[slot_id] = l_reg[g];
        }}
        #pragma unroll
        for (int u = 0; u < 8; ++u) {{
            smem_o[slot_id * D + d_off + u] = o_reg[g][u];
        }}
        __syncthreads();

        if (slot_id == 0) {{
            float m_blk = -INFINITY;
            #pragma unroll
            for (int s = 0; s < N_SLOTS; ++s) {{
                if (smem_l[s] > 0.0f) {{
                    m_blk = fmaxf(m_blk, smem_m[s]);
                }}
            }}
            float l_blk = 0.0f;
            float o_blk[8] = {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}};
            #pragma unroll
            for (int s = 0; s < N_SLOTS; ++s) {{
                const float ls = smem_l[s];
                if (ls > 0.0f) {{
                    const float w = exp2f((smem_m[s] - m_blk) * LOG2E);
                    l_blk += ls * w;
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) {{
                        o_blk[u] += smem_o[s * D + d_off + u] * w;
                    }}
                }}
            }}
            const int bh_q = bh_q_base + g;
            const size_t part_idx =
                static_cast<size_t>(bh_q) * n_splits + split_idx;
            if (lane_in_tok == 0) {{
                partial_m[part_idx] = m_blk;
                partial_l[part_idx] = l_blk;
            }}
            float *po_dst = partial_o + part_idx * D + d_off;
            #pragma unroll
            for (int u = 0; u < 8; ++u) {{
                po_dst[u] = o_blk[u];
            }}
        }}
        __syncthreads();
    }}
}}

// Stage 2: Exact LogSumExp combine across n_splits with NaN-safe sink[h].
// Grid: (n_q_heads, batch, 1), Block: ({head_dim}, 1, 1).
extern "C" __global__ __launch_bounds__({head_dim}) void {stage2_name}(
    {out_c_type} *__restrict__ O,
    const float *__restrict__ partial_m,
    const float *__restrict__ partial_l,
    const float *__restrict__ partial_o,
    const float *__restrict__ sink,
    int n_q_heads,
    int n_splits)
{{
    constexpr int D = {head_dim};
    constexpr float LOG2E = 1.4426950408889634f;

    const int h_idx = static_cast<int>(blockIdx.x);
    const int batch_idx = static_cast<int>(blockIdx.y);
    const int bh_q = batch_idx * n_q_heads + h_idx;
    const int d = static_cast<int>(threadIdx.x);
    if (d >= D) return;

    const float sink_val = (sink != nullptr) ? sink[h_idx] : (-INFINITY);
    const bool has_sink = !(isinf(sink_val) && sink_val < 0.0f);

    float m_global = has_sink ? sink_val : (-INFINITY);
    const size_t base_split = static_cast<size_t>(bh_q) * n_splits;
    for (int s = 0; s < n_splits; ++s) {{
        if (partial_l[base_split + s] > 0.0f) {{
            m_global = fmaxf(m_global, partial_m[base_split + s]);
        }}
    }}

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
            "stage1_name": stage1_name,
            "stage2_name": stage2_name,
            "stage2_block_dim": (head_dim, 1, 1),
            "dtype": norm_dtype,
            "out_dtype": norm_out,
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
