"""Checked CUDA Tensor-Core WMMA (16x16x16 FP16/BF16 -> FP32) primitives.

Provides self-contained ``<mma.h>`` device helpers (emitted as Loopy preambles,
requiring no external header directory) and checked
:class:`~loopty.cuda.collectives.Collective` declarations for warp-level
``nvcuda::wmma::mma_sync`` 16x16x16 matrix-multiply-accumulate tiles.

Supported shapes and architectures:

* ``float16`` -> ``float32``: ``16 x 16 x 16`` on ``sm_70`` and newer
  (Volta, Turing, Ampere, Ada, Hopper, Blackwell).
* ``bfloat16`` -> ``float32``: ``16 x 16 x 16`` on ``sm_80`` and newer
  (Ampere, Ada, Hopper, Blackwell).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "WMMA_ARCH_MIN",
    "WMMATileSpec",
    "parse_cuda_sm",
    "wmma_fused_attention_preamble",
    "wmma_helper_preamble",
]

#: Minimum SM version required for each WMMA input dtype.
WMMA_ARCH_MIN: dict[str, int] = {
    "float16": 70,
    "bfloat16": 80,
}

#: Supported (m, n, k) tile shapes for warp-level WMMA.
WMMA_SHAPES: frozenset[tuple[int, int, int]] = frozenset({(16, 16, 16)})


def parse_cuda_sm(arch: str) -> int:
    """Return the numeric SM architecture version (e.g. ``'sm_90a' -> 90``)."""
    match = re.fullmatch(r"sm_([0-9]+)[a-z]?", arch)
    if match is None:
        raise ValueError(f"invalid CUDA architecture {arch!r}")
    return int(match.group(1))


@dataclass(frozen=True)
class WMMATileSpec:
    """Verified Tensor-Core tile specification attached to a CUDA schedule."""

    stmt_id: str
    array: str
    m: int
    n: int
    k: int
    dtype: str
    arch: str
    trans_b: bool = False


def wmma_helper_preamble(dtype: str, *, trans_b: bool = False) -> tuple[str, str]:
    """Return a Loopy ``(key, source)`` preamble defining a 16x16x16 WMMA tile helper.

    The helper executes a single warp-cooperative ``nvcuda::wmma::mma_sync``
    accumulating ``C[16, 16] += A[16, 16] * op(B)[16, 16]`` in ``float32``,
    converting ``float32`` shared/global tiles if needed so callers can pass
    either native ``__half``/``__nv_bfloat16`` or ``float`` tiles cleanly.
    """
    if dtype == "float16":
        type_header = "#include <cuda_fp16.h>"
        elem_type = "half"
        to_elem = "__float2half_rn"
        fn_suffix = "f16"
    elif dtype == "bfloat16":
        type_header = "#include <cuda_bf16.h>"
        elem_type = "__nv_bfloat16"
        to_elem = "__float2bfloat16"
        fn_suffix = "bf16"
    else:
        raise ValueError(
            f"unsupported WMMA dtype {dtype!r}; expected 'float16' or 'bfloat16'"
        )

    b_layout = "nvcuda::wmma::col_major" if trans_b else "nvcuda::wmma::row_major"
    layout_tag = "nt" if trans_b else "nn"
    fn_name = f"_loopty_wmma_{fn_suffix}_{layout_tag}_16x16x16"
    key = f"05_loopty_wmma_{fn_suffix}_{layout_tag}"
    code = f"""{type_header}
#include <mma.h>

__device__ __forceinline__ void {fn_name}(
    float *__restrict__ c_tile, int ldc,
    const {elem_type} *__restrict__ a_tile, int lda,
    const {elem_type} *__restrict__ b_tile, int ldb,
    int accumulate)
{{
    using namespace nvcuda;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, {elem_type}, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, {elem_type}, {b_layout}> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    if (accumulate) {{
        wmma::load_matrix_sync(c_frag, c_tile, ldc, wmma::mem_row_major);
    }} else {{
        wmma::fill_fragment(c_frag, 0.0f);
    }}
    wmma::load_matrix_sync(a_frag, a_tile, lda);
    wmma::load_matrix_sync(b_frag, b_tile, ldb);
    wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    wmma::store_matrix_sync(c_tile, c_frag, ldc, wmma::mem_row_major);
}}

__device__ __forceinline__ void {fn_name}_f32cast(
    float *__restrict__ c_tile, int ldc,
    const float *__restrict__ a_tile, int lda,
    const float *__restrict__ b_tile, int ldb,
    {elem_type} *__restrict__ a_scratch,
    {elem_type} *__restrict__ b_scratch,
    int lane, int accumulate)
{{
    for (int idx = lane; idx < 256; idx += 32) {{
        int r = idx >> 4;
        int c = idx & 15;
        a_scratch[idx] = {to_elem}(a_tile[r * lda + c]);
        b_scratch[idx] = {to_elem}(b_tile[r * ldb + c]);
    }}
    __syncwarp();
    {fn_name}(c_tile, ldc, a_scratch, 16, b_scratch, 16, accumulate);
}}"""
    return (key, code)


def _reference_mma_16x16x16(
    a_tile: np.ndarray, b_tile: np.ndarray, *, trans_b: bool = False
) -> np.ndarray:
    """Reference FP32 matrix product for a 16x16x16 WMMA tile."""
    a = np.asarray(a_tile, dtype=np.float32)
    b = np.asarray(b_tile, dtype=np.float32)
    return a @ (b.T if trans_b else b)


def wmma_function_name(dtype: str, *, trans_b: bool = False) -> str:
    """Return the CUDA device helper symbol for ``(dtype, trans_b)``."""
    fn_suffix = "f16" if dtype == "float16" else "bf16"
    layout_tag = "nt" if trans_b else "nn"
    return f"_loopty_wmma_{fn_suffix}_{layout_tag}_16x16x16"


def check_wmma_contract(
    *,
    m: int,
    n: int,
    k: int,
    dtype: str,
    arch: str,
    acc_dtype: Any,
) -> None:
    """Validate Tensor-Core WMMA tile shape, dtype, accumulator, and SM arch."""
    if (m, n, k) not in WMMA_SHAPES:
        supported = ", ".join(f"{s[0]}x{s[1]}x{s[2]}" for s in sorted(WMMA_SHAPES))
        raise ValueError(
            f"unsupported WMMA tile shape {m}x{n}x{k}; supported shapes: {supported}"
        )
    if dtype not in WMMA_ARCH_MIN:
        raise ValueError(
            f"unsupported WMMA input dtype {dtype!r}; "
            f"expected one of {', '.join(sorted(WMMA_ARCH_MIN))}"
        )
    sm = parse_cuda_sm(arch)
    min_sm = WMMA_ARCH_MIN[dtype]
    if sm < min_sm:
        raise ValueError(
            f"WMMA {dtype} requires sm_{min_sm} or newer, got {arch!r}"
        )
    acc_np = np.dtype(acc_dtype) if acc_dtype is not None else None
    if acc_np is not None and acc_np != np.dtype(np.float32):
        raise ValueError(
            f"WMMA accumulator must be float32, got {acc_np}"
        )


def wmma_fused_attention_preamble(
    dtype: str = "float16",
    *,
    head_dim: int = 64,
    use_cp_async: bool = True,
) -> tuple[str, str]:
    """Return a Loopy ``(key, source)`` preamble for fused WMMA FlashAttention.

    Executes ``Q @ K^T`` (16x16x16 WMMA) -> online softmax (``exp2f``) ->
    ``P @ V`` (16x16x16 WMMA) inside a single fused warp-level CUDA helper
    with 128-bit ``float4`` vectorized global loads and optional ``sm_80+``
    ``cp.async.cg.shared.global`` double-buffered shared-memory staging.
    """
    if head_dim % 16 != 0 or head_dim < 16 or head_dim > 256:
        raise ValueError(
            f"fused WMMA attention requires head_dim a multiple of 16 in [16, 256], "
            f"got {head_dim}"
        )
    if dtype == "float16":
        type_header = "#include <cuda_fp16.h>"
        elem_type = "half"
        to_elem = "__float2half_rn"
        fn_suffix = "f16"
    elif dtype == "bfloat16":
        type_header = "#include <cuda_bf16.h>"
        elem_type = "__nv_bfloat16"
        to_elem = "__float2bfloat16"
        fn_suffix = "bf16"
    else:
        raise ValueError(
            f"unsupported WMMA dtype {dtype!r}; expected 'float16' or 'bfloat16'"
        )

    from loopty.cuda.target import cp_async_preamble, vector_load_preamble

    d_tiles = head_dim // 16
    vec_code = vector_load_preamble()[1]
    cp_code = cp_async_preamble()[1] if use_cp_async else ""
    fn_name = f"_loopty_wmma_fused_attn_{fn_suffix}_d{head_dim}"
    key = f"06_loopty_wmma_fused_attn_{fn_suffix}_d{head_dim}"
    # Keep total static __shared__ strictly below 48 KB for all d <= 128.
    dbuf = use_cp_async and head_dim <= 64
    n_stages = 2 if dbuf else 1

    if use_cp_async:
        stage_kv_decl = f"""
__device__ __forceinline__ void {fn_name}_stage_kv(
    float *__restrict__ k_f32, float *__restrict__ v_f32,
    const float *__restrict__ k_gmem, const float *__restrict__ v_gmem,
    int lane)
{{
    constexpr int VEC_ELEMS = (16 * {head_dim}) / 4;
    for (int v = lane; v < VEC_ELEMS; v += 32) {{
        _loopty_cp_async_cg_16(k_f32 + v * 4, k_gmem + v * 4);
        _loopty_cp_async_cg_16(v_f32 + v * 4, v_gmem + v * 4);
    }}
    _loopty_cp_async_commit_group();
}}"""
        if dbuf:
            prefetch_init = f"""
    if (n_blocks > 0) {{
        {fn_name}_stage_kv(k_f32_buf[0], v_f32_buf[0], k_base, v_base, lane);
    }}"""
            prefetch_next = f"""
        int cur = blk & 1;
        int nxt = cur ^ 1;
        if (blk + 1 < n_blocks) {{
            {fn_name}_stage_kv(
                k_f32_buf[nxt], v_f32_buf[nxt],
                k_base + (blk + 1) * 16 * {head_dim},
                v_base + (blk + 1) * 16 * {head_dim},
                lane);
            _loopty_cp_async_wait_group<1>();
        }} else {{
            _loopty_cp_async_wait_all();
        }}
        __syncwarp();"""
        else:
            prefetch_init = ""
            prefetch_next = f"""
        int cur = 0;
        {fn_name}_stage_kv(
            k_f32_buf[0], v_f32_buf[0],
            k_base + blk * 16 * {head_dim},
            v_base + blk * 16 * {head_dim},
            lane);
        _loopty_cp_async_wait_all();
        __syncwarp();"""
    else:
        stage_kv_decl = f"""
__device__ __forceinline__ void {fn_name}_stage_kv(
    float *__restrict__ k_f32, float *__restrict__ v_f32,
    const float *__restrict__ k_gmem, const float *__restrict__ v_gmem,
    int lane)
{{
    constexpr int VEC_ELEMS = (16 * {head_dim}) / 4;
    for (int v = lane; v < VEC_ELEMS; v += 32) {{
        *reinterpret_cast<float4 *>(k_f32 + v * 4) = _loopty_ldg_f4(k_gmem + v * 4);
        *reinterpret_cast<float4 *>(v_f32 + v * 4) = _loopty_ldg_f4(v_gmem + v * 4);
    }}
}}"""
        prefetch_init = ""
        prefetch_next = f"""
        int cur = 0;
        {fn_name}_stage_kv(
            k_f32_buf[0], v_f32_buf[0],
            k_base + blk * 16 * {head_dim},
            v_base + blk * 16 * {head_dim},
            lane);
        __syncwarp();"""

    code = f"""{type_header}
#include <mma.h>
{vec_code}
{cp_code}
{stage_kv_decl}

__device__ __forceinline__ void {fn_name}(
    float *__restrict__ o_tile,
    const float *__restrict__ q_tile,
    const float *__restrict__ k_base,
    const float *__restrict__ v_base,
    float sink_val,
    float scale,
    int n_kv,
    int lane)
{{
    using namespace nvcuda;
    constexpr int D = {head_dim};
    constexpr int D_TILES = {d_tiles};
    constexpr float LOG2E = 1.4426950408889634f;
    __shared__ {elem_type} q_smem[16 * D];
    __shared__ float k_f32_buf[{n_stages}][16 * D];
    __shared__ float v_f32_buf[{n_stages}][16 * D];
    __shared__ {elem_type} kv_smem[16 * D];
    __shared__ float s_smem[256];
    __shared__ {elem_type} p_smem[256];
    __shared__ float o_smem[16 * D];
    __shared__ float m_row[16];
    __shared__ float l_row[16];
    __shared__ float alpha_row[16];

    // 128-bit vectorized Q load + cast to {elem_type} & initialize O/m/l
    for (int v = lane; v < (16 * D) / 4; v += 32) {{
        float4 qv = _loopty_ldg_f4(q_tile + v * 4);
        q_smem[v * 4 + 0] = {to_elem}(qv.x);
        q_smem[v * 4 + 1] = {to_elem}(qv.y);
        q_smem[v * 4 + 2] = {to_elem}(qv.z);
        q_smem[v * 4 + 3] = {to_elem}(qv.w);
        o_smem[v * 4 + 0] = 0.0f;
        o_smem[v * 4 + 1] = 0.0f;
        o_smem[v * 4 + 2] = 0.0f;
        o_smem[v * 4 + 3] = 0.0f;
    }}
    if (lane < 16) {{
        m_row[lane] = sink_val;
        l_row[lane] = 1.0f;
    }}
    __syncwarp();

    int n_blocks = n_kv / 16;{prefetch_init}
    for (int blk = 0; blk < n_blocks; ++blk) {{{prefetch_next}
        // Cast staged K tile to {elem_type} for Q @ K^T Tensor-Core WMMA
        for (int idx = lane; idx < 16 * D; idx += 32) {{
            kv_smem[idx] = {to_elem}(k_f32_buf[cur][idx]);
        }}
        __syncwarp();

        // Phase 1: S[16, 16] = Q[16, D] @ K[16, D]^T on Tensor Cores
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_frag;
        wmma::fill_fragment(s_frag, 0.0f);
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {{
            wmma::fragment<wmma::matrix_a, 16, 16, 16,
                           {elem_type}, wmma::row_major> q_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16,
                           {elem_type}, wmma::col_major> k_frag;
            wmma::load_matrix_sync(q_frag, q_smem + dt * 16, D);
            wmma::load_matrix_sync(k_frag, kv_smem + dt * 16, D);
            wmma::mma_sync(s_frag, q_frag, k_frag, s_frag);
        }}
        wmma::store_matrix_sync(s_smem, s_frag, 16, wmma::mem_row_major);
        __syncwarp();

        // Phase 2: Online softmax (m_new, alpha, P -> {elem_type}, l_new)
        if (lane < 16) {{
            int r = lane;
            float m_old = m_row[r];
            float m_new = m_old;
            #pragma unroll
            for (int c = 0; c < 16; ++c) {{
                float sc = s_smem[r * 16 + c] * scale;
                s_smem[r * 16 + c] = sc;
                m_new = fmaxf(m_new, sc);
            }}
            float alpha = exp2f((m_old - m_new) * LOG2E);
            float l_sum = 0.0f;
            #pragma unroll
            for (int c = 0; c < 16; ++c) {{
                float pv = exp2f((s_smem[r * 16 + c] - m_new) * LOG2E);
                p_smem[r * 16 + c] = {to_elem}(pv);
                l_sum += pv;
            }}
            m_row[r] = m_new;
            l_row[r] = l_row[r] * alpha + l_sum;
            alpha_row[r] = alpha;
        }}
        __syncwarp();

        // Cast staged V tile into shared kv_smem & rescale O tile by alpha[r]
        for (int idx = lane; idx < 16 * D; idx += 32) {{
            int r = idx / D;
            kv_smem[idx] = {to_elem}(v_f32_buf[cur][idx]);
            o_smem[idx] *= alpha_row[r];
        }}
        __syncwarp();

        // Phase 3: O[16, D] += P[16, 16] @ V[16, D] on Tensor Cores
        wmma::fragment<wmma::matrix_a, 16, 16, 16, {elem_type}, wmma::row_major> p_frag;
        wmma::load_matrix_sync(p_frag, p_smem, 16);
        #pragma unroll
        for (int dt = 0; dt < D_TILES; ++dt) {{
            wmma::fragment<wmma::matrix_b, 16, 16, 16,
                           {elem_type}, wmma::row_major> v_frag;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_frag;
            wmma::load_matrix_sync(o_frag, o_smem + dt * 16, D, wmma::mem_row_major);
            wmma::load_matrix_sync(v_frag, kv_smem + dt * 16, D);
            wmma::mma_sync(o_frag, p_frag, v_frag, o_frag);
            wmma::store_matrix_sync(o_smem + dt * 16, o_frag, D, wmma::mem_row_major);
        }}
        __syncwarp();
    }}

    // Coalesced 128-bit epilogue store: O[r, e] / l_row[r]
    for (int v = lane; v < (16 * D) / 4; v += 32) {{
        int base = v * 4;
        float inv_l = 1.0f / l_row[base / D];
        float4 out_v;
        out_v.x = o_smem[base + 0] * inv_l;
        out_v.y = o_smem[base + 1] * inv_l;
        out_v.z = o_smem[base + 2] * inv_l;
        out_v.w = o_smem[base + 3] * inv_l;
        *reinterpret_cast<float4 *>(o_tile + base) = out_v;
    }}
}}"""
    return (key, code)
