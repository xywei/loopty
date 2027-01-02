"""Checked CUDA Tensor-Core WMMA (FP16/BF16 16x16x16 & FP64 8x8x4 DMMA) primitives."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from loopty.backends.cuda._ptx_common import resolve_half_dtype
from loopty.backends.cuda.arch import resolve_cuda_arch
from loopty.backends.cuda.attention import wmma_fused_attention_preamble
from loopty.backends.cuda.build import parse_cuda_sm

__all__ = [
    "WMMA_ARCH_MIN",
    "WMMA_DEFAULT_SHAPE",
    "WMMA_SHAPES",
    "WMMA_SHAPES_BY_DTYPE",
    "WMMATileSpec",
    "check_wmma_contract",
    "normalize_wmma_dtype",
    "parse_cuda_sm",
    "wmma_function_name",
    "wmma_fused_attention_preamble",
    "wmma_helper_preamble",
]

WMMA_ARCH_MIN: dict[str, int] = {"float16": 70, "bfloat16": 80, "float64": 80}
WMMA_DEFAULT_SHAPE: dict[str, tuple[int, int, int]] = {
    "float16": (16, 16, 16),
    "bfloat16": (16, 16, 16),
    "float64": (8, 8, 4),
}
WMMA_SHAPES_BY_DTYPE: dict[str, frozenset[tuple[int, int, int]]] = {
    "float16": frozenset({(16, 16, 16)}),
    "bfloat16": frozenset({(16, 16, 16)}),
    "float64": frozenset({(8, 8, 4)}),
}
WMMA_SHAPES: frozenset[tuple[int, int, int]] = frozenset({(16, 16, 16), (8, 8, 4)})

_DTYPE_ALIASES = {
    "f16": "float16",
    "fp16": "float16",
    "half": "float16",
    "float16": "float16",
    "bf16": "bfloat16",
    "bfloat16": "bfloat16",
    "f64": "float64",
    "fp64": "float64",
    "double": "float64",
    "float64": "float64",
}


def normalize_wmma_dtype(dtype: Any) -> str:
    """Normalize a string or NumPy/Python dtype into a canonical WMMA dtype key."""
    if isinstance(dtype, str):
        key = dtype.strip().lower()
        return _DTYPE_ALIASES.get(key, key)
    if dtype is float or dtype is np.float64:
        return "float64"
    if dtype is np.float16:
        return "float16"
    try:
        np_dt = np.dtype(dtype)
        if np_dt == np.dtype(np.float64):
            return "float64"
        if np_dt == np.dtype(np.float16):
            return "float16"
        return np_dt.name
    except TypeError:
        return str(dtype)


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
    level: str = "wmma"
    warps: int | None = None
    stages: int = 2


def _wmma_fp64_helper_preamble(*, trans_b: bool = False) -> tuple[str, str]:
    """Return a self-contained FP64 ``8x8x4`` DMMA (``sm_80+``) preamble."""
    from loopty.backends.cuda.target import cp_async_preamble, vector_load_preamble

    b_layout = "nvcuda::wmma::col_major" if trans_b else "nvcuda::wmma::row_major"
    layout_tag = "nt" if trans_b else "nn"
    fn_name = f"_loopty_wmma_f64_{layout_tag}_8x8x4"
    key = f"05_loopty_wmma_f64_{layout_tag}"
    vec_code, cp_code = vector_load_preamble()[1], cp_async_preamble()[1]

    if trans_b:
        b_rows, b_ldm, b_shift, b_mask = 8, 6, 1, 1
        b_src_expr = "b_base + static_cast<size_t>(br) * ldb + k_off + bc2 * 2"
        scalar_b_idx = "static_cast<size_t>(c) * ldb + k"
    else:
        b_rows, b_ldm, b_shift, b_mask = 4, 10, 2, 3
        b_src_expr = "b_base + static_cast<size_t>(k_off + br) * ldb + bc2 * 2"
        scalar_b_idx = "static_cast<size_t>(k) * ldb + c"

    def _stage_ab(use_cp: bool) -> str:
        a_dst = "&a_smem[stage][ar][ac2 * 2]"
        a_src = "a_base + static_cast<size_t>(ar) * lda + k_off + ac2 * 2"
        b_dst = "&b_smem[stage][br][bc2 * 2]"
        a_load = (
            f"_loopty_cp_async_cg_16({a_dst}, {a_src});"
            if use_cp
            else f"*reinterpret_cast<double2 *>({a_dst}) = _loopty_ldg_d2({a_src});"
        )
        b_load = (
            f"_loopty_cp_async_cg_16({b_dst}, {b_src_expr});"
            if use_cp
            else (
                f"*reinterpret_cast<double2 *>({b_dst}) = "
                f"_loopty_ldg_d2({b_src_expr});"
            )
        )
        return (
            "        if (lane < 16) {\n"
            f"            int ar = lane >> 1, ac2 = lane & 1;\n            {a_load}\n"
            "        } else {\n"
            f"            int t = lane - 16, br = t >> {b_shift}, bc2 = t & {b_mask};\n"
            f"            {b_load}\n"
            "        }"
        )

    stage_cp = _stage_ab(True)
    stage_fb = _stage_ab(False)

    code = f"""#include <mma.h>
{vec_code}
{cp_code}

__device__ __forceinline__ void {fn_name}(
    double *__restrict__ c_tile, int ldc,
    const double *__restrict__ a_tile, int lda,
    const double *__restrict__ b_tile, int ldb,
    int accumulate)
{{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    using namespace nvcuda;
    wmma::fragment<wmma::matrix_a, 8, 8, 4, double, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 8, 8, 4, double, {b_layout}> b_frag;
    wmma::fragment<wmma::accumulator, 8, 8, 4, double> c_frag;
    if (accumulate) wmma::load_matrix_sync(c_frag, c_tile, ldc, wmma::mem_row_major);
    else wmma::fill_fragment(c_frag, 0.0);
    wmma::load_matrix_sync(a_frag, a_tile, lda);
    wmma::load_matrix_sync(b_frag, b_tile, ldb);
    wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    wmma::store_matrix_sync(c_tile, c_frag, ldc, wmma::mem_row_major);
#else
    const int lane = threadIdx.x & 31;
    for (int idx = lane; idx < 64; idx += 32) {{
        int r = idx >> 3, c = idx & 7;
        double acc = accumulate ? c_tile[static_cast<size_t>(r) * ldc + c] : 0.0;
        #pragma unroll
        for (int k = 0; k < 4; ++k)
            acc += a_tile[static_cast<size_t>(r) * lda + k] * b_tile[{scalar_b_idx}];
        c_tile[static_cast<size_t>(r) * ldc + c] = acc;
    }}
#endif
}}

__device__ __forceinline__ void {fn_name}_kloop(
    double *__restrict__ c_tile, int ldc,
    const double *__restrict__ a_base, int lda,
    const double *__restrict__ b_base, int ldb,
    int k_dim, int lane)
{{
    __shared__ double a_smem[2][8][6];
    __shared__ double b_smem[2][{b_rows}][{b_ldm}];
    const int n_tiles = k_dim / 4;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    using namespace nvcuda;
    wmma::fragment<wmma::accumulator, 8, 8, 4, double> c_frag;
    wmma::fill_fragment(c_frag, 0.0);
    if (n_tiles > 0) {{
        const int stage = 0, k_off = 0;
{stage_cp}
        _loopty_cp_async_commit_group();
    }}
    for (int tk = 0; tk < n_tiles; ++tk) {{
        const int cur = tk & 1, nxt = cur ^ 1;
        if (tk + 1 < n_tiles) {{
            const int stage = nxt, k_off = (tk + 1) * 4;
{stage_cp}
            _loopty_cp_async_commit_group();
            _loopty_cp_async_wait_group<1>();
        }} else {{
            _loopty_cp_async_wait_all();
        }}
        __syncwarp();
        wmma::fragment<wmma::matrix_a, 8, 8, 4, double, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 8, 8, 4, double, {b_layout}> b_frag;
        wmma::load_matrix_sync(a_frag, &a_smem[cur][0][0], 6);
        wmma::load_matrix_sync(b_frag, &b_smem[cur][0][0], {b_ldm});
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        __syncwarp();
    }}
    wmma::store_matrix_sync(c_tile, c_frag, ldc, wmma::mem_row_major);
#else
    for (int idx = lane; idx < 64; idx += 32)
        c_tile[static_cast<size_t>(idx >> 3) * ldc + (idx & 7)] = 0.0;
    for (int tk = 0; tk < n_tiles; ++tk) {{
        const int stage = 0, k_off = tk * 4;
{stage_fb}
        __syncwarp();
        {fn_name}(c_tile, ldc, &a_smem[0][0][0], 6, &b_smem[0][0][0], {b_ldm}, 1);
        __syncwarp();
    }}
#endif
}}"""
    return (key, code)


def wmma_helper_preamble(dtype: Any, *, trans_b: bool = False) -> tuple[str, str]:
    """Return a Loopy ``(key, source)`` preamble defining a WMMA/DMMA tile helper."""
    norm = normalize_wmma_dtype(dtype)
    if norm == "float64":
        return _wmma_fp64_helper_preamble(trans_b=trans_b)
    if norm not in ("float16", "bfloat16"):
        raise ValueError(
            f"unsupported WMMA dtype {dtype!r}; "
            "expected 'float16', 'bfloat16', or 'float64'"
        )
    spec = resolve_half_dtype(norm, context="WMMA")
    b_layout = "nvcuda::wmma::col_major" if trans_b else "nvcuda::wmma::row_major"
    layout_tag = "nt" if trans_b else "nn"
    fn_name = f"_loopty_wmma_{spec.ptx_tag}_{layout_tag}_16x16x16"
    key = f"05_loopty_wmma_{spec.ptx_tag}_{layout_tag}"
    b_at = "k0" if trans_b else "static_cast<long long>(k0) * ldb"
    # The sum starts at 0, so a product over no terms stores 0.
    acc = """    using namespace nvcuda;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);"""
    frags = f"""\
        wmma::fragment<wmma::matrix_a, 16, 16, 16, {spec.c_type}, wmma::row_major>
            a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, {spec.c_type}, {b_layout}> b_frag;"""
    code = f"""{spec.header}
#include <mma.h>

__device__ __forceinline__ void {fn_name}(
    float *__restrict__ c_tile, int ldc,
    const {spec.c_type} *__restrict__ a_tile, int lda,
    const {spec.c_type} *__restrict__ b_tile, int ldb,
    int accumulate)
{{
    using namespace nvcuda;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, {spec.c_type}, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, {spec.c_type}, {b_layout}> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    if (accumulate) wmma::load_matrix_sync(c_frag, c_tile, ldc, wmma::mem_row_major);
    else wmma::fill_fragment(c_frag, 0.0f);
    wmma::load_matrix_sync(a_frag, a_tile, lda);
    wmma::load_matrix_sync(b_frag, b_tile, ldb);
    wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    wmma::store_matrix_sync(c_tile, c_frag, ldc, wmma::mem_row_major);
}}

__device__ __forceinline__ void {fn_name}_kloop(
    float *__restrict__ c_tile, int ldc,
    const {spec.c_type} *__restrict__ a_base, int lda,
    const {spec.c_type} *__restrict__ b_base, int ldb,
    int k_dim)
{{
{acc}
    for (int tk = 0; tk < k_dim / 16; ++tk) {{
        const int k0 = tk * 16;
{frags}
        wmma::load_matrix_sync(a_frag, a_base + k0, lda);
        wmma::load_matrix_sync(b_frag, b_base + {b_at}, ldb);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }}
    wmma::store_matrix_sync(c_tile, c_frag, ldc, wmma::mem_row_major);
}}

__device__ __forceinline__ void {fn_name}_kloop_f32cast(
    float *__restrict__ c_tile, int ldc,
    const float *__restrict__ a_base, int lda,
    const float *__restrict__ b_base, int ldb,
    int k_dim, {spec.c_type} *__restrict__ a_scratch,
    {spec.c_type} *__restrict__ b_scratch, int lane)
{{
{acc}
    for (int tk = 0; tk < k_dim / 16; ++tk) {{
        const int k0 = tk * 16;
        const float *a_tile = a_base + k0, *b_tile = b_base + {b_at};
        for (int idx = lane; idx < 256; idx += 32) {{
            int r = idx >> 4, c = idx & 15;
            a_scratch[idx] = {spec.from_f32}(a_tile[static_cast<size_t>(r) * lda + c]);
            b_scratch[idx] = {spec.from_f32}(b_tile[static_cast<size_t>(r) * ldb + c]);
        }}
        __syncwarp();
{frags}
        wmma::load_matrix_sync(a_frag, a_scratch, 16);
        wmma::load_matrix_sync(b_frag, b_scratch, 16);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        __syncwarp();
    }}
    wmma::store_matrix_sync(c_tile, c_frag, ldc, wmma::mem_row_major);
}}"""
    return (key, code)


def wmma_function_name(dtype: Any, *, trans_b: bool = False) -> str:
    """Return the CUDA device helper symbol for ``(dtype, trans_b)``."""
    norm = normalize_wmma_dtype(dtype)
    layout_tag = "nt" if trans_b else "nn"
    if norm == "float64":
        return f"_loopty_wmma_f64_{layout_tag}_8x8x4"
    fn_suffix = "f16" if norm == "float16" else "bf16"
    return f"_loopty_wmma_{fn_suffix}_{layout_tag}_16x16x16"


def check_wmma_contract(
    *, m: int, n: int, k: int, dtype: Any, arch: str, acc_dtype: Any
) -> None:
    """Validate Tensor-Core WMMA/DMMA tile shape, dtype, accumulator, and SM arch."""
    norm = normalize_wmma_dtype(dtype)
    if norm not in WMMA_ARCH_MIN:
        raise ValueError(
            f"unsupported WMMA input dtype {dtype!r}; "
            f"expected one of {', '.join(sorted(WMMA_ARCH_MIN))}"
        )
    allowed_shapes = WMMA_SHAPES_BY_DTYPE[norm]
    if (m, n, k) not in allowed_shapes:
        supported = ", ".join(f"{s[0]}x{s[1]}x{s[2]}" for s in sorted(allowed_shapes))
        raise ValueError(
            f"unsupported WMMA tile shape {m}x{n}x{k} for {norm}; "
            f"supported shapes: {supported}"
        )
    arch_spec = resolve_cuda_arch(arch)
    arch_spec.require("wmma", context=f"WMMA {norm}")
    if norm == "bfloat16":
        arch_spec.require("bf16", context="WMMA bfloat16")
    elif norm == "float64":
        arch_spec.require("dmma", context="WMMA float64")
    else:
        arch_spec.require("fp16", context="WMMA float16")
    sm = arch_spec.sm_version
    min_sm = WMMA_ARCH_MIN[norm]
    if sm < min_sm:
        raise ValueError(f"WMMA {norm} requires sm_{min_sm} or newer, got {arch!r}")
    expected_acc = np.dtype(np.float64 if norm == "float64" else np.float32)
    acc_np = np.dtype(acc_dtype) if acc_dtype is not None else None
    if acc_np is not None and acc_np != expected_acc:
        raise ValueError(
            f"WMMA {norm} accumulator must be {expected_acc}, got {acc_np}"
        )
