"""Checked CUDA Tensor-Core WMMA (FP16/BF16 16x16x16 & FP64 8x8x4 DMMA) primitives.

Provides self-contained ``<mma.h>`` device helpers (emitted as Loopy preambles,
requiring no external header directory) and checked
:class:`~loopty.cuda.collectives.Collective` declarations for warp-level
``nvcuda::wmma::mma_sync`` matrix-multiply-accumulate tiles.

Supported shapes and architectures:

* ``float16`` -> ``float32``: ``16 x 16 x 16`` on ``sm_70`` and newer
  (Volta, Turing, Ampere, Ada, Hopper, Blackwell).
* ``bfloat16`` -> ``float32``: ``16 x 16 x 16`` on ``sm_80`` and newer
  (Ampere, Ada, Hopper, Blackwell).
* ``float64`` -> ``float64`` (``dmma.sync.aligned.m8n8k4``): ``8 x 8 x 4`` on
  ``sm_80`` and newer (Ampere, Hopper, Blackwell).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from loopty.cuda.attention import wmma_fused_attention_preamble
from loopty.cuda.build import parse_cuda_sm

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

#: Minimum SM version required for each WMMA input dtype.
WMMA_ARCH_MIN: dict[str, int] = {
    "float16": 70,
    "bfloat16": 80,
    "float64": 80,
}

#: Default ``(m, n, k)`` tile shape per normalized WMMA dtype.
WMMA_DEFAULT_SHAPE: dict[str, tuple[int, int, int]] = {
    "float16": (16, 16, 16),
    "bfloat16": (16, 16, 16),
    "float64": (8, 8, 4),
}

#: Supported ``(m, n, k)`` tile shapes per normalized WMMA dtype.
WMMA_SHAPES_BY_DTYPE: dict[str, frozenset[tuple[int, int, int]]] = {
    "float16": frozenset({(16, 16, 16)}),
    "bfloat16": frozenset({(16, 16, 16)}),
    "float64": frozenset({(8, 8, 4)}),
}

#: Union of all supported ``(m, n, k)`` tile shapes for warp-level WMMA.
WMMA_SHAPES: frozenset[tuple[int, int, int]] = frozenset(
    {(16, 16, 16), (8, 8, 4)}
)


def normalize_wmma_dtype(dtype: Any) -> str:
    """Normalize a string or NumPy/Python dtype into a canonical WMMA dtype key."""
    if isinstance(dtype, str):
        key = dtype.strip().lower()
        aliases = {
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
        return aliases.get(key, key)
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
    """Return a self-contained FP64 ``8x8x4`` DMMA (``sm_80+``) preamble.

    Includes:
    - ``_loopty_ldg_d2`` 128-bit ``double2`` vectorized global loads;
    - ``cp.async.cg.shared.global`` double-buffered ``__shared__`` staging
      with 16-byte-aligned ``+2`` bank-conflict-free padding (satisfying both
      16B ``cp.async`` and 16B ``wmma::load_matrix_sync`` double alignment);
    - Single-tile ``_loopty_wmma_f64_{nn|nt}_8x8x4`` and register-resident
      K-loop ``_loopty_wmma_f64_{nn|nt}_8x8x4_kloop`` guarded by
      ``#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)``.
    """
    from loopty.cuda.target import cp_async_preamble, vector_load_preamble

    b_layout = "nvcuda::wmma::col_major" if trans_b else "nvcuda::wmma::row_major"
    layout_tag = "nt" if trans_b else "nn"
    fn_name = f"_loopty_wmma_f64_{layout_tag}_8x8x4"
    key = f"05_loopty_wmma_f64_{layout_tag}"
    vec_code = vector_load_preamble()[1]
    cp_code = cp_async_preamble()[1]

    if trans_b:
        # B tile is 8x4 (N=8 rows, K=4 cols, col-major to WMMA -> B^T is 4x8).
        # Row stride = 4 + 2 = 6 doubles (48B, 16B-aligned, bank-conflict-free).
        b_smem_decl = "__shared__ double b_smem[2][8][6];"
        b_ldm = "6"
        stage_b_cp = (
            "        int t = lane - 16;\n"
            "        int br = t >> 1;\n"
            "        int bc2 = t & 1;\n"
            "        _loopty_cp_async_cg_16(\n"
            "            &b_smem[stage][br][bc2 * 2],\n"
            "            b_base + br * ldb + k_off + bc2 * 2);"
        )
        stage_b_fallback = (
            "        int t = lane - 16;\n"
            "        int br = t >> 1;\n"
            "        int bc2 = t & 1;\n"
            "        *reinterpret_cast<double2 *>(&b_smem[stage][br][bc2 * 2]) =\n"
            "            _loopty_ldg_d2(b_base + br * ldb + k_off + bc2 * 2);"
        )
        scalar_b_idx = "c * ldb + k"
    else:
        # B tile is 4x8 (K=4 rows, N=8 cols, row-major).
        # Row stride = 8 + 2 = 10 doubles (80B, 16B-aligned, bank-conflict-free).
        b_smem_decl = "__shared__ double b_smem[2][4][10];"
        b_ldm = "10"
        stage_b_cp = (
            "        int t = lane - 16;\n"
            "        int br = t >> 2;\n"
            "        int bc2 = t & 3;\n"
            "        _loopty_cp_async_cg_16(\n"
            "            &b_smem[stage][br][bc2 * 2],\n"
            "            b_base + (k_off + br) * ldb + bc2 * 2);"
        )
        stage_b_fallback = (
            "        int t = lane - 16;\n"
            "        int br = t >> 2;\n"
            "        int bc2 = t & 3;\n"
            "        *reinterpret_cast<double2 *>(&b_smem[stage][br][bc2 * 2]) =\n"
            "            _loopty_ldg_d2(b_base + (k_off + br) * ldb + bc2 * 2);"
        )
        scalar_b_idx = "k * ldb + c"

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
    if (accumulate) {{
        wmma::load_matrix_sync(c_frag, c_tile, ldc, wmma::mem_row_major);
    }} else {{
        wmma::fill_fragment(c_frag, 0.0);
    }}
    wmma::load_matrix_sync(a_frag, a_tile, lda);
    wmma::load_matrix_sync(b_frag, b_tile, ldb);
    wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    wmma::store_matrix_sync(c_tile, c_frag, ldc, wmma::mem_row_major);
#else
    const int lane = threadIdx.x & 31;
    for (int idx = lane; idx < 64; idx += 32) {{
        int r = idx >> 3;
        int c = idx & 7;
        double acc = accumulate ? c_tile[r * ldc + c] : 0.0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {{
            acc += a_tile[r * lda + k] * b_tile[{scalar_b_idx}];
        }}
        c_tile[r * ldc + c] = acc;
    }}
#endif
}}

__device__ __forceinline__ void {fn_name}_kloop(
    double *__restrict__ c_tile, int ldc,
    const double *__restrict__ a_base, int lda,
    const double *__restrict__ b_base, int ldb,
    int k_dim, int lane)
{{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    using namespace nvcuda;
    // Double-buffered shared tiles with +2 double (16B) bank-conflict padding
    // so every row is 16-byte aligned for cp.async.cg and wmma::load_matrix_sync.
    __shared__ double a_smem[2][8][6];
    {b_smem_decl}
    wmma::fragment<wmma::accumulator, 8, 8, 4, double> c_frag;
    wmma::fill_fragment(c_frag, 0.0);
    const int n_tiles = k_dim / 4;
    if (n_tiles > 0) {{
        const int stage = 0;
        const int k_off = 0;
        if (lane < 16) {{
            int ar = lane >> 1;
            int ac2 = lane & 1;
            _loopty_cp_async_cg_16(
                &a_smem[stage][ar][ac2 * 2],
                a_base + ar * lda + k_off + ac2 * 2);
        }} else {{
{stage_b_cp}
        }}
        _loopty_cp_async_commit_group();
    }}
    for (int tk = 0; tk < n_tiles; ++tk) {{
        const int cur = tk & 1;
        const int nxt = cur ^ 1;
        if (tk + 1 < n_tiles) {{
            const int stage = nxt;
            const int k_off = (tk + 1) * 4;
            if (lane < 16) {{
                int ar = lane >> 1;
                int ac2 = lane & 1;
                _loopty_cp_async_cg_16(
                    &a_smem[stage][ar][ac2 * 2],
                    a_base + ar * lda + k_off + ac2 * 2);
            }} else {{
{stage_b_cp}
            }}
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
    __shared__ double a_smem[2][8][6];
    {b_smem_decl}
    for (int idx = lane; idx < 64; idx += 32) {{
        c_tile[(idx >> 3) * ldc + (idx & 7)] = 0.0;
    }}
    const int n_tiles = k_dim / 4;
    for (int tk = 0; tk < n_tiles; ++tk) {{
        const int stage = 0;
        const int k_off = tk * 4;
        if (lane < 16) {{
            int ar = lane >> 1;
            int ac2 = lane & 1;
            *reinterpret_cast<double2 *>(&a_smem[stage][ar][ac2 * 2]) =
                _loopty_ldg_d2(a_base + ar * lda + k_off + ac2 * 2);
        }} else {{
{stage_b_fallback}
        }}
        __syncwarp();
        {fn_name}(c_tile, ldc, &a_smem[0][0][0], 6, &b_smem[0][0][0], {b_ldm}, 1);
        __syncwarp();
    }}
#endif
}}"""
    return (key, code)


def wmma_helper_preamble(dtype: Any, *, trans_b: bool = False) -> tuple[str, str]:
    """Return a Loopy ``(key, source)`` preamble defining a WMMA/DMMA tile helper.

    - For ``float16`` / ``bfloat16``: 16x16x16 WMMA accumulating in ``float32``.
    - For ``float64`` (``dmma.sync.aligned.m8n8k4``): 8x8x4 FP64 DMMA on
      ``sm_80+`` with ``cp.async`` double buffering, ``+2`` (16B) bank-conflict
      padding, and 128-bit ``double2`` loads.
    """
    norm = normalize_wmma_dtype(dtype)
    if norm == "float64":
        return _wmma_fp64_helper_preamble(trans_b=trans_b)
    if norm == "float16":
        type_header = "#include <cuda_fp16.h>"
        elem_type = "half"
        to_elem = "__float2half_rn"
        fn_suffix = "f16"
    elif norm == "bfloat16":
        type_header = "#include <cuda_bf16.h>"
        elem_type = "__nv_bfloat16"
        to_elem = "__float2bfloat16"
        fn_suffix = "bf16"
    else:
        raise ValueError(
            f"unsupported WMMA dtype {dtype!r}; "
            "expected 'float16', 'bfloat16', or 'float64'"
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


def wmma_function_name(dtype: Any, *, trans_b: bool = False) -> str:
    """Return the CUDA device helper symbol for ``(dtype, trans_b)``."""
    norm = normalize_wmma_dtype(dtype)
    layout_tag = "nt" if trans_b else "nn"
    if norm == "float64":
        return f"_loopty_wmma_f64_{layout_tag}_8x8x4"
    fn_suffix = "f16" if norm == "float16" else "bf16"
    return f"_loopty_wmma_{fn_suffix}_{layout_tag}_16x16x16"


def check_wmma_contract(
    *,
    m: int,
    n: int,
    k: int,
    dtype: Any,
    arch: str,
    acc_dtype: Any,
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
        supported = ", ".join(
            f"{s[0]}x{s[1]}x{s[2]}" for s in sorted(allowed_shapes)
        )
        raise ValueError(
            f"unsupported WMMA tile shape {m}x{n}x{k} for {norm}; "
            f"supported shapes: {supported}"
        )
    sm = parse_cuda_sm(arch)
    min_sm = WMMA_ARCH_MIN[norm]
    if sm < min_sm:
        raise ValueError(
            f"WMMA {norm} requires sm_{min_sm} or newer, got {arch!r}"
        )
    expected_acc = np.dtype(np.float64 if norm == "float64" else np.float32)
    acc_np = np.dtype(acc_dtype) if acc_dtype is not None else None
    if acc_np is not None and acc_np != expected_acc:
        raise ValueError(
            f"WMMA {norm} accumulator must be {expected_acc}, got {acc_np}"
        )
