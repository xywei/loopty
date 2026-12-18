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
