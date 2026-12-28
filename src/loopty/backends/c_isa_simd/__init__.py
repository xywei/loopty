"""Native host C SIMD lowerings: AVX-512 BF16, AVX-512 VNNI, AVX2, ARM64 SDOT.

Provides verified, portable C emitters and cached native shared-library
compilers for:

* **BF16 storage + FP32 accumulation** (``#ifdef __AVX512BF16__`` using
  ``_mm512_dpbf16_ps`` and ``_mm512_cvtne2ps_pbh`` in an ``8x32`` register-tiled
  cache-blocked microkernel, plus bit-exact portable ``uint16_t`` fallback).
* **W7A8 & Q8_0 quantized linear/GEMM/GEMV** (``#ifdef __AVX512VNNI__`` using
  ``_mm512_dpbusd_epi32`` in a ``6x4`` register-tiled microkernel,
  ``#elif defined(__ARM_FEATURE_DOTPROD)`` using ``vdotq_s32``,
  ``#elif defined(__AVX2__)``, plus exact portable C fallback).

Imports no ``loopy``, ``islpy``, or ``pyopencl`` at module import time so
``import loopty`` remains lazy.
"""

from __future__ import annotations

from .bf16_linear import (
    _C_BF16_COMMON_HELPERS as _C_BF16_COMMON_HELPERS,
)
from .bf16_linear import (
    CBF16LinearLowering,
    CCompiledBF16Linear,
    compile_c_bf16_linear,
    detect_c_bf16_linear,
    emit_c_bf16_linear_source,
)
from .common import (
    HostCIsa,
    PackedBF16Weights,
    c_isa_compile_flags,
    decode_bf16_u16,
    detect_host_c_isa,
    encode_bf16_u16,
    pack_bf16_weights,
    preferred_c_bf16_isa,
    preferred_c_vnni_isa,
)
from .common import (
    _compile_shared_c as _compile_shared_c,
)
from .common import (
    as_float32 as as_float32,
)
from .flash_attention import (
    CBF16FlashAttentionConfig,
    CCompiledBF16FlashAttention,
    compile_c_bf16_flash_attention,
)
from .flash_attention_c_src import emit_c_bf16_flash_attention_source
from .ozaki_c_src import emit_c_ozaki_fp64_gemm_source
from .ozaki_gemm import (
    CCompiledOzakiFP64Gemm,
    COzakiFP64GemmLowering,
    OzakiGemmTimings,
    compile_c_ozaki_fp64_gemm,
    detect_c_ozaki_fp64_gemm,
    detect_c_ozaki_sliced_term,
)
from .quantized import (
    CCompiledQuantized,
    compile_c_quantized,
    emit_c_quantized_source,
)
from .quantized import (
    supports_c_quantized_simd as supports_c_quantized_simd,
)

__all__ = [
    "CBF16FlashAttentionConfig",
    "CCompiledBF16FlashAttention",
    "CCompiledBF16Linear",
    "CCompiledOzakiFP64Gemm",
    "CCompiledQuantized",
    "CBF16LinearLowering",
    "COzakiFP64GemmLowering",
    "HostCIsa",
    "OzakiGemmTimings",
    "PackedBF16Weights",
    "c_isa_compile_flags",
    "compile_c_bf16_flash_attention",
    "compile_c_bf16_linear",
    "compile_c_ozaki_fp64_gemm",
    "compile_c_quantized",
    "decode_bf16_u16",
    "detect_c_bf16_linear",
    "detect_c_ozaki_fp64_gemm",
    "detect_c_ozaki_sliced_term",
    "detect_host_c_isa",
    "emit_c_bf16_flash_attention_source",
    "emit_c_bf16_linear_source",
    "emit_c_ozaki_fp64_gemm_source",
    "emit_c_quantized_source",
    "encode_bf16_u16",
    "pack_bf16_weights",
    "preferred_c_bf16_isa",
    "preferred_c_vnni_isa",
]
