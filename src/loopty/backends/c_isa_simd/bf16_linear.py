"""Native-C AVX-512 BF16 linear/GEMM/GEMV pattern detection, emitter, and runner."""

from __future__ import annotations

import ctypes
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .common import (
    PackedBF16Weights,
    _call_encode_bf16_u16,
    _compile_shared_c,
    c_isa_compile_flags,
    pack_bf16_weights,
)

# ---------------------------------------------------------------------------
# BF16 Linear/GEMM Pattern Detection & Native-C AVX-512 Emitter
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CBF16LinearLowering:
    """Verified native-C AVX-512 BF16 linear/GEMM/GEMV lowering descriptor."""

    fn_name: str
    act_name: str
    weight_name: str
    out_name: str
    bias_name: str | None
    is_batched: bool
    weight_transposed: bool
    round_out_bf16: bool
    bias_bf16: bool
    param_order: tuple[str, ...]
    certificate: Any


def detect_c_bf16_linear(
    term: Any,
    arr_specs: Mapping[str, Any],
    accum_spec: Any,
) -> CBF16LinearLowering | None:
    """Detect dense linear/GEMM/GEMV eligible for native-C AVX-512 BF16 lowering.

    Enforces the permanent default-deny TCB domain-contract gate before
    accepting any specialized template. Returns ``None`` if the kernel is not a
    dense linear/GEMM/GEMV or fails the TCB gate (caller falls back safely).
    """
    if getattr(accum_spec, "storage_fmt", None) != "fp32":
        return None

    from loopty.ir.term import ArrType
    from loopty.schedule.quantize import _analyze_linear_kernel
    from loopty.verify.tcb_gate import (
        UnsupportedTemplateLowering,
        verify_template_domain_contract,
    )

    try:
        cert = verify_template_domain_contract(
            term,
            template_name=f"c_avx512_bf16:{term.name}",
            supported_masks=("dense",),
            allow_guards=False,
        )
    except UnsupportedTemplateLowering:
        return None

    # Candidate 2D array parameters that could act as the weight matrix.
    cand_2d = [
        name
        for name, typ in term.params
        if isinstance(typ, ArrType) and typ.ndim == 2
    ]
    pattern = None
    # Prefer non-transposed weight (e.g. ml.linear's w[o, j]) when both are 2D
    for cand in reversed(cand_2d):
        try:
            pat = _analyze_linear_kernel(term, cand)
        except ValueError:
            continue
        if not pat.weight_transposed:
            pattern = pat
            break
        if pattern is None:
            pattern = pat
    if pattern is None:
        return None

    x_spec = arr_specs.get(pattern.act_name)
    w_spec = arr_specs.get(pattern.weight_name)
    out_spec = arr_specs.get(pattern.out_name)
    if (
        getattr(x_spec, "storage_fmt", None) != "bf16"
        or getattr(w_spec, "storage_fmt", None) != "bf16"
        or out_spec is None
    ):
        return None

    round_out_bf16 = getattr(out_spec, "storage_fmt", None) == "bf16"
    bias_spec = arr_specs.get(pattern.bias_name) if pattern.bias_name else None
    bias_bf16 = getattr(bias_spec, "storage_fmt", None) == "bf16"
    param_order = tuple(name for name, _ in term.params)
    return CBF16LinearLowering(
        fn_name=f"{term.name}_bf16_c",
        act_name=pattern.act_name,
        weight_name=pattern.weight_name,
        out_name=pattern.out_name,
        bias_name=pattern.bias_name,
        is_batched=pattern.is_batched,
        weight_transposed=pattern.weight_transposed,
        round_out_bf16=round_out_bf16,
        bias_bf16=bias_bf16,
        param_order=param_order,
        certificate=cert,
    )


_C_BF16_COMMON_HELPERS = r"""\
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#if defined(_OPENMP)
#include <omp.h>
#endif
#if defined(__AVX512BF16__) && defined(__AVX512F__)
#include <immintrin.h>
#endif

static inline uint16_t loopty_f32_to_bf16_rne(float x) {
  uint32_t u;
  memcpy(&u, &x, sizeof(u));
  if ((u & 0x7fffffffu) > 0x7f800000u) {
    return (uint16_t)((u >> 16) | 0x0040u);
  }
  uint32_t lsb = (u >> 16) & 1u;
  return (uint16_t)((u + 0x7fffu + lsb) >> 16);
}

static inline float loopty_bf16_to_f32(uint16_t h) {
  uint32_t u = ((uint32_t)h) << 16;
  float f;
  memcpy(&f, &u, sizeof(f));
  return f;
}

static inline float loopty_round_f32_bf16(float x) {
  return loopty_bf16_to_f32(loopty_f32_to_bf16_rne(x));
}

#if defined(__AVX512BF16__) && defined(__AVX512F__)
static inline __m512bh loopty_load_m512bh(uint16_t const *ptr) {
  __m512i vi = _mm512_loadu_si512((void const *)ptr);
  __m512bh vb;
  memcpy(&vb, &vi, sizeof(vb));
  return vb;
}

static inline __m512bh loopty_bcast_bf16pair(uint16_t const *ptr) {
  uint32_t pair;
  memcpy(&pair, ptr, sizeof(pair));
  __m512i vi = _mm512_set1_epi32((int32_t)pair);
  __m512bh vb;
  memcpy(&vb, &vi, sizeof(vb));
  return vb;
}

/* loopty_round_f32_bf16 of 16 numbers. VCVTNEPS2BF16 is not used: it treats
   subnormal numbers as zero, whatever MXCSR says. */
static inline __m512 loopty_round_m512_bf16(__m512 v) {
  __m512i const u = _mm512_castps_si512(v);
  __mmask16 const nan = _mm512_cmp_ps_mask(v, v, _CMP_UNORD_Q);
  __m512i const lsb = _mm512_and_si512(
      _mm512_srli_epi32(u, 16), _mm512_set1_epi32(1));
  __m512i r = _mm512_add_epi32(
      _mm512_add_epi32(u, _mm512_set1_epi32(0x7fff)), lsb);
  r = _mm512_mask_or_epi32(r, nan, u, _mm512_set1_epi32(0x00400000));
  return _mm512_castsi512_ps(
      _mm512_and_si512(r, _mm512_set1_epi32((int32_t)0xffff0000u)));
}

static inline void loopty_avx512_bf16_micro_8x32(
    int64_t k2,
    uint16_t const *__restrict__ a_panel,
    int64_t lda_u16,
    uint16_t const *__restrict__ b_panel,
    float *__restrict__ c_ptr,
    int64_t ldc,
    int accumulate) {
  __m512 c00, c01, c10, c11, c20, c21, c30, c31;
  __m512 c40, c41, c50, c51, c60, c61, c70, c71;
  if (accumulate) {
    c00 = _mm512_loadu_ps(c_ptr + 0 * ldc);
    c01 = _mm512_loadu_ps(c_ptr + 0 * ldc + 16);
    c10 = _mm512_loadu_ps(c_ptr + 1 * ldc);
    c11 = _mm512_loadu_ps(c_ptr + 1 * ldc + 16);
    c20 = _mm512_loadu_ps(c_ptr + 2 * ldc);
    c21 = _mm512_loadu_ps(c_ptr + 2 * ldc + 16);
    c30 = _mm512_loadu_ps(c_ptr + 3 * ldc);
    c31 = _mm512_loadu_ps(c_ptr + 3 * ldc + 16);
    c40 = _mm512_loadu_ps(c_ptr + 4 * ldc);
    c41 = _mm512_loadu_ps(c_ptr + 4 * ldc + 16);
    c50 = _mm512_loadu_ps(c_ptr + 5 * ldc);
    c51 = _mm512_loadu_ps(c_ptr + 5 * ldc + 16);
    c60 = _mm512_loadu_ps(c_ptr + 6 * ldc);
    c61 = _mm512_loadu_ps(c_ptr + 6 * ldc + 16);
    c70 = _mm512_loadu_ps(c_ptr + 7 * ldc);
    c71 = _mm512_loadu_ps(c_ptr + 7 * ldc + 16);
  } else {
    c00 = _mm512_setzero_ps(); c01 = _mm512_setzero_ps();
    c10 = _mm512_setzero_ps(); c11 = _mm512_setzero_ps();
    c20 = _mm512_setzero_ps(); c21 = _mm512_setzero_ps();
    c30 = _mm512_setzero_ps(); c31 = _mm512_setzero_ps();
    c40 = _mm512_setzero_ps(); c41 = _mm512_setzero_ps();
    c50 = _mm512_setzero_ps(); c51 = _mm512_setzero_ps();
    c60 = _mm512_setzero_ps(); c61 = _mm512_setzero_ps();
    c70 = _mm512_setzero_ps(); c71 = _mm512_setzero_ps();
  }
  uint16_t const *a0 = a_panel + 0 * lda_u16;
  uint16_t const *a1 = a_panel + 1 * lda_u16;
  uint16_t const *a2 = a_panel + 2 * lda_u16;
  uint16_t const *a3 = a_panel + 3 * lda_u16;
  uint16_t const *a4 = a_panel + 4 * lda_u16;
  uint16_t const *a5 = a_panel + 5 * lda_u16;
  uint16_t const *a6 = a_panel + 6 * lda_u16;
  uint16_t const *a7 = a_panel + 7 * lda_u16;
  uint16_t const *bp = b_panel;
  for (int64_t kp = 0; kp < k2; ++kp) {
    __m512bh b0 = loopty_load_m512bh(bp);
    __m512bh b1 = loopty_load_m512bh(bp + 32);
    bp += 64;
    __m512bh av;
    av = loopty_bcast_bf16pair(a0 + kp * 2);
    c00 = _mm512_dpbf16_ps(c00, av, b0); c01 = _mm512_dpbf16_ps(c01, av, b1);
    av = loopty_bcast_bf16pair(a1 + kp * 2);
    c10 = _mm512_dpbf16_ps(c10, av, b0); c11 = _mm512_dpbf16_ps(c11, av, b1);
    av = loopty_bcast_bf16pair(a2 + kp * 2);
    c20 = _mm512_dpbf16_ps(c20, av, b0); c21 = _mm512_dpbf16_ps(c21, av, b1);
    av = loopty_bcast_bf16pair(a3 + kp * 2);
    c30 = _mm512_dpbf16_ps(c30, av, b0); c31 = _mm512_dpbf16_ps(c31, av, b1);
    av = loopty_bcast_bf16pair(a4 + kp * 2);
    c40 = _mm512_dpbf16_ps(c40, av, b0); c41 = _mm512_dpbf16_ps(c41, av, b1);
    av = loopty_bcast_bf16pair(a5 + kp * 2);
    c50 = _mm512_dpbf16_ps(c50, av, b0); c51 = _mm512_dpbf16_ps(c51, av, b1);
    av = loopty_bcast_bf16pair(a6 + kp * 2);
    c60 = _mm512_dpbf16_ps(c60, av, b0); c61 = _mm512_dpbf16_ps(c61, av, b1);
    av = loopty_bcast_bf16pair(a7 + kp * 2);
    c70 = _mm512_dpbf16_ps(c70, av, b0); c71 = _mm512_dpbf16_ps(c71, av, b1);
  }
  _mm512_storeu_ps(c_ptr + 0 * ldc, c00); _mm512_storeu_ps(c_ptr + 0 * ldc + 16, c01);
  _mm512_storeu_ps(c_ptr + 1 * ldc, c10); _mm512_storeu_ps(c_ptr + 1 * ldc + 16, c11);
  _mm512_storeu_ps(c_ptr + 2 * ldc, c20); _mm512_storeu_ps(c_ptr + 2 * ldc + 16, c21);
  _mm512_storeu_ps(c_ptr + 3 * ldc, c30); _mm512_storeu_ps(c_ptr + 3 * ldc + 16, c31);
  _mm512_storeu_ps(c_ptr + 4 * ldc, c40); _mm512_storeu_ps(c_ptr + 4 * ldc + 16, c41);
  _mm512_storeu_ps(c_ptr + 5 * ldc, c50); _mm512_storeu_ps(c_ptr + 5 * ldc + 16, c51);
  _mm512_storeu_ps(c_ptr + 6 * ldc, c60); _mm512_storeu_ps(c_ptr + 6 * ldc + 16, c61);
  _mm512_storeu_ps(c_ptr + 7 * ldc, c70); _mm512_storeu_ps(c_ptr + 7 * ldc + 16, c71);
}

static inline void loopty_avx512_bf16_micro_tail(
    int64_t mr,
    int64_t nr,
    int64_t k2,
    uint16_t const *__restrict__ a_panel,
    int64_t lda_u16,
    uint16_t const *__restrict__ b_panel,
    float *__restrict__ c_ptr,
    int64_t ldc,
    int accumulate) {
  __mmask16 m0 = (nr >= 16) ? (__mmask16)0xffffu : (__mmask16)((1u << nr) - 1u);
  __mmask16 m1 = (nr > 16) ? (__mmask16)((1u << (nr - 16)) - 1u) : (__mmask16)0u;
  for (int64_t r = 0; r < mr; ++r) {
    __m512 c0 = accumulate
        ? _mm512_maskz_loadu_ps(m0, c_ptr + r * ldc) : _mm512_setzero_ps();
    __m512 c1 = (accumulate && m1)
        ? _mm512_maskz_loadu_ps(m1, c_ptr + r * ldc + 16) : _mm512_setzero_ps();
    uint16_t const *ar = a_panel + r * lda_u16;
    uint16_t const *bp = b_panel;
    for (int64_t kp = 0; kp < k2; ++kp) {
      __m512bh b0 = loopty_load_m512bh(bp);
      __m512bh b1 = loopty_load_m512bh(bp + 32);
      bp += 64;
      __m512bh av = loopty_bcast_bf16pair(ar + kp * 2);
      c0 = _mm512_dpbf16_ps(c0, av, b0);
      if (m1) c1 = _mm512_dpbf16_ps(c1, av, b1);
    }
    _mm512_mask_storeu_ps(c_ptr + r * ldc, m0, c0);
    if (m1) _mm512_mask_storeu_ps(c_ptr + r * ldc + 16, m1, c1);
  }
}
#endif

static void loopty_c_bf16_gemm_packed_core(
    int64_t M,
    int64_t N,
    int64_t K,
    uint16_t const *__restrict__ a_bf16,
    int64_t lda_u16,
    uint16_t const *__restrict__ b_packed,
    float const *__restrict__ bias,
    float *__restrict__ out,
    int round_out_bf16) {
  if (M <= 0 || N <= 0) return;
  int64_t k2 = (K + 1) / 2;
  int64_t n_blocks = (N + 31) / 32;
#if defined(__AVX512BF16__) && defined(__AVX512F__)
  int64_t const MB = 32;
  int64_t const KB2 = 256; /* 256 pairs = 512 bf16 = 32 KiB per 32-col B panel */
  int64_t m_tiles = (M + MB - 1) / MB;
  int64_t total_tiles = m_tiles * n_blocks;
  #pragma omp parallel for schedule(static) if (total_tiles >= 2 && M * N * K >= 65536)
  for (int64_t tile = 0; tile < total_tiles; ++tile) {
    int64_t mt = tile / n_blocks;
    int64_t nb = tile % n_blocks;
    int64_t m0 = mt * MB;
    int64_t m_end = (m0 + MB < M) ? (m0 + MB) : M;
    int64_t n0 = nb * 32;
    int64_t nr = (n0 + 32 <= N) ? 32 : (N - n0);
    uint16_t const *b_base = b_packed + (size_t)nb * (size_t)k2 * 64u;
    if (k2 == 0) {
      for (int64_t r = m0; r < m_end; ++r) {
        for (int64_t c = 0; c < nr; ++c) {
          float v = bias ? bias[n0 + c] : 0.0f;
          out[r * N + n0 + c] = round_out_bf16 ? loopty_round_f32_bf16(v) : v;
        }
      }
      continue;
    }
    for (int64_t kp0 = 0; kp0 < k2; kp0 += KB2) {
      int64_t kp_len = (kp0 + KB2 <= k2) ? KB2 : (k2 - kp0);
      int acc = (kp0 > 0) ? 1 : 0;
      uint16_t const *bp = b_base + (size_t)kp0 * 64u;
      int64_t r = m0;
      if (nr == 32) {
        for (; r + 8 <= m_end; r += 8) {
          loopty_avx512_bf16_micro_8x32(
              kp_len, a_bf16 + r * lda_u16 + kp0 * 2, lda_u16,
              bp, out + r * N + n0, N, acc);
        }
      }
      if (r < m_end) {
        loopty_avx512_bf16_micro_tail(
            m_end - r, nr, kp_len, a_bf16 + r * lda_u16 + kp0 * 2, lda_u16,
            bp, out + r * N + n0, N, acc);
      }
    }
    if (bias || round_out_bf16) {
      __mmask16 m0_k = (nr >= 16) ? (__mmask16)0xffffu : (__mmask16)((1u << nr) - 1u);
      __mmask16 m1_k = (nr > 16) ? (__mmask16)((1u << (nr - 16)) - 1u) : (__mmask16)0u;
      __m512 bv0 = bias
          ? _mm512_maskz_loadu_ps(m0_k, bias + n0) : _mm512_setzero_ps();
      __m512 bv1 = (bias && m1_k)
          ? _mm512_maskz_loadu_ps(m1_k, bias + n0 + 16) : _mm512_setzero_ps();
      for (int64_t r = m0; r < m_end; ++r) {
        float *cp = out + r * N + n0;
        __m512 v0 = _mm512_maskz_loadu_ps(m0_k, cp);
        if (bias) v0 = _mm512_add_ps(v0, bv0);
        if (round_out_bf16) v0 = loopty_round_m512_bf16(v0);
        _mm512_mask_storeu_ps(cp, m0_k, v0);
        if (m1_k) {
          __m512 v1 = _mm512_maskz_loadu_ps(m1_k, cp + 16);
          if (bias) v1 = _mm512_add_ps(v1, bv1);
          if (round_out_bf16) v1 = loopty_round_m512_bf16(v1);
          _mm512_mask_storeu_ps(cp + 16, m1_k, v1);
        }
      }
    }
  }
#else
  /* Portable exact uint16 BF16 -> FP32 shift fallback (zero AVX-512 required). */
  #pragma omp parallel for schedule(static) if (M * n_blocks >= 4 && M * N * K >= 32768)
  for (int64_t r = 0; r < M; ++r) {
    uint16_t const *ar = a_bf16 + r * lda_u16;
    float *cr = out + r * N;
    for (int64_t nb = 0; nb < n_blocks; ++nb) {
      int64_t n0 = nb * 32;
      int64_t nr = (n0 + 32 <= N) ? 32 : (N - n0);
      uint16_t const *b_base = b_packed + (size_t)nb * (size_t)k2 * 64u;
      float acc[32];
      for (int64_t c = 0; c < nr; ++c) {
        acc[c] = 0.0f;
      }
      for (int64_t kp = 0; kp < k2; ++kp) {
        float a0 = loopty_bf16_to_f32(ar[kp * 2]);
        float a1 = loopty_bf16_to_f32(ar[kp * 2 + 1]);
        uint16_t const *bp = b_base + (size_t)kp * 64u;
        for (int64_t c = 0; c < nr; ++c) {
          float b0 = loopty_bf16_to_f32(bp[c * 2]);
          float b1 = loopty_bf16_to_f32(bp[c * 2 + 1]);
          acc[c] += a0 * b0 + a1 * b1;
        }
      }
      for (int64_t c = 0; c < nr; ++c) {
        float v = bias ? (bias[n0 + c] + acc[c]) : acc[c];
        cr[n0 + c] = round_out_bf16 ? loopty_round_f32_bf16(v) : v;
      }
    }
  }
#endif
}

static void loopty_c_pack_f32_to_bf16_a(
    int64_t M, int64_t K, float const *__restrict__ x, uint16_t *__restrict__ a_bf16) {
  int64_t k_even = (K + 1) & ~((int64_t)1);
  #pragma omp parallel for schedule(static) if (M * K >= 65536)
  for (int64_t r = 0; r < M; ++r) {
    float const *xr = x + r * K;
    uint16_t *ar = a_bf16 + r * k_even;
    int64_t j = 0;
#if defined(__AVX512BF16__) && defined(__AVX512F__)
    for (; j + 32 <= K; j += 32) {
      __m512 lo = _mm512_loadu_ps(xr + j);
      __m512 hi = _mm512_loadu_ps(xr + j + 16);
      __m512bh packed = _mm512_cvtne2ps_pbh(hi, lo);
      __m512i pi;
      memcpy(&pi, &packed, sizeof(pi));
      _mm512_storeu_si512((void *)(ar + j), pi);
    }
#endif
    for (; j < K; ++j) {
      ar[j] = loopty_f32_to_bf16_rne(xr[j]);
    }
    if (k_even > K) {
      ar[K] = 0u;
    }
  }
}

static void loopty_c_pack_f32_to_bf16_b(
    int64_t N, int64_t K, int transposed,
    float const *__restrict__ w, uint16_t *__restrict__ b_packed) {
  int64_t k2 = (K + 1) / 2;
  int64_t n_blocks = (N + 31) / 32;
  #pragma omp parallel for schedule(static) if (N * K >= 65536)
  for (int64_t nb = 0; nb < n_blocks; ++nb) {
    int64_t n0 = nb * 32;
    int64_t nr = (n0 + 32 <= N) ? 32 : (N - n0);
    uint16_t *b_base = b_packed + (size_t)nb * (size_t)k2 * 64u;
    for (int64_t kp = 0; kp < k2; ++kp) {
      int64_t k0 = kp * 2;
      int64_t k1 = k0 + 1;
      uint16_t *bp = b_base + (size_t)kp * 64u;
      for (int64_t c = 0; c < nr; ++c) {
        int64_t col = n0 + c;
        float v0 = transposed ? w[k0 * N + col] : w[col * K + k0];
        float v1 = (k1 < K) ? (transposed ? w[k1 * N + col] : w[col * K + k1]) : 0.0f;
        bp[c * 2] = loopty_f32_to_bf16_rne(v0);
        bp[c * 2 + 1] = (k1 < K) ? loopty_f32_to_bf16_rne(v1) : 0u;
      }
      for (int64_t c = nr; c < 32; ++c) {
        bp[c * 2] = 0u;
        bp[c * 2 + 1] = 0u;
      }
    }
  }
}
"""


def emit_c_bf16_linear_source(lowering: CBF16LinearLowering) -> str:
    """Emit portable + AVX-512 BF16 (``_mm512_dpbf16_ps``) C source."""
    fn = lowering.fn_name
    trans = 1 if lowering.weight_transposed else 0
    rnd_out = 1 if lowering.round_out_bf16 else 0
    cert_tmpl = lowering.certificate.template_name
    cert_mask = lowering.certificate.matched_mask
    return f"""\
/* Loopty verified native-C AVX-512 BF16 (vdpbf16ps) + portable fallback kernel.
 * TCB domain contract: {cert_tmpl} (mask={cert_mask})
 */
{_C_BF16_COMMON_HELPERS}

void {fn}_bf16_packed(
    int64_t M,
    int64_t N,
    int64_t K,
    uint16_t const *__restrict__ x_bf16,
    int64_t ldx_u16,
    uint16_t const *__restrict__ w_bf16_packed,
    float const *__restrict__ bias,
    float *__restrict__ out) {{
  loopty_c_bf16_gemm_packed_core(
      M, N, K, x_bf16, ldx_u16, w_bf16_packed, bias, out, {rnd_out});
}}

void {fn}_f32_wpacked(
    int64_t M,
    int64_t N,
    int64_t K,
    float const *__restrict__ x,
    uint16_t const *__restrict__ w_bf16_packed,
    float const *__restrict__ bias,
    float *__restrict__ out) {{
  if (M <= 0 || N <= 0) return;
  int64_t k_even = (K + 1) & ~((int64_t)1);
  size_t a_bytes = (size_t)M * (size_t)(k_even > 0 ? k_even : 2) * sizeof(uint16_t);
  uint16_t *a_bf16 = (uint16_t *)malloc(a_bytes);
  if (!a_bf16) return;
  loopty_c_pack_f32_to_bf16_a(M, K, x, a_bf16);
  loopty_c_bf16_gemm_packed_core(
      M, N, K, a_bf16, k_even, w_bf16_packed, bias, out, {rnd_out});
  free(a_bf16);
}}

void {fn}(
    int64_t M,
    int64_t N,
    int64_t K,
    float const *__restrict__ x,
    float const *__restrict__ w,
    float const *__restrict__ bias,
    float *__restrict__ out) {{
  if (M <= 0 || N <= 0) return;
  int64_t k_even = (K + 1) & ~((int64_t)1);
  int64_t k2 = (K + 1) / 2;
  int64_t n_blocks = (N + 31) / 32;
  size_t a_bytes = (size_t)M * (size_t)(k_even > 0 ? k_even : 2) * sizeof(uint16_t);
  size_t b_bytes = (size_t)n_blocks * (size_t)(k2 > 0 ? k2 : 1)
      * 64u * sizeof(uint16_t);
  uint16_t *a_bf16 = (uint16_t *)malloc(a_bytes);
  uint16_t *b_packed = (uint16_t *)malloc(b_bytes);
  if (!a_bf16 || !b_packed) {{
    free(a_bf16);
    free(b_packed);
    return;
  }}
  loopty_c_pack_f32_to_bf16_a(M, K, x, a_bf16);
  loopty_c_pack_f32_to_bf16_b(N, K, {trans}, w, b_packed);
  loopty_c_bf16_gemm_packed_core(
      M, N, K, a_bf16, k_even, b_packed, bias, out, {rnd_out});
  free(a_bf16);
  free(b_packed);
}}
"""


class CCompiledBF16Linear:
    """Compiled native-C AVX-512 BF16 / portable linear callable."""

    def __init__(
        self,
        lowering: CBF16LinearLowering,
        *,
        native: bool = True,
        openmp: bool = True,
        extra_flags: Sequence[str] = (),
    ) -> None:
        self.lowering = lowering
        self.c_source = emit_c_bf16_linear_source(lowering)
        flags = c_isa_compile_flags(
            native=native, openmp=openmp, extra_flags=extra_flags
        )
        lib, used_flags, so_path = _compile_shared_c(
            self.c_source, lowering.fn_name, flags
        )
        self._lib = lib
        self.compile_flags = used_flags
        self.so_path = so_path
        self.native = native

        vp = ctypes.c_void_p
        i64 = ctypes.c_int64
        fn_f32 = getattr(lib, lowering.fn_name)
        fn_f32.argtypes = [i64, i64, i64, vp, vp, vp, vp]
        fn_f32.restype = None
        self._fn_f32 = fn_f32

        fn_packed = getattr(lib, f"{lowering.fn_name}_bf16_packed")
        fn_packed.argtypes = [i64, i64, i64, vp, i64, vp, vp, vp]
        fn_packed.restype = None
        self._fn_packed = fn_packed

        fn_f32_wp = getattr(lib, f"{lowering.fn_name}_f32_wpacked")
        fn_f32_wp.argtypes = [i64, i64, i64, vp, vp, vp, vp]
        fn_f32_wp.restype = None
        self._fn_f32_wp = fn_f32_wp

    def pack_weights(self, w: Any) -> PackedBF16Weights:
        return pack_bf16_weights(w, nr=32, transposed=self.lowering.weight_transposed)

    def encode_activations(self, x: Any) -> np.ndarray:
        """Encode 1D/2D activations into even-K-padded BF16 ``uint16``."""
        arr = np.asarray(x)
        u16 = (
            np.ascontiguousarray(arr, dtype=np.uint16)
            if arr.dtype == np.uint16
            else _call_encode_bf16_u16(arr)
        )
        if u16.ndim == 1:
            u16 = u16.reshape(1, -1)
        if u16.shape[-1] % 2 != 0:
            u16 = np.ascontiguousarray(
                np.pad(u16, ((0, 0), (0, 1)), mode="constant", constant_values=0),
                dtype=np.uint16,
            )
        return u16

    def run_packed(
        self,
        x: np.ndarray,
        w_packed: PackedBF16Weights,
        *,
        bias: np.ndarray | None = None,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        """Execute directly on pre-packed BF16 weights (zero weight-pack overhead)."""
        n_rows, k_cols = (
            (w_packed.orig_shape[1], w_packed.orig_shape[0])
            if w_packed.transposed
            else w_packed.orig_shape
        )
        is_1d = x.ndim == 1
        m_rows = 1 if is_1d else int(x.shape[0])
        out_shape = (n_rows,) if is_1d else (m_rows, n_rows)
        if out is None:
            out_arr = np.empty(out_shape, dtype=np.float32)
        else:
            out_arr = out
        work_out = (
            out_arr
            if (out_arr.dtype == np.float32 and out_arr.flags.c_contiguous)
            else np.empty(out_shape, dtype=np.float32)
        )
        b_c = (
            None
            if bias is None
            else np.ascontiguousarray(bias, dtype=np.float32)
        )
        b_ptr = ctypes.c_void_p(0) if b_c is None else ctypes.c_void_p(b_c.ctypes.data)
        if x.dtype == np.uint16:
            x2 = x.reshape(1, -1) if is_1d else x
            if x2.shape[1] < ((k_cols + 1) & ~1) or not x2.flags.c_contiguous:
                x2 = self.encode_activations(x2)
            self._fn_packed(
                m_rows,
                n_rows,
                k_cols,
                ctypes.c_void_p(x2.ctypes.data),
                int(x2.shape[1]),
                ctypes.c_void_p(w_packed.w_bf16.ctypes.data),
                b_ptr,
                ctypes.c_void_p(work_out.ctypes.data),
            )
        else:
            x_f32 = np.ascontiguousarray(x, dtype=np.float32)
            self._fn_f32_wp(
                m_rows,
                n_rows,
                k_cols,
                ctypes.c_void_p(x_f32.ctypes.data),
                ctypes.c_void_p(w_packed.w_bf16.ctypes.data),
                b_ptr,
                ctypes.c_void_p(work_out.ctypes.data),
            )
        if work_out is not out_arr:
            out_arr[...] = work_out.astype(out_arr.dtype, copy=False)
        return out_arr

    def __call__(self, *args: Any, **kwargs: Any) -> dict[str, np.ndarray]:
        low = self.lowering
        bound = dict(zip(low.param_order, args, strict=False))
        bound.update(kwargs)

        x_raw = bound[low.act_name]
        w_raw = bound[low.weight_name]
        out_raw = bound[low.out_name]
        b_raw = bound.get(low.bias_name) if low.bias_name is not None else None

        if hasattr(x_raw, "numpy"):
            x_raw = x_raw.numpy()
        if hasattr(out_raw, "numpy"):
            out_raw = out_raw.numpy()
        if b_raw is not None and hasattr(b_raw, "numpy"):
            b_raw = b_raw.numpy()

        if isinstance(w_raw, PackedBF16Weights):
            self.run_packed(
                np.asarray(x_raw), w_raw, bias=b_raw, out=out_raw
            )
            return {low.out_name: out_raw}

        if hasattr(w_raw, "numpy"):
            w_raw = w_raw.numpy()
        x_arr = np.asarray(x_raw)
        w_arr = np.asarray(w_raw)
        b_f32 = (
            None
            if b_raw is None
            else np.ascontiguousarray(b_raw, dtype=np.float32)
        )
        b_ptr = (
            ctypes.c_void_p(0)
            if b_f32 is None
            else ctypes.c_void_p(b_f32.ctypes.data)
        )

        m_rows = int(x_arr.shape[0]) if low.is_batched else 1
        if low.weight_transposed:
            k_cols, n_rows = int(w_arr.shape[0]), int(w_arr.shape[1])
        else:
            n_rows, k_cols = int(w_arr.shape[0]), int(w_arr.shape[1])

        work_out = (
            out_raw
            if (out_raw.dtype == np.float32 and out_raw.flags.c_contiguous)
            else np.empty(out_raw.shape, dtype=np.float32)
        )
        x_f32 = np.ascontiguousarray(x_arr, dtype=np.float32)
        w_f32 = np.ascontiguousarray(w_arr, dtype=np.float32)
        self._fn_f32(
            m_rows,
            n_rows,
            k_cols,
            ctypes.c_void_p(x_f32.ctypes.data),
            ctypes.c_void_p(w_f32.ctypes.data),
            b_ptr,
            ctypes.c_void_p(work_out.ctypes.data),
        )
        if work_out is not out_raw:
            out_raw[...] = work_out.astype(out_raw.dtype, copy=False)
        return {low.out_name: out_raw}


def compile_c_bf16_linear(
    lowering: CBF16LinearLowering,
    *,
    native: bool = True,
    openmp: bool = True,
    extra_flags: Sequence[str] = (),
) -> CCompiledBF16Linear:
    """Compile a verified :class:`CBF16LinearLowering` into a native C callable."""
    return CCompiledBF16Linear(
        lowering, native=native, openmp=openmp, extra_flags=extra_flags
    )
