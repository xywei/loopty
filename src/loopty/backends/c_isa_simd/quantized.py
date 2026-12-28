"""Native-C AVX-512 VNNI / AVX2 / ARM64 SDOT quantized (W7A8 & Q8_0) lowering."""

from __future__ import annotations

import ctypes
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .common import _compile_shared_c, c_isa_compile_flags

# ---------------------------------------------------------------------------
# Native-C AVX-512 VNNI (vpdpbusd) / AVX2 / ARM64 SDOT (vdotq_s32) Emitters
# ---------------------------------------------------------------------------

_C_VNNI_PREAMBLE = r"""\
#include <stdint.h>
#include <stddef.h>
#if defined(_OPENMP)
#include <omp.h>
#endif
#if defined(__AVX512VNNI__) && defined(__AVX512F__)
#include <immintrin.h>
#elif defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_FEATURE_DOTPROD) || defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#if defined(__AVX512VNNI__) && defined(__AVX512F__)
static inline __m128i loopty_avx512_hsum4x4_epi32(__m512i v) {
  __m512i s1 = _mm512_add_epi32(v, _mm512_shuffle_epi32(v, _MM_SHUFFLE(2, 3, 0, 1)));
  __m512i s2 = _mm512_add_epi32(s1, _mm512_shuffle_epi32(s1, _MM_SHUFFLE(1, 0, 3, 2)));
  __m512i idx = _mm512_set_epi32(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 12, 8, 4, 0);
  return _mm512_castsi512_si128(_mm512_permutexvar_epi32(idx, s2));
}

static inline void loopty_avx512_w7a8_epilogue4(
    __m512i acc,
    int32_t x_sum_val,
    float x_scale_val,
    float const *__restrict__ w_scale_t,
    float const *__restrict__ bias_t,
    float *__restrict__ out_pt) {
  __m128i hs = loopty_avx512_hsum4x4_epi32(acc);
  __m128i iv = _mm_sub_epi32(hs, _mm_set1_epi32(64 * x_sum_val));
  __m128 ws = _mm_loadu_ps(w_scale_t);
  __m128 sc = _mm_mul_ps(ws, _mm_set1_ps(x_scale_val));
  __m256d dv = _mm256_cvtepi32_pd(iv);
  __m256d dsc = _mm256_cvtps_pd(sc);
  __m256d prod = _mm256_mul_pd(dsc, dv);
  __m256d res_d = bias_t
      ? _mm256_add_pd(_mm256_cvtps_pd(_mm_loadu_ps(bias_t)), prod) : prod;
  _mm_storeu_ps(out_pt, _mm256_cvtpd_ps(res_d));
}
#elif defined(__AVX2__)
static inline int32_t loopty_avx2_hsum_epi32(__m256i v) {
  __m128i lo = _mm256_castsi256_si128(v);
  __m128i hi = _mm256_extracti128_si256(v, 1);
  __m128i s = _mm_add_epi32(lo, hi);
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
  return _mm_cvtsi128_si32(s);
}

static inline int32_t loopty_avx2_hsum128_epi32(__m128i v) {
  __m128i s = _mm_add_epi32(v, _mm_shuffle_epi32(v, _MM_SHUFFLE(2, 3, 0, 1)));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
  return _mm_cvtsi128_si32(s);
}
#endif
"""


def _emit_c_w7a8_r4k16_body(fn_name: str, *, batched: bool) -> str:
    """Emit W7A8 (m4, nk, 4, 16) kernel across AVX-512 VNNI, AVX2, SDOT, scalar."""
    if batched:
        return f"""\
void {fn_name}(
    int64_t m4,
    int64_t nk,
    int64_t nt,
    uint8_t const *__restrict__ w_u7,
    float const *__restrict__ w_scale,
    float const *__restrict__ bias,
    int8_t const *__restrict__ x_q,
    float const *__restrict__ x_scale,
    int32_t const *__restrict__ x_sum,
    float *__restrict__ out) {{
  if (m4 <= 0 || nt <= 0) return;
  size_t const out_stride = (size_t)m4 * 4u;
  size_t const x_stride = (size_t)nk * 16u;
  size_t const w_tile_stride = (size_t)nk * 64u;
#if defined(__AVX512VNNI__) && defined(__AVX512F__)
  int64_t const PB = 48;
  int64_t const TB = 4;
  int64_t p_blocks = (nt + PB - 1) / PB;
  int64_t t_blocks = (m4 + TB - 1) / TB;
  int64_t total_blocks = p_blocks * t_blocks;
  #pragma omp parallel for schedule(static) \
      if (total_blocks >= 2 && m4 * nt * nk >= 4096)
  for (int64_t blk = 0; blk < total_blocks; ++blk) {{
    int64_t pb = blk / t_blocks;
    int64_t tb = blk % t_blocks;
    int64_t p0 = pb * PB;
    int64_t p_end = (p0 + PB < nt) ? (p0 + PB) : nt;
    int64_t t0 = tb * TB;
    int64_t t_end = (t0 + TB < m4) ? (t0 + TB) : m4;
    if (t_end - t0 == 4) {{
      uint8_t const *wb0 = w_u7 + (size_t)(t0 + 0) * w_tile_stride;
      uint8_t const *wb1 = w_u7 + (size_t)(t0 + 1) * w_tile_stride;
      uint8_t const *wb2 = w_u7 + (size_t)(t0 + 2) * w_tile_stride;
      uint8_t const *wb3 = w_u7 + (size_t)(t0 + 3) * w_tile_stride;
      int64_t p = p0;
      for (; p + 6 <= p_end; p += 6) {{
        __m512i a00 = _mm512_setzero_si512(), a01 = _mm512_setzero_si512(),
                a02 = _mm512_setzero_si512(), a03 = _mm512_setzero_si512();
        __m512i a10 = _mm512_setzero_si512(), a11 = _mm512_setzero_si512(),
                a12 = _mm512_setzero_si512(), a13 = _mm512_setzero_si512();
        __m512i a20 = _mm512_setzero_si512(), a21 = _mm512_setzero_si512(),
                a22 = _mm512_setzero_si512(), a23 = _mm512_setzero_si512();
        __m512i a30 = _mm512_setzero_si512(), a31 = _mm512_setzero_si512(),
                a32 = _mm512_setzero_si512(), a33 = _mm512_setzero_si512();
        __m512i a40 = _mm512_setzero_si512(), a41 = _mm512_setzero_si512(),
                a42 = _mm512_setzero_si512(), a43 = _mm512_setzero_si512();
        __m512i a50 = _mm512_setzero_si512(), a51 = _mm512_setzero_si512(),
                a52 = _mm512_setzero_si512(), a53 = _mm512_setzero_si512();
        int8_t const *xp0 = x_q + (size_t)(p + 0) * x_stride;
        int8_t const *xp1 = x_q + (size_t)(p + 1) * x_stride;
        int8_t const *xp2 = x_q + (size_t)(p + 2) * x_stride;
        int8_t const *xp3 = x_q + (size_t)(p + 3) * x_stride;
        int8_t const *xp4 = x_q + (size_t)(p + 4) * x_stride;
        int8_t const *xp5 = x_q + (size_t)(p + 5) * x_stride;
        for (int64_t kb = 0; kb < nk; ++kb) {{
          size_t ow = (size_t)kb * 64u;
          size_t ox = (size_t)kb * 16u;
          __m512i w0 = _mm512_loadu_si512((void const *)(wb0 + ow));
          __m512i w1 = _mm512_loadu_si512((void const *)(wb1 + ow));
          __m512i w2 = _mm512_loadu_si512((void const *)(wb2 + ow));
          __m512i w3 = _mm512_loadu_si512((void const *)(wb3 + ow));
          __m512i xv;
          xv = _mm512_broadcast_i32x4(
              _mm_loadu_si128((__m128i const *)(xp0 + ox)));
          a00 = _mm512_dpbusd_epi32(a00, w0, xv);
          a01 = _mm512_dpbusd_epi32(a01, w1, xv);
          a02 = _mm512_dpbusd_epi32(a02, w2, xv);
          a03 = _mm512_dpbusd_epi32(a03, w3, xv);
          xv = _mm512_broadcast_i32x4(
              _mm_loadu_si128((__m128i const *)(xp1 + ox)));
          a10 = _mm512_dpbusd_epi32(a10, w0, xv);
          a11 = _mm512_dpbusd_epi32(a11, w1, xv);
          a12 = _mm512_dpbusd_epi32(a12, w2, xv);
          a13 = _mm512_dpbusd_epi32(a13, w3, xv);
          xv = _mm512_broadcast_i32x4(
              _mm_loadu_si128((__m128i const *)(xp2 + ox)));
          a20 = _mm512_dpbusd_epi32(a20, w0, xv);
          a21 = _mm512_dpbusd_epi32(a21, w1, xv);
          a22 = _mm512_dpbusd_epi32(a22, w2, xv);
          a23 = _mm512_dpbusd_epi32(a23, w3, xv);
          xv = _mm512_broadcast_i32x4(
              _mm_loadu_si128((__m128i const *)(xp3 + ox)));
          a30 = _mm512_dpbusd_epi32(a30, w0, xv);
          a31 = _mm512_dpbusd_epi32(a31, w1, xv);
          a32 = _mm512_dpbusd_epi32(a32, w2, xv);
          a33 = _mm512_dpbusd_epi32(a33, w3, xv);
          xv = _mm512_broadcast_i32x4(
              _mm_loadu_si128((__m128i const *)(xp4 + ox)));
          a40 = _mm512_dpbusd_epi32(a40, w0, xv);
          a41 = _mm512_dpbusd_epi32(a41, w1, xv);
          a42 = _mm512_dpbusd_epi32(a42, w2, xv);
          a43 = _mm512_dpbusd_epi32(a43, w3, xv);
          xv = _mm512_broadcast_i32x4(
              _mm_loadu_si128((__m128i const *)(xp5 + ox)));
          a50 = _mm512_dpbusd_epi32(a50, w0, xv);
          a51 = _mm512_dpbusd_epi32(a51, w1, xv);
          a52 = _mm512_dpbusd_epi32(a52, w2, xv);
          a53 = _mm512_dpbusd_epi32(a53, w3, xv);
        }}
        __m512i accs[6][4] = {{
          {{a00, a01, a02, a03}}, {{a10, a11, a12, a13}}, {{a20, a21, a22, a23}},
          {{a30, a31, a32, a33}}, {{a40, a41, a42, a43}}, {{a50, a51, a52, a53}}
        }};
        for (int64_t pr = 0; pr < 6; ++pr) {{
          int64_t pp = p + pr;
          for (int64_t tr = 0; tr < 4; ++tr) {{
            int64_t tt = t0 + tr;
            loopty_avx512_w7a8_epilogue4(
                accs[pr][tr], x_sum[pp], x_scale[pp],
                w_scale + (size_t)tt * 4u,
                bias ? (bias + (size_t)tt * 4u) : NULL,
                out + (size_t)pp * out_stride + (size_t)tt * 4u);
          }}
        }}
      }}
      for (; p < p_end; ++p) {{
        __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512(),
                a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
        int8_t const *xp = x_q + (size_t)p * x_stride;
        for (int64_t kb = 0; kb < nk; ++kb) {{
          size_t ow = (size_t)kb * 64u;
          __m512i xv = _mm512_broadcast_i32x4(
              _mm_loadu_si128((__m128i const *)(xp + (size_t)kb * 16u)));
          __m512i w0 = _mm512_loadu_si512((void const *)(wb0 + ow));
          __m512i w1 = _mm512_loadu_si512((void const *)(wb1 + ow));
          __m512i w2 = _mm512_loadu_si512((void const *)(wb2 + ow));
          __m512i w3 = _mm512_loadu_si512((void const *)(wb3 + ow));
          a0 = _mm512_dpbusd_epi32(a0, w0, xv);
          a1 = _mm512_dpbusd_epi32(a1, w1, xv);
          a2 = _mm512_dpbusd_epi32(a2, w2, xv);
          a3 = _mm512_dpbusd_epi32(a3, w3, xv);
        }}
        __m512i accs[4] = {{a0, a1, a2, a3}};
        for (int64_t tr = 0; tr < 4; ++tr) {{
          int64_t tt = t0 + tr;
          loopty_avx512_w7a8_epilogue4(
              accs[tr], x_sum[p], x_scale[p],
              w_scale + (size_t)tt * 4u,
              bias ? (bias + (size_t)tt * 4u) : NULL,
              out + (size_t)p * out_stride + (size_t)tt * 4u);
        }}
      }}
    }} else {{
      for (int64_t tt = t0; tt < t_end; ++tt) {{
        uint8_t const *wb = w_u7 + (size_t)tt * w_tile_stride;
        for (int64_t p = p0; p < p_end; ++p) {{
          __m512i acc = _mm512_setzero_si512();
          int8_t const *xp = x_q + (size_t)p * x_stride;
          for (int64_t kb = 0; kb < nk; ++kb) {{
            __m512i wv = _mm512_loadu_si512((void const *)(wb + (size_t)kb * 64u));
            __m512i xv = _mm512_broadcast_i32x4(
                _mm_loadu_si128((__m128i const *)(xp + (size_t)kb * 16u)));
            acc = _mm512_dpbusd_epi32(acc, wv, xv);
          }}
          loopty_avx512_w7a8_epilogue4(
              acc, x_sum[p], x_scale[p],
              w_scale + (size_t)tt * 4u,
              bias ? (bias + (size_t)tt * 4u) : NULL,
              out + (size_t)p * out_stride + (size_t)tt * 4u);
        }}
      }}
    }}
  }}
#elif defined(__ARM_FEATURE_DOTPROD)
  #pragma omp parallel for schedule(static) if (m4 >= 4 && m4 * nt * nk >= 4096)
  for (int64_t t = 0; t < m4; ++t) {{
    uint8_t const *wb = w_u7 + (size_t)t * w_tile_stride;
    for (int64_t p = 0; p < nt; ++p) {{
      int8_t const *xp = x_q + (size_t)p * x_stride;
      int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0),
                a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
      for (int64_t kb = 0; kb < nk; ++kb) {{
        uint8_t const *wp = wb + (size_t)kb * 64u;
        int8x16_t xv = vld1q_s8(xp + (size_t)kb * 16u);
        a0 = vdotq_s32(a0, vreinterpretq_s8_u8(vld1q_u8(wp + 0)), xv);
        a1 = vdotq_s32(a1, vreinterpretq_s8_u8(vld1q_u8(wp + 16)), xv);
        a2 = vdotq_s32(a2, vreinterpretq_s8_u8(vld1q_u8(wp + 32)), xv);
        a3 = vdotq_s32(a3, vreinterpretq_s8_u8(vld1q_u8(wp + 48)), xv);
      }}
      int32_t dots[4] = {{
      vaddvq_s32(a0), vaddvq_s32(a1), vaddvq_s32(a2), vaddvq_s32(a3)
    }};
      int32_t shift = 64 * x_sum[p];
      float xs = x_scale[p];
      float *op = out + (size_t)p * out_stride + (size_t)t * 4u;
      for (int64_t r = 0; r < 4; ++r) {{
        double prod = (double)(w_scale[t * 4 + r] * xs) * (double)(dots[r] - shift);
        op[r] = bias ? (float)((double)bias[t * 4 + r] + prod) : (float)prod;
      }}
    }}
  }}
#elif defined(__AVX2__)
  #pragma omp parallel for schedule(static) if (m4 >= 4 && m4 * nt * nk >= 4096)
  for (int64_t t = 0; t < m4; ++t) {{
    uint8_t const *wb = w_u7 + (size_t)t * w_tile_stride;
    __m256i ones = _mm256_set1_epi16(1);
    for (int64_t p = 0; p < nt; ++p) {{
      int8_t const *xp = x_q + (size_t)p * x_stride;
      __m256i a01 = _mm256_setzero_si256(), a23 = _mm256_setzero_si256();
      for (int64_t kb = 0; kb < nk; ++kb) {{
        uint8_t const *wp = wb + (size_t)kb * 64u;
        __m128i x128 = _mm_loadu_si128((__m128i const *)(xp + (size_t)kb * 16u));
        __m256i xv = _mm256_broadcastsi128_si256(x128);
        __m256i w01 = _mm256_loadu_si256((__m256i const *)(wp + 0));
        __m256i w23 = _mm256_loadu_si256((__m256i const *)(wp + 32));
#if defined(__AVXVNNI__)
        a01 = _mm256_dpbusd_epi32(a01, w01, xv);
        a23 = _mm256_dpbusd_epi32(a23, w23, xv);
#else
        __m256i p01 = _mm256_maddubs_epi16(w01, xv);
        __m256i p23 = _mm256_maddubs_epi16(w23, xv);
        a01 = _mm256_add_epi32(a01, _mm256_madd_epi16(p01, ones));
        a23 = _mm256_add_epi32(a23, _mm256_madd_epi16(p23, ones));
#endif
      }}
      int32_t dots[4] = {{
        loopty_avx2_hsum128_epi32(_mm256_castsi256_si128(a01)),
        loopty_avx2_hsum128_epi32(_mm256_extracti128_si256(a01, 1)),
        loopty_avx2_hsum128_epi32(_mm256_castsi256_si128(a23)),
        loopty_avx2_hsum128_epi32(_mm256_extracti128_si256(a23, 1))
      }};
      int32_t shift = 64 * x_sum[p];
      float xs = x_scale[p];
      float *op = out + (size_t)p * out_stride + (size_t)t * 4u;
      for (int64_t r = 0; r < 4; ++r) {{
        double prod = (double)(w_scale[t * 4 + r] * xs) * (double)(dots[r] - shift);
        op[r] = bias ? (float)((double)bias[t * 4 + r] + prod) : (float)prod;
      }}
    }}
  }}
#else
  #pragma omp parallel for schedule(static) if (m4 >= 4 && m4 * nt * nk >= 4096)
  for (int64_t t = 0; t < m4; ++t) {{
    uint8_t const *wb = w_u7 + (size_t)t * w_tile_stride;
    for (int64_t p = 0; p < nt; ++p) {{
      int8_t const *xp = x_q + (size_t)p * x_stride;
      int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
      for (int64_t kb = 0; kb < nk; ++kb) {{
        uint8_t const *wp = wb + (size_t)kb * 64u;
        int8_t const *xk = xp + (size_t)kb * 16u;
        for (int64_t j = 0; j < 16; ++j) {{
          int32_t xj = (int32_t)xk[j];
          d0 += (int32_t)wp[0 + j] * xj;
          d1 += (int32_t)wp[16 + j] * xj;
          d2 += (int32_t)wp[32 + j] * xj;
          d3 += (int32_t)wp[48 + j] * xj;
        }}
      }}
      int32_t dots[4] = {{d0, d1, d2, d3}};
      int32_t shift = 64 * x_sum[p];
      float xs = x_scale[p];
      float *op = out + (size_t)p * out_stride + (size_t)t * 4u;
      for (int64_t r = 0; r < 4; ++r) {{
        double prod = (double)(w_scale[t * 4 + r] * xs) * (double)(dots[r] - shift);
        op[r] = bias ? (float)((double)bias[t * 4 + r] + prod) : (float)prod;
      }}
    }}
  }}
#endif
}}"""

    # 1D GEMV variant for W7A8 k_tile=16
    return f"""\
void {fn_name}(
    int64_t m4,
    int64_t nk,
    uint8_t const *__restrict__ w_u7,
    float const *__restrict__ w_scale,
    float const *__restrict__ bias,
    int8_t const *__restrict__ x_q,
    float x_scale_val,
    int32_t x_sum_val,
    float *__restrict__ out) {{
  if (m4 <= 0) return;
  size_t const w_tile_stride = (size_t)nk * 64u;
  int32_t shift = 64 * x_sum_val;
#if defined(__AVX512VNNI__) && defined(__AVX512F__)
  #pragma omp parallel for schedule(static) if (m4 >= 16 && m4 * nk >= 4096)
  for (int64_t t = 0; t < m4; ++t) {{
    uint8_t const *wb = w_u7 + (size_t)t * w_tile_stride;
    __m512i acc = _mm512_setzero_si512();
    for (int64_t kb = 0; kb < nk; ++kb) {{
      __m512i wv = _mm512_loadu_si512((void const *)(wb + (size_t)kb * 64u));
      __m512i xv = _mm512_broadcast_i32x4(
          _mm_loadu_si128((__m128i const *)(x_q + (size_t)kb * 16u)));
      acc = _mm512_dpbusd_epi32(acc, wv, xv);
    }}
    loopty_avx512_w7a8_epilogue4(
        acc, x_sum_val, x_scale_val,
        w_scale + (size_t)t * 4u,
        bias ? (bias + (size_t)t * 4u) : NULL,
        out + (size_t)t * 4u);
  }}
#elif defined(__ARM_FEATURE_DOTPROD)
  #pragma omp parallel for schedule(static) if (m4 >= 16 && m4 * nk >= 4096)
  for (int64_t t = 0; t < m4; ++t) {{
    uint8_t const *wb = w_u7 + (size_t)t * w_tile_stride;
    int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0),
              a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
    for (int64_t kb = 0; kb < nk; ++kb) {{
      uint8_t const *wp = wb + (size_t)kb * 64u;
      int8x16_t xv = vld1q_s8(x_q + (size_t)kb * 16u);
      a0 = vdotq_s32(a0, vreinterpretq_s8_u8(vld1q_u8(wp + 0)), xv);
      a1 = vdotq_s32(a1, vreinterpretq_s8_u8(vld1q_u8(wp + 16)), xv);
      a2 = vdotq_s32(a2, vreinterpretq_s8_u8(vld1q_u8(wp + 32)), xv);
      a3 = vdotq_s32(a3, vreinterpretq_s8_u8(vld1q_u8(wp + 48)), xv);
    }}
    int32_t dots[4] = {{
      vaddvq_s32(a0), vaddvq_s32(a1), vaddvq_s32(a2), vaddvq_s32(a3)
    }};
    for (int64_t r = 0; r < 4; ++r) {{
      double sc = (double)(w_scale[t * 4 + r] * x_scale_val);
      double prod = sc * (double)(dots[r] - shift);
      out[t * 4 + r] = bias ? (float)((double)bias[t * 4 + r] + prod) : (float)prod;
    }}
  }}
#elif defined(__AVX2__)
  #pragma omp parallel for schedule(static) if (m4 >= 16 && m4 * nk >= 4096)
  for (int64_t t = 0; t < m4; ++t) {{
    uint8_t const *wb = w_u7 + (size_t)t * w_tile_stride;
    __m256i ones = _mm256_set1_epi16(1);
    __m256i a01 = _mm256_setzero_si256(), a23 = _mm256_setzero_si256();
    for (int64_t kb = 0; kb < nk; ++kb) {{
      uint8_t const *wp = wb + (size_t)kb * 64u;
      __m256i xv = _mm256_broadcastsi128_si256(
          _mm_loadu_si128((__m128i const *)(x_q + (size_t)kb * 16u)));
      __m256i w01 = _mm256_loadu_si256((__m256i const *)(wp + 0));
      __m256i w23 = _mm256_loadu_si256((__m256i const *)(wp + 32));
#if defined(__AVXVNNI__)
      a01 = _mm256_dpbusd_epi32(a01, w01, xv);
      a23 = _mm256_dpbusd_epi32(a23, w23, xv);
#else
      __m256i p01 = _mm256_maddubs_epi16(w01, xv);
      __m256i p23 = _mm256_maddubs_epi16(w23, xv);
      a01 = _mm256_add_epi32(a01, _mm256_madd_epi16(p01, ones));
      a23 = _mm256_add_epi32(a23, _mm256_madd_epi16(p23, ones));
#endif
    }}
    int32_t dots[4] = {{
      loopty_avx2_hsum128_epi32(_mm256_castsi256_si128(a01)),
      loopty_avx2_hsum128_epi32(_mm256_extracti128_si256(a01, 1)),
      loopty_avx2_hsum128_epi32(_mm256_castsi256_si128(a23)),
      loopty_avx2_hsum128_epi32(_mm256_extracti128_si256(a23, 1))
    }};
    for (int64_t r = 0; r < 4; ++r) {{
      double sc = (double)(w_scale[t * 4 + r] * x_scale_val);
      double prod = sc * (double)(dots[r] - shift);
      out[t * 4 + r] = bias ? (float)((double)bias[t * 4 + r] + prod) : (float)prod;
    }}
  }}
#else
  #pragma omp parallel for schedule(static) if (m4 >= 16 && m4 * nk >= 4096)
  for (int64_t t = 0; t < m4; ++t) {{
    uint8_t const *wb = w_u7 + (size_t)t * w_tile_stride;
    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    for (int64_t kb = 0; kb < nk; ++kb) {{
      uint8_t const *wp = wb + (size_t)kb * 64u;
      int8_t const *xk = x_q + (size_t)kb * 16u;
      for (int64_t j = 0; j < 16; ++j) {{
        int32_t xj = (int32_t)xk[j];
        d0 += (int32_t)wp[0 + j] * xj;
        d1 += (int32_t)wp[16 + j] * xj;
        d2 += (int32_t)wp[32 + j] * xj;
        d3 += (int32_t)wp[48 + j] * xj;
      }}
    }}
    int32_t dots[4] = {{d0, d1, d2, d3}};
    for (int64_t r = 0; r < 4; ++r) {{
      double sc = (double)(w_scale[t * 4 + r] * x_scale_val);
      double prod = sc * (double)(dots[r] - shift);
      out[t * 4 + r] = bias ? (float)((double)bias[t * 4 + r] + prod) : (float)prod;
    }}
  }}
#endif
}}"""


def _emit_c_w7a8_r4k_body(fn_name: str, *, batched: bool) -> str:
    """Emit W7A8 (m_t, 4, K) kernel (arbitrary K) across VNNI/SDOT/AVX2/scalar."""
    helper = r"""\
static inline int32_t loopty_c_dot_u7_s8(
    int64_t K, uint8_t const *__restrict__ wu, int8_t const *__restrict__ xq) {
  int64_t j = 0;
#if defined(__AVX512VNNI__) && defined(__AVX512F__)
  __m512i acc = _mm512_setzero_si512();
  for (; j + 64 <= K; j += 64) {
    __m512i wv = _mm512_loadu_si512((void const *)(wu + j));
    __m512i xv = _mm512_loadu_si512((void const *)(xq + j));
    acc = _mm512_dpbusd_epi32(acc, wv, xv);
  }
  int32_t total = _mm512_reduce_add_epi32(acc);
#elif defined(__ARM_FEATURE_DOTPROD)
  int32x4_t acc = vdupq_n_s32(0);
  for (; j + 16 <= K; j += 16) {
    int8x16_t wv = vreinterpretq_s8_u8(vld1q_u8(wu + j));
    int8x16_t xv = vld1q_s8(xq + j);
    acc = vdotq_s32(acc, wv, xv);
  }
  int32_t total = vaddvq_s32(acc);
#elif defined(__AVX2__)
  __m256i acc = _mm256_setzero_si256();
  __m256i ones = _mm256_set1_epi16(1);
  for (; j + 32 <= K; j += 32) {
    __m256i wv = _mm256_loadu_si256((__m256i const *)(wu + j));
    __m256i xv = _mm256_loadu_si256((__m256i const *)(xq + j));
#if defined(__AVXVNNI__)
    acc = _mm256_dpbusd_epi32(acc, wv, xv);
#else
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(wv, xv), ones));
#endif
  }
  int32_t total = loopty_avx2_hsum_epi32(acc);
#else
  int32_t total = 0;
#endif
  for (; j < K; ++j) {
    total += (int32_t)wu[j] * (int32_t)xq[j];
  }
  return total;
}
"""
    if batched:
        return f"""\
{helper}
void {fn_name}(
    int64_t m_t,
    int64_t K,
    int64_t nt,
    uint8_t const *__restrict__ w_u7,
    float const *__restrict__ w_scale,
    float const *__restrict__ bias,
    int8_t const *__restrict__ x_q,
    float const *__restrict__ x_scale,
    int32_t const *__restrict__ sum_x_i32,
    float *__restrict__ out) {{
  if (m_t <= 0 || nt <= 0) return;
  size_t const out_stride = (size_t)m_t * 4u;
  #pragma omp parallel for schedule(static) if (m_t * nt >= 16 && m_t * nt * K >= 65536)
  for (int64_t p = 0; p < nt; ++p) {{
    int8_t const *xp = x_q + (size_t)p * (size_t)K;
    int32_t shift = 64 * sum_x_i32[p];
    float xs = x_scale[p];
    float *op = out + (size_t)p * out_stride;
    for (int64_t t = 0; t < m_t; ++t) {{
      uint8_t const *wt = w_u7 + (size_t)t * 4u * (size_t)K;
      for (int64_t r = 0; r < 4; ++r) {{
        int32_t dot = loopty_c_dot_u7_s8(K, wt + (size_t)r * (size_t)K, xp);
        double prod = (double)(w_scale[t * 4 + r] * xs) * (double)(dot - shift);
        op[t * 4 + r] = bias ? (float)((double)bias[t * 4 + r] + prod) : (float)prod;
      }}
    }}
  }}
}}"""
    return f"""\
{helper}
void {fn_name}(
    int64_t m_t,
    int64_t K,
    uint8_t const *__restrict__ w_u7,
    float const *__restrict__ w_scale,
    float const *__restrict__ bias,
    int8_t const *__restrict__ x_q,
    float x_scale_val,
    int32_t sum_x_val,
    float *__restrict__ out) {{
  if (m_t <= 0) return;
  int32_t shift = 64 * sum_x_val;
  #pragma omp parallel for schedule(static) if (m_t >= 16 && m_t * K >= 65536)
  for (int64_t t = 0; t < m_t; ++t) {{
    uint8_t const *wt = w_u7 + (size_t)t * 4u * (size_t)K;
    for (int64_t r = 0; r < 4; ++r) {{
      int32_t dot = loopty_c_dot_u7_s8(K, wt + (size_t)r * (size_t)K, x_q);
      double prod = (double)(w_scale[t * 4 + r] * x_scale_val) * (double)(dot - shift);
      out[t * 4 + r] = bias ? (float)((double)bias[t * 4 + r] + prod) : (float)prod;
    }}
  }}
}}"""


def _emit_c_q8_0_body(fn_name: str, *, batched: bool, group_size: int) -> str:
    """Emit Q8_0 (m_t, nb, 4, g) kernel: AVX-512 VNNI / ARM64 SDOT / AVX2 / scalar."""
    helper = f"""\
static inline int32_t loopty_c_dot_s8_s8_g{group_size}(
    int8_t const *__restrict__ wq, int8_t const *__restrict__ xq) {{
  int64_t j = 0;
#if defined(__AVX512VNNI__) && defined(__AVX512F__)
  __m512i acc_b = _mm512_setzero_si512();
  __m512i acc_c = _mm512_setzero_si512();
  __m512i x80 = _mm512_set1_epi8((char)0x80);
  for (; j + 64 <= {group_size}; j += 64) {{
    __m512i wv = _mm512_loadu_si512((void const *)(wq + j));
    __m512i xv = _mm512_loadu_si512((void const *)(xq + j));
    __m512i wb = _mm512_xor_si512(wv, x80);
    acc_b = _mm512_dpbusd_epi32(acc_b, wb, xv);
    acc_c = _mm512_dpbusd_epi32(acc_c, x80, xv);
  }}
  int32_t total = _mm512_reduce_add_epi32(_mm512_sub_epi32(acc_b, acc_c));
#if defined(__AVX512VL__)
  if (j + 32 <= {group_size}) {{
    __m256i x80_256 = _mm256_set1_epi8((char)0x80);
    __m256i wv = _mm256_loadu_si256((__m256i const *)(wq + j));
    __m256i xv = _mm256_loadu_si256((__m256i const *)(xq + j));
    __m256i wb = _mm256_xor_si256(wv, x80_256);
    __m256i db = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wb, xv);
    __m256i dc = _mm256_dpbusd_epi32(_mm256_setzero_si256(), x80_256, xv);
    __m256i diff = _mm256_sub_epi32(db, dc);
    __m128i s = _mm_add_epi32(
        _mm256_castsi256_si128(diff), _mm256_extracti128_si256(diff, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    total += _mm_cvtsi128_si32(s);
    j += 32;
  }}
#endif
#elif defined(__ARM_FEATURE_DOTPROD)
  int32x4_t acc = vdupq_n_s32(0);
  for (; j + 16 <= {group_size}; j += 16) {{
    acc = vdotq_s32(acc, vld1q_s8(wq + j), vld1q_s8(xq + j));
  }}
  int32_t total = vaddvq_s32(acc);
#elif defined(__AVX2__)
  __m256i acc = _mm256_setzero_si256();
  __m256i ones = _mm256_set1_epi16(1);
  for (; j + 32 <= {group_size}; j += 32) {{
    __m256i wv = _mm256_loadu_si256((__m256i const *)(wq + j));
    __m256i xv = _mm256_loadu_si256((__m256i const *)(xq + j));
    __m256i aw = _mm256_abs_epi8(wv);
    __m256i sx = _mm256_sign_epi8(xv, wv);
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones));
  }}
  int32_t total = loopty_avx2_hsum_epi32(acc);
#else
  int32_t total = 0;
#endif
  for (; j < {group_size}; ++j) {{
    total += (int32_t)wq[j] * (int32_t)xq[j];
  }}
  return total;
}}
"""
    if batched:
        return f"""\
{helper}
void {fn_name}(
    int64_t m_t,
    int64_t nb,
    int64_t nt,
    int8_t const *__restrict__ w_q,
    float const *__restrict__ w_scale,
    float const *__restrict__ bias,
    int8_t const *__restrict__ x_q,
    float const *__restrict__ x_scale,
    float *__restrict__ out) {{
  if (m_t <= 0 || nt <= 0) return;
  size_t const out_stride = (size_t)m_t * 4u;
  #pragma omp parallel for schedule(static) if (m_t >= 4 && m_t * nt * nb >= 4096)
  for (int64_t mt = 0; mt < m_t; ++mt) {{
    for (int64_t p = 0; p < nt; ++p) {{
      float acc[4];
      for (int64_t r = 0; r < 4; ++r) {{
        acc[r] = bias ? bias[mt * 4 + r] : 0.0f;
      }}
      for (int64_t b = 0; b < nb; ++b) {{
        int8_t const *xp = x_q + ((size_t)b * (size_t)nt + (size_t)p) * {group_size}u;
        float xs = x_scale[(size_t)b * (size_t)nt + (size_t)p];
        int8_t const *wb = w_q
            + ((size_t)mt * (size_t)nb + (size_t)b) * 4u * {group_size}u;
        float const *ws = w_scale + ((size_t)mt * (size_t)nb + (size_t)b) * 4u;
        for (int64_t r = 0; r < 4; ++r) {{
          int32_t dot = loopty_c_dot_s8_s8_g{group_size}(
              wb + (size_t)r * {group_size}u, xp);
          acc[r] = (float)((double)acc[r] + (double)(ws[r] * xs) * (double)dot);
        }}
      }}
      float *op = out + (size_t)p * out_stride + (size_t)mt * 4u;
      for (int64_t r = 0; r < 4; ++r) {{
        op[r] = acc[r];
      }}
    }}
  }}
}}"""
    return f"""\
{helper}
void {fn_name}(
    int64_t m_t,
    int64_t nb,
    int8_t const *__restrict__ w_q,
    float const *__restrict__ w_scale,
    float const *__restrict__ bias,
    int8_t const *__restrict__ x_q,
    float const *__restrict__ x_scale,
    float *__restrict__ out) {{
  if (m_t <= 0) return;
  #pragma omp parallel for schedule(static) if (m_t >= 16 && m_t * nb >= 4096)
  for (int64_t t = 0; t < m_t; ++t) {{
    float acc[4];
    for (int64_t r = 0; r < 4; ++r) {{
      acc[r] = bias ? bias[t * 4 + r] : 0.0f;
    }}
    for (int64_t b = 0; b < nb; ++b) {{
      int8_t const *xp = x_q + (size_t)b * {group_size}u;
      float xs = x_scale[b];
      int8_t const *wb = w_q
          + ((size_t)t * (size_t)nb + (size_t)b) * 4u * {group_size}u;
      float const *ws = w_scale + ((size_t)t * (size_t)nb + (size_t)b) * 4u;
      for (int64_t r = 0; r < 4; ++r) {{
        int32_t dot = loopty_c_dot_s8_s8_g{group_size}(
            wb + (size_t)r * {group_size}u, xp);
        acc[r] = (float)((double)acc[r] + (double)(ws[r] * xs) * (double)dot);
      }}
    }}
    for (int64_t r = 0; r < 4; ++r) {{
      out[t * 4 + r] = acc[r];
    }}
  }}
}}"""


def supports_c_quantized_simd(qsched: Any) -> bool:
    """Return True if ``qsched`` has a native-C VNNI/SDOT/AVX2 lowering."""
    scheme = getattr(qsched, "scheme", None)
    if scheme is None:
        return False
    if scheme.row_tile != 4:
        return False
    if scheme.is_w7a8:
        return qsched.k_tile in (None, 16)
    if scheme.scheme == "Q8_0" and scheme.group_size is not None:
        return True
    return False


def emit_c_quantized_source(qsched: Any) -> str:
    """Emit portable + AVX-512 VNNI + ARM64 SDOT + AVX2 C source for ``qsched``."""
    if not supports_c_quantized_simd(qsched):
        raise ValueError(
            f"native-C SIMD lowering is not supported for scheme "
            f"{qsched.scheme.scheme!r} (row_tile={qsched.scheme.row_tile}, "
            f"k_tile={qsched.k_tile})"
        )
    fn_name = f"{qsched.kernel.term.name}_c_simd"
    scheme = qsched.scheme
    if scheme.is_w7a8 and qsched.k_tile == 16:
        body = _emit_c_w7a8_r4k16_body(fn_name, batched=qsched.is_batched)
    elif scheme.is_w7a8:
        body = _emit_c_w7a8_r4k_body(fn_name, batched=qsched.is_batched)
    else:
        assert scheme.group_size is not None
        body = _emit_c_q8_0_body(
            fn_name, batched=qsched.is_batched, group_size=scheme.group_size
        )
    return (
        f"/* Loopty verified native-C AVX-512 VNNI / ARM64 SDOT / AVX2 / portable "
        f"{scheme.scheme} kernel.\n"
        f" * ISL-verified layout: {getattr(qsched.layout, 'name', '')}\n"
        f" */\n"
        f"{_C_VNNI_PREAMBLE}\n"
        f"{body}\n"
    )


class CCompiledQuantized:
    """Compiled native-C AVX-512 VNNI / ARM64 SDOT / AVX2 quantized callable."""

    def __init__(
        self,
        qsched: Any,
        *,
        native: bool = True,
        openmp: bool = True,
        extra_flags: Sequence[str] = (),
    ) -> None:
        self.qsched = qsched
        self.fn_name = f"{qsched.kernel.term.name}_c_simd"
        self.c_source = emit_c_quantized_source(qsched)
        # fp_contract_off preserves bit-exact parity (0.0 diff) vs native Python
        flags = c_isa_compile_flags(
            native=native,
            openmp=openmp,
            fp_contract_off=True,
            extra_flags=extra_flags,
        )
        lib, used_flags, so_path = _compile_shared_c(
            self.c_source, self.fn_name, flags
        )
        self._lib = lib
        self.compile_flags = used_flags
        self.so_path = so_path
        self.native = native

        fn = getattr(lib, self.fn_name)
        vp = ctypes.c_void_p
        i64 = ctypes.c_int64
        i32 = ctypes.c_int32
        f32 = ctypes.c_float
        if qsched.scheme.is_w7a8:
            if qsched.is_batched:
                fn.argtypes = [i64, i64, i64, vp, vp, vp, vp, vp, vp, vp]
            else:
                fn.argtypes = [i64, i64, vp, vp, vp, vp, f32, i32, vp]
        else:
            if qsched.is_batched:
                fn.argtypes = [i64, i64, i64, vp, vp, vp, vp, vp, vp]
            else:
                fn.argtypes = [i64, i64, vp, vp, vp, vp, vp, vp]
        fn.restype = None
        self._fn = fn

    def run_raw(
        self,
        kwargs: Mapping[str, Any],
        *,
        out_shape: tuple[int, ...],
        nt: int,
    ) -> np.ndarray:
        """Execute on already-prepared quantized arrays from ``_build_call_kwargs``."""
        qs = self.qsched
        out_arr = np.ascontiguousarray(kwargs[qs.out_name], dtype=np.float32)
        if qs.is_batched and nt == 0:
            return np.zeros(out_shape, dtype=np.float32)

        bias_arr = None
        if qs.has_bias and qs.bias_name is not None and qs.bias_name in kwargs:
            bias_arr = np.ascontiguousarray(kwargs[qs.bias_name], dtype=np.float32)
        b_ptr = (
            ctypes.c_void_p(0)
            if bias_arr is None
            else ctypes.c_void_p(bias_arr.ctypes.data)
        )

        if qs.scheme.is_w7a8:
            w_u7 = np.ascontiguousarray(kwargs["w_u7"], dtype=np.uint8)
            w_scale = np.ascontiguousarray(kwargs["w_scale"], dtype=np.float32)
            x_q = np.ascontiguousarray(kwargs["x_q"], dtype=np.int8)
            m_t = int(w_scale.shape[0])
            k_dim = int(w_u7.shape[1]) if qs.k_tile == 16 else int(w_u7.shape[2])
            sum_key = "x_sum" if qs.k_tile is not None else "sum_x_i32"
            if qs.is_batched:
                x_scale = np.ascontiguousarray(kwargs["x_scale"], dtype=np.float32)
                x_sum = np.ascontiguousarray(kwargs[sum_key], dtype=np.int32)
                self._fn(
                    m_t,
                    k_dim,
                    int(nt),
                    ctypes.c_void_p(w_u7.ctypes.data),
                    ctypes.c_void_p(w_scale.ctypes.data),
                    b_ptr,
                    ctypes.c_void_p(x_q.ctypes.data),
                    ctypes.c_void_p(x_scale.ctypes.data),
                    ctypes.c_void_p(x_sum.ctypes.data),
                    ctypes.c_void_p(out_arr.ctypes.data),
                )
            else:
                self._fn(
                    m_t,
                    k_dim,
                    ctypes.c_void_p(w_u7.ctypes.data),
                    ctypes.c_void_p(w_scale.ctypes.data),
                    b_ptr,
                    ctypes.c_void_p(x_q.ctypes.data),
                    float(np.asarray(kwargs["x_scale"]).reshape(-1)[0]),
                    int(np.asarray(kwargs[sum_key]).reshape(-1)[0]),
                    ctypes.c_void_p(out_arr.ctypes.data),
                )
        else:
            w_q = np.ascontiguousarray(kwargs["w_q"], dtype=np.int8)
            w_scale = np.ascontiguousarray(kwargs["w_scale"], dtype=np.float32)
            x_q = np.ascontiguousarray(kwargs["x_q"], dtype=np.int8)
            x_scale = np.ascontiguousarray(kwargs["x_scale"], dtype=np.float32)
            m_t = int(w_q.shape[0])
            nb = int(w_q.shape[1])
            if qs.is_batched:
                self._fn(
                    m_t,
                    nb,
                    int(nt),
                    ctypes.c_void_p(w_q.ctypes.data),
                    ctypes.c_void_p(w_scale.ctypes.data),
                    b_ptr,
                    ctypes.c_void_p(x_q.ctypes.data),
                    ctypes.c_void_p(x_scale.ctypes.data),
                    ctypes.c_void_p(out_arr.ctypes.data),
                )
            else:
                self._fn(
                    m_t,
                    nb,
                    ctypes.c_void_p(w_q.ctypes.data),
                    ctypes.c_void_p(w_scale.ctypes.data),
                    b_ptr,
                    ctypes.c_void_p(x_q.ctypes.data),
                    ctypes.c_void_p(x_scale.ctypes.data),
                    ctypes.c_void_p(out_arr.ctypes.data),
                )
        return np.ascontiguousarray(out_arr.reshape(out_shape))

    def __call__(
        self,
        packed: Any,
        x: Any,
        *,
        bias: Any = None,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        kwargs, out_shape, nt = self.qsched._build_call_kwargs(packed, x, bias=bias)
        if out is not None and out.dtype == np.float32 and out.flags.c_contiguous:
            kwargs[self.qsched.out_name] = out.reshape(
                kwargs[self.qsched.out_name].shape
            )
            self.run_raw(kwargs, out_shape=out_shape, nt=nt)
            return out
        return self.run_raw(kwargs, out_shape=out_shape, nt=nt)


def compile_c_quantized(
    qsched: Any,
    *,
    native: bool = True,
    openmp: bool = True,
    extra_flags: Sequence[str] = (),
) -> CCompiledQuantized:
    """Compile a :class:`~loopty.schedule.quantize.QuantizedSchedule` into native-C
    SIMD."""
    return CCompiledQuantized(
        qsched, native=native, openmp=openmp, extra_flags=extra_flags
    )
