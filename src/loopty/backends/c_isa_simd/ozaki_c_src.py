"""C99 / AVX-512 VNNI / AVX2 / ARM64 SDOT source emitter for Ozaki FP64 GEMM."""

from __future__ import annotations

_C_OZAKI_VNNI_COMMON = r"""\
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(_OPENMP)
#include <omp.h>
#endif
#if defined(__linux__) || defined(__APPLE__) || defined(__unix__)
#include <time.h>
#endif
#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_FEATURE_DOTPROD) || defined(__ARM_NEON)
#include <arm_neon.h>
#endif

static inline double loopty_oz_now_sec(void) {
#if defined(_OPENMP)
  return omp_get_wtime();
#elif defined(CLOCK_MONOTONIC)
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + 1.0e-9 * (double)ts.tv_nsec;
#else
  return 0.0;
#endif
}

static inline void loopty_oz_two_sum(double a, double b, double *s, double *e) {
  double sum = a + b;
  double v = sum - a;
  *e = (a - (sum - v)) + (b - v);
  *s = sum;
}

static inline void loopty_oz_dd_add(double *hi, double *lo, double term) {
  double s, e, t, n_hi, n_lo;
  loopty_oz_two_sum(*hi, term, &s, &e);
  t = *lo + e;
  loopty_oz_two_sum(s, t, &n_hi, &n_lo);
  *hi = n_hi;
  *lo = n_lo;
}

static void loopty_oz_split_a(
    int64_t M,
    int64_t K,
    int S,
    double const *__restrict__ A,
    int8_t *__restrict__ qa,
    int32_t *__restrict__ e_a,
    int64_t *__restrict__ sum_a) {
  int64_t k4 = (K + 3) / 4;
  int64_t k_pad = k4 * 4;
  size_t a_slice_stride = (size_t)M * (size_t)k_pad;
  #pragma omp parallel for schedule(static) if (M >= 4 && M * K >= 16384)
  for (int64_t i = 0; i < M; ++i) {
    double const *ar = A + (size_t)i * (size_t)K;
    double max_abs = 0.0;
    for (int64_t k = 0; k < K; ++k) {
      double v = fabs(ar[k]);
      if (v > max_abs) max_abs = v;
    }
    if (max_abs == 0.0) {
      e_a[i] = 0;
      for (int p = 0; p < S; ++p) {
        memset(
            qa + (size_t)p * a_slice_stride + (size_t)i * (size_t)k_pad,
            0,
            (size_t)k_pad);
        sum_a[(size_t)p * (size_t)M + (size_t)i] = 0;
      }
      continue;
    }
    int e = 0;
    double frac = frexp(max_abs, &e);
    if (frac == 0.5) e -= 1;
    e_a[i] = (int32_t)e;
    int fast_scale = (e >= -950 && e <= 950);
    double inv_ea64 = fast_scale ? ldexp(64.0, -e) : 0.0;
    int64_t rsum[12];
    for (int p = 0; p < S; ++p) rsum[p] = 0;
    int64_t k = 0;
#if defined(__AVX512F__) && defined(__AVX512VL__) && defined(__AVX512BW__)
    if (fast_scale) {
      __m512d v_inv64 = _mm512_set1_pd(inv_ea64);
      __m512d v_128 = _mm512_set1_pd(128.0);
      int32_t tmp8[8];
      for (; k + 8 <= K; k += 8) {
        __m512d r = _mm512_mul_pd(_mm512_loadu_pd(ar + k), v_inv64);
        for (int p = 0; p < S; ++p) {
          __m512d qd = _mm512_roundscale_pd(
              r, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
          __m256i q32 = _mm512_cvtpd_epi32(qd);
          _mm256_storeu_si256((__m256i *)tmp8, q32);
          __m128i q8 = _mm256_cvtepi32_epi8(q32);
          _mm_storel_epi64(
              (__m128i *)(qa + (size_t)p * a_slice_stride
                          + (size_t)i * (size_t)k_pad + (size_t)k),
              q8);
          rsum[p] += (int64_t)(
              (tmp8[0] + tmp8[1]) + (tmp8[2] + tmp8[3])
              + (tmp8[4] + tmp8[5]) + (tmp8[6] + tmp8[7]));
          r = _mm512_mul_pd(_mm512_sub_pd(r, qd), v_128);
        }
      }
    }
#endif
    for (; k < K; ++k) {
      double r = fast_scale ? (ar[k] * inv_ea64) : (ldexp(ar[k], -e) * 64.0);
      for (int p = 0; p < S; ++p) {
        double qd = rint(r);
        int8_t qi = (int8_t)(int)qd;
        qa[(size_t)p * a_slice_stride + (size_t)i * (size_t)k_pad + (size_t)k] = qi;
        rsum[p] += (int64_t)qi;
        r = (r - qd) * 128.0;
      }
    }
    for (int p = 0; p < S; ++p) {
      for (int64_t kp = K; kp < k_pad; ++kp) {
        qa[(size_t)p * a_slice_stride + (size_t)i * (size_t)k_pad + (size_t)kp] = 0;
      }
      sum_a[(size_t)p * (size_t)M + (size_t)i] = rsum[p];
    }
  }
}

static void loopty_oz_split_b(
    int64_t N,
    int64_t K,
    int S,
    int trans_b,
    double const *__restrict__ B,
    uint8_t *__restrict__ b_packed,
    int32_t *__restrict__ e_b) {
  int64_t k4 = (K + 3) / 4;
  int64_t n_blocks = (N + 63) / 64;
  size_t b_block_stride = (size_t)k4 * 256u;
  size_t b_slice_stride = (size_t)n_blocks * b_block_stride;
  #pragma omp parallel for schedule(static) if (n_blocks >= 2 && N * K >= 16384)
  for (int64_t nb = 0; nb < n_blocks; ++nb) {
    int64_t j0 = nb * 64;
    int64_t nr = (j0 + 64 <= N) ? 64 : (N - j0);
    double max_b[64];
    double inv_eb64[64];
    int e_loc[64];
    int fast_b[64];
    int all_fast = 1;
    for (int64_t c = 0; c < 64; ++c) {
      max_b[c] = 0.0;
      inv_eb64[c] = 0.0;
      e_loc[c] = 0;
      fast_b[c] = 1;
    }
    if (!trans_b) {
      for (int64_t k = 0; k < K; ++k) {
        double const *bk = B + (size_t)k * (size_t)N + (size_t)j0;
        for (int64_t c = 0; c < nr; ++c) {
          double v = fabs(bk[c]);
          if (v > max_b[c]) max_b[c] = v;
        }
      }
    } else {
      for (int64_t c = 0; c < nr; ++c) {
        double const *br = B + (size_t)(j0 + c) * (size_t)K;
        double mx = 0.0;
        for (int64_t k = 0; k < K; ++k) {
          double v = fabs(br[k]);
          if (v > mx) mx = v;
        }
        max_b[c] = mx;
      }
    }
    for (int64_t c = 0; c < nr; ++c) {
      if (max_b[c] == 0.0) {
        e_loc[c] = 0;
        e_b[j0 + c] = 0;
        inv_eb64[c] = 0.0;
        fast_b[c] = 1;
      } else {
        int e = 0;
        double frac = frexp(max_b[c], &e);
        if (frac == 0.5) e -= 1;
        e_loc[c] = e;
        e_b[j0 + c] = (int32_t)e;
        if (e >= -950 && e <= 950) {
          inv_eb64[c] = ldexp(64.0, -e);
          fast_b[c] = 1;
        } else {
          inv_eb64[c] = 0.0;
          fast_b[c] = 0;
          all_fast = 0;
        }
      }
    }

    if (!trans_b) {
      for (int64_t kg = 0; kg < k4; ++kg) {
        int64_t k_base = kg * 4;
        int full_k4 = (k_base + 4 <= K);
        int64_t c = 0;
#if defined(__AVX512F__) && defined(__AVX512VL__)
        if (all_fast && full_k4) {
          __m512d v_128 = _mm512_set1_pd(128.0);
          __m256i v64_32 = _mm256_set1_epi32(64);
          double const *bk0 = B + (size_t)(k_base + 0) * (size_t)N + (size_t)j0;
          double const *bk1 = B + (size_t)(k_base + 1) * (size_t)N + (size_t)j0;
          double const *bk2 = B + (size_t)(k_base + 2) * (size_t)N + (size_t)j0;
          double const *bk3 = B + (size_t)(k_base + 3) * (size_t)N + (size_t)j0;
          for (; c + 8 <= nr; c += 8) {
            __m512d vin = _mm512_loadu_pd(inv_eb64 + c);
            __m512d r0 = _mm512_mul_pd(_mm512_loadu_pd(bk0 + c), vin);
            __m512d r1 = _mm512_mul_pd(_mm512_loadu_pd(bk1 + c), vin);
            __m512d r2 = _mm512_mul_pd(_mm512_loadu_pd(bk2 + c), vin);
            __m512d r3 = _mm512_mul_pd(_mm512_loadu_pd(bk3 + c), vin);
            for (int q = 0; q < S; ++q) {
              __m512d qd0 = _mm512_roundscale_pd(
                  r0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
              __m512d qd1 = _mm512_roundscale_pd(
                  r1, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
              __m512d qd2 = _mm512_roundscale_pd(
                  r2, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
              __m512d qd3 = _mm512_roundscale_pd(
                  r3, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
              __m256i i0 = _mm256_add_epi32(_mm512_cvtpd_epi32(qd0), v64_32);
              __m256i i1 = _mm256_add_epi32(_mm512_cvtpd_epi32(qd1), v64_32);
              __m256i i2 = _mm256_add_epi32(_mm512_cvtpd_epi32(qd2), v64_32);
              __m256i i3 = _mm256_add_epi32(_mm512_cvtpd_epi32(qd3), v64_32);
              __m256i pk = _mm256_or_si256(
                  _mm256_or_si256(i0, _mm256_slli_epi32(i1, 8)),
                  _mm256_or_si256(
                      _mm256_slli_epi32(i2, 16), _mm256_slli_epi32(i3, 24)));
              uint8_t *dst = b_packed + (size_t)q * b_slice_stride
                             + (size_t)nb * b_block_stride
                             + (size_t)kg * 256u + (size_t)c * 4u;
              _mm256_storeu_si256((__m256i *)dst, pk);
              r0 = _mm512_mul_pd(_mm512_sub_pd(r0, qd0), v_128);
              r1 = _mm512_mul_pd(_mm512_sub_pd(r1, qd1), v_128);
              r2 = _mm512_mul_pd(_mm512_sub_pd(r2, qd2), v_128);
              r3 = _mm512_mul_pd(_mm512_sub_pd(r3, qd3), v_128);
            }
          }
        }
#endif
        for (; c < nr; ++c) {
          for (int64_t t = 0; t < 4; ++t) {
            int64_t k = k_base + t;
            if (k < K) {
              double val = B[(size_t)k * (size_t)N + (size_t)(j0 + c)];
              double r = fast_b[c]
                  ? (val * inv_eb64[c]) : (ldexp(val, -e_loc[c]) * 64.0);
              for (int q = 0; q < S; ++q) {
                double qd = rint(r);
                uint8_t uval = (uint8_t)((int)qd + 64);
                b_packed[(size_t)q * b_slice_stride + (size_t)nb * b_block_stride
                         + (size_t)kg * 256u + (size_t)c * 4u + (size_t)t] = uval;
                r = (r - qd) * 128.0;
              }
            } else {
              for (int q = 0; q < S; ++q) {
                b_packed[(size_t)q * b_slice_stride + (size_t)nb * b_block_stride
                         + (size_t)kg * 256u + (size_t)c * 4u + (size_t)t] = 0u;
              }
            }
          }
        }
        if (nr < 64) {
          for (int q = 0; q < S; ++q) {
            memset(
                b_packed + (size_t)q * b_slice_stride
                + (size_t)nb * b_block_stride + (size_t)kg * 256u
                + (size_t)nr * 4u,
                0,
                (size_t)(64 - nr) * 4u);
          }
        }
      }
    } else {
      for (int64_t c = 0; c < nr; ++c) {
        double const *br = B + (size_t)(j0 + c) * (size_t)K;
        for (int64_t kg = 0; kg < k4; ++kg) {
          for (int64_t t = 0; t < 4; ++t) {
            int64_t k = kg * 4 + t;
            if (k < K) {
              double val = br[k];
              double r = fast_b[c]
                  ? (val * inv_eb64[c]) : (ldexp(val, -e_loc[c]) * 64.0);
              for (int q = 0; q < S; ++q) {
                double qd = rint(r);
                uint8_t uval = (uint8_t)((int)qd + 64);
                b_packed[(size_t)q * b_slice_stride + (size_t)nb * b_block_stride
                         + (size_t)kg * 256u + (size_t)c * 4u + (size_t)t] = uval;
                r = (r - qd) * 128.0;
              }
            } else {
              for (int q = 0; q < S; ++q) {
                b_packed[(size_t)q * b_slice_stride + (size_t)nb * b_block_stride
                         + (size_t)kg * 256u + (size_t)c * 4u + (size_t)t] = 0u;
              }
            }
          }
        }
      }
      if (nr < 64) {
        for (int64_t kg = 0; kg < k4; ++kg) {
          for (int q = 0; q < S; ++q) {
            memset(
                b_packed + (size_t)q * b_slice_stride
                + (size_t)nb * b_block_stride + (size_t)kg * 256u
                + (size_t)nr * 4u,
                0,
                (size_t)(64 - nr) * 4u);
          }
        }
      }
    }
  }
}

#if defined(__AVX512VNNI__) && defined(__AVX512F__)
#define LOOPTY_OZ_NEEDS_BIAS_SUB 1
#if defined(__GNUC__) || defined(__clang__)
#define LOOPTY_OZ_NOINLINE __attribute__((noinline))
#else
#define LOOPTY_OZ_NOINLINE
#endif
static LOOPTY_OZ_NOINLINE void loopty_oz_micro_6x64(
    int64_t k4_len,
    int8_t const *__restrict__ a_ptr,
    int64_t lda,
    uint8_t const *__restrict__ b_ptr,
    int32_t *__restrict__ d_ptr,
    int64_t ldd,
    int accumulate) {
  __m512i c00, c01, c02, c03;
  __m512i c10, c11, c12, c13;
  __m512i c20, c21, c22, c23;
  __m512i c30, c31, c32, c33;
  __m512i c40, c41, c42, c43;
  __m512i c50, c51, c52, c53;
  if (accumulate) {
    c00 = _mm512_loadu_si512(d_ptr + 0 * ldd + 0);
    c01 = _mm512_loadu_si512(d_ptr + 0 * ldd + 16);
    c02 = _mm512_loadu_si512(d_ptr + 0 * ldd + 32);
    c03 = _mm512_loadu_si512(d_ptr + 0 * ldd + 48);
    c10 = _mm512_loadu_si512(d_ptr + 1 * ldd + 0);
    c11 = _mm512_loadu_si512(d_ptr + 1 * ldd + 16);
    c12 = _mm512_loadu_si512(d_ptr + 1 * ldd + 32);
    c13 = _mm512_loadu_si512(d_ptr + 1 * ldd + 48);
    c20 = _mm512_loadu_si512(d_ptr + 2 * ldd + 0);
    c21 = _mm512_loadu_si512(d_ptr + 2 * ldd + 16);
    c22 = _mm512_loadu_si512(d_ptr + 2 * ldd + 32);
    c23 = _mm512_loadu_si512(d_ptr + 2 * ldd + 48);
    c30 = _mm512_loadu_si512(d_ptr + 3 * ldd + 0);
    c31 = _mm512_loadu_si512(d_ptr + 3 * ldd + 16);
    c32 = _mm512_loadu_si512(d_ptr + 3 * ldd + 32);
    c33 = _mm512_loadu_si512(d_ptr + 3 * ldd + 48);
    c40 = _mm512_loadu_si512(d_ptr + 4 * ldd + 0);
    c41 = _mm512_loadu_si512(d_ptr + 4 * ldd + 16);
    c42 = _mm512_loadu_si512(d_ptr + 4 * ldd + 32);
    c43 = _mm512_loadu_si512(d_ptr + 4 * ldd + 48);
    c50 = _mm512_loadu_si512(d_ptr + 5 * ldd + 0);
    c51 = _mm512_loadu_si512(d_ptr + 5 * ldd + 16);
    c52 = _mm512_loadu_si512(d_ptr + 5 * ldd + 32);
    c53 = _mm512_loadu_si512(d_ptr + 5 * ldd + 48);
  } else {
    c00 = _mm512_setzero_si512(); c01 = _mm512_setzero_si512();
    c02 = _mm512_setzero_si512(); c03 = _mm512_setzero_si512();
    c10 = _mm512_setzero_si512(); c11 = _mm512_setzero_si512();
    c12 = _mm512_setzero_si512(); c13 = _mm512_setzero_si512();
    c20 = _mm512_setzero_si512(); c21 = _mm512_setzero_si512();
    c22 = _mm512_setzero_si512(); c23 = _mm512_setzero_si512();
    c30 = _mm512_setzero_si512(); c31 = _mm512_setzero_si512();
    c32 = _mm512_setzero_si512(); c33 = _mm512_setzero_si512();
    c40 = _mm512_setzero_si512(); c41 = _mm512_setzero_si512();
    c42 = _mm512_setzero_si512(); c43 = _mm512_setzero_si512();
    c50 = _mm512_setzero_si512(); c51 = _mm512_setzero_si512();
    c52 = _mm512_setzero_si512(); c53 = _mm512_setzero_si512();
  }
  int8_t const *a0 = a_ptr + 0 * lda;
  int8_t const *a1 = a_ptr + 1 * lda;
  int8_t const *a2 = a_ptr + 2 * lda;
  int8_t const *a3 = a_ptr + 3 * lda;
  int8_t const *a4 = a_ptr + 4 * lda;
  int8_t const *a5 = a_ptr + 5 * lda;
  uint8_t const *bp = b_ptr;
  for (int64_t kg = 0; kg < k4_len; ++kg) {
    __m512i b0 = _mm512_loadu_si512((void const *)(bp + 0));
    __m512i b1 = _mm512_loadu_si512((void const *)(bp + 64));
    __m512i b2 = _mm512_loadu_si512((void const *)(bp + 128));
    __m512i b3 = _mm512_loadu_si512((void const *)(bp + 192));
    bp += 256;
    int32_t av;
    __m512i a_vec;
    memcpy(&av, a0 + kg * 4, 4); a_vec = _mm512_set1_epi32(av);
    c00 = _mm512_dpbusd_epi32(c00, b0, a_vec);
    c01 = _mm512_dpbusd_epi32(c01, b1, a_vec);
    c02 = _mm512_dpbusd_epi32(c02, b2, a_vec);
    c03 = _mm512_dpbusd_epi32(c03, b3, a_vec);
    memcpy(&av, a1 + kg * 4, 4); a_vec = _mm512_set1_epi32(av);
    c10 = _mm512_dpbusd_epi32(c10, b0, a_vec);
    c11 = _mm512_dpbusd_epi32(c11, b1, a_vec);
    c12 = _mm512_dpbusd_epi32(c12, b2, a_vec);
    c13 = _mm512_dpbusd_epi32(c13, b3, a_vec);
    memcpy(&av, a2 + kg * 4, 4); a_vec = _mm512_set1_epi32(av);
    c20 = _mm512_dpbusd_epi32(c20, b0, a_vec);
    c21 = _mm512_dpbusd_epi32(c21, b1, a_vec);
    c22 = _mm512_dpbusd_epi32(c22, b2, a_vec);
    c23 = _mm512_dpbusd_epi32(c23, b3, a_vec);
    memcpy(&av, a3 + kg * 4, 4); a_vec = _mm512_set1_epi32(av);
    c30 = _mm512_dpbusd_epi32(c30, b0, a_vec);
    c31 = _mm512_dpbusd_epi32(c31, b1, a_vec);
    c32 = _mm512_dpbusd_epi32(c32, b2, a_vec);
    c33 = _mm512_dpbusd_epi32(c33, b3, a_vec);
    memcpy(&av, a4 + kg * 4, 4); a_vec = _mm512_set1_epi32(av);
    c40 = _mm512_dpbusd_epi32(c40, b0, a_vec);
    c41 = _mm512_dpbusd_epi32(c41, b1, a_vec);
    c42 = _mm512_dpbusd_epi32(c42, b2, a_vec);
    c43 = _mm512_dpbusd_epi32(c43, b3, a_vec);
    memcpy(&av, a5 + kg * 4, 4); a_vec = _mm512_set1_epi32(av);
    c50 = _mm512_dpbusd_epi32(c50, b0, a_vec);
    c51 = _mm512_dpbusd_epi32(c51, b1, a_vec);
    c52 = _mm512_dpbusd_epi32(c52, b2, a_vec);
    c53 = _mm512_dpbusd_epi32(c53, b3, a_vec);
  }
  _mm512_storeu_si512(d_ptr + 0 * ldd + 0, c00);
  _mm512_storeu_si512(d_ptr + 0 * ldd + 16, c01);
  _mm512_storeu_si512(d_ptr + 0 * ldd + 32, c02);
  _mm512_storeu_si512(d_ptr + 0 * ldd + 48, c03);
  _mm512_storeu_si512(d_ptr + 1 * ldd + 0, c10);
  _mm512_storeu_si512(d_ptr + 1 * ldd + 16, c11);
  _mm512_storeu_si512(d_ptr + 1 * ldd + 32, c12);
  _mm512_storeu_si512(d_ptr + 1 * ldd + 48, c13);
  _mm512_storeu_si512(d_ptr + 2 * ldd + 0, c20);
  _mm512_storeu_si512(d_ptr + 2 * ldd + 16, c21);
  _mm512_storeu_si512(d_ptr + 2 * ldd + 32, c22);
  _mm512_storeu_si512(d_ptr + 2 * ldd + 48, c23);
  _mm512_storeu_si512(d_ptr + 3 * ldd + 0, c30);
  _mm512_storeu_si512(d_ptr + 3 * ldd + 16, c31);
  _mm512_storeu_si512(d_ptr + 3 * ldd + 32, c32);
  _mm512_storeu_si512(d_ptr + 3 * ldd + 48, c33);
  _mm512_storeu_si512(d_ptr + 4 * ldd + 0, c40);
  _mm512_storeu_si512(d_ptr + 4 * ldd + 16, c41);
  _mm512_storeu_si512(d_ptr + 4 * ldd + 32, c42);
  _mm512_storeu_si512(d_ptr + 4 * ldd + 48, c43);
  _mm512_storeu_si512(d_ptr + 5 * ldd + 0, c50);
  _mm512_storeu_si512(d_ptr + 5 * ldd + 16, c51);
  _mm512_storeu_si512(d_ptr + 5 * ldd + 32, c52);
  _mm512_storeu_si512(d_ptr + 5 * ldd + 48, c53);
}

static LOOPTY_OZ_NOINLINE void loopty_oz_micro_tail(
    int64_t mr,
    int64_t nr,
    int64_t k4_len,
    int8_t const *__restrict__ a_ptr,
    int64_t lda,
    uint8_t const *__restrict__ b_ptr,
    int32_t *__restrict__ d_ptr,
    int64_t ldd,
    int accumulate) {
  int64_t n_vecs = (nr + 15) / 16;
  for (int64_t r = 0; r < mr; ++r) {
    __m512i c0 = accumulate ? _mm512_loadu_si512(d_ptr + r * ldd + 0)
                            : _mm512_setzero_si512();
    __m512i c1 = (accumulate && n_vecs > 1)
        ? _mm512_loadu_si512(d_ptr + r * ldd + 16) : _mm512_setzero_si512();
    __m512i c2 = (accumulate && n_vecs > 2)
        ? _mm512_loadu_si512(d_ptr + r * ldd + 32) : _mm512_setzero_si512();
    __m512i c3 = (accumulate && n_vecs > 3)
        ? _mm512_loadu_si512(d_ptr + r * ldd + 48) : _mm512_setzero_si512();
    int8_t const *ar = a_ptr + r * lda;
    uint8_t const *bp = b_ptr;
    for (int64_t kg = 0; kg < k4_len; ++kg) {
      int32_t av;
      memcpy(&av, ar + kg * 4, 4);
      __m512i a_vec = _mm512_set1_epi32(av);
      c0 = _mm512_dpbusd_epi32(
          c0, _mm512_loadu_si512((void const *)(bp + 0)), a_vec);
      if (n_vecs > 1) {
        c1 = _mm512_dpbusd_epi32(
            c1, _mm512_loadu_si512((void const *)(bp + 64)), a_vec);
      }
      if (n_vecs > 2) {
        c2 = _mm512_dpbusd_epi32(
            c2, _mm512_loadu_si512((void const *)(bp + 128)), a_vec);
      }
      if (n_vecs > 3) {
        c3 = _mm512_dpbusd_epi32(
            c3, _mm512_loadu_si512((void const *)(bp + 192)), a_vec);
      }
      bp += 256;
    }
    _mm512_storeu_si512(d_ptr + r * ldd + 0, c0);
    if (n_vecs > 1) _mm512_storeu_si512(d_ptr + r * ldd + 16, c1);
    if (n_vecs > 2) _mm512_storeu_si512(d_ptr + r * ldd + 32, c2);
    if (n_vecs > 3) _mm512_storeu_si512(d_ptr + r * ldd + 48, c3);
  }
}
#elif defined(__AVX2__)
#define LOOPTY_OZ_NEEDS_BIAS_SUB 1
static inline void loopty_oz_micro_block_avx2(
    int64_t mr,
    int64_t nr,
    int64_t k4_len,
    int8_t const *__restrict__ a_ptr,
    int64_t lda,
    uint8_t const *__restrict__ b_ptr,
    int32_t *__restrict__ d_ptr,
    int64_t ldd,
    int accumulate) {
  int64_t n_vecs = (nr + 7) / 8;
  __m256i ones = _mm256_set1_epi16(1);
  for (int64_t r = 0; r < mr; ++r) {
    __m256i cv[8];
    for (int64_t v = 0; v < n_vecs; ++v) {
      cv[v] = accumulate
          ? _mm256_loadu_si256((__m256i const *)(d_ptr + r * ldd + v * 8))
          : _mm256_setzero_si256();
    }
    int8_t const *ar = a_ptr + r * lda;
    uint8_t const *bp = b_ptr;
    for (int64_t kg = 0; kg < k4_len; ++kg) {
      int32_t av;
      memcpy(&av, ar + kg * 4, 4);
      __m256i a_vec = _mm256_set1_epi32(av);
      for (int64_t v = 0; v < n_vecs; ++v) {
        __m256i bv = _mm256_loadu_si256((__m256i const *)(bp + v * 32));
#if defined(__AVXVNNI__)
        cv[v] = _mm256_dpbusd_epi32(cv[v], bv, a_vec);
#else
        __m256i prod16 = _mm256_maddubs_epi16(bv, a_vec);
        cv[v] = _mm256_add_epi32(cv[v], _mm256_madd_epi16(prod16, ones));
#endif
      }
      bp += 256;
    }
    for (int64_t v = 0; v < n_vecs; ++v) {
      _mm256_storeu_si256((__m256i *)(d_ptr + r * ldd + v * 8), cv[v]);
    }
  }
}
#elif defined(__ARM_FEATURE_DOTPROD)
#define LOOPTY_OZ_NEEDS_BIAS_SUB 0
static inline void loopty_oz_micro_block_sdot(
    int64_t mr,
    int64_t nr,
    int64_t k4_len,
    int8_t const *__restrict__ a_ptr,
    int64_t lda,
    uint8_t const *__restrict__ b_ptr,
    int32_t *__restrict__ d_ptr,
    int64_t ldd,
    int accumulate) {
  int64_t n_vecs = (nr + 3) / 4;
  int8x16_t v64 = vdupq_n_s8(64);
  for (int64_t r = 0; r < mr; ++r) {
    int32x4_t cv[16];
    for (int64_t v = 0; v < n_vecs; ++v) {
      cv[v] = accumulate ? vld1q_s32(d_ptr + r * ldd + v * 4) : vdupq_n_s32(0);
    }
    int8_t const *ar = a_ptr + r * lda;
    uint8_t const *bp = b_ptr;
    for (int64_t kg = 0; kg < k4_len; ++kg) {
      int32_t av;
      memcpy(&av, ar + kg * 4, 4);
      int8x16_t a_vec = vreinterpretq_s8_s32(vdupq_n_s32(av));
      for (int64_t v = 0; v < n_vecs; ++v) {
        int8x16_t bv = vsubq_s8(
            vreinterpretq_s8_u8(vld1q_u8(bp + v * 16)), v64);
        cv[v] = vdotq_s32(cv[v], bv, a_vec);
      }
      bp += 256;
    }
    for (int64_t v = 0; v < n_vecs; ++v) {
      vst1q_s32(d_ptr + r * ldd + v * 4, cv[v]);
    }
  }
}
#else
#define LOOPTY_OZ_NEEDS_BIAS_SUB 1
static inline void loopty_oz_micro_block_scalar(
    int64_t mr,
    int64_t nr,
    int64_t k4_len,
    int8_t const *__restrict__ a_ptr,
    int64_t lda,
    uint8_t const *__restrict__ b_ptr,
    int32_t *__restrict__ d_ptr,
    int64_t ldd,
    int accumulate) {
  for (int64_t r = 0; r < mr; ++r) {
    int32_t *dr = d_ptr + r * ldd;
    if (!accumulate) {
      for (int64_t c = 0; c < nr; ++c) dr[c] = 0;
    }
    int8_t const *ar = a_ptr + r * lda;
    uint8_t const *bp = b_ptr;
    for (int64_t kg = 0; kg < k4_len; ++kg) {
      int32_t a0 = (int32_t)ar[kg * 4 + 0];
      int32_t a1 = (int32_t)ar[kg * 4 + 1];
      int32_t a2 = (int32_t)ar[kg * 4 + 2];
      int32_t a3 = (int32_t)ar[kg * 4 + 3];
      for (int64_t c = 0; c < nr; ++c) {
        uint8_t const *bc = bp + c * 4;
        dr[c] += (int32_t)bc[0] * a0 + (int32_t)bc[1] * a1
                 + (int32_t)bc[2] * a2 + (int32_t)bc[3] * a3;
      }
      bp += 256;
    }
  }
}
#endif

static void loopty_oz_gemm_recombine(
    int64_t M,
    int64_t N,
    int64_t K,
    int S,
    int truncate_triangular,
    int8_t const *__restrict__ qa,
    int32_t const *__restrict__ e_a,
    int64_t const *__restrict__ sum_a,
    uint8_t const *__restrict__ b_packed,
    int32_t const *__restrict__ e_b,
    double *__restrict__ C,
    double *__restrict__ out_vnni_s,
    double *__restrict__ out_recomb_s) {
  int64_t k4 = (K + 3) / 4;
  int64_t k_pad = k4 * 4;
  int64_t n_blocks = (N + 63) / 64;
  int64_t MB = (M <= 1024) ? 24 : 48;
  int64_t m_blocks = (M + MB - 1) / MB;
  int64_t total_tiles = m_blocks * n_blocks;
  size_t a_slice_stride = (size_t)M * (size_t)k_pad;
  size_t b_block_stride = (size_t)k4 * 256u;
  size_t b_slice_stride = (size_t)n_blocks * b_block_stride;
  int max_diag = truncate_triangular ? (S - 1) : (2 * S - 2);
  double diag_scale[24];
  for (int d = 0; d <= max_diag; ++d) {
    diag_scale[d] = ldexp(1.0, 2 - (d + 2) * 7);
  }
  int64_t const KS4 = 16384; /* 65536 elements -> max int32 <= 5.4e8 << 2^31 */
  int64_t const KC4 = 128;   /* 512 elements -> 32 KiB B panel fits in L1d */

  int do_time = (out_vnni_s != NULL && out_recomb_s != NULL);
  double t_fused_start = do_time ? loopty_oz_now_sec() : 0.0;
  double vnni_thread_sum = 0.0;
  double recomb_thread_sum = 0.0;

  #pragma omp parallel reduction(+:vnni_thread_sum, recomb_thread_sum) \
      if (total_tiles >= 2 && (int64_t)S * M * N * (K > 0 ? K : 1) >= 65536)
  {
    double c_hi[48 * 64];
    double c_lo[48 * 64];
    int64_t diag_acc[48 * 64];
    int32_t d_acc[48 * 64];
    #pragma omp for schedule(static)
    for (int64_t tile = 0; tile < total_tiles; ++tile) {
      int64_t mb = tile / n_blocks;
      int64_t nb = tile % n_blocks;
      int64_t m0 = mb * MB;
      int64_t m_end = (m0 + MB < M) ? (m0 + MB) : M;
      int64_t m_len = m_end - m0;
      int64_t n0 = nb * 64;
      int64_t nr = (n0 + 64 <= N) ? 64 : (N - n0);

      if (K == 0) {
        for (int64_t r = 0; r < m_len; ++r) {
          double *cr = C + (size_t)(m0 + r) * (size_t)N + (size_t)n0;
          for (int64_t c = 0; c < nr; ++c) cr[c] = 0.0;
        }
        continue;
      }

      for (int64_t r = 0; r < m_len; ++r) {
        memset(c_hi + r * 64, 0, (size_t)nr * sizeof(double));
        memset(c_lo + r * 64, 0, (size_t)nr * sizeof(double));
      }

      for (int diag = max_diag; diag >= 0; --diag) {
        for (int64_t r = 0; r < m_len; ++r) {
          memset(diag_acc + r * 64, 0, (size_t)nr * sizeof(int64_t));
        }
        int p_lo = (diag >= S) ? (diag - S + 1) : 0;
        int p_hi = (diag < S) ? diag : (S - 1);

        double t0 = do_time ? loopty_oz_now_sec() : 0.0;
        for (int p = p_lo; p <= p_hi; ++p) {
          int q = diag - p;
          int8_t const *a_base = qa + (size_t)p * a_slice_stride
                                 + (size_t)m0 * (size_t)k_pad;
          uint8_t const *b_base = b_packed + (size_t)q * b_slice_stride
                                  + (size_t)nb * b_block_stride;
          int64_t const *sa_row = sum_a + (size_t)p * (size_t)M + (size_t)m0;

          for (int64_t ks = 0; ks < k4; ks += KS4) {
            int64_t ks_end = (ks + KS4 < k4) ? (ks + KS4) : k4;
            for (int64_t kg0 = ks; kg0 < ks_end; kg0 += KC4) {
              int64_t kg_len = (kg0 + KC4 <= ks_end) ? KC4 : (ks_end - kg0);
              int acc_flag = (kg0 > ks) ? 1 : 0;
              int8_t const *ap = a_base + kg0 * 4;
              uint8_t const *bp = b_base + (size_t)kg0 * 256u;
#if defined(__AVX512VNNI__) && defined(__AVX512F__)
              int64_t r = 0;
              if (nr == 64) {
                for (; r + 6 <= m_len; r += 6) {
                  loopty_oz_micro_6x64(
                      kg_len, ap + r * k_pad, k_pad, bp,
                      d_acc + r * 64, 64, acc_flag);
                }
              }
              if (r < m_len) {
                loopty_oz_micro_tail(
                    m_len - r, nr, kg_len, ap + r * k_pad, k_pad, bp,
                    d_acc + r * 64, 64, acc_flag);
              }
#elif defined(__AVX2__)
              loopty_oz_micro_block_avx2(
                  m_len, nr, kg_len, ap, k_pad, bp, d_acc, 64, acc_flag);
#elif defined(__ARM_FEATURE_DOTPROD)
              loopty_oz_micro_block_sdot(
                  m_len, nr, kg_len, ap, k_pad, bp, d_acc, 64, acc_flag);
#else
              loopty_oz_micro_block_scalar(
                  m_len, nr, kg_len, ap, k_pad, bp, d_acc, 64, acc_flag);
#endif
            }
            for (int64_t r = 0; r < m_len; ++r) {
              int32_t const *dr = d_acc + r * 64;
              int64_t *gr = diag_acc + r * 64;
#if LOOPTY_OZ_NEEDS_BIAS_SUB
              int64_t bias = (ks == 0) ? (64LL * sa_row[r]) : 0LL;
              for (int64_t c = 0; c < nr; ++c) {
                gr[c] += (int64_t)dr[c] - bias;
              }
#else
              for (int64_t c = 0; c < nr; ++c) {
                gr[c] += (int64_t)dr[c];
              }
#endif
            }
          }
        }
        double t1 = do_time ? loopty_oz_now_sec() : 0.0;
        if (do_time) vnni_thread_sum += (t1 - t0);

        double dscale = diag_scale[diag];
        for (int64_t r = 0; r < m_len; ++r) {
          int64_t const *gr = diag_acc + r * 64;
          double *hr = c_hi + r * 64;
          double *lr = c_lo + r * 64;
          for (int64_t c = 0; c < nr; ++c) {
            double term = (double)gr[c] * dscale;
            loopty_oz_dd_add(&hr[c], &lr[c], term);
          }
        }
        double t2 = do_time ? loopty_oz_now_sec() : 0.0;
        if (do_time) recomb_thread_sum += (t2 - t1);
      }

      double t_st0 = do_time ? loopty_oz_now_sec() : 0.0;
      for (int64_t r = 0; r < m_len; ++r) {
        int32_t ea = e_a[m0 + r];
        double const *hr = c_hi + r * 64;
        double const *lr = c_lo + r * 64;
        double *cr = C + (size_t)(m0 + r) * (size_t)N + (size_t)n0;
        for (int64_t c = 0; c < nr; ++c) {
          int esum = (int)ea + (int)e_b[n0 + c];
          cr[c] = ldexp(hr[c] + lr[c], esum);
        }
      }
      if (do_time) recomb_thread_sum += (loopty_oz_now_sec() - t_st0);
    }
  }

  if (do_time) {
    double fused_wall = loopty_oz_now_sec() - t_fused_start;
    double denom = vnni_thread_sum + recomb_thread_sum;
    if (denom > 0.0) {
      *out_vnni_s = fused_wall * (vnni_thread_sum / denom);
      *out_recomb_s = fused_wall * (recomb_thread_sum / denom);
    } else {
      *out_vnni_s = fused_wall;
      *out_recomb_s = 0.0;
    }
  }
}
"""


def emit_c_ozaki_fp64_gemm_source(
    *,
    fn_name: str = "loopty_ozaki_fp64_gemm",
    slices: int = 8,
    truncate_triangular: bool = True,
    trans_b: bool = False,
) -> str:
    """Emit portable + AVX-512 VNNI + AVX2 + ARM64 SDOT Ozaki I FP64 GEMM C source."""
    if slices < 1 or slices > 12:
        raise ValueError(f"Ozaki slices must be in [1, 12], got {slices}")
    tri_flag = 1 if truncate_triangular else 0
    tb_flag = 1 if trans_b else 0
    n_pairs = (slices * (slices + 1) // 2) if truncate_triangular else (slices * slices)
    return f"""\
/* Loopty verified native-C Ozaki I INT8-VNNI -> FP64 GEMM.
 * Slices S={slices} (7 bits/slice, {slices * 7} mantissa bits,
 * upper_triangular={bool(truncate_triangular)}, {n_pairs} INT8 slice GEMMs).
 * ISA dispatch: AVX-512 VNNI (_mm512_dpbusd_epi32) -> AVX2 / AVX-VNNI
 *               -> ARM64 SDOT (vdotq_s32) -> portable C99 fallback.
 */
{_C_OZAKI_VNNI_COMMON}

void {fn_name}(
    int64_t M,
    int64_t N,
    int64_t K,
    double const *__restrict__ A,
    double const *__restrict__ B,
    double *__restrict__ C,
    int8_t *__restrict__ qa_ws,
    int32_t *__restrict__ ea_ws,
    int64_t *__restrict__ suma_ws,
    uint8_t *__restrict__ bpk_ws,
    int32_t *__restrict__ eb_ws,
    double *__restrict__ timings_out) {{
  if (M <= 0 || N <= 0) {{
    if (timings_out) {{
      timings_out[0] = 0.0; timings_out[1] = 0.0;
      timings_out[2] = 0.0; timings_out[3] = 0.0;
    }}
    return;
  }}
  int const S = {slices};
  int64_t k4 = (K + 3) / 4;
  int64_t k_pad = (k4 > 0) ? (k4 * 4) : 4;
  int64_t n_blocks = (N + 63) / 64;
  int own_qa = (qa_ws == NULL);
  int own_ea = (ea_ws == NULL);
  int own_sa = (suma_ws == NULL);
  int own_bp = (bpk_ws == NULL);
  int own_eb = (eb_ws == NULL);
  if (own_qa) qa_ws = (int8_t *)malloc((size_t)S * (size_t)M * (size_t)k_pad);
  if (own_ea) ea_ws = (int32_t *)malloc((size_t)M * sizeof(int32_t));
  if (own_sa) suma_ws = (int64_t *)malloc((size_t)S * (size_t)M * sizeof(int64_t));
  if (own_bp) {{
    size_t b_sz = (size_t)S * (size_t)n_blocks
                  * (size_t)(k4 > 0 ? k4 : 1) * 256u;
    bpk_ws = (uint8_t *)malloc(b_sz);
  }}
  if (own_eb) eb_ws = (int32_t *)malloc((size_t)N * sizeof(int32_t));
  if (!qa_ws || !ea_ws || !suma_ws || !bpk_ws || !eb_ws) {{
    if (own_qa) free(qa_ws);
    if (own_ea) free(ea_ws);
    if (own_sa) free(suma_ws);
    if (own_bp) free(bpk_ws);
    if (own_eb) free(eb_ws);
    return;
  }}

  double t0 = timings_out ? loopty_oz_now_sec() : 0.0;
  if (K > 0) {{
    loopty_oz_split_a(M, K, S, A, qa_ws, ea_ws, suma_ws);
    loopty_oz_split_b(N, K, S, {tb_flag}, B, bpk_ws, eb_ws);
  }}
  double t1 = timings_out ? loopty_oz_now_sec() : 0.0;
  double vnni_s = 0.0, recomb_s = 0.0;
  loopty_oz_gemm_recombine(
      M, N, K, S, {tri_flag},
      qa_ws, ea_ws, suma_ws, bpk_ws, eb_ws, C,
      timings_out ? &vnni_s : NULL,
      timings_out ? &recomb_s : NULL);
  double t2 = timings_out ? loopty_oz_now_sec() : 0.0;
  if (timings_out) {{
    timings_out[0] = t1 - t0;
    timings_out[1] = vnni_s;
    timings_out[2] = recomb_s;
    timings_out[3] = t2 - t0;
  }}

  if (own_qa) free(qa_ws);
  if (own_ea) free(ea_ws);
  if (own_sa) free(suma_ws);
  if (own_bp) free(bpk_ws);
  if (own_eb) free(eb_ws);
}}
"""
