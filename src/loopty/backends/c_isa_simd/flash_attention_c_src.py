"""C99 / AVX-512 BF16 / AVX2 source emitter for FlashAttention-2."""

from __future__ import annotations

from .flash_attention_c_avx512 import _FA_AVX512_HELPERS


def emit_c_bf16_flash_attention_source(
    fn_name: str = "loopty_c_bf16_flash_attention",
    *,
    block_r: int = 32,
    block_c: int = 128,
) -> str:
    """Emit fused AVX-512 BF16 FlashAttention-2 + AVX2 + portable C99 source.

    Implements FlashAttention-2 tiled forward pass for ``Q [B, H, N, D]``,
    ``K [B, H_kv, M, D]``, ``V [B, H_kv, M, D]`` in BF16 ``uint16`` storage:

    * **AVX-512 BF16 path** (``__AVX512BF16__ && __AVX512F__``):
      - Vectorized ``16x16`` ``epi32`` transpose for ``K`` VNNI-pair packing and
        ``vpermi2w`` (``_mm512_permutex2var_epi16``) for ``V`` VNNI-pair packing.
      - ``8x32`` register-tiled ``_mm512_dpbf16_ps`` microkernel for both
        ``S = alpha * (Q K^T)`` and rescaled ``O = exp2(m_old - m_new) * O + P V``.
      - Branch-free vectorized degree-5 minimax ``exp2`` polynomial (< 3e-7 rel
        error on ``[-0.5, 0.5]``) with ``_mm512_roundscale_ps`` +
        ``_mm512_scalef_ps`` (zero scalar ``libm expf`` calls).
      - Direct FP32->BF16 probability conversion via ``_mm512_cvtne2ps_pbh``.
    * **AVX2+FMA path** (``__AVX2__ && __FMA__``): vectorized BF16->FP32 decode,
      vectorized minimax ``exp2``, and BF16-rounded ``P`` accumulation matching
      the AVX-512 BF16 precision model within ``< 1e-5``.
    * **Portable C99 fallback**: zero SIMD prerequisites, identical precision
      model and API.
    """
    if block_r < 8 or block_r % 8 != 0 or block_r > 128:
        raise ValueError(f"block_r must be a multiple of 8 in [8, 128], got {block_r}")
    if block_c < 32 or block_c % 32 != 0 or block_c > 256:
        raise ValueError(
            f"block_c must be a multiple of 32 in [32, 256], got {block_c}"
        )
    br = int(block_r)
    bc = int(block_c)
    bc_sub32 = bc // 32
    bc2 = bc // 2
    return f"""\
/* Loopty fused AVX-512 BF16 FlashAttention-2 (vdpbf16ps + vectorized exp2)
 * with AVX2/FMA and portable C99 fallbacks.
 */
#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#if defined(_OPENMP)
#include <omp.h>
#endif
#if (defined(__AVX512BF16__) && defined(__AVX512F__)) \
    || (defined(__AVX2__) && defined(__FMA__))
#include <immintrin.h>
#endif

#define LOOPTY_FA_BR {br}
#define LOOPTY_FA_BC {bc}
#define LOOPTY_FA_BC_SUB32 {bc_sub32}
#define LOOPTY_FA_BC2 {bc2}
#define LOOPTY_FA_LOG2E 1.4426950408889634074f
#define LOOPTY_FA_STACK_DMAX 256

static inline uint16_t loopty_fa_f32_to_bf16_rne(float x) {{
  uint32_t u;
  memcpy(&u, &x, sizeof(u));
  if ((u & 0x7fffffffu) > 0x7f800000u) {{
    return (uint16_t)((u >> 16) | 0x0040u);
  }}
  uint32_t lsb = (u >> 16) & 1u;
  return (uint16_t)((u + 0x7fffu + lsb) >> 16);
}}

static inline float loopty_fa_bf16_to_f32(uint16_t h) {{
  uint32_t u = ((uint32_t)h) << 16;
  float f;
  memcpy(&f, &u, sizeof(f));
  return f;
}}

static inline float loopty_fa_round_f32_bf16(float x) {{
  return loopty_fa_bf16_to_f32(loopty_fa_f32_to_bf16_rne(x));
}}

/* Degree-5 Remez minimax polynomial for 2^f on f in [-0.5, 0.5]:
 * max relative error < 2.75e-7 in FP32, exact 1.0f at f = 0.
 */
static inline float loopty_fa_exp2f_scalar(float x) {{
  if (x <= -126.0f) return 0.0f;
  float n = nearbyintf(x);
  float f = x - n;
  float p = 1.326830243e-03f;
  p = fmaf(p, f, 9.672725573e-03f);
  p = fmaf(p, f, 5.550715700e-02f);
  p = fmaf(p, f, 2.402218133e-01f);
  p = fmaf(p, f, 6.931470037e-01f);
  p = fmaf(p, f, 1.000000000e+00f);
  int32_t k = (int32_t)n;
  uint32_t scale_bits = (uint32_t)(k + 127) << 23;
  float scale_val;
  memcpy(&scale_val, &scale_bits, sizeof(scale_val));
  return p * scale_val;
}}

void {fn_name}_encode_bf16(
    int64_t n,
    float const *__restrict__ src,
    uint16_t *__restrict__ dst) {{
  if (n <= 0) return;
#if defined(__AVX512BF16__) && defined(__AVX512F__)
  int64_t n32 = n / 32;
  #pragma omp parallel for schedule(static) if (n >= 32768)
  for (int64_t b = 0; b < n32; ++b) {{
    int64_t i = b * 32;
    __m512 lo = _mm512_loadu_ps(src + i);
    __m512 hi = _mm512_loadu_ps(src + i + 16);
    __m512bh packed = _mm512_cvtne2ps_pbh(hi, lo);
    __m512i pi;
    memcpy(&pi, &packed, sizeof(pi));
    _mm512_storeu_si512((void *)(dst + i), pi);
  }}
  for (int64_t i = n32 * 32; i < n; ++i) {{
    dst[i] = loopty_fa_f32_to_bf16_rne(src[i]);
  }}
#else
  #pragma omp parallel for schedule(static) if (n >= 32768)
  for (int64_t i = 0; i < n; ++i) {{
    dst[i] = loopty_fa_f32_to_bf16_rne(src[i]);
  }}
#endif
}}

static inline void loopty_fa_zero_output_rows(
    int64_t br,
    int64_t D,
    float *__restrict__ out_f32_tile,
    uint16_t *__restrict__ out_bf16_tile) {{
  if (out_f32_tile) {{
    memset(out_f32_tile, 0, (size_t)br * (size_t)D * sizeof(float));
  }}
  if (out_bf16_tile) {{
    memset(out_bf16_tile, 0, (size_t)br * (size_t)D * sizeof(uint16_t));
  }}
}}

{_FA_AVX512_HELPERS}
#elif defined(__AVX2__) && defined(__FMA__)

static inline __m256 loopty_fa_bf16_load8_avx2(uint16_t const *ptr) {{
  __m128i v16 = _mm_loadu_si128((__m128i const *)ptr);
  __m256i v32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(v16), 16);
  return _mm256_castsi256_ps(v32);
}}

static inline float loopty_fa_hsum_avx2(__m256 v) {{
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
  return _mm_cvtss_f32(s);
}}

static inline float loopty_fa_hmax_avx2(__m256 v) {{
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 m = _mm_max_ps(lo, hi);
  m = _mm_max_ps(m, _mm_movehl_ps(m, m));
  m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
  return _mm_cvtss_f32(m);
}}

static inline __m256 loopty_fa_exp2_avx2(__m256 x) {{
  __m256 vmin = _mm256_set1_ps(-126.0f);
  __m256 mask = _mm256_cmp_ps(x, vmin, _CMP_GT_OQ);
  __m256 xc = _mm256_max_ps(x, vmin);
  __m256 n = _mm256_round_ps(
      xc, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256 f = _mm256_sub_ps(xc, n);
  __m256 p = _mm256_set1_ps(1.326830243e-03f);
  p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(9.672725573e-03f));
  p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(5.550715700e-02f));
  p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(2.402218133e-01f));
  p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(6.931470037e-01f));
  p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(1.000000000e+00f));
  __m256i k = _mm256_cvtps_epi32(n);
  __m256i sc = _mm256_slli_epi32(_mm256_add_epi32(k, _mm256_set1_epi32(127)), 23);
  __m256 res = _mm256_mul_ps(p, _mm256_castsi256_ps(sc));
  return _mm256_and_ps(res, mask);
}}

static inline __m256 loopty_fa_round_bf16_avx2(__m256 x) {{
  __m256i u = _mm256_castps_si256(x);
  __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(1));
  __m256i bias = _mm256_add_epi32(_mm256_set1_epi32(0x7fff), lsb);
  __m256i rnd = _mm256_and_si256(
      _mm256_add_epi32(u, bias), _mm256_set1_epi32((int)0xffff0000u));
  return _mm256_castsi256_ps(rnd);
}}

#endif

void {fn_name}(
    int64_t B,
    int64_t H,
    int64_t H_kv,
    int64_t N,
    int64_t M,
    int64_t D,
    float scale,
    int64_t left_window,
    int64_t right_window,
    uint16_t const *__restrict__ Q_bf16,
    uint16_t const *__restrict__ K_bf16,
    uint16_t const *__restrict__ V_bf16,
    float *__restrict__ O_f32,
    uint16_t *__restrict__ O_bf16,
    uint16_t *__restrict__ k_pack_ws,
    uint16_t *__restrict__ v_pack_ws) {{
  if (B <= 0 || H <= 0 || H_kv <= 0 || N <= 0 || D <= 0) return;
  if (M <= 0) {{
    size_t total = (size_t)B * (size_t)H * (size_t)N * (size_t)D;
    if (O_f32) memset(O_f32, 0, total * sizeof(float));
    if (O_bf16) memset(O_bf16, 0, total * sizeof(uint16_t));
    return;
  }}

  int64_t const group = H / H_kv;
  float const alpha = scale * LOOPTY_FA_LOG2E;
  int64_t const n_q_tiles = (N + LOOPTY_FA_BR - 1) / LOOPTY_FA_BR;
  int64_t const n_kv_blocks = (M + LOOPTY_FA_BC - 1) / LOOPTY_FA_BC;
  int const is_banded = (left_window >= 0 || right_window >= 0);

#if defined(__AVX512BF16__) && defined(__AVX512F__)
  int64_t const d2 = (D + 1) / 2;
  int64_t const d_even = d2 * 2;
  int64_t const d_blocks = (D + 31) / 32;
  int64_t const d_pad32 = d_blocks * 32;
  size_t const k_blk_u16 = (size_t)LOOPTY_FA_BC_SUB32 * (size_t)d2 * 64u;
  size_t const v_blk_u16 = (size_t)d_blocks * (size_t)LOOPTY_FA_BC2 * 64u;
  size_t const k_head_u16 = (size_t)n_kv_blocks * k_blk_u16;
  size_t const v_head_u16 = (size_t)n_kv_blocks * v_blk_u16;

  int own_k = (k_pack_ws == NULL);
  int own_v = (v_pack_ws == NULL);
  if (own_k) {{
    size_t k_bytes = (size_t)B * (size_t)H_kv * k_head_u16 * sizeof(uint16_t);
    k_pack_ws = (uint16_t *)malloc(k_bytes);
  }}
  if (own_v) {{
    size_t v_bytes = (size_t)B * (size_t)H_kv * v_head_u16 * sizeof(uint16_t);
    v_pack_ws = (uint16_t *)malloc(v_bytes);
  }}
  if (!k_pack_ws || !v_pack_ws) {{
    if (own_k) free(k_pack_ws);
    if (own_v) free(v_pack_ws);
    return;
  }}

  /* Phase 1: Parallel VNNI-pair pack of K and V once per (b, h_kv, kv_block). */
  int64_t const pack_tasks = B * H_kv * n_kv_blocks;
  #pragma omp parallel for schedule(static) \
      if (pack_tasks >= 2 && B * H_kv * M * D >= 16384)
  for (int64_t pt = 0; pt < pack_tasks; ++pt) {{
    int64_t bh_kv = pt / n_kv_blocks;
    int64_t kb = pt % n_kv_blocks;
    uint16_t const *k_head = K_bf16 + (size_t)bh_kv * (size_t)M * (size_t)D;
    uint16_t const *v_head = V_bf16 + (size_t)bh_kv * (size_t)M * (size_t)D;
    uint16_t *k_blk = k_pack_ws + (size_t)bh_kv * k_head_u16 + (size_t)kb * k_blk_u16;
    uint16_t *v_blk = v_pack_ws + (size_t)bh_kv * v_head_u16 + (size_t)kb * v_blk_u16;
    loopty_fa_pack_kv_block_avx512(
        kb * LOOPTY_FA_BC, M, D, d2, d_blocks, k_head, v_head, k_blk, v_blk);
  }}

  /* Phase 2: Fused tiled FlashAttention-2 parallel across (b, h, q_tile).
   * Dense uses static scheduling for contiguous per-head L2/L3 KV reuse;
   * causal / sliding-window uses descending q_tile + dynamic(1) scheduling.
   */
  int64_t const bh_total = B * H;
  int64_t const total_tasks = bh_total * n_q_tiles;
  #pragma omp parallel if (total_tasks >= 2 && B * H * N * M >= 32768)
  {{
    float o_stack[LOOPTY_FA_BR * LOOPTY_FA_STACK_DMAX] __attribute__((aligned(64)));
    uint16_t q_stack[LOOPTY_FA_BR * LOOPTY_FA_STACK_DMAX] __attribute__((aligned(64)));
    float s_tile[LOOPTY_FA_BR * LOOPTY_FA_BC] __attribute__((aligned(64)));
    uint16_t p_bf16[LOOPTY_FA_BR * LOOPTY_FA_BC] __attribute__((aligned(64)));
    float m_row[LOOPTY_FA_BR];
    float l_row[LOOPTY_FA_BR];
    float rescale_row[LOOPTY_FA_BR];

    float *o_acc = o_stack;
    uint16_t *q_pad = q_stack;
    int heap_o = 0;
    int heap_q = 0;
    if (d_pad32 > LOOPTY_FA_STACK_DMAX) {{
      o_acc = (float *)malloc((size_t)LOOPTY_FA_BR * (size_t)d_pad32 * sizeof(float));
      heap_o = 1;
    }}
    if ((D & 1) && d_even > LOOPTY_FA_STACK_DMAX) {{
      size_t q_bytes = (size_t)LOOPTY_FA_BR * (size_t)d_even * sizeof(uint16_t);
      q_pad = (uint16_t *)malloc(q_bytes);
      heap_q = 1;
    }}

    if (o_acc && q_pad) {{
      if (!is_banded) {{
        #pragma omp for schedule(static)
        for (int64_t task = 0; task < total_tasks; ++task) {{
          int64_t bh = task / n_q_tiles;
          int64_t qt = task % n_q_tiles;
          loopty_fa_avx512_run_tile(
              bh, qt, H, H_kv, group, N, M, D, d2, d_even, d_blocks, d_pad32,
              k_blk_u16, v_blk_u16, k_head_u16, v_head_u16, alpha,
              left_window, right_window, Q_bf16, k_pack_ws, v_pack_ws,
              O_f32, O_bf16, o_acc, q_pad, s_tile, p_bf16);
        }}
      }} else {{
        /* Folded per-head static pairing: pair (qt, T-1-qt) has constant work
         * (T + 1) blocks for causal masks with zero lock contention and full
         * per-head L2/L3 KV locality.
         */
        int64_t const n_pairs = (n_q_tiles + 1) / 2;
        int64_t const total_pairs = bh_total * n_pairs;
        #pragma omp for schedule(static)
        for (int64_t pt = 0; pt < total_pairs; ++pt) {{
          int64_t bh = pt / n_pairs;
          int64_t p = pt % n_pairs;
          int64_t qt1 = p;
          int64_t qt2 = (n_q_tiles - 1) - p;
          loopty_fa_avx512_run_tile(
              bh, qt1, H, H_kv, group, N, M, D, d2, d_even, d_blocks, d_pad32,
              k_blk_u16, v_blk_u16, k_head_u16, v_head_u16, alpha,
              left_window, right_window, Q_bf16, k_pack_ws, v_pack_ws,
              O_f32, O_bf16, o_acc, q_pad, s_tile, p_bf16);
          if (qt2 > qt1) {{
            loopty_fa_avx512_run_tile(
                bh, qt2, H, H_kv, group, N, M, D, d2, d_even, d_blocks, d_pad32,
                k_blk_u16, v_blk_u16, k_head_u16, v_head_u16, alpha,
                left_window, right_window, Q_bf16, k_pack_ws, v_pack_ws,
                O_f32, O_bf16, o_acc, q_pad, s_tile, p_bf16);
          }}
        }}
      }}
    }}
    if (heap_o) free(o_acc);
    if (heap_q) free(q_pad);
  }}

  if (own_k) free(k_pack_ws);
  if (own_v) free(v_pack_ws);

#elif defined(__AVX2__) && defined(__FMA__)
  (void)k_pack_ws;
  (void)v_pack_ws;
  int64_t const bh_total = B * H;
  int64_t const total_tasks = bh_total * n_q_tiles;
  #pragma omp parallel if (total_tasks >= 2 && B * H * N * M >= 16384)
  {{
    float o_stack[LOOPTY_FA_BR * LOOPTY_FA_STACK_DMAX];
    float q_stack[(LOOPTY_FA_STACK_DMAX + 2) * LOOPTY_FA_BR];
    float s_tile[LOOPTY_FA_BR * LOOPTY_FA_BC];
    float p_tile[LOOPTY_FA_BR * LOOPTY_FA_BC];
    float m_row[LOOPTY_FA_BR];
    float l_row[LOOPTY_FA_BR];
    float rescale_row[LOOPTY_FA_BR];

    float *o_acc = o_stack;
    float *q_f32 = q_stack;
    int heap_o = 0;
    if (D > LOOPTY_FA_STACK_DMAX) {{
      o_acc = (float *)malloc((size_t)LOOPTY_FA_BR * (size_t)D * sizeof(float));
      q_f32 = (float *)malloc((size_t)(D + 2) * (size_t)LOOPTY_FA_BR * sizeof(float));
      heap_o = 1;
    }}

    if (o_acc && q_f32) {{
      #pragma omp for schedule(dynamic, 1)
      for (int64_t task = 0; task < total_tasks; ++task) {{
        int64_t bh, qt;
        if (is_banded) {{
          int64_t qt_rev = task / bh_total;
          bh = task % bh_total;
          qt = (n_q_tiles - 1) - qt_rev;
        }} else {{
          bh = task / n_q_tiles;
          qt = task % n_q_tiles;
        }}
        int64_t b = bh / H;
        int64_t h = bh % H;
        int64_t h_kv = h / group;
        int64_t bh_kv = b * H_kv + h_kv;
        int64_t q0 = qt * LOOPTY_FA_BR;
        int64_t br = (q0 + LOOPTY_FA_BR <= N) ? LOOPTY_FA_BR : (N - q0);
        int64_t q_last = q0 + br - 1;

        float *o_f32_tile = O_f32
            ? (O_f32 + ((size_t)bh * (size_t)N + (size_t)q0) * (size_t)D) : NULL;
        uint16_t *o_bf16_tile = O_bf16
            ? (O_bf16 + ((size_t)bh * (size_t)N + (size_t)q0) * (size_t)D) : NULL;

        int64_t tile_j_min = (left_window < 0)
            ? 0 : ((q0 - left_window > 0) ? (q0 - left_window) : 0);
        int64_t tile_j_max = (right_window < 0)
            ? (M - 1)
            : ((q_last + right_window < M - 1) ? (q_last + right_window) : (M - 1));
        if (tile_j_min > tile_j_max) {{
          loopty_fa_zero_output_rows(br, D, o_f32_tile, o_bf16_tile);
          continue;
        }}
        int64_t kb_start = tile_j_min / LOOPTY_FA_BC;
        int64_t kb_end = tile_j_max / LOOPTY_FA_BC + 1;

        uint16_t const *q_head = Q_bf16 + (size_t)bh * (size_t)N * (size_t)D;
        uint16_t const *k_head = K_bf16 + (size_t)bh_kv * (size_t)M * (size_t)D;
        uint16_t const *v_head = V_bf16 + (size_t)bh_kv * (size_t)M * (size_t)D;

        /* Decode Q tile BF16 -> FP32 transposed [D_even, BR] for pairwise match */
        int64_t const d2 = (D + 1) / 2;
        int64_t const d_even = d2 * 2;
        for (int64_t r = 0; r < br; ++r) {{
          uint16_t const *qr = q_head + (size_t)(q0 + r) * (size_t)D;
          for (int64_t d = 0; d < D; ++d) {{
            q_f32[d * LOOPTY_FA_BR + r] = loopty_fa_bf16_to_f32(qr[d]);
          }}
          if (d_even > D) {{
            q_f32[D * LOOPTY_FA_BR + r] = 0.0f;
          }}
          m_row[r] = -INFINITY;
          l_row[r] = 0.0f;
        }}
        for (int64_t r = br; r < LOOPTY_FA_BR; ++r) {{
          for (int64_t d = 0; d < d_even; ++d) {{
            q_f32[d * LOOPTY_FA_BR + r] = 0.0f;
          }}
        }}
        memset(o_acc, 0, (size_t)br * (size_t)D * sizeof(float));

        for (int64_t kb = kb_start; kb < kb_end; ++kb) {{
          int64_t j0 = kb * LOOPTY_FA_BC;
          int64_t bc = (j0 + LOOPTY_FA_BC <= M) ? LOOPTY_FA_BC : (M - j0);

          /* Step 1: Q K^T pairwise across D, vectorized across BR queries (0 hsum) */
          __m256 valpha = _mm256_set1_ps(alpha);
          for (int64_t c = 0; c < bc; ++c) {{
            uint16_t const *kc = k_head + (size_t)(j0 + c) * (size_t)D;
            for (int64_t r0 = 0; r0 < br; r0 += 8) {{
              __m256 acc = _mm256_setzero_ps();
              for (int64_t kp = 0; kp < d2; ++kp) {{
                int64_t e0 = kp * 2;
                int64_t e1 = e0 + 1;
                __m256 k0 = _mm256_set1_ps(loopty_fa_bf16_to_f32(kc[e0]));
                float k1s = (e1 < D) ? loopty_fa_bf16_to_f32(kc[e1]) : 0.0f;
                __m256 k1 = _mm256_set1_ps(k1s);
                __m256 q0v = _mm256_loadu_ps(q_f32 + e0 * LOOPTY_FA_BR + r0);
                __m256 q1v = _mm256_loadu_ps(q_f32 + e1 * LOOPTY_FA_BR + r0);
                __m256 pair = _mm256_add_ps(
                    _mm256_mul_ps(q0v, k0), _mm256_mul_ps(q1v, k1));
                acc = _mm256_add_ps(acc, pair);
              }}
              acc = _mm256_mul_ps(acc, valpha);
              float tmp[8];
              _mm256_storeu_ps(tmp, acc);
              int64_t r_lim = (r0 + 8 <= br) ? 8 : (br - r0);
              for (int64_t rr = 0; rr < r_lim; ++rr) {{
                s_tile[(r0 + rr) * LOOPTY_FA_BC + c] = tmp[rr];
              }}
            }}
          }}

          /* Step 2: Mask boundary / tail */
          for (int64_t r = 0; r < br; ++r) {{
            int64_t i_glob = q0 + r;
            int64_t j_lo = (left_window < 0) ? 0 : (i_glob - left_window);
            int64_t j_hi = (right_window < 0) ? (M - 1) : (i_glob + right_window);
            int64_t c_lo = j_lo - j0;
            if (c_lo < 0) c_lo = 0;
            if (c_lo > LOOPTY_FA_BC) c_lo = LOOPTY_FA_BC;
            int64_t c_hi = j_hi - j0 + 1;
            if (c_hi < c_lo) c_hi = c_lo;
            if (c_hi > bc) c_hi = bc;
            float *sr = s_tile + r * LOOPTY_FA_BC;
            for (int64_t c = 0; c < c_lo; ++c) sr[c] = -INFINITY;
            for (int64_t c = c_hi; c < LOOPTY_FA_BC; ++c) sr[c] = -INFINITY;
          }}

          /* Step 3: Vectorized AVX2 online softmax with BF16-rounded P */
          for (int64_t r = 0; r < br; ++r) {{
            float const *sr = s_tile + r * LOOPTY_FA_BC;
            float *pr = p_tile + r * LOOPTY_FA_BC;
            __m256 vmax = _mm256_set1_ps(-INFINITY);
            for (int64_t c = 0; c < LOOPTY_FA_BC; c += 8) {{
              vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(sr + c));
            }}
            float m_blk = loopty_fa_hmax_avx2(vmax);
            if (m_blk == -INFINITY) {{
              memset(pr, 0, (size_t)LOOPTY_FA_BC * sizeof(float));
              rescale_row[r] = 1.0f;
              continue;
            }}
            float m_old = m_row[r];
            float m_new = (m_blk > m_old) ? m_blk : m_old;
            float resc = (m_old == -INFINITY)
                ? 0.0f
                : ((m_new == m_old) ? 1.0f : loopty_fa_exp2f_scalar(m_old - m_new));
            rescale_row[r] = resc;
            __m256 vm = _mm256_set1_ps(m_new);
            __m256 vsum = _mm256_setzero_ps();
            for (int64_t c = 0; c < LOOPTY_FA_BC; c += 8) {{
              __m256 ds = _mm256_sub_ps(_mm256_loadu_ps(sr + c), vm);
              __m256 pv = loopty_fa_exp2_avx2(ds);
              __m256 pb = loopty_fa_round_bf16_avx2(pv);
              vsum = _mm256_add_ps(vsum, pb);
              _mm256_storeu_ps(pr + c, pb);
            }}
            l_row[r] = l_row[r] * resc + loopty_fa_hsum_avx2(vsum);
            m_row[r] = m_new;
          }}

          /* Step 4: Rescale O_acc + accumulate P_bf16 @ V */
          for (int64_t r = 0; r < br; ++r) {{
            float *orow = o_acc + r * D;
            float resc = rescale_row[r];
            if (resc != 1.0f) {{
              __m256 vr = _mm256_set1_ps(resc);
              int64_t d = 0;
              for (; d + 8 <= D; d += 8) {{
                __m256 ov = _mm256_mul_ps(_mm256_loadu_ps(orow + d), vr);
                _mm256_storeu_ps(orow + d, ov);
              }}
              for (; d < D; ++d) orow[d] *= resc;
            }}
            float const *pr = p_tile + r * LOOPTY_FA_BC;
            int64_t bc_pairs = (bc + 1) / 2;
            for (int64_t jp = 0; jp < bc_pairs; ++jp) {{
              int64_t c0 = jp * 2;
              int64_t c1 = c0 + 1;
              float p0 = pr[c0];
              float p1 = (c1 < bc) ? pr[c1] : 0.0f;
              if (p0 == 0.0f && p1 == 0.0f) continue;
              __m256 vp0 = _mm256_set1_ps(p0);
              __m256 vp1 = _mm256_set1_ps(p1);
              uint16_t const *vc0 = v_head + (size_t)(j0 + c0) * (size_t)D;
              uint16_t const *vc1 = (c1 < bc)
                  ? (v_head + (size_t)(j0 + c1) * (size_t)D) : NULL;
              int64_t d = 0;
              for (; d + 8 <= D; d += 8) {{
                __m256 vv0 = loopty_fa_bf16_load8_avx2(vc0 + d);
                __m256 vv1 = vc1
                    ? loopty_fa_bf16_load8_avx2(vc1 + d) : _mm256_setzero_ps();
                __m256 pair = _mm256_add_ps(
                    _mm256_mul_ps(vp0, vv0), _mm256_mul_ps(vp1, vv1));
                __m256 cur = _mm256_loadu_ps(orow + d);
                _mm256_storeu_ps(orow + d, _mm256_add_ps(cur, pair));
              }}
              for (; d < D; ++d) {{
                float v0 = loopty_fa_bf16_to_f32(vc0[d]);
                float v1 = vc1 ? loopty_fa_bf16_to_f32(vc1[d]) : 0.0f;
                orow[d] += (p0 * v0 + p1 * v1);
              }}
            }}
          }}
        }}

        /* Step 5: Normalize */
        for (int64_t r = 0; r < br; ++r) {{
          float inv_l = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
          float const *orow = o_acc + r * D;
          if (o_f32_tile) {{
            float *dst_f = o_f32_tile + r * D;
            for (int64_t d = 0; d < D; ++d) dst_f[d] = orow[d] * inv_l;
          }}
          if (o_bf16_tile) {{
            uint16_t *dst_b = o_bf16_tile + r * D;
            for (int64_t d = 0; d < D; ++d) {{
              dst_b[d] = loopty_fa_f32_to_bf16_rne(orow[d] * inv_l);
            }}
          }}
        }}
      }}
    }}
    if (heap_o) {{
      free(o_acc);
      free(q_f32);
    }}
  }}

#else
  /* Portable C99 fallback (exact same BF16 precision model, zero SIMD required). */
  (void)k_pack_ws;
  (void)v_pack_ws;
  int64_t const bh_total = B * H;
  int64_t const total_tasks = bh_total * n_q_tiles;
  #pragma omp parallel if (total_tasks >= 2 && B * H * N * M >= 16384)
  {{
    float o_stack[LOOPTY_FA_BR * LOOPTY_FA_STACK_DMAX];
    float s_tile[LOOPTY_FA_BR * LOOPTY_FA_BC];
    float p_tile[LOOPTY_FA_BR * LOOPTY_FA_BC];
    float m_row[LOOPTY_FA_BR];
    float l_row[LOOPTY_FA_BR];
    float rescale_row[LOOPTY_FA_BR];

    float *o_acc = o_stack;
    int heap_o = 0;
    if (D > LOOPTY_FA_STACK_DMAX) {{
      o_acc = (float *)malloc((size_t)LOOPTY_FA_BR * (size_t)D * sizeof(float));
      heap_o = 1;
    }}

    if (o_acc) {{
      #pragma omp for schedule(dynamic, 1)
      for (int64_t task = 0; task < total_tasks; ++task) {{
        int64_t bh = task / n_q_tiles;
        int64_t qt = task % n_q_tiles;
        int64_t b = bh / H;
        int64_t h = bh % H;
        int64_t h_kv = h / group;
        int64_t bh_kv = b * H_kv + h_kv;
        int64_t q0 = qt * LOOPTY_FA_BR;
        int64_t br = (q0 + LOOPTY_FA_BR <= N) ? LOOPTY_FA_BR : (N - q0);
        int64_t q_last = q0 + br - 1;

        float *o_f32_tile = O_f32
            ? (O_f32 + ((size_t)bh * (size_t)N + (size_t)q0) * (size_t)D) : NULL;
        uint16_t *o_bf16_tile = O_bf16
            ? (O_bf16 + ((size_t)bh * (size_t)N + (size_t)q0) * (size_t)D) : NULL;

        int64_t tile_j_min = (left_window < 0)
            ? 0 : ((q0 - left_window > 0) ? (q0 - left_window) : 0);
        int64_t tile_j_max = (right_window < 0)
            ? (M - 1)
            : ((q_last + right_window < M - 1) ? (q_last + right_window) : (M - 1));
        if (tile_j_min > tile_j_max) {{
          loopty_fa_zero_output_rows(br, D, o_f32_tile, o_bf16_tile);
          continue;
        }}
        int64_t kb_start = tile_j_min / LOOPTY_FA_BC;
        int64_t kb_end = tile_j_max / LOOPTY_FA_BC + 1;

        uint16_t const *q_head = Q_bf16 + (size_t)bh * (size_t)N * (size_t)D;
        uint16_t const *k_head = K_bf16 + (size_t)bh_kv * (size_t)M * (size_t)D;
        uint16_t const *v_head = V_bf16 + (size_t)bh_kv * (size_t)M * (size_t)D;

        for (int64_t r = 0; r < br; ++r) {{
          m_row[r] = -INFINITY;
          l_row[r] = 0.0f;
        }}
        memset(o_acc, 0, (size_t)br * (size_t)D * sizeof(float));

        for (int64_t kb = kb_start; kb < kb_end; ++kb) {{
          int64_t j0 = kb * LOOPTY_FA_BC;
          int64_t bc = (j0 + LOOPTY_FA_BC <= M) ? LOOPTY_FA_BC : (M - j0);

          for (int64_t r = 0; r < br; ++r) {{
            uint16_t const *qr = q_head + (size_t)(q0 + r) * (size_t)D;
            int64_t i_glob = q0 + r;
            int64_t j_lo = (left_window < 0) ? 0 : (i_glob - left_window);
            int64_t j_hi = (right_window < 0) ? (M - 1) : (i_glob + right_window);
            float m_blk = -INFINITY;
            float *sr = s_tile + r * LOOPTY_FA_BC;
            for (int64_t c = 0; c < bc; ++c) {{
              int64_t j_glob = j0 + c;
              if (j_glob < j_lo || j_glob > j_hi) {{
                sr[c] = -INFINITY;
                continue;
              }}
              uint16_t const *kc = k_head + (size_t)j_glob * (size_t)D;
              float dot = 0.0f;
              int64_t d2 = (D + 1) / 2;
              for (int64_t kp = 0; kp < d2; ++kp) {{
                int64_t e0 = kp * 2;
                int64_t e1 = e0 + 1;
                float a0 = loopty_fa_bf16_to_f32(qr[e0]);
                float b0 = loopty_fa_bf16_to_f32(kc[e0]);
                float a1 = (e1 < D) ? loopty_fa_bf16_to_f32(qr[e1]) : 0.0f;
                float b1 = (e1 < D) ? loopty_fa_bf16_to_f32(kc[e1]) : 0.0f;
                dot += (a0 * b0 + a1 * b1);
              }}
              float sv = dot * alpha;
              sr[c] = sv;
              if (sv > m_blk) m_blk = sv;
            }}
            float *pr = p_tile + r * LOOPTY_FA_BC;
            if (m_blk == -INFINITY) {{
              for (int64_t c = 0; c < bc; ++c) pr[c] = 0.0f;
              rescale_row[r] = 1.0f;
              continue;
            }}
            float m_old = m_row[r];
            float m_new = (m_blk > m_old) ? m_blk : m_old;
            float resc = (m_old == -INFINITY)
                ? 0.0f
                : ((m_new == m_old) ? 1.0f : loopty_fa_exp2f_scalar(m_old - m_new));
            rescale_row[r] = resc;
            float l_blk = 0.0f;
            for (int64_t c = 0; c < bc; ++c) {{
              float pv = (sr[c] == -INFINITY)
                  ? 0.0f : loopty_fa_exp2f_scalar(sr[c] - m_new);
              float pb = loopty_fa_round_f32_bf16(pv);
              l_blk += pb;
              pr[c] = pb;
            }}
            l_row[r] = l_row[r] * resc + l_blk;
            m_row[r] = m_new;

            float *orow = o_acc + r * D;
            if (resc != 1.0f) {{
              for (int64_t d = 0; d < D; ++d) orow[d] *= resc;
            }}
            int64_t bc_pairs = (bc + 1) / 2;
            for (int64_t jp = 0; jp < bc_pairs; ++jp) {{
              int64_t c0 = jp * 2;
              int64_t c1 = c0 + 1;
              float p0 = pr[c0];
              float p1 = (c1 < bc) ? pr[c1] : 0.0f;
              if (p0 == 0.0f && p1 == 0.0f) continue;
              uint16_t const *vc0 = v_head + (size_t)(j0 + c0) * (size_t)D;
              uint16_t const *vc1 = (c1 < bc)
                  ? (v_head + (size_t)(j0 + c1) * (size_t)D) : NULL;
              for (int64_t d = 0; d < D; ++d) {{
                float v0 = loopty_fa_bf16_to_f32(vc0[d]);
                float v1 = vc1 ? loopty_fa_bf16_to_f32(vc1[d]) : 0.0f;
                orow[d] += (p0 * v0 + p1 * v1);
              }}
            }}
          }}
        }}

        for (int64_t r = 0; r < br; ++r) {{
          float inv_l = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
          float const *orow = o_acc + r * D;
          if (o_f32_tile) {{
            float *dst_f = o_f32_tile + r * D;
            for (int64_t d = 0; d < D; ++d) dst_f[d] = orow[d] * inv_l;
          }}
          if (o_bf16_tile) {{
            uint16_t *dst_b = o_bf16_tile + r * D;
            for (int64_t d = 0; d < D; ++d) {{
              dst_b[d] = loopty_fa_f32_to_bf16_rne(orow[d] * inv_l);
            }}
          }}
        }}
      }}
    }}
    if (heap_o) free(o_acc);
  }}
#endif
}}
"""
