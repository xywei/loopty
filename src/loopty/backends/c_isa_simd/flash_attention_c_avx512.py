"""AVX-512 BF16 C helper templates for FlashAttention-2 microkernels."""

from __future__ import annotations

_FA_AVX512_HELPERS = """\
#if defined(__AVX512BF16__) && defined(__AVX512F__)

static inline __m512bh loopty_fa_load_m512bh(uint16_t const *ptr) {
  __m512i vi = _mm512_loadu_si512((void const *)ptr);
  __m512bh vb;
  memcpy(&vb, &vi, sizeof(vb));
  return vb;
}

static inline __m512bh loopty_fa_bcast_bf16pair(uint16_t const *ptr) {
  uint32_t pair;
  memcpy(&pair, ptr, sizeof(pair));
  __m512i vi = _mm512_set1_epi32((int32_t)pair);
  __m512bh vb;
  memcpy(&vb, &vi, sizeof(vb));
  return vb;
}

static inline __m512 loopty_fa_exp2_avx512(__m512 x) {
  __m512 xc = _mm512_max_ps(x, _mm512_set1_ps(-150.0f));
  __m512 n = _mm512_roundscale_ps(
      xc, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m512 f = _mm512_sub_ps(xc, n);
  __m512 p = _mm512_set1_ps(1.326830243e-03f);
  p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(9.672725573e-03f));
  p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(5.550715700e-02f));
  p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(2.402218133e-01f));
  p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(6.931470037e-01f));
  p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(1.000000000e+00f));
  return _mm512_scalef_ps(p, n);
}

/* 16x16 uint32_t (BF16 pair) transpose into packed K panel (stride 64 u16 = 32 u32). */
static inline void loopty_fa_transpose_16x16_u32_to_kpack(
    uint16_t const *__restrict__ k_src,
    int64_t ldk_u16,
    uint16_t *__restrict__ k_dst_half) {
  __m512i r0  = _mm512_loadu_si512((void const *)(k_src + 0  * ldk_u16));
  __m512i r1  = _mm512_loadu_si512((void const *)(k_src + 1  * ldk_u16));
  __m512i r2  = _mm512_loadu_si512((void const *)(k_src + 2  * ldk_u16));
  __m512i r3  = _mm512_loadu_si512((void const *)(k_src + 3  * ldk_u16));
  __m512i r4  = _mm512_loadu_si512((void const *)(k_src + 4  * ldk_u16));
  __m512i r5  = _mm512_loadu_si512((void const *)(k_src + 5  * ldk_u16));
  __m512i r6  = _mm512_loadu_si512((void const *)(k_src + 6  * ldk_u16));
  __m512i r7  = _mm512_loadu_si512((void const *)(k_src + 7  * ldk_u16));
  __m512i r8  = _mm512_loadu_si512((void const *)(k_src + 8  * ldk_u16));
  __m512i r9  = _mm512_loadu_si512((void const *)(k_src + 9  * ldk_u16));
  __m512i r10 = _mm512_loadu_si512((void const *)(k_src + 10 * ldk_u16));
  __m512i r11 = _mm512_loadu_si512((void const *)(k_src + 11 * ldk_u16));
  __m512i r12 = _mm512_loadu_si512((void const *)(k_src + 12 * ldk_u16));
  __m512i r13 = _mm512_loadu_si512((void const *)(k_src + 13 * ldk_u16));
  __m512i r14 = _mm512_loadu_si512((void const *)(k_src + 14 * ldk_u16));
  __m512i r15 = _mm512_loadu_si512((void const *)(k_src + 15 * ldk_u16));

  __m512i t0  = _mm512_unpacklo_epi32(r0,  r1);
  __m512i t1  = _mm512_unpackhi_epi32(r0,  r1);
  __m512i t2  = _mm512_unpacklo_epi32(r2,  r3);
  __m512i t3  = _mm512_unpackhi_epi32(r2,  r3);
  __m512i t4  = _mm512_unpacklo_epi32(r4,  r5);
  __m512i t5  = _mm512_unpackhi_epi32(r4,  r5);
  __m512i t6  = _mm512_unpacklo_epi32(r6,  r7);
  __m512i t7  = _mm512_unpackhi_epi32(r6,  r7);
  __m512i t8  = _mm512_unpacklo_epi32(r8,  r9);
  __m512i t9  = _mm512_unpackhi_epi32(r8,  r9);
  __m512i t10 = _mm512_unpacklo_epi32(r10, r11);
  __m512i t11 = _mm512_unpackhi_epi32(r10, r11);
  __m512i t12 = _mm512_unpacklo_epi32(r12, r13);
  __m512i t13 = _mm512_unpackhi_epi32(r12, r13);
  __m512i t14 = _mm512_unpacklo_epi32(r14, r15);
  __m512i t15 = _mm512_unpackhi_epi32(r14, r15);

  __m512i u[16];
  u[0]  = _mm512_unpacklo_epi64(t0,  t2);
  u[1]  = _mm512_unpackhi_epi64(t0,  t2);
  u[2]  = _mm512_unpacklo_epi64(t1,  t3);
  u[3]  = _mm512_unpackhi_epi64(t1,  t3);
  u[4]  = _mm512_unpacklo_epi64(t4,  t6);
  u[5]  = _mm512_unpackhi_epi64(t4,  t6);
  u[6]  = _mm512_unpacklo_epi64(t5,  t7);
  u[7]  = _mm512_unpackhi_epi64(t5,  t7);
  u[8]  = _mm512_unpacklo_epi64(t8,  t10);
  u[9]  = _mm512_unpackhi_epi64(t8,  t10);
  u[10] = _mm512_unpacklo_epi64(t9,  t11);
  u[11] = _mm512_unpackhi_epi64(t9,  t11);
  u[12] = _mm512_unpacklo_epi64(t12, t14);
  u[13] = _mm512_unpackhi_epi64(t12, t14);
  u[14] = _mm512_unpacklo_epi64(t13, t15);
  u[15] = _mm512_unpackhi_epi64(t13, t15);

  for (int q = 0; q < 4; ++q) {
    __m512i v0 = _mm512_shuffle_i32x4(u[0 + q],  u[4 + q],  0x44);
    __m512i v1 = _mm512_shuffle_i32x4(u[0 + q],  u[4 + q],  0xEE);
    __m512i v2 = _mm512_shuffle_i32x4(u[8 + q],  u[12 + q], 0x44);
    __m512i v3 = _mm512_shuffle_i32x4(u[8 + q],  u[12 + q], 0xEE);
    _mm512_storeu_si512((void *)(k_dst_half + (q + 0)  * 64),
                        _mm512_shuffle_i32x4(v0, v2, 0x88));
    _mm512_storeu_si512((void *)(k_dst_half + (q + 4)  * 64),
                        _mm512_shuffle_i32x4(v0, v2, 0xDD));
    _mm512_storeu_si512((void *)(k_dst_half + (q + 8)  * 64),
                        _mm512_shuffle_i32x4(v1, v3, 0x88));
    _mm512_storeu_si512((void *)(k_dst_half + (q + 12) * 64),
                        _mm512_shuffle_i32x4(v1, v3, 0xDD));
  }
}

/* Pack one KV block (up to BC keys) of K and V into VNNI-pair layout. */
static void loopty_fa_pack_kv_block_avx512(
    int64_t j0,
    int64_t M,
    int64_t D,
    int64_t d2,
    int64_t d_blocks,
    uint16_t const *__restrict__ k_head,
    uint16_t const *__restrict__ v_head,
    uint16_t *__restrict__ k_blk_pack,
    uint16_t *__restrict__ v_blk_pack) {
  int64_t bc = (j0 + LOOPTY_FA_BC <= M) ? LOOPTY_FA_BC : (M - j0);
  /* 1. Pack K: [BC_SUB32, d2, 32, 2] */
  for (int64_t sub = 0; sub < LOOPTY_FA_BC_SUB32; ++sub) {
    int64_t j_sub = j0 + sub * 32;
    int64_t nr = (j_sub < M) ? ((j_sub + 32 <= M) ? 32 : (M - j_sub)) : 0;
    uint16_t *k_sub = k_blk_pack + (size_t)sub * (size_t)d2 * 64u;
    int64_t kp = 0;
    if (nr == 32) {
      for (; kp + 16 <= d2 && (kp + 16) * 2 <= D; kp += 16) {
        loopty_fa_transpose_16x16_u32_to_kpack(
            k_head + j_sub * D + kp * 2, D, k_sub + (size_t)kp * 64u);
        loopty_fa_transpose_16x16_u32_to_kpack(
            k_head + (j_sub + 16) * D + kp * 2, D, k_sub + (size_t)kp * 64u + 32);
      }
    }
    for (; kp < d2; ++kp) {
      int64_t e0 = kp * 2;
      int64_t e1 = e0 + 1;
      uint16_t *dst = k_sub + (size_t)kp * 64u;
      for (int64_t c = 0; c < nr; ++c) {
        uint16_t const *kr = k_head + (j_sub + c) * D;
        dst[c * 2] = kr[e0];
        dst[c * 2 + 1] = (e1 < D) ? kr[e1] : 0u;
      }
      for (int64_t c = nr; c < 32; ++c) {
        dst[c * 2] = 0u;
        dst[c * 2 + 1] = 0u;
      }
    }
  }

  /* 2. Pack V: [d_blocks, BC2, 32, 2] */
#if defined(__AVX512BW__)
  static uint16_t const idx_lo_arr[32] = {
      0, 32,  1, 33,  2, 34,  3, 35,  4, 36,  5, 37,  6, 38,  7, 39,
      8, 40,  9, 41, 10, 42, 11, 43, 12, 44, 13, 45, 14, 46, 15, 47};
  static uint16_t const idx_hi_arr[32] = {
     16, 48, 17, 49, 18, 50, 19, 51, 20, 52, 21, 53, 22, 54, 23, 55,
     24, 56, 25, 57, 26, 58, 27, 59, 28, 60, 29, 61, 30, 62, 31, 63};
  __m512i idx_lo = _mm512_loadu_si512((void const *)idx_lo_arr);
  __m512i idx_hi = _mm512_loadu_si512((void const *)idx_hi_arr);
#endif
  int64_t full_pairs = bc / 2;
  for (int64_t db = 0; db < d_blocks; ++db) {
    int64_t d0 = db * 32;
    int64_t dn = (d0 + 32 <= D) ? 32 : (D - d0);
    uint16_t *v_db = v_blk_pack + (size_t)db * (size_t)LOOPTY_FA_BC2 * 64u;
    int64_t jp = 0;
#if defined(__AVX512BW__)
    if (dn == 32) {
      for (; jp < full_pairs; ++jp) {
        uint16_t const *r0 = v_head + (j0 + jp * 2) * D + d0;
        uint16_t const *r1 = v_head + (j0 + jp * 2 + 1) * D + d0;
        __m512i v0 = _mm512_loadu_si512((void const *)r0);
        __m512i v1 = _mm512_loadu_si512((void const *)r1);
        __m512i p0 = _mm512_permutex2var_epi16(v0, idx_lo, v1);
        __m512i p1 = _mm512_permutex2var_epi16(v0, idx_hi, v1);
        uint16_t *dst = v_db + (size_t)jp * 64u;
        _mm512_storeu_si512((void *)dst, p0);
        _mm512_storeu_si512((void *)(dst + 32), p1);
      }
    }
#endif
    for (; jp < LOOPTY_FA_BC2; ++jp) {
      int64_t jj0 = j0 + jp * 2;
      int64_t jj1 = jj0 + 1;
      uint16_t *dst = v_db + (size_t)jp * 64u;
      if (jj0 >= M) {
        memset(dst, 0, 64u * sizeof(uint16_t));
        continue;
      }
      uint16_t const *r0 = v_head + jj0 * D + d0;
      uint16_t const *r1 = (jj1 < M) ? (v_head + jj1 * D + d0) : NULL;
      for (int64_t c = 0; c < dn; ++c) {
        dst[c * 2] = r0[c];
        dst[c * 2 + 1] = r1 ? r1[c] : 0u;
      }
      for (int64_t c = dn; c < 32; ++c) {
        dst[c * 2] = 0u;
        dst[c * 2 + 1] = 0u;
      }
    }
  }
}

/* 8x32 BF16 microkernel for Q K^T with fused alpha = scale * log2(e) multiply. */
static inline void loopty_fa_avx512_qk_8x32(
    int64_t k2,
    uint16_t const *__restrict__ a_panel,
    int64_t lda_u16,
    uint16_t const *__restrict__ b_panel,
    float *__restrict__ c_ptr,
    int64_t ldc,
    float alpha) {
  __m512 c00 = _mm512_setzero_ps(), c01 = _mm512_setzero_ps();
  __m512 c10 = _mm512_setzero_ps(), c11 = _mm512_setzero_ps();
  __m512 c20 = _mm512_setzero_ps(), c21 = _mm512_setzero_ps();
  __m512 c30 = _mm512_setzero_ps(), c31 = _mm512_setzero_ps();
  __m512 c40 = _mm512_setzero_ps(), c41 = _mm512_setzero_ps();
  __m512 c50 = _mm512_setzero_ps(), c51 = _mm512_setzero_ps();
  __m512 c60 = _mm512_setzero_ps(), c61 = _mm512_setzero_ps();
  __m512 c70 = _mm512_setzero_ps(), c71 = _mm512_setzero_ps();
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
    __m512bh b0 = loopty_fa_load_m512bh(bp);
    __m512bh b1 = loopty_fa_load_m512bh(bp + 32);
    bp += 64;
    __m512bh av;
    av = loopty_fa_bcast_bf16pair(a0 + kp * 2);
    c00 = _mm512_dpbf16_ps(c00, av, b0); c01 = _mm512_dpbf16_ps(c01, av, b1);
    av = loopty_fa_bcast_bf16pair(a1 + kp * 2);
    c10 = _mm512_dpbf16_ps(c10, av, b0); c11 = _mm512_dpbf16_ps(c11, av, b1);
    av = loopty_fa_bcast_bf16pair(a2 + kp * 2);
    c20 = _mm512_dpbf16_ps(c20, av, b0); c21 = _mm512_dpbf16_ps(c21, av, b1);
    av = loopty_fa_bcast_bf16pair(a3 + kp * 2);
    c30 = _mm512_dpbf16_ps(c30, av, b0); c31 = _mm512_dpbf16_ps(c31, av, b1);
    av = loopty_fa_bcast_bf16pair(a4 + kp * 2);
    c40 = _mm512_dpbf16_ps(c40, av, b0); c41 = _mm512_dpbf16_ps(c41, av, b1);
    av = loopty_fa_bcast_bf16pair(a5 + kp * 2);
    c50 = _mm512_dpbf16_ps(c50, av, b0); c51 = _mm512_dpbf16_ps(c51, av, b1);
    av = loopty_fa_bcast_bf16pair(a6 + kp * 2);
    c60 = _mm512_dpbf16_ps(c60, av, b0); c61 = _mm512_dpbf16_ps(c61, av, b1);
    av = loopty_fa_bcast_bf16pair(a7 + kp * 2);
    c70 = _mm512_dpbf16_ps(c70, av, b0); c71 = _mm512_dpbf16_ps(c71, av, b1);
  }
  __m512 va = _mm512_set1_ps(alpha);
  _mm512_storeu_ps(c_ptr + 0 * ldc, _mm512_mul_ps(c00, va));
  _mm512_storeu_ps(c_ptr + 0 * ldc + 16, _mm512_mul_ps(c01, va));
  _mm512_storeu_ps(c_ptr + 1 * ldc, _mm512_mul_ps(c10, va));
  _mm512_storeu_ps(c_ptr + 1 * ldc + 16, _mm512_mul_ps(c11, va));
  _mm512_storeu_ps(c_ptr + 2 * ldc, _mm512_mul_ps(c20, va));
  _mm512_storeu_ps(c_ptr + 2 * ldc + 16, _mm512_mul_ps(c21, va));
  _mm512_storeu_ps(c_ptr + 3 * ldc, _mm512_mul_ps(c30, va));
  _mm512_storeu_ps(c_ptr + 3 * ldc + 16, _mm512_mul_ps(c31, va));
  _mm512_storeu_ps(c_ptr + 4 * ldc, _mm512_mul_ps(c40, va));
  _mm512_storeu_ps(c_ptr + 4 * ldc + 16, _mm512_mul_ps(c41, va));
  _mm512_storeu_ps(c_ptr + 5 * ldc, _mm512_mul_ps(c50, va));
  _mm512_storeu_ps(c_ptr + 5 * ldc + 16, _mm512_mul_ps(c51, va));
  _mm512_storeu_ps(c_ptr + 6 * ldc, _mm512_mul_ps(c60, va));
  _mm512_storeu_ps(c_ptr + 6 * ldc + 16, _mm512_mul_ps(c61, va));
  _mm512_storeu_ps(c_ptr + 7 * ldc, _mm512_mul_ps(c70, va));
  _mm512_storeu_ps(c_ptr + 7 * ldc + 16, _mm512_mul_ps(c71, va));
}

static inline void loopty_fa_avx512_qk_tail(
    int64_t mr,
    int64_t k2,
    uint16_t const *__restrict__ a_panel,
    int64_t lda_u16,
    uint16_t const *__restrict__ b_panel,
    float *__restrict__ c_ptr,
    int64_t ldc,
    float alpha) {
  __m512 va = _mm512_set1_ps(alpha);
  for (int64_t r = 0; r < mr; ++r) {
    __m512 c0 = _mm512_setzero_ps();
    __m512 c1 = _mm512_setzero_ps();
    uint16_t const *ar = a_panel + r * lda_u16;
    uint16_t const *bp = b_panel;
    for (int64_t kp = 0; kp < k2; ++kp) {
      __m512bh b0 = loopty_fa_load_m512bh(bp);
      __m512bh b1 = loopty_fa_load_m512bh(bp + 32);
      bp += 64;
      __m512bh av = loopty_fa_bcast_bf16pair(ar + kp * 2);
      c0 = _mm512_dpbf16_ps(c0, av, b0);
      c1 = _mm512_dpbf16_ps(c1, av, b1);
    }
    _mm512_storeu_ps(c_ptr + r * ldc, _mm512_mul_ps(c0, va));
    _mm512_storeu_ps(c_ptr + r * ldc + 16, _mm512_mul_ps(c1, va));
  }
}

/* 8x32 BF16 microkernel for P V with fused per-row online-softmax rescaling. */
static inline void loopty_fa_avx512_pv_8x32(
    int64_t k2,
    uint16_t const *__restrict__ p_panel,
    int64_t ldp_u16,
    uint16_t const *__restrict__ v_panel,
    float *__restrict__ o_ptr,
    int64_t ldo,
    float const *__restrict__ rescale,
    int first_block) {
  __m512 c00, c01, c10, c11, c20, c21, c30, c31;
  __m512 c40, c41, c50, c51, c60, c61, c70, c71;
  if (first_block) {
    c00 = _mm512_setzero_ps(); c01 = _mm512_setzero_ps();
    c10 = _mm512_setzero_ps(); c11 = _mm512_setzero_ps();
    c20 = _mm512_setzero_ps(); c21 = _mm512_setzero_ps();
    c30 = _mm512_setzero_ps(); c31 = _mm512_setzero_ps();
    c40 = _mm512_setzero_ps(); c41 = _mm512_setzero_ps();
    c50 = _mm512_setzero_ps(); c51 = _mm512_setzero_ps();
    c60 = _mm512_setzero_ps(); c61 = _mm512_setzero_ps();
    c70 = _mm512_setzero_ps(); c71 = _mm512_setzero_ps();
  } else {
    __m512 s0 = _mm512_set1_ps(rescale[0]);
    __m512 s1 = _mm512_set1_ps(rescale[1]);
    __m512 s2 = _mm512_set1_ps(rescale[2]);
    __m512 s3 = _mm512_set1_ps(rescale[3]);
    __m512 s4 = _mm512_set1_ps(rescale[4]);
    __m512 s5 = _mm512_set1_ps(rescale[5]);
    __m512 s6 = _mm512_set1_ps(rescale[6]);
    __m512 s7 = _mm512_set1_ps(rescale[7]);
    c00 = _mm512_mul_ps(_mm512_loadu_ps(o_ptr + 0 * ldo), s0);
    c01 = _mm512_mul_ps(_mm512_loadu_ps(o_ptr + 0 * ldo + 16), s0);
    c10 = _mm512_mul_ps(_mm512_loadu_ps(o_ptr + 1 * ldo), s1);
    c11 = _mm512_mul_ps(_mm512_loadu_ps(o_ptr + 1 * ldo + 16), s1);
    c20 = _mm512_mul_ps(_mm512_loadu_ps(o_ptr + 2 * ldo), s2);
    c21 = _mm512_mul_ps(_mm512_loadu_ps(o_ptr + 2 * ldo + 16), s2);
    c30 = _mm512_mul_ps(_mm512_loadu_ps(o_ptr + 3 * ldo), s3);
    c31 = _mm512_mul_ps(_mm512_loadu_ps(o_ptr + 3 * ldo + 16), s3);
    c40 = _mm512_mul_ps(_mm512_loadu_ps(o_ptr + 4 * ldo), s4);
    c41 = _mm512_mul_ps(_mm512_loadu_ps(o_ptr + 4 * ldo + 16), s4);
    c50 = _mm512_mul_ps(_mm512_loadu_ps(o_ptr + 5 * ldo), s5);
    c51 = _mm512_mul_ps(_mm512_loadu_ps(o_ptr + 5 * ldo + 16), s5);
    c60 = _mm512_mul_ps(_mm512_loadu_ps(o_ptr + 6 * ldo), s6);
    c61 = _mm512_mul_ps(_mm512_loadu_ps(o_ptr + 6 * ldo + 16), s6);
    c70 = _mm512_mul_ps(_mm512_loadu_ps(o_ptr + 7 * ldo), s7);
    c71 = _mm512_mul_ps(_mm512_loadu_ps(o_ptr + 7 * ldo + 16), s7);
  }
  uint16_t const *a0 = p_panel + 0 * ldp_u16;
  uint16_t const *a1 = p_panel + 1 * ldp_u16;
  uint16_t const *a2 = p_panel + 2 * ldp_u16;
  uint16_t const *a3 = p_panel + 3 * ldp_u16;
  uint16_t const *a4 = p_panel + 4 * ldp_u16;
  uint16_t const *a5 = p_panel + 5 * ldp_u16;
  uint16_t const *a6 = p_panel + 6 * ldp_u16;
  uint16_t const *a7 = p_panel + 7 * ldp_u16;
  uint16_t const *vp = v_panel;
  for (int64_t jp = 0; jp < k2; ++jp) {
    __m512bh b0 = loopty_fa_load_m512bh(vp);
    __m512bh b1 = loopty_fa_load_m512bh(vp + 32);
    vp += 64;
    __m512bh av;
    av = loopty_fa_bcast_bf16pair(a0 + jp * 2);
    c00 = _mm512_dpbf16_ps(c00, av, b0); c01 = _mm512_dpbf16_ps(c01, av, b1);
    av = loopty_fa_bcast_bf16pair(a1 + jp * 2);
    c10 = _mm512_dpbf16_ps(c10, av, b0); c11 = _mm512_dpbf16_ps(c11, av, b1);
    av = loopty_fa_bcast_bf16pair(a2 + jp * 2);
    c20 = _mm512_dpbf16_ps(c20, av, b0); c21 = _mm512_dpbf16_ps(c21, av, b1);
    av = loopty_fa_bcast_bf16pair(a3 + jp * 2);
    c30 = _mm512_dpbf16_ps(c30, av, b0); c31 = _mm512_dpbf16_ps(c31, av, b1);
    av = loopty_fa_bcast_bf16pair(a4 + jp * 2);
    c40 = _mm512_dpbf16_ps(c40, av, b0); c41 = _mm512_dpbf16_ps(c41, av, b1);
    av = loopty_fa_bcast_bf16pair(a5 + jp * 2);
    c50 = _mm512_dpbf16_ps(c50, av, b0); c51 = _mm512_dpbf16_ps(c51, av, b1);
    av = loopty_fa_bcast_bf16pair(a6 + jp * 2);
    c60 = _mm512_dpbf16_ps(c60, av, b0); c61 = _mm512_dpbf16_ps(c61, av, b1);
    av = loopty_fa_bcast_bf16pair(a7 + jp * 2);
    c70 = _mm512_dpbf16_ps(c70, av, b0); c71 = _mm512_dpbf16_ps(c71, av, b1);
  }
  _mm512_storeu_ps(o_ptr + 0 * ldo, c00); _mm512_storeu_ps(o_ptr + 0 * ldo + 16, c01);
  _mm512_storeu_ps(o_ptr + 1 * ldo, c10); _mm512_storeu_ps(o_ptr + 1 * ldo + 16, c11);
  _mm512_storeu_ps(o_ptr + 2 * ldo, c20); _mm512_storeu_ps(o_ptr + 2 * ldo + 16, c21);
  _mm512_storeu_ps(o_ptr + 3 * ldo, c30); _mm512_storeu_ps(o_ptr + 3 * ldo + 16, c31);
  _mm512_storeu_ps(o_ptr + 4 * ldo, c40); _mm512_storeu_ps(o_ptr + 4 * ldo + 16, c41);
  _mm512_storeu_ps(o_ptr + 5 * ldo, c50); _mm512_storeu_ps(o_ptr + 5 * ldo + 16, c51);
  _mm512_storeu_ps(o_ptr + 6 * ldo, c60); _mm512_storeu_ps(o_ptr + 6 * ldo + 16, c61);
  _mm512_storeu_ps(o_ptr + 7 * ldo, c70); _mm512_storeu_ps(o_ptr + 7 * ldo + 16, c71);
}

static inline void loopty_fa_avx512_pv_tail(
    int64_t mr,
    int64_t k2,
    uint16_t const *__restrict__ p_panel,
    int64_t ldp_u16,
    uint16_t const *__restrict__ v_panel,
    float *__restrict__ o_ptr,
    int64_t ldo,
    float const *__restrict__ rescale,
    int first_block) {
  for (int64_t r = 0; r < mr; ++r) {
    __m512 c0, c1;
    if (first_block) {
      c0 = _mm512_setzero_ps();
      c1 = _mm512_setzero_ps();
    } else {
      __m512 sr = _mm512_set1_ps(rescale[r]);
      c0 = _mm512_mul_ps(_mm512_loadu_ps(o_ptr + r * ldo), sr);
      c1 = _mm512_mul_ps(_mm512_loadu_ps(o_ptr + r * ldo + 16), sr);
    }
    uint16_t const *ar = p_panel + r * ldp_u16;
    uint16_t const *vp = v_panel;
    for (int64_t jp = 0; jp < k2; ++jp) {
      __m512bh b0 = loopty_fa_load_m512bh(vp);
      __m512bh b1 = loopty_fa_load_m512bh(vp + 32);
      vp += 64;
      __m512bh av = loopty_fa_bcast_bf16pair(ar + jp * 2);
      c0 = _mm512_dpbf16_ps(c0, av, b0);
      c1 = _mm512_dpbf16_ps(c1, av, b1);
    }
    _mm512_storeu_ps(o_ptr + r * ldo, c0);
    _mm512_storeu_ps(o_ptr + r * ldo + 16, c1);
  }
}

static inline void loopty_fa_avx512_run_tile(
    int64_t bh,
    int64_t qt,
    int64_t H,
    int64_t H_kv,
    int64_t group,
    int64_t N,
    int64_t M,
    int64_t D,
    int64_t d2,
    int64_t d_even,
    int64_t d_blocks,
    int64_t d_pad32,
    size_t k_blk_u16,
    size_t v_blk_u16,
    size_t k_head_u16,
    size_t v_head_u16,
    float alpha,
    int64_t left_window,
    int64_t right_window,
    uint16_t const *__restrict__ Q_bf16,
    uint16_t const *__restrict__ k_pack_ws,
    uint16_t const *__restrict__ v_pack_ws,
    float *__restrict__ O_f32,
    uint16_t *__restrict__ O_bf16,
    float *__restrict__ o_acc,
    uint16_t *__restrict__ q_pad,
    float *__restrict__ s_tile,
    uint16_t *__restrict__ p_bf16) {
  float m_row[LOOPTY_FA_BR];
  float l_row[LOOPTY_FA_BR];
  float rescale_row[LOOPTY_FA_BR];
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
  if (tile_j_min > tile_j_max) {
    loopty_fa_zero_output_rows(br, D, o_f32_tile, o_bf16_tile);
    return;
  }
  int64_t kb_start = tile_j_min / LOOPTY_FA_BC;
  int64_t kb_end = tile_j_max / LOOPTY_FA_BC + 1;

  uint16_t const *q_head = Q_bf16 + (size_t)bh * (size_t)N * (size_t)D;
  uint16_t const *q_ptr = q_head + (size_t)q0 * (size_t)D;
  int64_t ldq_u16 = D;
  if (D & 1) {
    for (int64_t r = 0; r < br; ++r) {
      memcpy(q_pad + r * d_even, q_ptr + r * D, (size_t)D * sizeof(uint16_t));
      q_pad[r * d_even + D] = 0u;
    }
    q_ptr = q_pad;
    ldq_u16 = d_even;
  }

  uint16_t const *k_head_pk = k_pack_ws + (size_t)bh_kv * k_head_u16;
  uint16_t const *v_head_pk = v_pack_ws + (size_t)bh_kv * v_head_u16;

  for (int64_t r = 0; r < br; ++r) {
    m_row[r] = -INFINITY;
    l_row[r] = 0.0f;
  }

  __m512i ones_i = _mm512_set1_epi16(0x3f80);
  __m512bh v_ones_bh;
  memcpy(&v_ones_bh, &ones_i, sizeof(v_ones_bh));

  for (int64_t kb = kb_start; kb < kb_end; ++kb) {
    int64_t j0 = kb * LOOPTY_FA_BC;
    int64_t bc = (j0 + LOOPTY_FA_BC <= M) ? LOOPTY_FA_BC : (M - j0);
    int64_t bc_max = tile_j_max - j0 + 1;
    int64_t bc_eff = (bc_max < bc) ? bc_max : bc;
    if (bc_eff < 0) bc_eff = 0;
    int64_t bc_pad32 = ((bc_eff + 31) / 32) * 32;
    int64_t bc_pairs = (bc_eff + 1) / 2;
    uint16_t const *k_blk = k_head_pk + (size_t)kb * k_blk_u16;
    uint16_t const *v_blk = v_head_pk + (size_t)kb * v_blk_u16;

    /* Step 1: S = (scale * log2(e)) * (Q_tile @ K_block^T) via vdpbf16ps */
    for (int64_t sub = 0; sub * 32 < bc_eff; ++sub) {
      uint16_t const *k_sub = k_blk + (size_t)sub * (size_t)d2 * 64u;
      int64_t r = 0;
      for (; r + 8 <= br; r += 8) {
        loopty_fa_avx512_qk_8x32(
            d2, q_ptr + r * ldq_u16, ldq_u16, k_sub,
            s_tile + r * LOOPTY_FA_BC + sub * 32, LOOPTY_FA_BC, alpha);
      }
      if (r < br) {
        loopty_fa_avx512_qk_tail(
            br - r, d2, q_ptr + r * ldq_u16, ldq_u16, k_sub,
            s_tile + r * LOOPTY_FA_BC + sub * 32, LOOPTY_FA_BC, alpha);
      }
    }

    /* Step 2: Apply mask ONLY on boundary / tail blocks */
    int left_ok = (left_window < 0) || (j0 >= q_last - left_window);
    int right_ok = (right_window < 0) || (j0 + bc_eff - 1 <= q0 + right_window);
    if (!(left_ok && right_ok)) {
      for (int64_t r = 0; r < br; ++r) {
        int64_t i_glob = q0 + r;
        int64_t j_lo = (left_window < 0) ? 0 : (i_glob - left_window);
        int64_t j_hi = (right_window < 0) ? (M - 1) : (i_glob + right_window);
        int64_t c_lo = j_lo - j0;
        if (c_lo < 0) c_lo = 0;
        if (c_lo > bc_pad32) c_lo = bc_pad32;
        int64_t c_hi = j_hi - j0 + 1;
        if (c_hi < c_lo) c_hi = c_lo;
        if (c_hi > bc_eff) c_hi = bc_eff;
        float *sr = s_tile + r * LOOPTY_FA_BC;
        for (int64_t c = 0; c < c_lo; ++c) sr[c] = -INFINITY;
        for (int64_t c = c_hi; c < bc_pad32; ++c) sr[c] = -INFINITY;
      }
    } else if (bc_eff < bc_pad32) {
      for (int64_t r = 0; r < br; ++r) {
        float *sr = s_tile + r * LOOPTY_FA_BC;
        for (int64_t c = bc_eff; c < bc_pad32; ++c) sr[c] = -INFINITY;
      }
    }

    /* Step 3: Vectorized AVX-512 online softmax + FP32->BF16 P conversion */
    for (int64_t r = 0; r < br; ++r) {
      float const *sr = s_tile + r * LOOPTY_FA_BC;
      uint16_t *pr = p_bf16 + r * LOOPTY_FA_BC;
      __m512 vmax = _mm512_set1_ps(-INFINITY);
      for (int64_t c = 0; c < bc_pad32; c += 16) {
        vmax = _mm512_max_ps(vmax, _mm512_loadu_ps(sr + c));
      }
      float m_blk = _mm512_reduce_max_ps(vmax);
      if (m_blk == -INFINITY) {
        if (bc_pad32 > 0) memset(pr, 0, (size_t)bc_pad32 * sizeof(uint16_t));
        rescale_row[r] = 1.0f;
        continue;
      }
      float m_old = m_row[r];
      float m_new = (m_blk > m_old) ? m_blk : m_old;
      float resc = (m_old == -INFINITY)
          ? 0.0f
          : ((m_new == m_old) ? 1.0f : loopty_fa_exp2f_scalar(m_old - m_new));
      rescale_row[r] = resc;

      __m512 vm = _mm512_set1_ps(m_new);
      __m512 vsum = _mm512_setzero_ps();
      for (int64_t c = 0; c < bc_pad32; c += 32) {
        __m512 p0 = loopty_fa_exp2_avx512(
            _mm512_sub_ps(_mm512_loadu_ps(sr + c), vm));
        __m512 p1 = loopty_fa_exp2_avx512(
            _mm512_sub_ps(_mm512_loadu_ps(sr + c + 16), vm));
        __m512bh bh = _mm512_cvtne2ps_pbh(p1, p0);
        vsum = _mm512_dpbf16_ps(vsum, bh, v_ones_bh);
        __m512i pi;
        memcpy(&pi, &bh, sizeof(pi));
        _mm512_storeu_si512((void *)(pr + c), pi);
      }
      float l_blk = _mm512_reduce_add_ps(vsum);
      l_row[r] = l_row[r] * resc + l_blk;
      m_row[r] = m_new;
    }

    /* Step 4: Fused rescaled O_acc = rescale * O_acc + P_bf16 @ V_packed */
    int first_blk = (kb == kb_start) ? 1 : 0;
    for (int64_t db = 0; db < d_blocks; ++db) {
      uint16_t const *v_db = v_blk + (size_t)db * (size_t)LOOPTY_FA_BC2 * 64u;
      int64_t r = 0;
      for (; r + 8 <= br; r += 8) {
        loopty_fa_avx512_pv_8x32(
            bc_pairs, p_bf16 + r * LOOPTY_FA_BC, LOOPTY_FA_BC, v_db,
            o_acc + r * d_pad32 + db * 32, d_pad32,
            rescale_row + r, first_blk);
      }
      if (r < br) {
        loopty_fa_avx512_pv_tail(
            br - r, bc_pairs, p_bf16 + r * LOOPTY_FA_BC, LOOPTY_FA_BC, v_db,
            o_acc + r * d_pad32 + db * 32, d_pad32,
            rescale_row + r, first_blk);
      }
    }
  }

  /* Step 5: Normalize O_acc by 1 / l_row and write FP32 and/or BF16 output */
  for (int64_t r = 0; r < br; ++r) {
    float inv_l = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
    __m512 vinv = _mm512_set1_ps(inv_l);
    float const *src_o = o_acc + r * d_pad32;
    if (o_f32_tile) {
      float *dst_f = o_f32_tile + r * D;
      int64_t d = 0;
      for (; d + 16 <= D; d += 16) {
        __m512 vo = _mm512_mul_ps(_mm512_loadu_ps(src_o + d), vinv);
        _mm512_storeu_ps(dst_f + d, vo);
      }
      if (d < D) {
        __mmask16 mk = (__mmask16)((1u << (D - d)) - 1u);
        __m512 v = _mm512_mul_ps(_mm512_maskz_loadu_ps(mk, src_o + d), vinv);
        _mm512_mask_storeu_ps(dst_f + d, mk, v);
      }
    }
    if (o_bf16_tile) {
      uint16_t *dst_b = o_bf16_tile + r * D;
      int64_t d = 0;
      for (; d + 32 <= D; d += 32) {
        __m512 lo = _mm512_mul_ps(_mm512_loadu_ps(src_o + d), vinv);
        __m512 hi = _mm512_mul_ps(_mm512_loadu_ps(src_o + d + 16), vinv);
        __m512bh bh = _mm512_cvtne2ps_pbh(hi, lo);
        __m512i pi;
        memcpy(&pi, &bh, sizeof(pi));
        _mm512_storeu_si512((void *)(dst_b + d), pi);
      }
      for (; d < D; ++d) {
        dst_b[d] = loopty_fa_f32_to_bf16_rne(src_o[d] * inv_l);
      }
    }
  }
}
"""
