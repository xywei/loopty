"""ISA-specific C/CUDA/WASM widening integer dot-product helper emitters."""

from __future__ import annotations

from .spec import DotSpec, _assert_obligations_decided


def _default_helper_name(spec: DotSpec) -> str:
    isa_tag = spec.isa.replace("x86_", "")
    if spec.packed_nibble:
        kind = "q4_i8" if spec.nibble_bias == -8 else "u4_i8"
    elif spec.rhs_range[0] >= 0 and spec.rhs_range[1] <= 127:
        kind = "i8_u7"
    else:
        kind = "i8_i8"
    return f"loopty_{isa_tag}_dot_{kind}_{spec.block_len}"


def _emit_wasm_simd128(spec: DotSpec, fn_name: str) -> str:
    b = spec.block_len
    if spec.packed_nibble:
        half = b // 2
        if b == 32 and spec.nibble_bias == -8:
            return f"""\
static inline int32_t {fn_name}(
    uint8_t const *__restrict__ wq, int8_t const *__restrict__ xq) {{
  v128_t mask = wasm_i8x16_splat(0x0f);
  v128_t eight = wasm_i8x16_splat(8);
  v128_t wb = wasm_v128_load(wq);
  v128_t wl = wasm_i8x16_sub(wasm_v128_and(wb, mask), eight);
  v128_t wh = wasm_i8x16_sub(wasm_u8x16_shr(wb, 4), eight);
  v128_t d0 = wasm_i32x4_dot_i16x8(
      wasm_i16x8_extend_low_i8x16(wl), wasm_i16x8_load8x8(xq));
  v128_t d1 = wasm_i32x4_dot_i16x8(
      wasm_i16x8_extend_high_i8x16(wl), wasm_i16x8_load8x8(xq + 8));
  v128_t d2 = wasm_i32x4_dot_i16x8(
      wasm_i16x8_extend_low_i8x16(wh), wasm_i16x8_load8x8(xq + 16));
  v128_t d3 = wasm_i32x4_dot_i16x8(
      wasm_i16x8_extend_high_i8x16(wh), wasm_i16x8_load8x8(xq + 24));
  v128_t s = wasm_i32x4_add(wasm_i32x4_add(d0, d1), wasm_i32x4_add(d2, d3));
  v128_t s2 = wasm_i32x4_add(s, wasm_i32x4_shuffle(s, s, 2, 3, 0, 1));
  return wasm_i32x4_extract_lane(s2, 0) + wasm_i32x4_extract_lane(s2, 1);
}}"""
        if b == 32 and spec.nibble_bias == 0:
            return f"""\
static inline int32_t {fn_name}(
    uint8_t const *__restrict__ wq, int8_t const *__restrict__ xq) {{
  v128_t mask = wasm_i8x16_splat(0x0f);
  v128_t wb = wasm_v128_load(wq);
  v128_t wl = wasm_v128_and(wb, mask);
  v128_t wh = wasm_u8x16_shr(wb, 4);
  v128_t d0 = wasm_i32x4_dot_i16x8(
      wasm_i16x8_extend_low_u8x16(wl), wasm_i16x8_load8x8(xq));
  v128_t d1 = wasm_i32x4_dot_i16x8(
      wasm_i16x8_extend_high_u8x16(wl), wasm_i16x8_load8x8(xq + 8));
  v128_t d2 = wasm_i32x4_dot_i16x8(
      wasm_i16x8_extend_low_u8x16(wh), wasm_i16x8_load8x8(xq + 16));
  v128_t d3 = wasm_i32x4_dot_i16x8(
      wasm_i16x8_extend_high_u8x16(wh), wasm_i16x8_load8x8(xq + 24));
  v128_t s = wasm_i32x4_add(wasm_i32x4_add(d0, d1), wasm_i32x4_add(d2, d3));
  v128_t s2 = wasm_i32x4_add(s, wasm_i32x4_shuffle(s, s, 2, 3, 0, 1));
  return wasm_i32x4_extract_lane(s2, 0) + wasm_i32x4_extract_lane(s2, 1);
}}"""
        if b == 64 and spec.nibble_bias == 0:
            return f"""\
static inline int32_t {fn_name}(
    uint8_t const *__restrict__ wq, int8_t const *__restrict__ xq) {{
  v128_t mask = wasm_i8x16_splat(0x0f);
  v128_t wa = wasm_v128_load(wq);
  v128_t wb = wasm_v128_load(wq + 16);
  v128_t wal = wasm_v128_and(wa, mask);
  v128_t wah = wasm_u8x16_shr(wa, 4);
  v128_t wbl = wasm_v128_and(wb, mask);
  v128_t wbh = wasm_u8x16_shr(wb, 4);
  v128_t d0 = wasm_i32x4_add(
      wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_u8x16(wal), wasm_i16x8_load8x8(xq)),
      wasm_i32x4_dot_i16x8(
          wasm_i16x8_extend_high_u8x16(wal), wasm_i16x8_load8x8(xq + 8)));
  v128_t d1 = wasm_i32x4_add(
      wasm_i32x4_dot_i16x8(
          wasm_i16x8_extend_low_u8x16(wbl), wasm_i16x8_load8x8(xq + 16)),
      wasm_i32x4_dot_i16x8(
          wasm_i16x8_extend_high_u8x16(wbl), wasm_i16x8_load8x8(xq + 24)));
  v128_t d2 = wasm_i32x4_add(
      wasm_i32x4_dot_i16x8(
          wasm_i16x8_extend_low_u8x16(wah), wasm_i16x8_load8x8(xq + 32)),
      wasm_i32x4_dot_i16x8(
          wasm_i16x8_extend_high_u8x16(wah), wasm_i16x8_load8x8(xq + 40)));
  v128_t d3 = wasm_i32x4_add(
      wasm_i32x4_dot_i16x8(
          wasm_i16x8_extend_low_u8x16(wbh), wasm_i16x8_load8x8(xq + 48)),
      wasm_i32x4_dot_i16x8(
          wasm_i16x8_extend_high_u8x16(wbh), wasm_i16x8_load8x8(xq + 56)));
  v128_t s = wasm_i32x4_add(wasm_i32x4_add(d0, d1), wasm_i32x4_add(d2, d3));
  v128_t s2 = wasm_i32x4_add(s, wasm_i32x4_shuffle(s, s, 2, 3, 0, 1));
  return wasm_i32x4_extract_lane(s2, 0) + wasm_i32x4_extract_lane(s2, 1);
}}"""
        ext_lo = (
            "wasm_i16x8_extend_low_i8x16"
            if spec.nibble_bias < 0
            else "wasm_i16x8_extend_low_u8x16"
        )
        ext_hi = (
            "wasm_i16x8_extend_high_i8x16"
            if spec.nibble_bias < 0
            else "wasm_i16x8_extend_high_u8x16"
        )
        bias_op = (
            f"v128_t bias = wasm_i8x16_splat({-spec.nibble_bias});\n"
            if spec.nibble_bias < 0
            else ""
        )
        sub_l = (
            "wasm_i8x16_sub(wasm_v128_and(wb, mask), bias)"
            if spec.nibble_bias < 0
            else "wasm_v128_and(wb, mask)"
        )
        sub_h = (
            "wasm_i8x16_sub(wasm_u8x16_shr(wb, 4), bias)"
            if spec.nibble_bias < 0
            else "wasm_u8x16_shr(wb, 4)"
        )
        return f"""\
static inline int32_t {fn_name}(
    uint8_t const *__restrict__ wq, int8_t const *__restrict__ xq) {{
  v128_t mask = wasm_i8x16_splat(0x0f);
  {bias_op}v128_t acc = wasm_i32x4_splat(0);
  int32_t k = 0;
  for (; k + 16 <= {half}; k += 16) {{
    v128_t wb = wasm_v128_load(wq + k);
    v128_t wl = {sub_l};
    v128_t wh = {sub_h};
    acc = wasm_i32x4_add(
        acc, wasm_i32x4_dot_i16x8({ext_lo}(wl), wasm_i16x8_load8x8(xq + k)));
    acc = wasm_i32x4_add(
        acc, wasm_i32x4_dot_i16x8({ext_hi}(wl), wasm_i16x8_load8x8(xq + k + 8)));
    acc = wasm_i32x4_add(
        acc, wasm_i32x4_dot_i16x8({ext_lo}(wh), wasm_i16x8_load8x8(xq + {half} + k)));
    acc = wasm_i32x4_add(
        acc,
        wasm_i32x4_dot_i16x8({ext_hi}(wh), wasm_i16x8_load8x8(xq + {half} + k + 8)));
  }}
  v128_t s2 = wasm_i32x4_add(acc, wasm_i32x4_shuffle(acc, acc, 2, 3, 0, 1));
  int32_t total = wasm_i32x4_extract_lane(s2, 0) + wasm_i32x4_extract_lane(s2, 1);
  for (; k < {half}; ++k) {{
    int32_t lo = (int32_t)(wq[k] & 0x0f) + ({spec.nibble_bias});
    int32_t hi = (int32_t)(wq[k] >> 4) + ({spec.nibble_bias});
    total += lo * (int32_t)xq[k] + hi * (int32_t)xq[{half} + k];
  }}
  return total;
}}"""

    # Direct int8 x int8 (or int8 x u8)
    rhs_u8 = spec.rhs_range[0] >= 0 and spec.rhs_range[1] > 127
    rhs_ctype = "uint8_t" if rhs_u8 else "int8_t"
    rhs_load = "wasm_u16x8_load8x8" if rhs_u8 else "wasm_i16x8_load8x8"
    if b == 32 and not rhs_u8:
        return f"""\
static inline int32_t {fn_name}(
    int8_t const *__restrict__ a, int8_t const *__restrict__ b) {{
  v128_t d0 = wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(a), wasm_i16x8_load8x8(b));
  v128_t d1 = wasm_i32x4_dot_i16x8(
      wasm_i16x8_load8x8(a + 8), wasm_i16x8_load8x8(b + 8));
  v128_t d2 = wasm_i32x4_dot_i16x8(
      wasm_i16x8_load8x8(a + 16), wasm_i16x8_load8x8(b + 16));
  v128_t d3 = wasm_i32x4_dot_i16x8(
      wasm_i16x8_load8x8(a + 24), wasm_i16x8_load8x8(b + 24));
  v128_t s = wasm_i32x4_add(wasm_i32x4_add(d0, d1), wasm_i32x4_add(d2, d3));
  v128_t s2 = wasm_i32x4_add(s, wasm_i32x4_shuffle(s, s, 2, 3, 0, 1));
  return wasm_i32x4_extract_lane(s2, 0) + wasm_i32x4_extract_lane(s2, 1);
}}"""
    return f"""\
static inline int32_t {fn_name}(
    int8_t const *__restrict__ a, {rhs_ctype} const *__restrict__ b) {{
  v128_t acc = wasm_i32x4_splat(0);
  int32_t k = 0;
  for (; k + 8 <= {b}; k += 8) {{
    acc = wasm_i32x4_add(
        acc, wasm_i32x4_dot_i16x8(wasm_i16x8_load8x8(a + k), {rhs_load}(b + k)));
  }}
  v128_t s2 = wasm_i32x4_add(acc, wasm_i32x4_shuffle(acc, acc, 2, 3, 0, 1));
  int32_t total = wasm_i32x4_extract_lane(s2, 0) + wasm_i32x4_extract_lane(s2, 1);
  for (; k < {b}; ++k) {{
    total += (int32_t)a[k] * (int32_t)b[k];
  }}
  return total;
}}"""


def _emit_wasm_relaxed_simd(spec: DotSpec, fn_name: str) -> str:
    b = spec.block_len
    mode = spec.effective_relaxed_mode()
    if spec.packed_nibble:
        half = b // 2
        if b == 32 and mode == "i16x8":
            return f"""\
static inline int32_t {fn_name}(
    uint8_t const *__restrict__ wq, int8_t const *__restrict__ xq) {{
  v128_t mask = wasm_i8x16_splat(0x0f);
  v128_t wb = wasm_v128_load(wq);
  v128_t p0 = wasm_i16x8_relaxed_dot_i8x16_i7x16(
      wasm_v128_load(xq), wasm_v128_and(wb, mask));
  v128_t p1 = wasm_i16x8_relaxed_dot_i8x16_i7x16(
      wasm_v128_load(xq + 16), wasm_u8x16_shr(wb, 4));
  v128_t s = wasm_i32x4_extadd_pairwise_i16x8(wasm_i16x8_add(p0, p1));
  v128_t s2 = wasm_i32x4_add(s, wasm_i32x4_shuffle(s, s, 2, 3, 0, 1));
  return wasm_i32x4_extract_lane(s2, 0) + wasm_i32x4_extract_lane(s2, 1);
}}"""
        if b == 32 and mode == "i32x4":
            return f"""\
static inline int32_t {fn_name}(
    uint8_t const *__restrict__ wq, int8_t const *__restrict__ xq) {{
  v128_t mask = wasm_i8x16_splat(0x0f);
  v128_t zero = wasm_i32x4_splat(0);
  v128_t wb = wasm_v128_load(wq);
  v128_t s = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(
      wasm_v128_load(xq + 16),
      wasm_u8x16_shr(wb, 4),
      wasm_i32x4_relaxed_dot_i8x16_i7x16_add(
          wasm_v128_load(xq), wasm_v128_and(wb, mask), zero));
  v128_t s2 = wasm_i32x4_add(s, wasm_i32x4_shuffle(s, s, 2, 3, 0, 1));
  return wasm_i32x4_extract_lane(s2, 0) + wasm_i32x4_extract_lane(s2, 1);
}}"""
        if b == 64 and mode == "i32x4":
            return f"""\
static inline int32_t {fn_name}(
    uint8_t const *__restrict__ wq, int8_t const *__restrict__ xq) {{
  v128_t mask = wasm_i8x16_splat(0x0f);
  v128_t zero = wasm_i32x4_splat(0);
  v128_t wa = wasm_v128_load(wq);
  v128_t wb = wasm_v128_load(wq + 16);
  v128_t s = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(
      wasm_v128_load(xq), wasm_v128_and(wa, mask), zero);
  s = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(
      wasm_v128_load(xq + 16), wasm_v128_and(wb, mask), s);
  s = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(
      wasm_v128_load(xq + 32), wasm_u8x16_shr(wa, 4), s);
  s = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(
      wasm_v128_load(xq + 48), wasm_u8x16_shr(wb, 4), s);
  v128_t s2 = wasm_i32x4_add(s, wasm_i32x4_shuffle(s, s, 2, 3, 0, 1));
  return wasm_i32x4_extract_lane(s2, 0) + wasm_i32x4_extract_lane(s2, 1);
}}"""
        return f"""\
static inline int32_t {fn_name}(
    uint8_t const *__restrict__ wq, int8_t const *__restrict__ xq) {{
  v128_t mask = wasm_i8x16_splat(0x0f);
  v128_t acc = wasm_i32x4_splat(0);
  int32_t k = 0;
  for (; k + 16 <= {half}; k += 16) {{
    v128_t wb = wasm_v128_load(wq + k);
    acc = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(
        wasm_v128_load(xq + k), wasm_v128_and(wb, mask), acc);
    acc = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(
        wasm_v128_load(xq + {half} + k), wasm_u8x16_shr(wb, 4), acc);
  }}
  v128_t s2 = wasm_i32x4_add(acc, wasm_i32x4_shuffle(acc, acc, 2, 3, 0, 1));
  int32_t total = wasm_i32x4_extract_lane(s2, 0) + wasm_i32x4_extract_lane(s2, 1);
  for (; k < {half}; ++k) {{
    total += (int32_t)(wq[k] & 0x0f) * (int32_t)xq[k]
           + (int32_t)(wq[k] >> 4) * (int32_t)xq[{half} + k];
  }}
  return total;
}}"""

    # Direct int8 x u7
    if mode == "i16x8":
        return f"""\
static inline int32_t {fn_name}(
    int8_t const *__restrict__ a, uint8_t const *__restrict__ b) {{
  v128_t acc = wasm_i32x4_splat(0);
  int32_t k = 0;
  for (; k + 16 <= {b}; k += 16) {{
    v128_t p = wasm_i16x8_relaxed_dot_i8x16_i7x16(
        wasm_v128_load(a + k), wasm_v128_load(b + k));
    acc = wasm_i32x4_add(acc, wasm_i32x4_extadd_pairwise_i16x8(p));
  }}
  v128_t s2 = wasm_i32x4_add(acc, wasm_i32x4_shuffle(acc, acc, 2, 3, 0, 1));
  int32_t total = wasm_i32x4_extract_lane(s2, 0) + wasm_i32x4_extract_lane(s2, 1);
  for (; k < {b}; ++k) {{
    total += (int32_t)a[k] * (int32_t)b[k];
  }}
  return total;
}}"""
    return f"""\
static inline int32_t {fn_name}(
    int8_t const *__restrict__ a, uint8_t const *__restrict__ b) {{
  v128_t acc = wasm_i32x4_splat(0);
  int32_t k = 0;
  for (; k + 16 <= {b}; k += 16) {{
    acc = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(
        wasm_v128_load(a + k), wasm_v128_load(b + k), acc);
  }}
  v128_t s2 = wasm_i32x4_add(acc, wasm_i32x4_shuffle(acc, acc, 2, 3, 0, 1));
  int32_t total = wasm_i32x4_extract_lane(s2, 0) + wasm_i32x4_extract_lane(s2, 1);
  for (; k < {b}; ++k) {{
    total += (int32_t)a[k] * (int32_t)b[k];
  }}
  return total;
}}"""


_AVX2_HSUM_HELPER = """\
static inline int32_t loopty_avx2_hsum_epi32(__m256i v) {
  __m128i lo = _mm256_castsi256_si128(v);
  __m128i hi = _mm256_extracti128_si256(v, 1);
  __m128i s = _mm_add_epi32(lo, hi);
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
  return _mm_cvtsi128_si32(s);
}"""


def _emit_x86_avx2(spec: DotSpec, fn_name: str) -> str:
    b = spec.block_len
    if spec.packed_nibble:
        half = b // 2
        if spec.nibble_bias == 0:
            return f"""\
{_AVX2_HSUM_HELPER}
static inline int32_t {fn_name}(
    uint8_t const *__restrict__ wq, int8_t const *__restrict__ xq) {{
  __m128i mask = _mm_set1_epi8(0x0f);
  __m256i ones = _mm256_set1_epi16(1);
  __m256i acc = _mm256_setzero_si256();
  int32_t k = 0;
  for (; k + 16 <= {half}; k += 16) {{
    __m128i wb = _mm_loadu_si128((__m128i const *)(wq + k));
    __m128i wl = _mm_and_si128(wb, mask);
    __m128i wh = _mm_and_si128(_mm_srli_epi16(wb, 4), mask);
    __m256i w32 = _mm256_inserti128_si256(_mm256_castsi128_si256(wl), wh, 1);
    __m128i xl = _mm_loadu_si128((__m128i const *)(xq + k));
    __m128i xh = _mm_loadu_si128((__m128i const *)(xq + {half} + k));
    __m256i x32 = _mm256_inserti128_si256(_mm256_castsi128_si256(xl), xh, 1);
    __m256i p16 = _mm256_maddubs_epi16(w32, x32);
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones));
  }}
  int32_t total = loopty_avx2_hsum_epi32(acc);
  for (; k < {half}; ++k) {{
    total += (int32_t)(wq[k] & 0x0f) * (int32_t)xq[k]
           + (int32_t)(wq[k] >> 4) * (int32_t)xq[{half} + k];
  }}
  return total;
}}"""
        return f"""\
{_AVX2_HSUM_HELPER}
static inline int32_t {fn_name}(
    uint8_t const *__restrict__ wq, int8_t const *__restrict__ xq) {{
  __m128i mask = _mm_set1_epi8(0x0f);
  __m128i bias = _mm_set1_epi8({-spec.nibble_bias});
  __m256i acc = _mm256_setzero_si256();
  int32_t k = 0;
  for (; k + 16 <= {half}; k += 16) {{
    __m128i wb = _mm_loadu_si128((__m128i const *)(wq + k));
    __m128i wl = _mm_sub_epi8(_mm_and_si128(wb, mask), bias);
    __m128i wh = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(wb, 4), mask), bias);
    __m256i wl16 = _mm256_cvtepi8_epi16(wl);
    __m256i xl16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((__m128i const *)(xq + k)));
    __m256i wh16 = _mm256_cvtepi8_epi16(wh);
    __m256i xh16 = _mm256_cvtepi8_epi16(
        _mm_loadu_si128((__m128i const *)(xq + {half} + k)));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(wl16, xl16));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(wh16, xh16));
  }}
  int32_t total = loopty_avx2_hsum_epi32(acc);
  for (; k < {half}; ++k) {{
    int32_t lo = (int32_t)(wq[k] & 0x0f) + ({spec.nibble_bias});
    int32_t hi = (int32_t)(wq[k] >> 4) + ({spec.nibble_bias});
    total += lo * (int32_t)xq[k] + hi * (int32_t)xq[{half} + k];
  }}
  return total;
}}"""

    # Direct dot: unsigned rhs -> _mm256_maddubs_epi16 + _mm256_madd_epi16;
    # signed rhs -> _mm256_cvtepi8_epi16 + _mm256_madd_epi16.
    if spec.rhs_range[0] >= 0:
        return f"""\
{_AVX2_HSUM_HELPER}
static inline int32_t {fn_name}(
    int8_t const *__restrict__ a, uint8_t const *__restrict__ b) {{
  __m256i ones = _mm256_set1_epi16(1);
  __m256i acc = _mm256_setzero_si256();
  int32_t k = 0;
  for (; k + 32 <= {b}; k += 32) {{
    __m256i av = _mm256_loadu_si256((__m256i const *)(a + k));
    __m256i bv = _mm256_loadu_si256((__m256i const *)(b + k));
    __m256i p16 = _mm256_maddubs_epi16(bv, av);
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones));
  }}
  int32_t total = loopty_avx2_hsum_epi32(acc);
  for (; k < {b}; ++k) {{
    total += (int32_t)a[k] * (int32_t)b[k];
  }}
  return total;
}}"""
    return f"""\
{_AVX2_HSUM_HELPER}
static inline int32_t {fn_name}(
    int8_t const *__restrict__ a, int8_t const *__restrict__ b) {{
  __m256i acc = _mm256_setzero_si256();
  int32_t k = 0;
  for (; k + 16 <= {b}; k += 16) {{
    __m256i av = _mm256_cvtepi8_epi16(_mm_loadu_si128((__m128i const *)(a + k)));
    __m256i bv = _mm256_cvtepi8_epi16(_mm_loadu_si128((__m128i const *)(b + k)));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(av, bv));
  }}
  int32_t total = loopty_avx2_hsum_epi32(acc);
  for (; k < {b}; ++k) {{
    total += (int32_t)a[k] * (int32_t)b[k];
  }}
  return total;
}}"""


def _emit_x86_avx_vnni(spec: DotSpec, fn_name: str) -> str:
    b = spec.block_len
    if spec.packed_nibble:
        half = b // 2
        return f"""\
{_AVX2_HSUM_HELPER}
static inline int32_t {fn_name}(
    uint8_t const *__restrict__ wq, int8_t const *__restrict__ xq) {{
  __m128i mask = _mm_set1_epi8(0x0f);
  __m256i acc = _mm256_setzero_si256();
#if !defined(__AVXVNNI__) && !defined(__AVX512VNNI__)
  __m256i ones = _mm256_set1_epi16(1);
#endif
  int32_t k = 0;
  for (; k + 16 <= {half}; k += 16) {{
    __m128i wb = _mm_loadu_si128((__m128i const *)(wq + k));
    __m128i wl = _mm_and_si128(wb, mask);
    __m128i wh = _mm_and_si128(_mm_srli_epi16(wb, 4), mask);
    __m256i w32 = _mm256_inserti128_si256(_mm256_castsi128_si256(wl), wh, 1);
    __m128i xl = _mm_loadu_si128((__m128i const *)(xq + k));
    __m128i xh = _mm_loadu_si128((__m128i const *)(xq + {half} + k));
    __m256i x32 = _mm256_inserti128_si256(_mm256_castsi128_si256(xl), xh, 1);
#if defined(__AVXVNNI__) || defined(__AVX512VNNI__)
    acc = _mm256_dpbusd_epi32(acc, w32, x32);
#else
    __m256i p16 = _mm256_maddubs_epi16(w32, x32);
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones));
#endif
  }}
  int32_t total = loopty_avx2_hsum_epi32(acc);
  for (; k < {half}; ++k) {{
    total += (int32_t)(wq[k] & 0x0f) * (int32_t)xq[k]
           + (int32_t)(wq[k] >> 4) * (int32_t)xq[{half} + k];
  }}
  return total;
}}"""
    return f"""\
{_AVX2_HSUM_HELPER}
static inline int32_t {fn_name}(
    int8_t const *__restrict__ a, uint8_t const *__restrict__ b) {{
  __m256i acc = _mm256_setzero_si256();
#if !defined(__AVXVNNI__) && !defined(__AVX512VNNI__)
  __m256i ones = _mm256_set1_epi16(1);
#endif
  int32_t k = 0;
  for (; k + 32 <= {b}; k += 32) {{
    __m256i av = _mm256_loadu_si256((__m256i const *)(a + k));
    __m256i bv = _mm256_loadu_si256((__m256i const *)(b + k));
#if defined(__AVXVNNI__) || defined(__AVX512VNNI__)
    acc = _mm256_dpbusd_epi32(acc, bv, av);
#else
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(bv, av), ones));
#endif
  }}
  int32_t total = loopty_avx2_hsum_epi32(acc);
  for (; k < {b}; ++k) {{
    total += (int32_t)a[k] * (int32_t)b[k];
  }}
  return total;
}}"""


def _emit_x86_avx512_vnni(spec: DotSpec, fn_name: str) -> str:
    b = spec.block_len
    if spec.packed_nibble:
        half = b // 2
        return f"""\
{_AVX2_HSUM_HELPER}
static inline int32_t {fn_name}(
    uint8_t const *__restrict__ wq, int8_t const *__restrict__ xq) {{
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
  __m256i mask = _mm256_set1_epi8(0x0f);
  __m512i acc = _mm512_setzero_si512();
  int32_t k = 0;
  for (; k + 32 <= {half}; k += 32) {{
    __m256i wb = _mm256_loadu_si256((__m256i const *)(wq + k));
    __m256i wl = _mm256_and_si256(wb, mask);
    __m256i wh = _mm256_and_si256(_mm256_srli_epi16(wb, 4), mask);
    __m512i w64 = _mm512_inserti64x4(_mm512_castsi256_si512(wl), wh, 1);
    __m256i xl = _mm256_loadu_si256((__m256i const *)(xq + k));
    __m256i xh = _mm256_loadu_si256((__m256i const *)(xq + {half} + k));
    __m512i x64 = _mm512_inserti64x4(_mm512_castsi256_si512(xl), xh, 1);
    acc = _mm512_dpbusd_epi32(acc, w64, x64);
  }}
  int32_t total = _mm512_reduce_add_epi32(acc);
  for (; k < {half}; ++k) {{
    total += (int32_t)(wq[k] & 0x0f) * (int32_t)xq[k]
           + (int32_t)(wq[k] >> 4) * (int32_t)xq[{half} + k];
  }}
  return total;
#else
  __m128i mask = _mm_set1_epi8(0x0f);
  __m256i ones = _mm256_set1_epi16(1);
  __m256i acc = _mm256_setzero_si256();
  int32_t k = 0;
  for (; k + 16 <= {half}; k += 16) {{
    __m128i wb = _mm_loadu_si128((__m128i const *)(wq + k));
    __m128i wl = _mm_and_si128(wb, mask);
    __m128i wh = _mm_and_si128(_mm_srli_epi16(wb, 4), mask);
    __m256i w32 = _mm256_inserti128_si256(_mm256_castsi128_si256(wl), wh, 1);
    __m128i xl = _mm_loadu_si128((__m128i const *)(xq + k));
    __m128i xh = _mm_loadu_si128((__m128i const *)(xq + {half} + k));
    __m256i x32 = _mm256_inserti128_si256(_mm256_castsi128_si256(xl), xh, 1);
    __m256i p16 = _mm256_maddubs_epi16(w32, x32);
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones));
  }}
  int32_t total = loopty_avx2_hsum_epi32(acc);
  for (; k < {half}; ++k) {{
    total += (int32_t)(wq[k] & 0x0f) * (int32_t)xq[k]
           + (int32_t)(wq[k] >> 4) * (int32_t)xq[{half} + k];
  }}
  return total;
#endif
}}"""
    return f"""\
{_AVX2_HSUM_HELPER}
static inline int32_t {fn_name}(
    int8_t const *__restrict__ a, uint8_t const *__restrict__ b) {{
#if defined(__AVX512VNNI__)
  __m512i acc = _mm512_setzero_si512();
  int32_t k = 0;
  for (; k + 64 <= {b}; k += 64) {{
    __m512i av = _mm512_loadu_si512((__m512i const *)(a + k));
    __m512i bv = _mm512_loadu_si512((__m512i const *)(b + k));
    acc = _mm512_dpbusd_epi32(acc, bv, av);
  }}
  int32_t total = _mm512_reduce_add_epi32(acc);
  for (; k < {b}; ++k) {{
    total += (int32_t)a[k] * (int32_t)b[k];
  }}
  return total;
#else
  __m256i ones = _mm256_set1_epi16(1);
  __m256i acc = _mm256_setzero_si256();
  int32_t k = 0;
  for (; k + 32 <= {b}; k += 32) {{
    __m256i av = _mm256_loadu_si256((__m256i const *)(a + k));
    __m256i bv = _mm256_loadu_si256((__m256i const *)(b + k));
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(bv, av), ones));
  }}
  int32_t total = loopty_avx2_hsum_epi32(acc);
  for (; k < {b}; ++k) {{
    total += (int32_t)a[k] * (int32_t)b[k];
  }}
  return total;
#endif
}}"""


def _emit_arm_neon(spec: DotSpec, fn_name: str) -> str:
    b = spec.block_len
    if spec.packed_nibble:
        half = b // 2
        bias_decl = (
            f"  int8x16_t bias = vdupq_n_s8({-spec.nibble_bias});\n"
            if spec.nibble_bias < 0
            else ""
        )
        wl_expr = (
            "vsubq_s8(vreinterpretq_s8_u8(vandq_u8(wb, mask)), bias)"
            if spec.nibble_bias < 0
            else "vreinterpretq_s8_u8(vandq_u8(wb, mask))"
        )
        wh_expr = (
            "vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(wb, 4)), bias)"
            if spec.nibble_bias < 0
            else "vreinterpretq_s8_u8(vshrq_n_u8(wb, 4))"
        )
        return f"""\
static inline int32_t {fn_name}(
    uint8_t const *__restrict__ wq, int8_t const *__restrict__ xq) {{
  uint8x16_t mask = vdupq_n_u8(0x0f);
{bias_decl}  int32x4_t acc = vdupq_n_s32(0);
  int32_t k = 0;
  for (; k + 16 <= {half}; k += 16) {{
    uint8x16_t wb = vld1q_u8(wq + k);
    int8x16_t wl = {wl_expr};
    int8x16_t wh = {wh_expr};
    int8x16_t xl = vld1q_s8(xq + k);
    int8x16_t xh = vld1q_s8(xq + {half} + k);
#if defined(__ARM_FEATURE_DOTPROD)
    acc = vdotq_s32(acc, wl, xl);
    acc = vdotq_s32(acc, wh, xh);
#else
    acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(wl), vget_low_s8(xl)));
    acc = vpadalq_s16(acc, vmull_s8(vget_high_s8(wl), vget_high_s8(xl)));
    acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(wh), vget_low_s8(xh)));
    acc = vpadalq_s16(acc, vmull_s8(vget_high_s8(wh), vget_high_s8(xh)));
#endif
  }}
  int32_t total = vaddvq_s32(acc);
  for (; k < {half}; ++k) {{
    int32_t lo = (int32_t)(wq[k] & 0x0f) + ({spec.nibble_bias});
    int32_t hi = (int32_t)(wq[k] >> 4) + ({spec.nibble_bias});
    total += lo * (int32_t)xq[k] + hi * (int32_t)xq[{half} + k];
  }}
  return total;
}}"""

    both_unsigned = spec.lhs_range[0] >= 0 and spec.rhs_range[0] >= 0
    if both_unsigned:
        return f"""\
static inline uint32_t {fn_name}(
    uint8_t const *__restrict__ a, uint8_t const *__restrict__ b) {{
  uint32x4_t acc = vdupq_n_u32(0);
  int32_t k = 0;
  for (; k + 16 <= {b}; k += 16) {{
    uint8x16_t av = vld1q_u8(a + k);
    uint8x16_t bv = vld1q_u8(b + k);
#if defined(__ARM_FEATURE_DOTPROD)
    acc = vdotq_u32(acc, av, bv);
#else
    acc = vpadalq_u16(acc, vmull_u8(vget_low_u8(av), vget_low_u8(bv)));
    acc = vpadalq_u16(acc, vmull_u8(vget_high_u8(av), vget_high_u8(bv)));
#endif
  }}
  uint32_t total = vaddvq_u32(acc);
  for (; k < {b}; ++k) {{
    total += (uint32_t)a[k] * (uint32_t)b[k];
  }}
  return total;
}}"""
    return f"""\
static inline int32_t {fn_name}(
    int8_t const *__restrict__ a, int8_t const *__restrict__ b) {{
  int32x4_t acc = vdupq_n_s32(0);
  int32_t k = 0;
  for (; k + 16 <= {b}; k += 16) {{
    int8x16_t av = vld1q_s8(a + k);
    int8x16_t bv = vld1q_s8(b + k);
#if defined(__ARM_FEATURE_DOTPROD)
    acc = vdotq_s32(acc, av, bv);
#else
    acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(av), vget_low_s8(bv)));
    acc = vpadalq_s16(acc, vmull_s8(vget_high_s8(av), vget_high_s8(bv)));
#endif
  }}
  int32_t total = vaddvq_s32(acc);
  for (; k < {b}; ++k) {{
    total += (int32_t)a[k] * (int32_t)b[k];
  }}
  return total;
}}"""


def _emit_cuda_dp4a(spec: DotSpec, fn_name: str) -> str:
    b = spec.block_len
    if spec.packed_nibble:
        half = b // 2
        sub_bias = (
            "    lo4 = (int32_t)((uint32_t)lo4 - 0x08080808u);\n"
            "    hi4 = (int32_t)((uint32_t)hi4 - 0x08080808u);\n"
            if spec.nibble_bias == -8
            else ""
        )
        return f"""\
__device__ __forceinline__ int32_t {fn_name}(
    uint8_t const *__restrict__ wq, int8_t const *__restrict__ xq) {{
  int32_t acc = 0;
  int32_t k = 0;
  for (; k + 4 <= {half}; k += 4) {{
    uint32_t w4;
    int32_t xl4, xh4;
    memcpy(&w4, wq + k, 4);
    memcpy(&xl4, xq + k, 4);
    memcpy(&xh4, xq + {half} + k, 4);
    int32_t lo4 = (int32_t)(w4 & 0x0f0f0f0fu);
    int32_t hi4 = (int32_t)((w4 >> 4) & 0x0f0f0f0fu);
{sub_bias}    acc = __dp4a(lo4, xl4, acc);
    acc = __dp4a(hi4, xh4, acc);
  }}
  for (; k < {half}; ++k) {{
    int32_t lo = (int32_t)(wq[k] & 0x0f) + ({spec.nibble_bias});
    int32_t hi = (int32_t)(wq[k] >> 4) + ({spec.nibble_bias});
    acc += lo * (int32_t)xq[k] + hi * (int32_t)xq[{half} + k];
  }}
  return acc;
}}"""
    return f"""\
__device__ __forceinline__ int32_t {fn_name}(
    int8_t const *__restrict__ a, int8_t const *__restrict__ b) {{
  int32_t acc = 0;
  int32_t k = 0;
  for (; k + 4 <= {b}; k += 4) {{
    int32_t a4, b4;
    memcpy(&a4, a + k, 4);
    memcpy(&b4, b + k, 4);
    acc = __dp4a(a4, b4, acc);
  }}
  for (; k < {b}; ++k) {{
    acc += (int32_t)a[k] * (int32_t)b[k];
  }}
  return acc;
}}"""


def emit_isa_dot_helper(
    spec: DotSpec,
    *,
    fn_name: str | None = None,
    verify: bool = True,
    include_headers: bool = False,
) -> str:
    """Emit a verified hardware dot-product helper function for ``spec``."""
    if verify:
        _assert_obligations_decided(spec)

    name = fn_name or _default_helper_name(spec)
    emitters = {
        "wasm_simd128": _emit_wasm_simd128,
        "wasm_relaxed_simd": _emit_wasm_relaxed_simd,
        "x86_avx2": _emit_x86_avx2,
        "x86_avx_vnni": _emit_x86_avx_vnni,
        "x86_avx512_vnni": _emit_x86_avx512_vnni,
        "arm_neon": _emit_arm_neon,
        "cuda_dp4a": _emit_cuda_dp4a,
    }
    body = emitters[spec.isa](spec, name)
    if not include_headers:
        return body

    headers = {
        "wasm_simd128": "#include <stdint.h>\n#include <wasm_simd128.h>\n\n",
        "wasm_relaxed_simd": "#include <stdint.h>\n#include <wasm_simd128.h>\n\n",
        "x86_avx2": "#include <stdint.h>\n#include <immintrin.h>\n\n",
        "x86_avx_vnni": "#include <stdint.h>\n#include <immintrin.h>\n\n",
        "x86_avx512_vnni": "#include <stdint.h>\n#include <immintrin.h>\n\n",
        "arm_neon": "#include <stdint.h>\n#include <arm_neon.h>\n\n",
        "cuda_dp4a": "#include <stdint.h>\n#include <string.h>\n\n",
    }
    return headers[spec.isa] + body

