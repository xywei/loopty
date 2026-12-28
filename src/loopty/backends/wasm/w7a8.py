"""W7A8 4x2 Relaxed-SIMD (0x113) GEMM/GEMV and fused epilogue/Pade-GELU lowerings."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from loopty.backends.wasm.simd128 import (
    _DIM_SYM_RE,
    _c_f32x4_fma,
    _dim_expr_from_hi,
    _idx_eq,
    _lower_dot_idioms_core,
    _strip_linear_var,
)

# ---------------------------------------------------------------------------
# W7A8 4x2 Register-Tiled Relaxed-SIMD (0x113) & Portable SIMD128 Helpers
# ---------------------------------------------------------------------------

_WASM_SIMD_F32X4_RELAXED_MACROS = (
    "#define LOOPTY_F32X4_MADD(a, b, c) wasm_f32x4_relaxed_madd((a), (b), (c))\n"
    "#define LOOPTY_F32X4_MAX(a, b) wasm_f32x4_relaxed_max((a), (b))\n"
    "#define LOOPTY_F32X4_MIN(a, b) wasm_f32x4_relaxed_min((a), (b))"
)

_WASM_SIMD_F32X4_PORTABLE_MACROS = (
    "#define LOOPTY_F32X4_MADD(a, b, c) wasm_f32x4_add(wasm_f32x4_mul((a), (b)), (c))\n"
    "#define LOOPTY_F32X4_MAX(a, b) wasm_f32x4_pmax((a), (b))\n"
    "#define LOOPTY_F32X4_MIN(a, b) wasm_f32x4_pmin((a), (b))"
)


def _emit_wasm_w7a8_gemm(*, packed_k16: bool, relaxed: bool) -> str:
    """Emit 4x2 register-tiled W7A8 GEMM helper (R4K16 or R4K, relaxed or portable)."""
    fn = (
        "loopty_wasm_w7a8_gemm_4x2_r4k16"
        if packed_k16
        else "loopty_wasm_w7a8_gemm_4x2_r4k"
    )
    m_arg, k_arg = ("m4", "nk") if packed_k16 else ("m_t", "K")
    k_stride = "(size_t)nk * 16" if packed_k16 else "(size_t)K"
    loop_hdr = (
        "for (int32_t kb = 0; kb < nk; ++kb)"
        if packed_k16
        else "for (int32_t j = 0; j < k16; j += 16)"
    )
    x_off = "(size_t)kb * 16" if packed_k16 else "j"
    w_ptrs = (
        [f"wp + {r * 16}" if r else "wp" for r in range(4)]
        if packed_k16
        else [f"wr{r} + j" for r in range(4)]
    )

    def _dot_body(two: bool) -> str:
        out: list[str] = (
            ["        uint8_t const *wp = wbase + (size_t)kb * 64;"]
            if packed_k16
            else []
        )
        if relaxed:
            out.append(f"        v128_t xv0 = wasm_v128_load(x0 + {x_off});")
            if two:
                out.append(f"        v128_t xv1 = wasm_v128_load(x1 + {x_off});")
            dot = "wasm_i32x4_relaxed_dot_i8x16_i7x16_add"
            for r in range(4):
                if two:
                    out.append(
                        f"        v128_t w{r} = wasm_v128_load({w_ptrs[r]}); a0{r} = "
                        f"{dot}(xv0, w{r}, a0{r}); a1{r} = {dot}(xv1, w{r}, a1{r});"
                    )
                else:
                    out.append(
                        f"        a{r} = {dot}(xv0, wasm_v128_load({w_ptrs[r]}), a{r});"
                    )
        else:
            out.append(
                f"        v128_t x0l = wasm_i16x8_load8x8(x0 + {x_off}), x0h = "
                f"wasm_i16x8_load8x8(x0 + {x_off} + 8);"
            )
            if two:
                out.append(
                    f"        v128_t x1l = wasm_i16x8_load8x8(x1 + {x_off}), x1h = "
                    f"wasm_i16x8_load8x8(x1 + {x_off} + 8);"
                )
            for r in range(4):
                out.append(
                    f"        v128_t wb{r} = wasm_v128_load({w_ptrs[r]}), wl{r} = "
                    f"wasm_u16x8_extend_low_u8x16(wb{r}), wh{r} = "
                    f"wasm_u16x8_extend_high_u8x16(wb{r});"
                )
                d0 = (
                    f"wasm_i32x4_add(wasm_i32x4_dot_i16x8(wl{r}, x0l), "
                    f"wasm_i32x4_dot_i16x8(wh{r}, x0h))"
                )
                if two:
                    d1 = (
                        f"wasm_i32x4_add(wasm_i32x4_dot_i16x8(wl{r}, x1l), "
                        f"wasm_i32x4_dot_i16x8(wh{r}, x1h))"
                    )
                    out.append(
                        f"        a0{r} = wasm_i32x4_add(a0{r}, {d0}); a1{r} = "
                        f"wasm_i32x4_add(a1{r}, {d1});"
                    )
                else:
                    out.append(f"        a{r} = wasm_i32x4_add(a{r}, {d0});")
        return "\n".join(out)

    def _store(iv: str, p_expr: str) -> str:
        val = _c_f32x4_fma(
            f"wasm_f32x4_convert_i32x4({iv})",
            f"wasm_f32x4_mul(wsv, wasm_f32x4_splat(x_scale[{p_expr}]))",
            "bv",
            relaxed=relaxed,
        )
        return (
            f"      wasm_v128_store(out + (size_t)({p_expr}) * "
            f"(size_t)stride + (size_t)t * 4, {val});"
        )

    def _tail(two: bool) -> str:
        if packed_k16:
            return ""
        if two:
            upd = " ".join(
                f"t0{r} += (int32_t)wr{r}[j] * xv0s; t1{r} += (int32_t)wr{r}[j] * xv1s;"
                for r in range(4)
            )
            return (
                "      if (k16 < K) "
                "{\n        int32_t t00=0,t01=0,t02=0,t03=0,t10=0,t11=0,t12=0,t13=0;\n"
                "        for (int32_t j = k16; j < K; ++j) "
                f"{{ int32_t xv0s = (int32_t)x0[j], xv1s = (int32_t)x1[j]; {upd} }}\n"
                "        hs0 = wasm_i32x4_add(hs0, wasm_i32x4_make(t00, t01, t02, t03)"
                ");\n"
                "        hs1 = wasm_i32x4_add(hs1, wasm_i32x4_make(t10, t11, t12, t13)"
                ");\n      }\n"
            )
        upd = " ".join(f"t{r} += (int32_t)wr{r}[j] * xv0s;" for r in range(4))
        return (
            "      if (k16 < K) {\n        int32_t t0=0,t1=0,t2=0,t3=0;\n"
            "        for (int32_t j = k16; j < K; ++j) "
            f"{{ int32_t xv0s = (int32_t)x0[j]; {upd} }}\n"
            "        hs = wasm_i32x4_add(hs, wasm_i32x4_make(t0, t1, t2, t3));\n      "
            "}\n"
        )

    w_setup = (
        "    uint8_t const *wbase = w_u7 + (size_t)t * (size_t)nk * 64;"
        if packed_k16
        else (
            "    uint8_t const *wr0 = w_u7 + (size_t)t * 4 * (size_t)K, "
            "*wr1 = wr0 + (size_t)K, *wr2 = wr1 + (size_t)K, *wr3 = wr2 + (size_t)K;"
        )
    )
    k16_decl = "" if packed_k16 else "  int32_t k16 = K & ~15;\n"
    return (
        f"static inline void {fn}(\n"
        f"    int32_t {m_arg}, int32_t {k_arg}, int32_t nt, uint8_t const "
        "*__restrict__ w_u7,\n"
        "    float const *__restrict__ w_scale, float const *__restrict__ bias,\n"
        "    int8_t const *__restrict__ x_q, float const *__restrict__ x_scale,\n"
        "    int32_t const *__restrict__ x_sum, float *__restrict__ out) {\n"
        f"  int32_t stride = {m_arg} * 4; size_t k_stride = {k_stride};\n{k16_decl}"
        "  v128_t zero = wasm_i32x4_splat(0), fzero = wasm_f32x4_splat(0.0f);\n"
        f"  for (int32_t t = 0; t < {m_arg}; ++t) {{\n{w_setup}\n"
        "    v128_t wsv = wasm_v128_load(w_scale + (size_t)t * 4);\n"
        "    v128_t bv = bias ? wasm_v128_load(bias + (size_t)t * 4) : fzero;\n"
        "    int32_t p = 0;\n"
        "    for (; p + 1 < nt; p += 2) {\n"
        "      v128_t a00 = zero, a01 = zero, a02 = zero, a03 = zero, a10 = zero, a11 "
        "= zero, a12 = zero, a13 = zero;\n"
        "      int8_t const *x0 = x_q + (size_t)(p + 0) * k_stride, *x1 = x_q + "
        "(size_t)(p + 1) * k_stride;\n"
        f"      {loop_hdr} {{\n{_dot_body(True)}\n      }}\n"
        "      v128_t hs0 = loopty_wasm_hsum4_i32x4(a00, a01, a02, a03), hs1 = "
        "loopty_wasm_hsum4_i32x4(a10, a11, a12, a13);\n"
        f"{_tail(True)}"
        "      v128_t iv0 = wasm_i32x4_sub(hs0, wasm_i32x4_splat(64 * x_sum[p + 0]));\n"
        "      v128_t iv1 = wasm_i32x4_sub(hs1, wasm_i32x4_splat(64 * x_sum[p + 1]));\n"
        f"{_store('iv0', 'p + 0')}\n{_store('iv1', 'p + 1')}\n    }}\n"
        "    if (p < nt) {\n"
        "      v128_t a0 = zero, a1 = zero, a2 = zero, a3 = zero;\n"
        "      int8_t const *x0 = x_q + (size_t)p * k_stride;\n"
        f"      {loop_hdr} {{\n{_dot_body(False)}\n      }}\n"
        "      v128_t hs = loopty_wasm_hsum4_i32x4(a0, a1, a2, a3);\n"
        f"{_tail(False)}"
        "      v128_t iv = wasm_i32x4_sub(hs, wasm_i32x4_splat(64 * x_sum[p]));\n"
        f"{_store('iv', 'p')}\n    }}\n  }}\n}}"
    )


_W7A8_GEMM_TABLE = {
    (pk, rl): _emit_wasm_w7a8_gemm(packed_k16=pk, relaxed=rl)
    for pk in (True, False)
    for rl in (True, False)
}

# ---------------------------------------------------------------------------
# Padé tanh/GELU & fused row-quantizing SIMD128 epilogue C templates
# ---------------------------------------------------------------------------

_PADE_P = (
    "-2.76076847742355e-16f",
    "2.00018790482477e-13f",
    "-8.60467152213735e-11f",
    "5.12229709037114e-08f",
    "1.48572235717979e-05f",
    "6.37261928875436e-04f",
    "4.89352455891786e-03f",
)
_PADE_Q = (
    "1.19825839466702e-06f",
    "1.18534705686654e-04f",
    "2.26843463243900e-03f",
    "4.89352518554385e-03f",
)


def _emit_pade_tanh(vec: bool) -> str:
    if vec:
        p_steps = "\n".join(
            f"  p = LOOPTY_F32X4_MADD(x2, p, wasm_f32x4_splat({c}));"
            for c in _PADE_P[1:]
        )
        q_steps = "\n".join(
            f"  q = LOOPTY_F32X4_MADD(x2, q, wasm_f32x4_splat({c}));"
            for c in _PADE_Q[1:]
        )
        return (
            "static inline v128_t loopty_wasm_pade_tanh_f32x4(v128_t x) {\n"
            "  v128_t xc = LOOPTY_F32X4_MIN(LOOPTY_F32X4_MAX(x, "
            "wasm_f32x4_splat(-9.0f)), wasm_f32x4_splat(9.0f)), x2 = "
            "wasm_f32x4_mul(xc, xc);\n"
            f"  v128_t p = wasm_f32x4_splat({_PADE_P[0]});\n{p_steps}\n  p = "
            "wasm_f32x4_mul(xc, p);\n"
            f"  v128_t q = wasm_f32x4_splat({_PADE_Q[0]});\n{q_steps}\n"
            "  return LOOPTY_F32X4_MAX(wasm_f32x4_splat(-1.0f), "
            "LOOPTY_F32X4_MIN(wasm_f32x4_splat(1.0f), wasm_f32x4_div(p, q)));\n}\n"
            "static inline float loopty_wasm_pade_tanh_f32(float x) "
            "{ return wasm_f32x4_extract_lane("
            "loopty_wasm_pade_tanh_f32x4(wasm_f32x4_splat(x)), 0); }"
        )
    p_steps = "\n".join(f"  p = x2 * p + {c};" for c in _PADE_P[1:])
    q_steps = "\n".join(f"  q = x2 * q + {c};" for c in _PADE_Q[1:])
    return (
        "static inline float loopty_wasm_pade_tanh_scalar(float x) {\n"
        "  float xc = x < -9.0f ? -9.0f : (x > 9.0f ? 9.0f : x), x2 = xc * xc;\n"
        f"  float p = {_PADE_P[0]};\n{p_steps}\n  p = xc * p;\n"
        f"  float q = {_PADE_Q[0]};\n{q_steps}\n  float th = p / q;\n"
        "  return th < -1.0f ? -1.0f : (th > 1.0f ? 1.0f : th);\n}"
    )


_WASM_SIMD_PADE_TANH_F32X4 = _emit_pade_tanh(True)
_WASM_SIMD_PADE_TANH_SCALAR = _emit_pade_tanh(False)

_WASM_SIMD_PADE_GELU_F32X4 = """\
static inline float loopty_wasm_pade_gelu_f32(float v) {
  float inner = 0.7978845608f * (v + 0.044715f * v * v * v);
  return 0.5f * v * (1.0f + loopty_wasm_pade_tanh_f32(inner));
}
static inline v128_t loopty_wasm_pade_gelu_f32x4(v128_t v) {
  v128_t inner = wasm_f32x4_mul(wasm_f32x4_splat(0.7978845608f),
      LOOPTY_F32X4_MADD(wasm_f32x4_mul(wasm_f32x4_splat(0.044715f), v),
    wasm_f32x4_mul(v, v), v));
  return wasm_f32x4_mul(wasm_f32x4_mul(wasm_f32x4_splat(0.5f), v),
      wasm_f32x4_add(wasm_f32x4_splat(1.0f), loopty_wasm_pade_tanh_f32x4(inner)));
}"""


def _emit_pade_vec(kind: str) -> str:
    return (
        f"static inline void loopty_wasm_pade_{kind}_vec(int32_t n, float const "
        f"*__restrict__ x, float *__restrict__ out) {{\n"
        "  int32_t i = 0;\n"
        "  for (; i + 3 < n; i += 4) wasm_v128_store(out + i, "
        f"loopty_wasm_pade_{kind}_f32x4(wasm_v128_load(x + i)));\n"
        f"  for (; i < n; ++i) out[i] = loopty_wasm_pade_{kind}_f32(x[i]);\n}}"
    )


_WASM_SIMD_PADE_TANH_VEC = _emit_pade_vec("tanh")
_WASM_SIMD_PADE_GELU_VEC = _emit_pade_vec("gelu")

_HMAX_VMAX = (
    "  float amax = wasm_f32x4_extract_lane(vmax, 0), m1 = "
    "wasm_f32x4_extract_lane(vmax, 1), "
    "m2 = wasm_f32x4_extract_lane(vmax, 2), m3 = wasm_f32x4_extract_lane(vmax, 3);\n"
    "  if (m1 > amax) amax = m1; if (m2 > amax) amax = m2; if (m3 > amax) amax = m3;"
)
_NO_VEC = "#if defined(__clang__)\n#pragma clang loop vectorize(disable)\n#endif"


def _emit_quant_body(
    n_var: str, src_expr_v: str, src_expr_s: str, idx: str = "i"
) -> str:
    q_lines = "\n".join(
        f"    v128_t q{k} = "
        "wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(LOOPTY_F32X4_MIN(LOOPTY_F32X4"
        f"_MAX(wasm_f32x4_mul({src_expr_v.format(off=f' + {k * 4}' if k else '')}, "
        "vinv), vlo), vhi)));"
        for k in range(4)
    )
    return (
        "  float sc = amax / 127.0f; if (sc < 1e-30f) sc = 1e-30f; float inv = 1.0f / "
        "sc;\n"
        "  v128_t vinv = wasm_f32x4_splat(inv), vlo = wasm_f32x4_splat(-127.0f), vhi "
        "= wasm_f32x4_splat(127.0f), vsum = wasm_i32x4_splat(0);\n"
        f"  int32_t {idx} = 0;\n  for (; {idx} + 15 < {n_var}; {idx} += 16) "
        f"{{\n{q_lines}\n"
        "    vsum = wasm_i32x4_add(vsum, wasm_i32x4_add(wasm_i32x4_add(q0, q1), "
        "wasm_i32x4_add(q2, q3)));\n"
        f"    wasm_v128_store(xq + {idx}, "
        "wasm_i8x16_narrow_i16x8(wasm_i16x8_narrow_i32x4(q0, q1), "
        f"wasm_i16x8_narrow_i32x4(q2, q3)));\n  }}\n"
        "  int32_t sum = wasm_i32x4_extract_lane(vsum, 0) + "
        "wasm_i32x4_extract_lane(vsum, 1) + wasm_i32x4_extract_lane(vsum, 2) + "
        "wasm_i32x4_extract_lane(vsum, 3);\n"
        f"{_NO_VEC}\n  for (; {idx} < {n_var}; ++{idx}) {{\n"
        f"    float v = {src_expr_s} * inv; if (v < -127.0f) v = -127.0f; if (v > "
        "127.0f) v = 127.0f;\n"
        f"    int32_t qi = (int32_t)rintf(v); xq[{idx}] = (int8_t)qi; sum += qi;\n  "
        f"}}\n"
        "  *x_scale_out = sc; *x_sum_out = sum;"
    )


_WASM_SIMD_QUANT_ROW_I8_FROM_AMAX = (
    "static inline void loopty_wasm_quant_row_i8_from_amax(\n"
    "    int32_t K, float const *__restrict__ x, float amax, int8_t *__restrict__ xq,\n"
    "    float *__restrict__ x_scale_out, int32_t *__restrict__ x_sum_out) {\n"
    + _emit_quant_body("K", "wasm_v128_load(x + i{off})", "x[i]", "i")
    + "\n}"
)

_WASM_SIMD_QUANT_ROW_I8 = (
    "static inline void loopty_wasm_quant_row_i8(\n"
    "    int32_t K, float const *__restrict__ x, int8_t *__restrict__ xq,\n"
    "    float *__restrict__ x_scale_out, int32_t *__restrict__ x_sum_out) {\n"
    "  v128_t vmax = wasm_f32x4_splat(0.0f); int32_t i = 0;\n"
    "  for (; i + 3 < K; i += 4) vmax = LOOPTY_F32X4_MAX(vmax, "
    "wasm_f32x4_abs(wasm_v128_load(x + i)));\n"
    f"{_HMAX_VMAX}\n{_NO_VEC}\n"
    "  for (; i < K; ++i) { float a = fabsf(x[i]); if (a > amax) amax = a; }\n"
    "  loopty_wasm_quant_row_i8_from_amax(K, x, amax, xq, x_scale_out, x_sum_out);\n}"
)

_WASM_SIMD_LAYERNORM_QUANT_ROW = (
    "static inline void loopty_wasm_layernorm_quant_row(\n"
    "    int32_t dim, float const *__restrict__ x, float const *__restrict__ residual,"
    "\n"
    "    float const *__restrict__ w, float const *__restrict__ b, float inv_d, float "
    "eps,\n"
    "    float *__restrict__ y_out, int8_t *__restrict__ xq, float *__restrict__ "
    "x_scale_out, int32_t *__restrict__ x_sum_out) {\n"
    "  v128_t vsum = wasm_f32x4_splat(0.0f); float tail_sum = 0.0f; int32_t i = 0;\n"
    "  if (residual) {\n"
    "    for (; i + 3 < dim; i += 4) "
    "{ v128_t s = wasm_f32x4_add(wasm_v128_load(x + i), "
    "wasm_v128_load(residual + i));\n"
    "      wasm_v128_store(y_out + i, s); vsum = wasm_f32x4_add(vsum, s); }\n"
    "    for (; i < dim; ++i) "
    "{ float s = x[i] + residual[i]; y_out[i] = s; tail_sum += s; }\n"
    "  } else {\n"
    "    for (; i + 3 < dim; i += 4) "
    "{ v128_t s = wasm_v128_load(x + i); "
    "wasm_v128_store(y_out + i, s); vsum = wasm_f32x4_add(vsum, s); }\n"
    "    for (; i < dim; ++i) { float s = x[i]; y_out[i] = s; tail_sum += s; }\n"
    "  }\n"
    "  float mu = (wasm_f32x4_extract_lane(vsum, 0) + wasm_f32x4_extract_lane(vsum, 1)"
    " + wasm_f32x4_extract_lane(vsum, 2) + wasm_f32x4_extract_lane(vsum, 3) + "
    "tail_sum) * inv_d;\n"
    "  v128_t vmu = wasm_f32x4_splat(mu), vvar = wasm_f32x4_splat(0.0f); float "
    "tail_var = 0.0f; i = 0;\n"
    "  for (; i + 3 < dim; i += 4) "
    "{ v128_t d = wasm_f32x4_sub(wasm_v128_load(y_out + i), vmu); "
    "vvar = LOOPTY_F32X4_MADD(d, d, vvar); }\n"
    "  for (; i < dim; ++i) { float d = y_out[i] - mu; tail_var += d * d; }\n"
    "  float var = (wasm_f32x4_extract_lane(vvar, 0) + wasm_f32x4_extract_lane(vvar, "
    "1) + wasm_f32x4_extract_lane(vvar, 2) + wasm_f32x4_extract_lane(vvar, 3) + "
    "tail_var) * inv_d;\n"
    "  float inv_std = 1.0f / sqrtf(var + eps); v128_t vistd = "
    "wasm_f32x4_splat(inv_std), vmax = wasm_f32x4_splat(0.0f); i = 0;\n"
    "  for (; i + 3 < dim; i += 4) "
    "{ v128_t n = wasm_f32x4_mul("
    "wasm_f32x4_sub(wasm_v128_load(y_out + i), vmu), vistd);\n"
    "    v128_t y = LOOPTY_F32X4_MADD("
    "n, wasm_v128_load(w + i), wasm_v128_load(b + i));\n"
    "    wasm_v128_store(y_out + i, y);\n"
    "    vmax = LOOPTY_F32X4_MAX(vmax, wasm_f32x4_abs(y)); }\n"
    f"{_HMAX_VMAX}\n{_NO_VEC}\n"
    "  for (; i < dim; ++i) "
    "{ float y = (y_out[i] - mu) * inv_std * w[i] + b[i]; "
    "y_out[i] = y; float a = fabsf(y); if (a > amax) amax = a; }\n"
    "  loopty_wasm_quant_row_i8_from_amax(dim, y_out, amax, xq, x_scale_out, "
    "x_sum_out);\n}"
)

_WASM_SIMD_GELU_QUANT_ROW_FAST = (
    "static inline void loopty_wasm_gelu_quant_row_fast(\n"
    "    int32_t hidden, float const *__restrict__ x, float *__restrict__ tmp_f,\n"
    "    int8_t *__restrict__ xq, float *__restrict__ x_scale_out, int32_t "
    "*__restrict__ x_sum_out) {\n"
    "  v128_t vmax = wasm_f32x4_splat(0.0f); int32_t i = 0;\n"
    "  for (; i + 3 < hidden; i += 4) "
    "{ v128_t g = loopty_wasm_pade_gelu_f32x4(wasm_v128_load(x + i));\n"
    "    if (tmp_f != (float *)0) wasm_v128_store(tmp_f + i, g);\n"
    "    vmax = LOOPTY_F32X4_MAX(vmax, wasm_f32x4_abs(g)); }\n"
    f"{_HMAX_VMAX}\n{_NO_VEC}\n"
    "  for (; i < hidden; ++i) "
    "{ float g = loopty_wasm_pade_gelu_f32(x[i]);\n"
    "    if (tmp_f != (float *)0) tmp_f[i] = g;\n"
    "    float a = fabsf(g); if (a > amax) amax = a; }\n"
    "  if (tmp_f != (float *)0) "
    "{ loopty_wasm_quant_row_i8_from_amax("
    "hidden, tmp_f, amax, xq, x_scale_out, x_sum_out); return; }\n"
    + _emit_quant_body(
        "hidden",
        "loopty_wasm_pade_gelu_f32x4(wasm_v128_load(x + j{off}))",
        "loopty_wasm_pade_gelu_f32(x[j])",
        "j",
    )
    + "\n}"
)

_WASM_SIMD_GELU_QUANT_ROW_EXACT = """\
static inline void loopty_wasm_gelu_quant_row_exact(
    int32_t hidden, float const *__restrict__ x, float *__restrict__ tmp_f,
    int8_t *__restrict__ xq, float *__restrict__ x_scale_out,
    int32_t *__restrict__ x_sum_out) {
  float amax = 0.0f;
  for (int32_t i = 0; i < hidden; ++i) {
    float v = x[i],
    g = 0.5f * v * (1.0f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v)));
    if (tmp_f != (float *)0) tmp_f[i] = g;
    float a = fabsf(g); if (a > amax) amax = a;
  }
  if (tmp_f != (float *)0) { loopty_wasm_quant_row_i8_from_amax(hidden, tmp_f, amax,
    xq, x_scale_out, x_sum_out); return; }
  float sc = amax / 127.0f; if (sc < 1e-30f) sc = 1e-30f; float inv = 1.0f / sc;
    int32_t sum = 0;
  for (int32_t i = 0; i < hidden; ++i) {
    float v = x[i],
    qf = 0.5f * v * (1.0f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v))) * inv;
    if (qf < -127.0f) qf = -127.0f; if (qf > 127.0f) qf = 127.0f;
    int32_t qi = (int32_t)rintf(qf); xq[i] = (int8_t)qi; sum += qi;
  }
  *x_scale_out = sc; *x_sum_out = sum;
}"""

_WASM_SIMD_EMBEDDING_I8_LAYERNORM_QUANT_ROW = (
    "static inline void loopty_wasm_embedding_i8_layernorm_quant_row(\n"
    "    int32_t dim, int8_t const *__restrict__ wr, float we_sc, float const "
    "*__restrict__ pr,\n"
    "    float const *__restrict__ tok_type, float const *__restrict__ ln_w, float "
    "const *__restrict__ ln_b,\n"
    "    float inv_d, float eps, float *__restrict__ emb_tmp, float *__restrict__ "
    "y_out,\n"
    "    int8_t *__restrict__ xq, float *__restrict__ x_scale_out, int32_t "
    "*__restrict__ x_sum_out) {\n"
    "  v128_t vsc = wasm_f32x4_splat(we_sc); int32_t i = 0;\n"
    "  for (; i + 7 < dim; i += 8) {\n"
    "    v128_t w16 = wasm_i16x8_load8x8(wr + i);\n"
    "    v128_t w0 = wasm_f32x4_convert_i32x4(wasm_i32x4_extend_low_i16x8(w16)), w1 = "
    "wasm_f32x4_convert_i32x4(wasm_i32x4_extend_high_i16x8(w16));\n"
    "    wasm_v128_store(emb_tmp + i, LOOPTY_F32X4_MADD(w0, vsc, "
    "wasm_f32x4_add(wasm_v128_load(pr + i), wasm_v128_load(tok_type + i))));\n"
    "    wasm_v128_store(emb_tmp + i + 4, LOOPTY_F32X4_MADD(w1, vsc, "
    "wasm_f32x4_add(wasm_v128_load(pr + i + 4), wasm_v128_load(tok_type + i + 4))));\n"
    "  }\n"
    f"{_NO_VEC}\n"
    "  for (; i < dim; ++i) emb_tmp[i] = (float)wr[i] * we_sc + pr[i] + tok_type[i];\n"
    "  loopty_wasm_layernorm_quant_row(dim, emb_tmp, (float const *)0, ln_w, ln_b, "
    "inv_d, eps, y_out, xq, x_scale_out, x_sum_out);\n}"
)

# ---------------------------------------------------------------------------
# W7A8 pattern matchers (built from shared regex fragments)
# ---------------------------------------------------------------------------

_I32_CELL = r"(?:\(\s*0\s*\+\s*|\(int32_t\)\s*\(\s*)"
_ID = r"[A-Za-z_]\w*"


def _for_hdr(var: str, hi: str, indent: str = r"[ \t]*") -> str:
    return (
        rf"{indent}for\s*\(\s*int(?:32|64)_t\s+(?P<{var}>{_ID})\s*=\s*0;\s*"
        rf"(?P={var})\s*<=\s*{hi};\s*\+\+(?P={var})\s*\)\n"
    )


def _w7a8_re(
    outer: str, inner: str, scale_pat: str, xsum_pat: str, close_extra: str = ""
) -> re.Pattern[str]:
    return re.compile(
        rf"(?m)^{outer}"
        + _for_hdr("r", "3")
        + rf"[ \t]*\{{\n[ \t]*(?P<acc>{_ID})\s*=\s*0;\n"
        + inner
        + rf"[ \t]*(?P=acc)\s*=\s*(?P=acc)\s*\+\s*{_I32_CELL}"
        rf"(?P<a1>{_ID})\[(?P<a1idx>[^\]]+)\]\s*\)\s*\*\s*"
        + rf"{_I32_CELL}(?P<a2>{_ID})\[(?P<a2idx>[^\]]+)\]\s*\);\n"
        + rf"[ \t]*(?P<out>{_ID})\[(?P<oidx>[^\]]+)\]\s*=\s*(?:\(float\)\s*\(\s*)?"
        + rf"(?:(?P<bias>{_ID})\[(?P<bidx>[^\]]+)\]\s*\+\s*)?"
        rf"(?:\(double\)\s*)?\(\s*{scale_pat}\s*\)\s*\*\s*"
        + rf"\(\s*(?P=acc)\s*{xsum_pat}\s*\)\s*\)?;\n[ \t]*\}}{close_extra}"
    )


_K16_INNER = (
    _for_hdr("k1", rf"(?P<k1_hi>15|-1\s*\+\s*{_ID})")
    + rf"(?:[ \t]*if\s*\(\s*-1\s*\+\s*{_ID}\s*>=\s*0\s*\)\n)?"
    + _for_hdr("k2", rf"(?P<k2_hi>15|-1\s*\+\s*{_ID})")
)
_RK_INNER = _for_hdr("j", rf"-1\s*\+\s*(?P<k>{_ID})")
_GEMM_OUTER = (
    _for_hdr("o1", rf"-1\s*\+\s*(?P<n1>{_ID})", r"(?P<indent>[ \t]*)")
    + rf"(?:[ \t]*if\s*\(\s*-1\s*\+\s*(?P<n2_if>{_ID})\s*>=\s*0\s*\)\n)?"
    + _for_hdr("o2", rf"-1\s*\+\s*(?P<n2>{_ID})")
)
_GEMV_OUTER = _for_hdr("t", rf"-1\s*\+\s*(?P<m4>{_ID})", r"(?P<indent>[ \t]*)")
_CLS_OUTER = (
    _GEMV_OUTER
    + rf"[ \t]*if\s*\(\s*-1\s*\+\s*(?P<nt>{_ID})\s*>=\s*0\s*\)\n[ \t]*\{{\n"
    + rf"[ \t]*int(?:32|64)_t\s+const\s+(?P<p>{_ID})\s*=\s*0;\n\n?"
)
_GEMM_SCALE = (
    rf"(?P<s1>{_ID})\[(?P<s1idx>[^\]]+)\]\s*\*\s*(?P<s2>{_ID})\[(?P<s2idx>[^\]]+)\]"
)
_GEMV_SCALE = rf"(?P<ws>{_ID})\[(?P<wsidx>[^\]]+)\]\s*\*\s*(?P<xs>{_ID})"
_GEMM_XSUM = (
    rf"(?:\+\s*-1\s*\*\s*\(\s*64\s*\*\s*(?P<xsum1>{_ID})\[(?P<xsum1i>[^\]]+)\]\s*\)"
    rf"|-\s*64\s*\*\s*(?P<xsum2>{_ID})\[(?P<xsum2i>[^\]]+)\])"
)
_CLS_XSUM = (
    rf"(?:\+\s*-1\s*\*\s*\(\s*64\s*\*\s*(?P<xsum1>{_ID})\[\s*0\s*\]\s*\)"
    rf"|-\s*64\s*\*\s*(?P<xsum2>{_ID})\[\s*0\s*\])"
)
_GEMV_XSUM = (
    rf"(?:\+\s*-1\s*\*\s*\(\s*64\s*\*\s*(?P<xsum1>{_ID})\s*\)"
    rf"|-\s*64\s*\*\s*(?P<xsum2>{_ID}))"
)

_W7A8_R4K16_RE = _w7a8_re(_GEMM_OUTER, _K16_INNER, _GEMM_SCALE, _GEMM_XSUM)
_W7A8_R4K16_SLICED_CLS_RE = _w7a8_re(
    _CLS_OUTER, _K16_INNER, _GEMM_SCALE, _CLS_XSUM, r"\n[ \t]*\}"
)
_W7A8_R4K16_GEMV_RE = _w7a8_re(_GEMV_OUTER, _K16_INNER, _GEMV_SCALE, _GEMV_XSUM)
_W7A8_R4K_GEMM_RE = _w7a8_re(_GEMM_OUTER, _RK_INNER, _GEMM_SCALE, _GEMM_XSUM)
_W7A8_R4K_GEMV_RE = _w7a8_re(_GEMV_OUTER, _RK_INNER, _GEMV_SCALE, _GEMV_XSUM)


def _match_comm_pair(
    m: re.Match[str], k1: str, i1: str, k2: str, i2: str, e1: str, e2: str
) -> tuple[str, str] | None:
    if _idx_eq(m.group(i1), e1) and _idx_eq(m.group(i2), e2):
        return m.group(k1), m.group(k2)
    if _idx_eq(m.group(i2), e1) and _idx_eq(m.group(i1), e2):
        return m.group(k2), m.group(k1)
    return None


def _parse_k16_loops(m: re.Match[str]) -> tuple[str, str, str] | None:
    k1, h1 = m.group("k1"), m.group("k1_hi").strip()
    k2, h2 = m.group("k2"), m.group("k2_hi").strip()
    if h1 == "15" and (nk := _DIM_SYM_RE.fullmatch(h2)):
        return k1, k2, nk.group(1)
    if h2 == "15" and (nk := _DIM_SYM_RE.fullmatch(h1)):
        return k2, k1, nk.group(1)
    return None


def _resolve_bias(m: re.Match[str], ws_exp: str) -> str | None:
    bias = m.group("bias")
    if bias is None:
        return "(float const *)0"
    return bias if _idx_eq(m.group("bidx"), ws_exp) else None


def _lower_simd128_w7a8_gemm(c_body: str) -> str:
    """Lower dense W7A8 shifted-7-bit GEMM/GEMV nests to 4x2 Relaxed-SIMD calls."""
    if "<= 3;" not in c_body or "64" not in c_body:
        return c_body

    def _repl(mode: str):
        is_k16 = mode.startswith("k16")
        fn = (
            "loopty_wasm_w7a8_gemm_4x2_r4k16"
            if is_k16
            else "loopty_wasm_w7a8_gemm_4x2_r4k"
        )

        def _sub(m: re.Match[str]) -> str:
            r = m.group("r")
            xsum = m.group("xsum1") or m.group("xsum2")
            if is_k16:
                parsed = _parse_k16_loops(m)
                if parsed is None:
                    return m.group(0)
                j_var, kb_var, k_sym = parsed
            else:
                j_var, kb_var, k_sym = m.group("j"), "", m.group("k")

            if mode in ("k16_gemm", "rk_gemm"):
                o1, n1, o2, n2 = (
                    m.group("o1"),
                    m.group("n1"),
                    m.group("o2"),
                    m.group("n2"),
                )
                if m.group("n2_if") and m.group("n2_if") != n2:
                    return m.group(0)
                xi = (m.group("xsum1i") or m.group("xsum2i") or "").strip()
                if xi == o2:
                    t_var, m4_sym, p_var, nt_sym = o1, n1, o2, n2
                elif xi == o1:
                    p_var, nt_sym, t_var, m4_sym = o1, n1, o2, n2
                else:
                    return m.group(0)
                w_exp = (
                    f"64 * {k_sym} * {t_var} + 64 * {kb_var} + 16 * {r} + {j_var}"
                    if is_k16
                    else f"4 * {k_sym} * {t_var} + {k_sym} * {r} + {j_var}"
                )
                x_exp = (
                    f"16 * {k_sym} * {p_var} + 16 * {kb_var} + {j_var}"
                    if is_k16
                    else f"{k_sym} * {p_var} + {j_var}"
                )
                ax = _match_comm_pair(m, "a1", "a1idx", "a2", "a2idx", w_exp, x_exp)
                ws_exp = f"4 * {t_var} + {r}"
                sc = _match_comm_pair(m, "s1", "s1idx", "s2", "s2idx", ws_exp, p_var)
                bias = _resolve_bias(m, ws_exp)
                if not (
                    ax
                    and sc
                    and bias
                    and _idx_eq(
                        m.group("oidx"), f"4 * {m4_sym} * {p_var} + 4 * {t_var} + {r}"
                    )
                ):
                    return m.group(0)
                return (
                    f"{m.group('indent')}{fn}((int32_t)({m4_sym}), "
                    f"(int32_t)({k_sym}), (int32_t)({nt_sym}), "
                    f"{ax[0]}, {sc[0]}, {bias}, {ax[1]}, {sc[1]}, {xsum}, "
                    f"{m.group('out')});"
                )

            t_var, m4_sym = m.group("t"), m.group("m4")
            w_exp = (
                f"64 * {k_sym} * {t_var} + 64 * {kb_var} + 16 * {r} + {j_var}"
                if is_k16
                else f"4 * {k_sym} * {t_var} + {k_sym} * {r} + {j_var}"
            )
            x_exp = f"16 * {kb_var} + {j_var}" if is_k16 else j_var
            ax = _match_comm_pair(m, "a1", "a1idx", "a2", "a2idx", w_exp, x_exp)
            ws_exp = f"4 * {t_var} + {r}"
            bias = _resolve_bias(m, ws_exp)
            if not (ax and bias and _idx_eq(m.group("oidx"), ws_exp)):
                return m.group(0)
            ind = m.group("indent")
            if mode == "k16_cls":
                sc = _match_comm_pair(m, "s1", "s1idx", "s2", "s2idx", ws_exp, "0")
                if not sc:
                    return m.group(0)
                return (
                    f"{ind}if (-1 + {m.group('nt')} >= 0)\n"
                    f"{ind}  {fn}((int32_t)({m4_sym}), (int32_t)({k_sym}), 1, "
                    f"{ax[0]}, {sc[0]}, {bias}, {ax[1]}, {sc[1]}, {xsum}, "
                    f"{m.group('out')});"
                )
            if not _idx_eq(m.group("wsidx"), ws_exp):
                return m.group(0)
            return (
                f"{ind}{{ float _l_xs = {m.group('xs')}; int32_t _l_xsum = {xsum}; "
                f"{fn}((int32_t)({m4_sym}), (int32_t)({k_sym}), 1, {ax[0]}, "
                f"{m.group('ws')}, {bias}, {ax[1]}, &_l_xs, &_l_xsum, "
                f"{m.group('out')}); }}"
            )

        return _sub

    for pat, mode in (
        (_W7A8_R4K16_RE, "k16_gemm"),
        (_W7A8_R4K16_SLICED_CLS_RE, "k16_cls"),
        (_W7A8_R4K16_GEMV_RE, "k16_gemv"),
        (_W7A8_R4K_GEMM_RE, "rk_gemm"),
        (_W7A8_R4K_GEMV_RE, "rk_gemv"),
    ):
        c_body = pat.sub(_repl(mode), c_body)
    return c_body


# ---------------------------------------------------------------------------
# Epilogue & Padé-GELU/tanh pattern matchers
# ---------------------------------------------------------------------------

_DIM_HI = rf"-1\s*\+\s*{_ID}|\d+"
_GELU_RHS = (
    r"0\.5f\s*\*\s*(?P<{x}>"
    + _ID
    + r")\[(?P<{xi}>[^\]]+)\]\s*\*\s*\(\s*1\.0f\s*\+\s*tanhf\(\s*"
    r"0\.797884\d*f\s*\*\s*\(\s*(?P={x})\[(?P={xi})\]\s*\+\s*0\.04471\d*f\s*\*\s*"
    r"(?P={x})\[(?P={xi})\]\s*\*\s*(?P={x})\[(?P={xi})\]\s*\*\s*(?P={x})\[(?P={xi})"
    r"\]\s*\)\s*\)\s*\)"
)


def _amax_upd(arr: str, idx: str) -> str:
    return (
        rf"[ \t]*(?P=amax)\[(?P=p)\]\s*=\s*\(\((?P=amax)\[(?P=p)\]\s*>=\s*"
        rf"(?:fabsf\({arr}\[{idx}\]\)|"
        rf"\(\({arr}\[{idx}\]\s*>=\s*-1\.0f\s*\*\s*{arr}\[{idx}\]"
        rf"|\(\({arr}\[{idx}\]\s*>=\s*0\.0f\)\s*\?\s*{arr}\[{idx}\])[^\n]+\n"
    )


_QUANT_TAIL_PAT = (
    rf"[ \t]*(?P<xscale>{_ID})\[(?P=p)\]\s*=\s*\(\((?P=amax)\[(?P=p)"
    r"\]\s*/\s*127\.0f\s*>=\s*1\.0\d*e-30f[^\n]+\n"
    rf"[ \t]*(?P<invs>{_ID})\[(?P=p)\]\s*=\s*1\.0f\s*/\s*(?P=xscale)\[(?P=p)\];\n"
    + _for_hdr("jq", f"(?P<jq_hi>{_DIM_HI})")
    + rf"[ \t]*(?P<xq>{_ID})\[(?P<xqidx>[^\]]+)\]\s*=\s*"
    r"\(int8_t\)\s*\(\s*(?:0\s*\+\s*)?rintf\("
    rf"[^\n]*?(?P<qsrc>{_ID})\[(?P<qsrcidx>[^\]]+)\]\s*\*\s*(?P=invs)\[(?P=p)"
    r"\][^\n]*?(?:-127\.0f[^\n]*?127\.0f|127\.0f[^\n]*?-127\.0f)[^\n]*?\)\);\n"
    rf"(?:[ \t]*(?P<accsum2>{_ID})\s*=\s*0;\n)?"
    + _for_hdr("js", f"(?P<js_hi>{_DIM_HI})")
    + rf"[ \t]*(?P<accsum_use>{_ID})\s*=\s*(?P=accsum_use)\s*\+\s*"
    rf"{_I32_CELL}(?P=xq)\[(?P<xsidx>[^\]]+)\]\s*\);\n"
    rf"[ \t]*(?P<xsum>{_ID})\[(?P=p)\]\s*=\s*(?P=accsum_use);\n[ \t]*\}}"
)

_ROW_OUTER = (
    _for_hdr("p", rf"-1\s*\+\s*(?P<nt>{_ID})", r"(?P<indent>[ \t]*)") + r"[ \t]*\{\n"
)

_QUANT_ROW_I8_RE = re.compile(
    rf"(?m)^{_ROW_OUTER}[ \t]*(?P<amax>{_ID})\[(?P=p)\]\s*=\s*0\.0f;\n(?:[ "
    rf"\t]*(?P<accsum>{_ID})\s*=\s*0;\n)?"
    + _for_hdr("ja", f"(?P<ja_hi>{_DIM_HI})")
    + rf"[ \t]*(?P=amax)\[(?P=p)\]\s*=\s*\(\((?P=amax)\[(?P=p)\]\s*>=\s*"
    rf"(?:fabsf\((?P<x>{_ID})\[(?P<xidx>[^\]]+)\]\)"
    rf"|\(\((?P<x2>{_ID})\[(?P<xidx2>[^\]]+)\]\s*>=\s*-1\.0f\s*\*\s*(?P=x2)"
    r"\[(?P=xidx2)\]"
    rf"|\(\((?P<x3>{_ID})\[(?P<xidx3>[^\]]+)\]\s*>=\s*0\.0f\)\s*\?\s*(?P=x3)"
    r"\[(?P=xidx3)\])[^\n]+\n"
    + _QUANT_TAIL_PAT
)

_GELU_QUANT_ROW_RE = re.compile(
    rf"(?m)^{_ROW_OUTER}[ \t]*(?P<amax>{_ID})\[(?P=p)\]\s*=\s*0\.0f;\n[ "
    rf"\t]*(?P<accsum>{_ID})\s*=\s*0;\n"
    + _for_hdr("jg", f"(?P<jg_hi>{_DIM_HI})")
    + rf"[ \t]*\{{\n[ \t]*(?P<tmp>{_ID})\[(?P<tmpidx>[^\]]+)\]\s*=\s*"
    + f"{_GELU_RHS.format(x='x', xi='xidx')};\n"
    + _amax_upd("(?P=tmp)", "(?P=tmpidx)")
    + r"[ \t]*\}\n"
    + _QUANT_TAIL_PAT
)


def _fused_gelu_quant_re(shared: bool) -> re.Pattern[str]:
    """The rows of GELU and quantization, in one loop or in a loop for each step."""

    def row(var: str) -> str:
        """The header of the loop ``var`` over the rows, if it has one."""
        return "" if shared else _for_hdr(var, r"-1\s*\+\s*(?P=nt)")

    p2, p3, p4 = ("p1",) * 3 if shared else ("p2", "p3", "p4")
    zero = rf"[ \t]*(?P<acc3>{_ID})\s*=\s*0;\n"
    return re.compile(
        rf"(?m)^{_for_hdr('p1', rf'-1\s*\+\s*(?P<nt>{_ID})', r'(?P<indent>[ \t]*)')}[ "
        rf"\t]*\{{\n"
        rf"[ \t]*(?P<acc1>{_ID})\s*=\s*-1\s*\*\s*INFINITY;\n"
        + (zero if shared else "")
        + _for_hdr("j1", f"(?P<d1_hi>{_DIM_HI})")
        + r"[ \t]*(?P=acc1)\s*=\s*fmaxf\(\s*(?P=acc1)\s*,\s*[^\n]*?"
        + f"{_GELU_RHS.format(x='x', xi='x1idx')}"
        + r"[^\n]*\);\n"
        rf"(?:[ \t]*(?P<sumv>{_ID})\s*=\s*(?P=acc1);\n)?"
        rf"[ \t]*(?P<xscale>{_ID})\[(?P=p1)\]\s*=\s*\(\((?:(?P=sumv)|(?P=acc1))"
        r"\s*/\s*127\.0f\s*>=\s*1\.0\d*e-30f[^\n]+\n"
        + ("" if shared else r"[ \t]*\}\n")
        + row("p2")
        + rf"[ \t]*(?P<invs>{_ID})\[(?P={p2})\]\s*=\s*"
        rf"1\.0f\s*/\s*(?P=xscale)\[(?P={p2})\];\n"
        + row("p3")
        + _for_hdr("j2", f"(?P<d2_hi>{_DIM_HI})")
        + rf"[ \t]*\{{\n[ \t]*(?P<letv>{_ID})\s*=\s*"
        rf"0\.5f\s*\*\s*(?P=x)\[(?P<x2idx>[^\]]+)\]\s*\*\s*\(\s*1\.0f\s*\+\s*tanhf\(\s*"
        rf"0\.797884\d*f\s*\*\s*\(\s*(?P=x)\[(?P=x2idx)\]\s*\+\s*0\.04471\d*f\s*\*\s*"
        r"(?P=x)\[(?P=x2idx)\]\s*\*\s*(?P=x)\[(?P=x2idx)\]\s*\*\s*(?P=x)\[(?P=x2idx)"
        r"\]\s*\)\s*\)\s*\);\n"
        rf"[ \t]*(?P<xq>{_ID})\[(?P<xqidx>[^\]]+)\]\s*=\s*\(int8_t\)\s*\(\s*"
        r"(?:0\s*\+\s*)?rintf\("
        rf"[^\n]*?(?P=letv)\s*\*\s*(?P=invs)\[(?P={p3})\][^\n]*?(?:-127\.0f[^\n]*?127\.0f|"
        rf"127\.0f[^\n]*?-127\.0f)[^\n]*?\)\);\n[ \t]*\}}\n"
        + row("p4")
        + ("" if shared else r"[ \t]*\{\n" + zero)
        + _for_hdr("j3", f"(?P<d3_hi>{_DIM_HI})")
        + r"[ \t]*(?P=acc3)\s*=\s*(?P=acc3)\s*\+\s*"
        + rf"{_I32_CELL}(?P=xq)\[(?P<xsidx>[^\]]+)\]\s*\);\n"
        rf"[ \t]*(?P<xsum>{_ID})\[(?P={p4})\]\s*=\s*(?P=acc3);\n[ \t]*\}}"
    )


_FUSED_GELU_QUANT_RES = (_fused_gelu_quant_re(True), _fused_gelu_quant_re(False))

_SEQ_GELU_THEN_QUANT_RE = re.compile(
    rf"(?m)^{_for_hdr('p1', rf'-1\s*\+\s*(?P<nt>{_ID})', r'(?P<indent>[ \t]*)')}"
    rf"(?:[ \t]*if\s*\(\s*-1\s*\+\s*(?P<dim_if>{_ID})\s*>=\s*0\s*\)\n)?"
    r"[ \t]*loopty_wasm_pade_gelu_vec\(\(int32_t\)\((?P<dim>[A-Za-z0-9_]+)\),"
    rf"\s*&\((?P<x>{_ID})\[(?P<xbase>[^\]]+)\]\),\s*&\((?P<h>{_ID})\[(?P<hbase>[^\]]+)"
    r"\]\)\);\n"
    rf"[ \t]*for\s*\(\s*int32_t\s+(?P<p2>{_ID})\s*=\s*0;\s*(?P=p2)"
    r"\s*<\s*\(int32_t\)\((?P=nt)\);\s*\+\+(?P=p2)\)\n"
    r"[ \t]*loopty_wasm_quant_row_i8\(\(int32_t\)\((?P=dim)\),\s*(?P=h)"
    r"\s*\+\s*\(size_t\)(?P=p2)\s*\*\s*\(size_t\)\((?P=dim)\),\s*"
    rf"(?P<xq>{_ID})\s*\+\s*\(size_t\)(?P=p2)\s*\*\s*\(size_t\)\((?P=dim)\),"
    rf"\s*&\((?P<xscale>{_ID})\[(?P=p2)\]\),\s*&\((?P<xsum>{_ID})\[(?P=p2)\]\)\);"
)

_LN_HEAD = (
    rf"(?m)^{_ROW_OUTER}[ \t]*(?P<acc1>{_ID})\s*=\s*0\.0f;\n[ \t]*(?P<acc2>{_ID})"
    r"\s*=\s*0\.0f;\n"
    rf"[ \t]*(?P<amax>{_ID})\[(?P=p)\]\s*=\s*0\.0f;\n[ \t]*(?P<accsum>{_ID})\s*=\s*0;\n"
)
_LN_BODY = (
    _for_hdr("i1", f"(?P<d1_hi>{_DIM_HI})")
    + r"[ \t]*(?P=acc1)\s*=\s*(?P=acc1)\s*\+\s*"
    + rf"(?P<lnsrc>{_ID})\[(?P<lnsrc1>[^\]]+)\];\n"
    rf"[ \t]*(?P<mu>{_ID})\[(?P=p)\]\s*=\s*(?P=acc1)\s*\*\s*(?P<inv_d>{_ID});\n"
    + _for_hdr("i2", f"(?P<d2_hi>{_DIM_HI})")
    + r"[ \t]*(?P=acc2)\s*=\s*(?P=acc2)\s*\+\s*"
    r"\((?P=lnsrc)\[(?P<lnsrc2>[^\]]+)\]\s*\+\s*-1\.0f\s*\*\s*(?P=mu)\[(?P=p)\]\)\s*\*\s*"
    rf"\((?P=lnsrc)\[(?P=lnsrc2)\]\s*\+\s*-1\.0f\s*\*\s*(?P=mu)\[(?P=p)\]\);\n"
    rf"[ \t]*(?P<invstd>{_ID})\[(?P=p)\]\s*=\s*1\.0f\s*/\s*sqrtf\((?P=acc2)"
    rf"\s*\*\s*(?P=inv_d)\s*\+\s*(?P<eps>{_ID})\);\n"
    + _for_hdr("i3", f"(?P<d3_hi>{_DIM_HI})")
    + rf"[ \t]*\{{\n[ \t]*(?P<yout>{_ID})\[(?P<youtidx>[^\]]+)\]\s*=\s*"
    r"\((?P=lnsrc)\[(?P<lnsrc3>[^\]]+)\]\s*\+\s*-1\.0f\s*\*\s*(?P=mu)\[(?P=p)"
    r"\]\)\s*\*\s*"
    rf"(?P=invstd)\[(?P=p)\]\s*\*\s*(?P<w>{_ID})\[(?P=i3)\]\s*\+\s*(?P<b>{_ID})"
    r"\[(?P=i3)\];\n"
    + _amax_upd("(?P=yout)", "(?P=youtidx)")
    + r"[ \t]*\}\n"
    + _QUANT_TAIL_PAT
)

_LAYERNORM_QUANT_ROW_RE = re.compile(_LN_HEAD + _LN_BODY)
_RES_LAYERNORM_QUANT_ROW_RE = re.compile(
    _LN_HEAD
    + _for_hdr("i0", rf"-1\s*\+\s*(?P<dim0>{_ID})")
    + rf"[ \t]*(?P<resbuf>{_ID})\[(?P<resbufidx>[^\]]+)\]\s*=\s*"
    rf"(?P<rx>{_ID})\[(?P<rxidx>[^\]]+)\]\s*\+\s*"
    rf"(?P<res>{_ID})\[(?P<residx>[^\]]+)\];\n"
    + _LN_BODY
)
_EMBED_LAYERNORM_QUANT_ROW_RE = re.compile(
    _LN_HEAD
    + _for_hdr("i0", rf"-1\s*\+\s*(?P<dim0>{_ID})")
    + rf"[ \t]*(?P<embtmp>{_ID})\[(?P<embidx>[^\]]+)\]\s*=\s*\(\s*0\.0f\s*\+\s*"
    rf"(?P<weq>{_ID})\[(?P<weqidx>(?:[^\[\]]+|\[[^\]]*\])+)\]\s*\)\s*\*\s*"
    rf"(?P<wes>{_ID})\[(?P<tids>{_ID})\[(?P=p)\]\]\s*\+\s*(?P<pos>{_ID})"
    rf"\[(?P<posidx>[^\]]+)\]\s*\+\s*(?P<tt>{_ID})\[(?P=i0)\];\n"
    + _LN_BODY
)
#: A pragma for the loop below it, which goes with the loop when a call replaces it.
_LOOP_PRAGMA = r"(?:[ \t]*#pragma clang loop[^\n]*\n)?"
_PADE_GELU_LOOP_RE = re.compile(
    rf"(?m)^{_LOOP_PRAGMA}"
    rf"{_for_hdr('i0', f'(?P<n_hi>{_DIM_HI})', r'(?P<indent>[ \t]*)')}"
    rf"[ \t]*(?P<out>{_ID})\[(?P<oidx>[^\]]+)"
    rf"\]\s*=\s*{_GELU_RHS.format(x='x', xi='xidx')};"
)
_PADE_TANH_LOOP_RE = re.compile(
    rf"(?m)^{_LOOP_PRAGMA}"
    rf"{_for_hdr('i0', f'(?P<n_hi>{_DIM_HI})', r'(?P<indent>[ \t]*)')}"
    rf"[ \t]*(?P<out>{_ID})\[(?P<oidx>[^\]]+)\]\s*=\s*tanhf\((?P<x>{_ID})"
    r"\[(?P<xidx>[^\]]+)\]\);"
)
_GENERAL_TANH_LOOP_RE = re.compile(
    rf"(?m)^(?P<indent>[ \t]*)(?P<hdr>for\s*\(\s*int(?:32|64)_t\s+(?P<iv>{_ID})"
    rf"\s*=\s*0;\s*(?P=iv)\s*<=\s*(?:{_DIM_HI});\s*\+\+(?P=iv)\s*\))\n"
    r"(?P<body>(?:[ \t]*\{(?:\n(?![ \t]*for\b|[ \t]*if\b)[^\n]*)*\n[ \t]*\}|[ "
    r"\t]*(?!for\b|if\b)[^\n]*tanhf\([^\n]*))"
)


def _check_quant_tail_indices(m: re.Match[str], src_arr: str, dim: str, p: str) -> bool:
    acc_init = m.group("accsum") or m.group("accsum2")
    return (
        acc_init is not None
        and acc_init == m.group("accsum_use")
        and _dim_expr_from_hi(m.group("jq_hi")) == dim
        and _dim_expr_from_hi(m.group("js_hi")) == dim
        and m.group("qsrc") == src_arr
        and _idx_eq(m.group("xqidx"), f"{dim} * {p} + {m.group('jq')}")
        and _idx_eq(m.group("qsrcidx"), f"{dim} * {p} + {m.group('jq')}")
        and _idx_eq(m.group("xsidx"), f"{dim} * {p} + {m.group('js')}")
    )


def _expr_contains_tanh(expr: Any) -> bool:
    """Return True if ``expr`` calls ``tanh`` (walking AST safely without ``str``)."""
    stack: list[Any] = [expr]
    seen: set[int] = set()
    while stack:
        cur = stack.pop()
        if cur is None or isinstance(
            cur, int | float | bool | str | bytes | type | np.generic | np.dtype
        ):
            continue
        cid = id(cur)
        if cid in seen:
            continue
        seen.add(cid)
        fn = getattr(cur, "function", None)
        if fn is not None and getattr(fn, "name", None) == "tanh":
            return True
        if hasattr(cur, "body"):
            stack.append(cur.body)
        kids = getattr(cur, "children", None)
        if isinstance(kids, tuple):
            stack.extend(kids)
        elif callable(kids):
            stack.extend(kids())
        elif hasattr(cur, "parameters"):
            stack.extend(cur.parameters)
        elif hasattr(cur, "child"):
            stack.append(cur.child)
        elif hasattr(cur, "numerator") and hasattr(cur, "denominator"):
            stack.extend((cur.numerator, cur.denominator))
        elif hasattr(cur, "base") and hasattr(cur, "exponent"):
            stack.extend((cur.base, cur.exponent))
        elif hasattr(cur, "aggregate") and hasattr(cur, "index"):
            stack.append(cur.aggregate)
            idx = cur.index
            stack.extend(idx if isinstance(idx, tuple) else (idx,))
        elif (
            hasattr(cur, "condition") and hasattr(cur, "then") and hasattr(cur, "else_")
        ):
            stack.extend((cur.condition, cur.then, cur.else_))
        elif isinstance(cur, tuple | list):
            stack.extend(cur)
    return False


def _allow_standalone_pade_vec(term: Any) -> bool:
    """Return False when guards appear only on unrelated statements."""
    if term is None or len(getattr(term, "stmts", ())) <= 1:
        return True
    has_other_guard = False
    for stmt in term.stmts:
        if not (
            getattr(stmt, "guard", None) is not None
            or getattr(stmt, "path", ())
            or getattr(stmt, "unnarrowed", ())
        ):
            continue
        if _expr_contains_tanh(getattr(stmt, "expr", None)):
            return True
        has_other_guard = True
    return not has_other_guard


def _row_call(ind: str, p: str, nt: str, fn: str, args: str) -> str:
    return (
        f"{ind}for (int32_t {p} = 0; {p} < (int32_t)({nt}); ++{p})\n"
        f"{ind}  {fn}({args});"
    )


def _row_ptr(arr: str, p: str, dim: str) -> str:
    return f"{arr} + (size_t){p} * (size_t)({dim})"


def _lower_simd128_epilogues(
    c_body: str, *, fast_math: bool = False, term: Any = None
) -> str:
    """Lower dense fused row-quantizing epilogues and fast-math Pade GELU/tanh loops."""
    has_quant = "127.0f" in c_body
    has_tanh = "tanhf(" in c_body
    if not (has_quant or has_tanh):
        return c_body

    gelu_helper = (
        "loopty_wasm_gelu_quant_row_fast"
        if fast_math
        else "loopty_wasm_gelu_quant_row_exact"
    )

    def _check_ln(m: re.Match[str], src: str, p: str) -> str | None:
        d1, d2, d3 = (
            _dim_expr_from_hi(m.group("d1_hi")),
            _dim_expr_from_hi(m.group("d2_hi")),
            _dim_expr_from_hi(m.group("d3_hi")),
        )
        if d1 is None or d1 != d2 or d1 != d3:
            return None
        ok = (
            m.group("lnsrc") == src
            and _idx_eq(m.group("lnsrc1"), f"{d1} * {p} + {m.group('i1')}")
            and _idx_eq(m.group("lnsrc2"), f"{d1} * {p} + {m.group('i2')}")
            and _idx_eq(m.group("lnsrc3"), f"{d1} * {p} + {m.group('i3')}")
            and _idx_eq(m.group("youtidx"), f"{d1} * {p} + {m.group('i3')}")
            and _check_quant_tail_indices(m, m.group("yout"), d1, p)
        )
        return d1 if ok else None

    if has_quant:

        def _repl_embed_ln(m: re.Match[str]) -> str:
            p, nt, i0, embtmp, tids = (
                m.group("p"),
                m.group("nt"),
                m.group("i0"),
                m.group("embtmp"),
                m.group("tids"),
            )
            dim = _check_ln(m, embtmp, p)
            if (
                dim is None
                or m.group("dim0") != dim
                or not (
                    _idx_eq(m.group("embidx"), f"{dim} * {p} + {i0}")
                    and _idx_eq(m.group("posidx"), f"{dim} * {p} + {i0}")
                    and _idx_eq(m.group("weqidx"), f"{dim} * {tids}[{p}] + {i0}")
                )
            ):
                return m.group(0)
            return _row_call(
                m.group("indent"),
                p,
                nt,
                "loopty_wasm_embedding_i8_layernorm_quant_row",
                f"(int32_t)({dim}), {m.group('weq')} + (size_t){tids}[{p}] * (size_t)"
                f"({dim}), {m.group('wes')}[{tids}[{p}]], "
                f"{_row_ptr(m.group('pos'), p, dim)}, {m.group('tt')}, {m.group('w')},"
                f" {m.group('b')}, {m.group('inv_d')}, {m.group('eps')}, "
                f"{_row_ptr(embtmp, p, dim)}, {_row_ptr(m.group('yout'), p, dim)}, "
                f"{_row_ptr(m.group('xq'), p, dim)}, &({m.group('xscale')}[{p}]), "
                f"&({m.group('xsum')}[{p}])",
            )

        def _repl_ln(has_res: bool):
            def _sub(m: re.Match[str]) -> str:
                p, nt = m.group("p"), m.group("nt")
                src = m.group("resbuf") if has_res else m.group("lnsrc")
                dim = _check_ln(m, src, p)
                if dim is None:
                    return m.group(0)
                if has_res:
                    i0 = m.group("i0")
                    if m.group("dim0") != dim or not (
                        _idx_eq(m.group("resbufidx"), f"{dim} * {p} + {i0}")
                        and _idx_eq(m.group("rxidx"), f"{dim} * {p} + {i0}")
                        and _idx_eq(m.group("residx"), f"{dim} * {p} + {i0}")
                    ):
                        return m.group(0)
                    a0, a1 = (
                        _row_ptr(m.group("rx"), p, dim),
                        _row_ptr(m.group("res"), p, dim),
                    )
                else:
                    a0, a1 = _row_ptr(src, p, dim), "(float const *)0"
                return _row_call(
                    m.group("indent"),
                    p,
                    nt,
                    "loopty_wasm_layernorm_quant_row",
                    f"(int32_t)({dim}), {a0}, {a1}, {m.group('w')}, {m.group('b')}, "
                    f"{m.group('inv_d')}, {m.group('eps')}, "
                    f"{_row_ptr(m.group('yout'), p, dim)}, "
                    f"{_row_ptr(m.group('xq'), p, dim)}, &({m.group('xscale')}[{p}]), "
                    f"&({m.group('xsum')}[{p}])",
                )

            return _sub

        def _repl_gelu_quant(m: re.Match[str]) -> str:
            p, nt, dim = (
                m.group("p"),
                m.group("nt"),
                _dim_expr_from_hi(m.group("jg_hi")),
            )
            if dim is None or not (
                _idx_eq(m.group("xidx"), f"{dim} * {p} + {m.group('jg')}")
                and _idx_eq(m.group("tmpidx"), f"{dim} * {p} + {m.group('jg')}")
                and _check_quant_tail_indices(m, m.group("tmp"), dim, p)
            ):
                return m.group(0)
            return _row_call(
                m.group("indent"),
                p,
                nt,
                gelu_helper,
                f"(int32_t)({dim}), {_row_ptr(m.group('x'), p, dim)}, "
                f"{_row_ptr(m.group('tmp'), p, dim)}, "
                f"{_row_ptr(m.group('xq'), p, dim)}, &({m.group('xscale')}[{p}]), "
                f"&({m.group('xsum')}[{p}])",
            )

        def _repl_fused_gelu_quant(m: re.Match[str]) -> str:
            p1, nt = m.group("p1"), m.group("nt")
            p3, p4 = (m.groupdict().get(name) or p1 for name in ("p3", "p4"))
            d1, d2, d3 = (
                _dim_expr_from_hi(m.group("d1_hi")),
                _dim_expr_from_hi(m.group("d2_hi")),
                _dim_expr_from_hi(m.group("d3_hi")),
            )
            if (
                d1 is None
                or d1 != d2
                or d1 != d3
                or not (
                    _idx_eq(m.group("x1idx"), f"{d1} * {p1} + {m.group('j1')}")
                    and _idx_eq(m.group("x2idx"), f"{d1} * {p3} + {m.group('j2')}")
                    and _idx_eq(m.group("xqidx"), f"{d1} * {p3} + {m.group('j2')}")
                    and _idx_eq(m.group("xsidx"), f"{d1} * {p4} + {m.group('j3')}")
                )
            ):
                return m.group(0)
            return _row_call(
                m.group("indent"),
                p1,
                nt,
                gelu_helper,
                f"(int32_t)({d1}), {_row_ptr(m.group('x'), p1, d1)}, (float *)0, "
                f"{_row_ptr(m.group('xq'), p1, d1)}, &({m.group('xscale')}[{p1}]), "
                f"&({m.group('xsum')}[{p1}])",
            )

        def _repl_quant(m: re.Match[str]) -> str:
            p, nt, dim = (
                m.group("p"),
                m.group("nt"),
                _dim_expr_from_hi(m.group("ja_hi")),
            )
            x_arr = m.group("x") or m.group("x2") or m.group("x3")
            xidx = m.group("xidx") or m.group("xidx2") or m.group("xidx3")
            if (
                dim is None
                or x_arr is None
                or xidx is None
                or not (
                    _idx_eq(xidx, f"{dim} * {p} + {m.group('ja')}")
                    and _check_quant_tail_indices(m, x_arr, dim, p)
                )
            ):
                return m.group(0)
            return _row_call(
                m.group("indent"),
                p,
                nt,
                "loopty_wasm_quant_row_i8",
                f"(int32_t)({dim}), {_row_ptr(x_arr, p, dim)}, "
                f"{_row_ptr(m.group('xq'), p, dim)}, &({m.group('xscale')}[{p}]), "
                f"&({m.group('xsum')}[{p}])",
            )

        if "sqrtf(" in c_body:
            c_body = _EMBED_LAYERNORM_QUANT_ROW_RE.sub(_repl_embed_ln, c_body)
            c_body = _RES_LAYERNORM_QUANT_ROW_RE.sub(_repl_ln(True), c_body)
            c_body = _LAYERNORM_QUANT_ROW_RE.sub(_repl_ln(False), c_body)
        if has_tanh:
            c_body = _GELU_QUANT_ROW_RE.sub(_repl_gelu_quant, c_body)
            for pattern in _FUSED_GELU_QUANT_RES:
                c_body = pattern.sub(_repl_fused_gelu_quant, c_body)
        c_body = _QUANT_ROW_I8_RE.sub(_repl_quant, c_body)

    if fast_math and "tanhf(" in c_body and _allow_standalone_pade_vec(term):

        def _repl_vec(helper: str):
            def _sub(m: re.Match[str]) -> str:
                i0, n_expr = m.group("i0"), _dim_expr_from_hi(m.group("n_hi"))
                if n_expr is None:
                    return m.group(0)
                obase, xbase = (
                    _strip_linear_var(m.group("oidx"), i0, 1),
                    _strip_linear_var(m.group("xidx"), i0, 1),
                )
                if obase is None or xbase is None:
                    return m.group(0)
                return (
                    f"{m.group('indent')}{helper}((int32_t)({n_expr}), "
                    f"&({m.group('x')}[{xbase}]), &({m.group('out')}[{obase}]));"
                )

            return _sub

        c_body = _PADE_GELU_LOOP_RE.sub(_repl_vec("loopty_wasm_pade_gelu_vec"), c_body)
        c_body = _PADE_TANH_LOOP_RE.sub(_repl_vec("loopty_wasm_pade_tanh_vec"), c_body)
        if (
            "loopty_wasm_pade_gelu_vec(" in c_body
            and "loopty_wasm_quant_row_i8(" in c_body
        ):

            def _repl_seq(m: re.Match[str]) -> str:
                p1, nt, dim = m.group("p1"), m.group("nt"), m.group("dim")
                if (m.group("dim_if") and m.group("dim_if") != dim) or not (
                    _idx_eq(m.group("xbase"), f"{dim} * {p1}")
                    and _idx_eq(m.group("hbase"), f"{dim} * {p1}")
                ):
                    return m.group(0)
                return _row_call(
                    m.group("indent"),
                    p1,
                    nt,
                    "loopty_wasm_gelu_quant_row_fast",
                    f"(int32_t)({dim}), {_row_ptr(m.group('x'), p1, dim)}, "
                    f"{_row_ptr(m.group('h'), p1, dim)}, "
                    f"{_row_ptr(m.group('xq'), p1, dim)}, &({m.group('xscale')}[{p1}])"
                    f", &({m.group('xsum')}[{p1}])",
                )

            c_body = _SEQ_GELU_THEN_QUANT_RE.sub(_repl_seq, c_body)

        if "tanhf(" in c_body:

            def _repl_gen_tanh(m: re.Match[str]) -> str:
                body = m.group("body")
                if "tanhf(" not in body:
                    return m.group(0)
                ind = m.group("indent")
                new_body = body.replace("tanhf(", "loopty_wasm_pade_tanh_scalar(")
                prev = c_body[: m.start()].rstrip("\n").rsplit("\n", 1)[-1].strip()
                if prev.startswith("#pragma clang loop vectorize"):
                    return f"{ind}{m.group('hdr')}\n{new_body}"
                return (
                    f"{ind}#pragma clang loop vectorize(enable) vectorize_width(4)\n"
                    f"{ind}{m.group('hdr')}\n{new_body}"
                )

            c_body = _GENERAL_TANH_LOOP_RE.sub(_repl_gen_tanh, c_body)
    return c_body


_TPL_KIND_RULES: tuple[tuple[tuple[str, ...], str], ...] = (
    (
        ("loopty_wasm_w7a8_gemm_4x2_r4k16(", "loopty_wasm_w7a8_gemm_4x2_r4k("),
        "wasm_w7a8_gemm",
    ),
    (
        ("loopty_wasm_embedding_i8_layernorm_quant_row(",),
        "wasm_simd_embedding_layernorm_quant",
    ),
    (("loopty_wasm_layernorm_quant_row(",), "wasm_simd_layernorm_quant_row"),
    (
        ("loopty_wasm_gelu_quant_row_fast(", "loopty_wasm_gelu_quant_row_exact("),
        "wasm_simd_gelu_quant_row",
    ),
    (("loopty_wasm_quant_row_i8(",), "wasm_simd_quant_row_i8"),
    (("loopty_wasm_pade_gelu_vec(",), "wasm_simd_pade_gelu"),
    (
        ("loopty_wasm_pade_tanh_vec(", "loopty_wasm_pade_tanh_scalar("),
        "wasm_simd_pade_tanh",
    ),
    (
        ("loopty_wasm_dot4_u4_i8_32_kbatch(", "loopty_wasm_dot4_i8_32_kbatch("),
        "wasm_kbatch",
    ),
    (
        ("loopty_wasm_dot4_u4_i8_32_batch(", "loopty_wasm_dot4_i8_32_batch("),
        "wasm_simd_dot4_batch",
    ),
    (("loopty_wasm_dot4_",), "wasm_simd_dot4"),
)


def _detect_template_kind(c_body: str) -> str:
    return next(
        (
            kind
            for needles, kind in _TPL_KIND_RULES
            if any(n in c_body for n in needles)
        ),
        "wasm_simd_dot",
    )


def _lower_simd128_dot_idioms(
    c_body: str,
    *,
    simd128: bool = True,
    fast_math: bool = False,
    term: Any = None,
    export_name: str | None = None,
    schedule: Any = None,
) -> str:
    """Lower dense int8/Q4/W7A8 dot loops and epilogues to Wasm SIMD128 helpers.

    For GELU, tanh, per-row int8 quantization, LayerNorm+quantization, and
    embedding+LayerNorm+quantization kernels, recognizes the shape directly from
    the Loopty ``Term`` before matching C text (#921). Enforces the TCB
    domain-contract gate whenever any dense template fires.
    """
    if not simd128:
        return c_body

    # 1. Structured Term-based recognition (immune to C-text formatting/order)
    if term is not None:
        from loopty.backends.wasm.recognize import (
            recognize_wasm_lowering,
            replace_c_function_body,
        )

        match = recognize_wasm_lowering(
            schedule if schedule is not None else term,
            simd128=simd128,
            fast_math=fast_math,
        )
        if match is not None:
            replaced = replace_c_function_body(c_body, match, fast_math=fast_math)
            if replaced is not None:
                from loopty.verify.tcb_gate import verify_template_domain_contract

                verify_template_domain_contract(
                    term,
                    template_name=(
                        f"{match.kind}:{export_name}" if export_name else match.kind
                    ),
                    supported_masks=("dense",),
                    allow_guards=False,
                )
                return replaced

    # 2. Dot-product fusion, W7A8 GEMM, and raw-C fallback (e.g. when term=None)
    rewritten = _lower_dot_idioms_core(c_body)
    rewritten = _lower_simd128_w7a8_gemm(rewritten)
    rewritten = _lower_simd128_epilogues(rewritten, fast_math=fast_math, term=term)
    if rewritten != c_body and term is not None:
        from loopty.verify.tcb_gate import verify_template_domain_contract

        tpl_kind = _detect_template_kind(rewritten)
        verify_template_domain_contract(
            term,
            template_name=f"{tpl_kind}:{export_name}" if export_name else tpl_kind,
            supported_masks=("dense",),
            allow_guards=False,
        )
    return rewritten
