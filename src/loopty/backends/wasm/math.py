"""Freestanding Wasm32 math implementations and SIMD128 preamble builder."""

from __future__ import annotations

import re

# ---------------------------------------------------------------------------
# Freestanding Wasm32 math dependency graph & parameterized C99 templates
# ---------------------------------------------------------------------------

_BASE_DEPS_SPEC = (
    "sqrt fabs floor ceil trunc rint copysign fmax fmin exp log sin cos "
    "exp2:exp expm1:exp,fabs log2:log log10:log log1p:log,fabs tan:sin,cos "
    "tanh:exp,fabs sinh:exp cosh:exp pow:exp,log,floor,fabs hypot:sqrt,fabs "
    "atan:fabs atan2:atan,fabs asin:atan2,sqrt acos:atan2,sqrt"
)

_MATH_DEPS: dict[str, tuple[str, ...]] = {}
for _tok in _BASE_DEPS_SPEC.split():
    _base, _, _raw = _tok.partition(":")
    _deps = tuple(_raw.split(",")) if _raw else ()
    _MATH_DEPS[f"{_base}f"] = tuple(f"{d}f" for d in _deps)
    _MATH_DEPS[_base] = _deps

_FAST_MATH_DELEGATED = frozenset({"expf", "exp2f", "tanhf"})

_MATH_SYM_RE = re.compile(
    rf"\b({'|'.join(sorted(_MATH_DEPS, key=len, reverse=True))})\s*\("
)


def _horner(var: str, coeffs: tuple[str, ...]) -> str:
    expr = coeffs[-1]
    for c in reversed(coeffs[:-1]):
        expr = f"{c} + {var} * ({expr})"
    return expr


def _build_math_impls() -> dict[str, str]:
    impls: dict[str, str] = {}
    for fn in ("sqrt", "fabs", "floor", "ceil", "trunc", "rint"):
        impls[f"{fn}f"] = (
            f"static inline float {fn}f(float x) {{ return __builtin_{fn}f(x); }}"
        )
        impls[fn] = (
            f"static inline double {fn}(double x) {{ return __builtin_{fn}(x); }}"
        )
    for sfx, ty, one, zero, half, pi, pi2, inf, nan in (
        (
            "f",
            "float",
            "1.0f",
            "0.0f",
            "0.5f",
            "3.1415926535897932f",
            "1.5707963267948966f",
            "__builtin_inff()",
            '__builtin_nanf("")',
        ),
        (
            "",
            "double",
            "1.0",
            "0.0",
            "0.5",
            "3.14159265358979323846",
            "1.57079632679489661923",
            "__builtin_inf()",
            '__builtin_nan("")',
        ),
    ):
        def _fn(name: str, args: str, body: str) -> str:
            return f"static inline {ty} {name}{sfx}({args}) {{ return {body}; }}"

        for nm, args, body in (
            ("copysign", f"{ty} x, {ty} y", f"__builtin_copysign{sfx}(x, y)"),
            ("fmax", f"{ty} a, {ty} b", "(a >= b || b != b) ? a : b"),
            ("fmin", f"{ty} a, {ty} b", "(a <= b || b != b) ? a : b"),
            ("tan", f"{ty} x", f"sin{sfx}(x) / cos{sfx}(x)"),
            ("sinh", f"{ty} x", f"{half} * (exp{sfx}(x) - exp{sfx}(-x))"),
            ("cosh", f"{ty} x", f"{half} * (exp{sfx}(x) + exp{sfx}(-x))"),
            ("asin", f"{ty} x", f"atan2{sfx}(x, sqrt{sfx}({one} - x * x))"),
            ("acos", f"{ty} x", f"atan2{sfx}(sqrt{sfx}({one} - x * x), x)"),
            ("log2", f"{ty} x", f"log{sfx}(x) * 1.44269504088896340736{sfx}"),
            ("log10", f"{ty} x", f"log{sfx}(x) * 0.434294481903251827651{sfx}"),
        ):
            impls[f"{nm}{sfx}"] = _fn(nm, args, body)
        impls[f"pow{sfx}"] = (
            f"static inline {ty} pow{sfx}({ty} a, {ty} b) {{\n"
            f"  if (b == {zero}) return {one};\n"
            f"  if (a == {zero}) return b > {zero} ? {zero} : {inf};\n"
            f"  if (a < {zero}) {{\n"
            f"    {ty} bi = floor{sfx}(b);\n"
            f"    if (bi == b) {{\n"
            f"      {ty} r = exp{sfx}(b * log{sfx}(fabs{sfx}(a)));\n"
            f"      return (((int64_t)bi) & 1) ? -r : r;\n"
            f"    }}\n    return {nan};\n  }}\n"
            f"  return exp{sfx}(b * log{sfx}(a));\n}}"
        )
        impls[f"hypot{sfx}"] = (
            f"static inline {ty} hypot{sfx}({ty} x, {ty} y) {{\n"
            f"  {ty} ax = fabs{sfx}(x), ay = fabs{sfx}(y);\n"
            f"  {ty} hi = ax > ay ? ax : ay, lo = ax > ay ? ay : ax;\n"
            f"  if (hi == {zero}) return {zero};\n"
            f"  {ty} r = lo / hi;\n"
            f"  return hi * sqrt{sfx}({one} + r * r);\n}}"
        )
        impls[f"atan2{sfx}"] = (
            f"static inline {ty} atan2{sfx}({ty} y, {ty} x) {{\n"
            f"  if (x > {zero}) return atan{sfx}(y / x);\n"
            f"  if (x < {zero}) return y >= {zero}\n"
            f"      ? atan{sfx}(y / x) + {pi} : atan{sfx}(y / x) - {pi};\n"
            f"  if (y > {zero}) return {pi2};\n"
            f"  if (y < {zero}) return -{pi2};\n"
            f"  return {zero};\n}}"
        )

    impls["expm1f"] = (
        "static inline float expm1f(float x) {\n"
        "  if (fabsf(x) < 1e-4f) return x + 0.5f * x * x;\n"
        "  return expf(x) - 1.0f;\n}"
    )
    impls["expm1"] = (
        "static inline double expm1(double x) {\n"
        "  if (fabs(x) < 1e-5) return x + 0.5 * x * x + (1.0 / 6.0) * x * x * x;\n"
        "  return exp(x) - 1.0;\n}"
    )
    impls["log1pf"] = (
        "static inline float log1pf(float x) {\n"
        "  if (fabsf(x) < 1e-4f) return x - 0.5f * x * x;\n"
        "  return logf(1.0f + x);\n}"
    )
    impls["log1p"] = (
        "static inline double log1p(double x) {\n"
        "  if (fabs(x) < 1e-5) return x - 0.5 * x * x + (1.0 / 3.0) * x * x * x;\n"
        "  return log(1.0 + x);\n}"
    )
    impls["exp2"] = (
        "static inline double exp2(double x) "
        "{ return exp(x * 0.693147180559945309417); }"
    )
    impls["tanh"] = (
        "static inline double tanh(double x) {\n"
        "  double ax = fabs(x), e = exp(-2.0 * ax), r = (1.0 - e) / (1.0 + e);\n"
        "  return x < 0.0 ? -r : r;\n}"
    )

    exp_poly = _horner(
        "r",
        (
            "1.0",
            "1.0",
            "0.5",
            "1.0/6.0",
            "1.0/24.0",
            "1.0/120.0",
            "1.0/720.0",
            "1.0/5040.0",
            "1.0/40320.0",
            "1.0/362880.0",
            "1.0/3628800.0",
            "1.0/39916800.0",
        ),
    )
    impls["exp"] = (
        "static inline double exp(double x) {\n"
        "  if (x > 709.782712893384) return __builtin_inf();\n"
        "  if (x < -708.3964185322641) return 0.0;\n"
        "  double kf = __builtin_rint(x * 1.44269504088896340736);\n"
        "  int64_t k = (int64_t)kf;\n"
        "  double r = (x - kf * 0.69314718036912381649)"
        " - kf * 1.90821492927058770002e-10;\n"
        f"  double p = {exp_poly};\n"
        "  union { uint64_t u; double d; } scale;\n"
        "  scale.u = (uint64_t)(k + 1023) << 52;\n"
        "  return p * scale.d;\n}"
    )

    for sfx, ty, uty, ity, sh, msk, bmask, bias, s1, poly, ln2, inf, nan in (
        (
            "f",
            "float",
            "uint32_t",
            "int32_t",
            "23",
            "0xFFu",
            "0x007FFFFFu",
            "0x3F800000u",
            "127",
            _horner(
                "u2", ("1.0f", "0.33333334f", "0.2f", "0.14285715f", "0.11111111f")
            ),
            "0.6931471805599453f",
            "__builtin_inff()",
            '__builtin_nanf("")',
        ),
        (
            "",
            "double",
            "uint64_t",
            "int64_t",
            "52",
            "0x7FFull",
            "0x000FFFFFFFFFFFFFull",
            "0x3FF0000000000000ull",
            "1023",
            _horner(
                "u2",
                (
                    "1.0",
                    "1.0/3.0",
                    "1.0/5.0",
                    "1.0/7.0",
                    "1.0/9.0",
                    "1.0/11.0",
                    "1.0/13.0",
                    "1.0/15.0",
                    "1.0/17.0",
                ),
            ),
            "0.693147180559945309417",
            "__builtin_inf()",
            '__builtin_nan("")',
        ),
    ):
        one, zero, half, sq2 = (
            f"1.0{sfx}",
            f"0.0{sfx}",
            f"0.5{sfx}",
            f"1.4142135623730950488{sfx}",
        )
        impls[f"log{sfx}"] = (
            f"static inline {ty} log{sfx}({ty} x) {{\n"
            f"  if (x <= {zero}) return x == {zero} ? -{inf} : {nan};\n"
            f"  union {{ {ty} f; {uty} u; }} v; v.f = x;\n"
            f"  {ity} e = ({ity})((v.u >> {sh}) & {msk}) - {s1};\n"
            f"  v.u = (v.u & {bmask}) | {bias}; {ty} m = v.f;\n"
            f"  if (m > {sq2}) {{ m *= {half}; e += 1; }}\n"
            f"  {ty} u = (m - {one}) / (m + {one}), u2 = u * u;\n"
            f"  return 2.0{sfx} * u * ({poly}) + ({ty})e * {ln2};\n}}"
        )

    for sfx, ty, ity, inv_p2, p2_hi, p2_lo, s_poly, c_poly in (
        (
            "f",
            "float",
            "int32_t",
            "0.6366197723675814f",
            "1.570796012878418f",
            "3.1391647326017846e-7f",
            _horner(
                "r2",
                (
                    "1.0f",
                    "-0.16666667f",
                    "0.0083333338f",
                    "-0.0001984127f",
                    "2.7557319e-6f",
                ),
            ),
            _horner(
                "r2",
                ("1.0f", "-0.5f", "0.041666668f", "-0.0013888889f", "2.4801587e-5f"),
            ),
        ),
        (
            "",
            "double",
            "int64_t",
            "0.636619772367581343076",
            "1.57079632673412561417",
            "6.07710050650619224932e-11",
            _horner(
                "r2",
                (
                    "1.0",
                    "-1.0/6.0",
                    "1.0/120.0",
                    "-1.0/5040.0",
                    "1.0/362880.0",
                    "-1.0/39916800.0",
                    "1.0/6227020800.0",
                ),
            ),
            _horner(
                "r2",
                (
                    "1.0",
                    "-0.5",
                    "1.0/24.0",
                    "-1.0/720.0",
                    "1.0/40320.0",
                    "-1.0/3628800.0",
                    "1.0/479001600.0",
                ),
            ),
        ),
    ):
        for fn, q_shift in (("sin", ""), ("cos", " + 1")):
            impls[f"{fn}{sfx}"] = (
                f"static inline {ty} {fn}{sfx}({ty} x) {{\n"
                f"  {ty} qf = __builtin_rint{sfx}(x * {inv_p2});\n"
                f"  {ity} q = ({ity})qf{q_shift};\n"
                f"  {ty} r = (x - qf * {p2_hi}) - qf * {p2_lo}, r2 = r * r;\n"
                f"  {ty} s = r * ({s_poly}), c = {c_poly};\n"
                f"  {ty} v = (q & 1) ? c : s;\n"
                f"  return (q & 2) ? -v : v;\n}}"
            )

    for sfx, ty, pi2, coeffs in (
        (
            "f",
            "float",
            "1.5707963267948966f",
            (
                "0.99999902f",
                "-0.33329856f",
                "0.19946536f",
                "-0.13908534f",
                "0.09642004f",
                "-0.055909886f",
                "0.021861229f",
                "-0.004054058f",
            ),
        ),
        (
            "",
            "double",
            "1.57079632679489661923",
            (
                "0.999999999999998",
                "-0.3333333333332993",
                "0.19999999998764832",
                "-0.14285714102825545",
                "0.11111109789805105",
                "-0.09090887133436507",
                "0.07692295383718723",
                "-0.06666318089169392",
                "0.058772703698290475",
                "-0.0521707038968274",
                "0.044895863157820366",
                "-0.03300055320055794",
            ),
        ),
    ):
        poly = _horner("t2", coeffs)
        impls[f"atan{sfx}"] = (
            f"static inline {ty} atan{sfx}({ty} x) {{\n"
            f"  {ty} ax = fabs{sfx}(x); int inv = ax > 1.0{sfx};\n"
            f"  {ty} t = inv ? (1.0{sfx} / ax) : ax, t2 = t * t;\n"
            f"  {ty} r = t * ({poly});\n"
            f"  if (inv) r = {pi2} - r;\n"
            f"  return x < 0.0{sfx} ? -r : r;\n}}"
        )
    return impls


_MATH_IMPLS: dict[str, str] = _build_math_impls()

_STD_PREAMBLE_HEAD = (
    "#include <stdint.h>",
    "#include <stdbool.h>",
    "#include <stddef.h>",
    "#include <float.h>",
    "#include <limits.h>",
)

_STD_PREAMBLE_MACROS = (
    "",
    "#ifndef INFINITY",
    "#define INFINITY (__builtin_inff())",
    "#endif",
    "#ifndef NAN",
    '#define NAN (__builtin_nanf(""))',
    "#endif",
    "#ifndef M_PI",
    "#define M_PI 3.14159265358979323846",
    "#endif",
    "#ifndef isfinite",
    "#define isfinite(x) __builtin_isfinite(x)",
    "#endif",
    "#ifndef isnan",
    "#define isnan(x) __builtin_isnan(x)",
    "#endif",
    "#ifndef isinf",
    "#define isinf(x) __builtin_isinf(x)",
    "#endif",
)


def _needed_math_symbols(c_source: str) -> list[str]:
    """Return topologically ordered freestanding math functions referenced in C."""
    needed = set(_MATH_SYM_RE.findall(c_source))
    queue = list(needed)
    while queue:
        for dep in _MATH_DEPS.get(queue.pop(), ()):
            if dep not in needed:
                needed.add(dep)
                queue.append(dep)
    ordered: list[str] = []
    visited: set[str] = set()

    def visit(name: str) -> None:
        if name in visited:
            return
        visited.add(name)
        for dep in _MATH_DEPS.get(name, ()):
            if dep in needed:
                visit(dep)
        ordered.append(name)

    for sym in sorted(needed):
        visit(sym)
    return ordered


def _build_math_preamble(
    c_source: str,
    *,
    relaxed_simd: bool = False,
    relaxed_dot_mode: str = "auto",
) -> str:
    from loopty.backends.wasm import simd128 as _s
    from loopty.backends.wasm import w7a8 as _w

    if relaxed_dot_mode not in ("auto", "i16x8", "i32x4"):
        raise ValueError(
            f"unknown relaxed_dot_mode {relaxed_dot_mode!r}; "
            "expected 'auto', 'i16x8', or 'i32x4'"
        )

    def _has(fn: str) -> bool:
        return f"loopty_wasm_{fn}(" in c_source

    u_dot_i8, u_dot_q4 = _has("dot_i8_32"), _has("dot_q4_i8_32")
    u_dot_u4_32, u_dot_u4_64 = _has("dot_u4_i8_32"), _has("dot_u4_i8_64")
    u_dot4_u4_32, u_dot4_u4_64 = _has("dot4_u4_i8_32_acc"), _has("dot4_u4_i8_64_acc")
    u_dot4_i8 = _has("dot4_i8_32_acc")
    u_dot4_u4_batch, u_dot4_i8_batch = (
        _has("dot4_u4_i8_32_batch"),
        _has("dot4_i8_32_batch"),
    )
    u_dot4_u4_kbatch, u_dot4_i8_kbatch = (
        _has("dot4_u4_i8_32_kbatch"),
        _has("dot4_i8_32_kbatch"),
    )
    u_w7a8_r4k16, u_w7a8_r4k = _has("w7a8_gemm_4x2_r4k16"), _has("w7a8_gemm_4x2_r4k")
    u_embed_ln = _has("embedding_i8_layernorm_quant_row")
    u_ln = _has("layernorm_quant_row") or u_embed_ln
    u_gelu_fast, u_gelu_exact = (
        _has("gelu_quant_row_fast"),
        _has("gelu_quant_row_exact"),
    )
    u_quant_row = _has("quant_row_i8")
    u_quant_amax = u_quant_row or u_ln or u_gelu_fast or u_gelu_exact
    u_pade_gelu_vec, u_pade_tanh_vec = _has("pade_gelu_vec"), _has("pade_tanh_vec")
    u_pade_tanh_scalar = _has("pade_tanh_scalar")
    u_pade_gelu = u_gelu_fast or u_pade_gelu_vec
    u_pade_tanh = u_pade_gelu or u_pade_tanh_vec
    u_f32x4 = u_pade_tanh or u_quant_amax or u_quant_row or u_ln or u_embed_ln

    extra_refs = (
        ("rintf( fabsf(" if u_quant_amax else "")
        + (" sqrtf(" if u_ln else "")
        + (" tanhf(" if u_gelu_exact else "")
    )
    symbols = _needed_math_symbols(
        f"{c_source}\n{extra_refs}" if extra_refs else c_source
    )

    use_i32_dot32 = relaxed_simd and relaxed_dot_mode == "i32x4"
    if u_dot4_u4_kbatch and (not relaxed_simd or use_i32_dot32):
        u_dot4_u4_batch = True
    if u_dot4_i8_kbatch and not relaxed_simd:
        u_dot4_i8_batch = True

    any_dot = any(
        (
            u_dot_i8,
            u_dot_q4,
            u_dot_u4_32,
            u_dot_u4_64,
            u_dot4_u4_32,
            u_dot4_u4_64,
            u_dot4_i8,
            u_dot4_u4_batch,
            u_dot4_i8_batch,
            u_dot4_u4_kbatch,
            u_dot4_i8_kbatch,
            u_w7a8_r4k16,
            u_w7a8_r4k,
        )
    )
    uses_simd = any_dot or u_f32x4 or ("wasm_" in c_source)
    parts: list[str] = list(_STD_PREAMBLE_HEAD)
    if uses_simd:
        parts.append("#include <wasm_simd128.h>")
    parts.extend(_STD_PREAMBLE_MACROS)

    if symbols:
        parts.extend(["", "/* Freestanding Wasm32 math helpers (no libm required) */"])
        fast_syms = [s for s in symbols if s in _FAST_MATH_DELEGATED]
        emitted_fast = False
        for sym in symbols:
            if sym in _FAST_MATH_DELEGATED:
                if not emitted_fast:
                    from loopty.backends.fast_math import (
                        MathPolicy,
                        freestanding_math_preamble,
                    )

                    policy = MathPolicy(
                        exactness="approx",
                        target="wasm",
                        allow_fma=True,
                        fast_transcendentals=True,
                        max_ulp_bound=4.0,
                    )
                    fm = freestanding_math_preamble(
                        policy, fast_syms, name_prefix=""
                    ).strip()
                    if fm:
                        parts.append(fm)
                    emitted_fast = True
                continue
            parts.append(_MATH_IMPLS[sym])

    mode_note = "Relaxed SIMD" if relaxed_simd else "portable SIMD128"
    if any_dot:
        parts.extend(
            ["", f"/* Freestanding Wasm {mode_note} block dot-product helpers */"]
        )
        any_dot4_u4_32 = u_dot4_u4_32 or u_dot4_u4_batch or u_dot4_u4_kbatch
        if (
            u_dot4_i8
            or u_dot4_i8_batch
            or u_dot4_i8_kbatch
            or u_dot4_u4_64
            or u_w7a8_r4k16
            or u_w7a8_r4k
            or (any_dot4_u4_32 and (not relaxed_simd or use_i32_dot32))
        ):
            parts.append(_s._WASM_SIMD_HSUM4_I32X4)
        if any_dot4_u4_32 and relaxed_simd and not use_i32_dot32:
            parts.append(_s._WASM_SIMD_HSUM4_I16X8_TO_I32X4)

        if u_dot_i8 or u_dot_q4 or u_dot_u4_32 or u_dot_u4_64:
            from loopty.backends.dot_isa import DotSpec, emit_isa_dot_helper

            u4_isa = "wasm_relaxed_simd" if relaxed_simd else "wasm_simd128"
            dot_specs = (
                (
                    u_dot_i8,
                    "loopty_wasm_dot_i8_32",
                    DotSpec((-128, 127), (-128, 127), 32, isa="wasm_simd128"),
                ),
                (
                    u_dot_q4,
                    "loopty_wasm_dot_q4_i8_32",
                    DotSpec(
                        (-128, 127),
                        (-8, 7),
                        32,
                        isa="wasm_simd128",
                        packed_nibble=True,
                        nibble_bias=-8,
                    ),
                ),
                (
                    u_dot_u4_32,
                    "loopty_wasm_dot_u4_i8_32",
                    DotSpec(
                        (-128, 127),
                        (0, 15),
                        32,
                        isa=u4_isa,
                        packed_nibble=True,
                        nibble_bias=0,
                        relaxed_dot_mode=relaxed_dot_mode,
                    ),
                ),
                (
                    u_dot_u4_64,
                    "loopty_wasm_dot_u4_i8_64",
                    DotSpec(
                        (-128, 127),
                        (0, 15),
                        64,
                        isa=u4_isa,
                        packed_nibble=True,
                        nibble_bias=0,
                        relaxed_dot_mode=relaxed_dot_mode,
                    ),
                ),
            )
            for flag, fn_name, spec in dot_specs:
                if flag:
                    parts.append(emit_isa_dot_helper(spec, fn_name=fn_name))

        u4_mode = (
            "portable"
            if not relaxed_simd
            else ("relaxed_i32" if use_i32_dot32 else "relaxed")
        )
        helper_table = (
            (u_dot4_u4_32, _s._DOT4_U4_32_TABLE[(u4_mode, False)]),
            (u_dot4_u4_64, _s._DOT4_U4_64_TABLE[relaxed_simd]),
            (u_dot4_i8, _s._DOT4_I8_32_TABLE[(relaxed_simd, False)]),
            (u_dot4_u4_batch, _s._DOT4_U4_32_TABLE[(u4_mode, True)]),
            (u_dot4_i8_batch, _s._DOT4_I8_32_TABLE[(relaxed_simd, True)]),
            (
                u_dot4_u4_kbatch,
                _s._WASM_SIMD_DOT4_U4_I8_32_KBATCH_RELAXED
                if (relaxed_simd and not use_i32_dot32)
                else _s._WASM_SIMD_DOT4_U4_I8_32_KBATCH_WRAPPER,
            ),
            (
                u_dot4_i8_kbatch,
                _s._WASM_SIMD_DOT4_I8_32_KBATCH_RELAXED
                if relaxed_simd
                else _s._WASM_SIMD_DOT4_I8_32_KBATCH_PORTABLE,
            ),
            (u_w7a8_r4k16, _w._W7A8_GEMM_TABLE[(True, relaxed_simd)]),
            (u_w7a8_r4k, _w._W7A8_GEMM_TABLE[(False, relaxed_simd)]),
        )
        parts.extend(code for flag, code in helper_table if flag)

    if u_pade_tanh_scalar:
        parts.extend(
            [
                "",
                "/* Freestanding Wasm Padé [13/6] tanh helper "
                "(SIMD auto-vectorizable) */",
                _w._WASM_SIMD_PADE_TANH_SCALAR,
            ]
        )
    if u_f32x4:
        parts.extend(
            [
                "",
                f"/* Freestanding Wasm {mode_note} "
                "Padé activation & quant epilogues */",
                _w._WASM_SIMD_F32X4_RELAXED_MACROS
                if relaxed_simd
                else _w._WASM_SIMD_F32X4_PORTABLE_MACROS,
            ]
        )
        epilogue_table = (
            (u_pade_tanh, _w._WASM_SIMD_PADE_TANH_F32X4),
            (u_pade_gelu, _w._WASM_SIMD_PADE_GELU_F32X4),
            (u_pade_tanh_vec, _w._WASM_SIMD_PADE_TANH_VEC),
            (u_pade_gelu_vec, _w._WASM_SIMD_PADE_GELU_VEC),
            (u_quant_amax, _w._WASM_SIMD_QUANT_ROW_I8_FROM_AMAX),
            (u_quant_row, _w._WASM_SIMD_QUANT_ROW_I8),
            (u_ln, _w._WASM_SIMD_LAYERNORM_QUANT_ROW),
            (u_gelu_fast, _w._WASM_SIMD_GELU_QUANT_ROW_FAST),
            (u_gelu_exact, _w._WASM_SIMD_GELU_QUANT_ROW_EXACT),
            (u_embed_ln, _w._WASM_SIMD_EMBEDDING_I8_LAYERNORM_QUANT_ROW),
        )
        parts.extend(code for flag, code in epilogue_table if flag)
        parts.extend(
            (
                "#undef LOOPTY_F32X4_MADD",
                "#undef LOOPTY_F32X4_MAX",
                "#undef LOOPTY_F32X4_MIN",
            )
        )
    return "\n".join(parts)
