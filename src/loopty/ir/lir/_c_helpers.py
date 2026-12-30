# SPDX-License-Identifier: MIT
"""C99 math dispatch tables and deduplicated runtime helper definitions."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from loopty.ir.lir.types import LIRType

_NARROW_INT_SCALARS: frozenset[str] = frozenset({"i8", "i16", "u8", "u16"})

#: Table of integer shift / abs helper specifications:
#: ``(scalar, c_type, unsigned_c_type, bits, is_signed)``.
_INT_HELPER_SPECS: tuple[tuple[str, str, str, int, bool], ...] = (
    ("i8", "int8_t", "uint8_t", 8, True),
    ("i16", "int16_t", "uint16_t", 16, True),
    ("i32", "int32_t", "uint32_t", 32, True),
    ("i64", "int64_t", "uint64_t", 64, True),
    ("u8", "uint8_t", "uint8_t", 8, False),
    ("u16", "uint16_t", "uint16_t", 16, False),
    ("u32", "uint32_t", "uint32_t", 32, False),
    ("u64", "uint64_t", "uint64_t", 64, False),
)
_INT_HELPER_SPEC_MAP: dict[str, tuple[str, str, int, bool]] = {
    sc: (ct, ut, bits, signed) for sc, ct, ut, bits, signed in _INT_HELPER_SPECS
}

_C_MATH_F32: dict[str, str] = {
    "abs": "fabsf",
    "fabs": "fabsf",
    "sqrt": "sqrtf",
    "cbrt": "cbrtf",
    "exp": "expf",
    "exp2": "exp2f",
    "expm1": "expm1f",
    "log": "logf",
    "log2": "log2f",
    "log10": "log10f",
    "log1p": "log1pf",
    "sin": "sinf",
    "cos": "cosf",
    "tan": "tanf",
    "asin": "asinf",
    "acos": "acosf",
    "atan": "atanf",
    "atan2": "atan2f",
    "sinh": "sinhf",
    "cosh": "coshf",
    "tanh": "tanhf",
    "asinh": "asinhf",
    "acosh": "acoshf",
    "atanh": "atanhf",
    "floor": "floorf",
    "ceil": "ceilf",
    "rint": "rintf",
    "erf": "erff",
    "erfc": "erfcf",
    "fmin": "fminf",
    "fmax": "fmaxf",
    "hypot": "hypotf",
    "copysign": "copysignf",
    "fma": "fmaf",
    "pow": "powf",
}

_C_MATH_F64: dict[str, str] = {
    "abs": "fabs",
    "fabs": "fabs",
    "sqrt": "sqrt",
    "cbrt": "cbrt",
    "exp": "exp",
    "exp2": "exp2",
    "expm1": "expm1",
    "log": "log",
    "log2": "log2",
    "log10": "log10",
    "log1p": "log1p",
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "asin": "asin",
    "acos": "acos",
    "atan": "atan",
    "atan2": "atan2",
    "sinh": "sinh",
    "cosh": "cosh",
    "tanh": "tanh",
    "asinh": "asinh",
    "acosh": "acosh",
    "atanh": "atanh",
    "floor": "floor",
    "ceil": "ceil",
    "rint": "rint",
    "erf": "erf",
    "erfc": "erfc",
    "fmin": "fmin",
    "fmax": "fmax",
    "hypot": "hypot",
    "copysign": "copysign",
    "fma": "fma",
    "pow": "pow",
}


def format_c_for_cond(
    c_var: str, stop_c: str, step_c: str, step_const: int | None
) -> str:
    """Format a C99/CUDA/OpenCL ``for`` loop condition for signed step."""
    if step_const is not None:
        if step_const > 0:
            return f"{c_var} < {stop_c}"
        return f"{c_var} > {stop_c}"
    return (
        f"(({step_c}) > 0 ? ({c_var} < {stop_c}) "
        f": (({step_c}) < 0 && ({c_var} > {stop_c})))"
    )


def wrap_c_narrow_int(dtype: LIRType, expr_c: str) -> str:
    """Wrap narrow integer C99 arithmetic to preserve modulo-2^W semantics."""
    if dtype.scalar in _NARROW_INT_SCALARS:
        return f"(({dtype.c_type})({expr_c}))"
    return expr_c


def emit_c_abs_call(dtype: LIRType, arg_c: str, helpers: set[str]) -> str:
    """Emit overflow-safe C99 ``abs`` for float or signed/unsigned integer types."""
    sc = dtype.scalar
    if sc == "f32":
        return f"fabsf({arg_c})"
    if sc == "f64":
        return f"fabs({arg_c})"
    if sc in ("u8", "u16", "u32", "u64"):
        return f"({arg_c})"
    if sc in ("i8", "i16", "i32", "i64"):
        helpers.add(f"abs_{sc}")
        return f"loopty_abs_{sc}(({dtype.c_type})({arg_c}))"
    return f"abs({arg_c})"


def emit_c_bitop_call(
    func: str, arg_dtype: LIRType, arg_c: str, helpers: set[str]
) -> str | None:
    """Emit portable C99 helper call for ``popcount*`` / ``clz*``, or ``None``."""
    if func in ("popcount", "popcount32", "popcount64"):
        if func == "popcount64" or (
            func == "popcount" and arg_dtype.scalar in ("i64", "u64")
        ):
            helpers.add("popcount_u64")
            return f"loopty_popcount_u64((uint64_t)({arg_c}))"
        if func == "popcount32" or arg_dtype.scalar in ("i32", "u32"):
            helpers.add("popcount_u32")
            return f"loopty_popcount_u32((uint32_t)({arg_c}))"
        if arg_dtype.scalar in ("i16", "u16"):
            helpers.add("popcount_u32")
            return f"loopty_popcount_u32((uint32_t)(uint16_t)({arg_c}))"
        helpers.add("popcount_u32")
        return f"loopty_popcount_u32((uint32_t)(uint8_t)({arg_c}))"
    if func in ("clz", "clz32", "clz64"):
        if func == "clz64" or (func == "clz" and arg_dtype.scalar in ("i64", "u64")):
            helpers.add("clz_u64")
            return f"loopty_clz_u64((uint64_t)({arg_c}))"
        if func == "clz32" or arg_dtype.scalar in ("i32", "u32"):
            helpers.add("clz_u32")
            return f"loopty_clz_u32((uint32_t)({arg_c}))"
        if arg_dtype.scalar in ("i16", "u16"):
            helpers.add("clz_u16")
            return f"loopty_clz_u16((uint16_t)({arg_c}))"
        helpers.add("clz_u8")
        return f"loopty_clz_u8((uint8_t)({arg_c}))"
    return None


def emit_c_binary_op(
    op: str,
    dtype: LIRType,
    lhs: str,
    rhs: str,
    helpers: set[str],
) -> str | None:
    """Emit C99 expression for special binary ops (``//``, ``%``, shifts, min/max, pow).

    Returns ``None`` for plain infix operators (which may still need
    :func:`wrap_c_narrow_int`).
    """
    sc = dtype.scalar
    if op == "//":
        if sc == "f32":
            helpers.add("floordiv_f32")
            return f"loopty_floordiv_f32({lhs}, {rhs})"
        if sc == "f64":
            helpers.add("floordiv_f64")
            return f"loopty_floordiv_f64({lhs}, {rhs})"
        if not dtype.is_signed:
            helpers.add("floordiv_u64")
            call = f"loopty_floordiv_u64((uint64_t)({lhs}), (uint64_t)({rhs}))"
            return call if sc == "u64" else f"(({dtype.c_type})({call}))"
        helpers.add("floordiv_i64")
        call = f"loopty_floordiv_i64((int64_t)({lhs}), (int64_t)({rhs}))"
        return call if sc == "i64" else f"(({dtype.c_type})({call}))"
    if op == "%":
        if sc == "f32":
            helpers.add("mod_f32")
            return f"loopty_mod_f32({lhs}, {rhs})"
        if sc == "f64":
            helpers.add("mod_f64")
            return f"loopty_mod_f64({lhs}, {rhs})"
        if not dtype.is_signed:
            helpers.add("mod_u64")
            call = f"loopty_mod_u64((uint64_t)({lhs}), (uint64_t)({rhs}))"
            return call if sc == "u64" else f"(({dtype.c_type})({call}))"
        helpers.add("mod_i64")
        call = f"loopty_mod_i64((int64_t)({lhs}), (int64_t)({rhs}))"
        return call if sc == "i64" else f"(({dtype.c_type})({call}))"
    if op in ("<<", ">>"):
        kind = "lshift" if op == "<<" else "rshift"
        helpers.add(f"{kind}_{sc}")
        return f"loopty_{kind}_{sc}(({dtype.c_type})({lhs}), (uint64_t)({rhs}))"
    if op == "min":
        if sc == "f32":
            return f"fminf({lhs}, {rhs})"
        if sc == "f64":
            return f"fmin({lhs}, {rhs})"
        if not dtype.is_signed:
            helpers.add("min_u64")
            call = f"loopty_min_u64((uint64_t)({lhs}), (uint64_t)({rhs}))"
            return call if sc == "u64" else f"(({dtype.c_type})({call}))"
        helpers.add("min_i64")
        call = f"loopty_min_i64((int64_t)({lhs}), (int64_t)({rhs}))"
        return call if sc == "i64" else f"(({dtype.c_type})({call}))"
    if op == "max":
        if sc == "f32":
            return f"fmaxf({lhs}, {rhs})"
        if sc == "f64":
            return f"fmax({lhs}, {rhs})"
        if not dtype.is_signed:
            helpers.add("max_u64")
            call = f"loopty_max_u64((uint64_t)({lhs}), (uint64_t)({rhs}))"
            return call if sc == "u64" else f"(({dtype.c_type})({call}))"
        helpers.add("max_i64")
        call = f"loopty_max_i64((int64_t)({lhs}), (int64_t)({rhs}))"
        return call if sc == "i64" else f"(({dtype.c_type})({call}))"
    if op == "pow":
        fn = "powf" if sc == "f32" else "pow"
        return (
            f"{fn}((double)({lhs}), (double)({rhs}))"
            if fn == "pow"
            else f"{fn}({lhs}, {rhs})"
        )
    return None


def emit_c_helper_defs(helpers: set[str]) -> list[str]:
    """Emit deduplicated ``static inline`` C99 runtime helpers once per TU."""
    lines: list[str] = []
    if "floordiv_i64" in helpers:
        lines.extend(
            [
                "static inline int64_t loopty_floordiv_i64(int64_t a, int64_t b) {",
                "    int64_t q = a / b;",
                "    int64_t r = a % b;",
                "    if (r != 0 && ((r < 0) != (b < 0))) q -= 1;",
                "    return q;",
                "}",
                "",
            ]
        )
    if "floordiv_u64" in helpers:
        lines.extend(
            [
                "static inline uint64_t loopty_floordiv_u64(uint64_t a, uint64_t b) {",
                "    return a / b;",
                "}",
                "",
            ]
        )
    if "mod_i64" in helpers:
        lines.extend(
            [
                "static inline int64_t loopty_mod_i64(int64_t a, int64_t b) {",
                "    int64_t r = a % b;",
                "    if (r != 0 && ((r < 0) != (b < 0))) r += b;",
                "    return r;",
                "}",
                "",
            ]
        )
    if "mod_u64" in helpers:
        lines.extend(
            [
                "static inline uint64_t loopty_mod_u64(uint64_t a, uint64_t b) {",
                "    return a % b;",
                "}",
                "",
            ]
        )
    for sc, ct, fn_suf, z_lit, h_lit, one_lit in (
        ("f32", "float", "f", "0.0f", "0.5f", "1.0f"),
        ("f64", "double", "", "0.0", "0.5", "1.0"),
    ):
        if f"floordiv_{sc}" in helpers:
            lines.extend(
                [
                    f"static inline {ct} loopty_floordiv_{sc}({ct} a, {ct} b) {{",
                    "    if (b == " + z_lit + ") return a / b;",
                    f"    {ct} mod = fmod{fn_suf}(a, b);",
                    f"    {ct} div = (a - mod) / b;",
                    f"    if (mod != {z_lit} && ((b < {z_lit}) != (mod < {z_lit}))) "
                    f"div -= {one_lit};",
                    f"    if (div != {z_lit}) {{",
                    f"        {ct} q = floor{fn_suf}(div);",
                    f"        if (div - q > {h_lit}) q += {one_lit};",
                    "        return q;",
                    "    }",
                    f"    return copysign{fn_suf}({z_lit}, a / b);",
                    "}",
                    "",
                ]
            )
        if f"mod_{sc}" in helpers:
            lines.extend(
                [
                    f"static inline {ct} loopty_mod_{sc}({ct} a, {ct} b) {{",
                    f"    {ct} mod = fmod{fn_suf}(a, b);",
                    f"    if (b == {z_lit}) return mod;",
                    f"    if (mod != {z_lit}) {{",
                    f"        if ((b < {z_lit}) != (mod < {z_lit})) mod += b;",
                    "    } else {",
                    f"        mod = copysign{fn_suf}({z_lit}, b);",
                    "    }",
                    "    return mod;",
                    "}",
                    "",
                ]
            )
    if "min_i64" in helpers:
        lines.extend(
            [
                "static inline int64_t loopty_min_i64(int64_t a, int64_t b) {",
                "    return a < b ? a : b;",
                "}",
                "",
            ]
        )
    if "min_u64" in helpers:
        lines.extend(
            [
                "static inline uint64_t loopty_min_u64(uint64_t a, uint64_t b) {",
                "    return a < b ? a : b;",
                "}",
                "",
            ]
        )
    if "max_i64" in helpers:
        lines.extend(
            [
                "static inline int64_t loopty_max_i64(int64_t a, int64_t b) {",
                "    return a > b ? a : b;",
                "}",
                "",
            ]
        )
    if "max_u64" in helpers:
        lines.extend(
            [
                "static inline uint64_t loopty_max_u64(uint64_t a, uint64_t b) {",
                "    return a > b ? a : b;",
                "}",
                "",
            ]
        )
    for sc, ct, ut, bits, signed in _INT_HELPER_SPECS:
        if signed and f"abs_{sc}" in helpers:
            zero_u = "0ULL" if bits == 64 else "0U"
            lines.extend(
                [
                    f"static inline {ct} loopty_abs_{sc}({ct} a) {{",
                    f"    return a < 0 ? ({ct})({ut})({zero_u} - ({ut})a) : a;",
                    "}",
                    "",
                ]
            )
        if f"lshift_{sc}" in helpers:
            wu = "uint64_t" if bits == 64 else "uint32_t"
            lines.extend(
                [
                    f"static inline {ct} loopty_lshift_{sc}({ct} a, uint64_t b) {{",
                    f"    return b < {bits}ULL ? ({ct})({ut})"
                    f"(({wu})({ut})a << (unsigned)b) : ({ct})0;",
                    "}",
                    "",
                ]
            )
        if f"rshift_{sc}" in helpers:
            if signed:
                lines.extend(
                    [
                        f"static inline {ct} loopty_rshift_{sc}({ct} a, uint64_t b) {{",
                        f"    if (b >= {bits}ULL) return a < 0 ? ({ct})-1 : ({ct})0;",
                        f"    if (a >= 0) return ({ct})((({ut})a) >> (unsigned)b);",
                        f"    return ({ct})(({ut})~((({ut})~(({ut})a)) "
                        ">> (unsigned)b));",
                        "}",
                        "",
                    ]
                )
            else:
                lines.extend(
                    [
                        f"static inline {ct} loopty_rshift_{sc}({ct} a, uint64_t b) {{",
                        f"    return b < {bits}ULL ? ({ct})"
                        f"((({ut})a) >> (unsigned)b) : ({ct})0;",
                        "}",
                        "",
                    ]
                )
    if "popcount_u32" in helpers:
        lines.extend(
            [
                "static inline int32_t loopty_popcount_u32(uint32_t x) {",
                "    x = x - ((x >> 1) & 0x55555555U);",
                "    x = (x & 0x33333333U) + ((x >> 2) & 0x33333333U);",
                "    x = (x + (x >> 4)) & 0x0F0F0F0FU;",
                "    return (int32_t)((x * 0x01010101U) >> 24);",
                "}",
                "",
            ]
        )
    if "popcount_u64" in helpers:
        lines.extend(
            [
                "static inline int32_t loopty_popcount_u64(uint64_t x) {",
                "    x = x - ((x >> 1) & 0x5555555555555555ULL);",
                "    x = (x & 0x3333333333333333ULL)"
                " + ((x >> 2) & 0x3333333333333333ULL);",
                "    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;",
                "    return (int32_t)((x * 0x0101010101010101ULL) >> 56);",
                "}",
                "",
            ]
        )
    if "clz_u8" in helpers:
        lines.extend(
            [
                "static inline int32_t loopty_clz_u8(uint8_t x) {",
                "    if (x == (uint8_t)0U) return 8;",
                "    int32_t n = 0;",
                "    uint32_t u = (uint32_t)x;",
                "    if ((u & 0xF0U) == 0U) { n += 4; u <<= 4; }",
                "    if ((u & 0xC0U) == 0U) { n += 2; u <<= 2; }",
                "    if ((u & 0x80U) == 0U) { n += 1; }",
                "    return n;",
                "}",
                "",
            ]
        )
    if "clz_u16" in helpers:
        lines.extend(
            [
                "static inline int32_t loopty_clz_u16(uint16_t x) {",
                "    if (x == (uint16_t)0U) return 16;",
                "    int32_t n = 0;",
                "    uint32_t u = (uint32_t)x;",
                "    if ((u & 0xFF00U) == 0U) { n += 8; u <<= 8; }",
                "    if ((u & 0xF000U) == 0U) { n += 4; u <<= 4; }",
                "    if ((u & 0xC000U) == 0U) { n += 2; u <<= 2; }",
                "    if ((u & 0x8000U) == 0U) { n += 1; }",
                "    return n;",
                "}",
                "",
            ]
        )
    if "clz_u32" in helpers:
        lines.extend(
            [
                "static inline int32_t loopty_clz_u32(uint32_t x) {",
                "    if (x == 0U) return 32;",
                "    int32_t n = 0;",
                "    if ((x & 0xFFFF0000U) == 0U) { n += 16; x <<= 16; }",
                "    if ((x & 0xFF000000U) == 0U) { n += 8; x <<= 8; }",
                "    if ((x & 0xF0000000U) == 0U) { n += 4; x <<= 4; }",
                "    if ((x & 0xC0000000U) == 0U) { n += 2; x <<= 2; }",
                "    if ((x & 0x80000000U) == 0U) { n += 1; }",
                "    return n;",
                "}",
                "",
            ]
        )
    if "clz_u64" in helpers:
        lines.extend(
            [
                "static inline int32_t loopty_clz_u64(uint64_t x) {",
                "    if (x == 0ULL) return 64;",
                "    int32_t n = 0;",
                "    if ((x & 0xFFFFFFFF00000000ULL) == 0ULL) { n += 32; x <<= 32; }",
                "    if ((x & 0xFFFF000000000000ULL) == 0ULL) { n += 16; x <<= 16; }",
                "    if ((x & 0xFF00000000000000ULL) == 0ULL) { n += 8; x <<= 8; }",
                "    if ((x & 0xF000000000000000ULL) == 0ULL) { n += 4; x <<= 4; }",
                "    if ((x & 0xC000000000000000ULL) == 0ULL) { n += 2; x <<= 2; }",
                "    if ((x & 0x8000000000000000ULL) == 0ULL) { n += 1; }",
                "    return n;",
                "}",
                "",
            ]
        )
    if "heap_alloc" in helpers:
        lines.extend(
            [
                "#ifndef LOOPTY_HEAP_ALLOC_HELPERS_DEFINED",
                "#define LOOPTY_HEAP_ALLOC_HELPERS_DEFINED",
                "static inline size_t loopty_dim_to_size(int64_t dim) {",
                "    return dim > 0 ? (size_t)dim : (size_t)0;",
                "}",
                "",
                "static inline size_t loopty_checked_mul_size(size_t a, size_t b) {",
                "    if (a != (size_t)0 && b > (~(size_t)0) / a) {",
                "        abort();",
                "    }",
                "    return a * b;",
                "}",
                "",
                "static inline void *loopty_heap_alloc(",
                "    size_t count, size_t elem_size",
                ") {",
                "    size_t nbytes = loopty_checked_mul_size(count, elem_size);",
                "    void *ptr = malloc(nbytes > (size_t)0 ? nbytes : (size_t)1);",
                "    if (ptr == NULL) {",
                "        abort();",
                "    }",
                "    return ptr;",
                "}",
                "#endif",
                "",
            ]
        )
    return lines
