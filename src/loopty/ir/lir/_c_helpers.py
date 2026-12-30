# SPDX-License-Identifier: MIT
"""C99 math dispatch tables and deduplicated runtime helper definitions."""

from __future__ import annotations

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
    if "min_i64" in helpers:
        lines.extend(
            [
                "static inline int64_t loopty_min_i64(int64_t a, int64_t b) {",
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
