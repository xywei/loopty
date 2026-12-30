# SPDX-License-Identifier: MIT
"""C99 readback policy tables, helper allowlists, and tokenizer."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .types import CReadbackMismatch, CReadbackParseError

# ---------------------------------------------------------------------------
# Allowed Standard Includes, Math Functions & Named Refusals
# ---------------------------------------------------------------------------

_ALLOWED_INCLUDES: frozenset[str] = frozenset(
    {
        "<limits.h>",
        "<math.h>",
        "<stdbool.h>",
        "<stddef.h>",
        "<stdint.h>",
        "<stdlib.h>",
    }
)

_FORBIDDEN_INCLUDE_HINTS: dict[str, str] = {
    "<omp.h>": "OpenMP header <omp.h>",
    "<immintrin.h>": "SIMD intrinsic header <immintrin.h>",
    "<xmmintrin.h>": "SIMD intrinsic header <xmmintrin.h>",
    "<emmintrin.h>": "SIMD intrinsic header <emmintrin.h>",
    "<avxintrin.h>": "SIMD intrinsic header <avxintrin.h>",
    "<arm_neon.h>": "SIMD intrinsic header <arm_neon.h>",
    "<wasm_simd128.h>": "WebAssembly SIMD header <wasm_simd128.h>",
    "<cblas.h>": "BLAS header <cblas.h>",
    "<openblas/cblas.h>": "BLAS header <openblas/cblas.h>",
}

#: C math/stdlib function -> (canonical_name, arity, return_dtype)
_ALLOWED_MATH_CALLS: dict[str, tuple[str, int, str]] = {
    "fabs": ("abs", 1, "f64"),
    "fabsf": ("abs", 1, "f32"),
    "abs": ("abs", 1, "i32"),
    "llabs": ("abs", 1, "i64"),
    "sqrt": ("sqrt", 1, "f64"),
    "sqrtf": ("sqrt", 1, "f32"),
    "cbrt": ("cbrt", 1, "f64"),
    "cbrtf": ("cbrt", 1, "f32"),
    "exp": ("exp", 1, "f64"),
    "expf": ("exp", 1, "f32"),
    "exp2": ("exp2", 1, "f64"),
    "exp2f": ("exp2", 1, "f32"),
    "expm1": ("expm1", 1, "f64"),
    "expm1f": ("expm1", 1, "f32"),
    "log": ("log", 1, "f64"),
    "logf": ("log", 1, "f32"),
    "log2": ("log2", 1, "f64"),
    "log2f": ("log2", 1, "f32"),
    "log10": ("log10", 1, "f64"),
    "log10f": ("log10", 1, "f32"),
    "log1p": ("log1p", 1, "f64"),
    "log1pf": ("log1p", 1, "f32"),
    "sin": ("sin", 1, "f64"),
    "sinf": ("sin", 1, "f32"),
    "cos": ("cos", 1, "f64"),
    "cosf": ("cos", 1, "f32"),
    "tan": ("tan", 1, "f64"),
    "tanf": ("tan", 1, "f32"),
    "asin": ("asin", 1, "f64"),
    "asinf": ("asin", 1, "f32"),
    "acos": ("acos", 1, "f64"),
    "acosf": ("acos", 1, "f32"),
    "atan": ("atan", 1, "f64"),
    "atanf": ("atan", 1, "f32"),
    "atan2": ("atan2", 2, "f64"),
    "atan2f": ("atan2", 2, "f32"),
    "sinh": ("sinh", 1, "f64"),
    "sinhf": ("sinh", 1, "f32"),
    "cosh": ("cosh", 1, "f64"),
    "coshf": ("cosh", 1, "f32"),
    "tanh": ("tanh", 1, "f64"),
    "tanhf": ("tanh", 1, "f32"),
    "asinh": ("asinh", 1, "f64"),
    "asinhf": ("asinh", 1, "f32"),
    "acosh": ("acosh", 1, "f64"),
    "acoshf": ("acosh", 1, "f32"),
    "atanh": ("atanh", 1, "f64"),
    "atanhf": ("atanh", 1, "f32"),
    "floor": ("floor", 1, "f64"),
    "floorf": ("floor", 1, "f32"),
    "ceil": ("ceil", 1, "f64"),
    "ceilf": ("ceil", 1, "f32"),
    "rint": ("rint", 1, "f64"),
    "rintf": ("rint", 1, "f32"),
    "trunc": ("trunc", 1, "f64"),
    "truncf": ("trunc", 1, "f32"),
    "erf": ("erf", 1, "f64"),
    "erff": ("erf", 1, "f32"),
    "erfc": ("erfc", 1, "f64"),
    "erfcf": ("erfc", 1, "f32"),
    "fmin": ("min", 2, "f64"),
    "fminf": ("min", 2, "f32"),
    "fmax": ("max", 2, "f64"),
    "fmaxf": ("max", 2, "f32"),
    "hypot": ("hypot", 2, "f64"),
    "hypotf": ("hypot", 2, "f32"),
    "copysign": ("copysign", 2, "f64"),
    "copysignf": ("copysign", 2, "f32"),
    "fma": ("fma", 3, "f64"),
    "fmaf": ("fma", 3, "f32"),
    "pow": ("pow", 2, "f64"),
    "powf": ("pow", 2, "f32"),
    "fmod": ("fmod", 2, "f64"),
    "fmodf": ("fmod", 2, "f32"),
}

_HELPER_BINARY_OPS: dict[str, tuple[str, str]] = {
    "loopty_floordiv_i64": ("//", "i64"),
    "loopty_floordiv_u64": ("//", "u64"),
    "loopty_floordiv_f32": ("//", "f32"),
    "loopty_floordiv_f64": ("//", "f64"),
    "loopty_mod_i64": ("%", "i64"),
    "loopty_mod_u64": ("%", "u64"),
    "loopty_mod_f32": ("%", "f32"),
    "loopty_mod_f64": ("%", "f64"),
    "loopty_min_i64": ("min", "i64"),
    "loopty_min_u64": ("min", "u64"),
    "loopty_max_i64": ("max", "i64"),
    "loopty_max_u64": ("max", "u64"),
    "loopty_lshift_i8": ("<<", "i8"),
    "loopty_lshift_i16": ("<<", "i16"),
    "loopty_lshift_i32": ("<<", "i32"),
    "loopty_lshift_i64": ("<<", "i64"),
    "loopty_lshift_u8": ("<<", "u8"),
    "loopty_lshift_u16": ("<<", "u16"),
    "loopty_lshift_u32": ("<<", "u32"),
    "loopty_lshift_u64": ("<<", "u64"),
    "loopty_rshift_i8": (">>", "i8"),
    "loopty_rshift_i16": (">>", "i16"),
    "loopty_rshift_i32": (">>", "i32"),
    "loopty_rshift_i64": (">>", "i64"),
    "loopty_rshift_u8": (">>", "u8"),
    "loopty_rshift_u16": (">>", "u16"),
    "loopty_rshift_u32": (">>", "u32"),
    "loopty_rshift_u64": (">>", "u64"),
}

_HELPER_UNARY_OPS: dict[str, tuple[str, str]] = {
    "loopty_abs_i8": ("abs", "i8"),
    "loopty_abs_i16": ("abs", "i16"),
    "loopty_abs_i32": ("abs", "i32"),
    "loopty_abs_i64": ("abs", "i64"),
    "loopty_popcount_u32": ("popcount", "i32"),
    "loopty_popcount_u64": ("popcount", "i32"),
    "loopty_clz_u8": ("clz", "i32"),
    "loopty_clz_u16": ("clz", "i32"),
    "loopty_clz_u32": ("clz", "i32"),
    "loopty_clz_u64": ("clz", "i32"),
}

#: Independent canonical C99 helper source definitions verified token-for-token.
_CANONICAL_HELPER_SOURCES: dict[str, str] = {
    "loopty_floordiv_i64": (
        "static inline int64_t loopty_floordiv_i64(int64_t a, int64_t b) {"
        " int64_t q = a / b; int64_t r = a % b;"
        " if (r != 0 && ((r < 0) != (b < 0))) q -= 1; return q; }"
    ),
    "loopty_floordiv_u64": (
        "static inline uint64_t loopty_floordiv_u64(uint64_t a, uint64_t b) {"
        " return a / b; }"
    ),
    "loopty_mod_i64": (
        "static inline int64_t loopty_mod_i64(int64_t a, int64_t b) {"
        " int64_t r = a % b;"
        " if (r != 0 && ((r < 0) != (b < 0))) r += b; return r; }"
    ),
    "loopty_mod_u64": (
        "static inline uint64_t loopty_mod_u64(uint64_t a, uint64_t b) {"
        " return a % b; }"
    ),
    "loopty_min_i64": (
        "static inline int64_t loopty_min_i64(int64_t a, int64_t b) {"
        " return a < b ? a : b; }"
    ),
    "loopty_min_u64": (
        "static inline uint64_t loopty_min_u64(uint64_t a, uint64_t b) {"
        " return a < b ? a : b; }"
    ),
    "loopty_max_i64": (
        "static inline int64_t loopty_max_i64(int64_t a, int64_t b) {"
        " return a > b ? a : b; }"
    ),
    "loopty_max_u64": (
        "static inline uint64_t loopty_max_u64(uint64_t a, uint64_t b) {"
        " return a > b ? a : b; }"
    ),
}
for _sc, _ct, _fsuf, _z, _h, _o in (
    ("f32", "float", "f", "0.0f", "0.5f", "1.0f"),
    ("f64", "double", "", "0.0", "0.5", "1.0"),
):
    _CANONICAL_HELPER_SOURCES[f"loopty_floordiv_{_sc}"] = (
        f"static inline {_ct} loopty_floordiv_{_sc}({_ct} a, {_ct} b) {{"
        f" if (b == {_z}) return a / b;"
        f" {_ct} mod = fmod{_fsuf}(a, b);"
        f" {_ct} div = (a - mod) / b;"
        f" if (mod != {_z} && ((b < {_z}) != (mod < {_z}))) div -= {_o};"
        f" if (div != {_z}) {{"
        f" {_ct} q = floor{_fsuf}(div);"
        f" if (div - q > {_h}) q += {_o}; return q; }}"
        f" return copysign{_fsuf}({_z}, a / b); }}"
    )
    _CANONICAL_HELPER_SOURCES[f"loopty_mod_{_sc}"] = (
        f"static inline {_ct} loopty_mod_{_sc}({_ct} a, {_ct} b) {{"
        f" {_ct} mod = fmod{_fsuf}(a, b);"
        f" if (b == {_z}) return mod;"
        f" if (mod != {_z}) {{ if ((b < {_z}) != (mod < {_z})) mod += b; }}"
        f" else {{ mod = copysign{_fsuf}({_z}, b); }}"
        f" return mod; }}"
    )
for _sc, _ct, _ut, _bits, _signed in (
    ("i8", "int8_t", "uint8_t", 8, True),
    ("i16", "int16_t", "uint16_t", 16, True),
    ("i32", "int32_t", "uint32_t", 32, True),
    ("i64", "int64_t", "uint64_t", 64, True),
    ("u8", "uint8_t", "uint8_t", 8, False),
    ("u16", "uint16_t", "uint16_t", 16, False),
    ("u32", "uint32_t", "uint32_t", 32, False),
    ("u64", "uint64_t", "uint64_t", 64, False),
):
    if _signed:
        _zu = "0ULL" if _bits == 64 else "0U"
        _CANONICAL_HELPER_SOURCES[f"loopty_abs_{_sc}"] = (
            f"static inline {_ct} loopty_abs_{_sc}({_ct} a) {{"
            f" return a < 0 ? ({_ct})({_ut})({_zu} - ({_ut})a) : a; }}"
        )
    _wu = "uint64_t" if _bits == 64 else "uint32_t"
    _CANONICAL_HELPER_SOURCES[f"loopty_lshift_{_sc}"] = (
        f"static inline {_ct} loopty_lshift_{_sc}({_ct} a, uint64_t b) {{"
        f" return b < {_bits}ULL"
        f" ? ({_ct})({_ut})(({_wu})({_ut})a << (unsigned)b) : ({_ct})0; }}"
    )
    if _signed:
        _CANONICAL_HELPER_SOURCES[f"loopty_rshift_{_sc}"] = (
            f"static inline {_ct} loopty_rshift_{_sc}({_ct} a, uint64_t b) {{"
            f" if (b >= {_bits}ULL) return a < 0 ? ({_ct})-1 : ({_ct})0;"
            f" if (a >= 0) return ({_ct})((({_ut})a) >> (unsigned)b);"
            f" return ({_ct})(({_ut})~((({_ut})~(({_ut})a)) >> (unsigned)b)); }}"
        )
    else:
        _CANONICAL_HELPER_SOURCES[f"loopty_rshift_{_sc}"] = (
            f"static inline {_ct} loopty_rshift_{_sc}({_ct} a, uint64_t b) {{"
            f" return b < {_bits}ULL"
            f" ? ({_ct})((({_ut})a) >> (unsigned)b) : ({_ct})0; }}"
        )

_CANONICAL_HELPER_SOURCES["loopty_popcount_u32"] = (
    "static inline int32_t loopty_popcount_u32(uint32_t x) {"
    " x = x - ((x >> 1) & 0x55555555U);"
    " x = (x & 0x33333333U) + ((x >> 2) & 0x33333333U);"
    " x = (x + (x >> 4)) & 0x0F0F0F0FU;"
    " return (int32_t)((x * 0x01010101U) >> 24); }"
)
_CANONICAL_HELPER_SOURCES["loopty_popcount_u64"] = (
    "static inline int32_t loopty_popcount_u64(uint64_t x) {"
    " x = x - ((x >> 1) & 0x5555555555555555ULL);"
    " x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);"
    " x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;"
    " return (int32_t)((x * 0x0101010101010101ULL) >> 56); }"
)
_CANONICAL_HELPER_SOURCES["loopty_clz_u8"] = (
    "static inline int32_t loopty_clz_u8(uint8_t x) {"
    " if (x == (uint8_t)0U) return 8;"
    " int32_t n = 0; uint32_t u = (uint32_t)x;"
    " if ((u & 0xF0U) == 0U) { n += 4; u <<= 4; }"
    " if ((u & 0xC0U) == 0U) { n += 2; u <<= 2; }"
    " if ((u & 0x80U) == 0U) { n += 1; }"
    " return n; }"
)
_CANONICAL_HELPER_SOURCES["loopty_clz_u16"] = (
    "static inline int32_t loopty_clz_u16(uint16_t x) {"
    " if (x == (uint16_t)0U) return 16;"
    " int32_t n = 0; uint32_t u = (uint32_t)x;"
    " if ((u & 0xFF00U) == 0U) { n += 8; u <<= 8; }"
    " if ((u & 0xF000U) == 0U) { n += 4; u <<= 4; }"
    " if ((u & 0xC000U) == 0U) { n += 2; u <<= 2; }"
    " if ((u & 0x8000U) == 0U) { n += 1; }"
    " return n; }"
)
_CANONICAL_HELPER_SOURCES["loopty_clz_u32"] = (
    "static inline int32_t loopty_clz_u32(uint32_t x) {"
    " if (x == 0U) return 32; int32_t n = 0;"
    " if ((x & 0xFFFF0000U) == 0U) { n += 16; x <<= 16; }"
    " if ((x & 0xFF000000U) == 0U) { n += 8; x <<= 8; }"
    " if ((x & 0xF0000000U) == 0U) { n += 4; x <<= 4; }"
    " if ((x & 0xC0000000U) == 0U) { n += 2; x <<= 2; }"
    " if ((x & 0x80000000U) == 0U) { n += 1; }"
    " return n; }"
)
_CANONICAL_HELPER_SOURCES["loopty_clz_u64"] = (
    "static inline int32_t loopty_clz_u64(uint64_t x) {"
    " if (x == 0ULL) return 64; int32_t n = 0;"
    " if ((x & 0xFFFFFFFF00000000ULL) == 0ULL) { n += 32; x <<= 32; }"
    " if ((x & 0xFFFF000000000000ULL) == 0ULL) { n += 16; x <<= 16; }"
    " if ((x & 0xFF00000000000000ULL) == 0ULL) { n += 8; x <<= 8; }"
    " if ((x & 0xF000000000000000ULL) == 0ULL) { n += 4; x <<= 4; }"
    " if ((x & 0xC000000000000000ULL) == 0ULL) { n += 2; x <<= 2; }"
    " if ((x & 0x8000000000000000ULL) == 0ULL) { n += 1; }"
    " return n; }"
)

_CANONICAL_HELPER_TOKENS: dict[str, tuple[str, ...]] = {}

_FORBIDDEN_STATEMENTS: frozenset[str] = frozenset(
    {
        "while",
        "do",
        "switch",
        "case",
        "default",
        "goto",
        "break",
        "continue",
        "struct",
        "union",
        "enum",
        "typedef",
        "extern",
        "asm",
        "__asm__",
        "__asm",
    }
)


def _classify_unsupported_call(func_name: str) -> str:
    """Return an explicit construct label for an unsupported C call."""
    low = func_name.lower()
    if func_name.startswith(
        (
            "_mm_",
            "_mm256_",
            "_mm512_",
            "__builtin_",
            "wasm_v128_",
            "wasm_f64x2_",
            "wasm_f32x4_",
            "wasm_i32x4_",
            "vld1",
            "vst1",
            "vfmaq",
            "vaddq",
            "vmulq",
        )
    ):
        return f"SIMD intrinsic {func_name}"
    if low.startswith(("cblas_", "blis_", "cublas", "clblast")) or any(
        tok in low
        for tok in ("dgemm", "sgemm", "zgemm", "cgemm", "ukernel", "microkernel")
    ):
        return f"BLAS/microkernel call {func_name}"
    if func_name in ("malloc", "calloc", "realloc", "free", "memcpy", "memset"):
        return f"memory management call {func_name}"
    return f"unsupported function call {func_name}"


# ---------------------------------------------------------------------------
# Independent Lexer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Tok:
    kind: str  # "IDENT", "INT", "FLOAT", "OP", "MARKER", "EOF"
    text: str
    line: int


_ATOMIC_COMMENT_RE = re.compile(r"^\s*atomic_(add|min|max|and|or|xor|xchg)\s*$")
_BARRIER_COMMENT_RE = re.compile(r"^\s*lir\.barrier\(([A-Za-z_][A-Za-z0-9_]*)\)\s*$")

_TOKEN_RE = re.compile(
    r"""
    (?P<FLOAT>
        (?:[0-9]+\.[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?[fFlL]?
        |[0-9]+[eE][+-]?[0-9]+[fFlL]?
    )
    |(?P<INT>0[xX][0-9a-fA-F]+[uUlL]*|[0-9]+[uUlL]*)
    |(?P<IDENT>[A-Za-z_][A-Za-z0-9_]*)
    |(?P<OP>
        \+\+|--|<<=|>>=|<<|>>
        |<=|>=|==|!=|&&|\|\|
        |\+=|-=|\*=|/=|%=|&=|\|=|\^=
        |->
        |[+\-*/%&|^~!<>=?:;,()\[\]{}.]
    )
    """,
    re.VERBOSE,
)


#: Canonical token sequence for Loopty's overflow-checked heap-alloc helpers
#: guarded by ``#ifndef LOOPTY_HEAP_ALLOC_HELPERS_DEFINED``.
_CANONICAL_HEAP_ALLOC_SOURCE = """
static inline size_t loopty_dim_to_size(int64_t dim) {
    return dim > 0 ? (size_t)dim : (size_t)0;
}
static inline size_t loopty_checked_mul_size(size_t a, size_t b) {
    if (a != (size_t)0 && b > (~(size_t)0) / a) {
        abort();
    }
    return a * b;
}
static inline void *loopty_heap_alloc(size_t count, size_t elem_size) {
    size_t nbytes = loopty_checked_mul_size(count, elem_size);
    void *ptr = malloc(nbytes > (size_t)0 ? nbytes : (size_t)1);
    if (ptr == NULL) {
        abort();
    }
    return ptr;
}
"""

_CANONICAL_HEAP_ALLOC_TOKENS: tuple[str, ...] = ()

_CANONICAL_HELPER_TOKENS.update(
    {
        name: tuple(m.group() for m in _TOKEN_RE.finditer(src))
        for name, src in _CANONICAL_HELPER_SOURCES.items()
    }
)


def _canonical_heap_alloc_tokens() -> tuple[str, ...]:
    global _CANONICAL_HEAP_ALLOC_TOKENS
    if not _CANONICAL_HEAP_ALLOC_TOKENS:
        _CANONICAL_HEAP_ALLOC_TOKENS = tuple(
            m.group() for m in _TOKEN_RE.finditer(_CANONICAL_HEAP_ALLOC_SOURCE)
        )
    return _CANONICAL_HEAP_ALLOC_TOKENS


def _consume_canonical_heap_helpers(
    lines: list[str], start_idx: int, start_lineno: int
) -> int:
    """Verify and consume ``#ifndef LOOPTY_HEAP_ALLOC_HELPERS_DEFINED ... #endif``.

    Returns the line index immediately after ``#endif``. Raises
    :class:`CReadbackMismatch` if the helper body was tampered with, or
    :class:`CReadbackParseError` if the guard structure is malformed.
    """
    n_lines = len(lines)
    j = start_idx
    if (
        j >= n_lines
        or lines[j].lstrip().strip() != "#define LOOPTY_HEAP_ALLOC_HELPERS_DEFINED"
    ):
        raise CReadbackParseError(
            "conditional compilation (#ifndef)",
            "malformed LOOPTY_HEAP_ALLOC_HELPERS_DEFINED guard",
            start_lineno,
        )
    j += 1
    body_lines: list[str] = []
    found_endif = False
    while j < n_lines:
        stripped = lines[j].lstrip()
        if stripped.startswith("#"):
            if stripped.strip() == "#endif":
                found_endif = True
                j += 1
                break
            raise CReadbackParseError(
                "conditional compilation (#ifndef)",
                "unexpected preprocessor directive inside heap helper guard",
                j + 1,
            )
        body_lines.append(lines[j])
        j += 1
    if not found_endif:
        raise CReadbackParseError(
            "conditional compilation (#ifndef)",
            "unterminated LOOPTY_HEAP_ALLOC_HELPERS_DEFINED guard",
            start_lineno,
        )
    body_text = "\n".join(body_lines)
    # Strip comments before matching canonical tokens; reject strings/unknown chars.
    found_tokens: list[str] = []
    pos = 0
    length = len(body_text)
    while pos < length:
        ch = body_text[pos]
        if ch in " \t\r\n\f\v":
            pos += 1
            continue
        if body_text.startswith("//", pos):
            nl = body_text.find("\n", pos)
            pos = length if nl == -1 else nl + 1
            continue
        if body_text.startswith("/*", pos):
            end = body_text.find("*/", pos + 2)
            if end == -1:
                raise CReadbackParseError(
                    "unterminated comment",
                    "unterminated comment in helper",
                    start_lineno,
                )
            pos = end + 2
            continue
        m = _TOKEN_RE.match(body_text, pos)
        if m is None:
            raise CReadbackMismatch(
                "helper_tampered",
                "heap allocation helpers do not match canonical definition",
                start_lineno,
            )
        found_tokens.append(m.group())
        pos = m.end()
    if tuple(found_tokens) != _canonical_heap_alloc_tokens():
        raise CReadbackMismatch(
            "helper_tampered",
            "heap allocation helpers do not match canonical definition",
            start_lineno,
        )
    return j


def _preprocess_and_lex(code: str) -> tuple[list[_Tok], bool]:
    """Strip allowed preprocessor directives/comments and tokenize C99 source.

    Refuses unknown includes, macros, conditional compilation, and OpenMP or
    arbitrary pragmas with explicit construct names.
    """
    tokens: list[_Tok] = []
    fp_contract_off = False
    lines = code.splitlines()
    n_lines = len(lines)
    i = 0
    in_block_comment = False
    block_buf: list[str] = []
    block_start_line = 1

    while i < n_lines:
        raw_line = lines[i]
        lineno = i + 1
        i += 1

        if not in_block_comment:
            stripped = raw_line.lstrip()
            if stripped.startswith("#"):
                directive = stripped[1:].strip()
                if directive.startswith("include"):
                    header = directive[len("include") :].strip()
                    if header in _ALLOWED_INCLUDES:
                        continue
                    hint = _FORBIDDEN_INCLUDE_HINTS.get(
                        header, f"non-standard include {header}"
                    )
                    raise CReadbackParseError(
                        hint, f"disallowed #include {header}", lineno
                    )
                if directive.startswith("pragma"):
                    body = directive[len("pragma") :].strip()
                    if body == "STDC FP_CONTRACT OFF":
                        fp_contract_off = True
                        continue
                    if body.startswith("omp"):
                        raise CReadbackParseError(
                            f"OpenMP pragma ({body})",
                            "OpenMP directives are outside plain sequential C99",
                            lineno,
                        )
                    raise CReadbackParseError(
                        f"pragma ({body})",
                        "arbitrary pragmas are outside the plain-C99 readback subset",
                        lineno,
                    )
                if directive.startswith("define"):
                    raise CReadbackParseError(
                        "preprocessor macro (#define)",
                        "macros are not expanded by the C99 readback parser",
                        lineno,
                    )
                if directive == "ifndef LOOPTY_HEAP_ALLOC_HELPERS_DEFINED":
                    i = _consume_canonical_heap_helpers(lines, i, lineno)
                    tokens.append(_Tok("MARKER", "heap_alloc_helpers", lineno))
                    continue
                if directive.startswith(
                    ("ifdef", "ifndef", "if", "elif", "else", "endif")
                ):
                    head = directive.split()[0]
                    raise CReadbackParseError(
                        f"conditional compilation (#{head})",
                        "preprocessor branches are outside plain C99 readback",
                        lineno,
                    )
                head = directive.split()[0] if directive else ""
                raise CReadbackParseError(
                    f"preprocessor directive (#{head})",
                    "unsupported preprocessor directive",
                    lineno,
                )

        # Scan characters on this line handling /* ... */ and // ... comments.
        pos = 0
        length = len(raw_line)
        while pos < length:
            if in_block_comment:
                end = raw_line.find("*/", pos)
                if end == -1:
                    block_buf.append(raw_line[pos:])
                    pos = length
                else:
                    block_buf.append(raw_line[pos:end])
                    comment_text = "\n".join(block_buf)
                    _maybe_emit_comment_marker(comment_text, block_start_line, tokens)
                    block_buf.clear()
                    in_block_comment = False
                    pos = end + 2
                continue

            ch = raw_line[pos]
            if ch in " \t\r\f\v":
                pos += 1
                continue
            if raw_line.startswith("//", pos):
                break
            if raw_line.startswith("/*", pos):
                in_block_comment = True
                block_start_line = lineno
                block_buf.clear()
                pos += 2
                continue
            if ch in ('"', "'"):
                raise CReadbackParseError(
                    "string/character literal",
                    "string and character literals are outside plain numeric C99",
                    lineno,
                )

            m = _TOKEN_RE.match(raw_line, pos)
            if m is None:
                raise CReadbackParseError(
                    f"unexpected character {ch!r}",
                    f"cannot tokenize {raw_line[pos : pos + 16]!r}",
                    lineno,
                )
            kind = m.lastgroup
            assert kind is not None
            tokens.append(_Tok(kind, m.group(), lineno))
            pos = m.end()

    if in_block_comment:
        raise CReadbackParseError(
            "unterminated comment",
            "unterminated /* ... */ comment",
            block_start_line,
        )

    tokens.append(_Tok("EOF", "", max(n_lines, 1)))
    return tokens, fp_contract_off


def _maybe_emit_comment_marker(
    comment_text: str, line: int, tokens: list[_Tok]
) -> None:
    m_atom = _ATOMIC_COMMENT_RE.match(comment_text)
    if m_atom is not None:
        tokens.append(_Tok("MARKER", f"atomic:{m_atom.group(1)}", line))
        return
    m_bar = _BARRIER_COMMENT_RE.match(comment_text)
    if m_bar is not None:
        tokens.append(_Tok("MARKER", f"barrier:{m_bar.group(1)}", line))
