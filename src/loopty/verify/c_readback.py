# SPDX-License-Identifier: MIT
"""Independent, zero-``loopy`` C99 readback parser and verifier (Proof L3).

Parses emitted plain C99 kernel source text back into a canonical loop, access,
and typed-expression IR and verifies structural and semantic correspondence
against a :class:`~loopty.ir.lir.LIRKernel` or :class:`~loopty.ir.term.Term`
specification.

Design invariants:

- **Independent from the printer**: shares zero code with
  :mod:`loopty.ir.lir`'s C99 emitter (``_CEmitter``).
- **Zero ``loopy`` imports**: operates purely on C99 source text,
  :class:`~loopty.ir.lir.LIRKernel`, and :class:`~loopty.ir.term.Term`.
- **Strict layering**: lives in ``loopty.verify`` (L1) and imports only the
  Python standard library and ``loopty.ir`` (L0).
- **Honest evidence**: accepted kernels carry the explicit evidence label
  ``"readback-checked"`` (never conflated with ``"Lean-proved"``); unsupported
  constructs (OpenMP pragmas, SIMD intrinsics, BLAS/microkernel calls,
  ``while``/``goto``/pointer arithmetic) are refused by name as
  ``"not read back"``; semantic discrepancies (altered bounds, wrong strides,
  swapped indices, narrowed integer counters, dropped/reordered statements,
  wrong operators, tampered helper bodies) are refused as ``"refused"``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from loopty.ir.lir import (
    AddressSpace,
    LIRAlloc,
    LIRAtomic,
    LIRBarrier,
    LIRBinary,
    LIRCall,
    LIRCast,
    LIRConst,
    LIRExpr,
    LIRFor,
    LIRIf,
    LIRKernel,
    LIRLet,
    LIRLoad,
    LIRParam,
    LIRSelect,
    LIRStmt,
    LIRStore,
    LIRType,
    LIRUnary,
    LIRVar,
    emit_c,
    lower_term_to_lir,
)
from loopty.ir.term import Term

__all__ = [
    "CAlloc",
    "CAtomic",
    "CBarrier",
    "CBinary",
    "CCall",
    "CCast",
    "CConst",
    "CExpr",
    "CIf",
    "CKernel",
    "CLet",
    "CLoad",
    "CLoop",
    "CParam",
    "CReadbackMismatch",
    "CReadbackParseError",
    "CReadbackReport",
    "CSelect",
    "CStmt",
    "CStore",
    "CUnary",
    "CVar",
    "parse_c99_kernel",
    "report_from_legacy_read_back",
    "verify_c_readback",
]


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class CReadbackParseError(ValueError):
    """Raised when C99 source uses syntax outside the plain-C99 readback subset."""

    def __init__(self, construct: str, detail: str, line: int) -> None:
        self.construct = construct
        self.detail = detail
        self.line = line
        super().__init__(f"line {line}: {construct}: {detail}")


class CReadbackMismatch(ValueError):
    """Semantic or structural mismatch between parsed C99 and its specification."""

    def __init__(self, kind: str, message: str, line: int | None = None) -> None:
        self.kind = kind
        self.message = message
        self.line = line
        prefix = f"line {line}: " if line is not None else ""
        super().__init__(f"[{kind}] {prefix}{message}")


# ---------------------------------------------------------------------------
# Canonical Readback IR
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CParam:
    """One parsed C99 function parameter."""

    name: str
    dtype: str
    is_pointer: bool
    is_const: bool = False
    is_restrict: bool = False
    line: int = 0


@dataclass(frozen=True)
class CConst:
    """Typed scalar constant parsed from C99."""

    value: bool | int | float
    dtype: str


@dataclass(frozen=True)
class CVar:
    """Scalar variable reference (parameter, loop counter, let, or scalar local)."""

    name: str
    dtype: str


@dataclass(frozen=True)
class CLoad:
    """1D indexed load ``buffer[index]``."""

    buffer: str
    index: CExpr
    dtype: str


@dataclass(frozen=True)
class CUnary:
    """Unary operator ``-``, ``!``, or ``~``."""

    op: str
    operand: CExpr
    dtype: str


@dataclass(frozen=True)
class CBinary:
    """Binary operator with exact C99 result dtype.

    ``//`` and ``%`` denote Euclidean floor division and modulus from verified
    ``loopty_floordiv_i64`` / ``loopty_mod_i64`` helpers (or floating ``floor``
    / ``fmod``); ``c_rem`` denotes raw C truncating integer ``%`` so it can
    never silently alias floor modulus.
    """

    op: str
    left: CExpr
    right: CExpr
    dtype: str


@dataclass(frozen=True)
class CSelect:
    """Ternary conditional expression ``cond ? then_expr : else_expr``."""

    cond: CExpr
    then_expr: CExpr
    else_expr: CExpr
    dtype: str


@dataclass(frozen=True)
class CCast:
    """Explicit C99 type cast ``(dtype)(expr)``."""

    dtype: str
    expr: CExpr


@dataclass(frozen=True)
class CCall:
    """Pure scalar ``<math.h>`` / ``<stdlib.h>`` function call."""

    func: str
    args: tuple[CExpr, ...]
    dtype: str


CExpr = CConst | CVar | CLoad | CUnary | CBinary | CSelect | CCast | CCall


@dataclass(frozen=True)
class CAlloc:
    """Local scalar or 1D buffer declaration inside the kernel body."""

    name: str
    dtype: str
    size: CExpr | None = None
    init: CExpr | None = None
    line: int = 0


@dataclass(frozen=True)
class CLet:
    """Immutable local ``const T name = value;`` binding."""

    name: str
    dtype: str
    value: CExpr
    line: int = 0


@dataclass(frozen=True)
class CStore:
    """Scalar or indexed buffer assignment (``=``, ``+=``, ``-=``, ``*=``, ``/=``)."""

    buffer: str
    index: CExpr | None
    op: str | None
    value: CExpr
    line: int = 0


@dataclass(frozen=True)
class CAtomic:
    """Annotated atomic memory update."""

    buffer: str
    index: CExpr
    op: str
    value: CExpr
    result_var: str | None = None
    line: int = 0


@dataclass(frozen=True)
class CLoop:
    """Structured ascending ``for`` loop."""

    var: str
    dtype: str
    start: CExpr
    stop: CExpr
    step: CExpr
    inclusive: bool
    body: tuple[CStmt, ...]
    line: int = 0


@dataclass(frozen=True)
class CIf:
    """Structured ``if`` / ``else`` statement."""

    cond: CExpr
    then_body: tuple[CStmt, ...]
    else_body: tuple[CStmt, ...] = ()
    line: int = 0


@dataclass(frozen=True)
class CBarrier:
    """Annotated barrier marker."""

    scope: str
    line: int = 0


CStmt = CAlloc | CLet | CStore | CAtomic | CLoop | CIf | CBarrier


@dataclass(frozen=True)
class CKernel:
    """Canonical IR parsed from a single standalone C99 kernel file."""

    name: str
    return_type: str | None
    params: tuple[CParam, ...]
    body: tuple[CStmt, ...]
    helpers: frozenset[str] = frozenset()
    fp_contract_off: bool = False


# ---------------------------------------------------------------------------
# Readback Report
# ---------------------------------------------------------------------------

_ALL_CHECKED_PROPERTIES: tuple[str, ...] = (
    "signature",
    "loop_nests",
    "bounds_and_strides",
    "array_subscripts",
    "read_write_sets",
    "reduction_ops",
    "arithmetic_expressions",
    "integer_widths",
)


@dataclass(frozen=True)
class CReadbackReport:
    """Result of reading generated C99 back and verifying it against a spec.

    Attributes:
        name: Kernel name.
        verdict: ``"accepted"``, ``"refused"``, or ``"not read back"``.
        evidence_label: Explicit evidence status: ``"readback-checked"`` when
            accepted, ``"refused"`` when a discrepancy was detected, or
            ``"not read back"`` when the target or C construct is outside the
            plain-C99 readback subset.
        backend: Which C99 readback path produced the report (``"lir-c99"``,
            ``"loopy-c99"``, or a non-C target name).
        reason: Human-readable summary when not accepted.
        mismatches: All structured mismatch diagnostics collected during checks.
        not_read_construct: Named construct that caused ``"not read back"``.
        read_buffers: Sorted names of buffers read by the parsed C kernel.
        written_buffers: Sorted names of buffers written by the parsed C kernel.
        loop_vars: Ordered loop induction variables encountered in the C kernel.
        reduction_ops: Sorted reduction combine operators found in the C kernel.
        statement_count: Number of checked statements.
        checked_properties: Names of properties checked by readback.
        needs: Additional caller-level preconditions (for example integer
            overflow side conditions on caller scalars).
        parsed: Parsed :class:`CKernel` when available (hidden from ``repr``).
    """

    name: str
    verdict: str
    evidence_label: str
    backend: str = "lir-c99"
    reason: str = ""
    mismatches: tuple[str, ...] = ()
    not_read_construct: str = ""
    read_buffers: tuple[str, ...] = ()
    written_buffers: tuple[str, ...] = ()
    loop_vars: tuple[str, ...] = ()
    reduction_ops: tuple[str, ...] = ()
    statement_count: int = 0
    checked_properties: tuple[str, ...] = ()
    needs: tuple[str, ...] = ()
    parsed: CKernel | None = field(default=None, repr=False)

    @property
    def accepted(self) -> bool:
        """Whether generated C99 was read back and verified against the spec."""
        return self.verdict == "accepted"

    @property
    def refused(self) -> bool:
        """Whether generated C99 contradicted the specification."""
        return self.verdict == "refused"

    def __str__(self) -> str:
        if self.accepted:
            parts = [
                f"C readback [{self.evidence_label}] ({self.backend}): "
                f"{self.statement_count} statements"
            ]
            if self.loop_vars:
                parts.append(f"loops=({', '.join(self.loop_vars)})")
            if self.read_buffers:
                parts.append(f"reads=({', '.join(self.read_buffers)})")
            if self.written_buffers:
                parts.append(f"writes=({', '.join(self.written_buffers)})")
            if self.reduction_ops:
                parts.append(f"reductions=({', '.join(self.reduction_ops)})")
            if self.needs:
                parts.append(f"needs=({'; '.join(self.needs)})")
            return ", ".join(parts)
        detail = self.reason or ("; ".join(self.mismatches) if self.mismatches else "")
        return f"C readback [{self.evidence_label}] ({self.backend}): {detail}"


# ---------------------------------------------------------------------------
# C99 Type Table & Rules
# ---------------------------------------------------------------------------

_INT_WIDTHS: dict[str, tuple[int, bool]] = {
    # scalar -> (bit_width, is_signed)
    "bool": (1, False),
    "i8": (8, True),
    "u8": (8, False),
    "i16": (16, True),
    "u16": (16, False),
    "i32": (32, True),
    "u32": (32, False),
    "i64": (64, True),
    "u64": (64, False),
}

_FLOAT_SCALARS = frozenset({"f32", "f64"})
_INT_SCALARS = frozenset(_INT_WIDTHS.keys()) - {"bool"}

#: Exact allowed C99 scalar type spellings -> canonical scalar name.
_C_TYPE_MAP: dict[tuple[str, ...], str] = {
    ("bool",): "bool",
    ("_Bool",): "bool",
    ("int8_t",): "i8",
    ("signed", "char"): "i8",
    ("uint8_t",): "u8",
    ("unsigned", "char"): "u8",
    ("int16_t",): "i16",
    ("short",): "i16",
    ("signed", "short"): "i16",
    ("uint16_t",): "u16",
    ("unsigned", "short"): "u16",
    ("int32_t",): "i32",
    ("int",): "i32",
    ("signed", "int"): "i32",
    ("uint32_t",): "u32",
    ("unsigned", "int"): "u32",
    ("unsigned",): "u32",
    ("int64_t",): "i64",
    ("long",): "i64",
    ("long", "int"): "i64",
    ("long", "long"): "i64",
    ("long", "long", "int"): "i64",
    ("signed", "long"): "i64",
    ("signed", "long", "long"): "i64",
    ("ptrdiff_t",): "i64",
    ("uint64_t",): "u64",
    ("unsigned", "long"): "u64",
    ("unsigned", "long", "int"): "u64",
    ("unsigned", "long", "long"): "u64",
    ("unsigned", "long", "long", "int"): "u64",
    ("size_t",): "u64",
    ("float",): "f32",
    ("double",): "f64",
}

_TYPE_START_WORDS: frozenset[str] = frozenset(
    w for words in _C_TYPE_MAP for w in words
) | frozenset({"const", "void", "char"})


def _usual_arith_type(left: str, right: str) -> str:
    """C99 usual arithmetic conversions on canonical scalar types."""
    if left == "f64" or right == "f64":
        return "f64"
    if left == "f32" or right == "f32":
        return "f32"

    # Integer promotion: narrower than int32 promotes to int32.
    def promote(t: str) -> str:
        bits, _signed = _INT_WIDTHS.get(t, (32, True))
        return "i32" if bits < 32 else t

    a = promote(left)
    b = promote(right)
    if a == b:
        return a
    ab, asgn = _INT_WIDTHS[a]
    bb, bsgn = _INT_WIDTHS[b]
    if asgn == bsgn:
        return a if ab >= bb else b
    if not asgn and ab >= bb:
        return a
    if not bsgn and bb >= ab:
        return b
    if asgn and ab > bb:
        return a
    if bsgn and bb > ab:
        return b
    return "u64" if max(ab, bb) == 64 else "u32"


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
    "exp": ("exp", 1, "f64"),
    "expf": ("exp", 1, "f32"),
    "exp2": ("exp2", 1, "f64"),
    "exp2f": ("exp2", 1, "f32"),
    "log": ("log", 1, "f64"),
    "logf": ("log", 1, "f32"),
    "log2": ("log2", 1, "f64"),
    "log2f": ("log2", 1, "f32"),
    "log10": ("log10", 1, "f64"),
    "log10f": ("log10", 1, "f32"),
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
    "floor": ("floor", 1, "f64"),
    "floorf": ("floor", 1, "f32"),
    "ceil": ("ceil", 1, "f64"),
    "ceilf": ("ceil", 1, "f32"),
    "erf": ("erf", 1, "f64"),
    "erff": ("erf", 1, "f32"),
    "erfc": ("erfc", 1, "f64"),
    "erfcf": ("erfc", 1, "f32"),
    "fmin": ("min", 2, "f64"),
    "fminf": ("min", 2, "f32"),
    "fmax": ("max", 2, "f64"),
    "fmaxf": ("max", 2, "f32"),
    "pow": ("pow", 2, "f64"),
    "powf": ("pow", 2, "f32"),
    "fmod": ("fmod", 2, "f64"),
    "fmodf": ("fmod", 2, "f32"),
}

_HELPER_BINARY_OPS: dict[str, str] = {
    "loopty_floordiv_i64": "//",
    "loopty_mod_i64": "%",
    "loopty_min_i64": "min",
    "loopty_max_i64": "max",
}

#: Exact canonical token sequences for each allowed static inline helper body.
_CANONICAL_HELPER_TOKENS: dict[str, tuple[str, ...]] = {
    "loopty_floordiv_i64": (
        "static",
        "inline",
        "int64_t",
        "loopty_floordiv_i64",
        "(",
        "int64_t",
        "a",
        ",",
        "int64_t",
        "b",
        ")",
        "{",
        "int64_t",
        "q",
        "=",
        "a",
        "/",
        "b",
        ";",
        "int64_t",
        "r",
        "=",
        "a",
        "%",
        "b",
        ";",
        "if",
        "(",
        "r",
        "!=",
        "0",
        "&&",
        "(",
        "(",
        "r",
        "<",
        "0",
        ")",
        "!=",
        "(",
        "b",
        "<",
        "0",
        ")",
        ")",
        ")",
        "q",
        "-=",
        "1",
        ";",
        "return",
        "q",
        ";",
        "}",
    ),
    "loopty_mod_i64": (
        "static",
        "inline",
        "int64_t",
        "loopty_mod_i64",
        "(",
        "int64_t",
        "a",
        ",",
        "int64_t",
        "b",
        ")",
        "{",
        "int64_t",
        "r",
        "=",
        "a",
        "%",
        "b",
        ";",
        "if",
        "(",
        "r",
        "!=",
        "0",
        "&&",
        "(",
        "(",
        "r",
        "<",
        "0",
        ")",
        "!=",
        "(",
        "b",
        "<",
        "0",
        ")",
        ")",
        ")",
        "r",
        "+=",
        "b",
        ";",
        "return",
        "r",
        ";",
        "}",
    ),
    "loopty_min_i64": (
        "static",
        "inline",
        "int64_t",
        "loopty_min_i64",
        "(",
        "int64_t",
        "a",
        ",",
        "int64_t",
        "b",
        ")",
        "{",
        "return",
        "a",
        "<",
        "b",
        "?",
        "a",
        ":",
        "b",
        ";",
        "}",
    ),
    "loopty_max_i64": (
        "static",
        "inline",
        "int64_t",
        "loopty_max_i64",
        "(",
        "int64_t",
        "a",
        ",",
        "int64_t",
        "b",
        ")",
        "{",
        "return",
        "a",
        ">",
        "b",
        "?",
        "a",
        ":",
        "b",
        ";",
        "}",
    ),
}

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


# ---------------------------------------------------------------------------
# Independent Recursive-Descent C99 Parser
# ---------------------------------------------------------------------------


class _C99Parser:
    """Strict recursive-descent parser for plain Loopty C99 kernels."""

    def __init__(self, tokens: Sequence[_Tok], fp_contract_off: bool) -> None:
        self.tokens = tokens
        self.pos = 0
        self.fp_contract_off = fp_contract_off
        self.helpers: set[str] = set()
        self.tampered_helpers: list[tuple[str, int]] = []
        # Scoped symbol tables: name -> (dtype, is_buffer, is_const)
        self._scopes: list[dict[str, tuple[str, bool, bool]]] = []

    def _peek(self, offset: int = 0) -> _Tok:
        idx = self.pos + offset
        if idx >= len(self.tokens):
            return self.tokens[-1]
        return self.tokens[idx]

    def _next(self) -> _Tok:
        tok = self._peek()
        if tok.kind != "EOF":
            self.pos += 1
        return tok

    def _expect(self, text: str, construct: str = "syntax") -> _Tok:
        tok = self._peek()
        if tok.text != text:
            raise CReadbackParseError(
                construct,
                f"expected {text!r}, found {tok.text!r}",
                tok.line,
            )
        return self._next()

    def _push_scope(self) -> None:
        self._scopes.append({})

    def _pop_scope(self) -> None:
        self._scopes.pop()

    def _bind(self, name: str, dtype: str, *, is_buffer: bool, is_const: bool) -> None:
        self._scopes[-1][name] = (dtype, is_buffer, is_const)

    def _lookup(self, name: str, line: int) -> tuple[str, bool, bool]:
        for scope in reversed(self._scopes):
            if name in scope:
                return scope[name]
        raise CReadbackParseError(
            f"undeclared identifier {name}",
            f"identifier {name!r} is not declared in scope",
            line,
        )

    def parse_file(self) -> CKernel:
        kernel: CKernel | None = None
        while self._peek().kind != "EOF":
            tok = self._peek()
            if tok.kind == "IDENT" and tok.text == "static":
                self._parse_helper()
                continue
            if kernel is not None:
                raise CReadbackParseError(
                    "multiple function definitions",
                    f"unexpected top-level token {tok.text!r} "
                    f"after kernel {kernel.name!r}",
                    tok.line,
                )
            kernel = self._parse_kernel_function()
        if kernel is None:
            raise CReadbackParseError(
                "missing kernel function",
                "no non-static kernel function found in C99 source",
                self._peek().line,
            )
        return kernel

    def _parse_helper(self) -> None:
        start_pos = self.pos
        start_line = self._peek().line
        # Collect tokens through matching '}' of this static helper.
        depth = 0
        seen_brace = False
        helper_tokens: list[str] = []
        while self._peek().kind != "EOF":
            tok = self._next()
            if tok.kind == "MARKER":
                raise CReadbackParseError(
                    "helper marker",
                    "unexpected marker inside static helper",
                    tok.line,
                )
            helper_tokens.append(tok.text)
            if tok.text == "{":
                depth += 1
                seen_brace = True
            elif tok.text == "}":
                depth -= 1
                if seen_brace and depth == 0:
                    break
        if not seen_brace or depth != 0:
            raise CReadbackParseError(
                "malformed helper function",
                "unbalanced braces in static helper",
                start_line,
            )
        # Identify helper name: static inline int64_t <name>(...)
        name = helper_tokens[3] if len(helper_tokens) > 4 else "<unknown>"
        expected = _CANONICAL_HELPER_TOKENS.get(name)
        if expected is None:
            raise CReadbackParseError(
                f"unsupported helper function {name}",
                f"unknown static helper {name!r} at token {start_pos}",
                start_line,
            )
        if tuple(helper_tokens) != expected:
            # Record tampered helper so verification reports a semantic refusal!
            self.tampered_helpers.append((name, start_line))
        self.helpers.add(name)

    def _parse_type_spec(
        self, *, allow_void: bool = False, allow_const: bool = True
    ) -> tuple[str | None, bool]:
        """Parse optional ``const`` + C99 scalar type (or ``void``)."""
        is_const = False
        words: list[str] = []
        start_line = self._peek().line
        while self._peek().kind == "IDENT":
            w = self._peek().text
            if w == "const":
                if not allow_const:
                    raise CReadbackParseError(
                        "unexpected const",
                        "const qualifier not allowed here",
                        self._peek().line,
                    )
                is_const = True
                self._next()
                continue
            if w in _TYPE_START_WORDS:
                words.append(w)
                self._next()
                continue
            break
        if not words:
            tok = self._peek()
            raise CReadbackParseError(
                "type specifier",
                f"expected C99 type specifier, found {tok.text!r}",
                tok.line,
            )
        if words == ["void"]:
            if not allow_void:
                raise CReadbackParseError(
                    "void type", "void is not a valid scalar type here", start_line
                )
            return None, is_const
        if words == ["char"]:
            raise CReadbackParseError(
                "unqualified char",
                "plain char has implementation-defined signedness; use int8_t/uint8_t",
                start_line,
            )
        key = tuple(words)
        if key not in _C_TYPE_MAP:
            raise CReadbackParseError(
                f"unsupported C type {' '.join(words)}",
                f"type {' '.join(words)!r} is outside the plain-C99 readback subset",
                start_line,
            )
        return _C_TYPE_MAP[key], is_const

    def _parse_kernel_function(self) -> CKernel:
        tok = self._peek()
        if tok.kind == "IDENT" and tok.text in _FORBIDDEN_STATEMENTS:
            raise CReadbackParseError(
                f"unsupported construct {tok.text}",
                f"{tok.text!r} is not allowed at top level",
                tok.line,
            )
        ret_type, ret_const = self._parse_type_spec(allow_void=True, allow_const=False)
        if ret_const:
            raise CReadbackParseError(
                "const return type", "const return type unsupported", tok.line
            )
        name_tok = self._peek()
        if name_tok.kind != "IDENT":
            raise CReadbackParseError(
                "kernel name",
                f"expected kernel identifier, found {name_tok.text!r}",
                name_tok.line,
            )
        self._next()
        self._expect("(", "parameter list")
        params: list[CParam] = []
        if self._peek().text == "void" and self._peek(1).text == ")":
            self._next()
        elif self._peek().text != ")":
            while True:
                p_line = self._peek().line
                p_dtype, p_const = self._parse_type_spec(
                    allow_void=False, allow_const=True
                )
                assert p_dtype is not None
                is_ptr = False
                is_restrict = False
                if self._peek().text == "*":
                    is_ptr = True
                    self._next()
                    if self._peek().text == "*":
                        raise CReadbackParseError(
                            "pointer-to-pointer",
                            "double pointers are outside the plain-C99 subset",
                            self._peek().line,
                        )
                    while self._peek().kind == "IDENT" and self._peek().text in (
                        "restrict",
                        "__restrict",
                        "__restrict__",
                        "const",
                    ):
                        q = self._next().text
                        if "restrict" in q:
                            is_restrict = True
                pname_tok = self._peek()
                if pname_tok.kind != "IDENT":
                    raise CReadbackParseError(
                        "parameter name",
                        f"expected parameter name, found {pname_tok.text!r}",
                        pname_tok.line,
                    )
                self._next()
                if self._peek().text == "[":
                    raise CReadbackParseError(
                        "array parameter syntax",
                        "use pointer parameters for buffers",
                        self._peek().line,
                    )
                params.append(
                    CParam(
                        name=pname_tok.text,
                        dtype=p_dtype,
                        is_pointer=is_ptr,
                        is_const=p_const,
                        is_restrict=is_restrict,
                        line=p_line,
                    )
                )
                if self._peek().text == ",":
                    self._next()
                    continue
                break
        self._expect(")", "parameter list")
        self._expect("{", "kernel body")

        self._push_scope()
        try:
            for p in params:
                self._bind(p.name, p.dtype, is_buffer=p.is_pointer, is_const=p.is_const)
            body = self._parse_block_stmts()
        finally:
            self._pop_scope()
        self._expect("}", "kernel body")

        return CKernel(
            name=name_tok.text,
            return_type=ret_type,
            params=tuple(params),
            body=body,
            helpers=frozenset(self.helpers),
            fp_contract_off=self.fp_contract_off,
        )

    def _looks_like_type_start(self) -> bool:
        tok = self._peek()
        if tok.kind != "IDENT":
            return False
        if tok.text in _TYPE_START_WORDS:
            # Make sure it isn't a variable named something else — C keywords/types
            # cannot be identifiers in our subset.
            return True
        return False

    def _parse_block_stmts(self) -> tuple[CStmt, ...]:
        stmts: list[CStmt] = []
        while self._peek().kind != "EOF" and self._peek().text != "}":
            stmts.append(self._parse_stmt())
        return tuple(stmts)

    def _parse_stmt(self) -> CStmt:
        tok = self._peek()
        if tok.kind == "MARKER":
            self._next()
            if tok.text.startswith("barrier:"):
                return CBarrier(scope=tok.text.split(":", 1)[1], line=tok.line)
            if tok.text.startswith("atomic:"):
                return self._parse_atomic_stmt(tok.text.split(":", 1)[1], tok.line)
            raise CReadbackParseError(
                "marker", f"unknown marker {tok.text!r}", tok.line
            )

        if tok.text == ";":
            raise CReadbackParseError(
                "empty statement", "empty ';' statement is refused", tok.line
            )
        if tok.text == "*":
            raise CReadbackParseError(
                "pointer dereference",
                "raw pointer arithmetic/dereference is refused",
                tok.line,
            )
        if tok.kind == "IDENT":
            if tok.text in _FORBIDDEN_STATEMENTS:
                raise CReadbackParseError(
                    f"unsupported statement {tok.text}",
                    f"{tok.text!r} is outside the plain-C99 readback subset",
                    tok.line,
                )
            if tok.text == "return":
                raise CReadbackParseError(
                    "return statement",
                    "early return inside kernel body is outside the readback subset",
                    tok.line,
                )
            if tok.text == "for":
                return self._parse_for()
            if tok.text == "if":
                return self._parse_if()
            if self._looks_like_type_start():
                return self._parse_decl()
            return self._parse_assign_or_store()

        raise CReadbackParseError(
            "unexpected statement token",
            f"unexpected token {tok.text!r} at start of statement",
            tok.line,
        )

    def _parse_for(self) -> CLoop:
        line = self._expect("for", "for loop").line
        self._expect("(", "for header")
        loop_dtype, is_const = self._parse_type_spec(
            allow_void=False, allow_const=False
        )
        assert loop_dtype is not None and not is_const
        if loop_dtype not in _INT_SCALARS:
            raise CReadbackParseError(
                "non-integer loop counter",
                f"loop counter must be an integer type, got {loop_dtype}",
                line,
            )
        var_tok = self._peek()
        if var_tok.kind != "IDENT":
            raise CReadbackParseError(
                "loop variable",
                f"expected loop variable, found {var_tok.text!r}",
                var_tok.line,
            )
        var_name = self._next().text
        self._expect("=", "for init")
        start_expr = self._parse_expr()
        self._expect(";", "for init")

        self._push_scope()
        try:
            self._bind(var_name, loop_dtype, is_buffer=False, is_const=False)

            # Condition: var < stop  OR  var <= stop
            cond_lhs = self._peek()
            if cond_lhs.kind != "IDENT" or cond_lhs.text != var_name:
                raise CReadbackParseError(
                    "non-canonical loop condition",
                    f"expected loop variable {var_name!r} on LHS of condition, "
                    f"found {cond_lhs.text!r}",
                    cond_lhs.line,
                )
            self._next()
            cmp_tok = self._next()
            if cmp_tok.text == "<":
                inclusive = False
            elif cmp_tok.text == "<=":
                inclusive = True
            else:
                raise CReadbackParseError(
                    f"unsupported loop bound operator {cmp_tok.text!r}",
                    "for-loop condition must use '<' or '<='",
                    cmp_tok.line,
                )
            stop_expr = self._parse_expr()
            self._expect(";", "for condition")

            # Step: var += step  OR  ++var  OR  var++  OR  var = var + step
            step_expr = self._parse_for_step(var_name, loop_dtype)
            self._expect(")", "for header")
            self._expect("{", "for body")
            body = self._parse_block_stmts()
            self._expect("}", "for body")
        finally:
            self._pop_scope()

        return CLoop(
            var=var_name,
            dtype=loop_dtype,
            start=start_expr,
            stop=stop_expr,
            step=step_expr,
            inclusive=inclusive,
            body=body,
            line=line,
        )

    def _parse_for_step(self, var_name: str, loop_dtype: str) -> CExpr:
        tok = self._peek()
        if tok.text == "++":
            self._next()
            v = self._next()
            if v.kind != "IDENT" or v.text != var_name:
                raise CReadbackParseError(
                    "loop step mismatch",
                    f"expected ++{var_name}, found ++{v.text}",
                    v.line,
                )
            return CConst(1, loop_dtype)
        if tok.kind == "IDENT" and tok.text == var_name:
            self._next()
            op = self._next()
            if op.text == "++":
                return CConst(1, loop_dtype)
            if op.text == "+=":
                return self._parse_expr()
            if op.text == "=":
                lhs = self._next()
                plus = self._next()
                if lhs.kind == "IDENT" and lhs.text == var_name and plus.text == "+":
                    return self._parse_expr()
                raise CReadbackParseError(
                    "unsupported loop step",
                    f"loop step must increment {var_name}",
                    op.line,
                )
            raise CReadbackParseError(
                f"unsupported loop step operator {op.text!r}",
                "for-loop step must be ascending (+= or ++)",
                op.line,
            )
        raise CReadbackParseError(
            "unsupported loop step",
            f"expected ascending step for {var_name!r}, found {tok.text!r}",
            tok.line,
        )

    def _parse_if(self) -> CIf:
        line = self._expect("if", "if statement").line
        self._expect("(", "if condition")
        cond = self._parse_expr()
        self._expect(")", "if condition")
        self._expect("{", "if body")
        self._push_scope()
        try:
            then_body = self._parse_block_stmts()
        finally:
            self._pop_scope()
        self._expect("}", "if body")
        else_body: tuple[CStmt, ...] = ()
        if self._peek().kind == "IDENT" and self._peek().text == "else":
            self._next()
            if self._peek().kind == "IDENT" and self._peek().text == "if":
                else_body = (self._parse_if(),)
            else:
                self._expect("{", "else body")
                self._push_scope()
                try:
                    else_body = self._parse_block_stmts()
                finally:
                    self._pop_scope()
                self._expect("}", "else body")
        return CIf(cond=cond, then_body=then_body, else_body=else_body, line=line)

    def _parse_decl(self) -> CStmt:
        line = self._peek().line
        dtype, is_const = self._parse_type_spec(allow_void=False, allow_const=True)
        assert dtype is not None
        if self._peek().text == "*":
            raise CReadbackParseError(
                "local pointer declaration",
                "local pointer variables are outside the plain-C99 readback subset",
                self._peek().line,
            )
        name_tok = self._peek()
        if name_tok.kind != "IDENT":
            raise CReadbackParseError(
                "declaration name",
                f"expected variable name, found {name_tok.text!r}",
                name_tok.line,
            )
        name = self._next().text

        # Local array declaration: T buf[size];
        if self._peek().text == "[":
            if is_const:
                raise CReadbackParseError(
                    "const local array", "const local array not supported", line
                )
            self._next()
            size_expr = self._parse_expr()
            self._expect("]", "array size")
            if self._peek().text == "[":
                raise CReadbackParseError(
                    "multi-dimensional local array",
                    "local arrays must be 1D linearized",
                    self._peek().line,
                )
            self._expect(";", "array declaration")
            self._bind(name, dtype, is_buffer=True, is_const=False)
            return CAlloc(name=name, dtype=dtype, size=size_expr, init=None, line=line)

        # Immutable let: const T name = expr;
        if is_const:
            self._expect("=", "const let binding")
            val = self._parse_expr()
            self._expect(";", "const let binding")
            self._bind(name, dtype, is_buffer=False, is_const=True)
            return CLet(name=name, dtype=dtype, value=val, line=line)

        # Mutable scalar alloc: T name [= expr];
        init_expr: CExpr | None = None
        if self._peek().text == "=":
            self._next()
            init_expr = self._parse_expr()
        self._expect(";", "scalar declaration")
        self._bind(name, dtype, is_buffer=False, is_const=False)
        return CAlloc(name=name, dtype=dtype, size=None, init=init_expr, line=line)

    def _parse_assign_or_store(self) -> CStore:
        name_tok = self._next()
        line = name_tok.line
        if self._peek().text == "(":
            # Bare statement-level function call (e.g. cblas_dgemm(...);)
            construct = _classify_unsupported_call(name_tok.text)
            raise CReadbackParseError(
                construct,
                f"statement-level call {name_tok.text!r} is outside plain C99",
                line,
            )
        _dtype, is_buffer, is_const = self._lookup(name_tok.text, line)
        index_expr: CExpr | None = None
        if self._peek().text == "[":
            if not is_buffer:
                raise CReadbackParseError(
                    "subscript on scalar",
                    f"scalar {name_tok.text!r} cannot be indexed",
                    line,
                )
            self._next()
            index_expr = self._parse_expr()
            self._expect("]", "subscript")
            if self._peek().text == "[":
                raise CReadbackParseError(
                    "multi-dimensional subscript",
                    "array accesses must be 1D linearized",
                    self._peek().line,
                )
        elif is_buffer:
            raise CReadbackParseError(
                "pointer assignment",
                f"direct assignment to pointer {name_tok.text!r} is refused",
                line,
            )

        op_tok = self._next()
        op_map = {"=": None, "+=": "+", "-=": "-", "*=": "*", "/=": "/"}
        if op_tok.text not in op_map:
            raise CReadbackParseError(
                f"unsupported assignment operator {op_tok.text!r}",
                f"expected one of =, +=, -=, *=, /=, found {op_tok.text!r}",
                op_tok.line,
            )
        if is_const:
            kind_s = "buffer" if is_buffer else "variable"
            raise CReadbackParseError(
                f"write to const {name_tok.text}",
                f"cannot assign to const {kind_s} {name_tok.text!r}",
                line,
            )
        val_expr = self._parse_expr()
        self._expect(";", "assignment")
        return CStore(
            buffer=name_tok.text,
            index=index_expr,
            op=op_map[op_tok.text],
            value=val_expr,
            line=line,
        )

    def _parse_atomic_stmt(self, op: str, line: int) -> CAtomic:
        if op in ("min", "max"):
            # /* atomic_min */ if ((val) < buf[idx]) buf[idx] = val;
            self._expect("if", "atomic min/max")
            self._expect("(", "atomic min/max")
            val_cmp = self._parse_expr()
            cmp_tok = self._next()
            expected_cmp = "<" if op == "min" else ">"
            if cmp_tok.text != expected_cmp:
                raise CReadbackParseError(
                    "malformed atomic min/max",
                    f"expected {expected_cmp!r} in atomic_{op}, found {cmp_tok.text!r}",
                    cmp_tok.line,
                )
            lhs_load = self._parse_expr()
            if not isinstance(lhs_load, CLoad):
                raise CReadbackParseError(
                    "malformed atomic target",
                    "atomic min/max must compare against a buffer load",
                    line,
                )
            self._expect(")", "atomic min/max")
            store = self._parse_assign_or_store()
            if (
                store.op is not None
                or store.buffer != lhs_load.buffer
                or store.index != lhs_load.index
                or store.value != val_cmp
            ):
                raise CReadbackParseError(
                    "malformed atomic min/max",
                    "atomic min/max assignment does not match its comparison",
                    line,
                )
            return CAtomic(
                buffer=store.buffer,
                index=lhs_load.index,
                op=op,
                value=store.value,
                result_var=None,
                line=line,
            )

        # /* atomic_add|and|or|xor|xchg */ buf[idx] <op>= val;
        name_tok = self._next()
        _dtype, is_buffer, is_const = self._lookup(name_tok.text, name_tok.line)
        if not is_buffer or is_const:
            raise CReadbackParseError(
                "invalid atomic target",
                f"atomic target {name_tok.text!r} must be a writable buffer",
                name_tok.line,
            )
        self._expect("[", "atomic subscript")
        idx_expr = self._parse_expr()
        self._expect("]", "atomic subscript")
        expected_assign = {
            "add": "+=",
            "and": "&=",
            "or": "|=",
            "xor": "^=",
            "xchg": "=",
        }[op]
        self._expect(expected_assign, f"atomic_{op}")
        val_expr = self._parse_expr()
        self._expect(";", f"atomic_{op}")
        return CAtomic(
            buffer=name_tok.text,
            index=idx_expr,
            op=op,
            value=val_expr,
            result_var=None,
            line=line,
        )

    # --- Expressions (C99 precedence) ---

    def _parse_expr(self) -> CExpr:
        expr = self._parse_or()
        if self._peek().text == "?":
            self._next()
            then_expr = self._parse_expr()
            self._expect(":", "ternary expression")
            else_expr = self._parse_expr()
            dtype = _usual_arith_type(then_expr.dtype, else_expr.dtype)
            return CSelect(expr, then_expr, else_expr, dtype)
        return expr

    def _parse_or(self) -> CExpr:
        left = self._parse_and()
        while self._peek().text == "||":
            self._next()
            right = self._parse_and()
            left = CBinary("||", left, right, "bool")
        return left

    def _parse_and(self) -> CExpr:
        left = self._parse_equality()
        while self._peek().text == "&&":
            self._next()
            right = self._parse_equality()
            left = CBinary("&&", left, right, "bool")
        return left

    def _parse_equality(self) -> CExpr:
        left = self._parse_relational()
        while self._peek().text in ("==", "!="):
            op = self._next().text
            right = self._parse_relational()
            left = CBinary(op, left, right, "bool")
        return left

    def _parse_relational(self) -> CExpr:
        left = self._parse_additive()
        while self._peek().text in ("<", "<=", ">", ">="):
            op = self._next().text
            right = self._parse_additive()
            left = CBinary(op, left, right, "bool")
        return left

    def _parse_additive(self) -> CExpr:
        left = self._parse_multiplicative()
        while self._peek().text in ("+", "-"):
            op = self._next().text
            right = self._parse_multiplicative()
            dtype = _usual_arith_type(left.dtype, right.dtype)
            left = CBinary(op, left, right, dtype)
        return left

    def _parse_multiplicative(self) -> CExpr:
        left = self._parse_unary()
        while self._peek().text in ("*", "/", "%"):
            op = self._next().text
            right = self._parse_unary()
            dtype = _usual_arith_type(left.dtype, right.dtype)
            if op == "%" and dtype not in _FLOAT_SCALARS:
                # Distinguish raw C truncating integer % from Euclidean floor mod.
                left = CBinary("c_rem", left, right, dtype)
            else:
                left = CBinary(op, left, right, dtype)
        return left

    def _is_cast_ahead(self) -> bool:
        if self._peek().text != "(":
            return False
        t1 = self._peek(1)
        if t1.kind != "IDENT" or t1.text not in _TYPE_START_WORDS:
            return False
        # Scan type words up to closing ')'.
        k = 1
        while self._peek(k).kind == "IDENT" and self._peek(k).text in _TYPE_START_WORDS:
            k += 1
        return self._peek(k).text == ")"

    def _parse_unary(self) -> CExpr:
        tok = self._peek()
        if self._is_cast_ahead():
            self._next()  # '('
            target_dtype, _ = self._parse_type_spec(allow_void=False, allow_const=False)
            assert target_dtype is not None
            self._expect(")", "type cast")
            inner = self._parse_unary()
            return CCast(target_dtype, inner)
        if tok.text in ("-", "!", "~"):
            self._next()
            operand = self._parse_unary()
            if tok.text == "!":
                dtype = "bool"
            elif operand.dtype in _FLOAT_SCALARS:
                dtype = operand.dtype
            else:
                dtype = _usual_arith_type(operand.dtype, "i32")
            return CUnary(tok.text, operand, dtype)
        if tok.text == "+":
            self._next()
            return self._parse_unary()
        if tok.text in ("*", "&", "++", "--"):
            raise CReadbackParseError(
                f"unsupported unary operator {tok.text!r}",
                f"unary {tok.text!r} is outside the plain-C99 readback subset",
                tok.line,
            )
        if tok.kind == "IDENT" and tok.text == "sizeof":
            raise CReadbackParseError(
                "sizeof operator", "sizeof is outside the readback subset", tok.line
            )
        return self._parse_postfix()

    def _parse_postfix(self) -> CExpr:
        expr = self._parse_primary()
        if self._peek().text in ("++", "--", "->", "."):
            tok = self._peek()
            raise CReadbackParseError(
                f"unsupported postfix operator {tok.text!r}",
                f"postfix {tok.text!r} is outside the readback subset",
                tok.line,
            )
        return expr

    def _parse_primary(self) -> CExpr:
        tok = self._peek()
        if tok.text == "(":
            self._next()
            inner = self._parse_expr()
            self._expect(")", "parenthesized expression")
            return inner
        if tok.kind == "INT":
            self._next()
            return _parse_int_literal(tok.text, tok.line)
        if tok.kind == "FLOAT":
            self._next()
            return _parse_float_literal(tok.text, tok.line)
        if tok.kind == "IDENT":
            self._next()
            name = tok.text
            if name == "true":
                return CConst(True, "bool")
            if name == "false":
                return CConst(False, "bool")
            if name == "INT64_MIN":
                return CConst(-(1 << 63), "i64")
            if name == "INT32_MIN":
                return CConst(-(1 << 31), "i32")
            if name == "NAN":
                return CConst(math.nan, "f32")
            if name == "INFINITY":
                return CConst(math.inf, "f32")

            # Function call
            if self._peek().text == "(":
                self._next()
                args: list[CExpr] = []
                if self._peek().text != ")":
                    while True:
                        args.append(self._parse_expr())
                        if self._peek().text == ",":
                            self._next()
                            continue
                        break
                self._expect(")", f"call to {name}")
                return self._build_call(name, tuple(args), tok.line)

            dtype, is_buffer, _is_const = self._lookup(name, tok.line)
            if self._peek().text == "[":
                if not is_buffer:
                    raise CReadbackParseError(
                        "subscript on scalar",
                        f"scalar {name!r} cannot be indexed",
                        tok.line,
                    )
                self._next()
                idx = self._parse_expr()
                self._expect("]", "array load")
                if self._peek().text == "[":
                    raise CReadbackParseError(
                        "multi-dimensional subscript",
                        "array loads must be 1D linearized",
                        self._peek().line,
                    )
                return CLoad(buffer=name, index=idx, dtype=dtype)
            if is_buffer:
                raise CReadbackParseError(
                    "unindexed pointer value",
                    f"buffer {name!r} used as a pointer value without subscript",
                    tok.line,
                )
            return CVar(name=name, dtype=dtype)

        raise CReadbackParseError(
            "unexpected expression token",
            f"unexpected token {tok.text!r} in expression",
            tok.line,
        )

    def _build_call(self, name: str, args: tuple[CExpr, ...], line: int) -> CExpr:
        if name in _HELPER_BINARY_OPS:
            if name not in self.helpers:
                raise CReadbackParseError(
                    f"undeclared helper {name}",
                    f"call to {name!r} without matching static inline helper",
                    line,
                )
            if len(args) != 2:
                raise CReadbackParseError(
                    f"arity mismatch for {name}",
                    f"{name} takes 2 arguments, got {len(args)}",
                    line,
                )
            return CBinary(_HELPER_BINARY_OPS[name], args[0], args[1], "i64")

        entry = _ALLOWED_MATH_CALLS.get(name)
        if entry is None:
            construct = _classify_unsupported_call(name)
            raise CReadbackParseError(
                construct,
                f"function {name!r} is outside the plain-C99 math allowlist",
                line,
            )
        canon, arity, ret_dtype = entry
        if len(args) != arity:
            raise CReadbackParseError(
                f"arity mismatch for {name}",
                f"{name} takes {arity} argument(s), got {len(args)}",
                line,
            )
        if canon in ("min", "max", "pow"):
            return CBinary(canon, args[0], args[1], ret_dtype)
        if canon == "fmod":
            return CBinary("%", args[0], args[1], ret_dtype)
        return CCall(func=canon, args=args, dtype=ret_dtype)


def _parse_int_literal(text: str, line: int) -> CConst:
    m = re.fullmatch(r"(0[xX][0-9a-fA-F]+|[0-9]+)([uUlL]*)", text)
    if m is None:
        raise CReadbackParseError("integer literal", f"invalid literal {text!r}", line)
    digits, suffix = m.group(1), m.group(2).upper()
    val = int(digits, 0)
    if suffix == "":
        dtype = "i32" if val < (1 << 31) else "i64"
    elif suffix == "U":
        dtype = "u32" if val < (1 << 32) else "u64"
    elif suffix in ("L", "LL"):
        dtype = "i64"
    elif suffix in ("UL", "LU", "ULL", "LLU"):
        dtype = "u64"
    else:
        raise CReadbackParseError(
            "integer literal suffix", f"unsupported suffix {suffix!r}", line
        )
    return CConst(val, dtype)


def _parse_float_literal(text: str, line: int) -> CConst:
    if text[-1] in ("f", "F"):
        return CConst(float(text[:-1]), "f32")
    if text[-1] in ("l", "L"):
        raise CReadbackParseError(
            "long double literal",
            "long double is outside the C99 readback subset",
            line,
        )
    return CConst(float(text), "f64")


def parse_c99_kernel(code: str) -> CKernel:
    """Parse standalone plain C99 kernel text into a canonical :class:`CKernel`.

    Raises :class:`CReadbackParseError` on any construct outside the verified
    plain-C99 subset (e.g. OpenMP pragmas, SIMD intrinsics, BLAS calls,
    ``while``/``goto``, pointer arithmetic, macros).
    """
    tokens, fp_contract_off = _preprocess_and_lex(code)
    parser = _C99Parser(tokens, fp_contract_off)
    kernel = parser.parse_file()
    if parser.tampered_helpers:
        name, line = parser.tampered_helpers[0]
        raise CReadbackMismatch(
            "helper_tampered",
            f"helper function {name!r} does not match its canonical "
            "floor/mod/min/max definition",
            line,
        )
    return kernel


# ---------------------------------------------------------------------------
# Exact Multivariate Integer Polynomial Normal Form (for Bounds/Strides/Indices)
# ---------------------------------------------------------------------------

_Poly = dict[tuple[str, ...], int]


def _poly_const(c: int) -> _Poly:
    return {(): c} if c != 0 else {}


def _poly_var(name: str) -> _Poly:
    return {(name,): 1}


def _poly_add(a: _Poly, b: _Poly, sign: int = 1) -> _Poly:
    out = dict(a)
    for k, v in b.items():
        nv = out.get(k, 0) + sign * v
        if nv == 0:
            out.pop(k, None)
        else:
            out[k] = nv
    return out


def _poly_mul(a: _Poly, b: _Poly) -> _Poly:
    out: _Poly = {}
    for ka, va in a.items():
        for kb, vb in b.items():
            key = tuple(sorted((*ka, *kb)))
            nv = out.get(key, 0) + va * vb
            if nv == 0:
                out.pop(key, None)
            else:
                out[key] = nv
    return out


def _lir_to_int_poly(expr: LIRExpr) -> _Poly | None:
    if isinstance(expr, LIRConst):
        if isinstance(expr.value, bool) or not isinstance(expr.value, int):
            return None
        return _poly_const(expr.value)
    if isinstance(expr, LIRVar):
        if not expr.dtype.is_int:
            return None
        return _poly_var(expr.name)
    if isinstance(expr, LIRUnary) and expr.op == "-":
        p = _lir_to_int_poly(expr.operand)
        return None if p is None else _poly_add({}, p, sign=-1)
    if isinstance(expr, LIRBinary) and expr.op in ("+", "-", "*"):
        lp = _lir_to_int_poly(expr.left)
        rp = _lir_to_int_poly(expr.right)
        if lp is None or rp is None:
            return None
        if expr.op == "+":
            return _poly_add(lp, rp, sign=1)
        if expr.op == "-":
            return _poly_add(lp, rp, sign=-1)
        return _poly_mul(lp, rp)
    if isinstance(expr, LIRCast) and expr.dtype.is_int:
        return _lir_to_int_poly(expr.expr)
    return None


def _c_to_int_poly(expr: CExpr) -> _Poly | None:
    if isinstance(expr, CConst):
        if isinstance(expr.value, bool) or not isinstance(expr.value, int):
            return None
        return _poly_const(expr.value)
    if isinstance(expr, CVar):
        if expr.dtype not in _INT_SCALARS:
            return None
        return _poly_var(expr.name)
    if isinstance(expr, CUnary) and expr.op == "-":
        p = _c_to_int_poly(expr.operand)
        return None if p is None else _poly_add({}, p, sign=-1)
    if isinstance(expr, CBinary) and expr.op in ("+", "-", "*"):
        lp = _c_to_int_poly(expr.left)
        rp = _c_to_int_poly(expr.right)
        if lp is None or rp is None:
            return None
        if expr.op == "+":
            return _poly_add(lp, rp, sign=1)
        if expr.op == "-":
            return _poly_add(lp, rp, sign=-1)
        return _poly_mul(lp, rp)
    if isinstance(expr, CCast) and expr.dtype in _INT_SCALARS:
        return _c_to_int_poly(expr.expr)
    return None


def _has_narrow_int_subexpr(expr: CExpr, min_bits: int) -> str | None:
    """Return a diagnostic if any subexpr in ``expr`` narrows below ``min_bits``."""
    if isinstance(expr, CVar):
        bits, _ = _INT_WIDTHS.get(expr.dtype, (64, True))
        if bits < min_bits:
            return (
                f"variable {expr.name!r} has narrowed type "
                f"{expr.dtype} (< {min_bits}-bit)"
            )
        return None
    if isinstance(expr, CCast):
        bits, _ = _INT_WIDTHS.get(expr.dtype, (64, True))
        if bits < min_bits:
            return (
                f"explicit cast to narrowed integer type "
                f"{expr.dtype} (< {min_bits}-bit)"
            )
        return _has_narrow_int_subexpr(expr.expr, min_bits)
    if isinstance(expr, CUnary):
        return _has_narrow_int_subexpr(expr.operand, min_bits)
    if isinstance(expr, CBinary):
        bits, _ = _INT_WIDTHS.get(expr.dtype, (64, True))
        # Allow pure constant expressions like `0 + 1` in i32 when promoted,
        # but forbid narrowing when variables are involved.
        if bits < min_bits and not (
            _is_const_only(expr.left) and _is_const_only(expr.right)
        ):
            return (
                f"binary {expr.op!r} evaluated in narrowed integer type "
                f"{expr.dtype} (< {min_bits}-bit)"
            )
        return _has_narrow_int_subexpr(expr.left, min_bits) or _has_narrow_int_subexpr(
            expr.right, min_bits
        )
    if isinstance(expr, CLoad):
        return _has_narrow_int_subexpr(expr.index, min_bits)
    if isinstance(expr, CSelect):
        return _has_narrow_int_subexpr(
            expr.then_expr, min_bits
        ) or _has_narrow_int_subexpr(expr.else_expr, min_bits)
    return None


def _is_const_only(expr: CExpr) -> bool:
    if isinstance(expr, CConst):
        return True
    if isinstance(expr, CUnary):
        return _is_const_only(expr.operand)
    if isinstance(expr, CCast):
        return _is_const_only(expr.expr)
    return False


# ---------------------------------------------------------------------------
# Independent Read/Write/Loop/Reduction Extractor (on parsed CKernel)
# ---------------------------------------------------------------------------


def _analyze_parsed_kernel(
    ck: CKernel,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...], int]:
    """Return ``(reads, writes, loop_vars, reduction_ops, stmt_count)``."""
    reads: set[str] = set()
    writes: set[str] = set()
    loop_vars: list[str] = []
    reduction_ops: set[str] = set()
    scalar_allocs: set[str] = set()
    stmt_count = 0

    def walk_expr(e: CExpr) -> None:
        if isinstance(e, CLoad):
            reads.add(e.buffer)
            walk_expr(e.index)
        elif isinstance(e, CUnary):
            walk_expr(e.operand)
        elif isinstance(e, CBinary):
            walk_expr(e.left)
            walk_expr(e.right)
        elif isinstance(e, CSelect):
            walk_expr(e.cond)
            walk_expr(e.then_expr)
            walk_expr(e.else_expr)
        elif isinstance(e, CCast):
            walk_expr(e.expr)
        elif isinstance(e, CCall):
            for a in e.args:
                walk_expr(a)

    def walk_stmts(stmts: Sequence[CStmt], loop_depth: int) -> None:
        nonlocal stmt_count
        for s in stmts:
            stmt_count += 1
            if isinstance(s, CAlloc):
                if s.size is not None:
                    walk_expr(s.size)
                else:
                    scalar_allocs.add(s.name)
                if s.init is not None:
                    walk_expr(s.init)
            elif isinstance(s, CLet):
                walk_expr(s.value)
            elif isinstance(s, CStore):
                if s.index is not None:
                    writes.add(s.buffer)
                    walk_expr(s.index)
                    if s.op is not None:
                        reads.add(s.buffer)
                        reduction_ops.add(s.op)
                elif loop_depth > 0 and s.buffer in scalar_allocs:
                    if s.op is not None:
                        reduction_ops.add(s.op)
                    elif isinstance(s.value, CBinary) and s.value.op in (
                        "+",
                        "*",
                        "min",
                        "max",
                    ):
                        if (
                            isinstance(s.value.left, CVar)
                            and s.value.left.name == s.buffer
                        ) or (
                            isinstance(s.value.right, CVar)
                            and s.value.right.name == s.buffer
                        ):
                            reduction_ops.add(s.value.op)
                walk_expr(s.value)
            elif isinstance(s, CAtomic):
                writes.add(s.buffer)
                reads.add(s.buffer)
                walk_expr(s.index)
                walk_expr(s.value)
                reduction_ops.add(f"atomic_{s.op}")
            elif isinstance(s, CLoop):
                loop_vars.append(s.var)
                walk_expr(s.start)
                walk_expr(s.stop)
                walk_expr(s.step)
                walk_stmts(s.body, loop_depth + 1)
            elif isinstance(s, CIf):
                walk_expr(s.cond)
                walk_stmts(s.then_body, loop_depth)
                walk_stmts(s.else_body, loop_depth)

    walk_stmts(ck.body, loop_depth=0)
    return (
        tuple(sorted(reads)),
        tuple(sorted(writes)),
        tuple(loop_vars),
        tuple(sorted(reduction_ops)),
        stmt_count,
    )


def _analyze_lir_buffers(kernel: LIRKernel) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return ``(read_buffers, written_buffers)`` from the reference ``LIRKernel``."""
    reads: set[str] = set()
    writes: set[str] = set()
    buf_names: set[str] = {p.name for p in kernel.params if p.is_buffer}

    def walk_expr(e: LIRExpr) -> None:
        if isinstance(e, LIRLoad):
            if e.indices:
                reads.add(e.buffer)
                for idx in e.indices:
                    walk_expr(idx)
        elif isinstance(e, LIRUnary):
            walk_expr(e.operand)
        elif isinstance(e, LIRBinary):
            walk_expr(e.left)
            walk_expr(e.right)
        elif isinstance(e, LIRSelect):
            walk_expr(e.cond)
            walk_expr(e.then_val)
            walk_expr(e.else_val)
        elif isinstance(e, LIRCast):
            walk_expr(e.expr)
        elif isinstance(e, LIRCall):
            for a in e.args:
                walk_expr(a)

    def walk_stmts(stmts: Sequence[LIRStmt]) -> None:
        for s in stmts:
            if isinstance(s, LIRAlloc):
                if s.is_buffer:
                    buf_names.add(s.name)
                    for dim in s.shape:
                        walk_expr(dim)
                    if s.init is not None:
                        writes.add(s.name)
                        walk_expr(s.init)
                elif s.init is not None:
                    walk_expr(s.init)
            elif isinstance(s, LIRLet):
                walk_expr(s.value)
            elif isinstance(s, LIRStore):
                if s.indices:
                    writes.add(s.buffer)
                    for idx in s.indices:
                        walk_expr(idx)
                    if s.op is not None:
                        reads.add(s.buffer)
                walk_expr(s.value)
            elif isinstance(s, LIRAtomic):
                writes.add(s.buffer)
                reads.add(s.buffer)
                for idx in s.indices:
                    walk_expr(idx)
                walk_expr(s.value)
            elif isinstance(s, LIRFor):
                walk_expr(s.start)
                walk_expr(s.stop)
                walk_expr(s.step)
                walk_stmts(s.body)
            elif isinstance(s, LIRIf):
                walk_expr(s.cond)
                walk_stmts(s.then_body)
                walk_stmts(s.else_body)

    walk_stmts(kernel.body)
    return tuple(sorted(reads)), tuple(sorted(writes))


# ---------------------------------------------------------------------------
# Independent Semantic & Structural Correspondence Checker
# ---------------------------------------------------------------------------


class _LIRReadbackChecker:
    """Checks parsed :class:`CKernel` against a reference :class:`LIRKernel`."""

    def __init__(self, spec: LIRKernel, parsed: CKernel) -> None:
        self.spec = spec
        self.parsed = parsed
        self.mismatches: list[str] = []
        self.buffer_shapes: dict[str, tuple[LIRExpr, ...]] = {
            p.name: p.shape for p in spec.params if p.is_buffer
        }
        self.buffer_dtypes: dict[str, str] = {
            p.name: p.dtype.scalar for p in spec.params if p.is_buffer
        }

    def _fail(self, kind: str, msg: str, line: int | None = None) -> None:
        prefix = f"line {line}: " if line is not None else ""
        self.mismatches.append(f"[{kind}] {prefix}{msg}")

    def run(self) -> None:
        self._check_signature()
        self._check_block(self.spec.body, self.parsed.body, context="kernel body")
        # Independent read/write buffer set cross-check.
        spec_reads, spec_writes = _analyze_lir_buffers(self.spec)
        c_reads, c_writes, _, _, _ = _analyze_parsed_kernel(self.parsed)
        if spec_reads != c_reads:
            self._fail(
                "read_write_set",
                f"read buffer set mismatch: spec={spec_reads}, parsed={c_reads}",
            )
        if spec_writes != c_writes:
            self._fail(
                "read_write_set",
                f"written buffer set mismatch: spec={spec_writes}, parsed={c_writes}",
            )

    def _check_signature(self) -> None:
        if self.parsed.name != self.spec.name:
            self._fail(
                "signature",
                f"kernel name mismatch: spec={self.spec.name!r}, "
                f"parsed={self.parsed.name!r}",
            )
        spec_ret = (
            None if self.spec.return_type is None else self.spec.return_type.scalar
        )
        if self.parsed.return_type != spec_ret:
            self._fail(
                "signature",
                f"return type mismatch: spec={spec_ret!r}, "
                f"parsed={self.parsed.return_type!r}",
            )
        if len(self.parsed.params) != len(self.spec.params):
            self._fail(
                "signature",
                f"parameter count mismatch: spec={len(self.spec.params)}, "
                f"parsed={len(self.parsed.params)}",
            )
            return
        for sp, cp in zip(self.spec.params, self.parsed.params, strict=True):
            self._check_param(sp, cp)

    def _check_param(self, sp: LIRParam, cp: CParam) -> None:
        if sp.name != cp.name:
            self._fail(
                "signature",
                f"parameter name mismatch: spec={sp.name!r}, parsed={cp.name!r}",
                cp.line,
            )
        if sp.is_buffer != cp.is_pointer:
            self._fail(
                "signature",
                f"parameter {sp.name!r} pointer/scalar mismatch: "
                f"spec buffer={sp.is_buffer}, parsed pointer={cp.is_pointer}",
                cp.line,
            )
        if sp.dtype.scalar != cp.dtype:
            kind = (
                "integer_width"
                if sp.dtype.is_int and cp.dtype in _INT_SCALARS
                else "signature"
            )
            self._fail(
                kind,
                f"parameter {sp.name!r} type mismatch: "
                f"spec={sp.dtype.scalar}, parsed={cp.dtype}",
                cp.line,
            )
        if sp.is_buffer:
            expect_const = sp.readonly or sp.address_space is AddressSpace.CONSTANT
            if expect_const and not cp.is_const:
                self._fail(
                    "signature",
                    f"readonly buffer {sp.name!r} lost its const qualifier in C99",
                    cp.line,
                )
            if not expect_const and cp.is_const:
                self._fail(
                    "signature",
                    f"writable buffer {sp.name!r} unexpectedly marked const in C99",
                    cp.line,
                )

    def _linear_index_expr(self, buffer: str, indices: Sequence[LIRExpr]) -> LIRExpr:
        if len(indices) == 1:
            return indices[0]
        shape = self.buffer_shapes.get(buffer, ())
        acc: LIRExpr = indices[0]
        for k in range(1, len(indices)):
            dim_expr = shape[k] if k < len(shape) else LIRConst(1, LIRType.i64())
            prod = LIRBinary("*", acc, dim_expr, LIRType.i64())
            acc = LIRBinary("+", prod, indices[k], LIRType.i64())
        return acc

    def _buffer_total_size(self, shape: Sequence[LIRExpr]) -> LIRExpr:
        acc = shape[0]
        for dim in shape[1:]:
            acc = LIRBinary("*", acc, dim, LIRType.i64())
        return acc

    def _check_block(
        self,
        spec_stmts: Sequence[LIRStmt],
        c_stmts: Sequence[CStmt],
        *,
        context: str,
    ) -> None:
        si = 0
        ci = 0
        ns = len(spec_stmts)
        nc = len(c_stmts)

        while si < ns and ci < nc:
            s_stmt = spec_stmts[si]
            c_stmt = c_stmts[ci]

            # LIRAlloc(buffer, init=...) expands into CAlloc + init CLoop.
            if isinstance(s_stmt, LIRAlloc) and s_stmt.is_buffer:
                self.buffer_shapes[s_stmt.name] = s_stmt.shape
                self.buffer_dtypes[s_stmt.name] = s_stmt.dtype.scalar
                self._check_buffer_alloc(s_stmt, c_stmts, ci, context=context)
                si += 1
                ci += 2 if s_stmt.init is not None else 1
                continue

            # LIRAtomic with result_var expands into CLet + CAtomic.
            if isinstance(s_stmt, LIRAtomic) and s_stmt.result_var is not None:
                self._check_atomic_with_result(s_stmt, c_stmts, ci, context=context)
                si += 1
                ci += 2
                continue

            self._check_stmt(s_stmt, c_stmt, context=context)
            si += 1
            ci += 1

        if si < ns:
            dropped = [type(x).__name__ for x in spec_stmts[si:]]
            self._fail(
                "dropped_statement",
                f"in {context}: {ns - si} statement(s) missing from C99 ({dropped})",
            )
        elif ci < nc:
            extra = [type(x).__name__ for x in c_stmts[ci:]]
            self._fail(
                "extra_statement",
                f"in {context}: {nc - ci} unexpected extra statement(s) "
                f"in C99 ({extra})",
                getattr(c_stmts[ci], "line", None),
            )

    def _check_buffer_alloc(
        self,
        spec: LIRAlloc,
        c_stmts: Sequence[CStmt],
        ci: int,
        *,
        context: str,
    ) -> None:
        c_alloc = c_stmts[ci]
        if not isinstance(c_alloc, CAlloc) or c_alloc.size is None:
            self._fail(
                "statement_mismatch",
                f"in {context}: expected local array allocation for {spec.name!r}, "
                f"got {type(c_alloc).__name__}",
                getattr(c_alloc, "line", None),
            )
            return
        if c_alloc.name != spec.name:
            self._fail(
                "alloc",
                f"local buffer name mismatch: spec={spec.name!r}, "
                f"parsed={c_alloc.name!r}",
                c_alloc.line,
            )
        if c_alloc.dtype != spec.dtype.scalar:
            self._fail(
                "alloc",
                f"local buffer {spec.name!r} dtype mismatch: "
                f"spec={spec.dtype.scalar}, parsed={c_alloc.dtype}",
                c_alloc.line,
            )
        expected_size = self._buffer_total_size(spec.shape)
        self._check_index_expr(
            expected_size,
            c_alloc.size,
            kind="alloc_size",
            label=f"size of local buffer {spec.name!r}",
            line=c_alloc.line,
        )
        if spec.init is not None:
            if ci + 1 >= len(c_stmts) or not isinstance(c_stmts[ci + 1], CLoop):
                self._fail(
                    "dropped_statement",
                    f"missing initialization loop for local buffer {spec.name!r}",
                    c_alloc.line,
                )
                return
            init_loop = c_stmts[ci + 1]
            assert isinstance(init_loop, CLoop)
            if init_loop.dtype != "i64":
                self._fail(
                    "integer_width",
                    f"init loop for {spec.name!r} narrowed to {init_loop.dtype}",
                    init_loop.line,
                )
            self._check_index_expr(
                LIRConst(0, LIRType.i64()),
                init_loop.start,
                kind="loop_bound",
                label=f"init loop start for {spec.name!r}",
                line=init_loop.line,
                allow_const_i32=True,
            )
            self._check_index_expr(
                expected_size,
                init_loop.stop,
                kind="loop_bound",
                label=f"init loop stop for {spec.name!r}",
                line=init_loop.line,
            )
            self._check_index_expr(
                LIRConst(1, LIRType.i64()),
                init_loop.step,
                kind="loop_stride",
                label=f"init loop step for {spec.name!r}",
                line=init_loop.line,
            )
            if init_loop.inclusive:
                self._fail(
                    "loop_bound",
                    f"init loop for {spec.name!r} uses '<=' instead of '<'",
                    init_loop.line,
                )
            if len(init_loop.body) != 1 or not isinstance(init_loop.body[0], CStore):
                self._fail(
                    "alloc_init",
                    f"init loop for {spec.name!r} has malformed body",
                    init_loop.line,
                )
                return
            st = init_loop.body[0]
            if (
                st.buffer != spec.name
                or st.op is not None
                or not isinstance(st.index, CVar)
                or st.index.name != init_loop.var
            ):
                self._fail(
                    "alloc_init",
                    f"init loop store for {spec.name!r} does not initialize "
                    f"{spec.name}[{init_loop.var}]",
                    st.line,
                )
            self._check_expr(
                spec.init, st.value, label=f"init value of {spec.name!r}", line=st.line
            )

    def _check_atomic_with_result(
        self,
        spec: LIRAtomic,
        c_stmts: Sequence[CStmt],
        ci: int,
        *,
        context: str,
    ) -> None:
        if ci + 1 >= len(c_stmts):
            self._fail(
                "dropped_statement",
                f"in {context}: incomplete atomic with result_var {spec.result_var!r}",
                getattr(c_stmts[ci], "line", None),
            )
            return
        c_let = c_stmts[ci]
        c_atom = c_stmts[ci + 1]
        if not isinstance(c_let, CLet) or c_let.name != spec.result_var:
            self._fail(
                "atomic",
                f"expected result capture const {spec.result_var!r} "
                f"before atomic_{spec.op}",
                getattr(c_let, "line", None),
            )
        else:
            expected_load = LIRLoad(spec.buffer, spec.indices, spec.value.dtype)
            self._check_expr(
                expected_load,
                c_let.value,
                label=f"atomic result load {spec.result_var!r}",
                line=c_let.line,
            )
        self._check_stmt(spec, c_atom, context=context)

    def _check_stmt(self, spec: LIRStmt, c_stmt: CStmt, *, context: str) -> None:
        line = getattr(c_stmt, "line", None)
        if isinstance(spec, LIRAlloc):
            if not isinstance(c_stmt, CAlloc) or c_stmt.size is not None:
                self._fail(
                    "statement_mismatch",
                    f"in {context}: expected scalar alloc {spec.name!r}, "
                    f"got {type(c_stmt).__name__}",
                    line,
                )
                return
            if c_stmt.name != spec.name:
                self._fail(
                    "alloc",
                    f"scalar alloc name mismatch: spec={spec.name!r}, "
                    f"parsed={c_stmt.name!r}",
                    line,
                )
            if c_stmt.dtype != spec.dtype.scalar:
                self._fail(
                    "alloc",
                    f"scalar alloc {spec.name!r} dtype mismatch: "
                    f"spec={spec.dtype.scalar}, parsed={c_stmt.dtype}",
                    line,
                )
            if (spec.init is None) != (c_stmt.init is None):
                self._fail(
                    "alloc",
                    f"scalar alloc {spec.name!r} initializer presence mismatch",
                    line,
                )
            elif spec.init is not None and c_stmt.init is not None:
                self._check_expr(
                    spec.init, c_stmt.init, label=f"init of {spec.name!r}", line=line
                )
            return

        if isinstance(spec, LIRLet):
            if not isinstance(c_stmt, CLet):
                self._fail(
                    "statement_mismatch",
                    f"in {context}: expected const let {spec.name!r}, "
                    f"got {type(c_stmt).__name__}",
                    line,
                )
                return
            if c_stmt.name != spec.name:
                self._fail(
                    "let",
                    f"let name mismatch: spec={spec.name!r}, parsed={c_stmt.name!r}",
                    line,
                )
            if c_stmt.dtype != spec.resolved_dtype.scalar:
                self._fail(
                    "let",
                    f"let {spec.name!r} dtype mismatch: "
                    f"spec={spec.resolved_dtype.scalar}, parsed={c_stmt.dtype}",
                    line,
                )
            self._check_expr(
                spec.value, c_stmt.value, label=f"let {spec.name!r}", line=line
            )
            return

        if isinstance(spec, LIRStore):
            if not isinstance(c_stmt, CStore):
                self._fail(
                    "statement_mismatch",
                    f"in {context}: expected store to {spec.buffer!r}, "
                    f"got {type(c_stmt).__name__}",
                    line,
                )
                return
            if c_stmt.buffer != spec.buffer:
                self._fail(
                    "store_target",
                    f"store target mismatch: spec={spec.buffer!r}, "
                    f"parsed={c_stmt.buffer!r}",
                    line,
                )
            if c_stmt.op != spec.op:
                self._fail(
                    "operator",
                    f"store operator mismatch on {spec.buffer!r}: "
                    f"spec={spec.op or '='}, parsed={c_stmt.op or '='}",
                    line,
                )
            if bool(spec.indices) != (c_stmt.index is not None):
                self._fail(
                    "subscript",
                    f"store indexing mismatch on {spec.buffer!r}: "
                    f"spec indexed={bool(spec.indices)}, "
                    f"parsed indexed={c_stmt.index is not None}",
                    line,
                )
            elif spec.indices and c_stmt.index is not None:
                expected_idx = self._linear_index_expr(spec.buffer, spec.indices)
                self._check_index_expr(
                    expected_idx,
                    c_stmt.index,
                    kind="subscript",
                    label=f"store subscript on {spec.buffer!r}",
                    line=line,
                )
            self._check_expr(
                spec.value,
                c_stmt.value,
                label=f"store value to {spec.buffer!r}",
                line=line,
            )
            return

        if isinstance(spec, LIRAtomic):
            if not isinstance(c_stmt, CAtomic):
                self._fail(
                    "statement_mismatch",
                    f"in {context}: expected atomic_{spec.op} on {spec.buffer!r}, "
                    f"got {type(c_stmt).__name__}",
                    line,
                )
                return
            if c_stmt.buffer != spec.buffer or c_stmt.op != spec.op:
                self._fail(
                    "atomic",
                    f"atomic mismatch: spec=atomic_{spec.op}({spec.buffer}), "
                    f"parsed=atomic_{c_stmt.op}({c_stmt.buffer})",
                    line,
                )
            expected_idx = self._linear_index_expr(spec.buffer, spec.indices)
            self._check_index_expr(
                expected_idx,
                c_stmt.index,
                kind="subscript",
                label=f"atomic subscript on {spec.buffer!r}",
                line=line,
            )
            self._check_expr(
                spec.value,
                c_stmt.value,
                label=f"atomic value on {spec.buffer!r}",
                line=line,
            )
            return

        if isinstance(spec, LIRFor):
            if not isinstance(c_stmt, CLoop):
                self._fail(
                    "loop_nest",
                    f"in {context}: expected loop over {spec.var!r}, "
                    f"got {type(c_stmt).__name__}",
                    line,
                )
                return
            if c_stmt.var != spec.var:
                self._fail(
                    "loop_nest",
                    f"loop variable mismatch: spec={spec.var!r}, parsed={c_stmt.var!r}",
                    c_stmt.line,
                )
            expect_ty = spec.start.dtype.scalar
            if c_stmt.dtype != expect_ty:
                self._fail(
                    "integer_width",
                    f"loop {spec.var!r} counter type mismatch: "
                    f"spec={expect_ty}, parsed={c_stmt.dtype}",
                    c_stmt.line,
                )
            self._check_index_expr(
                spec.start,
                c_stmt.start,
                kind="loop_bound",
                label=f"loop {spec.var!r} lower bound",
                line=c_stmt.line,
            )
            c_stop_exclusive: CExpr = (
                CBinary("+", c_stmt.stop, CConst(1, c_stmt.dtype), c_stmt.dtype)
                if c_stmt.inclusive
                else c_stmt.stop
            )
            self._check_index_expr(
                spec.stop,
                c_stop_exclusive,
                kind="loop_bound",
                label=f"loop {spec.var!r} upper bound",
                line=c_stmt.line,
            )
            self._check_index_expr(
                spec.step,
                c_stmt.step,
                kind="loop_stride",
                label=f"loop {spec.var!r} stride",
                line=c_stmt.line,
            )
            self._check_block(spec.body, c_stmt.body, context=f"loop {spec.var}")
            return

        if isinstance(spec, LIRIf):
            if not isinstance(c_stmt, CIf):
                self._fail(
                    "guard",
                    f"in {context}: expected if-guard, got {type(c_stmt).__name__}",
                    line,
                )
                return
            self._check_expr(
                spec.cond, c_stmt.cond, label="if condition", line=c_stmt.line
            )
            self._check_block(spec.then_body, c_stmt.then_body, context="if-then")
            self._check_block(spec.else_body, c_stmt.else_body, context="if-else")
            return

        if isinstance(spec, LIRBarrier):
            if not isinstance(c_stmt, CBarrier):
                self._fail(
                    "barrier",
                    f"in {context}: expected barrier({spec.scope.value}), "
                    f"got {type(c_stmt).__name__}",
                    line,
                )
                return
            if c_stmt.scope != spec.scope.value:
                self._fail(
                    "barrier",
                    f"barrier scope mismatch: spec={spec.scope.value!r}, "
                    f"parsed={c_stmt.scope!r}",
                    c_stmt.line,
                )
            return

        self._fail(
            "unsupported_spec_stmt",
            f"unsupported LIR statement {type(spec).__name__} in {context}",
            line,
        )

    def _check_index_expr(
        self,
        spec: LIRExpr,
        parsed: CExpr,
        *,
        kind: str,
        label: str,
        line: int | None,
        allow_const_i32: bool = False,
    ) -> None:
        """Verify integer bound/stride/subscript expression & integer width."""
        spec_bits, _ = _INT_WIDTHS.get(spec.dtype.scalar, (64, True))
        if not (allow_const_i32 and isinstance(parsed, CConst)):
            narrow = _has_narrow_int_subexpr(parsed, spec_bits)
            if narrow is not None:
                self._fail("integer_width", f"{label}: {narrow}", line)
                return

        sp_poly = _lir_to_int_poly(spec)
        cp_poly = _c_to_int_poly(parsed)
        if sp_poly is not None and cp_poly is not None:
            if sp_poly != cp_poly:
                self._fail(
                    kind,
                    f"{label} mismatch: spec polynomial={sp_poly}, "
                    f"parsed polynomial={cp_poly}",
                    line,
                )
            return

        # Non-polynomial index expression (e.g. //, %, min, max, indirect load):
        # fall back to exact structural check.
        self._check_expr(spec, parsed, label=label, line=line)

    def _check_expr(
        self,
        spec: LIRExpr,
        parsed: CExpr,
        *,
        label: str,
        line: int | None,
    ) -> None:
        # Unwrap benign redundant same-type casts emitted by helper calls
        # (e.g. ((double)NAN), ((double)INFINITY), (int64_t)(x) where x is i64).
        if isinstance(spec, LIRConst):
            self._check_const(spec, parsed, label=label, line=line)
            return

        if isinstance(spec, LIRVar):
            if not isinstance(parsed, CVar) or parsed.name != spec.name:
                self._fail(
                    "expression",
                    f"{label}: expected variable {spec.name!r}, got {parsed!r}",
                    line,
                )
                return
            if parsed.dtype != spec.dtype.scalar:
                self._fail(
                    "type",
                    f"{label}: variable {spec.name!r} dtype mismatch: "
                    f"spec={spec.dtype.scalar}, parsed={parsed.dtype}",
                    line,
                )
            return

        if isinstance(spec, LIRLoad):
            if not spec.indices:
                if not isinstance(parsed, CVar) or parsed.name != spec.buffer:
                    self._fail(
                        "expression",
                        f"{label}: expected scalar load {spec.buffer!r}, "
                        f"got {parsed!r}",
                        line,
                    )
                    return
                if parsed.dtype != spec.dtype.scalar:
                    self._fail(
                        "type",
                        f"{label}: scalar load {spec.buffer!r} dtype mismatch: "
                        f"spec={spec.dtype.scalar}, parsed={parsed.dtype}",
                        line,
                    )
                return
            if not isinstance(parsed, CLoad):
                self._fail(
                    "expression",
                    f"{label}: expected load from {spec.buffer!r}, got {parsed!r}",
                    line,
                )
                return
            if parsed.buffer != spec.buffer:
                self._fail(
                    "read_buffer",
                    f"{label}: load buffer mismatch: "
                    f"spec={spec.buffer!r}, parsed={parsed.buffer!r}",
                    line,
                )
            if parsed.dtype != spec.dtype.scalar:
                self._fail(
                    "type",
                    f"{label}: load from {spec.buffer!r} dtype mismatch: "
                    f"spec={spec.dtype.scalar}, parsed={parsed.dtype}",
                    line,
                )
            expected_idx = self._linear_index_expr(spec.buffer, spec.indices)
            self._check_index_expr(
                expected_idx,
                parsed.index,
                kind="subscript",
                label=f"{label} subscript on {spec.buffer!r}",
                line=line,
            )
            return

        if isinstance(spec, LIRUnary):
            if not isinstance(parsed, CUnary) or parsed.op != spec.op:
                self._fail(
                    "operator",
                    f"{label}: expected unary {spec.op!r}, got {parsed!r}",
                    line,
                )
                return
            if parsed.dtype != spec.dtype.scalar:
                self._fail(
                    "type",
                    f"{label}: unary {spec.op!r} dtype mismatch: "
                    f"spec={spec.dtype.scalar}, parsed={parsed.dtype}",
                    line,
                )
            self._check_expr(
                spec.operand, parsed.operand, label=f"{label} operand", line=line
            )
            return

        if isinstance(spec, LIRBinary):
            self._check_binary(spec, parsed, label=label, line=line)
            return

        if isinstance(spec, LIRSelect):
            if not isinstance(parsed, CSelect):
                self._fail(
                    "expression",
                    f"{label}: expected ternary select, got {parsed!r}",
                    line,
                )
                return
            if parsed.dtype != spec.dtype.scalar:
                self._fail(
                    "type",
                    f"{label}: select dtype mismatch: "
                    f"spec={spec.dtype.scalar}, parsed={parsed.dtype}",
                    line,
                )
            self._check_expr(spec.cond, parsed.cond, label=f"{label} cond", line=line)
            self._check_expr(
                spec.then_val, parsed.then_expr, label=f"{label} then", line=line
            )
            self._check_expr(
                spec.else_val, parsed.else_expr, label=f"{label} else", line=line
            )
            return

        if isinstance(spec, LIRCast):
            if not isinstance(parsed, CCast) or parsed.dtype != spec.dtype.scalar:
                self._fail(
                    "cast",
                    f"{label}: expected cast to {spec.dtype.scalar}, got {parsed!r}",
                    line,
                )
                return
            self._check_expr(
                spec.expr, parsed.expr, label=f"{label} cast arg", line=line
            )
            return

        if isinstance(spec, LIRCall):
            # LIRCall("fmin"/"fmax"/"pow"/"fmod", (a, b)) emits the same C99
            # math call as LIRBinary("min"/"max"/"pow"/"%", a, b).
            call_to_bin = {
                "fmin": "min",
                "min": "min",
                "fmax": "max",
                "max": "max",
                "pow": "pow",
                "fmod": "%",
            }
            if (
                spec.func in call_to_bin
                and len(spec.args) == 2
                and isinstance(parsed, CBinary)
                and parsed.op == call_to_bin[spec.func]
            ):
                if parsed.dtype != spec.dtype.scalar:
                    self._fail(
                        "type",
                        f"{label}: call {spec.func!r} dtype mismatch: "
                        f"spec={spec.dtype.scalar}, parsed={parsed.dtype}",
                        line,
                    )
                c_left = parsed.left
                c_right = parsed.right
                if spec.func == "pow" and spec.dtype.scalar == "f64":
                    c_left = _unwrap_exact_cast(
                        c_left, spec.args[0].dtype.scalar, "f64"
                    )
                    c_right = _unwrap_exact_cast(
                        c_right, spec.args[1].dtype.scalar, "f64"
                    )
                self._check_expr(
                    spec.args[0], c_left, label=f"{label} arg[0]", line=line
                )
                self._check_expr(
                    spec.args[1], c_right, label=f"{label} arg[1]", line=line
                )
                return
            if not isinstance(parsed, CCall):
                self._fail(
                    "call",
                    f"{label}: expected call to {spec.func!r}, got {parsed!r}",
                    line,
                )
                return
            canon_spec = "abs" if spec.func == "fabs" else spec.func
            if parsed.func != canon_spec:
                self._fail(
                    "call",
                    f"{label}: call function mismatch: "
                    f"spec={canon_spec!r}, parsed={parsed.func!r}",
                    line,
                )
            if parsed.dtype != spec.dtype.scalar:
                self._fail(
                    "type",
                    f"{label}: call {canon_spec!r} dtype mismatch: "
                    f"spec={spec.dtype.scalar}, parsed={parsed.dtype}",
                    line,
                )
            if len(parsed.args) != len(spec.args):
                self._fail(
                    "call",
                    f"{label}: call {canon_spec!r} arity mismatch: "
                    f"spec={len(spec.args)}, parsed={len(parsed.args)}",
                    line,
                )
                return
            for k, (sa, ca) in enumerate(zip(spec.args, parsed.args, strict=True)):
                self._check_expr(sa, ca, label=f"{label} arg[{k}]", line=line)
            return

        self._fail(
            "unsupported_spec_expr",
            f"{label}: unsupported LIRExpr {type(spec).__name__}",
            line,
        )

    def _check_const(
        self,
        spec: LIRConst,
        parsed: CExpr,
        *,
        label: str,
        line: int | None,
    ) -> None:
        sc = spec.dtype.scalar
        val = spec.value
        # Special float constants emitted as ((double)NAN) / ((double)-INFINITY).
        if sc in _FLOAT_SCALARS:
            fv = float(val)
            p_inner = parsed
            p_dtype = parsed.dtype
            if isinstance(p_inner, CCast) and p_inner.dtype == sc:
                p_dtype = p_inner.dtype
                p_inner = p_inner.expr
            if math.isnan(fv):
                if (
                    p_dtype == sc
                    and isinstance(p_inner, CConst)
                    and isinstance(p_inner.value, float)
                    and math.isnan(p_inner.value)
                ):
                    return
                self._fail(
                    "literal", f"{label}: expected {sc} NaN, got {parsed!r}", line
                )
                return
            if math.isinf(fv):
                if fv > 0:
                    if (
                        p_dtype == sc
                        and isinstance(p_inner, CConst)
                        and isinstance(p_inner.value, float)
                        and math.isinf(p_inner.value)
                        and p_inner.value > 0
                    ):
                        return
                else:
                    if (
                        p_dtype == sc
                        and isinstance(p_inner, CUnary)
                        and p_inner.op == "-"
                        and isinstance(p_inner.operand, CConst)
                        and isinstance(p_inner.operand.value, float)
                        and math.isinf(p_inner.operand.value)
                        and p_inner.operand.value > 0
                    ):
                        return
                self._fail(
                    "literal", f"{label}: expected {sc} {fv}, got {parsed!r}", line
                )
                return

        # Negative numeric literal parsed as unary '-' on positive CConst.
        p_val: bool | int | float | None = None
        p_ty: str | None = None
        if isinstance(parsed, CConst):
            p_val = parsed.value
            p_ty = parsed.dtype
        elif (
            isinstance(parsed, CUnary)
            and parsed.op == "-"
            and isinstance(parsed.operand, CConst)
            and not isinstance(parsed.operand.value, bool)
        ):
            p_val = -parsed.operand.value
            p_ty = parsed.operand.dtype

        if p_val is None or p_ty is None:
            self._fail(
                "literal",
                f"{label}: expected literal {val!r} ({sc}), got {parsed!r}",
                line,
            )
            return
        if p_ty != sc:
            self._fail(
                "literal_type",
                f"{label}: literal type mismatch: "
                f"spec={sc} ({val!r}), parsed={p_ty} ({p_val!r})",
                line,
            )
            return
        if isinstance(val, bool) or isinstance(p_val, bool):
            if val is not p_val:
                self._fail(
                    "literal",
                    f"{label}: boolean literal mismatch: "
                    f"spec={val!r}, parsed={p_val!r}",
                    line,
                )
        elif val != p_val:
            self._fail(
                "literal",
                f"{label}: literal value mismatch: spec={val!r}, parsed={p_val!r}",
                line,
            )

    def _check_binary(
        self,
        spec: LIRBinary,
        parsed: CExpr,
        *,
        label: str,
        line: int | None,
    ) -> None:
        # Floating floor division: LIRBinary("//", a, b, f32/f64) -> floor[f](a / b)
        if spec.op == "//" and spec.dtype.is_float:
            if (
                isinstance(parsed, CCall)
                and parsed.func == "floor"
                and parsed.dtype == spec.dtype.scalar
                and len(parsed.args) == 1
                and isinstance(parsed.args[0], CBinary)
                and parsed.args[0].op == "/"
            ):
                div = parsed.args[0]
                self._check_expr(spec.left, div.left, label=f"{label} lhs", line=line)
                self._check_expr(spec.right, div.right, label=f"{label} rhs", line=line)
                return
            self._fail(
                "operator",
                f"{label}: expected float floor division floor(a / b), got {parsed!r}",
                line,
            )
            return

        # Normalized subtraction of a negative constant: x + (-k) emitted as x - k
        if (
            spec.op == "+"
            and isinstance(spec.right, LIRConst)
            and not isinstance(spec.right.value, bool)
            and spec.right.value < 0
            and isinstance(parsed, CBinary)
            and parsed.op == "-"
            and parsed.dtype == spec.dtype.scalar
        ):
            pos_const = LIRConst(-spec.right.value, spec.right.dtype)
            self._check_expr(spec.left, parsed.left, label=f"{label} lhs", line=line)
            self._check_const(pos_const, parsed.right, label=f"{label} rhs", line=line)
            return

        if not isinstance(parsed, CBinary):
            self._fail(
                "operator",
                f"{label}: expected binary {spec.op!r}, got {parsed!r}",
                line,
            )
            return

        if parsed.op != spec.op:
            self._fail(
                "operator",
                f"{label}: binary operator mismatch: "
                f"spec={spec.op!r}, parsed={parsed.op!r}",
                line,
            )
            return

        if parsed.dtype != spec.dtype.scalar:
            self._fail(
                "type",
                f"{label}: binary {spec.op!r} dtype mismatch: "
                f"spec={spec.dtype.scalar}, parsed={parsed.dtype}",
                line,
            )

        # Helper wrappers cast arguments to (int64_t) or (double) when calling
        # loopty_*_i64 or pow. Unwrap ONLY non-narrowing casts that match the
        # spec operand type.
        c_left = parsed.left
        c_right = parsed.right
        if spec.op in ("//", "%", "min", "max") and spec.dtype.is_int:
            c_left = _unwrap_exact_cast(c_left, spec.left.dtype.scalar, "i64")
            c_right = _unwrap_exact_cast(c_right, spec.right.dtype.scalar, "i64")
        elif spec.op == "pow" and spec.dtype.scalar == "f64":
            c_left = _unwrap_exact_cast(c_left, spec.left.dtype.scalar, "f64")
            c_right = _unwrap_exact_cast(c_right, spec.right.dtype.scalar, "f64")

        self._check_expr(spec.left, c_left, label=f"{label} lhs", line=line)
        self._check_expr(spec.right, c_right, label=f"{label} rhs", line=line)


def _unwrap_exact_cast(expr: CExpr, expected_inner: str, cast_ty: str) -> CExpr:
    if (
        isinstance(expr, CCast)
        and expr.dtype == cast_ty
        and expr.expr.dtype == expected_inner
    ):
        return expr.expr
    return expr


# ---------------------------------------------------------------------------
# Public Entrypoints
# ---------------------------------------------------------------------------


def _resolve_lir_spec(spec: Any) -> tuple[str, LIRKernel]:
    """Resolve a ``LIRKernel``, ``Term``, or ``@kernel`` into ``(name, LIRKernel)``."""
    if isinstance(spec, LIRKernel):
        return spec.name, spec
    if isinstance(spec, Term):
        return spec.name, lower_term_to_lir(spec)
    term = getattr(spec, "term", None)
    if isinstance(term, Term):
        return term.name, lower_term_to_lir(term)
    raise TypeError(
        "verify_c_readback expects a LIRKernel, Term, or @kernel, "
        f"got {type(spec).__name__}"
    )


def _lir_uses_complex(kernel: LIRKernel) -> bool:
    """Return True if ``kernel`` uses ``complex64`` or ``complex128`` dtypes."""
    if kernel.return_type is not None and kernel.return_type.is_complex:
        return True
    if any(p.dtype.is_complex for p in kernel.params):
        return True

    def _expr_has_complex(expr: LIRExpr) -> bool:
        if expr.dtype.is_complex:
            return True
        if isinstance(expr, LIRUnary):
            return _expr_has_complex(expr.operand)
        if isinstance(expr, LIRBinary):
            return _expr_has_complex(expr.left) or _expr_has_complex(expr.right)
        if isinstance(expr, LIRSelect):
            return (
                _expr_has_complex(expr.cond)
                or _expr_has_complex(expr.then_val)
                or _expr_has_complex(expr.else_val)
            )
        if isinstance(expr, LIRCall):
            return any(_expr_has_complex(a) for a in expr.args)
        if isinstance(expr, LIRCast):
            return _expr_has_complex(expr.expr)
        return False

    def _stmts_have_complex(stmts: Sequence[LIRStmt]) -> bool:
        for st in stmts:
            if isinstance(st, LIRAlloc):
                if st.dtype.is_complex or (
                    st.init is not None and _expr_has_complex(st.init)
                ):
                    return True
            elif isinstance(st, LIRLet):
                if st.resolved_dtype.is_complex or _expr_has_complex(st.value):
                    return True
            elif isinstance(st, LIRStore):
                if _expr_has_complex(st.value):
                    return True
            elif isinstance(st, LIRFor):
                if _stmts_have_complex(st.body):
                    return True
            elif isinstance(st, LIRIf):
                if (
                    _expr_has_complex(st.cond)
                    or _stmts_have_complex(st.then_body)
                    or _stmts_have_complex(st.else_body)
                ):
                    return True
            elif hasattr(st, "body") and _stmts_have_complex(st.body):
                return True
        return False

    return _stmts_have_complex(kernel.body)


def _is_schedule_like(obj: Any) -> bool:
    return (
        hasattr(obj, "_term")
        and hasattr(obj, "_layout")
        and hasattr(obj, "_order")
        and hasattr(obj, "_domains")
    )


def _schedule_has_transforms(schedule: Any) -> bool:
    return bool(
        getattr(schedule, "_steps", ())
        or getattr(schedule, "_gone", ())
        or getattr(schedule, "_windows", ())
        or getattr(schedule, "_substituted", ())
    )


def _check_parsed_against_original_term(
    term: Term,
    parsed: CKernel,
) -> list[str]:
    """Verify parsed C99 preserves the original ``Term``'s I/O & producer invariants.

    Catches ``Schedule -> LIR`` lowering bugs (such as dropped producers leaving
    uninitialized local buffers, or missing reads of input parameters) that a
    pure ``C == LIR`` check would otherwise rubber-stamp.
    """
    from loopty.ir.lir import _stmt_read_arrays
    from loopty.ir.term import ArrType

    mismatches: list[str] = []

    # 1. Detect uninitialized local array buffers read without ever being written.
    uninit_locals: set[str] = set()
    read_bufs: set[str] = set()
    written_bufs: set[str] = set()

    def _walk_expr(expr: CExpr) -> None:
        if isinstance(expr, CLoad):
            read_bufs.add(expr.buffer)
            _walk_expr(expr.index)
        elif isinstance(expr, CUnary):
            _walk_expr(expr.operand)
        elif isinstance(expr, CBinary):
            _walk_expr(expr.left)
            _walk_expr(expr.right)
        elif isinstance(expr, CSelect):
            _walk_expr(expr.cond)
            _walk_expr(expr.then_expr)
            _walk_expr(expr.else_expr)
        elif isinstance(expr, CCast):
            _walk_expr(expr.expr)
        elif isinstance(expr, CCall):
            for a in expr.args:
                _walk_expr(a)

    def _walk_stmts(stmts: Sequence[CStmt]) -> None:
        for st in stmts:
            if isinstance(st, CAlloc):
                if st.size is not None and st.init is None:
                    uninit_locals.add(st.name)
                if st.size is not None:
                    _walk_expr(st.size)
                if st.init is not None:
                    _walk_expr(st.init)
            elif isinstance(st, CLet):
                _walk_expr(st.value)
            elif isinstance(st, CStore):
                if st.index is not None:
                    written_bufs.add(st.buffer)
                    _walk_expr(st.index)
                    if st.op is not None:
                        read_bufs.add(st.buffer)
                _walk_expr(st.value)
            elif isinstance(st, CAtomic):
                written_bufs.add(st.buffer)
                read_bufs.add(st.buffer)
                _walk_expr(st.index)
                _walk_expr(st.value)
            elif isinstance(st, CLoop):
                _walk_expr(st.start)
                _walk_expr(st.stop)
                _walk_expr(st.step)
                _walk_stmts(st.body)
            elif isinstance(st, CIf):
                _walk_expr(st.cond)
                _walk_stmts(st.then_body)
                _walk_stmts(st.else_body)

    _walk_stmts(parsed.body)

    for loc_name in sorted((uninit_locals & read_bufs) - written_bufs):
        mismatches.append(
            f"[term_invariant] local buffer {loc_name!r} is read without ever "
            "being written (dropped producer / uninitialized memory)"
        )

    # 2. Verify input/output parameter read/write sets against original Term.
    param_arrays = {
        name for name, typ in term.params if isinstance(typ, ArrType)
    }
    term_written = {stmt.assignee.array for stmt in term.stmts}
    term_written_params = term_written & param_arrays
    term_ro_params = param_arrays - term_written_params

    for out_arr in sorted(term_written_params):
        if out_arr not in written_bufs:
            mismatches.append(
                f"[term_invariant] output parameter {out_arr!r} written by original "
                f"Term {term.name!r} is never written in emitted C"
            )
    for ro_arr in sorted(term_ro_params & written_bufs):
        mismatches.append(
            f"[term_invariant] read-only parameter {ro_arr!r} of original Term "
            f"{term.name!r} is written in emitted C"
        )

    # Transitive backward slice from output parameters to input parameters.
    writers_of: dict[str, list[Any]] = {}
    for stmt in term.stmts:
        writers_of.setdefault(stmt.assignee.array, []).append(stmt)
    needed_arrays: set[str] = set(term_written_params)
    worklist = list(term_written_params)
    required_input_params: set[str] = set()
    while worklist:
        arr = worklist.pop()
        for stmt in writers_of.get(arr, ()):
            for r_arr in _stmt_read_arrays(stmt):
                if r_arr in param_arrays and r_arr not in term_written_params:
                    required_input_params.add(r_arr)
                if r_arr not in needed_arrays:
                    needed_arrays.add(r_arr)
                    worklist.append(r_arr)

    for inp_arr in sorted(required_input_params):
        if inp_arr not in read_bufs:
            mismatches.append(
                f"[term_invariant] input parameter {inp_arr!r} required by original "
                f"Term {term.name!r} is never read in emitted C (dropped computation)"
            )
    return mismatches


def verify_c_readback(
    spec: LIRKernel | Term | Any,
    code: str | None = None,
    *,
    original_term: Term | None = None,
    schedule: Any | None = None,
) -> CReadbackReport:
    """Read generated C99 back and verify it against ``spec``.

    When ``spec`` is a :class:`~loopty.Schedule` (or ``schedule`` /
    ``original_term`` is supplied), verifies the emitted C against the
    **original** ``@kernel`` ``Term`` / ``Schedule`` specification (using
    Loopty's Term/Schedule-level :func:`~loopty.verify.read_back.read_back`
    and Term I/O invariants), never merely rubber-stamping a buggy
    ``Schedule -> LIR`` lowering.

    Args:
        spec: Reference :class:`~loopty.ir.lir.LIRKernel`,
            :class:`~loopty.ir.term.Term`, ``Schedule``, or ``@kernel`` object.
        code: Optional C99 source text to verify instead of emitting fresh C99
            via :func:`~loopty.ir.lir.emit_c`.
        original_term: Optional original ``@kernel`` :class:`Term` specification
            to cross-check alongside ``spec`` (e.g. when ``spec`` is a lowered
            :class:`LIRKernel`).
        schedule: Optional originating :class:`~loopty.Schedule` specification.

    Returns:
        :class:`CReadbackReport` with ``verdict`` in ``{"accepted", "refused",
        "not read back"}`` and explicit ``evidence_label`` in
        ``{"readback-checked", "refused", "not read back"}``.
    """
    fallback_name = str(
        getattr(spec, "name", None)
        or getattr(getattr(spec, "_term", None), "name", None)
        or getattr(spec, "__name__", "kernel")
    )

    eff_schedule = schedule if schedule is not None else (
        spec if _is_schedule_like(spec) else None
    )
    eff_term = original_term
    if eff_term is None and eff_schedule is not None:
        maybe_term = getattr(eff_schedule, "_term", None)
        if isinstance(maybe_term, Term):
            eff_term = maybe_term

    # When verifying a Schedule directly, prefer Term/Schedule-level read_back
    # against the original @kernel specification so any lowering bug is caught.
    if _is_schedule_like(spec):
        if code is not None or _schedule_has_transforms(spec):
            try:
                from loopty.verify.read_back import read_back as _term_read_back

                rb = _term_read_back(spec, code=code)
                rep = report_from_legacy_read_back(rb)
                if rep.verdict in ("accepted", "refused"):
                    return rep
                if _schedule_has_transforms(spec):
                    # Try parsing as LIR C99 to at least catch Term I/O bugs.
                    if code is not None and eff_term is not None:
                        try:
                            parsed_c = parse_c99_kernel(code)
                        except CReadbackMismatch as exc:
                            return CReadbackReport(
                                name=fallback_name,
                                verdict="refused",
                                evidence_label="refused",
                                backend="lir-c99",
                                reason=str(exc),
                                mismatches=(str(exc),),
                            )
                        except CReadbackParseError:
                            return rep
                        term_errs = _check_parsed_against_original_term(
                            eff_term, parsed_c
                        )
                        if term_errs:
                            return CReadbackReport(
                                name=eff_term.name,
                                verdict="refused",
                                evidence_label="refused",
                                backend="lir-c99",
                                reason=term_errs[0],
                                mismatches=tuple(term_errs),
                                parsed=parsed_c,
                            )
                    return rep
            except Exception:
                if _schedule_has_transforms(spec):
                    return CReadbackReport(
                        name=fallback_name,
                        verdict="not read back",
                        evidence_label="not read back",
                        backend="loopy-c99",
                        reason=(
                            "transformed Schedule requires Term/Schedule-level "
                            "read_back verification"
                        ),
                        not_read_construct="transformed_schedule",
                    )
        # Untransformed Schedule: verify directly against its original Term.
        if eff_term is not None:
            spec = eff_term

    try:
        name, lir_kernel = _resolve_lir_spec(spec)
    except Exception as exc:
        return CReadbackReport(
            name=fallback_name,
            verdict="not read back",
            evidence_label="not read back",
            backend="lir-c99",
            reason=f"cannot lower to plain LIR C99: {exc}",
            not_read_construct=type(exc).__name__,
        )

    if _lir_uses_complex(lir_kernel):
        return CReadbackReport(
            name=name,
            verdict="not read back",
            evidence_label="not read back",
            backend="lir-c99",
            reason=(
                "split-register complex64/complex128 lowering is outside "
                "the plain scalar C99 readback subset"
            ),
            not_read_construct="complex_split_register",
        )

    c_source = emit_c(lir_kernel) if code is None else code
    try:
        parsed = parse_c99_kernel(c_source)
    except CReadbackParseError as exc:
        return CReadbackReport(
            name=name,
            verdict="not read back",
            evidence_label="not read back",
            backend="lir-c99",
            reason=str(exc),
            not_read_construct=exc.construct,
        )
    except CReadbackMismatch as exc:
        return CReadbackReport(
            name=name,
            verdict="refused",
            evidence_label="refused",
            backend="lir-c99",
            reason=str(exc),
            mismatches=(str(exc),),
        )

    checker = _LIRReadbackChecker(lir_kernel, parsed)
    checker.run()
    mismatches = list(checker.mismatches)
    if eff_term is not None:
        mismatches.extend(_check_parsed_against_original_term(eff_term, parsed))
    reads, writes, loop_vars, red_ops, stmt_count = _analyze_parsed_kernel(parsed)

    if mismatches:
        return CReadbackReport(
            name=name,
            verdict="refused",
            evidence_label="refused",
            backend="lir-c99",
            reason=mismatches[0],
            mismatches=tuple(mismatches),
            read_buffers=reads,
            written_buffers=writes,
            loop_vars=loop_vars,
            reduction_ops=red_ops,
            statement_count=stmt_count,
            checked_properties=_ALL_CHECKED_PROPERTIES,
            parsed=parsed,
        )

    return CReadbackReport(
        name=name,
        verdict="accepted",
        evidence_label="readback-checked",
        backend="lir-c99",
        read_buffers=reads,
        written_buffers=writes,
        loop_vars=loop_vars,
        reduction_ops=red_ops,
        statement_count=stmt_count,
        checked_properties=_ALL_CHECKED_PROPERTIES,
        parsed=parsed,
    )


def report_from_legacy_read_back(rb: Any) -> CReadbackReport:
    """Wrap a ``loopty.verify.read_back.ReadBack`` into ``CReadbackReport``."""
    verdict = str(rb.verdict)
    evidence_label = (
        "readback-checked"
        if verdict == "accepted"
        else ("refused" if verdict == "refused" else "not read back")
    )
    mismatches = (str(rb.reason),) if verdict == "refused" and rb.reason else ()
    not_read_construct = str(rb.reason) if verdict == "not read back" else ""
    checked = _ALL_CHECKED_PROPERTIES if verdict in ("accepted", "refused") else ()
    return CReadbackReport(
        name=str(rb.name),
        verdict=verdict,
        evidence_label=evidence_label,
        backend="loopy-c99",
        reason=str(rb.reason),
        mismatches=mismatches,
        not_read_construct=not_read_construct,
        statement_count=int(getattr(rb, "statements", 0)),
        checked_properties=checked,
        needs=tuple(getattr(rb, "needs", ())),
    )
