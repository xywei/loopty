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
  wrong operators, tampered helper bodies) are refused as ``"refused"``."""

from __future__ import annotations

from .analysis import (
    _analyze_lir_buffers as _analyze_lir_buffers,
)
from .analysis import (
    _analyze_parsed_kernel as _analyze_parsed_kernel,
)
from .analysis import (
    _c_to_int_poly as _c_to_int_poly,
)
from .analysis import (
    _has_narrow_int_subexpr as _has_narrow_int_subexpr,
)
from .analysis import (
    _is_const_only as _is_const_only,
)
from .analysis import (
    _lir_to_int_poly as _lir_to_int_poly,
)
from .analysis import (
    _Poly as _Poly,
)
from .analysis import (
    _poly_add as _poly_add,
)
from .analysis import (
    _poly_add_const as _poly_add_const,
)
from .analysis import (
    _poly_const as _poly_const,
)
from .analysis import (
    _poly_mul as _poly_mul,
)
from .analysis import (
    _poly_sub as _poly_sub,
)
from .analysis import (
    _poly_var as _poly_var,
)
from .analysis import (
    _poly_vars as _poly_vars,
)
from .analysis import (
    _remap_poly as _remap_poly,
)
from .canonicalize import (
    _unwrap_exact_cast as _unwrap_exact_cast,
)
from .checker import (
    _LIRReadbackChecker as _LIRReadbackChecker,
)
from .lexer import (
    _ALLOWED_INCLUDES as _ALLOWED_INCLUDES,
)
from .lexer import (
    _ALLOWED_MATH_CALLS as _ALLOWED_MATH_CALLS,
)
from .lexer import (
    _ATOMIC_COMMENT_RE as _ATOMIC_COMMENT_RE,
)
from .lexer import (
    _BARRIER_COMMENT_RE as _BARRIER_COMMENT_RE,
)
from .lexer import (
    _CANONICAL_HELPER_TOKENS as _CANONICAL_HELPER_TOKENS,
)
from .lexer import (
    _FORBIDDEN_INCLUDE_HINTS as _FORBIDDEN_INCLUDE_HINTS,
)
from .lexer import (
    _FORBIDDEN_STATEMENTS as _FORBIDDEN_STATEMENTS,
)
from .lexer import (
    _HELPER_BINARY_OPS as _HELPER_BINARY_OPS,
)
from .lexer import (
    _TOKEN_RE as _TOKEN_RE,
)
from .lexer import (
    _classify_unsupported_call as _classify_unsupported_call,
)
from .lexer import (
    _maybe_emit_comment_marker as _maybe_emit_comment_marker,
)
from .lexer import (
    _preprocess_and_lex as _preprocess_and_lex,
)
from .lexer import (
    _Tok as _Tok,
)
from .parser import (
    _C99Parser as _C99Parser,
)
from .parser import (
    _parse_float_literal as _parse_float_literal,
)
from .parser import (
    _parse_int_literal as _parse_int_literal,
)
from .parser import (
    parse_c99_kernel as parse_c99_kernel,
)
from .reporting import (
    MismatchCollector as MismatchCollector,
)
from .reporting import (
    MismatchEntry as MismatchEntry,
)
from .types import (
    _ALL_CHECKED_PROPERTIES as _ALL_CHECKED_PROPERTIES,
)
from .types import (
    _C_TYPE_MAP as _C_TYPE_MAP,
)
from .types import (
    _FLOAT_SCALARS as _FLOAT_SCALARS,
)
from .types import (
    _INT_SCALARS as _INT_SCALARS,
)
from .types import (
    _INT_WIDTHS as _INT_WIDTHS,
)
from .types import (
    _TYPE_START_WORDS as _TYPE_START_WORDS,
)
from .types import (
    CAlloc as CAlloc,
)
from .types import (
    CAtomic as CAtomic,
)
from .types import (
    CBarrier as CBarrier,
)
from .types import (
    CBinary as CBinary,
)
from .types import (
    CCall as CCall,
)
from .types import (
    CCast as CCast,
)
from .types import (
    CConst as CConst,
)
from .types import (
    CExpr as CExpr,
)
from .types import (
    CIf as CIf,
)
from .types import (
    CKernel as CKernel,
)
from .types import (
    CLet as CLet,
)
from .types import (
    CLoad as CLoad,
)
from .types import (
    CLoop as CLoop,
)
from .types import (
    CParam as CParam,
)
from .types import (
    CReadbackMismatch as CReadbackMismatch,
)
from .types import (
    CReadbackParseError as CReadbackParseError,
)
from .types import (
    CReadbackReport as CReadbackReport,
)
from .types import (
    CSelect as CSelect,
)
from .types import (
    CStmt as CStmt,
)
from .types import (
    CStore as CStore,
)
from .types import (
    CUnary as CUnary,
)
from .types import (
    CVar as CVar,
)
from .types import (
    _usual_arith_type as _usual_arith_type,
)
from .verify import (
    _check_parsed_against_original_term as _check_parsed_against_original_term,
)
from .verify import (
    _is_schedule_like as _is_schedule_like,
)
from .verify import (
    _lir_uses_complex as _lir_uses_complex,
)
from .verify import (
    _resolve_lir_spec as _resolve_lir_spec,
)
from .verify import (
    _schedule_has_transforms as _schedule_has_transforms,
)
from .verify import (
    report_from_legacy_read_back as report_from_legacy_read_back,
)
from .verify import (
    verify_c_readback as verify_c_readback,
)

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
