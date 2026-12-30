# SPDX-License-Identifier: MIT
"""Injective, collision-free C99/C11/C23 identifier sanitization for LIR C99."""

from __future__ import annotations

import re
from collections.abc import Sequence

from loopty.ir.lir.nodes import (
    LIRAffineRegion,
    LIRAlloc,
    LIRAtomic,
    LIRBinary,
    LIRBufferSlice,
    LIRCall,
    LIRCast,
    LIRExpr,
    LIRFor,
    LIRForeignCall,
    LIRIf,
    LIRKernel,
    LIRKernelCall,
    LIRLet,
    LIRLoad,
    LIRReturn,
    LIRSelect,
    LIRStmt,
    LIRStore,
    LIRUnary,
    LIRVar,
    LIRWhile,
)

__all__ = [
    "C_RESERVED_KEYWORDS",
    "build_lir_c_ident_map",
    "format_c_alias_comment",
    "needs_c_ident_sanitization",
    "sanitize_c_kernel_name",
]

#: ISO C99 / C11 / C23 keywords and common compiler keyword extensions.
C_RESERVED_KEYWORDS: frozenset[str] = frozenset(
    """
    alignas alignof auto bool break case char const constexpr continue default
    do double else enum extern false float for goto if inline int long nullptr
    register restrict return short signed sizeof static static_assert struct
    switch thread_local true typedef typeof typeof_unqual union unsigned void
    volatile while complex imaginary noreturn
    _Alignas _Alignof _Atomic _BitInt _Bool _Complex _Decimal32 _Decimal64
    _Decimal128 _Generic _Imaginary _Noreturn _Static_assert _Thread_local
    _Pragma asm __asm__ __func__ __inline __inline__ __restrict __restrict__
    __volatile__
    """.split()
)

#: Standard C header object macros, typedefs, and GNU predefined macros that
#: collide with variable names in headers included by ``emit_c``.
_C_HEADER_RESERVED: frozenset[str] = frozenset(
    """
    I NAN INFINITY HUGE_VAL HUGE_VALF HUGE_VALL FP_INFINITE FP_NAN FP_NORMAL
    FP_SUBNORMAL FP_ZERO FP_FAST_FMA FP_FAST_FMAF FP_FAST_FMAL FP_ILOGB0
    FP_ILOGBNAN MATH_ERRNO MATH_ERREXCEPT math_errhandling float_t double_t
    NULL size_t ptrdiff_t wchar_t max_align_t intmax_t uintmax_t intptr_t
    uintptr_t CHAR_BIT SCHAR_MIN SCHAR_MAX UCHAR_MAX CHAR_MIN CHAR_MAX
    SHRT_MIN SHRT_MAX USHRT_MAX INT_MIN INT_MAX UINT_MAX LONG_MIN LONG_MAX
    ULONG_MAX LLONG_MIN LLONG_MAX ULLONG_MAX SIZE_MAX PTRDIFF_MIN PTRDIFF_MAX
    linux unix i386 malloc free abort
    loopty_floordiv_i32 loopty_floordiv_i64 loopty_floordiv_u64
    loopty_floordiv_f32 loopty_floordiv_f64
    loopty_mod_i32 loopty_mod_i64 loopty_mod_u64 loopty_mod_f32 loopty_mod_f64
    loopty_min_i32 loopty_min_i64 loopty_min_u64
    loopty_max_i32 loopty_max_i64 loopty_max_u64
    loopty_abs_i8 loopty_abs_i16 loopty_abs_i32 loopty_abs_i64
    loopty_lshift_i8 loopty_lshift_i16 loopty_lshift_i32 loopty_lshift_i64
    loopty_lshift_u8 loopty_lshift_u16 loopty_lshift_u32 loopty_lshift_u64
    loopty_rshift_i8 loopty_rshift_i16 loopty_rshift_i32 loopty_rshift_i64
    loopty_rshift_u8 loopty_rshift_u16 loopty_rshift_u32 loopty_rshift_u64
    loopty_popcount_u32 loopty_popcount_u64
    loopty_clz_u8 loopty_clz_u16 loopty_clz_u32 loopty_clz_u64
    loopty_dim_to_size loopty_checked_mul_size loopty_heap_alloc
    loopty_arena_init loopty_arena_alloc loopty_arena_reset
    loopty_arena_used loopty_arena_remaining loopty_arena_peak
    loopty_arena_init_static loopty_aot_manifest_json
    """.split()
)

#: ISO C 7.1.3 reserved identifier prefixes: ``_[A-Z]*`` and ``__*``.
_C_RESERVED_PREFIX_RE = re.compile(r"^_[A-Z_]")

_STDINT_RE = re.compile(
    r"^u?int(_least|_fast)?(8|16|32|64)_t$"
    r"|^U?INT\w*_(MIN|MAX|C)$"
)
_MATH_CONST_RE = re.compile(
    r"^M_(E|LOG2E|LOG10E|LN2|LN10|PI|PI_2|PI_4|1_PI|2_PI|2_SQRTPI|SQRT2|SQRT1_2)"
    r"(_F|_H)?$"
)
_ASCII_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def needs_c_ident_sanitization(
    name: str,
    *,
    called_c_funcs: frozenset[str] = frozenset(),
) -> bool:
    """Return True if ``name`` cannot be safely declared as a C99 variable."""
    if not name or not _ASCII_IDENT_RE.match(name):
        return True
    if name in C_RESERVED_KEYWORDS or name in _C_HEADER_RESERVED:
        return True
    if _C_RESERVED_PREFIX_RE.match(name):
        return True
    if name in called_c_funcs:
        return True
    if _STDINT_RE.match(name) or _MATH_CONST_RE.match(name):
        return True
    return False


#: C standard library / math function names declared by ``<math.h>`` and
#: ``<stdlib.h>`` that cannot be redefined as global C kernel symbols.
_C_GLOBAL_FUNC_RESERVED: frozenset[str] = frozenset(
    """
    main abs labs llabs div ldiv lldiv rand srand atoi atol atoll atof strtol
    strtoll strtoul strtoull strtod strtof exit quick_exit atexit qsort bsearch
    calloc realloc malloc free abort system getenv
    acos asin atan atan2 cos sin tan acosh asinh atanh cosh sinh tanh
    exp exp2 expm1 frexp ilogb ldexp log log10 log1p log2 logb modf scalbn
    scalbln cbrt fabs hypot pow sqrt erf erfc lgamma tgamma ceil floor
    nearbyint rint lrint llrint round lround llround trunc fmod remainder
    remquo copysign nan nextafter nexttoward fdim fmax fmin fma
    """.split()
) | frozenset(
    f"{fn}{suf}"
    for fn in (
        "acos", "asin", "atan", "atan2", "cos", "sin", "tan", "acosh", "asinh",
        "atanh", "cosh", "sinh", "tanh", "exp", "exp2", "expm1", "frexp",
        "ilogb", "ldexp", "log", "log10", "log1p", "log2", "logb", "modf",
        "scalbn", "scalbln", "cbrt", "fabs", "hypot", "pow", "sqrt", "erf",
        "erfc", "lgamma", "tgamma", "ceil", "floor", "nearbyint", "rint",
        "lrint", "llrint", "round", "lround", "llround", "trunc", "fmod",
        "remainder", "remquo", "copysign", "nan", "nextafter", "nexttoward",
        "fdim", "fmax", "fmin", "fma",
    )
    for suf in ("f", "l")
)


def sanitize_c_kernel_name(name: str) -> str:
    """Return a valid C99 function identifier for kernel ``name``."""
    if name in _C_GLOBAL_FUNC_RESERVED or needs_c_ident_sanitization(name):
        ascii_name = re.sub(
            r"[^0-9A-Za-z_]",
            lambda m: f"u{ord(m.group(0)):x}",
            name,
        )
        stripped = ascii_name.lstrip("_") or "kernel"
        cand = f"{stripped}_knl"
        if not _ASCII_IDENT_RE.match(cand) or needs_c_ident_sanitization(cand):
            cand = f"knl_{stripped}"
        return cand
    return name


def _sanitize_c_ident(
    name: str,
    taken: set[str],
    *,
    called_c_funcs: frozenset[str] = frozenset(),
    reserve_complex: bool = False,
) -> str:
    """Produce a fresh, valid, collision-free C99 identifier for ``name``."""
    ascii_name = re.sub(
        r"[^0-9A-Za-z_]",
        lambda m: f"u{ord(m.group(0)):x}",
        name,
    )
    stripped = ascii_name.lstrip("_") or "ident"
    base = f"v_{stripped}"
    cand = base
    suffix = 2
    while True:
        clash = (
            cand in taken
            or needs_c_ident_sanitization(cand, called_c_funcs=called_c_funcs)
            or (
                reserve_complex
                and (f"{cand}_re" in taken or f"{cand}_im" in taken)
            )
        )
        if not clash:
            break
        cand = f"{base}_{suffix}"
        suffix += 1
    taken.add(cand)
    if reserve_complex:
        taken.add(f"{cand}_re")
        taken.add(f"{cand}_im")
    return cand


def _collect_expr_names_and_calls(
    expr: LIRExpr,
    names: list[str],
    seen: set[str],
    called: set[str],
) -> None:
    def _add(nm: str) -> None:
        if nm not in seen:
            seen.add(nm)
            names.append(nm)

    stack: list[LIRExpr] = [expr]
    while stack:
        cur = stack.pop()
        if isinstance(cur, LIRVar):
            _add(cur.name)
        elif isinstance(cur, LIRLoad):
            _add(cur.buffer)
            stack.extend(cur.indices)
        elif isinstance(cur, LIRUnary):
            if cur.op in ("cabs", "cexp", "cexp_i"):
                called.update(
                    ("hypot", "hypotf", "cos", "cosf", "sin", "sinf", "exp", "expf")
                )
            stack.append(cur.operand)
        elif isinstance(cur, LIRBinary):
            if cur.op == "//" and cur.dtype.is_float:
                called.update(("floor", "floorf"))
            elif cur.op == "%" and cur.dtype.is_float:
                called.update(("fmod", "fmodf"))
            elif cur.op == "min" and cur.dtype.is_float:
                called.update(("fmin", "fminf"))
            elif cur.op == "max" and cur.dtype.is_float:
                called.update(("fmax", "fmaxf"))
            elif cur.op == "pow":
                called.update(("pow", "powf"))
            stack.append(cur.left)
            stack.append(cur.right)
        elif isinstance(cur, LIRSelect):
            stack.extend((cur.cond, cur.then_val, cur.else_val))
        elif isinstance(cur, LIRCall):
            fn = cur.func
            called.update(
                (fn, f"{fn}f", f"f{fn}", f"f{fn}f", "llabs", "hypot", "hypotf")
            )
            stack.extend(cur.args)
        elif isinstance(cur, LIRCast):
            stack.append(cur.expr)


def _collect_stmts(
    stmts: Sequence[LIRStmt],
    names: list[str],
    seen: set[str],
    complex_names: set[str],
    called: set[str],
) -> None:
    def _add(nm: str) -> None:
        if nm not in seen:
            seen.add(nm)
            names.append(nm)

    for stmt in stmts:
        if isinstance(stmt, LIRAlloc):
            _add(stmt.name)
            if not stmt.is_buffer and stmt.dtype.is_complex:
                complex_names.add(stmt.name)
            for s in stmt.shape:
                _collect_expr_names_and_calls(s, names, seen, called)
            if stmt.init is not None:
                _collect_expr_names_and_calls(stmt.init, names, seen, called)
        elif isinstance(stmt, LIRLet):
            _add(stmt.name)
            if stmt.resolved_dtype.is_complex:
                complex_names.add(stmt.name)
            _collect_expr_names_and_calls(stmt.value, names, seen, called)
        elif isinstance(stmt, LIRStore):
            _add(stmt.buffer)
            for ix in stmt.indices:
                _collect_expr_names_and_calls(ix, names, seen, called)
            _collect_expr_names_and_calls(stmt.value, names, seen, called)
        elif isinstance(stmt, LIRAtomic):
            _add(stmt.buffer)
            if stmt.result_var is not None:
                _add(stmt.result_var)
            for ix in stmt.indices:
                _collect_expr_names_and_calls(ix, names, seen, called)
            _collect_expr_names_and_calls(stmt.value, names, seen, called)
        elif isinstance(stmt, LIRFor):
            _add(stmt.var)
            _collect_expr_names_and_calls(stmt.start, names, seen, called)
            _collect_expr_names_and_calls(stmt.stop, names, seen, called)
            _collect_expr_names_and_calls(stmt.step, names, seen, called)
            _collect_stmts(stmt.body, names, seen, complex_names, called)
        elif isinstance(stmt, LIRIf):
            _collect_expr_names_and_calls(stmt.cond, names, seen, called)
            _collect_stmts(stmt.then_body, names, seen, complex_names, called)
            _collect_stmts(stmt.else_body, names, seen, complex_names, called)
        elif isinstance(stmt, LIRWhile):
            _collect_expr_names_and_calls(stmt.cond, names, seen, called)
            if stmt.max_iters is not None:
                _collect_expr_names_and_calls(stmt.max_iters, names, seen, called)
            _collect_stmts(stmt.body, names, seen, complex_names, called)
        elif isinstance(stmt, LIRAffineRegion):
            _collect_stmts(stmt.body, names, seen, complex_names, called)
        elif isinstance(stmt, LIRKernelCall):
            called.add(stmt.callee)
            if stmt.result is not None:
                _add(stmt.result)
            for a in stmt.args:
                if isinstance(a, str):
                    _add(a)
                elif isinstance(a, LIRBufferSlice):
                    _add(a.buffer)
                    for ix in a.indices:
                        _collect_expr_names_and_calls(ix, names, seen, called)
                    _collect_expr_names_and_calls(a.offset, names, seen, called)
                else:
                    _collect_expr_names_and_calls(a, names, seen, called)
        elif isinstance(stmt, LIRForeignCall):
            called.add(stmt.spec.c_symbol)
            if stmt.result is not None:
                _add(stmt.result)
            for a in stmt.args:
                if isinstance(a, str):
                    _add(a)
                elif isinstance(a, LIRBufferSlice):
                    _add(a.buffer)
                    for ix in a.indices:
                        _collect_expr_names_and_calls(ix, names, seen, called)
                    _collect_expr_names_and_calls(a.offset, names, seen, called)
                elif not isinstance(a, bytes):
                    _collect_expr_names_and_calls(a, names, seen, called)
        elif isinstance(stmt, LIRReturn):
            if stmt.value is not None:
                _collect_expr_names_and_calls(stmt.value, names, seen, called)


def build_lir_c_ident_map(kernel: LIRKernel) -> dict[str, str]:
    """Return an injective ``{logical_name: c_name}`` map for clashing C99 names.

    Returns an empty dict when every identifier in ``kernel`` is already a safe
    C99 identifier, leaving emitted C untouched for ordinary kernels.
    """
    names: list[str] = []
    seen: set[str] = set()
    complex_names: set[str] = set()
    called: set[str] = set()

    for p in kernel.params:
        if p.name not in seen:
            seen.add(p.name)
            names.append(p.name)
        if not p.is_buffer and p.dtype.is_complex:
            complex_names.add(p.name)
        for s in p.shape:
            _collect_expr_names_and_calls(s, names, seen, called)

    _collect_stmts(kernel.body, names, seen, complex_names, called)

    called_fs = frozenset(called)
    to_rename: list[str] = []
    taken: set[str] = {kernel.name, *called_fs}

    for nm in names:
        if nm == "__return__":
            taken.add(nm)
            continue
        is_cpx = nm in complex_names
        clashes = needs_c_ident_sanitization(nm, called_c_funcs=called_fs)
        if not clashes and is_cpx:
            clashes = (
                needs_c_ident_sanitization(f"{nm}_re", called_c_funcs=called_fs)
                or needs_c_ident_sanitization(f"{nm}_im", called_c_funcs=called_fs)
            )
        if clashes:
            to_rename.append(nm)
        else:
            taken.add(nm)
            if is_cpx:
                taken.add(f"{nm}_re")
                taken.add(f"{nm}_im")

    if not to_rename:
        return {}

    mapping: dict[str, str] = {}
    for nm in to_rename:
        mapping[nm] = _sanitize_c_ident(
            nm,
            taken,
            called_c_funcs=called_fs,
            reserve_complex=nm in complex_names,
        )
    return mapping


def format_c_alias_comment(ident_map: dict[str, str]) -> str | None:
    """Format a ``// (c_name is logical_name; ...)`` preamble comment if non-empty."""
    if not ident_map:
        return None
    said = "; ".join(f"{new} is {old}" for old, new in ident_map.items())
    return f"// ({said})"
