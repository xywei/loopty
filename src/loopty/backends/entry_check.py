# SPDX-License-Identifier: MIT
"""Compiled C99/LIR entry-check generator and uniform-ABI call trampolines.

Generates freestanding C99 companion functions alongside compiled kernels:

1. ``<name>__loopty_entry_check(ptrs, extents, strides, size_scalars) -> int32_t``
   Validates size non-negativity, axis extent agreement, size conditions,
   non-null pointers, byte-range overlap between written buffers and all other
   buffers, and element values of non-static value-checked arrays (``Fin``,
   ``Nat``, ``Int``, ``Bool``, ``Distinct``).

   Uses only ``<stdint.h>``, ``<stdbool.h>``, and ``<stddef.h>`` with zero
   dynamic allocation so the generated C99 compiles identically for native
   shared libraries (``.so`` / ``.dylib`` / ``.dll``), AOT bundles, and
   freestanding WebAssembly (``.wasm``) modules.

2. ``<name>__loopty_call(ptrs, i64_args, f64_args) -> void``
   Uniform-ABI trampoline forwarding pointer, 64-bit integer, and 64-bit float
   argument tables to the underlying kernel entry point with zero ``libffi`` or
   ``ctypes`` marshaling overhead.

Design invariants:
- **Zero ``loopy`` imports** anywhere in this module.
- **Zero eager ``islpy`` or ``loopty.schedule`` imports** at module load.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

__all__ = [
    "EntryCheckArtifact",
    "EntryCheckErrorCode",
    "EntryCheckParamSpec",
    "build_entry_check_from_c_params",
    "build_entry_check_lir",
    "emit_entry_check_c",
    "entry_check_code_description",
    "named_sizes_c",
    "size_check_c",
]

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

_NUMPY_TO_C_ELEM: dict[str, tuple[str, int]] = {
    "float64": ("double", 8),
    "float32": ("float", 4),
    "int64": ("int64_t", 8),
    "int32": ("int32_t", 4),
    "int16": ("int16_t", 2),
    "int8": ("int8_t", 1),
    "uint64": ("uint64_t", 8),
    "uint32": ("uint32_t", 4),
    "uint16": ("uint16_t", 2),
    "uint8": ("uint8_t", 1),
    "bool": ("uint8_t", 1),
    "complex64": ("float", 8),
    "complex128": ("double", 16),
}

_LIR_SCALAR_TO_NUMPY: dict[str, str] = {
    "f64": "float64",
    "f32": "float32",
    "i64": "int64",
    "i32": "int32",
    "i16": "int16",
    "i8": "int8",
    "u64": "uint64",
    "u32": "uint32",
    "u16": "uint16",
    "u8": "uint8",
    "bool": "bool",
    "c64": "complex64",
    "c128": "complex128",
    "complex64": "complex64",
    "complex128": "complex128",
}


class EntryCheckErrorCode(IntEnum):
    """Status codes returned by ``<name>__loopty_entry_check``."""

    OK = 0
    NEGATIVE_SIZE = 1
    EXTENT_MISMATCH = 2
    SIZE_CONDITION = 3
    POSSIBLE_OVERLAP = 4
    VALUE_OUT_OF_BOUNDS = 5
    VALUE_NOT_TRUTH = 6
    VALUE_NOT_DISTINCT = 7
    NULL_POINTER = 8
    UNSUPPORTED_SLOW_FALLBACK = 9


_ERROR_DESCRIPTIONS: dict[int, str] = {
    int(EntryCheckErrorCode.OK): "ok",
    int(EntryCheckErrorCode.NEGATIVE_SIZE): "negative size scalar",
    int(EntryCheckErrorCode.EXTENT_MISMATCH): "array extent mismatch",
    int(EntryCheckErrorCode.SIZE_CONDITION): "size condition violated",
    int(EntryCheckErrorCode.POSSIBLE_OVERLAP): "written buffer byte-range overlap",
    int(
        EntryCheckErrorCode.VALUE_OUT_OF_BOUNDS
    ): "element value out of declared bounds",
    int(
        EntryCheckErrorCode.VALUE_NOT_TRUTH
    ): "element value is not a truth value (0 or 1)",
    int(
        EntryCheckErrorCode.VALUE_NOT_DISTINCT
    ): "duplicate element in Distinct index array",
    int(EntryCheckErrorCode.NULL_POINTER): "null pointer for non-empty buffer",
    int(EntryCheckErrorCode.UNSUPPORTED_SLOW_FALLBACK): (
        "value check requires slow reference verification"
    ),
}


def entry_check_code_description(code: int) -> str:
    """Human-readable description for a compiled entry-check status code."""
    return _ERROR_DESCRIPTIONS.get(int(code), f"unknown entry-check failure ({code})")


@dataclass(frozen=True)
class EntryCheckParamSpec:
    """Normalized parameter metadata consumed by :func:`emit_entry_check_c`."""

    name: str
    numpy_dtype: str
    c_type: str
    itemsize: int
    is_buffer: bool
    readonly: bool
    rank: int = 0
    shape_exprs: tuple[Any, ...] = ()
    value_check_kind: str = "none"  # none|fin|nat|int|bool|distinct|slow
    bound_expr: Any = None
    wide_index: bool = False
    is_static: bool = False
    is_complex_pair_scalar: bool = False
    c_arg_cast: str = ""


@dataclass(frozen=True)
class EntryCheckArtifact:
    """Generated companion C99 entry-check and uniform-ABI trampoline."""

    check_fn_name: str
    trampoline_fn_name: str | None
    c_source: str
    buffer_names: tuple[str, ...]
    buffer_ranks: tuple[int, ...]
    buffer_itemsizes: tuple[int, ...]
    written_buffer_indices: tuple[int, ...]
    size_scalar_names: tuple[str, ...]
    value_checked_buffer_indices: tuple[int, ...]
    has_slow_only_value_checks: bool
    i64_scalar_names: tuple[str, ...]
    f64_scalar_names: tuple[str, ...]
    lir_kernel: Any = None


def _expr_to_c_int64(
    expr: Any,
    size_idx: Mapping[str, int],
) -> str | None:
    """Translate an integer size/extent/bound expression to a C99 ``int64_t`` expr.

    Returns ``None`` if ``expr`` references an unknown symbol or unsupported op.
    """
    if isinstance(expr, bool):
        return None
    if isinstance(expr, int):
        return f"((int64_t){int(expr)}LL)"

    # LIR expression nodes
    cls_name = type(expr).__name__
    if cls_name == "LIRConst":
        val = getattr(expr, "value", None)
        if isinstance(val, int) and not isinstance(val, bool):
            return f"((int64_t){int(val)}LL)"
        return None
    if cls_name == "LIRVar":
        nm = getattr(expr, "name", None)
        if isinstance(nm, str) and nm in size_idx:
            return f"size_scalars[{size_idx[nm]}]"
        return None
    if cls_name == "LIRUnary":
        op = getattr(expr, "op", None)
        inner = _expr_to_c_int64(getattr(expr, "operand", None), size_idx)
        if inner is None:
            return None
        if op == "-":
            return f"(-({inner}))"
        return None
    if cls_name == "LIRBinary":
        op = getattr(expr, "op", None)
        left = _expr_to_c_int64(getattr(expr, "left", None), size_idx)
        right = _expr_to_c_int64(getattr(expr, "right", None), size_idx)
        if left is None or right is None:
            return None
        if op in ("+", "-", "*"):
            return f"(({left}) {op} ({right}))"
        if op == "//":
            return f"loopty_ec_floordiv({left}, {right})"
        if op == "%":
            return f"loopty_ec_floormod({left}, {right})"
        if op == "min":
            return f"(({left}) < ({right}) ? ({left}) : ({right}))"
        if op == "max":
            return f"(({left}) > ({right}) ? ({left}) : ({right}))"
        return None

    # lanky / TermIR expression nodes
    from loopty.ir.expr import (
        ADD_TYPES,
        FLOORDIV_TYPES,
        PRODUCT_TYPES,
        REMAINDER_TYPES,
        VAR_TYPES,
    )

    if isinstance(expr, VAR_TYPES):
        nm = expr.name
        if nm in size_idx:
            return f"size_scalars[{size_idx[nm]}]"
        return None
    if isinstance(expr, ADD_TYPES):
        parts: list[str] = []
        for ch in expr.children:
            c_ch = _expr_to_c_int64(ch, size_idx)
            if c_ch is None:
                return None
            parts.append(c_ch)
        if not parts:
            return "((int64_t)0LL)"
        return "(" + " + ".join(parts) + ")"
    if isinstance(expr, PRODUCT_TYPES):
        parts = []
        for ch in expr.children:
            c_ch = _expr_to_c_int64(ch, size_idx)
            if c_ch is None:
                return None
            parts.append(c_ch)
        if not parts:
            return "((int64_t)1LL)"
        return "(" + " * ".join(parts) + ")"
    if isinstance(expr, FLOORDIV_TYPES):
        num = _expr_to_c_int64(expr.numerator, size_idx)
        den = _expr_to_c_int64(expr.denominator, size_idx)
        if num is None or den is None:
            return None
        return f"loopty_ec_floordiv({num}, {den})"
    if isinstance(expr, REMAINDER_TYPES):
        num = _expr_to_c_int64(expr.numerator, size_idx)
        den = _expr_to_c_int64(expr.denominator, size_idx)
        if num is None or den is None:
            return None
        return f"loopty_ec_floormod({num}, {den})"

    # Fallback: plain identifier or integer string
    if isinstance(expr, str):
        text = expr.strip()
        if text in size_idx:
            return f"size_scalars[{size_idx[text]}]"
        try:
            return f"((int64_t){int(text)}LL)"
        except ValueError:
            return None
    return None


def _size_cond_to_c(cond: Any, size_idx: Mapping[str, int]) -> str | None:
    """Translate a size condition to a C99 boolean expression, or ``None``."""
    from loopty.ir.expr import (
        COMPARISON_TYPES,
        LOGICAL_AND_TYPES,
        LOGICAL_NOT_TYPES,
        LOGICAL_OR_TYPES,
    )

    expr = getattr(cond, "expr", cond)  # a SizeCondition, or a part of one
    if isinstance(expr, COMPARISON_TYPES):
        operator = str(expr.operator)
        left = _expr_to_c_int64(expr.left, size_idx)
        right = _expr_to_c_int64(expr.right, size_idx)
        if left is None or right is None or operator not in _C_COMPARISONS:
            return None
        return f"({left} {operator} {right})"
    if isinstance(expr, LOGICAL_AND_TYPES | LOGICAL_OR_TYPES):
        parts = [_size_cond_to_c(each, size_idx) for each in expr.children]
        if not parts or None in parts:
            return None
        joined = " && " if isinstance(expr, LOGICAL_AND_TYPES) else " || "
        return f"({joined.join(filter(None, parts))})"
    if isinstance(expr, LOGICAL_NOT_TYPES):
        inner = _size_cond_to_c(expr.child, size_idx)
        return None if inner is None else f"(!{inner})"
    return None


_C_COMPARISONS = frozenset({"==", "!=", "<", "<=", ">", ">="})


def size_check_c(cond: Any, size_names: Sequence[str]) -> str | None:
    """The C99 check of one size condition in ``<name>__loopty_entry_check``.

    The check first bounds the sizes, where a step of it could leave 64 bits
    otherwise, so it may refuse sizes near ``2**63`` that satisfy the condition.
    ``None`` means that C cannot check the condition. The entry check then reports
    :attr:`EntryCheckErrorCode.UNSUPPORTED_SLOW_FALLBACK` and does not accept.
    """
    from loopty.verify.check_reading import (
        Unreadable,
        implies,
        largest_size_in_64_bits,
        sizes_passing,
    )

    size_idx = {name: at for at, name in enumerate(size_names)}
    text = _size_cond_to_c(cond, size_idx)
    if text is None:
        return None
    named = named_sizes_c(text, size_names)
    try:
        largest = largest_size_in_64_bits(named)
        if "loopty_ec_floor" in named:
            sizes_passing(named, language="c")  # which refuses a divisor that may be 0
    except Unreadable:
        return None
    if largest is None:
        return None
    if largest < 2**63 - 1:
        small = [
            f"size_scalars[{size_idx[name]}] <= {largest}LL"
            for name in sorted(cond.names)
        ]
        text = f"({' && '.join([*small, text])})"
    try:
        condition = cond.constraint()
    except Exception:  # noqa: BLE001 - a condition that isl has no text for
        return text
    shown = implies(named_sizes_c(text, size_names), condition, language="c")
    if shown.implied is False:
        raise RuntimeError(
            f"the C check written for {cond.text} accepts {shown.why}, which breaks "
            "it. This is a bug in loopty"
        )
    return text


def named_sizes_c(text: str, size_names: Sequence[str]) -> str:
    """A C check with each ``size_scalars[i]`` spelled as the size it holds."""
    return re.sub(r"size_scalars\[(\d+)\]", lambda at: size_names[int(at[1])], text)


def _classify_param_value_check(
    name: str,
    typ: Any,
    *,
    wide_indices: frozenset[str],
    static_inputs: frozenset[str],
) -> tuple[str, Any]:
    """Classify the element value check required for a Term array parameter."""
    from loopty.ir.contract import _base_sort, _index_sort, integral_sort, truth_sort
    from loopty.ir.idx import Distinct
    from loopty.ir.term import ArrType

    if not isinstance(typ, ArrType):
        return "none", None
    if any(typ.ragged):
        return "slow", None
    sort = typ.dtype
    base = _base_sort(sort)
    if isinstance(base, Distinct):
        bound = getattr(base, "bound", None)
        return "distinct", bound
    if _index_sort(sort):
        bound = getattr(base, "bound", None)
        return "fin", bound
    if getattr(base, "name", None) == "Nat":
        return "nat", None
    if integral_sort(sort):
        return "int", None
    if truth_sort(sort):
        return "bool", None
    return "none", None


def _emit_value_scan_c(
    buf_idx: int,
    spec: EntryCheckParamSpec,
    ext_offset: int,
    stride_offset: int,
    size_idx: Mapping[str, int],
    lines: list[str],
) -> bool:
    """Emit C99 element-value check loop for buffer ``buf_idx``.

    Returns ``True`` if the check was fully emitted in C99, ``False`` if slow
    fallback code was emitted (or if the check cannot be decided in C99).
    """
    kind = spec.value_check_kind
    if kind == "none" or spec.is_static:
        return True

    ec_slow = int(EntryCheckErrorCode.UNSUPPORTED_SLOW_FALLBACK)
    ec_oob = int(EntryCheckErrorCode.VALUE_OUT_OF_BOUNDS)
    ec_truth = int(EntryCheckErrorCode.VALUE_NOT_TRUTH)
    ec_dist = int(EntryCheckErrorCode.VALUE_NOT_DISTINCT)

    np_dt = spec.numpy_dtype
    if np_dt in ("float32", "float64", "complex64", "complex128"):
        # Non-integral/float storage for an integral/bool sort needs slow check.
        lines.append(f"    if (numel_{buf_idx} > 0) return {ec_slow};")
        return False

    if kind == "slow":
        lines.append(f"    if (numel_{buf_idx} > 0) return {ec_slow};")
        return False

    if kind == "bool" and np_dt == "bool":
        # Matches contract.py: truth_sort with dtype.kind == 'b' requires no scan.
        return True

    elem_c_type = spec.c_type
    if np_dt == "bool":
        elem_c_type = "uint8_t"

    is_unsigned = np_dt.startswith("uint")
    is_u64 = np_dt == "uint64"
    is_i32_narrow = (
        kind in ("fin", "distinct")
        and not spec.wide_index
        and np_dt in ("int64", "uint32", "uint64")
    )

    hi_c: str | None = None
    if kind in ("fin", "distinct") and spec.bound_expr is not None:
        hi_c = _expr_to_c_int64(spec.bound_expr, size_idx)
        if hi_c is None:
            # Bound not in size_scalars -> fail closed to slow path.
            lines.append(f"    if (numel_{buf_idx} > 0) return {ec_slow};")
            return False

    # Build element read helper: handles both contiguous and strided views.
    lines.append(f"    if (numel_{buf_idx} > 0) {{")
    if spec.rank <= 1:
        stride0 = (
            f"strides[{stride_offset}]"
            if spec.rank == 1
            else f"((int64_t){spec.itemsize}LL)"
        )
        lines.append(
            f"        const char *_base_{buf_idx} = (const char *)ptrs[{buf_idx}];"
        )
        lines.append(f"        const int64_t _st_{buf_idx} = {stride0};")
        lines.append(f"        for (int64_t _k = 0; _k < numel_{buf_idx}; ++_k) {{")
        lines.append(
            f"            const {elem_c_type} _raw = *(const {elem_c_type} *)"
            f"(_base_{buf_idx} + _k * _st_{buf_idx});"
        )
    else:
        # General N-D strided iterator (zero heap alloc).
        lines.append(
            f"        const char *_base_{buf_idx} = (const char *)ptrs[{buf_idx}];"
        )
        lines.append(f"        for (int64_t _k = 0; _k < numel_{buf_idx}; ++_k) {{")
        lines.append("            int64_t _rem = _k;")
        lines.append("            int64_t _boff = 0;")
        for ax in range(spec.rank - 1, -1, -1):
            st_off = stride_offset + ax
            lines.append(f"            int64_t _e_{ax} = extents[{ext_offset + ax}];")
            lines.append(f"            _boff += (_rem % _e_{ax}) * strides[{st_off}];")
            lines.append(f"            _rem /= _e_{ax};")
        lines.append(
            f"            const {elem_c_type} _raw = *(const {elem_c_type} *)"
            f"(_base_{buf_idx} + _boff);"
        )

    # Emit element predicate inside the loop
    if kind == "bool":
        lines.append(f"            if (_raw != 0 && _raw != 1) return {ec_truth};")
    elif kind == "int":
        if is_u64:
            lines.append(
                f"            if ((uint64_t)_raw > (uint64_t)INT64_MAX) "
                f"return {ec_oob};"
            )
    elif kind == "nat":
        if is_u64:
            lines.append(
                f"            if ((uint64_t)_raw > (uint64_t)INT64_MAX) "
                f"return {ec_oob};"
            )
        elif not is_unsigned:
            lines.append(f"            if ((int64_t)_raw < 0) return {ec_oob};")
    elif kind in ("fin", "distinct"):
        if is_u64:
            lines.append(
                f"            if ((uint64_t)_raw > (uint64_t)INT64_MAX) "
                f"return {ec_oob};"
            )
        lines.append("            const int64_t _v = (int64_t)_raw;")
        if hi_c is not None:
            lines.append(
                f"            if (_v < 0 || _v >= ({hi_c})) return {ec_oob};"
            )
        else:
            lines.append(f"            if (_v < 0) return {ec_oob};")
        if is_i32_narrow:
            lines.append(
                "            if (_v < (int64_t)INT32_MIN || "
                f"_v > (int64_t)INT32_MAX) return {ec_oob};"
            )
    lines.append("        }")

    # Distinct pairwise check (zero-malloc, WASM-safe; slow fallback > 512)
    fully_c = True
    if kind == "distinct":
        fully_c = False
        lines.append(f"        if (numel_{buf_idx} > 512) return {ec_slow};")
        if spec.rank <= 1:
            lines.append(f"        for (int64_t _a = 0; _a < numel_{buf_idx}; ++_a) {{")
            lines.append(
                f"            const int64_t _va = (int64_t)(*(const {elem_c_type} *)"
                f"(_base_{buf_idx} + _a * _st_{buf_idx}));"
            )
            lines.append(
                f"            for (int64_t _b = _a + 1; _b < numel_{buf_idx}; ++_b) {{"
            )
            lines.append(
                f"                const int64_t _vb = "
                f"(int64_t)(*(const {elem_c_type} *)"
                f"(_base_{buf_idx} + _b * _st_{buf_idx}));"
            )
            lines.append(f"                if (_va == _vb) return {ec_dist};")
            lines.append("            }")
            lines.append("        }")
        else:
            lines.append(f"        return {ec_slow};")

    lines.append("    }")
    return fully_c


def emit_entry_check_c(
    kernel_name: str,
    params: Sequence[EntryCheckParamSpec],
    *,
    written_names: frozenset[str] = frozenset(),
    size_scalar_names: Sequence[str] = (),
    size_conditions: Sequence[Any] = (),
    call_symbol: str | None = None,
    emit_trampoline: bool = True,
    wasm_compat: bool = False,
    standalone_headers: bool = True,
) -> EntryCheckArtifact:
    """Emit freestanding C99 companion entry-check and optional trampoline.

    Parameters
    ----------
    kernel_name:
        Logical C identifier of the kernel.
    params:
        Ordered parameter descriptors matching the compiled C entrypoint ABI.
    written_names:
        Names of buffer parameters written by the kernel.
    size_scalar_names:
        Ordered names of size scalars passed in ``size_scalars[]`` to
        ``<name>__loopty_entry_check``.
    size_conditions:
        Compile-time size conditions enforced at entry.
    call_symbol:
        Underlying C function symbol invoked by ``<name>__loopty_call``
        (defaults to ``kernel_name``).
    emit_trampoline:
        Whether to also emit ``<name>__loopty_call(ptrs, i64_args, f64_args)``.
    wasm_compat:
        If ``True``, omit ``#include`` directives (WASM post-processor provides
        freestanding typedefs) and mark functions with WASM export visibility.
    standalone_headers:
        If ``True`` (and ``not wasm_compat``), emit ``#include <stdint.h>`` etc.
    """
    check_fn_name = f"{kernel_name}__loopty_entry_check"
    trampoline_fn_name = f"{kernel_name}__loopty_call" if emit_trampoline else None
    target_sym = call_symbol or kernel_name

    buffers: list[EntryCheckParamSpec] = [p for p in params if p.is_buffer]
    size_names = tuple(size_scalar_names)
    size_idx = {nm: i for i, nm in enumerate(size_names)}

    buffer_names = tuple(p.name for p in buffers)
    buffer_ranks = tuple(p.rank for p in buffers)
    buffer_itemsizes = tuple(p.itemsize for p in buffers)
    written_indices = tuple(
        i
        for i, p in enumerate(buffers)
        if (p.name in written_names) or (not p.readonly)
    )
    value_checked_indices = tuple(
        i
        for i, p in enumerate(buffers)
        if p.value_check_kind != "none" and not p.is_static
    )

    lines: list[str] = []
    if standalone_headers and not wasm_compat:
        lines.extend(
            [
                "#include <stdint.h>",
                "#include <stdbool.h>",
                "#include <stddef.h>",
                "",
            ]
        )

    # Emit floor-div/floor-mod helpers only if needed (guarded by macro to allow
    # multiple kernels in a single AOT/WASM translation unit).
    lines.extend(
        [
            "#ifndef LOOPTY_ENTRY_CHECK_HELPERS_DEFINED",
            "#define LOOPTY_ENTRY_CHECK_HELPERS_DEFINED",
            "static inline int64_t loopty_ec_floordiv(int64_t a, int64_t b) {",
            "    int64_t q = a / b;",
            "    int64_t r = a % b;",
            "    if ((r != 0) && ((r < 0) != (b < 0))) q -= 1;",
            "    return q;",
            "}",
            "static inline int64_t loopty_ec_floormod(int64_t a, int64_t b) {",
            "    int64_t r = a % b;",
            "    if ((r != 0) && ((r < 0) != (b < 0))) r += b;",
            "    return r;",
            "}",
            "#endif",
            "",
        ]
    )

    export_attr = (
        f'__attribute__((export_name("{check_fn_name}"))) ' if wasm_compat else ""
    )
    lines.append(
        f"{export_attr}int32_t {check_fn_name}("
        "const uintptr_t *ptrs, "
        "const int64_t *extents, "
        "const int64_t *strides, "
        "const int64_t *size_scalars) {"
    )
    lines.append("    (void)ptrs; (void)extents; (void)strides; (void)size_scalars;")

    ec_neg = int(EntryCheckErrorCode.NEGATIVE_SIZE)
    ec_ext = int(EntryCheckErrorCode.EXTENT_MISMATCH)
    ec_cond = int(EntryCheckErrorCode.SIZE_CONDITION)
    ec_ovlp = int(EntryCheckErrorCode.POSSIBLE_OVERLAP)
    ec_null = int(EntryCheckErrorCode.NULL_POINTER)

    # 1. Size scalars non-negative
    for s_idx in range(len(size_names)):
        lines.append(f"    if (size_scalars[{s_idx}] < 0) return {ec_neg};")

    # 2. Size conditions
    for cond in size_conditions:
        c_cond = size_check_c(cond, size_names)
        if c_cond is not None:
            lines.append(f"    if (!{c_cond}) return {ec_cond};")
        else:
            lines.append(
                f"    return {int(EntryCheckErrorCode.UNSUPPORTED_SLOW_FALLBACK)};"
                f" /* C cannot check: {getattr(cond, 'text', cond)} */"
            )

    # 3. Buffer extents, total element counts, non-null pointers, and byte intervals
    ext_offsets: list[int] = []
    stride_offsets: list[int] = []
    cur_off = 0
    for b_idx, spec in enumerate(buffers):
        ext_offsets.append(cur_off)
        stride_offsets.append(cur_off)
        lines.append(f"    int64_t numel_{b_idx} = 1;")
        for ax in range(spec.rank):
            e_ref = f"extents[{cur_off + ax}]"
            lines.append(f"    if ({e_ref} < 0) return {ec_ext};")
            if ax < len(spec.shape_exprs) and spec.shape_exprs[ax] is not None:
                c_exp = _expr_to_c_int64(spec.shape_exprs[ax], size_idx)
                if c_exp is not None:
                    lines.append(f"    if ({e_ref} != ({c_exp})) return {ec_ext};")
            lines.append(f"    numel_{b_idx} *= {e_ref};")

        lines.append(f"    uintptr_t lo_{b_idx} = 0, hi_{b_idx} = 0;")
        lines.append(f"    if (numel_{b_idx} > 0) {{")
        lines.append(
            f"        if (ptrs[{b_idx}] == (uintptr_t)0) return {ec_null};"
        )
        lines.append("        int64_t _min_rel = 0, _max_rel = 0;")
        for ax in range(spec.rank):
            off_ax = cur_off + ax
            lines.append(
                f"        int64_t _sp_{ax} = "
                f"strides[{off_ax}] * (extents[{off_ax}] - 1);"
            )
            lines.append(
                f"        if (_sp_{ax} < 0) _min_rel += _sp_{ax}; "
                f"else _max_rel += _sp_{ax};"
            )
        lines.append(
            f"        lo_{b_idx} = (uintptr_t)((int64_t)ptrs[{b_idx}] + _min_rel);"
        )
        lines.append(
            f"        hi_{b_idx} = (uintptr_t)((int64_t)ptrs[{b_idx}] "
            f"+ _max_rel + (int64_t){spec.itemsize}LL);"
        )
        lines.append("    }")
        cur_off += spec.rank

    # 4. Address-range overlap between every written buffer and every other buffer
    written_set_idx = set(written_indices)
    n_buf = len(buffers)
    for i in range(n_buf):
        for j in range(i + 1, n_buf):
            if i not in written_set_idx and j not in written_set_idx:
                continue
            lines.append(
                f"    if (numel_{i} > 0 && numel_{j} > 0 "
                f"&& lo_{i} < hi_{j} && lo_{j} < hi_{i}) "
                f"return {ec_ovlp};"
            )

    # 5. Element value checks for non-static value-checked buffers
    has_slow_only = False
    for b_idx, spec in enumerate(buffers):
        if spec.value_check_kind != "none" and not spec.is_static:
            fully_c = _emit_value_scan_c(
                b_idx,
                spec,
                ext_offsets[b_idx],
                stride_offsets[b_idx],
                size_idx,
                lines,
            )
            if not fully_c:
                has_slow_only = True

    lines.append(f"    return {int(EntryCheckErrorCode.OK)};")
    lines.append("}")

    # 6. Optional uniform-ABI trampoline for zero-ctypes invocation
    i64_names: list[str] = []
    f64_names: list[str] = []
    if emit_trampoline and trampoline_fn_name is not None:
        tramp_export_attr = (
            f'__attribute__((export_name("{trampoline_fn_name}"))) '
            if wasm_compat
            else ""
        )
        lines.append("")
        lines.append(
            f"{tramp_export_attr}void {trampoline_fn_name}("
            "void *const *ptrs, "
            "const int64_t *i64_args, "
            "const double *f64_args) {"
        )
        lines.append("    (void)ptrs; (void)i64_args; (void)f64_args;")
        call_args: list[str] = []
        p_idx = 0
        for spec in params:
            if spec.is_buffer:
                # In ISO C99, `void *` converts implicitly to any `T *` or
                # `const T *` (including `_Complex *` and `restrict *`).
                call_args.append(f"ptrs[{p_idx}]")
                p_idx += 1
            elif spec.is_complex_pair_scalar:
                comp_c = "float" if spec.numpy_dtype == "complex64" else "double"
                re_idx = len(f64_names)
                f64_names.append(f"{spec.name}__re")
                im_idx = len(f64_names)
                f64_names.append(f"{spec.name}__im")
                call_args.append(f"({comp_c})f64_args[{re_idx}]")
                call_args.append(f"({comp_c})f64_args[{im_idx}]")
            elif spec.numpy_dtype in ("float32", "float64"):
                f_idx = len(f64_names)
                f64_names.append(spec.name)
                call_args.append(f"({spec.c_type})f64_args[{f_idx}]")
            elif spec.numpy_dtype == "bool":
                i_idx = len(i64_names)
                i64_names.append(spec.name)
                call_args.append(f"(i64_args[{i_idx}] != 0)")
            else:
                i_idx = len(i64_names)
                i64_names.append(spec.name)
                call_args.append(f"({spec.c_type})i64_args[{i_idx}]")
        lines.append(f"    {target_sym}({', '.join(call_args)});")
        lines.append("}")

    c_source = "\n".join(lines) + "\n"
    return EntryCheckArtifact(
        check_fn_name=check_fn_name,
        trampoline_fn_name=trampoline_fn_name,
        c_source=c_source,
        buffer_names=buffer_names,
        buffer_ranks=buffer_ranks,
        buffer_itemsizes=buffer_itemsizes,
        written_buffer_indices=written_indices,
        size_scalar_names=size_names,
        value_checked_buffer_indices=value_checked_indices,
        has_slow_only_value_checks=has_slow_only,
        i64_scalar_names=tuple(i64_names),
        f64_scalar_names=tuple(f64_names),
    )


def _collect_expr_var_names(expr: Any, out: list[str], seen: set[str]) -> None:
    """Collect variable names referenced by an LIR, lanky, or string expression."""
    if expr is None or isinstance(expr, (int, float, bool)):
        return
    cls_name = type(expr).__name__
    if cls_name == "LIRVar":
        nm = getattr(expr, "name", None)
        if isinstance(nm, str) and nm not in seen:
            seen.add(nm)
            out.append(nm)
        return
    if cls_name == "LIRUnary":
        _collect_expr_var_names(getattr(expr, "operand", None), out, seen)
        return
    if cls_name == "LIRBinary":
        _collect_expr_var_names(getattr(expr, "left", None), out, seen)
        _collect_expr_var_names(getattr(expr, "right", None), out, seen)
        return
    if isinstance(expr, str):
        text = expr.strip()
        if _IDENT_RE.match(text) and text not in seen:
            seen.add(text)
            out.append(text)
        return
    nm = getattr(expr, "name", None)
    if isinstance(nm, str) and _IDENT_RE.match(nm):
        if nm not in seen:
            seen.add(nm)
            out.append(nm)
        return
    try:
        from lanky.terms import free_variables

        for sym in sorted(free_variables(expr)):
            if sym not in seen:
                seen.add(sym)
                out.append(sym)
    except Exception:  # noqa: BLE001
        pass


def build_entry_check_from_c_params(
    kernel_name: str,
    c_params: Sequence[Any],
    *,
    term_params: Mapping[str, Any] | None = None,
    written_names: frozenset[str] = frozenset(),
    size_scalar_names: Sequence[str] = (),
    size_conditions: Sequence[Any] = (),
    wide_indices: frozenset[str] = frozenset(),
    static_inputs: frozenset[str] = frozenset(),
    call_symbol: str | None = None,
    emit_trampoline: bool = True,
    wasm_compat: bool = False,
) -> EntryCheckArtifact:
    """Build an :class:`EntryCheckArtifact` from ``NativeCKernel`` ``CParamSpec``s."""
    tparams = dict(term_params or {})
    specs: list[EntryCheckParamSpec] = []
    sizes_list: list[str] = list(size_scalar_names)
    seen_sizes: set[str] = set(sizes_list)

    for cp in c_params:
        np_dt = str(cp.dtype.name)
        c_elem, itemsize = _NUMPY_TO_C_ELEM.get(np_dt, ("double", 8))
        if cp.is_pointer:
            t_typ = tparams.get(cp.name)
            vkind, bound = _classify_param_value_check(
                cp.name,
                t_typ,
                wide_indices=wide_indices,
                static_inputs=static_inputs,
            )
            shape_exprs: tuple[Any, ...] = ()
            rank = 0
            if t_typ is not None and getattr(t_typ, "axes", None) is not None:
                if not any(getattr(t_typ, "ragged", ())):
                    shape_exprs = tuple(t_typ.axes)
                    rank = len(shape_exprs)
            ro = bool(cp.is_const) and (cp.name not in written_names)
            raw_ctype = str(getattr(cp, "c_type", "") or "").strip()
            if raw_ctype:
                c_cast = raw_ctype if "*" in raw_ctype else f"{raw_ctype} *"
            else:
                c_cast = f"const {c_elem} *" if ro else f"{c_elem} *"
            specs.append(
                EntryCheckParamSpec(
                    name=cp.name,
                    numpy_dtype=np_dt,
                    c_type=c_elem,
                    itemsize=itemsize,
                    is_buffer=True,
                    readonly=ro,
                    rank=rank,
                    shape_exprs=shape_exprs,
                    value_check_kind=vkind,
                    bound_expr=bound,
                    wide_index=cp.name in wide_indices,
                    is_static=cp.name in static_inputs,
                    c_arg_cast=c_cast,
                )
            )
            for sh in shape_exprs:
                _collect_expr_var_names(sh, sizes_list, seen_sizes)
            _collect_expr_var_names(bound, sizes_list, seen_sizes)
        else:
            is_cpx = np_dt in ("complex64", "complex128")
            specs.append(
                EntryCheckParamSpec(
                    name=cp.name,
                    numpy_dtype=np_dt,
                    c_type="bool" if np_dt == "bool" else c_elem,
                    itemsize=itemsize,
                    is_buffer=False,
                    readonly=True,
                    is_complex_pair_scalar=is_cpx,
                )
            )

    for cond in size_conditions:
        sizes_list += sorted(cond.names - seen_sizes)
        seen_sizes |= cond.names

    return emit_entry_check_c(
        kernel_name,
        specs,
        written_names=written_names,
        size_scalar_names=sizes_list,
        size_conditions=size_conditions,
        call_symbol=call_symbol or kernel_name,
        emit_trampoline=emit_trampoline,
        wasm_compat=wasm_compat,
    )


def build_entry_check_lir(
    kernel_name: str,
    lir_kernel: Any,
    *,
    term_params: Mapping[str, Any] | None = None,
    written_names: frozenset[str] = frozenset(),
    size_conditions: Sequence[Any] = (),
    wide_indices: frozenset[str] = frozenset(),
    static_inputs: frozenset[str] = frozenset(),
    emit_trampoline: bool = True,
    wasm_compat: bool = False,
) -> EntryCheckArtifact:
    """Build an :class:`EntryCheckArtifact` directly from an :class:`LIRKernel`."""
    from loopty.ir.lir import (
        I32,
        I64,
        LIRBinary,
        LIRConst,
        LIRFor,
        LIRIf,
        LIRKernel,
        LIRLoad,
        LIRParam,
        LIRStore,
        LIRVar,
    )

    tparams = dict(term_params or {})
    specs: list[EntryCheckParamSpec] = []
    size_scalar_names: list[str] = []

    for p in lir_kernel.params:
        dt_key = getattr(p.dtype, "scalar", str(p.dtype))
        np_dt = _LIR_SCALAR_TO_NUMPY.get(dt_key, "float64")
        c_elem, itemsize = _NUMPY_TO_C_ELEM.get(np_dt, ("double", 8))
        if p.is_buffer:
            t_typ = tparams.get(p.name)
            vkind, bound = _classify_param_value_check(
                p.name,
                t_typ,
                wide_indices=wide_indices,
                static_inputs=static_inputs,
            )
            if t_typ is not None and any(getattr(t_typ, "ragged", ())):
                shape_exprs = ()
                rank = 0
            else:
                shape_exprs = tuple(getattr(p, "shape", ()) or ())
                rank = len(shape_exprs)
                if rank == 0 and t_typ is not None:
                    axes = getattr(t_typ, "axes", None)
                    if axes is not None:
                        rank = len(axes)
                        shape_exprs = tuple(axes)
            ro = bool(p.readonly) and (p.name not in written_names)
            c_cast = f"const {c_elem} *" if ro else f"{c_elem} *"
            specs.append(
                EntryCheckParamSpec(
                    name=p.name,
                    numpy_dtype=np_dt,
                    c_type=c_elem,
                    itemsize=itemsize,
                    is_buffer=True,
                    readonly=ro,
                    rank=rank,
                    shape_exprs=shape_exprs,
                    value_check_kind=vkind,
                    bound_expr=bound,
                    wide_index=p.name in wide_indices,
                    is_static=p.name in static_inputs,
                    c_arg_cast=c_cast,
                )
            )
        else:
            is_cpx = np_dt in ("complex64", "complex128")
            t_typ = tparams.get(p.name)
            if t_typ is not None:
                from loopty.ir.contract import _base_sort

                base = _base_sort(t_typ)
                if (
                    getattr(base, "name", None) in ("Nat", "Dim")
                    or type(base).__name__ == "Dim"
                ):
                    size_scalar_names.append(p.name)
            specs.append(
                EntryCheckParamSpec(
                    name=p.name,
                    numpy_dtype=np_dt,
                    c_type="bool" if np_dt == "bool" else c_elem,
                    itemsize=itemsize,
                    is_buffer=False,
                    readonly=True,
                    is_complex_pair_scalar=is_cpx,
                )
            )

    # Also collect any size symbols appearing in buffer shapes, bounds, or
    # size conditions that were not explicit scalar params of lir_kernel.
    seen_sizes = set(size_scalar_names)
    for spec in specs:
        if not spec.is_buffer:
            continue
        for sh in spec.shape_exprs:
            _collect_expr_var_names(sh, size_scalar_names, seen_sizes)
        _collect_expr_var_names(spec.bound_expr, size_scalar_names, seen_sizes)
    for cond in size_conditions:
        size_scalar_names += sorted(cond.names - seen_sizes)
        seen_sizes |= cond.names

    artifact = emit_entry_check_c(
        kernel_name,
        specs,
        written_names=written_names,
        size_scalar_names=size_scalar_names,
        size_conditions=size_conditions,
        call_symbol=lir_kernel.name,
        emit_trampoline=emit_trampoline,
        wasm_compat=wasm_compat,
    )

    # Construct a structured LIRKernel mirror of the size/extent check logic so
    # LIR tooling and Stage-5 composition can inspect the entry check in LIR.
    n_sizes = len(size_scalar_names)
    n_extents = sum(artifact.buffer_ranks)
    lir_stmts: list[Any] = [LIRStore("status", (LIRConst(0, I64),), LIRConst(0, I32))]
    if n_sizes > 0:
        lir_stmts.append(
            LIRFor(
                "s",
                LIRConst(0, I64),
                LIRConst(n_sizes, I64),
                LIRConst(1, I64),
                (
                    LIRIf(
                        LIRBinary(
                            "<",
                            LIRLoad("size_scalars", (LIRVar("s", I64),), I64),
                            LIRConst(0, I64),
                            LIRType_bool(),
                        ),
                        (
                            LIRStore(
                                "status",
                                (LIRConst(0, I64),),
                                LIRConst(int(EntryCheckErrorCode.NEGATIVE_SIZE), I32),
                            ),
                        ),
                    ),
                ),
            )
        )
    if n_extents > 0:
        lir_stmts.append(
            LIRFor(
                "e",
                LIRConst(0, I64),
                LIRConst(n_extents, I64),
                LIRConst(1, I64),
                (
                    LIRIf(
                        LIRBinary(
                            "<",
                            LIRLoad("extents", (LIRVar("e", I64),), I64),
                            LIRConst(0, I64),
                            LIRType_bool(),
                        ),
                        (
                            LIRStore(
                                "status",
                                (LIRConst(0, I64),),
                                LIRConst(int(EntryCheckErrorCode.EXTENT_MISMATCH), I32),
                            ),
                        ),
                    ),
                ),
            )
        )
    lir_check = LIRKernel(
        name=artifact.check_fn_name,
        params=(
            LIRParam(
                "extents", I64, shape=(LIRConst(max(n_extents, 1), I64),), readonly=True
            ),
            LIRParam(
                "size_scalars",
                I64,
                shape=(LIRConst(max(n_sizes, 1), I64),),
                readonly=True,
            ),
            LIRParam("status", I32, shape=(LIRConst(1, I64),), readonly=False),
        ),
        body=tuple(lir_stmts),
    )

    return EntryCheckArtifact(
        check_fn_name=artifact.check_fn_name,
        trampoline_fn_name=artifact.trampoline_fn_name,
        c_source=artifact.c_source,
        buffer_names=artifact.buffer_names,
        buffer_ranks=artifact.buffer_ranks,
        buffer_itemsizes=artifact.buffer_itemsizes,
        written_buffer_indices=artifact.written_buffer_indices,
        size_scalar_names=artifact.size_scalar_names,
        value_checked_buffer_indices=artifact.value_checked_buffer_indices,
        has_slow_only_value_checks=artifact.has_slow_only_value_checks,
        i64_scalar_names=artifact.i64_scalar_names,
        f64_scalar_names=artifact.f64_scalar_names,
        lir_kernel=lir_check,
    )


def LIRType_bool() -> Any:
    from loopty.ir.lir import BOOL

    return BOOL
