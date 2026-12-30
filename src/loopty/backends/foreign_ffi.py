# SPDX-License-Identifier: MIT
"""Compiled C99 ``CallPlan`` wrapper and single-``.so`` backend for ``@loopty.foreign``.

Provides:
- :func:`compile_foreign_func`: compiles a :class:`~loopty.ir.foreign.ForeignFunc`
  into a cached C99 shared library containing:
  1. A freestanding C99 entry-check function verifying non-negative sizes, exact
     buffer shapes & symbolic dimension agreement, non-null pointers, C/Fortran
     contiguity (``"C"`` vs ``"F"``), and non-aliasing byte-range overlap for
     written buffers.
  2. A uniform-ABI C99 trampoline invoking the foreign C or Fortran symbol (via
     ``extern``, ``dlopen``/``dlsym``, or an embedded SHA-256-verified
     :class:`~loopty.backends.aot.AOTExternalCModule`) with zero hand-written
     per-symbol ``ctypes.argtypes``.
- :class:`CompiledForeignFunc` & :class:`BoundForeignCall`: unified
  :class:`~loopty.backends.call_plan.LayoutTable`-backed invocation and
  zero-copy buffer binding storing zero persistent user array references.
"""

from __future__ import annotations

import ctypes
import hashlib
import inspect
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from loopty.backends.c_cache import (
    CachedCSharedLib,
    compile_c_source_cached,
)
from loopty.backends.call_plan import (
    LayoutEntry,
    LayoutTable,
    array_layout_key,
)
from loopty.backends.entry_check import (
    EntryCheckErrorCode,
    _expr_to_c_int64,
    entry_check_code_description,
)
from loopty.ir.foreign import (
    FOREIGN_EVIDENCE_LABEL,
    ForeignFunc,
    ForeignParam,
)
from loopty.ir.lir._foreign_c import (
    collect_foreign_cflags,
    collect_foreign_link_flags,
    emit_foreign_preamble,
)

__all__ = [
    "FOREIGN_LAYOUT_MISMATCH_CODE",
    "BoundForeignCall",
    "CompiledForeignFunc",
    "compile_foreign_func",
]

#: Dedicated compiled C99 entry-check error code for C/F contiguity mismatch.
FOREIGN_LAYOUT_MISMATCH_CODE: int = 10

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
    "complex64": "complex64",
    "complex128": "complex128",
}

_LIR_SCALAR_TO_CTYPES: dict[str, Any] = {
    "f64": ctypes.c_double,
    "f32": ctypes.c_float,
    "i64": ctypes.c_int64,
    "i32": ctypes.c_int32,
    "i16": ctypes.c_int16,
    "i8": ctypes.c_int8,
    "u64": ctypes.c_uint64,
    "u32": ctypes.c_uint32,
    "u16": ctypes.c_uint16,
    "u8": ctypes.c_uint8,
    "bool": ctypes.c_bool,
}

_LIR_SCALAR_ITEMSIZE: dict[str, int] = {
    "f64": 8,
    "f32": 4,
    "i64": 8,
    "i32": 4,
    "i16": 2,
    "i8": 1,
    "u64": 8,
    "u32": 4,
    "u16": 2,
    "u8": 1,
    "bool": 1,
    "complex64": 8,
    "complex128": 16,
}


def _collect_size_scalar_names(spec: ForeignFunc) -> tuple[str, ...]:
    """Ordered unique symbolic size names referenced in buffer shapes."""
    names: list[str] = []
    seen: set[str] = set()
    for nm in spec.size_param_names:
        if nm not in seen:
            seen.add(nm)
            names.append(nm)
    for p in spec.params:
        if not p.is_buffer and not p.is_char and p.dtype.is_int:
            if p.name not in seen:
                seen.add(p.name)
                names.append(p.name)
    return tuple(names)


def _emit_foreign_wrapper_c(
    spec: ForeignFunc,
    *,
    entry_stem: str,
) -> tuple[
    str,
    str,
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
]:
    """Generate C99 source for foreign entry-check + uniform-ABI trampoline.

    Returns ``(full_c_source, entry_check_source, buffer_names, size_names,
    i64_names, f64_names)``.
    """
    ffi_includes, ffi_decls, dlopen_vars, resolver_name = emit_foreign_preamble((spec,))
    check_fn = f"{entry_stem}__loopty_entry_check"
    call_fn = f"{entry_stem}__loopty_call"

    buffers = [p for p in spec.params if p.is_buffer]
    buffer_names = tuple(p.name for p in buffers)
    size_names = _collect_size_scalar_names(spec)
    size_idx = {nm: i for i, nm in enumerate(size_names)}
    written_set = set(spec.all_writes)

    ec_lines: list[str] = [
        "#ifndef LOOPTY_FOREIGN_EC_HELPERS",
        "#define LOOPTY_FOREIGN_EC_HELPERS",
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
        f"int32_t {check_fn}("
        "const uintptr_t *ptrs, "
        "const int64_t *extents, "
        "const int64_t *strides, "
        "const int64_t *size_scalars) {",
        "    (void)ptrs; (void)extents; (void)strides; (void)size_scalars;",
    ]

    ec_neg = int(EntryCheckErrorCode.NEGATIVE_SIZE)
    ec_ext = int(EntryCheckErrorCode.EXTENT_MISMATCH)
    ec_ovlp = int(EntryCheckErrorCode.POSSIBLE_OVERLAP)
    ec_null = int(EntryCheckErrorCode.NULL_POINTER)
    ec_lay = FOREIGN_LAYOUT_MISMATCH_CODE

    # 1. Size scalars non-negative (only for shape-referenced sizes).
    shape_size_set = set(spec.size_param_names)
    for s_idx, sname in enumerate(size_names):
        if sname in shape_size_set:
            ec_lines.append(f"    if (size_scalars[{s_idx}] < 0) return {ec_neg};")

    # 2. Buffer extents, non-null pointers, C/F contiguity, and byte intervals.
    cur_off = 0
    for b_idx, bparam in enumerate(buffers):
        itemsize = _LIR_SCALAR_ITEMSIZE[bparam.dtype.scalar]
        ec_lines.append(f"    int64_t numel_{b_idx} = 1;")
        for ax in range(bparam.rank):
            e_ref = f"extents[{cur_off + ax}]"
            ec_lines.append(f"    if ({e_ref} < 0) return {ec_ext};")
            if ax < len(bparam.shape):
                c_exp = _expr_to_c_int64(bparam.shape[ax], size_idx)
                if c_exp is not None:
                    ec_lines.append(f"    if ({e_ref} != ({c_exp})) return {ec_ext};")
            ec_lines.append(f"    numel_{b_idx} *= {e_ref};")

        ec_lines.append(f"    uintptr_t lo_{b_idx} = 0, hi_{b_idx} = 0;")
        ec_lines.append(f"    if (numel_{b_idx} > 0) {{")
        ec_lines.append(
            f"        if (ptrs[{b_idx}] == (uintptr_t)0) return {ec_null};"
        )
        # Layout / contiguity check directly in compiled C99!
        if bparam.layout == "C":
            ec_lines.append(f"        int64_t _exp_st_{b_idx} = (int64_t){itemsize}LL;")
            for ax in range(bparam.rank - 1, -1, -1):
                off_ax = cur_off + ax
                ec_lines.append(
                    f"        if (extents[{off_ax}] > 1 && "
                    f"strides[{off_ax}] != _exp_st_{b_idx}) return {ec_lay};"
                )
                ec_lines.append(f"        _exp_st_{b_idx} *= extents[{off_ax}];")
        elif bparam.layout == "F":
            ec_lines.append(f"        int64_t _exp_st_{b_idx} = (int64_t){itemsize}LL;")
            for ax in range(bparam.rank):
                off_ax = cur_off + ax
                ec_lines.append(
                    f"        if (extents[{off_ax}] > 1 && "
                    f"strides[{off_ax}] != _exp_st_{b_idx}) return {ec_lay};"
                )
                ec_lines.append(f"        _exp_st_{b_idx} *= extents[{off_ax}];")

        ec_lines.append("        int64_t _min_rel = 0, _max_rel = 0;")
        for ax in range(bparam.rank):
            off_ax = cur_off + ax
            ec_lines.append(
                f"        int64_t _sp_{ax} = "
                f"strides[{off_ax}] * (extents[{off_ax}] - 1);"
            )
            ec_lines.append(
                f"        if (_sp_{ax} < 0) _min_rel += _sp_{ax}; "
                f"else _max_rel += _sp_{ax};"
            )
        ec_lines.append(
            f"        lo_{b_idx} = (uintptr_t)((int64_t)ptrs[{b_idx}] + _min_rel);"
        )
        ec_lines.append(
            f"        hi_{b_idx} = (uintptr_t)((int64_t)ptrs[{b_idx}] "
            f"+ _max_rel + (int64_t){itemsize}LL);"
        )
        ec_lines.append("    }")
        cur_off += bparam.rank

    # 3. Byte-range overlap between written buffers and every other buffer.
    written_indices = {
        i for i, bp in enumerate(buffers) if bp.name in written_set or not bp.readonly
    }
    n_buf = len(buffers)
    for i in range(n_buf):
        for j in range(i + 1, n_buf):
            if i not in written_indices and j not in written_indices:
                continue
            ec_lines.append(
                f"    if (numel_{i} > 0 && numel_{j} > 0 "
                f"&& lo_{i} < hi_{j} && lo_{j} < hi_{i}) "
                f"return {ec_ovlp};"
            )

    ec_lines.append(f"    return {int(EntryCheckErrorCode.OK)};")
    ec_lines.append("}")
    ec_lines.append("")
    entry_check_src = "\n".join(ec_lines)

    # 4. Uniform-ABI trampoline invoking the C or Fortran foreign symbol.
    i64_names: list[str] = []
    f64_names: list[str] = []
    tramp_lines: list[str] = [
        f"void {call_fn}("
        "void *const *ptrs, "
        "const int64_t *i64_args, "
        "const double *f64_args, "
        "void *ret_out) {",
        "    (void)ptrs; (void)i64_args; (void)f64_args; (void)ret_out;",
    ]
    if resolver_name is not None:
        tramp_lines.append(f"    {resolver_name}();")

    call_args: list[str] = []
    hidden_char_lens: list[str] = []
    p_idx = 0
    for idx, p in enumerate(spec.params):
        if p.is_buffer:
            qual = "const " if p.readonly else ""
            call_args.append(f"({qual}{p.c_base_type} *)ptrs[{p_idx}]")
            p_idx += 1
        elif p.is_char:
            i_idx = len(i64_names)
            i64_names.append(p.name)
            if spec.abi == "fortran":
                tmp = f"__ffi_c_{idx}"
                tramp_lines.append(f"    const char {tmp} = (char)i64_args[{i_idx}];")
                call_args.append(f"&{tmp}")
                hidden_char_lens.append("(size_t)1")
            else:
                call_args.append(f"(char)i64_args[{i_idx}]")
        elif p.dtype.is_complex:
            comp_c = p.dtype.component_type.c_type
            re_i = len(f64_names)
            f64_names.append(f"{p.name}__re")
            im_i = len(f64_names)
            f64_names.append(f"{p.name}__im")
            if spec.abi == "fortran":
                tmp = f"__ffi_z_{idx}"
                tramp_lines.append(
                    f"    const {comp_c} {tmp}[2] = "
                    f"{{ ({comp_c})f64_args[{re_i}], ({comp_c})f64_args[{im_i}] }};"
                )
                call_args.append(tmp)
            else:
                call_args.append(f"({comp_c})f64_args[{re_i}]")
                call_args.append(f"({comp_c})f64_args[{im_i}]")
        elif p.dtype.is_float:
            f_idx = len(f64_names)
            f64_names.append(p.name)
            val_expr = f"({p.c_base_type})f64_args[{f_idx}]"
            if spec.abi == "fortran":
                tmp = f"__ffi_f_{idx}"
                tramp_lines.append(f"    const {p.c_base_type} {tmp} = {val_expr};")
                call_args.append(f"&{tmp}")
            else:
                call_args.append(val_expr)
        elif p.dtype.is_bool:
            i_idx = len(i64_names)
            i64_names.append(p.name)
            val_expr = f"(i64_args[{i_idx}] != 0)"
            if spec.abi == "fortran":
                tmp = f"__ffi_b_{idx}"
                tramp_lines.append(f"    const bool {tmp} = {val_expr};")
                call_args.append(f"&{tmp}")
            else:
                call_args.append(val_expr)
        else:
            i_idx = len(i64_names)
            i64_names.append(p.name)
            val_expr = f"({p.c_base_type})i64_args[{i_idx}]"
            if spec.abi == "fortran":
                tmp = f"__ffi_i_{idx}"
                tramp_lines.append(f"    const {p.c_base_type} {tmp} = {val_expr};")
                call_args.append(f"&{tmp}")
            else:
                call_args.append(val_expr)

    call_args.extend(hidden_char_lens)
    if spec.library_kind == "dlopen":
        assert spec.library_dlopen_path is not None
        callee_expr = dlopen_vars[(spec.library_dlopen_path, spec.c_symbol)]
    else:
        callee_expr = spec.c_symbol

    invoke = f"{callee_expr}({', '.join(call_args)})"
    if spec.return_type is None:
        tramp_lines.append(f"    {invoke};")
    else:
        rc = spec.return_type.c_type
        tramp_lines.append(f"    const {rc} __ffi_ret = {invoke};")
        tramp_lines.append(f"    if (ret_out) *({rc} *)ret_out = __ffi_ret;")
    tramp_lines.append("}")
    tramp_lines.append("")

    full_lines: list[str] = [
        f"/* Generated by loopty.backends.foreign_ffi "
        f"(evidence={FOREIGN_EVIDENCE_LABEL}) */",
        "#include <stdbool.h>",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "#include <stdlib.h>",
        *ffi_includes,
        "",
        *ffi_decls,
        entry_check_src,
        *tramp_lines,
    ]
    return (
        "\n".join(full_lines),
        entry_check_src,
        buffer_names,
        size_names,
        tuple(i64_names),
        tuple(f64_names),
    )


def _solve_foreign_sizes(
    spec: ForeignFunc,
    bound: Mapping[str, Any],
    size_names: Sequence[str],
) -> dict[str, int]:
    """Infer symbolic size scalars from explicit integer args and buffer shapes."""
    sizes: dict[str, int] = {}
    # 1. Explicit integer scalar params first.
    for p in spec.params:
        if not p.is_buffer and not p.is_char and p.dtype.is_int and p.name in bound:
            val = bound[p.name]
            if isinstance(val, bool) or not isinstance(val, int):
                try:
                    import numpy as np

                    if isinstance(val, np.integer):
                        val = int(val)
                    else:
                        raise TypeError(
                            f"ForeignFunc {spec.name!r}: integer parameter "
                            f"{p.name!r} expected int, got {type(val).__name__}"
                        )
                except ImportError as exc:
                    raise TypeError(
                        f"ForeignFunc {spec.name!r}: integer parameter "
                        f"{p.name!r} expected int, got {type(val).__name__}"
                    ) from exc
            sizes[p.name] = int(val)

    # 2. Fill remaining symbolic sizes from buffer shapes.
    from loopty.ir.lir.nodes import LIRVar

    for p in spec.params:
        if not p.is_buffer or p.name not in bound:
            continue
        arr = bound[p.name]
        shape = getattr(arr, "shape", None)
        if shape is None:
            continue
        for ax, dim_expr in enumerate(p.shape):
            if isinstance(dim_expr, LIRVar) and ax < len(shape):
                if dim_expr.name not in sizes:
                    sizes[dim_expr.name] = int(shape[ax])

    for sname in size_names:
        sizes.setdefault(sname, 0)
    return sizes


def _extract_char_code(val: Any, func_name: str, param_name: str) -> int:
    if isinstance(val, str):
        if len(val) != 1:
            raise ValueError(
                f"ForeignFunc {func_name!r}: char parameter {param_name!r} "
                f"requires a single character, got {val!r}"
            )
        return ord(val)
    if isinstance(val, (bytes, bytearray)):
        if len(val) != 1:
            raise ValueError(
                f"ForeignFunc {func_name!r}: char parameter {param_name!r} "
                f"requires a single byte, got {val!r}"
            )
        return int(val[0])
    if isinstance(val, int) and not isinstance(val, bool):
        return int(val)
    raise TypeError(
        f"ForeignFunc {func_name!r}: char parameter {param_name!r} expects "
        f"1-char str/bytes or int, got {type(val).__name__}"
    )


def _diagnose_entry_check_error(
    code: int,
    spec: ForeignFunc,
    buffers: Sequence[ForeignParam],
    buf_arrays: Sequence[Any],
    sizes: Mapping[str, int],
) -> Exception:
    import numpy as np

    if code == FOREIGN_LAYOUT_MISMATCH_CODE:
        for bp, arr in zip(buffers, buf_arrays, strict=True):
            if arr.size == 0 or bp.layout == "any":
                continue
            if bp.layout == "C" and not arr.flags["C_CONTIGUOUS"]:
                return ValueError(
                    f"ForeignFunc {spec.name!r} ({spec.c_symbol}): layout mismatch "
                    f"for buffer {bp.name!r}: expected C-contiguous ('C') array, "
                    f"got shape={arr.shape}, strides={arr.strides}, "
                    f"C={arr.flags['C_CONTIGUOUS']}, F={arr.flags['F_CONTIGUOUS']}"
                )
            if bp.layout == "F" and not arr.flags["F_CONTIGUOUS"]:
                return ValueError(
                    f"ForeignFunc {spec.name!r} ({spec.c_symbol}): layout mismatch "
                    f"for buffer {bp.name!r}: expected Fortran-contiguous ('F') "
                    f"array, got shape={arr.shape}, strides={arr.strides}, "
                    f"C={arr.flags['C_CONTIGUOUS']}, F={arr.flags['F_CONTIGUOUS']}"
                )
        return ValueError(
            f"ForeignFunc {spec.name!r} ({spec.c_symbol}): buffer layout/contiguity "
            "contract violated"
        )
    if code == int(EntryCheckErrorCode.POSSIBLE_OVERLAP):
        written_set = set(spec.all_writes)
        for i, (bp_i, arr_i) in enumerate(zip(buffers, buf_arrays, strict=True)):
            for j in range(i + 1, len(buffers)):
                bp_j, arr_j = buffers[j], buf_arrays[j]
                if bp_i.name not in written_set and bp_j.name not in written_set:
                    continue
                if np.shares_memory(arr_i, arr_j):
                    return ValueError(
                        f"ForeignFunc {spec.name!r} ({spec.c_symbol}): overlapping "
                        f"aliased buffers {bp_i.name!r} and {bp_j.name!r} "
                        "(written buffer must not alias any other buffer)"
                    )
        return ValueError(
            f"ForeignFunc {spec.name!r} ({spec.c_symbol}): written buffer aliasing "
            "detected by compiled C99 entry check"
        )
    if code == int(EntryCheckErrorCode.EXTENT_MISMATCH):
        shapes_map = {
            bp.name: arr.shape
            for bp, arr in zip(buffers, buf_arrays, strict=True)
        }
        return ValueError(
            f"ForeignFunc {spec.name!r} ({spec.c_symbol}): shape/extent mismatch "
            f"(sizes={dict(sizes)}, buffer shapes={shapes_map})"
        )
    if code == int(EntryCheckErrorCode.NEGATIVE_SIZE):
        return ValueError(
            f"ForeignFunc {spec.name!r} ({spec.c_symbol}): negative size scalar "
            f"in {dict(sizes)}"
        )
    return ValueError(
        f"ForeignFunc {spec.name!r} ({spec.c_symbol}): compiled C99 entry check "
        f"failed ({entry_check_code_description(code)})"
    )


class BoundForeignCall:
    """Zero-copy bound handle for a :class:`CompiledForeignFunc`.

    Stores only the active bound arguments (replacing or deleting releases old
    array references immediately; layout cache holds zero user array refs).
    """

    def __init__(
        self,
        compiled: CompiledForeignFunc,
        bound: Mapping[str, Any],
    ) -> None:
        self._compiled = compiled
        self._bound: dict[str, Any] = dict(bound)
        # Validate initial binding up front via compiled C99 entry check.
        self._compiled._prepare_and_check(self._bound)

    @property
    def evidence(self) -> tuple[str, ...]:
        return self._compiled.evidence

    @property
    def spec(self) -> ForeignFunc:
        return self._compiled.spec

    def replace(self, **overrides: Any) -> BoundForeignCall:
        """Replace bound buffer(s)/scalar(s) in place without retaining old refs."""
        unknown = set(overrides) - set(self._compiled._param_names)
        if unknown:
            raise TypeError(
                f"{self._compiled.name}.replace() got unexpected parameter(s) "
                f"{sorted(unknown)}"
            )
        new_bound = dict(self._bound)
        new_bound.update(overrides)
        self._compiled._prepare_and_check(new_bound)
        self._bound = new_bound
        return self

    def __call__(self, **overrides: Any) -> Any:
        if overrides:
            unknown = set(overrides) - set(self._compiled._param_names)
            if unknown:
                raise TypeError(
                    f"{self._compiled.name}() got unexpected keyword argument(s) "
                    f"{sorted(unknown)}"
                )
            call_bound = dict(self._bound)
            call_bound.update(overrides)
            return self._compiled._execute_bound(call_bound)
        return self._compiled._execute_bound(self._bound)


class CompiledForeignFunc:
    """Compiled C99 ``CallPlan`` wrapper around a :class:`ForeignFunc`."""

    def __init__(
        self,
        *,
        spec: ForeignFunc,
        shared: CachedCSharedLib,
        c_source: str,
        entry_check_c_source: str,
        check_fn_name: str,
        call_fn_name: str,
        buffer_names: tuple[str, ...],
        size_names: tuple[str, ...],
        i64_names: tuple[str, ...],
        f64_names: tuple[str, ...],
    ) -> None:
        self.spec = spec
        self.name = spec.name
        self.symbol = spec.c_symbol
        self.c_source = c_source
        self.entry_check_c_source = entry_check_c_source
        self.so_path: Path = shared.so_path
        self.cache_hit: bool = shared.cache_hit
        self.cache_tier: str = shared.cache_tier
        self.evidence: tuple[str, ...] = (FOREIGN_EVIDENCE_LABEL,)
        self.external_module_sha256: str | None = spec.external_module_sha256
        self._shared = shared
        self._param_names: tuple[str, ...] = tuple(p.name for p in spec.params)
        self._buffers: tuple[ForeignParam, ...] = tuple(
            p for p in spec.params if p.is_buffer
        )
        self._buffer_names = buffer_names
        self._size_names = size_names
        self._i64_names = i64_names
        self._f64_names = f64_names
        self._written_names: tuple[str, ...] = spec.all_writes
        self._total_extents = sum(p.rank for p in self._buffers)

        # Fixed uniform-ABI signatures (zero hand-written per-symbol argtypes!).
        self._check_fn = getattr(shared.lib, check_fn_name)
        self._check_fn.argtypes = (
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        )
        self._check_fn.restype = ctypes.c_int32

        self._call_fn = getattr(shared.lib, call_fn_name)
        self._call_fn.argtypes = (
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        )
        self._call_fn.restype = None

        self.layout_table = LayoutTable()
        self.call_count: int = 0
        self.__signature__ = inspect.Signature(
            [
                inspect.Parameter(nm, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                for nm in self._param_names
            ]
        )

    def _bind_args(
        self, args: tuple[Any, ...], kwargs: Mapping[str, Any]
    ) -> dict[str, Any]:
        if len(args) > len(self._param_names):
            raise TypeError(
                f"{self.name}() takes {len(self._param_names)} positional arguments "
                f"({len(args)} given)"
            )
        bound: dict[str, Any] = {}
        for nm, val in zip(self._param_names, args, strict=False):
            bound[nm] = val
        for k, v in kwargs.items():
            if k not in self._param_names:
                raise TypeError(
                    f"{self.name}() got unexpected keyword argument {k!r}; "
                    f"expected {self._param_names}"
                )
            if k in bound:
                raise TypeError(f"{self.name}() got multiple values for {k!r}")
            bound[k] = v
        missing = [nm for nm in self._param_names if nm not in bound]
        if missing:
            raise TypeError(f"{self.name}() missing required argument(s): {missing}")
        return bound

    def _prepare_and_check(
        self, bound: Mapping[str, Any]
    ) -> tuple[
        list[Any],
        dict[str, int],
        Any,
        Any,
        Any,
        Any,
    ]:
        import numpy as np

        unwrapped: dict[str, Any] = {}
        for k, v in bound.items():
            if (
                hasattr(v, "numpy")
                and callable(v.numpy)
                and not isinstance(v, np.ndarray)
            ):
                unwrapped[k] = v.numpy()
            else:
                unwrapped[k] = v

        buf_arrays: list[Any] = []
        layout_parts: list[Any] = []
        for bp in self._buffers:
            arr = unwrapped[bp.name]
            if not isinstance(arr, np.ndarray):
                raise TypeError(
                    f"ForeignFunc {self.name!r}: buffer argument {bp.name!r} must "
                    f"be a numpy.ndarray or loopty.Arr, got {type(arr).__name__}"
                )
            expected_dt = np.dtype(_LIR_SCALAR_TO_NUMPY[bp.dtype.scalar])
            if arr.dtype != expected_dt:
                raise TypeError(
                    f"ForeignFunc {self.name!r}: buffer {bp.name!r} has dtype "
                    f"{arr.dtype}, expected {expected_dt}"
                )
            if arr.ndim != bp.rank:
                raise ValueError(
                    f"ForeignFunc {self.name!r}: buffer {bp.name!r} has rank "
                    f"{arr.ndim} (shape={arr.shape}), expected rank {bp.rank}"
                )
            if not bp.readonly and not arr.flags["WRITEABLE"]:
                raise ValueError(
                    f"ForeignFunc {self.name!r}: writable buffer {bp.name!r} is "
                    "not writeable (read-only ndarray)"
                )
            buf_arrays.append(arr)
            layout_parts.append(array_layout_key(arr))

        sizes = _solve_foreign_sizes(self.spec, unwrapped, self._size_names)
        layout_key = (
            tuple(layout_parts),
            tuple(sizes[nm] for nm in self._size_names),
        )

        # Pack compact C arrays for compiled C99 entry-check & trampoline.
        n_buf = len(self._buffers)
        ptrs_arr = (ctypes.c_uint64 * max(n_buf, 1))()
        extents_arr = (ctypes.c_int64 * max(self._total_extents, 1))()
        strides_arr = (ctypes.c_int64 * max(self._total_extents, 1))()
        size_arr = (ctypes.c_int64 * max(len(self._size_names), 1))()

        off = 0
        for i, (bp, arr) in enumerate(zip(self._buffers, buf_arrays, strict=True)):
            ptrs_arr[i] = int(arr.ctypes.data) if arr.size > 0 else 0
            for ax in range(bp.rank):
                extents_arr[off + ax] = int(arr.shape[ax])
                strides_arr[off + ax] = int(arr.strides[ax])
            off += bp.rank
        for i, sname in enumerate(self._size_names):
            size_arr[i] = int(sizes[sname])

        # Always run compiled C99 entry check (shapes, C/F contiguity, aliasing!).
        rc = int(
            self._check_fn(
                ctypes.addressof(ptrs_arr),
                ctypes.addressof(extents_arr),
                ctypes.addressof(strides_arr),
                ctypes.addressof(size_arr),
            )
        )
        if rc != 0:
            if rc == int(EntryCheckErrorCode.POSSIBLE_OVERLAP):
                # Disambiguate interleaved non-overlapping strided views via
                # exact numpy.shares_memory before refusing.
                written_set = set(self._written_names)
                real_overlap = False
                for i in range(n_buf):
                    for j in range(i + 1, n_buf):
                        if (
                            self._buffers[i].name not in written_set
                            and self._buffers[j].name not in written_set
                        ):
                            continue
                        if np.shares_memory(buf_arrays[i], buf_arrays[j]):
                            real_overlap = True
                            break
                    if real_overlap:
                        break
                if real_overlap:
                    raise _diagnose_entry_check_error(
                        rc, self.spec, self._buffers, buf_arrays, sizes
                    )
            else:
                raise _diagnose_entry_check_error(
                    rc, self.spec, self._buffers, buf_arrays, sizes
                )

        # Record validated layout key in bounded LayoutTable (zero array refs!).
        if self.layout_table.lookup(layout_key) is None:
            self.layout_table.store(
                layout_key,
                LayoutEntry(
                    key=layout_key,
                    sizes=dict(sizes),
                    cached_scalars={},
                    buf_spans=(),
                    direct_buffers_ok=True,
                    extents_flat=tuple(
                        int(x) for x in extents_arr[: self._total_extents]
                    ),
                    strides_flat=tuple(
                        int(x) for x in strides_arr[: self._total_extents]
                    ),
                ),
            )

        # Pack scalar args for uniform-ABI trampoline.
        i64_arr = (ctypes.c_int64 * max(len(self._i64_names), 1))()
        for idx, nm in enumerate(self._i64_names):
            fp = self.spec.param_by_name(nm)
            raw = unwrapped[nm]
            if fp.is_char:
                i64_arr[idx] = _extract_char_code(raw, self.name, nm)
            elif fp.dtype.is_bool:
                i64_arr[idx] = 1 if bool(raw) else 0
            else:
                i64_arr[idx] = int(raw)

        f64_arr = (ctypes.c_double * max(len(self._f64_names), 1))()
        for idx, nm in enumerate(self._f64_names):
            if nm.endswith("__re"):
                f64_arr[idx] = float(complex(unwrapped[nm[:-4]]).real)
            elif nm.endswith("__im"):
                f64_arr[idx] = float(complex(unwrapped[nm[:-4]]).imag)
            else:
                f64_arr[idx] = float(unwrapped[nm])

        return (buf_arrays, sizes, ptrs_arr, i64_arr, f64_arr, unwrapped)

    def _execute_bound(self, bound: Mapping[str, Any]) -> Any:
        buf_arrays, _sizes, ptrs_arr, i64_arr, f64_arr, unwrapped = (
            self._prepare_and_check(bound)
        )
        # Keep buf_arrays alive for duration of C call.
        ret_buf: Any = None
        ret_ptr = 0
        if self.spec.return_type is not None:
            ct = _LIR_SCALAR_TO_CTYPES[self.spec.return_type.scalar]
            ret_buf = ct()
            ret_ptr = ctypes.addressof(ret_buf)

        self._call_fn(
            ctypes.addressof(ptrs_arr),
            ctypes.addressof(i64_arr),
            ctypes.addressof(f64_arr),
            ret_ptr,
        )
        del buf_arrays
        self.call_count += 1

        if self.spec.return_type is not None:
            val = ret_buf.value
            if self.spec.return_type.is_bool:
                return bool(val)
            if self.spec.return_type.is_int:
                return int(val)
            return float(val)
        return {nm: unwrapped[nm] for nm in self._written_names}

    def bind(self, *args: Any, **kwargs: Any) -> BoundForeignCall:
        """Bind host arrays once and return a reusable :class:`BoundForeignCall`."""
        bound = self._bind_args(args, kwargs)
        return BoundForeignCall(self, bound)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        bound = self._bind_args(args, kwargs)
        return self._execute_bound(bound)

    def __repr__(self) -> str:
        return (
            f"CompiledForeignFunc(name={self.name!r}, symbol={self.symbol!r}, "
            f"abi={self.spec.abi!r}, evidence={self.evidence!r})"
        )


def compile_foreign_func(
    spec: ForeignFunc,
    *,
    openmp: bool = False,
    extra_cflags: Sequence[str] = (),
    cache: bool = True,
    opt_level: int = 3,
) -> CompiledForeignFunc:
    """Compile a :class:`ForeignFunc` into a ``CallPlan``-checked shared library."""
    if not isinstance(spec, ForeignFunc):
        raise TypeError(
            f"compile_foreign_func expects a ForeignFunc, got {type(spec).__name__}"
        )
    sig_hash = hashlib.sha256(
        f"{spec.name}:{spec.c_symbol}:{spec.abi}:{spec.library_kind}:"
        f"{spec.library_dlopen_path}:{spec.library_link_flag}:"
        f"{spec.external_module_sha256}".encode()
    ).hexdigest()[:10]
    entry_stem = f"__loopty_ffi_{spec.name}_{sig_hash}"
    check_fn_name = f"{entry_stem}__loopty_entry_check"
    call_fn_name = f"{entry_stem}__loopty_call"

    (
        full_c,
        ec_src,
        buffer_names,
        size_names,
        i64_names,
        f64_names,
    ) = _emit_foreign_wrapper_c(spec, entry_stem=entry_stem)

    ffi_cflags = collect_foreign_cflags((spec,))
    ffi_links = collect_foreign_link_flags((spec,))
    shared = compile_c_source_cached(
        full_c,
        entry_name=call_fn_name,
        openmp=openmp,
        native=False,
        opt_level=opt_level,
        extra_flags=(*ffi_cflags, *extra_cflags),
        link_flags=ffi_links,
        cache=cache,
    )
    return CompiledForeignFunc(
        spec=spec,
        shared=shared,
        c_source=full_c,
        entry_check_c_source=ec_src,
        check_fn_name=check_fn_name,
        call_fn_name=call_fn_name,
        buffer_names=buffer_names,
        size_names=size_names,
        i64_names=i64_names,
        f64_names=f64_names,
    )
