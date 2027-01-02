# SPDX-License-Identifier: MIT
"""Multi-kernel :class:`StageBundle` and ``@loopty.stage`` single-``.so`` compiler.

Compiles a collection of checked :class:`~loopty.schedule.Schedule`,
:class:`~loopty.ir.lir_schedule.LIRSchedule`, :class:`~loopty.ir.lir.LIRKernel`,
:class:`~loopty.ir.foreign.ForeignFunc` (``@loopty.foreign``), and
:class:`~loopty.backends.aot.AOTExternalCModule` entries into **one single C99
translation unit -> one ``.so``** with **one ``cc`` invocation** (SHA-256
content-addressed disk cache), unified :class:`~loopty.backends.call_plan.CallPlan`
entry checks on every callable entry point (including ``AOTExternalCFunc``s),
optional shared ``loopty_arena_t`` workspace (:meth:`StageBundle.arena_plan`),
Step-5 inner contract verification, and zero-retention ``.bind(...)``.

Design invariants:
- **Zero eager ``loopy``, ``islpy``, ``numpy``, or ``loopty.schedule`` imports**
  at module load time (preserves lazy startup and strict import layering).
- **Zero user array retention** across ``StageBundle``, ``CompiledStageBundle``,
  and every entry's ``LayoutTable`` (verified via ``weakref.ref``).
"""

from __future__ import annotations

import ctypes
import inspect
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from loopty.backends._checked_call_gate import CheckedCallGate
from loopty.backends.aot.models import (
    _EXTERNAL_EVIDENCE_LABEL,
    _NUMPY_TO_CTYPES,
    AOTExternalCFunc,
    AOTExternalCModule,
    AOTParamSpec,
)
from loopty.backends.aot.prepare import (
    _rename_lir_kernel,
)
from loopty.backends.aot.runtime import AOTArena
from loopty.backends.c_cache import (
    CachedCSharedLib,
)
from loopty.backends.call_plan import LayoutEntry, LayoutTable, array_layout_key
from loopty.backends.entry_check import (
    EntryCheckErrorCode,
    build_entry_check_lir,
    entry_check_code_description,
)
from loopty.backends.foreign_ffi import (
    FOREIGN_LAYOUT_MISMATCH_CODE,
)
from loopty.backends.lir_lower import lower_schedule_to_lir
from loopty.ir.foreign import FOREIGN_EVIDENCE_LABEL, ForeignFunc
from loopty.ir.lir import (
    LIRAffineRegion,
    LIRAlloc,
    LIRFor,
    LIRIf,
    LIRKernel,
    LIRKernelCall,
    LIRStmt,
    LIRWhile,
    verify_lir,
)
from loopty.ir.lir._foreign_c import (
    collect_foreign_calls,
)
from loopty.ir.lir.emit_c import _CEmitter, emit_c_helper_defs

__all__ = [
    "BoundStageExternalCall",
    "StageExternalFuncHandle",
    "_PreparedStageEntry",
    "_compute_bundle_arena_plan",
    "_emit_external_entry_check_c",
    "_emit_helper_defs",
    "_emit_lir_entry_with_shared_ffi",
    "_prefix_callees",
    "_prepare_lir_entry",
    "_sanitize_ident",
    "_strip_foreign_wrapper_preamble",
]

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

_EXTERNAL_ITEMSIZE: dict[str, int] = {
    "float64": 8,
    "float32": 4,
    "int64": 8,
    "int32": 4,
    "int16": 2,
    "int8": 1,
    "uint64": 8,
    "uint32": 4,
    "uint16": 2,
    "uint8": 1,
    "bool": 1,
    "complex64": 8,
    "complex128": 16,
    "void": 1,
}


def _sanitize_ident(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", raw.strip())
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"stage_{cleaned}"
    return cleaned


def _rewrite_callee_calls(
    stmts: Sequence[LIRStmt],
    rename_map: Mapping[str, str],
) -> tuple[LIRStmt, ...]:
    """Rename ``LIRKernelCall.callee`` targets using ``rename_map``."""
    out: list[LIRStmt] = []
    for st in stmts:
        if isinstance(st, LIRKernelCall) and st.callee in rename_map:
            out.append(replace(st, callee=rename_map[st.callee]))
        elif isinstance(st, LIRFor):
            out.append(replace(st, body=_rewrite_callee_calls(st.body, rename_map)))
        elif isinstance(st, LIRWhile):
            out.append(replace(st, body=_rewrite_callee_calls(st.body, rename_map)))
        elif isinstance(st, LIRIf):
            out.append(
                replace(
                    st,
                    then_body=_rewrite_callee_calls(st.then_body, rename_map),
                    else_body=_rewrite_callee_calls(st.else_body, rename_map),
                )
            )
        elif isinstance(st, LIRAffineRegion):
            out.append(replace(st, body=_rewrite_callee_calls(st.body, rename_map)))
        else:
            out.append(st)
    return tuple(out)


def _prefix_callees(
    entry: LIRKernel,
    callees: Sequence[LIRKernel],
    prefix: str,
) -> tuple[LIRKernel, tuple[LIRKernel, ...]]:
    """Namespace static helper callees per stage so single-TU defs never collide."""
    if not callees:
        return entry, ()
    rename_map: dict[str, str] = {}
    for c in callees:
        rename_map[c.name] = f"__sb_{prefix}_{c.name}"
    renamed_callees = tuple(
        replace(
            c,
            name=rename_map[c.name],
            body=_rewrite_callee_calls(c.body, rename_map),
        )
        for c in callees
    )
    renamed_entry = replace(
        entry,
        body=_rewrite_callee_calls(entry.body, rename_map),
    )
    return renamed_entry, renamed_callees


def _emit_helper_defs(helpers: set[str]) -> list[str]:
    """Emit deduplicated ``static inline`` runtime helpers once per TU."""
    return emit_c_helper_defs(helpers)


def _emit_lir_entry_with_shared_ffi(
    kernel: LIRKernel,
    *,
    callees: Sequence[LIRKernel],
    dlopen_vars: Mapping[tuple[str, str], str],
    ffi_resolver_name: str | None,
    openmp: bool,
    simd: bool,
    unroll_pragmas: bool,
    restrict: bool,
    shared_helpers: set[str],
) -> str:
    """Emit C99 function + static callees for one LIR entry inside a shared TU."""
    emitter = _CEmitter(
        kernel,
        openmp=openmp,
        simd=simd,
        unroll_pragmas=unroll_pragmas,
        restrict=restrict,
        callees=callees,
        emit_callee_defs=bool(callees),
    )
    emitter._dlopen_vars = dict(dlopen_vars)

    from loopty.ir.lir.emit_c import _ends_with_unconditional_jump

    out_lines: list[str] = []
    for callee in callees:
        sub = _CEmitter(
            callee,
            openmp=openmp,
            simd=simd,
            unroll_pragmas=unroll_pragmas,
            restrict=restrict,
        )
        sub._dlopen_vars = dict(dlopen_vars)
        sub_body: list[str] = []
        sub._emit_block(callee.body, sub_body, indent=1, in_parallel=False)
        if (
            callee.return_type is not None
            and not _ends_with_unconditional_jump(callee.body)
            and (
                "__return__" in sub.scalar_dtypes
                or "__return__" in sub.scalar_allocs
            )
        ):
            sub_body.append("    return __return__;")
        shared_helpers.update(sub.helpers)
        sig = emitter._format_signature(callee)
        out_lines.extend([f"static {sig} {{", *sub_body, "}", ""])

    body_lines: list[str] = []
    if ffi_resolver_name is not None and collect_foreign_calls(kernel, callees):
        body_lines.append(f"    {ffi_resolver_name}();")
    emitter._emit_block(kernel.body, body_lines, indent=1, in_parallel=False)
    if (
        kernel.return_type is not None
        and not _ends_with_unconditional_jump(kernel.body)
        and (
            "__return__" in emitter.scalar_dtypes
            or "__return__" in emitter.scalar_allocs
        )
    ):
        body_lines.append("    return __return__;")
    shared_helpers.update(emitter.helpers)

    out_lines.append(f"{emitter._format_signature(kernel)} {{")
    out_lines.extend(body_lines)
    out_lines.append("}")
    out_lines.append("")
    return "\n".join(out_lines)


def _strip_foreign_wrapper_preamble(wrapper_c: str) -> str:
    """Keep entry-check and call trampoline functions from a foreign wrapper."""
    lines = wrapper_c.splitlines()
    out: list[str] = []
    in_ec_helper = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("#include ") or stripped.startswith(
            "/* Generated by loopty."
        ):
            continue
        if stripped == "#ifndef LOOPTY_FOREIGN_EC_HELPERS":
            in_ec_helper = True
            continue
        if in_ec_helper:
            if stripped == "#endif":
                in_ec_helper = False
            continue
        # Stop skipping once we hit the entry-check function definition.
        out.append(line)
    # Trim any leading extern/dlopen preamble lines before the first entry-check fn.
    start_idx = 0
    for idx, line in enumerate(out):
        if "__loopty_entry_check(" in line and line.startswith("int32_t "):
            start_idx = idx
            break
    return "\n".join(out[start_idx:]).strip()


# ---------------------------------------------------------------------------
# Compiled C99 Entry-Check Wrapper for AOTExternalCFunc
# ---------------------------------------------------------------------------


def _emit_external_entry_check_c(
    fn_spec: AOTExternalCFunc,
    check_fn_name: str,
) -> str:
    """Emit freestanding C99 entry-check for an :class:`AOTExternalCFunc`."""
    pspecs = fn_spec.to_param_specs()
    buffers = [p for p in pspecs if p.is_buffer]
    ec_null = int(EntryCheckErrorCode.NULL_POINTER)
    ec_ovlp = int(EntryCheckErrorCode.POSSIBLE_OVERLAP)
    ec_lay = FOREIGN_LAYOUT_MISMATCH_CODE

    lines: list[str] = [
        f"int32_t {check_fn_name}("
        "const uintptr_t *ptrs, "
        "const int64_t *nbytes, "
        "const int32_t *is_contig) {",
        "    (void)ptrs; (void)nbytes; (void)is_contig;",
    ]
    written_idx: set[int] = set()
    for i, bp in enumerate(buffers):
        if not bp.readonly:
            written_idx.add(i)
        lines.append(f"    uintptr_t lo_{i} = 0, hi_{i} = 0;")
        lines.append(f"    if (nbytes[{i}] > 0) {{")
        lines.append(f"        if (ptrs[{i}] == (uintptr_t)0) return {ec_null};")
        lines.append(f"        if (!is_contig[{i}]) return {ec_lay};")
        lines.append(f"        lo_{i} = ptrs[{i}];")
        lines.append(f"        hi_{i} = ptrs[{i}] + (uintptr_t)nbytes[{i}];")
        lines.append("    }")
    for i in range(len(buffers)):
        for j in range(i + 1, len(buffers)):
            if i not in written_idx and j not in written_idx:
                continue
            lines.append(
                f"    if (nbytes[{i}] > 0 && nbytes[{j}] > 0 "
                f"&& lo_{i} < hi_{j} && lo_{j} < hi_{i}) return {ec_ovlp};"
            )
    lines.append("    return 0;")
    lines.append("}")
    lines.append("")
    return "\n".join(lines)


class BoundStageExternalCall:
    """Zero-copy bound handle for :class:`StageExternalFuncHandle` (no leaks)."""

    def __init__(
        self,
        handle: StageExternalFuncHandle,
        bound: Mapping[str, Any],
    ) -> None:
        self._handle = handle
        self._bound: dict[str, Any] = dict(bound)
        self._handle._validate_and_check(self._bound)

    @property
    def evidence(self) -> tuple[str, ...]:
        return self._handle.evidence

    def replace(self, **overrides: Any) -> BoundStageExternalCall:
        unknown = set(overrides) - set(self._handle._param_names)
        if unknown:
            raise TypeError(
                f"{self._handle.name}.replace() got unexpected parameter(s) "
                f"{sorted(unknown)}"
            )
        new_bound = dict(self._bound)
        new_bound.update(overrides)
        self._handle._validate_and_check(new_bound)
        self._bound = new_bound
        return self

    def __call__(self, **overrides: Any) -> Any:
        if overrides:
            unknown = set(overrides) - set(self._handle._param_names)
            if unknown:
                raise TypeError(
                    f"{self._handle.name}() got unexpected keyword argument(s) "
                    f"{sorted(unknown)}"
                )
            call_bound = dict(self._bound)
            call_bound.update(overrides)
            return self._handle._execute_bound(call_bound)
        return self._handle._execute_bound(self._bound)


class StageExternalFuncHandle:
    """``CallPlan``-checked callable handle for an ``AOTExternalCFunc``."""

    def __init__(
        self,
        *,
        fn_spec: AOTExternalCFunc,
        module_name: str,
        shared: CachedCSharedLib,
        c_fn: Any,
        check_fn: Any,
    ) -> None:
        self.name = fn_spec.name
        self.module_name = module_name
        self.spec = fn_spec
        self.evidence: tuple[str, ...] = (_EXTERNAL_EVIDENCE_LABEL,)
        self._shared = shared
        self._params: tuple[AOTParamSpec, ...] = fn_spec.to_param_specs()
        self._param_names: tuple[str, ...] = tuple(p.name for p in self._params)
        self._buffers: tuple[AOTParamSpec, ...] = tuple(
            p for p in self._params if p.is_buffer
        )
        self._dummy_ptrs: dict[str, Any] = {}
        self.layout_table = LayoutTable()
        self._call_gate = CheckedCallGate.for_compiled_kernel(self.name)
        self.call_count: int = 0

        argtypes: list[Any] = []
        for p in self._params:
            if p.is_buffer:
                argtypes.append(ctypes.c_void_p)
            elif p.numpy_dtype == "complex64":
                argtypes.extend((ctypes.c_float, ctypes.c_float))
            elif p.numpy_dtype == "complex128":
                argtypes.extend((ctypes.c_double, ctypes.c_double))
            else:
                argtypes.append(_NUMPY_TO_CTYPES[p.numpy_dtype])
        c_fn.argtypes = argtypes
        if fn_spec.restype is None:
            c_fn.restype = None
        else:
            from loopty.backends.aot.models import _LIR_SCALAR_TO_NUMPY

            np_ret = _LIR_SCALAR_TO_NUMPY.get(fn_spec.restype, fn_spec.restype)
            c_fn.restype = _NUMPY_TO_CTYPES[np_ret]
        self._c_fn = c_fn

        check_fn.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
        check_fn.restype = ctypes.c_int32
        self._check_fn = check_fn

        self.__signature__ = inspect.Signature(
            [
                inspect.Parameter(nm, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                for nm in self._param_names
            ]
        )

    @property
    def call_gate(self) -> CheckedCallGate:
        """Shared :class:`~loopty.backends._checked_call_gate.CheckedCallGate`."""
        return self._call_gate

    def _dummy_ptr(self, np_dtype: str) -> int:
        buf = self._dummy_ptrs.get(np_dtype)
        if buf is None:
            import numpy as np

            dt = np.dtype("uint8") if np_dtype == "void" else np.dtype(np_dtype)
            buf = np.zeros(1, dtype=dt)
            self._dummy_ptrs[np_dtype] = buf
        return int(buf.ctypes.data)

    def _bind_args(
        self, args: tuple[Any, ...], kwargs: Mapping[str, Any]
    ) -> dict[str, Any]:
        if len(args) > len(self._param_names):
            raise TypeError(
                f"{self.name}() takes {len(self._param_names)} positional "
                f"arguments ({len(args)} given)"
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

    def _validate_and_check(self, bound: Mapping[str, Any]) -> list[Any]:
        import numpy as np

        n_buf = len(self._buffers)
        ptrs = (ctypes.c_uint64 * max(1, n_buf))()
        nbytes = (ctypes.c_int64 * max(1, n_buf))()
        contig = (ctypes.c_int32 * max(1, n_buf))()
        layout_keys: list[Any] = []

        buf_idx = 0
        c_args: list[Any] = []
        for p in self._params:
            val = bound[p.name]
            if p.is_buffer:
                if p.numpy_dtype == "void":
                    if val is None:
                        ptr, nb, is_c = 0, 0, 1
                        layout_keys.append(("void", 0))
                    elif isinstance(val, AOTArena):
                        ptr = ctypes.addressof(val._struct)
                        nb = ctypes.sizeof(val._struct)
                        is_c = 1
                        layout_keys.append(("arena", nb))
                    elif isinstance(val, int):
                        ptr, nb, is_c = val, 0, 1
                        layout_keys.append(("intptr", 0))
                    elif isinstance(val, ctypes.c_void_p):
                        ptr, nb, is_c = (val.value or 0), 0, 1
                        layout_keys.append(("cvoidp", 0))
                    elif isinstance(val, np.ndarray):
                        is_c = 1 if val.flags.c_contiguous else 0
                        nb = int(val.nbytes)
                        ptr = (
                            int(val.ctypes.data)
                            if nb > 0
                            else self._dummy_ptr("void")
                        )
                        layout_keys.append(array_layout_key(val))
                    else:
                        raise TypeError(
                            f"{self.name}() void* argument {p.name!r} expects "
                            f"ndarray/AOTArena/int/None, got {type(val).__name__}"
                        )
                else:
                    if not isinstance(val, np.ndarray):
                        raise TypeError(
                            f"{self.name}() argument {p.name!r} expects "
                            f"numpy.ndarray, got {type(val).__name__}"
                        )
                    exp_dt = np.dtype(p.numpy_dtype)
                    if val.dtype != exp_dt:
                        raise TypeError(
                            f"{self.name}() argument {p.name!r} has dtype "
                            f"{val.dtype}, expected {exp_dt}"
                        )
                    if not p.readonly and not val.flags["W"]:
                        raise ValueError(
                            f"{self.name}() output argument {p.name!r} must be "
                            "writable"
                        )
                    is_c = 1 if val.flags.c_contiguous else 0
                    nb = int(val.nbytes)
                    ptr = (
                        int(val.ctypes.data)
                        if nb > 0
                        else self._dummy_ptr(p.numpy_dtype)
                    )
                    layout_keys.append(array_layout_key(val))

                ptrs[buf_idx] = ptr
                nbytes[buf_idx] = nb
                contig[buf_idx] = is_c
                buf_idx += 1
                c_args.append(ptr)
            else:
                if p.numpy_dtype in ("complex64", "complex128"):
                    z = complex(val)
                    c_args.extend((float(z.real), float(z.imag)))
                elif p.numpy_dtype == "bool":
                    c_args.append(bool(val))
                elif p.numpy_dtype.startswith("float"):
                    c_args.append(float(val))
                else:
                    c_args.append(int(val))

        code = int(
            self._check_fn(
                ctypes.cast(ptrs, ctypes.c_void_p),
                ctypes.cast(nbytes, ctypes.c_void_p),
                ctypes.cast(contig, ctypes.c_void_p),
            )
        )
        if code != 0:
            if code == FOREIGN_LAYOUT_MISMATCH_CODE:
                raise ValueError(
                    f"{self.name}(): external C buffer must be C-contiguous"
                )
            if code == int(EntryCheckErrorCode.POSSIBLE_OVERLAP):
                raise ValueError(
                    f"{self.name}(): overlapping aliased buffers detected "
                    "(written buffer must not alias any other buffer)"
                )
            raise ValueError(
                f"{self.name}(): compiled C99 entry check failed "
                f"({entry_check_code_description(code)})"
            )

        lkey = tuple(layout_keys)
        if self.layout_table.lookup(lkey) is None:
            self.layout_table.store(
                lkey,
                LayoutEntry(
                    key=lkey,
                    sizes={},
                    cached_scalars={},
                    buf_spans=(),
                    direct_buffers_ok=True,
                ),
            )
        return c_args

    def _execute_bound(self, bound: Mapping[str, Any]) -> Any:
        c_args = self._validate_and_check(bound)
        self.call_count += 1
        return self._c_fn(*c_args)

    def bind(self, *args: Any, **kwargs: Any) -> BoundStageExternalCall:
        return BoundStageExternalCall(self, self._bind_args(args, kwargs))

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._execute_bound(self._bind_args(args, kwargs))


# ---------------------------------------------------------------------------
# Internal Normalized Stage Entry Descriptor
# ---------------------------------------------------------------------------


@dataclass
class _PreparedStageEntry:
    kind: str  # "lir" | "foreign" | "external_c"
    export_name: str
    # For "lir":
    lir_kernel: LIRKernel | None = None
    #: What the stage was made from, which says whether fast math is refused.
    source: Any = None
    callees: tuple[LIRKernel, ...] = ()
    user_param_names: tuple[str, ...] = ()
    term_params: dict[str, Any] | None = None
    written_names: frozenset[str] = frozenset()
    size_conditions: tuple[Any, ...] = ()
    const_values: dict[str, Any] | None = None
    size_hints: dict[str, int] | None = None
    ragged_offsets_map: dict[str, str] | None = None
    contract: Any = None
    static_inputs: frozenset[str] = frozenset()
    evidence: tuple[str, ...] = ()
    ftz_enabled: bool = False
    inner_contract_report: Any = None
    entry_check_artifact: Any = None
    bounds_checker: Any = None
    call_gate: CheckedCallGate | None = None
    # For "foreign":
    foreign_spec: ForeignFunc | None = None
    foreign_wrapper_meta: tuple[Any, ...] | None = None
    # For "external_c":
    ext_module: AOTExternalCModule | None = None
    ext_func: AOTExternalCFunc | None = None
    ext_check_fn_name: str = ""


def _prepare_lir_entry(
    export_name: str,
    source: Any,
    *,
    check_soundness: bool,
    compose_inner_contracts: bool,
) -> _PreparedStageEntry:
    """Lower a ``Kernel`` / ``Schedule`` / ``LIRSchedule`` / ``LIRKernel``."""
    from loopty.backends._lir_call_plan import _build_term_contract

    raw = (
        source.kernel
        if type(source).__name__ == "StageKernel" and hasattr(source, "kernel")
        else source
    )
    callees: tuple[LIRKernel, ...] = ()
    inner_report: Any = None
    term_obj: Any = None
    size_conditions: tuple[Any, ...] = ()
    const_values: dict[str, Any] = {}
    size_hints: dict[str, int] = {}
    ragged_offsets_map: dict[str, str] = {}
    user_param_names: tuple[str, ...] = ()
    contract: Any = None
    static_inputs: frozenset[str] = frozenset()
    written_names: frozenset[str] = frozenset()
    evidence: tuple[str, ...] = ()
    ftz_enabled: bool = False
    bounds_checker: Any = None
    ftz_enabled = bool(getattr(raw, "ftz_enabled", False))

    cls_name = type(raw).__name__
    if check_soundness:
        from loopty.verify.tolerance_claim import check_claim

        check_claim(raw)

    # Case 1: LIRKernel directly
    if isinstance(raw, LIRKernel):
        lir_knl = raw
        user_param_names = tuple(p.name for p in lir_knl.params)
        evidence = ("structural-checked",)
    # Case 2: LIRSchedule
    elif cls_name == "LIRSchedule" and isinstance(
        getattr(raw, "kernel", None), LIRKernel
    ):
        lir_knl = raw.kernel
        callees = tuple(getattr(raw, "callees", ()))
        user_param_names = tuple(p.name for p in lir_knl.params)
        evidence = tuple(getattr(raw, "evidence", ("structural-checked",)))
    # Case 3: Kernel (polyhedral or non_polyhedral=True)
    elif cls_name == "Kernel" and hasattr(raw, "fn"):
        if getattr(raw, "non_polyhedral", False):
            from loopty.ir.lir_frontend import lower_kernel_ast_to_lir

            lowered = lower_kernel_ast_to_lir(raw)
            lir_knl = lowered.kernel
            callees = lowered.callees
            const_fn = getattr(raw, "_effective_const_values", None)
            if callable(const_fn):
                const_values = dict(const_fn())
            sig = inspect.signature(raw.fn)
            user_param_names = tuple(
                nm for nm in sig.parameters if nm not in const_values
            )
            evidence = ("structural-checked",)
        else:
            from loopty.schedule import Schedule

            sched = Schedule(raw)
            return _prepare_lir_entry(
                export_name,
                sched,
                check_soundness=check_soundness,
                compose_inner_contracts=compose_inner_contracts,
            )
    # Case 4: Schedule (polyhedral or LIR-backed)
    elif cls_name == "Schedule":
        from loopty.backends._runtime_bounds import build_runtime_bounds_checker
        from loopty.backends.lir_lower import (
            _check_schedule_soundness,
            resolve_origin_schedule,
        )
        from loopty.verify.decided import basis_of

        lir_sched = getattr(raw, "_lir_schedule", None)
        if lir_sched is not None and isinstance(
            getattr(lir_sched, "kernel", None), LIRKernel
        ):
            origin_sched = resolve_origin_schedule(raw)
            if origin_sched is not None and check_soundness:
                from loopty.schedule.schedule import _SKIP_LOOPY_BUILDABLE_CTX

                _skip_tok = _SKIP_LOOPY_BUILDABLE_CTX.set(True)
                try:
                    _check_schedule_soundness(
                        origin_sched,
                        checked_by_calls=False,
                        strict_soundness=None,
                        minimum_proof=None,
                        certify=False,
                    )
                    sb_basis = basis_of(origin_sched)
                finally:
                    _SKIP_LOOPY_BUILDABLE_CTX.reset(_skip_tok)
                bounds_checker = build_runtime_bounds_checker(origin_sched, sb_basis)
            else:
                bounds_checker = None
            lir_knl = lir_sched.kernel
            callees = tuple(getattr(lir_sched, "callees", ()))
            evidence = tuple(getattr(lir_sched, "evidence", ("structural-checked",)))
            if origin_sched is not None:
                term_obj = getattr(origin_sched, "_term", None)
                if term_obj is not None:
                    from loopty.ir.size_conditions import assumed as _assumed_conds

                    orig_assumptions = tuple(
                        getattr(origin_sched, "_assumptions", ()) or ()
                    )
                    size_conditions = tuple(_assumed_conds(term_obj, orig_assumptions))
                    user_param_names = tuple(term_obj.param_names)
                else:
                    user_param_names = tuple(p.name for p in lir_knl.params)
                contract, static_inputs, written_names = _build_term_contract(
                    origin_sched,
                    static_inputs=None,
                    checking_once=None,
                    auto_check_once=False,
                )
            else:
                src_knl = getattr(raw, "_kernel", None)
                if src_knl is not None and hasattr(src_knl, "fn"):
                    const_fn = getattr(src_knl, "_effective_const_values", None)
                    if callable(const_fn):
                        const_values = dict(const_fn())
                    sig = inspect.signature(src_knl.fn)
                    user_param_names = tuple(
                        nm for nm in sig.parameters if nm not in const_values
                    )
                else:
                    user_param_names = tuple(p.name for p in lir_knl.params)
        else:
            src_knl = getattr(raw, "_source", None)
            const_fn = getattr(src_knl, "_effective_const_values", None)
            if callable(const_fn):
                const_values = dict(const_fn())
            lir_knl = lower_schedule_to_lir(
                raw,
                check_soundness=check_soundness,
                checked_by_calls=False,
            )
            bounds_checker = (
                build_runtime_bounds_checker(raw, basis_of(raw))
                if check_soundness
                else None
            )
            term_obj = getattr(raw, "_term", None) or getattr(raw, "term", None)
            raw_size_conds = tuple(getattr(raw, "_size_conditions", ()) or ())
            if term_obj is not None:
                from loopty.ir.size_conditions import assumed as _assumed_conds

                raw_assumptions = tuple(getattr(raw, "_assumptions", ()) or ())
                merged_conds = list(_assumed_conds(term_obj, raw_assumptions))
                seen_cond_texts = {c.text for c in merged_conds}
                for rc in raw_size_conds:
                    if getattr(rc, "text", None) not in seen_cond_texts:
                        merged_conds.append(rc)
                        seen_cond_texts.add(getattr(rc, "text", None))
                size_conditions = tuple(merged_conds)
                user_param_names = tuple(term_obj.param_names)
            else:
                size_conditions = raw_size_conds
                user_param_names = tuple(p.name for p in lir_knl.params)
            raw_sizes = getattr(raw, "_sizes", None)
            if raw_sizes:
                size_hints = {
                    str(k): int(v)
                    for k, v in raw_sizes.items()
                    if not isinstance(v, bool)
                }
            lowering = getattr(raw, "_lowering", None)
            if lowering is not None and getattr(lowering, "ragged", None):
                ragged_offsets_map = dict(lowering.ragged)
            elif term_obj is not None:
                lir_buf_names = {p.name for p in lir_knl.params if p.is_buffer}
                explicit_offs = dict(getattr(term_obj, "offsets", ()) or ())
                for pname, ptyp in term_obj.params:
                    if any(getattr(ptyp, "ragged", ())):
                        for ax, is_rag in zip(ptyp.axes, ptyp.ragged, strict=True):
                            if is_rag and hasattr(ax, "name"):
                                fam = ax.name
                                if (
                                    fam in explicit_offs
                                    and explicit_offs[fam] in lir_buf_names
                                ):
                                    ragged_offsets_map[pname] = explicit_offs[fam]
                                elif f"off_{fam}" in lir_buf_names:
                                    ragged_offsets_map[pname] = f"off_{fam}"
            contract, static_inputs, written_names = _build_term_contract(
                raw,
                static_inputs=None,
                checking_once=None,
                auto_check_once=False,
            )
            evidence = (
                ("ISL-decided", "0 refuted")
                if check_soundness
                else ("verified-lir",)
            )
    else:
        raise TypeError(
            f"StageBundle entry {export_name!r}: unsupported stage object "
            f"{type(source).__name__}; expected Schedule, LIRSchedule, LIRKernel, "
            "@kernel, @stage, ForeignFunc, or AOTExternalCModule"
        )

    # Optional Step-5 inner contract verification for LIR stages with callees.
    if compose_inner_contracts and callees:
        from loopty.backends.lir_target.inner_contracts import (
            compose_stage_with_contracts,
        )

        composed = compose_stage_with_contracts(
            lir_knl,
            lir_callees=callees,
            emit_host_entry_checks=False,
            always_return_status=False,
            verify=True,
        )
        lir_knl = composed.unit.kernel
        callees = composed.unit.callees
        inner_report = composed.report

    lir_knl = _rename_lir_kernel(lir_knl, export_name)
    lir_knl, callees = _prefix_callees(lir_knl, callees, export_name)

    errs = verify_lir(lir_knl)
    if errs:
        raise ValueError(
            f"StageBundle entry {export_name!r} failed verify_lir: {errs}"
        )

    if collect_foreign_calls(lir_knl, callees):
        evidence = tuple(
            lbl for lbl in evidence if lbl not in ("ISL-decided", "Lean-proved")
        ) + (FOREIGN_EVIDENCE_LABEL,)

    term_params = dict(term_obj.params) if term_obj is not None else {}
    eff_written = written_names | frozenset(
        p.name for p in lir_knl.params if p.is_buffer and not p.readonly
    )
    ec_art = build_entry_check_lir(
        lir_knl.name,
        lir_knl,
        term_params=term_params,
        written_names=eff_written,
        size_conditions=size_conditions,
        emit_trampoline=True,
        wasm_compat=False,
    )

    if ftz_enabled and "fp_relaxed" not in evidence:
        evidence = (*evidence, "fp_relaxed")

    return _PreparedStageEntry(
        kind="lir",
        export_name=export_name,
        lir_kernel=lir_knl,
        source=raw,
        callees=callees,
        user_param_names=user_param_names or tuple(p.name for p in lir_knl.params),
        term_params=term_params,
        written_names=eff_written,
        size_conditions=size_conditions,
        const_values=const_values,
        size_hints=size_hints,
        ragged_offsets_map=ragged_offsets_map,
        contract=contract,
        static_inputs=static_inputs,
        evidence=evidence,
        ftz_enabled=ftz_enabled,
        inner_contract_report=inner_report,
        entry_check_artifact=ec_art,
        bounds_checker=bounds_checker,
        call_gate=CheckedCallGate.for_compiled_kernel(
            export_name,
            size_conditions=size_conditions,
            bounds_checker=bounds_checker,
        ),
    )


def _compute_bundle_arena_plan(
    entries: Sequence[_PreparedStageEntry],
    *,
    sizes: Mapping[str, int] | None = None,
    alignment: int = 64,
) -> Any:
    """Compute a unified shared-workspace :class:`ArenaPlan` across all LIR stages."""
    import importlib

    if alignment <= 0 or (alignment & (alignment - 1)) != 0:
        raise ValueError(
            f"alignment must be a positive power of two, got {alignment}"
        )
    arena_mod = importlib.import_module("loopty.pipeline.arena")
    ArenaAllocation = arena_mod.ArenaAllocation
    ArenaPlan = arena_mod.ArenaPlan
    align_up = arena_mod.align_up

    from loopty.ir.lir import LIRBinary, LIRConst, LIRExpr, LIRVar

    size_map = dict(sizes or {})

    def _eval_dim(expr: LIRExpr) -> int:
        if isinstance(expr, LIRConst) and isinstance(expr.value, int):
            return int(expr.value)
        if isinstance(expr, LIRVar):
            if expr.name not in size_map:
                raise ValueError(
                    f"arena_plan(): concrete size required for symbolic dim "
                    f"{expr.name!r} (pass sizes={{{expr.name!r}: ...}})"
                )
            return int(size_map[expr.name])
        if isinstance(expr, LIRBinary):
            lv = _eval_dim(expr.left)
            rv = _eval_dim(expr.right)
            if expr.op == "+":
                return lv + rv
            if expr.op == "-":
                return lv - rv
            if expr.op == "*":
                return lv * rv
            if expr.op == "//":
                return lv // rv
        raise ValueError(f"arena_plan(): cannot evaluate shape dim {expr!r}")

    allocations: dict[str, Any] = {}
    naive_total = 0
    peak_bytes = 0

    for entry in entries:
        if entry.kind != "lir" or entry.lir_kernel is None:
            continue
        stage_offset = 0
        for st in entry.lir_kernel.body:
            if isinstance(st, LIRAlloc) and st.is_buffer:
                elems = 1
                shape_vals: list[int] = []
                for dim in st.shape:
                    dv = _eval_dim(dim)
                    shape_vals.append(dv)
                    elems *= max(0, dv)
                nbytes = elems * st.dtype.byte_width
                aligned_nbytes = align_up(nbytes, alignment) if nbytes > 0 else 0
                aligned = align_up(stage_offset, alignment)
                key = f"{entry.export_name}.{st.name}"
                allocations[key] = ArenaAllocation(
                    name=key,
                    offset=aligned,
                    nbytes=nbytes,
                    aligned_nbytes=aligned_nbytes,
                    first_write=0,
                    last_read=0,
                    color=len(allocations),
                    dtype=st.dtype.scalar,
                    shape=tuple(shape_vals),
                )
                naive_total += nbytes
                stage_offset = aligned + aligned_nbytes
        if stage_offset > peak_bytes:
            peak_bytes = stage_offset

    return ArenaPlan(
        allocations=allocations,
        alignment=alignment,
        naive_scratch_bytes=naive_total,
        arena_bytes=align_up(peak_bytes, alignment) if peak_bytes > 0 else 0,
    )


