# SPDX-License-Identifier: MIT
"""Declarative typed C / Fortran FFI contracts (``@loopty.foreign`` & ``ForeignFunc``).

Models external C and Fortran library routines (e.g. BLAS/LAPACK, FFTW, custom
C/Fortran shared libraries, and :class:`~loopty.backends.aot.AOTExternalCModule`
helpers) as first-class typed IR contracts with explicit read/write footprints,
memory layout (C vs Fortran contiguity), ABI conventions, thread-safety, purity,
and honest ``"external-ffi-unverified"`` evidence provenance.

Design invariants:
- Lives in L0 (``loopty.ir``): **zero** ``loopy`` imports and **zero** upward
  AST imports of ``verify``, ``schedule``, ``backends``, or ``pipeline``.
- Fail-closed contract validation at definition time.
"""

from __future__ import annotations

import importlib
import inspect
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, get_type_hints

from loopty.ir.lir.types import (
    _IDENT_RE,
    BOOL,
    C64,
    C128,
    F32,
    F64,
    I32,
    I64,
    U32,
    U64,
    LIRType,
)

__all__ = [
    "FOREIGN_EVIDENCE_LABEL",
    "ForeignABI",
    "ForeignFunc",
    "ForeignLayout",
    "ForeignParam",
    "foreign",
]

FOREIGN_EVIDENCE_LABEL: str = "external-ffi-unverified"
ForeignABI = Literal["c", "fortran"]
ForeignLayout = Literal["C", "F", "any"]

_VALID_ABIS: frozenset[str] = frozenset({"c", "fortran"})
_VALID_LAYOUTS: frozenset[str] = frozenset({"C", "F", "any"})
_SHARED_LIB_EXTS: tuple[str, ...] = (".so", ".dylib", ".dll")
_SO_VERSION_RE = re.compile(r"\.so(\.\d+)+$")


def _is_external_c_module(obj: Any) -> bool:
    """Duck-type check for ``AOTExternalCModule`` without importing backends."""
    return (
        obj is not None
        and type(obj).__name__ == "AOTExternalCModule"
        and hasattr(obj, "c_source")
        and hasattr(obj, "functions")
        and hasattr(obj, "source_sha256")
    )


def _classify_library(library: Any) -> tuple[str, str | None, str | None, Any | None]:
    """Classify ``library`` into ``(kind, link_flag, dlopen_path, ext_mod)``."""
    if library is None:
        return ("none", None, None, None)
    if _is_external_c_module(library):
        return ("external_module", None, None, library)
    if isinstance(library, Path):
        return ("dlopen", None, str(library), None)
    if isinstance(library, str):
        s = library.strip()
        if not s:
            return ("none", None, None, None)
        if s.startswith("-l"):
            return ("link_lib", s, None, None)
        if (
            "/" in s
            or s.endswith(_SHARED_LIB_EXTS)
            or bool(_SO_VERSION_RE.search(s))
        ):
            return ("dlopen", None, s, None)
        return ("link_lib", f"-l{s}", None, None)
    raise TypeError(
        "ForeignFunc.library must be None, str, Path, or AOTExternalCModule, "
        f"got {type(library).__name__}"
    )


@dataclass(frozen=True)
class ForeignParam:
    """Typed parameter specification inside a :class:`ForeignFunc` contract."""

    name: str
    dtype: LIRType
    shape: tuple[Any, ...] = ()
    is_buffer: bool = False
    is_char: bool = False
    layout: ForeignLayout = "C"
    is_read: bool = False
    is_written: bool = False
    pass_by_pointer: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _IDENT_RE.match(self.name):
            raise ValueError(f"Invalid foreign parameter name: {self.name!r}")
        if not isinstance(self.dtype, LIRType):
            object.__setattr__(self, "dtype", LIRType.from_dtype(self.dtype))
        object.__setattr__(self, "shape", tuple(self.shape))
        if self.layout not in _VALID_LAYOUTS:
            raise ValueError(
                f"Invalid layout {self.layout!r} for parameter {self.name!r}; "
                f"expected one of {sorted(_VALID_LAYOUTS)}"
            )
        if self.is_buffer and self.is_char:
            raise ValueError(
                f"Parameter {self.name!r} cannot be both a buffer and a char scalar"
            )

    @property
    def readonly(self) -> bool:
        return not self.is_written

    @property
    def c_base_type(self) -> str:
        if self.is_char:
            return "char"
        return self.dtype.c_type

    @property
    def rank(self) -> int:
        return len(self.shape)


@dataclass(frozen=True)
class ForeignFunc:
    """Immutable declarative contract for an external C or Fortran routine."""

    name: str
    symbol: str
    params: tuple[ForeignParam, ...]
    return_type: LIRType | None = None
    library: Any = None
    abi: ForeignABI = "c"
    reads: tuple[str, ...] = ()
    writes: tuple[str, ...] = ()
    in_out: tuple[str, ...] = ()
    thread_safe: bool = False
    pure: bool = False
    pure_out_buffer: bool = False
    evidence: str = FOREIGN_EVIDENCE_LABEL
    default_layout: ForeignLayout = "C"
    size_param_names: tuple[str, ...] = ()
    fn: Callable[..., Any] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _IDENT_RE.match(self.name):
            raise ValueError(f"Invalid ForeignFunc name: {self.name!r}")
        if not isinstance(self.symbol, str) or not _IDENT_RE.match(self.symbol):
            raise ValueError(f"Invalid ForeignFunc symbol: {self.symbol!r}")
        if self.abi not in _VALID_ABIS:
            raise ValueError(
                f"Invalid ForeignFunc abi {self.abi!r}; expected 'c' or 'fortran'"
            )
        if self.default_layout not in _VALID_LAYOUTS:
            raise ValueError(
                f"Invalid ForeignFunc default_layout {self.default_layout!r}; "
                f"expected one of {sorted(_VALID_LAYOUTS)}"
            )
        if self.evidence != FOREIGN_EVIDENCE_LABEL:
            raise ValueError(
                f"ForeignFunc {self.name!r} must carry honest evidence "
                f"{FOREIGN_EVIDENCE_LABEL!r}, got {self.evidence!r}"
            )
        if self.return_type is not None:
            rt = (
                self.return_type
                if isinstance(self.return_type, LIRType)
                else LIRType.from_dtype(self.return_type)
            )
            if rt.is_complex:
                raise ValueError(
                    f"ForeignFunc {self.name!r}: complex scalar return type "
                    f"{rt.scalar!r} is not supported; pass an output buffer"
                )
            object.__setattr__(self, "return_type", rt)

        params_t = tuple(self.params)
        seen_names: set[str] = set()
        param_map: dict[str, ForeignParam] = {}
        for p in params_t:
            if not isinstance(p, ForeignParam):
                raise TypeError(
                    f"ForeignFunc.params must contain ForeignParam, "
                    f"got {type(p).__name__}"
                )
            if p.name in seen_names:
                raise ValueError(
                    f"Duplicate parameter name {p.name!r} in ForeignFunc {self.name!r}"
                )
            seen_names.add(p.name)
            param_map[p.name] = p

        reads_t = tuple(str(x) for x in self.reads)
        writes_t = tuple(str(x) for x in self.writes)
        in_out_t = tuple(str(x) for x in self.in_out)

        for label, group in (
            ("reads", reads_t),
            ("writes", writes_t),
            ("in_out", in_out_t),
        ):
            for pname in group:
                if pname not in param_map:
                    raise ValueError(
                        f"ForeignFunc {self.name!r}: {label} references unknown "
                        f"parameter {pname!r}; declared params: "
                        f"{[p.name for p in params_t]}"
                    )
                if label in ("writes", "in_out") and not param_map[pname].is_buffer:
                    raise ValueError(
                        f"ForeignFunc {self.name!r}: {label} parameter {pname!r} "
                        "must be an array buffer parameter, not a scalar"
                    )

        # Purity contract checks.
        if self.pure:
            if in_out_t:
                raise ValueError(
                    f"ForeignFunc {self.name!r}: pure=True cannot be combined with "
                    f"non-empty in_out={in_out_t!r}"
                )
            if writes_t and not self.pure_out_buffer:
                raise ValueError(
                    f"ForeignFunc {self.name!r}: pure=True with non-empty "
                    f"writes={writes_t!r} is rejected unless pure_out_buffer=True "
                    "is explicitly declared"
                )

        # Normalize parameter read/write/pointer flags to match contract & ABI.
        all_read_set = set(reads_t) | set(in_out_t)
        all_write_set = set(writes_t) | set(in_out_t)
        norm_params: list[ForeignParam] = []
        for p in params_t:
            p_is_read = p.is_read or (p.name in all_read_set)
            p_is_written = p.is_written or (p.name in all_write_set)
            # In Fortran ABI, scalars are passed by pointer; in C ABI, buffers are
            # pointers and scalars are passed by value.
            p_by_ptr = True if (p.is_buffer or self.abi == "fortran") else False
            if p.is_buffer and not p_is_read and not p_is_written:
                # Undeclared buffer defaults to read-only only if explicitly listed;
                # require every buffer parameter to appear in reads/writes/in_out.
                raise ValueError(
                    f"ForeignFunc {self.name!r}: buffer parameter {p.name!r} must "
                    "appear in reads, writes, or in_out"
                )
            norm_params.append(
                ForeignParam(
                    name=p.name,
                    dtype=p.dtype,
                    shape=p.shape,
                    is_buffer=p.is_buffer,
                    is_char=p.is_char,
                    layout=p.layout,
                    is_read=p_is_read,
                    is_written=p_is_written,
                    pass_by_pointer=p_by_ptr,
                )
            )

        # Validate library specification (and external module symbol match).
        lib_kind, _link_flag, _dl_path, ext_mod = _classify_library(self.library)
        if lib_kind == "external_module":
            mod_fn_names = {f.name for f in ext_mod.functions}
            c_sym = (
                self.symbol
                if self.abi == "c" or self.symbol.endswith("_")
                else f"{self.symbol}_"
            )
            if self.symbol not in mod_fn_names and c_sym not in mod_fn_names:
                raise ValueError(
                    f"ForeignFunc {self.name!r}: symbol {self.symbol!r} not found in "
                    f"AOTExternalCModule {ext_mod.name!r}; available functions: "
                    f"{sorted(mod_fn_names)}"
                )

        object.__setattr__(self, "params", tuple(norm_params))
        object.__setattr__(self, "reads", reads_t)
        object.__setattr__(self, "writes", writes_t)
        object.__setattr__(self, "in_out", in_out_t)
        object.__setattr__(
            self, "size_param_names", tuple(str(s) for s in self.size_param_names)
        )

    @property
    def c_symbol(self) -> str:
        """Exact linker symbol (applies Fortran trailing ``_`` convention)."""
        if self.abi == "fortran" and not self.symbol.endswith("_"):
            return f"{self.symbol}_"
        return self.symbol

    @property
    def all_reads(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((*self.reads, *self.in_out)))

    @property
    def all_writes(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((*self.writes, *self.in_out)))

    @property
    def library_kind(self) -> str:
        return _classify_library(self.library)[0]

    @property
    def library_link_flag(self) -> str | None:
        return _classify_library(self.library)[1]

    @property
    def library_dlopen_path(self) -> str | None:
        return _classify_library(self.library)[2]

    @property
    def external_module(self) -> Any | None:
        return _classify_library(self.library)[3]

    @property
    def external_module_sha256(self) -> str | None:
        mod = self.external_module
        if mod is None:
            return None
        return str(mod.source_sha256)

    def param_by_name(self, name: str) -> ForeignParam:
        for p in self.params:
            if p.name == name:
                return p
        raise KeyError(f"ForeignFunc {self.name!r} has no parameter {name!r}")

    def c_abi_param_types(self) -> tuple[str, ...]:
        """Exact C99 parameter type list for the foreign ABI signature."""
        types: list[str] = []
        hidden_char_lens = 0
        for p in self.params:
            if p.is_buffer:
                qual = "const " if p.readonly else ""
                types.append(f"{qual}{p.c_base_type} *")
            elif self.abi == "fortran":
                if p.is_char:
                    types.append("const char *")
                    hidden_char_lens += 1
                else:
                    types.append(f"const {p.c_base_type} *")
            else:
                if p.is_char:
                    types.append("char")
                elif p.dtype.is_complex:
                    comp_c = p.dtype.component_type.c_type
                    types.append(comp_c)
                    types.append(comp_c)
                else:
                    types.append(p.c_base_type)
        for _ in range(hidden_char_lens):
            types.append("size_t")
        return tuple(types)

    def c_extern_declaration(self) -> str:
        """Emit an exact C99 ``extern`` prototype for this foreign symbol."""
        ret_c = "void" if self.return_type is None else self.return_type.c_type
        ptypes = self.c_abi_param_types()
        param_str = ", ".join(ptypes) if ptypes else "void"
        return f"extern {ret_c} {self.c_symbol}({param_str});"

    def to_lir_call(
        self,
        *args: Any,
        result: str | None = None,
        result_dtype: LIRType | None = None,
    ) -> Any:
        """Construct an :class:`~loopty.ir.lir.LIRForeignCall` bound to ``args``."""
        from loopty.ir.lir.nodes import LIRForeignCall

        return LIRForeignCall(
            spec=self,
            args=tuple(args),
            result=result,
            result_dtype=result_dtype,
        )

    def compile(
        self,
        *,
        openmp: bool = False,
        extra_cflags: Sequence[str] = (),
        cache: bool = True,
        opt_level: int = 3,
    ) -> Any:
        """Compile a typed C99 CallPlan wrapper for this foreign function."""
        ffi_mod = importlib.import_module("loopty.backends.foreign_ffi")
        return ffi_mod.compile_foreign_func(
            self,
            openmp=openmp,
            extra_cflags=extra_cflags,
            cache=cache,
            opt_level=opt_level,
        )

    def bind(self, *args: Any, **kwargs: Any) -> Any:
        """Compile (cached) and bind host arrays via unified ``CallPlan``."""
        return self.compile().bind(*args, **kwargs)

    def call(self, *args: Any, **kwargs: Any) -> Any:
        """Compile (cached) and execute this foreign function with full checks."""
        return self.compile()(*args, **kwargs)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.call(*args, **kwargs)


# ---------------------------------------------------------------------------
# Annotation Parsing & @loopty.foreign Decorator
# ---------------------------------------------------------------------------


def _parse_scalar_sort(ann: Any) -> tuple[LIRType, bool]:
    """Return ``(lir_type, is_char)`` for a scalar parameter annotation."""
    if ann is str or ann is bytes or ann == "char":
        return (I32, True)
    if isinstance(ann, LIRType):
        return (ann, False)
    if isinstance(ann, str):
        low = ann.strip().lower()
        if low in ("char", "str", "bytes", "c_char"):
            return (I32, True)
        return (LIRType.from_dtype(low), False)
    # ctypes scalar types
    cls_name = getattr(ann, "__name__", "")
    ctypes_map = {
        "c_double": F64,
        "c_float": F32,
        "c_int32": I32,
        "c_int": I32,
        "c_int64": I64,
        "c_uint32": U32,
        "c_uint64": U64,
        "c_bool": BOOL,
    }
    if cls_name in ctypes_map:
        return (ctypes_map[cls_name], False)
    if cls_name == "c_char":
        return (I32, True)
    # Lanky/NumPy/Python sorts
    name = getattr(ann, "name", None)
    if isinstance(name, str):
        lanky_map = {
            "Real": F64,
            "Int": I64,
            "Nat": I64,
            "Bool": BOOL,
            "Complex": C128,
            "float32": F32,
            "float64": F64,
            "int32": I32,
            "int64": I64,
            "uint32": U32,
            "uint64": U64,
            "complex64": C64,
            "complex128": C128,
        }
        if name in lanky_map:
            return (lanky_map[name], False)
    return (LIRType.from_dtype(ann), False)


def _axis_to_lir_expr(axis: Any, size_refs: list[str]) -> Any:
    """Convert an ``ArrSpec`` / ``ArrType`` axis into an ``LIRExpr``."""
    from loopty.ir.lir.nodes import LIRBinary, LIRConst, LIRVar

    # Unwrap Fin[bound]
    bound = getattr(axis, "bound", None)
    if bound is None and hasattr(axis, "size"):
        bound = axis.size
    if bound is not None:
        return _axis_to_lir_expr(bound, size_refs)

    if isinstance(axis, int) and not isinstance(axis, bool):
        return LIRConst(int(axis), I64)

    # Lanky/Pymbolic Var or Dim
    name = getattr(axis, "name", None)
    if isinstance(name, str) and _IDENT_RE.match(name):
        if name not in size_refs:
            size_refs.append(name)
        return LIRVar(name, I64)

    # Sum / Product / FloorDiv / Remainder
    children = getattr(axis, "children", None)
    if children is not None:
        cls_name = type(axis).__name__.lower()
        op = "*" if "prod" in cls_name or "mul" in cls_name else "+"
        acc = _axis_to_lir_expr(children[0], size_refs)
        for ch in children[1:]:
            acc = LIRBinary(op, acc, _axis_to_lir_expr(ch, size_refs), I64)
        return acc
    if hasattr(axis, "numerator") and hasattr(axis, "denominator"):
        cls_name = type(axis).__name__.lower()
        op = "%" if "rem" in cls_name or "mod" in cls_name else "//"
        return LIRBinary(
            op,
            _axis_to_lir_expr(axis.numerator, size_refs),
            _axis_to_lir_expr(axis.denominator, size_refs),
            I64,
        )
    raise TypeError(f"Unsupported foreign array axis expression: {axis!r}")


def _resolve_foreign_annotations(
    fn: Callable[..., Any],
    caller_locals: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve parameter and return annotations for a ``@foreign`` stub."""
    from lanky.prelude import Bool, Complex, Int, Nat, Real
    from lanky.terms import Dim

    from loopty.ir.arr import Arr, normalize_annotation
    from loopty.ir.idx import Fin

    ns: dict[str, Any] = {
        "Arr": Arr,
        "Fin": Fin,
        "Real": Real,
        "Int": Int,
        "Nat": Nat,
        "Bool": Bool,
        "Complex": Complex,
        "f32": F32,
        "f64": F64,
        "i32": I32,
        "i64": I64,
        "u32": U32,
        "u64": U64,
        "c64": C64,
        "c128": C128,
        "complex64": C64,
        "complex128": C128,
    }
    # Inject function's globals and closure vars.
    g = getattr(fn, "__globals__", None)
    if isinstance(g, Mapping):
        ns.update(g)
    if isinstance(caller_locals, Mapping):
        ns.update(caller_locals)
    freevars = getattr(getattr(fn, "__code__", None), "co_freevars", ())
    closure = getattr(fn, "__closure__", None) or ()
    for nm, cell in zip(freevars, closure, strict=False):
        try:
            ns[nm] = cell.cell_contents
        except ValueError:
            pass

    # Inject symbolic Dim placeholders for parameter names not already bound in ns
    # so `def f(m: Int, x: Arr[Fin[m], Real])` resolves cleanly under PEP 563.
    sig = inspect.signature(fn)
    for pname in sig.parameters:
        if pname not in ns:
            ns[pname] = Dim(pname)

    raw_anns = getattr(fn, "__annotations__", {}) or {}
    if not raw_anns:
        return {}

    resolved: dict[str, Any] = {}
    has_strings = any(isinstance(v, str) for v in raw_anns.values())
    if has_strings:
        try:
            hints = get_type_hints(fn, globalns=ns, localns=ns, include_extras=True)
            for k, v in hints.items():
                resolved[k] = normalize_annotation(v)
            return resolved
        except Exception:  # noqa: BLE001
            pass

    for k, v in raw_anns.items():
        if isinstance(v, str):
            val = eval(v, ns, ns)  # noqa: S307
        else:
            val = v
        resolved[k] = normalize_annotation(val)
    return resolved


def foreign(
    *,
    symbol: str,
    library: str | Path | Any | None = None,
    abi: ForeignABI = "c",
    reads: Sequence[str] = (),
    writes: Sequence[str] = (),
    in_out: Sequence[str] = (),
    thread_safe: bool = False,
    pure: bool = False,
    pure_out_buffer: bool = False,
    evidence: str = FOREIGN_EVIDENCE_LABEL,
    layout: ForeignLayout | Mapping[str, str] | None = None,
) -> Callable[[Callable[..., Any]], ForeignFunc]:
    """Declare a typed external C or Fortran library contract (``LIRForeignCall``).

    When to use / Gotchas:
        - Use instead of ad-hoc ``ctypes.CDLL`` / ``ThreadPoolExecutor`` glue
          for BLAS/LAPACK (``dgemm_``), FFTW, external ``.so`` routines, or
          :class:`~loopty.backends.aot.AOTExternalCModule` helpers.
        - Always declare exact ``reads``, ``writes``, and ``in_out`` parameter
          names and ``abi="c" | "fortran"`` (defaults layout to ``"C"`` or
          ``"F"``); compiled C99 entry checks validate shapes, contiguity, and
          aliasing before calling the symbol.
        - Set ``thread_safe=True`` to unlock OpenMP ``parallelize_disjoint``
          around calls, and ``pure=True`` to allow ``hoist_invariant``; both
          default to ``False`` (conservative).

    Example::

        @loopty.foreign(
            symbol="dgemm_",
            library="openblas",
            abi="fortran",
            reads=("a", "b"),
            in_out=("c",),
            thread_safe=True,
        )
        def dgemm(
            transa: str, transb: str, m: "i32", n: "i32", k: "i32",
            alpha: Real, a: Arr[Fin[m], Fin[k], Real, "F"], lda: "i32",
            b: Arr[Fin[k], Fin[n], Real, "F"], ldb: "i32", beta: Real,
            c: Arr[Fin[m], Fin[n], Real, "F"], ldc: "i32",
        ) -> None: ...

    Evidence:
        ``external-ffi-unverified`` (Loopty verifies the call-site contract,
        layout/aliasing checks, and effect annotations, not the foreign body).
    """
    if abi not in _VALID_ABIS:
        raise ValueError(f"Invalid @foreign abi {abi!r}; expected 'c' or 'fortran'")

    default_layout: ForeignLayout
    per_arg_layout: dict[str, ForeignLayout] = {}
    if layout is None:
        default_layout = "F" if abi == "fortran" else "C"
    elif isinstance(layout, str):
        if layout not in _VALID_LAYOUTS:
            raise ValueError(
                f"Invalid @foreign layout {layout!r}; "
                f"expected one of {sorted(_VALID_LAYOUTS)}"
            )
        default_layout = layout  # type: ignore[assignment]
    elif isinstance(layout, Mapping):
        default_layout = "F" if abi == "fortran" else "C"
        for k, v in layout.items():
            if v not in _VALID_LAYOUTS:
                raise ValueError(
                    f"Invalid @foreign layout {v!r} for parameter {k!r}; "
                    f"expected one of {sorted(_VALID_LAYOUTS)}"
                )
            per_arg_layout[str(k)] = v  # type: ignore[assignment]
    else:
        raise TypeError(
            "layout must be 'C', 'F', 'any', dict[str, str], or None; "
            f"got {type(layout).__name__}"
        )

    def decorator(fn: Callable[..., Any]) -> ForeignFunc:
        from loopty.ir.arr import ArrSpec
        from loopty.ir.term import ArrType

        sig = inspect.signature(fn)
        caller_locals: Mapping[str, Any] | None = None
        try:
            caller_locals = sys._getframe(1).f_locals
        except (AttributeError, ValueError):
            caller_locals = None
        annotations = _resolve_foreign_annotations(fn, caller_locals=caller_locals)

        reads_t = tuple(str(x) for x in reads)
        writes_t = tuple(str(x) for x in writes)
        in_out_t = tuple(str(x) for x in in_out)
        read_set = set(reads_t) | set(in_out_t)
        write_set = set(writes_t) | set(in_out_t)

        param_names = list(sig.parameters.keys())
        for lk in per_arg_layout:
            if lk not in param_names:
                raise ValueError(
                    f"@foreign({symbol!r}): layout dict references unknown "
                    f"parameter {lk!r}; declared params: {param_names}"
                )

        size_refs: list[str] = []
        foreign_params: list[ForeignParam] = []
        for pname in param_names:
            ann = annotations.get(pname)
            if ann is None:
                raise ValueError(
                    f"@foreign({symbol!r}): parameter {pname!r} must have a type "
                    "annotation"
                )
            if isinstance(ann, (ArrSpec, ArrType)):
                dt = LIRType.from_dtype(ann.dtype)
                shape = tuple(_axis_to_lir_expr(ax, size_refs) for ax in ann.axes)
                if not shape:
                    raise ValueError(
                        f"@foreign({symbol!r}): buffer parameter {pname!r} must "
                        "declare at least one axis"
                    )
                arr_order = getattr(ann, "order", None)
                if pname in per_arg_layout:
                    p_layout: ForeignLayout = per_arg_layout[pname]
                elif arr_order in _VALID_LAYOUTS:
                    p_layout = arr_order  # type: ignore[assignment]
                else:
                    p_layout = default_layout
                foreign_params.append(
                    ForeignParam(
                        name=pname,
                        dtype=dt,
                        shape=shape,
                        is_buffer=True,
                        is_char=False,
                        layout=p_layout,
                        is_read=(pname in read_set),
                        is_written=(pname in write_set),
                        pass_by_pointer=True,
                    )
                )
            else:
                if pname in per_arg_layout:
                    raise ValueError(
                        f"@foreign({symbol!r}): layout dict entry for scalar "
                        f"parameter {pname!r} is invalid"
                    )
                dt, is_char = _parse_scalar_sort(ann)
                foreign_params.append(
                    ForeignParam(
                        name=pname,
                        dtype=dt,
                        shape=(),
                        is_buffer=False,
                        is_char=is_char,
                        layout=default_layout,
                        is_read=(pname in read_set),
                        is_written=False,
                        pass_by_pointer=(abi == "fortran"),
                    )
                )

        ret_ann = annotations.get("return")
        ret_type: LIRType | None = None
        if ret_ann is not None and ret_ann is not type(None):
            if isinstance(ret_ann, (ArrSpec, ArrType)):
                raise ValueError(
                    f"@foreign({symbol!r}): foreign functions cannot return arrays; "
                    "pass an output buffer parameter instead"
                )
            ret_dt, ret_is_char = _parse_scalar_sort(ret_ann)
            if ret_is_char:
                raise ValueError(
                    f"@foreign({symbol!r}): char scalar return type is not supported"
                )
            ret_type = ret_dt

        return ForeignFunc(
            name=fn.__name__,
            symbol=symbol,
            params=tuple(foreign_params),
            return_type=ret_type,
            library=library,
            abi=abi,
            reads=reads_t,
            writes=writes_t,
            in_out=in_out_t,
            thread_safe=bool(thread_safe),
            pure=bool(pure),
            pure_out_buffer=bool(pure_out_buffer),
            evidence=evidence,
            default_layout=default_layout,
            size_param_names=tuple(size_refs),
            fn=fn,
        )

    return decorator
