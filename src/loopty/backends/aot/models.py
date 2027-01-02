# SPDX-License-Identifier: MIT
"""Spec, evidence, manifest, artifact data models, and exceptions for AOT builds."""

from __future__ import annotations

import ctypes
import hashlib
import json
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from loopty.backends.aot.runtime import AOTLibrary
    from loopty.backends.verdict.record import Verdict

_SHARED_LIB_SUFFIX: str = (
    ".dylib"
    if sys.platform == "darwin"
    else (".dll" if sys.platform == "win32" else ".so")
)
_EXE_SUFFIX: str = ".exe" if sys.platform == "win32" else ""
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_AFFINE_DIM_RE = re.compile(
    r"^\(?([A-Za-z_][A-Za-z0-9_]*)\s*([+-])\s*(\d+)(?:LL|U|ULL)?\)?$"
)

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

_NUMPY_TO_CTYPES: dict[str, Any] = {
    "float64": ctypes.c_double,
    "float32": ctypes.c_float,
    "int64": ctypes.c_int64,
    "int32": ctypes.c_int32,
    "int16": ctypes.c_int16,
    "int8": ctypes.c_int8,
    "uint64": ctypes.c_uint64,
    "uint32": ctypes.c_uint32,
    "uint16": ctypes.c_uint16,
    "uint8": ctypes.c_uint8,
    "bool": ctypes.c_bool,
}

_EXTERNAL_DTYPE_ALIASES: dict[str, str] = {
    "f32": "float32",
    "float": "float32",
    "float32": "float32",
    "f64": "float64",
    "double": "float64",
    "float64": "float64",
    "i8": "int8",
    "int8": "int8",
    "int8_t": "int8",
    "i16": "int16",
    "int16": "int16",
    "int16_t": "int16",
    "i32": "int32",
    "int": "int32",
    "int32": "int32",
    "int32_t": "int32",
    "i64": "int64",
    "int64": "int64",
    "int64_t": "int64",
    "u8": "uint8",
    "uint8": "uint8",
    "uint8_t": "uint8",
    "u16": "uint16",
    "uint16": "uint16",
    "uint16_t": "uint16",
    "u32": "uint32",
    "uint32": "uint32",
    "uint32_t": "uint32",
    "u64": "uint64",
    "uint64": "uint64",
    "uint64_t": "uint64",
    "bool": "bool",
    "bool_": "bool",
    "c64": "complex64",
    "complex64": "complex64",
    "c128": "complex128",
    "complex128": "complex128",
    "complex": "complex128",
    "void": "void",
}

_EXTERNAL_DTYPE_TO_C: dict[str, str] = {
    "float32": "float",
    "float64": "double",
    "int8": "int8_t",
    "int16": "int16_t",
    "int32": "int32_t",
    "int64": "int64_t",
    "uint8": "uint8_t",
    "uint16": "uint16_t",
    "uint32": "uint32_t",
    "uint64": "uint64_t",
    "bool": "bool",
    "complex64": "float",
    "complex128": "double",
    "void": "void",
}

_EXTERNAL_EVIDENCE_LABEL: str = "external-c-unverified"

_KNOWN_HELPER_NAMES: tuple[str, ...] = (
    "loopty_floordiv_i64",
    "loopty_floordiv_u64",
    "loopty_floordiv_f32",
    "loopty_floordiv_f64",
    "loopty_mod_i64",
    "loopty_mod_u64",
    "loopty_mod_f32",
    "loopty_mod_f64",
    "loopty_min_i64",
    "loopty_min_u64",
    "loopty_max_i64",
    "loopty_max_u64",
    "loopty_abs_i8",
    "loopty_abs_i16",
    "loopty_abs_i32",
    "loopty_abs_i64",
    "loopty_lshift_i8",
    "loopty_lshift_i16",
    "loopty_lshift_i32",
    "loopty_lshift_i64",
    "loopty_lshift_u8",
    "loopty_lshift_u16",
    "loopty_lshift_u32",
    "loopty_lshift_u64",
    "loopty_rshift_i8",
    "loopty_rshift_i16",
    "loopty_rshift_i32",
    "loopty_rshift_i64",
    "loopty_rshift_u8",
    "loopty_rshift_u16",
    "loopty_rshift_u32",
    "loopty_rshift_u64",
    "loopty_popcount_u32",
    "loopty_popcount_u64",
    "loopty_clz_u8",
    "loopty_clz_u16",
    "loopty_clz_u32",
    "loopty_clz_u64",
    "loopty_dim_to_size",
    "loopty_checked_mul_size",
    "loopty_heap_alloc",
)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class AOTError(RuntimeError):
    """Base error for Loopty AOT library/binary/WASM builds."""


class AOTVerificationError(ValueError):
    """Raised when soundness, C99 readback, or SHA-256 verification refuses a build."""


class AOTCompilationError(AOTError):
    """Raised when compiling, linking, archiving, or running an AOT output fails."""


# ---------------------------------------------------------------------------
# Spec, Evidence, Manifest, and Artifact Data Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AOTParamSpec:
    """Serializable ABI descriptor for one kernel parameter."""

    name: str
    dtype: str
    c_type: str
    numpy_dtype: str
    is_buffer: bool
    readonly: bool = False
    rank: int = 0
    shape_exprs: tuple[str, ...] = ()
    value_check_kind: str = "none"
    value_bound_expr: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "dtype": self.dtype,
            "c_type": self.c_type,
            "numpy_dtype": self.numpy_dtype,
            "is_buffer": self.is_buffer,
            "readonly": self.readonly,
            "rank": self.rank,
            "shape_exprs": list(self.shape_exprs),
        }
        if self.value_check_kind != "none":
            out["value_check_kind"] = self.value_check_kind
        if self.value_bound_expr is not None:
            out["value_bound_expr"] = self.value_bound_expr
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AOTParamSpec:
        raw_vb = data.get("value_bound_expr")
        return cls(
            name=str(data["name"]),
            dtype=str(data["dtype"]),
            c_type=str(data["c_type"]),
            numpy_dtype=str(data["numpy_dtype"]),
            is_buffer=bool(data["is_buffer"]),
            readonly=bool(data.get("readonly", False)),
            rank=int(data.get("rank", 0)),
            shape_exprs=tuple(str(s) for s in data.get("shape_exprs", ())),
            value_check_kind=str(data.get("value_check_kind", "none")),
            value_bound_expr=None if raw_vb is None else str(raw_vb),
        )


@dataclass(frozen=True)
class AOTRuntimeBoundsCheck:
    """Serializable indirect-index bounds check enforced by :class:`AOTKernelHandle`."""

    stmt_id: str
    target_array: str
    axis: int
    index_array: str
    offset: int = 0
    scale: int = 1

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "stmt_id": self.stmt_id,
            "target_array": self.target_array,
            "axis": self.axis,
            "index_array": self.index_array,
            "offset": self.offset,
        }
        if self.scale != 1:
            out["scale"] = self.scale
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AOTRuntimeBoundsCheck:
        return cls(
            stmt_id=str(data["stmt_id"]),
            target_array=str(data["target_array"]),
            axis=int(data.get("axis", 0)),
            index_array=str(data["index_array"]),
            offset=int(data.get("offset", 0)),
            scale=int(data.get("scale", 1)),
        )


@dataclass(frozen=True)
class AOTKernelSpec:
    """Input specification for one kernel bundled into an AOT build."""

    source: Any
    name: str | None = None
    strict_soundness: bool | None = None
    minimum_proof: str | None = None
    certify: bool | None = None
    verify_readback: bool | Literal["strict"] | None = None
    c_source_override: str | None = None
    description: str = ""

    def __post_init__(self) -> None:
        if self.name is not None and not _IDENT_RE.match(self.name):
            raise ValueError(f"Invalid AOT kernel export name: {self.name!r}")


@dataclass(frozen=True)
class AOTKernelEvidence:
    """Honest per-kernel soundness, certification, readback, and hash record."""

    name: str
    source_kind: str
    params: tuple[AOTParamSpec, ...]
    return_type: str | None
    c_signature: str
    c_source_sha256: str
    wat_source_sha256: str | None = None
    s2_soundness_checked: bool = True
    s2_strict: bool | None = None
    s2_undecided_count: int = 0
    s2_waived_facts: tuple[str, ...] = ()
    isl_refuted_count: int = 0
    isl_decided_facts: int = 0
    evidence_labels: tuple[str, ...] = ()
    lean_certified: bool | None = None
    lean_evidence_label: str = "not run"
    readback_verdict: str = "not run"
    readback_evidence_label: str = "not run"
    readback_reason: str = ""
    plain_c99_readback_verdict: str = "not run"
    plain_c99_readback_label: str = "not run"
    description: str = ""
    size_conditions: tuple[str, ...] = ()
    runtime_bounds_checks: tuple[AOTRuntimeBoundsCheck, ...] = ()
    requires_concrete_bounds_check: bool = False
    bounds_check_fn: str = ""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "source_kind": self.source_kind,
            "params": [p.to_dict() for p in self.params],
            "return_type": self.return_type,
            "c_signature": self.c_signature,
            "c_source_sha256": self.c_source_sha256,
            "wat_source_sha256": self.wat_source_sha256,
            "s2_soundness_checked": self.s2_soundness_checked,
            "s2_strict": self.s2_strict,
            "s2_undecided_count": self.s2_undecided_count,
            "s2_waived_facts": list(self.s2_waived_facts),
            "isl_refuted_count": self.isl_refuted_count,
            "isl_decided_facts": self.isl_decided_facts,
            "evidence_labels": list(self.evidence_labels),
            "lean_certified": self.lean_certified,
            "lean_evidence_label": self.lean_evidence_label,
            "readback_verdict": self.readback_verdict,
            "readback_evidence_label": self.readback_evidence_label,
            "readback_reason": self.readback_reason,
            "plain_c99_readback_verdict": self.plain_c99_readback_verdict,
            "plain_c99_readback_label": self.plain_c99_readback_label,
            "description": self.description,
        }
        if self.size_conditions:
            out["size_conditions"] = list(self.size_conditions)
        if self.runtime_bounds_checks:
            out["runtime_bounds_checks"] = [
                c.to_dict() for c in self.runtime_bounds_checks
            ]
        if self.requires_concrete_bounds_check:
            out["requires_concrete_bounds_check"] = True
        if self.bounds_check_fn:
            out["bounds_check_fn"] = self.bounds_check_fn
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AOTKernelEvidence:
        return cls(
            name=str(data["name"]),
            source_kind=str(data.get("source_kind", "LIRKernel")),
            params=tuple(AOTParamSpec.from_dict(p) for p in data.get("params", ())),
            return_type=(
                None if data.get("return_type") is None else str(data["return_type"])
            ),
            c_signature=str(data.get("c_signature", "")),
            c_source_sha256=str(data.get("c_source_sha256", "")),
            wat_source_sha256=(
                None
                if data.get("wat_source_sha256") is None
                else str(data["wat_source_sha256"])
            ),
            s2_soundness_checked=bool(data.get("s2_soundness_checked", True)),
            s2_strict=data.get("s2_strict"),
            s2_undecided_count=int(data.get("s2_undecided_count", 0)),
            s2_waived_facts=tuple(str(w) for w in data.get("s2_waived_facts", ())),
            isl_refuted_count=int(data.get("isl_refuted_count", 0)),
            isl_decided_facts=int(data.get("isl_decided_facts", 0)),
            evidence_labels=tuple(str(lbl) for lbl in data.get("evidence_labels", ())),
            lean_certified=data.get("lean_certified"),
            lean_evidence_label=str(data.get("lean_evidence_label", "not run")),
            readback_verdict=str(data.get("readback_verdict", "not run")),
            readback_evidence_label=str(
                data.get("readback_evidence_label", "not run")
            ),
            readback_reason=str(data.get("readback_reason", "")),
            plain_c99_readback_verdict=str(
                data.get("plain_c99_readback_verdict", "not run")
            ),
            plain_c99_readback_label=str(
                data.get("plain_c99_readback_label", "not run")
            ),
            description=str(data.get("description", "")),
            size_conditions=tuple(str(s) for s in data.get("size_conditions", ())),
            runtime_bounds_checks=tuple(
                AOTRuntimeBoundsCheck.from_dict(c)
                for c in data.get("runtime_bounds_checks", ())
            ),
            requires_concrete_bounds_check=bool(
                data.get("requires_concrete_bounds_check", False)
            ),
            bounds_check_fn=str(data.get("bounds_check_fn", "")),
        )


def _parse_external_dtype(raw: Any) -> tuple[str, bool, bool]:
    """Normalize an external C dtype into ``(canonical_dtype, is_ptr, is_const)``."""
    if hasattr(raw, "scalar") and isinstance(raw.scalar, str):
        raw_str = raw.scalar
    elif hasattr(raw, "name") and isinstance(raw.name, str):
        raw_str = raw.name
    elif isinstance(raw, type):
        raw_str = getattr(raw, "__name__", str(raw))
    elif isinstance(raw, str):
        raw_str = raw
    else:
        raise TypeError(f"Unsupported external C dtype specifier: {raw!r}")

    text = raw_str.strip()
    is_const = False
    if text.lower().startswith("const "):
        is_const = True
        text = text[6:].strip()
    is_ptr = False
    if text.endswith("*"):
        is_ptr = True
        text = text[:-1].strip()
    if text.lower().startswith("const "):
        is_const = True
        text = text[6:].strip()

    canon = _EXTERNAL_DTYPE_ALIASES.get(text.lower())
    if canon is None:
        raise ValueError(
            f"Unsupported external C dtype {raw!r}; expected one of "
            f"{sorted(_EXTERNAL_DTYPE_TO_C)}"
        )
    return canon, is_ptr, is_const


@dataclass(frozen=True)
class AOTExternalCFunc:
    """Typed C99 function descriptor inside an :class:`AOTExternalCModule`.

    Describes one exported C99 function so :func:`build_library` /
    :func:`build_binary` can emit its header prototype, record it in
    ``manifest.json`` with ``evidence="external-c-unverified"``, and expose an
    automatic typed ``ctypes`` wrapper on :class:`AOTLibrary`.
    """

    name: str
    arg_names: tuple[str, ...]
    arg_dtypes: tuple[str, ...]
    restype: str | None = None
    is_pointer: tuple[bool, ...] | None = None
    readonly: tuple[bool, ...] | None = None
    description: str = ""

    def __post_init__(self) -> None:
        if not _IDENT_RE.match(self.name):
            raise ValueError(f"Invalid external C function name: {self.name!r}")
        names = tuple(str(n) for n in self.arg_names)
        for aname in names:
            if not _IDENT_RE.match(aname):
                raise ValueError(
                    f"Invalid argument name {aname!r} in external C function "
                    f"{self.name!r}"
                )
        if len(set(names)) != len(names):
            raise ValueError(
                f"Duplicate argument names in external C function "
                f"{self.name!r}: {names!r}"
            )

        parsed = [_parse_external_dtype(d) for d in self.arg_dtypes]
        dtypes = tuple(p[0] for p in parsed)
        inferred_ptrs = tuple(p[1] for p in parsed)
        inferred_ro = tuple(p[2] for p in parsed)

        if len(names) != len(dtypes):
            raise ValueError(
                f"External C function {self.name!r}: len(arg_names)={len(names)} "
                f"!= len(arg_dtypes)={len(dtypes)}"
            )

        if self.is_pointer is None:
            ptrs = inferred_ptrs
        else:
            if isinstance(self.is_pointer, bool):
                raise TypeError(
                    "is_pointer must be a sequence of bools matching arg_names, "
                    "not bool"
                )
            ptrs = tuple(bool(x) for x in self.is_pointer)
            if len(ptrs) != len(names):
                raise ValueError(
                    f"External C function {self.name!r}: len(is_pointer)={len(ptrs)} "
                    f"!= len(arg_names)={len(names)}"
                )

        if self.readonly is None:
            ro = inferred_ro
        else:
            if isinstance(self.readonly, bool):
                raise TypeError(
                    "readonly must be a sequence of bools matching arg_names, not bool"
                )
            ro = tuple(bool(x) for x in self.readonly)
            if len(ro) != len(names):
                raise ValueError(
                    f"External C function {self.name!r}: len(readonly)={len(ro)} "
                    f"!= len(arg_names)={len(names)}"
                )

        for aname, adt, is_ptr in zip(names, dtypes, ptrs, strict=True):
            if adt == "void" and not is_ptr:
                raise ValueError(
                    f"External C function {self.name!r}: argument {aname!r} "
                    "cannot have non-pointer dtype 'void'"
                )

        norm_restype: str | None = None
        if self.restype is not None:
            r_canon, r_ptr, _r_ro = _parse_external_dtype(self.restype)
            if r_ptr:
                raise ValueError(
                    f"External C function {self.name!r}: pointer restype is "
                    "not supported"
                )
            if r_canon in ("complex64", "complex128"):
                raise ValueError(
                    f"External C function {self.name!r}: complex scalar restype "
                    f"{r_canon!r} is not supported; pass an output buffer pointer"
                )
            norm_restype = None if r_canon == "void" else r_canon

        object.__setattr__(self, "arg_names", names)
        object.__setattr__(self, "arg_dtypes", dtypes)
        object.__setattr__(self, "is_pointer", ptrs)
        object.__setattr__(self, "readonly", ro)
        object.__setattr__(self, "restype", norm_restype)

    def to_param_specs(self) -> tuple[AOTParamSpec, ...]:
        assert self.is_pointer is not None and self.readonly is not None
        out: list[AOTParamSpec] = []
        for aname, adt, is_ptr, is_ro in zip(
            self.arg_names, self.arg_dtypes, self.is_pointer, self.readonly, strict=True
        ):
            out.append(
                AOTParamSpec(
                    name=aname,
                    dtype=adt,
                    c_type=_EXTERNAL_DTYPE_TO_C[adt],
                    numpy_dtype=adt,
                    is_buffer=is_ptr,
                    readonly=is_ro,
                    rank=1 if is_ptr else 0,
                    shape_exprs=(),
                )
            )
        return tuple(out)

    def c_signature(self) -> str:
        assert self.is_pointer is not None and self.readonly is not None
        ret_c = "void" if self.restype is None else _EXTERNAL_DTYPE_TO_C[self.restype]
        sig_parts: list[str] = []
        for aname, adt, is_ptr, is_ro in zip(
            self.arg_names, self.arg_dtypes, self.is_pointer, self.readonly, strict=True
        ):
            c_ty = _EXTERNAL_DTYPE_TO_C[adt]
            if is_ptr:
                qual = "const " if is_ro else ""
                sig_parts.append(f"{qual}{c_ty} *{aname}")
            elif adt in ("complex64", "complex128"):
                sig_parts.append(f"{c_ty} {aname}_re")
                sig_parts.append(f"{c_ty} {aname}_im")
            else:
                sig_parts.append(f"{c_ty} {aname}")
        param_str = ", ".join(sig_parts) if sig_parts else "void"
        return f"{ret_c} {self.name}({param_str})"


@dataclass(frozen=True)
class AOTExternalCModule:
    """External pure-C99 helper module bundled alongside checked Loopty kernels.

    Raw external C99 helpers (e.g. Morton sort, FFT, special-function routines,
    or BLAS wrappers) are compiled and linked into the same single AOT artifact
    (``lib<name>.so`` / ``lib<name>.a`` / binary / ``.wasm.c``) sharing the
    same header, ``loopty_arena_t``, and ``loopty_aot_manifest_json()``, while
    always carrying the honest evidence label ``"external-c-unverified"`` in
    ``manifest.json`` (strictly separated from verified Loopty kernels).
    """

    name: str
    c_source: str
    functions: tuple[AOTExternalCFunc, ...]
    header_decls: str = ""
    includes: tuple[str, ...] = ()
    extra_cflags: tuple[str, ...] = ()
    link_libs: tuple[str, ...] = ()
    description: str = ""

    def __post_init__(self) -> None:
        if not _IDENT_RE.match(self.name):
            raise ValueError(f"Invalid external C module name: {self.name!r}")
        if not isinstance(self.c_source, str):
            raise TypeError(
                "AOTExternalCModule.c_source must be str, "
                f"got {type(self.c_source).__name__}"
            )
        funcs = tuple(self.functions)
        if not funcs:
            raise ValueError(
                f"AOTExternalCModule {self.name!r} requires at least one "
                "AOTExternalCFunc"
            )
        seen: set[str] = set()
        for fn in funcs:
            if not isinstance(fn, AOTExternalCFunc):
                raise TypeError(
                    f"Expected AOTExternalCFunc in module {self.name!r}, "
                    f"got {type(fn).__name__}"
                )
            if fn.name in seen:
                raise ValueError(
                    f"Duplicate function name {fn.name!r} in AOTExternalCModule "
                    f"{self.name!r}"
                )
            seen.add(fn.name)
        object.__setattr__(self, "functions", funcs)
        object.__setattr__(self, "includes", tuple(str(i) for i in self.includes))
        object.__setattr__(
            self, "extra_cflags", tuple(str(f) for f in self.extra_cflags if str(f))
        )
        object.__setattr__(
            self, "link_libs", tuple(str(lib) for lib in self.link_libs if str(lib))
        )

    @property
    def source_sha256(self) -> str:
        return _sha256_text(self.c_source)

    @property
    def evidence(self) -> str:
        return _EXTERNAL_EVIDENCE_LABEL


@dataclass(frozen=True)
class AOTExternalFuncEvidence:
    """Honest manifest record for one bundled external C99 helper function.

    Always carries ``evidence="external-c-unverified"`` and is never mixed into
    ``AOTBuildManifest.kernels`` or labelled as proved/verified/readback-checked.
    """

    name: str
    module_name: str
    params: tuple[AOTParamSpec, ...]
    return_type: str | None
    c_signature: str
    c_source_sha256: str
    evidence: str = _EXTERNAL_EVIDENCE_LABEL
    evidence_labels: tuple[str, ...] = (_EXTERNAL_EVIDENCE_LABEL,)
    description: str = ""

    def __post_init__(self) -> None:
        if self.evidence != _EXTERNAL_EVIDENCE_LABEL:
            raise ValueError(
                f"External C function {self.name!r} must have "
                f"evidence={_EXTERNAL_EVIDENCE_LABEL!r}, got {self.evidence!r}"
            )
        if self.evidence_labels != (_EXTERNAL_EVIDENCE_LABEL,):
            raise ValueError(
                f"External C function {self.name!r} must have "
                f"evidence_labels={(_EXTERNAL_EVIDENCE_LABEL,)!r}, "
                f"got {self.evidence_labels!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "module_name": self.module_name,
            "params": [p.to_dict() for p in self.params],
            "return_type": self.return_type,
            "c_signature": self.c_signature,
            "c_source_sha256": self.c_source_sha256,
            "evidence": self.evidence,
            "evidence_labels": list(self.evidence_labels),
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AOTExternalFuncEvidence:
        return cls(
            name=str(data["name"]),
            module_name=str(data.get("module_name", "")),
            params=tuple(AOTParamSpec.from_dict(p) for p in data.get("params", ())),
            return_type=(
                None if data.get("return_type") is None else str(data["return_type"])
            ),
            c_signature=str(data.get("c_signature", "")),
            c_source_sha256=str(data.get("c_source_sha256", "")),
            evidence=str(data.get("evidence", _EXTERNAL_EVIDENCE_LABEL)),
            evidence_labels=tuple(
                str(lbl)
                for lbl in data.get("evidence_labels", (_EXTERNAL_EVIDENCE_LABEL,))
            ),
            description=str(data.get("description", "")),
        )


@dataclass(frozen=True)
class AOTExternalModuleEvidence:
    """Honest manifest record for one bundled :class:`AOTExternalCModule`."""

    name: str
    c_source_sha256: str
    functions: tuple[str, ...]
    includes: tuple[str, ...] = ()
    extra_cflags: tuple[str, ...] = ()
    link_libs: tuple[str, ...] = ()
    evidence: str = _EXTERNAL_EVIDENCE_LABEL
    description: str = ""

    def __post_init__(self) -> None:
        if self.evidence != _EXTERNAL_EVIDENCE_LABEL:
            raise ValueError(
                f"External C module {self.name!r} must have "
                f"evidence={_EXTERNAL_EVIDENCE_LABEL!r}, got {self.evidence!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "c_source_sha256": self.c_source_sha256,
            "functions": list(self.functions),
            "includes": list(self.includes),
            "extra_cflags": list(self.extra_cflags),
            "link_libs": list(self.link_libs),
            "evidence": self.evidence,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AOTExternalModuleEvidence:
        return cls(
            name=str(data["name"]),
            c_source_sha256=str(data.get("c_source_sha256", "")),
            functions=tuple(str(f) for f in data.get("functions", ())),
            includes=tuple(str(i) for i in data.get("includes", ())),
            extra_cflags=tuple(str(f) for f in data.get("extra_cflags", ())),
            link_libs=tuple(str(lib) for lib in data.get("link_libs", ())),
            evidence=str(data.get("evidence", _EXTERNAL_EVIDENCE_LABEL)),
            description=str(data.get("description", "")),
        )


@dataclass(frozen=True)
class AOTBuildManifest:
    """Self-describing build manifest recording evidence, flags, and SHA-256 hashes."""

    name: str
    target: str
    kind: str
    loopty_version: str
    schema_version: str = "1.0"
    zero_loopy: bool = True
    zero_python_runtime: bool = True
    openmp: bool = False
    opt_level: int = 3
    march_native: bool = False
    arena_bytes: int | None = None
    compiler: str = ""
    compiler_version: str = ""
    compile_flags: tuple[str, ...] = ()
    wasm_binary_compiled: bool | None = None
    wasm_note: str = ""
    artifacts: Mapping[str, str] = field(default_factory=dict)
    kernels: tuple[AOTKernelEvidence, ...] = ()
    external_functions: tuple[AOTExternalFuncEvidence, ...] = ()
    external_modules: tuple[AOTExternalModuleEvidence, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "target": self.target,
            "kind": self.kind,
            "loopty_version": self.loopty_version,
            "zero_loopy": self.zero_loopy,
            "zero_python_runtime": self.zero_python_runtime,
            "openmp": self.openmp,
            "opt_level": self.opt_level,
            "march_native": self.march_native,
            "arena_bytes": self.arena_bytes,
            "compiler": self.compiler,
            "compiler_version": self.compiler_version,
            "compile_flags": list(self.compile_flags),
            "wasm_binary_compiled": self.wasm_binary_compiled,
            "wasm_note": self.wasm_note,
            "artifacts": dict(sorted(self.artifacts.items())),
            "kernels": [k.to_dict() for k in self.kernels],
            "external_functions": [ef.to_dict() for ef in self.external_functions],
            "external_modules": [em.to_dict() for em in self.external_modules],
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AOTBuildManifest:
        return cls(
            schema_version=str(data.get("schema_version", "1.0")),
            name=str(data["name"]),
            target=str(data["target"]),
            kind=str(data["kind"]),
            loopty_version=str(data.get("loopty_version", "")),
            zero_loopy=bool(data.get("zero_loopy", True)),
            zero_python_runtime=bool(data.get("zero_python_runtime", True)),
            openmp=bool(data.get("openmp", False)),
            opt_level=int(data.get("opt_level", 3)),
            march_native=bool(data.get("march_native", False)),
            arena_bytes=(
                None if data.get("arena_bytes") is None else int(data["arena_bytes"])
            ),
            compiler=str(data.get("compiler", "")),
            compiler_version=str(data.get("compiler_version", "")),
            compile_flags=tuple(str(f) for f in data.get("compile_flags", ())),
            wasm_binary_compiled=data.get("wasm_binary_compiled"),
            wasm_note=str(data.get("wasm_note", "")),
            artifacts={str(k): str(v) for k, v in data.get("artifacts", {}).items()},
            kernels=tuple(
                AOTKernelEvidence.from_dict(k) for k in data.get("kernels", ())
            ),
            external_functions=tuple(
                AOTExternalFuncEvidence.from_dict(ef)
                for ef in data.get("external_functions", ())
            ),
            external_modules=tuple(
                AOTExternalModuleEvidence.from_dict(em)
                for em in data.get("external_modules", ())
            ),
        )

    @classmethod
    def from_json(cls, text: str) -> AOTBuildManifest:
        return cls.from_dict(json.loads(text))

    def kernel_map(self) -> dict[str, AOTKernelEvidence]:
        return {k.name: k for k in self.kernels}

    def external_function_map(self) -> dict[str, AOTExternalFuncEvidence]:
        return {ef.name: ef for ef in self.external_functions}

    def verify_files(self, base_dir: str | Path) -> None:
        """Recompute SHA-256 of every listed artifact in ``base_dir``."""
        root = Path(base_dir)
        for rel_name, expected_sha in self.artifacts.items():
            file_path = root / rel_name
            if not file_path.is_file():
                raise AOTVerificationError(
                    f"AOT artifact file missing: {rel_name!r} (in {root})"
                )
            actual_sha = _sha256_file(file_path)
            if actual_sha != expected_sha:
                raise AOTVerificationError(
                    f"SHA-256 mismatch for {rel_name!r}: "
                    f"expected {expected_sha}, got {actual_sha}"
                )


@dataclass(frozen=True)
class AOTBuildArtifact:
    """Returned by :func:`build_library` and :func:`build_binary`."""

    name: str
    target: str
    kind: str
    output_dir: Path
    manifest: AOTBuildManifest
    manifest_path: Path
    header_path: Path | None = None
    source_path: Path | None = None
    shared_lib_path: Path | None = None
    static_lib_path: Path | None = None
    binary_path: Path | None = None
    wasm_path: Path | None = None
    wat_path: Path | None = None
    wasm_c_path: Path | None = None
    execution_verified: bool = False
    execution_output: str = ""
    #: What the build assumes, trusts and has checked, and the file it is in.
    verdict: Verdict | None = field(default=None, repr=False, compare=False)
    verdict_path: Path | None = None
    _runtime_bounds_checkers: Mapping[str, Any] = field(
        default_factory=dict, repr=False, compare=False
    )

    def load(self, *, verify_sha256: bool = False) -> AOTLibrary:
        """Load the built shared library via :meth:`AOTLibrary.load`."""
        if self.shared_lib_path is None:
            raise AOTError(
                f"AOTBuildArtifact {self.name!r} has no shared library to load "
                f"(target={self.target!r}, kind={self.kind!r})"
            )
        from loopty.backends.aot.runtime import AOTLibrary

        return AOTLibrary.load(
            self.shared_lib_path,
            manifest_path=self.manifest_path,
            verify_sha256=verify_sha256,
            _runtime_bounds_checkers=self._runtime_bounds_checkers or None,
        )

    def verify_integrity(self) -> None:
        """Verify SHA-256 digests of every emitted file against ``manifest``."""
        self.manifest.verify_files(self.output_dir)



def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return _sha256_bytes(text.encode("utf-8"))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

