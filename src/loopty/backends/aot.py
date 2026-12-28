# SPDX-License-Identifier: MIT
"""Ahead-of-Time (AOT) builder for self-contained ``.so``, native CLI binaries,
and WebAssembly (``.wasm`` / ``.wat``) bundles with zero ``loopy`` or Python
runtime dependencies.

Builds directly atop Loopty's zero-``loopy`` ``Schedule -> LIR -> C99 / WASM``
pipeline (:mod:`loopty.backends.lir_lower`, :mod:`loopty.ir.lir`,
:mod:`loopty.backends.lir_emitters`) while enforcing:

- **Soundness S2** (:func:`~loopty.verify.decided.check_basis`,
  ``strict_soundness`` / ``waive``),
- **ISL proof gate** (:func:`~loopty.verify.proof_gate.proof_gate`, ``0 refuted``),
- **Optional live L2 Lean certification** (``certify=True`` via
  :meth:`~loopty.schedule.Schedule.certify`), and
- **L3 zero-``loopy`` C99 readback** (``verify_readback=True`` via
  :func:`~loopty.verify.c_readback.verify_c_readback`).

Every build emits a self-contained C99 header (``<name>.h``), a single C99
translation unit (``<name>.c``) with an optional zero-``malloc`` fixed-capacity
arena helper (``loopty_arena_t``) and embedded ``loopty_aot_manifest_json()``
symbol, compiled shared/static libraries (``lib<name>.so`` / ``lib<name>.a``)
or a standalone native executable, plus a SHA-256-verified ``manifest.json``.

Design invariants:
- **Zero ``loopy`` imports** anywhere in this module (eager or lazy).
- **Zero eager ``islpy``, ``numpy``, or ``loopty.schedule`` imports** at module
  load time, preserving Loopty's strict import-layering DAG and fast startup.
- **Honest evidence labels**: never conflates ``"Lean-proved"``,
  ``"ISL-decided"``, ``"readback-checked"``, ``"numerically tested"``, and
  ``"not read back"``.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from loopty.backends.lir_emitters import (
    LIRCapabilityError,
    emit_wasm_c,
    emit_wasm_wat,
    validate_target_compatibility,
)
from loopty.backends.lir_lower import LIRScheduleSpec, lower_schedule_to_lir
from loopty.backends.protocol import WASM_CAPS
from loopty.backends.toolchain import C_FLAGS
from loopty.ir.lir import (
    AddressSpace,
    LIRBinary,
    LIRConst,
    LIRExpr,
    LIRKernel,
    LIRUnary,
    LIRVar,
    emit_c,
    verify_lir,
)

__all__ = [
    "AOTArena",
    "AOTBuildArtifact",
    "AOTBuildManifest",
    "AOTCompilationError",
    "AOTError",
    "AOTExternalCFunc",
    "AOTExternalCModule",
    "AOTExternalFuncEvidence",
    "AOTExternalFuncHandle",
    "AOTExternalModuleEvidence",
    "AOTKernelEvidence",
    "AOTKernelHandle",
    "AOTKernelSpec",
    "AOTLibrary",
    "AOTParamSpec",
    "AOTVerificationError",
    "build_binary",
    "build_library",
]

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
    "u64": "uint64",
    "u32": "uint32",
    "bool": "bool",
    "complex64": "complex64",
    "complex128": "complex128",
}

_NUMPY_TO_CTYPES: dict[str, Any] = {
    "float64": ctypes.c_double,
    "float32": ctypes.c_float,
    "int64": ctypes.c_int64,
    "int32": ctypes.c_int32,
    "uint64": ctypes.c_uint64,
    "uint32": ctypes.c_uint32,
    "bool": ctypes.c_bool,
}

_EXTERNAL_DTYPE_ALIASES: dict[str, str] = {
    "f32": "float32",
    "float": "float32",
    "float32": "float32",
    "f64": "float64",
    "double": "float64",
    "float64": "float64",
    "i32": "int32",
    "int": "int32",
    "int32": "int32",
    "int32_t": "int32",
    "i64": "int64",
    "int64": "int64",
    "int64_t": "int64",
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
    "int32": "int32_t",
    "int64": "int64_t",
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
    "loopty_mod_i64",
    "loopty_min_i64",
    "loopty_max_i64",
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dtype": self.dtype,
            "c_type": self.c_type,
            "numpy_dtype": self.numpy_dtype,
            "is_buffer": self.is_buffer,
            "readonly": self.readonly,
            "rank": self.rank,
            "shape_exprs": list(self.shape_exprs),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AOTParamSpec:
        return cls(
            name=str(data["name"]),
            dtype=str(data["dtype"]),
            c_type=str(data["c_type"]),
            numpy_dtype=str(data["numpy_dtype"]),
            is_buffer=bool(data["is_buffer"]),
            readonly=bool(data.get("readonly", False)),
            rank=int(data.get("rank", 0)),
            shape_exprs=tuple(str(s) for s in data.get("shape_exprs", ())),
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

    def to_dict(self) -> dict[str, Any]:
        return {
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

    def load(self, *, verify_sha256: bool = False) -> AOTLibrary:
        """Load the built shared library via :meth:`AOTLibrary.load`."""
        if self.shared_lib_path is None:
            raise AOTError(
                f"AOTBuildArtifact {self.name!r} has no shared library to load "
                f"(target={self.target!r}, kind={self.kind!r})"
            )
        return AOTLibrary.load(
            self.shared_lib_path,
            manifest_path=self.manifest_path,
            verify_sha256=verify_sha256,
        )

    def verify_integrity(self) -> None:
        """Verify SHA-256 digests of every emitted file against ``manifest``."""
        self.manifest.verify_files(self.output_dir)


# ---------------------------------------------------------------------------
# Internal Hashing, Spec Normalization, and Shape Expression Helpers
# ---------------------------------------------------------------------------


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


def _loopty_version() -> str:
    import loopty

    return str(getattr(loopty, "__version__", "unknown"))


def _format_shape_expr(expr: LIRExpr) -> str:
    if isinstance(expr, LIRVar):
        return expr.name
    if isinstance(expr, LIRConst):
        return str(int(expr.value)) if expr.dtype.is_int else repr(expr.value)
    if isinstance(expr, LIRUnary):
        return f"({expr.op}{_format_shape_expr(expr.operand)})"
    if isinstance(expr, LIRBinary):
        return (
            f"({_format_shape_expr(expr.left)} {expr.op} "
            f"{_format_shape_expr(expr.right)})"
        )
    return str(expr)


def _param_specs_from_lir(kernel: LIRKernel) -> tuple[AOTParamSpec, ...]:
    out: list[AOTParamSpec] = []
    for p in kernel.params:
        np_dt = _LIR_SCALAR_TO_NUMPY.get(p.dtype.scalar)
        if np_dt is None:
            raise AOTError(
                f"Unsupported LIR scalar type {p.dtype.scalar!r} on parameter "
                f"{p.name!r} of kernel {kernel.name!r}"
            )
        out.append(
            AOTParamSpec(
                name=p.name,
                dtype=p.dtype.scalar,
                c_type=p.dtype.c_type,
                numpy_dtype=np_dt,
                is_buffer=p.is_buffer,
                readonly=bool(p.readonly or p.address_space is AddressSpace.CONSTANT),
                rank=len(p.shape),
                shape_exprs=tuple(_format_shape_expr(s) for s in p.shape),
            )
        )
    return tuple(out)


def _c_signature_from_lir(kernel: LIRKernel, *, restrict: bool = True) -> str:
    ret_c = "void" if kernel.return_type is None else kernel.return_type.c_type
    sig_params: list[str] = []
    for p in kernel.params:
        if p.is_buffer:
            qual = (
                "const "
                if (p.readonly or p.address_space is AddressSpace.CONSTANT)
                else ""
            )
            r_qual = "__restrict__ " if restrict else ""
            sig_params.append(f"{qual}{p.dtype.c_type} *{r_qual}{p.name}")
        elif p.dtype.is_complex:
            comp_c = p.dtype.component_type.c_type
            sig_params.append(f"{comp_c} {p.name}_re")
            sig_params.append(f"{comp_c} {p.name}_im")
        else:
            sig_params.append(f"{p.dtype.c_type} {p.name}")
    param_str = ", ".join(sig_params) if sig_params else "void"
    return f"{ret_c} {kernel.name}({param_str})"


def _normalize_kernel_specs(
    kernels: Any, *, allow_empty: bool = False
) -> tuple[AOTKernelSpec, ...]:
    if kernels is None:
        specs: list[AOTKernelSpec] = []
    elif isinstance(kernels, AOTKernelSpec):
        specs = [kernels]
    elif isinstance(kernels, Mapping):
        specs = []
        for export_name, item in kernels.items():
            if isinstance(item, AOTKernelSpec):
                specs.append(
                    AOTKernelSpec(
                        source=item.source,
                        name=item.name or str(export_name),
                        strict_soundness=item.strict_soundness,
                        minimum_proof=item.minimum_proof,
                        certify=item.certify,
                        verify_readback=item.verify_readback,
                        c_source_override=item.c_source_override,
                        description=item.description,
                    )
                )
            else:
                specs.append(AOTKernelSpec(source=item, name=str(export_name)))
    elif isinstance(kernels, Sequence) and not isinstance(kernels, str | bytes):
        specs = [
            item if isinstance(item, AOTKernelSpec) else AOTKernelSpec(source=item)
            for item in kernels
        ]
    else:
        specs = [AOTKernelSpec(source=kernels)]

    if not specs and not allow_empty:
        raise ValueError("AOT build requires at least one kernel")
    return tuple(specs)


def _normalize_external_modules(
    external_modules: Sequence[AOTExternalCModule] | AOTExternalCModule,
) -> tuple[AOTExternalCModule, ...]:
    if isinstance(external_modules, AOTExternalCModule):
        mods = (external_modules,)
    else:
        mods = tuple(external_modules)
    seen_mods: set[str] = set()
    for mod in mods:
        if not isinstance(mod, AOTExternalCModule):
            raise TypeError(
                "external_modules entries must be AOTExternalCModule, "
                f"got {type(mod).__name__}"
            )
        if mod.name in seen_mods:
            raise ValueError(f"Duplicate AOTExternalCModule name {mod.name!r}")
        seen_mods.add(mod.name)
    return mods


def _format_c_include(inc: str) -> str:
    s = inc.strip()
    if s.startswith("#include"):
        return s
    if (s.startswith("<") and s.endswith(">")) or (
        s.startswith('"') and s.endswith('"')
    ):
        return f"#include {s}"
    return f"#include <{s}>"


def _normalize_link_lib(lib: str) -> str:
    s = lib.strip()
    if s.startswith("-") or "/" in s or s.endswith((".a", ".so", ".dylib", ".lib")):
        return s
    return f"-l{s}"


def _build_external_evidence(
    ext_modules: Sequence[AOTExternalCModule],
    seen_symbol_names: set[str],
) -> tuple[tuple[AOTExternalFuncEvidence, ...], tuple[AOTExternalModuleEvidence, ...]]:
    func_records: list[AOTExternalFuncEvidence] = []
    mod_records: list[AOTExternalModuleEvidence] = []
    for mod in ext_modules:
        mod_sha = mod.source_sha256
        mod_fn_names: list[str] = []
        for fn in mod.functions:
            if fn.name in seen_symbol_names:
                raise ValueError(
                    f"Duplicate exported symbol name {fn.name!r} across AOT kernels "
                    f"and external C module {mod.name!r}"
                )
            seen_symbol_names.add(fn.name)
            mod_fn_names.append(fn.name)
            func_records.append(
                AOTExternalFuncEvidence(
                    name=fn.name,
                    module_name=mod.name,
                    params=fn.to_param_specs(),
                    return_type=fn.restype,
                    c_signature=fn.c_signature(),
                    c_source_sha256=mod_sha,
                    evidence=_EXTERNAL_EVIDENCE_LABEL,
                    evidence_labels=(_EXTERNAL_EVIDENCE_LABEL,),
                    description=fn.description,
                )
            )
        mod_records.append(
            AOTExternalModuleEvidence(
                name=mod.name,
                c_source_sha256=mod_sha,
                functions=tuple(mod_fn_names),
                includes=mod.includes,
                extra_cflags=mod.extra_cflags,
                link_libs=mod.link_libs,
                evidence=_EXTERNAL_EVIDENCE_LABEL,
                description=mod.description,
            )
        )
    return tuple(func_records), tuple(mod_records)


def _rename_lir_kernel(kernel: LIRKernel, new_name: str) -> LIRKernel:
    if kernel.name == new_name:
        return kernel
    if not _IDENT_RE.match(new_name):
        raise ValueError(f"Invalid C/WASM kernel identifier: {new_name!r}")
    return LIRKernel(
        name=new_name,
        params=kernel.params,
        body=kernel.body,
        return_type=kernel.return_type,
    )


def _source_kind(source: Any) -> str:
    if isinstance(source, LIRKernel):
        return "LIRKernel"
    if isinstance(source, LIRScheduleSpec):
        return "LIRScheduleSpec"
    cls_name = type(source).__name__
    if cls_name == "Schedule":
        return "Schedule"
    if cls_name == "Term":
        return "Term"
    if hasattr(source, "term"):
        return "Kernel"
    return cls_name


# ---------------------------------------------------------------------------
# Soundness, L2 Lean Certification, and L3 Zero-Loopy C99 Readback Pipeline
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _PreparedKernel:
    lir: LIRKernel
    c_source: str
    plain_c_source: str
    wasm_c_source: str | None
    wat_source: str | None
    evidence: AOTKernelEvidence


def _collect_soundness_metrics(
    source: Any,
    *,
    strict_soundness: bool | None,
) -> tuple[bool, int, tuple[str, ...], int, int]:
    """Return ``(checked, undecided, waived_ids, isl_decided, isl_refuted)``."""
    if isinstance(source, LIRKernel):
        return False, 0, (), 0, 0

    from loopty.schedule.schedule import _SKIP_LOOPY_BUILDABLE_CTX
    from loopty.verify.decided import basis_of

    _skip_tok = _SKIP_LOOPY_BUILDABLE_CTX.set(True)
    try:
        basis = basis_of(source, checked_by_calls=False)
        undecided_cnt = len(basis.open)
        waived_ids = tuple(fact.id for fact, _reason in basis.waived)

        decided_cnt = 0
        refuted_cnt = 0
        facts_fn = getattr(source, "facts", None)
        if callable(facts_fn):
            for fact in facts_fn():
                status = getattr(fact, "status", None)
                status_val = getattr(status, "value", str(status)).lower()
                if status_val == "proved":
                    decided_cnt += 1
                elif status_val == "refuted":
                    refuted_cnt += 1
        else:
            from loopty.ir.term import Term
            from loopty.verify.decided import Outcome, known_facts

            term = (
                source if isinstance(source, Term) else getattr(source, "term", None)
            )
            if isinstance(term, Term):
                assumed = tuple(getattr(source, "_assumptions", ()) or ())
                for df in known_facts(term, assumed):
                    if df.outcome is Outcome.PROVED:
                        decided_cnt += 1
                    elif df.outcome is Outcome.REFUTED:
                        refuted_cnt += 1
    finally:
        _SKIP_LOOPY_BUILDABLE_CTX.reset(_skip_tok)

    return True, undecided_cnt, waived_ids, decided_cnt, refuted_cnt


def _prepare_kernel(
    spec: AOTKernelSpec,
    *,
    target: str,
    openmp: bool,
    simd: bool,
    unroll_pragmas: bool,
    restrict: bool,
    simd128: bool,
    default_verify_readback: bool | Literal["strict"],
    default_certify: bool,
    default_strict_soundness: bool | None,
    default_minimum_proof: str | None,
) -> _PreparedKernel:
    eff_strict = (
        spec.strict_soundness
        if spec.strict_soundness is not None
        else default_strict_soundness
    )
    eff_min_proof = (
        spec.minimum_proof if spec.minimum_proof is not None else default_minimum_proof
    )
    eff_certify = spec.certify if spec.certify is not None else default_certify
    eff_readback = (
        spec.verify_readback
        if spec.verify_readback is not None
        else default_verify_readback
    )

    # Unwrap LIRSchedule or LIR-backed Schedule so AOT bundles kernel + callees
    # without touching Schedule.kernel (which lazily initializes loopy).
    src_obj = spec.source
    if getattr(src_obj, "_lir_schedule", None) is not None:
        src_obj = src_obj._lir_schedule
    callees: tuple[LIRKernel, ...] = ()
    if type(src_obj).__name__ == "LIRSchedule" and isinstance(
        src_obj.kernel, LIRKernel
    ):
        callees = tuple(getattr(src_obj, "callees", ()))
        src_for_lower: Any = src_obj.kernel
    else:
        src_for_lower = src_obj

    # 1. Soundness-gated zero-loopy lowering (S2 check_basis + ISL proof_gate +
    #    optional L2 Lean Schedule.certify() + verify_lir).
    lir_kernel = lower_schedule_to_lir(
        src_for_lower,
        check_soundness=True,
        checked_by_calls=False,
        strict_soundness=eff_strict,
        minimum_proof=eff_min_proof,
        certify=eff_certify,
    )
    if spec.name is not None:
        lir_kernel = _rename_lir_kernel(lir_kernel, spec.name)
        errs = verify_lir(lir_kernel)
        if errs:
            raise AOTVerificationError(
                f"Renamed LIR kernel {lir_kernel.name!r} failed verify_lir: {errs}"
            )

    (
        s2_checked,
        s2_undecided_cnt,
        s2_waived,
        isl_decided_cnt,
        isl_refuted_cnt,
    ) = _collect_soundness_metrics(src_for_lower, strict_soundness=eff_strict)

    if isl_refuted_cnt != 0:
        raise AOTVerificationError(
            f"Kernel {lir_kernel.name!r} has {isl_refuted_cnt} refuted fact(s)"
        )

    # 2. Emit target source code (zero loopy).
    plain_c_source = emit_c(
        lir_kernel,
        openmp=False,
        simd=False,
        unroll_pragmas=False,
        restrict=restrict,
        callees=callees,
        emit_callee_defs=bool(callees),
    )
    if spec.c_source_override is not None:
        emitted_c = spec.c_source_override
    else:
        emitted_c = emit_c(
            lir_kernel,
            openmp=openmp,
            simd=simd,
            unroll_pragmas=unroll_pragmas,
            restrict=restrict,
            callees=callees,
            emit_callee_defs=bool(callees),
        )

    wasm_c_source: str | None = None
    wat_source: str | None = None
    if target == "wasm":
        incompat = validate_target_compatibility(lir_kernel, WASM_CAPS)
        if incompat:
            raise LIRCapabilityError(lir_kernel.name, "wasm", incompat)
        wasm_c_source = (
            spec.c_source_override
            if spec.c_source_override is not None
            else emit_wasm_c(lir_kernel, simd128=simd128)
        )
        try:
            wat_source = emit_wasm_wat(lir_kernel)
        except LIRCapabilityError:
            wat_source = None

    # 3. Proof L3 zero-loopy C99 readback verification.
    readback_verdict = "not run"
    readback_label = "not run"
    readback_reason = ""
    plain_rb_verdict = "not run"
    plain_rb_label = "not run"

    if eff_readback:
        from loopty.verify.c_readback import verify_c_readback

        rb_orig_term = getattr(src_for_lower, "_term", None)
        rb_schedule = src_for_lower if rb_orig_term is not None else None

        if target == "c":
            report = verify_c_readback(
                lir_kernel,
                code=emitted_c,
                original_term=rb_orig_term,
                schedule=rb_schedule,
            )
            if report.verdict == "refused":
                raise AOTVerificationError(
                    f"Proof L3 C99 readback refused kernel {lir_kernel.name!r}: "
                    f"{report.reason}"
                )
            readback_verdict = report.verdict
            readback_label = report.evidence_label
            readback_reason = report.reason
            if report.verdict == "accepted":
                plain_rb_verdict = "accepted"
                plain_rb_label = "readback-checked"
            else:
                # Pragma-annotated OpenMP/SIMD/unroll C99 is honestly marked
                # "not read back", while we still readback-verify the pragma-free
                # sequential C99 lowering so structural/semantic bugs cannot slip.
                if eff_readback == "strict":
                    raise AOTVerificationError(
                        f"Strict Proof L3 C99 readback refused non-plain C99 for "
                        f"kernel {lir_kernel.name!r}: {report.reason}"
                    )
                if spec.c_source_override is None:
                    plain_report = verify_c_readback(
                        lir_kernel,
                        code=plain_c_source,
                        original_term=rb_orig_term,
                        schedule=rb_schedule,
                    )
                    if plain_report.verdict == "refused":
                        raise AOTVerificationError(
                            f"Proof L3 plain-C99 readback refused kernel "
                            f"{lir_kernel.name!r}: {plain_report.reason}"
                        )
                    plain_rb_verdict = plain_report.verdict
                    plain_rb_label = plain_report.evidence_label
        else:
            # Target is WASM: verify the plain-C99 LIR projection honestly while
            # recording that WASM output itself is not directly C99-readback-parsed.
            plain_report = verify_c_readback(
                lir_kernel,
                code=plain_c_source,
                original_term=rb_orig_term,
                schedule=rb_schedule,
            )
            if plain_report.verdict == "refused":
                raise AOTVerificationError(
                    f"Proof L3 plain-C99 readback refused kernel "
                    f"{lir_kernel.name!r}: {plain_report.reason}"
                )
            plain_rb_verdict = plain_report.verdict
            plain_rb_label = plain_report.evidence_label
            readback_verdict = "not read back"
            readback_label = "not read back"
            readback_reason = (
                "target is 'wasm'; plain C99 projection checked separately"
            )
            if eff_readback == "strict":
                raise AOTVerificationError(
                    f"Strict C99 readback is not available for target='wasm' "
                    f"on kernel {lir_kernel.name!r}"
                )

    # 4. Assemble strictly honest evidence labels.
    labels: list[str] = []
    if eff_certify:
        labels.append("Lean-proved")
    if s2_checked and isl_refuted_cnt == 0:
        labels.append("ISL-decided")
        labels.append("0 refuted")
    if readback_label == "readback-checked":
        labels.append("readback-checked")

    primary_src = wasm_c_source if target == "wasm" and wasm_c_source else emitted_c
    evidence = AOTKernelEvidence(
        name=lir_kernel.name,
        source_kind=_source_kind(spec.source),
        params=_param_specs_from_lir(lir_kernel),
        return_type=(
            None if lir_kernel.return_type is None else lir_kernel.return_type.scalar
        ),
        c_signature=_c_signature_from_lir(lir_kernel, restrict=restrict),
        c_source_sha256=_sha256_text(primary_src),
        wat_source_sha256=(
            None if wat_source is None else _sha256_text(wat_source)
        ),
        s2_soundness_checked=s2_checked,
        s2_strict=eff_strict,
        s2_undecided_count=s2_undecided_cnt,
        s2_waived_facts=s2_waived,
        isl_refuted_count=isl_refuted_cnt,
        isl_decided_facts=isl_decided_cnt,
        evidence_labels=tuple(labels),
        lean_certified=True if eff_certify else None,
        lean_evidence_label="Lean-proved" if eff_certify else "not run",
        readback_verdict=readback_verdict,
        readback_evidence_label=readback_label,
        readback_reason=readback_reason,
        plain_c99_readback_verdict=plain_rb_verdict,
        plain_c99_readback_label=plain_rb_label,
        description=spec.description,
    )
    return _PreparedKernel(
        lir=lir_kernel,
        c_source=emitted_c,
        plain_c_source=plain_c_source,
        wasm_c_source=wasm_c_source,
        wat_source=wat_source,
        evidence=evidence,
    )


# ---------------------------------------------------------------------------
# C99 Header, Zero-Malloc Arena, Embedded Manifest, and Multi-Kernel Merging
# ---------------------------------------------------------------------------


def _extract_c_helpers_and_body(
    c_source: str,
) -> tuple[dict[str, str], str]:
    """Split a single-kernel emitted C99 unit into deduplicatable helpers and body."""
    lines = c_source.splitlines()
    helpers: dict[str, str] = {}
    body_lines: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        stripped = lines[i].strip()
        if stripped.startswith("#include ") or stripped.startswith(
            "/* Generated by loopty."
        ):
            i += 1
            continue
        if stripped == "#if defined(__wasm_simd128__)":
            # Skip single-kernel wasm_simd128 include block (re-emitted once at top).
            if (
                i + 2 < n
                and lines[i + 1].strip() == "#include <wasm_simd128.h>"
                and lines[i + 2].strip() == "#endif"
            ):
                i += 3
                continue
        matched_helper: str | None = None
        if stripped.startswith("static inline "):
            for hname in _KNOWN_HELPER_NAMES:
                if f"{hname}(" in stripped:
                    matched_helper = hname
                    break
        if matched_helper is not None:
            block = [lines[i]]
            depth = lines[i].count("{") - lines[i].count("}")
            i += 1
            while i < n and depth > 0:
                block.append(lines[i])
                depth += lines[i].count("{") - lines[i].count("}")
                i += 1
            helpers[matched_helper] = "\n".join(block)
            continue
        body_lines.append(lines[i])
        i += 1
    body_text = "\n".join(body_lines).strip()
    return helpers, body_text


def _c_string_chunks(text: str, chunk_size: int = 1024) -> str:
    """Encode ``text`` as ISO C99 concatenated string literals (portable <= 4095)."""
    escaped_chars: list[str] = []
    for ch in text:
        if ch == "\\":
            escaped_chars.append("\\\\")
        elif ch == '"':
            escaped_chars.append('\\"')
        elif ch == "\n":
            escaped_chars.append("\\n")
        elif ch == "\r":
            escaped_chars.append("\\r")
        elif ch == "\t":
            escaped_chars.append("\\t")
        elif 32 <= ord(ch) < 127:
            escaped_chars.append(ch)
        else:
            escaped_chars.append(f"\\x{ord(ch):02x}")
    full = "".join(escaped_chars)
    if not full:
        return '""'
    parts: list[str] = []
    idx = 0
    while idx < len(full):
        end = min(idx + chunk_size, len(full))
        # Do not split in the middle of an escape sequence.
        while end > idx and full[end - 1] == "\\":
            end -= 1
        if end == idx:
            end = min(idx + chunk_size, len(full))
        parts.append(f'    "{full[idx:end]}"')
        idx = end
    return "\n".join(parts)


def _emit_arena_header(arena_bytes: int | None) -> str:
    cap = 0 if arena_bytes is None else int(arena_bytes)
    lines = [
        "/* Compact zero-malloc fixed-capacity arena workspace helper. */",
        f"#define LOOPTY_AOT_ARENA_BYTES {cap}ULL",
        "",
        "typedef struct loopty_arena_s {",
        "    uint8_t *base;",
        "    size_t capacity;",
        "    size_t offset;",
        "    size_t peak;",
        "} loopty_arena_t;",
        "",
        "void loopty_arena_init(loopty_arena_t *arena, void *backing_buffer, "
        "size_t capacity_bytes);",
        "void *loopty_arena_alloc(loopty_arena_t *arena, size_t bytes, "
        "size_t alignment);",
        "void loopty_arena_reset(loopty_arena_t *arena);",
        "size_t loopty_arena_used(const loopty_arena_t *arena);",
        "size_t loopty_arena_remaining(const loopty_arena_t *arena);",
        "size_t loopty_arena_peak(const loopty_arena_t *arena);",
    ]
    if cap > 0:
        lines.append("void loopty_arena_init_static(loopty_arena_t *arena);")
    return "\n".join(lines)


def _emit_arena_impl(arena_bytes: int | None) -> str:
    cap = 0 if arena_bytes is None else int(arena_bytes)
    lines = [
        "/* Zero-malloc fixed-capacity arena workspace implementation. */",
        "void loopty_arena_init(loopty_arena_t *arena, void *backing_buffer, "
        "size_t capacity_bytes) {",
        "    if (arena == NULL) return;",
        "    arena->base = (uint8_t *)backing_buffer;",
        "    arena->capacity = (backing_buffer != NULL) ? capacity_bytes : 0U;",
        "    arena->offset = 0U;",
        "    arena->peak = 0U;",
        "}",
        "",
        "void *loopty_arena_alloc(loopty_arena_t *arena, size_t bytes, "
        "size_t alignment) {",
        "    if (arena == NULL || arena->base == NULL) return NULL;",
        "    size_t align = (alignment == 0U) ? 16U : alignment;",
        "    if ((align & (align - 1U)) != 0U) return NULL;",
        "    size_t rem = arena->offset & (align - 1U);",
        "    size_t pad = (rem == 0U) ? 0U : (align - rem);",
        "    if (pad > arena->capacity - arena->offset) return NULL;",
        "    size_t aligned_off = arena->offset + pad;",
        "    if (bytes > arena->capacity - aligned_off) return NULL;",
        "    void *ptr = (void *)(arena->base + aligned_off);",
        "    arena->offset = aligned_off + bytes;",
        "    if (arena->offset > arena->peak) arena->peak = arena->offset;",
        "    return ptr;",
        "}",
        "",
        "void loopty_arena_reset(loopty_arena_t *arena) {",
        "    if (arena == NULL) return;",
        "    arena->offset = 0U;",
        "}",
        "",
        "size_t loopty_arena_used(const loopty_arena_t *arena) {",
        "    return (arena != NULL) ? arena->offset : 0U;",
        "}",
        "",
        "size_t loopty_arena_remaining(const loopty_arena_t *arena) {",
        "    return (arena != NULL && arena->offset <= arena->capacity) "
        "? (arena->capacity - arena->offset) : 0U;",
        "}",
        "",
        "size_t loopty_arena_peak(const loopty_arena_t *arena) {",
        "    return (arena != NULL) ? arena->peak : 0U;",
        "}",
    ]
    if cap > 0:
        lines.extend(
            [
                "",
                f"static uint8_t loopty_aot_static_arena[{cap}ULL];",
                "",
                "void loopty_arena_init_static(loopty_arena_t *arena) {",
                f"    loopty_arena_init(arena, loopty_aot_static_arena, "
                f"(size_t){cap}ULL);",
                "}",
            ]
        )
    return "\n".join(lines)


def _emit_bundle_header(
    name: str,
    prepared: Sequence[_PreparedKernel],
    *,
    arena_bytes: int | None,
    include_manifest_symbol: bool,
    external_modules: Sequence[AOTExternalCModule] = (),
) -> str:
    guard = f"LOOPTY_AOT_{re.sub(r'[^A-Za-z0-9_]', '_', name).upper()}_H"
    lines: list[str] = [
        f"/* Self-contained C99 header generated by loopty.backends.aot ({name}) */",
        "/* Zero Python, zero loopy, zero islpy, zero OpenCL runtime dependencies. */",
        f"#ifndef {guard}",
        f"#define {guard}",
        "",
        "#include <stdbool.h>",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "",
        "#ifdef __cplusplus",
        'extern "C" {',
        "#endif",
        "",
        _emit_arena_header(arena_bytes),
        "",
    ]
    if include_manifest_symbol:
        lines.extend(
            [
                "/* Embedded build & verification manifest (JSON UTF-8). */",
                "const char *loopty_aot_manifest_json(void);",
                "",
            ]
        )
    if external_modules:
        lines.append(
            "/* External C99 helper declarations (evidence: external-c-unverified). */"
        )
        for mod in external_modules:
            lines.append(
                f"/* External module: {mod.name} [external-c-unverified] "
                f"sha256={mod.source_sha256[:16]} */"
            )
            if mod.header_decls.strip():
                lines.append(mod.header_decls.strip())
            for fn in mod.functions:
                lines.append(f"{fn.c_signature()};")
        lines.append("")
    if prepared:
        lines.append("/* Checked kernel entrypoints. */")
        for item in prepared:
            labels = ", ".join(item.evidence.evidence_labels) or "verified-lir"
            lines.append(
                f"/* {item.evidence.name}: [{labels}] "
                f"sha256={item.evidence.c_source_sha256[:16]} */"
            )
            lines.append(f"{item.evidence.c_signature};")
    lines.extend(
        [
            "",
            "#ifdef __cplusplus",
            "}",
            "#endif",
            "",
            f"#endif /* {guard} */",
            "",
        ]
    )
    return "\n".join(lines)


def _emit_external_module_c_unit(
    header_filename: str,
    mod: AOTExternalCModule,
) -> str:
    """Emit a standalone C99 translation unit for one :class:`AOTExternalCModule`."""
    lines: list[str] = [
        f"/* External C99 module bundled by loopty.backends.aot ({mod.name}) */",
        f"/* Evidence: {_EXTERNAL_EVIDENCE_LABEL} sha256={mod.source_sha256} */",
        f'#include "{header_filename}"',
        "",
        "#include <limits.h>",
        "#include <math.h>",
        "#include <stdbool.h>",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "#include <stdlib.h>",
    ]
    for inc in mod.includes:
        lines.append(_format_c_include(inc))
    lines.append("")
    lines.append(mod.c_source.strip())
    lines.append("")
    return "\n".join(lines)


def _emit_bundle_c_source(
    name: str,
    header_filename: str,
    prepared: Sequence[_PreparedKernel],
    *,
    arena_bytes: int | None,
    embedded_manifest_json: str | None,
    inline_external_modules: Sequence[AOTExternalCModule] = (),
) -> str:
    all_helpers: dict[str, str] = {}
    kernel_bodies: list[tuple[_PreparedKernel, str]] = []
    for item in prepared:
        helpers, body = _extract_c_helpers_and_body(item.c_source)
        all_helpers.update(helpers)
        kernel_bodies.append((item, body))

    extra_includes: list[str] = []
    seen_inc: set[str] = {
        "#include <limits.h>",
        "#include <math.h>",
        "#include <stdbool.h>",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "#include <stdlib.h>",
    }
    for mod in inline_external_modules:
        for inc in mod.includes:
            fmt = _format_c_include(inc)
            if fmt not in seen_inc:
                seen_inc.add(fmt)
                extra_includes.append(fmt)

    lines: list[str] = [
        f"/* Self-contained C99 bundle generated by loopty.backends.aot ({name}) */",
        "/* Zero Python, zero loopy, zero islpy, zero OpenCL runtime dependencies. */",
        f'#include "{header_filename}"',
        "",
        "#include <limits.h>",
        "#include <math.h>",
        "#include <stdbool.h>",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "#include <stdlib.h>",
        *extra_includes,
        "",
        _emit_arena_impl(arena_bytes),
        "",
    ]

    if embedded_manifest_json is not None:
        chunks = _c_string_chunks(embedded_manifest_json)
        lines.extend(
            [
                "static const char loopty_aot_manifest_data[] =",
                f"{chunks};",
                "",
                "const char *loopty_aot_manifest_json(void) {",
                "    return loopty_aot_manifest_data;",
                "}",
                "",
            ]
        )

    for hname in _KNOWN_HELPER_NAMES:
        if hname in all_helpers:
            lines.append(all_helpers[hname])
            lines.append("")

    for mod in inline_external_modules:
        lines.append(
            f"/* === External C99 Module: {mod.name} "
            f"[{_EXTERNAL_EVIDENCE_LABEL}] sha256={mod.source_sha256[:16]} === */"
        )
        lines.append(mod.c_source.strip())
        lines.append("")

    for item, body in kernel_bodies:
        labels = ", ".join(item.evidence.evidence_labels) or "verified-lir"
        lines.append(
            f"/* --- Kernel: {item.evidence.name} "
            f"[{labels}] sha256={item.evidence.c_source_sha256[:16]} --- */"
        )
        lines.append(body)
        lines.append("")

    return "\n".join(lines)


def _emit_bundle_wasm_c(
    name: str,
    prepared: Sequence[_PreparedKernel],
    *,
    arena_bytes: int | None,
    external_modules: Sequence[AOTExternalCModule] = (),
) -> str:
    all_helpers: dict[str, str] = {}
    kernel_bodies: list[tuple[_PreparedKernel, str]] = []
    uses_simd128 = False
    for item in prepared:
        assert item.wasm_c_source is not None
        if "wasm_simd128.h" in item.wasm_c_source:
            uses_simd128 = True
        helpers, body = _extract_c_helpers_and_body(item.wasm_c_source)
        all_helpers.update(helpers)
        kernel_bodies.append((item, body))

    extra_includes: list[str] = []
    seen_inc: set[str] = {
        "#include <stdbool.h>",
        "#include <stddef.h>",
        "#include <stdint.h>",
    }
    for mod in external_modules:
        for inc in mod.includes:
            fmt = _format_c_include(inc)
            if fmt not in seen_inc:
                seen_inc.add(fmt)
                extra_includes.append(fmt)

    lines: list[str] = [
        f"/* Self-contained freestanding WASM C99 bundle ({name}) */",
        "/* Zero libc, zero Python, zero loopy runtime dependencies. */",
        "#include <stdbool.h>",
        "#include <stddef.h>",
        "#include <stdint.h>",
        *extra_includes,
    ]
    if uses_simd128:
        lines.extend(
            [
                "#if defined(__wasm_simd128__)",
                "#include <wasm_simd128.h>",
                "#endif",
            ]
        )
    lines.append("")

    if arena_bytes is not None and arena_bytes > 0:
        cap = int(arena_bytes)
        lines.extend(
            [
                f"/* Zero-malloc fixed-capacity WASM static arena ({cap} bytes). */",
                f"static uint8_t loopty_wasm_arena[{cap}ULL];",
                "static uint32_t loopty_wasm_arena_offset = 0U;",
                "",
                '__attribute__((export_name("loopty_arena_capacity")))',
                "uint32_t loopty_arena_capacity(void) {",
                f"    return (uint32_t){cap}U;",
                "}",
                "",
                '__attribute__((export_name("loopty_arena_reset")))',
                "void loopty_arena_reset(void) {",
                "    loopty_wasm_arena_offset = 0U;",
                "}",
                "",
                '__attribute__((export_name("loopty_arena_used")))',
                "uint32_t loopty_arena_used(void) {",
                "    return loopty_wasm_arena_offset;",
                "}",
                "",
                '__attribute__((export_name("loopty_arena_alloc")))',
                "uint32_t loopty_arena_alloc(uint32_t bytes, uint32_t alignment) {",
                "    uint32_t align = (alignment == 0U) ? 16U : alignment;",
                "    if ((align & (align - 1U)) != 0U) return 0U;",
                "    uint32_t rem = loopty_wasm_arena_offset & (align - 1U);",
                "    uint32_t pad = (rem == 0U) ? 0U : (align - rem);",
                f"    if (pad > (uint32_t){cap}U - loopty_wasm_arena_offset) "
                "return 0U;",
                "    uint32_t aligned = loopty_wasm_arena_offset + pad;",
                f"    if (bytes > (uint32_t){cap}U - aligned) return 0U;",
                "    loopty_wasm_arena_offset = aligned + bytes;",
                "    return (uint32_t)(uintptr_t)(loopty_wasm_arena + aligned);",
                "}",
                "",
            ]
        )

    for hname in _KNOWN_HELPER_NAMES:
        if hname in all_helpers:
            lines.append(all_helpers[hname])
            lines.append("")

    for mod in external_modules:
        lines.append(
            f"/* === External C99 Module: {mod.name} "
            f"[{_EXTERNAL_EVIDENCE_LABEL}] sha256={mod.source_sha256[:16]} === */"
        )
        if mod.header_decls.strip():
            lines.append(mod.header_decls.strip())
        for fn in mod.functions:
            lines.append("#if defined(__wasm__)")
            lines.append(f'__attribute__((export_name("{fn.name}")))')
            lines.append("#endif")
            lines.append(f"{fn.c_signature()};")
        lines.append(mod.c_source.strip())
        lines.append("")

    for item, body in kernel_bodies:
        lines.append(f"/* --- WASM Kernel: {item.evidence.name} --- */")
        lines.append(body)
        lines.append("")

    return "\n".join(lines)


def _merge_wat_modules(
    name: str,
    prepared: Sequence[_PreparedKernel],
    *,
    arena_bytes: int | None,
) -> str | None:
    if any(item.wat_source is None for item in prepared):
        return None
    imports: set[str] = set()
    func_blocks: list[str] = []
    for item in prepared:
        assert item.wat_source is not None
        lines = item.wat_source.splitlines()
        in_func = False
        cur_func: list[str] = []
        depth = 0
        for line in lines:
            stripped = line.strip()
            if not in_func:
                if stripped.startswith("(import "):
                    imports.add(line)
                elif stripped.startswith("(func "):
                    in_func = True
                    cur_func = [line]
                    depth = line.count("(") - line.count(")")
                    if depth <= 0:
                        func_blocks.append("\n".join(cur_func))
                        in_func = False
            else:
                cur_func.append(line)
                depth += line.count("(") - line.count(")")
                if depth <= 0:
                    func_blocks.append("\n".join(cur_func))
                    in_func = False

    pages = 1
    if arena_bytes is not None and arena_bytes > 0:
        pages = max(1, math.ceil(int(arena_bytes) / 65536))

    out: list[str] = [
        f";; Self-contained WebAssembly Text (WAT) bundle ({name})",
        ";; Generated by loopty.backends.aot (zero-loopy LIR -> WAT)",
        "(module",
    ]
    for imp in sorted(imports):
        out.append(imp)
    out.append(f'  (memory (export "memory") {pages})')
    for fb in func_blocks:
        out.append(fb)
    out.append(")")
    out.append("")
    merged = "\n".join(out)
    _validate_wat_text(merged, [item.evidence.name for item in prepared])
    return merged


def _validate_wat_text(wat: str, expected_exports: Sequence[str]) -> None:
    """Verify basic WAT S-expression balance and exported function presence."""
    depth = 0
    in_str = False
    for line in wat.splitlines():
        i = 0
        while i < len(line):
            ch = line[i]
            if not in_str and ch == ";" and i + 1 < len(line) and line[i + 1] == ";":
                break
            if ch == '"':
                in_str = not in_str
            elif not in_str:
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth < 0:
                        raise AOTVerificationError("Malformed WAT: unbalanced ')'")
            i += 1
    if depth != 0 or in_str:
        raise AOTVerificationError(
            f"Malformed WAT: unclosed S-expression (depth={depth}, in_str={in_str})"
        )
    for exp in expected_exports:
        if f'(export "{exp}")' not in wat:
            raise AOTVerificationError(f"WAT module missing expected export {exp!r}")


# ---------------------------------------------------------------------------
# Compiler & Toolchain Helpers (Zero-Loopy, Zero Private Paths)
# ---------------------------------------------------------------------------


def _resolve_c_compiler(
    *,
    explicit_cc: str | None,
    openmp: bool,
    opt_level: int,
    march_native: bool,
    extra_flags: Sequence[str],
) -> tuple[str, str, str, tuple[str, ...], bool]:
    """Return ``(cc_path, neutral_name, version_tag, compile_flags, omp_enabled)``."""
    from loopty.backends.native_c import find_c_compiler, probe_c_compiler

    cc = find_c_compiler(explicit_cc)
    if cc is None:
        raise AOTCompilationError(
            "No working C99 compiler (gcc/clang/cc) found on PATH"
        )
    caps = probe_c_compiler(cc)
    if caps is None:
        raise AOTCompilationError(f"C99 compiler probe failed for {Path(cc).name!r}")

    if not (0 <= opt_level <= 3):
        raise ValueError(f"opt_level must be in 0..3, got {opt_level!r}")

    flags: list[str] = ["-std=c99", f"-O{opt_level}", *C_FLAGS]
    if march_native and caps.supports_march_native:
        flags.append("-march=native")
    omp_enabled = bool(openmp and caps.supports_openmp)
    if omp_enabled:
        flags.append("-fopenmp")
    for flag in extra_flags:
        if flag:
            flags.append(str(flag))

    return cc, Path(cc).name, caps.version_tag, tuple(flags), omp_enabled


def _compile_wasm_binary(
    *,
    wasm_c_path: Path,
    wat_path: Path | None,
    wasm_out_path: Path,
    simd128: bool,
    opt_level: int,
    extra_flags: Sequence[str],
) -> tuple[bool, str, str]:
    """Compile WASM binary if a local toolchain is installed.

    Returns ``(compiled, compiler_name, note)``.
    """
    from loopty.backends.wasm import detect_wasm_toolchain

    tc = detect_wasm_toolchain()
    if tc is not None:
        if tc.kind == "clang+wasm-ld":
            cmd = [
                tc.compiler,
                "--target=wasm32",
                f"-O{opt_level}",
                "-std=c99",
                "-nostdlib",
                *(["-msimd128"] if simd128 else []),
                "-Wl,--no-entry",
                "-Wl,--export-dynamic",
                *extra_flags,
                str(wasm_c_path),
                "-o",
                str(wasm_out_path),
            ]
        elif tc.kind == "zig":
            cmd = [
                tc.compiler,
                "cc",
                "-target",
                "wasm32-freestanding",
                f"-O{opt_level}",
                "-std=c99",
                "-nostdlib",
                *(["-msimd128"] if simd128 else []),
                "-Wl,--no-entry",
                "-Wl,--export-dynamic",
                *extra_flags,
                str(wasm_c_path),
                "-o",
                str(wasm_out_path),
            ]
        else:
            cmd = [
                tc.compiler,
                f"-O{opt_level}",
                "-std=c99",
                *(["-msimd128"] if simd128 else []),
                "-sSTANDALONE_WASM=1",
                "--no-entry",
                *extra_flags,
                str(wasm_c_path),
                "-o",
                str(wasm_out_path),
            ]
        proc = subprocess.run(
            cmd, capture_output=True, text=True, check=False, timeout=120
        )
        if proc.returncode != 0:
            raise AOTCompilationError(
                f"WASM compilation failed ({tc.kind}):\n{proc.stderr}"
            )
        return True, tc.kind, f"compiled .wasm binary via {tc.kind}"

    wat2wasm = shutil.which("wat2wasm")
    if wat2wasm and wat_path is not None and wat_path.is_file():
        proc = subprocess.run(
            [wat2wasm, str(wat_path), "-o", str(wasm_out_path)],
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        if proc.returncode != 0:
            raise AOTCompilationError(f"wat2wasm failed:\n{proc.stderr}")
        return True, "wat2wasm", "assembled .wasm binary via wat2wasm"

    return (
        False,
        "",
        "no wasm32 binary compiler (clang+wasm-ld, zig, emcc, or wat2wasm) "
        "found on PATH; emitted verified freestanding .wasm.c and .wat bundle",
    )


# ---------------------------------------------------------------------------
# Public Builder Entrypoints: build_library & build_binary
# ---------------------------------------------------------------------------


def build_library(
    kernels: Any,
    output_dir: str | Path,
    *,
    name: str,
    target: Literal["c", "wasm"] = "c",
    openmp: bool = True,
    opt_level: int = 3,
    march_native: bool = True,
    arena_bytes: int | None = None,
    verify_readback: bool | Literal["strict"] = True,
    certify: bool = False,
    strict_soundness: bool | None = None,
    minimum_proof: str | None = None,
    simd: bool = True,
    unroll_pragmas: bool = True,
    restrict: bool = True,
    simd128: bool = True,
    build_shared: bool = True,
    build_static: bool = True,
    include_manifest_symbol: bool = True,
    extra_flags: Sequence[str] = (),
    explicit_cc: str | None = None,
    require_wasm_binary: bool = False,
    external_modules: Sequence[AOTExternalCModule] | AOTExternalCModule = (),
) -> AOTBuildArtifact:
    """Build checked Loopty kernels and optional external C99 helpers into one library.

    Emits a clean C99 header (``<name>.h``), a translation unit (``<name>.c``)
    with an optional zero-``malloc`` fixed-capacity arena helper
    (``loopty_arena_t``) and ``loopty_aot_manifest_json()``, compiles to
    ``lib<name>.so`` (``.dylib``/``.dll``) and/or ``lib<name>.a`` with zero
    Python / ``loopy`` / ``islpy`` / OpenCL runtime dependencies, and writes
    a SHA-256-verified ``manifest.json``.

    Any bundled :class:`AOTExternalCModule` helpers are linked into the exact
    same shared/static library or ``.wasm.c`` bundle while recorded strictly
    separately in ``manifest.json`` with ``evidence="external-c-unverified"``.

    When ``target="wasm"``, emits freestanding ``<name>.wasm.c``, validated
    ``<name>.wat`` (when WAT-compatible and no external C modules are bundled),
    and ``<name>.wasm`` when a wasm32 toolchain (``clang+wasm-ld``, ``zig``,
    ``emcc``, or ``wat2wasm``) is available.
    """
    if not _IDENT_RE.match(name):
        raise ValueError(f"Invalid AOT library name {name!r}; expected C identifier")
    if target == "native":
        target = "c"
    if target not in ("c", "wasm"):
        raise ValueError(
            f"Unsupported AOT target {target!r}; expected 'c', 'native', or 'wasm'"
        )
    if arena_bytes is not None and arena_bytes < 0:
        raise ValueError(f"arena_bytes must be >= 0, got {arena_bytes!r}")

    ext_mods = _normalize_external_modules(external_modules)
    specs = _normalize_kernel_specs(kernels, allow_empty=bool(ext_mods))
    prepared: list[_PreparedKernel] = []
    seen_names: set[str] = set()
    for spec in specs:
        item = _prepare_kernel(
            spec,
            target=target,
            openmp=openmp if target == "c" else False,
            simd=simd,
            unroll_pragmas=unroll_pragmas,
            restrict=restrict,
            simd128=simd128,
            default_verify_readback=verify_readback,
            default_certify=certify,
            default_strict_soundness=strict_soundness,
            default_minimum_proof=minimum_proof,
        )
        if item.evidence.name in seen_names:
            raise ValueError(
                f"Duplicate kernel name {item.evidence.name!r} in AOT bundle; "
                "pass unique names via a mapping or AOTKernelSpec(name=...)"
            )
        seen_names.add(item.evidence.name)
        prepared.append(item)

    ext_func_ev, ext_mod_ev = _build_external_evidence(ext_mods, seen_names)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    version = _loopty_version()

    if target == "wasm":
        wasm_c_path = out_dir / f"{name}.wasm.c"
        wasm_c_text = _emit_bundle_wasm_c(
            name,
            prepared,
            arena_bytes=arena_bytes,
            external_modules=ext_mods,
        )
        wasm_c_path.write_text(wasm_c_text, encoding="utf-8")

        wat_path: Path | None = None
        if not ext_mods and prepared:
            wat_text = _merge_wat_modules(name, prepared, arena_bytes=arena_bytes)
            if wat_text is not None:
                wat_path = out_dir / f"{name}.wat"
                wat_path.write_text(wat_text, encoding="utf-8")

        wasm_extra_flags = list(extra_flags)
        for mod in ext_mods:
            wasm_extra_flags.extend(mod.extra_cflags)

        wasm_candidate = out_dir / f"{name}.wasm"
        compiled, compiler_name, note = _compile_wasm_binary(
            wasm_c_path=wasm_c_path,
            wat_path=wat_path,
            wasm_out_path=wasm_candidate,
            simd128=simd128,
            opt_level=opt_level,
            extra_flags=wasm_extra_flags,
        )
        wasm_path: Path | None = wasm_candidate if compiled else None
        if require_wasm_binary and not compiled:
            raise AOTCompilationError(note)

        artifacts: dict[str, str] = {
            wasm_c_path.name: _sha256_file(wasm_c_path),
        }
        if wat_path is not None:
            artifacts[wat_path.name] = _sha256_file(wat_path)
        if wasm_path is not None:
            artifacts[wasm_path.name] = _sha256_file(wasm_path)

        manifest = AOTBuildManifest(
            name=name,
            target="wasm",
            kind="library",
            loopty_version=version,
            openmp=False,
            opt_level=opt_level,
            march_native=False,
            arena_bytes=arena_bytes,
            compiler=compiler_name,
            compile_flags=tuple(str(f) for f in wasm_extra_flags),
            wasm_binary_compiled=compiled,
            wasm_note=note,
            artifacts=artifacts,
            kernels=tuple(item.evidence for item in prepared),
            external_functions=ext_func_ev,
            external_modules=ext_mod_ev,
        )
        manifest_path = out_dir / "manifest.json"
        manifest_path.write_text(manifest.to_json() + "\n", encoding="utf-8")
        return AOTBuildArtifact(
            name=name,
            target="wasm",
            kind="library",
            output_dir=out_dir,
            manifest=manifest,
            manifest_path=manifest_path,
            wasm_path=wasm_path,
            wat_path=wat_path,
            wasm_c_path=wasm_c_path,
        )

    # Target == "c"
    cc, cc_name, cc_ver, c_flags, omp_enabled = _resolve_c_compiler(
        explicit_cc=explicit_cc,
        openmp=openmp,
        opt_level=opt_level,
        march_native=march_native,
        extra_flags=extra_flags,
    )

    header_path = out_dir / f"{name}.h"
    source_path = out_dir / f"{name}.c"
    header_text = _emit_bundle_header(
        name,
        prepared,
        arena_bytes=arena_bytes,
        include_manifest_symbol=include_manifest_symbol,
        external_modules=ext_mods,
    )
    header_path.write_text(header_text, encoding="utf-8")

    # Separate external modules with custom extra_cflags into their own .c/.o units
    # so per-module flags stay isolated; inline zero-extra_cflags modules directly
    # into <name>.c to preserve single-TU convenience.
    inline_ext_mods = tuple(m for m in ext_mods if not m.extra_cflags)
    separate_ext_mods = tuple(m for m in ext_mods if m.extra_cflags)

    embedded_manifest = AOTBuildManifest(
        name=name,
        target="c",
        kind="library",
        loopty_version=version,
        openmp=omp_enabled,
        opt_level=opt_level,
        march_native=bool("-march=native" in c_flags),
        arena_bytes=arena_bytes,
        compiler=cc_name,
        compiler_version=cc_ver,
        compile_flags=c_flags,
        artifacts={},
        kernels=tuple(item.evidence for item in prepared),
        external_functions=ext_func_ev,
        external_modules=ext_mod_ev,
    )
    source_text = _emit_bundle_c_source(
        name,
        header_path.name,
        prepared,
        arena_bytes=arena_bytes,
        embedded_manifest_json=(
            embedded_manifest.to_json(indent=None) if include_manifest_symbol else None
        ),
        inline_external_modules=inline_ext_mods,
    )
    source_path.write_text(source_text, encoding="utf-8")

    separate_ext_paths: list[tuple[AOTExternalCModule, Path]] = []
    for mod in separate_ext_mods:
        mod_c_path = out_dir / f"{name}_ext_{mod.name}.c"
        mod_c_path.write_text(
            _emit_external_module_c_unit(header_path.name, mod),
            encoding="utf-8",
        )
        separate_ext_paths.append((mod, mod_c_path))

    link_lib_flags: list[str] = []
    seen_libs: set[str] = {"-lm"}
    for mod in ext_mods:
        for lib in mod.link_libs:
            norm_lib = _normalize_link_lib(lib)
            if norm_lib not in seen_libs:
                seen_libs.add(norm_lib)
                link_lib_flags.append(norm_lib)

    shared_lib_path: Path | None = None
    static_lib_path: Path | None = None
    if build_shared or build_static:
        with tempfile.TemporaryDirectory(prefix="loopty_aot_obj_") as tmpdir:
            obj_paths: list[Path] = []
            obj_path = Path(tmpdir) / f"{name}.o"
            compile_cmd = [
                cc,
                *c_flags,
                "-fPIC",
                f"-I{out_dir}",
                "-c",
                str(source_path),
                "-o",
                str(obj_path),
            ]
            res = subprocess.run(
                compile_cmd,
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
            if res.returncode != 0:
                raise AOTCompilationError(
                    f"AOT C99 compilation failed ({cc_name}):\n{res.stderr}"
                )
            obj_paths.append(obj_path)

            for mod, mod_c_path in separate_ext_paths:
                mod_obj = Path(tmpdir) / f"{name}_ext_{mod.name}.o"
                mod_cmd = [
                    cc,
                    *c_flags,
                    *mod.extra_cflags,
                    "-fPIC",
                    f"-I{out_dir}",
                    "-c",
                    str(mod_c_path),
                    "-o",
                    str(mod_obj),
                ]
                mod_res = subprocess.run(
                    mod_cmd,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=120,
                )
                if mod_res.returncode != 0:
                    raise AOTCompilationError(
                        f"AOT external module {mod.name!r} C99 compilation failed "
                        f"({cc_name}):\n{mod_res.stderr}"
                    )
                obj_paths.append(mod_obj)

            if build_shared:
                shared_lib_path = out_dir / f"lib{name}{_SHARED_LIB_SUFFIX}"
                link_cmd = [
                    cc,
                    "-shared",
                    "-fPIC",
                    *(["-fopenmp"] if omp_enabled else []),
                    *(str(p) for p in obj_paths),
                    "-o",
                    str(shared_lib_path),
                    *link_lib_flags,
                    "-lm",
                ]
                link_res = subprocess.run(
                    link_cmd,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=120,
                )
                if link_res.returncode != 0:
                    raise AOTCompilationError(
                        f"AOT shared library link failed ({cc_name}):\n"
                        f"{link_res.stderr}"
                    )

            if build_static:
                ar_bin = shutil.which("ar")
                if ar_bin is None:
                    raise AOTCompilationError(
                        "Static archive requested (build_static=True), "
                        "but 'ar' was not found on PATH"
                    )
                static_lib_path = out_dir / f"lib{name}.a"
                if static_lib_path.exists():
                    static_lib_path.unlink()
                ar_res = subprocess.run(
                    [
                        ar_bin,
                        "rcs",
                        str(static_lib_path),
                        *(str(p) for p in obj_paths),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=60,
                )
                if ar_res.returncode != 0:
                    raise AOTCompilationError(
                        f"AOT static archive creation failed (ar):\n{ar_res.stderr}"
                    )

    artifacts = {
        header_path.name: _sha256_file(header_path),
        source_path.name: _sha256_file(source_path),
    }
    for _mod, mod_c_path in separate_ext_paths:
        artifacts[mod_c_path.name] = _sha256_file(mod_c_path)
    if shared_lib_path is not None:
        artifacts[shared_lib_path.name] = _sha256_file(shared_lib_path)
    if static_lib_path is not None:
        artifacts[static_lib_path.name] = _sha256_file(static_lib_path)

    manifest = AOTBuildManifest(
        name=name,
        target="c",
        kind="library",
        loopty_version=version,
        openmp=omp_enabled,
        opt_level=opt_level,
        march_native=bool("-march=native" in c_flags),
        arena_bytes=arena_bytes,
        compiler=cc_name,
        compiler_version=cc_ver,
        compile_flags=c_flags,
        artifacts=artifacts,
        kernels=tuple(item.evidence for item in prepared),
        external_functions=ext_func_ev,
        external_modules=ext_mod_ev,
    )
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(manifest.to_json() + "\n", encoding="utf-8")

    return AOTBuildArtifact(
        name=name,
        target="c",
        kind="library",
        output_dir=out_dir,
        manifest=manifest,
        manifest_path=manifest_path,
        header_path=header_path,
        source_path=source_path,
        shared_lib_path=shared_lib_path,
        static_lib_path=static_lib_path,
    )


def build_binary(
    kernels: Any,
    main_c_or_driver: str | Path,
    output_path: str | Path,
    *,
    name: str | None = None,
    openmp: bool = True,
    opt_level: int = 3,
    march_native: bool = True,
    arena_bytes: int | None = None,
    verify_readback: bool | Literal["strict"] = True,
    certify: bool = False,
    strict_soundness: bool | None = None,
    minimum_proof: str | None = None,
    simd: bool = True,
    unroll_pragmas: bool = True,
    restrict: bool = True,
    include_manifest_symbol: bool = True,
    extra_flags: Sequence[str] = (),
    explicit_cc: str | None = None,
    verify_execution: bool = True,
    verify_args: Sequence[str] = (),
    verify_timeout: float = 30.0,
    keep_sources: bool = True,
    external_modules: Sequence[AOTExternalCModule] | AOTExternalCModule = (),
) -> AOTBuildArtifact:
    """Compile checked kernels (plus optional external C99 helpers) and a C99
    ``main()`` into a standalone native binary.

    The resulting executable links only standard C/math (and optional OpenMP or
    declared ``link_libs``) libraries with **zero Python, ``loopy``, ``islpy``,
    or OpenCL runtime dependencies**. When ``verify_execution=True``, executes
    the built binary directly and verifies exit code ``0``.
    """
    exe_path = Path(output_path)
    if _EXE_SUFFIX and exe_path.suffix != _EXE_SUFFIX:
        exe_path = exe_path.with_suffix(_EXE_SUFFIX)
    out_dir = exe_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_name = (
        name if name is not None else re.sub(r"[^A-Za-z0-9_]", "_", exe_path.stem)
    )
    if not raw_name or not _IDENT_RE.match(raw_name):
        raw_name = f"aot_{raw_name}"
    if not _IDENT_RE.match(raw_name):
        raise ValueError(f"Invalid AOT binary name {raw_name!r}")

    if arena_bytes is not None and arena_bytes < 0:
        raise ValueError(f"arena_bytes must be >= 0, got {arena_bytes!r}")

    ext_mods = _normalize_external_modules(external_modules)
    specs = _normalize_kernel_specs(kernels, allow_empty=bool(ext_mods))
    prepared: list[_PreparedKernel] = []
    seen_names: set[str] = set()
    for spec in specs:
        item = _prepare_kernel(
            spec,
            target="c",
            openmp=openmp,
            simd=simd,
            unroll_pragmas=unroll_pragmas,
            restrict=restrict,
            simd128=False,
            default_verify_readback=verify_readback,
            default_certify=certify,
            default_strict_soundness=strict_soundness,
            default_minimum_proof=minimum_proof,
        )
        if item.evidence.name in seen_names:
            raise ValueError(
                f"Duplicate kernel name {item.evidence.name!r} in AOT binary"
            )
        seen_names.add(item.evidence.name)
        prepared.append(item)

    ext_func_ev, ext_mod_ev = _build_external_evidence(ext_mods, seen_names)

    cc, cc_name, cc_ver, c_flags, omp_enabled = _resolve_c_compiler(
        explicit_cc=explicit_cc,
        openmp=openmp,
        opt_level=opt_level,
        march_native=march_native,
        extra_flags=extra_flags,
    )
    version = _loopty_version()

    if isinstance(main_c_or_driver, Path):
        driver_source = main_c_or_driver.read_text(encoding="utf-8")
    elif isinstance(main_c_or_driver, str):
        cand = Path(main_c_or_driver)
        if "\n" not in main_c_or_driver and cand.is_file():
            driver_source = cand.read_text(encoding="utf-8")
        else:
            driver_source = main_c_or_driver
    else:
        raise TypeError(
            "main_c_or_driver must be a C99 source string or Path; "
            f"got {type(main_c_or_driver).__name__}"
        )

    inline_ext_mods = tuple(m for m in ext_mods if not m.extra_cflags)
    separate_ext_mods = tuple(m for m in ext_mods if m.extra_cflags)

    embedded_manifest = AOTBuildManifest(
        name=raw_name,
        target="c",
        kind="binary",
        loopty_version=version,
        openmp=omp_enabled,
        opt_level=opt_level,
        march_native=bool("-march=native" in c_flags),
        arena_bytes=arena_bytes,
        compiler=cc_name,
        compiler_version=cc_ver,
        compile_flags=c_flags,
        artifacts={},
        kernels=tuple(item.evidence for item in prepared),
        external_functions=ext_func_ev,
        external_modules=ext_mod_ev,
    )

    header_filename = f"{raw_name}.h"
    header_text = _emit_bundle_header(
        raw_name,
        prepared,
        arena_bytes=arena_bytes,
        include_manifest_symbol=include_manifest_symbol,
        external_modules=ext_mods,
    )
    kernels_c_text = _emit_bundle_c_source(
        raw_name,
        header_filename,
        prepared,
        arena_bytes=arena_bytes,
        embedded_manifest_json=(
            embedded_manifest.to_json(indent=None) if include_manifest_symbol else None
        ),
        inline_external_modules=inline_ext_mods,
    )

    link_lib_flags: list[str] = []
    seen_libs: set[str] = {"-lm"}
    for mod in ext_mods:
        for lib in mod.link_libs:
            norm_lib = _normalize_link_lib(lib)
            if norm_lib not in seen_libs:
                seen_libs.add(norm_lib)
                link_lib_flags.append(norm_lib)

    kept_ext_paths: list[Path] = []
    with tempfile.TemporaryDirectory(prefix="loopty_aot_bin_") as tmpdir:
        build_dir = out_dir if keep_sources else Path(tmpdir)
        hdr_path = build_dir / header_filename
        kern_c_path = build_dir / f"{raw_name}.c"
        driver_c_path = build_dir / f"{raw_name}_main.c"
        hdr_path.write_text(header_text, encoding="utf-8")
        kern_c_path.write_text(kernels_c_text, encoding="utf-8")
        driver_c_path.write_text(driver_source, encoding="utf-8")

        extra_objs: list[Path] = []
        for mod in separate_ext_mods:
            mod_c_path = build_dir / f"{raw_name}_ext_{mod.name}.c"
            mod_c_path.write_text(
                _emit_external_module_c_unit(header_filename, mod),
                encoding="utf-8",
            )
            if keep_sources:
                kept_ext_paths.append(mod_c_path)
            mod_obj = Path(tmpdir) / f"{raw_name}_ext_{mod.name}.o"
            mod_cmd = [
                cc,
                *c_flags,
                *mod.extra_cflags,
                f"-I{build_dir}",
                "-c",
                str(mod_c_path),
                "-o",
                str(mod_obj),
            ]
            mod_res = subprocess.run(
                mod_cmd, capture_output=True, text=True, check=False, timeout=120
            )
            if mod_res.returncode != 0:
                raise AOTCompilationError(
                    f"AOT external module {mod.name!r} C99 compilation failed "
                    f"({cc_name}):\n{mod_res.stderr}"
                )
            extra_objs.append(mod_obj)

        cmd = [
            cc,
            *c_flags,
            f"-I{build_dir}",
            str(kern_c_path),
            *(str(o) for o in extra_objs),
            str(driver_c_path),
            "-o",
            str(exe_path),
            *link_lib_flags,
            "-lm",
        ]
        res = subprocess.run(
            cmd, capture_output=True, text=True, check=False, timeout=120
        )
        if res.returncode != 0:
            raise AOTCompilationError(
                f"AOT native binary build failed ({cc_name}):\n{res.stderr}"
            )

    exec_verified = False
    exec_output = ""
    if verify_execution:
        run_res = subprocess.run(
            [str(exe_path), *(str(a) for a in verify_args)],
            capture_output=True,
            text=True,
            check=False,
            timeout=verify_timeout,
        )
        if run_res.returncode != 0:
            raise AOTCompilationError(
                f"Built AOT binary {exe_path.name!r} exited with code "
                f"{run_res.returncode}:\nstdout:\n{run_res.stdout}\n"
                f"stderr:\n{run_res.stderr}"
            )
        exec_verified = True
        exec_output = run_res.stdout

    artifacts: dict[str, str] = {exe_path.name: _sha256_file(exe_path)}
    kept_header: Path | None = None
    kept_source: Path | None = None
    if keep_sources:
        kept_header = out_dir / header_filename
        kept_source = out_dir / f"{raw_name}.c"
        artifacts[kept_header.name] = _sha256_file(kept_header)
        artifacts[kept_source.name] = _sha256_file(kept_source)
        for mod_c_path in kept_ext_paths:
            artifacts[mod_c_path.name] = _sha256_file(mod_c_path)

    manifest = AOTBuildManifest(
        name=raw_name,
        target="c",
        kind="binary",
        loopty_version=version,
        openmp=omp_enabled,
        opt_level=opt_level,
        march_native=bool("-march=native" in c_flags),
        arena_bytes=arena_bytes,
        compiler=cc_name,
        compiler_version=cc_ver,
        compile_flags=c_flags,
        artifacts=artifacts,
        kernels=tuple(item.evidence for item in prepared),
        external_functions=ext_func_ev,
        external_modules=ext_mod_ev,
    )
    manifest_path = out_dir / f"{raw_name}.manifest.json"
    manifest_path.write_text(manifest.to_json() + "\n", encoding="utf-8")

    return AOTBuildArtifact(
        name=raw_name,
        target="c",
        kind="binary",
        output_dir=out_dir,
        manifest=manifest,
        manifest_path=manifest_path,
        header_path=kept_header,
        source_path=kept_source,
        binary_path=exe_path,
        execution_verified=exec_verified,
        execution_output=exec_output,
    )


# ---------------------------------------------------------------------------
# Zero-Codegen ctypes Runtime Loader: AOTLibrary / AOTKernelHandle / AOTArena
# ---------------------------------------------------------------------------


class _LooptyArenaStruct(ctypes.Structure):
    _fields_ = [
        ("base", ctypes.c_void_p),
        ("capacity", ctypes.c_size_t),
        ("offset", ctypes.c_size_t),
        ("peak", ctypes.c_size_t),
    ]


class AOTArena:
    """Thin ``ctypes`` wrapper over a compiled ``loopty_arena_t`` workspace."""

    def __init__(
        self,
        cdll: ctypes.CDLL,
        capacity_bytes: int,
        *,
        use_static: bool = False,
    ) -> None:
        self._cdll = cdll
        self._struct = _LooptyArenaStruct()
        self._backing: Any = None

        self._init_fn = cdll.loopty_arena_init
        self._init_fn.argtypes = [
            ctypes.POINTER(_LooptyArenaStruct),
            ctypes.c_void_p,
            ctypes.c_size_t,
        ]
        self._init_fn.restype = None

        self._alloc_fn = cdll.loopty_arena_alloc
        self._alloc_fn.argtypes = [
            ctypes.POINTER(_LooptyArenaStruct),
            ctypes.c_size_t,
            ctypes.c_size_t,
        ]
        self._alloc_fn.restype = ctypes.c_void_p

        self._reset_fn = cdll.loopty_arena_reset
        self._reset_fn.argtypes = [ctypes.POINTER(_LooptyArenaStruct)]
        self._reset_fn.restype = None

        self._used_fn = cdll.loopty_arena_used
        self._used_fn.argtypes = [ctypes.POINTER(_LooptyArenaStruct)]
        self._used_fn.restype = ctypes.c_size_t

        self._rem_fn = cdll.loopty_arena_remaining
        self._rem_fn.argtypes = [ctypes.POINTER(_LooptyArenaStruct)]
        self._rem_fn.restype = ctypes.c_size_t

        self._peak_fn = cdll.loopty_arena_peak
        self._peak_fn.argtypes = [ctypes.POINTER(_LooptyArenaStruct)]
        self._peak_fn.restype = ctypes.c_size_t

        if use_static:
            init_static = getattr(cdll, "loopty_arena_init_static", None)
            if init_static is None:
                raise AOTError(
                    "Shared library was built without a static arena "
                    "(pass arena_bytes > 0 to build_library)"
                )
            init_static.argtypes = [ctypes.POINTER(_LooptyArenaStruct)]
            init_static.restype = None
            init_static(ctypes.byref(self._struct))
        else:
            if capacity_bytes < 0:
                raise ValueError(f"capacity_bytes must be >= 0, got {capacity_bytes}")
            self._backing = (ctypes.c_uint8 * max(1, capacity_bytes))()
            self._init_fn(
                ctypes.byref(self._struct),
                ctypes.cast(self._backing, ctypes.c_void_p),
                capacity_bytes,
            )

    @property
    def capacity(self) -> int:
        return int(self._struct.capacity)

    @property
    def used(self) -> int:
        return int(self._used_fn(ctypes.byref(self._struct)))

    @property
    def remaining(self) -> int:
        return int(self._rem_fn(ctypes.byref(self._struct)))

    @property
    def peak(self) -> int:
        return int(self._peak_fn(ctypes.byref(self._struct)))

    def alloc(self, nbytes: int, alignment: int = 16) -> int | None:
        """Allocate ``nbytes`` at ``alignment``; return pointer or ``None`` if full."""
        if nbytes < 0 or alignment < 0:
            raise ValueError("nbytes and alignment must be non-negative")
        ptr = self._alloc_fn(ctypes.byref(self._struct), nbytes, alignment)
        return None if not ptr else int(ptr)

    def reset(self) -> None:
        self._reset_fn(ctypes.byref(self._struct))


class AOTKernelHandle:
    """Zero-codegen callable handle for one kernel inside an :class:`AOTLibrary`."""

    __slots__ = (
        "_dummy_ptrs",
        "_evidence",
        "_fn",
        "_param_index",
        "_params",
        "_scalar_names",
    )

    def __init__(
        self,
        fn: Any,
        evidence: AOTKernelEvidence | AOTExternalFuncEvidence,
    ) -> None:
        self._fn = fn
        self._evidence = evidence
        self._params = evidence.params
        self._param_index = {p.name: idx for idx, p in enumerate(self._params)}
        self._scalar_names = frozenset(
            p.name for p in self._params if not p.is_buffer
        )
        self._dummy_ptrs: dict[str, Any] = {}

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
        fn.argtypes = argtypes
        if evidence.return_type is None:
            fn.restype = None
        else:
            np_ret = _LIR_SCALAR_TO_NUMPY.get(
                evidence.return_type, evidence.return_type
            )
            fn.restype = _NUMPY_TO_CTYPES[np_ret]

    @property
    def name(self) -> str:
        return self._evidence.name

    @property
    def evidence(self) -> AOTKernelEvidence | AOTExternalFuncEvidence:
        return self._evidence

    @property
    def params(self) -> tuple[AOTParamSpec, ...]:
        return self._params

    def _dummy_ptr(self, np_dtype: str) -> int:
        buf = self._dummy_ptrs.get(np_dtype)
        if buf is None:
            import numpy as np

            dt = np.dtype("uint8") if np_dtype == "void" else np.dtype(np_dtype)
            buf = np.zeros(1, dtype=dt)
            self._dummy_ptrs[np_dtype] = buf
        return int(buf.ctypes.data)

    def _infer_scalars(self, bound: dict[str, Any]) -> None:
        # Pass 1: direct symbolic identifier matches (e.g. shape_expr == "nz").
        for p in self._params:
            if not p.is_buffer or p.name not in bound:
                continue
            arr = bound[p.name]
            if not hasattr(arr, "ndim"):
                continue
            for axis, expr in enumerate(p.shape_exprs):
                if axis >= arr.ndim:
                    break
                if expr in self._scalar_names and expr not in bound:
                    bound[expr] = int(arr.shape[axis])

        # Pass 2: simple affine dim +/- const (e.g. "(nz + 2)").
        for p in self._params:
            if not p.is_buffer or p.name not in bound:
                continue
            arr = bound[p.name]
            if not hasattr(arr, "ndim"):
                continue
            for axis, expr in enumerate(p.shape_exprs):
                if axis >= arr.ndim:
                    break
                m = _AFFINE_DIM_RE.match(expr.strip())
                if m is None:
                    continue
                ident, op, raw_c = m.group(1), m.group(2), int(m.group(3))
                if ident in self._scalar_names and ident not in bound:
                    bound[ident] = (
                        int(arr.shape[axis]) - raw_c
                        if op == "+"
                        else int(arr.shape[axis]) + raw_c
                    )

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        import numpy as np

        bound: dict[str, Any] = {}
        if len(args) > len(self._params):
            raise TypeError(
                f"{self.name}() takes at most {len(self._params)} positional "
                f"argument(s), got {len(args)}"
            )
        for p, val in zip(self._params, args, strict=False):
            bound[p.name] = val
        for k, v in kwargs.items():
            if k not in self._param_index:
                raise TypeError(
                    f"{self.name}() got unexpected keyword argument {k!r}; "
                    f"expected {[p.name for p in self._params]}"
                )
            if k in bound:
                raise TypeError(
                    f"{self.name}() got multiple values for argument {k!r}"
                )
            bound[k] = v

        # Validate buffers first so scalar sizes can be inferred from their shapes.
        for p in self._params:
            if not p.is_buffer:
                continue
            if p.name not in bound:
                raise TypeError(
                    f"{self.name}() missing required array argument {p.name!r}"
                )
            arr = bound[p.name]
            if p.numpy_dtype == "void":
                if arr is None or isinstance(arr, (int, ctypes.c_void_p)):
                    continue
                if isinstance(arr, AOTArena):
                    continue
                if isinstance(arr, np.ndarray):
                    if not arr.flags.c_contiguous:
                        raise ValueError(
                            f"{self.name}() argument {p.name!r} must be C-contiguous"
                        )
                    continue
                raise TypeError(
                    f"{self.name}() void* argument {p.name!r} must be a numpy.ndarray, "
                    f"int pointer, ctypes.c_void_p, AOTArena, or None; "
                    f"got {type(arr).__name__}"
                )
            if not isinstance(arr, np.ndarray):
                raise TypeError(
                    f"{self.name}() argument {p.name!r} must be a numpy.ndarray, "
                    f"got {type(arr).__name__}"
                )
            expected_dt = np.dtype(p.numpy_dtype)
            if arr.dtype != expected_dt:
                raise TypeError(
                    f"{self.name}() argument {p.name!r} has dtype {arr.dtype}, "
                    f"expected {expected_dt}"
                )
            if not arr.flags.c_contiguous:
                raise ValueError(
                    f"{self.name}() argument {p.name!r} must be C-contiguous"
                )
            if not p.readonly and not arr.flags.writeable:
                raise ValueError(
                    f"{self.name}() output argument {p.name!r} must be writeable"
                )

        self._infer_scalars(bound)

        # Strict runtime array-rank & per-axis shape validation BEFORE calling C!
        from loopty.ir._lir_shapes import validate_aot_buffer_shapes

        validate_aot_buffer_shapes(self.name, self._params, bound)

        c_args: list[Any] = []
        for p in self._params:
            if p.name not in bound:
                raise TypeError(
                    f"{self.name}() missing required scalar argument {p.name!r}"
                )
            val = bound[p.name]
            if p.is_buffer:
                if p.numpy_dtype == "void":
                    if val is None:
                        c_args.append(0)
                    elif isinstance(val, int):
                        c_args.append(val)
                    elif isinstance(val, ctypes.c_void_p):
                        c_args.append(val.value or 0)
                    elif isinstance(val, AOTArena):
                        c_args.append(ctypes.addressof(val._struct))
                    else:
                        ptr = (
                            int(val.ctypes.data)
                            if val.size > 0
                            else self._dummy_ptr("void")
                        )
                        c_args.append(ptr)
                else:
                    ptr = (
                        int(val.ctypes.data)
                        if val.size > 0
                        else self._dummy_ptr(p.numpy_dtype)
                    )
                    c_args.append(ptr)
            else:
                if p.numpy_dtype in ("complex64", "complex128"):
                    z = complex(val)
                    c_args.append(float(z.real))
                    c_args.append(float(z.imag))
                elif p.numpy_dtype == "bool":
                    c_args.append(bool(val))
                elif p.numpy_dtype.startswith("float"):
                    c_args.append(float(val))
                else:
                    c_args.append(int(val))

        return self._fn(*c_args)

    def __repr__(self) -> str:
        return f"AOTKernelHandle(name={self.name!r}, params={len(self._params)})"


class AOTExternalFuncHandle(AOTKernelHandle):
    """Zero-codegen typed ``ctypes`` handle for one external C99 helper function.

    Exposes the same automatic NumPy array/scalar marshalling as
    :class:`AOTKernelHandle` while keeping its honest
    ``evidence="external-c-unverified"`` metadata distinct from checked Loopty
    kernels.
    """

    __slots__ = ()

    @property
    def module_name(self) -> str:
        assert isinstance(self._evidence, AOTExternalFuncEvidence)
        return self._evidence.module_name

    def __repr__(self) -> str:
        return (
            f"AOTExternalFuncHandle(name={self.name!r}, "
            f"module={self.module_name!r}, evidence={_EXTERNAL_EVIDENCE_LABEL!r})"
        )


class AOTLibrary:
    """Zero-codegen ``ctypes`` loader for prebuilt Loopty AOT shared libraries."""

    def __init__(
        self,
        path: Path,
        cdll: ctypes.CDLL,
        manifest: AOTBuildManifest,
    ) -> None:
        self._path = path
        self._cdll = cdll
        self._manifest = manifest
        self._kernel_handles: dict[str, AOTKernelHandle] = {}
        self._external_handles: dict[str, AOTExternalFuncHandle] = {}
        self._handles: dict[str, AOTKernelHandle] = {}
        for ke in manifest.kernels:
            fn = getattr(cdll, ke.name)
            handle = AOTKernelHandle(fn, ke)
            self._kernel_handles[ke.name] = handle
            self._handles[ke.name] = handle
        for ef in manifest.external_functions:
            fn = getattr(cdll, ef.name)
            ext_handle = AOTExternalFuncHandle(fn, ef)
            self._external_handles[ef.name] = ext_handle
            self._handles[ef.name] = ext_handle

    @classmethod
    def load(
        cls,
        so_path: str | Path,
        *,
        manifest_path: str | Path | None = None,
        verify_sha256: bool = False,
    ) -> AOTLibrary:
        """Load a prebuilt AOT shared library with 0 ms cold codegen.

        Discovers kernel signatures and evidence metadata either from
        ``manifest_path`` (or a sibling ``manifest.json``) or directly from
        the library's embedded ``loopty_aot_manifest_json()`` C symbol.
        """
        lib_path = Path(so_path)
        if not lib_path.is_file():
            raise FileNotFoundError(f"AOT shared library not found: {lib_path}")

        disk_manifest: AOTBuildManifest | None = None
        cand_manifest = (
            Path(manifest_path)
            if manifest_path is not None
            else lib_path.parent / "manifest.json"
        )
        if cand_manifest.is_file():
            disk_manifest = AOTBuildManifest.from_json(
                cand_manifest.read_text(encoding="utf-8")
            )
            if verify_sha256:
                expected = disk_manifest.artifacts.get(lib_path.name)
                if expected is None:
                    raise AOTVerificationError(
                        f"Manifest {cand_manifest} has no SHA-256 entry for "
                        f"{lib_path.name!r}"
                    )
                actual = _sha256_file(lib_path)
                if actual != expected:
                    raise AOTVerificationError(
                        f"SHA-256 mismatch for {lib_path.name!r}: "
                        f"expected {expected}, got {actual}"
                    )
        elif verify_sha256:
            raise AOTVerificationError(
                f"verify_sha256=True requires manifest.json next to {lib_path}"
            )

        cdll = ctypes.CDLL(str(lib_path))

        embedded_manifest: AOTBuildManifest | None = None
        manifest_sym = getattr(cdll, "loopty_aot_manifest_json", None)
        if manifest_sym is not None:
            manifest_sym.argtypes = []
            manifest_sym.restype = ctypes.c_char_p
            raw = manifest_sym()
            if raw:
                embedded_manifest = AOTBuildManifest.from_json(raw.decode("utf-8"))

        manifest = disk_manifest if disk_manifest is not None else embedded_manifest
        if manifest is None:
            raise AOTError(
                f"Could not find manifest metadata for {lib_path}: neither "
                "manifest.json nor embedded loopty_aot_manifest_json() was present"
            )
        return cls(lib_path, cdll, manifest)

    @property
    def path(self) -> Path:
        return self._path

    @property
    def manifest(self) -> AOTBuildManifest:
        return self._manifest

    @property
    def kernel_names(self) -> tuple[str, ...]:
        return tuple(self._kernel_handles)

    @property
    def external_function_names(self) -> tuple[str, ...]:
        return tuple(self._external_handles)

    @property
    def function_names(self) -> tuple[str, ...]:
        return tuple(self._handles)

    @property
    def arena_bytes(self) -> int | None:
        return self._manifest.arena_bytes

    def embedded_manifest_json(self) -> str | None:
        sym = getattr(self._cdll, "loopty_aot_manifest_json", None)
        if sym is None:
            return None
        sym.argtypes = []
        sym.restype = ctypes.c_char_p
        raw = sym()
        return None if not raw else raw.decode("utf-8")

    def create_arena(
        self,
        capacity_bytes: int | None = None,
        *,
        use_static: bool = False,
    ) -> AOTArena:
        """Create a zero-``malloc`` :class:`AOTArena` bound to this library."""
        if use_static:
            cap = self._manifest.arena_bytes or 0
            return AOTArena(self._cdll, cap, use_static=True)
        eff_cap = (
            capacity_bytes
            if capacity_bytes is not None
            else (self._manifest.arena_bytes or 0)
        )
        return AOTArena(self._cdll, eff_cap, use_static=False)

    def __getitem__(self, name: str) -> AOTKernelHandle:
        return self._handles[name]

    def __contains__(self, name: object) -> bool:
        return name in self._handles

    def __getattr__(self, name: str) -> Any:
        handles = object.__getattribute__(self, "_handles")
        if name in handles:
            return handles[name]
        raise AttributeError(
            f"AOTLibrary {self._manifest.name!r} has no kernel {name!r}"
        )

    def __repr__(self) -> str:
        return (
            f"AOTLibrary(name={self._manifest.name!r}, "
            f"kernels={list(self._handles)!r})"
        )
