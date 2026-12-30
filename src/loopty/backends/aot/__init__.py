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

from loopty.backends.aot.builder import build_binary, build_library
from loopty.backends.aot.codegen import (
    _c_string_chunks as _c_string_chunks,
)
from loopty.backends.aot.codegen import (
    _compile_wasm_binary as _compile_wasm_binary,
)
from loopty.backends.aot.codegen import (
    _emit_arena_header as _emit_arena_header,
)
from loopty.backends.aot.codegen import (
    _emit_arena_impl as _emit_arena_impl,
)
from loopty.backends.aot.codegen import (
    _emit_bundle_c_source as _emit_bundle_c_source,
)
from loopty.backends.aot.codegen import (
    _emit_bundle_header as _emit_bundle_header,
)
from loopty.backends.aot.codegen import (
    _emit_bundle_wasm_c as _emit_bundle_wasm_c,
)
from loopty.backends.aot.codegen import (
    _emit_external_module_c_unit as _emit_external_module_c_unit,
)
from loopty.backends.aot.codegen import (
    _extract_c_helpers_and_body as _extract_c_helpers_and_body,
)
from loopty.backends.aot.codegen import (
    _merge_wat_modules as _merge_wat_modules,
)
from loopty.backends.aot.codegen import (
    _resolve_c_compiler as _resolve_c_compiler,
)
from loopty.backends.aot.codegen import (
    _validate_wat_text as _validate_wat_text,
)
from loopty.backends.aot.models import (
    _AFFINE_DIM_RE as _AFFINE_DIM_RE,
)
from loopty.backends.aot.models import (
    _EXE_SUFFIX as _EXE_SUFFIX,
)
from loopty.backends.aot.models import (
    _EXTERNAL_DTYPE_ALIASES as _EXTERNAL_DTYPE_ALIASES,
)
from loopty.backends.aot.models import (
    _EXTERNAL_DTYPE_TO_C as _EXTERNAL_DTYPE_TO_C,
)
from loopty.backends.aot.models import (
    _EXTERNAL_EVIDENCE_LABEL as _EXTERNAL_EVIDENCE_LABEL,
)
from loopty.backends.aot.models import (
    _IDENT_RE as _IDENT_RE,
)
from loopty.backends.aot.models import (
    _KNOWN_HELPER_NAMES as _KNOWN_HELPER_NAMES,
)
from loopty.backends.aot.models import (
    _LIR_SCALAR_TO_NUMPY as _LIR_SCALAR_TO_NUMPY,
)
from loopty.backends.aot.models import (
    _NUMPY_TO_CTYPES as _NUMPY_TO_CTYPES,
)
from loopty.backends.aot.models import (
    _SHARED_LIB_SUFFIX as _SHARED_LIB_SUFFIX,
)
from loopty.backends.aot.models import (
    AOTBuildArtifact,
    AOTBuildManifest,
    AOTCompilationError,
    AOTError,
    AOTExternalCFunc,
    AOTExternalCModule,
    AOTExternalFuncEvidence,
    AOTExternalModuleEvidence,
    AOTKernelEvidence,
    AOTKernelSpec,
    AOTParamSpec,
    AOTVerificationError,
)
from loopty.backends.aot.models import (
    _parse_external_dtype as _parse_external_dtype,
)
from loopty.backends.aot.models import (
    _sha256_bytes as _sha256_bytes,
)
from loopty.backends.aot.models import (
    _sha256_file as _sha256_file,
)
from loopty.backends.aot.models import (
    _sha256_text as _sha256_text,
)
from loopty.backends.aot.prepare import (
    _build_external_evidence as _build_external_evidence,
)
from loopty.backends.aot.prepare import (
    _c_signature_from_lir as _c_signature_from_lir,
)
from loopty.backends.aot.prepare import (
    _collect_soundness_metrics as _collect_soundness_metrics,
)
from loopty.backends.aot.prepare import (
    _format_c_include as _format_c_include,
)
from loopty.backends.aot.prepare import (
    _format_shape_expr as _format_shape_expr,
)
from loopty.backends.aot.prepare import (
    _loopty_version as _loopty_version,
)
from loopty.backends.aot.prepare import (
    _normalize_external_modules as _normalize_external_modules,
)
from loopty.backends.aot.prepare import (
    _normalize_kernel_specs as _normalize_kernel_specs,
)
from loopty.backends.aot.prepare import (
    _normalize_link_lib as _normalize_link_lib,
)
from loopty.backends.aot.prepare import (
    _param_specs_from_lir as _param_specs_from_lir,
)
from loopty.backends.aot.prepare import (
    _prepare_kernel as _prepare_kernel,
)
from loopty.backends.aot.prepare import (
    _PreparedKernel as _PreparedKernel,
)
from loopty.backends.aot.prepare import (
    _rename_lir_kernel as _rename_lir_kernel,
)
from loopty.backends.aot.prepare import (
    _source_kind as _source_kind,
)
from loopty.backends.aot.runtime import (
    AOTArena,
    AOTExternalFuncHandle,
    AOTKernelHandle,
    AOTLibrary,
)
from loopty.backends.aot.runtime import (
    _LooptyArenaStruct as _LooptyArenaStruct,
)

__all__ = [
    "AOTArena",
    "AOTBuildArtifact",
    "AOTBuildManifest",
    "AOTBundle",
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
    "LoadedWheelAOTBundle",
    "StageBundle",
    "WheelAOTBundleSpec",
    "WheelAOTManifest",
    "WheelBundleRecord",
    "WheelISAArtifact",
    "WheelISATarget",
    "build_binary",
    "build_library",
    "build_wheel_aot_artifacts",
    "default_wheel_isa_targets",
    "hatch_hook",
    "load_wheel_aot_bundle",
    "make_hatch_build_hook",
    "make_setuptools_build_ext",
    "run_build_ext_aot",
    "select_wheel_isa",
    "wheel",
]

_WHEEL_EXPORTS: frozenset[str] = frozenset(
    {
        "AOTBundle",
        "LoadedWheelAOTBundle",
        "WheelAOTBundleSpec",
        "WheelAOTManifest",
        "WheelBundleRecord",
        "WheelISAArtifact",
        "WheelISATarget",
        "build_wheel_aot_artifacts",
        "default_wheel_isa_targets",
        "hatch_hook",
        "load_wheel_aot_bundle",
        "make_hatch_build_hook",
        "make_setuptools_build_ext",
        "run_build_ext_aot",
        "select_wheel_isa",
    }
)


def __getattr__(name: str) -> object:
    if name == "StageBundle":
        from loopty.backends.stage_bundle import StageBundle

        globals()[name] = StageBundle
        return StageBundle
    if name == "wheel":
        import importlib

        mod = importlib.import_module("loopty.backends.aot.wheel")
        globals()[name] = mod
        return mod
    if name in _WHEEL_EXPORTS:
        import importlib

        mod = importlib.import_module("loopty.backends.aot.wheel")
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
