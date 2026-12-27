"""loopty: loopy, with types.

Coding agents & developers: run ``loopty skill`` (or read ``loopty.skill_path()``)
for the idiomatic Loopty playbook, and ``loopty skill --zen`` for The Zen of Loopty.
"""

from __future__ import annotations

import importlib
import sys
import time
from types import ModuleType
from typing import TYPE_CHECKING
from typing import Any as _TypingAny

__version__ = "0.17.0"

#: When this process imported loopty, on the clock file times are kept in.
#: A source file changed after it may not be the code the process runs,
#: which the build cache asks (:mod:`loopty.backends.build_cache`).
_IMPORTED_NS = time.time_ns()

#: Core public top-level API, imported lazily on first use.
#: ``__all__`` is derived directly from this table (plus ``__version__``).
_CORE_EXPORTS: dict[str, str] = {
    "Access": "loopty.ir.term",
    "Arr": "loopty.ir.arr",
    "ArrType": "loopty.ir.term",
    "Bool": "lanky.prelude",
    "BufferSpec": "loopty.pipeline",
    "Complex": "lanky.prelude",
    "Const": "loopty.ir.specialize",
    "DType": "loopty.ir.specialize",
    "Derivation": "loopty.derive",
    "Dim": "lanky.terms",
    "Distinct": "loopty.ir.idx",
    "DoubleBufferedStream": "loopty.pipeline.launches",
    "Fin": "loopty.ir.idx",
    "FusedKernelResult": "loopty.schedule.fusion",
    "FusionError": "loopty.schedule.fusion",
    "IllegalCast": "loopty.schedule",
    "IllegalRewrite": "loopty.verify.rewriting",
    "IllegalStreaming": "loopty.schedule.streaming",
    "Int": "lanky.prelude",
    "Int4": "loopty.ir.layout",
    "IslOracle": "loopty.verify.oracle",
    "IslQuotaExceeded": "loopty.verify.isl_quota",
    "Kernel": "loopty.ir.kernel",
    "LaunchPlan": "loopty.pipeline.launches",
    "LayoutTransform": "loopty.ir.layout",
    "LoopStage": "loopty.pipeline",
    "MathPolicy": "loopty.backends.fast_math",
    "Nat": "lanky.prelude",
    "PerformanceWarning": "loopty.perf.cost_model",
    "Pipeline": "loopty.pipeline",
    "PrecisionBudgetError": "loopty.verify.precision",
    "PrecisionReport": "loopty.verify.precision",
    "Program": "loopty.ir.kernel",
    "QuantBlockLayout": "loopty.ir.layout",
    "Ragged": "loopty.ir.arr",
    "Real": "lanky.prelude",
    "Reduction": "loopty.ir.term",
    "RowBlockLayout": "loopty.ir.layout",
    "Rows": "loopty.backends.compiled",
    "Schedule": "loopty.schedule",
    "ScopedTemp": "loopty.ir.term",
    "Sigma": "loopty.ir.domain",
    "SliceReport": "loopty.pipeline",
    "Stage": "loopty.pipeline",
    "StagePrecisionReport": "loopty.verify.precision",
    "Stmt": "loopty.ir.term",
    "Table": "loopty.ir.table",
    "Term": "loopty.ir.term",
    "TilePackLayout": "loopty.ir.layout",
    "TraceError": "loopty.ir.trace",
    "UInt4": "loopty.ir.layout",
    "UnbuildableSchedule": "loopty.schedule",
    "WasmCompiled": "loopty.backends.wasm",
    "WasmModule": "loopty.backends.wasm",
    "Where": "loopty.ir.domain",
    "argmax": "loopty.ir.reduction",
    "argmin": "loopty.ir.reduction",
    "atomic_max": "loopty.ir.arr",
    "atomic_min": "loopty.ir.arr",
    "atomic_or": "loopty.ir.arr",
    "auto_tile": "loopty.perf.autotile",
    "compile_pipeline": "loopty.pipeline",
    "compile_wasm": "loopty.backends.wasm",
    "compile_wasm_module": "loopty.backends.wasm",
    "declare_domain": "loopty.ir.domain",
    "default_isl_max_ops": "loopty.verify.isl_quota",
    "derive": "loopty.derive",
    "dims": "lanky.terms",
    "domain_product": "loopty.ir.domain",
    "emit_code": "loopty.backends.executor",
    "emit_pipeline_c": "loopty.pipeline",
    "emit_wasm_c": "loopty.backends.wasm",
    "facts_for": "loopty.verify.typing",
    "freestanding_math_preamble": "loopty.backends.fast_math",
    "fuse_chain": "loopty.schedule.fusion",
    "fuse_kernels": "loopty.schedule.fusion",
    "invalidate_checked": "loopty.backends.device_contract",
    "isl_quota": "loopty.verify.isl_quota",
    "kernel": "loopty.ir.kernel",
    "launch_plan": "loopty.pipeline.launches",
    "layout": "loopty.ir.layout",
    "let": "loopty.math",
    "library": "loopty.ir.library",
    "math_policy_for": "loopty.backends.fast_math",
    "pipeline_from_program": "loopty.pipeline",
    "program": "loopty.ir.kernel",
    "reduce_max": "loopty.ir.reduction",
    "reduce_min": "loopty.ir.reduction",
    "reduce_sum": "loopty.ir.reduction",
    "running_max": "loopty.schedule.streaming",
    "scope": "loopty.ir.handles",
    "scratch": "loopty.ir.arr",
    "skill_path": "loopty._skill",
    "stream_batches": "loopty.pipeline.launches",
    "table": "loopty.ir.table",
    "tested": "loopty.verify.tested",
    "trace": "loopty.ir.trace",
    "trace_precision": "loopty.verify.precision",
    "upstream": "loopty.verify.upstream",
}

#: Specialized submodule-owned utilities kept lazily importable from ``loopty``
#: for backward compatibility, omitted from ``__all__`` to keep the top-level
#: surface bounded (prefer importing directly from their canonical submodules).
_COMPAT_EXPORTS: dict[str, str] = {
    # Diagnostics (canonical home: loopty.diagnose)
    "BackendDiagnosis": "loopty.diagnose",
    "BackendRun": "loopty.diagnose",
    "CastFinding": "loopty.diagnose",
    "PerfAdvice": "loopty.diagnose",
    "advise_schedule": "loopty.diagnose",
    "check_cast_safety": "loopty.diagnose",
    "diagnose_backend_miscompile": "loopty.diagnose",
    # Verification & conditioning (canonical home: loopty.verify.*)
    "ConditioningReport": "loopty.verify.precision",
    "check_conditioning": "loopty.verify.precision",
    "check_sparse_pack": "loopty.verify.precision",
    "decided_facts": "loopty.verify.typing",
    "strict": "loopty.verify.decided",
    "waive": "loopty.verify.decided",
    # Mathematical derivation & sparse packing (canonical home: loopty.derive.*)
    "EquilibratedOperator": "loopty.derive.accuracy",
    "EquilibratedOperatorPair": "loopty.derive.accuracy",
    "PackedSparseBlock": "loopty.derive.structured",
    "SparseCompressionError": "loopty.derive.structured",
    "equilibrate_operator": "loopty.derive.accuracy",
    "equilibrate_operator_pair": "loopty.derive.accuracy",
    "pack_sparse_verified": "loopty.derive.structured",
    # IR & device helpers (canonical home: loopty.ir.*)
    "AmbiguousRegionError": "loopty.ir.region_lineage",
    "DisjointWriteContract": "loopty.ir.lir_schedule",
    "LIRAffineRegionInfo": "loopty.ir.lir_schedule",
    "LIRLiftError": "loopty.ir.lir_schedule",
    "LIRSchedule": "loopty.ir.lir_schedule",
    "LIRTransformError": "loopty.ir.lir_schedule",
    "LIRTransformRecord": "loopty.ir.lir_schedule",
    "RegionHandle": "loopty.ir.region_lineage",
    "RegionLineage": "loopty.ir.region_lineage",
    "RegionLineageEdge": "loopty.ir.region_lineage",
    "RegionNotFoundError": "loopty.ir.region_lineage",
    "StaleRegionError": "loopty.ir.region_lineage",
    "lift_region_to_schedule": "loopty.ir.lir_schedule",
    "local": "loopty.ir.arr",
    "region": "loopty.ir.anchors",
    "require": "loopty.ir.size_conditions",
    "subgroup_ballot": "loopty.ir.subgroup",
    "subgroup_lane_id": "loopty.ir.subgroup",
    "subgroup_size": "loopty.ir.subgroup",
    "while_bounded": "loopty.ir.idx",
    # Backend utilities (canonical home: loopty.backends.*)
    "AOTArena": "loopty.backends.aot",
    "AOTBuildArtifact": "loopty.backends.aot",
    "AOTBuildManifest": "loopty.backends.aot",
    "AOTExternalCFunc": "loopty.backends.aot",
    "AOTExternalCModule": "loopty.backends.aot",
    "AOTExternalFuncEvidence": "loopty.backends.aot",
    "AOTExternalFuncHandle": "loopty.backends.aot",
    "AOTExternalModuleEvidence": "loopty.backends.aot",
    "AOTKernelEvidence": "loopty.backends.aot",
    "AOTKernelSpec": "loopty.backends.aot",
    "AOTLibrary": "loopty.backends.aot",
    "NotKept": "loopty.backends.native_c",
    "build_binary": "loopty.backends.aot",
    "build_library": "loopty.backends.aot",
    "c_cache_stats": "loopty.backends.c_cache",
    "clear_c_cache": "loopty.backends.c_cache",
    "clear_disk_cache": "loopty.backends.disk_cache",
    "compile_c_bundle": "loopty.backends.c_bundle",
    "disk_cache_stats": "loopty.backends.disk_cache",
    # Checked transform presets (canonical home: loopty.schedule.presets)
    "PresetReport": "loopty.schedule.presets",
    "PresetStepRecord": "loopty.schedule.presets",
    "TransformPreset": "loopty.schedule.presets",
    "apply_preset": "loopty.schedule.presets",
    "get_preset": "loopty.schedule.presets",
    "list_presets": "loopty.schedule.presets",
}

#: Release at which legacy shims (``_MOVED`` and ``_DEPRECATED_EXPORTS``) are removed.
_MOVED_UNTIL = "0.18.0"

#: Deprecated/removed relics kept importable until ``_MOVED_UNTIL`` with a
#: ``DeprecationWarning`` on access; omitted from ``__all__``.
_DEPRECATED_EXPORTS: dict[str, tuple[str, str]] = {
    "Scratch": (
        "loopty.ir.arr",
        f"loopty.Scratch (Scratch[...] in kernel parameters is deprecated and "
        f"will be removed in loopty {_MOVED_UNTIL}); declare kernel-local "
        f"arrays in the body instead as `name: Arr[...]`.",
    ),
    "when": (
        "loopty.ir.trace",
        f"loopty.when was removed in loopty 0.4 and its top-level shim will be "
        f"removed in loopty {_MOVED_UNTIL}; branch with Python's if/elif/else.",
    ),
}

#: All lazily resolved top-level names (core + compatibility + deprecated shims).
_EXPORTS: dict[str, str] = {
    **_CORE_EXPORTS,
    **_COMPAT_EXPORTS,
    **{name: mod for name, (mod, _) in _DEPRECATED_EXPORTS.items()},
}

#: Compatibility aliases, each to the exported name it stands for. ``sum`` is
#: the development API's name for ``reduce_sum``; new kernel code should use
#: ``reduce_sum``, which makes the operation's Loopty ownership explicit. It is
#: not in ``__all__``, so that ``from loopty import *`` leaves the builtin
#: ``sum`` alone.
_ALIASES = {"sum": "reduce_sum"}

#: The modules 0.15.0 had at the top of the package, by the package each is in
#: now, under the same name. Importing one by its old path still works and warns.
#: Remove this table, _MovedModules and tests/test_moved_modules.py together
#: in the release named in ``_MOVED_UNTIL`` (#741).
_MOVED = {
    name: f"loopty.{package}.{name}"
    for package, names in {
        "ir": """
            arr bytecode calls compose contract description domain flow handles
            idx interpret kernel layout library names operations promotion
            reduction source specialize table term trace xp
        """,
        "verify": """
            array_witness artifact backend_evidence claim_bounds contracts
            cooperative dataflow execution_evidence faithful hypotheses
            isl_reading materialization named obligations oracle precision
            proof_gate proofs read_equivalence read_versions reals
            reduction_endpoints reference refusal rewriting roundoff selection
            storage_evidence storage_input summands tactic_strategies tcb_gate
            tested tolerance typing unfolding upstream window
        """,
        "backends": """
            backend build_cache compiled cuda device_contract dot_isa executor
            fast_math hooks lower toolchain wasm
        """,
        "schedule": """
            affine_handles explain footprints fusion guards hoist implementation
            order precompute quantize slots storage streaming tabulate waterfall
        """,
        "pipeline": """
            blocks effects execution instructions launches out_of_core transfers
        """,
        "perf": """
            autotile autotune budget cost_model evolve profiler roofline tools
        """,
    }.items()
    for name in names.split()
}

__all__ = [
    "Access",
    "Arr",
    "ArrType",
    "Bool",
    "BufferSpec",
    "Complex",
    "Const",
    "DType",
    "Derivation",
    "Dim",
    "Distinct",
    "DoubleBufferedStream",
    "Fin",
    "FusedKernelResult",
    "FusionError",
    "IllegalCast",
    "IllegalRewrite",
    "IllegalStreaming",
    "Int",
    "Int4",
    "IslOracle",
    "IslQuotaExceeded",
    "Kernel",
    "LaunchPlan",
    "LayoutTransform",
    "LoopStage",
    "MathPolicy",
    "Nat",
    "PerformanceWarning",
    "Pipeline",
    "PrecisionBudgetError",
    "PrecisionReport",
    "Program",
    "QuantBlockLayout",
    "Ragged",
    "Real",
    "Reduction",
    "RowBlockLayout",
    "Rows",
    "Schedule",
    "ScopedTemp",
    "Sigma",
    "SliceReport",
    "Stage",
    "StagePrecisionReport",
    "Stmt",
    "Table",
    "Term",
    "TilePackLayout",
    "TraceError",
    "UInt4",
    "UnbuildableSchedule",
    "WasmCompiled",
    "WasmModule",
    "Where",
    "__version__",
    "argmax",
    "argmin",
    "atomic_max",
    "atomic_min",
    "atomic_or",
    "auto_tile",
    "compile_pipeline",
    "compile_wasm",
    "compile_wasm_module",
    "declare_domain",
    "default_isl_max_ops",
    "derive",
    "dims",
    "domain_product",
    "emit_code",
    "emit_pipeline_c",
    "emit_wasm_c",
    "facts_for",
    "freestanding_math_preamble",
    "fuse_chain",
    "fuse_kernels",
    "invalidate_checked",
    "isl_quota",
    "kernel",
    "launch_plan",
    "layout",
    "let",
    "library",
    "math_policy_for",
    "pipeline_from_program",
    "program",
    "reduce_max",
    "reduce_min",
    "reduce_sum",
    "running_max",
    "scope",
    "scratch",
    "skill_path",
    "stream_batches",
    "table",
    "tested",
    "trace",
    "trace_precision",
    "upstream",
]


def __getattr__(name: str) -> _TypingAny:
    """Import a top-level name from its module the first time it is asked for."""
    if name == "aot":
        mod = importlib.import_module("loopty.backends.aot")
        globals()[name] = mod
        return mod
    if name == "methods":
        mod = importlib.import_module("loopty.methods")
        globals()[name] = mod
        return mod
    exported = _ALIASES.get(name, name)
    module = _EXPORTS.get(exported)
    if module is None and name in _MOVED:
        return importlib.import_module(f"{__name__}.{name}")
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    if exported in _DEPRECATED_EXPORTS:
        import warnings

        _, message = _DEPRECATED_EXPORTS[exported]
        warnings.warn(message, DeprecationWarning, stacklevel=2)
    mod = importlib.import_module(module)
    if not hasattr(mod, exported):
        if module == "lanky.terms" and exported in ("Dim", "dims"):
            raise ImportError(
                f"loopty.{name} requires lanky>=0.8.0 (missing {module}.{exported})"
            )
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(mod, exported)
    if exported not in _DEPRECATED_EXPORTS:
        globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_EXPORTS, *_ALIASES, "aot", "methods"})


class _LazyModule:
    """Deferred module proxy that replaces itself in ``ns[attr]`` on first use."""

    __slots__ = ("_modname", "_ns", "_attr", "_mod")

    def __init__(self, modname: str, ns: dict[str, _TypingAny], attr: str) -> None:
        self._modname = modname
        self._ns = ns
        self._attr = attr
        self._mod: _TypingAny = None

    def __getattr__(self, name: str) -> _TypingAny:
        mod = self._mod
        if mod is None:
            mod = importlib.import_module(self._modname)
            self._mod = mod
            self._ns[self._attr] = mod
        return getattr(mod, name)


def _lazy_module(modname: str, ns: dict[str, _TypingAny], attr: str) -> _TypingAny:
    """Return a lazy module proxy bound into ``ns[attr]`` on first attribute access."""
    return _LazyModule(modname, ns, attr)


class _Package(ModuleType):
    """The ``loopty`` module, which keeps ``kernel`` and ``trace`` the functions."""

    def __setattr__(self, name: str, value: _TypingAny) -> None:
        if (
            name in _EXPORTS
            and isinstance(value, ModuleType)
            and value.__name__ in (f"{__name__}.{name}", _MOVED.get(name))
        ):
            return
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _Package


class _MovedModules:
    """Import a module of _MOVED by its old path: the same module, and a warning.

    It stands first in sys.meta_path. A moved package has the __path__ of
    its new place, where the usual finder would load loopty.tools.bench as a
    second copy of loopty.perf.tools.bench.
    """

    @staticmethod
    def find_spec(fullname: str, path: _TypingAny = None, target: _TypingAny = None):
        if not fullname.startswith("loopty."):
            return None
        _, top, *rest = fullname.split(".")
        if top not in _MOVED:
            return None
        from importlib.machinery import ModuleSpec
        from importlib.util import find_spec

        new = find_spec(".".join([_MOVED[top], *rest]))
        if new is None:
            return None
        spec = ModuleSpec(
            fullname, _MovedModules, origin=new.origin, loader_state=new.name
        )
        spec.submodule_search_locations = new.submodule_search_locations
        return spec

    @staticmethod
    def create_module(spec: _TypingAny) -> None:
        return None

    @staticmethod
    def exec_module(module: ModuleType) -> None:
        import warnings

        old, new = module.__name__, module.__spec__.loader_state
        # The line that imports it. warnings.warn(skip_file_prefixes=...) stops at
        # importlib.import_module on Python 3.12.
        frame = sys._getframe(1)
        between = ("<frozen importlib", importlib.__file__, __file__)
        while frame.f_back and frame.f_code.co_filename.startswith(between):
            frame = frame.f_back
        warnings.warn_explicit(
            f"{old} is now {new}; the old path stops working in loopty {_MOVED_UNTIL}",
            DeprecationWarning,
            frame.f_code.co_filename,
            frame.f_lineno,
            module=frame.f_globals.get("__name__"),
            registry=frame.f_globals.setdefault("__warningregistry__", {}),
        )
        # The import system returns what sys.modules holds after this.
        sys.modules[old] = importlib.import_module(new)


# Not a second time when this file is run again (importlib.reload).
if not any(getattr(f, "__name__", "") == "_MovedModules" for f in sys.meta_path):
    sys.meta_path.insert(0, _MovedModules)

if TYPE_CHECKING:
    from typing import Annotated, TypeVar

    from lanky.terms import Dim, dims

    # Expose lanky scalar sorts as standard Python type aliases so kernel
    # annotations (`a: Nat`, `c: Real`, `Annotated[Arr, Fin[n], Real]`) and
    # value-level calls (`local(Fin[n], Real)`) type-check cleanly under both
    # basedpyright/pyright and mypy without config overrides.
    type Bool = bool
    type Complex = complex
    type Int = int
    type Nat = int
    type Real = float

    from loopty._skill import skill_path
    from loopty.backends import aot as aot
    from loopty.backends.aot import (
        AOTArena as AOTArena,
    )
    from loopty.backends.aot import (
        AOTBuildArtifact as AOTBuildArtifact,
    )
    from loopty.backends.aot import (
        AOTBuildManifest as AOTBuildManifest,
    )
    from loopty.backends.aot import (
        AOTExternalCFunc as AOTExternalCFunc,
    )
    from loopty.backends.aot import (
        AOTExternalCModule as AOTExternalCModule,
    )
    from loopty.backends.aot import (
        AOTExternalFuncEvidence as AOTExternalFuncEvidence,
    )
    from loopty.backends.aot import (
        AOTExternalFuncHandle as AOTExternalFuncHandle,
    )
    from loopty.backends.aot import (
        AOTExternalModuleEvidence as AOTExternalModuleEvidence,
    )
    from loopty.backends.aot import (
        AOTKernelEvidence as AOTKernelEvidence,
    )
    from loopty.backends.aot import (
        AOTKernelSpec as AOTKernelSpec,
    )
    from loopty.backends.aot import (
        AOTLibrary as AOTLibrary,
    )
    from loopty.backends.aot import (
        build_binary as build_binary,
    )
    from loopty.backends.aot import (
        build_library as build_library,
    )
    from loopty.backends.c_bundle import compile_c_bundle as compile_c_bundle
    from loopty.backends.c_cache import (
        c_cache_stats as c_cache_stats,
    )
    from loopty.backends.c_cache import (
        clear_c_cache as clear_c_cache,
    )
    from loopty.backends.compiled import Rows
    from loopty.backends.device_contract import invalidate_checked
    from loopty.backends.disk_cache import (
        clear_disk_cache as clear_disk_cache,
    )
    from loopty.backends.disk_cache import (
        disk_cache_stats as disk_cache_stats,
    )
    from loopty.backends.executor import emit_code
    from loopty.backends.fast_math import (
        MathPolicy,
        freestanding_math_preamble,
        math_policy_for,
    )
    from loopty.backends.native_c import NotKept as NotKept
    from loopty.backends.wasm import (
        WasmCompiled,
        WasmModule,
        compile_wasm,
        compile_wasm_module,
        emit_wasm_c,
    )
    from loopty.derive import Derivation, derive
    from loopty.derive.accuracy import (
        EquilibratedOperator as EquilibratedOperator,
    )
    from loopty.derive.accuracy import (
        EquilibratedOperatorPair as EquilibratedOperatorPair,
    )
    from loopty.derive.accuracy import (
        equilibrate_operator as equilibrate_operator,
    )
    from loopty.derive.accuracy import (
        equilibrate_operator_pair as equilibrate_operator_pair,
    )
    from loopty.derive.structured import (
        PackedSparseBlock as PackedSparseBlock,
    )
    from loopty.derive.structured import (
        SparseCompressionError as SparseCompressionError,
    )
    from loopty.derive.structured import (
        pack_sparse_verified as pack_sparse_verified,
    )
    from loopty.diagnose import (
        BackendDiagnosis as BackendDiagnosis,
    )
    from loopty.diagnose import (
        BackendRun as BackendRun,
    )
    from loopty.diagnose import (
        CastFinding as CastFinding,
    )
    from loopty.diagnose import (
        PerfAdvice as PerfAdvice,
    )
    from loopty.diagnose import (
        advise_schedule as advise_schedule,
    )
    from loopty.diagnose import (
        check_cast_safety as check_cast_safety,
    )
    from loopty.diagnose import (
        diagnose_backend_miscompile as diagnose_backend_miscompile,
    )
    from loopty.ir.arr import (
        Arr,
        Ragged,
        atomic_max,
        atomic_min,
        atomic_or,
        scratch,
    )
    from loopty.ir.arr import Scratch as Scratch
    from loopty.ir.arr import local as local
    from loopty.ir.domain import Sigma, Where, declare_domain, domain_product
    from loopty.ir.handles import scope
    from loopty.ir.idx import Distinct, Fin
    from loopty.ir.idx import while_bounded as while_bounded
    from loopty.ir.kernel import Kernel, Program, kernel, program
    from loopty.ir.layout import (
        Int4,
        LayoutTransform,
        QuantBlockLayout,
        RowBlockLayout,
        TilePackLayout,
        UInt4,
        layout,
    )
    from loopty.ir.library import library
    from loopty.ir.lir_schedule import (
        DisjointWriteContract as DisjointWriteContract,
    )
    from loopty.ir.lir_schedule import (
        LIRAffineRegionInfo as LIRAffineRegionInfo,
    )
    from loopty.ir.lir_schedule import (
        LIRLiftError as LIRLiftError,
    )
    from loopty.ir.lir_schedule import (
        LIRSchedule as LIRSchedule,
    )
    from loopty.ir.lir_schedule import (
        LIRTransformError as LIRTransformError,
    )
    from loopty.ir.lir_schedule import (
        LIRTransformRecord as LIRTransformRecord,
    )
    from loopty.ir.lir_schedule import (
        lift_region_to_schedule as lift_region_to_schedule,
    )
    from loopty.ir.reduction import argmax, argmin, reduce_max, reduce_min, reduce_sum
    from loopty.ir.size_conditions import require as require
    from loopty.ir.specialize import DType
    from loopty.ir.subgroup import (
        subgroup_ballot as subgroup_ballot,
    )
    from loopty.ir.subgroup import (
        subgroup_lane_id as subgroup_lane_id,
    )
    from loopty.ir.subgroup import (
        subgroup_size as subgroup_size,
    )
    from loopty.ir.table import Table, table
    from loopty.ir.term import Access, ArrType, Reduction, ScopedTemp, Stmt, Term
    from loopty.ir.trace import TraceError, trace
    from loopty.math import let
    from loopty.perf.cost_model import PerformanceWarning
    from loopty.pipeline import (
        BufferSpec,
        LoopStage,
        Pipeline,
        SliceReport,
        Stage,
        compile_pipeline,
        emit_pipeline_c,
        pipeline_from_program,
    )
    from loopty.pipeline.launches import (
        DoubleBufferedStream,
        LaunchPlan,
        launch_plan,
        stream_batches,
    )
    from loopty.schedule import IllegalCast, Schedule, UnbuildableSchedule
    from loopty.schedule.fusion import (
        FusedKernelResult,
        FusionError,
        fuse_chain,
        fuse_kernels,
    )
    from loopty.schedule.presets import (
        PresetReport as PresetReport,
    )
    from loopty.schedule.presets import (
        PresetStepRecord as PresetStepRecord,
    )
    from loopty.schedule.presets import (
        TransformPreset as TransformPreset,
    )
    from loopty.schedule.presets import (
        apply_preset as apply_preset,
    )
    from loopty.schedule.presets import (
        get_preset as get_preset,
    )
    from loopty.schedule.presets import (
        list_presets as list_presets,
    )
    from loopty.schedule.streaming import IllegalStreaming, running_max
    from loopty.verify.decided import strict as strict
    from loopty.verify.decided import waive as waive
    from loopty.verify.isl_quota import IslQuotaExceeded, default_isl_max_ops, isl_quota
    from loopty.verify.oracle import IslOracle
    from loopty.verify.precision import (
        ConditioningReport as ConditioningReport,
    )
    from loopty.verify.precision import (
        check_conditioning as check_conditioning,
    )
    from loopty.verify.precision import (
        check_sparse_pack as check_sparse_pack,
    )
    from loopty.verify.rewriting import IllegalRewrite
    from loopty.verify.tested import tested
    from loopty.verify.typing import decided_facts as decided_facts
    from loopty.verify.typing import facts_for
    from loopty.verify.upstream import upstream

    _ConstT = TypeVar("_ConstT")
    Const = Annotated[_ConstT, "Const"]

    sum = reduce_sum
