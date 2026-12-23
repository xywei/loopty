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

__version__ = "0.15.0"

#: When this process imported loopty, on the clock file times are kept in.
#: A source file changed after it may not be the code the process runs,
#: which the build cache asks (:mod:`loopty.build_cache`).
_IMPORTED_NS = time.time_ns()

#: The module each top-level name is defined in, imported on first use.
_EXPORTS = {
    "Access": "loopty.term",
    "Arr": "loopty.arr",
    "ArrType": "loopty.term",
    "Bool": "lanky.prelude",
    "BufferSpec": "loopty.pipeline",
    "Complex": "lanky.prelude",
    "Const": "loopty.specialize",
    "DType": "loopty.specialize",
    "Derivation": "loopty.derive",
    "Dim": "lanky.terms",
    "Distinct": "loopty.idx",
    "DoubleBufferedStream": "loopty.launches",
    "Fin": "loopty.idx",
    "FusedKernelResult": "loopty.fusion",
    "FusionError": "loopty.fusion",
    "IllegalCast": "loopty.schedule",
    "IllegalRewrite": "loopty.rewriting",
    "IllegalStreaming": "loopty.streaming",
    "Int": "lanky.prelude",
    "Int4": "loopty.layout",
    "IslOracle": "loopty.oracle",
    "IslQuotaExceeded": "loopty._isl_quota",
    "Kernel": "loopty.kernel",
    "LaunchPlan": "loopty.launches",
    "LayoutTransform": "loopty.layout",
    "LoopStage": "loopty.pipeline",
    "MathPolicy": "loopty.fast_math",
    "Nat": "lanky.prelude",
    "PerformanceWarning": "loopty.cost_model",
    "Pipeline": "loopty.pipeline",
    "PrecisionBudgetError": "loopty.precision",
    "PrecisionReport": "loopty.precision",
    "Program": "loopty.kernel",
    "QuantBlockLayout": "loopty.layout",
    "Ragged": "loopty.arr",
    "Real": "lanky.prelude",
    "Reduction": "loopty.term",
    "RowBlockLayout": "loopty.layout",
    "Rows": "loopty.compiled",
    "Schedule": "loopty.schedule",
    "ScopedTemp": "loopty.term",
    # Deprecated in 0.15: kept importable for downstream callers until removal,
    # omitted from __all__. Use body-level `name: Arr[...]` local declarations.
    "Scratch": "loopty.arr",
    "Sigma": "loopty.domain",
    "SliceReport": "loopty.pipeline",
    "Stage": "loopty.pipeline",
    "StagePrecisionReport": "loopty.precision",
    "Stmt": "loopty.term",
    "Table": "loopty.table",
    "Term": "loopty.term",
    "TilePackLayout": "loopty.layout",
    "TraceError": "loopty.trace",
    "UInt4": "loopty.layout",
    "UnbuildableSchedule": "loopty.schedule",
    "WasmCompiled": "loopty.wasm",
    "WasmModule": "loopty.wasm",
    "Where": "loopty.domain",
    "argmax": "loopty.reduction",
    "argmin": "loopty.reduction",
    "atomic_max": "loopty.arr",
    "atomic_min": "loopty.arr",
    "atomic_or": "loopty.arr",
    "auto_tile": "loopty.autotile",
    "clear_disk_cache": "loopty._disk_cache",
    "compile_pipeline": "loopty.pipeline",
    "compile_wasm": "loopty.wasm",
    "compile_wasm_module": "loopty.wasm",
    # Importable, and not in __all__, which is held to its present size.
    "decided_facts": "loopty.typing",
    "declare_domain": "loopty.domain",
    "default_isl_max_ops": "loopty._isl_quota",
    "derive": "loopty.derive",
    "dims": "lanky.terms",
    "disk_cache_stats": "loopty._disk_cache",
    "domain_product": "loopty.domain",
    "emit_code": "loopty.executor",
    "emit_pipeline_c": "loopty.pipeline",
    "emit_wasm_c": "loopty.wasm",
    "facts_for": "loopty.typing",
    "freestanding_math_preamble": "loopty.fast_math",
    "fuse_chain": "loopty.fusion",
    "fuse_kernels": "loopty.fusion",
    "invalidate_checked": "loopty.device_contract",
    "isl_quota": "loopty._isl_quota",
    "kernel": "loopty.kernel",
    "launch_plan": "loopty.launches",
    "layout": "loopty.layout",
    "let": "loopty.math",
    "library": "loopty.library",
    "math_policy_for": "loopty.fast_math",
    "pipeline_from_program": "loopty.pipeline",
    "program": "loopty.kernel",
    "reduce_max": "loopty.reduction",
    "reduce_min": "loopty.reduction",
    "reduce_sum": "loopty.reduction",
    # Importable, and not in __all__, which is held to its present size.
    "require": "loopty.size_conditions",
    "running_max": "loopty.streaming",
    "scope": "loopty.handles",
    "scratch": "loopty.arr",
    "skill_path": "loopty._skill",
    "stream_batches": "loopty.launches",
    "table": "loopty.table",
    "tested": "loopty.tested",
    "trace": "loopty.trace",
    "trace_precision": "loopty.precision",
    "upstream": "loopty.upstream",
    # Removed in 0.4: kept importable so that using it raises with the if to
    # write (loopty.trace.when), but omitted from __all__.
    "when": "loopty.trace",
}

#: Compatibility aliases, each to the exported name it stands for. ``sum`` is
#: the development API's name for ``reduce_sum``; new kernel code should use
#: ``reduce_sum``, which makes the operation's Loopty ownership explicit. It is
#: not in ``__all__``, so that ``from loopty import *`` leaves the builtin
#: ``sum`` alone.
_ALIASES = {"sum": "reduce_sum"}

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
    exported = _ALIASES.get(name, name)
    module = _EXPORTS.get(exported)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(module)
    if not hasattr(mod, exported):
        if module == "lanky.terms" and exported in ("Dim", "dims"):
            raise ImportError(
                f"loopty.{name} requires lanky>=0.8.0 (missing {module}.{exported})"
            )
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(mod, exported)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_EXPORTS, *_ALIASES})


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
            and value.__name__ == f"{__name__}.{name}"
        ):
            return
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _Package

if TYPE_CHECKING:
    from typing import Annotated, TypeVar

    from lanky.prelude import Bool, Complex, Int, Nat, Real
    from lanky.terms import Dim, dims

    from loopty._disk_cache import (
        clear_disk_cache as clear_disk_cache,
    )
    from loopty._disk_cache import (
        disk_cache_stats as disk_cache_stats,
    )
    from loopty._isl_quota import IslQuotaExceeded, default_isl_max_ops, isl_quota
    from loopty._skill import skill_path
    from loopty.arr import (
        Ragged,
        atomic_max,
        atomic_min,
        atomic_or,
        scratch,
    )
    from loopty.compiled import Rows
    from loopty.cost_model import PerformanceWarning
    from loopty.derive import Derivation, derive
    from loopty.device_contract import invalidate_checked
    from loopty.domain import Sigma, Where, declare_domain, domain_product
    from loopty.executor import emit_code
    from loopty.fast_math import (
        MathPolicy,
        freestanding_math_preamble,
        math_policy_for,
    )
    from loopty.fusion import (
        FusedKernelResult,
        FusionError,
        fuse_chain,
        fuse_kernels,
    )
    from loopty.handles import scope
    from loopty.kernel import Kernel, Program, kernel, program
    from loopty.launches import (
        DoubleBufferedStream,
        LaunchPlan,
        launch_plan,
        stream_batches,
    )
    from loopty.layout import (
        Int4,
        LayoutTransform,
        QuantBlockLayout,
        RowBlockLayout,
        TilePackLayout,
        UInt4,
        layout,
    )
    from loopty.library import library
    from loopty.math import let
    from loopty.oracle import IslOracle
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
    from loopty.reduction import argmax, argmin, reduce_max, reduce_min, reduce_sum
    from loopty.rewriting import IllegalRewrite
    from loopty.schedule import IllegalCast, Schedule, UnbuildableSchedule
    from loopty.size_conditions import require as require
    from loopty.specialize import DType
    from loopty.streaming import IllegalStreaming, running_max
    from loopty.table import Table, table
    from loopty.term import Access, ArrType, Reduction, ScopedTemp, Stmt, Term
    from loopty.tested import tested
    from loopty.trace import TraceError, trace
    from loopty.typing import decided_facts as decided_facts
    from loopty.typing import facts_for
    from loopty.upstream import upstream
    from loopty.wasm import (
        WasmCompiled,
        WasmModule,
        compile_wasm,
        compile_wasm_module,
        emit_wasm_c,
    )

    _ConstT = TypeVar("_ConstT")
    Const = Annotated[_ConstT, "Const"]
    # Dependent index/array annotation constructors accept symbolic value
    # expressions (Dim, Fin[n + 1], RaggedSpec, DType) inside [...]; exposing
    # them as Any keeps downstream kernel signatures clean under mypy/pyright
    # while runtime constructors (Arr.zeros, Arr.ragged, Fin.loop) remain usable.
    Arr: _TypingAny
    Scratch: _TypingAny
    Fin: _TypingAny
    Distinct: _TypingAny

    sum = reduce_sum
