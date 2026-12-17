"""loopty: loopy, with types.

loopty is loop + ty, for types: a typed polyhedral layer over loopy
(https://github.com/inducer/loopy). Kernels are decorated Python functions. Their
bodies run natively under plain ``python`` as the reference implementation and
are traced under loopty to build a typed term; nothing is parsed, because
annotations are evaluated and bodies are executed once against a generic point.

Types are isl objects. A statement's type is its iteration domain (an isl set)
together with its read, write, and accumulation footprints (isl maps), so type
checking is emptiness, subset, and bijectivity, and dependences are derived by
flow analysis rather than declared. Index types include ragged, dependent shapes,
so CSR-style data is a dependent sum and disjointness and in-bounds facts come
from the shape rather than from offset arithmetic. Loop transformations are casts
along bijections: any transformation may be applied, and a small isl checker
either accepts it or rejects it with a concrete pair of statement instances.
loopy generates the code (C, OpenCL, CUDA).

loopty is the first plugin for its sister project lanky (a Python-hosted proof
language over Lean 4; https://github.com/xywei/lanky): loopty's typing rules emit
facts into lanky's ledger, its isl oracle decides the Presburger ones, and the
residual obligations become lanky claims.

Status: in development, and honest about it; the README's status list is the
long form. A decorated kernel runs natively on numpy, traces to a term, states
its obligations as facts that ``lanky check`` prints with the oracle that
decided each one, lowers through loopy, and runs on the C target with its
result compared against the Python body at the tolerance its types state. Each
schedule step is checked as a cast and refused with a witness pair when it
would reorder a dependence, and asked separately whether the target can build
it at all. What is not here: a dependent sum deeper than two axes, and any
execution on a device from a development machine.

``import loopty`` imports nothing but this module. Each name below comes from its
own module the first time it is used, so the import costs no loopy and no islpy,
and a file that defines kernels and runs them natively never imports loopy.
islpy arrives with the first name that needs the tracer, such as ``kernel``.
"""

from __future__ import annotations

import importlib
import sys
import time
from types import ModuleType
from typing import TYPE_CHECKING, Any

__version__ = "0.10.0"

#: When this process imported loopty, on the clock file times are kept in.
#: A source file changed after it may not be the code the process runs,
#: which the build cache asks (:mod:`loopty.build_cache`).
_IMPORTED_NS = time.time_ns()

#: The module each top-level name is defined in, imported on first use.
_EXPORTS = {
    "Access": "loopty.term",
    "Arr": "loopty.arr",
    "BenchResult": "loopty.bench",
    "CompareReport": "loopty.bench",
    "Scratch": "loopty.arr",
    "ArrType": "loopty.term",
    "Const": "loopty.specialize",
    "DType": "loopty.specialize",
    "Dim": "lanky.terms",
    "Distinct": "loopty.idx",
    "Fin": "loopty.idx",
    "IllegalCast": "loopty.schedule",
    "IllegalRewrite": "loopty.rewriting",
    "IllegalStreaming": "loopty.streaming",
    "InspectReport": "loopty.inspect_tools",
    "IslOracle": "loopty.oracle",
    "Kernel": "loopty.kernel",
    "LaunchRecord": "loopty.launch_trace",
    "LaunchTracer": "loopty.launch_trace",
    "OutputParity": "loopty.inspect_tools",
    "ParityReport": "loopty.inspect_tools",
    "Program": "loopty.kernel",
    "Ragged": "loopty.arr",
    "RaggedFamily": "loopty.arr",
    "Reduction": "loopty.term",
    "RooflineEstimate": "loopty.bench",
    "Rows": "loopty.compiled",
    "Schedule": "loopty.schedule",
    "ScopedTemp": "loopty.term",
    "Sigma": "loopty.domain",
    "Stmt": "loopty.term",
    "Table": "loopty.table",
    "Term": "loopty.term",
    "TraceError": "loopty.trace",
    "TuneCandidate": "loopty.tune",
    "TuneResult": "loopty.tune",
    "UnbuildableSchedule": "loopty.schedule",
    "Where": "loopty.domain",
    "argmax": "loopty.reduction",
    "argmin": "loopty.reduction",
    "atomic_max": "loopty.arr",
    "atomic_min": "loopty.arr",
    "atomic_or": "loopty.arr",
    "bench": "loopty.bench",
    "clear_tune_cache": "loopty.tune",
    "compact": "loopty.algorithms",
    "compact_indices": "loopty.algorithms",
    "compare_schedules": "loopty.bench",
    "csr_bin": "loopty.algorithms",
    "declare_domain": "loopty.domain",
    "device_fingerprint": "loopty.tune",
    "dims": "lanky.terms",
    "domain_product": "loopty.domain",
    "facts_for": "loopty.typing",
    "invalidate_checked": "loopty.device_contract",
    "kernel": "loopty.kernel",
    "last_event": "loopty.compiled",
    "layout": "loopty.layout",
    "let": "loopty.math",
    "library": "loopty.library",
    "program": "loopty.kernel",
    "reduce_max": "loopty.reduction",
    "reduce_min": "loopty.reduction",
    "reduce_sum": "loopty.reduction",
    "running_max": "loopty.streaming",
    "scan_sum": "loopty.algorithms",
    "scope": "loopty.handles",
    "scratch": "loopty.arr",
    "store": "loopty.arr",
    "table": "loopty.table",
    "tested": "loopty.tested",
    "trace": "loopty.trace",
    "trace_launches": "loopty.launch_trace",
    "tune": "loopty.tune",
    "upstream": "loopty.upstream",
    # Removed in 0.4: kept importable so that using it raises with the if to
    # write (loopty.trace.when).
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
    "ArrType",
    "Arr",
    "BenchResult",
    "CompareReport",
    "Const",
    "DType",
    "Dim",
    "Scratch",
    "Distinct",
    "Fin",
    "IllegalCast",
    "IllegalRewrite",
    "IllegalStreaming",
    "InspectReport",
    "IslOracle",
    "Kernel",
    "LaunchRecord",
    "LaunchTracer",
    "OutputParity",
    "ParityReport",
    "Program",
    "Ragged",
    "RaggedFamily",
    "Reduction",
    "RooflineEstimate",
    "Rows",
    "Schedule",
    "ScopedTemp",
    "Sigma",
    "Stmt",
    "Table",
    "Term",
    "TraceError",
    "TuneCandidate",
    "TuneResult",
    "UnbuildableSchedule",
    "Where",
    "__version__",
    "argmax",
    "argmin",
    "atomic_max",
    "atomic_min",
    "atomic_or",
    "bench",
    "clear_tune_cache",
    "compact",
    "compact_indices",
    "compare_schedules",
    "csr_bin",
    "declare_domain",
    "device_fingerprint",
    "dims",
    "domain_product",
    "facts_for",
    "invalidate_checked",
    "kernel",
    "last_event",
    "layout",
    "let",
    "library",
    "program",
    "reduce_max",
    "reduce_min",
    "reduce_sum",
    "running_max",
    "scan_sum",
    "scope",
    "scratch",
    "store",
    "table",
    "tested",
    "trace",
    "trace_launches",
    "tune",
    "upstream",
    "when",
]


def __getattr__(name: str) -> Any:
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


class _Package(ModuleType):
    """The ``loopty`` module, which keeps ``kernel`` and ``trace`` the functions.

    Both names are also submodules, and importing a submodule binds it on its
    package under its own name. That used to happen before this module bound
    the functions, which it did eagerly. Now the submodule can be imported
    first, and lanky's plugin discovery does exactly that before it imports a
    kernel file, so ``from loopty import kernel`` would give the module and
    ``@kernel`` would fail. That one binding is dropped here, and the name is
    looked up through :func:`__getattr__` as every other one is.
    """

    def __setattr__(self, name: str, value: Any) -> None:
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

    from lanky.terms import Dim, dims

    from loopty.algorithms import compact, compact_indices, csr_bin, scan_sum
    from loopty.arr import (
        Ragged,
        RaggedFamily,
        atomic_max,
        atomic_min,
        atomic_or,
        scratch,
        store,
    )
    from loopty.bench import (
        BenchResult,
        CompareReport,
        RooflineEstimate,
        bench,
        compare_schedules,
    )
    from loopty.compiled import Rows, last_event
    from loopty.device_contract import invalidate_checked
    from loopty.domain import Sigma, Where, declare_domain, domain_product
    from loopty.handles import scope
    from loopty.inspect_tools import InspectReport, OutputParity, ParityReport
    from loopty.kernel import Kernel, Program, kernel, program
    from loopty.launch_trace import LaunchRecord, LaunchTracer, trace_launches
    from loopty.layout import layout
    from loopty.library import library
    from loopty.math import let
    from loopty.oracle import IslOracle
    from loopty.reduction import argmax, argmin, reduce_max, reduce_min, reduce_sum
    from loopty.rewriting import IllegalRewrite
    from loopty.schedule import IllegalCast, Schedule, UnbuildableSchedule
    from loopty.specialize import DType
    from loopty.streaming import IllegalStreaming, running_max
    from loopty.table import Table, table
    from loopty.term import Access, ArrType, Reduction, ScopedTemp, Stmt, Term
    from loopty.tested import tested
    from loopty.trace import TraceError, trace, when
    from loopty.tune import (
        TuneCandidate,
        TuneResult,
        clear_tune_cache,
        device_fingerprint,
        tune,
    )
    from loopty.typing import facts_for
    from loopty.upstream import upstream

    _ConstT = TypeVar("_ConstT")
    Const = Annotated[_ConstT, "Const"]
    # Dependent index/array annotation constructors accept symbolic value
    # expressions (Dim, Fin[n + 1], RaggedSpec, DType) inside [...]; exposing
    # them as Any keeps downstream kernel signatures clean under mypy/pyright
    # while runtime constructors (Arr.zeros, Arr.ragged, Fin.loop) remain usable.
    Arr: Any
    Scratch: Any
    Fin: Any
    Distinct: Any

    sum = reduce_sum
