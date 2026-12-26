"""Compiler-bug bisector, cast-signedness verifier, and static performance advisor.

Provides three diagnostic tools built on Loopty's ``Term`` IR, ISL polyhedral
domains, and multi-backend lowering:

1. :func:`check_cast_safety` — statically proves non-negativity of unsigned
   casts and unsigned/``Nat`` subtractions via ISL, producing concrete domain
   boundary counterexamples when an expression can go negative.
2. :func:`diagnose_backend_miscompile` — runs a timeout-guarded differential
   matrix across ``(python_ref, c_O0, c_O3, opencl_O0, opencl_default)`` to
   classify optimizer miscompiles, backend codegen bugs, compiler hangs,
   floating-point numeric drift, and specification bugs.
3. :func:`advise_schedule` — statically audits schedules for cache set-aliasing
   strides, indirect inner-loop gathers/scatters, GPU ``__local`` occupancy
   cliffs, uncached per-launch contract checks, and hoistable loop-invariant
   subexpressions.
"""

from __future__ import annotations

from ._common import (
    AdviceList,
    BackendDiagnosis,
    BackendRun,
    CastFinding,
    CastStatus,
    DiagnosisClass,
    FindingList,
    PerfAdvice,
    RunStatus,
    Severity,
    format_report,
)
from .advisor import advise_schedule
from .cast_safety import check_cast_safety
from .miscompile import DEFAULT_BACKENDS, diagnose_backend_miscompile

__all__ = [
    "AdviceList",
    "BackendDiagnosis",
    "BackendRun",
    "CastFinding",
    "CastStatus",
    "DEFAULT_BACKENDS",
    "DiagnosisClass",
    "FindingList",
    "PerfAdvice",
    "Severity",
    "advise_schedule",
    "check_cast_safety",
    "diagnose_backend_miscompile",
    "format_report",
]

_INTERNAL_REEXPORTS = (RunStatus,)
