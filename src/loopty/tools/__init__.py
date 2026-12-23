"""Benchmarking, autotuning, inspection, parity verification, and launch tracing.

These development and measurement tools sit strictly above core :mod:`loopty`
and are imported explicitly via ``from loopty.tools import ...`` so core
modules remain lean and dependency-free of tooling.
"""

from __future__ import annotations

import importlib
import sys
from types import ModuleType
from typing import TYPE_CHECKING, Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "BenchResult": ("loopty.tools.bench", "BenchResult"),
    "CompareReport": ("loopty.tools.bench", "CompareReport"),
    "CostModelReport": ("loopty.cost_model", "CostModelReport"),
    "DeviceProfile": ("loopty.cost_model", "DeviceProfile"),
    "InspectReport": ("loopty.tools.inspect_tools", "InspectReport"),
    "LaunchRecord": ("loopty.tools.launch_trace", "LaunchRecord"),
    "LaunchTracer": ("loopty.tools.launch_trace", "LaunchTracer"),
    "OutputParity": ("loopty.tools.inspect_tools", "OutputParity"),
    "ParityReport": ("loopty.tools.inspect_tools", "ParityReport"),
    "PerfDiagnostic": ("loopty.cost_model", "PerfDiagnostic"),
    "PerformanceWarning": ("loopty.cost_model", "PerformanceWarning"),
    "RooflineEstimate": ("loopty.tools.bench", "RooflineEstimate"),
    "RoundingReport": ("loopty.tools.rounding", "RoundingReport"),
    "TuneCandidate": ("loopty.tools.tune", "TuneCandidate"),
    "TuneResult": ("loopty.tools.tune", "TuneResult"),
    "analyze_schedule": ("loopty.cost_model", "analyze_schedule"),
    "assert_perf_budget": ("loopty.cost_model", "assert_perf_budget"),
    "bench": ("loopty.tools.bench", "bench"),
    "check_against_native": ("loopty.tools.inspect_tools", "check_against_native"),
    "check_rounding": ("loopty.tools.rounding", "check_rounding"),
    "clear_tune_cache": ("loopty.tools.tune", "clear_tune_cache"),
    "compare_schedules": ("loopty.tools.bench", "compare_schedules"),
    "device_fingerprint": ("loopty.tools.tune", "device_fingerprint"),
    "inspect": ("loopty.tools.inspect_tools", "inspect"),
    "rank_schedules": ("loopty.cost_model", "rank_schedules"),
    "trace_launches": ("loopty.tools.launch_trace", "trace_launches"),
    "tune": ("loopty.tools.tune", "tune"),
}

__all__ = [
    "BenchResult",
    "CompareReport",
    "CostModelReport",
    "DeviceProfile",
    "InspectReport",
    "LaunchRecord",
    "LaunchTracer",
    "OutputParity",
    "ParityReport",
    "PerfDiagnostic",
    "PerformanceWarning",
    "RooflineEstimate",
    "RoundingReport",
    "TuneCandidate",
    "TuneResult",
    "analyze_schedule",
    "assert_perf_budget",
    "bench",
    "check_against_native",
    "check_rounding",
    "clear_tune_cache",
    "compare_schedules",
    "device_fingerprint",
    "inspect",
    "rank_schedules",
    "trace_launches",
    "tune",
]


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    mod = importlib.import_module(module_name)
    value = getattr(mod, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_EXPORTS})


class _ToolsPackage(ModuleType):
    """Keep ``loopty.tools.bench`` and ``loopty.tools.tune`` as the functions.

    Importing ``loopty.tools.bench`` or ``loopty.tools.tune`` binds the
    submodule onto this package by default, which would shadow the exported
    functions of the same name. Drop that submodule attribute binding so
    ``from loopty.tools import bench, tune`` always resolves to the callables
    while ``import loopty.tools.bench`` still works via ``sys.modules``.
    """

    def __setattr__(self, name: str, value: Any) -> None:
        if (
            name in _EXPORTS
            and isinstance(value, ModuleType)
            and value.__name__ == f"{__name__}.{name}"
        ):
            return
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _ToolsPackage


if TYPE_CHECKING:
    from loopty.cost_model import (
        CostModelReport,
        DeviceProfile,
        PerfDiagnostic,
        PerformanceWarning,
        analyze_schedule,
        assert_perf_budget,
        rank_schedules,
    )
    from loopty.tools.bench import (
        BenchResult,
        CompareReport,
        RooflineEstimate,
        bench,
        compare_schedules,
    )
    from loopty.tools.inspect_tools import (
        InspectReport,
        OutputParity,
        ParityReport,
        check_against_native,
        inspect,
    )
    from loopty.tools.launch_trace import LaunchRecord, LaunchTracer, trace_launches
    from loopty.tools.rounding import RoundingReport, check_rounding
    from loopty.tools.tune import (
        TuneCandidate,
        TuneResult,
        clear_tune_cache,
        device_fingerprint,
        tune,
    )
