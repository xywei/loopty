"""Benchmarking, autotuning, inspection, parity verification, and launch tracing.

These development and measurement tools sit strictly above core :mod:`loopty`
and are imported explicitly via ``from loopty.perf.tools import ...`` so core
modules remain lean and dependency-free of tooling.
"""

from __future__ import annotations

import importlib
import sys
from types import ModuleType
from typing import TYPE_CHECKING, Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "BenchResult": ("loopty.perf.tools.bench", "BenchResult"),
    "CompareReport": ("loopty.perf.tools.bench", "CompareReport"),
    "CostModelReport": ("loopty.perf.cost_model", "CostModelReport"),
    "DeviceProfile": ("loopty.perf.cost_model", "DeviceProfile"),
    "HardwareBudgetReport": ("loopty.perf.budget", "HardwareBudgetReport"),
    "HardwareBudgetViolation": ("loopty.perf.budget", "HardwareBudgetViolation"),
    "InspectReport": ("loopty.perf.tools.inspect_tools", "InspectReport"),
    "LaunchRecord": ("loopty.perf.tools.launch_trace", "LaunchRecord"),
    "LaunchTracer": ("loopty.perf.tools.launch_trace", "LaunchTracer"),
    "OutputParity": ("loopty.perf.tools.inspect_tools", "OutputParity"),
    "ParityReport": ("loopty.perf.tools.inspect_tools", "ParityReport"),
    "PerfDiagnostic": ("loopty.perf.cost_model", "PerfDiagnostic"),
    "PerformanceWarning": ("loopty.perf.cost_model", "PerformanceWarning"),
    "PingPongLocalPlan": ("loopty.perf.budget", "PingPongLocalPlan"),
    "RooflineEstimate": ("loopty.perf.tools.bench", "RooflineEstimate"),
    "RoundingReport": ("loopty.perf.tools.rounding", "RoundingReport"),
    "TuneCandidate": ("loopty.perf.tools.tune", "TuneCandidate"),
    "TuneResult": ("loopty.perf.tools.tune", "TuneResult"),
    "analyze_schedule": ("loopty.perf.cost_model", "analyze_schedule"),
    "assert_hardware_budget": ("loopty.perf.budget", "assert_hardware_budget"),
    "assert_perf_budget": ("loopty.perf.cost_model", "assert_perf_budget"),
    "bench": ("loopty.perf.tools.bench", "bench"),
    "check_against_native": ("loopty.perf.tools.inspect_tools", "check_against_native"),
    "check_rounding": ("loopty.perf.tools.rounding", "check_rounding"),
    "clear_tune_cache": ("loopty.perf.tools.tune", "clear_tune_cache"),
    "compare_schedules": ("loopty.perf.tools.bench", "compare_schedules"),
    "device_fingerprint": ("loopty.perf.tools.tune", "device_fingerprint"),
    "inspect": ("loopty.perf.tools.inspect_tools", "inspect"),
    "plan_ping_pong_local": ("loopty.perf.budget", "plan_ping_pong_local"),
    "rank_schedules": ("loopty.perf.cost_model", "rank_schedules"),
    "suggest_l2_stripe_tile": ("loopty.perf.budget", "suggest_l2_stripe_tile"),
    "trace_launches": ("loopty.perf.tools.launch_trace", "trace_launches"),
    "tune": ("loopty.perf.tools.tune", "tune"),
}

__all__ = [
    "BenchResult",
    "CompareReport",
    "CostModelReport",
    "DeviceProfile",
    "HardwareBudgetReport",
    "HardwareBudgetViolation",
    "InspectReport",
    "LaunchRecord",
    "LaunchTracer",
    "OutputParity",
    "ParityReport",
    "PerfDiagnostic",
    "PerformanceWarning",
    "PingPongLocalPlan",
    "RooflineEstimate",
    "RoundingReport",
    "TuneCandidate",
    "TuneResult",
    "analyze_schedule",
    "assert_hardware_budget",
    "assert_perf_budget",
    "bench",
    "check_against_native",
    "check_rounding",
    "clear_tune_cache",
    "compare_schedules",
    "device_fingerprint",
    "inspect",
    "plan_ping_pong_local",
    "rank_schedules",
    "suggest_l2_stripe_tile",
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
    """Keep ``loopty.perf.tools.bench`` and ``loopty.perf.tools.tune`` as the functions.

    Importing ``loopty.perf.tools.bench`` or ``loopty.perf.tools.tune`` binds the
    submodule onto this package by default, which would shadow the exported
    functions of the same name. Drop that submodule attribute binding so
    ``from loopty.perf.tools import bench, tune`` always resolves to the callables
    while ``import loopty.perf.tools.bench`` still works via ``sys.modules``.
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
    from loopty.perf.budget import (
        HardwareBudgetReport,
        HardwareBudgetViolation,
        PingPongLocalPlan,
        assert_hardware_budget,
        plan_ping_pong_local,
        suggest_l2_stripe_tile,
    )
    from loopty.perf.cost_model import (
        CostModelReport,
        DeviceProfile,
        PerfDiagnostic,
        PerformanceWarning,
        analyze_schedule,
        assert_perf_budget,
        rank_schedules,
    )
    from loopty.perf.tools.bench import (
        BenchResult,
        CompareReport,
        RooflineEstimate,
        bench,
        compare_schedules,
    )
    from loopty.perf.tools.inspect_tools import (
        InspectReport,
        OutputParity,
        ParityReport,
        check_against_native,
        inspect,
    )
    from loopty.perf.tools.launch_trace import (
        LaunchRecord,
        LaunchTracer,
        trace_launches,
    )
    from loopty.perf.tools.rounding import RoundingReport, check_rounding
    from loopty.perf.tools.tune import (
        TuneCandidate,
        TuneResult,
        clear_tune_cache,
        device_fingerprint,
        tune,
    )
