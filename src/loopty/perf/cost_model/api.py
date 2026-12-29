"""Public cost-model entry points: schedule analysis, ranking, budgets, and warnings."""

from __future__ import annotations

import warnings
from collections.abc import (
    Iterable,
    Mapping,
)
from typing import Any

from loopty.backends.hooks import PerformanceWarning
from loopty.backends.protocol import get_target_caps

from .analyze import analyze_tunit
from .profiles import (
    PERF_WARNINGS_ENV,
    CostModelReport,
    DeviceProfile,
    PerfDiagnostic,
    _perf_warnings_disabled,
    resolve_device_profile,
)


def _unbuildable_report(
    *, kernel_name: str, target: str, device: DeviceProfile, reason: str
) -> CostModelReport:
    warn = PerfDiagnostic(
        "UNBUILDABLE_SCHEDULE",
        "high",
        f"Schedule is not buildable: {reason}",
        reason,
        "Adjust the schedule or target constraints so it builds.",
    )
    is_gpu = device.kind == "gpu"
    return CostModelReport(
        kernel_name,
        target,
        device,
        None,
        0,
        0,
        0,
        0 if is_gpu else None,
        0.0 if is_gpu else None,
        0,
        0,
        0,
        0,
        0,
        None,
        None,
        None,
        float("-inf"),
        (warn,),
        buildable=False,
        error=reason,
    )


def _aggregate_phase_reports(
    kernel_name: str, target: str, device: DeviceProfile, reports: list[CostModelReport]
) -> CostModelReport:
    if not reports:
        return _unbuildable_report(
            kernel_name=kernel_name,
            target=target,
            device=device,
            reason="empty multi-phase schedule",
        )
    if len(reports) == 1:
        return reports[0]
    if unb := [r for r in reports if not r.buildable]:
        return _unbuildable_report(
            kernel_name=kernel_name,
            target=target,
            device=device,
            reason="; ".join(r.error or "unbuildable phase" for r in unb),
        )

    def _opt(attr: str, fn: Any) -> Any:
        vals = [v for r in reports if (v := getattr(r, attr)) is not None]
        return fn(vals) if vals else None

    all_flops = [
        r.estimated_flops_per_wg
        for r in reports
        if r.estimated_flops_per_wg is not None
    ]
    all_bytes = [
        r.estimated_global_bytes_per_wg
        for r in reports
        if r.estimated_global_bytes_per_wg is not None
    ]
    tot_flops = sum(all_flops) if len(all_flops) == len(reports) else None
    tot_bytes = sum(all_bytes) if len(all_bytes) == len(reports) else None

    seen: set[tuple[str, str]] = set()
    merged_warnings: list[PerfDiagnostic] = []
    for r in reports:
        for w in r.warnings:
            if (key := (w.code, w.summary)) not in seen:
                seen.add(key)
                merged_warnings.append(w)

    return CostModelReport(
        kernel_name=kernel_name,
        target=target,
        device=device,
        wg_size=_opt("wg_size", min),
        local_mem_bytes=max(r.local_mem_bytes for r in reports),
        private_mem_bytes=max(r.private_mem_bytes for r in reports),
        estimated_registers_per_item=max(
            r.estimated_registers_per_item for r in reports
        ),
        estimated_wgs_per_sm=_opt("estimated_wgs_per_sm", min),
        estimated_occupancy_pct=_opt("estimated_occupancy_pct", min),
        barrier_count=sum(r.barrier_count for r in reports),
        coalesced_global_reads=sum(r.coalesced_global_reads for r in reports),
        strided_global_reads=sum(r.strided_global_reads for r in reports),
        coalesced_global_writes=sum(r.coalesced_global_writes for r in reports),
        strided_global_writes=sum(r.strided_global_writes for r in reports),
        estimated_flops_per_wg=tot_flops,
        estimated_global_bytes_per_wg=tot_bytes,
        arithmetic_intensity=(tot_flops / tot_bytes)
        if (tot_flops is not None and tot_bytes is not None and tot_bytes > 0)
        else None,
        score=min(r.score for r in reports),
        warnings=tuple(merged_warnings),
        buildable=True,
        error=None,
        estimated_v128_regs=_opt("estimated_v128_regs", max),
        estimated_memory_mb=_opt("estimated_memory_mb", max),
        vectorized_loops=sum(r.vectorized_loops for r in reports),
        unvectorized_reductions=sum(r.unvectorized_reductions for r in reports),
        warp_tail_waste_pct=_opt("warp_tail_waste_pct", max),
    )


def analyze_schedule(
    schedule_or_compiled: Any,
    *,
    device: DeviceProfile | str | Any | None = None,
    shape_hints: Mapping[str, int] | None = None,
    max_memory_mb: float | None = None,
) -> CostModelReport:
    """Statically analyze a Loopty schedule or compiled kernel in < 1 ms."""
    from loopty.backends.compiled import (
        AdaptiveCompiled,
        Compiled,
        PolymorphicCompiled,
        _choose_wg_tile,
    )
    from loopty.backends.fast_math import math_policy_for
    from loopty.pipeline.launches import LaunchPlan, _MultiPhaseCompiled
    from loopty.schedule import Schedule

    if isinstance(schedule_or_compiled, CostModelReport):
        return schedule_or_compiled
    if isinstance(schedule_or_compiled, PolymorphicCompiled):
        raise TypeError(
            "Cannot analyze an unspecialized PolymorphicCompiled directly; "
            "call compiled.specialize(...) first."
        )
    if isinstance(schedule_or_compiled, Compiled):
        return analyze_tunit(
            schedule_or_compiled._kernel,
            kernel_name=schedule_or_compiled._term.name,
            target=schedule_or_compiled._target,
            device=device if device is not None else schedule_or_compiled._device,
            shape_hints=shape_hints,
            exactness=math_policy_for(
                schedule_or_compiled._term, target=schedule_or_compiled._target
            ).exactness,
            max_memory_mb=max_memory_mb,
        )
    if isinstance(schedule_or_compiled, AdaptiveCompiled):
        tile = _choose_wg_tile(
            schedule_or_compiled._device,
            None,
            None,
            prefer_inner=schedule_or_compiled._prefer_inner,
            target_wg=schedule_or_compiled._target_wg,
        )
        return analyze_schedule(
            schedule_or_compiled._get_variant(tile),
            device=device if device is not None else schedule_or_compiled._device,
            shape_hints=shape_hints,
            max_memory_mb=max_memory_mb,
        )
    if isinstance(schedule_or_compiled, _MultiPhaseCompiled):
        dev_in = (
            device
            if device is not None
            else getattr(schedule_or_compiled._phases[0], "_device", None)
        )
        profile = resolve_device_profile(dev_in, target=schedule_or_compiled._target)
        return _aggregate_phase_reports(
            schedule_or_compiled._term.name,
            schedule_or_compiled._target,
            profile,
            [
                analyze_schedule(
                    p,
                    device=profile,
                    shape_hints=shape_hints,
                    max_memory_mb=max_memory_mb,
                )
                for p in schedule_or_compiled._phases
            ],
        )
    if isinstance(schedule_or_compiled, LaunchPlan):
        sched = schedule_or_compiled._checked_schedule()
        return analyze_tunit(
            schedule_or_compiled._unit,
            kernel_name=sched.term.name,
            target=sched.target,
            device=resolve_device_profile(device, target=sched.target),
            shape_hints=shape_hints,
            exactness=math_policy_for(sched).exactness,
            max_memory_mb=max_memory_mb,
        )
    if isinstance(schedule_or_compiled, Schedule):
        if getattr(schedule_or_compiled.source, "is_generic", False):
            raise TypeError(
                "Cannot analyze a generic Schedule with unbound DType/Const "
                "parameters; call schedule.specialize(...) first."
            )
        target = schedule_or_compiled.target
        profile = resolve_device_profile(device, target=target)
        ok, reason = schedule_or_compiled.buildable
        if not ok:
            return _unbuildable_report(
                kernel_name=schedule_or_compiled.term.name,
                target=target,
                device=profile,
                reason=reason or "unbuildable schedule",
            )
        tunit = schedule_or_compiled.kernel
        if target == "opencl":
            from loopty.backends.lower import lower_opencl_vector_axes

            tunit = lower_opencl_vector_axes(tunit)
        return analyze_tunit(
            tunit,
            kernel_name=schedule_or_compiled.term.name,
            target=target,
            device=profile,
            shape_hints=shape_hints,
            exactness=math_policy_for(schedule_or_compiled).exactness,
            max_memory_mb=max_memory_mb,
        )
    if hasattr(schedule_or_compiled, "callables_table") or hasattr(
        schedule_or_compiled, "default_entrypoint"
    ):
        return analyze_tunit(
            schedule_or_compiled,
            target="opencl",
            device=device,
            shape_hints=shape_hints,
            max_memory_mb=max_memory_mb,
        )
    raise TypeError(
        "analyze_schedule expects a Schedule, Compiled, LaunchPlan, or "
        f"TranslationUnit, got {type(schedule_or_compiled).__name__}"
    )


def rank_schedules(
    candidates: Mapping[str, Any] | Iterable[tuple[str, Any]] | Iterable[Any],
    *,
    device: DeviceProfile | str | Any | None = None,
    shape_hints: Mapping[str, int] | None = None,
    max_memory_mb: float | None = None,
) -> list[tuple[str, CostModelReport]]:
    """Rank candidate schedules by predicted throughput (highest score first)."""
    if isinstance(candidates, Mapping):
        pairs = [(str(k), v) for k, v in candidates.items()]
    else:
        pairs = [
            (item[0], item[1])
            if (isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str))
            else (f"candidate_{idx}", item)
            for idx, item in enumerate(candidates)
        ]

    evaluated: list[tuple[str, CostModelReport]] = []
    for label, cand in pairs:
        try:
            report = analyze_schedule(
                cand,
                device=device,
                shape_hints=shape_hints,
                max_memory_mb=max_memory_mb,
            )
        except Exception as exc:  # noqa: BLE001
            target = getattr(cand, "target", "opencl")
            report = _unbuildable_report(
                kernel_name=getattr(getattr(cand, "term", None), "name", label),
                target=target,
                device=resolve_device_profile(device, target=target),
                reason=f"{type(exc).__name__}: {exc}",
            )
        evaluated.append((label, report))

    evaluated.sort(key=lambda item: (item[1].buildable, item[1].score), reverse=True)
    return evaluated


def assert_perf_budget(
    report_or_sched: CostModelReport | Any,
    *,
    max_local_bytes: int | None = None,
    max_private_bytes: int | None = None,
    min_occupancy_pct: float | None = None,
    max_strided_reads: int | None = None,
    max_strided_writes: int | None = None,
    max_barriers: int | None = None,
    max_v128_regs: int | None = None,
    max_memory_mb: float | None = None,
    allow_warnings: bool = True,
    device: DeviceProfile | str | Any | None = None,
    shape_hints: Mapping[str, int] | None = None,
) -> CostModelReport:
    """Assert that a schedule or :class:`CostModelReport` stays within perf budgets."""
    report = (
        report_or_sched
        if isinstance(report_or_sched, CostModelReport)
        else analyze_schedule(
            report_or_sched,
            device=device,
            shape_hints=shape_hints,
            max_memory_mb=max_memory_mb,
        )
    )
    failures: list[str] = []
    if not report.buildable:
        failures.append(f"schedule is not buildable ({report.error})")
    for val, limit, label, unit in (
        (report.local_mem_bytes, max_local_bytes, "__local memory", " B"),
        (report.private_mem_bytes, max_private_bytes, "__private memory", " B"),
        (report.strided_global_reads, max_strided_reads, "strided global reads", ""),
        (report.strided_global_writes, max_strided_writes, "strided global writes", ""),
        (report.barrier_count, max_barriers, "barrier count", ""),
    ):
        if limit is not None and val > limit:
            failures.append(f"{label} {val}{unit} exceeds budget {limit}{unit}")
    if min_occupancy_pct is not None:
        if report.estimated_occupancy_pct is None:
            failures.append(
                f"estimated occupancy is unknown (required >= {min_occupancy_pct:.1f}%)"
                "; pass shape_hints or a GPU DeviceProfile"
            )
        elif report.estimated_occupancy_pct < min_occupancy_pct:
            failures.append(
                f"estimated occupancy {report.estimated_occupancy_pct:.1f}% is below "
                f"budget {min_occupancy_pct:.1f}% (wg_size={report.wg_size}, "
                f"__local={report.local_mem_bytes} B, "
                f"est_regs={report.estimated_registers_per_item})"
            )
    if max_v128_regs is not None:
        if report.estimated_v128_regs is None:
            failures.append(
                f"estimated v128 registers is unknown (budget <= {max_v128_regs}); "
                "pass a Wasm DeviceProfile (e.g. device='wasm_simd128')"
            )
        elif report.estimated_v128_regs > max_v128_regs:
            failures.append(
                f"estimated v128 registers {report.estimated_v128_regs} "
                f"exceeds budget {max_v128_regs}"
            )
    if max_memory_mb is not None:
        if report.estimated_memory_mb is None:
            failures.append(
                f"estimated linear memory is unknown (budget <= {max_memory_mb:.2f} "
                "MB); pass shape_hints to resolve symbolic array shapes"
            )
        elif report.estimated_memory_mb > max_memory_mb:
            failures.append(
                f"estimated linear memory {report.estimated_memory_mb:.2f} MB "
                f"exceeds budget {max_memory_mb:.2f} MB"
            )
    if not allow_warnings and report.warnings:
        codes = ", ".join(w.code for w in report.warnings)
        failures.append(
            f"unexpected performance warning(s) with allow_warnings=False: {codes}"
        )

    if failures:
        lines = [
            f"Performance budget violated for {report.kernel_name} "
            f"({report.device.name}):",
            *(f"  * {f}" for f in failures),
        ]
        if report.warnings:
            lines.extend(
                ["Static diagnostics:", *(f"  - {w}" for w in report.warnings)]
            )
        raise AssertionError("\n".join(lines))
    return report


def emit_perf_warnings_for_kernel(
    t_unit: Any,
    *,
    target: str,
    device: Any = None,
    kernel_name: str | None = None,
    stacklevel: int = 3,
) -> CostModelReport | None:
    """Run fast static analysis once per compiled GPU core and warn on high cliffs."""
    if _perf_warnings_disabled() or not get_target_caps(target).is_gpu:
        return None
    try:
        profile = resolve_device_profile(device, target=target)
        if profile.kind != "gpu":
            return None
        report = analyze_tunit(
            t_unit, kernel_name=kernel_name, target=target, device=profile
        )
    except Exception:  # noqa: BLE001
        return None
    if high := report.high_warnings:
        warnings.warn(
            "\n".join(
                [
                    f"loopty static cost model detected {len(high)} high-severity "
                    f"performance cliff(s) in {report.kernel_name!r} on "
                    f"{profile.name} ({report.summary_line()}):",
                    *(f"  - {w}" for w in high),
                    f"Suppress with {PERF_WARNINGS_ENV}=1 or "
                    'warnings.filterwarnings("ignore", category=PerformanceWarning).',
                ]
            ),
            PerformanceWarning,
            stacklevel=stacklevel,
        )
    return report
