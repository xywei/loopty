"""Verified cost-guided schedule autotuner.

Prunes large candidate spaces statically via :func:`loopty.cost_model.analyze_schedule`
after rejecting any ``IllegalCast`` / ``UnbuildableSchedule`` candidates without
compilation, then compiles and benchmarks only the top-``K`` verified schedules
live against :class:`~loopty.profiler.CalibratedDevice` with roofline-aware
early stopping.

This module sits in core :mod:`loopty` with zero top-level imports of
``loopy``, ``islpy``, ``pyopencl``, or ``loopty.tools``.
"""

from __future__ import annotations

import itertools
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from loopty.profiler import (
    CalibratedDevice,
    ProfileReport,
    calibrate_device,
    profile_kernel,
)

__all__ = [
    "AutotuneResult",
    "AutotuneSpace",
    "AutotuneTrial",
    "autotune",
]


@dataclass(frozen=True)
class AutotuneSpace:
    """Discrete Cartesian search space of schedule parameters.

    May be constructed from a mapping or keyword arguments::

        AutotuneSpace({"tile_i": (8, 16, 32), "simd": (False, True)})
        AutotuneSpace(tile_i=(8, 16, 32), simd=(False, True))
    """

    params: dict[str, tuple[Any, ...]] = field(default_factory=dict)

    def __init__(
        self,
        params: Mapping[str, Sequence[Any]] | None = None,
        **kwargs: Sequence[Any],
    ) -> None:
        merged: dict[str, tuple[Any, ...]] = {}
        if params is not None:
            for k, vals in params.items():
                merged[str(k)] = tuple(vals)
        for k, vals in kwargs.items():
            merged[str(k)] = tuple(vals)
        for k, tup in merged.items():
            if not tup:
                raise ValueError(f"AutotuneSpace axis {k!r} must be non-empty")
        object.__setattr__(self, "params", merged)

    def __len__(self) -> int:
        if not self.params:
            return 1
        total = 1
        for vals in self.params.values():
            total *= len(vals)
        return total

    def candidates(self, max_candidates: int | None = None) -> list[dict[str, Any]]:
        """Enumerate deterministic candidate configs (capped by ``max_candidates``)."""
        if not self.params:
            return [{}]
        keys = list(self.params.keys())
        value_lists = [self.params[k] for k in keys]
        out: list[dict[str, Any]] = []
        for combo in itertools.product(*value_lists):
            out.append(dict(zip(keys, combo, strict=True)))
            if max_candidates is not None and len(out) >= max_candidates:
                break
        return out


@dataclass(frozen=True)
class AutotuneTrial:
    """Audit record for a single candidate configuration."""

    config: dict[str, Any]
    # "benchmarked", "pruned", "rejected_illegal_cast",
    # "rejected_unbuildable", "rejected_error"
    status: str
    reason: str = ""
    static_score: float | None = None
    median_ms: float | None = None
    roofline_fraction: float | None = None
    profile: ProfileReport | None = None


@dataclass(frozen=True)
class AutotuneResult:
    """Result of verified cost-guided schedule autotuning."""

    best_config: dict[str, Any]
    best_schedule: Any
    best_compiled: Any
    best_ms: float
    baseline_ms: float | None
    speedup: float | None
    best_profile: ProfileReport
    device: CalibratedDevice
    trials: tuple[AutotuneTrial, ...]
    stopped_early: bool = False
    stop_reason: str = ""

    @property
    def n_benchmarked(self) -> int:
        return sum(1 for t in self.trials if t.status == "benchmarked")

    @property
    def n_pruned(self) -> int:
        return sum(1 for t in self.trials if t.status == "pruned")

    @property
    def n_rejected(self) -> int:
        return sum(1 for t in self.trials if t.status.startswith("rejected_"))

    def summary(self) -> str:
        """Render a concise Markdown summary and full trial audit table."""
        sp_s = f"{self.speedup:.2f}x" if self.speedup is not None else "n/a"
        base_s = f"{self.baseline_ms:.3f} ms" if self.baseline_ms is not None else "n/a"
        rf_pct = (
            f"{100.0 * self.best_profile.roofline_fraction:.1f}%"
            if self.best_profile.roofline_fraction is not None
            else "n/a"
        )
        lines = [
            f"### Autotune Result (`{self.best_profile.name}` on "
            f"`{self.device.device_label}`)",
            "",
            f"- Best config: `{self.best_config}`",
            f"- Best median: **{self.best_ms:.3f} ms** (baseline: {base_s}, "
            f"speedup: **{sp_s}**, roofline: {rf_pct})",
            f"- Search audit: **{len(self.trials)}** total = "
            f"**{self.n_benchmarked}** benchmarked, "
            f"**{self.n_pruned}** statically pruned, "
            f"**{self.n_rejected}** statically rejected",
        ]
        if self.stopped_early:
            lines.append(f"- Early stop: {self.stop_reason}")
        lines.extend(
            [
                "",
                "| # | Config | Status | Static Score | Med ms | Reason |",
                "| ---: | --- | --- | ---: | ---: | --- |",
            ]
        )
        for idx, tr in enumerate(self.trials, start=1):
            sc_s = f"{tr.static_score:.2f}" if tr.static_score is not None else "-"
            ms_s = f"{tr.median_ms:.3f}" if tr.median_ms is not None else "-"
            reason_s = tr.reason.splitlines()[0][:64] if tr.reason else ""
            lines.append(
                f"| {idx} | `{tr.config}` | {tr.status} | {sc_s} | {ms_s} | "
                f"{reason_s} |"
            )
        return "\n".join(lines)


def _default_kernel_builder(
    kernel_obj: Any, target: str
) -> Callable[[dict[str, Any]], Any]:
    """Build a schedule for a ``@kernel`` from generic config keys."""
    from loopty.schedule import Schedule

    term = kernel_obj.term
    last_stmt = term.stmts[-1]
    out_name = last_stmt.assignee.array
    out_inames = tuple(last_stmt.inames)

    def _build(cfg: dict[str, Any]) -> Any:
        sched = Schedule(kernel_obj, target=target)
        out_handle = getattr(kernel_obj, out_name)

        # Optional tile splitting: `tile_<axis>` or `tile` on outermost axis
        split_axes: list[str] = []
        for axis in out_inames:
            factor = cfg.get(f"tile_{axis}")
            if factor is not None and int(factor) > 1:
                sched = sched.split(getattr(out_handle, axis), int(factor))
                split_axes.append(axis)
        if (
            "tile" in cfg
            and cfg["tile"] is not None
            and int(cfg["tile"]) > 1
            and out_inames
        ):
            axis0 = out_inames[0]
            if axis0 not in split_axes:
                sched = sched.split(getattr(out_handle, axis0), int(cfg["tile"]))
                split_axes.append(axis0)

        # Optional parallelization on C target
        if target == "c" and cfg.get("parallel"):
            par_axis = cfg.get("parallel_axis") or (
                out_inames[0] if out_inames else None
            )
            if par_axis is not None:
                h = getattr(out_handle, par_axis)
                loop = h.outer if par_axis in split_axes else h
                sched = sched.parallel(loop)

        # Optional SIMD vectorization on C target
        if target == "c" and (cfg.get("vectorize") or cfg.get("simd")):
            vec_axis = cfg.get("simd_axis") or (out_inames[-1] if out_inames else None)
            if vec_axis is not None:
                h = getattr(out_handle, vec_axis)
                loop = h.inner if vec_axis in split_axes else h
                sched = sched.simd(loop)

        # Optional unrolling
        unroll = cfg.get("unroll")
        if unroll and out_inames:
            unr_axis = cfg.get("unroll_axis") or out_inames[-1]
            h = getattr(out_handle, unr_axis)
            loop = h.inner if unr_axis in split_axes else h
            if isinstance(unroll, bool):
                if unr_axis in split_axes:
                    sched = sched.tag({loop: "unr"})
            elif isinstance(unroll, int) and unroll > 1:
                if unr_axis not in split_axes:
                    sched = sched.split(h, int(unroll))
                    loop = h.inner
                sched = sched.tag({loop: "unr"})

        # Optional Split-K on first reduction loop
        split_k = cfg.get("split_k")
        if split_k is not None and int(split_k) > 1:
            red_axes = [
                iname
                for iname in getattr(out_handle, "_reduction_inames", ())
            ]
            if red_axes:
                sched = sched.split_reduce(
                    getattr(out_handle, red_axes[0]), parts=int(split_k)
                )

        if target == "c" and cfg.get("host_isa", True):
            sched = sched.with_host_isa()
        return sched

    return _build


def _static_rank_score(
    sched: Any, target: str, *, flops: float | None = None
) -> tuple[bool, float, str]:
    """Return ``(ok, score, reason)`` via cost model without compiling."""
    from loopty.cost_model import PerformanceWarning, analyze_schedule

    ok_build, build_reason = sched.buildable
    if not ok_build:
        return False, -1e9, build_reason

    non_deriv_refuted = [
        f
        for f in sched.facts()
        if f.status.value == "refuted" and f.kind != "derivation"
    ]
    if non_deriv_refuted:
        return False, -1e9, f"refuted obligation: {non_deriv_refuted[0].kind}"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PerformanceWarning)
        rep = analyze_schedule(sched)

    if not rep.buildable:
        return False, -1e9, rep.error or "cost model marked unbuildable"

    score = float(rep.score)
    if target == "c":
        # Inspect actual Loopy iname tags and schedule history so static ranking
        # genuinely distinguishes parallel, SIMD, unrolled, and tiled C schedules.
        score += 5.0 * float(rep.vectorized_loops) - 2.0 * float(
            rep.unvectorized_reductions
        )
        code = getattr(sched, "_code", None)
        if code is not None:
            entry = code.default_entrypoint
            has_omp = False
            has_simd = False
            has_unr = False
            for iname_obj in entry.inames.values():
                for tag in iname_obj.tags:
                    tname = type(tag).__name__
                    tlow = tname.lower()
                    if "hostthreads" in tlow or (
                        "openmp" in tlow and "simd" not in tlow
                    ):
                        has_omp = True
                    elif "simd" in tlow or "vectorize" in tlow:
                        has_simd = True
                    elif "unroll" in tlow:
                        has_unr = True
            history = " ".join(str(step) for step in getattr(sched, "history", ()))
            if "simd(" in history:
                has_simd = True
            if "parallel(" in history:
                has_omp = True
            if has_omp:
                # Guard against OpenMP thread-pool wakeup overhead on tiny workloads
                score += 8.0 if (flops is None or flops >= 2.0e7) else -2.0
            if has_simd:
                score += 12.0
            if has_unr:
                score += 2.0
        else:
            history = " ".join(str(step) for step in getattr(sched, "history", ()))
        if "with_host_isa" in history:
            score += 3.0
        if "expand_reduction" in history:
            score += 12.0
        if "split(" in history:
            score += 2.0
    return True, score, ""


def _compile_runnable(runnable: Any, *, target: str, queue: Any) -> Any:
    if target == "opencl":
        return runnable.compiled(queue)
    return runnable.compiled()


def autotune(
    kernel_or_builder: Any,
    inputs: Mapping[str, Any],
    *,
    space: AutotuneSpace,
    target: str = "c",
    queue: Any = None,
    top_k: int = 5,
    max_candidates: int = 32,
    stop_roofline_fraction: float = 0.75,
    min_improvement: float = 0.05,
    device_profile: CalibratedDevice | None = None,
    flops: float | None = None,
    bytes_moved: float | None = None,
    warmup: int = 2,
    repeats: int = 5,
    baseline_schedule: Any = None,
) -> AutotuneResult:
    """Verified, cost-model-pruned autotuning over ``space``.

    1. Builds each candidate schedule and statically rejects ``IllegalCast``,
       ``UnbuildableSchedule``, or refuted obligations before any compilation.
    2. Ranks valid survivors via :func:`loopty.cost_model.analyze_schedule`
       and prunes all but the top ``top_k``.
    3. Compiles and benchmarks only the top ``top_k`` against
       :class:`~loopty.profiler.CalibratedDevice`, stopping early when
       ``roofline_fraction >= stop_roofline_fraction`` or after marginal gain
       plateaus below ``min_improvement``.
    """
    from loopty.cost_model import PerformanceWarning
    from loopty.schedule import IllegalCast, Schedule, UnbuildableSchedule

    eff_target = "cuda" if (target == "cuda" or target.startswith("cuda:")) else target
    is_kernel = hasattr(kernel_or_builder, "term") and not isinstance(
        kernel_or_builder, Schedule
    )
    builder: Callable[[dict[str, Any]], Any] = (
        _default_kernel_builder(kernel_or_builder, target)
        if is_kernel
        else kernel_or_builder
    )
    dev = (
        device_profile
        if device_profile is not None
        else calibrate_device(eff_target, device=queue)
    )

    # Optional baseline timing for speedup reporting
    baseline_ms: float | None = None
    base_sched = baseline_schedule
    if base_sched is None and is_kernel:
        base_sched = Schedule(kernel_or_builder, target=target)
    if base_sched is not None and getattr(base_sched, "buildable", (False, ""))[0]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PerformanceWarning)
            base_prof = profile_kernel(
                base_sched,
                inputs,
                target=eff_target,
                queue=queue,
                device_profile=dev,
                flops=flops,
                bytes_moved=bytes_moved,
                warmup=warmup,
                repeats=repeats,
            )
            baseline_ms = base_prof.median_ms

    # Stage 1: build + static verification + cost-model scoring (zero compiles)
    rejected_trials: list[AutotuneTrial] = []
    survivors: list[tuple[float, int, dict[str, Any], Any, Any]] = []
    for idx, cfg in enumerate(space.candidates(max_candidates=max_candidates)):
        try:
            built = builder(cfg)
            if isinstance(built, tuple) and len(built) == 2:
                sched, plan = built
            else:
                sched, plan = built, None
        except IllegalCast as exc:
            rejected_trials.append(
                AutotuneTrial(cfg, "rejected_illegal_cast", str(exc))
            )
            continue
        except UnbuildableSchedule as exc:
            rejected_trials.append(
                AutotuneTrial(cfg, "rejected_unbuildable", str(exc))
            )
            continue
        except Exception as exc:  # noqa: BLE001
            rejected_trials.append(AutotuneTrial(cfg, "rejected_error", str(exc)))
            continue

        ok_static, score, reason = _static_rank_score(sched, eff_target, flops=flops)
        if not ok_static:
            rejected_trials.append(
                AutotuneTrial(cfg, "rejected_unbuildable", reason)
            )
            continue
        survivors.append((score, idx, cfg, sched, plan))

    if not survivors:
        reasons = "; ".join(
            f"{t.config}: {t.status} ({t.reason})" for t in rejected_trials[:5]
        )
        raise RuntimeError(
            f"autotune found 0 valid schedules out of {len(rejected_trials)} "
            f"candidates: {reasons}"
        )

    # Highest static score first (stable tie-break by original index)
    survivors.sort(key=lambda item: (-item[0], item[1]))
    selected = survivors[: max(1, top_k)]
    pruned = survivors[max(1, top_k) :]

    trials: list[AutotuneTrial] = []
    for score, _idx, cfg, _sched, _plan in pruned:
        trials.append(
            AutotuneTrial(
                config=cfg,
                status="pruned",
                reason="below static top_k cutoff",
                static_score=score,
            )
        )

    # Stage 2: compile & benchmark top_k with roofline & plateau early stopping
    best_entry: tuple[dict[str, Any], Any, Any, ProfileReport] | None = None
    stopped_early = False
    stop_reason = ""
    no_improve_streak = 0

    for pos, (score, _idx, cfg, sched, plan) in enumerate(selected):
        if stopped_early:
            trials.append(
                AutotuneTrial(
                    config=cfg,
                    status="pruned",
                    reason=f"skipped after early stop ({stop_reason})",
                    static_score=score,
                )
            )
            continue

        runnable = plan if plan is not None else sched
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", PerformanceWarning)
                comp = _compile_runnable(runnable, target=eff_target, queue=queue)
                prof = profile_kernel(
                    comp,
                    inputs,
                    target=eff_target,
                    queue=queue,
                    device_profile=dev,
                    flops=flops,
                    bytes_moved=bytes_moved,
                    warmup=warmup,
                    repeats=repeats,
                )
        except Exception as exc:  # noqa: BLE001
            trials.append(
                AutotuneTrial(
                    config=cfg,
                    status="rejected_error",
                    reason=str(exc),
                    static_score=score,
                )
            )
            continue

        if baseline_ms is None:
            baseline_ms = prof.median_ms

        trials.append(
            AutotuneTrial(
                config=cfg,
                status="benchmarked",
                static_score=score,
                median_ms=prof.median_ms,
                roofline_fraction=prof.roofline_fraction,
                profile=prof,
            )
        )

        if best_entry is None:
            best_entry = (cfg, sched, comp, prof)
            no_improve_streak = 0
        else:
            prev_best_ms = best_entry[3].median_ms
            rel_gain = (prev_best_ms - prof.median_ms) / max(prev_best_ms, 1e-12)
            if prof.median_ms < prev_best_ms:
                best_entry = (cfg, sched, comp, prof)
            if rel_gain >= min_improvement:
                no_improve_streak = 0
            else:
                no_improve_streak += 1

        # Roofline early stop
        if (
            prof.roofline_fraction is not None
            and prof.roofline_fraction >= stop_roofline_fraction
        ):
            stopped_early = True
            stop_reason = (
                f"reached {100.0 * prof.roofline_fraction:.1f}% of calibrated "
                f"roofline (>= {100.0 * stop_roofline_fraction:.0f}%)"
            )
        elif pos >= 2 and no_improve_streak >= 2:
            stopped_early = True
            stop_reason = (
                f"marginal improvement < {100.0 * min_improvement:.1f}% "
                "for 2 consecutive candidates"
            )

    trials.extend(rejected_trials)
    if best_entry is None:
        raise RuntimeError(
            "autotune: all top_k candidates failed during compilation/run"
        )

    best_cfg, best_sched, best_comp, best_prof = best_entry
    speedup = (
        baseline_ms / best_prof.median_ms
        if baseline_ms is not None and best_prof.median_ms > 0
        else None
    )
    return AutotuneResult(
        best_config=best_cfg,
        best_schedule=best_sched,
        best_compiled=best_comp,
        best_ms=best_prof.median_ms,
        baseline_ms=baseline_ms,
        speedup=speedup,
        best_profile=best_prof,
        device=dev,
        trials=tuple(trials),
        stopped_early=stopped_early,
        stop_reason=stop_reason,
    )
