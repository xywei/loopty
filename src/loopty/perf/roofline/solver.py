"""Whole-solver / multi-kernel Amdahl roofline analysis."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from loopty.perf.roofline.analysis import (
    analyze_roofline,
)
from loopty.perf.roofline.profiles import (
    HardwareProfile,
    resolve_hardware_profile,
)
from loopty.perf.roofline.types import (
    RooflineReport,
)


@dataclass(frozen=True)
class SolverStage:
    """One kernel stage in a multi-kernel solver for whole-solver Amdahl analysis."""

    name: str
    schedule: Any
    shapes: Mapping[str, int] | None = None
    n_launches: int = 1
    weight: float = 1.0
    code: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(f"SolverStage.name must be non-empty, got {self.name!r}")
        if (
            isinstance(self.n_launches, bool)
            or not isinstance(self.n_launches, int)
            or self.n_launches < 0
        ):
            raise ValueError(
                f"SolverStage.n_launches must be an int >= 0, got {self.n_launches!r}"
            )
        if isinstance(self.weight, bool) or float(self.weight) < 0.0:
            raise ValueError(f"SolverStage.weight must be >= 0.0, got {self.weight!r}")


@dataclass(frozen=True)
class SolverStageAnalysis:
    """Per-stage roofline, launch overhead, Amdahl share, and speedup projection."""

    name: str
    n_launches: int
    weight: float
    report: RooflineReport
    kernel_body_time_us: float
    total_kernel_time_us: float
    total_launch_overhead_us: float
    total_stage_time_us: float
    amdahl_fraction_pct: float
    launch_overhead_pct: float
    launch_dominated: bool
    stage_potential_speedup: float
    projected_solver_speedup: float
    bottleneck: str
    recommendation: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kernel_name": self.report.kernel_name,
            "n_launches": self.n_launches,
            "weight": float(self.weight),
            "kernel_body_time_us": round(self.kernel_body_time_us, 4),
            "total_kernel_time_us": round(self.total_kernel_time_us, 4),
            "total_launch_overhead_us": round(self.total_launch_overhead_us, 4),
            "total_stage_time_us": round(self.total_stage_time_us, 4),
            "amdahl_fraction_pct": round(self.amdahl_fraction_pct, 3),
            "launch_overhead_pct": round(self.launch_overhead_pct, 3),
            "launch_dominated": self.launch_dominated,
            "roofline_fraction": round(self.report.roofline_fraction, 4),
            "warp_tail_waste_pct": (
                round(self.report.warp_tail_waste_pct, 3)
                if self.report.warp_tail_waste_pct is not None
                else None
            ),
            "stage_potential_speedup": round(self.stage_potential_speedup, 3),
            "projected_solver_speedup": round(self.projected_solver_speedup, 4),
            "bottleneck": self.bottleneck,
            "recommendation": self.recommendation,
        }


@dataclass(frozen=True)
class SolverRooflineReport:
    """Whole-solver multi-kernel Amdahl roofline and launch-overhead report."""

    target: str
    profile: HardwareProfile
    launch_overhead_us: float
    stages: tuple[SolverStageAnalysis, ...]
    total_kernel_time_us: float
    total_launch_overhead_us: float
    total_time_us: float
    total_launches: int
    launch_overhead_fraction_pct: float
    launch_dominated_stages: tuple[str, ...]
    optimization_ranking: tuple[SolverStageAnalysis, ...]
    projected_combined_speedup: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "profile": self.profile.name,
            "launch_overhead_us": float(self.launch_overhead_us),
            "total_kernel_time_us": round(self.total_kernel_time_us, 4),
            "total_launch_overhead_us": round(self.total_launch_overhead_us, 4),
            "total_time_us": round(self.total_time_us, 4),
            "total_launches": self.total_launches,
            "launch_overhead_fraction_pct": round(self.launch_overhead_fraction_pct, 3),
            "launch_dominated_stages": list(self.launch_dominated_stages),
            "projected_combined_speedup": round(self.projected_combined_speedup, 4),
            "stages": [s.to_dict() for s in self.stages],
            "optimization_ranking": [
                {
                    "rank": idx + 1,
                    "name": s.name,
                    "amdahl_fraction_pct": round(s.amdahl_fraction_pct, 3),
                    "stage_potential_speedup": round(s.stage_potential_speedup, 3),
                    "projected_solver_speedup": round(s.projected_solver_speedup, 4),
                    "bottleneck": s.bottleneck,
                    "recommendation": s.recommendation,
                }
                for idx, s in enumerate(self.optimization_ranking)
            ],
        }

    def summary(self) -> str:
        lines = [
            f"### SolverRooflineReport on `{self.profile.name}` "
            f"(target=`{self.target}`)",
            f"- **Total predicted wall time**: `{self.total_time_us:,.2f} us` "
            f"(kernel: `{self.total_kernel_time_us:,.2f} us`, launch overhead: "
            f"`{self.total_launch_overhead_us:,.2f} us` = "
            f"**{self.launch_overhead_fraction_pct:.1f}%** across "
            f"`{self.total_launches}` launches @ "
            f"`{self.launch_overhead_us:.1f} us/launch`)",
            f"- **Projected combined speedup**: "
            f"**{self.projected_combined_speedup:.2f}x**",
            "",
            "| Stage | Launches | Kernel (us) | Launch (us) | Total (us) | "
            "Amdahl % | Launch % | Bottleneck | Est. Solver Speedup |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |",
        ]
        for s in self.stages:
            flag = " [LAUNCH-DOM]" if s.launch_dominated else ""
            lines.append(
                f"| `{s.name}` | {s.n_launches} | {s.total_kernel_time_us:,.2f} | "
                f"{s.total_launch_overhead_us:,.2f} | {s.total_stage_time_us:,.2f} | "
                f"{s.amdahl_fraction_pct:.1f}% | {s.launch_overhead_pct:.1f}% | "
                f"`{s.bottleneck}`{flag} | {s.projected_solver_speedup:.2f}x |"
            )
        if self.launch_dominated_stages:
            dom_s = ", ".join(f"`{n}`" for n in self.launch_dominated_stages)
            lines.extend(
                [
                    "",
                    f"> **Launch-Overhead Dominated Stages**: {dom_s} "
                    "(>= 50% of stage time spent in kernel launch overhead; "
                    "batch across levels/pairs or fuse launches).",
                ]
            )
        lines.extend(["", "#### Top Whole-Solver Optimization Targets"])
        for rank, s in enumerate(self.optimization_ranking[:5], start=1):
            lines.append(
                f"{rank}. **`{s.name}`** (`{s.amdahl_fraction_pct:.1f}%` of solver, "
                f"up to `{s.stage_potential_speedup:.2f}x` stage -> "
                f"**{s.projected_solver_speedup:.2f}x** end-to-end): {s.recommendation}"
            )
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


def analyze_solver_roofline(
    stages: Sequence[SolverStage],
    *,
    target: str = "opencl",
    profile: HardwareProfile | str | Any | None = None,
    launch_overhead_us: float = 5.0,
    allow_mixed_precision: bool = False,
) -> SolverRooflineReport:
    """Evaluate a multi-kernel solver and rank stages by whole-solver Amdahl impact."""
    if not stages:
        raise ValueError("stages must be a non-empty sequence of SolverStage")
    if isinstance(launch_overhead_us, bool) or float(launch_overhead_us) < 0.0:
        raise ValueError(
            f"launch_overhead_us must be >= 0.0, got {launch_overhead_us!r}"
        )

    hw = resolve_hardware_profile(profile, target=target)
    launch_us = float(launch_overhead_us)
    raw_items: list[
        tuple[SolverStage, RooflineReport, float, float, float, float, float]
    ] = []

    for st in stages:
        if not isinstance(st, SolverStage):
            raise TypeError(
                f"Expected SolverStage instances in stages, got {type(st).__name__}"
            )
        rep = (
            st.schedule
            if isinstance(st.schedule, RooflineReport)
            else analyze_roofline(
                st.schedule,
                profile=hw,
                shapes=st.shapes,
                code=st.code,
                allow_mixed_precision=allow_mixed_precision,
            )
        )
        eff_launches = float(st.n_launches) * float(st.weight)
        body_us = (
            max(
                rep.scheduled_ceiling.compute_time_us,
                rep.scheduled_ceiling.memory_time_us,
            )
            + rep.littles_law.barrier_overhead_us
        )
        tot_kernel_us = eff_launches * body_us
        tot_launch_us = eff_launches * launch_us
        tot_stage_us = tot_kernel_us + tot_launch_us
        ideal_body = eff_launches * min(body_us, rep.algorithmic_min.min_time_us)
        ideal_launch = (
            float(st.weight) * launch_us if st.n_launches > 1 else tot_launch_us
        )
        raw_items.append(
            (
                st,
                rep,
                body_us,
                tot_kernel_us,
                tot_launch_us,
                tot_stage_us,
                min(tot_stage_us, ideal_body + ideal_launch),
            )
        )

    total_kernel_us = sum(x[3] for x in raw_items)
    total_launch_us = sum(x[4] for x in raw_items)
    total_solver_us = sum(x[5] for x in raw_items)
    total_ideal_us = sum(x[6] for x in raw_items)
    total_launches = sum(x[0].n_launches for x in raw_items)

    stage_analyses: list[SolverStageAnalysis] = []
    for (
        st,
        rep,
        body_us,
        tot_kernel_us,
        tot_launch_us,
        tot_stage_us,
        ideal_stage_us,
    ) in raw_items:
        amdahl_pct = (
            100.0 * tot_stage_us / total_solver_us if total_solver_us > 0.0 else 0.0
        )
        launch_pct = 100.0 * tot_launch_us / tot_stage_us if tot_stage_us > 0.0 else 0.0
        launch_dom = tot_launch_us > 0.0 and launch_pct >= 50.0
        stage_speedup = (
            tot_stage_us / ideal_stage_us
            if (ideal_stage_us > 0.0 and tot_stage_us > ideal_stage_us)
            else 1.0
        )
        frac = tot_stage_us / total_solver_us if total_solver_us > 0.0 else 0.0
        solver_speedup = (
            1.0 / ((1.0 - frac) + frac / max(1.0, stage_speedup)) if frac > 0.0 else 1.0
        )

        bottleneck = "launch_overhead" if launch_dom else rep.bottleneck
        rf_pct = 100.0 * rep.roofline_fraction
        if launch_dom:
            rec = (
                f"Batch or fuse {st.n_launches} launches ({launch_pct:.1f}% launch "
                f"overhead = {tot_launch_us:,.1f} us) into a single batched dispatch."
            )
        elif rep.bottleneck == "latency_bound":
            ll_u = 100.0 * rep.littles_law.littles_law_utilization
            rec = (
                f"Increase grid concurrency / ILP or apply Split-K "
                f"(Little's-Law util {ll_u:.1f}%, roofline {rf_pct:.1f}%)."
            )
        elif rep.bottleneck == "bandwidth_bound":
            s_ai = rep.scheduled_ceiling.scheduled_arithmetic_intensity
            rec = (
                f"Improve data reuse / local-memory tiling or vector load width "
                f"(scheduled AI {s_ai:.2f} FLOP/B, roofline {rf_pct:.1f}%)."
            )
        elif rep.bottleneck == "barrier_launch_bound":
            rec = (
                f"Reduce dynamic barriers ({rep.littles_law.dynamic_barriers}) "
                "or coarsen work per barrier."
            )
        else:
            rec = (
                f"Optimize compute pipe '{rep.isa_pipe_ceiling.emitted_pipe}' "
                f"(best eligible '{rep.isa_pipe_ceiling.best_eligible_pipe}', "
                f"roofline {rf_pct:.1f}%)."
            )

        stage_analyses.append(
            SolverStageAnalysis(
                name=st.name,
                n_launches=st.n_launches,
                weight=float(st.weight),
                report=rep,
                kernel_body_time_us=body_us,
                total_kernel_time_us=tot_kernel_us,
                total_launch_overhead_us=tot_launch_us,
                total_stage_time_us=tot_stage_us,
                amdahl_fraction_pct=amdahl_pct,
                launch_overhead_pct=launch_pct,
                launch_dominated=launch_dom,
                stage_potential_speedup=stage_speedup,
                projected_solver_speedup=solver_speedup,
                bottleneck=bottleneck,
                recommendation=rec,
            )
        )

    return SolverRooflineReport(
        target=target,
        profile=hw,
        launch_overhead_us=launch_us,
        stages=tuple(stage_analyses),
        total_kernel_time_us=total_kernel_us,
        total_launch_overhead_us=total_launch_us,
        total_time_us=total_solver_us,
        total_launches=total_launches,
        launch_overhead_fraction_pct=100.0 * total_launch_us / total_solver_us
        if total_solver_us > 0.0
        else 0.0,
        launch_dominated_stages=tuple(
            s.name for s in stage_analyses if s.launch_dominated
        ),
        optimization_ranking=tuple(
            sorted(
                stage_analyses,
                key=lambda s: (
                    -s.projected_solver_speedup,
                    -s.amdahl_fraction_pct,
                    s.name,
                ),
            )
        ),
        projected_combined_speedup=total_solver_us / total_ideal_us
        if (total_ideal_us > 0.0 and total_solver_us > total_ideal_us)
        else 1.0,
    )
