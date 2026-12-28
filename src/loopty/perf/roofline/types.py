"""Roofline analysis report and optimization opportunity dataclasses."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from loopty.perf.roofline.profiles import (
    HardwareProfile,
)


@dataclass(frozen=True)
class AlgorithmicLayer:
    """Layer 1: theoretical minimum FLOPs and compulsory global traffic of the Term."""

    flops: float
    compulsory_bytes: float
    arithmetic_intensity: float
    peak_gflops_best_pipe: float
    min_time_us: float


@dataclass(frozen=True)
class ISAPipeLayer:
    """Layer 2: emitted hardware pipe ceiling vs best eligible pipe on the device."""

    emitted_pipe: str
    emitted_pipe_peak_gflops: float
    best_eligible_pipe: str
    best_eligible_pipe_peak_gflops: float
    pipe_gap_ratio: float
    emitted_roofline_gflops: float
    emitted_time_us: float
    warning: str | None = None


@dataclass(frozen=True)
class LittlesLawAnalysis:
    """Little's-Law latency, memory-transaction, and barrier/launch analysis."""

    cache_line_bytes: int
    load_width_bits: int
    load_bytes: int
    coalescing_efficiency: float
    grid_workgroups: int
    active_sms: int
    active_warps_or_lanes: int
    ilp: float
    bytes_in_flight: float
    bandwidth_delay_product_bytes: float
    littles_law_utilization: float
    latency_limited_gb_s: float
    dynamic_barriers: int
    barrier_overhead_us: float
    launch_overhead_us: float
    regime: str
    diagnosis: str


@dataclass(frozen=True)
class ScheduledLayer:
    """Layer 3: scheduled global bytes, reuse, coalescing, and achievable rate."""

    scheduled_global_bytes: float
    scheduled_arithmetic_intensity: float
    coalescing_efficiency: float
    effective_bw_gb_s: float
    compute_time_us: float
    memory_time_us: float
    barrier_launch_floor_us: float
    estimated_time_us: float
    achievable_gflops: float
    roofline_fraction: float
    emitted_roofline_fraction: float
    bottleneck: str


@dataclass(frozen=True)
class RooflineReport:
    """Three-layer hardware-pipe roofline + Little's-Law analytical report."""

    kernel_name: str
    target: str
    profile: HardwareProfile
    resolved_shapes: dict[str, int]
    algorithmic_min: AlgorithmicLayer
    isa_pipe_ceiling: ISAPipeLayer
    scheduled_ceiling: ScheduledLayer
    littles_law: LittlesLawAnalysis
    defaulted_shapes: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    warp_tail_waste_pct: float | None = None

    @property
    def arithmetic_intensity(self) -> float:
        return self.algorithmic_min.arithmetic_intensity

    @property
    def roofline_fraction(self) -> float:
        return self.scheduled_ceiling.roofline_fraction

    @property
    def bottleneck(self) -> str:
        return self.scheduled_ceiling.bottleneck

    def summary(self) -> str:
        """Render a crisp Markdown report of the 3-layer roofline & Little's Law."""
        alg, isa, sch, ll = (
            self.algorithmic_min,
            self.isa_pipe_ceiling,
            self.scheduled_ceiling,
            self.littles_law,
        )
        shape_str = ", ".join(
            f"{k}={v}" for k, v in sorted(self.resolved_shapes.items())
        )
        def_s = (
            f" *(defaulted: {', '.join(self.defaulted_shapes)})*"
            if self.defaulted_shapes
            else ""
        )
        tail_s = (
            f", `warp_tail_waste={self.warp_tail_waste_pct:.1f}%`"
            if (self.warp_tail_waste_pct is not None and self.warp_tail_waste_pct > 0.0)
            else ""
        )
        lines = [
            f"### RooflineReport: `{self.kernel_name}` on `{self.profile.name}` "
            f"(target=`{self.target}`)",
            f"- **Shapes**: `{shape_str or '(constant)'}`{def_s}",
            f"- **Primary bottleneck**: `{sch.bottleneck}` | **Absolute roofline**: "
            f"`{100.0 * sch.roofline_fraction:.1f}%` "
            f"(`{100.0 * sch.emitted_roofline_fraction:.1f}%` of emitted pipe)",
            "",
            "| Layer | FLOPs | Global Bytes | AI (FLOP/B) | "
            "Ceiling (GFLOP/s) | Est. Time (us) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
            f"| 1. Algorithmic Min (`{isa.best_eligible_pipe}`) | {alg.flops:,.0f} | "
            f"{alg.compulsory_bytes:,.0f} | {alg.arithmetic_intensity:.2f} | "
            f"{alg.peak_gflops_best_pipe:,.1f} | {alg.min_time_us:.2f} |",
            f"| 2. ISA Pipe (`{isa.emitted_pipe}`) | {alg.flops:,.0f} | "
            f"{alg.compulsory_bytes:,.0f} | {alg.arithmetic_intensity:.2f} | "
            f"{isa.emitted_roofline_gflops:,.1f} | {isa.emitted_time_us:.2f} |",
            f"| 3. Scheduled Ceiling | {alg.flops:,.0f} | "
            f"{sch.scheduled_global_bytes:,.0f} | "
            f"{sch.scheduled_arithmetic_intensity:.2f} | "
            f"{sch.achievable_gflops:,.1f} | {sch.estimated_time_us:.2f} |",
        ]
        if isa.warning:
            lines.extend(
                [
                    "",
                    f"> **ISA Pipe Gap ({isa.pipe_gap_ratio:.1f}x)**: {isa.warning}",
                ]
            )
        lines.extend(
            [
                "",
                "#### Little's-Law Latency & Memory-Transaction Analysis",
                f"- **Bytes in flight**: `{ll.bytes_in_flight:,.0f} B` vs BDP "
                f"`{ll.bandwidth_delay_product_bytes:,.0f} B` -> utilization "
                f"**{100.0 * ll.littles_law_utilization:.1f}%** (latency-limited BW: "
                f"`{ll.latency_limited_gb_s:,.1f} GB/s` of "
                f"`{self.profile.peak_bw_gb_s:,.1f} GB/s`)",
                f"- **Concurrency & loads**: `grid={ll.grid_workgroups}` WGs, "
                f"`active_sms={ll.active_sms}/{self.profile.num_sms}`, "
                f"`active_warps/lanes={ll.active_warps_or_lanes}`, "
                f"`load={ll.load_width_bits}-bit`, `ILP={ll.ilp:.1f}`, "
                f"`coalescing={100.0 * ll.coalescing_efficiency:.0f}%`{tail_s}",
                f"- **Barrier & launch floor**: "
                f"`dynamic_barriers={ll.dynamic_barriers}` "
                f"(`{ll.barrier_overhead_us:.2f} us`) + launch "
                f"`{ll.launch_overhead_us:.2f} us` = "
                f"`{sch.barrier_launch_floor_us:.2f} us`",
                f"- **Diagnosis (`{ll.regime}`)**: {ll.diagnosis}",
            ]
        )
        if self.notes:
            lines.append("")
            lines.extend(f"- Note: {note}" for note in self.notes)
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()


@dataclass(frozen=True)
class OptimizationOpportunity:
    """One concrete polyhedral/hardware optimization opportunity discovered from IR."""

    kind: str  # "contraction_pipe", "split_k", "kernel_fusion", "reuse_tiling"
    title: str
    estimated_speedup: float
    rationale: str
    suggested_api: str
    priority: int = 1
    metadata: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        return (
            f"[P{self.priority} ~{self.estimated_speedup:.1f}x] "
            f"{self.title} ({self.kind}): {self.rationale} -> `{self.suggested_api}`"
        )
