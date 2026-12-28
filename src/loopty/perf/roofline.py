"""Static hardware-pipe roofline, Little's Law, and polyhedral opportunity discovery.

Sits in core :mod:`loopty` with zero top-level imports of ``loopy``, ``islpy``,
``pymbolic``, ``pyopencl``, ``lanky``, ``loopty.perf.tools``, or ``loopty.stdlib``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

__all__ = [
    "HARDWARE_PROFILES",
    "AlgorithmicLayer",
    "HardwareProfile",
    "ISAPipeLayer",
    "LittlesLawAnalysis",
    "OptimizationOpportunity",
    "RooflineReport",
    "ScheduledLayer",
    "SolverRooflineReport",
    "SolverStage",
    "SolverStageAnalysis",
    "analyze_roofline",
    "analyze_solver_roofline",
    "resolve_hardware_profile",
    "suggest_optimizations",
]


# {{{ Calibrated hardware profiles


@dataclass(frozen=True)
class HardwareProfile:
    """Calibrated hardware-pipe, memory-hierarchy, and latency parameters."""

    name: str
    kind: str  # "gpu", "cpu", "wasm"
    cost_model_device: str
    num_sms: int
    warp_size: int
    max_warps_per_sm: int
    peak_bw_gb_s: float
    dram_latency_ns: float
    cache_line_bytes: int
    vector_load_max_bytes: int
    barrier_latency_us: float
    launch_latency_us: float
    scalar_fp64_gflops: float
    scalar_fp32_gflops: float
    simd_fp32_gflops: float
    tensor_fp16_gflops: float
    dp4a_gops: float
    int8_dot_gops: float
    local_mem_bytes: int = 48 * 1024
    supports_tensor_core: bool = False
    supports_dp4a: bool = True
    native_simd_bits: int = 128
    l1_bw_gb_s: float | None = None
    tensor_fp64_gflops: float = 0.0
    effective_stream_gb_s: float | None = None
    default_mem_budget_mb: float | None = None
    l2_bw_gb_s: float | None = None
    local_mem_bw_gb_s: float | None = None
    l1_size_bytes: int | None = None
    l2_size_bytes: int | None = None
    h2d_bw_gb_s: float | None = None
    d2h_bw_gb_s: float | None = None
    max_work_group_size: int = 1024
    v128_regs: int = 0
    relaxed_simd: bool = False

    @property
    def bandwidth_delay_product_bytes(self) -> float:
        """Little's-Law bytes in flight required to saturate ``peak_bw_gb_s``."""
        return float(self.peak_bw_gb_s * self.dram_latency_ns)


_HOPPER_GPU = HardwareProfile(
    name="hopper_gpu",
    kind="gpu",
    cost_model_device="hopper_gpu",
    num_sms=132,
    warp_size=32,
    max_warps_per_sm=64,
    peak_bw_gb_s=3350.0,
    dram_latency_ns=600.0,
    cache_line_bytes=128,
    vector_load_max_bytes=16,
    barrier_latency_us=0.05,
    launch_latency_us=6.0,
    scalar_fp64_gflops=34000.0,
    scalar_fp32_gflops=67000.0,
    simd_fp32_gflops=67000.0,
    tensor_fp16_gflops=989000.0,
    dp4a_gops=268000.0,
    int8_dot_gops=1979000.0,
    local_mem_bytes=228 * 1024,
    supports_tensor_core=True,
    supports_dp4a=True,
    native_simd_bits=128,
    l1_bw_gb_s=18000.0,
    tensor_fp64_gflops=67000.0,
    effective_stream_gb_s=2400.0,
    default_mem_budget_mb=81920.0,
    l2_bw_gb_s=6500.0,
    local_mem_bw_gb_s=18000.0,
    h2d_bw_gb_s=50.0,
    d2h_bw_gb_s=50.0,
)

_CPU_BASE = HardwareProfile(
    name="cpu",
    kind="cpu",
    cost_model_device="generic_cpu",
    num_sms=16,
    warp_size=8,
    max_warps_per_sm=2,
    peak_bw_gb_s=60.0,
    dram_latency_ns=80.0,
    cache_line_bytes=64,
    vector_load_max_bytes=32,
    barrier_latency_us=0.5,
    launch_latency_us=0.5,
    scalar_fp64_gflops=32.0,
    scalar_fp32_gflops=64.0,
    simd_fp32_gflops=512.0,
    tensor_fp16_gflops=0.0,
    dp4a_gops=1024.0,
    int8_dot_gops=1024.0,
    local_mem_bytes=32 * 1024,
    supports_tensor_core=False,
    supports_dp4a=True,
    native_simd_bits=256,
    effective_stream_gb_s=35.0,
    default_mem_budget_mb=4096.0,
)

_WASM_SIMD128 = HardwareProfile(
    name="wasm_simd128",
    kind="wasm",
    cost_model_device="wasm_simd128",
    num_sms=1,
    warp_size=4,
    max_warps_per_sm=1,
    peak_bw_gb_s=29.9,
    dram_latency_ns=60.0,
    cache_line_bytes=64,
    vector_load_max_bytes=16,
    barrier_latency_us=0.1,
    launch_latency_us=2.0,
    scalar_fp64_gflops=6.0,
    scalar_fp32_gflops=12.0,
    simd_fp32_gflops=24.0,
    tensor_fp16_gflops=0.0,
    dp4a_gops=55.0,
    int8_dot_gops=55.0,
    local_mem_bytes=32 * 1024,
    supports_tensor_core=False,
    supports_dp4a=True,
    native_simd_bits=128,
    l1_bw_gb_s=60.0,
    effective_stream_gb_s=10.0,
    default_mem_budget_mb=128.0,
    l2_bw_gb_s=42.0,
    max_work_group_size=1,
    v128_regs=16,
    relaxed_simd=False,
)

#: Single canonical table of built-in hardware profiles.
HARDWARE_PROFILES: dict[str, HardwareProfile] = {
    "hopper_gpu": _HOPPER_GPU,
    "h200_sxm": replace(
        _HOPPER_GPU,
        name="h200_sxm",
        cost_model_device="h200_sxm",
        peak_bw_gb_s=4800.0,
        effective_stream_gb_s=3400.0,
        default_mem_budget_mb=144384.0,
    ),
    "full_fp64_141g_gpu": replace(
        _HOPPER_GPU,
        name="full_fp64_141g_gpu",
        cost_model_device="full_fp64_141g_gpu",
        peak_bw_gb_s=3030.0,
        effective_stream_gb_s=2400.0,
        default_mem_budget_mb=144384.0,
    ),
    "blackwell_gpu": replace(
        _HOPPER_GPU,
        name="blackwell_gpu",
        cost_model_device="blackwell_gpu",
        num_sms=160,
        peak_bw_gb_s=8000.0,
        dram_latency_ns=550.0,
        launch_latency_us=5.0,
        scalar_fp64_gflops=45000.0,
        scalar_fp32_gflops=90000.0,
        simd_fp32_gflops=90000.0,
        tensor_fp16_gflops=2250000.0,
        dp4a_gops=4500000.0,
        int8_dot_gops=4500000.0,
        l1_bw_gb_s=32000.0,
        tensor_fp64_gflops=90000.0,
        effective_stream_gb_s=5600.0,
        default_mem_budget_mb=196608.0,
        l2_bw_gb_s=14000.0,
        local_mem_bw_gb_s=32000.0,
        h2d_bw_gb_s=64.0,
        d2h_bw_gb_s=64.0,
    ),
    "generic_gpu": replace(
        _HOPPER_GPU,
        name="generic_gpu",
        cost_model_device="generic_gpu",
        num_sms=64,
        max_warps_per_sm=48,
        peak_bw_gb_s=1500.0,
        dram_latency_ns=500.0,
        barrier_latency_us=0.08,
        launch_latency_us=10.0,
        scalar_fp64_gflops=10000.0,
        scalar_fp32_gflops=20000.0,
        simd_fp32_gflops=20000.0,
        tensor_fp16_gflops=312000.0,
        dp4a_gops=80000.0,
        int8_dot_gops=624000.0,
        local_mem_bytes=48 * 1024,
        l1_bw_gb_s=8000.0,
        tensor_fp64_gflops=19500.0,
        effective_stream_gb_s=1000.0,
        default_mem_budget_mb=16384.0,
        l2_bw_gb_s=3500.0,
        local_mem_bw_gb_s=8000.0,
        h2d_bw_gb_s=24.0,
        d2h_bw_gb_s=24.0,
    ),
    "cpu": _CPU_BASE,
    "avx512_cpu": replace(
        _CPU_BASE,
        name="avx512_cpu",
        num_sms=32,
        warp_size=16,
        peak_bw_gb_s=200.0,
        dram_latency_ns=90.0,
        vector_load_max_bytes=64,
        scalar_fp64_gflops=64.0,
        scalar_fp32_gflops=128.0,
        simd_fp32_gflops=2048.0,
        dp4a_gops=4096.0,
        int8_dot_gops=8192.0,
        local_mem_bytes=48 * 1024,
        native_simd_bits=512,
        effective_stream_gb_s=140.0,
    ),
    "wasm_relaxed_simd": replace(
        _WASM_SIMD128,
        name="wasm_relaxed_simd",
        cost_model_device="wasm_relaxed_simd",
        launch_latency_us=1.5,
        simd_fp32_gflops=48.0,
        dp4a_gops=120.0,
        int8_dot_gops=120.0,
        effective_stream_gb_s=14.0,
        relaxed_simd=True,
    ),
    "wasm_simd128": _WASM_SIMD128,
}

_PROFILE_ALIASES: dict[str, str] = {
    "generic_cpu": "cpu",
    "host": "cpu",
    "c": "cpu",
    "wasm": "wasm_simd128",
    "wasm_relaxed": "wasm_relaxed_simd",
    "hopper": "hopper_gpu",
    "h100": "hopper_gpu",
    "sm_90": "hopper_gpu",
    "sm_90a": "hopper_gpu",
    "h200": "h200_sxm",
    "hopper_h200": "h200_sxm",
    "blackwell": "blackwell_gpu",
    "b200": "blackwell_gpu",
    "sm_100": "blackwell_gpu",
    "sm_100a": "blackwell_gpu",
    "volta": "generic_gpu",
    "sm_70": "generic_gpu",
    "ampere": "generic_gpu",
    "sm_80": "generic_gpu",
    "gpu": "generic_gpu",
    "cuda": "hopper_gpu",
    "opencl": "generic_gpu",
}


def _select_base_profile(
    raw_target: str, label_low: str, fallback: str = ""
) -> HardwareProfile:
    """Pick the neutral fallback architectural profile for a target + label."""
    if raw_target.startswith("wasm"):
        is_rel = "relaxed" in raw_target or "relaxed" in label_low
        return HARDWARE_PROFILES["wasm_relaxed_simd" if is_rel else "wasm_simd128"]
    if raw_target == "cuda" or raw_target.startswith("cuda:"):
        if any(
            t in raw_target or t in label_low for t in ("sm_100", "blackwell", "b200")
        ):
            return HARDWARE_PROFILES["blackwell_gpu"]
        if any(t in raw_target or t in label_low for t in ("sm_90", "hopper", "h100")):
            return HARDWARE_PROFILES["hopper_gpu"]
        return HARDWARE_PROFILES["generic_gpu"]
    if raw_target in ("c", "cpu", "host") or (
        raw_target == "opencl" and ("cpu" in label_low or "fallback" in label_low)
    ):
        return HARDWARE_PROFILES["avx512_cpu" if "avx512" in label_low else "cpu"]
    key = _PROFILE_ALIASES.get(raw_target, _PROFILE_ALIASES.get(fallback.lower()))
    return HARDWARE_PROFILES.get(key or "generic_gpu", HARDWARE_PROFILES["generic_gpu"])


def _pos_float(val: Any, default: float) -> float:
    return float(val) if (val is not None and float(val) > 0.0) else default


def _pos_int(val: Any, default: int) -> int:
    return int(val) if (val is not None and int(val) > 0) else default


def _hardware_profile_from_calibrated(
    cal: Any, *, target: str = "opencl"
) -> HardwareProfile:
    """Convert a ``CalibratedDevice`` into a ``HardwareProfile``."""
    raw_target = str(getattr(cal, "target", "") or target).strip().lower()
    label = str(getattr(cal, "device_label", "") or "").strip()
    label_low = label.lower()
    base = _select_base_profile(raw_target, label_low, fallback=target)
    kind = base.kind

    num_sms = _pos_int(getattr(cal, "compute_units", None), 0)
    if num_sms <= 0:
        m_cu = re.search(r"-(\d+)cu\b", label_low)
        m_th = re.search(r"-(\d+)t(?:-|\b)", label_low) if kind == "cpu" else None
        m = m_cu or m_th
        num_sms = max(1, int(m.group(1))) if m else base.num_sms

    simd_bits = _pos_int(getattr(cal, "simd_width_bits", None), 0)
    if simd_bits <= 0:
        if kind == "cpu":
            simd_bits = (
                512
                if "avx512" in label_low
                else (
                    256
                    if "avx2" in label_low
                    else (
                        128
                        if ("neon" in label_low or "sve" in label_low)
                        else base.native_simd_bits
                    )
                )
            )
        else:
            simd_bits = base.native_simd_bits

    warp_default = max(1, simd_bits // 32) if kind == "cpu" else base.warp_size
    warp_size = _pos_int(getattr(cal, "warp_size", None), warp_default)
    cal_mwg = getattr(cal, "max_work_group_size", None)
    max_warps = (
        max(1, int(cal_mwg) // warp_size)
        if (cal_mwg and int(cal_mwg) > 0 and warp_size > 0)
        else base.max_warps_per_sm
    )

    fp32_fb = _pos_float(getattr(cal, "compute_gflops", None), base.simd_fp32_gflops)
    fp32_peak = _pos_float(getattr(cal, "fp32_gflops", None), fp32_fb)
    scale = fp32_peak / base.simd_fp32_gflops if base.simd_fp32_gflops > 0.0 else 1.0
    scalar_fp32 = (
        fp32_peak
        if kind == "gpu"
        else (
            fp32_peak / max(1, simd_bits // 32)
            if kind == "cpu"
            else base.scalar_fp32_gflops * scale
        )
    )
    fp64_raw, fp16_raw, int8_raw = (
        getattr(cal, "fp64_gflops", None),
        getattr(cal, "fp16_gflops", None),
        getattr(cal, "int8_giops", None),
    )
    scalar_fp64 = (
        max(0.0, float(fp64_raw))
        if fp64_raw is not None
        else base.scalar_fp64_gflops * scale
    )
    if fp16_raw is not None:
        tensor_fp16 = max(0.0, float(fp16_raw))
        supports_tc = bool(kind == "gpu" and tensor_fp16 > fp32_peak * 2.5)
    else:
        tensor_fp16 = (
            base.tensor_fp16_gflops * scale if base.supports_tensor_core else 0.0
        )
        supports_tc = bool(base.supports_tensor_core)
    if int8_raw is not None:
        dp4a_gops = int8_dot = max(0.0, float(int8_raw))
        supports_dp4a = dp4a_gops > 0.0
    else:
        dp4a_gops, int8_dot = base.dp4a_gops * scale, base.int8_dot_gops * scale
        supports_dp4a = bool(base.supports_dp4a)

    opt = {
        dst: getattr(cal, src, None) or getattr(base, dst)
        for dst, src in (
            ("l1_bw_gb_s", "l1_bw_gbs"),
            ("l2_bw_gb_s", "l2_bw_gbs"),
            ("local_mem_bw_gb_s", "local_mem_bw_gbs"),
            ("l1_size_bytes", "l1_size_bytes"),
            ("l2_size_bytes", "l2_size_bytes"),
            ("h2d_bw_gb_s", "h2d_bw_gbs"),
            ("d2h_bw_gb_s", "d2h_bw_gbs"),
        )
    }
    return replace(
        base,
        name=label or base.name,
        num_sms=num_sms,
        warp_size=warp_size,
        max_warps_per_sm=max_warps,
        peak_bw_gb_s=_pos_float(getattr(cal, "dram_bw_gbs", None), base.peak_bw_gb_s),
        dram_latency_ns=_pos_float(
            getattr(cal, "dram_latency_ns", None), base.dram_latency_ns
        ),
        vector_load_max_bytes=(
            max(16, simd_bits // 8) if kind == "cpu" else base.vector_load_max_bytes
        ),
        launch_latency_us=max(
            0.0, float(getattr(cal, "launch_overhead_us", base.launch_latency_us))
        ),
        scalar_fp64_gflops=scalar_fp64,
        scalar_fp32_gflops=scalar_fp32,
        simd_fp32_gflops=fp32_peak,
        tensor_fp16_gflops=tensor_fp16,
        dp4a_gops=dp4a_gops,
        int8_dot_gops=int8_dot,
        local_mem_bytes=_pos_int(
            getattr(cal, "local_mem_bytes", None), base.local_mem_bytes
        ),
        supports_tensor_core=supports_tc,
        supports_dp4a=supports_dp4a,
        native_simd_bits=simd_bits,
        tensor_fp64_gflops=(
            base.tensor_fp64_gflops * scale
            if (supports_tc and fp64_raw is None)
            else 0.0
        ),
        max_work_group_size=_pos_int(cal_mwg, base.max_work_group_size),
        **opt,
    )


def resolve_hardware_profile(
    profile: HardwareProfile | str | Any | None,
    *,
    target: str = "opencl",
) -> HardwareProfile:
    """Resolve ``profile`` (preset name, ``HardwareProfile``, or device profile)."""
    if isinstance(profile, HardwareProfile):
        return profile
    if profile is None:
        t_low = target.strip().lower()
        if t_low.startswith("cuda:"):
            key = (
                "hopper_gpu"
                if ("sm_90" in t_low or "sm_100" in t_low)
                else "generic_gpu"
            )
        else:
            key = _PROFILE_ALIASES.get(t_low, "generic_gpu")
        return HARDWARE_PROFILES[key]
    if isinstance(profile, str):
        key = _PROFILE_ALIASES.get(profile.strip().lower(), profile.strip().lower())
        if key in HARDWARE_PROFILES:
            return HARDWARE_PROFILES[key]
        raise ValueError(
            f"unknown hardware profile {profile!r}; expected one of: "
            f"{', '.join(sorted(HARDWARE_PROFILES))}"
        )
    if all(
        hasattr(profile, a)
        for a in ("dram_bw_gbs", "compute_gflops", "launch_overhead_us")
    ):
        return _hardware_profile_from_calibrated(profile, target=target)
    if hasattr(profile, "bandwidth_gb_s") and hasattr(profile, "compute_units"):
        kind = str(getattr(profile, "kind", "gpu"))
        pname = str(getattr(profile, "name", "") or "").strip().lower()
        base = HARDWARE_PROFILES.get(
            _PROFILE_ALIASES.get(pname, pname),
            HARDWARE_PROFILES["cpu" if kind == "cpu" else "generic_gpu"],
        )
        fp32 = float(getattr(profile, "peak_fp32_gflops", base.simd_fp32_gflops))
        return replace(
            base,
            name=str(getattr(profile, "name", base.name)),
            kind=kind,
            num_sms=max(1, int(getattr(profile, "compute_units", base.num_sms))),
            warp_size=max(1, int(getattr(profile, "warp_size", base.warp_size))),
            peak_bw_gb_s=float(getattr(profile, "bandwidth_gb_s", base.peak_bw_gb_s)),
            scalar_fp64_gflops=float(
                getattr(profile, "peak_fp64_gflops", base.scalar_fp64_gflops)
            ),
            scalar_fp32_gflops=fp32,
            simd_fp32_gflops=fp32,
            local_mem_bytes=int(
                getattr(profile, "local_mem_bytes", base.local_mem_bytes)
            ),
        )
    raise TypeError(
        "profile must be a HardwareProfile, CalibratedDevice, DeviceProfile, "
        f"preset name, or None; got {type(profile)}"
    )


# }}}


# {{{ Report dataclasses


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


# }}}


# {{{ Unified AST & ISL helpers (lazy islpy / pymbolic / lanky)

_NAMED_DTYPE_INFO: dict[str, tuple[int, str]] = {
    "Real": (8, "f"),
    "Float64": (8, "f"),
    "float64": (8, "f"),
    "Float32": (4, "f"),
    "float32": (4, "f"),
    "Float16": (2, "f"),
    "float16": (2, "f"),
    "BFloat16": (2, "f"),
    "bfloat16": (2, "f"),
    "Complex": (16, "c"),
    "complex128": (16, "c"),
    "complex64": (8, "c"),
    "Int": (4, "i"),
    "Nat": (4, "i"),
    "Int32": (4, "i"),
    "int32": (4, "i"),
    "Int64": (8, "i"),
    "int64": (8, "i"),
    "Int8": (1, "i"),
    "int8": (1, "i"),
    "UInt8": (1, "i"),
    "uint8": (1, "i"),
    "Bool": (1, "b"),
    "bool": (1, "b"),
}


def _dtype_itemsize_and_kind(dtype_obj: Any) -> tuple[int, str]:
    """Return ``(itemsize_bytes, kind)`` where kind is 'f', 'c', 'i', 'u', or 'b'."""
    if dtype_obj is None:
        return 8, "f"
    if hasattr(dtype_obj, "bits"):
        return max(1, int(dtype_obj.bits) // 8), "i"
    name = str(getattr(dtype_obj, "name", "") or "").strip()
    if name in _NAMED_DTYPE_INFO:
        return _NAMED_DTYPE_INFO[name]
    try:
        dt = np.dtype(getattr(dtype_obj, "numpy_dtype", dtype_obj))
        return int(dt.itemsize), str(dt.kind)
    except Exception:  # noqa: BLE001
        return 8, "f"


def _eval_symbolic_int(expr: Any, shape_map: Mapping[str, int]) -> int | None:
    """Evaluate a pymbolic or lanky integer expression using ``shape_map``."""
    if isinstance(expr, bool):
        return int(expr)
    if isinstance(expr, int | np.integer):
        return int(expr)
    if isinstance(expr, str):
        if expr in shape_map:
            return int(shape_map[expr])
        try:
            return int(expr)
        except ValueError:
            return None
    cls = type(expr).__name__
    if cls in ("Var", "Variable"):
        val = shape_map.get(expr.name)
        return int(val) if val is not None else None
    if cls in ("Sum", "Add", "Product", "Min", "Max", "Difference"):
        vals = [_eval_symbolic_int(c, shape_map) for c in expr.children]
        if any(v is None for v in vals):
            return None
        ivs = [v for v in vals if v is not None]
        if cls == "Product":
            return math.prod(ivs)
        if cls == "Min":
            return min(ivs)
        if cls == "Max":
            return max(ivs)
        return sum(ivs)
    if cls in ("FloorDiv", "Quotient", "Remainder"):
        n = _eval_symbolic_int(expr.numerator, shape_map)
        d = _eval_symbolic_int(expr.denominator, shape_map)
        if n is None or d is None or d == 0:
            return None
        if cls == "Remainder":
            return n % d
        if cls == "FloorDiv":
            return n // d
        return n // d if n % d == 0 else int(n / d)
    if cls == "Power":
        b, e = (
            _eval_symbolic_int(expr.base, shape_map),
            _eval_symbolic_int(expr.exponent, shape_map),
        )
        return None if (b is None or e is None or e < 0) else int(b**e)
    if cls in ("LeftShift", "RightShift"):
        a, b = (
            _eval_symbolic_int(expr.shiftee, shape_map),
            _eval_symbolic_int(expr.shift, shape_map),
        )
        if a is None or b is None or b < 0:
            return None
        return (a << b) if cls == "LeftShift" else (a >> b)
    return None


def _default_for_param(name: str) -> int:
    low = name.lower()
    if any(tok in low for tok in ("rem", "tail", "pad")):
        return 8
    if any(tok in low for tok in ("head", "tile", "blk", "block", "chunk")):
        return 32
    return 1 if low in ("b", "bs", "batch") else 64


def _eval_dim_with_defaults(
    expr: Any, shape_map: dict[str, int], defaulted: set[str], *, fallback: int = 64
) -> int:
    val = _eval_symbolic_int(expr, shape_map)
    if val is None:
        for vn in sorted(_expr_vars_generic(expr)):
            if vn not in shape_map:
                shape_map[vn] = _default_for_param(vn)
                defaulted.add(vn)
        val = _eval_symbolic_int(expr, shape_map)
    return int(val) if (val is not None and val > 0) else fallback


def _fix_isl_set(
    dom: Any,
    shape_map: dict[str, int],
    defaulted: set[str],
    *,
    assumptions: Any = None,
) -> Any:
    """Substitute all parameters of ``dom`` into a parameter-free concrete isl.Set."""
    import islpy as isl

    from loopty.verify.named import as_isl_set

    s = as_isl_set(dom)
    if assumptions is not None:
        try:
            a_set = as_isl_set(assumptions)
            if a_set.get_space().is_params():
                s = s.intersect_params(a_set)
        except Exception:  # noqa: BLE001
            pass

    ctx = s.get_ctx()
    for p_idx, pname in enumerate(list(s.get_var_names(isl.dim_type.param))):
        if pname in shape_map:
            val = int(shape_map[pname])
        else:
            inferred: int | None = None
            try:
                p_proj = s.params()
                p_dim = p_proj.find_dim_by_name(isl.dim_type.param, pname)
                if p_dim >= 0:
                    lo, hi = p_proj.dim_min_val(p_dim), p_proj.dim_max_val(p_dim)
                    if hi.is_int() and int(hi.to_python()) > 0:
                        inferred = int(hi.to_python())
                    elif lo.is_int() and int(lo.to_python()) > 0:
                        inferred = max(int(lo.to_python()), _default_for_param(pname))
            except Exception:  # noqa: BLE001
                inferred = None
            val = inferred if inferred is not None else _default_for_param(pname)
            shape_map[pname] = val
            defaulted.add(pname)
        s = s.fix_val(isl.dim_type.param, p_idx, isl.Val.int_from_si(ctx, val))

    if s.dim(isl.dim_type.param) > 0:
        s = s.project_out(isl.dim_type.param, 0, s.dim(isl.dim_type.param))
    return s


def _isl_set_cardinality(concrete_set: Any) -> int:
    """Exact integer cardinality of a parameter-free bounded ``isl.Set``."""
    import islpy as isl

    if concrete_set.is_empty():
        return 0
    ndims = concrete_set.dim(isl.dim_type.set)
    if ndims == 0:
        return 1
    ctx = concrete_set.get_ctx()
    lows: list[int] = []
    highs: list[int] = []
    box = isl.Set.universe(concrete_set.get_space())
    for d in range(ndims):
        lo_v, hi_v = concrete_set.dim_min_val(d), concrete_set.dim_max_val(d)
        if not (lo_v.is_int() and hi_v.is_int()):
            return 0
        lo, hi = int(lo_v.to_python()), int(hi_v.to_python())
        if hi < lo:
            return 0
        lows.append(lo)
        highs.append(hi)
        box = box.lower_bound_val(isl.dim_type.set, d, isl.Val.int_from_si(ctx, lo))
        box = box.upper_bound_val(isl.dim_type.set, d, isl.Val.int_from_si(ctx, hi))
    box_vol = math.prod(hi - lo + 1 for lo, hi in zip(lows, highs, strict=True))
    if concrete_set.is_equal(box):
        return box_vol
    try:
        cv = concrete_set.count_val()
        if cv.is_int():
            return int(cv.to_python())
    except Exception:  # noqa: BLE001
        pass
    return box_vol


def _isl_dim_extents(
    isl_set: Any, hints: Mapping[str, int] | None = None
) -> dict[str, int]:
    """Per-dimension ``hi - lo + 1`` extents of an ``isl.Set`` (fixing ``hints``)."""
    import islpy as isl

    s = isl_set
    if hints:
        ctx = s.get_ctx()
        for idx, pname in enumerate(s.get_var_names(isl.dim_type.param)):
            if pname in hints:
                s = s.fix_val(
                    isl.dim_type.param, idx, isl.Val.int_from_si(ctx, int(hints[pname]))
                )
    out: dict[str, int] = {}
    if s.is_empty():
        return out
    for d, name in enumerate(s.get_var_names(isl.dim_type.set)):
        lo_v, hi_v = s.dim_min_val(d), s.dim_max_val(d)
        if lo_v.is_int() and hi_v.is_int():
            lo, hi = int(lo_v.to_python()), int(hi_v.to_python())
            if hi >= lo:
                out[name] = hi - lo + 1
    return out


_EXPR_SEQ_ATTRS = ("children", "parameters", "args")
_EXPR_CHILD_ATTRS = (
    "numerator",
    "denominator",
    "base",
    "exponent",
    "left",
    "right",
    "condition",
    "then",
    "else_",
    "child",
    "expr",
    "body",
    "shiftee",
    "shift",
)


def _walk_expr(
    expr: Any, *, include_aggregate: bool = True, descend_subscripts: bool = True
) -> Iterator[Any]:
    """Iterate over all AST nodes in a lanky or pymbolic expression."""
    stack = [expr]
    while stack:
        cur = stack.pop()
        if cur is None or isinstance(cur, int | float | bool | str | np.number):
            continue
        if isinstance(cur, tuple | list):
            stack.extend(cur)
            continue
        yield cur
        cls = type(cur).__name__
        if cls == "Subscript":
            if descend_subscripts:
                if include_aggregate:
                    stack.append(cur.aggregate)
                idx = cur.index
                stack.extend(idx if isinstance(idx, tuple) else (idx,))
            continue
        if cls == "Reduction" or (hasattr(cur, "inames") and hasattr(cur, "expr")):
            inner = getattr(cur, "body", getattr(cur, "expr", None))
            if inner is not None:
                stack.append(inner)
            continue
        for attr in _EXPR_SEQ_ATTRS:
            vals = getattr(cur, attr, None)
            if isinstance(vals, tuple | list):
                stack.extend(vals)
        for attr in _EXPR_CHILD_ATTRS:
            val = getattr(cur, attr, None)
            if val is not None:
                stack.append(val)


def _expr_vars_generic(expr: Any) -> set[str]:
    return {n.name for n in _walk_expr(expr) if type(n).__name__ in ("Var", "Variable")}


def _collect_subscripts_generic(expr: Any) -> list[tuple[str, tuple[Any, ...]]]:
    out: list[tuple[str, tuple[Any, ...]]] = []
    for node in _walk_expr(expr, include_aggregate=False):
        if type(node).__name__ == "Subscript":
            agg_name = getattr(node.aggregate, "name", None)
            if isinstance(agg_name, str):
                idx = node.index
                out.append((agg_name, idx if isinstance(idx, tuple) else (idx,)))
    return out


def _collect_reductions_generic(expr: Any) -> list[Any]:
    return [node for node in _walk_expr(expr) if type(node).__name__ == "Reduction"]


_TRANSCENDENTALS = frozenset(
    {
        "exp",
        "exp2",
        "expm1",
        "log",
        "log2",
        "log10",
        "log1p",
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "atan2",
        "sinh",
        "cosh",
        "tanh",
        "erf",
        "erfc",
        "pow",
        "hypot",
    }
)


def _count_expr_flops_generic(
    expr: Any,
    *,
    outer_card: int = 1,
    reduction_trip: Callable[[Any], int | None] | None = None,
    count_floor_div: bool = True,
) -> float | None:
    """Count FLOPs in a lanky or pymbolic expression with pluggable reduction trips."""

    def _sum_subs(nodes: Iterable[Any], scale: int) -> float | None:
        total = 0.0
        for c in nodes:
            sub = _rec(c, scale)
            if sub is None:
                return None
            total += sub
        return total

    def _rec(node: Any, scale: int) -> float | None:
        if node is None or isinstance(node, int | float | bool | str | np.number):
            return 0.0
        cls = type(node).__name__
        if cls in ("Var", "Variable", "Subscript"):
            return 0.0
        is_red = (
            cls == "Reduction"
            or (hasattr(node, "domain") and hasattr(node, "body"))
            or (hasattr(node, "inames") and hasattr(node, "expr"))
        )
        if is_red and reduction_trip is not None:
            trip = reduction_trip(node)
            if trip is None:
                return None
            inner = _rec(getattr(node, "body", getattr(node, "expr", None)), 1)
            return None if inner is None else float(trip) * (inner + 1.0)
        if cls in ("Add", "Sum", "Product", "ExplicitProduct", "Difference"):
            sub = _sum_subs(node.children, scale)
            return (
                None
                if sub is None
                else float(max(0, len(node.children) - 1)) * float(scale) + sub
            )
        if cls == "Quotient" or (count_floor_div and cls == "FloorDiv"):
            sub = _sum_subs((node.numerator, node.denominator), scale)
            return None if sub is None else float(scale) + sub
        if cls == "Power":
            sub = _sum_subs((node.base, node.exponent), scale)
            if sub is None:
                return None
            cost = 1.0 if isinstance(node.exponent, int | np.integer) else 4.0
            return cost * float(scale) + sub
        if cls in ("Call", "Elementary", "OpaqueCall"):
            fn_obj = getattr(node, "function", getattr(node, "name", ""))
            fn_name = str(getattr(fn_obj, "name", fn_obj) or "").lower()
            base = (
                8.0
                if fn_name in _TRANSCENDENTALS
                else (2.0 if fn_name in ("sqrt", "rsqrt", "fma", "mad") else 1.0)
            )
            sub = _sum_subs(
                getattr(node, "parameters", getattr(node, "args", ())) or (), scale
            )
            return None if sub is None else base * float(scale) + sub
        if cls in ("If", "Select", "Masked", "Chosen", "FiberSelector") or (
            hasattr(node, "then") and hasattr(node, "else_")
        ):
            t_ops, e_ops = _rec(node.then, scale), _rec(node.else_, scale)
            return None if (t_ops is None or e_ops is None) else max(t_ops, e_ops)
        if cls == "Abs":
            sub = _rec(getattr(node, "child", getattr(node, "expr", None)), scale)
            return None if sub is None else float(scale) + sub
        if hasattr(node, "child") or hasattr(node, "expr"):
            inner = getattr(node, "child", getattr(node, "expr", None))
            if inner is not None and inner is not node:
                return _rec(inner, scale)
        return 0.0

    return _rec(expr, outer_card)


def _count_term_expr_flops(
    expr: Any,
    shape_map: dict[str, int],
    defaulted: set[str],
    *,
    assumptions: Any = None,
    outer_card: int = 1,
) -> float:
    res = _count_expr_flops_generic(
        expr,
        outer_card=outer_card,
        reduction_trip=lambda node: _isl_set_cardinality(
            _fix_isl_set(node.domain, shape_map, defaulted, assumptions=assumptions)
        ),
        count_floor_div=True,
    )
    return float(res or 0.0)


# }}}


# {{{ Contraction & Pipe Detection


@dataclass(frozen=True)
class _ContractionInfo:
    stmt_id: str
    out_array: str
    lhs_array: str
    rhs_array: str
    output_axes: tuple[str, ...]
    reduction_axes: tuple[str, ...]
    dtype_kind: str
    itemsize: int
    is_2d_matmul: bool
    is_widening_int: bool


def _temp_enclosing_inames(
    term: Any, arr_types: Mapping[str, Any]
) -> dict[str, set[str]]:
    enclosing: dict[str, set[str]] = {}
    for st in term.stmts:
        w = st.assignee.array
        if w not in arr_types and getattr(st, "kind", "assign") == "assign":
            cur = {n for n in st.inames if not n.startswith(f"{w}_zero_")}
            enclosing[w] = cur if w not in enclosing else (enclosing[w] & cur)
        for aname, _ in _collect_subscripts_generic(st.expr):
            if aname not in arr_types and w != aname:
                cur = set(st.inames)
                enclosing[aname] = (
                    cur if aname not in enclosing else (enclosing[aname] & cur)
                )
    return enclosing


def _detect_contractions(term: Any) -> list[_ContractionInfo]:
    """Detect matrix-multiply / batched GEMM / dot-product contractions in ``Term``."""
    from loopty.ir.term import ArrType

    arr_types = {name: typ for name, typ in term.params if isinstance(typ, ArrType)}
    temp_enclosing = _temp_enclosing_inames(term, arr_types)
    found: list[_ContractionInfo] = []

    for stmt in term.stmts:
        out_arr = stmt.assignee.array
        out_vars = (
            set().union(*(_expr_vars_generic(idx) for idx in stmt.assignee.indices))
            if stmt.assignee.indices
            else set()
        )
        if out_arr not in arr_types and out_arr in temp_enclosing:
            out_vars |= temp_enclosing[out_arr] & set(stmt.inames)

        candidates = [
            (tuple(r.inames), r.body)
            for r in _collect_reductions_generic(stmt.expr)
            if getattr(r, "op", "") == "sum"
        ]
        if not candidates and getattr(stmt, "kind", "assign") in ("add", "accumulate"):
            red_axes = tuple(ax for ax in stmt.inames if ax not in out_vars)
            if red_axes:
                candidates.append((red_axes, stmt.expr))

        for red_axes, body in candidates:
            red_set = set(red_axes)
            red_reads: list[tuple[str, set[str]]] = []
            seen_pairs: set[tuple[str, frozenset[str]]] = set()
            for aname, idx_t in _collect_subscripts_generic(body):
                if aname == out_arr:
                    continue
                ivars = (
                    set().union(*(_expr_vars_generic(ix) for ix in idx_t))
                    if idx_t
                    else set()
                )
                if ivars & red_set:
                    sig = (aname, frozenset(ivars))
                    if sig not in seen_pairs:
                        seen_pairs.add(sig)
                        red_reads.append((aname, ivars))
            if len(red_reads) < 2:
                continue

            matched = next(
                (
                    (red_reads[a], red_reads[b])
                    for a in range(len(red_reads))
                    for b in range(a + 1, len(red_reads))
                    if (red_reads[a][1] & red_reads[b][1]) & red_set
                ),
                None,
            )
            if matched is None:
                continue

            (lhs_name, lhs_vars), (rhs_name, rhs_vars) = matched
            is_2d = bool(
                ((lhs_vars & out_vars) - rhs_vars)
                and ((rhs_vars & out_vars) - lhs_vars)
            )
            lhs_sz, lhs_kind = _dtype_itemsize_and_kind(
                getattr(arr_types.get(lhs_name), "dtype", None)
            )
            rhs_sz, rhs_kind = _dtype_itemsize_and_kind(
                getattr(arr_types.get(rhs_name), "dtype", None)
            )
            out_sz, out_kind = _dtype_itemsize_and_kind(
                getattr(arr_types.get(out_arr), "dtype", None)
            )
            is_widening_int = (
                lhs_kind in ("i", "u")
                and rhs_kind in ("i", "u")
                and lhs_sz <= 2
                and rhs_sz <= 2
            )

            found.append(
                _ContractionInfo(
                    stmt_id=stmt.id,
                    out_array=out_arr,
                    lhs_array=lhs_name,
                    rhs_array=rhs_name,
                    output_axes=tuple(sorted(out_vars)),
                    reduction_axes=red_axes,
                    dtype_kind="i" if is_widening_int else out_kind,
                    itemsize=min(lhs_sz, rhs_sz) if is_widening_int else out_sz,
                    is_2d_matmul=is_2d,
                    is_widening_int=is_widening_int,
                )
            )
    return found


def _schedule_step_names_and_kwargs(
    sched: Any,
) -> list[tuple[str, tuple[Any, ...], dict[str, Any]]]:
    return [
        (str(item[0]), tuple(item[1]), dict(item[2]))
        for item in (getattr(sched, "_steps", ()) or ())
        if isinstance(item, tuple) and len(item) == 3
    ]


def _handle_axis_name(h: Any) -> str:
    if isinstance(h, str):
        return h.strip()
    bname = getattr(getattr(h, "_binder", None), "name", None)
    if isinstance(bname, str) and bname:
        return bname
    nm = getattr(h, "name", None)
    return nm.split(".")[-1] if (isinstance(nm, str) and nm) else str(h).split(".")[-1]


def _detect_emitted_and_best_pipe(
    term: Any,
    sched: Any | None,
    profile: HardwareProfile,
    contractions: list[_ContractionInfo],
    *,
    target: str = "opencl",
    code: str | None = None,
    allow_mixed_precision: bool = False,
) -> tuple[str, float, str, float, str | None]:
    """Return ``(emitted_pipe, emitted_peak, best_pipe, best_peak, warning)``."""
    from loopty.ir.term import ArrType

    steps = _schedule_step_names_and_kwargs(sched) if sched is not None else []
    step_names = {m for m, _, _ in steps}
    code_s = code or ""
    t_low = (target or "opencl").strip().lower()
    is_cuda = t_low == "cuda" or t_low.startswith("cuda:")

    sizes_kinds = [
        _dtype_itemsize_and_kind(typ.dtype)
        for _, typ in term.params
        if isinstance(typ, ArrType)
    ]
    has_fp64 = any(sz == 8 and k == "f" for sz, k in sizes_kinds)
    has_fp32 = any(sz == 4 and k == "f" for sz, k in sizes_kinds)
    has_fp16 = any(sz == 2 and k == "f" for sz, k in sizes_kinds)
    has_int8 = any(sz == 1 and k in ("i", "u") for sz, k in sizes_kinds)

    used_wmma = (
        "mma_tile" in step_names
        or "wmma::mma_sync" in code_s
        or "wgmma.mma_async" in code_s
    )
    used_dmma_fp64 = used_wmma and (
        "8, 8, 4, double" in code_s
        or "_loopty_wmma_f64_" in code_s
        or any(
            m == "mma_tile" and _dtype_itemsize_and_kind(kw.get("dtype")) == (8, "f")
            for m, _, kw in steps
        )
        or (has_fp64 and not has_fp16 and not has_fp32)
    )
    used_dot_isa = (
        any(m == "vectorize" and kw.get("pattern") is not None for m, _, kw in steps)
        or "quantize" in step_names
        or any(tok in code_s for tok in ("__dp4a", "relaxed_dot", "dpbusd", "vdotq"))
    )
    used_simd = bool({"simd", "vectorize", "tile_waterfall"} & step_names) or any(
        tok in code_s for tok in ("#pragma omp simd", "wasm_v128", "_mm256_", "_mm512_")
    )
    if not used_simd and sched is not None:
        try:
            knl = getattr(sched, "kernel", None)
            if knl is not None:
                from loopy.kernel.data import VectorizeTag

                used_simd = any(
                    isinstance(t, VectorizeTag)
                    for iname in knl.default_entrypoint.inames.values()
                    for t in iname.tags
                )
        except Exception:  # noqa: BLE001
            pass

    is_wasm_rel = "wasm_relaxed_simd" in (profile.name, profile.cost_model_device)
    if used_wmma and profile.supports_tensor_core:
        if used_dmma_fp64 and profile.tensor_fp64_gflops > 0:
            emitted_pipe, emitted_peak = "tensor_fp64", profile.tensor_fp64_gflops
        else:
            emitted_pipe, emitted_peak = "tensor_fp16", profile.tensor_fp16_gflops
    elif used_dot_isa and profile.supports_dp4a:
        emitted_pipe = "wasm_relaxed_dot" if is_wasm_rel else "dp4a"
        emitted_peak = (
            profile.int8_dot_gops if profile.kind != "gpu" else profile.dp4a_gops
        )
    elif used_simd and profile.kind in ("cpu", "wasm"):
        fp64_only = has_fp64 and not has_fp32
        emitted_pipe = (
            profile.cost_model_device
            if profile.kind == "wasm"
            else ("simd_fp64" if fp64_only else "simd_fp32")
        )
        emitted_peak = profile.simd_fp32_gflops * (0.5 if fp64_only else 1.0)
    elif has_fp64 and not has_fp32 and not has_fp16:
        emitted_pipe, emitted_peak = "scalar_fp64", profile.scalar_fp64_gflops
    else:
        emitted_pipe, emitted_peak = "scalar_fp32", profile.scalar_fp32_gflops

    has_2d = any(c.is_2d_matmul for c in contractions)
    has_dot = any(c.is_widening_int for c in contractions) or (
        bool(contractions) and has_int8
    )
    tc_ok = is_cuda and profile.supports_tensor_core

    if has_dot and profile.supports_dp4a:
        best_pipe = (
            "wasm_relaxed_dot" if is_wasm_rel else ("int8_tensor" if tc_ok else "dp4a")
        )
        best_peak = max(
            emitted_peak,
            profile.int8_dot_gops
            if best_pipe in ("wasm_relaxed_dot", "int8_tensor")
            else profile.dp4a_gops,
        )
    elif has_2d and profile.supports_tensor_core:
        if (
            has_fp16 and tc_ok or allow_mixed_precision and profile.kind == "gpu"
        ) and profile.tensor_fp16_gflops > 0:
            best_pipe, best_peak = (
                "tensor_fp16",
                max(emitted_peak, profile.tensor_fp16_gflops),
            )
        elif (
            has_fp64
            and not has_fp32
            and not has_fp16
            and tc_ok
            and profile.tensor_fp64_gflops > 0
        ):
            best_pipe, best_peak = (
                "tensor_fp64",
                max(emitted_peak, profile.tensor_fp64_gflops),
            )
        else:
            best_pipe, best_peak = emitted_pipe, emitted_peak
    elif profile.kind in ("cpu", "wasm"):
        if has_fp64 and not has_fp32:
            best_pipe, best_peak = (
                "simd_fp64",
                max(emitted_peak, profile.simd_fp32_gflops * 0.5),
            )
        else:
            best_pipe = (
                "wasm_simd128"
                if "wasm_simd128" in (profile.name, profile.cost_model_device)
                else "simd_fp32"
            )
            best_peak = max(emitted_peak, profile.simd_fp32_gflops)
    else:
        best_pipe, best_peak = emitted_pipe, emitted_peak

    gap = best_peak / max(1e-9, emitted_peak)
    warning: str | None = None
    if gap >= (1.5 if best_pipe == "tensor_fp64" else 2.0):
        if best_pipe == "tensor_fp16":
            warning = (
                f"Scalar {emitted_pipe.upper()} contraction leaves ~{gap:.1f}x "
                f"Tensor Core pipe ceiling unused ({emitted_peak / 1e3:.1f} vs "
                f"{best_peak / 1e3:.1f} TFLOP/s); see "
                "suggest_optimizations for a step that takes this kernel."
            )
        elif best_pipe == "tensor_fp64":
            warning = (
                f"Scalar {emitted_pipe.upper()} contraction leaves ~{gap:.1f}x "
                f"FP64 DMMA Tensor Core pipe ceiling unused "
                f"({emitted_peak / 1e3:.1f} vs {best_peak / 1e3:.1f} TFLOP/s); "
                "see suggest_optimizations for a step that takes this kernel."
            )
        elif best_pipe in ("wasm_relaxed_dot", "dp4a", "int8_tensor"):
            warning = (
                f"Emitted pipe '{emitted_pipe}' leaves ~{gap:.1f}x widening dot "
                f"('{best_pipe}') ceiling unused ({emitted_peak:.1f} vs "
                f"{best_peak:.1f} GOP/s); consider dot_isa / "
                "vectorize(..., pattern=...)."
            )
        else:
            warning = (
                f"Scalar pipe '{emitted_pipe}' leaves ~{gap:.1f}x SIMD pipe "
                f"('{best_pipe}') ceiling unused ({emitted_peak:.1f} vs "
                f"{best_peak:.1f} GFLOP/s); consider vectorize() / simd()."
            )

    return emitted_pipe, emitted_peak, best_pipe, best_peak, warning


# }}}


# {{{ Algorithmic FLOPs, compulsory bytes, and reuse/scheduled traffic


def _unwrap_term_and_sched(obj: Any) -> tuple[Any, Any | None, str, str]:
    """Return ``(term, schedule_or_None, target, kernel_name)``."""
    from loopty.backends.compiled import Compiled
    from loopty.ir.kernel import Kernel
    from loopty.ir.term import Term
    from loopty.pipeline.launches import LaunchPlan
    from loopty.schedule import Schedule

    if isinstance(obj, Schedule):
        if getattr(obj.source, "is_generic", False):
            raise TypeError(
                "Cannot analyze a generic Schedule with unbound DType/Const; "
                "call schedule.specialize(...) first."
            )
        return obj.term, obj, obj.target, obj.term.name
    if isinstance(obj, Compiled):
        return (
            obj._term,
            (obj._source if isinstance(obj._source, Schedule) else None),
            obj._target,
            obj._term.name,
        )
    if isinstance(obj, LaunchPlan):
        sc = obj._checked_schedule()
        return sc.term, sc, sc.target, sc.term.name
    if isinstance(obj, Kernel):
        if getattr(obj, "is_generic", False):
            raise TypeError(
                "Cannot analyze a generic @kernel with unbound DType/Const; "
                "call kernel.specialize(...) first."
            )
        return obj.term, None, "opencl", obj.term.name
    if isinstance(obj, Term):
        return obj, None, "opencl", obj.name
    raise TypeError(
        "Expected a Schedule, Kernel, Term, Compiled, or LaunchPlan; "
        f"got {type(obj).__name__}"
    )


def _array_shape_elements(
    arr_type: Any, shape_map: dict[str, int], defaulted: set[str]
) -> int:
    axes = getattr(arr_type, "axes", ()) or ()
    return (
        math.prod(_eval_dim_with_defaults(ax, shape_map, defaulted) for ax in axes)
        if axes
        else 1
    )


def _projected_access_elements(
    dom_concrete: Any,
    idx_tuple: tuple[Any, ...],
    *,
    cap: int | None = None,
) -> int:
    """Volume of unique ``dom_concrete`` points projected onto vars in ``idx_tuple``.

    When ``cap`` is supplied, indirect subscripts return ``cap`` and the
    projected volume is capped at ``cap`` (compulsory footprint mode).
    """
    import islpy as isl

    if not idx_tuple:
        return 1
    used_vars: set[str] = set()
    for ix in idx_tuple:
        if cap is not None and _collect_subscripts_generic(ix):
            return cap
        used_vars |= _expr_vars_generic(ix)
    dim_extents = _isl_dim_extents(dom_concrete)
    in_dom_vars = [v for v in dim_extents if v in used_vars]
    if not in_dom_vars:
        return 1
    try:
        all_names = list(dom_concrete.get_var_names(isl.dim_type.set))
        keep = set(in_dom_vars)
        if len(keep) == len(all_names):
            vol = _isl_set_cardinality(dom_concrete)
        else:
            proj = dom_concrete
            for d in range(len(all_names) - 1, -1, -1):
                if all_names[d] not in keep:
                    proj = proj.project_out(isl.dim_type.set, d, 1)
            vol = _isl_set_cardinality(proj)
    except Exception:  # noqa: BLE001
        vol = math.prod(dim_extents[v] for v in in_dom_vars)
    vol = max(1, vol)
    return min(cap, vol) if cap is not None else vol


def _access_footprint_elements(
    stmt_set_concrete: Any, idx_tuple: tuple[Any, ...], arr_total_elems: int
) -> int:
    return _projected_access_elements(stmt_set_concrete, idx_tuple, cap=arr_total_elems)


def _compute_algorithmic_metrics(
    term: Any,
    shape_map: dict[str, int],
    defaulted: set[str],
    *,
    assumptions: Any = None,
) -> tuple[float, float, dict[str, int], dict[str, int], dict[str, int]]:
    """Return ``(flops, compulsory_bytes, iter_vols, read_bytes, write_bytes)``."""
    from loopty.ir.term import ArrType

    arr_types = {name: typ for name, typ in term.params if isinstance(typ, ArrType)}
    arr_total_elems = {
        a: _array_shape_elements(t, shape_map, defaulted) for a, t in arr_types.items()
    }
    arr_itemsize = {
        a: _dtype_itemsize_and_kind(t.dtype)[0] for a, t in arr_types.items()
    }

    total_flops = 0.0
    iter_vols: dict[str, int] = {}
    read_unique: dict[str, int] = {}
    write_unique: dict[str, int] = {}

    def _bump(bucket: dict[str, int], aname: str, elems: int) -> None:
        bucket[aname] = min(arr_total_elems[aname], max(bucket.get(aname, 0), elems))

    for stmt in term.stmts:
        stmt_set = _fix_isl_set(
            stmt.domain, shape_map, defaulted, assumptions=assumptions
        )
        stmt_card = _isl_set_cardinality(stmt_set)
        iter_vols[stmt.id] = stmt_card

        stmt_flops = _count_term_expr_flops(
            stmt.expr,
            shape_map,
            defaulted,
            assumptions=assumptions,
            outer_card=stmt_card,
        )
        stmt_kind = getattr(stmt, "kind", "assign")
        if stmt_kind == "add" or (stmt_kind == "accumulate" and stmt_flops == 0.0):
            stmt_flops += float(stmt_card)
        total_flops += stmt_flops

        w_arr = stmt.assignee.array
        if w_arr in arr_types:
            w_elems = _access_footprint_elements(
                stmt_set, stmt.assignee.indices, arr_total_elems[w_arr]
            )
            _bump(write_unique, w_arr, w_elems)
            if stmt_kind in ("add", "accumulate"):
                _bump(read_unique, w_arr, w_elems)

        reds = _collect_reductions_generic(stmt.expr)
        sites = (
            [
                (
                    _fix_isl_set(
                        r.domain, shape_map, defaulted, assumptions=assumptions
                    ),
                    r.body,
                )
                for r in reds
            ]
            if reds
            else [(stmt_set, stmt.expr)]
        )
        for dom_s, expr_s in sites:
            for aname, idx_t in _collect_subscripts_generic(expr_s):
                if aname in arr_types:
                    _bump(
                        read_unique,
                        aname,
                        _access_footprint_elements(
                            dom_s, idx_t, arr_total_elems[aname]
                        ),
                    )

    read_bytes = {a: e * arr_itemsize[a] for a, e in read_unique.items()}
    write_bytes = {a: e * arr_itemsize[a] for a, e in write_unique.items()}
    compulsory_bytes = float(sum(read_bytes.values()) + sum(write_bytes.values()))
    if compulsory_bytes <= 0.0:
        compulsory_bytes = float(
            sum(arr_total_elems[a] * arr_itemsize[a] for a in arr_types)
        )
    return total_flops, max(1.0, compulsory_bytes), iter_vols, read_bytes, write_bytes


# }}}


# {{{ Schedule execution properties & Little's-Law model


def _estimate_grid_and_barriers(
    term: Any,
    sched: Any | None,
    profile: HardwareProfile,
    shape_map: dict[str, int],
    defaulted: set[str],
    *,
    code: str | None = None,
) -> dict[str, Any]:
    """Inspect schedule/Loopy IR for grid WGs, wg_size, load width, ILP, barriers."""
    from loopty.ir.term import ArrType
    from loopty.perf.cost_model import analyze_schedule

    steps = _schedule_step_names_and_kwargs(sched) if sched is not None else []
    step_names = {m for m, _, _ in steps}
    code_s = code or ""

    cm = None
    if sched is not None:
        try:
            cm = analyze_schedule(
                sched, device=profile.cost_model_device, shape_hints=shape_map
            )
        except Exception:  # noqa: BLE001
            cm = None

    wg_size = cm.wg_size if cm is not None else None
    local_mem_bytes = cm.local_mem_bytes if cm is not None else 0
    private_mem_bytes = cm.private_mem_bytes if cm is not None else 0
    est_wgs_per_sm = cm.estimated_wgs_per_sm if cm is not None else None
    est_occ_pct = cm.estimated_occupancy_pct if cm is not None else None
    warp_tail_waste_pct = cm.warp_tail_waste_pct if cm is not None else None
    coal_reads = cm.coalesced_global_reads if cm is not None else 0
    strided_reads = cm.strided_global_reads if cm is not None else 0
    coal_writes = cm.coalesced_global_writes if cm is not None else 0
    strided_writes = cm.strided_global_writes if cm is not None else 0
    static_barriers = cm.barrier_count if cm is not None else 0

    grid_workgroups = 1
    dynamic_barriers = static_barriers
    unroll_prod = 1
    unroll_factors: dict[str, int] = {}
    mapped_hw_inames: set[str] = set()
    vec_lanes = 1

    if sched is not None and getattr(sched, "buildable", (False, ""))[0]:
        try:
            import loopy as lp
            from loopy.kernel.data import (
                GroupInameTag,
                IlpBaseTag,
                LocalInameTag,
                UnrollTag,
                VectorizeTag,
            )

            t_unit = sched.kernel
            sub = t_unit.default_entrypoint
            g_dims, _ = sub.get_grid_size_upper_bounds_as_exprs(t_unit.callables_table)
            if g_dims:
                grid_workgroups = max(
                    1,
                    math.prod(
                        _eval_dim_with_defaults(gd, shape_map, defaulted, fallback=1)
                        for gd in g_dims
                    ),
                )

            iname_extents: dict[str, int] = {}
            for dom in sub.domains:
                iname_extents.update(
                    _isl_dim_extents(_fix_isl_set(dom, shape_map, defaulted))
                )

            for name, iname in sub.inames.items():
                ext = iname_extents.get(name, 1)
                for tag in iname.tags:
                    if isinstance(tag, GroupInameTag | LocalInameTag):
                        mapped_hw_inames.add(name)
                    if isinstance(tag, VectorizeTag):
                        vec_lanes = max(vec_lanes, max(1, ext))
                    elif isinstance(tag, UnrollTag | IlpBaseTag):
                        eff_ext = max(1, min(ext, 16))
                        unroll_factors[name] = max(unroll_factors.get(name, 1), eff_ext)
                        base_ax = re.sub(r"(?:_\d+)?_inner$", "", name)
                        if base_ax and base_ax != name:
                            unroll_factors[base_ax] = max(
                                unroll_factors.get(base_ax, 1), eff_ext
                            )
                        unroll_prod = min(16, unroll_prod * eff_ext)

            dyn_priv = {
                m.group(1)
                for w in (cm.warnings if cm is not None else ())
                if w.code == "DYNAMIC_PRIVATE_ARRAY_INDEX"
                and (m := re.search(r"'([^']+)'", w.summary))
            }
            for tv_name, tv in sub.temporary_variables.items():
                if (
                    getattr(tv, "address_space", None) == lp.AddressSpace.PRIVATE
                    and tv_name not in dyn_priv
                ):
                    tv_shape = getattr(tv, "shape", ())
                    if isinstance(tv_shape, tuple) and tv_shape:
                        dims = [_eval_symbolic_int(d, shape_map) for d in tv_shape]
                        if all(d is not None and d > 0 for d in dims):
                            n_acc = math.prod(d for d in dims if d is not None)
                            if n_acc >= 2:
                                unroll_prod = max(unroll_prod, min(16, int(n_acc)))

            def _is_seq(nm: str) -> bool:
                ino = sub.inames.get(nm)
                return ino is None or not any(
                    isinstance(t, GroupInameTag | LocalInameTag | UnrollTag)
                    for t in ino.tags
                )

            lin = getattr(sub, "linearization", None)
            if lin is not None:
                dyn = 0
                loop_stack: list[str] = []
                for item in lin:
                    cname = type(item).__name__
                    if cname == "EnterLoop":
                        loop_stack.append(item.iname)
                    elif cname == "LeaveLoop" and loop_stack:
                        loop_stack.pop()
                    elif cname == "Barrier":
                        dyn += math.prod(
                            max(1, iname_extents.get(ln, 1))
                            for ln in loop_stack
                            if _is_seq(ln)
                        )
                dynamic_barriers = max(static_barriers, dyn)
            elif static_barriers > 0:
                local_vars = {
                    n
                    for n, tv in sub.temporary_variables.items()
                    if getattr(tv, "address_space", None) == lp.AddressSpace.LOCAL
                }
                if local_vars:
                    insn_by_id = {i.id: i for i in sub.instructions}
                    dyn = 0
                    counted: set[str] = set()
                    for insn in sub.instructions:
                        r_loc = set(insn.read_dependency_names()) & local_vars
                        w_loc = set(insn.write_dependency_names()) & local_vars
                        if not (r_loc or w_loc):
                            continue
                        for dep_id in getattr(insn, "depends_on", ()) or ():
                            src = insn_by_id.get(dep_id)
                            if src is None or src.id == insn.id:
                                continue
                            src_w = set(src.write_dependency_names()) & local_vars
                            src_r = set(src.read_dependency_names()) & local_vars
                            if (src_w & (r_loc | w_loc)) or (src_r & w_loc):
                                if insn.id not in counted:
                                    counted.add(insn.id)
                                    dyn += math.prod(
                                        max(1, iname_extents.get(ln, 1))
                                        for ln in (
                                            insn.within_inames & src.within_inames
                                        )
                                        if _is_seq(ln)
                                    )
                                break
                    dynamic_barriers = max(static_barriers, dyn)
        except Exception:  # noqa: BLE001
            pass
    elif sched is None and profile.kind == "gpu" and term.stmts:
        grid_workgroups = max(
            1,
            _isl_set_cardinality(
                _fix_isl_set(term.stmts[0].domain, shape_map, defaulted)
            ),
        )

    elem_bytes = [
        _dtype_itemsize_and_kind(t.dtype)[0]
        for _, t in term.params
        if isinstance(t, ArrType)
    ]
    base_elem_bytes = min(elem_bytes) if elem_bytes else 4
    load_bytes = base_elem_bytes * max(1, vec_lanes)
    if "_mm512_" in code_s or "__m512" in code_s:
        load_bytes = max(load_bytes, 64)
    elif "_mm256_" in code_s or "__m256" in code_s:
        load_bytes = max(load_bytes, 32)
    elif any(
        tok in code_s
        for tok in (
            "float4",
            "double2",
            "int4",
            "v128.load",
            "wasm_v128_load",
            "__m128",
        )
    ):
        load_bytes = max(load_bytes, 16)
    elif {"simd", "vectorize", "tile_waterfall"} & step_names:
        for m, a, kw in steps:
            if m == "vectorize":
                w = a[1] if (len(a) >= 2 and isinstance(a[1], int)) else kw.get("width")
                if isinstance(w, int):
                    load_bytes = max(load_bytes, base_elem_bytes * w)
        if profile.kind in ("cpu", "wasm"):
            load_bytes = max(load_bytes, profile.native_simd_bits // 8)
    elif "mma_tile" in step_names or "wmma::" in code_s:
        load_bytes = max(load_bytes, 16)
    load_bytes = min(profile.vector_load_max_bytes, max(1, load_bytes))

    if code_s:
        code_barriers = len(re.findall(r"\b(?:barrier|__syncthreads)\s*\(", code_s))
        static_barriers = max(static_barriers, code_barriers)
        dynamic_barriers = max(dynamic_barriers, code_barriers)

    split_factors: dict[str, int] = {}
    for m, a, kw in steps:
        if m == "split" and len(a) >= 2 and isinstance(a[1], int):
            ax = _handle_axis_name(a[0])
            split_factors[ax] = max(split_factors.get(ax, 1), int(a[1]))
        elif m == "tile" and len(a) >= 4:
            for h, f in ((a[0], a[2]), (a[1], a[3])):
                if isinstance(f, int):
                    ax = _handle_axis_name(h)
                    split_factors[ax] = max(split_factors.get(ax, 1), int(f))
        elif m in ("unroll", "ilp") and len(a) >= 1:
            ax = _handle_axis_name(a[0])
            uf = kw.get("factor") if m == "unroll" else None
            eff = (
                int(uf)
                if (isinstance(uf, int) and uf > 1)
                else split_factors.get(ax, 1)
            )
            if eff > 1:
                unroll_factors[ax] = max(unroll_factors.get(ax, 1), eff)
                unroll_prod = max(unroll_prod, min(16, eff))
        elif m == "mma_tile":
            for k_ax in ("m", "n", "k"):
                split_factors[f"_mma_{k_ax}"] = int(kw.get(k_ax, 16))
        elif m == "tile_waterfall":
            widths = kw.get("widths") or (a[1] if len(a) > 1 else (4,))
            if isinstance(widths, Sequence) and widths:
                split_factors["_waterfall"] = max(int(w) for w in widths)

    if code_s:
        for m_unr in re.finditer(r"#pragma\s+unroll\s+(\d+)", code_s):
            unroll_prod = max(unroll_prod, min(16, int(m_unr.group(1))))

    if (
        warp_tail_waste_pct is None
        and profile.kind == "gpu"
        and wg_size is not None
        and wg_size > 0
        and profile.warp_size > 0
    ):
        eff_lanes = math.ceil(wg_size / profile.warp_size) * profile.warp_size
        warp_tail_waste_pct = 100.0 * (1.0 - wg_size / eff_lanes)

    return {
        "cm": cm,
        "wg_size": wg_size,
        "local_mem_bytes": local_mem_bytes,
        "private_mem_bytes": private_mem_bytes,
        "est_wgs_per_sm": est_wgs_per_sm,
        "est_occ_pct": est_occ_pct,
        "warp_tail_waste_pct": warp_tail_waste_pct,
        "coal_reads": coal_reads,
        "strided_reads": strided_reads,
        "coal_writes": coal_writes,
        "strided_writes": strided_writes,
        "static_barriers": static_barriers,
        "dynamic_barriers": dynamic_barriers,
        "grid_workgroups": grid_workgroups,
        "load_bytes": load_bytes,
        "ilp": min(4.0, float(max(1, unroll_prod))),
        "split_factors": split_factors,
        "unroll_factors": unroll_factors,
        "mapped_hw_inames": mapped_hw_inames,
    }


def _compute_littles_law(
    profile: HardwareProfile,
    sched_info: Mapping[str, Any],
    *,
    scheduled_bytes: float,
    compute_time_us: float,
) -> LittlesLawAnalysis:
    """Compute Little's-Law bytes-in-flight, utilization, and bottleneck regime."""
    load_bytes = int(sched_info["load_bytes"])
    load_bits = load_bytes * 8
    grid_wgs = max(1, int(sched_info["grid_workgroups"]))
    wg_size = sched_info["wg_size"]
    est_wgs_per_sm = sched_info["est_wgs_per_sm"]
    ilp = float(sched_info["ilp"])
    dyn_barriers = int(sched_info["dynamic_barriers"])

    total_strided = int(sched_info["strided_reads"]) + int(sched_info["strided_writes"])
    total_acc = (
        int(sched_info["coal_reads"]) + int(sched_info["coal_writes"]) + total_strided
    )
    coalescing_eff = (
        max(0.125, 1.0 - 0.85 * (total_strided / total_acc)) if total_acc > 0 else 1.0
    )

    if profile.kind == "gpu":
        active_sms = min(profile.num_sms, grid_wgs)
        eff_wg = wg_size if (wg_size is not None and wg_size > 0) else profile.warp_size
        warps_per_wg = max(1, math.ceil(eff_wg / profile.warp_size))
        wgs_per_sm_avail = max(1, math.ceil(grid_wgs / max(1, active_sms)))
        max_res_wgs = (
            max(1, int(est_wgs_per_sm))
            if (est_wgs_per_sm is not None and est_wgs_per_sm > 0)
            else max(1, profile.max_warps_per_sm // warps_per_wg)
        )
        active_warps = active_sms * min(wgs_per_sm_avail, max_res_wgs) * warps_per_wg
        active_lanes = min(profile.warp_size, eff_wg)
        bytes_per_issue = float(active_lanes * load_bytes) * (
            coalescing_eff if coalescing_eff < 0.5 else 1.0
        )
        bytes_in_flight = float(active_warps) * ilp * bytes_per_issue
    else:
        active_sms = min(profile.num_sms, max(1, grid_wgs))
        active_warps = active_sms * max(1, load_bytes // 4)
        prefetch_lines = 4.0 if profile.kind == "cpu" else 2.0
        bytes_in_flight = (
            float(active_sms)
            * max(1.0, ilp)
            * prefetch_lines
            * float(profile.cache_line_bytes)
        )

    bdp = profile.bandwidth_delay_product_bytes
    utilization = min(1.0, bytes_in_flight / max(1.0, bdp))
    latency_limited_gb_s = min(
        profile.peak_bw_gb_s, bytes_in_flight / max(1e-9, profile.dram_latency_ns)
    )
    barrier_us = profile.barrier_latency_us * float(dyn_barriers)
    launch_us = profile.launch_latency_us
    floor_us = barrier_us + launch_us
    eff_bw = max(1e-6, min(profile.peak_bw_gb_s * coalescing_eff, latency_limited_gb_s))
    mem_time_us = scheduled_bytes / (eff_bw * 1e3)
    body_time_us = max(compute_time_us, mem_time_us)

    if floor_us > body_time_us and floor_us > 0.0:
        regime = "barrier_launch_bound"
        diagnosis = (
            f"Barrier/launch overhead ({barrier_us:.2f} us for {dyn_barriers} dynamic "
            f"barriers + {launch_us:.2f} us launch) dominates body time "
            f"({body_time_us:.2f} us)."
        )
    elif mem_time_us >= compute_time_us:
        if utilization < 0.55:
            regime = "latency_bound"
            reasons: list[str] = []
            if profile.kind == "gpu" and active_sms < profile.num_sms:
                reasons.append(
                    f"underfilled grid ({grid_wgs} WGs on {profile.num_sms} SMs)"
                )
            if load_bits < profile.native_simd_bits:
                reasons.append(
                    f"narrow {load_bits}-bit loads "
                    f"(device supports {profile.native_simd_bits}-bit vector loads)"
                )
            if dyn_barriers >= 8:
                reasons.append(f"{dyn_barriers} dynamic loop barriers")
            if coalescing_eff < 0.8:
                reasons.append(
                    f"strided global access ({100.0 * coalescing_eff:.0f}% coalescing)"
                )
            why = "; ".join(reasons) or "insufficient bytes in flight"
            diagnosis = (
                f"Little's-Law latency bound: only {bytes_in_flight:,.0f} B in flight "
                f"vs {bdp:,.0f} B bandwidth-delay product "
                f"({100.0 * utilization:.1f}% BW saturation, "
                f"~{latency_limited_gb_s:,.1f} GB/s) due to {why}."
            )
        else:
            regime = "bandwidth_bound"
            diagnosis = (
                f"True memory-bandwidth bound at {eff_bw:,.1f} GB/s "
                f"(Little's-Law utilization {100.0 * utilization:.1f}%, "
                f"coalescing {100.0 * coalescing_eff:.0f}%)."
            )
    else:
        regime = "compute_pipe_bound"
        diagnosis = (
            f"Compute-pipe bound ({compute_time_us:.2f} us compute vs "
            f"{mem_time_us:.2f} us memory); Little's-Law utilization "
            f"{100.0 * utilization:.1f}%."
        )

    return LittlesLawAnalysis(
        cache_line_bytes=profile.cache_line_bytes,
        load_width_bits=load_bits,
        load_bytes=load_bytes,
        coalescing_efficiency=coalescing_eff,
        grid_workgroups=grid_wgs,
        active_sms=active_sms,
        active_warps_or_lanes=active_warps,
        ilp=ilp,
        bytes_in_flight=bytes_in_flight,
        bandwidth_delay_product_bytes=bdp,
        littles_law_utilization=utilization,
        latency_limited_gb_s=latency_limited_gb_s,
        dynamic_barriers=dyn_barriers,
        barrier_overhead_us=barrier_us,
        launch_overhead_us=launch_us,
        regime=regime,
        diagnosis=diagnosis,
    )


def _estimate_scheduled_global_bytes(
    term: Any,
    compulsory_bytes: float,
    contractions: list[_ContractionInfo],
    sched_info: Mapping[str, Any],
    shape_map: dict[str, int],
    defaulted: set[str],
    *,
    read_bytes: Mapping[str, int] | None = None,
    write_bytes: Mapping[str, int] | None = None,
    assumptions: Any = None,
) -> float:
    """Estimate scheduled global bytes moved, accounting for tiling reuse & gathers."""
    from loopty.ir.term import ArrType

    arr_types = {name: typ for name, typ in term.params if isinstance(typ, ArrType)}
    split_factors: Mapping[str, int] = sched_info["split_factors"]
    unroll_factors: Mapping[str, int] = sched_info.get("unroll_factors", {})
    local_mem = int(sched_info["local_mem_bytes"])
    extra_bytes = 0.0

    for c in contractions:
        if not c.is_2d_matmul:
            continue
        stmt = term.stmt(c.stmt_id)
        reds = _collect_reductions_generic(stmt.expr)
        cset = _fix_isl_set(
            reds[0].domain if reds else stmt.domain,
            shape_map,
            defaulted,
            assumptions=assumptions,
        )
        iter_vol = float(_isl_set_cardinality(cset))
        if iter_vol <= 0:
            continue
        axis_reuse = [
            max(split_factors.get(ax, 1), unroll_factors.get(ax, 1))
            for ax in c.output_axes
        ]
        max_tile = max(axis_reuse) if axis_reuse else 1
        if "_mma_m" in split_factors:
            tile_reuse = float(max(16, split_factors["_mma_m"]))
        elif local_mem > 0:
            tile_reuse = max(8.0, float(max_tile if max_tile > 1 else 16))
        elif max_tile > 1:
            tile_reuse = (4.0 if unroll_factors else 1.0) * float(max_tile)
        else:
            tile_reuse = 4.0
        lhs_sz = _dtype_itemsize_and_kind(
            getattr(arr_types.get(c.lhs_array), "dtype", None)
        )[0]
        rhs_sz = _dtype_itemsize_and_kind(
            getattr(arr_types.get(c.rhs_array), "dtype", None)
        )[0]
        extra_bytes += max(
            0.0,
            iter_vol * float(lhs_sz + rhs_sz) / max(1.0, tile_reuse) - compulsory_bytes,
        )

    gather_read: dict[str, float] = {}
    scatter_write: dict[str, float] = {}
    for stmt in term.stmts:
        stmt_set = _fix_isl_set(
            stmt.domain, shape_map, defaulted, assumptions=assumptions
        )
        w_arr = stmt.assignee.array
        if w_arr in arr_types and any(
            _collect_subscripts_generic(ix) for ix in stmt.assignee.indices
        ):
            w_sz, _ = _dtype_itemsize_and_kind(arr_types[w_arr].dtype)
            rw_mult = (
                2.0 if getattr(stmt, "kind", "assign") in ("add", "accumulate") else 1.0
            )
            vol = float(_projected_access_elements(stmt_set, stmt.assignee.indices))
            scatter_write[w_arr] = scatter_write.get(
                w_arr, 0.0
            ) + rw_mult * vol * float(w_sz)

        reds = _collect_reductions_generic(stmt.expr)
        sites = (
            [
                (
                    _fix_isl_set(
                        r.domain, shape_map, defaulted, assumptions=assumptions
                    ),
                    r.body,
                )
                for r in reds
            ]
            if reds
            else [(stmt_set, stmt.expr)]
        )
        for dom_c, body in sites:
            for aname, idx_t in _collect_subscripts_generic(body):
                if aname in arr_types and any(
                    _collect_subscripts_generic(ix) for ix in idx_t
                ):
                    r_sz, _ = _dtype_itemsize_and_kind(arr_types[aname].dtype)
                    gather_read[aname] = gather_read.get(aname, 0.0) + float(
                        _projected_access_elements(dom_c, idx_t)
                    ) * float(r_sz)

    for bucket, comp in (
        (gather_read, read_bytes or {}),
        (scatter_write, write_bytes or {}),
    ):
        for aname, g_bytes in bucket.items():
            base_b = float(comp.get(aname, 0))
            if g_bytes > base_b:
                extra_bytes += g_bytes - base_b

    return max(compulsory_bytes, compulsory_bytes + extra_bytes)


# }}}


# {{{ Public API: analyze_roofline


def analyze_roofline(
    term_or_sched: Any,
    profile: HardwareProfile | str | Any | None = None,
    *,
    shapes: Mapping[str, int] | None = None,
    code: str | None = None,
    allow_mixed_precision: bool = False,
) -> RooflineReport:
    """Compute a 3-layer hardware-pipe roofline + Little's-Law report."""
    term, sched, target, kname = _unwrap_term_and_sched(term_or_sched)
    hw = resolve_hardware_profile(profile, target=target)

    shape_map: dict[str, int] = {}
    if sched is not None:
        for k, v in getattr(sched, "_sizes", {}).items():
            if isinstance(v, int | np.integer) and not isinstance(v, bool):
                shape_map[str(k)] = int(v)
    if shapes:
        shape_map.update({str(k): int(v) for k, v in shapes.items()})

    defaulted: set[str] = set()
    assumptions = getattr(sched, "_assumptions", None) if sched is not None else None

    flops, compulsory_bytes, _iter_vols, r_bytes, w_bytes = (
        _compute_algorithmic_metrics(
            term, shape_map, defaulted, assumptions=assumptions
        )
    )
    sched_info = _estimate_grid_and_barriers(
        term, sched, hw, shape_map, defaulted, code=code
    )
    cm = sched_info["cm"]
    if (
        flops <= 0.0
        and cm is not None
        and cm.estimated_flops_per_wg
        and cm.estimated_flops_per_wg > 0.0
    ):
        flops = float(cm.estimated_flops_per_wg) * float(
            max(1, int(sched_info["grid_workgroups"]))
        )

    alg_ai = flops / max(1.0, compulsory_bytes)
    contractions = _detect_contractions(term)
    emitted_pipe, emitted_peak, best_pipe, best_peak, pipe_warn = (
        _detect_emitted_and_best_pipe(
            term,
            sched,
            hw,
            contractions,
            target=target,
            code=code,
            allow_mixed_precision=allow_mixed_precision,
        )
    )

    def _pipe_roof(peak: float) -> tuple[float, float]:
        roof = min(peak, hw.peak_bw_gb_s * alg_ai) if flops > 0 else 0.0
        t_us = (
            flops / (roof * 1e3)
            if (flops > 0 and roof > 0)
            else compulsory_bytes / (hw.peak_bw_gb_s * 1e3)
        )
        return roof, t_us

    alg_peak_gflops, alg_min_time_us = _pipe_roof(best_peak)
    emitted_roof_gflops, emitted_time_us = _pipe_roof(emitted_peak)

    scheduled_bytes = _estimate_scheduled_global_bytes(
        term,
        compulsory_bytes,
        contractions,
        sched_info,
        shape_map,
        defaulted,
        read_bytes=r_bytes,
        write_bytes=w_bytes,
        assumptions=assumptions,
    )
    if hw.kind == "gpu":
        sm_util = min(
            1.0, float(max(1, int(sched_info["grid_workgroups"]))) / float(hw.num_sms)
        )
        occ_pct = sched_info["est_occ_pct"]
        occ_util = (
            max(0.05, min(1.0, float(occ_pct) / 50.0)) if occ_pct is not None else 0.5
        )
        eff_compute_gflops = emitted_peak * sm_util * occ_util
    else:
        eff_compute_gflops = emitted_peak
    compute_time_us = (
        flops / (max(1e-9, eff_compute_gflops) * 1e3) if flops > 0 else 0.0
    )

    ll = _compute_littles_law(
        hw, sched_info, scheduled_bytes=scheduled_bytes, compute_time_us=compute_time_us
    )
    eff_bw = max(
        1e-6, min(hw.peak_bw_gb_s * ll.coalescing_efficiency, ll.latency_limited_gb_s)
    )
    memory_time_us = scheduled_bytes / (eff_bw * 1e3)
    floor_us = ll.barrier_overhead_us + ll.launch_overhead_us
    est_time_us = max(compute_time_us, memory_time_us) + floor_us

    notes: list[str] = []
    if defaulted:
        notes.append(
            "Defaulted unbound symbolic parameter(s): "
            + ", ".join(f"{k}={shape_map[k]}" for k in sorted(defaulted))
            + ". Pass shapes={...} for exact problem dimensions."
        )
    warp_tail_waste_pct, wg_sz = (
        sched_info["warp_tail_waste_pct"],
        sched_info["wg_size"],
    )
    if (
        hw.kind == "gpu"
        and wg_sz is not None
        and wg_sz > hw.warp_size
        and warp_tail_waste_pct is not None
        and warp_tail_waste_pct >= 10.0
    ):
        sev = "HIGH" if warp_tail_waste_pct >= 25.0 else "MEDIUM"
        notes.append(
            f"[{sev}] WARP_TAIL_WASTE: work-group size {wg_sz} wastes "
            f"{warp_tail_waste_pct:.1f}% lanes on {hw.warp_size}-thread warps; "
            f"choose a multiple of {hw.warp_size}."
        )

    return RooflineReport(
        kernel_name=kname,
        target=target,
        profile=hw,
        resolved_shapes=dict(shape_map),
        algorithmic_min=AlgorithmicLayer(
            flops=flops,
            compulsory_bytes=compulsory_bytes,
            arithmetic_intensity=alg_ai,
            peak_gflops_best_pipe=alg_peak_gflops,
            min_time_us=alg_min_time_us,
        ),
        isa_pipe_ceiling=ISAPipeLayer(
            emitted_pipe=emitted_pipe,
            emitted_pipe_peak_gflops=emitted_peak,
            best_eligible_pipe=best_pipe,
            best_eligible_pipe_peak_gflops=best_peak,
            pipe_gap_ratio=best_peak / max(1e-9, emitted_peak),
            emitted_roofline_gflops=emitted_roof_gflops,
            emitted_time_us=emitted_time_us,
            warning=pipe_warn,
        ),
        scheduled_ceiling=ScheduledLayer(
            scheduled_global_bytes=scheduled_bytes,
            scheduled_arithmetic_intensity=flops / max(1.0, scheduled_bytes),
            coalescing_efficiency=ll.coalescing_efficiency,
            effective_bw_gb_s=eff_bw,
            compute_time_us=compute_time_us,
            memory_time_us=memory_time_us,
            barrier_launch_floor_us=floor_us,
            estimated_time_us=est_time_us,
            achievable_gflops=flops / (est_time_us * 1e3)
            if (flops > 0 and est_time_us > 0)
            else 0.0,
            roofline_fraction=min(1.0, alg_min_time_us / est_time_us)
            if est_time_us > 0
            else 0.0,
            emitted_roofline_fraction=min(1.0, emitted_time_us / est_time_us)
            if est_time_us > 0
            else 0.0,
            bottleneck=ll.regime,
        ),
        littles_law=ll,
        defaulted_shapes=tuple(sorted(defaulted)),
        notes=tuple(notes),
        warp_tail_waste_pct=warp_tail_waste_pct,
    )


# }}}


# {{{ Polyhedral Transformation-Opportunity Discovery


def _suggest_pipeline_fusion(
    pipeline: Any, profile: HardwareProfile, shapes: Mapping[str, int] | None
) -> list[OptimizationOpportunity]:
    """Detect high intermediate HBM/DRAM traffic across Pipeline stages."""
    shape_map: dict[str, int] = dict(getattr(pipeline, "size_hints", {}) or {})
    if shapes:
        shape_map.update({str(k): int(v) for k, v in shapes.items()})
    defaulted: set[str] = set()

    buf_shapes: Mapping[str, tuple[Any, ...]] = getattr(pipeline, "_buffer_shapes", {})
    buf_dtypes: Mapping[str, Any] = getattr(pipeline, "_buffer_dtypes", {})
    buf_is_scalar: Mapping[str, bool] = getattr(pipeline, "_buffer_is_scalar", {})
    inputs = set(getattr(pipeline, "inputs", ()))
    outputs = set(getattr(pipeline, "outputs", ()))
    scratch = set(getattr(pipeline, "scratch_buffers", ()))

    def _buf_nbytes(name: str) -> float:
        shape = () if buf_is_scalar.get(name, False) else buf_shapes.get(name, ())
        if not shape:
            return 0.0
        elems = math.prod(
            _eval_dim_with_defaults(d, shape_map, defaulted) for d in shape
        )
        return float(elems * _dtype_itemsize_and_kind(buf_dtypes.get(name))[0])

    write_counts: dict[str, int] = {}
    read_counts: dict[str, int] = {}
    flat_stages = getattr(pipeline, "_flat_stages", ())
    for flat in flat_stages:
        mult = math.prod(
            max(1, int(_eval_symbolic_int(lp_node.count, shape_map) or 1))
            for lp_node in getattr(flat, "loop_stack", ())
        )
        for b in getattr(flat, "written_buffers", ()):
            if not buf_is_scalar.get(b, False):
                write_counts[b] = write_counts.get(b, 0) + mult
        for b in getattr(flat, "read_buffers", ()):
            if not buf_is_scalar.get(b, False):
                read_counts[b] = read_counts.get(b, 0) + mult

    intermediates = {
        b
        for b in ((scratch | (set(write_counts) & set(read_counts))) - inputs)
        if write_counts.get(b, 0) > 0 and read_counts.get(b, 0) > 0
    }
    io_bytes = sum(
        _buf_nbytes(b) for b in (inputs | outputs) if not buf_is_scalar.get(b, False)
    )
    offenders = [
        (b, rw)
        for b in sorted(intermediates)
        if (
            rw := float(write_counts.get(b, 0) + read_counts.get(b, 0)) * _buf_nbytes(b)
        )
        > 0
    ]
    inter_traffic = sum(rw for _, rw in offenders)
    if not (
        offenders
        and (
            inter_traffic > io_bytes
            or (io_bytes > 0 and inter_traffic >= 0.5 * io_bytes)
        )
    ):
        return []

    def _fmt_rw(rw: float) -> str:
        return f"{rw / (1 << 20):.2f} MB" if rw >= (1 << 20) else f"{rw / 1024:.1f} KiB"

    top_names = ", ".join(
        f"{b} ({_fmt_rw(rw)})" for b, rw in sorted(offenders, key=lambda x: -x[1])[:4]
    )
    return [
        OptimizationOpportunity(
            "kernel_fusion",
            f"Fuse {len(flat_stages)}-stage pipeline to eliminate intermediate traffic",
            round(max(1.2, (io_bytes + inter_traffic) / max(1.0, io_bytes)), 2),
            f"Intermediate buffer round-trips ({inter_traffic:,.0f} B across "
            f"{top_names}) exceed compulsory I/O ({io_bytes:,.0f} B) by "
            f"{inter_traffic / max(1.0, io_bytes):.2f}x on {profile.name}.",
            "fuse_kernels(stage_a, stage_b)  # or Schedule.tile_waterfall(...)",
            1,
            {
                "intermediate_bytes": inter_traffic,
                "io_bytes": io_bytes,
                "buffers": [b for b, _ in offenders],
            },
        )
    ]


def _accepted_mma_tile(
    given: Any, output: str, is_f64: bool, hw: HardwareProfile, sizes: Mapping[str, int]
) -> str | None:
    """The ``mma_tile`` call that this kernel takes at ``sizes``, or ``None``.

    The step itself is asked, so what it refuses is not advised.
    """
    from loopty.schedule import IllegalCast, Schedule, UnbuildableSchedule

    kernel = given.source if isinstance(given, Schedule) else given
    handle = getattr(kernel, output, None)
    if handle is None:
        return None
    if isinstance(given, Schedule) and given.target == "cuda":
        target = given._raw_target
        starts = [("sched", given), (f"Schedule(kernel, target={target!r})", None)]
    else:
        # A name of its own: "cuda" alone would look for a device here.
        target = {"hopper_gpu": "cuda:sm_90a", "blackwell_gpu": "cuda:sm_100a"}.get(
            hw.name, "cuda:sm_80"
        )
        starts = [(f"Schedule(kernel, target={target!r})", None)]
    m, n, k = (8, 8, 4) if is_f64 else (16, 16, 16)
    options: dict[str, Any] = {"m": m, "n": n, "k": k}
    shown = f"m={m}, n={n}, k={k}"
    if is_f64:
        options["dtype"] = np.float64
        shown += ", dtype=np.float64"
    for text, sched in starts:
        for trans_b in (False, True):
            try:
                tried = sched or Schedule(kernel, target=target)
                said = text
                for name, value in sizes.items():
                    size = getattr(kernel, name, None)
                    if size is not None and value % m == 0:
                        tried = tried.assume(size % m == 0)
                        said += f".assume(kernel.{name} % {m} == 0)"
                tried.mma_tile(handle, trans_b=trans_b, **options)
            except (IllegalCast, UnbuildableSchedule, ValueError):
                continue
            also = ", trans_b=True" if trans_b else ""
            return f"{said}.mma_tile(kernel.{output}, {shown}{also})"
    return None


def suggest_optimizations(
    term_or_sched_or_pipeline: Any,
    profile: HardwareProfile | str | Any = "hopper_gpu",
    *,
    shapes: Mapping[str, int] | None = None,
    allow_mixed_precision: bool = False,
) -> list[OptimizationOpportunity]:
    """Discover polyhedral and hardware-pipe optimization opportunities from IR/ISL."""
    from loopty.ir.term import ArrType
    from loopty.pipeline.arena import Pipeline

    if getattr(term_or_sched_or_pipeline, "_pipeline", None) is not None:
        term_or_sched_or_pipeline = term_or_sched_or_pipeline._pipeline
    if isinstance(term_or_sched_or_pipeline, Pipeline):
        hw = resolve_hardware_profile(profile, target="c")
        opps = _suggest_pipeline_fusion(term_or_sched_or_pipeline, hw, shapes)
        seen_terms: set[int] = set()
        merged_shapes = {
            **dict(getattr(term_or_sched_or_pipeline, "size_hints", {}) or {}),
            **({str(k): int(v) for k, v in shapes.items()} if shapes else {}),
        }
        for flat in getattr(term_or_sched_or_pipeline, "_flat_stages", ()):
            st_obj = flat.stage.schedule
            if id(st_obj) in seen_terms:
                continue
            seen_terms.add(id(st_obj))
            try:
                st_label = flat.stage.name or flat.term.name
                for o in suggest_optimizations(
                    st_obj,
                    hw,
                    shapes=merged_shapes,
                    allow_mixed_precision=allow_mixed_precision,
                ):
                    if o.kind != "kernel_fusion":
                        opps.append(
                            replace(
                                o,
                                title=f"[{st_label}] {o.title}",
                                priority=o.priority + 1,
                                metadata=dict(o.metadata),
                            )
                        )
            except Exception:  # noqa: BLE001
                continue
        opps.sort(key=lambda o: (o.priority, -o.estimated_speedup))
        return opps

    term, sched, target, _kname = _unwrap_term_and_sched(term_or_sched_or_pipeline)
    hw = resolve_hardware_profile(profile, target=target)
    report = analyze_roofline(
        term_or_sched_or_pipeline,
        hw,
        shapes=shapes,
        allow_mixed_precision=allow_mixed_precision,
    )
    shape_map, defaulted = dict(report.resolved_shapes), set(report.defaulted_shapes)
    assumptions = getattr(sched, "_assumptions", None) if sched is not None else None
    steps = _schedule_step_names_and_kwargs(sched) if sched is not None else []
    arr_types = {name: typ for name, typ in term.params if isinstance(typ, ArrType)}
    temp_enclosing = _temp_enclosing_inames(term, arr_types)
    opps: list[OptimizationOpportunity] = []
    contractions = _detect_contractions(term)

    # 1. Contraction -> MMA / 2D-local / dot_isa
    isa_c = report.isa_pipe_ceiling
    if contractions and isa_c.pipe_gap_ratio >= (
        1.5 if isa_c.best_eligible_pipe == "tensor_fp64" else 2.0
    ):
        c0, gap = contractions[0], isa_c.pipe_gap_ratio
        meta = {
            "stmt_id": c0.stmt_id,
            "pipe_gap": gap,
            "best_pipe": isa_c.best_eligible_pipe,
        }
        tile = None
        if c0.is_widening_int:
            isa_hint = (
                "wasm_relaxed_simd"
                if "wasm_relaxed_simd" in (hw.name, hw.cost_model_device)
                else ("cuda_dp4a" if hw.kind == "gpu" else "x86_avx2")
            )
            k_ax = c0.reduction_axes[0] if c0.reduction_axes else "k"
            opps.append(
                OptimizationOpportunity(
                    "contraction_pipe",
                    f"Lower integer dot contraction ({c0.out_array}) onto "
                    f"{isa_hint} widening dot ISA",
                    round(gap, 1),
                    f"Contraction {c0.out_array} += {c0.lhs_array} * {c0.rhs_array} "
                    f"runs on '{isa_c.emitted_pipe}', leaving ~{gap:.1f}x widening "
                    f"dot throughput unused on {hw.name}.",
                    f"sched.vectorize(kernel.{k_ax}, pattern={isa_hint!r})",
                    1,
                    meta,
                )
            )
        elif (
            c0.is_2d_matmul
            and hw.supports_tensor_core
            and isa_c.best_eligible_pipe in ("tensor_fp64", "tensor_fp16")
        ):
            tile = _accepted_mma_tile(
                sched or term_or_sched_or_pipeline, c0.out_array,
                isa_c.best_eligible_pipe == "tensor_fp64", hw, shape_map,
            )
        if tile is not None:
            is_f64 = isa_c.best_eligible_pipe == "tensor_fp64"
            em_tf = isa_c.emitted_pipe_peak_gflops / 1e3
            best_tf = isa_c.best_eligible_pipe_peak_gflops / 1e3
            opps.append(
                OptimizationOpportunity(
                    "contraction_pipe",
                    (
                        f"Map FP64 contraction ({c0.out_array}) onto FP64 DMMA "
                        "Tensor Cores (8x8x4)"
                        if is_f64
                        else f"Map contraction ({c0.out_array}) onto Tensor Cores "
                        "(mma_tile) or 2D local tiling"
                    ),
                    round(gap, 1),
                    f"2D {'FP64 ' if is_f64 else ''}contraction {c0.out_array} += "
                    f"{c0.lhs_array} * {c0.rhs_array} runs on "
                    f"'{isa_c.emitted_pipe}' ({em_tf:.1f} TFLOP/s) vs "
                    f"{'FP64 DMMA' if is_f64 else 'Tensor Core'} peak "
                    f"({best_tf:.1f} TFLOP/s, ~{gap:.1f}x headroom).",
                    tile,
                    1,
                    meta,
                )
            )
        elif not c0.is_widening_int and isa_c.best_eligible_pipe not in (
            "scalar_fp32", "scalar_fp64", "tensor_fp64", "tensor_fp16",
        ):
            ax = (
                c0.output_axes[-1]
                if c0.output_axes
                else (c0.reduction_axes[0] if c0.reduction_axes else "j")
            )
            opps.append(
                OptimizationOpportunity(
                    "contraction_pipe",
                    f"Vectorize / register-tile contraction ({c0.out_array}) onto "
                    f"{isa_c.best_eligible_pipe}",
                    round(gap, 1),
                    f"Contraction {c0.out_array} runs on scalar pipe "
                    f"'{isa_c.emitted_pipe}', leaving ~{gap:.1f}x SIMD pipe "
                    f"throughput unused on {hw.name}.",
                    f"sched.tile_waterfall(kernel.{ax}, widths=(8, 4, 1)) "
                    f"# or sched.vectorize(kernel.{ax})",
                    1,
                    meta,
                )
            )

    # 2. Low Grid Parallelism -> Split-K (reduction axes ONLY)
    if hw.kind == "gpu" and report.littles_law.grid_workgroups < 2 * hw.num_sms:
        grid_wgs = report.littles_law.grid_workgroups
        output_parallel_axes: set[str] = (
            set().union(*temp_enclosing.values()) if temp_enclosing else set()
        )
        for st in term.stmts:
            if st.assignee.array in arr_types:
                for ix in st.assignee.indices:
                    output_parallel_axes |= _expr_vars_generic(ix)
        if sched is not None and getattr(sched, "buildable", (False, ""))[0]:
            try:
                from loopy.kernel.data import GroupInameTag, LocalInameTag

                for nm, ino in sched.kernel.default_entrypoint.inames.items():
                    if any(
                        isinstance(t, GroupInameTag | LocalInameTag) for t in ino.tags
                    ):
                        output_parallel_axes.add(nm)
                        base_nm = re.sub(r"(?:_\d+)?_(?:outer|inner)$", "", nm)
                        if base_nm:
                            output_parallel_axes.add(base_nm)
            except Exception:  # noqa: BLE001
                pass

        best_red: tuple[str, int] | None = None
        for stmt in term.stmts:
            out_vars = (
                set().union(*(_expr_vars_generic(ix) for ix in stmt.assignee.indices))
                if stmt.assignee.indices
                else set()
            )
            for red in _collect_reductions_generic(stmt.expr):
                exts = _isl_dim_extents(
                    _fix_isl_set(
                        red.domain, shape_map, defaulted, assumptions=assumptions
                    )
                )
                for rax in red.inames:
                    if rax not in output_parallel_axes and (
                        best_red is None or exts.get(rax, 0) > best_red[1]
                    ):
                        best_red = (rax, exts.get(rax, 0))
            if getattr(stmt, "kind", "assign") in ("add", "accumulate"):
                w_arr = stmt.assignee.array
                non_red = (
                    out_vars
                    | output_parallel_axes
                    | (
                        temp_enclosing.get(w_arr, set())
                        if w_arr not in arr_types
                        else set()
                    )
                )
                exts = _isl_dim_extents(
                    _fix_isl_set(
                        stmt.domain, shape_map, defaulted, assumptions=assumptions
                    )
                )
                for ax in stmt.inames:
                    if ax not in non_red and (
                        best_red is None or exts.get(ax, 0) > best_red[1]
                    ):
                        best_red = (ax, exts.get(ax, 0))

        if best_red is not None and best_red[1] >= (
            64 if grid_wgs < hw.num_sms else 256
        ):
            rax, k_ext = best_red
            needed = max(2, math.ceil((2 * hw.num_sms) / max(1, grid_wgs)))
            max_splits = max(2, k_ext // 32)
            splits = min(
                1 << max(1, (min(needed, max_splits) - 1).bit_length()), max_splits
            )
            est_speedup = max(
                1.3,
                min(float(hw.num_sms) / max(1.0, float(grid_wgs)), float(splits))
                * 0.85,
            )
            ll_u = 100.0 * report.littles_law.littles_law_utilization
            opps.append(
                OptimizationOpportunity(
                    "split_k",
                    f"Apply Split-K along reduction axis '{rax}' (extent={k_ext}) "
                    f"to saturate {hw.num_sms} SMs",
                    round(est_speedup, 1),
                    f"Current grid launches only {grid_wgs} work-group(s) (< 2x "
                    f"{hw.num_sms} SMs on {hw.name}, Little's-Law BW utilization "
                    f"{ll_u:.1f}%), while reduction axis '{rax}' has extent {k_ext}.",
                    f"launch_plan(sched.split_reduce(kernel.{rax}, {splits})) "
                    f"# Split-K into {splits} partial WGs",
                    1 if grid_wgs < hw.num_sms else 2,
                    {
                        "axis": rax,
                        "extent": k_ext,
                        "grid_workgroups": grid_wgs,
                        "recommended_splits": splits,
                    },
                )
            )

    # 3. High Intermediate HBM Traffic in multi-statement Term
    if len(term.stmts) >= 2:
        stmt_w: dict[str, set[str]] = {}
        stmt_r: dict[str, set[str]] = {}
        for st in term.stmts:
            if st.assignee.array in arr_types:
                stmt_w.setdefault(st.assignee.array, set()).add(st.id)
            for aname, _ in _collect_subscripts_generic(st.expr):
                if aname in arr_types:
                    stmt_r.setdefault(aname, set()).add(st.id)
        intermediates = [
            a
            for a in arr_types
            if a in stmt_w
            and a in stmt_r
            and (stmt_w[a] != stmt_r[a] or len(stmt_w[a] | stmt_r[a]) > 1)
        ]
        if intermediates:
            arr_b = {
                a: float(
                    _array_shape_elements(arr_types[a], shape_map, defaulted)
                    * _dtype_itemsize_and_kind(arr_types[a].dtype)[0]
                )
                for a in arr_types
            }
            inter_rw = sum(2.0 * arr_b[a] for a in intermediates)
            ext_io = sum(arr_b[a] for a in arr_types if a not in intermediates)
            if inter_rw > ext_io and inter_rw > 0:
                inter_list = ", ".join(intermediates)
                opps.append(
                    OptimizationOpportunity(
                        "kernel_fusion",
                        f"Stage/fuse intermediate array(s) {inter_list} out of "
                        "global memory",
                        round(max(1.2, (ext_io + inter_rw) / max(1.0, ext_io)), 2),
                        f"Global read+write traffic on intermediate array(s) "
                        f"{inter_list} ({inter_rw:,.0f} B) exceeds external I/O "
                        f"({ext_io:,.0f} B).",
                        "fuse_kernels(...)  # or scratch(..., memory='local')",
                        2,
                        {
                            "intermediate_bytes": inter_rw,
                            "io_bytes": ext_io,
                            "buffers": intermediates,
                        },
                    )
                )

    # 4. ISL Reuse-Volume Tiling
    already_tiled: set[str] = set()
    for m, a, _kw in steps:
        if m in ("split", "tile", "mma_tile", "tile_waterfall"):
            for arg in a[:2]:
                already_tiled.add(_handle_axis_name(arg))
        if m in ("mma_tile", "tile_waterfall"):
            already_tiled.add("__all__")

    if "__all__" not in already_tiled:
        indirect_arrays = {
            sub_arr
            for st in term.stmts
            for ix in (
                *st.assignee.indices,
                *(
                    i
                    for _, idx_t in _collect_subscripts_generic(st.expr)
                    for i in idx_t
                ),
            )
            for sub_arr, _ in _collect_subscripts_generic(ix)
        }
        best_reuse: tuple[float, str, str, int, int] | None = None
        for stmt in term.stmts:
            reds = _collect_reductions_generic(stmt.expr)
            cset = _fix_isl_set(
                reds[0].domain if reds else stmt.domain,
                shape_map,
                defaulted,
                assumptions=assumptions,
            )
            iter_vol = _isl_set_cardinality(cset)
            if iter_vol <= 0:
                continue
            extents = _isl_dim_extents(cset)
            for aname, idx_t in _collect_subscripts_generic(
                reds[0].body if reds else stmt.expr
            ):
                if aname not in arr_types or aname in indirect_arrays:
                    continue
                atyp = arr_types[aname]
                dt_sz, dt_kind = _dtype_itemsize_and_kind(atyp.dtype)
                if dt_kind == "b" or (dt_kind in ("i", "u") and dt_sz >= 4):
                    continue
                if defaulted and any(
                    _expr_vars_generic(ax_e) & defaulted
                    for ax_e in (getattr(atyp, "axes", ()) or ())
                ):
                    continue
                arr_elems = _array_shape_elements(atyp, shape_map, defaulted)
                if arr_elems * dt_sz < 4096:
                    continue
                reuse_ratio = float(iter_vol) / max(
                    1.0, float(_access_footprint_elements(cset, idx_t, arr_elems))
                )
                if reuse_ratio < 4.0:
                    continue
                idx_vars = (
                    set().union(*(_expr_vars_generic(ix) for ix in idx_t))
                    if idx_t
                    else set()
                )
                for ax, ext in extents.items():
                    if ax in idx_vars or ax in already_tiled or ext <= 16:
                        continue
                    tile_sz = (
                        64
                        if (hw.kind == "gpu" and ext > 64)
                        else (32 if ext > 32 else 16)
                    )
                    if tile_sz < ext and (
                        best_reuse is None or reuse_ratio > best_reuse[0]
                    ):
                        best_reuse = (reuse_ratio, ax, aname, tile_sz, ext)

        if best_reuse is not None:
            reuse_ratio, ax, aname, tile_sz, ext = best_reuse
            cache_loc = "__local/registers" if hw.kind == "gpu" else "L1/registers"
            opps.append(
                OptimizationOpportunity(
                    "reuse_tiling",
                    f"Tile high-reuse axis '{ax}' (extent={ext}, tile={tile_sz}) "
                    f"to cache '{aname}'",
                    round(
                        max(
                            1.5, min(16.0, min(float(tile_sz), math.sqrt(reuse_ratio)))
                        ),
                        1,
                    ),
                    f"ISL iteration-to-data volume ratio for '{aname}' is "
                    f"{reuse_ratio:.1f}x along untiled invariant axis '{ax}' "
                    f"(extent={ext}); tiling caches '{aname}' in {cache_loc}.",
                    f"sched.split(kernel.{ax}, {tile_sz})",
                    2,
                    {
                        "axis": ax,
                        "array": aname,
                        "tile_size": tile_sz,
                        "reuse_ratio": reuse_ratio,
                    },
                )
            )

    opps.sort(key=lambda o: (o.priority, -o.estimated_speedup))
    return opps


# }}}


# {{{ Whole-Solver / Multi-Kernel Amdahl Roofline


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


# }}}
