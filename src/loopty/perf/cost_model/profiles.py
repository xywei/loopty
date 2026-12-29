"""Device profiles, performance warnings, diagnostics, and cost-model reports."""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from typing import Any

from loopty.backends.hooks import PerformanceWarning
from loopty.backends.protocol import get_target_caps
from loopty.perf.roofline import (
    _PROFILE_ALIASES,
    HARDWARE_PROFILES,
    HardwareProfile,
)

#: Environment variable that disables automatic compile-time PerformanceWarnings.
PERF_WARNINGS_ENV = "LOOPTY_NO_PERF_WARNINGS"


_CL_DEVICE_TYPE_CPU = 1 << 1


_CL_DEVICE_TYPE_GPU = 1 << 2


def _perf_warnings_disabled() -> bool:
    return os.environ.get(PERF_WARNINGS_ENV, "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def warn_of_performance(message: str, *, stacklevel: int = 2) -> None:
    """Issue a :class:`PerformanceWarning`, unless :data:`PERF_WARNINGS_ENV` is set."""
    if not _perf_warnings_disabled():
        warnings.warn(message, PerformanceWarning, stacklevel=stacklevel + 1)


@dataclass(frozen=True)
class DeviceProfile:
    """Portable hardware parameters used by the static cost and occupancy model."""

    name: str
    kind: str = "gpu"
    local_mem_bytes: int = 48 * 1024
    registers_per_sm: int = 65536
    max_registers_per_item: int = 255
    max_threads_per_sm: int = 2048
    max_wgs_per_sm: int = 32
    max_wg_size: int = 1024
    warp_size: int = 32
    compute_units: int = 64
    bandwidth_gb_s: float = 1500.0
    peak_fp64_gflops: float = 10000.0
    peak_fp32_gflops: float = 20000.0
    private_spill_threshold_bytes: int = 256
    register_spill_threshold: int = 128
    v128_regs: int = 0
    simd_width_bits: int = 0
    default_memory_budget_mb: float | None = None
    relaxed_simd: bool = False
    has_relaxed_fma: bool = False
    has_i8x16_dot: bool = False

    @classmethod
    def from_hardware_profile(
        cls, hw: HardwareProfile, *, name: str | None = None
    ) -> DeviceProfile:
        is_gpu, is_wasm = hw.kind == "gpu", hw.kind == "wasm"
        return cls(
            name=name or hw.cost_model_device or hw.name,
            kind=hw.kind,
            local_mem_bytes=0 if is_wasm else hw.local_mem_bytes,
            registers_per_sm=65536 if is_gpu else 0,
            max_registers_per_item=16 if is_wasm else 255,
            max_threads_per_sm=2048 if is_gpu else 1,
            max_wgs_per_sm=32 if is_gpu else 1,
            max_wg_size=hw.max_work_group_size,
            warp_size=hw.warp_size,
            compute_units=hw.num_sms,
            bandwidth_gb_s=hw.peak_bw_gb_s,
            peak_fp64_gflops=hw.scalar_fp64_gflops,
            peak_fp32_gflops=hw.simd_fp32_gflops,
            private_spill_threshold_bytes=256,
            register_spill_threshold=16 if is_wasm else 128,
            v128_regs=hw.v128_regs,
            simd_width_bits=hw.native_simd_bits if is_wasm else 0,
            default_memory_budget_mb=hw.default_mem_budget_mb if is_wasm else None,
            relaxed_simd=hw.relaxed_simd,
            has_relaxed_fma=hw.relaxed_simd,
            has_i8x16_dot=hw.relaxed_simd,
        )

    @classmethod
    def preset(cls, name: str) -> DeviceProfile:
        key = name.strip().lower()
        hw = HARDWARE_PROFILES.get(_PROFILE_ALIASES.get(key, key))
        if hw is None:
            known = ", ".join(sorted({*HARDWARE_PROFILES, "generic_cpu"}))
            raise ValueError(
                f"unknown DeviceProfile preset {name!r}; expected one of: {known}"
            )
        return cls.from_hardware_profile(hw)

    @classmethod
    def from_opencl_device(cls, dev: Any) -> DeviceProfile:
        if hasattr(dev, "device") and dev.device is not None:
            dev = dev.device
        elif hasattr(dev, "devices") and dev.devices:
            dev = dev.devices[0]

        raw_name = str(getattr(dev, "name", "") or "").strip() or "opencl_device"
        raw_type = getattr(dev, "type", 0)
        if isinstance(raw_type, str):
            upper = raw_type.upper()
            is_cpu = "CPU" in upper and "GPU" not in upper
        elif isinstance(raw_type, int) and not isinstance(raw_type, bool):
            is_cpu = bool(raw_type & _CL_DEVICE_TYPE_CPU) and not bool(
                raw_type & _CL_DEVICE_TYPE_GPU
            )
        else:
            is_cpu = False

        base = cls.preset("generic_cpu" if is_cpu else "generic_gpu")

        def _pos_int(attr: str, default: int) -> int:
            val = getattr(dev, attr, None)
            return (
                int(val)
                if (isinstance(val, int) and not isinstance(val, bool) and val > 0)
                else default
            )

        max_wg = _pos_int("max_work_group_size", base.max_wg_size)
        warp = next(
            (
                int(v)
                for a in (
                    "preferred_work_group_size_multiple",
                    "warp_size",
                    "wavefront_width",
                )
                if isinstance(v := getattr(dev, a, None), int)
                and not isinstance(v, bool)
                and v > 0
            ),
            base.warp_size,
        )
        from dataclasses import replace

        return replace(
            base,
            name=raw_name,
            kind="cpu" if is_cpu else "gpu",
            local_mem_bytes=_pos_int("local_mem_size", base.local_mem_bytes),
            registers_per_sm=0 if is_cpu else base.registers_per_sm,
            max_threads_per_sm=1 if is_cpu else max(base.max_threads_per_sm, max_wg),
            max_wgs_per_sm=1 if is_cpu else base.max_wgs_per_sm,
            max_wg_size=max_wg,
            warp_size=warp,
            compute_units=_pos_int("max_compute_units", base.compute_units),
        )


def resolve_device_profile(
    device: DeviceProfile | str | Any | None, *, target: str = "opencl"
) -> DeviceProfile:
    """Resolve ``device`` (None, preset str, DeviceProfile, or OpenCL object)."""
    if isinstance(device, DeviceProfile):
        return device
    if isinstance(device, HardwareProfile):
        return DeviceProfile.from_hardware_profile(device)
    if isinstance(device, str):
        return DeviceProfile.preset(device)
    if device is None:
        caps = get_target_caps(target)
        return DeviceProfile.preset(
            "wasm_simd128"
            if caps.is_wasm
            else ("generic_cpu" if caps.is_cpu else "generic_gpu")
        )
    return DeviceProfile.from_opencl_device(device)


@dataclass(frozen=True)
class PerfDiagnostic:
    """Structured static performance diagnostic emitted by the cost model."""

    code: str
    severity: str
    summary: str
    detail: str
    suggestion: str

    @property
    def kind(self) -> str:
        return self.code.lower()

    def __str__(self) -> str:
        return (
            f"[{self.severity.upper()}] {self.code}: {self.summary} — "
            f"{self.detail} Suggestion: {self.suggestion}"
        )


@dataclass(frozen=True)
class CostModelReport:
    """Static analytical cost, occupancy, coalescing, and register-pressure report."""

    kernel_name: str
    target: str
    device: DeviceProfile
    wg_size: int | None
    local_mem_bytes: int
    private_mem_bytes: int
    estimated_registers_per_item: int
    estimated_wgs_per_sm: int | None
    estimated_occupancy_pct: float | None
    barrier_count: int
    coalesced_global_reads: int
    strided_global_reads: int
    coalesced_global_writes: int
    strided_global_writes: int
    estimated_flops_per_wg: float | None
    estimated_global_bytes_per_wg: float | None
    arithmetic_intensity: float | None
    score: float
    warnings: tuple[PerfDiagnostic, ...]
    buildable: bool = True
    error: str | None = None
    estimated_v128_regs: int | None = None
    estimated_memory_mb: float | None = None
    vectorized_loops: int = 0
    unvectorized_reductions: int = 0
    warp_tail_waste_pct: float | None = None

    @property
    def high_warnings(self) -> tuple[PerfDiagnostic, ...]:
        return tuple(w for w in self.warnings if w.severity == "high")

    def warning_codes(self) -> tuple[str, ...]:
        return tuple(w.code for w in self.warnings)

    def summary(self) -> str:
        return self.summary_line()

    def summary_line(self) -> str:
        if not self.buildable:
            return (
                f"{self.kernel_name} ({self.device.name}): "
                f"UNBUILDABLE ({self.error or 'refuted'})"
            )
        warn_s = (
            f", warnings=[{', '.join(w.code for w in self.warnings)}]"
            if self.warnings
            else ""
        )
        if self.device.kind == "wasm":
            cap = self.device.v128_regs or 16
            v128_s = (
                f"{self.estimated_v128_regs}/{cap}"
                if self.estimated_v128_regs is not None
                else f"n/a/{cap}"
            )
            mem_s = (
                f"{self.estimated_memory_mb:.2f} MB"
                if self.estimated_memory_mb is not None
                else "n/a MB"
            )
            return (
                f"{self.kernel_name} ({self.device.name}): v128_regs={v128_s}, "
                f"est_mem={mem_s}, vec_loops={self.vectorized_loops}, "
                f"score={self.score:.1f}{warn_s}"
            )
        occ_s = (
            f"{self.estimated_occupancy_pct:.1f}%"
            if self.estimated_occupancy_pct is not None
            else "n/a"
        )
        wg_s = str(self.wg_size) if self.wg_size is not None else "sym"
        return (
            f"{self.kernel_name} ({self.device.name}): wg={wg_s}, occ={occ_s}, "
            f"local={self.local_mem_bytes}B, private={self.private_mem_bytes}B, "
            f"est_regs={self.estimated_registers_per_item}, "
            f"barriers={self.barrier_count}, score={self.score:.1f}{warn_s}"
        )

    def __str__(self) -> str:
        header = (
            f"CostModelReport({self.kernel_name}, "
            f"target={self.target}, device={self.device.name})"
        )
        if not self.buildable:
            return "\n".join(
                [
                    f"{header}: UNBUILDABLE",
                    f"  Error: {self.error}",
                    *(f"  - {w}" for w in self.warnings),
                ]
            )
        if self.device.kind == "wasm":
            cap = self.device.v128_regs or 16
            v128_s = (
                f"{self.estimated_v128_regs}/{cap}"
                if self.estimated_v128_regs is not None
                else f"n/a/{cap}"
            )
            mem_s = (
                f"{self.estimated_memory_mb:.2f} MB"
                if self.estimated_memory_mb is not None
                else "n/a"
            )
            budget_s = (
                f" / {self.device.default_memory_budget_mb:.0f} MB"
                if self.device.default_memory_budget_mb is not None
                else ""
            )
            relaxed_s = (
                "relaxed-fma+i8x16-dot"
                if self.device.relaxed_simd
                else "portable-simd128"
            )
            lines = [
                header,
                f"  Wasm SIMD: {self.device.simd_width_bits}-bit ({relaxed_s}) | "
                f"v128_regs={v128_s} | vec_loops={self.vectorized_loops} | "
                f"Score: {self.score:.1f}",
                f"  Linear memory: est_mem={mem_s}{budget_s}, "
                f"private_scratch={self.private_mem_bytes} B, "
                f"unvec_reductions={self.unvectorized_reductions}",
            ]
        else:
            occ_s = (
                f"{self.estimated_occupancy_pct:.1f}% "
                f"({self.estimated_wgs_per_sm} WGs/SM)"
                if self.estimated_occupancy_pct is not None
                else "n/a"
            )
            wg_s = str(self.wg_size) if self.wg_size is not None else "symbolic"
            waste_s = (
                f" | Warp tail waste: {self.warp_tail_waste_pct:.1f}%"
                if (
                    self.warp_tail_waste_pct is not None
                    and self.warp_tail_waste_pct > 0.0
                )
                else ""
            )
            lines = [
                header,
                f"  Work-group size: {wg_s} | Occupancy: {occ_s}{waste_s} | "
                f"Score: {self.score:.1f}",
                f"  Memory: __local={self.local_mem_bytes} B, "
                f"__private={self.private_mem_bytes} B, "
                f"est_regs={self.estimated_registers_per_item}/item, "
                f"barriers={self.barrier_count}",
                f"  Global coalescing: reads={self.coalesced_global_reads} "
                f"coalesced / {self.strided_global_reads} strided, "
                f"writes={self.coalesced_global_writes} coalesced / "
                f"{self.strided_global_writes} strided",
            ]
            if (
                self.estimated_flops_per_wg is not None
                and self.estimated_global_bytes_per_wg is not None
            ):
                ai_s = (
                    f"{self.arithmetic_intensity:.3f} FLOP/B"
                    if self.arithmetic_intensity is not None
                    else "n/a"
                )
                lines.append(
                    f"  Roofline/WG: {self.estimated_flops_per_wg:.0f} FLOPs, "
                    f"{self.estimated_global_bytes_per_wg:.0f} B, AI={ai_s}"
                )
        if self.warnings:
            lines.extend(
                [
                    f"  Diagnostics ({len(self.warnings)}):",
                    *(f"    - {w}" for w in self.warnings),
                ]
            )
        return "\n".join(lines)
