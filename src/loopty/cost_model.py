"""Static analytical cost, occupancy, coalescing, and register-pressure model.

This module sits in core :mod:`loopty` (zero imports from :mod:`loopty.tools`
or :mod:`loopty.stdlib`) and imports ``loopy``, ``islpy``, ``pymbolic``, and
``pyopencl`` strictly lazily inside functions so importing :mod:`loopty` or
:mod:`loopty.tools` pays zero startup cost.

Provides:
- :class:`PerformanceWarning`: compiler warning for severe static GPU cliffs.
- :class:`DeviceProfile`: portable hardware parameter profile (presets + OpenCL
  device introspection).
- :class:`PerfDiagnostic`: structured static performance diagnostic.
- :class:`CostModelReport`: full static occupancy, memory, coalescing, barrier,
  roofline, and ranking report.
- :func:`analyze_schedule`: analyze a :class:`~loopty.schedule.Schedule`,
  compiled runner, or Loopy ``TranslationUnit`` in < 1 ms without running code.
- :func:`rank_schedules`: rank candidate schedules by predicted throughput,
  placing unbuildable/refuted schedules last.
- :func:`assert_perf_budget`: concise CI assertion helper for performance
  invariants.
"""

from __future__ import annotations

import math
import os
import warnings
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "PERF_WARNINGS_ENV",
    "CostModelReport",
    "DeviceProfile",
    "PerfDiagnostic",
    "PerformanceWarning",
    "analyze_schedule",
    "assert_perf_budget",
    "rank_schedules",
]

#: Environment variable that disables automatic compile-time PerformanceWarnings.
PERF_WARNINGS_ENV = "LOOPTY_NO_PERF_WARNINGS"

#: OpenCL CL_DEVICE_TYPE bit flags (avoids importing pyopencl).
_CL_DEVICE_TYPE_CPU = 1 << 1
_CL_DEVICE_TYPE_GPU = 1 << 2


class PerformanceWarning(UserWarning):
    """Warning for severe static GPU performance cliffs or repeated sync overhead.

    Emitted in two situations:

    1. At compile time (at most once per unique compiled GPU core) when static
       analysis detects a high-severity hazard such as register spill risk,
       local-memory occupancy collapse, uncoalesced global memory access, or an
       underfilled work-group.
    2. At runtime (at most once per live OpenCL buffer) when a buffer triggers
       repeated uncached device-contract checks (fix with ``checking_once=...``).

    Suppress globally via ``LOOPTY_NO_PERF_WARNINGS=1`` or standard
    ``warnings.filterwarnings("ignore", category=PerformanceWarning)``.
    """


def _perf_warnings_disabled() -> bool:
    raw = os.environ.get(PERF_WARNINGS_ENV, "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


# {{{ Device profiles


@dataclass(frozen=True)
class DeviceProfile:
    """Portable hardware parameters used by the static cost and occupancy model."""

    name: str
    kind: str = "gpu"  # "gpu" or "cpu"
    local_mem_bytes: int = 48 * 1024
    registers_per_sm: int = 65536
    max_registers_per_item: int = 255
    max_threads_per_sm: int = 2048
    max_wgs_per_sm: int = 32
    max_wg_size: int = 1024
    warp_size: int = 32
    compute_units: int = 64
    bandwidth_gb_s: float = 1500.0
    peak_fp64_gflops: float = 20000.0
    peak_fp32_gflops: float = 40000.0
    private_spill_threshold_bytes: int = 256
    register_spill_threshold: int = 128
    v128_regs: int = 0
    simd_width_bits: int = 0
    default_memory_budget_mb: float | None = None
    relaxed_simd: bool = False
    has_relaxed_fma: bool = False
    has_i8x16_dot: bool = False

    @classmethod
    def preset(cls, name: str) -> DeviceProfile:
        """Return a built-in portable device profile by preset name."""
        key = name.strip().lower()
        key = _DEVICE_PRESET_ALIASES.get(key, key)
        if key not in _DEVICE_PRESETS:
            known = ", ".join(sorted(_DEVICE_PRESETS))
            raise ValueError(
                f"unknown DeviceProfile preset {name!r}; expected one of: {known}"
            )
        return _DEVICE_PRESETS[key]

    @classmethod
    def from_opencl_device(cls, dev: Any) -> DeviceProfile:
        """Construct a :class:`DeviceProfile` from an OpenCL Device/Queue/Context."""
        if hasattr(dev, "device") and dev.device is not None:
            dev = dev.device
        elif hasattr(dev, "devices") and dev.devices:
            dev = dev.devices[0]

        raw_name = str(getattr(dev, "name", "") or "").strip() or "opencl_device"
        raw_type = getattr(dev, "type", 0)
        is_cpu = False
        if isinstance(raw_type, str):
            upper = raw_type.upper()
            is_cpu = "CPU" in upper and "GPU" not in upper
        elif isinstance(raw_type, int) and not isinstance(raw_type, bool):
            is_cpu = bool(raw_type & _CL_DEVICE_TYPE_CPU) and not bool(
                raw_type & _CL_DEVICE_TYPE_GPU
            )

        kind = "cpu" if is_cpu else "gpu"
        base = _DEVICE_PRESETS["generic_cpu" if is_cpu else "generic_gpu"]

        def _pos_int(attr: str, default: int) -> int:
            val = getattr(dev, attr, None)
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                return int(val)
            return default

        local_mem = _pos_int("local_mem_size", base.local_mem_bytes)
        max_wg = _pos_int("max_work_group_size", base.max_wg_size)
        cus = _pos_int("max_compute_units", base.compute_units)

        warp = base.warp_size
        for attr in (
            "preferred_work_group_size_multiple",
            "warp_size",
            "wavefront_width",
        ):
            val = getattr(dev, attr, None)
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                warp = int(val)
                break

        max_threads = 1 if is_cpu else max(base.max_threads_per_sm, max_wg)

        return cls(
            name=raw_name,
            kind=kind,
            local_mem_bytes=local_mem,
            registers_per_sm=0 if is_cpu else base.registers_per_sm,
            max_registers_per_item=base.max_registers_per_item,
            max_threads_per_sm=max_threads,
            max_wgs_per_sm=1 if is_cpu else base.max_wgs_per_sm,
            max_wg_size=max_wg,
            warp_size=warp,
            compute_units=cus,
            bandwidth_gb_s=base.bandwidth_gb_s,
            peak_fp64_gflops=base.peak_fp64_gflops,
            peak_fp32_gflops=base.peak_fp32_gflops,
            private_spill_threshold_bytes=base.private_spill_threshold_bytes,
            register_spill_threshold=base.register_spill_threshold,
        )


_DEVICE_PRESETS: dict[str, DeviceProfile] = {
    "generic_gpu": DeviceProfile(
        name="generic_gpu",
        kind="gpu",
        local_mem_bytes=48 * 1024,
        registers_per_sm=65536,
        max_registers_per_item=255,
        max_threads_per_sm=2048,
        max_wgs_per_sm=32,
        max_wg_size=1024,
        warp_size=32,
        compute_units=64,
        bandwidth_gb_s=1500.0,
        peak_fp64_gflops=20000.0,
        peak_fp32_gflops=40000.0,
    ),
    "hopper_gpu": DeviceProfile(
        name="hopper_gpu",
        kind="gpu",
        local_mem_bytes=228 * 1024,
        registers_per_sm=65536,
        max_registers_per_item=255,
        max_threads_per_sm=2048,
        max_wgs_per_sm=32,
        max_wg_size=1024,
        warp_size=32,
        compute_units=132,
        bandwidth_gb_s=3350.0,
        peak_fp64_gflops=34000.0,
        peak_fp32_gflops=67000.0,
    ),
    "h200_sxm": DeviceProfile(
        name="h200_sxm",
        kind="gpu",
        local_mem_bytes=228 * 1024,
        registers_per_sm=65536,
        max_registers_per_item=255,
        max_threads_per_sm=2048,
        max_wgs_per_sm=32,
        max_wg_size=1024,
        warp_size=32,
        compute_units=132,
        bandwidth_gb_s=4800.0,
        peak_fp64_gflops=34000.0,
        peak_fp32_gflops=67000.0,
    ),
    "full_fp64_141g_gpu": DeviceProfile(
        name="full_fp64_141g_gpu",
        kind="gpu",
        local_mem_bytes=228 * 1024,
        registers_per_sm=65536,
        max_registers_per_item=255,
        max_threads_per_sm=2048,
        max_wgs_per_sm=32,
        max_wg_size=1024,
        warp_size=32,
        compute_units=132,
        bandwidth_gb_s=3030.0,
        peak_fp64_gflops=34000.0,
        peak_fp32_gflops=67000.0,
    ),
    "generic_cpu": DeviceProfile(
        name="generic_cpu",
        kind="cpu",
        local_mem_bytes=32 * 1024,
        registers_per_sm=0,
        max_registers_per_item=255,
        max_threads_per_sm=1,
        max_wgs_per_sm=1,
        max_wg_size=1024,
        warp_size=8,
        compute_units=16,
        bandwidth_gb_s=100.0,
        peak_fp64_gflops=500.0,
        peak_fp32_gflops=1000.0,
    ),
    "wasm_simd128": DeviceProfile(
        name="wasm_simd128",
        kind="wasm",
        local_mem_bytes=0,
        registers_per_sm=0,
        max_registers_per_item=16,
        max_threads_per_sm=1,
        max_wgs_per_sm=1,
        max_wg_size=1,
        warp_size=4,
        compute_units=1,
        bandwidth_gb_s=30.0,
        peak_fp64_gflops=12.0,
        peak_fp32_gflops=24.0,
        private_spill_threshold_bytes=256,
        register_spill_threshold=16,
        v128_regs=16,
        simd_width_bits=128,
        default_memory_budget_mb=128.0,
        relaxed_simd=False,
        has_relaxed_fma=False,
        has_i8x16_dot=False,
    ),
    "wasm_relaxed_simd": DeviceProfile(
        name="wasm_relaxed_simd",
        kind="wasm",
        local_mem_bytes=0,
        registers_per_sm=0,
        max_registers_per_item=16,
        max_threads_per_sm=1,
        max_wgs_per_sm=1,
        max_wg_size=1,
        warp_size=4,
        compute_units=1,
        bandwidth_gb_s=30.0,
        peak_fp64_gflops=24.0,
        peak_fp32_gflops=48.0,
        private_spill_threshold_bytes=256,
        register_spill_threshold=16,
        v128_regs=16,
        simd_width_bits=128,
        default_memory_budget_mb=128.0,
        relaxed_simd=True,
        has_relaxed_fma=True,
        has_i8x16_dot=True,
    ),
}

_DEVICE_PRESET_ALIASES: dict[str, str] = {
    "h100": "hopper_gpu",
    "hopper": "hopper_gpu",
    "h200": "h200_sxm",
    "hopper_h200": "h200_sxm",
}


def resolve_device_profile(
    device: DeviceProfile | str | Any | None,
    *,
    target: str = "opencl",
) -> DeviceProfile:
    """Resolve ``device`` (None, preset str, DeviceProfile, or OpenCL object)."""
    if isinstance(device, DeviceProfile):
        return device
    if isinstance(device, str):
        return DeviceProfile.preset(device)
    if device is None:
        if target == "wasm":
            return _DEVICE_PRESETS["wasm_simd128"]
        if target == "c":
            return _DEVICE_PRESETS["generic_cpu"]
        return _DEVICE_PRESETS["generic_gpu"]
    return DeviceProfile.from_opencl_device(device)


# }}}


# {{{ Diagnostics & Report dataclasses


@dataclass(frozen=True)
class PerfDiagnostic:
    """Structured static performance diagnostic emitted by the cost model."""

    code: str
    severity: str  # "high", "medium", "low", "info"
    summary: str
    detail: str
    suggestion: str

    @property
    def kind(self) -> str:
        """Lowercase diagnostic kind (e.g. ``'dynamic_private_array_index'``)."""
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
        """Diagnostics with ``severity == 'high'``."""
        return tuple(w for w in self.warnings if w.severity == "high")

    def warning_codes(self) -> tuple[str, ...]:
        """Tuple of diagnostic codes present in :attr:`warnings`."""
        return tuple(w.code for w in self.warnings)

    def summary(self) -> str:
        """Compact one-line summary (Wasm-native when targeting Wasm)."""
        return self.summary_line()

    def summary_line(self) -> str:
        """Compact one-line summary suitable for logs and inspect reports."""
        if not self.buildable:
            return (
                f"{self.kernel_name} ({self.device.name}): UNBUILDABLE "
                f"({self.error or 'refuted'})"
            )
        warn_s = (
            f", warnings=[{', '.join(w.code for w in self.warnings)}]"
            if self.warnings
            else ""
        )
        if self.device.kind == "wasm":
            v128_cap = self.device.v128_regs or 16
            v128_s = (
                f"{self.estimated_v128_regs}/{v128_cap}"
                if self.estimated_v128_regs is not None
                else f"n/a/{v128_cap}"
            )
            mem_s = (
                f"{self.estimated_memory_mb:.2f} MB"
                if self.estimated_memory_mb is not None
                else "n/a MB"
            )
            return (
                f"{self.kernel_name} ({self.device.name}): "
                f"v128_regs={v128_s}, est_mem={mem_s}, "
                f"vec_loops={self.vectorized_loops}, score={self.score:.1f}{warn_s}"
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
        if not self.buildable:
            lines = [
                f"CostModelReport({self.kernel_name}, target={self.target}, "
                f"device={self.device.name}): UNBUILDABLE",
                f"  Error: {self.error}",
            ]
            for w in self.warnings:
                lines.append(f"  - {w}")
            return "\n".join(lines)

        if self.device.kind == "wasm":
            v128_cap = self.device.v128_regs or 16
            v128_s = (
                f"{self.estimated_v128_regs}/{v128_cap}"
                if self.estimated_v128_regs is not None
                else f"n/a/{v128_cap}"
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
                f"CostModelReport({self.kernel_name}, target={self.target}, "
                f"device={self.device.name})",
                f"  Wasm SIMD: {self.device.simd_width_bits}-bit ({relaxed_s}) | "
                f"v128_regs={v128_s} | vec_loops={self.vectorized_loops} | "
                f"Score: {self.score:.1f}",
                f"  Linear memory: est_mem={mem_s}{budget_s}, "
                f"private_scratch={self.private_mem_bytes} B, "
                f"unvec_reductions={self.unvectorized_reductions}",
            ]
            if self.warnings:
                lines.append(f"  Diagnostics ({len(self.warnings)}):")
                for w in self.warnings:
                    lines.append(f"    - {w}")
            return "\n".join(lines)

        occ_s = (
            f"{self.estimated_occupancy_pct:.1f}% "
            f"({self.estimated_wgs_per_sm} WGs/SM)"
            if self.estimated_occupancy_pct is not None
            else "n/a"
        )
        wg_s = str(self.wg_size) if self.wg_size is not None else "symbolic"
        waste_s = (
            f" | Warp tail waste: {self.warp_tail_waste_pct:.1f}%"
            if (self.warp_tail_waste_pct is not None and self.warp_tail_waste_pct > 0.0)
            else ""
        )
        lines = [
            f"CostModelReport({self.kernel_name}, target={self.target}, "
            f"device={self.device.name})",
            f"  Work-group size: {wg_s} | Occupancy: {occ_s}{waste_s} | "
            f"Score: {self.score:.1f}",
            f"  Memory: __local={self.local_mem_bytes} B, "
            f"__private={self.private_mem_bytes} B, "
            f"est_regs={self.estimated_registers_per_item}/item, "
            f"barriers={self.barrier_count}",
            f"  Global coalescing: reads={self.coalesced_global_reads} coalesced / "
            f"{self.strided_global_reads} strided, "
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
            lines.append(f"  Diagnostics ({len(self.warnings)}):")
            for w in self.warnings:
                lines.append(f"    - {w}")
        return "\n".join(lines)


# }}}


# {{{ Symbolic expression & domain bound helpers (lazy loopy/islpy/pymbolic)


def _eval_int_expr(expr: Any, hints: Mapping[str, int]) -> int | None:
    """Evaluate a pymbolic integer expression using ``hints``, or return ``None``."""
    import pymbolic.primitives as prim

    if isinstance(expr, bool):
        return int(expr)
    if isinstance(expr, int | np.integer):
        return int(expr)
    if isinstance(expr, prim.Variable):
        val = hints.get(expr.name)
        return int(val) if val is not None else None
    if isinstance(expr, prim.Sum):
        total = 0
        for child in expr.children:
            v = _eval_int_expr(child, hints)
            if v is None:
                return None
            total += v
        return total
    if isinstance(expr, prim.Product):
        prod = 1
        for child in expr.children:
            v = _eval_int_expr(child, hints)
            if v is None:
                return None
            prod *= v
        return prod
    if isinstance(expr, prim.FloorDiv):
        num = _eval_int_expr(expr.numerator, hints)
        den = _eval_int_expr(expr.denominator, hints)
        if num is None or den is None or den == 0:
            return None
        return num // den
    if isinstance(expr, prim.Quotient):
        num = _eval_int_expr(expr.numerator, hints)
        den = _eval_int_expr(expr.denominator, hints)
        if num is None or den is None or den == 0:
            return None
        if num % den == 0:
            return num // den
        return int(num / den)
    if isinstance(expr, prim.Remainder):
        num = _eval_int_expr(expr.numerator, hints)
        den = _eval_int_expr(expr.denominator, hints)
        if num is None or den is None or den == 0:
            return None
        return num % den
    if isinstance(expr, prim.Power):
        base = _eval_int_expr(expr.base, hints)
        exp = _eval_int_expr(expr.exponent, hints)
        if base is None or exp is None or exp < 0:
            return None
        return int(base**exp)
    if isinstance(expr, prim.Min):
        vals = [_eval_int_expr(c, hints) for c in expr.children]
        if any(v is None for v in vals):
            return None
        return min(v for v in vals if v is not None)
    if isinstance(expr, prim.Max):
        vals = [_eval_int_expr(c, hints) for c in expr.children]
        if any(v is None for v in vals):
            return None
        return max(v for v in vals if v is not None)
    if isinstance(expr, prim.LeftShift):
        a = _eval_int_expr(expr.shiftee, hints)
        b = _eval_int_expr(expr.shift, hints)
        return (a << b) if (a is not None and b is not None and b >= 0) else None
    if isinstance(expr, prim.RightShift):
        a = _eval_int_expr(expr.shiftee, hints)
        b = _eval_int_expr(expr.shift, hints)
        return (a >> b) if (a is not None and b is not None and b >= 0) else None
    return None


def _extract_iname_extents(
    sub: Any, hints: Mapping[str, int]
) -> dict[str, int]:
    """Extract constant or hinted upper-bound integer extents for each iname."""
    import islpy as isl

    from loopty.named import as_isl_set

    extents: dict[str, int] = {}
    for dom in getattr(sub, "domains", ()):
        try:
            s = as_isl_set(dom)
            ctx = s.get_ctx()
            pnames = list(s.get_var_names(isl.dim_type.param))
            for idx, pname in enumerate(pnames):
                if pname in hints:
                    s = s.fix_val(
                        isl.dim_type.param,
                        idx,
                        isl.Val.read_from_str(ctx, str(int(hints[pname]))),
                    )
            snames = list(s.get_var_names(isl.dim_type.set))
            for d, name in enumerate(snames):
                if name in extents:
                    continue
                lo_v = s.dim_min_val(d)
                hi_v = s.dim_max_val(d)
                if lo_v.is_int() and hi_v.is_int():
                    lo = int(lo_v.to_python())
                    hi = int(hi_v.to_python())
                    if hi >= lo:
                        extents[name] = hi - lo + 1
        except Exception:  # noqa: BLE001
            continue
    return extents


def _dtype_itemsize(dtype_obj: Any) -> int | None:
    if dtype_obj is None:
        return None
    np_dt = getattr(dtype_obj, "numpy_dtype", dtype_obj)
    try:
        return int(np.dtype(np_dt).itemsize)
    except Exception:  # noqa: BLE001
        return None


def _dtype_is_inexact(dtype_obj: Any) -> bool:
    if dtype_obj is None:
        return True
    np_dt = getattr(dtype_obj, "numpy_dtype", dtype_obj)
    try:
        return np.dtype(np_dt).kind in "fc"
    except Exception:  # noqa: BLE001
        return True


# }}}


# {{{ Coalescing analysis


def _expr_vars(expr: Any) -> set[str]:
    """Return all pymbolic variable names referenced in ``expr``."""
    import pymbolic.primitives as prim

    found: set[str] = set()
    stack = [expr]
    while stack:
        cur = stack.pop()
        if isinstance(cur, tuple | list):
            stack.extend(cur)
        elif isinstance(cur, prim.Variable):
            found.add(cur.name)
        elif isinstance(cur, prim.Subscript):
            stack.append(cur.aggregate)
            idx = cur.index
            if isinstance(idx, tuple):
                stack.extend(idx)
            else:
                stack.append(idx)
        elif isinstance(cur, prim.Sum | prim.Product | prim.Min | prim.Max):
            stack.extend(cur.children)
        elif isinstance(cur, prim.Quotient | prim.FloorDiv | prim.Remainder):
            stack.append(cur.numerator)
            stack.append(cur.denominator)
        elif isinstance(cur, prim.Power):
            stack.append(cur.base)
            stack.append(cur.exponent)
        elif isinstance(cur, prim.Call):
            stack.extend(cur.parameters)
        elif isinstance(cur, prim.If):
            stack.append(cur.condition)
            stack.append(cur.then)
            stack.append(cur.else_)
        elif isinstance(cur, prim.Comparison):
            stack.append(cur.left)
            stack.append(cur.right)
        elif isinstance(cur, prim.LeftShift | prim.RightShift):
            stack.append(cur.shiftee)
            stack.append(cur.shift)
        elif isinstance(cur, prim.BitwiseNot | prim.LogicalNot):
            stack.append(cur.child)
        elif isinstance(
            cur,
            prim.BitwiseAnd
            | prim.BitwiseOr
            | prim.BitwiseXor
            | prim.LogicalAnd
            | prim.LogicalOr,
        ):
            stack.extend(cur.children)
        elif hasattr(cur, "child"):
            stack.append(cur.child)
        elif hasattr(cur, "expr"):
            stack.append(cur.expr)
    return found


def _contains_subscript_with_vars(expr: Any, target_vars: set[str]) -> bool:
    """True if ``expr`` contains a Subscript whose index uses ``target_vars``."""
    import pymbolic.primitives as prim

    stack = [expr]
    while stack:
        cur = stack.pop()
        if isinstance(cur, prim.Subscript):
            idx = cur.index
            idx_items = idx if isinstance(idx, tuple) else (idx,)
            if any(_expr_vars(it) & target_vars for it in idx_items):
                return True
            continue
        if isinstance(cur, prim.Sum | prim.Product | prim.Min | prim.Max):
            stack.extend(cur.children)
        elif isinstance(cur, prim.Quotient | prim.FloorDiv | prim.Remainder):
            stack.append(cur.numerator)
            stack.append(cur.denominator)
        elif isinstance(cur, prim.Power):
            stack.append(cur.base)
            stack.append(cur.exponent)
        elif isinstance(cur, prim.Call):
            stack.extend(cur.parameters)
        elif isinstance(cur, prim.If):
            stack.append(cur.then)
            stack.append(cur.else_)
        elif hasattr(cur, "child"):
            stack.append(cur.child)
    return False


def _affine_stride(expr: Any, var_name: str) -> tuple[bool, int | None]:
    """Compute linear coefficient of ``var_name`` in ``expr``.

    Returns ``(is_affine, coeff)``:
    - ``(True, 0)`` if ``expr`` does not depend on ``var_name``.
    - ``(True, k)`` if ``expr`` is linear in ``var_name`` with constant stride ``k``.
    - ``(False, None)`` if ``var_name`` appears nonlinearly or multiplied by a
      non-constant expression (e.g. ``l0 * m``).
    """
    import pymbolic.primitives as prim

    if isinstance(expr, int | float | np.number | bool):
        return True, 0
    if isinstance(expr, prim.Variable):
        return (True, 1) if expr.name == var_name else (True, 0)
    if isinstance(expr, prim.Sum):
        total = 0
        for child in expr.children:
            ok, c = _affine_stride(child, var_name)
            if not ok or c is None:
                return False, None
            total += c
        return True, total
    if isinstance(expr, prim.Product):
        dep_coeff: int | None = None
        const_scale = 1
        has_symbolic_other = False
        for child in expr.children:
            if var_name in _expr_vars(child):
                if dep_coeff is not None:
                    return False, None
                ok, c = _affine_stride(child, var_name)
                if not ok or c is None:
                    return False, None
                dep_coeff = c
            else:
                if isinstance(child, int | np.integer) and not isinstance(child, bool):
                    const_scale *= int(child)
                else:
                    has_symbolic_other = True
        if dep_coeff is None:
            return True, 0
        if has_symbolic_other:
            return False, None
        return True, dep_coeff * const_scale
    if isinstance(expr, prim.Remainder):
        # e.g., (l0 + 1) % 64 still accesses consecutive elements
        if var_name in _expr_vars(expr.denominator):
            return False, None
        return _affine_stride(expr.numerator, var_name)
    if var_name not in _expr_vars(expr):
        return True, 0
    return False, None


def _unit_stride_axis(arg: Any, ndim: int) -> int:
    """Return which axis index of ``arg`` has unit stride (innermost in memory)."""
    if ndim <= 1:
        return 0
    dim_tags = getattr(arg, "dim_tags", None)
    if dim_tags is not None and len(dim_tags) == ndim:
        # When the trailing axis is a VectorArrayDimTag (e.g. float4/double2),
        # the preceding axis steps by consecutive vector words in memory.
        if type(dim_tags[-1]).__name__ == "VectorArrayDimTag" and ndim >= 2:
            return ndim - 2
        # First prefer explicit FixedStrideArrayDimTag with stride == 1
        for axis, tag in enumerate(dim_tags):
            stride = getattr(tag, "stride", None)
            if isinstance(stride, int | np.integer) and int(stride) == 1:
                return axis
        # Next check layout_nesting_level == 0
        for axis, tag in enumerate(dim_tags):
            if getattr(tag, "layout_nesting_level", None) == 0:
                return axis
    # Default C row-major convention: last axis is innermost
    return ndim - 1


def _collect_subscripts(expr: Any) -> list[Any]:
    """Collect all ``pymbolic.primitives.Subscript`` nodes in ``expr``."""
    import pymbolic.primitives as prim

    out: list[Any] = []
    stack = [expr]
    while stack:
        cur = stack.pop()
        if cur is None:
            continue
        if isinstance(cur, prim.Subscript):
            out.append(cur)
            idx = cur.index
            if isinstance(idx, tuple):
                stack.extend(idx)
            else:
                stack.append(idx)
            continue
        if isinstance(cur, prim.Sum | prim.Product | prim.Min | prim.Max):
            stack.extend(cur.children)
        elif isinstance(cur, prim.Quotient | prim.FloorDiv | prim.Remainder):
            stack.append(cur.numerator)
            stack.append(cur.denominator)
        elif isinstance(cur, prim.Power):
            stack.append(cur.base)
            stack.append(cur.exponent)
        elif isinstance(cur, prim.Call):
            stack.extend(cur.parameters)
        elif isinstance(cur, prim.If):
            stack.append(cur.condition)
            stack.append(cur.then)
            stack.append(cur.else_)
        elif isinstance(cur, prim.Comparison):
            stack.append(cur.left)
            stack.append(cur.right)
        elif isinstance(cur, prim.LeftShift | prim.RightShift):
            stack.append(cur.shiftee)
            stack.append(cur.shift)
        elif isinstance(cur, prim.BitwiseNot | prim.LogicalNot):
            stack.append(cur.child)
        elif isinstance(
            cur,
            prim.BitwiseAnd
            | prim.BitwiseOr
            | prim.BitwiseXor
            | prim.LogicalAnd
            | prim.LogicalOr,
        ):
            stack.extend(cur.children)
        elif hasattr(cur, "expr"):
            # Loopy Reduction(operation, inames, expr)
            stack.append(cur.expr)
        elif hasattr(cur, "child"):
            stack.append(cur.child)
    return out


def _classify_global_subscript(
    sub_node: Any,
    global_arrays: Mapping[str, Any],
    l0_inames: set[str],
) -> tuple[str | None, str | None]:
    """Classify a Subscript into ``('coalesced' | 'strided' | None, detail)``.

    Returns ``(None, None)`` for non-global arrays, warp-uniform broadcasts
    (independent of ``l.0``), and indirect table gathers (``arr[idx[l0]]``).
    """
    import pymbolic.primitives as prim

    if not isinstance(sub_node.aggregate, prim.Variable):
        return None, None
    arr_name = sub_node.aggregate.name
    arg = global_arrays.get(arr_name)
    if arg is None or not l0_inames:
        return None, None

    raw_idx = sub_node.index
    idx_tuple = raw_idx if isinstance(raw_idx, tuple) else (raw_idx,)
    ndim = len(idx_tuple)
    unit_axis = _unit_stride_axis(arg, ndim)

    used_l0_axes: list[int] = []
    for axis, axis_expr in enumerate(idx_tuple):
        if _expr_vars(axis_expr) & l0_inames:
            used_l0_axes.append(axis)

    if not used_l0_axes:
        # Warp-uniform broadcast access (same address across all l.0 lanes)
        return None, None

    # Ignore unavoidable indirect gathers (e.g. x[col[r, l0]]): the index itself
    # comes from a Subscript depending on l.0 rather than an affine transpose.
    for axis in used_l0_axes:
        if _contains_subscript_with_vars(idx_tuple[axis], l0_inames):
            return None, None

    # Check if l.0 indexes any non-unit-stride axis
    non_unit_axes = [ax for ax in used_l0_axes if ax != unit_axis]
    if non_unit_axes:
        return (
            "strided",
            f"{arr_name}[...] has l.0 on non-innermost axis {non_unit_axes[0]} "
            f"(unit-stride axis is {unit_axis})",
        )

    # l.0 appears solely in the unit-stride axis: verify unit linear stride (±1)
    unit_expr = idx_tuple[unit_axis]
    active_l0 = [v for v in sorted(l0_inames) if v in _expr_vars(unit_expr)]
    if len(active_l0) == 1:
        ok, coeff = _affine_stride(unit_expr, active_l0[0])
        if ok and coeff is not None and abs(coeff) == 1:
            return "coalesced", None
        if ok and coeff is not None and abs(coeff) > 1:
            return (
                "strided",
                f"{arr_name}[...] has l.0 stride {abs(coeff)} > 1 on axis {unit_axis}",
            )
        return (
            "strided",
            f"{arr_name}[...] has non-unit symbolic stride in l.0 on axis {unit_axis}",
        )

    return (
        "strided",
        f"{arr_name}[...] combines multiple l.0 inames on axis {unit_axis}",
    )


# }}}


# {{{ FLOPs, bytes, barriers & register heuristics


_TRANSCENDENTAL_FUNCS = frozenset(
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


def _count_expr_flops(
    expr: Any, iname_extents: Mapping[str, int]
) -> float | None:
    """Estimate floating-point operations in ``expr`` (``None`` if unknown extent)."""
    import pymbolic.primitives as prim

    if expr is None or isinstance(expr, int | float | np.number | bool):
        return 0.0
    if isinstance(expr, prim.Variable | prim.Subscript):
        return 0.0
    if isinstance(expr, prim.Sum | prim.Product):
        total = float(max(0, len(expr.children) - 1))
        for c in expr.children:
            sub = _count_expr_flops(c, iname_extents)
            if sub is None:
                return None
            total += sub
        return total
    if isinstance(expr, prim.Quotient):
        n = _count_expr_flops(expr.numerator, iname_extents)
        d = _count_expr_flops(expr.denominator, iname_extents)
        return None if (n is None or d is None) else 1.0 + n + d
    if isinstance(expr, prim.Power):
        b = _count_expr_flops(expr.base, iname_extents)
        e = _count_expr_flops(expr.exponent, iname_extents)
        if b is None or e is None:
            return None
        cost = 1.0 if isinstance(expr.exponent, int | np.integer) else 4.0
        return cost + b + e
    if isinstance(expr, prim.If):
        t = _count_expr_flops(expr.then, iname_extents)
        e = _count_expr_flops(expr.else_, iname_extents)
        return None if (t is None or e is None) else max(t, e)
    if isinstance(expr, prim.Call):
        fn_name = getattr(expr.function, "name", "")
        if fn_name in _TRANSCENDENTAL_FUNCS:
            base = 8.0
        elif fn_name in {"sqrt", "rsqrt", "fma", "mad"}:
            base = 2.0
        else:
            base = 1.0
        total = base
        for p in expr.parameters:
            sub = _count_expr_flops(p, iname_extents)
            if sub is None:
                return None
            total += sub
        return total
    # Loopy Reduction node
    if hasattr(expr, "inames") and hasattr(expr, "expr"):
        trip = 1
        for iname in expr.inames:
            ext = iname_extents.get(iname)
            if ext is None:
                return None
            trip *= ext
        inner = _count_expr_flops(expr.expr, iname_extents)
        if inner is None:
            return None
        return float(trip) * (inner + 1.0)
    if hasattr(expr, "child"):
        return _count_expr_flops(expr.child, iname_extents)
    return 0.0


def _count_reduction_nodes(expr: Any) -> int:
    """Count Loopy Reduction nodes inside ``expr``."""
    return len(_collect_reduction_nodes(expr))


def _collect_reduction_nodes(expr: Any) -> list[Any]:
    """Collect all Loopy Reduction nodes inside ``expr``."""
    import pymbolic.primitives as prim

    found: list[Any] = []
    stack = [expr]
    while stack:
        cur = stack.pop()
        if cur is None:
            continue
        if hasattr(cur, "inames") and hasattr(cur, "expr"):
            found.append(cur)
            stack.append(cur.expr)
            continue
        if isinstance(cur, prim.Sum | prim.Product | prim.Min | prim.Max):
            stack.extend(cur.children)
        elif isinstance(cur, prim.Quotient | prim.FloorDiv | prim.Remainder):
            stack.append(cur.numerator)
            stack.append(cur.denominator)
        elif isinstance(cur, prim.Power):
            stack.append(cur.base)
            stack.append(cur.exponent)
        elif isinstance(cur, prim.Call):
            stack.extend(cur.parameters)
        elif isinstance(cur, prim.If):
            stack.append(cur.then)
            stack.append(cur.else_)
        elif hasattr(cur, "child"):
            stack.append(cur.child)
    return found


def _collect_transcendental_calls(expr: Any) -> list[str]:
    """Collect transcendental math function names called inside ``expr``."""
    import pymbolic.primitives as prim

    found: list[str] = []
    stack = [expr]
    while stack:
        cur = stack.pop()
        if cur is None:
            continue
        if isinstance(cur, prim.Call):
            raw_name = getattr(cur.function, "name", "")
            base_name = (
                raw_name[:-1]
                if raw_name.endswith("f") and raw_name[:-1] in _TRANSCENDENTAL_FUNCS
                else raw_name
            )
            if base_name in _TRANSCENDENTAL_FUNCS and base_name not in found:
                found.append(base_name)
            stack.extend(cur.parameters)
            continue
        if hasattr(cur, "inames") and hasattr(cur, "expr"):
            stack.append(cur.expr)
            continue
        if isinstance(cur, prim.Sum | prim.Product | prim.Min | prim.Max):
            stack.extend(cur.children)
        elif isinstance(cur, prim.Quotient | prim.FloorDiv | prim.Remainder):
            stack.append(cur.numerator)
            stack.append(cur.denominator)
        elif isinstance(cur, prim.Power):
            stack.append(cur.base)
            stack.append(cur.exponent)
        elif isinstance(cur, prim.If):
            stack.append(cur.condition)
            stack.append(cur.then)
            stack.append(cur.else_)
        elif hasattr(cur, "child"):
            stack.append(cur.child)
    return found


def _expr_is_dot_or_mac(expr: Any) -> bool:
    """True when ``expr`` contains a multiply-accumulate / dot-product pattern."""
    import pymbolic.primitives as prim

    sub_arrays: set[str] = set()
    stack = [expr]
    while stack:
        cur = stack.pop()
        if cur is None:
            continue
        if isinstance(cur, prim.Product):
            return True
        if isinstance(cur, prim.Subscript):
            if isinstance(cur.aggregate, prim.Variable):
                sub_arrays.add(cur.aggregate.name)
            continue
        if isinstance(cur, prim.Sum | prim.Min | prim.Max):
            stack.extend(cur.children)
        elif isinstance(cur, prim.Quotient | prim.FloorDiv | prim.Remainder):
            stack.append(cur.numerator)
            stack.append(cur.denominator)
        elif isinstance(cur, prim.Call):
            fn_name = getattr(cur.function, "name", "")
            if fn_name in ("fma", "mad"):
                return True
            stack.extend(cur.parameters)
        elif isinstance(cur, prim.If):
            stack.append(cur.then)
            stack.append(cur.else_)
        elif hasattr(cur, "child"):
            stack.append(cur.child)
    return len(sub_arrays) >= 2


def _check_unit_stride_along(
    sub_node: Any,
    arrays: Mapping[str, Any],
    var_name: str,
) -> tuple[bool, bool, str | None]:
    """Check if ``sub_node`` accesses contiguous unit-stride memory along ``var_name``.

    Returns ``(depends_on_var, is_unit_stride, detail)``.
    """
    import pymbolic.primitives as prim

    if not isinstance(sub_node.aggregate, prim.Variable):
        return False, True, None
    arr_name = sub_node.aggregate.name
    arg = arrays.get(arr_name)
    if arg is None:
        return False, True, None

    raw_idx = sub_node.index
    idx_tuple = raw_idx if isinstance(raw_idx, tuple) else (raw_idx,)
    ndim = len(idx_tuple)
    unit_axis = _unit_stride_axis(arg, ndim)

    used_axes = [
        ax
        for ax, axis_expr in enumerate(idx_tuple)
        if var_name in _expr_vars(axis_expr)
    ]
    if not used_axes:
        return False, True, None

    # Ignore unavoidable indirect gathers (e.g. x[col[k]])
    for ax in used_axes:
        if _contains_subscript_with_vars(idx_tuple[ax], {var_name}):
            return True, True, None

    non_unit_axes = [ax for ax in used_axes if ax != unit_axis]
    if non_unit_axes:
        return (
            True,
            False,
            f"{arr_name}[...] indexes non-innermost axis {non_unit_axes[0]} with "
            f"{var_name} (unit-stride axis is {unit_axis})",
        )

    ok, coeff = _affine_stride(idx_tuple[unit_axis], var_name)
    if ok and coeff is not None and abs(coeff) == 1:
        return True, True, None
    stride_desc = (
        f"stride {abs(coeff)}" if (ok and coeff is not None) else "non-unit stride"
    )
    return (
        True,
        False,
        f"{arr_name}[...] has {stride_desc} along {var_name} on axis {unit_axis}",
    )


def _infer_tunit_exactness(t_unit: Any, explicit: str | None) -> str:
    """Resolve kernel exactness for Wasm transcendental diagnostics."""
    if explicit is not None:
        return explicit
    entry = getattr(t_unit, "default_entrypoint", None)
    if entry is None:
        return "approx"
    opts = tuple(getattr(getattr(entry, "options", None), "build_options", ()) or ())
    preambles = tuple(getattr(entry, "preambles", ()) or ())
    preamble_text = "\n".join(
        str(p[1]) for p in preambles if isinstance(p, tuple) and len(p) >= 2
    )
    if (
        "-ffp-contract=off" in opts
        or "-fno-fast-math" in opts
        or "FP_CONTRACT OFF" in preamble_text
    ):
        return "exact"
    if "-ffast-math" in opts:
        return "approx"
    if "-ffp-contract=fast" in opts or "FP_CONTRACT ON" in preamble_text:
        return "reassoc"
    return "approx"


def _analyze_wasm_subkernels(
    t_unit: Any,
    subs: list[Any],
    *,
    profile: DeviceProfile,
    hints: Mapping[str, int],
    exactness: str | None,
    max_memory_mb: float | None,
) -> tuple[int, float | None, int, int, int, list[PerfDiagnostic]]:
    """Run Wasm SIMD128 / Relaxed-SIMD static analysis across ``subs``.

    Returns:
        ``(est_v128_regs, est_memory_mb, vec_loops, unvec_reductions,
        scalar_transcendentals, diagnostics)``
    """
    import loopy as lp
    import pymbolic.primitives as prim
    from loopy.kernel.data import IlpBaseTag, UnrollTag, VectorizeTag

    from loopty.lower import HostLanes

    eff_exactness = _infer_tunit_exactness(t_unit, exactness)
    mem_budget_mb = (
        float(max_memory_mb)
        if max_memory_mb is not None
        else (
            float(profile.default_memory_budget_mb)
            if profile.default_memory_budget_mb is not None
            else 128.0
        )
    )

    est_v128 = 0
    v128_private_peak = 0
    v128_body_peak = 0
    vec_loops = 0
    unvec_red_count = 0
    unvec_red_high = False
    unvec_red_details: list[str] = []
    scalar_trans_ops: list[str] = []
    scalar_trans_count = 0

    seen_arg_footprints: dict[str, int] = {}
    temp_footprints: list[tuple[str, int]] = []
    resolved_any_array = False

    for sub in subs:
        iname_extents = _extract_iname_extents(sub, hints)

        # Build array dictionary & compute static/hinted linear-memory footprint
        arrays: dict[str, Any] = {}
        for arg in sub.args:
            if isinstance(arg, lp.ArrayArg):
                arrays[arg.name] = arg
                if arg.name not in seen_arg_footprints:
                    shape = getattr(arg, "shape", None)
                    itemsize = _dtype_itemsize(getattr(arg, "dtype", None))
                    if isinstance(shape, tuple) and itemsize is not None:
                        dims = [_eval_int_expr(d, hints) for d in shape]
                        if dims and all(d is not None and d >= 0 for d in dims):
                            elem_cnt = math.prod(d for d in dims if d is not None)
                            seen_arg_footprints[arg.name] = elem_cnt * itemsize
                            resolved_any_array = True

        sub_private_v128 = 0
        for tv_name, tv in sub.temporary_variables.items():
            arrays[tv_name] = tv
            shape = getattr(tv, "shape", ())
            itemsize = _dtype_itemsize(getattr(tv, "dtype", None))
            if shape is None or shape == () or shape is lp.auto:
                n_elems: int | None = 1
            elif isinstance(shape, tuple):
                dims = [_eval_int_expr(d, hints) for d in shape]
                if all(d is not None and d >= 0 for d in dims):
                    n_elems = math.prod(d for d in dims if d is not None) if dims else 1
                else:
                    n_elems = None
            else:
                n_elems = None

            if n_elems is not None and itemsize is not None:
                nbytes = n_elems * itemsize
                temp_footprints.append((tv_name, nbytes))
                if n_elems > 1:
                    resolved_any_array = True
                addr = getattr(tv, "address_space", None)
                if addr in (lp.AddressSpace.PRIVATE, lp.auto):
                    if n_elems == 1:
                        sub_private_v128 += 1
                    else:
                        sub_private_v128 += max(1, math.ceil(nbytes / 16))

        # Classify inames: vectorized, unrolled/ILP
        vec_inames: set[str] = set()
        unr_extents: dict[str, int] = {}
        explicit_vec_widths: dict[str, int] = {}
        for name, iname in sub.inames.items():
            tags = iname.tags
            is_vec = any(isinstance(t, VectorizeTag | HostLanes) for t in tags)
            if is_vec:
                vec_inames.add(name)
            if any(isinstance(t, VectorizeTag) for t in tags):
                ext = iname_extents.get(name)
                if ext is not None and ext > 0:
                    explicit_vec_widths[name] = ext
            if any(isinstance(t, UnrollTag | IlpBaseTag) for t in tags):
                ext = iname_extents.get(name, 2)
                unr_extents[name] = max(1, ext)

        vec_loops += len(vec_inames)

        sub_max_body_v128 = 0
        for insn in sub.instructions:
            if not isinstance(insn, lp.Assignment):
                continue

            red_nodes = _collect_reduction_nodes(insn.expression)
            all_red_inames: set[str] = set()
            for rnode in red_nodes:
                all_red_inames.update(rnode.inames)

            # Detect loop-carried accumulation when no explicit Reduction node exists
            assignee_subs = _collect_subscripts(insn.assignee)
            expr_subs = _collect_subscripts(insn.expression)
            loop_carried_red_inames: tuple[str, ...] = ()
            if not red_nodes and assignee_subs:
                target_arr = getattr(insn, "assignee_name", None)
                assignee_idx_vars: set[str] = set()
                for asub in assignee_subs:
                    assignee_idx_vars.update(_expr_vars(asub.index))
                reads_same_target = any(
                    isinstance(esub.aggregate, prim.Variable)
                    and esub.aggregate.name == target_arr
                    for esub in expr_subs
                )
                if reads_same_target:
                    extra = [
                        ln
                        for ln in sorted(insn.within_inames)
                        if ln not in assignee_idx_vars
                        and iname_extents.get(ln, 8) >= 4
                    ]
                    if extra:
                        loop_carried_red_inames = tuple(extra)

            active_inames = set(insn.within_inames) | all_red_inames
            has_vec = bool(active_inames & vec_inames)

            # v128 live register estimate for this assignment
            unr_prod = 1
            for ln in active_inames:
                if ln in unr_extents:
                    unr_prod *= unr_extents[ln]
                if ln in explicit_vec_widths:
                    # Explicit Loopy VectorizeTag packs full extent into SIMD regs
                    vwidth = explicit_vec_widths[ln]
                    arr_obj = arrays.get(getattr(insn, "assignee_name", ""))
                    elem_sz = _dtype_itemsize(getattr(arr_obj, "dtype", None)) or 4
                    lanes = max(1, 16 // elem_sz)
                    if vwidth > lanes:
                        unr_prod *= math.ceil(vwidth / lanes)

            distinct_read_arrays = {
                snode.aggregate.name
                for snode in expr_subs
                if isinstance(snode.aggregate, prim.Variable)
                and snode.aggregate.name in arrays
            }
            n_red = len(red_nodes) + (1 if loop_carried_red_inames else 0)
            vec_extra = 1 if has_vec else 0
            if n_red > 0:
                body_v128 = (n_red * unr_prod) + len(distinct_read_arrays) + vec_extra
            elif unr_prod > 1:
                body_v128 = unr_prod + len(distinct_read_arrays) + vec_extra
            else:
                body_v128 = max(2, len(distinct_read_arrays) + vec_extra)
            if body_v128 > sub_max_body_v128:
                sub_max_body_v128 = body_v128

            # Check reduction vectorization & contiguous unit-stride access
            reduction_checks: list[tuple[tuple[str, ...], Any]] = [
                (tuple(rn.inames), rn.expr) for rn in red_nodes
            ]
            if loop_carried_red_inames:
                reduction_checks.append((loop_carried_red_inames, insn.expression))

            for r_inames, r_expr in reduction_checks:
                # Skip tiny reductions with known trip count < 4 (< 1 f32x4 lane)
                known_trips = [
                    iname_extents[ln] for ln in r_inames if ln in iname_extents
                ]
                if len(known_trips) == len(r_inames) and math.prod(known_trips) < 4:
                    continue

                r_subs = _collect_subscripts(r_expr)
                vec_r_inames = [ln for ln in r_inames if ln in vec_inames]
                is_dot = _expr_is_dot_or_mac(r_expr)

                if vec_r_inames:
                    # Verify contiguous unit-stride access on vectorized reduction axis
                    strided_msgs: list[str] = []
                    for vname in vec_r_inames:
                        for snode in r_subs:
                            dep, unit_ok, detail = _check_unit_stride_along(
                                snode, arrays, vname
                            )
                            if dep and not unit_ok and detail:
                                strided_msgs.append(detail)
                    if strided_msgs:
                        unvec_red_count += 1
                        unvec_red_high = True
                        if len(unvec_red_details) < 4:
                            r_names = ", ".join(r_inames)
                            unvec_red_details.append(
                                f"reduction over {r_names} has non-contiguous access: "
                                f"{strided_msgs[0]}"
                            )
                else:
                    # No reduction iname is vectorized; check if an enclosing vectorized
                    # loop gives contiguous unit-stride access across the reduction body
                    # (e.g. outer-product GEMM vectorized along output column p).
                    outer_vec = [ln for ln in insn.within_inames if ln in vec_inames]
                    outer_clean = False
                    for ov in outer_vec:
                        any_dep = False
                        all_unit = True
                        for snode in (*r_subs, *assignee_subs):
                            dep, unit_ok, _detail = _check_unit_stride_along(
                                snode, arrays, ov
                            )
                            if dep:
                                any_dep = True
                                if not unit_ok:
                                    all_unit = False
                                    break
                        if any_dep and all_unit:
                            outer_clean = True
                            break
                    if not outer_clean:
                        unvec_red_count += 1
                        if is_dot or bool(outer_vec):
                            unvec_red_high = True
                        if len(unvec_red_details) < 4:
                            kind_str = "dot/MAC" if is_dot else "scalar"
                            unvec_red_details.append(
                                f"{kind_str} reduction over ({', '.join(r_inames)}) "
                                f"in {insn.id} lacks .vectorize()/.simd()"
                            )

            # Check scalar transcendentals under "exact" mode in vectorized hot loops
            if has_vec and eff_exactness == "exact":
                t_calls = _collect_transcendental_calls(insn.expression)
                if t_calls:
                    scalar_trans_count += len(t_calls)
                    for fn_name in t_calls:
                        if fn_name not in scalar_trans_ops:
                            scalar_trans_ops.append(fn_name)

        sub_v128 = sub_private_v128 + sub_max_body_v128
        if sub_v128 > est_v128:
            est_v128 = sub_v128
            v128_private_peak = sub_private_v128
            v128_body_peak = sub_max_body_v128

    # Compute total estimated linear-memory footprint in MB
    total_footprint_bytes = sum(seen_arg_footprints.values()) + sum(
        nb for _, nb in temp_footprints
    )
    est_mem_mb: float | None = (
        total_footprint_bytes / (1024.0 * 1024.0) if resolved_any_array else None
    )

    diags: list[PerfDiagnostic] = []

    if unvec_red_count > 0:
        sev = "high" if unvec_red_high else "medium"
        detail_str = "; ".join(unvec_red_details[:3])
        diags.append(
            PerfDiagnostic(
                code="UNVECTORIZED_INNER_REDUCTION",
                severity=sev,
                summary=(
                    f"{unvec_red_count} inner reduction/dot loop(s) not vectorized "
                    f"with contiguous SIMD128 access"
                ),
                detail=(
                    f"{detail_str}. Unvectorized inner reductions fail to lower to "
                    f"Wasm v128 dot/FMA lanes and can run 3x+ slower."
                ),
                suggestion=(
                    "Vectorize the contiguous innermost reduction axis with "
                    ".vectorize(loop, 4) or .simd(loop) (or pack/transpose weights so "
                    "the reduction axis is unit-stride)."
                ),
            )
        )

    v128_limit = profile.v128_regs or 16
    if est_v128 > v128_limit:
        diags.append(
            PerfDiagnostic(
                code="V128_REGISTER_SPILL",
                severity="high",
                summary=(
                    f"Estimated {est_v128} live v128 registers exceeds "
                    f"{v128_limit}-register Wasm/V8 xmm file"
                ),
                detail=(
                    f"Estimated {est_v128} live v128 vectors "
                    f"(private_scratch={v128_private_peak}, "
                    f"unroll/tile_body={v128_body_peak}) exceeds the "
                    f"{v128_limit} architectural xmm/v128 registers on V8 x86-64, "
                    f"causing stack spills in hot loops."
                ),
                suggestion=(
                    "Reduce unroll factor (e.g. <= 4 rows), shrink private accumulator "
                    "scratch arrays, or narrow inner tile widths so live v128 vectors "
                    f"stay <= {v128_limit}."
                ),
            )
        )

    if est_mem_mb is not None and est_mem_mb > mem_budget_mb:
        top_items = sorted(
            [*seen_arg_footprints.items(), *temp_footprints],
            key=lambda kv: kv[1],
            reverse=True,
        )[:4]
        breakdown = ", ".join(
            f"{name}={nb / (1024.0 * 1024.0):.1f} MB" for name, nb in top_items
        )
        diags.append(
            PerfDiagnostic(
                code="WASM_LINEAR_MEM_EXCEEDED",
                severity="high",
                summary=(
                    f"Estimated Wasm linear memory ({est_mem_mb:.1f} MB) exceeds "
                    f"{mem_budget_mb:.1f} MB budget"
                ),
                detail=(
                    f"Static argument + scratch working set is {est_mem_mb:.2f} MB "
                    f"({breakdown}), exceeding the {mem_budget_mb:.1f} MB isolate "
                    f"limit on {profile.name}."
                ),
                suggestion=(
                    "Tile or stream large tensors in smaller slabs, quantize weights "
                    "(e.g. int8/fp16), or shrink scratch buffers to fit within "
                    f"{mem_budget_mb:.0f} MB."
                ),
            )
        )

    if scalar_trans_count > 0:
        ops_s = ", ".join(scalar_trans_ops)
        diags.append(
            PerfDiagnostic(
                code="SCALAR_TRANSCENDENTAL_IN_HOT_LOOP",
                severity="medium",
                summary=(
                    f"Scalar transcendental ({ops_s}) under exactness='exact' "
                    f"inside a vectorized inner loop"
                ),
                detail=(
                    f"Found {ops_s} in a vectorized loop under strict IEEE 'exact' "
                    f"mode, preventing branchless f32x4 minimax SIMD lowering."
                ),
                suggestion=(
                    "Use exactness='approx' (e.g. Real/float32 or fast-math lowering) "
                    "to enable vectorizable branchless minimax f32x4 transcendentals."
                ),
            )
        )

    return (
        est_v128,
        est_mem_mb,
        vec_loops,
        unvec_red_count,
        scalar_trans_count,
        diags,
    )


def _analyze_barriers(
    sub: Any,
    *,
    wg_size: int | None,
    iname_extents: Mapping[str, int],
) -> tuple[int, int, int | None]:
    """Return ``(barrier_count, barriers_in_loop, max_enclosing_loop_trip)``."""
    import loopy as lp
    from loopy.kernel.data import GroupInameTag, LocalInameTag, UnrollTag

    def _is_seq_iname(name: str) -> bool:
        iname = sub.inames.get(name)
        if iname is None:
            return True
        return not any(
            isinstance(t, GroupInameTag | LocalInameTag | UnrollTag)
            for t in iname.tags
        )

    barrier_count = 0
    barriers_in_loop = 0
    max_loop_trip: int | None = None

    linearization = getattr(sub, "linearization", None)
    if linearization is not None:
        loop_stack: list[str] = []
        for item in linearization:
            cls_name = type(item).__name__
            if cls_name == "EnterLoop":
                loop_stack.append(item.iname)
            elif cls_name == "LeaveLoop":
                if loop_stack:
                    loop_stack.pop()
            elif cls_name == "Barrier":
                barrier_count += 1
                seq_loops = [ln for ln in loop_stack if _is_seq_iname(ln)]
                if seq_loops:
                    barriers_in_loop += 1
                    trips = [
                        iname_extents[ln]
                        for ln in seq_loops
                        if ln in iname_extents
                    ]
                    if trips:
                        prod_trip = math.prod(trips)
                        if max_loop_trip is None or prod_trip > max_loop_trip:
                            max_loop_trip = prod_trip
        return barrier_count, barriers_in_loop, max_loop_trip

    # Unlinearized kernel: count explicit BarrierInstructions + inferred local
    # memory synchronization transitions when work-group has >1 work-item.
    for insn in sub.instructions:
        if isinstance(insn, lp.BarrierInstruction):
            barrier_count += 1
            seq_loops = [ln for ln in insn.within_inames if _is_seq_iname(ln)]
            if seq_loops:
                barriers_in_loop += 1
                trips = [
                    iname_extents[ln] for ln in seq_loops if ln in iname_extents
                ]
                if trips:
                    prod_trip = math.prod(trips)
                    if max_loop_trip is None or prod_trip > max_loop_trip:
                        max_loop_trip = prod_trip

    local_vars = {
        name
        for name, tv in sub.temporary_variables.items()
        if getattr(tv, "address_space", None) == lp.AddressSpace.LOCAL
    }
    if local_vars and (wg_size is None or wg_size > 1):
        # Infer barriers from inter-instruction dependencies touching LOCAL temps.
        insn_by_id = {insn.id: insn for insn in sub.instructions}
        synced_consumers: set[str] = set()
        for insn in sub.instructions:
            if isinstance(insn, lp.BarrierInstruction):
                continue
            r_local = set(insn.read_dependency_names()) & local_vars
            w_local = set(insn.write_dependency_names()) & local_vars
            if not (r_local or w_local):
                continue
            deps = getattr(insn, "depends_on", frozenset()) or frozenset()
            for dep_id in deps:
                src = insn_by_id.get(dep_id)
                if src is None or src.id == insn.id:
                    continue
                src_w = set(src.write_dependency_names()) & local_vars
                src_r = set(src.read_dependency_names()) & local_vars
                if (src_w & (r_local | w_local)) or (src_r & w_local):
                    if insn.id not in synced_consumers:
                        synced_consumers.add(insn.id)
                        barrier_count += 1
                        common_seq = [
                            ln
                            for ln in (insn.within_inames & src.within_inames)
                            if _is_seq_iname(ln)
                        ]
                        if common_seq:
                            barriers_in_loop += 1
                            trips = [
                                iname_extents[ln]
                                for ln in common_seq
                                if ln in iname_extents
                            ]
                            if trips:
                                prod_trip = math.prod(trips)
                                if (
                                    max_loop_trip is None
                                    or prod_trip > max_loop_trip
                                ):
                                    max_loop_trip = prod_trip
                    break

    return barrier_count, barriers_in_loop, max_loop_trip


# }}}


# {{{ Core TranslationUnit analysis


def _iter_subkernels(t_unit: Any) -> list[Any]:
    seen: set[int] = set()
    out: list[Any] = []
    callables = list(getattr(t_unit, "callables_table", {}).values())
    if not callables:
        entry = getattr(t_unit, "default_entrypoint", None)
        if entry is not None:
            callables = [entry]
    for item in callables:
        sub = getattr(item, "subkernel", item)
        if hasattr(sub, "instructions") and id(sub) not in seen:
            seen.add(id(sub))
            out.append(sub)
    return out


def _resolve_wg_size(
    t_unit: Any,
    sub: Any,
    *,
    target: str,
    device: DeviceProfile,
    hints: Mapping[str, int],
    iname_extents: Mapping[str, int],
) -> int | None:
    """Resolve static or hinted work-group size ``l.0 * l.1 * l.2``."""
    from loopy.kernel.data import LocalInameTag

    local_inames_by_axis: dict[int, list[str]] = {}
    for name, iname in sub.inames.items():
        for tag in iname.tags:
            if isinstance(tag, LocalInameTag):
                local_inames_by_axis.setdefault(tag.axis, []).append(name)

    if not local_inames_by_axis:
        if device.kind == "gpu" and target in ("opencl", "cuda"):
            return 1
        return None

    try:
        _g, local_dims = sub.get_grid_size_upper_bounds_as_exprs(
            t_unit.callables_table
        )
    except Exception:  # noqa: BLE001
        local_dims = ()

    if local_dims:
        total = 1
        resolved_all = True
        for dim in local_dims:
            val = _eval_int_expr(dim, hints)
            if val is None or val <= 0:
                resolved_all = False
                break
            total *= val
        if resolved_all:
            return total

    # Fallback: use extracted isl domain extents for local inames
    total = 1
    for _axis, names in sorted(local_inames_by_axis.items()):
        axis_ext = 0
        for name in names:
            ext = iname_extents.get(name)
            if ext is None:
                return None
            axis_ext = max(axis_ext, ext)
        if axis_ext <= 0:
            return None
        total *= axis_ext
    return total


def analyze_tunit(
    t_unit: Any,
    *,
    kernel_name: str | None = None,
    target: str = "opencl",
    device: DeviceProfile | str | Any | None = None,
    shape_hints: Mapping[str, int] | None = None,
    barrier_count_override: int | None = None,
    exactness: str | None = None,
    max_memory_mb: float | None = None,
) -> CostModelReport:
    """Statically analyze a Loopy ``TranslationUnit`` into a CostModelReport."""
    import loopy as lp
    from loopy.kernel.data import (
        GroupInameTag,
        IlpBaseTag,
        LocalInameTag,
        UnrollTag,
        VectorizeTag,
    )

    profile = resolve_device_profile(device, target=target)
    hints = {str(k): int(v) for k, v in (shape_hints or {}).items()}
    subs = _iter_subkernels(t_unit)
    entry = getattr(t_unit, "default_entrypoint", subs[0] if subs else None)
    resolved_name = kernel_name or getattr(entry, "name", "kernel")

    if not subs:
        return CostModelReport(
            kernel_name=resolved_name,
            target=target,
            device=profile,
            wg_size=None,
            local_mem_bytes=0,
            private_mem_bytes=0,
            estimated_registers_per_item=0,
            estimated_wgs_per_sm=None,
            estimated_occupancy_pct=None,
            barrier_count=0,
            coalesced_global_reads=0,
            strided_global_reads=0,
            coalesced_global_writes=0,
            strided_global_writes=0,
            estimated_flops_per_wg=None,
            estimated_global_bytes_per_wg=None,
            arithmetic_intensity=None,
            score=0.0,
            warnings=(),
        )

    local_mem_bytes = 0
    private_mem_bytes = 0
    est_regs = 0
    wg_sizes: list[int] = []
    any_sym_wg = False
    barrier_count = 0
    barriers_in_loop = 0
    max_barrier_trip: int | None = None
    coal_reads = 0
    strided_reads = 0
    coal_writes = 0
    strided_writes = 0
    strided_details: list[str] = []

    flops_total: float | None = 0.0
    bytes_total: float | None = 0.0

    for sub in subs:
        iname_extents = _extract_iname_extents(sub, hints)
        sub_wg = _resolve_wg_size(
            t_unit,
            sub,
            target=target,
            device=profile,
            hints=hints,
            iname_extents=iname_extents,
        )
        if sub_wg is not None:
            wg_sizes.append(sub_wg)
        elif profile.kind == "gpu" and target in ("opencl", "cuda"):
            any_sym_wg = True

        # 1. Temporary variable memory & register pressure
        sub_regs = 8  # base frame / gid / lid
        global_arrays: dict[str, Any] = {}
        arg_dtypes: dict[str, Any] = {}
        for arg in sub.args:
            arg_dtypes[arg.name] = getattr(arg, "dtype", None)
            if isinstance(arg, lp.ArrayArg):
                sub_regs += 2  # 64-bit base pointer
                if arg.address_space == lp.AddressSpace.GLOBAL:
                    global_arrays[arg.name] = arg
            else:
                itemsize = _dtype_itemsize(getattr(arg, "dtype", None)) or 4
                sub_regs += max(1, math.ceil(itemsize / 4))

        for tv_name, tv in sub.temporary_variables.items():
            arg_dtypes[tv_name] = getattr(tv, "dtype", None)
            addr = getattr(tv, "address_space", None)
            if addr == lp.AddressSpace.GLOBAL:
                global_arrays[tv_name] = tv

            shape = getattr(tv, "shape", ())
            if shape is None or shape == () or shape is lp.auto:
                n_elems: int | None = 1
            elif isinstance(shape, tuple):
                dims = [_eval_int_expr(d, hints) for d in shape]
                if all(d is not None and d >= 0 for d in dims):
                    n_elems = math.prod(d for d in dims if d is not None) if dims else 1
                else:
                    n_elems = None
            else:
                n_elems = None

            itemsize = _dtype_itemsize(getattr(tv, "dtype", None))
            if n_elems is None or itemsize is None:
                continue

            nbytes = n_elems * itemsize
            if addr == lp.AddressSpace.LOCAL:
                local_mem_bytes += nbytes
            elif addr == lp.AddressSpace.PRIVATE:
                private_mem_bytes += nbytes
                regs_per_elem = max(1, math.ceil(itemsize / 4))
                sub_regs += n_elems * regs_per_elem
            elif addr is lp.auto:
                # Loopy auto-placed scalar/small temp defaults to private register
                regs_per_elem = max(1, math.ceil(itemsize / 4))
                sub_regs += min(n_elems, 32) * regs_per_elem

        # Sequential loop counters + unrolled / ILP register pressure
        unr_ilp_inames: dict[str, int] = {}
        seq_inames: set[str] = set()
        l0_inames: set[str] = set()
        g_inames: set[str] = set()
        for name, iname in sub.inames.items():
            tags = iname.tags
            if any(isinstance(t, LocalInameTag) and t.axis == 0 for t in tags):
                l0_inames.add(name)
            if any(isinstance(t, GroupInameTag) for t in tags):
                g_inames.add(name)
            if any(
                isinstance(t, UnrollTag | IlpBaseTag | VectorizeTag) for t in tags
            ):
                ext = iname_extents.get(name, 2)
                unr_ilp_inames[name] = max(1, min(ext, 32))
            elif not any(isinstance(t, GroupInameTag | LocalInameTag) for t in tags):
                seq_inames.add(name)

        sub_regs += len(seq_inames)

        # 2. Barriers
        b_cnt, b_in_loop, b_trip = _analyze_barriers(
            sub, wg_size=sub_wg, iname_extents=iname_extents
        )
        barrier_count += b_cnt
        barriers_in_loop += b_in_loop
        if b_trip is not None:
            max_barrier_trip = (
                b_trip
                if max_barrier_trip is None
                else max(max_barrier_trip, b_trip)
            )

        # 3. Coalescing, reduction/unroll regs, and FLOPs/bytes per WG
        n_assign = 0
        for insn in sub.instructions:
            if not isinstance(insn, lp.Assignment):
                continue
            n_assign += 1

            # Register demand from unrolled/ILP reductions & live values
            unr_factor = 1
            for iname_name in insn.within_inames:
                if iname_name in unr_ilp_inames:
                    unr_factor = min(32, unr_factor * unr_ilp_inames[iname_name])
            n_red = _count_reduction_nodes(insn.expression)
            if n_red:
                sub_regs += 2 * n_red * unr_factor
            elif unr_factor > 1:
                sub_regs += min(16, unr_factor)

            # Global read coalescing
            read_subs = _collect_subscripts(insn.expression)
            for pred in getattr(insn, "predicates", ()):
                read_subs.extend(_collect_subscripts(pred))
            for snode in read_subs:
                cls_res, detail = _classify_global_subscript(
                    snode, global_arrays, l0_inames
                )
                if cls_res == "coalesced":
                    coal_reads += 1
                elif cls_res == "strided":
                    strided_reads += 1
                    if detail and len(strided_details) < 6:
                        strided_details.append(f"read {detail}")

            # Global write coalescing
            write_subs = _collect_subscripts(insn.assignee)
            for snode in write_subs:
                cls_res, detail = _classify_global_subscript(
                    snode, global_arrays, l0_inames
                )
                if cls_res == "coalesced":
                    coal_writes += 1
                elif cls_res == "strided":
                    strided_writes += 1
                    if detail and len(strided_details) < 6:
                        strided_details.append(f"write {detail}")

            # FLOPs & global bytes per WG
            wg_inames = [
                ln for ln in insn.within_inames if ln not in g_inames
            ]
            if flops_total is not None:
                trip = 1
                for ln in wg_inames:
                    ext = iname_extents.get(ln)
                    if ext is None:
                        trip = -1
                        break
                    trip *= ext
                if trip < 0:
                    flops_total = None
                else:
                    target_dt = arg_dtypes.get(getattr(insn, "assignee_name", ""))
                    if _dtype_is_inexact(target_dt):
                        expr_flops = _count_expr_flops(
                            insn.expression, iname_extents
                        )
                        if expr_flops is None:
                            flops_total = None
                        else:
                            flops_total += float(trip) * expr_flops

            if bytes_total is not None:
                # Account for both reads and writes to global arrays
                all_global_accesses = list(read_subs) + list(write_subs)
                for snode in all_global_accesses:
                    agg = getattr(snode.aggregate, "name", None)
                    if agg not in global_arrays:
                        continue
                    itemsize = _dtype_itemsize(arg_dtypes.get(agg)) or 8
                    idx_vars = _expr_vars(snode.index)
                    # Determine unique iname volume per WG touched by this access
                    # (including any reduction inames inside the subscript).
                    active_inames = [
                        ln
                        for ln in wg_inames
                        if ln in idx_vars
                    ]
                    # Also include any reduction inames from expr appearing in idx_vars
                    red_inames = [
                        v
                        for v in idx_vars
                        if v in sub.inames
                        and v not in g_inames
                        and v not in active_inames
                    ]
                    acc_trip = 1
                    for ln in (*active_inames, *red_inames):
                        ext = iname_extents.get(ln)
                        if ext is None:
                            acc_trip = -1
                            break
                        acc_trip *= ext
                    if acc_trip < 0:
                        bytes_total = None
                        break
                    bytes_total += float(acc_trip * itemsize)

        sub_regs += min(16, max(0, n_assign - 4))
        est_regs = max(est_regs, sub_regs)

    if barrier_count_override is not None and barrier_count_override > barrier_count:
        barrier_count = int(barrier_count_override)

    wg_size: int | None
    if any_sym_wg or not wg_sizes:
        wg_size = None
    else:
        wg_size = max(wg_sizes)

    # 4. Occupancy model & warp-tail lane waste (GPU only)
    est_wgs_per_sm: int | None = None
    est_occ_pct: float | None = None
    warp_tail_waste_pct: float | None = None
    limit_local: int | None = None
    limit_non_local: int | None = None

    if profile.kind == "gpu":
        if local_mem_bytes > profile.local_mem_bytes:
            limit_local = 0
        elif local_mem_bytes > 0:
            limit_local = profile.local_mem_bytes // local_mem_bytes
        else:
            limit_local = profile.max_wgs_per_sm

        if wg_size is not None and wg_size > 0:
            warps_per_wg = math.ceil(wg_size / profile.warp_size)
            eff_threads = warps_per_wg * profile.warp_size
            warp_tail_waste_pct = 100.0 * (1.0 - wg_size / eff_threads)
            if wg_size > profile.max_wg_size:
                est_wgs_per_sm = 0
                est_occ_pct = 0.0
                limit_non_local = 0
            else:
                limit_threads = profile.max_threads_per_sm // eff_threads
                limit_slots = profile.max_wgs_per_sm
                if profile.registers_per_sm > 0 and est_regs > 0:
                    eff_regs = min(est_regs, profile.max_registers_per_item)
                    regs_per_wg = eff_threads * eff_regs
                    limit_regs = (
                        profile.registers_per_sm // regs_per_wg
                        if regs_per_wg > 0
                        else profile.max_wgs_per_sm
                    )
                else:
                    limit_regs = profile.max_wgs_per_sm
                limit_non_local = min(limit_threads, limit_slots, limit_regs)
                est_wgs_per_sm = min(limit_non_local, limit_local)
                active_threads = est_wgs_per_sm * wg_size
                est_occ_pct = min(
                    100.0,
                    100.0 * active_threads / profile.max_threads_per_sm,
                )

    # 5. Roofline AI
    ai: float | None = None
    if (
        flops_total is not None
        and bytes_total is not None
        and bytes_total > 0.0
    ):
        ai = flops_total / bytes_total

    # 6. Structured diagnostics
    diags: list[PerfDiagnostic] = []

    if profile.kind == "gpu":
        # LOW_OCCUPANCY_LOCAL_MEM
        if local_mem_bytes > 0 and limit_local is not None:
            exceeds_local = local_mem_bytes > profile.local_mem_bytes
            local_caps_residency = (
                limit_local <= 2
                and (limit_non_local is None or limit_local < limit_non_local)
                and (
                    est_occ_pct is None
                    or est_occ_pct < 25.0
                    or limit_local <= 1
                )
            )
            local_caps_occ = (
                est_occ_pct is not None
                and est_occ_pct < 25.0
                and limit_non_local is not None
                and limit_local < limit_non_local
            )
            if exceeds_local or local_caps_residency or local_caps_occ:
                sev = (
                    "high"
                    if (
                        exceeds_local
                        or limit_local <= 1
                        or (est_occ_pct is not None and est_occ_pct < 25.0)
                    )
                    else "medium"
                )
                occ_desc = (
                    f"{est_occ_pct:.1f}% occupancy"
                    if est_occ_pct is not None
                    else "low occupancy"
                )
                diags.append(
                    PerfDiagnostic(
                        code="LOW_OCCUPANCY_LOCAL_MEM",
                        severity=sev,
                        summary=(
                            f"__local memory ({local_mem_bytes} B) limits residency "
                            f"to {limit_local} WG/SM ({occ_desc})"
                        ),
                        detail=(
                            f"Device {profile.name} provides "
                            f"{profile.local_mem_bytes} B local memory per SM; "
                            f"allocating {local_mem_bytes} B per work-group allows "
                            f"at most {limit_local} resident work-group(s)/SM."
                        ),
                        suggestion=(
                            "Shrink per-work-group __local tiles, reuse scratch "
                            "buffers across stages, or split the contraction into "
                            "smaller tiled passes."
                        ),
                    )
                )

        # SMALL_WORK_GROUP
        if wg_size is not None and wg_size < profile.warp_size:
            wasted_pct = 100.0 * (1.0 - wg_size / profile.warp_size)
            diags.append(
                PerfDiagnostic(
                    code="SMALL_WORK_GROUP",
                    severity="high",
                    summary=(
                        f"Work-group size {wg_size} underfills a "
                        f"{profile.warp_size}-lane warp/wavefront"
                    ),
                    detail=(
                        f"Only {wg_size}/{profile.warp_size} SIMD lanes are active "
                        f"({wasted_pct:.1f}% lanes idle per issued warp)."
                    ),
                    suggestion=(
                        f"Map a loop of extent >= {profile.warp_size} onto l.0 "
                        f"(e.g. split(..., {max(64, profile.warp_size)}) + "
                        f"on_items(...)) or pack a second dimension onto l.1."
                    ),
                )
            )
        # WARP_TAIL_WASTE
        elif (
            wg_size is not None
            and wg_size > profile.warp_size
            and warp_tail_waste_pct is not None
            and warp_tail_waste_pct >= 10.0
        ):
            warps_issued = math.ceil(wg_size / profile.warp_size)
            issued_lanes = warps_issued * profile.warp_size
            wasted_lanes = issued_lanes - wg_size
            sev = "high" if warp_tail_waste_pct >= 25.0 else "medium"
            lower_mult = max(
                profile.warp_size, (wg_size // profile.warp_size) * profile.warp_size
            )
            diags.append(
                PerfDiagnostic(
                    code="WARP_TAIL_WASTE",
                    severity=sev,
                    summary=(
                        f"Work-group size {wg_size} wastes "
                        f"{warp_tail_waste_pct:.1f}% warp lanes "
                        f"({wasted_lanes}/{issued_lanes} idle across "
                        f"{warps_issued} warps)"
                    ),
                    detail=(
                        f"On {profile.name} (warp_size={profile.warp_size}), "
                        f"WG={wg_size} occupies {warps_issued} warp(s) "
                        f"({issued_lanes} lanes) leaving {wasted_lanes} lanes "
                        f"({warp_tail_waste_pct:.1f}%) permanently masked off "
                        f"in the tail warp."
                    ),
                    suggestion=(
                        f"Choose a work-group size that is a multiple of "
                        f"{profile.warp_size} (e.g. {lower_mult} or {issued_lanes}) "
                        f"via split/coarsening or multi-box work-group packing."
                    ),
                )
            )

        # UNCOALESCED_GLOBAL_ACCESS
        if strided_reads > 0 or strided_writes > 0:
            examples = "; ".join(strided_details[:3])
            detail_msg = (
                f"Detected {strided_reads} strided global read(s) and "
                f"{strided_writes} strided global write(s)"
                + (f": {examples}." if examples else ".")
            )
            diags.append(
                PerfDiagnostic(
                    code="UNCOALESCED_GLOBAL_ACCESS",
                    severity="high",
                    summary=(
                        f"Uncoalesced global access ({strided_reads} strided reads, "
                        f"{strided_writes} strided writes on l.0)"
                    ),
                    detail=detail_msg,
                    suggestion=(
                        "Map l.0 to the innermost (unit-stride) array dimension, "
                        "transpose the array layout, or stage a coalesced tile "
                        "through __local memory."
                    ),
                )
            )

    # REGISTER_SPILL_RISK (high on GPU, medium on CPU; Wasm uses V128_REGISTER_SPILL)
    if profile.kind != "wasm" and (
        private_mem_bytes > profile.private_spill_threshold_bytes
        or est_regs > profile.register_spill_threshold
    ):
        diags.append(
            PerfDiagnostic(
                code="REGISTER_SPILL_RISK",
                severity="high" if profile.kind == "gpu" else "medium",
                summary=(
                    f"High per-item private/register footprint "
                    f"(__private={private_mem_bytes} B, est_regs={est_regs})"
                ),
                detail=(
                    f"Thresholds are __private <= "
                    f"{profile.private_spill_threshold_bytes} B and "
                    f"est_regs <= {profile.register_spill_threshold}; exceeding "
                    f"them risks register spills to local/global memory."
                ),
                suggestion=(
                    "Flatten per-item scratch arrays into work-group/global "
                    "parallelism (e.g. CSR/flat work-items per output) or move "
                    "shared scratch into a tiled __local buffer."
                ),
            )
        )

    # DYNAMIC_PRIVATE_ARRAY_INDEX: a __private / register array (size > 1)
    # indexed by a non-unrolled loop variable forces local-stack spills on every
    # access (e.g. `double acc[16]` indexed by un-unrolled `r_c`/`c_c` loops).
    dyn_priv_hits = (
        _find_dynamic_private_array_indices(subs, hints=hints)
        if profile.kind != "wasm"
        else ()
    )
    for arr_name, elem_count, arr_bytes, dyn_loops in dyn_priv_hits:
        loops_str = ", ".join(dyn_loops)
        diags.append(
            PerfDiagnostic(
                code="DYNAMIC_PRIVATE_ARRAY_INDEX",
                severity="high",
                summary=(
                    f"Private/register array '{arr_name}' ({elem_count} elems, "
                    f"{arr_bytes} B) indexed dynamically by non-unrolled loop(s): "
                    f"{loops_str}"
                ),
                detail=(
                    f"Subscripting __private array '{arr_name}' with runtime loop "
                    f"variable(s) ({loops_str}) prevents scalar register promotion "
                    "and forces local-stack spills on every access."
                ),
                suggestion=(
                    f"Unroll the indexing loop(s) ({loops_str}) via .unroll(...) "
                    "or .tag({loop: 'unr'}) so every subscript is a compile-time "
                    "constant register."
                ),
            )
        )

    est_v128_regs: int | None = None
    est_memory_mb: float | None = None
    vec_loops = 0
    unvec_reductions = 0
    scalar_transcendentals = 0
    if profile.kind == "wasm":
        (
            est_v128_regs,
            est_memory_mb,
            vec_loops,
            unvec_reductions,
            scalar_transcendentals,
            wasm_diags,
        ) = _analyze_wasm_subkernels(
            t_unit,
            subs,
            profile=profile,
            hints=hints,
            exactness=exactness,
            max_memory_mb=max_memory_mb,
        )
        diags.extend(wasm_diags)

    # EXCESSIVE_BARRIERS
    excessive_loop_barriers = barriers_in_loop >= 2 or (
        barriers_in_loop >= 1
        and max_barrier_trip is not None
        and max_barrier_trip >= 8
    )
    if excessive_loop_barriers or barrier_count >= 12:
        sev = (
            "high"
            if (barriers_in_loop >= 4 or barrier_count >= 24)
            else "medium"
        )
        diags.append(
            PerfDiagnostic(
                code="EXCESSIVE_BARRIERS",
                severity=sev,
                summary=(
                    f"High barrier overhead ({barrier_count} total, "
                    f"{barriers_in_loop} inside sequential loops)"
                ),
                detail=(
                    f"Found {barrier_count} work-group barrier(s) with "
                    f"{barriers_in_loop} inside sequential loop nest(s)"
                    + (
                        f" (enclosing trip count ~{max_barrier_trip})."
                        if max_barrier_trip is not None
                        else "."
                    )
                ),
                suggestion=(
                    "Fuse consecutive local-memory stages, increase work per "
                    "barrier via tiling/coarsening, or avoid unnecessary "
                    "loop-carried __local synchronization."
                ),
            )
        )

    # 7. Composite score (higher = better predicted throughput)
    score = _compute_score(
        profile=profile,
        wg_size=wg_size,
        est_occ_pct=est_occ_pct,
        local_mem_bytes=local_mem_bytes,
        private_mem_bytes=private_mem_bytes,
        est_regs=est_regs,
        coal_reads=coal_reads,
        strided_reads=strided_reads,
        coal_writes=coal_writes,
        strided_writes=strided_writes,
        barrier_count=barrier_count,
        barriers_in_loop=barriers_in_loop,
        arithmetic_intensity=ai,
        est_v128_regs=est_v128_regs,
        est_memory_mb=est_memory_mb,
        max_memory_mb=max_memory_mb,
        vec_loops=vec_loops,
        unvec_reductions=unvec_reductions,
        scalar_transcendentals=scalar_transcendentals,
    )
    if dyn_priv_hits:
        score = round(score * (0.55 ** len(dyn_priv_hits)), 2)

    return CostModelReport(
        kernel_name=resolved_name,
        target=target,
        device=profile,
        wg_size=wg_size,
        local_mem_bytes=local_mem_bytes,
        private_mem_bytes=private_mem_bytes,
        estimated_registers_per_item=est_regs,
        estimated_wgs_per_sm=est_wgs_per_sm,
        estimated_occupancy_pct=est_occ_pct,
        barrier_count=barrier_count,
        coalesced_global_reads=coal_reads,
        strided_global_reads=strided_reads,
        coalesced_global_writes=coal_writes,
        strided_global_writes=strided_writes,
        estimated_flops_per_wg=flops_total,
        estimated_global_bytes_per_wg=bytes_total,
        arithmetic_intensity=ai,
        score=score,
        warnings=tuple(diags),
        buildable=True,
        error=None,
        estimated_v128_regs=est_v128_regs,
        estimated_memory_mb=est_memory_mb,
        vectorized_loops=vec_loops,
        unvectorized_reductions=unvec_reductions,
        warp_tail_waste_pct=warp_tail_waste_pct,
    )


def _find_dynamic_private_array_indices(
    subs: Iterable[Any],
    *,
    hints: Mapping[str, int] | None = None,
) -> tuple[tuple[str, int, int, tuple[str, ...]], ...]:
    """Detect ``__private`` arrays (size > 2) indexed by non-unrolled loop inames.

    Returns a tuple of ``(array_name, elem_count, bytes, sorted_dynamic_inames)``
    entries. A 2-element ping-pong state pair (e.g. ``m[t % 2]``) lowers cleanly
    to two scalar registers plus a single predicated select (``selp``), whereas
    larger ``__private`` arrays (e.g. ``double acc[16]``) indexed by a
    non-unrolled loop variable cannot be scalar-promoted and spill to local
    stack memory on every access.
    """
    import loopy as lp
    import pymbolic.primitives as prim
    from loopy.kernel.data import UnrollTag
    from loopy.symbolic import get_dependencies

    def _collect_subscripts(expr: Any, out: list[Any]) -> None:
        if expr is None or isinstance(expr, int | float | complex | str | bool):
            return
        if isinstance(expr, prim.Subscript):
            out.append(expr)
            _collect_subscripts(expr.index, out)
            return
        if isinstance(expr, tuple | list):
            for item in expr:
                _collect_subscripts(item, out)
            return
        for attr in ("children", "parameters", "left", "right", "child",
                     "condition", "then", "else_", "expr"):
            val = getattr(expr, attr, None)
            if val is not None:
                _collect_subscripts(val, out)

    hits: dict[str, tuple[int, int, set[str]]] = {}
    hmap = dict(hints or {})
    for sub in subs:
        priv_arrays: dict[str, tuple[int, int]] = {}
        for name, tv in sub.temporary_variables.items():
            if tv.address_space != lp.AddressSpace.PRIVATE:
                continue
            shape = getattr(tv, "shape", ())
            if not shape:
                continue
            elem_count = 1
            for ax in shape:
                if isinstance(ax, int):
                    elem_count *= ax
                else:
                    try:
                        from pymbolic import evaluate

                        elem_count *= int(evaluate(ax, hmap))
                    except Exception:  # noqa: BLE001
                        elem_count = max(elem_count, 2)
            if elem_count <= 2:
                continue
            try:
                itemsize = int(np.dtype(tv.dtype.numpy_dtype).itemsize)
            except Exception:  # noqa: BLE001
                itemsize = 4
            priv_arrays[name] = (elem_count, elem_count * itemsize)

        if not priv_arrays:
            continue

        all_inames = set(sub.all_inames())
        const_inames: set[str] = set()
        for iname in all_inames:
            if sub.iname_tags_of_type(iname, UnrollTag):
                const_inames.add(iname)
                continue
            try:
                if sub.get_constant_iname_length(iname) == 1:
                    const_inames.add(iname)
            except Exception:  # noqa: BLE001
                pass

        for insn in sub.instructions:
            subs_found: list[Any] = []
            for root in (
                *getattr(insn, "assignees", ()),
                getattr(insn, "expression", None),
            ):
                _collect_subscripts(root, subs_found)
            for node in subs_found:
                if not isinstance(node.aggregate, prim.Variable):
                    continue
                aname = node.aggregate.name
                if aname not in priv_arrays:
                    continue
                idx_deps = {
                    dep
                    for dep in get_dependencies(node.index)
                    if dep in all_inames and dep not in const_inames
                }
                if not idx_deps:
                    continue
                ec, nbytes = priv_arrays[aname]
                if aname not in hits:
                    hits[aname] = (ec, nbytes, set(idx_deps))
                else:
                    hits[aname][2].update(idx_deps)

    return tuple(
        (name, ec, nbytes, tuple(sorted(loops)))
        for name, (ec, nbytes, loops) in sorted(hits.items())
    )


def _compute_score(
    *,
    profile: DeviceProfile,
    wg_size: int | None,
    est_occ_pct: float | None,
    local_mem_bytes: int,
    private_mem_bytes: int,
    est_regs: int,
    coal_reads: int,
    strided_reads: int,
    coal_writes: int,
    strided_writes: int,
    barrier_count: int,
    barriers_in_loop: int,
    arithmetic_intensity: float | None,
    est_v128_regs: int | None = None,
    est_memory_mb: float | None = None,
    max_memory_mb: float | None = None,
    vec_loops: int = 0,
    unvec_reductions: int = 0,
    scalar_transcendentals: int = 0,
) -> float:
    """Combine occupancy, coalescing, register pressure, barriers, and roofline."""
    if profile.kind == "wasm":
        vec_bonus = (
            1.45 if profile.relaxed_simd else 1.25
        ) if vec_loops > 0 else 1.0
        red_factor = 1.0 / (1.0 + 2.0 * unvec_reductions)
        v128_limit = profile.v128_regs or 16
        if est_v128_regs is not None and est_v128_regs > v128_limit:
            v128_factor = 1.0 / (1.0 + 0.5 * (est_v128_regs - v128_limit))
        else:
            v128_factor = 1.0
        budget_mb = (
            max_memory_mb
            if max_memory_mb is not None
            else (profile.default_memory_budget_mb or 128.0)
        )
        mem_factor = (
            0.1
            if (est_memory_mb is not None and est_memory_mb > budget_mb)
            else 1.0
        )
        trans_factor = 1.0 / (1.0 + 0.4 * scalar_transcendentals)
        roof_bonus = (
            1.0 + 0.5 * math.log1p(arithmetic_intensity)
            if (arithmetic_intensity is not None and arithmetic_intensity > 0.0)
            else 1.0
        )
        return float(
            100.0
            * vec_bonus
            * red_factor
            * v128_factor
            * mem_factor
            * trans_factor
            * roof_bonus
        )
    total_global = coal_reads + strided_reads + coal_writes + strided_writes
    total_strided = strided_reads + strided_writes
    if total_global > 0:
        strided_frac = total_strided / total_global
        coal_factor = 1.0 / (1.0 + 4.0 * strided_frac)
    else:
        coal_factor = 1.0

    reg_factor = 1.0
    if private_mem_bytes > profile.private_spill_threshold_bytes:
        excess = private_mem_bytes / max(1, profile.private_spill_threshold_bytes)
        reg_factor *= 1.0 / (1.0 + 1.5 * excess)
    if est_regs > profile.register_spill_threshold:
        reg_excess = (est_regs - profile.register_spill_threshold) / 64.0
        reg_factor *= 1.0 / (1.0 + reg_excess)

    barrier_factor = 1.0 / (1.0 + 0.02 * barrier_count + 0.12 * barriers_in_loop)

    if arithmetic_intensity is not None and arithmetic_intensity > 0.0:
        roof_bonus = 1.0 + 0.5 * math.log1p(arithmetic_intensity)
    else:
        roof_bonus = 1.0

    if profile.kind == "gpu":
        if est_occ_pct is not None:
            if est_occ_pct <= 0.0:
                occ_factor = 0.01
            else:
                occ = est_occ_pct / 100.0
                occ_factor = 0.05 + 0.95 * (occ**0.6)
            if wg_size is not None and wg_size < profile.warp_size:
                occ_factor *= max(1, wg_size) / profile.warp_size
        else:
            occ_factor = 0.5
        if local_mem_bytes > profile.local_mem_bytes:
            occ_factor *= 0.05
        return float(
            100.0
            * occ_factor
            * coal_factor
            * reg_factor
            * barrier_factor
            * roof_bonus
        )

    # CPU scoring
    return float(100.0 * coal_factor * reg_factor * barrier_factor * roof_bonus)


# }}}


# {{{ Public API: analyze_schedule, rank_schedules, assert_perf_budget


def _unbuildable_report(
    *,
    kernel_name: str,
    target: str,
    device: DeviceProfile,
    reason: str,
) -> CostModelReport:
    return CostModelReport(
        kernel_name=kernel_name,
        target=target,
        device=device,
        wg_size=None,
        local_mem_bytes=0,
        private_mem_bytes=0,
        estimated_registers_per_item=0,
        estimated_wgs_per_sm=0 if device.kind == "gpu" else None,
        estimated_occupancy_pct=0.0 if device.kind == "gpu" else None,
        barrier_count=0,
        coalesced_global_reads=0,
        strided_global_reads=0,
        coalesced_global_writes=0,
        strided_global_writes=0,
        estimated_flops_per_wg=None,
        estimated_global_bytes_per_wg=None,
        arithmetic_intensity=None,
        score=float("-inf"),
        warnings=(
            PerfDiagnostic(
                code="UNBUILDABLE_SCHEDULE",
                severity="high",
                summary=f"Schedule is not buildable: {reason}",
                detail=reason,
                suggestion="Adjust the schedule or target constraints so it builds.",
            ),
        ),
        buildable=False,
        error=reason,
    )


def _aggregate_phase_reports(
    kernel_name: str,
    target: str,
    device: DeviceProfile,
    reports: list[CostModelReport],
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

    unbuildable = [r for r in reports if not r.buildable]
    if unbuildable:
        return _unbuildable_report(
            kernel_name=kernel_name,
            target=target,
            device=device,
            reason="; ".join(r.error or "unbuildable phase" for r in unbuildable),
        )

    wg_vals = [r.wg_size for r in reports if r.wg_size is not None]
    wgs_sm = [
        r.estimated_wgs_per_sm for r in reports if r.estimated_wgs_per_sm is not None
    ]
    occs = [
        r.estimated_occupancy_pct
        for r in reports
        if r.estimated_occupancy_pct is not None
    ]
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
    ai = (
        tot_flops / tot_bytes
        if (tot_flops is not None and tot_bytes is not None and tot_bytes > 0)
        else None
    )

    seen_codes: set[tuple[str, str]] = set()
    merged_warnings: list[PerfDiagnostic] = []
    for r in reports:
        for w in r.warnings:
            key = (w.code, w.summary)
            if key not in seen_codes:
                seen_codes.add(key)
                merged_warnings.append(w)

    v128_vals = [
        r.estimated_v128_regs
        for r in reports
        if r.estimated_v128_regs is not None
    ]
    mem_vals = [
        r.estimated_memory_mb
        for r in reports
        if r.estimated_memory_mb is not None
    ]
    waste_vals = [
        r.warp_tail_waste_pct
        for r in reports
        if r.warp_tail_waste_pct is not None
    ]

    return CostModelReport(
        kernel_name=kernel_name,
        target=target,
        device=device,
        wg_size=min(wg_vals) if wg_vals else None,
        local_mem_bytes=max(r.local_mem_bytes for r in reports),
        private_mem_bytes=max(r.private_mem_bytes for r in reports),
        estimated_registers_per_item=max(
            r.estimated_registers_per_item for r in reports
        ),
        estimated_wgs_per_sm=min(wgs_sm) if wgs_sm else None,
        estimated_occupancy_pct=min(occs) if occs else None,
        barrier_count=sum(r.barrier_count for r in reports),
        coalesced_global_reads=sum(r.coalesced_global_reads for r in reports),
        strided_global_reads=sum(r.strided_global_reads for r in reports),
        coalesced_global_writes=sum(r.coalesced_global_writes for r in reports),
        strided_global_writes=sum(r.strided_global_writes for r in reports),
        estimated_flops_per_wg=tot_flops,
        estimated_global_bytes_per_wg=tot_bytes,
        arithmetic_intensity=ai,
        score=min(r.score for r in reports),
        warnings=tuple(merged_warnings),
        buildable=True,
        error=None,
        estimated_v128_regs=max(v128_vals) if v128_vals else None,
        estimated_memory_mb=max(mem_vals) if mem_vals else None,
        vectorized_loops=sum(r.vectorized_loops for r in reports),
        unvectorized_reductions=sum(r.unvectorized_reductions for r in reports),
        warp_tail_waste_pct=max(waste_vals) if waste_vals else None,
    )


def analyze_schedule(
    schedule_or_compiled: Any,
    *,
    device: DeviceProfile | str | Any | None = None,
    shape_hints: Mapping[str, int] | None = None,
    max_memory_mb: float | None = None,
) -> CostModelReport:
    """Statically analyze a Loopty schedule or compiled kernel in < 1 ms.

    Parameters
    ----------
    schedule_or_compiled:
        A :class:`~loopty.schedule.Schedule`, :class:`~loopty.compiled.Compiled`,
        :class:`~loopty.compiled.AdaptiveCompiled`, multi-phase compiled runner,
        :class:`~loopty.launches.LaunchPlan`, or Loopy ``TranslationUnit``.
    device:
        Optional :class:`DeviceProfile`, preset name (``"generic_gpu"``,
        ``"hopper_gpu"``, ``"generic_cpu"``, ``"wasm_simd128"``,
        ``"wasm_relaxed_simd"``), or OpenCL Device/Queue/Context.
        Defaults to the compiled object's device when available, or
        ``"generic_gpu"`` for GPU targets / ``"generic_cpu"`` for C targets /
        ``"wasm_simd128"`` for Wasm targets.
    shape_hints:
        Optional mapping of symbolic dimension/parameter names to concrete
        integer sizes (e.g. ``{"n": 4096, "m": 64}``) used to resolve symbolic
        bounds, work-group sizes, Wasm memory footprints, and per-WG roofline
        estimates.
    max_memory_mb:
        Optional override for the Wasm linear-memory budget in MB (defaults to
        ``device.default_memory_budget_mb``, i.e. 128 MB for Cloudflare Workers).
    """
    from loopty.compiled import (
        AdaptiveCompiled,
        Compiled,
        PolymorphicCompiled,
        _choose_wg_tile,
    )
    from loopty.fast_math import math_policy_for
    from loopty.launches import LaunchPlan, _MultiPhaseCompiled
    from loopty.schedule import Schedule

    if isinstance(schedule_or_compiled, CostModelReport):
        return schedule_or_compiled

    if isinstance(schedule_or_compiled, PolymorphicCompiled):
        raise TypeError(
            "Cannot analyze an unspecialized PolymorphicCompiled directly; "
            "call compiled.specialize(...) first."
        )

    if isinstance(schedule_or_compiled, Compiled):
        dev = device if device is not None else schedule_or_compiled._device
        exactness = math_policy_for(
            schedule_or_compiled._term, target=schedule_or_compiled._target
        ).exactness
        return analyze_tunit(
            schedule_or_compiled._kernel,
            kernel_name=schedule_or_compiled._term.name,
            target=schedule_or_compiled._target,
            device=dev,
            shape_hints=shape_hints,
            exactness=exactness,
            max_memory_mb=max_memory_mb,
        )

    if isinstance(schedule_or_compiled, AdaptiveCompiled):
        dev = device if device is not None else schedule_or_compiled._device
        tile = _choose_wg_tile(
            schedule_or_compiled._device,
            None,
            None,
            prefer_inner=schedule_or_compiled._prefer_inner,
            target_wg=schedule_or_compiled._target_wg,
        )
        variant = schedule_or_compiled._get_variant(tile)
        return analyze_schedule(
            variant,
            device=dev,
            shape_hints=shape_hints,
            max_memory_mb=max_memory_mb,
        )

    if isinstance(schedule_or_compiled, _MultiPhaseCompiled):
        dev_in = device if device is not None else getattr(
            schedule_or_compiled._phases[0], "_device", None
        )
        profile = resolve_device_profile(dev_in, target=schedule_or_compiled._target)
        phase_reports = [
            analyze_schedule(
                p,
                device=profile,
                shape_hints=shape_hints,
                max_memory_mb=max_memory_mb,
            )
            for p in schedule_or_compiled._phases
        ]
        return _aggregate_phase_reports(
            schedule_or_compiled._term.name,
            schedule_or_compiled._target,
            profile,
            phase_reports,
        )

    if isinstance(schedule_or_compiled, LaunchPlan):
        sched = schedule_or_compiled._checked_schedule()
        profile = resolve_device_profile(device, target=sched.target)
        exactness = math_policy_for(sched).exactness
        return analyze_tunit(
            schedule_or_compiled._unit,
            kernel_name=sched.term.name,
            target=sched.target,
            device=profile,
            shape_hints=shape_hints,
            exactness=exactness,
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
        exactness = math_policy_for(schedule_or_compiled).exactness
        tunit = schedule_or_compiled.kernel
        if target == "opencl":
            from loopty.lower import lower_opencl_vector_axes

            tunit = lower_opencl_vector_axes(tunit)
        return analyze_tunit(
            tunit,
            kernel_name=schedule_or_compiled.term.name,
            target=target,
            device=profile,
            shape_hints=shape_hints,
            exactness=exactness,
            max_memory_mb=max_memory_mb,
        )

    # Duck-type a raw Loopy TranslationUnit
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
    """Rank candidate schedules by predicted throughput (highest score first).

    Unbuildable or failing schedules are never dropped and never raise; they
    are assigned ``buildable=False`` and ``score=-inf`` and placed last.
    """
    pairs: list[tuple[str, Any]] = []
    if isinstance(candidates, Mapping):
        for label, cand in candidates.items():
            pairs.append((str(label), cand))
    else:
        for idx, item in enumerate(candidates):
            if (
                isinstance(item, tuple)
                and len(item) == 2
                and isinstance(item[0], str)
            ):
                pairs.append((item[0], item[1]))
            else:
                pairs.append((f"candidate_{idx}", item))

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
            profile = resolve_device_profile(device, target=target)
            kname = getattr(getattr(cand, "term", None), "name", label)
            report = _unbuildable_report(
                kernel_name=kname,
                target=target,
                device=profile,
                reason=f"{type(exc).__name__}: {exc}",
            )
        evaluated.append((label, report))

    evaluated.sort(
        key=lambda item: (item[1].buildable, item[1].score),
        reverse=True,
    )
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
    """Assert that a schedule or :class:`CostModelReport` stays within perf budgets.

    Raises :class:`AssertionError` with a detailed diagnostic summary on any
    violation, and returns the :class:`CostModelReport` on success.
    """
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
    if max_local_bytes is not None and report.local_mem_bytes > max_local_bytes:
        failures.append(
            f"__local memory {report.local_mem_bytes} B exceeds budget "
            f"{max_local_bytes} B"
        )
    if max_private_bytes is not None and report.private_mem_bytes > max_private_bytes:
        failures.append(
            f"__private memory {report.private_mem_bytes} B exceeds budget "
            f"{max_private_bytes} B"
        )
    if min_occupancy_pct is not None:
        if report.estimated_occupancy_pct is None:
            failures.append(
                f"estimated occupancy is unknown (required >= "
                f"{min_occupancy_pct:.1f}%); "
                "pass shape_hints or a GPU DeviceProfile"
            )
        elif report.estimated_occupancy_pct < min_occupancy_pct:
            failures.append(
                f"estimated occupancy {report.estimated_occupancy_pct:.1f}% is below "
                f"budget {min_occupancy_pct:.1f}% "
                f"(wg_size={report.wg_size}, __local={report.local_mem_bytes} B, "
                f"est_regs={report.estimated_registers_per_item})"
            )
    if (
        max_strided_reads is not None
        and report.strided_global_reads > max_strided_reads
    ):
        failures.append(
            f"strided global reads {report.strided_global_reads} exceeds budget "
            f"{max_strided_reads}"
        )
    if (
        max_strided_writes is not None
        and report.strided_global_writes > max_strided_writes
    ):
        failures.append(
            f"strided global writes {report.strided_global_writes} exceeds budget "
            f"{max_strided_writes}"
        )
    if max_barriers is not None and report.barrier_count > max_barriers:
        failures.append(
            f"barrier count {report.barrier_count} exceeds budget {max_barriers}"
        )
    if max_v128_regs is not None:
        if report.estimated_v128_regs is None:
            failures.append(
                f"estimated v128 registers is unknown (budget <= {max_v128_regs}); "
                "pass a Wasm DeviceProfile (e.g. device='wasm_simd128')"
            )
        elif report.estimated_v128_regs > max_v128_regs:
            failures.append(
                f"estimated v128 registers {report.estimated_v128_regs} exceeds "
                f"budget {max_v128_regs}"
            )
    if max_memory_mb is not None:
        if report.estimated_memory_mb is None:
            failures.append(
                "estimated linear memory is unknown "
                f"(budget <= {max_memory_mb:.2f} MB); "
                "pass shape_hints to resolve symbolic array shapes"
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
            lines.append("Static diagnostics:")
            lines.extend(f"  - {w}" for w in report.warnings)
        raise AssertionError("\n".join(lines))

    return report


# }}}


# {{{ Automatic compile-time PerformanceWarning hook (called by compiled.py)


def emit_perf_warnings_for_kernel(
    t_unit: Any,
    *,
    target: str,
    device: Any = None,
    kernel_name: str | None = None,
    stacklevel: int = 3,
) -> CostModelReport | None:
    """Run fast static analysis once per compiled GPU core and warn on high cliffs.

    Called exclusively from compile-time core construction (never on hot launch
    paths). Respects ``LOOPTY_NO_PERF_WARNINGS=1`` and standard Python warning
    filters on :class:`PerformanceWarning`.
    """
    if _perf_warnings_disabled():
        return None
    if target not in ("opencl", "cuda"):
        return None
    try:
        profile = resolve_device_profile(device, target=target)
        if profile.kind != "gpu":
            return None
        report = analyze_tunit(
            t_unit,
            kernel_name=kernel_name,
            target=target,
            device=profile,
        )
    except Exception:  # noqa: BLE001
        return None

    high = report.high_warnings
    if not high:
        return report

    lines = [
        f"loopty static cost model detected {len(high)} high-severity "
        f"performance cliff(s) in {report.kernel_name!r} on {profile.name} "
        f"({report.summary_line()}):",
        *(f"  - {w}" for w in high),
        f"Suppress with {PERF_WARNINGS_ENV}=1 or "
        'warnings.filterwarnings("ignore", category=PerformanceWarning).',
    ]
    warnings.warn("\n".join(lines), PerformanceWarning, stacklevel=stacklevel)
    return report


# }}}
