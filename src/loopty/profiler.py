"""Self-calibrating empirical roofline profiler and compiler feedback ingestion.

Provides:
- :class:`CalibratedDevice` and :func:`calibrate_device`: runs fast (< 1 s)
  self-contained microbenchmarks on the active target (``"c"``, ``"opencl"``,
  ``"cuda"``, or ``"wasm"``) to measure real sustained DRAM/L2 STREAM bandwidth
  (GB/s), L1 bandwidth, FP32 SIMD/FMA compute ceiling (GFLOP/s), and launch/sync
  overhead (us), caching results in ``~/.cache/loopty/profiles/``.
- :class:`CompilerFeedback`, :func:`parse_ptxas_output`,
  :func:`parse_clang_rpass`, and :func:`inspect_compiler_feedback`: parses real
  backend diagnostics (``nvcc --ptxas-options=-v`` register/spill/smem counts,
  ``clang -Rpass=loop-vectorize`` host C vectorization reports, and
  ``clang --target=wasm32 -msimd128 -Rpass=loop-vectorize`` WebAssembly SIMD128
  vectorization reports).
- :class:`ProfileReport` and :func:`profile_kernel`: measures median/p10/p90
  wall time, achieved GB/s & GFLOP/s against the calibrated hardware ceilings,
  and optional dtype-width differential ablation to diagnose latency/barrier/
  issue-bound kernels vs bandwidth-bound and compute-bound kernels.

This module sits in core :mod:`loopty` with zero top-level imports of
``loopy``, ``islpy``, ``pyopencl``, or ``loopty.tools``.
"""

from __future__ import annotations

import ctypes
import dataclasses
import hashlib
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import tempfile
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "CalibratedDevice",
    "CompilerFeedback",
    "ProfileReport",
    "calibrate_device",
    "inspect_compiler_feedback",
    "parse_clang_rpass",
    "parse_ptxas_output",
    "profile_kernel",
]

_DEFAULT_PROFILE_DIR = Path.home() / ".cache" / "loopty" / "profiles"


# {{{ Device calibration


def _clean_float(val: float | None, *, digits: int = 3) -> float | None:
    if val is None:
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    return round(f, digits)


def _clean_int(val: int | float | None) -> int | None:
    if val is None:
        return None
    i = int(val)
    return i if i >= 0 else None


def _fmt_bytes(n: int) -> str:
    if n >= 1024 * 1024 and n % (1024 * 1024) == 0:
        return f"{n // (1024 * 1024)} MiB"
    if n >= 1024 and n % 1024 == 0:
        return f"{n // 1024} KiB"
    if n >= 1024 * 1024:
        return f"{n / (1024 * 1024):.1f} MiB"
    if n >= 1024:
        return f"{n / 1024:.1f} KiB"
    return f"{n} B"


def _sanitize_neutral_label(label: str) -> str:
    """Ensure a device label stays neutral (zero paths or whitespace control chars)."""
    cleaned = re.sub(r"[\r\n\t]+", " ", str(label)).strip()
    if not cleaned:
        return "unknown-device"
    return cleaned


@dataclass(frozen=True)
class CalibratedDevice:
    """Empirically measured hardware ceilings and topology for a target device.

    The core 8 fields are preserved for full backwards compatibility with cached
    profiles; extended optional fields carry multi-precision compute peaks,
    working-set cache hierarchy sweeps, pointer-chasing DRAM latency, H2D/D2H
    transfer bandwidths, hardware topology, and live-probe provenance.
    """

    target: str
    fingerprint: str
    device_label: str
    dram_bw_gbs: float
    l1_bw_gbs: float
    compute_gflops: float
    launch_overhead_us: float
    calibrated_at: float
    # Multi-precision compute peaks (GFLOP/s or GIOP/s)
    fp64_gflops: float | None = None
    fp32_gflops: float | None = None
    fp16_gflops: float | None = None
    int8_giops: float | None = None
    # Memory hierarchy & cache knees
    l2_bw_gbs: float | None = None
    local_mem_bw_gbs: float | None = None
    l1_size_bytes: int | None = None
    l2_size_bytes: int | None = None
    cache_sweep: list[dict[str, float]] = field(default_factory=list)
    # Latency & Host<->Device transfer
    dram_latency_ns: float | None = None
    h2d_bw_gbs: float | None = None
    d2h_bw_gbs: float | None = None
    # Hardware topology
    warp_size: int | None = None
    simd_width_bits: int | None = None
    max_work_group_size: int | None = None
    local_mem_bytes: int | None = None
    compute_units: int | None = None
    # Provenance of measured/queried/estimated probes
    probes_measured: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.fp32_gflops is None and self.compute_gflops > 0.0:
            object.__setattr__(self, "fp32_gflops", float(self.compute_gflops))
        elif self.fp32_gflops is not None and self.compute_gflops <= 0.0:
            object.__setattr__(self, "compute_gflops", float(self.fp32_gflops))
        if not isinstance(self.cache_sweep, list):
            object.__setattr__(
                self,
                "cache_sweep",
                [
                    {
                        "bytes": float(p["bytes"]),
                        "bw_gbs": float(p["bw_gbs"]),
                    }
                    for p in self.cache_sweep
                ],
            )
        if not isinstance(self.probes_measured, list):
            object.__setattr__(
                self,
                "probes_measured",
                [str(p) for p in self.probes_measured],
            )

    @property
    def ridge_point(self) -> float:
        """Arithmetic intensity ridge point (FLOP/byte) = compute / DRAM BW."""
        if self.dram_bw_gbs <= 0:
            return 0.0
        return self.compute_gflops / self.dram_bw_gbs

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a neutral RFC-8259 JSON-compatible dictionary."""
        fp32_val = (
            self.fp32_gflops
            if self.fp32_gflops is not None
            else (self.compute_gflops if self.compute_gflops > 0.0 else None)
        )
        sweep_clean = [
            {
                "bytes": float(pt["bytes"]),
                "bw_gbs": round(float(pt["bw_gbs"]), 3),
            }
            for pt in self.cache_sweep
            if math.isfinite(float(pt.get("bytes", 0.0)))
            and math.isfinite(float(pt.get("bw_gbs", 0.0)))
        ]
        return {
            "target": str(self.target),
            "fingerprint": str(self.fingerprint),
            "device_label": _sanitize_neutral_label(self.device_label)
            if self.device_label
            else "",
            "dram_bw_gbs": _clean_float(self.dram_bw_gbs) or 0.0,
            "l1_bw_gbs": _clean_float(self.l1_bw_gbs) or 0.0,
            "compute_gflops": _clean_float(self.compute_gflops) or 0.0,
            "launch_overhead_us": _clean_float(self.launch_overhead_us) or 0.0,
            "calibrated_at": float(self.calibrated_at)
            if math.isfinite(float(self.calibrated_at))
            else 0.0,
            "fp64_gflops": _clean_float(self.fp64_gflops),
            "fp32_gflops": _clean_float(fp32_val),
            "fp16_gflops": _clean_float(self.fp16_gflops),
            "int8_giops": _clean_float(self.int8_giops),
            "l2_bw_gbs": _clean_float(self.l2_bw_gbs),
            "local_mem_bw_gbs": _clean_float(self.local_mem_bw_gbs),
            "l1_size_bytes": _clean_int(self.l1_size_bytes),
            "l2_size_bytes": _clean_int(self.l2_size_bytes),
            "cache_sweep": sweep_clean,
            "dram_latency_ns": _clean_float(self.dram_latency_ns),
            "h2d_bw_gbs": _clean_float(self.h2d_bw_gbs),
            "d2h_bw_gbs": _clean_float(self.d2h_bw_gbs),
            "warp_size": _clean_int(self.warp_size),
            "simd_width_bits": _clean_int(self.simd_width_bits),
            "max_work_group_size": _clean_int(self.max_work_group_size),
            "local_mem_bytes": _clean_int(self.local_mem_bytes),
            "compute_units": _clean_int(self.compute_units),
            "probes_measured": [str(p) for p in self.probes_measured],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CalibratedDevice:
        """Deserialize from a dictionary (backwards-compatible with 8-field JSON)."""

        def _opt_float(key: str) -> float | None:
            raw = data.get(key)
            if raw is None:
                return None
            f = float(raw)
            return f if math.isfinite(f) else None

        def _opt_int(key: str) -> int | None:
            raw = data.get(key)
            if raw is None:
                return None
            return int(raw)

        raw_sweep = data.get("cache_sweep") or []
        sweep: list[dict[str, float]] = []
        for item in raw_sweep:
            if isinstance(item, Mapping) and "bytes" in item and "bw_gbs" in item:
                sweep.append(
                    {
                        "bytes": float(item["bytes"]),
                        "bw_gbs": float(item["bw_gbs"]),
                    }
                )
        raw_probes = data.get("probes_measured") or []
        probes = [str(p) for p in raw_probes]

        compute_gf = float(data["compute_gflops"])
        fp32_gf = _opt_float("fp32_gflops")
        if fp32_gf is None and compute_gf > 0.0:
            fp32_gf = compute_gf

        return cls(
            target=str(data["target"]),
            fingerprint=str(data["fingerprint"]),
            device_label=str(data["device_label"]),
            dram_bw_gbs=float(data["dram_bw_gbs"]),
            l1_bw_gbs=float(data["l1_bw_gbs"]),
            compute_gflops=compute_gf,
            launch_overhead_us=float(data["launch_overhead_us"]),
            calibrated_at=float(data.get("calibrated_at", 0.0)),
            fp64_gflops=_opt_float("fp64_gflops"),
            fp32_gflops=fp32_gf,
            fp16_gflops=_opt_float("fp16_gflops"),
            int8_giops=_opt_float("int8_giops"),
            l2_bw_gbs=_opt_float("l2_bw_gbs"),
            local_mem_bw_gbs=_opt_float("local_mem_bw_gbs"),
            l1_size_bytes=_opt_int("l1_size_bytes"),
            l2_size_bytes=_opt_int("l2_size_bytes"),
            cache_sweep=sweep,
            dram_latency_ns=_opt_float("dram_latency_ns"),
            h2d_bw_gbs=_opt_float("h2d_bw_gbs"),
            d2h_bw_gbs=_opt_float("d2h_bw_gbs"),
            warp_size=_opt_int("warp_size"),
            simd_width_bits=_opt_int("simd_width_bits"),
            max_work_group_size=_opt_int("max_work_group_size"),
            local_mem_bytes=_opt_int("local_mem_bytes"),
            compute_units=_opt_int("compute_units"),
            probes_measured=probes,
        )

    def save(self, path: Path | str) -> Path:
        """Persist this profile as neutral RFC-8259 JSON to ``path``."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n"
        out.write_text(payload, encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: Path | str) -> CalibratedDevice:
        """Load a :class:`CalibratedDevice` from a JSON file."""
        src = Path(path)
        data = json.loads(src.read_text(encoding="utf-8"))
        if not isinstance(data, Mapping):
            raise ValueError(f"expected JSON object in {src.name}")
        return cls.from_dict(data)

    def to_hardware_profile(self, *, target: str | None = None) -> Any:
        """Build a :class:`~loopty.roofline.HardwareProfile` directly from measured
        multi-precision peaks, memory hierarchy bandwidths, DRAM latency, warp/SIMD
        topology, and launch overhead without clobbering measured ceilings with
        vendor presets.
        """
        from loopty.roofline import HARDWARE_PROFILES, HardwareProfile

        raw_target = str(target or self.target or "c").strip().lower()
        label = str(self.device_label or "").strip()
        label_low = label.lower()

        # Infer broad device kind solely for neutral fallback defaults on unmeasured
        # fields — never used to override any measured value.
        if raw_target.startswith("wasm"):
            if "relaxed" in raw_target or "relaxed" in label_low:
                base = HARDWARE_PROFILES["wasm_relaxed_simd"]
            else:
                base = HARDWARE_PROFILES["wasm_simd128"]
        elif raw_target in ("c", "cpu", "host") or (
            raw_target == "opencl"
            and ("cpu" in label_low or "fallback" in label_low)
        ):
            base = HARDWARE_PROFILES[
                "avx512_cpu" if "avx512" in label_low else "cpu"
            ]
        elif raw_target == "cuda" or raw_target.startswith("cuda:"):
            if any(
                tok in raw_target or tok in label_low
                for tok in ("sm_90", "sm_100", "hopper", "h100")
            ):
                base = HARDWARE_PROFILES["hopper_gpu"]
            else:
                base = HARDWARE_PROFILES["generic_gpu"]
        else:
            base = HARDWARE_PROFILES["generic_gpu"]

        kind = base.kind

        # Topology: measured/queried values take strict precedence.
        if self.compute_units is not None and self.compute_units > 0:
            num_sms = int(self.compute_units)
        else:
            num_sms = base.num_sms
            m_cu = re.search(r"-(\d+)cu\b", label_low)
            m_threads = re.search(r"-(\d+)t(?:-|\b)", label_low)
            if m_cu is not None:
                num_sms = max(1, int(m_cu.group(1)))
            elif m_threads is not None and kind == "cpu":
                num_sms = max(1, int(m_threads.group(1)))

        if self.simd_width_bits is not None and self.simd_width_bits > 0:
            native_simd_bits = int(self.simd_width_bits)
        elif kind == "cpu":
            if "avx512" in label_low:
                native_simd_bits = 512
            elif "avx2" in label_low:
                native_simd_bits = 256
            elif "neon" in label_low or "sve" in label_low:
                native_simd_bits = 128
            else:
                native_simd_bits = base.native_simd_bits
        else:
            native_simd_bits = base.native_simd_bits

        if kind == "cpu":
            vector_load_max_bytes = max(16, native_simd_bits // 8)
        else:
            vector_load_max_bytes = base.vector_load_max_bytes

        if self.warp_size is not None and self.warp_size > 0:
            warp_size = int(self.warp_size)
        elif kind == "cpu":
            warp_size = max(1, native_simd_bits // 32)
        else:
            warp_size = base.warp_size

        if (
            self.max_work_group_size is not None
            and self.max_work_group_size > 0
            and warp_size > 0
        ):
            max_warps_per_sm = max(1, int(self.max_work_group_size) // warp_size)
        else:
            max_warps_per_sm = base.max_warps_per_sm

        local_mem_bytes = (
            int(self.local_mem_bytes)
            if self.local_mem_bytes is not None and self.local_mem_bytes > 0
            else base.local_mem_bytes
        )

        # Memory & latency ceilings: measured values directly populated.
        peak_bw_gb_s = (
            float(self.dram_bw_gbs) if self.dram_bw_gbs > 0.0 else base.peak_bw_gb_s
        )
        l1_bw_gb_s: float | None = (
            float(self.l1_bw_gbs) if self.l1_bw_gbs > 0.0 else base.l1_bw_gb_s
        )
        dram_latency_ns = (
            float(self.dram_latency_ns)
            if self.dram_latency_ns is not None and self.dram_latency_ns > 0.0
            else base.dram_latency_ns
        )
        launch_latency_us = max(0.0, float(self.launch_overhead_us))

        # Multi-precision compute ceilings: NEVER clobber measured ratios with presets!
        fp32_peak = (
            float(self.fp32_gflops)
            if self.fp32_gflops is not None and self.fp32_gflops > 0.0
            else (
                float(self.compute_gflops)
                if self.compute_gflops > 0.0
                else base.simd_fp32_gflops
            )
        )
        scale = (
            fp32_peak / base.simd_fp32_gflops
            if base.simd_fp32_gflops > 0.0
            else 1.0
        )

        simd_fp32_gflops = fp32_peak
        if kind == "gpu":
            scalar_fp32_gflops = fp32_peak
        else:
            lanes = max(1, native_simd_bits // 32)
            scalar_fp32_gflops = fp32_peak / lanes

        if self.fp64_gflops is not None:
            scalar_fp64_gflops = max(0.0, float(self.fp64_gflops))
        else:
            scalar_fp64_gflops = base.scalar_fp64_gflops * scale

        if self.fp16_gflops is not None:
            tensor_fp16_gflops = max(0.0, float(self.fp16_gflops))
            supports_tensor_core = bool(
                kind == "gpu"
                and tensor_fp16_gflops > 0.0
                and tensor_fp16_gflops > fp32_peak * 2.5
            )
        else:
            tensor_fp16_gflops = (
                base.tensor_fp16_gflops * scale if base.supports_tensor_core else 0.0
            )
            supports_tensor_core = bool(base.supports_tensor_core)

        if self.int8_giops is not None:
            int8_val = max(0.0, float(self.int8_giops))
            dp4a_gops = int8_val
            int8_dot_gops = int8_val
            supports_dp4a = int8_val > 0.0
        else:
            dp4a_gops = base.dp4a_gops * scale
            int8_dot_gops = base.int8_dot_gops * scale
            supports_dp4a = bool(base.supports_dp4a)

        kwargs: dict[str, Any] = {
            "name": label or base.name,
            "kind": kind,
            "cost_model_device": base.cost_model_device,
            "num_sms": num_sms,
            "warp_size": warp_size,
            "max_warps_per_sm": max_warps_per_sm,
            "peak_bw_gb_s": peak_bw_gb_s,
            "dram_latency_ns": dram_latency_ns,
            "cache_line_bytes": base.cache_line_bytes,
            "vector_load_max_bytes": vector_load_max_bytes,
            "barrier_latency_us": base.barrier_latency_us,
            "launch_latency_us": launch_latency_us,
            "scalar_fp64_gflops": scalar_fp64_gflops,
            "scalar_fp32_gflops": scalar_fp32_gflops,
            "simd_fp32_gflops": simd_fp32_gflops,
            "tensor_fp16_gflops": tensor_fp16_gflops,
            "dp4a_gops": dp4a_gops,
            "int8_dot_gops": int8_dot_gops,
            "local_mem_bytes": local_mem_bytes,
            "supports_tensor_core": supports_tensor_core,
            "supports_dp4a": supports_dp4a,
            "native_simd_bits": native_simd_bits,
            "l1_bw_gb_s": l1_bw_gb_s,
        }

        # Forward extended optional fields if HardwareProfile supports them.
        hw_fields = {f.name for f in dataclasses.fields(HardwareProfile)}
        optional_forwards = {
            "l2_bw_gb_s": self.l2_bw_gbs,
            "local_mem_bw_gb_s": self.local_mem_bw_gbs,
            "l1_size_bytes": self.l1_size_bytes,
            "l2_size_bytes": self.l2_size_bytes,
            "h2d_bw_gb_s": self.h2d_bw_gbs,
            "d2h_bw_gb_s": self.d2h_bw_gbs,
            "fp16_gflops": self.fp16_gflops,
            "max_work_group_size": self.max_work_group_size,
        }
        for fname, fval in optional_forwards.items():
            if fname in hw_fields and fval is not None:
                kwargs[fname] = fval

        return HardwareProfile(**kwargs)

    def summary(self) -> str:
        """Render a crisp Markdown hardware roofline card of calibrated ceilings."""
        fp32_val = (
            self.fp32_gflops
            if self.fp32_gflops is not None
            else self.compute_gflops
        )
        lines = [
            f"### Calibrated Device (`{self.device_label}` / `{self.target}`)",
            "",
            "| Metric | Measured Value |",
            "| --- | ---: |",
            f"| DRAM/L2 STREAM Bandwidth | {self.dram_bw_gbs:.2f} GB/s |",
        ]
        if self.l2_bw_gbs is not None:
            l2_sz = (
                f" ({_fmt_bytes(self.l2_size_bytes)})"
                if self.l2_size_bytes
                else ""
            )
            lines.append(
                f"| L2 Cache Bandwidth{l2_sz} | {self.l2_bw_gbs:.2f} GB/s |"
            )
        l1_sz = (
            f" ({_fmt_bytes(self.l1_size_bytes)})"
            if self.l1_size_bytes
            else ""
        )
        lines.append(f"| L1 Cache Bandwidth{l1_sz} | {self.l1_bw_gbs:.2f} GB/s |")
        if self.local_mem_bw_gbs is not None:
            lines.append(
                f"| Local/Shared Mem Bandwidth | {self.local_mem_bw_gbs:.2f} GB/s |"
            )
        if self.h2d_bw_gbs is not None or self.d2h_bw_gbs is not None:
            h2d_s = (
                f"{self.h2d_bw_gbs:.2f}" if self.h2d_bw_gbs is not None else "n/a"
            )
            d2h_s = (
                f"{self.d2h_bw_gbs:.2f}" if self.d2h_bw_gbs is not None else "n/a"
            )
            lines.append(f"| Host <-> Device (H2D / D2H) | {h2d_s} / {d2h_s} GB/s |")
        if self.fp64_gflops is not None:
            ratio = ""
            if fp32_val > 0.0 and self.fp64_gflops > 0.0:
                inv = fp32_val / self.fp64_gflops
                if inv >= 1.2:
                    ratio = f" (1/{inv:.1f}x FP32)"
                else:
                    ratio = f" ({self.fp64_gflops / fp32_val:.2f}x FP32)"
            lines.append(
                f"| FP64 Compute Ceiling | {self.fp64_gflops:.2f} GFLOP/s{ratio} |"
            )
        lines.append(f"| FP32 Compute Ceiling | {fp32_val:.2f} GFLOP/s |")
        if self.fp16_gflops is not None:
            lines.append(
                f"| FP16 Compute Ceiling | {self.fp16_gflops:.2f} GFLOP/s |"
            )
        if self.int8_giops is not None:
            lines.append(
                f"| INT8 Dot-Product Ceiling | {self.int8_giops:.2f} GIOP/s |"
            )
        lines.append(f"| Ridge Point | {self.ridge_point:.2f} FLOP/B |")
        if self.dram_latency_ns is not None:
            bdp_kib = (self.dram_bw_gbs * self.dram_latency_ns) / 1024.0
            lines.append(
                f"| DRAM Latency (Pointer-Chase) | "
                f"{self.dram_latency_ns:.1f} ns (BDP {bdp_kib:.1f} KiB) |"
            )
        lines.append(f"| Launch/Sync Overhead | {self.launch_overhead_us:.2f} us |")

        topo_parts: list[str] = []
        if self.compute_units is not None:
            topo_parts.append(f"{self.compute_units} CU/threads")
        if self.warp_size is not None:
            topo_parts.append(f"warp/lanes={self.warp_size}")
        if self.simd_width_bits is not None:
            topo_parts.append(f"SIMD={self.simd_width_bits}-bit")
        if self.max_work_group_size is not None:
            topo_parts.append(f"max_wg={self.max_work_group_size}")
        if self.local_mem_bytes is not None:
            topo_parts.append(f"local_mem={_fmt_bytes(self.local_mem_bytes)}")
        if topo_parts:
            lines.append(f"| Hardware Topology | {', '.join(topo_parts)} |")

        if self.cache_sweep:
            ws_min = _fmt_bytes(int(self.cache_sweep[0]["bytes"]))
            ws_max = _fmt_bytes(int(self.cache_sweep[-1]["bytes"]))
            lines.append(
                f"| Working-Set Sweep | {len(self.cache_sweep)} pts "
                f"({ws_min} .. {ws_max}) |"
            )
        if self.probes_measured:
            lines.append(f"| Probes Measured | `{', '.join(self.probes_measured)}` |")
        return "\n".join(lines)


@dataclass
class _CalibrationMeasurement:
    """Internal container for standard and full multi-probe calibration outputs."""

    dram_bw_gbs: float
    l1_bw_gbs: float
    compute_gflops: float
    launch_overhead_us: float
    fp64_gflops: float | None = None
    fp32_gflops: float | None = None
    fp16_gflops: float | None = None
    int8_giops: float | None = None
    l2_bw_gbs: float | None = None
    local_mem_bw_gbs: float | None = None
    l1_size_bytes: int | None = None
    l2_size_bytes: int | None = None
    cache_sweep: list[dict[str, float]] = field(default_factory=list)
    dram_latency_ns: float | None = None
    h2d_bw_gbs: float | None = None
    d2h_bw_gbs: float | None = None
    warp_size: int | None = None
    simd_width_bits: int | None = None
    max_work_group_size: int | None = None
    local_mem_bytes: int | None = None
    compute_units: int | None = None
    probes_measured: list[str] = field(default_factory=list)


def _detect_cache_hierarchy(
    sweep: list[dict[str, float]],
) -> tuple[float, float | None, float, int | None, int | None]:
    """Infer ``(l1_bw, l2_bw, dram_bw, l1_size, l2_size)`` from a working-set sweep."""
    if not sweep:
        return 0.0, None, 0.0, None, None
    pts = sorted(sweep, key=lambda p: float(p["bytes"]))
    l1_zone = [p for p in pts if p["bytes"] <= 32_768] or pts[:2]
    l1_bw = max(float(p["bw_gbs"]) for p in l1_zone)
    peak_idx = 0
    for idx, p in enumerate(pts):
        if p["bytes"] <= 32_768 and float(p["bw_gbs"]) >= l1_bw * 0.999:
            peak_idx = idx
            break

    # Detect L1 knee: first substantial drop (< 72% of L1 peak) up to 256 KiB.
    l1_size: int | None = None
    for idx in range(peak_idx + 1, len(pts)):
        ws = int(pts[idx]["bytes"])
        if ws > 262_144:
            break
        if float(pts[idx]["bw_gbs"]) < 0.72 * l1_bw:
            l1_size = int(pts[idx - 1]["bytes"])
            break
    if l1_size is None:
        # Fall back to steepest drop within [16 KiB, 256 KiB], else 32 KiB.
        best_ratio = 1.0
        best_ws = 32_768
        for idx in range(1, len(pts)):
            prev_ws = int(pts[idx - 1]["bytes"])
            if 16_384 <= prev_ws <= 262_144:
                cur_bw = max(float(pts[idx]["bw_gbs"]), 1e-6)
                ratio = float(pts[idx - 1]["bw_gbs"]) / cur_bw
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_ws = prev_ws
        l1_size = best_ws

    # Detect L2 plateau and knee above L1 size up to 16 MiB.
    after_l1 = [p for p in pts if l1_size < p["bytes"] <= 16_777_216]
    l2_bw: float | None = None
    l2_size: int | None = None
    if after_l1:
        l2_head = [
            p for p in after_l1 if p["bytes"] <= max(524_288, l1_size * 8)
        ] or after_l1[:3]
        l2_peak = max(float(p["bw_gbs"]) for p in l2_head)
        l2_size = int(l2_head[-1]["bytes"])
        for idx, p in enumerate(after_l1):
            if float(p["bw_gbs"]) < 0.70 * l2_peak and idx > 0:
                l2_size = int(after_l1[idx - 1]["bytes"])
                break
            l2_size = int(p["bytes"])
        l2_band = [float(p["bw_gbs"]) for p in after_l1 if p["bytes"] <= l2_size]
        l2_bw = float(statistics.median(l2_band)) if l2_band else l2_peak

    tail = [float(p["bw_gbs"]) for p in pts if p["bytes"] >= 16_777_216]
    if not tail:
        tail = [float(p["bw_gbs"]) for p in pts[-2:]]
    dram_bw = float(min(tail))
    return l1_bw, l2_bw, dram_bw, l1_size, l2_size


def _build_ptr_chase_cycle(
    n_lines: int, *, stride_u32: int = 16, seed: int = 0x5A17C0DE
) -> np.ndarray:
    """Build a single random Hamiltonian cycle over ``n_lines`` cache lines.

    Defeats hardware stride/spatial/next-line prefetchers for true DRAM latency
    measurement across C, OpenCL, CUDA, and WebAssembly targets.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_lines).astype(np.uint32)
    buf = np.zeros(n_lines * stride_u32, dtype=np.uint32)
    src_idx = order * np.uint32(stride_u32)
    dst_idx = np.roll(order, -1) * np.uint32(stride_u32)
    buf[src_idx] = dst_idx
    return buf


def _cpu_topology() -> tuple[int, int, int]:
    """Query neutral host CPU ``(compute_units, simd_width_bits, warp_size)``."""
    cores = os.cpu_count() or 1
    simd_bits = 128
    arch = (platform.machine() or "").lower()
    cpuinfo = Path("/proc/cpuinfo")
    flags: set[str] = set()
    if cpuinfo.is_file():
        try:
            for line in cpuinfo.read_text(errors="ignore").splitlines():
                if line.startswith("flags") or line.startswith("Features"):
                    flags = set(line.split(":", 1)[1].split())
                    break
        except OSError:
            pass
    if "avx512f" in flags:
        simd_bits = 512
    elif "avx2" in flags or "avx" in flags:
        simd_bits = 256
    elif "sve" in flags or "sve2" in flags:
        sve_vl = Path("/proc/sys/abi/sve_default_vector_length")
        try:
            vl_bytes = int(sve_vl.read_text().strip())
            simd_bits = max(128, vl_bytes * 8)
        except (OSError, ValueError):
            simd_bits = 128
    elif "neon" in flags or "asimd" in flags or "sse2" in flags:
        simd_bits = 128
    elif arch in ("arm64", "aarch64", "x86_64", "amd64", "riscv64"):
        simd_bits = 128
    warp_size = max(1, simd_bits // 32)
    return cores, simd_bits, warp_size


def _is_wasm_target(target: str) -> bool:
    t = target.strip().lower()
    return (
        t in ("wasm", "wasm32", "wasm_simd128", "wasm_relaxed", "wasm_relaxed_simd")
        or t.startswith("wasm:")
    )


def _is_wasm_relaxed(target: str) -> bool:
    return "relaxed" in target.strip().lower()


def _normalize_target(target: str) -> str:
    t = target.strip().lower()
    if t == "cuda" or t.startswith("cuda:"):
        return "cuda"
    if _is_wasm_target(t):
        return "wasm"
    return target


def _cpu_fingerprint() -> tuple[str, str]:
    arch = platform.machine() or "unknown"
    cores = os.cpu_count() or 1
    flags_sig = ""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        try:
            for line in cpuinfo.read_text(errors="ignore").splitlines():
                if line.startswith("flags") or line.startswith("Features"):
                    parts = sorted(set(line.split(":", 1)[1].split()))
                    wanted = [
                        f
                        for f in parts
                        if f in ("avx2", "fma", "avx512f", "avx512dq", "neon", "sve")
                    ]
                    flags_sig = ",".join(wanted)
                    break
        except OSError:
            pass
    raw = f"c|{arch}|{cores}|{flags_sig}"
    digest = hashlib.sha256(raw.encode()).hexdigest()[:16]
    isa = f"-{flags_sig}" if flags_sig else ""
    label = f"host-c-{arch}-{cores}t{isa}"
    return digest, label


def _opencl_fingerprint(device: Any) -> tuple[str, str, Any]:
    try:
        import pyopencl as cl
    except ImportError:
        fp, label = _cpu_fingerprint()
        return fp, f"opencl-fallback-{label}", None

    queue = None
    dev = None
    if device is not None:
        if hasattr(device, "device"):
            queue = device
            dev = device.device
        elif hasattr(device, "devices") and device.devices:
            dev = device.devices[0]
            queue = cl.CommandQueue(device)
        elif hasattr(device, "max_compute_units"):
            dev = device
            queue = cl.CommandQueue(cl.Context([dev]))
    if dev is None:
        try:
            plats = cl.get_platforms()
            devs = [d for p in plats for d in p.get_devices()]
            if devs:
                gpus = [d for d in devs if d.type & cl.device_type.GPU]
                dev = gpus[0] if gpus else devs[0]
                queue = cl.CommandQueue(cl.Context([dev]))
        except Exception:  # noqa: BLE001
            dev = None
            queue = None

    if dev is None:
        fp, label = _cpu_fingerprint()
        return fp, f"opencl-fallback-{label}", None

    kind = "gpu" if (dev.type & cl.device_type.GPU) else "cpu"
    cus = int(getattr(dev, "max_compute_units", 1))
    clk = int(getattr(dev, "max_clock_frequency", 0))
    gmem = int(getattr(dev, "global_mem_size", 0))
    raw = f"opencl|{kind}|{cus}|{clk}|{gmem}"
    digest = hashlib.sha256(raw.encode()).hexdigest()[:16]
    return digest, f"opencl-{kind}-{cus}cu", queue


def _cuda_fingerprint(target: str) -> tuple[str, str]:
    from loopty.lower import cuda_arch_of

    arch = cuda_arch_of(target)
    raw = f"cuda|{arch}"
    digest = hashlib.sha256(raw.encode()).hexdigest()[:16]
    return digest, f"cuda-{arch}"


def _wasm_fingerprint(target: str) -> tuple[str, str, Any, str | None]:
    from loopty.wasm import detect_wasm_runtime, detect_wasm_toolchain

    relaxed = _is_wasm_relaxed(target)
    mode = "relaxed-simd" if relaxed else "simd128"
    tc = detect_wasm_toolchain()
    rt = detect_wasm_runtime()
    arch = platform.machine() or "unknown"
    if tc is not None and rt is not None:
        raw = f"wasm|{mode}|{tc.kind}|{rt}|{arch}"
        label = f"wasm-{mode}-{rt}"
    else:
        raw = f"wasm|{mode}|preset"
        label = f"wasm-{mode}-preset"
    digest = hashlib.sha256(raw.encode()).hexdigest()[:16]
    return digest, label, tc, rt


_WASM_MICROBENCH_SRC = r"""
typedef signed char int8_t;
typedef int int32_t;
typedef unsigned int uint32_t;

__attribute__((visibility("default")))
void bench_stream_triad(float *__restrict__ c, const float *__restrict__ a,
                        const float *__restrict__ b, float s, int32_t n,
                        int32_t reps) {
    for (int32_t r = 0; r < reps; ++r) {
        const float sr = s + (float)(r & 3) * 1e-6f;
        for (int32_t i = 0; i < n; ++i) {
            c[i] = a[i] + sr * b[i];
        }
    }
}

__attribute__((visibility("default")))
void bench_l1_copy(float *__restrict__ dst, const float *__restrict__ src,
                   int32_t n, int32_t reps) {
    for (int32_t r = 0; r < reps; ++r) {
        const float bias = 1.0f + (float)(r & 3) * 1e-6f;
        for (int32_t i = 0; i < n; ++i) {
            dst[i] = src[i] + bias;
        }
    }
}

__attribute__((visibility("default")))
float bench_fma(int32_t iters) {
    float a[16];
    float b[16];
    for (int32_t j = 0; j < 16; ++j) {
        a[j] = 1.0001f + (float)j * 0.0001f;
        b[j] = 0.9999f - (float)j * 0.0001f;
    }
    const float k = 0.999999f;
    for (int32_t i = 0; i < iters; ++i) {
        for (int32_t j = 0; j < 16; ++j) {
            a[j] = a[j] * k + b[j];
        }
    }
    float acc = 0.0f;
    for (int32_t j = 0; j < 16; ++j) {
        acc += a[j];
    }
    return acc;
}

__attribute__((visibility("default")))
double bench_fma_fp64(int32_t iters) {
    double a[8];
    double b[8];
    for (int32_t j = 0; j < 8; ++j) {
        a[j] = 1.0001 + (double)j * 0.0001;
        b[j] = 0.9999 - (double)j * 0.0001;
    }
    const double k = 0.999999;
    for (int32_t i = 0; i < iters; ++i) {
        for (int32_t j = 0; j < 8; ++j) {
            a[j] = a[j] * k + b[j];
        }
    }
    double acc = 0.0;
    for (int32_t j = 0; j < 8; ++j) {
        acc += a[j];
    }
    return acc;
}

__attribute__((visibility("default")))
int32_t bench_int8_dot(const int8_t *__restrict__ a,
                       const int8_t *__restrict__ b,
                       int32_t n, int32_t reps) {
    int32_t total = 0;
    for (int32_t r = 0; r < reps; ++r) {
        const int8_t *ar = a + ((r & 7) << 4);
        int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (int32_t i = 0; i + 3 < n; i += 4) {
            s0 += (int32_t)ar[i] * (int32_t)b[i];
            s1 += (int32_t)ar[i + 1] * (int32_t)b[i + 1];
            s2 += (int32_t)ar[i + 2] * (int32_t)b[i + 2];
            s3 += (int32_t)ar[i + 3] * (int32_t)b[i + 3];
        }
        total += s0 + s1 + s2 + s3;
    }
    return total;
}

__attribute__((visibility("default")))
uint32_t bench_ptr_chase(const uint32_t *__restrict__ next, int32_t steps) {
    uint32_t idx = 0;
    for (int32_t i = 0; i < steps; ++i) {
        idx = next[idx];
    }
    return idx;
}

__attribute__((visibility("default")))
void bench_noop(void) {}
"""

_WASM_CAL_JS_SCRIPT = r"""
const fs = require("fs");
const wasmBytes = fs.readFileSync(process.argv[2]);
const suite = process.argv[3] || "standard";

(async () => {
  const { instance } = await WebAssembly.instantiate(wasmBytes, {});
  const ex = instance.exports;
  const mem = ex.memory;
  const heapBase = ex.__heap_base ? Number(ex.__heap_base.value) : 65536;
  const align16 = (x) => (x + 15) & ~15;

  const isFull = suite === "full";
  const nStream = isFull ? 2097152 : 524288;
  const bytesStream = nStream * 4;
  const ptrA = align16(heapBase);
  const ptrB = align16(ptrA + bytesStream);
  const ptrC = align16(ptrB + bytesStream);
  const ptrI8A = align16(ptrC + bytesStream);
  const ptrI8B = align16(ptrI8A + 8192);
  const chaseLines = 65536;
  const chaseStride = 16;
  const chaseBytes = isFull ? chaseLines * chaseStride * 4 : 0;
  const ptrChase = align16(ptrI8B + 8192);
  const endPtr = align16(ptrChase + chaseBytes + 64);

  const curBytes = mem.buffer.byteLength;
  if (endPtr > curBytes) {
    mem.grow(Math.ceil((endPtr - curBytes) / 65536));
  }
  const f32 = new Float32Array(mem.buffer);
  const offA = ptrA >> 2;
  const offB = ptrB >> 2;
  f32.fill(1.0, offA, offA + nStream);
  f32.fill(2.0, offB, offB + nStream);

  const probes = ["dram_bw_gbs", "l1_bw_gbs", "fp32_gflops", "launch_overhead_us"];

  // 1. STREAM Triad
  const triadN = 524288;
  ex.bench_stream_triad(ptrC, ptrA, ptrB, 1.5, triadN, 1);
  const repsS = 6;
  let t0 = process.hrtime.bigint();
  ex.bench_stream_triad(ptrC, ptrA, ptrB, 1.5, triadN, repsS);
  const dtS = Math.max(Number(process.hrtime.bigint() - t0) / 1e9, 1e-9);
  const dramBw = (repsS * triadN * 3 * 4) / (dtS * 1e9);

  // 2. L1 copy (4096 floats = 16 KB each = 32 KB total)
  const nL1 = 4096;
  ex.bench_l1_copy(ptrC, ptrA, nL1, 10);
  const repsL1 = 3000;
  t0 = process.hrtime.bigint();
  ex.bench_l1_copy(ptrC, ptrA, nL1, repsL1);
  const dtL1 = Math.max(Number(process.hrtime.bigint() - t0) / 1e9, 1e-9);
  const l1Bw = (repsL1 * nL1 * 2 * 4) / (dtL1 * 1e9);

  // 3. FP32 SIMD FMA compute ceiling (16 FMAs = 32 FLOPs per iter)
  ex.bench_fma(10000);
  const itersFma = 1000000;
  t0 = process.hrtime.bigint();
  const sink = ex.bench_fma(itersFma);
  const dtFma = Math.max(Number(process.hrtime.bigint() - t0) / 1e9, 1e-9);
  const computeGf = (itersFma * 32.0) / (dtFma * 1e9);

  // 4. Wasm call / trampoline overhead
  const nCalls = 5000;
  for (let i = 0; i < 100; i++) ex.bench_noop();
  t0 = process.hrtime.bigint();
  for (let i = 0; i < nCalls; i++) ex.bench_noop();
  const launchUs = Number(process.hrtime.bigint() - t0) / 1e3 / nCalls;

  let fp64Gf = null;
  let int8Giops = null;
  let dramLatNs = null;
  const cacheSweep = [];

  if (isFull) {
    // Working-set sweep (4 KiB .. 16 MiB powers of 2)
    for (let ws = 4096; ws <= 16777216; ws *= 2) {
      const n = ws >> 3; // 2 float arrays = 8 bytes/elem
      if (n > nStream) break;
      const reps = Math.max(2, Math.min(4000, Math.floor(16777216 / ws)));
      ex.bench_l1_copy(ptrC, ptrA, n, 1);
      t0 = process.hrtime.bigint();
      ex.bench_l1_copy(ptrC, ptrA, n, reps);
      const dt = Math.max(Number(process.hrtime.bigint() - t0) / 1e9, 1e-9);
      const bw = (reps * n * 8.0) / (dt * 1e9);
      cacheSweep.push({ bytes: ws, bw_gbs: bw });
    }
    if (cacheSweep.length > 0) probes.push("cache_sweep");

    if (typeof ex.bench_fma_fp64 === "function") {
      ex.bench_fma_fp64(10000);
      const iters64 = 1000000;
      t0 = process.hrtime.bigint();
      ex.bench_fma_fp64(iters64);
      const dt64 = Math.max(Number(process.hrtime.bigint() - t0) / 1e9, 1e-9);
      fp64Gf = (iters64 * 16.0) / (dt64 * 1e9);
      probes.push("fp64_gflops");
    }

    if (typeof ex.bench_int8_dot === "function") {
      const i8 = new Int8Array(mem.buffer);
      i8.fill(1, ptrI8A, ptrI8A + 4224);
      i8.fill(2, ptrI8B, ptrI8B + 4096);
      ex.bench_int8_dot(ptrI8A, ptrI8B, 4096, 10);
      const repsI8 = 4000;
      t0 = process.hrtime.bigint();
      ex.bench_int8_dot(ptrI8A, ptrI8B, 4096, repsI8);
      const dtI8 = Math.max(Number(process.hrtime.bigint() - t0) / 1e9, 1e-9);
      int8Giops = (repsI8 * 4096 * 2.0) / (dtI8 * 1e9);
      probes.push("int8_giops");
    }

    if (typeof ex.bench_ptr_chase === "function") {
      const u32 = new Uint32Array(mem.buffer, ptrChase, chaseLines * chaseStride);
      const order = new Uint32Array(chaseLines);
      for (let i = 0; i < chaseLines; i++) order[i] = i;
      let s = 0x5a17c0de >>> 0;
      for (let i = chaseLines - 1; i > 0; i--) {
        s ^= s << 13; s >>>= 0;
        s ^= s >>> 17; s >>>= 0;
        s ^= s << 5; s >>>= 0;
        const j = s % (i + 1);
        const tmp = order[i]; order[i] = order[j]; order[j] = tmp;
      }
      for (let i = 0; i < chaseLines - 1; i++) {
        u32[order[i] * chaseStride] = order[i + 1] * chaseStride;
      }
      u32[order[chaseLines - 1] * chaseStride] = order[0] * chaseStride;
      ex.bench_ptr_chase(ptrChase, 1000);
      const steps = 400000;
      t0 = process.hrtime.bigint();
      ex.bench_ptr_chase(ptrChase, steps);
      const dtChase = Math.max(Number(process.hrtime.bigint() - t0) / 1e9, 1e-9);
      dramLatNs = (dtChase * 1e9) / steps;
      probes.push("dram_latency_ns");
    }
  }

  process.stdout.write(
    JSON.stringify({
      dram_bw_gbs: dramBw,
      l1_bw_gbs: l1Bw,
      compute_gflops: computeGf,
      launch_overhead_us: launchUs,
      fp64_gflops: fp64Gf,
      int8_giops: int8Giops,
      dram_latency_ns: dramLatNs,
      cache_sweep: cacheSweep,
      probes_measured: probes,
      sink: Number(sink),
    })
  );
})().catch((err) => {
  process.stderr.write(String((err && err.stack) || err) + "\n");
  process.exit(1);
});
"""


def _wasm_preset(relaxed_simd: bool) -> _CalibrationMeasurement:
    """Conservative offline Wasm SIMD128 / Relaxed SIMD roofline presets."""
    if relaxed_simd:
        return _CalibrationMeasurement(
            dram_bw_gbs=29.9,
            l1_bw_gbs=60.0,
            compute_gflops=48.0,
            launch_overhead_us=1.5,
            fp64_gflops=6.0,
            fp32_gflops=48.0,
            int8_giops=120.0,
            l2_bw_gbs=42.0,
            dram_latency_ns=60.0,
            warp_size=4,
            simd_width_bits=128,
            local_mem_bytes=32 * 1024,
            compute_units=1,
            probes_measured=["preset"],
        )
    return _CalibrationMeasurement(
        dram_bw_gbs=29.9,
        l1_bw_gbs=60.0,
        compute_gflops=24.0,
        launch_overhead_us=2.0,
        fp64_gflops=6.0,
        fp32_gflops=24.0,
        int8_giops=55.0,
        l2_bw_gbs=42.0,
        dram_latency_ns=60.0,
        warp_size=4,
        simd_width_bits=128,
        local_mem_bytes=32 * 1024,
        compute_units=1,
        probes_measured=["preset"],
    )


def _run_wasm_calibration_wasmtime(
    wasm_bytes: bytes, *, relaxed_simd: bool, suite: str = "standard"
) -> _CalibrationMeasurement:
    import wasmtime

    config = wasmtime.Config()
    config.wasm_simd = True
    if relaxed_simd and hasattr(config, "wasm_relaxed_simd"):
        config.wasm_relaxed_simd = True
    engine = wasmtime.Engine(config)
    store = wasmtime.Store(engine)
    module = wasmtime.Module(engine, wasm_bytes)
    instance = wasmtime.Instance(store, module, [])
    exports = instance.exports(store)
    mem = exports["memory"]

    heap_base = (
        int(exports["__heap_base"].value(store))
        if "__heap_base" in exports
        else 65536
    )

    def _align16(x: int) -> int:
        return (x + 15) & ~15

    is_full = suite == "full"
    n_stream = 2_097_152 if is_full else 524_288
    bytes_stream = n_stream * 4
    ptr_a = _align16(heap_base)
    ptr_b = _align16(ptr_a + bytes_stream)
    ptr_c = _align16(ptr_b + bytes_stream)
    ptr_i8a = _align16(ptr_c + bytes_stream)
    ptr_i8b = _align16(ptr_i8a + 8192)
    chase_lines = 65_536
    chase_stride = 16
    chase_bytes = chase_lines * chase_stride * 4 if is_full else 0
    ptr_chase = _align16(ptr_i8b + 8192)
    end_ptr = _align16(ptr_chase + chase_bytes + 64)

    cur_bytes = mem.data_len(store)
    if end_ptr > cur_bytes:
        mem.grow(store, (end_ptr - cur_bytes + 65535) // 65536)

    base_addr = ctypes.addressof(mem.data_ptr(store).contents)
    a = np.ones(n_stream, dtype=np.float32)
    b = np.full(n_stream, 2.0, dtype=np.float32)
    ctypes.memmove(base_addr + ptr_a, a.ctypes.data, bytes_stream)
    ctypes.memmove(base_addr + ptr_b, b.ctypes.data, bytes_stream)

    fn_triad = exports["bench_stream_triad"]
    fn_l1 = exports["bench_l1_copy"]
    fn_fma = exports["bench_fma"]
    fn_noop = exports["bench_noop"]

    probes = ["dram_bw_gbs", "l1_bw_gbs", "fp32_gflops", "launch_overhead_us"]

    triad_n = 524_288
    fn_triad(store, ptr_c, ptr_a, ptr_b, 1.5, triad_n, 1)
    reps_s = 6
    t0 = time.perf_counter()
    fn_triad(store, ptr_c, ptr_a, ptr_b, 1.5, triad_n, reps_s)
    dt_s = max(time.perf_counter() - t0, 1e-9)
    dram_bw = (reps_s * triad_n * 3 * 4) / (dt_s * 1e9)

    n_l1 = 4096
    fn_l1(store, ptr_c, ptr_a, n_l1, 10)
    reps_l1 = 3000
    t0 = time.perf_counter()
    fn_l1(store, ptr_c, ptr_a, n_l1, reps_l1)
    dt_l1 = max(time.perf_counter() - t0, 1e-9)
    l1_bw = (reps_l1 * n_l1 * 2 * 4) / (dt_l1 * 1e9)

    fn_fma(store, 10_000)
    iters_fma = 1_000_000
    t0 = time.perf_counter()
    _ = fn_fma(store, iters_fma)
    dt_fma = max(time.perf_counter() - t0, 1e-9)
    compute_gf = (iters_fma * 32.0) / (dt_fma * 1e9)

    n_calls = 2000
    for _ in range(50):
        fn_noop(store)
    t0 = time.perf_counter()
    for _ in range(n_calls):
        fn_noop(store)
    launch_us = ((time.perf_counter() - t0) / n_calls) * 1e6

    fp64_gf: float | None = None
    int8_giops: float | None = None
    dram_lat_ns: float | None = None
    cache_sweep: list[dict[str, float]] = []
    l2_bw: float | None = None
    l1_sz: int | None = None
    l2_sz: int | None = None

    if is_full:
        ws = 4096
        while ws <= 16_777_216:
            n_pt = ws // 8
            if n_pt > n_stream:
                break
            reps = max(2, min(4000, 16_777_216 // ws))
            fn_l1(store, ptr_c, ptr_a, n_pt, 1)
            t0 = time.perf_counter()
            fn_l1(store, ptr_c, ptr_a, n_pt, reps)
            dt = max(time.perf_counter() - t0, 1e-9)
            bw = (reps * n_pt * 8.0) / (dt * 1e9)
            cache_sweep.append({"bytes": float(ws), "bw_gbs": round(bw, 3)})
            ws *= 2
        if cache_sweep:
            l1_s, l2_bw, dram_s, l1_sz, l2_sz = _detect_cache_hierarchy(cache_sweep)
            l1_bw = max(l1_bw, l1_s)
            dram_bw = max(dram_bw, dram_s)
            probes.extend(["cache_sweep", "l2_bw_gbs"])

        if "bench_fma_fp64" in exports:
            fn_fma64 = exports["bench_fma_fp64"]
            fn_fma64(store, 10_000)
            iters64 = 1_000_000
            t0 = time.perf_counter()
            _ = fn_fma64(store, iters64)
            dt64 = max(time.perf_counter() - t0, 1e-9)
            fp64_gf = (iters64 * 16.0) / (dt64 * 1e9)
            probes.append("fp64_gflops")

        if "bench_int8_dot" in exports:
            fn_i8 = exports["bench_int8_dot"]
            i8_a = np.ones(4224, dtype=np.int8)
            i8_b = np.full(4096, 2, dtype=np.int8)
            ctypes.memmove(base_addr + ptr_i8a, i8_a.ctypes.data, i8_a.nbytes)
            ctypes.memmove(base_addr + ptr_i8b, i8_b.ctypes.data, i8_b.nbytes)
            fn_i8(store, ptr_i8a, ptr_i8b, 4096, 10)
            reps_i8 = 4000
            t0 = time.perf_counter()
            _ = fn_i8(store, ptr_i8a, ptr_i8b, 4096, reps_i8)
            dt_i8 = max(time.perf_counter() - t0, 1e-9)
            int8_giops = (reps_i8 * 4096 * 2.0) / (dt_i8 * 1e9)
            probes.append("int8_giops")

        if "bench_ptr_chase" in exports:
            fn_chase = exports["bench_ptr_chase"]
            cycle = _build_ptr_chase_cycle(chase_lines, stride_u32=chase_stride)
            ctypes.memmove(base_addr + ptr_chase, cycle.ctypes.data, cycle.nbytes)
            fn_chase(store, ptr_chase, 1000)
            steps = 400_000
            t0 = time.perf_counter()
            _ = fn_chase(store, ptr_chase, steps)
            dt_c = max(time.perf_counter() - t0, 1e-9)
            dram_lat_ns = (dt_c * 1e9) / steps
            probes.append("dram_latency_ns")

    return _CalibrationMeasurement(
        dram_bw_gbs=dram_bw,
        l1_bw_gbs=l1_bw,
        compute_gflops=compute_gf,
        launch_overhead_us=launch_us,
        fp64_gflops=fp64_gf,
        fp32_gflops=compute_gf,
        int8_giops=int8_giops,
        l2_bw_gbs=l2_bw,
        l1_size_bytes=l1_sz,
        l2_size_bytes=l2_sz,
        cache_sweep=cache_sweep,
        dram_latency_ns=dram_lat_ns,
        warp_size=4,
        simd_width_bits=128,
        local_mem_bytes=32 * 1024,
        compute_units=1,
        probes_measured=probes,
    )


def _run_wasm_calibration_js(
    runtime_bin: str, wasm_bytes: bytes, *, suite: str = "standard"
) -> _CalibrationMeasurement:
    with tempfile.TemporaryDirectory(prefix="loopty_wasm_cal_") as td:
        tmp = Path(td)
        wasm_path = tmp / "cal.wasm"
        script_path = tmp / "cal.cjs"
        wasm_path.write_bytes(wasm_bytes)
        script_path.write_text(_WASM_CAL_JS_SCRIPT)
        done = subprocess.run(
            [runtime_bin, str(script_path), str(wasm_path), suite],
            capture_output=True,
            text=True,
            check=False,
        )
        if done.returncode != 0:
            raise RuntimeError(
                f"wasm calibration via {runtime_bin!r} failed: {done.stderr}"
            )
        data = json.loads(done.stdout.strip())
        dram_bw = float(data["dram_bw_gbs"])
        l1_bw = float(data["l1_bw_gbs"])
        compute_gf = float(data["compute_gflops"])
        launch_us = float(data["launch_overhead_us"])
        cache_sweep = [
            {"bytes": float(p["bytes"]), "bw_gbs": round(float(p["bw_gbs"]), 3)}
            for p in (data.get("cache_sweep") or [])
        ]
        probes = [str(p) for p in (data.get("probes_measured") or [])]
        l2_bw: float | None = None
        l1_sz: int | None = None
        l2_sz: int | None = None
        if cache_sweep:
            l1_s, l2_bw, dram_s, l1_sz, l2_sz = _detect_cache_hierarchy(cache_sweep)
            l1_bw = max(l1_bw, l1_s)
            dram_bw = max(dram_bw, dram_s)
            if l2_bw is not None and "l2_bw_gbs" not in probes:
                probes.append("l2_bw_gbs")
        return _CalibrationMeasurement(
            dram_bw_gbs=dram_bw,
            l1_bw_gbs=l1_bw,
            compute_gflops=compute_gf,
            launch_overhead_us=launch_us,
            fp64_gflops=(
                float(data["fp64_gflops"])
                if data.get("fp64_gflops") is not None
                else None
            ),
            fp32_gflops=compute_gf,
            int8_giops=(
                float(data["int8_giops"])
                if data.get("int8_giops") is not None
                else None
            ),
            l2_bw_gbs=l2_bw,
            l1_size_bytes=l1_sz,
            l2_size_bytes=l2_sz,
            cache_sweep=cache_sweep,
            dram_latency_ns=(
                float(data["dram_latency_ns"])
                if data.get("dram_latency_ns") is not None
                else None
            ),
            warp_size=4,
            simd_width_bits=128,
            local_mem_bytes=32 * 1024,
            compute_units=1,
            probes_measured=probes,
        )


def _calibrate_wasm_or_preset(
    target: str, tc: Any, rt: str | None, *, suite: str = "standard"
) -> tuple[_CalibrationMeasurement, bool]:
    """Run live Wasm microbench if toolchain + runtime exist, else Wasm preset."""
    relaxed = _is_wasm_relaxed(target)
    if tc is not None and rt is not None:
        try:
            from loopty.wasm import _compile_c_to_wasm

            wasm_bytes, _kind = _compile_c_to_wasm(
                _WASM_MICROBENCH_SRC,
                simd128=True,
                relaxed_simd=relaxed,
                opt_level=3,
                fast_math=True,
                toolchain=tc,
            )
            if rt == "wasmtime":
                return (
                    _run_wasm_calibration_wasmtime(
                        wasm_bytes, relaxed_simd=relaxed, suite=suite
                    ),
                    True,
                )
            rt_bin = shutil.which(rt)
            if rt_bin is not None:
                return _run_wasm_calibration_js(rt_bin, wasm_bytes, suite=suite), True
        except Exception:  # noqa: BLE001 - fall back cleanly to preset
            pass
    return _wasm_preset(relaxed), False


_C_MICROBENCH_SRC = r"""
#include <stdint.h>
#include <stdlib.h>

void bench_stream_triad(float *__restrict__ c, const float *__restrict__ a,
                        const float *__restrict__ b, float s, int64_t n,
                        int reps) {
    #ifdef _OPENMP
    #pragma omp parallel
    #endif
    {
        for (int r = 0; r < reps; ++r) {
            const float sr = s + (float)(r & 3) * 1e-6f;
            #ifdef _OPENMP
            #pragma omp for schedule(static)
            #endif
            for (int64_t i = 0; i < n; ++i) {
                c[i] = a[i] + sr * b[i];
            }
        }
    }
}

void bench_l1_copy(float *__restrict__ dst, const float *__restrict__ src,
                   int64_t n, int reps) {
    for (int r = 0; r < reps; ++r) {
        const float bias = 1.0f + (float)(r & 3) * 1e-6f;
        #pragma omp simd
        for (int64_t i = 0; i < n; ++i) {
            dst[i] = src[i] + bias;
        }
    }
}

void bench_private_copy_mt(int64_t n_per_thread, int reps) {
    #ifdef _OPENMP
    #pragma omp parallel
    #endif
    {
        float *src = (float *)malloc((size_t)n_per_thread * sizeof(float));
        float *dst = (float *)malloc((size_t)n_per_thread * sizeof(float));
        if (src && dst) {
            for (int64_t i = 0; i < n_per_thread; ++i) src[i] = 1.0f;
            for (int r = 0; r < reps; ++r) {
                const float bias = 1.0f + (float)(r & 3) * 1e-6f;
                #pragma omp simd
                for (int64_t i = 0; i < n_per_thread; ++i) {
                    dst[i] = src[i] + bias;
                }
            }
            volatile float sink = dst[n_per_thread - 1];
            (void)sink;
        }
        free(src);
        free(dst);
    }
}

float bench_fma(int64_t iters, float ks, float cs) {
    float acc = 0.0f;
    #ifdef _OPENMP
    #pragma omp parallel reduction(+:acc)
    #endif
    {
        #if defined(__GNUC__) || defined(__clang__)
        typedef float v8f __attribute__((vector_size(32)));
        v8f k = {ks, ks, ks, ks, ks, ks, ks, ks};
        v8f c = {cs, cs, cs, cs, cs, cs, cs, cs};
        v8f a0 = {1, 2, 3, 4, 5, 6, 7, 8};
        v8f a1 = {2, 3, 4, 5, 6, 7, 8, 9};
        v8f a2 = {3, 4, 5, 6, 7, 8, 9, 10};
        v8f a3 = {4, 5, 6, 7, 8, 9, 10, 11};
        v8f a4 = {5, 6, 7, 8, 9, 10, 11, 12};
        v8f a5 = {6, 7, 8, 9, 10, 11, 12, 13};
        v8f a6 = {7, 8, 9, 10, 11, 12, 13, 14};
        v8f a7 = {8, 9, 10, 11, 12, 13, 14, 15};
        for (int64_t i = 0; i < iters; ++i) {
            a0 = a0 * k + c; a1 = a1 * k + c;
            a2 = a2 * k + c; a3 = a3 * k + c;
            a4 = a4 * k + c; a5 = a5 * k + c;
            a6 = a6 * k + c; a7 = a7 * k + c;
        }
        v8f s = (a0 + a1) + (a2 + a3) + (a4 + a5) + (a6 + a7);
        acc += s[0] + s[1] + s[2] + s[3] + s[4] + s[5] + s[6] + s[7];
        #else
        float a[64];
        for (int j = 0; j < 64; ++j) a[j] = 1.0f + (float)j * 1e-3f;
        for (int64_t i = 0; i < iters; ++i) {
            for (int j = 0; j < 64; ++j) a[j] = a[j] * ks + cs;
        }
        float local = 0.0f;
        for (int j = 0; j < 64; ++j) local += a[j];
        acc += local;
        #endif
    }
    return acc;
}

double bench_fma_fp64(int64_t iters, double ks, double cs) {
    double acc = 0.0;
    #ifdef _OPENMP
    #pragma omp parallel reduction(+:acc)
    #endif
    {
        #if defined(__GNUC__) || defined(__clang__)
        typedef double v4d __attribute__((vector_size(32)));
        v4d k = {ks, ks, ks, ks};
        v4d c = {cs, cs, cs, cs};
        v4d a0 = {1, 2, 3, 4};
        v4d a1 = {2, 3, 4, 5};
        v4d a2 = {3, 4, 5, 6};
        v4d a3 = {4, 5, 6, 7};
        v4d a4 = {5, 6, 7, 8};
        v4d a5 = {6, 7, 8, 9};
        v4d a6 = {7, 8, 9, 10};
        v4d a7 = {8, 9, 10, 11};
        for (int64_t i = 0; i < iters; ++i) {
            a0 = a0 * k + c; a1 = a1 * k + c;
            a2 = a2 * k + c; a3 = a3 * k + c;
            a4 = a4 * k + c; a5 = a5 * k + c;
            a6 = a6 * k + c; a7 = a7 * k + c;
        }
        v4d s = (a0 + a1) + (a2 + a3) + (a4 + a5) + (a6 + a7);
        acc += s[0] + s[1] + s[2] + s[3];
        #else
        double a[32];
        for (int j = 0; j < 32; ++j) a[j] = 1.0 + (double)j * 1e-3;
        for (int64_t i = 0; i < iters; ++i) {
            for (int j = 0; j < 32; ++j) a[j] = a[j] * ks + cs;
        }
        double local = 0.0;
        for (int j = 0; j < 32; ++j) local += a[j];
        acc += local;
        #endif
    }
    return acc;
}

int64_t bench_int8_dot(const int8_t *__restrict__ a,
                       const int8_t *__restrict__ b,
                       int64_t n, int reps) {
    int64_t total = 0;
    #ifdef _OPENMP
    #pragma omp parallel reduction(+:total)
    #endif
    {
        int32_t acc = 0;
        for (int r = 0; r < reps; ++r) {
            const int8_t *ar = a + ((r & 7) << 4);
            int32_t s = 0;
            #pragma omp simd reduction(+:s)
            for (int64_t i = 0; i < n; ++i) {
                s += (int32_t)ar[i] * (int32_t)b[i];
            }
            acc += s;
        }
        total += (int64_t)acc;
    }
    return total;
}

uint32_t bench_ptr_chase(const uint32_t *__restrict__ next, int64_t steps) {
    uint32_t idx = 0;
    for (int64_t i = 0; i < steps; ++i) {
        idx = next[idx];
    }
    return idx;
}

void bench_noop(void) {}
"""


def _calibrate_c_compiled(*, suite: str = "standard") -> _CalibrationMeasurement | None:
    """Compile and run portable native C microbenches (< 0.5 s standard, ~2 s full)."""
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        return None
    cores, simd_bits, warp_size = _cpu_topology()
    with tempfile.TemporaryDirectory(prefix="loopty_cal_") as td:
        src = Path(td) / "cal.c"
        so = Path(td) / "cal.so"
        src.write_text(_C_MICROBENCH_SRC)
        cmd = [
            cc,
            "-O3",
            "-march=native",
            "-ffp-contract=fast",
            "-shared",
            "-fPIC",
            str(src),
            "-o",
            str(so),
        ]
        # Try with OpenMP first; fall back cleanly if libgomp is unavailable.
        done = subprocess.run(
            [*cmd, "-fopenmp"], capture_output=True, text=True, check=False
        )
        has_omp = done.returncode == 0
        if not has_omp:
            done = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if done.returncode != 0:
                return None

        lib = ctypes.CDLL(str(so))
        lib.bench_stream_triad.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_float,
            ctypes.c_int64,
            ctypes.c_int,
        ]
        lib.bench_l1_copy.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int,
        ]
        lib.bench_private_copy_mt.argtypes = [ctypes.c_int64, ctypes.c_int]
        lib.bench_fma.argtypes = [ctypes.c_int64, ctypes.c_float, ctypes.c_float]
        lib.bench_fma.restype = ctypes.c_float
        lib.bench_fma_fp64.argtypes = [
            ctypes.c_int64,
            ctypes.c_double,
            ctypes.c_double,
        ]
        lib.bench_fma_fp64.restype = ctypes.c_double
        lib.bench_int8_dot.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int,
        ]
        lib.bench_int8_dot.restype = ctypes.c_int64
        lib.bench_ptr_chase.argtypes = [ctypes.c_void_p, ctypes.c_int64]
        lib.bench_ptr_chase.restype = ctypes.c_uint32
        lib.bench_noop.argtypes = []

        n_threads = cores if has_omp else 1
        probes = [
            "dram_bw_gbs",
            "l1_bw_gbs",
            "fp32_gflops",
            "launch_overhead_us",
            "topology_query",
        ]

        # 1. Multi-threaded STREAM Triad on 4M floats (~48 MB across 3 arrays)
        n_stream = 4_000_000
        a = np.ones(n_stream, dtype=np.float32)
        b = np.full(n_stream, 2.0, dtype=np.float32)
        c = np.empty(n_stream, dtype=np.float32)
        lib.bench_stream_triad(
            c.ctypes.data, a.ctypes.data, b.ctypes.data, 1.5, n_stream, 1
        )
        t0 = time.perf_counter()
        reps_s = 3
        lib.bench_stream_triad(
            c.ctypes.data, a.ctypes.data, b.ctypes.data, 1.5, n_stream, reps_s
        )
        dt_s = max(time.perf_counter() - t0, 1e-9)
        dram_bw_gbs = (reps_s * n_stream * 3 * 4) / (dt_s * 1e9)

        # 2. L1 copy on 4K floats (16 KiB each = 32 KiB total)
        n_l1 = 4096
        la = np.ones(n_l1, dtype=np.float32)
        lc = np.empty(n_l1, dtype=np.float32)
        lib.bench_l1_copy(lc.ctypes.data, la.ctypes.data, n_l1, 10)
        reps_l1 = 4000
        t0 = time.perf_counter()
        lib.bench_l1_copy(lc.ctypes.data, la.ctypes.data, n_l1, reps_l1)
        dt_l1 = max(time.perf_counter() - t0, 1e-9)
        l1_bw_gbs = (reps_l1 * n_l1 * 2 * 4) / (dt_l1 * 1e9)

        # 3. FP32 SIMD FMA compute ceiling (64 FMAs = 128 FLOPs/iter/thread)
        iters_f32 = 800_000
        lib.bench_fma(50_000, 0.999999, 0.001)
        c_fp32_gf = 0.0
        for _ in range(2):
            t0 = time.perf_counter()
            _ = lib.bench_fma(iters_f32, 0.999999, 0.001)
            dt_fma = max(time.perf_counter() - t0, 1e-9)
            c_fp32_gf = max(c_fp32_gf, (n_threads * iters_f32 * 128.0) / (dt_fma * 1e9))
        mat_a = np.ones((256, 256), dtype=np.float32)
        mat_b = np.ones((256, 256), dtype=np.float32)
        _ = mat_a @ mat_b
        t0 = time.perf_counter()
        for _ in range(5):
            _ = mat_a @ mat_b
        dt_mm = max(time.perf_counter() - t0, 1e-9)
        mm_fp32_gf = (5 * 2.0 * 256**3) / (dt_mm * 1e9)
        fp32_gflops = max(c_fp32_gf, mm_fp32_gf)

        # 4. Launch/call overhead
        n_calls = 2000
        t0 = time.perf_counter()
        for _ in range(n_calls):
            lib.bench_noop()
        launch_us = ((time.perf_counter() - t0) / n_calls) * 1e6

        fp64_gflops: float | None = None
        int8_giops: float | None = None
        l2_bw_gbs: float | None = None
        l1_size_bytes: int | None = None
        l2_size_bytes: int | None = None
        cache_sweep: list[dict[str, float]] = []
        dram_latency_ns: float | None = None

        if suite == "full":
            # 5. Working-set streaming sweep (4 KiB .. 64 MiB powers of 2).
            # Offset dst by 272 floats (1088 B) to defeat 4 KiB L1D set aliasing,
            # and keep best of 3 short passes to suppress OS preemption jitter.
            max_ws = 64 * 1024 * 1024
            max_n = max_ws // 8  # 2 float32 arrays = 8 bytes/elem
            sw_src = np.ones(max_n, dtype=np.float32)
            sw_dst_buf = np.empty(max_n + 272, dtype=np.float32)
            sw_dst = sw_dst_buf[272:]
            ws = 4096
            while ws <= max_ws:
                n_pt = ws // 8
                target_bytes = 16 * 1024 * 1024 if ws <= 4 * 1024 * 1024 else ws * 2
                reps = max(2, min(4000, target_bytes // ws))
                lib.bench_l1_copy(sw_dst.ctypes.data, sw_src.ctypes.data, n_pt, 1)
                best_bw = 0.0
                n_trials = 3 if ws <= 4 * 1024 * 1024 else 2
                for _ in range(n_trials):
                    t0 = time.perf_counter()
                    lib.bench_l1_copy(
                        sw_dst.ctypes.data, sw_src.ctypes.data, n_pt, reps
                    )
                    dt = max(time.perf_counter() - t0, 1e-9)
                    best_bw = max(best_bw, (reps * n_pt * 8.0) / (dt * 1e9))
                cache_sweep.append({"bytes": float(ws), "bw_gbs": round(best_bw, 3)})
                ws *= 2
            l1_sw, l2_sw, dram_sw, l1_size_bytes, l2_size_bytes = (
                _detect_cache_hierarchy(cache_sweep)
            )
            dram_bw_gbs = max(dram_bw_gbs, dram_sw)
            l1_bw_gbs = max(l1_bw_gbs, l1_sw)
            l2_bw_gbs = l2_sw

            # Aggregate multi-thread per-core L1 & L2 bandwidths when OpenMP is active
            if has_omp and n_threads > 1:
                l1_n_pt = max(512, (l1_size_bytes or 32_768) // 16)
                reps_l1_mt = max(50, min(4000, (16 * 1024 * 1024) // (l1_n_pt * 8)))
                lib.bench_private_copy_mt(l1_n_pt, 10)
                t0 = time.perf_counter()
                lib.bench_private_copy_mt(l1_n_pt, reps_l1_mt)
                dt_l1m = max(time.perf_counter() - t0, 1e-9)
                l1_mt_bw = (n_threads * reps_l1_mt * l1_n_pt * 8.0) / (dt_l1m * 1e9)
                l1_bw_gbs = max(l1_bw_gbs, l1_mt_bw)

                if l2_size_bytes is not None:
                    l2_n_pt = max(4096, min(l2_size_bytes // 16, 131_072))
                    reps_l2_mt = max(
                        10, min(1000, (16 * 1024 * 1024) // (l2_n_pt * 8))
                    )
                    lib.bench_private_copy_mt(l2_n_pt, 4)
                    t0 = time.perf_counter()
                    lib.bench_private_copy_mt(l2_n_pt, reps_l2_mt)
                    dt_l2m = max(time.perf_counter() - t0, 1e-9)
                    l2_mt_bw = (n_threads * reps_l2_mt * l2_n_pt * 8.0) / (
                        dt_l2m * 1e9
                    )
                    l2_bw_gbs = max(l2_bw_gbs or 0.0, l2_mt_bw)

            probes.extend(["cache_sweep", "l2_bw_gbs"])

            # 6. FP64 SIMD FMA compute ceiling (32 FMAs = 64 FLOPs/iter/thread)
            iters_f64 = 800_000
            lib.bench_fma_fp64(50_000, 0.999999, 0.001)
            c_fp64_gf = 0.0
            for _ in range(2):
                t0 = time.perf_counter()
                _ = lib.bench_fma_fp64(iters_f64, 0.999999, 0.001)
                dt_f64 = max(time.perf_counter() - t0, 1e-9)
                c_fp64_gf = max(
                    c_fp64_gf, (n_threads * iters_f64 * 64.0) / (dt_f64 * 1e9)
                )
            da = np.ones((256, 256), dtype=np.float64)
            db = np.ones((256, 256), dtype=np.float64)
            _ = da @ db
            t0 = time.perf_counter()
            for _ in range(5):
                _ = da @ db
            dt_dmm = max(time.perf_counter() - t0, 1e-9)
            mm_fp64_gf = (5 * 2.0 * 256**3) / (dt_dmm * 1e9)
            fp64_gflops = max(c_fp64_gf, mm_fp64_gf)
            probes.append("fp64_gflops")

            # 7. INT8 dot-product compute ceiling (L1-resident, 2 ops/elem)
            n_i8 = 4096
            ia = np.ones(n_i8 + 128, dtype=np.int8)
            ib = np.full(n_i8, 2, dtype=np.int8)
            lib.bench_int8_dot(ia.ctypes.data, ib.ctypes.data, n_i8, 10)
            reps_i8 = 20_000
            t0 = time.perf_counter()
            _ = lib.bench_int8_dot(ia.ctypes.data, ib.ctypes.data, n_i8, reps_i8)
            dt_i8 = max(time.perf_counter() - t0, 1e-9)
            int8_giops = (n_threads * reps_i8 * n_i8 * 2.0) / (dt_i8 * 1e9)
            probes.append("int8_giops")

            # 8. Pointer-chasing cyclic permutation DRAM latency probe (32 MiB)
            n_lines = 524_288  # 524288 * 64 B = 32 MiB
            cycle = _build_ptr_chase_cycle(n_lines, stride_u32=16)
            lib.bench_ptr_chase(cycle.ctypes.data, 2_000)
            chase_steps = 1_500_000
            t0 = time.perf_counter()
            _ = lib.bench_ptr_chase(cycle.ctypes.data, chase_steps)
            dt_chase = max(time.perf_counter() - t0, 1e-9)
            dram_latency_ns = (dt_chase * 1e9) / chase_steps
            probes.append("dram_latency_ns")

        return _CalibrationMeasurement(
            dram_bw_gbs=dram_bw_gbs,
            l1_bw_gbs=l1_bw_gbs,
            compute_gflops=fp32_gflops,
            launch_overhead_us=launch_us,
            fp64_gflops=fp64_gflops,
            fp32_gflops=fp32_gflops,
            int8_giops=int8_giops,
            l2_bw_gbs=l2_bw_gbs,
            l1_size_bytes=l1_size_bytes,
            l2_size_bytes=l2_size_bytes,
            cache_sweep=cache_sweep,
            dram_latency_ns=dram_latency_ns,
            warp_size=warp_size,
            simd_width_bits=simd_bits,
            local_mem_bytes=l1_size_bytes or 32 * 1024,
            compute_units=cores,
            probes_measured=probes,
        )


def _calibrate_numpy_fallback(
    *, suite: str = "standard"
) -> _CalibrationMeasurement:
    """Pure-NumPy fast host calibration fallback when no C compiler is present."""
    cores, simd_bits, warp_size = _cpu_topology()
    probes = [
        "dram_bw_gbs",
        "l1_bw_gbs",
        "fp32_gflops",
        "launch_overhead_us",
        "topology_query",
    ]
    n_stream = 2_000_000
    a = np.ones(n_stream, dtype=np.float32)
    b = np.full(n_stream, 2.0, dtype=np.float32)
    c = np.empty(n_stream, dtype=np.float32)
    np.multiply(b, np.float32(1.5), out=c)
    np.add(a, c, out=c)
    t0 = time.perf_counter()
    for _ in range(3):
        np.multiply(b, np.float32(1.5), out=c)
        np.add(a, c, out=c)
    dt_s = max(time.perf_counter() - t0, 1e-9)
    dram_bw = (3 * n_stream * 3 * 4) / (dt_s * 1e9)

    n_l1 = 4096
    la = np.ones(n_l1, dtype=np.float32)
    lc = np.empty(n_l1, dtype=np.float32)
    t0 = time.perf_counter()
    for _ in range(500):
        np.add(la, np.float32(1.0), out=lc)
    dt_l1 = max(time.perf_counter() - t0, 1e-9)
    l1_bw = (500 * n_l1 * 2 * 4) / (dt_l1 * 1e9)

    ma = np.ones((256, 256), dtype=np.float32)
    mb = np.ones((256, 256), dtype=np.float32)
    _ = ma @ mb
    t0 = time.perf_counter()
    for _ in range(5):
        _ = ma @ mb
    dt_mm = max(time.perf_counter() - t0, 1e-9)
    compute_gf = (5 * 2.0 * 256**3) / (dt_mm * 1e9)

    t0 = time.perf_counter()
    for _ in range(200):
        np.add(la[:1], np.float32(1.0), out=lc[:1])
    launch_us = ((time.perf_counter() - t0) / 200) * 1e6

    fp64_gf: float | None = None
    int8_giops: float | None = None
    l2_bw: float | None = None
    l1_sz: int | None = None
    l2_sz: int | None = None
    cache_sweep: list[dict[str, float]] = []

    if suite == "full":
        max_ws = 32 * 1024 * 1024
        sw_src = np.ones(max_ws // 8, dtype=np.float32)
        sw_dst = np.empty(max_ws // 8, dtype=np.float32)
        ws = 4096
        while ws <= max_ws:
            n_pt = ws // 8
            reps = max(2, min(400, (8 * 1024 * 1024) // ws))
            np.add(sw_src[:n_pt], np.float32(1.0), out=sw_dst[:n_pt])
            t0 = time.perf_counter()
            for _ in range(reps):
                np.add(sw_src[:n_pt], np.float32(1.0), out=sw_dst[:n_pt])
            dt = max(time.perf_counter() - t0, 1e-9)
            bw = (reps * n_pt * 8.0) / (dt * 1e9)
            cache_sweep.append({"bytes": float(ws), "bw_gbs": round(bw, 3)})
            ws *= 2
        l1_sw, l2_bw, dram_sw, l1_sz, l2_sz = _detect_cache_hierarchy(cache_sweep)
        l1_bw = max(l1_bw, l1_sw)
        dram_bw = max(dram_bw, dram_sw)
        probes.extend(["cache_sweep", "l2_bw_gbs"])

        da = np.ones((256, 256), dtype=np.float64)
        db = np.ones((256, 256), dtype=np.float64)
        _ = da @ db
        t0 = time.perf_counter()
        for _ in range(5):
            _ = da @ db
        dt_d = max(time.perf_counter() - t0, 1e-9)
        fp64_gf = (5 * 2.0 * 256**3) / (dt_d * 1e9)
        probes.append("fp64_gflops")

        ia = np.ones((128, 128), dtype=np.int32)
        ib = np.ones((128, 128), dtype=np.int32)
        _ = ia @ ib
        t0 = time.perf_counter()
        for _ in range(5):
            _ = ia @ ib
        dt_i = max(time.perf_counter() - t0, 1e-9)
        int8_giops = (5 * 2.0 * 128**3) / (dt_i * 1e9)
        probes.append("int8_giops")

    return _CalibrationMeasurement(
        dram_bw_gbs=dram_bw,
        l1_bw_gbs=l1_bw,
        compute_gflops=compute_gf,
        launch_overhead_us=launch_us,
        fp64_gflops=fp64_gf,
        fp32_gflops=compute_gf,
        int8_giops=int8_giops,
        l2_bw_gbs=l2_bw,
        l1_size_bytes=l1_sz,
        l2_size_bytes=l2_sz,
        cache_sweep=cache_sweep,
        warp_size=warp_size,
        simd_width_bits=simd_bits,
        local_mem_bytes=l1_sz or 32 * 1024,
        compute_units=cores,
        probes_measured=probes,
    )


def _calibrate_opencl(
    queue: Any, *, suite: str = "standard"
) -> _CalibrationMeasurement:
    import pyopencl as cl
    import pyopencl.array as cl_array

    dev = queue.device
    max_wg = int(getattr(dev, "max_work_group_size", 0) or 0) or None
    local_mem = int(getattr(dev, "local_mem_size", 0) or 0) or None
    cus = int(getattr(dev, "max_compute_units", 0) or 0) or None
    pref_vec_f32 = int(getattr(dev, "preferred_vector_width_float", 0) or 0)
    simd_bits = pref_vec_f32 * 32 if pref_vec_f32 > 0 else None
    gmem_bytes = int(getattr(dev, "global_mem_size", 0) or 0)
    exts = str(getattr(dev, "extensions", "") or "")
    has_fp64 = (
        "cl_khr_fp64" in exts
        or int(getattr(dev, "double_fp_config", 0) or 0) != 0
    )
    has_fp16 = "cl_khr_fp16" in exts

    src = """
    __kernel void triad(__global float *c, __global const float *a,
                        __global const float *b, float s, int n) {
        int i = get_global_id(0);
        if (i < n) c[i] = a[i] + s * b[i];
    }
    __kernel void sweep_copy(__global float *dst, __global const float *src,
                             int n, int reps) {
        int gid = get_global_id(0);
        int stride = get_global_size(0);
        for (int r = 0; r < reps; ++r) {
            float bias = 1.0f + (float)(r & 3) * 1e-6f;
            for (int i = gid; i < n; i += stride) {
                dst[i] = src[i] + bias;
            }
        }
    }
    __kernel void local_bw(__global float *out, int iters) {
        __local float smem[256];
        int lid = get_local_id(0);
        int lsz = get_local_size(0);
        if (lid < 256) smem[lid] = 1.0f + (float)lid * 1e-3f;
        barrier(CLK_LOCAL_MEM_FENCE);
        float acc = 0.0f;
        int idx0 = lid & 255;
        int idx1 = (lid + 1) & 255;
        for (int r = 0; r < iters; ++r) {
            float v = smem[idx0] + smem[idx1];
            smem[idx0] = v * 0.5f + 0.5f;
            acc += v;
        }
        if (lid == 0 && lsz > 0) out[get_group_id(0)] = acc;
    }
    __kernel void fma_fp32(__global float *out, int iters) {
        int gid = get_global_id(0);
        float a0 = 1.001f + (float)(gid & 7) * 1e-4f;
        float a1 = 1.002f, a2 = 1.003f, a3 = 1.004f;
        float a4 = 1.005f, a5 = 1.006f, a6 = 1.007f, a7 = 1.008f;
        const float k = 0.99999f;
        for (int i = 0; i < iters; ++i) {
            a0 = fma(a0, k, 0.001f); a1 = fma(a1, k, 0.002f);
            a2 = fma(a2, k, 0.003f); a3 = fma(a3, k, 0.004f);
            a4 = fma(a4, k, 0.005f); a5 = fma(a5, k, 0.006f);
            a6 = fma(a6, k, 0.007f); a7 = fma(a7, k, 0.008f);
        }
        out[gid] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
    }
    __kernel void int8_dot(__global int *out, int iters) {
        int gid = get_global_id(0);
        char4 a = (char4)((char)(gid & 7), (char)2, (char)3, (char)4);
        char4 b = (char4)((char)1, (char)2, (char)1, (char)2);
        int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (int i = 0; i < iters; ++i) {
            s0 += (int)a.s0 * (int)b.s0 + (int)a.s1 * (int)b.s1
                + (int)a.s2 * (int)b.s2 + (int)a.s3 * (int)b.s3;
            s1 += (int)a.s1 * (int)b.s0 + (int)a.s2 * (int)b.s1
                + (int)a.s3 * (int)b.s2 + (int)a.s0 * (int)b.s3;
            s2 += (int)a.s2 * (int)b.s0 + (int)a.s3 * (int)b.s1
                + (int)a.s0 * (int)b.s2 + (int)a.s1 * (int)b.s3;
            s3 += (int)a.s3 * (int)b.s0 + (int)a.s0 * (int)b.s1
                + (int)a.s1 * (int)b.s2 + (int)a.s2 * (int)b.s3;
            a.s0 ^= (char)(i & 1);
        }
        out[gid] = s0 + s1 + s2 + s3;
    }
    __kernel void ptr_chase(__global const uint *next, __global uint *out,
                            int steps) {
        uint idx = 0u;
        for (int i = 0; i < steps; ++i) {
            idx = next[idx];
        }
        out[0] = idx;
    }
    __kernel void noop(void) {}
    """
    prg = cl.Program(queue.context, src).build()
    probes = [
        "dram_bw_gbs",
        "l1_bw_gbs",
        "fp32_gflops",
        "launch_overhead_us",
        "topology_query",
    ]

    # Query portable subgroup / warp width via PREFERRED_WORK_GROUP_SIZE_MULTIPLE.
    warp_size: int | None = None
    try:
        k_probe = prg.fma_fp32
        warp_size = int(
            k_probe.get_work_group_info(
                cl.kernel_work_group_info.PREFERRED_WORK_GROUP_SIZE_MULTIPLE,
                dev,
            )
        )
        if warp_size <= 0:
            warp_size = None
    except Exception:  # noqa: BLE001
        warp_size = None

    n = 1_048_576
    a = cl_array.to_device(queue, np.ones(n, dtype=np.float32))
    b = cl_array.to_device(queue, np.full(n, 2.0, dtype=np.float32))
    c = cl_array.empty(queue, n, dtype=np.float32)
    k_triad = prg.triad
    k_triad(queue, (n,), None, c.data, a.data, b.data, np.float32(1.5), np.int32(n))
    queue.finish()
    t0 = time.perf_counter()
    for _ in range(5):
        k_triad(queue, (n,), None, c.data, a.data, b.data, np.float32(1.5), np.int32(n))
    queue.finish()
    dt_s = max(time.perf_counter() - t0, 1e-9)
    dram_bw = (5 * n * 3 * 4) / (dt_s * 1e9)

    n_small = 4096
    t0 = time.perf_counter()
    for _ in range(20):
        k_triad(
            queue,
            (n_small,),
            None,
            c.data,
            a.data,
            b.data,
            np.float32(1.5),
            np.int32(n_small),
        )
    queue.finish()
    dt_l1 = max(time.perf_counter() - t0, 1e-9)
    l1_bw = max(dram_bw, (20 * n_small * 3 * 4) / (dt_l1 * 1e9))

    n_wi = 65_536
    iters = 256
    out = cl_array.empty(queue, n_wi, dtype=np.float32)
    k_fma = prg.fma_fp32
    k_fma(queue, (n_wi,), None, out.data, np.int32(16))
    queue.finish()
    t0 = time.perf_counter()
    k_fma(queue, (n_wi,), None, out.data, np.int32(iters))
    queue.finish()
    dt_fma = max(time.perf_counter() - t0, 1e-9)
    fp32_gf = (n_wi * iters * 16.0) / (dt_fma * 1e9)

    k_noop = prg.noop
    k_noop(queue, (1,), None)
    queue.finish()
    t0 = time.perf_counter()
    for _ in range(50):
        k_noop(queue, (1,), None)
        queue.finish()
    launch_us = ((time.perf_counter() - t0) / 50) * 1e6

    fp64_gf: float | None = None
    fp16_gf: float | None = None
    int8_giops: float | None = None
    l2_bw: float | None = None
    local_mem_bw: float | None = None
    l1_sz: int | None = None
    l2_sz: int | None = None
    cache_sweep: list[dict[str, float]] = []
    dram_lat_ns: float | None = None
    h2d_bw: float | None = None
    d2h_bw: float | None = None

    if suite == "full":
        # Working-set sweep (16 KiB .. up to 64 MiB capped by 1/4 global mem)
        cap_ws = 64 * 1024 * 1024
        if gmem_bytes > 0:
            cap_ws = min(cap_ws, max(1_048_576, gmem_bytes // 8))
        max_n_sw = cap_ws // 8
        sw_a = cl_array.to_device(queue, np.ones(max_n_sw, dtype=np.float32))
        sw_c = cl_array.empty(queue, max_n_sw, dtype=np.float32)
        k_sw = prg.sweep_copy
        ws = 16_384
        while ws <= cap_ws:
            n_pt = ws // 8
            gsize = min(n_pt, 65_536)
            reps = max(2, min(2000, (32 * 1024 * 1024) // ws))
            k_sw(
                queue,
                (gsize,),
                None,
                sw_c.data,
                sw_a.data,
                np.int32(n_pt),
                np.int32(1),
            )
            queue.finish()
            t0 = time.perf_counter()
            k_sw(
                queue,
                (gsize,),
                None,
                sw_c.data,
                sw_a.data,
                np.int32(n_pt),
                np.int32(reps),
            )
            queue.finish()
            dt = max(time.perf_counter() - t0, 1e-9)
            bw = (reps * n_pt * 8.0) / (dt * 1e9)
            cache_sweep.append({"bytes": float(ws), "bw_gbs": round(bw, 3)})
            ws *= 2
        if cache_sweep:
            l1_s, l2_bw, dram_s, l1_sz, l2_sz = _detect_cache_hierarchy(cache_sweep)
            l1_bw = max(l1_bw, l1_s)
            dram_bw = max(dram_bw, dram_s)
            probes.extend(["cache_sweep", "l2_bw_gbs"])

        # __local shared memory streaming bandwidth
        try:
            wg = min(256, max_wg or 256)
            n_groups = max(16, (cus or 4) * 8)
            g_tot = n_groups * wg
            l_out = cl_array.empty(queue, n_groups, dtype=np.float32)
            k_loc = prg.local_bw
            l_iters = 512
            k_loc(queue, (g_tot,), (wg,), l_out.data, np.int32(16))
            queue.finish()
            t0 = time.perf_counter()
            k_loc(queue, (g_tot,), (wg,), l_out.data, np.int32(l_iters))
            queue.finish()
            dt_loc = max(time.perf_counter() - t0, 1e-9)
            # 2 loads + 1 store = 12 bytes per work-item per iter
            local_mem_bw = (g_tot * l_iters * 12.0) / (dt_loc * 1e9)
            probes.append("local_mem_bw_gbs")
        except Exception:  # noqa: BLE001
            pass

        # FP64 compute (clean cl_khr_fp64 check)
        if has_fp64:
            try:
                src_fp64 = """
                #pragma OPENCL EXTENSION cl_khr_fp64 : enable
                __kernel void fma_fp64(__global double *out, int iters) {
                    int gid = get_global_id(0);
                    double a0 = 1.001 + (double)(gid & 7) * 1e-4;
                    double a1 = 1.002, a2 = 1.003, a3 = 1.004;
                    const double k = 0.99999;
                    for (int i = 0; i < iters; ++i) {
                        a0 = fma(a0, k, 0.001); a1 = fma(a1, k, 0.002);
                        a2 = fma(a2, k, 0.003); a3 = fma(a3, k, 0.004);
                    }
                    out[gid] = a0 + a1 + a2 + a3;
                }
                """
                prg64 = cl.Program(queue.context, src_fp64).build()
                out64 = cl_array.empty(queue, n_wi, dtype=np.float64)
                k64 = prg64.fma_fp64
                k64(queue, (n_wi,), None, out64.data, np.int32(16))
                queue.finish()
                t0 = time.perf_counter()
                k64(queue, (n_wi,), None, out64.data, np.int32(iters))
                queue.finish()
                dt64 = max(time.perf_counter() - t0, 1e-9)
                fp64_gf = (n_wi * iters * 8.0) / (dt64 * 1e9)
                probes.append("fp64_gflops")
            except Exception:  # noqa: BLE001
                fp64_gf = None

        # FP16 compute (cl_khr_fp16 if available)
        if has_fp16:
            try:
                src_fp16 = """
                #pragma OPENCL EXTENSION cl_khr_fp16 : enable
                __kernel void fma_fp16(__global half *out, int iters) {
                    int gid = get_global_id(0);
                    half a0 = (half)1.001f, a1 = (half)1.002f;
                    half a2 = (half)1.003f, a3 = (half)1.004f;
                    const half k = (half)0.999f;
                    const half c = (half)0.001f;
                    for (int i = 0; i < iters; ++i) {
                        a0 = fma(a0, k, c); a1 = fma(a1, k, c);
                        a2 = fma(a2, k, c); a3 = fma(a3, k, c);
                    }
                    out[gid] = a0 + a1 + a2 + a3;
                }
                """
                prg16 = cl.Program(queue.context, src_fp16).build()
                out16 = cl_array.empty(queue, n_wi, dtype=np.float16)
                k16 = prg16.fma_fp16
                k16(queue, (n_wi,), None, out16.data, np.int32(16))
                queue.finish()
                t0 = time.perf_counter()
                k16(queue, (n_wi,), None, out16.data, np.int32(iters))
                queue.finish()
                dt16 = max(time.perf_counter() - t0, 1e-9)
                fp16_gf = (n_wi * iters * 8.0) / (dt16 * 1e9)
                probes.append("fp16_gflops")
            except Exception:  # noqa: BLE001
                fp16_gf = None

        # INT8 dot compute
        try:
            out_i8 = cl_array.empty(queue, n_wi, dtype=np.int32)
            k_i8 = prg.int8_dot
            k_i8(queue, (n_wi,), None, out_i8.data, np.int32(16))
            queue.finish()
            t0 = time.perf_counter()
            k_i8(queue, (n_wi,), None, out_i8.data, np.int32(iters))
            queue.finish()
            dt_i8 = max(time.perf_counter() - t0, 1e-9)
            # 16 multiply-adds = 32 integer ops per iter per work-item
            int8_giops = (n_wi * iters * 32.0) / (dt_i8 * 1e9)
            probes.append("int8_giops")
        except Exception:  # noqa: BLE001
            pass

        # Pointer-chasing DRAM latency (16 MiB random Hamiltonian cycle)
        try:
            n_lines = 262_144  # 16 MiB at 64 B/line
            cycle = _build_ptr_chase_cycle(n_lines, stride_u32=16)
            d_cycle = cl_array.to_device(queue, cycle)
            d_sink = cl_array.empty(queue, 1, dtype=np.uint32)
            k_chase = prg.ptr_chase
            k_chase(queue, (1,), (1,), d_cycle.data, d_sink.data, np.int32(1000))
            queue.finish()
            steps = 200_000
            t0 = time.perf_counter()
            k_chase(queue, (1,), (1,), d_cycle.data, d_sink.data, np.int32(steps))
            queue.finish()
            dt_ch = max(time.perf_counter() - t0 - launch_us * 1e-6, 1e-9)
            dram_lat_ns = (dt_ch * 1e9) / steps
            probes.append("dram_latency_ns")
        except Exception:  # noqa: BLE001
            pass

        # Real enqueue_copy H2D and D2H transfer bandwidths (16 MiB)
        try:
            n_xfer = 4_194_304  # 16 MiB float32
            h_src = np.ones(n_xfer, dtype=np.float32)
            h_dst = np.empty(n_xfer, dtype=np.float32)
            d_buf = cl.Buffer(
                queue.context, cl.mem_flags.READ_WRITE, size=h_src.nbytes
            )
            cl.enqueue_copy(queue, d_buf, h_src)
            queue.finish()
            reps_x = 5
            t0 = time.perf_counter()
            for _ in range(reps_x):
                cl.enqueue_copy(queue, d_buf, h_src)
            queue.finish()
            dt_h2d = max(time.perf_counter() - t0, 1e-9)
            h2d_bw = (reps_x * h_src.nbytes) / (dt_h2d * 1e9)

            cl.enqueue_copy(queue, h_dst, d_buf)
            queue.finish()
            t0 = time.perf_counter()
            for _ in range(reps_x):
                cl.enqueue_copy(queue, h_dst, d_buf)
            queue.finish()
            dt_d2h = max(time.perf_counter() - t0, 1e-9)
            d2h_bw = (reps_x * h_dst.nbytes) / (dt_d2h * 1e9)
            probes.extend(["h2d_bw_gbs", "d2h_bw_gbs"])
        except Exception:  # noqa: BLE001
            pass

    return _CalibrationMeasurement(
        dram_bw_gbs=dram_bw,
        l1_bw_gbs=l1_bw,
        compute_gflops=fp32_gf,
        launch_overhead_us=launch_us,
        fp64_gflops=fp64_gf,
        fp32_gflops=fp32_gf,
        fp16_gflops=fp16_gf,
        int8_giops=int8_giops,
        l2_bw_gbs=l2_bw,
        local_mem_bw_gbs=local_mem_bw,
        l1_size_bytes=l1_sz,
        l2_size_bytes=l2_sz,
        cache_sweep=cache_sweep,
        dram_latency_ns=dram_lat_ns,
        h2d_bw_gbs=h2d_bw,
        d2h_bw_gbs=d2h_bw,
        warp_size=warp_size,
        simd_width_bits=simd_bits,
        max_work_group_size=max_wg,
        local_mem_bytes=local_mem,
        compute_units=cus,
        probes_measured=probes,
    )


def _calibrate_cuda_or_preset(
    target: str, *, suite: str = "standard"
) -> _CalibrationMeasurement:
    """Run live CUDA microbench if nvcc + cuda.core + GPU exist, else SM preset."""
    from loopty.lower import cuda_arch_of

    arch = cuda_arch_of(target)
    try:
        import cuda.core as core
        import torch

        if shutil.which("nvcc") is not None and torch.cuda.is_available():
            from loopty.cuda.build import build_cubin

            props = torch.cuda.get_device_properties(0)
            cus = int(getattr(props, "multi_processor_count", 0) or 0) or None
            local_mem = (
                int(getattr(props, "shared_memory_per_block", 0) or 0) or 48 * 1024
            )
            max_wg = int(getattr(props, "max_threads_per_block", 1024) or 1024)

            src = """
            extern "C" __global__ void _cal_triad(
                float *__restrict__ c, const float *__restrict__ a,
                const float *__restrict__ b, float s, int n) {
                int i = blockIdx.x * blockDim.x + threadIdx.x;
                if (i < n) c[i] = a[i] + s * b[i];
            }
            extern "C" __global__ void _cal_sweep(
                float *__restrict__ dst, const float *__restrict__ src,
                int n, int reps) {
                int gid = blockIdx.x * blockDim.x + threadIdx.x;
                int stride = gridDim.x * blockDim.x;
                for (int r = 0; r < reps; ++r) {
                    float bias = 1.0f + (float)(r & 3) * 1e-6f;
                    for (int i = gid; i < n; i += stride) {
                        dst[i] = src[i] + bias;
                    }
                }
            }
            extern "C" __global__ void _cal_smem_bw(float *__restrict__ out,
                                                    int iters) {
                __shared__ float smem[256];
                int tid = threadIdx.x;
                smem[tid] = 1.0f + (float)tid * 1e-3f;
                __syncthreads();
                float acc = 0.0f;
                int idx1 = (tid + 1) & 255;
                for (int r = 0; r < iters; ++r) {
                    float v = smem[tid] + smem[idx1];
                    smem[tid] = v * 0.5f + 0.5f;
                    acc += v;
                }
                if (tid == 0) out[blockIdx.x] = acc;
            }
            extern "C" __global__ void _cal_dp4a(int *__restrict__ out, int iters) {
                int gid = blockIdx.x * blockDim.x + threadIdx.x;
                int a = 0x01020304 ^ (gid & 7);
                int b = 0x01010101;
                int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                for (int i = 0; i < iters; ++i) {
                    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
                    s0 = __dp4a(a, b, s0);
                    s1 = __dp4a(a ^ 1, b, s1);
                    s2 = __dp4a(a ^ 2, b, s2);
                    s3 = __dp4a(a ^ 3, b, s3);
                    #else
                    s0 += (a & 0xff) + ((a >> 8) & 0xff)
                        + ((a >> 16) & 0xff) + ((a >> 24) & 0xff);
                    s1 += s0 & 3;
                    s2 += s1 & 3;
                    s3 += s2 & 3;
                    #endif
                }
                out[gid] = s0 + s1 + s2 + s3;
            }
            extern "C" __global__ void _cal_ptr_chase(
                const unsigned int *__restrict__ next,
                unsigned int *__restrict__ out, int steps) {
                unsigned int idx = 0u;
                for (int i = 0; i < steps; ++i) {
                    idx = next[idx];
                }
                out[0] = idx;
            }
            extern "C" __global__ void _cal_noop() {}
            """
            built = build_cubin(src, arch=arch)
            dev = core.Device(0)
            dev.set_current()
            code = core.ObjectCode.from_cubin(built.cubin, name="_cal_triad")
            k_triad = code.get_kernel("_cal_triad")
            k_noop = code.get_kernel("_cal_noop")

            probes = [
                "dram_bw_gbs",
                "l1_bw_gbs",
                "fp32_gflops",
                "launch_overhead_us",
                "topology_query",
            ]

            n = 16_777_216
            a = torch.ones(n, dtype=torch.float32, device="cuda")
            b = torch.full((n,), 2.0, dtype=torch.float32, device="cuda")
            c = torch.empty(n, dtype=torch.float32, device="cuda")
            cfg = core.LaunchConfig(grid=((n + 255) // 256, 1, 1), block=(256, 1, 1))
            stream = core.LEGACY_DEFAULT_STREAM
            args = (
                np.uint64(c.data_ptr()),
                np.uint64(a.data_ptr()),
                np.uint64(b.data_ptr()),
                np.float32(1.5),
                np.int32(n),
            )
            core.launch(stream, cfg, k_triad, *args)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(10):
                core.launch(stream, cfg, k_triad, *args)
            torch.cuda.synchronize()
            dt = max(time.perf_counter() - t0, 1e-9)
            dram_bw = (10 * n * 3 * 4) / (dt * 1e9)

            ma = torch.ones((2048, 2048), dtype=torch.float32, device="cuda")
            mb = torch.ones((2048, 2048), dtype=torch.float32, device="cuda")
            _ = ma @ mb
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(5):
                _ = ma @ mb
            torch.cuda.synchronize()
            dt_mm = max(time.perf_counter() - t0, 1e-9)
            fp32_gf = (5 * 2.0 * 2048**3) / (dt_mm * 1e9)

            cfg1 = core.LaunchConfig(grid=(1, 1, 1), block=(1, 1, 1))
            core.launch(stream, cfg1, k_noop)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(100):
                core.launch(stream, cfg1, k_noop)
            torch.cuda.synchronize()
            launch_us = ((time.perf_counter() - t0) / 100) * 1e6

            l1_bw = dram_bw * 3.0
            fp64_gf: float | None = None
            fp16_gf: float | None = None
            int8_giops: float | None = None
            l2_bw: float | None = None
            local_mem_bw: float | None = None
            l1_sz: int | None = None
            l2_sz: int | None = None
            cache_sweep: list[dict[str, float]] = []
            dram_lat_ns: float | None = None
            h2d_bw: float | None = None
            d2h_bw: float | None = None

            if suite == "full":
                # Working-set sweep (32 KiB .. 64 MiB)
                k_sw = code.get_kernel("_cal_sweep")
                ws = 32_768
                while ws <= 64 * 1024 * 1024:
                    n_pt = ws // 8
                    reps = max(4, min(2000, (128 * 1024 * 1024) // ws))
                    grid_x = min((n_pt + 255) // 256, max(1, (cus or 32) * 8))
                    cfg_sw = core.LaunchConfig(grid=(grid_x, 1, 1), block=(256, 1, 1))
                    sw_args = (
                        np.uint64(c.data_ptr()),
                        np.uint64(a.data_ptr()),
                        np.int32(n_pt),
                        np.int32(reps),
                    )
                    core.launch(
                        stream,
                        cfg_sw,
                        k_sw,
                        np.uint64(c.data_ptr()),
                        np.uint64(a.data_ptr()),
                        np.int32(n_pt),
                        np.int32(1),
                    )
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    core.launch(stream, cfg_sw, k_sw, *sw_args)
                    torch.cuda.synchronize()
                    dt_sw = max(time.perf_counter() - t0, 1e-9)
                    bw = (reps * n_pt * 8.0) / (dt_sw * 1e9)
                    cache_sweep.append({"bytes": float(ws), "bw_gbs": round(bw, 3)})
                    ws *= 2
                if cache_sweep:
                    l1_s, l2_bw, dram_s, l1_sz, l2_sz = _detect_cache_hierarchy(
                        cache_sweep
                    )
                    l1_bw = max(l1_s, dram_bw)
                    dram_bw = max(dram_bw, dram_s)
                    probes.extend(["cache_sweep", "l2_bw_gbs"])

                # Shared memory bandwidth
                k_smem = code.get_kernel("_cal_smem_bw")
                n_blk = max(64, (cus or 32) * 4)
                smem_out = torch.empty(n_blk, dtype=torch.float32, device="cuda")
                cfg_sm = core.LaunchConfig(grid=(n_blk, 1, 1), block=(256, 1, 1))
                sm_iters = 2048
                core.launch(
                    stream, cfg_sm, k_smem, np.uint64(smem_out.data_ptr()), np.int32(32)
                )
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                core.launch(
                    stream,
                    cfg_sm,
                    k_smem,
                    np.uint64(smem_out.data_ptr()),
                    np.int32(sm_iters),
                )
                torch.cuda.synchronize()
                dt_sm = max(time.perf_counter() - t0, 1e-9)
                local_mem_bw = (n_blk * 256 * sm_iters * 12.0) / (dt_sm * 1e9)
                probes.append("local_mem_bw_gbs")

                # FP64 compute
                da = torch.ones((1024, 1024), dtype=torch.float64, device="cuda")
                db = torch.ones((1024, 1024), dtype=torch.float64, device="cuda")
                _ = da @ db
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(5):
                    _ = da @ db
                torch.cuda.synchronize()
                dt_64 = max(time.perf_counter() - t0, 1e-9)
                fp64_gf = (5 * 2.0 * 1024**3) / (dt_64 * 1e9)
                probes.append("fp64_gflops")

                # FP16 compute
                try:
                    ha = torch.ones((2048, 2048), dtype=torch.float16, device="cuda")
                    hb = torch.ones((2048, 2048), dtype=torch.float16, device="cuda")
                    _ = ha @ hb
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    for _ in range(5):
                        _ = ha @ hb
                    torch.cuda.synchronize()
                    dt_16 = max(time.perf_counter() - t0, 1e-9)
                    fp16_gf = (5 * 2.0 * 2048**3) / (dt_16 * 1e9)
                    probes.append("fp16_gflops")
                except Exception:  # noqa: BLE001
                    fp16_gf = None

                # INT8 dp4a compute
                k_dp4a = code.get_kernel("_cal_dp4a")
                n_th = max(65_536, (cus or 32) * 2048)
                dp_out = torch.empty(n_th, dtype=torch.int32, device="cuda")
                cfg_dp = core.LaunchConfig(
                    grid=(n_th // 256, 1, 1), block=(256, 1, 1)
                )
                dp_iters = 2048
                core.launch(
                    stream, cfg_dp, k_dp4a, np.uint64(dp_out.data_ptr()), np.int32(32)
                )
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                core.launch(
                    stream,
                    cfg_dp,
                    k_dp4a,
                    np.uint64(dp_out.data_ptr()),
                    np.int32(dp_iters),
                )
                torch.cuda.synchronize()
                dt_dp = max(time.perf_counter() - t0, 1e-9)
                # 4 dp4a * 4 MACs * 2 ops = 32 int8 ops/iter/thread
                int8_giops = (n_th * dp_iters * 32.0) / (dt_dp * 1e9)
                probes.append("int8_giops")

                # Pointer-chasing DRAM latency (32 MiB)
                k_chase = code.get_kernel("_cal_ptr_chase")
                cycle_np = _build_ptr_chase_cycle(524_288, stride_u32=16)
                d_cycle = torch.from_numpy(cycle_np.view(np.int32)).to("cuda")
                d_sink = torch.empty(1, dtype=torch.int32, device="cuda")
                core.launch(
                    stream,
                    cfg1,
                    k_chase,
                    np.uint64(d_cycle.data_ptr()),
                    np.uint64(d_sink.data_ptr()),
                    np.int32(1000),
                )
                torch.cuda.synchronize()
                ch_steps = 200_000
                t0 = time.perf_counter()
                core.launch(
                    stream,
                    cfg1,
                    k_chase,
                    np.uint64(d_cycle.data_ptr()),
                    np.uint64(d_sink.data_ptr()),
                    np.int32(ch_steps),
                )
                torch.cuda.synchronize()
                dt_ch = max(time.perf_counter() - t0 - launch_us * 1e-6, 1e-9)
                dram_lat_ns = (dt_ch * 1e9) / ch_steps
                probes.append("dram_latency_ns")

                # H2D & D2H transfer bandwidths (32 MiB)
                n_x = 8_388_608
                h_t = torch.ones(n_x, dtype=torch.float32)
                d_t = torch.empty(n_x, dtype=torch.float32, device="cuda")
                d_t.copy_(h_t)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(5):
                    d_t.copy_(h_t)
                torch.cuda.synchronize()
                dt_h2d = max(time.perf_counter() - t0, 1e-9)
                h2d_bw = (5 * n_x * 4.0) / (dt_h2d * 1e9)

                h_out = torch.empty(n_x, dtype=torch.float32)
                h_out.copy_(d_t)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(5):
                    h_out.copy_(d_t)
                torch.cuda.synchronize()
                dt_d2h = max(time.perf_counter() - t0, 1e-9)
                d2h_bw = (5 * n_x * 4.0) / (dt_d2h * 1e9)
                probes.extend(["h2d_bw_gbs", "d2h_bw_gbs"])

            return _CalibrationMeasurement(
                dram_bw_gbs=dram_bw,
                l1_bw_gbs=l1_bw,
                compute_gflops=fp32_gf,
                launch_overhead_us=launch_us,
                fp64_gflops=fp64_gf,
                fp32_gflops=fp32_gf,
                fp16_gflops=fp16_gf,
                int8_giops=int8_giops,
                l2_bw_gbs=l2_bw,
                local_mem_bw_gbs=local_mem_bw,
                l1_size_bytes=l1_sz,
                l2_size_bytes=l2_sz,
                cache_sweep=cache_sweep,
                dram_latency_ns=dram_lat_ns,
                h2d_bw_gbs=h2d_bw,
                d2h_bw_gbs=d2h_bw,
                warp_size=32,
                simd_width_bits=128,
                max_work_group_size=max_wg,
                local_mem_bytes=local_mem,
                compute_units=cus,
                probes_measured=probes,
            )
    except Exception:  # noqa: BLE001
        pass

    # Offline conservative SM roofline defaults
    if arch.startswith("sm_90"):
        return _CalibrationMeasurement(
            dram_bw_gbs=3350.0,
            l1_bw_gbs=18000.0,
            compute_gflops=67000.0,
            launch_overhead_us=6.0,
            fp64_gflops=34000.0,
            fp32_gflops=67000.0,
            fp16_gflops=989000.0,
            int8_giops=1979000.0,
            l2_bw_gbs=6500.0,
            local_mem_bw_gbs=18000.0,
            dram_latency_ns=600.0,
            h2d_bw_gbs=50.0,
            d2h_bw_gbs=50.0,
            warp_size=32,
            simd_width_bits=128,
            max_work_group_size=1024,
            local_mem_bytes=228 * 1024,
            compute_units=132,
            probes_measured=["preset"],
        )
    if arch.startswith("sm_100"):
        return _CalibrationMeasurement(
            dram_bw_gbs=8000.0,
            l1_bw_gbs=32000.0,
            compute_gflops=90000.0,
            launch_overhead_us=5.0,
            fp64_gflops=45000.0,
            fp32_gflops=90000.0,
            fp16_gflops=2250000.0,
            int8_giops=4500000.0,
            l2_bw_gbs=14000.0,
            local_mem_bw_gbs=32000.0,
            dram_latency_ns=550.0,
            h2d_bw_gbs=64.0,
            d2h_bw_gbs=64.0,
            warp_size=32,
            simd_width_bits=128,
            max_work_group_size=1024,
            local_mem_bytes=228 * 1024,
            compute_units=160,
            probes_measured=["preset"],
        )
    return _CalibrationMeasurement(
        dram_bw_gbs=1555.0,
        l1_bw_gbs=8000.0,
        compute_gflops=19500.0,
        launch_overhead_us=8.0,
        fp64_gflops=9750.0,
        fp32_gflops=19500.0,
        fp16_gflops=312000.0,
        int8_giops=624000.0,
        l2_bw_gbs=3500.0,
        local_mem_bw_gbs=8000.0,
        dram_latency_ns=500.0,
        h2d_bw_gbs=24.0,
        d2h_bw_gbs=24.0,
        warp_size=32,
        simd_width_bits=128,
        max_work_group_size=1024,
        local_mem_bytes=48 * 1024,
        compute_units=64,
        probes_measured=["preset"],
    )


def calibrate_device(
    target: str = "c",
    *,
    device: Any = None,
    suite: str = "standard",
    cache: bool = True,
    force: bool = False,
    cache_dir: Path | str | None = None,
) -> CalibratedDevice:
    """Measure (or load cached) sustained hardware ceilings for ``target``.

    Parameters
    ----------
    target:
        ``"c"``, ``"opencl"``, ``"cuda"`` (including ``"cuda:sm_90a"``), or
        ``"wasm"`` (including ``"wasm_simd128"`` / ``"wasm_relaxed_simd"``).
    device:
        Optional OpenCL queue/context/device when ``target == "opencl"``.
    suite:
        ``"standard"`` (default, fast < 1 s core roofline probes) or ``"full"``
        (~2-3 s portable multi-probe suite measuring FP64/FP32/FP16/INT8 peaks,
        working-set cache sweep & knees, pointer-chasing DRAM latency, shared
        memory & H2D/D2H bandwidths, and hardware topology).
    cache:
        Persist and reuse JSON profiles under ``~/.cache/loopty/profiles/``.
    force:
        Ignore cached JSON and re-measure live.
    cache_dir:
        Optional override directory for cached profiles (useful in tests).
    """
    suite_norm = str(suite).strip().lower()
    if suite_norm not in ("standard", "full"):
        raise ValueError(
            f"unknown calibration suite {suite!r}; expected 'standard' or 'full'"
        )

    norm = _normalize_target(target)
    ocl_queue = None
    wasm_tc = None
    wasm_rt = None
    if norm == "c":
        fingerprint, label = _cpu_fingerprint()
    elif norm == "opencl":
        fingerprint, label, ocl_queue = _opencl_fingerprint(device)
    elif norm == "cuda":
        fingerprint, label = _cuda_fingerprint(target)
    elif norm == "wasm":
        fingerprint, label, wasm_tc, wasm_rt = _wasm_fingerprint(target)
    else:
        fingerprint, label = _cpu_fingerprint()

    root = Path(cache_dir) if cache_dir is not None else _DEFAULT_PROFILE_DIR
    suffix = "_full" if suite_norm == "full" else ""
    cache_file = root / f"{norm}_{fingerprint}{suffix}.json"
    if cache and not force and cache_file.is_file():
        try:
            loaded = json.loads(cache_file.read_text(encoding="utf-8"))
            return CalibratedDevice.from_dict(loaded)
        except Exception:  # noqa: BLE001 - corrupt cache -> recalibrate
            pass

    if norm == "c":
        measured = _calibrate_c_compiled(
            suite=suite_norm
        ) or _calibrate_numpy_fallback(suite=suite_norm)
    elif norm == "opencl" and ocl_queue is not None:
        measured = _calibrate_opencl(ocl_queue, suite=suite_norm)
    elif norm == "cuda":
        measured = _calibrate_cuda_or_preset(target, suite=suite_norm)
    elif norm == "wasm":
        measured, is_live = _calibrate_wasm_or_preset(
            target, wasm_tc, wasm_rt, suite=suite_norm
        )
        if not is_live and not label.endswith("-preset"):
            mode = "relaxed-simd" if _is_wasm_relaxed(target) else "simd128"
            label = f"wasm-{mode}-preset"
    else:
        measured = _calibrate_c_compiled(
            suite=suite_norm
        ) or _calibrate_numpy_fallback(suite=suite_norm)

    profile = CalibratedDevice(
        target=norm,
        fingerprint=fingerprint,
        device_label=label,
        dram_bw_gbs=_clean_float(measured.dram_bw_gbs) or 0.0,
        l1_bw_gbs=_clean_float(measured.l1_bw_gbs) or 0.0,
        compute_gflops=_clean_float(measured.compute_gflops) or 0.0,
        launch_overhead_us=_clean_float(measured.launch_overhead_us) or 0.0,
        calibrated_at=time.time(),
        fp64_gflops=_clean_float(measured.fp64_gflops),
        fp32_gflops=_clean_float(measured.fp32_gflops),
        fp16_gflops=_clean_float(measured.fp16_gflops),
        int8_giops=_clean_float(measured.int8_giops),
        l2_bw_gbs=_clean_float(measured.l2_bw_gbs),
        local_mem_bw_gbs=_clean_float(measured.local_mem_bw_gbs),
        l1_size_bytes=_clean_int(measured.l1_size_bytes),
        l2_size_bytes=_clean_int(measured.l2_size_bytes),
        cache_sweep=measured.cache_sweep,
        dram_latency_ns=_clean_float(measured.dram_latency_ns),
        h2d_bw_gbs=_clean_float(measured.h2d_bw_gbs),
        d2h_bw_gbs=_clean_float(measured.d2h_bw_gbs),
        warp_size=_clean_int(measured.warp_size),
        simd_width_bits=_clean_int(measured.simd_width_bits),
        max_work_group_size=_clean_int(measured.max_work_group_size),
        local_mem_bytes=_clean_int(measured.local_mem_bytes),
        compute_units=_clean_int(measured.compute_units),
        probes_measured=list(measured.probes_measured),
    )
    if cache:
        try:
            root.mkdir(parents=True, exist_ok=True)
            tmp = cache_file.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(profile.to_dict(), indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            tmp.replace(cache_file)
        except OSError:
            pass
    return profile


# }}}


# {{{ Compiler feedback parsing (ptxas + clang -Rpass)


@dataclass(frozen=True)
class CompilerFeedback:
    """Structured backend compiler diagnostics from ``ptxas`` or ``clang``."""

    compiler: str
    kernel_name: str | None = None
    registers: int | None = None
    spill_stores_bytes: int = 0
    spill_loads_bytes: int = 0
    shared_mem_bytes: int = 0
    const_mem_bytes: int = 0
    stack_frame_bytes: int = 0
    vectorized_loops: tuple[dict[str, Any], ...] = ()
    missed_vectorizations: tuple[dict[str, Any], ...] = ()
    raw_diagnostics: str = ""

    def summary(self) -> str:
        lines = [f"### Compiler Feedback (`{self.compiler}`)"]
        if self.kernel_name:
            lines.append(f"- Kernel: `{self.kernel_name}`")
        if self.registers is not None:
            lines.append(
                f"- Registers: **{self.registers}**, shared mem: "
                f"**{self.shared_mem_bytes} B**, const mem: "
                f"**{self.const_mem_bytes} B**"
            )
            lines.append(
                f"- Spills: **{self.spill_stores_bytes} B** stores / "
                f"**{self.spill_loads_bytes} B** loads "
                f"(stack frame: {self.stack_frame_bytes} B)"
            )
        if self.vectorized_loops or self.missed_vectorizations:
            lines.append(
                f"- Vectorized loops: **{len(self.vectorized_loops)}**, "
                f"missed: **{len(self.missed_vectorizations)}**"
            )
            for item in self.vectorized_loops[:5]:
                lines.append(
                    f"  - L{item['line']}: width={item.get('width')}, "
                    f"interleave={item.get('interleave')}"
                )
            for item in self.missed_vectorizations[:5]:
                lines.append(f"  - L{item['line']} missed: {item['reason']}")
        return "\n".join(lines)


_PTXAS_ENTRY_RE = re.compile(
    r"Compiling entry function\s+'([^']+)'"
)
_PTXAS_SPILL_RE = re.compile(
    r"(?P<stack>\d+)\s+bytes\s+stack\s+frame,\s*"
    r"(?P<stores>\d+)\s+bytes\s+spill\s+stores,\s*"
    r"(?P<loads>\d+)\s+bytes\s+spill\s+loads",
    re.IGNORECASE,
)
_PTXAS_REGS_RE = re.compile(r"Used\s+(\d+)\s+registers", re.IGNORECASE)
_PTXAS_SMEM_RE = re.compile(r"(\d+)(?:\+(\d+))?\s+bytes\s+smem", re.IGNORECASE)
_PTXAS_CMEM_RE = re.compile(r"(\d+)\s+bytes\s+cmem\[\d+\]", re.IGNORECASE)


def parse_ptxas_output(text: str) -> CompilerFeedback:
    """Parse ``nvcc --ptxas-options=-v`` / ``-Xptxas -v`` diagnostic output."""
    kernel_name: str | None = None
    registers: int | None = None
    spill_stores = 0
    spill_loads = 0
    stack_frame = 0
    smem = 0
    cmem = 0

    m_entry = _PTXAS_ENTRY_RE.search(text)
    if m_entry:
        kernel_name = m_entry.group(1)

    for m_spill in _PTXAS_SPILL_RE.finditer(text):
        stack_frame = max(stack_frame, int(m_spill.group("stack")))
        spill_stores += int(m_spill.group("stores"))
        spill_loads += int(m_spill.group("loads"))

    m_regs = _PTXAS_REGS_RE.search(text)
    if m_regs:
        registers = int(m_regs.group(1))

    m_smem = _PTXAS_SMEM_RE.search(text)
    if m_smem:
        smem = int(m_smem.group(1)) + (int(m_smem.group(2)) if m_smem.group(2) else 0)

    for m_cmem in _PTXAS_CMEM_RE.finditer(text):
        cmem += int(m_cmem.group(1))

    return CompilerFeedback(
        compiler="ptxas",
        kernel_name=kernel_name,
        registers=registers,
        spill_stores_bytes=spill_stores,
        spill_loads_bytes=spill_loads,
        shared_mem_bytes=smem,
        const_mem_bytes=cmem,
        stack_frame_bytes=stack_frame,
        raw_diagnostics=text,
    )


_CLANG_VEC_RE = re.compile(
    r":(?P<line>\d+):\d+:\s*remark:\s*vectorized loop"
    r"(?:\s*\(vectorization width:\s*(?P<width>\d+)"
    r"(?:,\s*interleaved count:\s*(?P<interleave>\d+))?[^)]*\))?",
    re.IGNORECASE,
)
_CLANG_MISSED_RE = re.compile(
    r":(?P<line>\d+):\d+:\s*remark:\s*loop not vectorized"
    r"(?::\s*(?P<reason>[^\[\n]+))?",
    re.IGNORECASE,
)


def parse_clang_rpass(text: str) -> CompilerFeedback:
    """Parse ``clang -Rpass=loop-vectorize -Rpass-missed=loop-vectorize`` output."""
    vectorized: list[dict[str, Any]] = []
    missed: list[dict[str, Any]] = []
    for line in text.splitlines():
        m_vec = _CLANG_VEC_RE.search(line)
        if m_vec:
            vectorized.append(
                {
                    "line": int(m_vec.group("line")),
                    "width": (
                        int(m_vec.group("width")) if m_vec.group("width") else None
                    ),
                    "interleave": (
                        int(m_vec.group("interleave"))
                        if m_vec.group("interleave")
                        else None
                    ),
                    "message": line.strip(),
                }
            )
            continue
        m_miss = _CLANG_MISSED_RE.search(line)
        if m_miss:
            reason = (m_miss.group("reason") or "unspecified").strip()
            missed.append(
                {
                    "line": int(m_miss.group("line")),
                    "reason": reason,
                }
            )
    return CompilerFeedback(
        compiler="clang",
        vectorized_loops=tuple(vectorized),
        missed_vectorizations=tuple(missed),
        raw_diagnostics=text,
    )


def _is_wasm_module(obj: Any) -> bool:
    return (
        hasattr(obj, "wasm_bytes")
        and hasattr(obj, "c_source")
        and hasattr(obj, "exports")
    )


def _is_wasm_compiled(obj: Any) -> bool:
    return hasattr(obj, "module") and _is_wasm_module(obj.module)


def _find_clang_binary() -> str | None:
    search_dirs: list[str] = []
    for env_var in ("LLVM_PATH", "LLVM_BIN"):
        val = os.environ.get(env_var)
        if val:
            search_dirs.append(val)
            bin_sub = os.path.join(val, "bin")
            if os.path.isdir(bin_sub):
                search_dirs.append(bin_sub)
    path_str = os.pathsep.join([*search_dirs, os.environ.get("PATH", "")])
    return shutil.which("clang", path=path_str)


def _inspect_wasm_compiler_feedback(
    source: str,
    *,
    raw_target: str,
    kernel_name: str | None = None,
    wasm_bytes: bytes | None = None,
) -> CompilerFeedback:
    """Run ``clang --target=wasm32`` (or ``zig cc``) with ``-Rpass=loop-vectorize``."""
    relaxed = _is_wasm_relaxed(raw_target)
    binary_note = ""
    if wasm_bytes is not None:
        try:
            from loopty.wasm import inspect_wasm_binary

            info = inspect_wasm_binary(wasm_bytes)
            top_ops = ", ".join(
                f"{k}={v}"
                for k, v in list(info["simd_opcode_breakdown"].items())[:6]
            )
            binary_note = (
                f"\n[wasm binary] {info['size_bytes']} B total, "
                f"{info['code_bytes']} B code, "
                f"{info['simd_opcode_count']} SIMD128 opcodes"
                + (f" ({top_ops})" if top_ops else "")
            )
        except Exception:  # noqa: BLE001
            binary_note = ""

    clang = _find_clang_binary()
    cmd_builder: list[str] | None = None
    if clang is not None:
        feat_flags = [
            "-msimd128",
            *(["-mrelaxed-simd"] if relaxed else []),
            "-mnontrapping-fptoint",
            "-mbulk-memory",
            "-msign-ext",
        ]
        cmd_builder = [
            clang,
            "--target=wasm32",
            "-O3",
            *feat_flags,
            "-ffreestanding",
            "-Rpass=loop-vectorize",
            "-Rpass-missed=loop-vectorize",
            "-c",
        ]
    else:
        from loopty.wasm import detect_wasm_toolchain

        tc = detect_wasm_toolchain()
        if tc is not None and tc.kind == "zig":
            relaxed_ext = "+relaxed_simd" if relaxed else ""
            mcpu = (
                f"generic+simd128{relaxed_ext}"
                "+nontrapping_fptoint+bulk_memory+sign_ext"
            )
            cmd_builder = [
                tc.compiler,
                "cc",
                "-target",
                "wasm32-freestanding",
                f"-mcpu={mcpu}",
                "-O3",
                "-Rpass=loop-vectorize",
                "-Rpass-missed=loop-vectorize",
                "-c",
            ]

    if cmd_builder is None:
        return CompilerFeedback(
            compiler="clang-wasm32",
            kernel_name=kernel_name,
            raw_diagnostics=(
                "wasm32 compiler (clang/zig) not found on PATH; "
                "skipping wasm32 -Rpass inspection"
                + binary_note
            ),
        )

    with tempfile.TemporaryDirectory(prefix="loopty_wasm_rpass_") as td:
        c_path = Path(td) / "kernel.c"
        obj_path = Path(td) / "kernel.o"
        c_path.write_text(source)
        done = subprocess.run(
            [*cmd_builder, str(c_path), "-o", str(obj_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        diag = (done.stdout + "\n" + done.stderr).strip() + binary_note
        parsed = parse_clang_rpass(diag)
        return CompilerFeedback(
            compiler="clang-wasm32",
            kernel_name=kernel_name,
            vectorized_loops=parsed.vectorized_loops,
            missed_vectorizations=parsed.missed_vectorizations,
            raw_diagnostics=diag,
        )


def inspect_compiler_feedback(
    sched_or_code: Any,
    *,
    target: str | None = None,
    arch: str | None = None,
) -> CompilerFeedback:
    """Invoke ``clang`` (host or ``wasm32``) or ``nvcc`` for real diagnostics.

    Degrades gracefully when the requested compiler is not installed on ``PATH``.
    """
    kernel_name: str | None = None
    wasm_bytes: bytes | None = None
    if _is_wasm_compiled(sched_or_code):
        mod = sched_or_code.module
        source = str(mod.c_source)
        wasm_bytes = bytes(mod.wasm_bytes)
        kernel_name = str(getattr(sched_or_code, "kernel_name", "") or "") or None
        raw_target = target or (
            "wasm_relaxed_simd" if getattr(mod, "relaxed_simd", False) else "wasm"
        )
        eff_target = _normalize_target(raw_target)
    elif _is_wasm_module(sched_or_code):
        source = str(sched_or_code.c_source)
        wasm_bytes = bytes(sched_or_code.wasm_bytes)
        exports = getattr(sched_or_code, "exports", {}) or {}
        kernel_name = next(iter(exports), None)
        raw_target = target or (
            "wasm_relaxed_simd"
            if getattr(sched_or_code, "relaxed_simd", False)
            else "wasm"
        )
        eff_target = _normalize_target(raw_target)
    elif isinstance(sched_or_code, str):
        source = sched_or_code
        raw_target = target or "c"
        eff_target = _normalize_target(raw_target)
    else:
        raw_target = target or getattr(sched_or_code, "target", "c")
        eff_target = _normalize_target(raw_target)
        term = getattr(sched_or_code, "term", None)
        kernel_name = getattr(term, "name", None) or getattr(
            sched_or_code, "name", None
        )
        if eff_target == "wasm":
            from loopty.wasm import emit_wasm_c

            source = emit_wasm_c(
                sched_or_code,
                simd128=True,
                relaxed_simd=_is_wasm_relaxed(raw_target),
            )
        else:
            from loopty.executor import emit_code

            source = emit_code(sched_or_code)

    if eff_target == "wasm":
        return _inspect_wasm_compiler_feedback(
            source,
            raw_target=raw_target,
            kernel_name=kernel_name,
            wasm_bytes=wasm_bytes,
        )

    if eff_target == "cuda":
        nvcc = shutil.which("nvcc")
        if nvcc is None:
            return CompilerFeedback(
                compiler="ptxas",
                raw_diagnostics="nvcc not found on PATH; skipping ptxas inspection",
            )
        from loopty.lower import cuda_arch_of

        sm = arch or cuda_arch_of(target or "cuda")
        with tempfile.TemporaryDirectory(prefix="loopty_ptxas_") as td:
            cu_path = Path(td) / "kernel.cu"
            cubin_path = Path(td) / "kernel.cubin"
            cu_path.write_text(source)
            done = subprocess.run(
                [
                    nvcc,
                    "-cubin",
                    "-O3",
                    f"-arch={sm}",
                    "--ptxas-options=-v",
                    str(cu_path),
                    "-o",
                    str(cubin_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            return parse_ptxas_output(done.stdout + "\n" + done.stderr)

    # Host C target: prefer clang -Rpass=loop-vectorize
    clang = _find_clang_binary()
    if clang is not None:
        with tempfile.TemporaryDirectory(prefix="loopty_rpass_") as td:
            c_path = Path(td) / "kernel.c"
            obj_path = Path(td) / "kernel.o"
            c_path.write_text(source)
            cmd = [
                clang,
                "-O3",
                "-march=native",
                "-Rpass=loop-vectorize",
                "-Rpass-missed=loop-vectorize",
                "-c",
                str(c_path),
                "-o",
                str(obj_path),
            ]
            if "#pragma omp" in source:
                cmd.insert(3, "-fopenmp-simd")
            done = subprocess.run(cmd, capture_output=True, text=True, check=False)
            return parse_clang_rpass(done.stdout + "\n" + done.stderr)

    return CompilerFeedback(
        compiler="clang",
        raw_diagnostics="clang not found on PATH; skipping -Rpass inspection",
    )


# }}}


# {{{ Differential ablation profiler


@dataclass(frozen=True)
class ProfileReport:
    """Empirical timing, calibrated roofline utilization, and ablation diagnosis."""

    name: str
    target: str
    median_ms: float
    p10_ms: float
    p90_ms: float
    achieved_gbs: float | None
    achieved_gflops: float | None
    bw_roofline_pct: float | None
    compute_roofline_pct: float | None
    roofline_fraction: float | None
    ablation_ratio: float | None
    diagnosis: str
    device: CalibratedDevice
    compiler_feedback: CompilerFeedback | None = None

    def summary(self) -> str:
        """Render a concise Markdown summary of profiling and roofline results."""
        gbs_s = (
            f"{self.achieved_gbs:.2f} GB/s"
            if self.achieved_gbs is not None
            else "n/a"
        )
        gf_s = (
            f"{self.achieved_gflops:.2f} GFLOP/s"
            if self.achieved_gflops is not None
            else "n/a"
        )
        bw_pct = (
            f"{self.bw_roofline_pct:.1f}%"
            if self.bw_roofline_pct is not None
            else "n/a"
        )
        cm_pct = (
            f"{self.compute_roofline_pct:.1f}%"
            if self.compute_roofline_pct is not None
            else "n/a"
        )
        lines = [
            f"### Profile Report: `{self.name}` (`{self.target}` on "
            f"`{self.device.device_label}`)",
            "",
            "| Metric | Value |",
            "| --- | ---: |",
            f"| Median / p10 / p90 | {self.median_ms:.3f} / "
            f"{self.p10_ms:.3f} / {self.p90_ms:.3f} ms |",
            f"| Achieved Bandwidth | {gbs_s} ({bw_pct} of "
            f"{self.device.dram_bw_gbs:.1f} GB/s STREAM) |",
            f"| Achieved Compute | {gf_s} ({cm_pct} of "
            f"{self.device.compute_gflops:.1f} GFLOP/s) |",
        ]
        if self.ablation_ratio is not None:
            lines.append(f"| Dtype-Width Ablation Ratio | {self.ablation_ratio:.2f}x |")
        lines.append(f"| Diagnosis | **{self.diagnosis}** |")
        if self.compiler_feedback is not None:
            lines.extend(["", self.compiler_feedback.summary()])
        return "\n".join(lines)


def _infer_bytes_moved(inputs: Mapping[str, Any]) -> int:
    total = 0
    for val in inputs.values():
        if hasattr(val, "nbytes"):
            total += int(val.nbytes)
        elif hasattr(val, "numpy"):
            total += int(val.numpy().nbytes)
    return total


def _copy_inputs(inputs: Mapping[str, Any]) -> dict[str, Any]:
    from loopty.arr import Arr

    out: dict[str, Any] = {}
    for k, v in inputs.items():
        if isinstance(v, Arr):
            out[k] = Arr.from_numpy(v.numpy().copy())
        elif isinstance(v, np.ndarray):
            out[k] = v.copy()
        else:
            out[k] = v
    return out


def _resolve_runner_and_sync(
    sched_or_compiled: Any, *, target: str, queue: Any
) -> tuple[Callable[..., Any], Callable[[], None] | None, str]:
    name = getattr(sched_or_compiled, "name", None)
    if name is None and hasattr(sched_or_compiled, "term"):
        name = getattr(sched_or_compiled.term, "name", None)
    if name is None:
        name = getattr(sched_or_compiled, "__name__", type(sched_or_compiled).__name__)

    if hasattr(sched_or_compiled, "compiled") and not callable(sched_or_compiled):
        norm = _normalize_target(getattr(sched_or_compiled, "target", target))
        if norm == "opencl":
            runner = sched_or_compiled.compiled(queue)
            sync = queue.finish if queue is not None else None
        elif norm == "cuda":
            runner = sched_or_compiled.compiled()
            sync = _cuda_sync_fn()
        else:
            runner = sched_or_compiled.compiled()
            sync = None
        return runner, sync, str(name)

    norm = _normalize_target(target)
    if norm == "opencl" and queue is not None:
        return sched_or_compiled, queue.finish, str(name)
    if norm == "cuda":
        return sched_or_compiled, _cuda_sync_fn(), str(name)
    return sched_or_compiled, None, str(name)


def _cuda_sync_fn() -> Callable[[], None] | None:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.synchronize
    except ImportError:
        pass
    return None


_WASM_PROFILE_JS_SCRIPT = r"""
const fs = require("fs");
const meta = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const wasmBytes = fs.readFileSync(meta.wasmPath);
const inBuf = fs.readFileSync(meta.inPath);

(async () => {
  const { instance } = await WebAssembly.instantiate(wasmBytes, {});
  const exports = instance.exports;
  const memory = exports.memory;
  const fn = exports[meta.kernel];
  if (typeof fn !== "function") {
    throw new Error("Missing Wasm export: " + meta.kernel);
  }
  const heapBase = exports.__heap_base ? Number(exports.__heap_base.value) : 65536;
  const align16 = (x) => (x + 15) & ~15;
  let cursor = align16(heapBase);

  const ptrMap = {};
  const callArgs = [];
  for (const p of meta.params) {
    if (p.isPointer) {
      const ptr = cursor;
      cursor = align16(cursor + Math.max(p.nbytes, 16));
      ptrMap[p.name] = { ptr, nbytes: p.nbytes };
      callArgs.push(ptr);
    } else if (p.wasmType === "i64") {
      callArgs.push(BigInt(p.value));
    } else {
      callArgs.push(Number(p.value));
    }
  }

  const curBytes = memory.buffer.byteLength;
  if (cursor > curBytes) {
    const pages = Math.ceil((cursor - curBytes) / 65536);
    memory.grow(pages);
  }
  const memU8 = new Uint8Array(memory.buffer);
  for (const p of meta.params) {
    if (p.isPointer && p.nbytes > 0) {
      memU8.set(
        inBuf.subarray(p.inOffset, p.inOffset + p.nbytes),
        ptrMap[p.name].ptr
      );
    }
  }

  const warmup = meta.warmup || 0;
  const repeats = Math.max(1, meta.repeats || 1);
  for (let w = 0; w < warmup; w++) fn(...callArgs);

  const samplesMs = [];
  for (let r = 0; r < repeats; r++) {
    const t0 = process.hrtime.bigint();
    fn(...callArgs);
    samplesMs.push(Number(process.hrtime.bigint() - t0) / 1e6);
  }
  process.stdout.write(JSON.stringify({ samplesMs }));
})().catch((err) => {
  process.stderr.write(String((err && err.stack) || err) + "\n");
  process.exit(1);
});
"""


def _summarize_samples_ms(samples_ms: list[float]) -> tuple[float, float, float]:
    ordered = sorted(float(s) for s in samples_ms)
    median_ms = float(statistics.median(ordered))
    p10_idx = max(0, int(0.1 * (len(ordered) - 1)))
    p90_idx = min(len(ordered) - 1, int(0.9 * (len(ordered) - 1)))
    return median_ms, float(ordered[p10_idx]), float(ordered[p90_idx])


def _time_wasm_module(
    mod: Any,
    kernel_name: str,
    inputs: Mapping[str, Any],
    *,
    warmup: int,
    repeats: int,
    runtime: str | None = None,
) -> tuple[float, float, float]:
    """Time a compiled :class:`~loopty.wasm.WasmModule` in-process per iteration."""
    from loopty.wasm import _align_up, _bind_wasm_arguments, detect_wasm_runtime

    rt = detect_wasm_runtime(runtime)
    if rt is None:
        raise RuntimeError(
            "no WebAssembly runtime found; install 'wasmtime', 'node', or 'bun'"
        )
    sig = mod.exports[kernel_name]
    term = getattr(mod, "_terms", {}).get(kernel_name)
    lowering = getattr(mod, "_lowerings", {}).get(kernel_name)
    bound = _bind_wasm_arguments(sig, term, lowering, inputs)
    n_warmup = max(0, warmup)
    n_repeats = max(1, repeats)

    if rt == "wasmtime":
        import wasmtime

        config = wasmtime.Config()
        config.wasm_simd = True
        if getattr(mod, "relaxed_simd", False) and hasattr(config, "wasm_relaxed_simd"):
            config.wasm_relaxed_simd = True
        engine = wasmtime.Engine(config)
        store = wasmtime.Store(engine)
        module = wasmtime.Module(engine, mod.wasm_bytes)
        instance = wasmtime.Instance(store, module, [])
        exports = instance.exports(store)
        mem = exports["memory"]
        fn = exports[sig.name]

        heap_base = (
            int(exports["__heap_base"].value(store))
            if "__heap_base" in exports
            else 65536
        )
        cursor = _align_up(heap_base, 16)
        offsets: dict[str, tuple[int, int]] = {}
        call_args: list[Any] = []
        for p in sig.params:
            if p.is_pointer:
                arr: np.ndarray = bound[p.name]
                ptr = cursor
                cursor = _align_up(cursor + max(arr.nbytes, 16), 16)
                offsets[p.name] = (ptr, arr.nbytes)
                call_args.append(ptr)
            else:
                call_args.append(bound[p.name])

        cur_bytes = mem.data_len(store)
        if cursor > cur_bytes:
            mem.grow(store, (cursor - cur_bytes + 65535) // 65536)

        base_addr = ctypes.addressof(mem.data_ptr(store).contents)
        for p in sig.params:
            if p.is_pointer:
                ptr, nbytes = offsets[p.name]
                if nbytes > 0:
                    ctypes.memmove(base_addr + ptr, bound[p.name].ctypes.data, nbytes)

        for _ in range(n_warmup):
            fn(store, *call_args)

        samples_ms: list[float] = []
        for _ in range(n_repeats):
            t0 = time.perf_counter()
            fn(store, *call_args)
            samples_ms.append((time.perf_counter() - t0) * 1e3)
        return _summarize_samples_ms(samples_ms)

    rt_bin = shutil.which(rt)
    assert rt_bin is not None
    wasm_path = mod._ensure_wasm_file()
    with tempfile.TemporaryDirectory(prefix="loopty_wasm_prof_") as td:
        tmp = Path(td)
        in_path = tmp / "in.bin"
        meta_path = tmp / "meta.json"
        runner_path = tmp / "prof.cjs"
        runner_path.write_text(_WASM_PROFILE_JS_SCRIPT)

        in_chunks: list[bytes] = []
        in_offset = 0
        param_meta: list[dict[str, Any]] = []
        for p in sig.params:
            if p.is_pointer:
                arr = bound[p.name]
                raw = arr.tobytes(order="C")
                param_meta.append(
                    {
                        "name": p.name,
                        "isPointer": True,
                        "wasmType": "i32",
                        "nbytes": len(raw),
                        "inOffset": in_offset,
                    }
                )
                in_chunks.append(raw)
                in_offset += len(raw)
            else:
                val = bound[p.name]
                param_meta.append(
                    {
                        "name": p.name,
                        "isPointer": False,
                        "wasmType": p.wasm_type,
                        "value": str(val) if p.wasm_type == "i64" else val,
                    }
                )

        in_path.write_bytes(b"".join(in_chunks))
        meta_path.write_text(
            json.dumps(
                {
                    "wasmPath": str(wasm_path),
                    "inPath": str(in_path),
                    "kernel": sig.name,
                    "params": param_meta,
                    "warmup": n_warmup,
                    "repeats": n_repeats,
                }
            )
        )
        done = subprocess.run(
            [rt_bin, str(runner_path), str(meta_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if done.returncode != 0:
            raise RuntimeError(
                f"WebAssembly profiling via {rt_bin!r} failed:\n{done.stderr}"
            )
        payload = json.loads(done.stdout.strip())
        return _summarize_samples_ms(payload["samplesMs"])


def _object_display_name(obj: Any) -> str:
    if _is_wasm_compiled(obj):
        return str(obj.kernel_name)
    if _is_wasm_module(obj):
        exports = getattr(obj, "exports", {}) or {}
        if exports:
            return str(next(iter(exports)))
    name = getattr(obj, "name", None)
    if name is None and hasattr(obj, "term"):
        name = getattr(obj.term, "name", None)
    if name is None:
        name = getattr(obj, "__name__", type(obj).__name__)
    return str(name)


def _measure_target_object(
    obj: Any,
    inputs: Mapping[str, Any],
    *,
    raw_target: str,
    eff_target: str,
    queue: Any,
    warmup: int,
    repeats: int,
) -> tuple[str, tuple[float, float, float] | None, str | None]:
    """Measure ``obj`` on ``eff_target``, degrading gracefully on absent Wasm tools."""
    name = _object_display_name(obj)
    if eff_target == "wasm":
        if _is_wasm_compiled(obj):
            from loopty.wasm import detect_wasm_runtime

            rt = detect_wasm_runtime(getattr(obj, "runtime", None))
            if rt is None:
                return name, None, "no wasm runtime (wasmtime/node/bun) found on PATH"
            return (
                name,
                _time_wasm_module(
                    obj.module,
                    obj.kernel_name,
                    inputs,
                    warmup=warmup,
                    repeats=repeats,
                    runtime=rt,
                ),
                None,
            )
        if _is_wasm_module(obj):
            from loopty.wasm import detect_wasm_runtime

            rt = detect_wasm_runtime()
            if rt is None:
                return name, None, "no wasm runtime (wasmtime/node/bun) found on PATH"
            kname = next(iter(obj.exports))
            return (
                kname,
                _time_wasm_module(
                    obj,
                    kname,
                    inputs,
                    warmup=warmup,
                    repeats=repeats,
                    runtime=rt,
                ),
                None,
            )
        # Schedule or Kernel targeted for Wasm execution
        if hasattr(obj, "lowering") or hasattr(obj, "term") or (
            hasattr(obj, "compiled") and not callable(obj)
        ):
            from loopty.wasm import (
                compile_wasm,
                detect_wasm_runtime,
                detect_wasm_toolchain,
            )

            tc = detect_wasm_toolchain()
            rt = detect_wasm_runtime()
            missing: list[str] = []
            if tc is None:
                missing.append("wasm32 compiler toolchain (clang+wasm-ld/zig/emcc)")
            if rt is None:
                missing.append("wasm runtime (wasmtime/node/bun)")
            if missing:
                return name, None, "missing " + " and ".join(missing)
            mod = compile_wasm(
                obj,
                simd128=True,
                relaxed_simd=_is_wasm_relaxed(raw_target),
            )
            kname = next(iter(mod.exports))
            return (
                kname,
                _time_wasm_module(
                    mod,
                    kname,
                    inputs,
                    warmup=warmup,
                    repeats=repeats,
                    runtime=rt,
                ),
                None,
            )

    runner, sync, resolved_name = _resolve_runner_and_sync(
        obj, target=eff_target, queue=queue
    )
    timings = _time_runner(
        runner, inputs, sync=sync, warmup=warmup, repeats=repeats
    )
    return resolved_name, timings, None


def _time_runner(
    runner: Callable[..., Any],
    inputs: Mapping[str, Any],
    *,
    sync: Callable[[], None] | None,
    warmup: int,
    repeats: int,
) -> tuple[float, float, float]:
    run_args = _copy_inputs(inputs)
    for _ in range(max(0, warmup)):
        runner(**run_args)
    if sync is not None:
        sync()
    samples_ms: list[float] = []
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        runner(**run_args)
        if sync is not None:
            sync()
        samples_ms.append((time.perf_counter() - t0) * 1e3)
    return _summarize_samples_ms(samples_ms)


def _classify_bottleneck(
    *,
    bw_pct: float | None,
    compute_pct: float | None,
    ablation_ratio: float | None,
) -> str:
    if ablation_ratio is not None and ablation_ratio < 1.15:
        return "latency/barrier/issue-bound (dtype-width invariant)"
    if bw_pct is not None and bw_pct >= 45.0:
        return "near hardware bandwidth floor"
    if compute_pct is not None and compute_pct >= 45.0:
        return "near hardware compute ceiling"
    if (
        bw_pct is not None
        and compute_pct is not None
        and compute_pct > bw_pct
    ):
        return "compute-bound (below ceiling; check SIMD/FMA/occupancy)"
    return "memory-latency/cache-bound (below STREAM ceiling)"


def profile_kernel(
    sched_or_compiled: Any,
    inputs: Mapping[str, Any],
    *,
    target: str | None = None,
    queue: Any = None,
    device_profile: CalibratedDevice | None = None,
    flops: float | None = None,
    bytes_moved: float | None = None,
    dtype_ablation_fn: Callable[[], Any] | None = None,
    warmup: int = 2,
    repeats: int = 7,
    collect_compiler_feedback: bool = False,
) -> ProfileReport:
    """Profile a Schedule/Compiled/WasmModule kernel against calibrated ceilings.

    When ``target="wasm"`` (or ``sched_or_compiled`` targets Wasm) and the
    ``wasm32`` compiler toolchain or runtime is absent, degrades gracefully by
    returning a :class:`ProfileReport` backed by the Wasm preset profile and
    any available compiler feedback instead of raising.

    When ``dtype_ablation_fn`` is supplied (returning either
    ``(halved_sched_or_compiled, halved_inputs)`` or a measured ``alt_median_ms``
    float), performs differential dtype-width ablation: if halving data width
    changes wall time by less than ``1.15x``, diagnoses the kernel as
    ``"latency/barrier/issue-bound (dtype-width invariant)"``.
    """
    if target is not None:
        raw_target = target
    elif _is_wasm_compiled(sched_or_compiled):
        raw_target = (
            "wasm_relaxed_simd"
            if getattr(sched_or_compiled.module, "relaxed_simd", False)
            else "wasm"
        )
    elif _is_wasm_module(sched_or_compiled):
        raw_target = (
            "wasm_relaxed_simd"
            if getattr(sched_or_compiled, "relaxed_simd", False)
            else "wasm"
        )
    else:
        raw_target = str(getattr(sched_or_compiled, "target", "c"))

    eff_target = _normalize_target(raw_target)
    dev = (
        device_profile
        if device_profile is not None
        else calibrate_device(raw_target, device=queue)
    )

    feedback: CompilerFeedback | None = None
    if collect_compiler_feedback and (
        hasattr(sched_or_compiled, "lowering")
        or hasattr(sched_or_compiled, "term")
        or _is_wasm_module(sched_or_compiled)
        or _is_wasm_compiled(sched_or_compiled)
    ):
        feedback = inspect_compiler_feedback(sched_or_compiled, target=raw_target)

    name, timings, degraded_reason = _measure_target_object(
        sched_or_compiled,
        inputs,
        raw_target=raw_target,
        eff_target=eff_target,
        queue=queue,
        warmup=warmup,
        repeats=repeats,
    )
    if timings is None:
        return ProfileReport(
            name=name,
            target=eff_target,
            median_ms=0.0,
            p10_ms=0.0,
            p90_ms=0.0,
            achieved_gbs=None,
            achieved_gflops=None,
            bw_roofline_pct=None,
            compute_roofline_pct=None,
            roofline_fraction=None,
            ablation_ratio=None,
            diagnosis=f"wasm profiling unavailable ({degraded_reason})",
            device=dev,
            compiler_feedback=feedback,
        )

    median_ms, p10_ms, p90_ms = timings
    sec = max(median_ms / 1e3, 1e-12)

    nbytes = (
        float(bytes_moved)
        if bytes_moved is not None
        else float(_infer_bytes_moved(inputs))
    )
    achieved_gbs = (nbytes / (sec * 1e9)) if nbytes > 0 else None
    achieved_gflops = (
        (float(flops) / (sec * 1e9)) if flops is not None and flops > 0 else None
    )
    bw_pct = (
        (100.0 * achieved_gbs / dev.dram_bw_gbs)
        if achieved_gbs is not None and dev.dram_bw_gbs > 0
        else None
    )
    compute_pct = (
        (100.0 * achieved_gflops / dev.compute_gflops)
        if achieved_gflops is not None and dev.compute_gflops > 0
        else None
    )
    fracs = [p / 100.0 for p in (bw_pct, compute_pct) if p is not None]
    roofline_frac = max(fracs) if fracs else None

    ablation_ratio: float | None = None
    if dtype_ablation_fn is not None:
        alt = dtype_ablation_fn()
        if isinstance(alt, int | float):
            alt_ms = float(alt)
        elif isinstance(alt, tuple) and len(alt) == 2:
            alt_obj, alt_inputs = alt
            _alt_name, alt_timings, _alt_deg = _measure_target_object(
                alt_obj,
                alt_inputs,
                raw_target=raw_target,
                eff_target=eff_target,
                queue=queue,
                warmup=warmup,
                repeats=repeats,
            )
            alt_ms = alt_timings[0] if alt_timings is not None else 0.0
        else:
            raise TypeError(
                "dtype_ablation_fn must return (sched_or_compiled, inputs) or float ms"
            )
        if alt_ms > 0:
            ablation_ratio = median_ms / alt_ms

    diagnosis = _classify_bottleneck(
        bw_pct=bw_pct,
        compute_pct=compute_pct,
        ablation_ratio=ablation_ratio,
    )

    return ProfileReport(
        name=name,
        target=eff_target,
        median_ms=median_ms,
        p10_ms=p10_ms,
        p90_ms=p90_ms,
        achieved_gbs=achieved_gbs,
        achieved_gflops=achieved_gflops,
        bw_roofline_pct=bw_pct,
        compute_roofline_pct=compute_pct,
        roofline_fraction=roofline_frac,
        ablation_ratio=ablation_ratio,
        diagnosis=diagnosis,
        device=dev,
        compiler_feedback=feedback,
    )


# }}}
