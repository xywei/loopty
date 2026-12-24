"""Self-calibrating empirical roofline profiler and compiler feedback ingestion.

Provides:
- :class:`CalibratedDevice` and :func:`calibrate_device`: portable microbenchmarks
  for ``"c"``, ``"opencl"``, ``"cuda"``, and ``"wasm"`` cached in
  ``~/.cache/loopty/profiles/``.
- :class:`CompilerFeedback`, :func:`parse_ptxas_output`, :func:`parse_clang_rpass`,
  and :func:`inspect_compiler_feedback`: backend diagnostics from ``nvcc``/``ptxas``
  and ``clang`` (host C and ``wasm32``).
- :class:`ProfileReport` and :func:`profile_kernel`: empirical timing, calibrated
  roofline utilization, and optional dtype-width differential ablation.

Core :mod:`loopty` module with zero top-level imports of ``loopy``, ``islpy``,
``pyopencl``, ``wasmtime``, ``torch``, or ``loopty.perf.tools``.
"""

from __future__ import annotations

import ctypes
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
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from loopty.backends.toolchain import C_FLAGS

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
    return round(f, digits) if math.isfinite(f) else None


def _clean_int(val: int | float | None) -> int | None:
    if val is None:
        return None
    i = int(val)
    return i if i >= 0 else None


def _fmt_bytes(n: int) -> str:
    for unit, div in (("MiB", 1 << 20), ("KiB", 1 << 10)):
        if n >= div:
            return f"{n // div} {unit}" if n % div == 0 else f"{n / div:.1f} {unit}"
    return f"{n} B"


def _sanitize_neutral_label(label: str) -> str:
    """Ensure a device label stays neutral (zero paths or control whitespace)."""
    return re.sub(r"[\r\n\t]+", " ", str(label)).strip() or "unknown-device"


@dataclass(frozen=True)
class CalibratedDevice:
    """Empirically measured hardware ceilings and topology for a target device."""

    target: str
    fingerprint: str
    device_label: str
    dram_bw_gbs: float
    l1_bw_gbs: float
    compute_gflops: float
    launch_overhead_us: float
    calibrated_at: float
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
    detected_l3_mib: float | None = None
    dram_probe_mib: float | None = None
    warp_size: int | None = None
    simd_width_bits: int | None = None
    max_work_group_size: int | None = None
    local_mem_bytes: int | None = None
    compute_units: int | None = None
    probes_measured: list[str] = field(default_factory=list)

    _OPT_FLOAT_FIELDS = (
        "fp64_gflops",
        "fp32_gflops",
        "fp16_gflops",
        "int8_giops",
        "l2_bw_gbs",
        "local_mem_bw_gbs",
        "dram_latency_ns",
        "h2d_bw_gbs",
        "d2h_bw_gbs",
        "detected_l3_mib",
        "dram_probe_mib",
    )
    _OPT_INT_FIELDS = (
        "l1_size_bytes",
        "l2_size_bytes",
        "warp_size",
        "simd_width_bits",
        "max_work_group_size",
        "local_mem_bytes",
        "compute_units",
    )

    def __post_init__(self) -> None:
        if self.fp32_gflops is None and self.compute_gflops > 0.0:
            object.__setattr__(self, "fp32_gflops", float(self.compute_gflops))
        elif self.fp32_gflops is not None and self.compute_gflops <= 0.0:
            object.__setattr__(self, "compute_gflops", float(self.fp32_gflops))
        if not isinstance(self.cache_sweep, list):
            pts = [
                {"bytes": float(p["bytes"]), "bw_gbs": float(p["bw_gbs"])}
                for p in self.cache_sweep
            ]
            object.__setattr__(self, "cache_sweep", pts)
        if not isinstance(self.probes_measured, list):
            object.__setattr__(
                self, "probes_measured", [str(p) for p in self.probes_measured]
            )

    @property
    def ridge_point(self) -> float:
        """Arithmetic intensity ridge point (FLOP/byte) = compute / DRAM BW."""
        return self.compute_gflops / self.dram_bw_gbs if self.dram_bw_gbs > 0 else 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a neutral RFC-8259 JSON-compatible dictionary."""
        fp32_val = (
            self.fp32_gflops
            if self.fp32_gflops is not None
            else (self.compute_gflops if self.compute_gflops > 0.0 else None)
        )
        cal_at = float(self.calibrated_at)
        out: dict[str, Any] = {
            "target": str(self.target),
            "fingerprint": str(self.fingerprint),
            "device_label": (
                _sanitize_neutral_label(self.device_label) if self.device_label else ""
            ),
            "dram_bw_gbs": _clean_float(self.dram_bw_gbs) or 0.0,
            "l1_bw_gbs": _clean_float(self.l1_bw_gbs) or 0.0,
            "compute_gflops": _clean_float(self.compute_gflops) or 0.0,
            "launch_overhead_us": _clean_float(self.launch_overhead_us) or 0.0,
            "calibrated_at": cal_at if math.isfinite(cal_at) else 0.0,
            "cache_sweep": [
                {"bytes": float(p["bytes"]), "bw_gbs": round(float(p["bw_gbs"]), 3)}
                for p in self.cache_sweep
                if math.isfinite(float(p.get("bytes", 0.0)))
                and math.isfinite(float(p.get("bw_gbs", 0.0)))
            ],
            "probes_measured": [str(p) for p in self.probes_measured],
        }
        for key in self._OPT_FLOAT_FIELDS:
            val = fp32_val if key == "fp32_gflops" else getattr(self, key)
            out[key] = _clean_float(val)
        for key in self._OPT_INT_FIELDS:
            out[key] = _clean_int(getattr(self, key))
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CalibratedDevice:
        """Deserialize from a dictionary (backwards-compatible with 8-field JSON)."""
        compute_gf = float(data["compute_gflops"])
        opt_kw: dict[str, Any] = {
            k: (
                (float(v) if math.isfinite(float(v)) else None)
                if (v := data.get(k)) is not None
                else None
            )
            for k in cls._OPT_FLOAT_FIELDS
        }
        if opt_kw["fp32_gflops"] is None and compute_gf > 0.0:
            opt_kw["fp32_gflops"] = compute_gf
        for k in cls._OPT_INT_FIELDS:
            opt_kw[k] = None if (v := data.get(k)) is None else int(v)
        return cls(
            target=str(data["target"]),
            fingerprint=str(data["fingerprint"]),
            device_label=str(data["device_label"]),
            dram_bw_gbs=float(data["dram_bw_gbs"]),
            l1_bw_gbs=float(data["l1_bw_gbs"]),
            compute_gflops=compute_gf,
            launch_overhead_us=float(data["launch_overhead_us"]),
            calibrated_at=float(data.get("calibrated_at", 0.0)),
            cache_sweep=[
                {"bytes": float(i["bytes"]), "bw_gbs": float(i["bw_gbs"])}
                for i in (data.get("cache_sweep") or [])
                if isinstance(i, Mapping) and "bytes" in i and "bw_gbs" in i
            ],
            probes_measured=[str(p) for p in (data.get("probes_measured") or [])],
            **opt_kw,
        )

    def save(self, path: Path | str) -> Path:
        """Persist this profile as neutral RFC-8259 JSON to ``path``."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n"
        out.write_text(text, encoding="utf-8")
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
        """Build a :class:`~loopty.perf.roofline.HardwareProfile` from measured
        ceilings."""
        from loopty.perf.roofline import _hardware_profile_from_calibrated

        tgt = str(target or self.target or "c")
        return _hardware_profile_from_calibrated(self, target=tgt)

    def summary(self) -> str:
        """Render a crisp Markdown hardware roofline card of calibrated ceilings."""
        fp32 = self.fp32_gflops if self.fp32_gflops is not None else self.compute_gflops
        lines = [
            f"### Calibrated Device (`{self.device_label}` / `{self.target}`)",
            "",
            "| Metric | Measured Value |",
            "| --- | ---: |",
            f"| DRAM/L2 STREAM Bandwidth | {self.dram_bw_gbs:.2f} GB/s |",
        ]
        if self.dram_probe_mib is not None and self.detected_l3_mib is not None:
            ratio_txt = (
                f" ({self.dram_probe_mib / self.detected_l3_mib:.1f}x L3)"
                if self.detected_l3_mib > 0.0
                else ""
            )
            lines.append(
                f"| DRAM Probe / Detected L3 | "
                f"{self.dram_probe_mib:.1f} MiB / {self.detected_l3_mib:.1f} MiB"
                f"{ratio_txt} |"
            )
        elif self.dram_probe_mib is not None:
            lines.append(f"| DRAM Probe Working Set | {self.dram_probe_mib:.1f} MiB |")
        elif self.detected_l3_mib is not None:
            lines.append(f"| Detected Total L3 | {self.detected_l3_mib:.1f} MiB |")
        if self.l2_bw_gbs is not None:
            l2_sz = f" ({_fmt_bytes(self.l2_size_bytes)})" if self.l2_size_bytes else ""
            lines.append(f"| L2 Cache Bandwidth{l2_sz} | {self.l2_bw_gbs:.2f} GB/s |")
        l1_sz = f" ({_fmt_bytes(self.l1_size_bytes)})" if self.l1_size_bytes else ""
        lines.append(f"| L1 Cache Bandwidth{l1_sz} | {self.l1_bw_gbs:.2f} GB/s |")
        if self.local_mem_bw_gbs is not None:
            lines.append(
                f"| Local/Shared Mem Bandwidth | {self.local_mem_bw_gbs:.2f} GB/s |"
            )
        if self.h2d_bw_gbs is not None or self.d2h_bw_gbs is not None:
            h2d = f"{self.h2d_bw_gbs:.2f}" if self.h2d_bw_gbs is not None else "n/a"
            d2h = f"{self.d2h_bw_gbs:.2f}" if self.d2h_bw_gbs is not None else "n/a"
            lines.append(f"| Host <-> Device (H2D / D2H) | {h2d} / {d2h} GB/s |")
        if self.fp64_gflops is not None:
            ratio = ""
            if fp32 > 0.0 and self.fp64_gflops > 0.0:
                inv = fp32 / self.fp64_gflops
                ratio = (
                    f" (1/{inv:.1f}x FP32)"
                    if inv >= 1.2
                    else f" ({self.fp64_gflops / fp32:.2f}x FP32)"
                )
            lines.append(
                f"| FP64 Compute Ceiling | {self.fp64_gflops:.2f} GFLOP/s{ratio} |"
            )
        lines.append(f"| FP32 Compute Ceiling | {fp32:.2f} GFLOP/s |")
        if self.fp16_gflops is not None:
            lines.append(f"| FP16 Compute Ceiling | {self.fp16_gflops:.2f} GFLOP/s |")
        if self.int8_giops is not None:
            lines.append(f"| INT8 Dot-Product Ceiling | {self.int8_giops:.2f} GIOP/s |")
        lines.append(f"| Ridge Point | {self.ridge_point:.2f} FLOP/B |")
        if self.dram_latency_ns is not None:
            bdp = (self.dram_bw_gbs * self.dram_latency_ns) / 1024.0
            lines.append(
                f"| DRAM Latency (Pointer-Chase) | "
                f"{self.dram_latency_ns:.1f} ns (BDP {bdp:.1f} KiB) |"
            )
        lines.append(f"| Launch/Sync Overhead | {self.launch_overhead_us:.2f} us |")
        topo_specs = (
            (self.compute_units, f"{self.compute_units} CU/threads"),
            (self.warp_size, f"warp/lanes={self.warp_size}"),
            (self.simd_width_bits, f"SIMD={self.simd_width_bits}-bit"),
            (self.max_work_group_size, f"max_wg={self.max_work_group_size}"),
            (
                self.local_mem_bytes,
                f"local_mem={_fmt_bytes(self.local_mem_bytes)}"
                if self.local_mem_bytes is not None
                else "",
            ),
        )
        topo = [txt for val, txt in topo_specs if val is not None]
        if topo:
            lines.append(f"| Hardware Topology | {', '.join(topo)} |")
        if self.cache_sweep:
            ws0 = _fmt_bytes(int(self.cache_sweep[0]["bytes"]))
            ws1 = _fmt_bytes(int(self.cache_sweep[-1]["bytes"]))
            lines.append(
                f"| Working-Set Sweep | {len(self.cache_sweep)} pts ({ws0} .. {ws1}) |"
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
    detected_l3_mib: float | None = None
    dram_probe_mib: float | None = None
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
    peak_idx = next(
        (
            i
            for i, p in enumerate(pts)
            if p["bytes"] <= 32_768 and float(p["bw_gbs"]) >= l1_bw * 0.999
        ),
        0,
    )
    l1_size: int | None = None
    for idx in range(peak_idx + 1, len(pts)):
        if int(pts[idx]["bytes"]) > 262_144:
            break
        if float(pts[idx]["bw_gbs"]) < 0.72 * l1_bw:
            l1_size = int(pts[idx - 1]["bytes"])
            break
    if l1_size is None:
        best_ratio, best_ws = 1.0, 32_768
        for idx in range(1, len(pts)):
            prev_ws = int(pts[idx - 1]["bytes"])
            if 16_384 <= prev_ws <= 262_144:
                cur_bw = max(float(pts[idx]["bw_gbs"]), 1e-6)
                ratio = float(pts[idx - 1]["bw_gbs"]) / cur_bw
                if ratio > best_ratio:
                    best_ratio, best_ws = ratio, prev_ws
        l1_size = best_ws

    after_l1 = [p for p in pts if l1_size < p["bytes"] <= 16_777_216]
    l2_bw: float | None = None
    l2_size: int | None = None
    if after_l1:
        cap = max(524_288, l1_size * 8)
        l2_head = [p for p in after_l1 if p["bytes"] <= cap] or after_l1[:3]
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
    return l1_bw, l2_bw, float(min(tail)), l1_size, l2_size


def _bench_dt(
    fn: Callable[[], Any],
    *,
    reps: int = 1,
    warmup: Callable[[], Any] | None = None,
    sync: Callable[[], Any] | None = None,
) -> float:
    """Warm up once, optionally sync, and time ``reps`` calls to ``fn``."""
    (warmup or fn)()
    if sync is not None:
        sync()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    if sync is not None:
        sync()
    return max(time.perf_counter() - t0, 1e-9)


def _bench_rate(
    work: float,
    fn: Callable[[], Any],
    *,
    reps: int = 1,
    warmup: Callable[[], Any] | None = None,
    sync: Callable[[], Any] | None = None,
) -> float:
    """Time ``fn`` and convert ``work`` (bytes or FLOPs) into GB/s or GFLOP/s."""
    return work / (_bench_dt(fn, reps=reps, warmup=warmup, sync=sync) * 1e9)


def _bench_np_matmul_gflops(n: int, dtype: Any, *, reps: int = 5) -> float:
    a, b = np.ones((n, n), dtype=dtype), np.ones((n, n), dtype=dtype)
    return _bench_rate(reps * 2.0 * (n**3), lambda: a @ b, reps=reps)


def _run_cache_sweep(
    ws_start: int, ws_end: int, measure_bw: Callable[[int, int], float]
) -> list[dict[str, float]]:
    """Run a power-of-2 working-set streaming sweep ``ws_start .. ws_end``."""
    sweep: list[dict[str, float]] = []
    ws = ws_start
    while ws <= ws_end:
        sweep.append({"bytes": float(ws), "bw_gbs": round(measure_bw(ws // 8, ws), 3)})
        ws *= 2
    return sweep


def _apply_cache_sweep(
    sweep: list[dict[str, float]],
    l1_bw: float,
    dram_bw: float,
    probes: list[str],
    *,
    dram_probe_bytes: int | None = None,
) -> tuple[float, float | None, float, int | None, int | None]:
    """Extract L1/L2/DRAM ceilings from ``sweep`` and fold them into metrics."""
    if not sweep:
        return l1_bw, None, dram_bw, None, None
    l1_s, l2_bw, dram_s, l1_sz, l2_sz = _detect_cache_hierarchy(sweep)
    for p in ("cache_sweep", "l2_bw_gbs"):
        if p not in probes and (p != "l2_bw_gbs" or l2_bw is not None):
            probes.append(p)
    max_sweep_bytes = max(float(p["bytes"]) for p in sweep)
    if (
        dram_bw > 0.0
        and dram_probe_bytes is not None
        and max_sweep_bytes < float(dram_probe_bytes)
    ):
        eff_dram_bw = dram_bw
    else:
        eff_dram_bw = max(dram_bw, dram_s)
    return max(l1_bw, l1_s), l2_bw, eff_dram_bw, l1_sz, l2_sz


def _build_ptr_chase_cycle(
    n_lines: int, *, stride_u32: int = 16, seed: int = 0x5A17C0DE
) -> np.ndarray:
    """Build a single random Hamiltonian cycle over ``n_lines`` cache lines."""
    order = np.random.default_rng(seed).permutation(n_lines).astype(np.uint32)
    buf = np.zeros(n_lines * stride_u32, dtype=np.uint32)
    buf[order * np.uint32(stride_u32)] = np.roll(order, -1) * np.uint32(stride_u32)
    return buf


def _parse_cache_size_bytes(raw: str) -> int | None:
    """Parse sysfs/OS cache size strings like ``'32768K'``, ``'32M'``, ``'1G'``."""
    text = str(raw).strip()
    if not text:
        return None
    m = re.fullmatch(r"(\d+)\s*([KkMmGgTt]?)[Ii]?[Bb]?", text)
    if not m:
        return None
    val = int(m.group(1))
    if val <= 0:
        return None
    scale = {"": 1, "K": 1 << 10, "M": 1 << 20, "G": 1 << 30, "T": 1 << 40}[
        m.group(2).upper()
    ]
    return val * scale


def _detect_host_l3_bytes(*, sysfs_cpu_root: Path | None = None) -> int | None:
    """Detect total host LLC/L3 cache size in bytes by summing unique instances.

    On Linux, walks ``/sys/devices/system/cpu/cpu*/cache/index*`` and deduplicates
    unique level-3 Data/Unified cache instances by ``shared_cpu_list`` (falling
    back to ``shared_cpu_map`` or ``id``). On macOS, queries ``sysctl -n
    hw.l3cachesize``. Returns ``None`` when unavailable.
    """
    root = sysfs_cpu_root or Path("/sys/devices/system/cpu")
    if root.is_dir():
        instances: dict[tuple[str, str, str], int] = {}
        try:
            for cpu_dir in sorted(root.iterdir()):
                if not re.fullmatch(r"cpu\d+", cpu_dir.name):
                    continue
                cache_root = cpu_dir / "cache"
                if not cache_root.is_dir():
                    continue
                for idx_dir in sorted(cache_root.iterdir()):
                    if not idx_dir.name.startswith("index"):
                        continue
                    try:
                        level = (idx_dir / "level").read_text(encoding="utf-8").strip()
                        if level != "3":
                            continue
                        ctype = (idx_dir / "type").read_text(encoding="utf-8").strip()
                        if ctype.lower() == "instruction":
                            continue
                        sz_text = (idx_dir / "size").read_text(encoding="utf-8").strip()
                    except OSError:
                        continue
                    sz_bytes = _parse_cache_size_bytes(sz_text)
                    if sz_bytes is None:
                        continue
                    ident: str | None = None
                    for key_file in ("shared_cpu_list", "shared_cpu_map", "id"):
                        kp = idx_dir / key_file
                        if kp.is_file():
                            try:
                                val = kp.read_text(encoding="utf-8").strip()
                                if val:
                                    ident = f"{key_file}:{val}"
                                    break
                            except OSError:
                                continue
                    if ident is None:
                        ident = f"dir:{cpu_dir.name}/{idx_dir.name}"
                    instances.setdefault((level, ctype.lower(), ident), sz_bytes)
        except OSError:
            pass
        if instances:
            total = sum(instances.values())
            return total if total > 0 else None

    if sysfs_cpu_root is None and platform.system() == "Darwin":
        try:
            done = subprocess.run(
                ["sysctl", "-n", "hw.l3cachesize"],
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
            if done.returncode == 0:
                val = int(done.stdout.strip())
                if val > 0:
                    return val
        except (OSError, ValueError, subprocess.SubprocessError):
            pass

    return None


def _detect_available_ram_bytes(*, meminfo_path: Path | None = None) -> int | None:
    """Detect available host RAM in bytes (safe fallback to ``None``)."""
    meminfo = meminfo_path or Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            fields: dict[str, int] = {}
            for line in meminfo.read_text(errors="ignore").splitlines():
                if ":" not in line:
                    continue
                k, rest = line.split(":", 1)
                if k in ("MemAvailable", "MemFree", "MemTotal"):
                    parts = rest.split()
                    if parts and parts[0].isdigit():
                        fields[k] = int(parts[0]) * 1024
            for key in ("MemAvailable", "MemFree", "MemTotal"):
                if fields.get(key, 0) > 0:
                    return fields[key]
        except OSError:
            pass
    if meminfo_path is None and hasattr(os, "sysconf"):
        try:
            page_sz = int(os.sysconf("SC_PAGE_SIZE"))
            for name in ("SC_AVPHYS_PAGES", "SC_PHYS_PAGES"):
                try:
                    pages = int(os.sysconf(name))
                    if pages > 0 and page_sz > 0:
                        return pages * page_sz
                except (ValueError, OSError):
                    continue
        except (ValueError, OSError):
            pass
    return None


def _compute_dram_probe_bytes(
    l3_bytes: int | None,
    avail_ram_bytes: int | None,
    *,
    min_bytes: int = 256 << 20,
    l3_multiplier: int = 4,
    max_ram_fraction: float = 0.25,
    floor_bytes: int = 12 << 20,
) -> int:
    """Size the STREAM Triad DRAM probe to bypass total LLC safely.

    Targets ``max(min_bytes, l3_multiplier * l3_bytes)`` so multi-socket CPUs
    with 256-768 MiB L3 stream from main memory, while capping at
    ``max_ram_fraction`` of available RAM (with a safe minimum floor).
    """
    target = (
        max(min_bytes, int(l3_multiplier) * int(l3_bytes))
        if l3_bytes is not None and l3_bytes > 0
        else int(min_bytes)
    )
    if avail_ram_bytes is not None and avail_ram_bytes > 0:
        ram_cap = max(int(floor_bytes), int(avail_ram_bytes * max_ram_fraction))
        target = min(target, ram_cap)
    return max(int(floor_bytes), target)


def _cpuinfo_flags() -> set[str]:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        try:
            for line in cpuinfo.read_text(errors="ignore").splitlines():
                if line.startswith(("flags", "Features")):
                    return set(line.split(":", 1)[1].split())
        except OSError:
            pass
    return set()


def _cpu_topology() -> tuple[int, int, int]:
    """Query neutral host CPU ``(compute_units, simd_width_bits, warp_size)``."""
    cores = os.cpu_count() or 1
    flags = _cpuinfo_flags()
    if "avx512f" in flags:
        simd_bits = 512
    elif "avx2" in flags or "avx" in flags:
        simd_bits = 256
    elif "sve" in flags or "sve2" in flags:
        try:
            sve = Path("/proc/sys/abi/sve_default_vector_length")
            simd_bits = max(128, int(sve.read_text().strip()) * 8)
        except (OSError, ValueError):
            simd_bits = 128
    else:
        simd_bits = 128
    return cores, simd_bits, max(1, simd_bits // 32)


def _is_wasm_target(target: str) -> bool:
    t = target.strip().lower()
    wasm_names = ("wasm", "wasm32", "wasm_simd128", "wasm_relaxed", "wasm_relaxed_simd")
    return t in wasm_names or t.startswith("wasm:")


def _is_wasm_relaxed(target: str) -> bool:
    return "relaxed" in target.strip().lower()


def _wasm_raw_target(obj: Any) -> str:
    return "wasm_relaxed_simd" if getattr(obj, "relaxed_simd", False) else "wasm"


def _normalize_target(target: str) -> str:
    t = target.strip().lower()
    if t == "cuda" or t.startswith("cuda:"):
        return "cuda"
    return "wasm" if _is_wasm_target(t) else target


def _short_digest(raw: str) -> str:
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _cpu_fingerprint() -> tuple[str, str]:
    arch, cores = platform.machine() or "unknown", os.cpu_count() or 1
    wanted = sorted(
        _cpuinfo_flags() & {"avx2", "fma", "avx512f", "avx512dq", "neon", "sve"}
    )
    sig = ",".join(wanted)
    return _short_digest(f"c|{arch}|{cores}|{sig}"), (
        f"host-c-{arch}-{cores}t{f'-{sig}' if sig else ''}"
    )


def _opencl_fingerprint(device: Any) -> tuple[str, str, Any]:
    try:
        import pyopencl as cl
    except ImportError:
        fp, label = _cpu_fingerprint()
        return fp, f"opencl-fallback-{label}", None

    queue = dev = None
    if device is not None:
        if hasattr(device, "device"):
            queue, dev = device, device.device
        elif hasattr(device, "devices") and device.devices:
            dev, queue = device.devices[0], cl.CommandQueue(device)
        elif hasattr(device, "max_compute_units"):
            dev, queue = device, cl.CommandQueue(cl.Context([device]))
    if dev is None:
        try:
            devs = [d for p in cl.get_platforms() for d in p.get_devices()]
            if devs:
                gpus = [d for d in devs if d.type & cl.device_type.GPU]
                dev = gpus[0] if gpus else devs[0]
                queue = cl.CommandQueue(cl.Context([dev]))
        except Exception:  # noqa: BLE001
            dev = queue = None
    if dev is None:
        fp, label = _cpu_fingerprint()
        return fp, f"opencl-fallback-{label}", None

    kind = "gpu" if (dev.type & cl.device_type.GPU) else "cpu"
    cus = int(getattr(dev, "max_compute_units", 1))
    clk = int(getattr(dev, "max_clock_frequency", 0))
    gmem = int(getattr(dev, "global_mem_size", 0))
    return (
        _short_digest(f"opencl|{kind}|{cus}|{clk}|{gmem}"),
        (f"opencl-{kind}-{cus}cu"),
        queue,
    )


def _cuda_fingerprint(target: str) -> tuple[str, str]:
    from loopty.backends.lower import cuda_arch_of

    arch = cuda_arch_of(target)
    return _short_digest(f"cuda|{arch}"), f"cuda-{arch}"


def _wasm_fingerprint(target: str) -> tuple[str, str, Any, str | None]:
    from loopty.backends.wasm import detect_wasm_runtime, detect_wasm_toolchain

    mode = "relaxed-simd" if _is_wasm_relaxed(target) else "simd128"
    tc, rt = detect_wasm_toolchain(), detect_wasm_runtime()
    arch = platform.machine() or "unknown"
    if tc is not None and rt is not None:
        raw, label = f"wasm|{mode}|{tc.kind}|{rt}|{arch}", f"wasm-{mode}-{rt}"
    else:
        raw, label = f"wasm|{mode}|preset", f"wasm-{mode}-preset"
    return _short_digest(raw), label, tc, rt


_WASM_MICROBENCH_SRC = r"""
typedef signed char int8_t; typedef int int32_t; typedef unsigned int uint32_t;
#define EXP __attribute__((visibility("default")))
EXP void bench_stream_triad(float *__restrict__ c, const float *__restrict__ a,
    const float *__restrict__ b, float s, int32_t n, int32_t reps) {
  for (int32_t r = 0; r < reps; ++r) {
    const float sr = s + (float)(r & 3) * 1e-6f;
    for (int32_t i = 0; i < n; ++i) c[i] = a[i] + sr * b[i];
  }
}
EXP void bench_l1_copy(float *__restrict__ dst, const float *__restrict__ src,
    int32_t n, int32_t reps) {
  for (int32_t r = 0; r < reps; ++r) {
    const float bias = 1.0f + (float)(r & 3) * 1e-6f;
    for (int32_t i = 0; i < n; ++i) dst[i] = src[i] + bias;
  }
}
EXP float bench_fma(int32_t iters) {
  float a[16], b[16], acc = 0.0f;
  for (int32_t j = 0; j < 16; ++j) {
    a[j] = 1.0001f + (float)j * 1e-4f; b[j] = 0.9999f - (float)j * 1e-4f;
  }
  for (int32_t i = 0; i < iters; ++i)
    for (int32_t j = 0; j < 16; ++j) a[j] = a[j] * 0.999999f + b[j];
  for (int32_t j = 0; j < 16; ++j) acc += a[j];
  return acc;
}
EXP double bench_fma_fp64(int32_t iters) {
  double a[8], b[8], acc = 0.0;
  for (int32_t j = 0; j < 8; ++j) {
    a[j] = 1.0001 + (double)j * 1e-4; b[j] = 0.9999 - (double)j * 1e-4;
  }
  for (int32_t i = 0; i < iters; ++i)
    for (int32_t j = 0; j < 8; ++j) a[j] = a[j] * 0.999999 + b[j];
  for (int32_t j = 0; j < 8; ++j) acc += a[j];
  return acc;
}
EXP int32_t bench_int8_dot(const int8_t *__restrict__ a,
    const int8_t *__restrict__ b, int32_t n, int32_t reps) {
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
EXP uint32_t bench_ptr_chase(const uint32_t *__restrict__ next, int32_t steps) {
  uint32_t idx = 0;
  for (int32_t i = 0; i < steps; ++i) idx = next[idx];
  return idx;
}
EXP void bench_noop(void) {}
"""

_WASM_CAL_JS_SCRIPT = r"""
const fs = require("fs");
const wasmBytes = fs.readFileSync(process.argv[2]);
const isFull = (process.argv[3] || "standard") === "full";
const dtSec = (fn) => {
  const t0 = process.hrtime.bigint(), v = fn();
  return [Math.max(Number(process.hrtime.bigint() - t0) / 1e9, 1e-9), v];
};
(async () => {
  const { instance } = await WebAssembly.instantiate(wasmBytes, {});
  const ex = instance.exports, mem = ex.memory, a16 = (x) => (x + 15) & ~15;
  const nS = isFull ? 2097152 : 524288, bS = nS * 4;
  const pA = a16(ex.__heap_base ? Number(ex.__heap_base.value) : 65536);
  const pB = a16(pA + bS), pC = a16(pB + bS);
  const pI8A = a16(pC + bS), pI8B = a16(pI8A + 8192);
  const cLines = 65536, cStride = 16, cBytes = isFull ? cLines * cStride * 4 : 0;
  const pCh = a16(pI8B + 8192), endP = a16(pCh + cBytes + 64);
  if (endP > mem.buffer.byteLength)
    mem.grow(Math.ceil((endP - mem.buffer.byteLength) / 65536));
  const f32 = new Float32Array(mem.buffer);
  f32.fill(1.0, pA >> 2, (pA >> 2) + nS);
  f32.fill(2.0, pB >> 2, (pB >> 2) + nS);
  const probes = ["dram_bw_gbs", "l1_bw_gbs", "fp32_gflops", "launch_overhead_us"];
  const tN = 524288, rS = 6;
  ex.bench_stream_triad(pC, pA, pB, 1.5, tN, 1);
  const dramBw = (rS * tN * 12) /
    (dtSec(() => ex.bench_stream_triad(pC, pA, pB, 1.5, tN, rS))[0] * 1e9);
  ex.bench_l1_copy(pC, pA, 4096, 10);
  const l1Bw = (3000 * 4096 * 8) /
    (dtSec(() => ex.bench_l1_copy(pC, pA, 4096, 3000))[0] * 1e9);
  ex.bench_fma(10000);
  const [dtFma, sink] = dtSec(() => ex.bench_fma(1000000));
  const computeGf = (1000000 * 32.0) / (dtFma * 1e9);
  for (let i = 0; i < 100; i++) ex.bench_noop();
  const launchUs = (dtSec(() => {
    for (let i = 0; i < 5000; i++) ex.bench_noop();
  })[0] * 1e6) / 5000;
  let fp64Gf = null, int8Giops = null, dramLatNs = null;
  const cacheSweep = [];
  if (isFull) {
    for (let ws = 4096; ws <= 16777216; ws *= 2) {
      const n = ws >> 3; if (n > nS) break;
      const reps = Math.max(2, Math.min(4000, Math.floor(16777216 / ws)));
      ex.bench_l1_copy(pC, pA, n, 1);
      const dt = dtSec(() => ex.bench_l1_copy(pC, pA, n, reps))[0];
      cacheSweep.push({ bytes: ws, bw_gbs: (reps * n * 8.0) / (dt * 1e9) });
    }
    if (cacheSweep.length > 0) probes.push("cache_sweep");
    if (typeof ex.bench_fma_fp64 === "function") {
      ex.bench_fma_fp64(10000);
      fp64Gf = (1000000 * 16.0) /
        (dtSec(() => ex.bench_fma_fp64(1000000))[0] * 1e9);
      probes.push("fp64_gflops");
    }
    if (typeof ex.bench_int8_dot === "function") {
      const i8 = new Int8Array(mem.buffer);
      i8.fill(1, pI8A, pI8A + 4224); i8.fill(2, pI8B, pI8B + 4096);
      ex.bench_int8_dot(pI8A, pI8B, 4096, 10);
      int8Giops = (4000 * 4096 * 2.0) /
        (dtSec(() => ex.bench_int8_dot(pI8A, pI8B, 4096, 4000))[0] * 1e9);
      probes.push("int8_giops");
    }
    if (typeof ex.bench_ptr_chase === "function") {
      const u32 = new Uint32Array(mem.buffer, pCh, cLines * cStride);
      const ord = new Uint32Array(cLines);
      for (let i = 0; i < cLines; i++) ord[i] = i;
      let s = 0x5a17c0de >>> 0;
      for (let i = cLines - 1; i > 0; i--) {
        s ^= s << 13; s >>>= 0; s ^= s >>> 17; s >>>= 0; s ^= s << 5; s >>>= 0;
        const j = s % (i + 1), t = ord[i]; ord[i] = ord[j]; ord[j] = t;
      }
      for (let i = 0; i < cLines - 1; i++)
        u32[ord[i] * cStride] = ord[i + 1] * cStride;
      u32[ord[cLines - 1] * cStride] = ord[0] * cStride;
      ex.bench_ptr_chase(pCh, 1000);
      dramLatNs = (dtSec(() => ex.bench_ptr_chase(pCh, 400000))[0] * 1e9) / 400000;
      probes.push("dram_latency_ns");
    }
  }
  process.stdout.write(JSON.stringify({
    dram_bw_gbs: dramBw, l1_bw_gbs: l1Bw, compute_gflops: computeGf,
    launch_overhead_us: launchUs, fp64_gflops: fp64Gf, int8_giops: int8Giops,
    dram_latency_ns: dramLatNs, cache_sweep: cacheSweep,
    probes_measured: probes, sink: Number(sink),
  }));
})().catch((e) => {
  process.stderr.write(String((e && e.stack) || e) + "\n"); process.exit(1);
});
"""


def _measurement_from_hardware_profile(preset_name: str) -> _CalibrationMeasurement:
    """Derive an offline calibration preset directly from ``HARDWARE_PROFILES``."""
    from loopty.perf.roofline import HARDWARE_PROFILES

    hw = HARDWARE_PROFILES[preset_name]
    l1 = hw.l1_bw_gb_s if hw.l1_bw_gb_s is not None else hw.peak_bw_gb_s * 3.0
    return _CalibrationMeasurement(
        dram_bw_gbs=hw.peak_bw_gb_s,
        l1_bw_gbs=l1,
        compute_gflops=hw.simd_fp32_gflops,
        launch_overhead_us=hw.launch_latency_us,
        fp64_gflops=hw.scalar_fp64_gflops,
        fp32_gflops=hw.simd_fp32_gflops,
        fp16_gflops=hw.tensor_fp16_gflops if hw.tensor_fp16_gflops > 0.0 else None,
        int8_giops=hw.int8_dot_gops if hw.int8_dot_gops > 0.0 else None,
        l2_bw_gbs=hw.l2_bw_gb_s,
        local_mem_bw_gbs=hw.local_mem_bw_gb_s,
        dram_latency_ns=hw.dram_latency_ns,
        h2d_bw_gbs=hw.h2d_bw_gb_s,
        d2h_bw_gbs=hw.d2h_bw_gb_s,
        warp_size=hw.warp_size,
        simd_width_bits=hw.native_simd_bits,
        max_work_group_size=hw.max_work_group_size if hw.kind == "gpu" else None,
        local_mem_bytes=hw.local_mem_bytes,
        compute_units=hw.num_sms,
        probes_measured=["preset"],
    )


def _wasm_preset(relaxed_simd: bool) -> _CalibrationMeasurement:
    name = "wasm_relaxed_simd" if relaxed_simd else "wasm_simd128"
    return _measurement_from_hardware_profile(name)


def _wasmtime_instantiate(
    wasm_bytes: bytes, *, relaxed_simd: bool
) -> tuple[Any, Any, Any, int]:
    """Instantiate Wasm in Wasmtime; return ``(store, exports, mem, heap_base)``."""
    import wasmtime

    cfg = wasmtime.Config()
    cfg.wasm_simd = True
    if relaxed_simd and hasattr(cfg, "wasm_relaxed_simd"):
        cfg.wasm_relaxed_simd = True
    engine = wasmtime.Engine(cfg)
    store = wasmtime.Store(engine)
    inst = wasmtime.Instance(store, wasmtime.Module(engine, wasm_bytes), [])
    exports = inst.exports(store)
    hb = int(exports["__heap_base"].value(store)) if "__heap_base" in exports else 65536
    return store, exports, exports["memory"], hb


def _wasmtime_ensure_mem(mem: Any, store: Any, end_ptr: int) -> int:
    cur = mem.data_len(store)
    if end_ptr > cur:
        mem.grow(store, (end_ptr - cur + 65535) // 65536)
    return ctypes.addressof(mem.data_ptr(store).contents)


def _run_wasm_calibration_wasmtime(
    wasm_bytes: bytes, *, relaxed_simd: bool, suite: str = "standard"
) -> _CalibrationMeasurement:
    store, ex, mem, hb = _wasmtime_instantiate(wasm_bytes, relaxed_simd=relaxed_simd)
    is_full = suite == "full"
    n_s = 2_097_152 if is_full else 524_288
    b_s = n_s * 4
    p_a = (hb + 15) & ~15
    p_b, p_c = (p_a + b_s + 15) & ~15, (p_a + 2 * b_s + 30) & ~15
    p_i8a = (p_c + b_s + 15) & ~15
    p_i8b = (p_i8a + 8192 + 15) & ~15
    p_ch = (p_i8b + 8192 + 15) & ~15
    ch_lines, ch_stride = 65_536, 16
    end_p = (p_ch + (ch_lines * ch_stride * 4 if is_full else 0) + 79) & ~15
    base = _wasmtime_ensure_mem(mem, store, end_p)
    a, b = np.ones(n_s, dtype=np.float32), np.full(n_s, 2.0, dtype=np.float32)
    ctypes.memmove(base + p_a, a.ctypes.data, b_s)
    ctypes.memmove(base + p_b, b.ctypes.data, b_s)

    fn_t, fn_l1, fn_fma, fn_noop = (
        ex["bench_stream_triad"],
        ex["bench_l1_copy"],
        ex["bench_fma"],
        ex["bench_noop"],
    )
    probes = ["dram_bw_gbs", "l1_bw_gbs", "fp32_gflops", "launch_overhead_us"]
    dram_bw = _bench_rate(
        6 * 524_288 * 12,
        lambda: fn_t(store, p_c, p_a, p_b, 1.5, 524_288, 6),
        warmup=lambda: fn_t(store, p_c, p_a, p_b, 1.5, 524_288, 1),
    )
    l1_bw = _bench_rate(
        3000 * 4096 * 8,
        lambda: fn_l1(store, p_c, p_a, 4096, 3000),
        warmup=lambda: fn_l1(store, p_c, p_a, 4096, 10),
    )
    fp32_gf = _bench_rate(
        1_000_000 * 32.0,
        lambda: fn_fma(store, 1_000_000),
        warmup=lambda: fn_fma(store, 10_000),
    )
    launch_us = (_bench_dt(lambda: fn_noop(store), reps=2000) / 2000) * 1e6

    extra: dict[str, Any] = {}
    if is_full:

        def _sw(n_pt: int, ws: int) -> float:
            reps = max(2, min(4000, 16_777_216 // ws))
            return _bench_rate(
                reps * n_pt * 8.0,
                lambda: fn_l1(store, p_c, p_a, n_pt, reps),
                warmup=lambda: fn_l1(store, p_c, p_a, n_pt, 1),
            )

        sweep = _run_cache_sweep(4096, min(16_777_216, n_s * 8), _sw)
        l1_bw, l2_bw, dram_bw, l1_sz, l2_sz = _apply_cache_sweep(
            sweep, l1_bw, dram_bw, probes
        )
        extra.update(
            cache_sweep=sweep, l2_bw_gbs=l2_bw, l1_size_bytes=l1_sz, l2_size_bytes=l2_sz
        )
        if "bench_fma_fp64" in ex:
            f64 = ex["bench_fma_fp64"]
            extra["fp64_gflops"] = _bench_rate(
                1_000_000 * 16.0,
                lambda: f64(store, 1_000_000),
                warmup=lambda: f64(store, 10_000),
            )
            probes.append("fp64_gflops")
        if "bench_int8_dot" in ex:
            fi8 = ex["bench_int8_dot"]
            i8a, i8b = np.ones(4224, dtype=np.int8), np.full(4096, 2, dtype=np.int8)
            ctypes.memmove(base + p_i8a, i8a.ctypes.data, i8a.nbytes)
            ctypes.memmove(base + p_i8b, i8b.ctypes.data, i8b.nbytes)
            extra["int8_giops"] = _bench_rate(
                4000 * 4096 * 2.0,
                lambda: fi8(store, p_i8a, p_i8b, 4096, 4000),
                warmup=lambda: fi8(store, p_i8a, p_i8b, 4096, 10),
            )
            probes.append("int8_giops")
        if "bench_ptr_chase" in ex:
            fch = ex["bench_ptr_chase"]
            cyc = _build_ptr_chase_cycle(ch_lines, stride_u32=ch_stride)
            ctypes.memmove(base + p_ch, cyc.ctypes.data, cyc.nbytes)
            dt_c = _bench_dt(
                lambda: fch(store, p_ch, 400_000), warmup=lambda: fch(store, p_ch, 1000)
            )
            extra["dram_latency_ns"] = (dt_c * 1e9) / 400_000
            probes.append("dram_latency_ns")

    return _CalibrationMeasurement(
        dram_bw_gbs=dram_bw,
        l1_bw_gbs=l1_bw,
        compute_gflops=fp32_gf,
        fp32_gflops=fp32_gf,
        launch_overhead_us=launch_us,
        warp_size=4,
        simd_width_bits=128,
        local_mem_bytes=32 * 1024,
        compute_units=1,
        probes_measured=probes,
        **extra,
    )


def _run_wasm_calibration_js(
    runtime_bin: str, wasm_bytes: bytes, *, suite: str = "standard"
) -> _CalibrationMeasurement:
    with tempfile.TemporaryDirectory(prefix="loopty_wasm_cal_") as td:
        tmp = Path(td)
        wp, sp = tmp / "cal.wasm", tmp / "cal.cjs"
        wp.write_bytes(wasm_bytes)
        sp.write_text(_WASM_CAL_JS_SCRIPT)
        done = subprocess.run(
            [runtime_bin, str(sp), str(wp), suite],
            capture_output=True,
            text=True,
            check=False,
        )
        if done.returncode != 0:
            raise RuntimeError(
                f"wasm calibration via {runtime_bin!r} failed: {done.stderr}"
            )
        data = json.loads(done.stdout.strip())
        sweep = [
            {"bytes": float(p["bytes"]), "bw_gbs": round(float(p["bw_gbs"]), 3)}
            for p in (data.get("cache_sweep") or [])
        ]
        probes = [str(p) for p in (data.get("probes_measured") or [])]
        l1_bw, l2_bw, dram_bw, l1_sz, l2_sz = _apply_cache_sweep(
            sweep, float(data["l1_bw_gbs"]), float(data["dram_bw_gbs"]), probes
        )
        fp32 = float(data["compute_gflops"])
        opt = lambda k: float(data[k]) if data.get(k) is not None else None  # noqa: E731
        return _CalibrationMeasurement(
            dram_bw_gbs=dram_bw,
            l1_bw_gbs=l1_bw,
            compute_gflops=fp32,
            fp32_gflops=fp32,
            launch_overhead_us=float(data["launch_overhead_us"]),
            fp64_gflops=opt("fp64_gflops"),
            int8_giops=opt("int8_giops"),
            dram_latency_ns=opt("dram_latency_ns"),
            l2_bw_gbs=l2_bw,
            l1_size_bytes=l1_sz,
            l2_size_bytes=l2_sz,
            cache_sweep=sweep,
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
            from loopty.backends.wasm import _compile_c_to_wasm

            wasm_bytes, _ = _compile_c_to_wasm(
                _WASM_MICROBENCH_SRC,
                simd128=True,
                relaxed_simd=relaxed,
                opt_level=3,
                fast_math=True,
                toolchain=tc,
            )
            if rt == "wasmtime":
                res = _run_wasm_calibration_wasmtime(
                    wasm_bytes, relaxed_simd=relaxed, suite=suite
                )
                return res, True
            if (rt_bin := shutil.which(rt)) is not None:
                return _run_wasm_calibration_js(rt_bin, wasm_bytes, suite=suite), True
        except Exception:  # noqa: BLE001 - fall back cleanly to preset
            pass
    return _wasm_preset(relaxed), False


_C_MICROBENCH_SRC = r"""
#include <stdint.h>
#include <stdlib.h>
#ifdef _OPENMP
#include <omp.h>
#define OMP_PAR _Pragma("omp parallel")
#define OMP_FOR _Pragma("omp for schedule(static)")
#define OMP_RED_ACC _Pragma("omp parallel reduction(+:acc)")
#define OMP_RED_TOT _Pragma("omp parallel reduction(+:total)")
#else
#define OMP_PAR
#define OMP_FOR
#define OMP_RED_ACC
#define OMP_RED_TOT
#endif
int bench_omp_threads(void) {
#ifdef _OPENMP
  return omp_get_max_threads();
#else
  return 1;
#endif
}
void bench_stream_init(float *__restrict__ c, float *__restrict__ a,
    float *__restrict__ b, int64_t n) {
  OMP_PAR {
    OMP_FOR for (int64_t i = 0; i < n; ++i) {
      a[i] = 1.0f;
      b[i] = 2.0f;
      c[i] = 0.0f;
    }
  }
}
void bench_stream_triad(float *__restrict__ c, const float *__restrict__ a,
    const float *__restrict__ b, float s, int64_t n, int reps) {
  OMP_PAR {
    for (int r = 0; r < reps; ++r) {
      const float sr = s + (float)(r & 3) * 1e-6f;
      OMP_FOR for (int64_t i = 0; i < n; ++i) c[i] = a[i] + sr * b[i];
    }
  }
}
void bench_l1_copy(float *__restrict__ dst, const float *__restrict__ src,
    int64_t n, int reps) {
  for (int r = 0; r < reps; ++r) {
    const float bias = 1.0f + (float)(r & 3) * 1e-6f;
    #pragma omp simd
    for (int64_t i = 0; i < n; ++i) dst[i] = src[i] + bias;
  }
}
void bench_private_copy_mt(int64_t n_pt, int reps) {
  OMP_PAR {
    float *src = (float *)malloc((size_t)n_pt * sizeof(float));
    float *dst = (float *)malloc((size_t)n_pt * sizeof(float));
    if (src && dst) {
      for (int64_t i = 0; i < n_pt; ++i) src[i] = 1.0f;
      for (int r = 0; r < reps; ++r) {
        const float bias = 1.0f + (float)(r & 3) * 1e-6f;
        #pragma omp simd
        for (int64_t i = 0; i < n_pt; ++i) dst[i] = src[i] + bias;
      }
      volatile float sink = dst[n_pt - 1]; (void)sink;
    }
    free(src); free(dst);
  }
}
int bench_fma_fp32_fpi(void) {
#if (defined(__GNUC__) || defined(__clang__)) && defined(__AVX512F__)
  return 256;
#else
  return 128;
#endif
}
int bench_fma_fp64_fpi(void) {
#if (defined(__GNUC__) || defined(__clang__)) && defined(__AVX512F__)
  return 128;
#else
  return 64;
#endif
}
float bench_fma(int64_t iters, float ks, float cs) {
  float acc = 0.0f;
  OMP_RED_ACC {
    #if (defined(__GNUC__) || defined(__clang__)) && defined(__AVX512F__)
    typedef float v16f __attribute__((vector_size(64)));
    v16f k = {ks,ks,ks,ks,ks,ks,ks,ks,ks,ks,ks,ks,ks,ks,ks,ks};
    v16f c = {cs,cs,cs,cs,cs,cs,cs,cs,cs,cs,cs,cs,cs,cs,cs,cs};
    v16f a0={1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
    v16f a1={2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17};
    v16f a2={3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18};
    v16f a3={4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19};
    v16f a4={5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20};
    v16f a5={6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21};
    v16f a6={7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22};
    v16f a7={8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23};
    for (int64_t i = 0; i < iters; ++i) {
      a0=a0*k+c; a1=a1*k+c; a2=a2*k+c; a3=a3*k+c;
      a4=a4*k+c; a5=a5*k+c; a6=a6*k+c; a7=a7*k+c;
    }
    v16f s = (a0+a1)+(a2+a3)+(a4+a5)+(a6+a7);
    float loc = 0.0f;
    for (int j = 0; j < 16; ++j) loc += s[j];
    acc += loc;
    #elif defined(__GNUC__) || defined(__clang__)
    typedef float v8f __attribute__((vector_size(32)));
    v8f k = {ks,ks,ks,ks,ks,ks,ks,ks}, c = {cs,cs,cs,cs,cs,cs,cs,cs};
    v8f a0={1,2,3,4,5,6,7,8}, a1={2,3,4,5,6,7,8,9};
    v8f a2={3,4,5,6,7,8,9,10}, a3={4,5,6,7,8,9,10,11};
    v8f a4={5,6,7,8,9,10,11,12}, a5={6,7,8,9,10,11,12,13};
    v8f a6={7,8,9,10,11,12,13,14}, a7={8,9,10,11,12,13,14,15};
    for (int64_t i = 0; i < iters; ++i) {
      a0=a0*k+c; a1=a1*k+c; a2=a2*k+c; a3=a3*k+c;
      a4=a4*k+c; a5=a5*k+c; a6=a6*k+c; a7=a7*k+c;
    }
    v8f s = (a0+a1)+(a2+a3)+(a4+a5)+(a6+a7);
    acc += s[0]+s[1]+s[2]+s[3]+s[4]+s[5]+s[6]+s[7];
    #else
    float a[64], loc = 0.0f;
    for (int j = 0; j < 64; ++j) a[j] = 1.0f + (float)j * 1e-3f;
    for (int64_t i = 0; i < iters; ++i)
      for (int j = 0; j < 64; ++j) a[j] = a[j] * ks + cs;
    for (int j = 0; j < 64; ++j) loc += a[j];
    acc += loc;
    #endif
  }
  return acc;
}
double bench_fma_fp64(int64_t iters, double ks, double cs) {
  double acc = 0.0;
  OMP_RED_ACC {
    #if (defined(__GNUC__) || defined(__clang__)) && defined(__AVX512F__)
    typedef double v8d __attribute__((vector_size(64)));
    v8d k = {ks,ks,ks,ks,ks,ks,ks,ks}, c = {cs,cs,cs,cs,cs,cs,cs,cs};
    v8d a0={1,2,3,4,5,6,7,8}, a1={2,3,4,5,6,7,8,9};
    v8d a2={3,4,5,6,7,8,9,10}, a3={4,5,6,7,8,9,10,11};
    v8d a4={5,6,7,8,9,10,11,12}, a5={6,7,8,9,10,11,12,13};
    v8d a6={7,8,9,10,11,12,13,14}, a7={8,9,10,11,12,13,14,15};
    for (int64_t i = 0; i < iters; ++i) {
      a0=a0*k+c; a1=a1*k+c; a2=a2*k+c; a3=a3*k+c;
      a4=a4*k+c; a5=a5*k+c; a6=a6*k+c; a7=a7*k+c;
    }
    v8d s = (a0+a1)+(a2+a3)+(a4+a5)+(a6+a7);
    double loc = 0.0;
    for (int j = 0; j < 8; ++j) loc += s[j];
    acc += loc;
    #elif defined(__GNUC__) || defined(__clang__)
    typedef double v4d __attribute__((vector_size(32)));
    v4d k = {ks,ks,ks,ks}, c = {cs,cs,cs,cs};
    v4d a0={1,2,3,4}, a1={2,3,4,5}, a2={3,4,5,6}, a3={4,5,6,7};
    v4d a4={5,6,7,8}, a5={6,7,8,9}, a6={7,8,9,10}, a7={8,9,10,11};
    for (int64_t i = 0; i < iters; ++i) {
      a0=a0*k+c; a1=a1*k+c; a2=a2*k+c; a3=a3*k+c;
      a4=a4*k+c; a5=a5*k+c; a6=a6*k+c; a7=a7*k+c;
    }
    v4d s = (a0+a1)+(a2+a3)+(a4+a5)+(a6+a7);
    acc += s[0]+s[1]+s[2]+s[3];
    #else
    double a[32], loc = 0.0;
    for (int j = 0; j < 32; ++j) a[j] = 1.0 + (double)j * 1e-3;
    for (int64_t i = 0; i < iters; ++i)
      for (int j = 0; j < 32; ++j) a[j] = a[j] * ks + cs;
    for (int j = 0; j < 32; ++j) loc += a[j];
    acc += loc;
    #endif
  }
  return acc;
}
int64_t bench_int8_dot(const int8_t *__restrict__ a,
    const int8_t *__restrict__ b, int64_t n, int reps) {
  int64_t total = 0;
  OMP_RED_TOT {
    int32_t acc = 0;
    for (int r = 0; r < reps; ++r) {
      const int8_t *ar = a + ((r & 7) << 4); int32_t s = 0;
      #pragma omp simd reduction(+:s)
      for (int64_t i = 0; i < n; ++i) s += (int32_t)ar[i] * (int32_t)b[i];
      acc += s;
    }
    total += (int64_t)acc;
  }
  return total;
}
uint32_t bench_ptr_chase(const uint32_t *__restrict__ next, int64_t steps) {
  uint32_t idx = 0; for (int64_t i = 0; i < steps; ++i) idx = next[idx]; return idx;
}
void bench_noop(void) {}
"""


def _calibrate_c_compiled(*, suite: str = "standard") -> _CalibrationMeasurement | None:
    """Compile and run portable native C microbenches (< 0.5 s standard, ~2 s full)."""
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        return None
    from loopty.backends.toolchain import build_flags

    cores, simd_bits, warp_size = _cpu_topology()
    l3_bytes = _detect_host_l3_bytes()
    avail_ram = _detect_available_ram_bytes()
    probe_bytes = _compute_dram_probe_bytes(l3_bytes, avail_ram)
    with tempfile.TemporaryDirectory(prefix="loopty_cal_") as td:
        src, so = Path(td) / "cal.c", Path(td) / "cal.so"
        src.write_text(_C_MICROBENCH_SRC)
        cmd = [
            cc,
            "-O3",
            "-march=native",
            "-ffp-contract=fast",
            "-shared",
            "-fPIC",
            *build_flags(cc),
            str(src),
            "-o",
            str(so),
        ]
        done = subprocess.run([*cmd, "-fopenmp"], capture_output=True, check=False)
        has_omp = done.returncode == 0
        if (
            not has_omp
            and subprocess.run(cmd, capture_output=True, check=False).returncode != 0
        ):
            return None

        lib = ctypes.CDLL(str(so))
        vp, i64, ci, cf, cd = (
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_double,
        )
        for sym, args, res in (
            ("bench_omp_threads", [], ci),
            ("bench_stream_init", [vp, vp, vp, i64], None),
            ("bench_stream_triad", [vp, vp, vp, cf, i64, ci], None),
            ("bench_l1_copy", [vp, vp, i64, ci], None),
            ("bench_private_copy_mt", [i64, ci], None),
            ("bench_fma_fp32_fpi", [], ci),
            ("bench_fma_fp64_fpi", [], ci),
            ("bench_fma", [i64, cf, cf], cf),
            ("bench_fma_fp64", [i64, cd, cd], cd),
            ("bench_int8_dot", [vp, vp, i64, ci], i64),
            ("bench_ptr_chase", [vp, i64], ctypes.c_uint32),
            ("bench_noop", [], None),
        ):
            fn_c = getattr(lib, sym)
            fn_c.argtypes = args
            if res is not None:
                fn_c.restype = res

        nt = max(1, int(lib.bench_omp_threads())) if has_omp else 1
        probes = [
            "dram_bw_gbs",
            "l1_bw_gbs",
            "fp32_gflops",
            "launch_overhead_us",
            "topology_query",
        ]
        n_s = max(1, probe_bytes // 12)
        actual_probe_bytes = n_s * 12

        def _measure_c_stream() -> float:
            a = np.empty(n_s, dtype=np.float32)
            b = np.empty(n_s, dtype=np.float32)
            c = np.empty(n_s, dtype=np.float32)
            # Parallel first-touch initialization distributes pages across NUMA nodes.
            lib.bench_stream_init(c.ctypes.data, a.ctypes.data, b.ctypes.data, n_s)
            return _bench_rate(
                3 * actual_probe_bytes,
                lambda: lib.bench_stream_triad(
                    c.ctypes.data, a.ctypes.data, b.ctypes.data, 1.5, n_s, 3
                ),
                warmup=lambda: lib.bench_stream_triad(
                    c.ctypes.data, a.ctypes.data, b.ctypes.data, 1.5, n_s, 1
                ),
            )

        dram_bw = _measure_c_stream()
        la, lc = np.ones(4096, dtype=np.float32), np.empty(4096, dtype=np.float32)
        l1_bw = _bench_rate(
            4000 * 4096 * 8,
            lambda: lib.bench_l1_copy(lc.ctypes.data, la.ctypes.data, 4096, 4000),
            warmup=lambda: lib.bench_l1_copy(lc.ctypes.data, la.ctypes.data, 4096, 10),
        )

        def _fma_peak(fn: Any, fpi: float, dt: Any) -> float:
            fn(50_000, 0.999999, 0.001)
            gf = max(
                _bench_rate(
                    nt * 800_000 * fpi,
                    lambda: fn(800_000, 0.999999, 0.001),
                    warmup=lambda: None,
                )
                for _ in range(2)
            )
            return max(gf, _bench_np_matmul_gflops(256, dt))

        fp32_fpi = float(lib.bench_fma_fp32_fpi())
        fp64_fpi = float(lib.bench_fma_fp64_fpi())
        fp32_gf = _fma_peak(lib.bench_fma, fp32_fpi, np.float32)
        launch_us = (_bench_dt(lib.bench_noop, reps=2000) / 2000) * 1e6

        extra: dict[str, Any] = {}
        l1_sz: int | None = None
        if suite == "full":
            max_ws = 64 * 1024 * 1024
            sw_s = np.ones(max_ws // 8, dtype=np.float32)
            sw_d = np.empty(max_ws // 8 + 272, dtype=np.float32)[272:]

            def _c_sw(n_pt: int, ws: int) -> float:
                tb = 16 * 1024 * 1024 if ws <= 4 * 1024 * 1024 else ws * 2
                reps = max(2, min(4000, tb // ws))
                lib.bench_l1_copy(sw_d.ctypes.data, sw_s.ctypes.data, n_pt, 1)
                ntrials = 3 if ws <= 4 * 1024 * 1024 else 2
                return max(
                    _bench_rate(
                        reps * n_pt * 8.0,
                        lambda: lib.bench_l1_copy(
                            sw_d.ctypes.data, sw_s.ctypes.data, n_pt, reps
                        ),
                        warmup=lambda: None,
                    )
                    for _ in range(ntrials)
                )

            sweep = _run_cache_sweep(4096, max_ws, _c_sw)
            l1_bw, l2_bw, dram_bw, l1_sz, l2_sz = _apply_cache_sweep(
                sweep, l1_bw, dram_bw, probes, dram_probe_bytes=actual_probe_bytes
            )
            if has_omp and nt > 1:
                for sz, lo, hi, cap, warm, is_l1 in (
                    (l1_sz or 32_768, 512, 1 << 30, 4000, 10, True),
                    (l2_sz, 4096, 131_072, 1000, 4, False),
                ):
                    if sz is None:
                        continue
                    n_pt = max(lo, min(sz // 16, hi))
                    rm = max(50 if is_l1 else 10, min(cap, (16 << 20) // (n_pt * 8)))
                    bw_m = _bench_rate(
                        nt * rm * n_pt * 8.0,
                        lambda np_=n_pt, r=rm: lib.bench_private_copy_mt(np_, r),
                        warmup=lambda np_=n_pt, w=warm: lib.bench_private_copy_mt(
                            np_, w
                        ),
                    )
                    if is_l1:
                        l1_bw = max(l1_bw, bw_m)
                    else:
                        l2_bw = max(l2_bw or 0.0, bw_m)

            ia = np.ones(4096 + 128, dtype=np.int8)
            ib = np.full(4096, 2, dtype=np.int8)
            i8_giops = _bench_rate(
                nt * 20_000 * 4096 * 2.0,
                lambda: lib.bench_int8_dot(
                    ia.ctypes.data, ib.ctypes.data, 4096, 20_000
                ),
                warmup=lambda: lib.bench_int8_dot(
                    ia.ctypes.data, ib.ctypes.data, 4096, 10
                ),
            )
            cyc = _build_ptr_chase_cycle(524_288, stride_u32=16)
            dt_ch = _bench_dt(
                lambda: lib.bench_ptr_chase(cyc.ctypes.data, 1_500_000),
                warmup=lambda: lib.bench_ptr_chase(cyc.ctypes.data, 2_000),
            )
            extra.update(
                cache_sweep=sweep,
                l2_bw_gbs=l2_bw,
                l1_size_bytes=l1_sz,
                l2_size_bytes=l2_sz,
                fp64_gflops=_fma_peak(lib.bench_fma_fp64, fp64_fpi, np.float64),
                int8_giops=i8_giops,
                dram_latency_ns=(dt_ch * 1e9) / 1_500_000,
            )
            probes.extend(["fp64_gflops", "int8_giops", "dram_latency_ns"])

        return _CalibrationMeasurement(
            dram_bw_gbs=dram_bw,
            l1_bw_gbs=l1_bw,
            compute_gflops=fp32_gf,
            fp32_gflops=fp32_gf,
            launch_overhead_us=launch_us,
            detected_l3_mib=(l3_bytes / (1 << 20)) if l3_bytes else None,
            dram_probe_mib=actual_probe_bytes / (1 << 20),
            warp_size=warp_size,
            simd_width_bits=simd_bits,
            local_mem_bytes=l1_sz or 32 * 1024,
            compute_units=cores,
            probes_measured=probes,
            **extra,
        )


def _calibrate_numpy_fallback(*, suite: str = "standard") -> _CalibrationMeasurement:
    """Pure-NumPy fast host calibration fallback when no C compiler is present."""
    cores, simd_bits, warp_size = _cpu_topology()
    l3_bytes = _detect_host_l3_bytes()
    avail_ram = _detect_available_ram_bytes()
    probe_bytes = _compute_dram_probe_bytes(l3_bytes, avail_ram)
    probes = [
        "dram_bw_gbs",
        "l1_bw_gbs",
        "fp32_gflops",
        "launch_overhead_us",
        "topology_query",
    ]
    n_s = max(1, probe_bytes // 12)
    actual_probe_bytes = n_s * 12

    def _measure_np_stream() -> float:
        a = np.ones(n_s, dtype=np.float32)
        b = np.full(n_s, 2.0, dtype=np.float32)
        c = np.empty(n_s, dtype=np.float32)

        def _triad() -> None:
            np.multiply(b, np.float32(1.5), out=c)
            np.add(a, c, out=c)

        return _bench_rate(3 * actual_probe_bytes, _triad, reps=3)

    dram_bw = _measure_np_stream()
    la, lc = np.ones(4096, dtype=np.float32), np.empty(4096, dtype=np.float32)
    l1_bw = _bench_rate(
        500 * 4096 * 8, lambda: np.add(la, np.float32(1.0), out=lc), reps=500
    )
    fp32_gf = _bench_np_matmul_gflops(256, np.float32)
    dt_l = _bench_dt(lambda: np.add(la[:1], np.float32(1.0), out=lc[:1]), reps=200)
    launch_us = (dt_l / 200) * 1e6

    extra: dict[str, Any] = {}
    l1_sz: int | None = None
    if suite == "full":
        max_ws = 32 * 1024 * 1024
        sw_s = np.ones(max_ws // 8, dtype=np.float32)
        sw_d = np.empty(max_ws // 8, dtype=np.float32)

        def _np_sw(n_pt: int, ws: int) -> float:
            reps = max(2, min(400, (8 * 1024 * 1024) // ws))
            si, so = sw_s[:n_pt], sw_d[:n_pt]
            return _bench_rate(
                reps * n_pt * 8.0,
                lambda: np.add(si, np.float32(1.0), out=so),
                reps=reps,
            )

        sweep = _run_cache_sweep(4096, max_ws, _np_sw)
        l1_bw, l2_bw, dram_bw, l1_sz, l2_sz = _apply_cache_sweep(
            sweep, l1_bw, dram_bw, probes, dram_probe_bytes=actual_probe_bytes
        )
        extra.update(
            cache_sweep=sweep,
            l2_bw_gbs=l2_bw,
            l1_size_bytes=l1_sz,
            l2_size_bytes=l2_sz,
            fp64_gflops=_bench_np_matmul_gflops(256, np.float64),
            int8_giops=_bench_np_matmul_gflops(128, np.int32),
        )
        probes.extend(["fp64_gflops", "int8_giops"])

    return _CalibrationMeasurement(
        dram_bw_gbs=dram_bw,
        l1_bw_gbs=l1_bw,
        compute_gflops=fp32_gf,
        fp32_gflops=fp32_gf,
        launch_overhead_us=launch_us,
        detected_l3_mib=(l3_bytes / (1 << 20)) if l3_bytes else None,
        dram_probe_mib=actual_probe_bytes / (1 << 20),
        warp_size=warp_size,
        simd_width_bits=simd_bits,
        local_mem_bytes=l1_sz or 32 * 1024,
        compute_units=cores,
        probes_measured=probes,
        **extra,
    )


_OCL_MICROBENCH_SRC = """
__kernel void triad(__global float *c, __global const float *a,
    __global const float *b, float s, int n) {
  int i = get_global_id(0); if (i < n) c[i] = a[i] + s * b[i];
}
__kernel void sweep_copy(__global float *dst, __global const float *src,
    int n, int reps) {
  int gid = get_global_id(0), stride = get_global_size(0);
  for (int r = 0; r < reps; ++r) {
    float bias = 1.0f + (float)(r & 3) * 1e-6f;
    for (int i = gid; i < n; i += stride) dst[i] = src[i] + bias;
  }
}
__kernel void local_bw(__global float *out, int iters) {
  __local float smem[256]; int lid = get_local_id(0), lsz = get_local_size(0);
  if (lid < 256) smem[lid] = 1.0f + (float)lid * 1e-3f;
  barrier(CLK_LOCAL_MEM_FENCE);
  float acc = 0.0f; int i0 = lid & 255, i1 = (lid + 1) & 255;
  for (int r = 0; r < iters; ++r) {
    float v = smem[i0] + smem[i1]; smem[i0] = v * 0.5f + 0.5f; acc += v;
  }
  if (lid == 0 && lsz > 0) out[get_group_id(0)] = acc;
}
__kernel void fma_fp32(__global float *out, int iters) {
  int gid = get_global_id(0);
  float a0 = 1.001f + (float)(gid & 7) * 1e-4f, a1 = 1.002f, a2 = 1.003f;
  float a3 = 1.004f, a4 = 1.005f, a5 = 1.006f, a6 = 1.007f, a7 = 1.008f;
  const float k = 0.99999f;
  for (int i = 0; i < iters; ++i) {
    a0=fma(a0,k,0.001f); a1=fma(a1,k,0.002f); a2=fma(a2,k,0.003f);
    a3=fma(a3,k,0.004f); a4=fma(a4,k,0.005f); a5=fma(a5,k,0.006f);
    a6=fma(a6,k,0.007f); a7=fma(a7,k,0.008f);
  }
  out[gid] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}
__kernel void int8_dot(__global int *out, int iters) {
  int gid = get_global_id(0);
  char4 a = (char4)((char)(gid & 7), (char)2, (char)3, (char)4);
  char4 b = (char4)((char)1, (char)2, (char)1, (char)2);
  int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  for (int i = 0; i < iters; ++i) {
    s0 += (int)a.s0*(int)b.s0 + (int)a.s1*(int)b.s1
        + (int)a.s2*(int)b.s2 + (int)a.s3*(int)b.s3;
    s1 += (int)a.s1*(int)b.s0 + (int)a.s2*(int)b.s1
        + (int)a.s3*(int)b.s2 + (int)a.s0*(int)b.s3;
    s2 += (int)a.s2*(int)b.s0 + (int)a.s3*(int)b.s1
        + (int)a.s0*(int)b.s2 + (int)a.s1*(int)b.s3;
    s3 += (int)a.s3*(int)b.s0 + (int)a.s0*(int)b.s1
        + (int)a.s1*(int)b.s2 + (int)a.s2*(int)b.s3;
    a.s0 ^= (char)(i & 1);
  }
  out[gid] = s0 + s1 + s2 + s3;
}
__kernel void ptr_chase(__global const uint *next, __global uint *out, int steps) {
  uint idx = 0u; for (int i = 0; i < steps; ++i) idx = next[idx]; out[0] = idx;
}
__kernel void noop(void) {}
"""

_OCL_FP64_SRC = (
    "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n"
    "__kernel void fma_fp64(__global double *out, int iters) {\n"
    "  int gid = get_global_id(0);\n"
    "  double a0=1.001+(double)(gid&7)*1e-4, a1=1.002, a2=1.003, a3=1.004, k=0.99999;\n"
    "  for (int i=0; i<iters; ++i) {\n"
    "    a0=fma(a0,k,0.001); a1=fma(a1,k,0.002);\n"
    "    a2=fma(a2,k,0.003); a3=fma(a3,k,0.004);\n"
    "  }\n  out[gid] = a0+a1+a2+a3;\n}\n"
)

_OCL_FP16_SRC = (
    "#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n"
    "__kernel void fma_fp16(__global half *out, int iters) {\n"
    "  int gid = get_global_id(0);\n"
    "  half a0=(half)1.001f, a1=(half)1.002f, a2=(half)1.003f, a3=(half)1.004f;\n"
    "  const half k=(half)0.999f, c=(half)0.001f;\n"
    "  for (int i=0; i<iters; ++i) {\n"
    "    a0=fma(a0,k,c); a1=fma(a1,k,c); a2=fma(a2,k,c); a3=fma(a3,k,c);\n"
    "  }\n  out[gid] = a0+a1+a2+a3;\n}\n"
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
    pref_vec = int(getattr(dev, "preferred_vector_width_float", 0) or 0)
    simd_bits = pref_vec * 32 if pref_vec > 0 else None
    gmem = int(getattr(dev, "global_mem_size", 0) or 0)
    exts = str(getattr(dev, "extensions", "") or "")
    has_fp64 = (
        "cl_khr_fp64" in exts or int(getattr(dev, "double_fp_config", 0) or 0) != 0
    )
    has_fp16 = "cl_khr_fp16" in exts

    prg = cl.Program(queue.context, _OCL_MICROBENCH_SRC).build()
    probes = [
        "dram_bw_gbs",
        "l1_bw_gbs",
        "fp32_gflops",
        "launch_overhead_us",
        "topology_query",
    ]
    warp_size: int | None = None
    try:
        info_k = cl.kernel_work_group_info.PREFERRED_WORK_GROUP_SIZE_MULTIPLE
        ws_v = int(prg.fma_fp32.get_work_group_info(info_k, dev))
        warp_size = ws_v if ws_v > 0 else None
    except Exception:  # noqa: BLE001
        pass

    is_ocl_cpu = bool(dev.type & cl.device_type.CPU)
    l3_bytes = _detect_host_l3_bytes() if is_ocl_cpu else None
    if is_ocl_cpu:
        avail_ram = _detect_available_ram_bytes()
        mem_cap = (
            min(avail_ram, gmem)
            if (avail_ram and gmem > 0)
            else (avail_ram or gmem or None)
        )
        probe_bytes = _compute_dram_probe_bytes(l3_bytes, mem_cap)
        n = max(1_048_576, probe_bytes // 12)
    else:
        n = 1_048_576
    actual_probe_bytes = n * 12
    a = cl_array.to_device(queue, np.ones(n, dtype=np.float32))
    b = cl_array.to_device(queue, np.full(n, 2.0, dtype=np.float32))
    c = cl_array.empty(queue, n, dtype=np.float32)
    k_tr = prg.triad
    dram_bw = _bench_rate(
        5 * actual_probe_bytes,
        lambda: k_tr(
            queue, (n,), None, c.data, a.data, b.data, np.float32(1.5), np.int32(n)
        ),
        reps=5,
        sync=queue.finish,
    )
    l1_bw = max(
        dram_bw,
        _bench_rate(
            20 * 4096 * 12,
            lambda: k_tr(
                queue,
                (4096,),
                None,
                c.data,
                a.data,
                b.data,
                np.float32(1.5),
                np.int32(4096),
            ),
            reps=20,
            sync=queue.finish,
        ),
    )
    n_wi, iters = 65_536, 256
    out = cl_array.empty(queue, n_wi, dtype=np.float32)
    k_fma, k_noop = prg.fma_fp32, prg.noop
    fp32_gf = _bench_rate(
        n_wi * iters * 16.0,
        lambda: k_fma(queue, (n_wi,), None, out.data, np.int32(iters)),
        warmup=lambda: k_fma(queue, (n_wi,), None, out.data, np.int32(16)),
        sync=queue.finish,
    )
    dt_noop = _bench_dt(
        lambda: (k_noop(queue, (1,), None), queue.finish()),
        reps=50,
        warmup=lambda: k_noop(queue, (1,), None),
        sync=queue.finish,
    )
    launch_us = (dt_noop / 50) * 1e6

    extra: dict[str, Any] = {}
    if suite == "full":
        cap_ws = min(64 << 20, max(1_048_576, gmem // 8)) if gmem > 0 else 64 << 20
        sw_a = cl_array.to_device(queue, np.ones(cap_ws // 8, dtype=np.float32))
        sw_c = cl_array.empty(queue, cap_ws // 8, dtype=np.float32)
        k_sw = prg.sweep_copy

        def _ocl_sw(n_pt: int, ws: int) -> float:
            gs, reps = min(n_pt, 65_536), max(2, min(2000, (32 << 20) // ws))
            return _bench_rate(
                reps * n_pt * 8.0,
                lambda: k_sw(
                    queue,
                    (gs,),
                    None,
                    sw_c.data,
                    sw_a.data,
                    np.int32(n_pt),
                    np.int32(reps),
                ),
                warmup=lambda: k_sw(
                    queue,
                    (gs,),
                    None,
                    sw_c.data,
                    sw_a.data,
                    np.int32(n_pt),
                    np.int32(1),
                ),
                sync=queue.finish,
            )

        sweep = _run_cache_sweep(16_384, cap_ws, _ocl_sw)
        l1_bw, l2_bw, dram_bw, l1_sz, l2_sz = _apply_cache_sweep(
            sweep, l1_bw, dram_bw, probes, dram_probe_bytes=actual_probe_bytes
        )
        extra.update(
            cache_sweep=sweep, l2_bw_gbs=l2_bw, l1_size_bytes=l1_sz, l2_size_bytes=l2_sz
        )
        try:
            wg, n_grp, l_it = min(256, max_wg or 256), max(16, (cus or 4) * 8), 512
            g_tot = n_grp * wg
            l_out, k_loc = cl_array.empty(queue, n_grp, dtype=np.float32), prg.local_bw
            extra["local_mem_bw_gbs"] = _bench_rate(
                g_tot * l_it * 12.0,
                lambda: k_loc(queue, (g_tot,), (wg,), l_out.data, np.int32(l_it)),
                warmup=lambda: k_loc(queue, (g_tot,), (wg,), l_out.data, np.int32(16)),
                sync=queue.finish,
            )
            probes.append("local_mem_bw_gbs")
        except Exception:  # noqa: BLE001
            pass

        for ok, pname, dt, src_e, kn in (
            (has_fp64, "fp64_gflops", np.float64, _OCL_FP64_SRC, "fma_fp64"),
            (has_fp16, "fp16_gflops", np.float16, _OCL_FP16_SRC, "fma_fp16"),
        ):
            if not ok:
                continue
            try:
                ke = getattr(cl.Program(queue.context, src_e).build(), kn)
                oe = cl_array.empty(queue, n_wi, dtype=dt)
                extra[pname] = _bench_rate(
                    n_wi * iters * 8.0,
                    lambda k=ke, o=oe: k(queue, (n_wi,), None, o.data, np.int32(iters)),
                    warmup=lambda k=ke, o=oe: k(
                        queue, (n_wi,), None, o.data, np.int32(16)
                    ),
                    sync=queue.finish,
                )
                probes.append(pname)
            except Exception:  # noqa: BLE001
                pass

        try:
            o8, k8 = cl_array.empty(queue, n_wi, dtype=np.int32), prg.int8_dot
            extra["int8_giops"] = _bench_rate(
                n_wi * iters * 32.0,
                lambda: k8(queue, (n_wi,), None, o8.data, np.int32(iters)),
                warmup=lambda: k8(queue, (n_wi,), None, o8.data, np.int32(16)),
                sync=queue.finish,
            )
            probes.append("int8_giops")
        except Exception:  # noqa: BLE001
            pass

        try:
            d_c = cl_array.to_device(queue, _build_ptr_chase_cycle(262_144))
            d_s, k_ch, steps = (
                cl_array.empty(queue, 1, dtype=np.uint32),
                prg.ptr_chase,
                200_000,
            )
            dt_r = _bench_dt(
                lambda: k_ch(queue, (1,), (1,), d_c.data, d_s.data, np.int32(steps)),
                warmup=lambda: k_ch(
                    queue, (1,), (1,), d_c.data, d_s.data, np.int32(1000)
                ),
                sync=queue.finish,
            )
            extra["dram_latency_ns"] = (
                max(dt_r - launch_us * 1e-6, 1e-9) * 1e9
            ) / steps
            probes.append("dram_latency_ns")
        except Exception:  # noqa: BLE001
            pass

        try:
            hs = np.ones(4_194_304, dtype=np.float32)
            hd = np.empty(4_194_304, dtype=np.float32)
            db = cl.Buffer(queue.context, cl.mem_flags.READ_WRITE, size=hs.nbytes)
            extra["h2d_bw_gbs"] = _bench_rate(
                5 * hs.nbytes,
                lambda: cl.enqueue_copy(queue, db, hs),
                reps=5,
                sync=queue.finish,
            )
            extra["d2h_bw_gbs"] = _bench_rate(
                5 * hd.nbytes,
                lambda: cl.enqueue_copy(queue, hd, db),
                reps=5,
                sync=queue.finish,
            )
            probes.extend(["h2d_bw_gbs", "d2h_bw_gbs"])
        except Exception:  # noqa: BLE001
            pass

    return _CalibrationMeasurement(
        dram_bw_gbs=dram_bw,
        l1_bw_gbs=l1_bw,
        compute_gflops=fp32_gf,
        fp32_gflops=fp32_gf,
        launch_overhead_us=launch_us,
        detected_l3_mib=(l3_bytes / (1 << 20)) if l3_bytes else None,
        dram_probe_mib=actual_probe_bytes / (1 << 20),
        warp_size=warp_size,
        simd_width_bits=simd_bits,
        max_work_group_size=max_wg,
        local_mem_bytes=local_mem,
        compute_units=cus,
        probes_measured=probes,
        **extra,
    )


_CUDA_MICROBENCH_SRC = """
extern "C" __global__ void _cal_triad(float *__restrict__ c,
    const float *__restrict__ a, const float *__restrict__ b, float s, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) c[i] = a[i] + s * b[i];
}
extern "C" __global__ void _cal_sweep(float *__restrict__ dst,
    const float *__restrict__ src, int n, int reps) {
  int gid = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  for (int r = 0; r < reps; ++r) {
    float bias = 1.0f + (float)(r & 3) * 1e-6f;
    for (int i = gid; i < n; i += stride) dst[i] = src[i] + bias;
  }
}
extern "C" __global__ void _cal_smem_bw(float *__restrict__ out, int iters) {
  __shared__ float smem[256]; int tid = threadIdx.x;
  smem[tid] = 1.0f + (float)tid * 1e-3f; __syncthreads();
  float acc = 0.0f; int idx1 = (tid + 1) & 255;
  for (int r = 0; r < iters; ++r) {
    float v = smem[tid] + smem[idx1]; smem[tid] = v * 0.5f + 0.5f; acc += v;
  }
  if (tid == 0) out[blockIdx.x] = acc;
}
extern "C" __global__ void _cal_dp4a(int *__restrict__ out, int iters) {
  int gid = blockIdx.x * blockDim.x + threadIdx.x;
  int a = 0x01020304 ^ (gid & 7), b = 0x01010101, s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  for (int i = 0; i < iters; ++i) {
    #if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    s0=__dp4a(a,b,s0); s1=__dp4a(a^1,b,s1); s2=__dp4a(a^2,b,s2); s3=__dp4a(a^3,b,s3);
    #else
    s0 += (a & 0xff) + ((a >> 8) & 0xff) + ((a >> 16) & 0xff) + ((a >> 24) & 0xff);
    s1 += s0 & 3; s2 += s1 & 3; s3 += s2 & 3;
    #endif
  }
  out[gid] = s0 + s1 + s2 + s3;
}
extern "C" __global__ void _cal_ptr_chase(
    const unsigned int *__restrict__ next, unsigned int *__restrict__ out, int steps) {
  unsigned int idx = 0u; for (int i = 0; i < steps; ++i) idx = next[idx]; out[0] = idx;
}
extern "C" __global__ void _cal_noop() {}
"""


def _calibrate_cuda_or_preset(
    target: str, *, suite: str = "standard"
) -> _CalibrationMeasurement:
    """Run live CUDA microbench if nvcc + cuda.core + GPU exist, else SM preset."""
    from loopty.backends.lower import cuda_arch_of

    arch = cuda_arch_of(target)
    try:
        import cuda.core as core
        import torch

        if shutil.which("nvcc") is not None and torch.cuda.is_available():
            from loopty.backends.cuda.build import build_cubin

            props = torch.cuda.get_device_properties(0)
            cus = int(getattr(props, "multi_processor_count", 0) or 0) or None
            lmem = int(getattr(props, "shared_memory_per_block", 0) or 0) or 48 * 1024
            max_wg = int(getattr(props, "max_threads_per_block", 1024) or 1024)

            built = build_cubin(_CUDA_MICROBENCH_SRC, arch=arch)
            core.Device(0).set_current()
            code = core.ObjectCode.from_cubin(built.cubin, name="_cal_triad")
            stream = core.LEGACY_DEFAULT_STREAM
            sync = torch.cuda.synchronize
            probes = [
                "dram_bw_gbs",
                "l1_bw_gbs",
                "fp32_gflops",
                "launch_overhead_us",
                "topology_query",
            ]

            def _cu_mm(dim: int, dt_t: Any, reps: int = 5) -> float:
                x = torch.ones((dim, dim), dtype=dt_t, device="cuda")
                y = torch.ones((dim, dim), dtype=dt_t, device="cuda")
                return _bench_rate(
                    reps * 2.0 * (dim**3), lambda: x @ y, reps=reps, sync=sync
                )

            def _launch(cfg: Any, kern: Any, *kargs: Any) -> Any:
                return lambda: core.launch(stream, cfg, kern, *kargs)

            n = 16_777_216
            a = torch.ones(n, dtype=torch.float32, device="cuda")
            b = torch.full((n,), 2.0, dtype=torch.float32, device="cuda")
            c = torch.empty(n, dtype=torch.float32, device="cuda")
            cfg = core.LaunchConfig(grid=((n + 255) // 256, 1, 1), block=(256, 1, 1))
            cfg1 = core.LaunchConfig(grid=(1, 1, 1), block=(1, 1, 1))
            pa, pb, pc = (
                np.uint64(a.data_ptr()),
                np.uint64(b.data_ptr()),
                np.uint64(c.data_ptr()),
            )
            dram_bw = _bench_rate(
                10 * n * 12,
                _launch(
                    cfg,
                    code.get_kernel("_cal_triad"),
                    pc,
                    pa,
                    pb,
                    np.float32(1.5),
                    np.int32(n),
                ),
                reps=10,
                sync=sync,
            )
            fp32_gf = _cu_mm(2048, torch.float32)
            dt_noop = _bench_dt(
                _launch(cfg1, code.get_kernel("_cal_noop")), reps=100, sync=sync
            )
            launch_us = (dt_noop / 100) * 1e6
            l1_bw = dram_bw * 3.0
            extra: dict[str, Any] = {}

            if suite == "full":
                k_sw = code.get_kernel("_cal_sweep")

                def _cu_sw(n_pt: int, ws: int) -> float:
                    reps = max(4, min(2000, (128 << 20) // ws))
                    gx = min((n_pt + 255) // 256, max(1, (cus or 32) * 8))
                    cs = core.LaunchConfig(grid=(gx, 1, 1), block=(256, 1, 1))
                    return _bench_rate(
                        reps * n_pt * 8.0,
                        _launch(cs, k_sw, pc, pa, np.int32(n_pt), np.int32(reps)),
                        warmup=_launch(cs, k_sw, pc, pa, np.int32(n_pt), np.int32(1)),
                        sync=sync,
                    )

                sweep = _run_cache_sweep(32_768, 64 << 20, _cu_sw)
                l1_s, l2_bw, dram_bw, l1_sz, l2_sz = _apply_cache_sweep(
                    sweep, dram_bw, dram_bw, probes, dram_probe_bytes=n * 12
                )
                l1_bw = max(l1_s, dram_bw)

                n_blk, sm_it = max(64, (cus or 32) * 4), 2048
                sm_out = torch.empty(n_blk, dtype=torch.float32, device="cuda")
                psm = np.uint64(sm_out.data_ptr())
                c_sm = core.LaunchConfig(grid=(n_blk, 1, 1), block=(256, 1, 1))
                k_sm = code.get_kernel("_cal_smem_bw")
                smem_bw = _bench_rate(
                    n_blk * 256 * sm_it * 12.0,
                    _launch(c_sm, k_sm, psm, np.int32(sm_it)),
                    warmup=_launch(c_sm, k_sm, psm, np.int32(32)),
                    sync=sync,
                )
                fp64_gf = _cu_mm(1024, torch.float64)
                probes.extend(["local_mem_bw_gbs", "fp64_gflops"])
                try:
                    fp16_gf: float | None = _cu_mm(2048, torch.float16)
                    probes.append("fp16_gflops")
                except Exception:  # noqa: BLE001
                    fp16_gf = None

                n_th, dp_it = max(65_536, (cus or 32) * 2048), 2048
                dp_out = torch.empty(n_th, dtype=torch.int32, device="cuda")
                pdp = np.uint64(dp_out.data_ptr())
                c_dp = core.LaunchConfig(grid=(n_th // 256, 1, 1), block=(256, 1, 1))
                k_dp = code.get_kernel("_cal_dp4a")
                i8_g = _bench_rate(
                    n_th * dp_it * 32.0,
                    _launch(c_dp, k_dp, pdp, np.int32(dp_it)),
                    warmup=_launch(c_dp, k_dp, pdp, np.int32(32)),
                    sync=sync,
                )
                d_cyc = torch.from_numpy(
                    _build_ptr_chase_cycle(524_288).view(np.int32)
                ).to("cuda")
                d_snk = torch.empty(1, dtype=torch.int32, device="cuda")
                pcy, psn = np.uint64(d_cyc.data_ptr()), np.uint64(d_snk.data_ptr())
                k_ch = code.get_kernel("_cal_ptr_chase")
                dt_ch = _bench_dt(
                    _launch(cfg1, k_ch, pcy, psn, np.int32(200_000)),
                    warmup=_launch(cfg1, k_ch, pcy, psn, np.int32(1000)),
                    sync=sync,
                )
                n_x = 8_388_608
                ht = torch.ones(n_x, dtype=torch.float32)
                dt_buf = torch.empty(n_x, dtype=torch.float32, device="cuda")
                ho = torch.empty(n_x, dtype=torch.float32)
                extra.update(
                    cache_sweep=sweep,
                    l2_bw_gbs=l2_bw,
                    l1_size_bytes=l1_sz,
                    l2_size_bytes=l2_sz,
                    local_mem_bw_gbs=smem_bw,
                    fp64_gflops=fp64_gf,
                    fp16_gflops=fp16_gf,
                    int8_giops=i8_g,
                    dram_latency_ns=(max(dt_ch - launch_us * 1e-6, 1e-9) * 1e9)
                    / 200_000,
                    h2d_bw_gbs=_bench_rate(
                        5 * n_x * 4.0, lambda: dt_buf.copy_(ht), reps=5, sync=sync
                    ),
                    d2h_bw_gbs=_bench_rate(
                        5 * n_x * 4.0, lambda: ho.copy_(dt_buf), reps=5, sync=sync
                    ),
                )
                probes.extend(
                    ["int8_giops", "dram_latency_ns", "h2d_bw_gbs", "d2h_bw_gbs"]
                )

            return _CalibrationMeasurement(
                dram_bw_gbs=dram_bw,
                l1_bw_gbs=l1_bw,
                compute_gflops=fp32_gf,
                fp32_gflops=fp32_gf,
                launch_overhead_us=launch_us,
                dram_probe_mib=(n * 12) / (1 << 20),
                warp_size=32,
                simd_width_bits=128,
                max_work_group_size=max_wg,
                local_mem_bytes=lmem,
                compute_units=cus,
                probes_measured=probes,
                **extra,
            )
    except Exception:  # noqa: BLE001
        pass

    preset = (
        "hopper_gpu"
        if arch.startswith("sm_90")
        else ("blackwell_gpu" if arch.startswith("sm_100") else "generic_gpu")
    )
    return _measurement_from_hardware_profile(preset)


def calibrate_device(
    target: str = "c",
    *,
    device: Any = None,
    suite: str = "standard",
    cache: bool = True,
    force: bool = False,
    cache_dir: Path | str | None = None,
) -> CalibratedDevice:
    """Measure (or load cached) sustained hardware ceilings for ``target``."""
    suite_norm = str(suite).strip().lower()
    if suite_norm not in ("standard", "full"):
        raise ValueError(
            f"unknown calibration suite {suite!r}; expected 'standard' or 'full'"
        )

    norm = _normalize_target(target)
    ocl_queue = wasm_tc = wasm_rt = None
    if norm == "opencl":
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
            return CalibratedDevice.from_dict(
                json.loads(cache_file.read_text(encoding="utf-8"))
            )
        except Exception:  # noqa: BLE001 - corrupt cache -> recalibrate
            pass

    if norm == "opencl" and ocl_queue is not None:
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
        measured = _calibrate_c_compiled(suite=suite_norm) or _calibrate_numpy_fallback(
            suite=suite_norm
        )

    opt_kw: dict[str, Any] = {
        k: _clean_float(getattr(measured, k))
        for k in CalibratedDevice._OPT_FLOAT_FIELDS
    }
    opt_kw.update(
        {k: _clean_int(getattr(measured, k)) for k in CalibratedDevice._OPT_INT_FIELDS}
    )
    profile = CalibratedDevice(
        target=norm,
        fingerprint=fingerprint,
        device_label=label,
        dram_bw_gbs=_clean_float(measured.dram_bw_gbs) or 0.0,
        l1_bw_gbs=_clean_float(measured.l1_bw_gbs) or 0.0,
        compute_gflops=_clean_float(measured.compute_gflops) or 0.0,
        launch_overhead_us=_clean_float(measured.launch_overhead_us) or 0.0,
        calibrated_at=time.time(),
        cache_sweep=measured.cache_sweep,
        probes_measured=list(measured.probes_measured),
        **opt_kw,
    )
    if cache:
        try:
            root.mkdir(parents=True, exist_ok=True)
            tmp = cache_file.with_suffix(".tmp")
            payload = json.dumps(profile.to_dict(), indent=2, allow_nan=False) + "\n"
            tmp.write_text(payload, encoding="utf-8")
            tmp.replace(cache_file)
        except OSError:
            pass
    return profile


# }}}


# {{{ Compiler feedback parsing (ptxas + clang -Rpass)


@dataclass(frozen=True)
class CompilerFeedback:
    """Structured backend compiler diagnostics from ``ptxas`` or ``clang``.

    ``ptxas`` counts the bytes that a kernel spills, ``clang`` the instructions that
    do it (``spills`` and ``reloads``). ``failure`` says why there is no report, where
    the compiler is missing or refused the source. Then the zeros mean nothing.
    """

    compiler: str
    kernel_name: str | None = None
    registers: int | None = None
    spill_stores_bytes: int = 0
    spill_loads_bytes: int = 0
    shared_mem_bytes: int = 0
    const_mem_bytes: int = 0
    stack_frame_bytes: int = 0
    spills: int | None = None
    reloads: int | None = None
    failure: str | None = None
    vectorized_loops: tuple[dict[str, Any], ...] = ()
    missed_vectorizations: tuple[dict[str, Any], ...] = ()
    raw_diagnostics: str = ""
    #: What the build did otherwise than its options say, and why.
    note: str = ""

    @property
    def zero_spills(self) -> bool | None:
        """Whether all values stayed in registers; None if the compiler did not say."""
        if self.failure or (self.registers is None and self.spills is None):
            return None
        return not (
            self.spill_stores_bytes
            or self.spill_loads_bytes
            or self.spills
            or self.reloads
        )

    def summary(self) -> str:
        lines = [f"### Compiler Feedback (`{self.compiler}`)"]
        if self.kernel_name:
            lines.append(f"- Kernel: `{self.kernel_name}`")
        if self.failure:
            lines.append(f"- No report: {self.failure}")
        if self.note:
            lines.append(f"- {self.note}")
        if self.spills is not None:
            lines.append(
                f"- Spills: **{self.spills}** stores / **{self.reloads}** loads"
            )
        if self.registers is not None:
            lines.extend(
                [
                    f"- Registers: **{self.registers}**, shared mem: "
                    f"**{self.shared_mem_bytes} B**, const mem: "
                    f"**{self.const_mem_bytes} B**",
                    f"- Spills: **{self.spill_stores_bytes} B** stores / "
                    f"**{self.spill_loads_bytes} B** loads "
                    f"(stack frame: {self.stack_frame_bytes} B)",
                ]
            )
        if self.vectorized_loops or self.missed_vectorizations:
            lines.append(
                f"- Vectorized loops: **{len(self.vectorized_loops)}**, "
                f"missed: **{len(self.missed_vectorizations)}**"
            )
            lines.extend(
                f"  - L{it['line']}: width={it.get('width')}, "
                f"interleave={it.get('interleave')}"
                for it in self.vectorized_loops[:5]
            )
            lines.extend(
                f"  - L{it['line']} missed: {it['reason']}"
                for it in self.missed_vectorizations[:5]
            )
        return "\n".join(lines)


_PTXAS_ENTRY_RE = re.compile(r"Compiling entry function\s+'([^']+)'")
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
    m_entry = _PTXAS_ENTRY_RE.search(text)
    m_regs = _PTXAS_REGS_RE.search(text)
    m_smem = _PTXAS_SMEM_RE.search(text)
    stack_frame = spill_stores = spill_loads = 0
    for m in _PTXAS_SPILL_RE.finditer(text):
        stack_frame = max(stack_frame, int(m.group("stack")))
        spill_stores += int(m.group("stores"))
        spill_loads += int(m.group("loads"))
    smem = (
        int(m_smem.group(1)) + (int(m_smem.group(2)) if m_smem.group(2) else 0)
        if m_smem
        else 0
    )
    return CompilerFeedback(
        compiler="ptxas",
        kernel_name=m_entry.group(1) if m_entry else None,
        registers=int(m_regs.group(1)) if m_regs else None,
        spill_stores_bytes=spill_stores,
        spill_loads_bytes=spill_loads,
        shared_mem_bytes=smem,
        const_mem_bytes=sum(int(m.group(1)) for m in _PTXAS_CMEM_RE.finditer(text)),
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


_CLANG_REGALLOC_RE = re.compile(
    r"remark:.*generated in function \[-Rpass-missed=regalloc\]"
)
_CLANG_SPILLS_RE = re.compile(r"(\d+) (?:folded )?(spills|reloads)\b")


def parse_clang_rpass(text: str) -> CompilerFeedback:
    """Parse the ``loop-vectorize`` and ``regalloc`` remarks of ``clang``.

    ``regalloc`` counts are read from the lines "generated in function", which include
    the loops of the function. Without any ``regalloc`` line the counts are ``None``.
    """
    vectorized: list[dict[str, Any]] = []
    missed: list[dict[str, Any]] = []
    counts = {"spills": 0, "reloads": 0}
    counted = False
    for line in text.splitlines():
        if _CLANG_REGALLOC_RE.search(line):
            counted = True
            for number, what in _CLANG_SPILLS_RE.findall(line):
                counts[what] += int(number)
        elif m := _CLANG_VEC_RE.search(line):
            vectorized.append(
                {
                    "line": int(m.group("line")),
                    "width": int(m.group("width")) if m.group("width") else None,
                    "interleave": (
                        int(m.group("interleave")) if m.group("interleave") else None
                    ),
                    "message": line.strip(),
                }
            )
        elif m := _CLANG_MISSED_RE.search(line):
            reason = (m.group("reason") or "unspecified").strip()
            missed.append({"line": int(m.group("line")), "reason": reason})
    return CompilerFeedback(
        compiler="clang",
        spills=counts["spills"] if counted else None,
        reloads=counts["reloads"] if counted else None,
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
    search_dirs = [
        d
        for env in ("LLVM_PATH", "LLVM_BIN")
        if (val := os.environ.get(env))
        for d in (val, os.path.join(val, "bin"))
        if d == val or os.path.isdir(d)
    ]
    path = os.pathsep.join([*search_dirs, os.environ.get("PATH", "")])
    return shutil.which("clang", path=path)


def _compile_and_diag(
    prefix: str, src_name: str, obj_name: str, source: str, cmd_prefix: list[str]
) -> tuple[str, str | None]:
    """Compile ``source`` in a temp directory: the diagnostics, and why it failed."""
    with tempfile.TemporaryDirectory(prefix=prefix) as td:
        src_p, obj_p = Path(td) / src_name, Path(td) / obj_name
        src_p.write_text(source)
        done = subprocess.run(
            [*cmd_prefix, str(src_p), "-o", str(obj_p)],
            capture_output=True,
            text=True,
            check=False,
        )
        text = done.stdout + "\n" + done.stderr
        if done.returncode == 0:
            return text, None
        name = Path(cmd_prefix[0]).name
        why = next((ln for ln in text.splitlines() if "error" in ln), text.strip())
        code = done.returncode
        return text, f"{name} refused the source (exit {code}): {why.strip()}"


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
            from loopty.backends.wasm import inspect_wasm_binary

            info = inspect_wasm_binary(wasm_bytes)
            top = ", ".join(
                f"{k}={v}" for k, v in list(info["simd_opcode_breakdown"].items())[:6]
            )
            binary_note = (
                f"\n[wasm binary] {info['size_bytes']} B total, "
                f"{info['code_bytes']} B code, "
                f"{info['simd_opcode_count']} SIMD128 opcodes"
                + (f" ({top})" if top else "")
            )
        except Exception:  # noqa: BLE001
            binary_note = ""

    cmd_builder: list[str] | None = None
    if (clang := _find_clang_binary()) is not None:
        cmd_builder = [
            clang,
            "--target=wasm32",
            "-O3",
            *C_FLAGS,
            "-msimd128",
            *(["-mrelaxed-simd"] if relaxed else []),
            "-mnontrapping-fptoint",
            "-mbulk-memory",
            "-msign-ext",
            "-ffreestanding",
            "-Rpass=loop-vectorize",
            "-Rpass-missed=loop-vectorize",
            "-c",
        ]
    else:
        from loopty.backends.wasm import detect_wasm_toolchain

        tc = detect_wasm_toolchain()
        if tc is not None and tc.kind == "zig":
            ext = "+relaxed_simd" if relaxed else ""
            mcpu = f"generic+simd128{ext}+nontrapping_fptoint+bulk_memory+sign_ext"
            cmd_builder = [
                tc.compiler,
                "cc",
                "-target",
                "wasm32-freestanding",
                f"-mcpu={mcpu}",
                "-O3",
                *C_FLAGS,
                "-Rpass=loop-vectorize",
                "-Rpass-missed=loop-vectorize",
                "-c",
            ]

    if cmd_builder is None:
        return CompilerFeedback(
            compiler="clang-wasm32",
            kernel_name=kernel_name,
            failure="no clang or zig on PATH",
            raw_diagnostics=(
                "wasm32 compiler (clang/zig) not found on PATH; "
                "skipping wasm32 -Rpass inspection" + binary_note
            ),
        )

    text, failure = _compile_and_diag(
        "loopty_wasm_rpass_", "kernel.c", "kernel.o", source, cmd_builder
    )
    diag = text.strip() + binary_note
    parsed = parse_clang_rpass(diag)
    return CompilerFeedback(
        compiler="clang-wasm32",
        kernel_name=kernel_name,
        spills=parsed.spills,
        reloads=parsed.reloads,
        failure=failure,
        vectorized_loops=parsed.vectorized_loops,
        missed_vectorizations=parsed.missed_vectorizations,
        raw_diagnostics=diag,
    )


def inspect_compiler_feedback(
    sched_or_code: Any, *, target: str | None = None, arch: str | None = None
) -> CompilerFeedback:
    """Invoke ``clang`` (host or ``wasm32``) or ``nvcc`` for real diagnostics."""
    kernel_name: str | None = None
    wasm_bytes: bytes | None = None
    note = ""
    if _is_wasm_compiled(sched_or_code):
        mod = sched_or_code.module
        note = str(getattr(mod, "fast_math_note", ""))
        source, wasm_bytes = str(mod.c_source), bytes(mod.wasm_bytes)
        kernel_name = str(getattr(sched_or_code, "kernel_name", "") or "") or None
        raw_target = target or _wasm_raw_target(mod)
    elif _is_wasm_module(sched_or_code):
        note = str(getattr(sched_or_code, "fast_math_note", ""))
        source = str(sched_or_code.c_source)
        wasm_bytes = bytes(sched_or_code.wasm_bytes)
        kernel_name = next(iter(getattr(sched_or_code, "exports", {}) or {}), None)
        raw_target = target or _wasm_raw_target(sched_or_code)
    elif isinstance(sched_or_code, str):
        source, raw_target = sched_or_code, target or "c"
    else:
        raw_target = target or getattr(sched_or_code, "target", "c")
        term = getattr(sched_or_code, "term", None)
        kernel_name = getattr(term, "name", None) or getattr(
            sched_or_code, "name", None
        )
        if _normalize_target(raw_target) == "wasm":
            from loopty.backends.wasm import emit_wasm_c

            source = emit_wasm_c(
                sched_or_code, simd128=True, relaxed_simd=_is_wasm_relaxed(raw_target)
            )
        else:
            from loopty.backends.executor import emit_code

            source = emit_code(sched_or_code)

    eff_target = _normalize_target(raw_target)
    if eff_target == "wasm":
        said = _inspect_wasm_compiler_feedback(
            source,
            raw_target=raw_target,
            kernel_name=kernel_name,
            wasm_bytes=wasm_bytes,
        )
        return replace(said, note=note)
    if eff_target == "cuda":
        if (nvcc := shutil.which("nvcc")) is None:
            return CompilerFeedback(
                compiler="ptxas",
                failure="no nvcc on PATH",
                raw_diagnostics="nvcc not found on PATH; skipping ptxas inspection",
            )
        from loopty.backends.cuda.build import (
            _select_host_compiler,
            contraction_flags,
        )
        from loopty.backends.lower import cuda_arch_of

        sm = arch or cuda_arch_of(
            target or getattr(sched_or_code, "__dict__", {}).get("_raw_target", "cuda")
        )
        try:
            ccbin, compat = _select_host_compiler(nvcc)
        except FileNotFoundError as error:
            return CompilerFeedback(compiler="ptxas", failure=str(error))
        cmd = [nvcc, "-cubin", "-O3", f"-arch={sm}", "--ptxas-options=-v"]
        cmd += [*compat, *contraction_flags(source), "-ccbin", ccbin]
        text, failure = _compile_and_diag(
            "loopty_ptxas_", "kernel.cu", "kernel.cubin", source, cmd
        )
        return replace(parse_ptxas_output(text), failure=failure)
    if (clang := _find_clang_binary()) is not None:
        cmd = [
            clang,
            "-O3",
            *C_FLAGS,
            "-march=native",
            *(["-fopenmp-simd"] if "#pragma omp" in source else []),
            "-Rpass=loop-vectorize",
            "-Rpass-missed=loop-vectorize",
            "-Rpass-missed=regalloc",
            "-c",
        ]
        text, failure = _compile_and_diag(
            "loopty_rpass_", "kernel.c", "kernel.o", source, cmd
        )
        found = parse_clang_rpass(text)
        if failure is None and found.spills is None:
            found = replace(found, spills=0, reloads=0)  # nothing to remark on
        return replace(found, failure=failure)
    return CompilerFeedback(
        compiler="clang",
        failure="no clang on PATH",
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
        gbs = (
            f"{self.achieved_gbs:.2f} GB/s" if self.achieved_gbs is not None else "n/a"
        )
        gf = (
            f"{self.achieved_gflops:.2f} GFLOP/s"
            if self.achieved_gflops is not None
            else "n/a"
        )
        bw_p = (
            f"{self.bw_roofline_pct:.1f}%"
            if self.bw_roofline_pct is not None
            else "n/a"
        )
        cm_p = (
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
            f"| Achieved Bandwidth | {gbs} ({bw_p} of "
            f"{self.device.dram_bw_gbs:.1f} GB/s STREAM) |",
            f"| Achieved Compute | {gf} ({cm_p} of "
            f"{self.device.compute_gflops:.1f} GFLOP/s) |",
        ]
        if self.ablation_ratio is not None:
            lines.append(f"| Dtype-Width Ablation Ratio | {self.ablation_ratio:.2f}x |")
        lines.append(f"| Diagnosis | **{self.diagnosis}** |")
        if self.compiler_feedback is not None:
            lines.extend(["", self.compiler_feedback.summary()])
        return "\n".join(lines)


def _infer_bytes_moved(inputs: Mapping[str, Any]) -> int:
    return sum(
        int(v.nbytes) if hasattr(v, "nbytes") else int(v.numpy().nbytes)
        for v in inputs.values()
        if hasattr(v, "nbytes") or hasattr(v, "numpy")
    )


def _copy_inputs(inputs: Mapping[str, Any]) -> dict[str, Any]:
    from loopty.ir.arr import Arr

    return {
        k: (
            Arr.from_numpy(v.numpy().copy())
            if isinstance(v, Arr)
            else (v.copy() if isinstance(v, np.ndarray) else v)
        )
        for k, v in inputs.items()
    }


def _cuda_sync_fn() -> Callable[[], None] | None:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.synchronize
    except ImportError:
        pass
    return None


def _resolve_runner_and_sync(
    sched_or_compiled: Any, *, target: str, queue: Any
) -> tuple[Callable[..., Any], Callable[[], None] | None, str]:
    name = _object_display_name(sched_or_compiled)
    if hasattr(sched_or_compiled, "compiled") and not callable(sched_or_compiled):
        norm = _normalize_target(getattr(sched_or_compiled, "target", target))
        if norm == "opencl":
            sync = queue.finish if queue is not None else None
            return sched_or_compiled.compiled(queue), sync, name
        sync = _cuda_sync_fn() if norm == "cuda" else None
        return sched_or_compiled.compiled(), sync, name
    norm = _normalize_target(target)
    sync = (
        queue.finish
        if (norm == "opencl" and queue is not None)
        else (_cuda_sync_fn() if norm == "cuda" else None)
    )
    return sched_or_compiled, sync, name


_WASM_PROFILE_JS_SCRIPT = r"""
const fs = require("fs");
const meta = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const wasmBytes = fs.readFileSync(meta.wasmPath), inBuf = fs.readFileSync(meta.inPath);
(async () => {
  const { instance } = await WebAssembly.instantiate(wasmBytes, {});
  const ex = instance.exports, mem = ex.memory, fn = ex[meta.kernel];
  if (typeof fn !== "function") throw new Error("Missing Wasm export: " + meta.kernel);
  const a16 = (x) => (x + 15) & ~15;
  let cur = a16(ex.__heap_base ? Number(ex.__heap_base.value) : 65536);
  const ptrMap = {}, callArgs = [];
  for (const p of meta.params) {
    if (p.isPointer) {
      ptrMap[p.name] = { ptr: cur, nbytes: p.nbytes };
      callArgs.push(cur);
      cur = a16(cur + Math.max(p.nbytes, 16));
    } else callArgs.push(p.wasmType === "i64" ? BigInt(p.value) : Number(p.value));
  }
  if (cur > mem.buffer.byteLength)
    mem.grow(Math.ceil((cur - mem.buffer.byteLength) / 65536));
  const memU8 = new Uint8Array(mem.buffer);
  for (const p of meta.params)
    if (p.isPointer && p.nbytes > 0)
      memU8.set(inBuf.subarray(p.inOffset, p.inOffset + p.nbytes), ptrMap[p.name].ptr);
  for (let w = 0; w < (meta.warmup || 0); w++) fn(...callArgs);
  const samplesMs = [], reps = Math.max(1, meta.repeats || 1);
  for (let r = 0; r < reps; r++) {
    const t0 = process.hrtime.bigint(); fn(...callArgs);
    samplesMs.push(Number(process.hrtime.bigint() - t0) / 1e6);
  }
  process.stdout.write(JSON.stringify({ samplesMs }));
})().catch((e) => {
  process.stderr.write(String((e && e.stack) || e) + "\n"); process.exit(1);
});
"""


def _summarize_samples_ms(samples_ms: list[float]) -> tuple[float, float, float]:
    ordered = sorted(float(s) for s in samples_ms)
    n = len(ordered) - 1
    p10 = ordered[max(0, int(0.1 * n))]
    p90 = ordered[min(n, int(0.9 * n))]
    return float(statistics.median(ordered)), float(p10), float(p90)


def _time_wasm_module(
    mod: Any,
    kernel_name: str,
    inputs: Mapping[str, Any],
    *,
    warmup: int,
    repeats: int,
    runtime: str | None = None,
) -> tuple[float, float, float]:
    """Time a compiled :class:`~loopty.backends.wasm.WasmModule` in-process per
    iteration."""
    from loopty.backends.wasm import (
        _align_up,
        _bind_wasm_arguments,
        detect_wasm_runtime,
    )

    rt = detect_wasm_runtime(runtime)
    if rt is None:
        raise RuntimeError(
            "no WebAssembly runtime found; install 'wasmtime', 'node', or 'bun'"
        )
    sig = mod.exports[kernel_name]
    bound = _bind_wasm_arguments(
        sig,
        getattr(mod, "_terms", {}).get(kernel_name),
        getattr(mod, "_lowerings", {}).get(kernel_name),
        inputs,
    )
    n_warmup, n_repeats = max(0, warmup), max(1, repeats)

    if rt == "wasmtime":
        store, exports, mem, hb = _wasmtime_instantiate(
            mod.wasm_bytes, relaxed_simd=bool(getattr(mod, "relaxed_simd", False))
        )
        fn = exports[sig.name]
        cursor = _align_up(hb, 16)
        offsets: dict[str, tuple[int, int]] = {}
        call_args: list[Any] = []
        for p in sig.params:
            if p.is_pointer:
                arr: np.ndarray = bound[p.name]
                offsets[p.name] = (cursor, arr.nbytes)
                call_args.append(cursor)
                cursor = _align_up(cursor + max(arr.nbytes, 16), 16)
            else:
                call_args.append(bound[p.name])
        base_addr = _wasmtime_ensure_mem(mem, store, cursor)
        for name, (ptr, nbytes) in offsets.items():
            if nbytes > 0:
                ctypes.memmove(base_addr + ptr, bound[name].ctypes.data, nbytes)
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
        in_p, meta_p, run_p = tmp / "in.bin", tmp / "meta.json", tmp / "prof.cjs"
        run_p.write_text(_WASM_PROFILE_JS_SCRIPT)
        chunks: list[bytes] = []
        in_off = 0
        pmeta: list[dict[str, Any]] = []
        for p in sig.params:
            if p.is_pointer:
                raw = bound[p.name].tobytes(order="C")
                pmeta.append(
                    {
                        "name": p.name,
                        "isPointer": True,
                        "wasmType": "i32",
                        "nbytes": len(raw),
                        "inOffset": in_off,
                    }
                )
                chunks.append(raw)
                in_off += len(raw)
            else:
                val = bound[p.name]
                pmeta.append(
                    {
                        "name": p.name,
                        "isPointer": False,
                        "wasmType": p.wasm_type,
                        "value": str(val) if p.wasm_type == "i64" else val,
                    }
                )
        in_p.write_bytes(b"".join(chunks))
        meta_p.write_text(
            json.dumps(
                {
                    "wasmPath": str(wasm_path),
                    "inPath": str(in_p),
                    "kernel": sig.name,
                    "params": pmeta,
                    "warmup": n_warmup,
                    "repeats": n_repeats,
                }
            )
        )
        done = subprocess.run(
            [rt_bin, str(run_p), str(meta_p)],
            capture_output=True,
            text=True,
            check=False,
        )
        if done.returncode != 0:
            raise RuntimeError(
                f"WebAssembly profiling via {rt_bin!r} failed:\n{done.stderr}"
            )
        return _summarize_samples_ms(json.loads(done.stdout.strip())["samplesMs"])


def _object_display_name(obj: Any) -> str:
    if _is_wasm_compiled(obj):
        return str(obj.kernel_name)
    if _is_wasm_module(obj) and (exports := getattr(obj, "exports", {}) or {}):
        return str(next(iter(exports)))
    name = getattr(obj, "name", None)
    if name is None and hasattr(obj, "term"):
        name = getattr(obj.term, "name", None)
    return str(
        name if name is not None else getattr(obj, "__name__", type(obj).__name__)
    )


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
        if _is_wasm_compiled(obj) or _is_wasm_module(obj):
            from loopty.backends.wasm import detect_wasm_runtime

            req_rt = getattr(obj, "runtime", None) if _is_wasm_compiled(obj) else None
            rt = detect_wasm_runtime(req_rt)
            if rt is None:
                return name, None, "no wasm runtime (wasmtime/node/bun) found on PATH"
            mod = obj.module if _is_wasm_compiled(obj) else obj
            kn = obj.kernel_name if _is_wasm_compiled(obj) else next(iter(obj.exports))
            t = _time_wasm_module(
                mod, kn, inputs, warmup=warmup, repeats=repeats, runtime=rt
            )
            return kn, t, None
        if (
            hasattr(obj, "lowering")
            or hasattr(obj, "term")
            or (hasattr(obj, "compiled") and not callable(obj))
        ):
            from loopty.backends.wasm import (
                compile_wasm,
                detect_wasm_runtime,
                detect_wasm_toolchain,
            )

            tc, rt = detect_wasm_toolchain(), detect_wasm_runtime()
            missing = [
                msg
                for present, msg in (
                    (
                        tc is not None,
                        "wasm32 compiler toolchain (clang+wasm-ld/zig/emcc)",
                    ),
                    (rt is not None, "wasm runtime (wasmtime/node/bun)"),
                )
                if not present
            ]
            if missing:
                return name, None, "missing " + " and ".join(missing)
            mod = compile_wasm(
                obj, simd128=True, relaxed_simd=_is_wasm_relaxed(raw_target)
            )
            kn = next(iter(mod.exports))
            t = _time_wasm_module(
                mod, kn, inputs, warmup=warmup, repeats=repeats, runtime=rt
            )
            return kn, t, None

    runner, sync, rname = _resolve_runner_and_sync(obj, target=eff_target, queue=queue)
    return (
        rname,
        _time_runner(runner, inputs, sync=sync, warmup=warmup, repeats=repeats),
        None,
    )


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
    if bw_pct is not None and compute_pct is not None and compute_pct > bw_pct:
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
    """Profile a Schedule/Compiled/WasmModule kernel against calibrated ceilings."""
    if target is not None:
        raw_target = target
    elif _is_wasm_compiled(sched_or_compiled):
        raw_target = _wasm_raw_target(sched_or_compiled.module)
    elif _is_wasm_module(sched_or_compiled):
        raw_target = _wasm_raw_target(sched_or_compiled)
    else:
        raw_target = str(getattr(sched_or_compiled, "target", "c"))

    eff_target = _normalize_target(raw_target)
    dev = (
        device_profile
        if device_profile is not None
        else calibrate_device(raw_target, device=queue)
    )
    can_fb = (
        hasattr(sched_or_compiled, "lowering")
        or hasattr(sched_or_compiled, "term")
        or _is_wasm_module(sched_or_compiled)
        or _is_wasm_compiled(sched_or_compiled)
    )
    feedback = (
        inspect_compiler_feedback(sched_or_compiled, target=raw_target)
        if (collect_compiler_feedback and can_fb)
        else None
    )

    name, timings, degraded = _measure_target_object(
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
            diagnosis=f"wasm profiling unavailable ({degraded})",
            device=dev,
            compiler_feedback=feedback,
        )

    median_ms, p10_ms, p90_ms = timings
    sec = max(median_ms / 1e3, 1e-12)
    nb = (
        float(bytes_moved)
        if bytes_moved is not None
        else float(_infer_bytes_moved(inputs))
    )
    gbs = (nb / (sec * 1e9)) if nb > 0 else None
    gflops = (float(flops) / (sec * 1e9)) if flops is not None and flops > 0 else None
    bw_p = (
        (100.0 * gbs / dev.dram_bw_gbs)
        if gbs is not None and dev.dram_bw_gbs > 0
        else None
    )
    cm_p = (
        (100.0 * gflops / dev.compute_gflops)
        if gflops is not None and dev.compute_gflops > 0
        else None
    )
    fracs = [p / 100.0 for p in (bw_p, cm_p) if p is not None]

    ablation_ratio: float | None = None
    if dtype_ablation_fn is not None:
        alt = dtype_ablation_fn()
        if isinstance(alt, int | float):
            alt_ms = float(alt)
        elif isinstance(alt, tuple) and len(alt) == 2:
            _, alt_t, _ = _measure_target_object(
                alt[0],
                alt[1],
                raw_target=raw_target,
                eff_target=eff_target,
                queue=queue,
                warmup=warmup,
                repeats=repeats,
            )
            alt_ms = alt_t[0] if alt_t is not None else 0.0
        else:
            raise TypeError(
                "dtype_ablation_fn must return (sched_or_compiled, inputs) or float ms"
            )
        if alt_ms > 0:
            ablation_ratio = median_ms / alt_ms

    diag = _classify_bottleneck(
        bw_pct=bw_p, compute_pct=cm_p, ablation_ratio=ablation_ratio
    )
    return ProfileReport(
        name=name,
        target=eff_target,
        median_ms=median_ms,
        p10_ms=p10_ms,
        p90_ms=p90_ms,
        achieved_gbs=gbs,
        achieved_gflops=gflops,
        bw_roofline_pct=bw_p,
        compute_roofline_pct=cm_p,
        roofline_fraction=max(fracs) if fracs else None,
        ablation_ratio=ablation_ratio,
        diagnosis=diag,
        device=dev,
        compiler_feedback=feedback,
    )


# }}}
