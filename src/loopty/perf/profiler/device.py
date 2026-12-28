"""CalibratedDevice schema, host topology/cache probes, and device fingerprinting."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import statistics
import subprocess
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

_DEFAULT_PROFILE_DIR = Path.home() / ".cache" / "loopty" / "profiles"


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
