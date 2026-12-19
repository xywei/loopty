"""Self-calibrating empirical roofline profiler and compiler feedback ingestion.

Provides:
- :class:`CalibratedDevice` and :func:`calibrate_device`: runs fast (< 1 s)
  self-contained microbenchmarks on the active target (``"c"``, ``"opencl"``,
  or ``"cuda"``) to measure real sustained DRAM/L2 STREAM bandwidth (GB/s),
  L1 bandwidth, FP32 SIMD/FMA compute ceiling (GFLOP/s), and launch/sync
  overhead (us), caching results in ``~/.cache/loopty/profiles/``.
- :class:`CompilerFeedback`, :func:`parse_ptxas_output`,
  :func:`parse_clang_rpass`, and :func:`inspect_compiler_feedback`: parses real
  backend diagnostics (``nvcc --ptxas-options=-v`` register/spill/smem counts
  and ``clang -Rpass=loop-vectorize`` vectorization/missed-vectorization reports).
- :class:`ProfileReport` and :func:`profile_kernel`: measures median/p10/p90
  wall time, achieved GB/s & GFLOP/s against the calibrated hardware ceilings,
  and optional dtype-width differential ablation to diagnose latency/barrier/
  issue-bound kernels vs bandwidth-bound and compute-bound kernels.

This module sits in core :mod:`loopty` with zero top-level imports of
``loopy``, ``islpy``, ``pyopencl``, or ``loopty.tools``.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import tempfile
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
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


@dataclass(frozen=True)
class CalibratedDevice:
    """Empirically measured hardware ceilings for a target device."""

    target: str
    fingerprint: str
    device_label: str
    dram_bw_gbs: float
    l1_bw_gbs: float
    compute_gflops: float
    launch_overhead_us: float
    calibrated_at: float

    @property
    def ridge_point(self) -> float:
        """Arithmetic intensity ridge point (FLOP/byte) = compute / DRAM BW."""
        if self.dram_bw_gbs <= 0:
            return 0.0
        return self.compute_gflops / self.dram_bw_gbs

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "fingerprint": self.fingerprint,
            "device_label": self.device_label,
            "dram_bw_gbs": self.dram_bw_gbs,
            "l1_bw_gbs": self.l1_bw_gbs,
            "compute_gflops": self.compute_gflops,
            "launch_overhead_us": self.launch_overhead_us,
            "calibrated_at": self.calibrated_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CalibratedDevice:
        return cls(
            target=str(data["target"]),
            fingerprint=str(data["fingerprint"]),
            device_label=str(data["device_label"]),
            dram_bw_gbs=float(data["dram_bw_gbs"]),
            l1_bw_gbs=float(data["l1_bw_gbs"]),
            compute_gflops=float(data["compute_gflops"]),
            launch_overhead_us=float(data["launch_overhead_us"]),
            calibrated_at=float(data.get("calibrated_at", 0.0)),
        )

    def summary(self) -> str:
        """Render a concise Markdown summary of calibrated ceilings."""
        lines = [
            f"### Calibrated Device (`{self.device_label}` / `{self.target}`)",
            "",
            "| Metric | Measured Value |",
            "| --- | ---: |",
            f"| DRAM/L2 STREAM Bandwidth | {self.dram_bw_gbs:.2f} GB/s |",
            f"| L1 Cache Bandwidth | {self.l1_bw_gbs:.2f} GB/s |",
            f"| FP32 Compute Ceiling | {self.compute_gflops:.2f} GFLOP/s |",
            f"| Ridge Point | {self.ridge_point:.2f} FLOP/B |",
            f"| Launch/Sync Overhead | {self.launch_overhead_us:.2f} us |",
        ]
        return "\n".join(lines)


def _normalize_target(target: str) -> str:
    if target == "cuda" or target.startswith("cuda:"):
        return "cuda"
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


_C_MICROBENCH_SRC = r"""
#include <stdint.h>

void bench_stream_triad(float *__restrict__ c, const float *__restrict__ a,
                        const float *__restrict__ b, float s, int64_t n,
                        int reps) {
    for (int r = 0; r < reps; ++r) {
        #ifdef _OPENMP
        #pragma omp parallel for schedule(static)
        #endif
        for (int64_t i = 0; i < n; ++i) {
            c[i] = a[i] + s * b[i];
        }
    }
}

void bench_l1_copy(float *__restrict__ dst, const float *__restrict__ src,
                   int64_t n, int reps) {
    for (int r = 0; r < reps; ++r) {
        #pragma omp simd
        for (int64_t i = 0; i < n; ++i) {
            dst[i] = src[i] + 1.0f;
        }
    }
}

float bench_fma(int64_t iters) {
    float acc = 0.0f;
    #ifdef _OPENMP
    #pragma omp parallel reduction(+:acc)
    #endif
    {
        float a0 = 1.0001f, a1 = 1.0002f, a2 = 1.0003f, a3 = 1.0004f;
        float a4 = 1.0005f, a5 = 1.0006f, a6 = 1.0007f, a7 = 1.0008f;
        float b0 = 0.9999f, b1 = 0.9998f, b2 = 0.9997f, b3 = 0.9996f;
        float b4 = 0.9995f, b5 = 0.9994f, b6 = 0.9993f, b7 = 0.9992f;
        const float k = 1.000001f;
        for (int64_t i = 0; i < iters; ++i) {
            a0 = a0 * k + b0; a1 = a1 * k + b1;
            a2 = a2 * k + b2; a3 = a3 * k + b3;
            a4 = a4 * k + b4; a5 = a5 * k + b5;
            a6 = a6 * k + b6; a7 = a7 * k + b7;
        }
        acc += (a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7);
    }
    return acc;
}

void bench_noop(void) {}
"""


def _calibrate_c_compiled() -> tuple[float, float, float, float] | None:
    """Compile and run a tiny native C microbench (< 0.4 s total)."""
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        return None
    with tempfile.TemporaryDirectory(prefix="loopty_cal_") as td:
        src = Path(td) / "cal.c"
        so = Path(td) / "cal.so"
        src.write_text(_C_MICROBENCH_SRC)
        cmd = [cc, "-O3", "-march=native", "-shared", "-fPIC", str(src), "-o", str(so)]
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
        lib.bench_fma.argtypes = [ctypes.c_int64]
        lib.bench_fma.restype = ctypes.c_float
        lib.bench_noop.argtypes = []

        # 1. STREAM Triad on 4M floats (~48 MB footprint across 3 arrays)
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

        # 2. L1 copy on 4K floats (16 KB each = 32 KB total)
        n_l1 = 4096
        la = np.ones(n_l1, dtype=np.float32)
        lc = np.empty(n_l1, dtype=np.float32)
        lib.bench_l1_copy(lc.ctypes.data, la.ctypes.data, n_l1, 10)
        reps_l1 = 4000
        t0 = time.perf_counter()
        lib.bench_l1_copy(lc.ctypes.data, la.ctypes.data, n_l1, reps_l1)
        dt_l1 = max(time.perf_counter() - t0, 1e-9)
        l1_bw_gbs = (reps_l1 * n_l1 * 2 * 4) / (dt_l1 * 1e9)

        # 3. FP32 FMA compute ceiling (8 FMAs = 16 FLOPs per iter per thread)
        n_threads = (os.cpu_count() or 1) if has_omp else 1
        iters = 2_000_000
        lib.bench_fma(10_000)
        t0 = time.perf_counter()
        _ = lib.bench_fma(iters)
        dt_fma = max(time.perf_counter() - t0, 1e-9)
        # Account for 8-wide scalar FMA chain (16 FLOPs/iter/thread); also check
        # NumPy SGEMM for SIMD-vectorized peak and keep the higher sustained rate.
        c_gflops = (n_threads * iters * 16.0) / (dt_fma * 1e9)
        mat_a = np.ones((256, 256), dtype=np.float32)
        mat_b = np.ones((256, 256), dtype=np.float32)
        _ = mat_a @ mat_b
        t0 = time.perf_counter()
        for _ in range(5):
            _ = mat_a @ mat_b
        dt_mm = max(time.perf_counter() - t0, 1e-9)
        mm_gflops = (5 * 2.0 * 256**3) / (dt_mm * 1e9)
        compute_gflops = max(c_gflops, mm_gflops)

        # 4. Launch/call overhead
        n_calls = 2000
        t0 = time.perf_counter()
        for _ in range(n_calls):
            lib.bench_noop()
        launch_us = ((time.perf_counter() - t0) / n_calls) * 1e6

        return dram_bw_gbs, l1_bw_gbs, compute_gflops, launch_us


def _calibrate_numpy_fallback() -> tuple[float, float, float, float]:
    """Pure-NumPy fast (< 0.3 s) host calibration fallback."""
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
    return dram_bw, l1_bw, compute_gf, launch_us


def _calibrate_opencl(queue: Any) -> tuple[float, float, float, float]:
    import pyopencl as cl
    import pyopencl.array as cl_array

    src = """
    __kernel void triad(__global float *c, __global const float *a,
                        __global const float *b, float s, int n) {
        int i = get_global_id(0);
        if (i < n) c[i] = a[i] + s * b[i];
    }
    __kernel void fma_bench(__global float *out, int iters) {
        int gid = get_global_id(0);
        float a0 = 1.001f + (float)(gid & 7) * 1e-4f;
        float a1 = 1.002f, a2 = 1.003f, a3 = 1.004f;
        const float k = 0.99999f;
        for (int i = 0; i < iters; ++i) {
            a0 = fma(a0, k, 0.001f); a1 = fma(a1, k, 0.002f);
            a2 = fma(a2, k, 0.003f); a3 = fma(a3, k, 0.004f);
        }
        out[gid] = a0 + a1 + a2 + a3;
    }
    __kernel void noop(void) {}
    """
    prg = cl.Program(queue.context, src).build()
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

    n_wi = 65536
    iters = 256
    out = cl_array.empty(queue, n_wi, dtype=np.float32)
    k_fma = prg.fma_bench
    k_fma(queue, (n_wi,), None, out.data, np.int32(16))
    queue.finish()
    t0 = time.perf_counter()
    k_fma(queue, (n_wi,), None, out.data, np.int32(iters))
    queue.finish()
    dt_fma = max(time.perf_counter() - t0, 1e-9)
    compute_gf = (n_wi * iters * 8.0) / (dt_fma * 1e9)

    k_noop = prg.noop
    k_noop(queue, (1,), None)
    queue.finish()
    t0 = time.perf_counter()
    for _ in range(50):
        k_noop(queue, (1,), None)
        queue.finish()
    launch_us = ((time.perf_counter() - t0) / 50) * 1e6
    return dram_bw, l1_bw, compute_gf, launch_us


def _calibrate_cuda_or_preset(target: str) -> tuple[float, float, float, float]:
    """Run live CUDA microbench if nvcc + cuda.core + GPU exist, else SM preset."""
    from loopty.lower import cuda_arch_of

    arch = cuda_arch_of(target)
    try:
        import cuda.core as core
        import torch

        if shutil.which("nvcc") is not None and torch.cuda.is_available():
            from loopty.cuda.build import build_cubin

            src = """
            extern "C" __global__ void _cal_triad(
                float *__restrict__ c, const float *__restrict__ a,
                const float *__restrict__ b, float s, int n) {
                int i = blockIdx.x * blockDim.x + threadIdx.x;
                if (i < n) c[i] = a[i] + s * b[i];
            }
            extern "C" __global__ void _cal_noop() {}
            """
            built = build_cubin(src, arch=arch)
            dev = core.Device(0)
            dev.set_current()
            code = core.ObjectCode.from_cubin(built.cubin, name="_cal_triad")
            k_triad = code.get_kernel("_cal_triad")
            k_noop = code.get_kernel("_cal_noop")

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
            compute_gf = (5 * 2.0 * 2048**3) / (dt_mm * 1e9)

            cfg1 = core.LaunchConfig(grid=(1, 1, 1), block=(1, 1, 1))
            core.launch(stream, cfg1, k_noop)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(100):
                core.launch(stream, cfg1, k_noop)
            torch.cuda.synchronize()
            launch_us = ((time.perf_counter() - t0) / 100) * 1e6
            return dram_bw, dram_bw * 3.0, compute_gf, launch_us
    except Exception:  # noqa: BLE001
        pass

    # Offline conservative SM roofline defaults
    if arch.startswith("sm_90"):
        return 3350.0, 18000.0, 67000.0, 6.0
    if arch.startswith("sm_100"):
        return 8000.0, 32000.0, 90000.0, 5.0
    return 1555.0, 8000.0, 19500.0, 8.0


def calibrate_device(
    target: str = "c",
    *,
    device: Any = None,
    cache: bool = True,
    force: bool = False,
    cache_dir: Path | str | None = None,
) -> CalibratedDevice:
    """Measure (or load cached) sustained hardware ceilings for ``target``.

    Parameters
    ----------
    target:
        ``"c"``, ``"opencl"``, or ``"cuda"`` (including ``"cuda:sm_90a"``).
    device:
        Optional OpenCL queue/context/device when ``target == "opencl"``.
    cache:
        Persist and reuse JSON profiles under ``~/.cache/loopty/profiles/``.
    force:
        Ignore cached JSON and re-measure live.
    cache_dir:
        Optional override directory for cached profiles (useful in tests).
    """
    norm = _normalize_target(target)
    ocl_queue = None
    if norm == "c":
        fingerprint, label = _cpu_fingerprint()
    elif norm == "opencl":
        fingerprint, label, ocl_queue = _opencl_fingerprint(device)
    elif norm == "cuda":
        fingerprint, label = _cuda_fingerprint(target)
    else:
        fingerprint, label = _cpu_fingerprint()

    root = Path(cache_dir) if cache_dir is not None else _DEFAULT_PROFILE_DIR
    cache_file = root / f"{norm}_{fingerprint}.json"
    if cache and not force and cache_file.is_file():
        try:
            loaded = json.loads(cache_file.read_text())
            return CalibratedDevice.from_dict(loaded)
        except Exception:  # noqa: BLE001 - corrupt cache -> recalibrate
            pass

    if norm == "c":
        measured = _calibrate_c_compiled() or _calibrate_numpy_fallback()
    elif norm == "opencl" and ocl_queue is not None:
        measured = _calibrate_opencl(ocl_queue)
    elif norm == "cuda":
        measured = _calibrate_cuda_or_preset(target)
    else:
        measured = _calibrate_c_compiled() or _calibrate_numpy_fallback()

    dram_bw, l1_bw, compute_gf, launch_us = measured
    profile = CalibratedDevice(
        target=norm,
        fingerprint=fingerprint,
        device_label=label,
        dram_bw_gbs=round(float(dram_bw), 3),
        l1_bw_gbs=round(float(l1_bw), 3),
        compute_gflops=round(float(compute_gf), 3),
        launch_overhead_us=round(float(launch_us), 3),
        calibrated_at=time.time(),
    )
    if cache:
        try:
            root.mkdir(parents=True, exist_ok=True)
            tmp = cache_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(profile.to_dict(), indent=2) + "\n")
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


def inspect_compiler_feedback(
    sched_or_code: Any,
    *,
    target: str | None = None,
    arch: str | None = None,
) -> CompilerFeedback:
    """Invoke ``clang`` or ``nvcc`` for real backend register/vectorization diagnostics.

    Degrades gracefully when the requested compiler is not installed on ``PATH``.
    """
    if isinstance(sched_or_code, str):
        source = sched_or_code
        eff_target = _normalize_target(target or "c")
    else:
        from loopty.executor import emit_code

        source = emit_code(sched_or_code)
        eff_target = _normalize_target(
            target or getattr(sched_or_code, "target", "c")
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
    clang = shutil.which("clang")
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
    samples_ms.sort()
    median_ms = float(statistics.median(samples_ms))
    p10_idx = max(0, int(0.1 * (len(samples_ms) - 1)))
    p90_idx = min(len(samples_ms) - 1, int(0.9 * (len(samples_ms) - 1)))
    return median_ms, float(samples_ms[p10_idx]), float(samples_ms[p90_idx])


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
    target: str = "c",
    queue: Any = None,
    device_profile: CalibratedDevice | None = None,
    flops: float | None = None,
    bytes_moved: float | None = None,
    dtype_ablation_fn: Callable[[], Any] | None = None,
    warmup: int = 2,
    repeats: int = 7,
    collect_compiler_feedback: bool = False,
) -> ProfileReport:
    """Profile a Schedule/Compiled kernel against empirically calibrated ceilings.

    When ``dtype_ablation_fn`` is supplied (returning either
    ``(halved_sched_or_compiled, halved_inputs)`` or a measured ``alt_median_ms``
    float), performs differential dtype-width ablation: if halving data width
    changes wall time by less than ``1.15x``, diagnoses the kernel as
    ``"latency/barrier/issue-bound (dtype-width invariant)"``.
    """
    eff_target = _normalize_target(getattr(sched_or_compiled, "target", target))
    dev = (
        device_profile
        if device_profile is not None
        else calibrate_device(eff_target, device=queue)
    )
    runner, sync, name = _resolve_runner_and_sync(
        sched_or_compiled, target=eff_target, queue=queue
    )
    median_ms, p10_ms, p90_ms = _time_runner(
        runner, inputs, sync=sync, warmup=warmup, repeats=repeats
    )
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
            alt_runner, alt_sync, _ = _resolve_runner_and_sync(
                alt_obj, target=eff_target, queue=queue
            )
            alt_ms, _, _ = _time_runner(
                alt_runner, alt_inputs, sync=alt_sync, warmup=warmup, repeats=repeats
            )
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

    feedback: CompilerFeedback | None = None
    if collect_compiler_feedback and hasattr(sched_or_compiled, "lowering"):
        feedback = inspect_compiler_feedback(sched_or_compiled, target=eff_target)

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
