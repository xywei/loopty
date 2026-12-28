"""Compiled C and NumPy fallback CPU microbenchmark calibration backends."""

from __future__ import annotations

import ctypes
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from loopty.perf.profiler.device import (
    _apply_cache_sweep,
    _bench_dt,
    _bench_np_matmul_gflops,
    _bench_rate,
    _build_ptr_chase_cycle,
    _CalibrationMeasurement,
    _compute_dram_probe_bytes,
    _cpu_topology,
    _detect_available_ram_bytes,
    _detect_host_l3_bytes,
    _run_cache_sweep,
)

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
