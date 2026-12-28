"""WebAssembly (wasmtime / JS) microbenchmark calibration backend."""

from __future__ import annotations

import ctypes
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from loopty.perf.profiler.device import (
    _apply_cache_sweep,
    _bench_dt,
    _bench_rate,
    _build_ptr_chase_cycle,
    _CalibrationMeasurement,
    _is_wasm_relaxed,
    _measurement_from_hardware_profile,
    _run_cache_sweep,
)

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
