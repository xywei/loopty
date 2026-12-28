"""OpenCL / CUDA calibration backends and ``calibrate_device`` entrypoint."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np

from loopty.perf.profiler.calibrate_cpu import (
    _calibrate_c_compiled,
    _calibrate_numpy_fallback,
)
from loopty.perf.profiler.calibrate_wasm import (
    _calibrate_wasm_or_preset,
)
from loopty.perf.profiler.device import (
    _DEFAULT_PROFILE_DIR,
    CalibratedDevice,
    _apply_cache_sweep,
    _bench_dt,
    _bench_rate,
    _build_ptr_chase_cycle,
    _CalibrationMeasurement,
    _clean_float,
    _clean_int,
    _compute_dram_probe_bytes,
    _cpu_fingerprint,
    _cuda_fingerprint,
    _detect_available_ram_bytes,
    _detect_host_l3_bytes,
    _is_wasm_relaxed,
    _measurement_from_hardware_profile,
    _normalize_target,
    _opencl_fingerprint,
    _run_cache_sweep,
    _wasm_fingerprint,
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
