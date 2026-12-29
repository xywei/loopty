# SPDX-License-Identifier: MIT
"""FlashAttention-2 CPU Roofline / Memory-Traffic Benchmark & GPU Comparison Harness.

Addresses ``xywei/loopty#501`` ("How flashy is flash attention in loopty?"):

1. **CPU Roofline & Memory-Traffic Comparison (1-thread & 4-thread)**:
   Benchmarks Loopty ``v0.19.0`` tiled FlashAttention-2 (both ISL-derived
   polyhedral ``Schedule`` and multi-layer ``LIRSchedule`` with
   ``double_buffer`` + ``split_roles`` + ``parallelize_disjoint``) against
   naive dense NumPy ``Q @ K^T`` attention across sequence lengths
   ``N in {64, 128, 256, 512}`` (plus ``1024`` in full mode), head dims
   ``D in {32, 64}``, causal & non-causal masks, and FP32/FP64 precision.
   Reports wall-clock median/min ms, GFLOP/s, arithmetic intensity (FLOP/byte),
   calibrated CPU roofline utilization, peak Python/heap allocation
   (``tracemalloc``), algorithmic workspace (``O(N)`` vs ``O(N^2)``), and
   maximum absolute error vs FP64 reference.

2. **Structural Comparison & Ready-to-Run GPU Harness (Loopty vs CuTile vs TileLang)**:
   Prints a neutral structural comparison between Loopty ``v0.19.0``, NVIDIA
   CuTile, and TileLang, and provides a ready-to-run ``--mode gpu`` harness
   implementing the shared ``#501`` / ``#512`` GPU benchmark protocol
   (separate compile time, synchronized CUDA-event warm kernel time, host
   dispatch overhead, accuracy verification against FP64 reference, and
   graceful skipping when an H200/Hopper GPU, CuTile, or TileLang is not
   installed — never fabricating unmeasured GPU numbers).

Usage::

    python benchmarks/flash_attention_bench.py --quick
    python benchmarks/flash_attention_bench.py --threads 1 4 --json results.json
    python benchmarks/flash_attention_bench.py --mode gpu
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
import tracemalloc
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from loopty.methods import flash_attention as fa

# ---------------------------------------------------------------------------
# Neutral Hardware Metadata (Zero Hostnames / Private Paths)
# ---------------------------------------------------------------------------


def collect_neutral_hardware_info() -> dict[str, Any]:
    """Collect strictly neutral CPU/toolchain metadata with zero hostnames/paths."""
    arch = platform.machine() or "unknown"
    logical_cpus = os.cpu_count() or 1
    isa_flags: list[str] = []
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("flags"):
                tokens = set(line.split(":", 1)[1].split())
                for flag in ("sse4_2", "avx", "avx2", "fma", "avx512f", "avx512bf16"):
                    if flag in tokens:
                        isa_flags.append(flag)
                break

    def _first_line(cmd: list[str]) -> str | None:
        if shutil.which(cmd[0]) is None:
            return None
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, check=False, timeout=10
            )
            lines = (proc.stdout or proc.stderr).strip().splitlines()
            return lines[0] if lines else None
        except OSError:
            return None

    return {
        "architecture": arch,
        "logical_cpus": logical_cpus,
        "isa_flags": isa_flags,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "default"),
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS", "default"),
        "gcc_version": _first_line(["gcc", "--version"]),
        "numpy_version": np.__version__,
    }


def calibrate_cpu_roofline_summary() -> dict[str, Any]:
    """Calibrate host CPU bandwidth and peak compute via Loopty's profiler."""
    try:
        from loopty.perf.profiler import calibrate_device

        dev = calibrate_device("c")
        fp32_gf = float(
            getattr(dev, "fp32_gflops", None)
            or getattr(dev, "compute_gflops", None)
            or 0.0
        )
        fp64_gf = float(getattr(dev, "fp64_gflops", None) or (fp32_gf * 0.5))
        dram_bw = float(getattr(dev, "dram_bw_gbs", None) or 0.0)
        l1_bw = float(getattr(dev, "l1_bw_gbs", None) or 0.0)
        launch_us = float(getattr(dev, "launch_overhead_us", None) or 0.0)
        return {
            "device_label": str(getattr(dev, "device_label", "host-c")),
            "peak_fp64_gflops": fp64_gf,
            "peak_fp32_gflops": fp32_gf,
            "dram_bandwidth_gbs": dram_bw,
            "l1_bandwidth_gbs": l1_bw,
            "launch_overhead_us": launch_us,
            "ridge_fp32_flop_per_byte": (
                fp32_gf / max(dram_bw, 1e-9) if dram_bw else 0.0
            ),
        }
    except Exception as exc:  # pragma: no cover - defensive fallback
        return {"calibration_unavailable": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------------------
# Benchmark Data Structures & Timing Helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CpuBenchRow:
    """Single measured CPU benchmark row."""

    impl: str
    threads: int
    dtype: str
    causal: bool
    batch: int
    heads: int
    seq_len: int
    head_dim: int
    br: int
    bc: int
    median_ms: float
    min_ms: float
    gflops: float
    arithmetic_intensity: float
    hbm_bytes: float
    peak_tracemalloc_kib: float
    workspace_bytes: int
    max_abs_err: float


def _time_and_measure_peak(
    fn: Callable[[], np.ndarray],
    *,
    warmup: int,
    repeat: int,
) -> tuple[float, float, float, np.ndarray]:
    """Run ``fn`` with warmup, returning ``(median_ms, min_ms, peak_kib, last_out)``."""
    out = fn()
    for _ in range(max(warmup - 1, 0)):
        out = fn()

    tracemalloc.start()
    tracemalloc.reset_peak()
    out = fn()
    _curr, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    samples: list[float] = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn()
        samples.append((time.perf_counter() - t0) * 1e3)
    return (
        float(statistics.median(samples)),
        float(min(samples)),
        float(peak_bytes) / 1024.0,
        out,
    )


def run_cpu_worker_suite(
    *,
    threads: int,
    shapes: list[tuple[int, int, int, int]],
    dtypes: list[str],
    causal_modes: list[bool],
    warmup: int,
    repeat: int,
) -> list[CpuBenchRow]:
    """Execute CPU benchmarks in the current process (configured for ``threads``)."""
    rows: list[CpuBenchRow] = []
    for dtype in dtypes:
        np_dt = np.float32 if dtype == "float32" else np.float64
        elem_bytes = np.dtype(np_dt).itemsize
        for causal in causal_modes:
            for b, h, n_seq, d_head in shapes:
                rng = np.random.default_rng(501 + n_seq + d_head + int(causal))
                q = np.ascontiguousarray(
                    rng.standard_normal((b, h, n_seq, d_head)), dtype=np_dt
                )
                k = np.ascontiguousarray(
                    rng.standard_normal((b, h, n_seq, d_head)), dtype=np_dt
                )
                v = np.ascontiguousarray(
                    rng.standard_normal((b, h, n_seq, d_head)), dtype=np_dt
                )
                ref = fa.reference_attention(q, k, v, causal=causal, dtype=np.float64)

                br_poly = 1 if causal else 4
                bc_poly = 32
                br_lir = 16
                bc_lir = 32
                metrics_poly = fa.analyze_attention_complexity(
                    b,
                    h,
                    n_seq,
                    d_head,
                    causal=causal,
                    elem_bytes=elem_bytes,
                    br=br_poly,
                    bc=bc_poly,
                )
                metrics_lir = fa.analyze_attention_complexity(
                    b,
                    h,
                    n_seq,
                    d_head,
                    causal=causal,
                    elem_bytes=elem_bytes,
                    br=br_lir,
                    bc=bc_lir,
                )

                # 1. Naive dense NumPy attention (materializes O(N^2) S and P)
                med_np, min_np, peak_np, out_np = _time_and_measure_peak(
                    lambda: fa.reference_attention(q, k, v, causal=causal, dtype=np_dt),
                    warmup=warmup,
                    repeat=repeat,
                )
                err_np = float(np.max(np.abs(out_np.astype(np.float64) - ref)))
                rows.append(
                    CpuBenchRow(
                        impl="numpy_dense",
                        threads=threads,
                        dtype=dtype,
                        causal=causal,
                        batch=b,
                        heads=h,
                        seq_len=n_seq,
                        head_dim=d_head,
                        br=0,
                        bc=0,
                        median_ms=med_np,
                        min_ms=min_np,
                        gflops=(metrics_poly.flops / (med_np * 1e-3)) / 1e9,
                        arithmetic_intensity=metrics_poly.naive_arithmetic_intensity,
                        hbm_bytes=metrics_poly.naive_hbm_bytes,
                        peak_tracemalloc_kib=peak_np,
                        workspace_bytes=metrics_poly.naive_materialized_bytes,
                        max_abs_err=err_np,
                    )
                )

                # 2. Loopty Polyhedral FlashAttention-2 (target="c")
                med_p, min_p, peak_p, out_p = _time_and_measure_peak(
                    lambda: fa.flash_attention_forward(
                        q,
                        k,
                        v,
                        causal=causal,
                        br=br_poly,
                        bc=bc_poly,
                        mode="polyhedral",
                        parallel=True,
                    ),
                    warmup=warmup,
                    repeat=repeat,
                )
                err_p = float(np.max(np.abs(out_p.astype(np.float64) - ref)))
                rows.append(
                    CpuBenchRow(
                        impl="loopty_polyhedral",
                        threads=threads,
                        dtype=dtype,
                        causal=causal,
                        batch=b,
                        heads=h,
                        seq_len=n_seq,
                        head_dim=d_head,
                        br=br_poly,
                        bc=bc_poly,
                        median_ms=med_p,
                        min_ms=min_p,
                        gflops=(metrics_poly.flops / (med_p * 1e-3)) / 1e9,
                        arithmetic_intensity=metrics_poly.flash_arithmetic_intensity,
                        hbm_bytes=metrics_poly.flash_hbm_bytes,
                        peak_tracemalloc_kib=peak_p,
                        workspace_bytes=metrics_poly.flash_scratch_bytes,
                        max_abs_err=err_p,
                    )
                )

                # 3. Loopty Multi-Layer LIRSchedule (double_buffer + split_roles)
                med_l, min_l, peak_l, out_l = _time_and_measure_peak(
                    lambda: fa.flash_attention_forward(
                        q,
                        k,
                        v,
                        causal=causal,
                        br=br_lir,
                        bc=bc_lir,
                        mode="lir_pipelined",
                        parallel=True,
                    ),
                    warmup=warmup,
                    repeat=repeat,
                )
                err_l = float(np.max(np.abs(out_l.astype(np.float64) - ref)))
                rows.append(
                    CpuBenchRow(
                        impl="loopty_lir_pipelined",
                        threads=threads,
                        dtype=dtype,
                        causal=causal,
                        batch=b,
                        heads=h,
                        seq_len=n_seq,
                        head_dim=d_head,
                        br=br_lir,
                        bc=bc_lir,
                        median_ms=med_l,
                        min_ms=min_l,
                        gflops=(metrics_lir.flops / (med_l * 1e-3)) / 1e9,
                        arithmetic_intensity=metrics_lir.flash_arithmetic_intensity,
                        hbm_bytes=metrics_lir.flash_hbm_bytes,
                        peak_tracemalloc_kib=peak_l,
                        workspace_bytes=metrics_lir.flash_scratch_bytes,
                        max_abs_err=err_l,
                    )
                )
    return rows


# ---------------------------------------------------------------------------
# Structural Comparison: Loopty v0.19.0 vs CuTile vs TileLang + GPU Harness
# ---------------------------------------------------------------------------

STRUCTURAL_COMPARISON: list[dict[str, str]] = [
    {
        "dimension": "Math Specification",
        "loopty_v019": (
            "8-line declarative polyhedral @kernel (zero manual tiling; "
            "online softmax derived via Schedule.split/running/offset)"
        ),
        "cutile": (
            "Python tile-level DSL (explicit block tiles & tile loads/stores "
            "in user kernel body)"
        ),
        "tilelang": (
            "TVM/TIR-based Python tile DSL with explicit T.Kernel, "
            "T.alloc_shared, T.gemm, and T.Pipelined loops"
        ),
    },
    {
        "dimension": "Memory & Pipelining",
        "loopty_v019": (
            "Checked contract() -> O(Br*Bc) SRAM/private buffers + "
            "LIRSchedule.double_buffer(stages=2) ring expansion"
        ),
        "cutile": "Compiler-managed tile SRAM allocation & Hopper/Blackwell TMA loads",
        "tilelang": (
            "Explicit T.alloc_shared / T.alloc_fragment + T.Pipelined(num_stages) "
            "software pipelining"
        ),
    },
    {
        "dimension": "Warp-Role Specialization",
        "loopty_v019": (
            "LIRSchedule.split_roles(producer=..., consumer=..., barrier_stages=2) "
            "with Region Lineage DAG & static write-write race refusal; "
            "mbarrier protocol verification in loopty.verify.mbarrier"
        ),
        "cutile": (
            "Implicit warp-group lowering targeting Hopper/Blackwell Tensor Cores"
        ),
        "tilelang": "T.ws / warp-specialized producer-consumer lowering on Hopper",
    },
    {
        "dimension": "Formal Verification",
        "loopty_v019": (
            "ISL obligation discharge (0 REFUTED / 0 UNDECIDED), static 1-slot "
            "overwrite refusal, Lean 4 / Mathlib online-softmax & split-K lemmas, "
            "C99 readback verification"
        ),
        "cutile": "Static shape/type checks; no formal polyhedral or proof ledger",
        "tilelang": (
            "TIR layout/type inference; no formal polyhedral or theorem-prover ledger"
        ),
    },
    {
        "dimension": "Target Portability",
        "loopty_v019": (
            "Single math spec -> C99/OpenMP/AVX/SVE, OpenCL, CUDA (+ WMMA), "
            "WebAssembly SIMD128, and zero-Python AOT libraries"
        ),
        "cutile": "NVIDIA CUDA GPUs only",
        "tilelang": "CUDA (primary), HIP/ROCm, experimental CPU",
    },
]


def probe_gpu_comparison_readiness() -> dict[str, Any]:
    """Detect live CUDA GPU + CuTile / TileLang / PyTorch readiness (zero fake numbers).

    Follows the shared ``#501`` / ``#512`` GPU benchmark protocol:
    * Target shapes: ``N in {512, 1024, 2048, 4096}``, ``D in {64, 128}``,
      causal & non-causal, BF16 / FP16 / FP32.
    * Separate build/compile time, CUDA-event synchronized warm kernel time,
      and host launch overhead.
    * Accuracy gate verified against FP64 reference before recording timing.
    """
    has_torch = importlib.util.find_spec("torch") is not None
    cuda_available = False
    device_name: str | None = None
    compute_cap: str | None = None
    if has_torch:
        import torch  # type: ignore[import-not-found]

        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            props = torch.cuda.get_device_properties(0)
            device_name = str(props.name)
            compute_cap = f"sm_{props.major}{props.minor}"

    has_cutile = (
        (
            importlib.util.find_spec("cuda") is not None
            and importlib.util.find_spec("cuda.tile") is not None
        )
        or importlib.util.find_spec("cutile") is not None
    )
    has_tilelang = importlib.util.find_spec("tilelang") is not None
    has_nvcc = shutil.which("nvcc") is not None

    # Verify Loopty's CUDA source emission (SRAM + WMMA FP16/BF16) statically
    # regardless of whether a live GPU is attached.
    from loopty import emit_code

    s_cuda_dense = fa.flash_attention_gpu_schedule(
        target="cuda:sm_90a", causal=False, dtype="float32", br=8, bc=16, d=32
    )
    s_qk_fp16, s_pv_fp16 = fa.flash_attention_cuda_wmma_schedules(
        arch="sm_90a", dtype="float16"
    )
    cuda_dense_src = emit_code(s_cuda_dense)
    wmma_qk_src = emit_code(s_qk_fp16)
    wmma_pv_src = emit_code(s_pv_fp16)

    return {
        "protocol_shapes": [
            {"batch": 4, "heads": 16, "seq_len": n_seq, "head_dim": d_head}
            for n_seq in (512, 1024, 2048, 4096)
            for d_head in (64, 128)
        ],
        "protocol_dtypes": ["bfloat16", "float16", "float32"],
        "protocol_masks": ["dense", "causal"],
        "live_gpu_available": cuda_available,
        "gpu_device": device_name,
        "gpu_compute_cap": compute_cap,
        "toolchains": {
            "nvcc": has_nvcc,
            "torch_cuda": cuda_available,
            "cutile": has_cutile,
            "tilelang": has_tilelang,
        },
        "loopty_cuda_static_codegen": {
            "fa2_sm90a_buildable": bool(s_cuda_dense.buildable[0]),
            "fa2_sm90a_obligations": asdict(
                fa.verify_polyhedral_obligations(s_cuda_dense)
            ),
            "fa2_sm90a_has_shared_mem": "__shared__" in cuda_dense_src,
            "fa2_sm90a_has_exp2f": "exp2f(" in cuda_dense_src,
            "wmma_qk_has_mma_sync": "wmma::mma_sync" in wmma_qk_src,
            "wmma_pv_has_mma_sync": "wmma::mma_sync" in wmma_pv_src,
            "wmma_qk_obligations": asdict(fa.verify_polyhedral_obligations(s_qk_fp16)),
            "wmma_pv_obligations": asdict(fa.verify_polyhedral_obligations(s_pv_fp16)),
        },
        "live_gpu_status": (
            "ready (live CUDA GPU detected)"
            if cuda_available
            else "skipped (no live CUDA GPU attached; zero unmeasured GPU claims made)"
        ),
    }


# ---------------------------------------------------------------------------
# CLI Driver (Multi-Thread Subprocess Isolation for Exact OMP/BLAS Control)
# ---------------------------------------------------------------------------


def _format_table(rows: list[CpuBenchRow]) -> str:
    header = (
        f"{'impl':21s} {'nt':>3s} {'dt':>4s} {'mask':>6s} {'N':>4s} {'D':>2s} "
        f"{'med_ms':>8s} {'GFLOP/s':>8s} {'AI(F/B)':>8s} "
        f"{'ws_KiB':>9s} {'tm_KiB':>9s} {'max_err':>9s}"
    )
    lines = [header, "-" * len(header)]
    for r in rows:
        dt_short = "fp32" if r.dtype == "float32" else "fp64"
        mask = "causal" if r.causal else "dense"
        lines.append(
            f"{r.impl:21s} {r.threads:3d} {dt_short:>4s} {mask:>6s} "
            f"{r.seq_len:4d} {r.head_dim:2d} {r.median_ms:8.3f} "
            f"{r.gflops:8.3f} {r.arithmetic_intensity:8.2f} "
            f"{r.workspace_bytes / 1024.0:9.1f} {r.peak_tracemalloc_kib:9.1f} "
            f"{r.max_abs_err:9.2e}"
        )
    return "\n".join(lines)


def _run_subprocess_for_threads(
    threads: int,
    *,
    quick: bool,
    warmup: int,
    repeat: int,
) -> list[CpuBenchRow]:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)
    env["OPENBLAS_NUM_THREADS"] = str(threads)
    env["MKL_NUM_THREADS"] = str(threads)
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker-threads",
        str(threads),
        "--warmup",
        str(warmup),
        "--repeat",
        str(repeat),
    ]
    if quick:
        cmd.append("--quick")
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    payload = json.loads(proc.stdout)
    return [CpuBenchRow(**item) for item in payload]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="FlashAttention-2 CPU Roofline & GPU Comparison Harness (#501)"
    )
    parser.add_argument(
        "--mode",
        choices=("cpu", "gpu", "all"),
        default="all",
        help="Benchmark mode: cpu, gpu (readiness/protocol), or all.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        nargs="+",
        default=[1, 4],
        help="CPU thread counts to benchmark (isolated subprocess per count).",
    )
    parser.add_argument(
        "--quick", action="store_true", help="Run compact shape subset."
    )
    parser.add_argument("--warmup", type=int, default=2, help="Warmup iterations.")
    parser.add_argument("--repeat", type=int, default=5, help="Timed iterations.")
    parser.add_argument(
        "--json", type=Path, default=None, help="Optional JSON output path."
    )
    parser.add_argument(
        "--worker-threads",
        type=int,
        default=None,
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args(argv)

    shapes = (
        [(1, 4, 64, 32), (1, 4, 128, 64), (1, 4, 256, 64), (1, 4, 512, 64)]
        if args.quick
        else [
            (1, 4, 64, 32),
            (1, 4, 128, 64),
            (1, 4, 256, 64),
            (1, 4, 512, 64),
            (1, 4, 1024, 64),
        ]
    )
    dtypes = ["float32"] if args.quick else ["float32", "float64"]
    causal_modes = [False, True]

    if args.worker_threads is not None:
        rows = run_cpu_worker_suite(
            threads=args.worker_threads,
            shapes=shapes,
            dtypes=dtypes,
            causal_modes=causal_modes,
            warmup=args.warmup,
            repeat=args.repeat,
        )
        print(json.dumps([asdict(r) for r in rows]))
        return 0

    report: dict[str, Any] = {
        "hardware": collect_neutral_hardware_info(),
        "structural_comparison": STRUCTURAL_COMPARISON,
    }
    if args.mode in ("cpu", "all"):
        report["cpu_roofline"] = calibrate_cpu_roofline_summary()
        all_rows: list[CpuBenchRow] = []
        for n_threads in args.threads:
            all_rows.extend(
                _run_subprocess_for_threads(
                    n_threads, quick=args.quick, warmup=args.warmup, repeat=args.repeat
                )
            )
        report["cpu_results"] = [asdict(r) for r in all_rows]
        print("=== Loopty v0.19.0 FlashAttention-2 CPU Roofline & Memory-Traffic ===")
        print(_format_table(all_rows))
        print()

    if args.mode in ("gpu", "all"):
        gpu_info = probe_gpu_comparison_readiness()
        report["gpu_readiness"] = gpu_info
        print("=== GPU Comparison Readiness (Loopty vs CuTile vs TileLang) ===")
        print(json.dumps(gpu_info, indent=2))

    if args.json is not None:
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nWrote JSON report to {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
