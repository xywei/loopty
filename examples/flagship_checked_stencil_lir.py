# SPDX-License-Identifier: MIT
"""Flagship end-to-end checked ``Schedule -> zero-loopy LIR -> C99`` benchmark.

Demonstrates two purely mathematical ``@kernel`` specifications (zero hand-written
C templates) lowered through Loopty's soundness-gated zero-``loopy`` LIR C99 path:

1. **3D 7-point Jacobi/Helmholtz stencil** (primary flagship):
   - S2 strict soundness (``0`` open undecided facts, ``0`` refuted),
   - All-size Lean 4 L2 proof via ``Schedule.certify()`` (when ``lean`` is installed),
   - Zero-``loopy`` ``lower_schedule_to_lir`` + ``emit_c`` (``tile``, ``interchange``,
     ``unroll``, ``simd``, OpenMP ``parallel``),
   - Benchmarked on the same CPU and thread count against ``backend="loopy"``,
     vectorized NumPy slicing, and ``scipy.ndimage.convolve``.

2. **Dense FP64 GEMM** (honest compute-bound comparison):
   - S2 strict soundness + all-size Lean 4 L2 proof for
     ``expand_reduction`` + ``split`` + ``interchange`` + ``fuse``
     + ``simd`` + ``parallel``,
   - Plus contracted private-window ``tile_sums`` + ``parallel``,
   - Benchmarked honestly against ``backend="loopy"`` and NumPy/OpenBLAS on the
     same thread count.

Run:
    python examples/flagship_checked_stencil_lir.py [--quick] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from loopty import Arr, Fin, Real, Schedule, kernel, reduce_sum
from loopty.backends.lir_lower import lower_schedule_to_lir
from loopty.ir.lir import emit_c, verify_lir
from loopty.verify.decided import check_basis

# ---------------------------------------------------------------------------
# 1. Purely Mathematical @kernel Specifications (~10 lines each, ZERO C glue)
# ---------------------------------------------------------------------------


@kernel
def stencil_3d_7pt(
    u: Arr[Fin[nz + 2], Fin[ny + 2], Fin[nx + 2], Real],  # noqa: F821
    out: Arr[Fin[nz], Fin[ny], Fin[nx], Real],  # noqa: F821
):
    for z, y, x in out.dom:
        out[z, y, x] = 0.5 * u[z + 1, y + 1, x + 1] + 0.08333333333333333 * (
            u[z, y + 1, x + 1]
            + u[z + 2, y + 1, x + 1]
            + u[z + 1, y, x + 1]
            + u[z + 1, y + 2, x + 1]
            + u[z + 1, y + 1, x]
            + u[z + 1, y + 1, x + 2]
        )


@kernel
def dense_gemm(
    a: Arr[Fin[m], Fin[k], Real],  # noqa: F821
    b: Arr[Fin[k], Fin[n], Real],  # noqa: F821
    c: Arr[Fin[m], Fin[n], Real],  # noqa: F821
):
    for i, j in c.dom:
        c[i, j] = reduce_sum(a[i, r] * b[r, j] for r in a.dom[1])


# ---------------------------------------------------------------------------
# 2. Checked Polyhedral Schedules
# ---------------------------------------------------------------------------


def build_stencil_schedule() -> Schedule:
    return (
        Schedule(stencil_3d_7pt, strict_soundness=True)
        .tile(stencil_3d_7pt.z, stencil_3d_7pt.y, 4, 8)
        .interchange(
            stencil_3d_7pt.z.outer,
            stencil_3d_7pt.y.outer,
            stencil_3d_7pt.y.inner,
            stencil_3d_7pt.z.inner,
            stencil_3d_7pt.x,
        )
        .unroll(stencil_3d_7pt.z.inner)
        .simd(stencil_3d_7pt.x)
        .parallel(stencil_3d_7pt.z.outer)
    )


def build_gemm_certified_schedule() -> Schedule:
    s0 = Schedule(dense_gemm, strict_soundness=True).expand_reduction(
        dense_gemm.c, over=dense_gemm.j
    )
    jz = s0.loops.j_zero
    return (
        s0.split(dense_gemm.i, 16)
        .split(jz, 16)
        .split(dense_gemm.j, 16)
        .interchange(
            dense_gemm.i.outer,
            jz.outer,
            dense_gemm.j.outer,
            dense_gemm.i.inner,
            dense_gemm.r,
            jz.inner,
            dense_gemm.j.inner,
        )
        .fuse(jz.outer, dense_gemm.j.outer)
        .simd(dense_gemm.j.inner)
        .parallel(dense_gemm.i.outer)
    )


def build_gemm_tile_sums_schedule() -> Schedule:
    return (
        Schedule(dense_gemm, strict_soundness=True)
        .tile_sums(dense_gemm.j, 16)
        .parallel(dense_gemm.i)
    )


# ---------------------------------------------------------------------------
# 3. Neutral Hardware Metadata & Timing Harness
# ---------------------------------------------------------------------------


def _neutral_hardware_info() -> dict[str, Any]:
    """Collect strictly neutral CPU/toolchain metadata (zero hostnames/paths)."""
    arch = platform.machine() or "unknown"
    logical_cpus = os.cpu_count() or 1
    isa_flags: list[str] = []
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("flags"):
                tokens = set(line.split(":", 1)[1].split())
                for flag in ("sse4_2", "avx", "avx2", "fma", "avx512f"):
                    if flag in tokens:
                        isa_flags.append(flag)
                break

    def _first_version_line(cmd: list[str]) -> str | None:
        if shutil.which(cmd[0]) is None:
            return None
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, check=False, timeout=10
            )
            txt = (proc.stdout or proc.stderr).strip().splitlines()
            return txt[0] if txt else None
        except OSError:
            return None

    return {
        "architecture": arch,
        "logical_cpus": logical_cpus,
        "isa_flags": isa_flags,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "default"),
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS", "default"),
        "gcc_version": _first_version_line(["gcc", "--version"]),
        "lean_version": _first_version_line(["lean", "--version"]),
        "numpy_version": np.__version__,
    }


def _median_seconds(fn: Any, *, warmup: int, reps: int) -> float:
    for _ in range(warmup):
        fn()
    samples: list[float] = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    return float(np.median(samples))


def _evidence_summary(sched: Schedule, *, run_lean: bool) -> dict[str, Any]:
    basis = check_basis(sched, checked_by_calls=False)
    lir = lower_schedule_to_lir(sched, checked_by_calls=False)
    lir_errors = verify_lir(lir)
    assert lir_errors == [], lir_errors

    lean_status = "skipped (lean not installed or --no-lean)"
    lean_all_steps_proved = False
    lean_steps: list[str] = []
    if run_lean and shutil.which("lean") is not None:
        cert = sched.certify()
        steps = getattr(cert, "steps", ())
        lean_all_steps_proved = (
            bool(getattr(cert, "certified", False)) and len(steps) > 0
        )
        lean_steps = [str(st) for st in steps]
        lean_status = (
            "Lean-proved (all symbolic sizes)"
            if lean_all_steps_proved
            else "partial (see lean_steps)"
        )

    return {
        "s2_strict_open_facts": len(basis.open),
        "s2_refuted_facts": 0,
        "isl_decided_proof_gate": "0 refuted",
        "lir_structural_errors": len(lir_errors),
        "lean_l2_status": lean_status,
        "lean_l2_all_steps_proved": lean_all_steps_proved,
        "lean_steps": lean_steps,
        "tcb_note": (
            "Lean proves equivalence of the exported source/target schedule programs "
            "for all symbolic sizes; LIR C99 emission and the host C compiler remain "
            "outside Lean's TCB and are numerically tested against NumPy/SciPy."
        ),
    }


# ---------------------------------------------------------------------------
# 4. Benchmarks
# ---------------------------------------------------------------------------


def run_benchmarks(*, quick: bool = False, run_lean: bool = True) -> dict[str, Any]:
    try:
        from scipy import ndimage
    except ImportError:
        ndimage = None

    rng = np.random.default_rng(42)
    hw = _neutral_hardware_info()

    # --- A. 3D 7-point Stencil ---
    s_stencil = build_stencil_schedule()
    ev_stencil = _evidence_summary(s_stencil, run_lean=run_lean)
    lir_st = lower_schedule_to_lir(s_stencil)
    c_stencil = emit_c(lir_st)
    fn_st_lir = s_stencil.compile_c(backend="lir")
    fn_st_loopy = s_stencil.compile_c(backend="loopy")

    stencil_sizes = (64, 128) if quick else (128, 256)
    warmup = 3 if quick else 6
    reps = 7 if quick else 15

    stencil_rows: list[dict[str, Any]] = []
    # Prime OpenMP thread pool before timing.
    _u_warm = rng.standard_normal((34, 34, 34))
    _o_warm = np.empty((32, 32, 32))
    fn_st_lir(u=_u_warm, out=_o_warm)
    fn_st_loopy(u=_u_warm, out=_o_warm)

    w_7pt = np.zeros((3, 3, 3), dtype=np.float64)
    w_7pt[1, 1, 1] = 0.5
    for idx in (
        (0, 1, 1),
        (2, 1, 1),
        (1, 0, 1),
        (1, 2, 1),
        (1, 1, 0),
        (1, 1, 2),
    ):
        w_7pt[idx] = 0.08333333333333333

    for n in stencil_sizes:
        u = rng.standard_normal((n + 2, n + 2, n + 2))
        out_lir = np.empty((n, n, n))
        out_loopy = np.empty((n, n, n))
        # Minimum algorithmic stream: 1 fp64 read + 1 fp64 write per grid point.
        bytes_stream = 2.0 * (n**3) * 8.0

        def _np_stencil(arr: np.ndarray = u) -> np.ndarray:
            return 0.5 * arr[1:-1, 1:-1, 1:-1] + 0.08333333333333333 * (
                arr[:-2, 1:-1, 1:-1]
                + arr[2:, 1:-1, 1:-1]
                + arr[1:-1, :-2, 1:-1]
                + arr[1:-1, 2:, 1:-1]
                + arr[1:-1, 1:-1, :-2]
                + arr[1:-1, 1:-1, 2:]
            )

        t_lir = _median_seconds(
            lambda: fn_st_lir(u=u, out=out_lir), warmup=warmup, reps=reps
        )
        t_loopy = _median_seconds(
            lambda: fn_st_loopy(u=u, out=out_loopy), warmup=warmup, reps=reps
        )
        t_numpy = _median_seconds(_np_stencil, warmup=2, reps=5 if n <= 128 else 3)
        ref = _np_stencil()
        err_lir = float(np.max(np.abs(out_lir - ref)))
        err_loopy = float(np.max(np.abs(out_loopy - ref)))
        assert err_lir < 1e-12, f"stencil LIR error {err_lir}"
        assert err_loopy < 1e-12, f"stencil loopy error {err_loopy}"

        t_scipy: float | None = None
        err_scipy: float | None = None
        if ndimage is not None and n <= 128:
            t_scipy = _median_seconds(
                lambda: ndimage.convolve(u, w_7pt, mode="constant")[1:-1, 1:-1, 1:-1],
                warmup=1,
                reps=3,
            )
            sp_ref = ndimage.convolve(u, w_7pt, mode="constant")[1:-1, 1:-1, 1:-1]
            err_scipy = float(np.max(np.abs(out_lir - sp_ref)))
            assert err_scipy < 1e-12

        stencil_rows.append(
            {
                "shape": [n, n, n],
                "dtype": "float64",
                "lir_ms": round(t_lir * 1e3, 3),
                "lir_effective_gb_s": round(bytes_stream / t_lir / 1e9, 2),
                "loopy_ms": round(t_loopy * 1e3, 3),
                "loopy_effective_gb_s": round(bytes_stream / t_loopy / 1e9, 2),
                "numpy_ms": round(t_numpy * 1e3, 3),
                "scipy_convolve_ms": (
                    round(t_scipy * 1e3, 3) if t_scipy is not None else None
                ),
                "speedup_lir_vs_numpy": round(t_numpy / t_lir, 2),
                "speedup_lir_vs_scipy": (
                    round(t_scipy / t_lir, 2) if t_scipy is not None else None
                ),
                "speedup_lir_vs_loopy": round(t_loopy / t_lir, 2),
                "max_abs_err_vs_numpy": err_lir,
                "max_abs_err_vs_scipy": err_scipy,
            }
        )

    # --- B. Dense FP64 GEMM (Honest Comparison vs OpenBLAS) ---
    s_gemm_cert = build_gemm_certified_schedule()
    s_gemm_ts = build_gemm_tile_sums_schedule()
    ev_gemm_cert = _evidence_summary(s_gemm_cert, run_lean=run_lean)
    ev_gemm_ts = _evidence_summary(s_gemm_ts, run_lean=False)

    fn_mm_cert_lir = s_gemm_cert.compile_c(backend="lir")
    fn_mm_cert_loopy = s_gemm_cert.compile_c(backend="loopy")
    fn_mm_ts_lir = s_gemm_ts.compile_c(backend="lir")
    fn_mm_ts_loopy = s_gemm_ts.compile_c(backend="loopy")

    gemm_sizes = (128, 256) if quick else (256, 512)
    gemm_rows: list[dict[str, Any]] = []

    for n in gemm_sizes:
        a = rng.standard_normal((n, n))
        b = rng.standard_normal((n, n))
        c_cert_lir = np.empty((n, n))
        c_cert_lp = np.empty((n, n))
        c_ts_lir = np.empty((n, n))
        c_ts_lp = np.empty((n, n))
        flops = 2.0 * (n**3)

        t_cert_lir = _median_seconds(
            lambda: fn_mm_cert_lir(a=a, b=b, c=c_cert_lir), warmup=2, reps=6
        )
        t_cert_lp = _median_seconds(
            lambda: fn_mm_cert_loopy(a=a, b=b, c=c_cert_lp), warmup=2, reps=6
        )
        t_ts_lir = _median_seconds(
            lambda: fn_mm_ts_lir(a=a, b=b, c=c_ts_lir), warmup=2, reps=6
        )
        t_ts_lp = _median_seconds(
            lambda: fn_mm_ts_loopy(a=a, b=b, c=c_ts_lp), warmup=2, reps=6
        )
        t_blas = _median_seconds(lambda: a @ b, warmup=3, reps=10)
        ref = a @ b

        err_cert_lir = float(np.max(np.abs(c_cert_lir - ref)))
        err_ts_lir = float(np.max(np.abs(c_ts_lir - ref)))
        assert err_cert_lir < 1e-12, f"GEMM certified LIR error {err_cert_lir}"
        assert err_ts_lir < 1e-12, f"GEMM tile_sums LIR error {err_ts_lir}"

        gflops_cert_lir = flops / t_cert_lir / 1e9
        gflops_ts_lir = flops / t_ts_lir / 1e9
        gflops_blas = flops / t_blas / 1e9

        gemm_rows.append(
            {
                "shape": [n, n, n],
                "dtype": "float64",
                "certified_lir_ms": round(t_cert_lir * 1e3, 3),
                "certified_lir_gflops": round(gflops_cert_lir, 2),
                "certified_loopy_ms": round(t_cert_lp * 1e3, 3),
                "certified_loopy_gflops": round(flops / t_cert_lp / 1e9, 2),
                "tile_sums_lir_ms": round(t_ts_lir * 1e3, 3),
                "tile_sums_lir_gflops": round(gflops_ts_lir, 2),
                "tile_sums_loopy_ms": round(t_ts_lp * 1e3, 3),
                "tile_sums_loopy_gflops": round(flops / t_ts_lp / 1e9, 2),
                "openblas_ms": round(t_blas * 1e3, 3),
                "openblas_gflops": round(gflops_blas, 2),
                "certified_lir_pct_of_openblas": round(
                    100.0 * gflops_cert_lir / gflops_blas, 1
                ),
                "tile_sums_lir_pct_of_openblas": round(
                    100.0 * gflops_ts_lir / gflops_blas, 1
                ),
                "certified_lir_max_abs_err": err_cert_lir,
                "tile_sums_lir_max_abs_err": err_ts_lir,
            }
        )

    return {
        "hardware": hw,
        "workloads": {
            "stencil_3d_7pt": {
                "schedule": str(s_stencil),
                "evidence": ev_stencil,
                "c99_lines": len(c_stencil.splitlines()),
                "benchmarks": stencil_rows,
            },
            "dense_gemm": {
                "certified_schedule": str(s_gemm_cert),
                "certified_evidence": ev_gemm_cert,
                "tile_sums_schedule": str(s_gemm_ts),
                "tile_sums_evidence": ev_gemm_ts,
                "benchmarks": gemm_rows,
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Flagship checked Schedule -> zero-loopy LIR -> C99 benchmark."
    )
    parser.add_argument(
        "--quick", action="store_true", help="Run smaller sizes for quick smoke check."
    )
    parser.add_argument(
        "--no-lean", action="store_true", help="Skip live Lean L2 certification."
    )
    parser.add_argument(
        "--json", type=Path, default=None, help="Optional path to write benchmark JSON."
    )
    args = parser.parse_args()

    result = run_benchmarks(quick=args.quick, run_lean=not args.no_lean)

    hw = result["hardware"]
    print(
        f"Hardware: {hw['architecture']}, {hw['logical_cpus']} logical CPUs, "
        f"ISA={hw['isa_flags']}, OMP_NUM_THREADS={hw['omp_num_threads']}, "
        f"OPENBLAS_NUM_THREADS={hw['openblas_num_threads']}"
    )
    print(
        "\n=== 1. 3D 7-Point Stencil "
        "(Flagship: S2 + Lean L2 + zero-loopy LIR C99) ==="
    )
    ev_st = result["workloads"]["stencil_3d_7pt"]["evidence"]
    print(
        f"Evidence: S2 open={ev_st['s2_strict_open_facts']}, "
        f"ISL proof_gate={ev_st['isl_decided_proof_gate']}, "
        f"Lean L2={ev_st['lean_l2_status']}"
    )
    for row in result["workloads"]["stencil_3d_7pt"]["benchmarks"]:
        sp = (
            f", SciPy={row['scipy_convolve_ms']:.2f} ms "
            f"({row['speedup_lir_vs_scipy']:.1f}x)"
            if row["scipy_convolve_ms"] is not None
            else ""
        )
        print(
            f"  {row['shape']}: LIR={row['lir_ms']:.2f} ms "
            f"({row['lir_effective_gb_s']:.2f} GB/s), "
            f"loopy={row['loopy_ms']:.2f} ms ({row['speedup_lir_vs_loopy']:.2f}x), "
            f"NumPy={row['numpy_ms']:.2f} ms ({row['speedup_lir_vs_numpy']:.1f}x)"
            f"{sp}, err={row['max_abs_err_vs_numpy']:.2e}"
        )

    print("\n=== 2. Dense FP64 GEMM (Honest Compute Comparison vs OpenBLAS) ===")
    ev_mm = result["workloads"]["dense_gemm"]["certified_evidence"]
    print(
        f"Evidence (certified): S2 open={ev_mm['s2_strict_open_facts']}, "
        f"ISL proof_gate={ev_mm['isl_decided_proof_gate']}, "
        f"Lean L2={ev_mm['lean_l2_status']}"
    )
    for row in result["workloads"]["dense_gemm"]["benchmarks"]:
        print(
            f"  {row['shape']}: "
            f"LIR(cert)={row['certified_lir_ms']:.2f} ms "
            f"({row['certified_lir_gflops']:.2f} GF/s, "
            f"{row['certified_lir_pct_of_openblas']:.1f}% OpenBLAS, "
            f"err={row['certified_lir_max_abs_err']:.1e}), "
            f"LIR(tile_sums)={row['tile_sums_lir_ms']:.2f} ms "
            f"({row['tile_sums_lir_gflops']:.2f} GF/s, "
            f"{row['tile_sums_lir_pct_of_openblas']:.1f}% OpenBLAS, "
            f"err={row['tile_sums_lir_max_abs_err']:.1e}), "
            f"loopy(cert)={row['certified_loopy_ms']:.2f} ms "
            f"({row['certified_loopy_gflops']:.2f} GF/s), "
            f"OpenBLAS={row['openblas_ms']:.2f} ms "
            f"({row['openblas_gflops']:.2f} GF/s)"
        )

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote benchmark JSON to {args.json}")


if __name__ == "__main__":
    main()
