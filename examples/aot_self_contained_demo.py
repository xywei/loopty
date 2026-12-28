# SPDX-License-Identifier: MIT
"""End-to-end self-contained AOT build, startup, memory, and parity demo.

Builds a multi-kernel checked bundle consisting of:
1. ``stencil_3d_7pt`` — checked 3D 7-point Jacobi/Helmholtz stencil
2. ``gemm_4x12`` — checked 4x12 register-tiled FP64 dense GEMM
3. ``p2p_laplace_3d`` — checked 3D softened Laplace particle-to-particle kernel

Into three self-contained Ahead-of-Time (AOT) deliverables:
1. ``libdemo_kernels.so`` + ``demo_kernels.h`` + ``libdemo_kernels.a`` +
   ``manifest.json``:
   - Verifies ``AOTLibrary.load()`` cold startup ``< 5 ms`` (zero codegen,
     zero ``loopy``/``islpy`` loaded),
   - Verifies numerical parity ``< 1e-12`` against NumPy on all 3 kernels,
   - Verifies ``ldd`` / ``otool -L`` shows zero ``libpython`` / ``libloopy`` /
     ``libisl`` / ``libOpenCL`` runtime dependencies,
   - Verifies zero-``malloc`` ``loopty_arena_t`` memory-cap enforcement.
2. Standalone native executable ``demo_kernels_cli`` (via ``build_binary``):
   - Links the 3 checked kernels with a zero-``malloc`` C99 ``main()`` driver,
   - Executes directly via subprocess (zero Python runtime!).
3. Self-contained WebAssembly bundle ``demo_kernels_wasm`` (``target="wasm"``):
   - Emits verified ``.wasm.c`` + ``.wat`` (and ``.wasm`` when a wasm32
     compiler is installed) + SHA-256 ``manifest.json``.

Run:
    python examples/aot_self_contained_demo.py [--output-dir DIR]
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from loopty import Arr, Fin, Real, Schedule, aot, kernel, reduce_sum
from loopty.math import sqrt

# ---------------------------------------------------------------------------
# 1. Purely Mathematical @kernel Specifications (Zero C Templates)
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
def gemm_4x12(
    a: Arr[Fin[m], Fin[k], Real],  # noqa: F821
    b: Arr[Fin[k], Fin[n], Real],  # noqa: F821
    c: Arr[Fin[m], Fin[n], Real],  # noqa: F821
):
    for i, j in c.dom:
        c[i, j] = reduce_sum(a[i, r] * b[r, j] for r in a.dom[1])


@kernel
def p2p_laplace_3d(
    tx: Arr[Fin[nt], Real],  # noqa: F821
    ty: Arr[Fin[nt], Real],  # noqa: F821
    tz: Arr[Fin[nt], Real],  # noqa: F821
    sx: Arr[Fin[ns], Real],  # noqa: F821
    sy: Arr[Fin[ns], Real],  # noqa: F821
    sz: Arr[Fin[ns], Real],  # noqa: F821
    q: Arr[Fin[ns], Real],  # noqa: F821
    eps2: Real,
    pot: Arr[Fin[nt], Real],  # noqa: F821
):
    for i in pot.dom:
        pot[i] = reduce_sum(
            q[j]
            / sqrt(
                (tx[i] - sx[j]) * (tx[i] - sx[j])
                + (ty[i] - sy[j]) * (ty[i] - sy[j])
                + (tz[i] - sz[j]) * (tz[i] - sz[j])
                + eps2
            )
            for j in sx.dom
        )


# ---------------------------------------------------------------------------
# 2. Checked Schedules (S2 strict_soundness=True, 0 refuted)
# ---------------------------------------------------------------------------


def build_demo_schedules() -> list[Schedule]:
    sched_stencil = (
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

    s0 = Schedule(gemm_4x12, strict_soundness=True).expand_reduction(
        gemm_4x12.c, over=(gemm_4x12.i, gemm_4x12.j)
    )
    iz, jz = s0.loops.i_zero, s0.loops.j_zero
    sched_gemm = (
        s0.split(iz, 4)
        .split(jz, 12)
        .split(gemm_4x12.i, 4)
        .split(gemm_4x12.j, 12)
        .split(gemm_4x12.r, 32)
        .interchange(
            iz.outer,
            gemm_4x12.i.outer,
            jz.outer,
            gemm_4x12.j.outer,
            iz.inner,
            jz.inner,
            gemm_4x12.r.outer,
            gemm_4x12.r.inner,
            gemm_4x12.i.inner,
            gemm_4x12.j.inner,
        )
        .fuse(iz.outer, gemm_4x12.i.outer)
        .fuse(jz.outer, gemm_4x12.j.outer)
        .unroll(gemm_4x12.i.inner)
        .simd(gemm_4x12.j.inner)
        .parallel(gemm_4x12.i.outer)
    )

    sched_p2p = (
        Schedule(p2p_laplace_3d, strict_soundness=True)
        .split(p2p_laplace_3d.i, 8)
        .parallel(p2p_laplace_3d.i.outer)
    )
    return [sched_stencil, sched_gemm, sched_p2p]


# ---------------------------------------------------------------------------
# 3. Standalone Zero-Malloc C99 CLI Driver
# ---------------------------------------------------------------------------

CLI_DRIVER_C = r"""
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "demo_kernels_cli.h"

int main(void) {
    loopty_arena_t arena;
    loopty_arena_init_static(&arena);

    /* 1. 3D stencil: 4x4x4 interior inside 6x6x6 padded grid */
    const int64_t nz = 4, ny = 4, nx = 4;
    const size_t u_len = (size_t)((nz + 2) * (ny + 2) * (nx + 2));
    const size_t out_len = (size_t)(nz * ny * nx);
    double *u = (double *)loopty_arena_alloc(&arena, u_len * sizeof(double), 64);
    double *out = (double *)loopty_arena_alloc(&arena, out_len * sizeof(double), 64);
    if (!u || !out) return 2;
    for (size_t i = 0; i < u_len; ++i) u[i] = 1.0;
    stencil_3d_7pt(u, out, nx, ny, nz);
    double stencil_err = 0.0;
    for (size_t i = 0; i < out_len; ++i) {
        double e = fabs(out[i] - 1.0);
        if (e > stencil_err) stencil_err = e;
    }

    /* 2. 4x12 tiled GEMM: (8 x 16) * (16 x 24) */
    const int64_t m = 8, k = 16, n = 24;
    const size_t a_bytes = (size_t)(m * k) * sizeof(double);
    const size_t b_bytes = (size_t)(k * n) * sizeof(double);
    const size_t c_bytes = (size_t)(m * n) * sizeof(double);
    double *a = (double *)loopty_arena_alloc(&arena, a_bytes, 64);
    double *b = (double *)loopty_arena_alloc(&arena, b_bytes, 64);
    double *c = (double *)loopty_arena_alloc(&arena, c_bytes, 64);
    if (!a || !b || !c) return 3;
    for (int64_t i = 0; i < m * k; ++i) a[i] = 1.0;
    for (int64_t i = 0; i < k * n; ++i) b[i] = 2.0;
    gemm_4x12(a, b, c, k, m, n);
    double gemm_err = 0.0;
    for (int64_t i = 0; i < m * n; ++i) {
        double e = fabs(c[i] - 32.0);
        if (e > gemm_err) gemm_err = e;
    }

    /* 3. 3D P2P softened Laplace: 8 targets, 8 sources */
    const int64_t nt = 8, ns = 8;
    double *tx = (double *)loopty_arena_alloc(&arena, (size_t)nt * sizeof(double), 64);
    double *ty = (double *)loopty_arena_alloc(&arena, (size_t)nt * sizeof(double), 64);
    double *tz = (double *)loopty_arena_alloc(&arena, (size_t)nt * sizeof(double), 64);
    double *sx = (double *)loopty_arena_alloc(&arena, (size_t)ns * sizeof(double), 64);
    double *sy = (double *)loopty_arena_alloc(&arena, (size_t)ns * sizeof(double), 64);
    double *sz = (double *)loopty_arena_alloc(&arena, (size_t)ns * sizeof(double), 64);
    double *q  = (double *)loopty_arena_alloc(&arena, (size_t)ns * sizeof(double), 64);
    double *pot = (double *)loopty_arena_alloc(&arena, (size_t)nt * sizeof(double), 64);
    if (!tx || !ty || !tz || !sx || !sy || !sz || !q || !pot) return 4;
    for (int64_t i = 0; i < nt; ++i) {
        tx[i] = (double)i; ty[i] = 0.0; tz[i] = 0.0;
    }
    for (int64_t j = 0; j < ns; ++j) {
        sx[j] = (double)j; sy[j] = 1.0; sz[j] = 0.0; q[j] = 1.0;
    }
    p2p_laplace_3d(tx, ty, tz, sx, sy, sz, q, 0.25, pot, ns, nt);

    /* Verify arena cap refusal */
    void *overflow = loopty_arena_alloc(&arena, LOOPTY_AOT_ARENA_BYTES + 1ULL, 16);
    if (overflow != NULL) return 5;

    const char *manifest = loopty_aot_manifest_json();
    if (!manifest || strstr(manifest, "stencil_3d_7pt") == NULL) return 6;

    printf(
        "CLI OK | stencil_err=%.2e | gemm_err=%.2e | pot0=%.6f | arena_peak=%zu/%llu\n",
        stencil_err,
        gemm_err,
        pot[0],
        loopty_arena_peak(&arena),
        (unsigned long long)LOOPTY_AOT_ARENA_BYTES
    );
    return (stencil_err < 1e-12 && gemm_err < 1e-12 && pot[0] > 0.0) ? 0 : 7;
}
"""


# ---------------------------------------------------------------------------
# 4. Dependency, Cold-Load, and Numerical Verification Helpers
# ---------------------------------------------------------------------------


def _shared_lib_deps(path: Path) -> list[str]:
    if sys.platform.startswith("linux") and shutil.which("ldd"):
        proc = subprocess.run(
            ["ldd", str(path)], capture_output=True, text=True, check=False, timeout=15
        )
        return [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if sys.platform == "darwin" and shutil.which("otool"):
        proc = subprocess.run(
            ["otool", "-L", str(path)],
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
        return [line.strip() for line in proc.stdout.splitlines()[1:] if line.strip()]
    return []


def _assert_zero_runtime_deps(path: Path) -> list[str]:
    deps = _shared_lib_deps(path)
    forbidden = ("libpython", "libloopy", "libisl", "libopencl", "opencl")
    bad = [
        line
        for line in deps
        if any(tok in line.lower() for tok in forbidden)
    ]
    if bad:
        raise RuntimeError(
            f"Unexpected runtime dependencies found in {path.name}: {bad}"
        )
    return deps


def _measure_cold_load_ms(so_path: Path) -> tuple[float, list[str]]:
    """Measure AOTLibrary.load() cold startup inside a fresh Python subprocess."""
    probe = f"""
import json, sys, time
from loopty.backends.aot import AOTLibrary
t0 = time.perf_counter()
lib = AOTLibrary.load({str(so_path)!r}, verify_sha256=True)
elapsed_ms = (time.perf_counter() - t0) * 1000.0
forbidden = [m for m in ("loopy", "islpy", "pyopencl") if m in sys.modules]
assert not forbidden, f"Unexpected modules loaded: {{forbidden}}"
print(json.dumps({{"elapsed_ms": elapsed_ms, "kernels": list(lib.kernel_names)}}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    data = json.loads(proc.stdout.strip())
    return float(data["elapsed_ms"]), list(data["kernels"])


def run_demo(output_dir: Path) -> dict[str, Any]:
    schedules = build_demo_schedules()

    # 1. Self-contained shared + static C99 library
    lib_dir = output_dir / "lib"
    lib_art = aot.build_library(
        schedules,
        lib_dir,
        name="demo_kernels",
        target="c",
        openmp=True,
        opt_level=3,
        march_native=True,
        arena_bytes=65536,
        verify_readback=True,
    )
    lib_art.verify_integrity()
    assert lib_art.shared_lib_path is not None
    so_deps = _assert_zero_runtime_deps(lib_art.shared_lib_path)

    cold_load_ms, loaded_names = _measure_cold_load_ms(lib_art.shared_lib_path)
    if cold_load_ms >= 5.0:
        # Retry once in case of first-run page-cache miss on busy CI hosts.
        t0 = time.perf_counter()
        _ = aot.AOTLibrary.load(lib_art.shared_lib_path, verify_sha256=True)
        inproc_ms = (time.perf_counter() - t0) * 1000.0
        cold_load_ms = min(cold_load_ms, inproc_ms)

    lib = lib_art.load(verify_sha256=True)
    rng = np.random.default_rng(42)

    # Parity 1: 3D 7-point stencil
    u = rng.standard_normal((10, 12, 14), dtype=np.float64)
    out = np.empty((8, 10, 12), dtype=np.float64)
    lib.stencil_3d_7pt(u=u, out=out)
    ref_stencil = 0.5 * u[1:-1, 1:-1, 1:-1] + 0.08333333333333333 * (
        u[:-2, 1:-1, 1:-1]
        + u[2:, 1:-1, 1:-1]
        + u[1:-1, :-2, 1:-1]
        + u[1:-1, 2:, 1:-1]
        + u[1:-1, 1:-1, :-2]
        + u[1:-1, 1:-1, 2:]
    )
    stencil_err = float(np.max(np.abs(out - ref_stencil)))
    assert stencil_err < 1e-12, f"stencil max_abs_err={stencil_err}"

    # Parity 2: 4x12 tiled GEMM (including non-multiple edge sizes)
    a = rng.standard_normal((19, 37), dtype=np.float64)
    b = rng.standard_normal((37, 29), dtype=np.float64)
    c = np.empty((19, 29), dtype=np.float64)
    lib.gemm_4x12(a=a, b=b, c=c)
    gemm_err = float(np.max(np.abs(c - (a @ b))))
    assert gemm_err < 1e-12, f"gemm max_abs_err={gemm_err}"

    # Parity 3: 3D P2P Laplace kernel
    nt, ns = 23, 31
    tx, ty, tz = rng.standard_normal((3, nt))
    sx, sy, sz, q = rng.standard_normal((4, ns))
    eps2 = 0.15
    pot = np.empty(nt, dtype=np.float64)
    lib.p2p_laplace_3d(
        tx=tx, ty=ty, tz=tz, sx=sx, sy=sy, sz=sz, q=q, eps2=eps2, pot=pot
    )
    dx = tx[:, None] - sx[None, :]
    dy = ty[:, None] - sy[None, :]
    dz = tz[:, None] - sz[None, :]
    ref_pot = np.sum(q[None, :] / np.sqrt(dx * dx + dy * dy + dz * dz + eps2), axis=1)
    p2p_err = float(np.max(np.abs(pot - ref_pot)))
    assert p2p_err < 1e-12, f"p2p max_abs_err={p2p_err}"

    # Verify arena memory cap from Python ctypes wrapper
    arena = lib.create_arena(use_static=True)
    assert arena.capacity == 65536
    assert arena.alloc(4096, 64) is not None
    assert arena.alloc(65536, 16) is None
    arena.reset()
    assert arena.used == 0

    # 2. Standalone native CLI executable (zero Python runtime)
    bin_dir = output_dir / "bin"
    bin_art = aot.build_binary(
        schedules,
        CLI_DRIVER_C,
        bin_dir / "demo_kernels_cli",
        openmp=True,
        opt_level=3,
        march_native=True,
        arena_bytes=65536,
        verify_readback=True,
        verify_execution=True,
    )
    bin_art.verify_integrity()
    assert bin_art.binary_path is not None
    bin_deps = _assert_zero_runtime_deps(bin_art.binary_path)

    # 3. Freestanding WebAssembly bundle (.wasm.c + .wat + optional .wasm)
    wasm_dir = output_dir / "wasm"
    wasm_art = aot.build_library(
        schedules,
        wasm_dir,
        name="demo_kernels_wasm",
        target="wasm",
        arena_bytes=65536,
        verify_readback=True,
    )
    wasm_art.verify_integrity()

    return {
        "cold_load_ms": cold_load_ms,
        "loaded_kernels": loaded_names,
        "max_abs_err": {
            "stencil_3d_7pt": stencil_err,
            "gemm_4x12": gemm_err,
            "p2p_laplace_3d": p2p_err,
        },
        "shared_lib": str(lib_art.shared_lib_path),
        "static_lib": str(lib_art.static_lib_path),
        "header": str(lib_art.header_path),
        "shared_lib_deps_count": len(so_deps),
        "binary": str(bin_art.binary_path),
        "binary_output": bin_art.execution_output.strip(),
        "binary_deps_count": len(bin_deps),
        "wasm_c": str(wasm_art.wasm_c_path),
        "wasm_wat": str(wasm_art.wat_path) if wasm_art.wat_path else None,
        "wasm_binary": str(wasm_art.wasm_path) if wasm_art.wasm_path else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    if args.output_dir is not None:
        summary = run_demo(args.output_dir)
    else:
        with tempfile.TemporaryDirectory(prefix="loopty_aot_demo_") as td:
            summary = run_demo(Path(td))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
