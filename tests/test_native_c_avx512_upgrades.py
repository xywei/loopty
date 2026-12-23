# ruff: noqa: F821
"""Tests for native C AVX-512 dispatch flags, OpenMP privatization, and pipelines."""

from __future__ import annotations

import numpy as np
import pytest
from lanky.ledger import Status

from loopty import (
    Arr,
    DType,
    Fin,
    Pipeline,
    Real,
    Schedule,
    Stage,
    compile_pipeline,
    dims,
    emit_code,
    kernel,
    reduce_sum,
)
from loopty.pipeline import BufferSpec
from loopty.schedule.guards import All, Divisible

m_d, k_d, n_d = dims("m k n")
T_f = DType("T", default=Real, kind="floating")


@kernel
def _gemm(
    A: Arr[Fin[m_d], Fin[k_d], T_f],
    B: Arr[Fin[k_d], Fin[n_d], T_f],
    C: Arr[Fin[m_d], Fin[n_d], T_f],
):
    for i, j in C.dom:
        C[i, j] = reduce_sum(A[i, t] * B[t, j] for t in A.dom[i])


@kernel
def _exact_scale(
    x: Arr[Fin[n_d], Real.exact],
    y: Arr[Fin[n_d], Real.exact],
):
    for i in y.dom:
        y[i] = x[i] * 2.0 + 1.0


@kernel
def _head_contracted(
    a: Arr[Fin[m_d], Fin[n_d], np.float32],
    b: Arr[Fin[m_d], Fin[n_d], np.float32],
    out: Arr[Fin[m_d], Fin[n_d], np.float32],
):
    tmp: Arr[Fin[m_d], Fin[n_d], np.float32]
    for h1, j1 in tmp.dom:
        tmp[h1, j1] = a[h1, j1] + b[h1, j1]
    for h2, j2 in out.dom:
        out[h2, j2] = tmp[h2, j2] * 2.0


@kernel
def _pipe_add(
    x: Arr[Fin[n_d], np.float32],
    y: Arr[Fin[n_d], np.float32],
    z: Arr[Fin[n_d], np.float32],
):
    for i in z.dom:
        z[i] = x[i] + y[i]


@kernel
def _pipe_scale(
    z: Arr[Fin[n_d], np.float32],
    out: Arr[Fin[n_d], np.float32],
):
    for i in out.dom:
        out[i] = z[i] * 3.0


def test_native_c_dispatch_propagates_host_isa_openmp_and_exactness() -> None:
    """NativeCDispatch honors .with_host_isa(), native/fast_math opts, and parity."""
    g32 = _gemm[np.float32]
    disp = Schedule(g32, target="c").fast_path(
        All(Divisible("m", 4), Divisible("n", 8)),
        lambda b: (
            b.tile(g32.C.i, g32.C.j, 4, 8)
            .parallel(g32.C.i.outer)
            .tag({g32.C.i.inner: "ilp", g32.C.j.inner: "ilp"})
            .with_host_isa()
        ),
        fallback_transform=lambda b: (
            b.expand_reduction(g32.C, over=g32.C.j)
            .parallel(g32.C.i)
            .simd(g32.C.j)
            .with_host_isa()
        ),
    )
    assert all(f.status is not Status.REFUTED for f in disp.facts())

    c_auto = disp.compile_c()
    assert "-march=native" in c_auto.compile_flags
    assert "-fopenmp" in c_auto.compile_flags
    assert "-fno-math-errno" in c_auto.compile_flags
    assert "-fno-trapping-math" in c_auto.compile_flags

    c_portable = disp.compile_c(native=False)
    assert "-march=native" not in c_portable.compile_flags
    assert "-fopenmp" in c_portable.compile_flags

    c_nofast = disp.compile_c(fast_math=False)
    assert "-ffast-math" not in c_nofast.compile_flags
    assert "-ffp-contract=fast" in c_nofast.compile_flags

    # Fast-path (divisible) and fallback (odd tail) numerical parity with NaN poison
    rng = np.random.default_rng(7)
    for shape in ((16, 12, 16), (11, 9, 13)):
        M, K, N = shape
        A = rng.standard_normal((M, K)).astype(np.float32)
        B = rng.standard_normal((K, N)).astype(np.float32)
        C = np.full((M, N), np.nan, dtype=np.float32)
        c_auto(A=A, B=B, C=C)
        assert np.all(np.isfinite(C))
        np.testing.assert_allclose(C, A @ B, rtol=1e-4, atol=1e-4)

    # Exact kernel refuses fast_math=True and keeps -fno-fast-math -ffp-contract=off
    disp_ex = Schedule(_exact_scale, target="c").fast_path(
        Divisible("n", 8),
        lambda b: b.simd(_exact_scale.i).with_host_isa(contract=False),
        fallback_transform=lambda b: b.with_host_isa(contract=False),
    )
    c_ex = disp_ex.compile_c()
    assert "-march=native" in c_ex.compile_flags
    assert "-fno-fast-math" in c_ex.compile_flags
    assert "-ffp-contract=off" in c_ex.compile_flags
    assert any(f in c_ex.compile_flags for f in ("-fopenmp-simd", "-fopenmp"))
    with pytest.raises(ValueError, match="cannot weaken"):
        disp_ex.compile_c(fast_math=True)


def test_host_pragma_keeps_iname_indexed_array_temps_shared() -> None:
    """Array temps indexed by the parallel iname are shared, not per-thread VLAs."""
    sched = (
        Schedule(_head_contracted, target="c")
        .fuse(_head_contracted.h1, _head_contracted.h2)
        .contract(_head_contracted.tmp, lambda h, j: (h, j))
        .parallel(_head_contracted.h1)
        .simd(_head_contracted.j1)
        .simd(_head_contracted.j2)
        .with_host_isa()
    )
    code = emit_code(sched)
    pragma = next(line for line in code.splitlines() if "omp parallel for" in line)
    assert "tmp_window" not in pragma

    rng = np.random.default_rng(11)
    a = rng.standard_normal((32, 64)).astype(np.float32)
    b = rng.standard_normal((32, 64)).astype(np.float32)
    out = np.full_like(a, np.nan)
    sched.compiled()(a=a, b=b, out=out)
    assert np.all(np.isfinite(out))
    np.testing.assert_allclose(out, (a + b) * 2.0, rtol=1e-6, atol=1e-6)

    # Non-injective modular index (h % 4) under parallel(h.outer) MUST stay private!
    sched_mod = (
        Schedule(_head_contracted, target="c")
        .split(_head_contracted.h1, 4)
        .split(_head_contracted.h2, 4)
        .fuse(_head_contracted.h1.outer, _head_contracted.h2.outer)
        .contract(_head_contracted.tmp, lambda h, j: (h % 4, j), memory="private")
        .parallel(_head_contracted.h1.outer)
    )
    code_mod = emit_code(sched_mod)
    pragma_mod = next(
        line for line in code_mod.splitlines() if "omp parallel for" in line
    )
    assert "private(" in pragma_mod and "tmp_window" in pragma_mod
    out_mod = np.full_like(a, np.nan)
    sched_mod.compiled()(a=a, b=b, out=out_mod)
    assert np.all(np.isfinite(out_mod))
    np.testing.assert_allclose(out_mod, (a + b) * 2.0, rtol=1e-6, atol=1e-6)


def test_compile_pipeline_propagates_host_isa_and_openmp() -> None:
    """compile_pipeline propagates -march=native and -fopenmp from stage schedules."""
    s1 = Schedule(_pipe_add, target="c").parallel(_pipe_add.i).with_host_isa()
    s2 = Schedule(_pipe_scale, target="c").parallel(_pipe_scale.i).with_host_isa()
    pipe = Pipeline(
        "add_scale_native",
        [
            Stage(s1, args={"x": "x", "y": "y", "z": "mid"}, name="add"),
            Stage(s2, args={"z": "mid", "out": "out"}, name="scale"),
        ],
        inputs={
            "x": BufferSpec("x", shape=("n",), dtype=np.float32),
            "y": BufferSpec("y", shape=("n",), dtype=np.float32),
        },
        outputs={"out": BufferSpec("out", shape=("n",), dtype=np.float32)},
    )
    compiled = compile_pipeline(pipe, target="c")
    assert "-march=native" in compiled.compile_flags
    assert "-fopenmp" in compiled.compile_flags

    compiled_portable = compile_pipeline(pipe, target="c", native=False)
    assert "-march=native" not in compiled_portable.compile_flags
    assert "-fopenmp" in compiled_portable.compile_flags

    rng = np.random.default_rng(19)
    x = rng.standard_normal(256).astype(np.float32)
    y = rng.standard_normal(256).astype(np.float32)
    out = np.full(256, np.nan, dtype=np.float32)
    compiled(x=x, y=y, out=out)
    assert np.all(np.isfinite(out))
    np.testing.assert_allclose(out, (x + y) * 3.0, rtol=1e-6, atol=1e-6)


def test_multi_axis_ilp_privatization_is_deterministic_in_schedule_order() -> None:
    """Multi-axis ILP accumulators preserve schedule order (outer i, inner j)."""
    import os
    import subprocess
    import sys

    probe = """
import numpy as np
from loopty import Arr, DType, Fin, Real, Schedule, dims, kernel, reduce_sum
from loopty.schedule.guards import All, Divisible

m_d, k_d, n_d = dims("m k n")
T_f = DType("T", default=Real, kind="floating")

@kernel
def gemm(
    A: Arr[Fin[m_d], Fin[k_d], T_f],
    B: Arr[Fin[k_d], Fin[n_d], T_f],
    C: Arr[Fin[m_d], Fin[n_d], T_f],
):
    for i, j in C.dom:
        C[i, j] = reduce_sum(A[i, t] * B[t, j] for t in A.dom[i])

gk = gemm[np.float32]
disp = Schedule(gk, target="c").fast_path(
    All(Divisible("m", 4), Divisible("n", 16)),
    lambda b: (
        b.tile(gk.C.i, gk.C.j, 4, 16)
        .parallel(gk.C.i.outer)
        .tag({gk.C.i.inner: "ilp", gk.C.j.inner: "ilp"})
        .with_host_isa()
    ),
    fallback_transform=lambda b: b.parallel(gk.C.i).with_host_isa(),
)
code = disp.emit_code()
assert "float acc_t[4 * 16];" in code, code[:600]
"""
    for seed in ("1", "2", "3", "4"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        subprocess.run([sys.executable, "-c", probe], env=env, check=True)

