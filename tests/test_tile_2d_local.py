"""Tests for ``loopty.stdlib.transforms.tile_2d_local``."""

from __future__ import annotations

import numpy as np
import pytest

from loopty import Arr, Fin, Real, Schedule, kernel, reduce_sum
from loopty.backends.executor import emit_code
from loopty.perf.tools import analyze_schedule, assert_perf_budget
from loopty.stdlib.transforms import tile_2d_local


def _opencl_queue():
    cl = pytest.importorskip("pyopencl")
    try:
        platforms = cl.get_platforms()
    except cl.LogicError:
        pytest.skip("no OpenCL platforms available")
    if not platforms:
        pytest.skip("no OpenCL platforms available")
    pocl = [p for p in platforms if "portable" in p.name.lower()]
    dev = (pocl[0] if pocl else platforms[0]).get_devices()[0]
    ctx = cl.Context([dev])
    return cl.CommandQueue(ctx)


@kernel
def gemm_f32(
    A: Arr[Fin[M], Fin[K], np.float32],  # noqa: F821
    B: Arr[Fin[K], Fin[N], np.float32],  # noqa: F821
    C: Arr[Fin[M], Fin[N], np.float32],  # noqa: F821
):
    for m, n in C.dom:
        C[m, n] = reduce_sum(A[m, k] * B[k, n] for k in A.dom[m])


@kernel
def gemm_f64(
    A: Arr[Fin[M], Fin[K], Real],  # noqa: F821
    B: Arr[Fin[K], Fin[N], Real],  # noqa: F821
    C: Arr[Fin[M], Fin[N], Real],  # noqa: F821
):
    for m, n in C.dom:
        C[m, n] = reduce_sum(A[m, k] * B[k, n] for k in A.dom[m])


@kernel
def batched_gemm_f32(
    A: Arr[Fin[NB], Fin[M], Fin[K], np.float32],  # noqa: F821
    B: Arr[Fin[NB], Fin[K], Fin[N], np.float32],  # noqa: F821
    C: Arr[Fin[NB], Fin[M], Fin[N], np.float32],  # noqa: F821
):
    for b, m, n in C.dom:
        C[b, m, n] = reduce_sum(A[b, m, k] * B[b, k, n] for k in A.dom[b, m])


@kernel
def gemm_accum_f64(
    A: Arr[Fin[M], Fin[K], Real],  # noqa: F821
    B: Arr[Fin[K], Fin[N], Real],  # noqa: F821
    C: Arr[Fin[M], Fin[N], Real],  # noqa: F821
):
    for m, n in C.dom:
        for k in A.dom[m]:
            C[m, n] += A[m, k] * B[k, n]


def test_tile_2d_local_standard_gemm_verified_and_parity() -> None:
    """Standard 2D GEMM: 0 refuted, local-barriers decided, perf clean, parity."""
    q = _opencl_queue()
    import pyopencl.array as cla

    sched = tile_2d_local(
        Schedule(gemm_f32, target="opencl"),
        row=gemm_f32.m,
        col=gemm_f32.n,
        reduce=gemm_f32.C.k,
        a=gemm_f32.A,
        b=gemm_f32.B,
        tile_m=16,
        tile_n=16,
        tile_k=16,
        pad=1,
    )

    assert sched.buildable == (True, "")
    facts = sched.facts()
    assert not any(f.status.value == "refuted" for f in facts)
    barrier_facts = [f for f in facts if f.kind == "local-barriers"]
    assert barrier_facts
    assert all(f.status.value == "decided" for f in barrier_facts)

    # Bank-conflict-padded __local tiles: (16, 17) each -> 2 * 16 * 17 * 4 = 2176 B.
    assert sched.windows["A_loc"].padded_extents == (16, 17)
    assert sched.windows["B_loc"].padded_extents == (16, 17)
    code = emit_code(sched)
    assert "__local float A_loc_window[272];" in code
    assert "__local float B_loc_window[272];" in code
    assert "barrier(CLK_LOCAL_MEM_FENCE)" in code

    report = assert_perf_budget(
        sched,
        device="generic_gpu",
        max_strided_reads=0,
        max_strided_writes=0,
        max_local_bytes=4096,
        max_private_bytes=64,
        min_occupancy_pct=50.0,
    )
    assert report.wg_size == 256
    assert report.local_mem_bytes == 2176
    assert report.strided_global_reads == 0
    assert report.strided_global_writes == 0
    assert not any(w.severity == "high" for w in report.warnings)

    rng = np.random.default_rng(0)
    shapes = [(32, 32, 32), (37, 53, 41), (16, 16, 16), (1, 1, 1), (7, 9, 0)]
    for m_sz, n_sz, k_sz in shapes:
        A = rng.normal(size=(m_sz, k_sz)).astype(np.float32)
        B = rng.normal(size=(k_sz, n_sz)).astype(np.float32)
        C = np.full((m_sz, n_sz), 99.0, dtype=np.float32)
        A_d = cla.to_device(q, A)
        B_d = cla.to_device(q, B)
        C_d = cla.to_device(q, C)
        sched.launch(q, A=A_d, B=B_d, C=C_d).wait()
        got = C_d.get()
        want = A @ B
        max_err = float(np.max(np.abs(got - want))) if got.size else 0.0
        assert max_err < 1e-4, f"shape=({m_sz},{n_sz},{k_sz}) max_err={max_err}"


def test_tile_2d_local_float64_high_precision_parity() -> None:
    """Float64 GEMM achieves < 1e-13 parity vs NumPy ``@`` on OpenCL PoCL."""
    q = _opencl_queue()
    import pyopencl.array as cla

    sched = tile_2d_local(
        Schedule(gemm_f64, target="opencl"),
        row=gemm_f64.m,
        col=gemm_f64.n,
        reduce=gemm_f64.C.k,
        a=gemm_f64.A,
        b=gemm_f64.B,
        tile_m=8,
        tile_n=8,
        tile_k=8,
        pad=1,
    )
    assert sched.buildable == (True, "")
    assert not any(f.status.value == "refuted" for f in sched.facts())
    assert_perf_budget(
        sched,
        device="generic_gpu",
        max_strided_reads=0,
        max_strided_writes=0,
        max_local_bytes=4096,
        max_private_bytes=64,
    )

    rng = np.random.default_rng(11)
    A = rng.normal(size=(23, 29)).astype(np.float64)
    B = rng.normal(size=(29, 19)).astype(np.float64)
    C_d = cla.to_device(q, np.zeros((23, 19), dtype=np.float64))
    sched.launch(q, A=cla.to_device(q, A), B=cla.to_device(q, B), C=C_d).wait()
    max_err = float(np.max(np.abs(C_d.get() - A @ B)))
    assert max_err < 1e-13, f"max_err={max_err}"


@pytest.mark.parametrize("map_batch", [True, False])
def test_tile_2d_local_batched_gemm_verified_and_parity(map_batch: bool) -> None:
    """Batched ``C[b, m, n] = sum_k A[b, m, k] * B[b, k, n]`` with or without g.2."""
    q = _opencl_queue()
    import pyopencl.array as cla

    sched = tile_2d_local(
        Schedule(batched_gemm_f32, target="opencl"),
        row=batched_gemm_f32.m,
        col=batched_gemm_f32.n,
        reduce=batched_gemm_f32.C.k,
        batch=batched_gemm_f32.b if map_batch else None,
        a=batched_gemm_f32.A,
        b=batched_gemm_f32.B,
        tile_m=16,
        tile_n=16,
        tile_k=16,
        pad=1,
    )

    assert sched.buildable == (True, "")
    facts = sched.facts()
    assert not any(f.status.value == "refuted" for f in facts)
    barrier_facts = [f for f in facts if f.kind == "local-barriers"]
    assert barrier_facts and all(f.status.value == "decided" for f in barrier_facts)

    report = assert_perf_budget(
        sched,
        device="generic_gpu",
        max_strided_reads=0,
        max_strided_writes=0,
        max_local_bytes=4096,
        max_private_bytes=64,
        min_occupancy_pct=50.0,
    )
    assert not any(w.severity == "high" for w in report.warnings)

    rng = np.random.default_rng(7)
    for nb, m_sz, n_sz, k_sz in [(3, 32, 32, 32), (4, 29, 37, 25), (2, 7, 5, 0)]:
        A = rng.normal(size=(nb, m_sz, k_sz)).astype(np.float32)
        B = rng.normal(size=(nb, k_sz, n_sz)).astype(np.float32)
        C = np.full((nb, m_sz, n_sz), -5.0, dtype=np.float32)
        A_d = cla.to_device(q, A)
        B_d = cla.to_device(q, B)
        C_d = cla.to_device(q, C)
        sched.launch(q, A=A_d, B=B_d, C=C_d).wait()
        got = C_d.get()
        want = A @ B
        max_err = float(np.max(np.abs(got - want))) if got.size else 0.0
        assert max_err < 1e-4, f"shape=({nb},{m_sz},{n_sz},{k_sz}) max_err={max_err}"


@pytest.mark.parametrize(
    ("local_a", "local_b"), [(True, True), (True, False), (False, True)]
)
def test_tile_2d_local_explicit_accum_and_selective_caching(
    local_a: bool, local_b: bool
) -> None:
    """Explicit ``+=`` GEMM with selective ``local_a`` / ``local_b`` caching."""
    q = _opencl_queue()
    import pyopencl.array as cla

    sched = tile_2d_local(
        Schedule(gemm_accum_f64, target="opencl"),
        row=gemm_accum_f64.m,
        col=gemm_accum_f64.n,
        reduce=gemm_accum_f64.k,
        a=gemm_accum_f64.A,
        b=gemm_accum_f64.B,
        tile_m=8,
        tile_n=8,
        tile_k=8,
        pad=1,
        local_a=local_a,
        local_b=local_b,
    )
    assert sched.buildable == (True, "")
    facts = sched.facts()
    assert not any(f.status.value == "refuted" for f in facts)
    barrier_facts = [f for f in facts if f.kind == "local-barriers"]
    assert barrier_facts and all(f.status.value == "decided" for f in barrier_facts)
    assert ("A_loc" in sched.windows) is local_a
    assert ("B_loc" in sched.windows) is local_b
    assert_perf_budget(
        sched,
        device="generic_gpu",
        max_strided_reads=0,
        max_strided_writes=0,
        max_local_bytes=4096,
    )

    rng = np.random.default_rng(23)
    A = rng.normal(size=(19, 17)).astype(np.float64)
    B = rng.normal(size=(17, 15)).astype(np.float64)
    C0 = rng.normal(size=(19, 15)).astype(np.float64)
    C_d = cla.to_device(q, C0.copy())
    sched.launch(q, A=cla.to_device(q, A), B=cla.to_device(q, B), C=C_d).wait()
    max_err = float(np.max(np.abs(C_d.get() - (C0 + A @ B))))
    assert max_err < 1e-13, f"max_err={max_err}"


def test_tile_2d_local_nonsquare_tile_and_zero_pad() -> None:
    """Non-square work-group tile (8x16, k=8) and ``pad=0`` work cleanly."""
    q = _opencl_queue()
    import pyopencl.array as cla

    sched = tile_2d_local(
        Schedule(gemm_f32, target="opencl"),
        row=gemm_f32.m,
        col=gemm_f32.n,
        reduce=gemm_f32.C.k,
        a=gemm_f32.A,
        b=gemm_f32.B,
        tile_m=8,
        tile_n=16,
        tile_k=8,
        pad=0,
    )
    assert sched.buildable == (True, "")
    assert sched.windows["A_loc"].padded_extents == (8, 8)
    assert sched.windows["B_loc"].padded_extents == (8, 16)
    rep = analyze_schedule(sched, device="generic_gpu")
    assert rep.wg_size == 128
    assert rep.strided_global_reads == 0
    assert rep.strided_global_writes == 0

    rng = np.random.default_rng(3)
    A = rng.normal(size=(21, 19)).astype(np.float32)
    B = rng.normal(size=(19, 25)).astype(np.float32)
    C_d = cla.to_device(q, np.zeros((21, 25), dtype=np.float32))
    sched.launch(q, A=cla.to_device(q, A), B=cla.to_device(q, B), C=C_d).wait()
    assert float(np.max(np.abs(C_d.get() - A @ B))) < 1e-4


def test_tile_2d_local_validation() -> None:
    with pytest.raises(ValueError, match="OpenCL schedule"):
        tile_2d_local(
            Schedule(gemm_f32, target="c"),
            row=gemm_f32.m,
            col=gemm_f32.n,
            reduce=gemm_f32.C.k,
        )
    with pytest.raises(ValueError, match="positive integer"):
        tile_2d_local(
            Schedule(gemm_f32, target="opencl"),
            row=gemm_f32.m,
            col=gemm_f32.n,
            reduce=gemm_f32.C.k,
            tile_m=0,
        )
    with pytest.raises(ValueError, match="non-negative"):
        tile_2d_local(
            Schedule(gemm_f32, target="opencl"),
            row=gemm_f32.m,
            col=gemm_f32.n,
            reduce=gemm_f32.C.k,
            pad=-1,
        )
    with pytest.raises(ValueError, match="tile_k"):
        tile_2d_local(
            Schedule(gemm_f32, target="opencl"),
            row=gemm_f32.m,
            col=gemm_f32.n,
            reduce=gemm_f32.C.k,
            a=gemm_f32.A,
            tile_m=8,
            tile_n=8,
            tile_k=16,
        )
