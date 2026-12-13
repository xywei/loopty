"""The same proposed schedule can be reused across independent problems."""

import numpy as np
import pytest
from benchmarks.kernels import Gemm, Kernel, Mma, Refusal, Simd


def test_cpu_plan():
    schedule = Simd(rows=2, width=4, pack=True)
    for m in (1, 5):
        kernel = Gemm(m, 7, 3).build(schedule)
        assert len(kernel.checks) == 2
        assert kernel.launch is None
        assert "-ffp-contract=off" in kernel.compiler_flags
        assert "vector_size(32)" in kernel.source()
        a = np.arange(m * 3, dtype=float).reshape(m, 3)
        b = np.arange(21, dtype=float).reshape(3, 7)
        np.testing.assert_array_equal(kernel.run(a, b), a @ b)


def test_refuse_hidden_copies():
    kernel = Gemm(3, 3, 3).build(Simd())
    x = np.ones((3, 3))
    for bad in (x.T, x.astype("f"), x[:2]):
        with pytest.raises(ValueError, match="B must"):
            kernel.run(x, bad)
    with pytest.raises(ValueError, match="disjoint"):
        kernel.run(x, x)


def test_proposal_cannot_override_precision(monkeypatch):
    mma = Mma(sm=90, warps=2)
    with pytest.raises(ValueError, match="allow_mma"):
        Gemm(16, 32, 12).build(mma)
    with pytest.raises(ValueError, match="boolean"):
        Gemm(16, 32, 12, allow_mma="no")
    kernel = Gemm(16, 32, 12, allow_mma=True).build(mma)
    assert kernel.launch == (4, 64)
    assert kernel.compiler_flags == ("-arch=sm_90",)
    assert "mma.sync" in kernel.source()
    import sys

    monkeypatch.setitem(sys.modules, "cupy", None)
    with pytest.raises(ImportError, match="external launch"):
        kernel.run(None, None)


def test_explore_keeps_refusals_and_order():
    proposals = [Mma(sm=75), Simd(width=3), Mma(sm=80, warps=2), Simd()]
    problem = Gemm(8, 8, 4, allow_mma=True)
    results = list(problem.explore(iter(proposals)))
    assert [item.schedule for item in results] == proposals
    for result, reason in zip(
        results[:-1], ("sm", "width", "multiple of 16"), strict=True
    ):
        assert isinstance(result, Refusal)
        assert reason in result.reason
    assert isinstance(results[-1], Kernel)


@pytest.mark.parametrize("ta", [False, True])
@pytest.mark.parametrize("tb", [False, True])
def test_transposes_use_original_buffers(ta, tb):
    a = np.arange(15, dtype=float).reshape(5, 3)
    b = np.arange(21, dtype=float).reshape(3, 7)
    layout = dict(transpose_a=ta, transpose_b=tb)
    problem = Gemm(5, 7, 3, **layout)
    if tb:
        with pytest.raises(ValueError, match="pack=True"):
            problem.build(Simd())
    call = problem.build(Simd(rows=3, width=4, pack=tb))
    np.testing.assert_array_equal(
        call.run(a.T.copy() if ta else a, b.T.copy() if tb else b), a @ b
    )
    gpu = Gemm(16, 32, 12, allow_mma=True, **layout).build(Mma(sm=90, warps=2))
    assert len(gpu.checks) == 3
    assert "mma.sync" in gpu.source()


def test_reuse_output_and_respect_fma_contract():
    s = Simd(rows=3, pack=True, block_k=2, contract=True, native=True)
    with pytest.raises(ValueError, match="allow_fma"):
        Gemm(5, 7, 3).build(s)
    kernel = Gemm(5, 7, 3, allow_fma=True).build(s)
    assert "-ffp-contract=fast" in kernel.compiler_flags
    assert "-march=native" in kernel.compiler_flags
    a = np.arange(15, dtype=float).reshape(5, 3)
    b = np.arange(21, dtype=float).reshape(3, 7)
    c = np.full((5, 7), np.nan)
    call = kernel.prepare(a, b, out=c)
    for _ in range(2):
        assert call() is c
        np.testing.assert_array_equal(c, a @ b)
        a += 1


def test_refuse_invalid_output():
    kernel = Gemm(3, 3, 3).build(Simd())
    a, b = np.eye(3), np.eye(3)
    with pytest.raises(ValueError, match="disjoint"):
        kernel.prepare(a, b, out=a)
    c = np.empty_like(a)
    c.flags.writeable = False
    with pytest.raises(ValueError, match="writable"):
        kernel.run(a, b, out=c)


def test_multiple_vector_panels():
    p = Gemm(5, 17, 7, transpose_b=True)
    s = Simd(rows=2, width=4, vectors=4, pack=True, block_k=3)
    a = np.arange(35, dtype=float).reshape(5, 7)
    b = np.arange(119, dtype=float).reshape(17, 7)
    kernel = p.build(s)
    np.testing.assert_array_equal(kernel.run(a, b), a @ b.T)
    assert kernel.unit.default_entrypoint.temporary_variables["panel"].shape == (3, 16)


def test_multiple_fragment_launch():
    p = Gemm(64, 128, 8, allow_mma=True)
    k = p.build(Mma(sm=90, warps=4, tiles_m=4, tiles_n=2))
    assert k.launch == (4, 128)
    assert k.source().count("mma.sync") == 8
    both = k.schedule.stage("A").stage("B")
    assert both == k.schedule.stage("A", "B")
    assert not k.schedule.stage_a
    staged = p.build(both)
    assert staged.launch == k.launch
    assert "Stage A and B" in staged.explain()


def test_2d_launch_and_panel_sizes():
    p = Gemm(128, 128, 12, allow_mma=True)
    s = Mma(sm=90, warps=(2, 2), tiles_m=4, tiles_n=4)
    result = p.build(s.stage("A", "B"))
    assert result.launch == (4, 128)
    assert "4096 shared bytes" in result.explain()
    assert "2 × 2 warps" in result.explain()
    assert "Read both inputs directly" in p.build(s).explain()
    assert "3 sequential K blocks" in p.build(Simd().packed(block_k=5)).explain()
    with pytest.raises(ValueError, match="stage expects"):
        s.stage("C")


@pytest.mark.parametrize("grid", [(1, 0), (), (2, 3, 4), True, (2, 32)])
def test_bad_warp_grid(grid):
    with pytest.raises(ValueError, match="warps"):
        Gemm(16, 32, 4, allow_mma=True).build(Mma(sm=90, warps=grid))
