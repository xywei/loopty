"""Tests for multi-axis / adaptive GPU work-group packing (Schedule.parallel_for)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from lanky.prelude import Real

from loopty import (
    Arr,
    Const,
    DType,
    Fin,
    IllegalCast,
    Schedule,
    kernel,
    program,
)
from loopty.backends.compiled import (
    AdaptiveCompiled,
    Compiled,
    PolymorphicCompiled,
    _choose_wg_tile,
    _shrink_tile,
    _static_local_wg_size,
)

T = DType("T", default=Real, kind="inexact")


@kernel
def mat_affine(
    x: Arr[Fin[m], Fin[n], Real],  # noqa: F821
    b: Arr[Fin[m], Real],  # noqa: F821
    y: Arr[Fin[m], Fin[n], Real],  # noqa: F821
    a: Real,
):
    for i in y.dom:
        for j in y.dom[i]:
            y[i, j] = a * x[i, j] + b[i]


@kernel
def poly_mat_affine(
    x: Arr[Fin[m], Fin[n], T],  # noqa: F821
    y: Arr[Fin[m], Fin[n], T],  # noqa: F821
    a: T,
    *,
    scale_by_two: Const[bool] = False,
):
    for i in y.dom:
        for j in y.dom[i]:
            if scale_by_two:
                y[i, j] = 2.0 * a * x[i, j] + 1.0
            else:
                y[i, j] = a * x[i, j] + 1.0


@kernel
def gather_2d(
    table: Arr[Fin[k], Fin[n], Real],  # noqa: F821
    idx: Arr[Fin[m], Fin[k]],  # noqa: F821
    out: Arr[Fin[m], Fin[n], Real],  # noqa: F821
):
    for i in out.dom:
        for j in out.dom[i]:
            out[i, j] = table[idx[i], j]


@kernel
def dep_inner_2d(
    x: Arr[Fin[m], Fin[n], Real],  # noqa: F821
    y: Arr[Fin[m], Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        for j in y.dom[i]:
            if j > 0:
                y[i, j] = y[i, j - 1] + x[i, j]
            else:
                y[i, j] = x[i, j]


@kernel
def dep_outer_2d(
    x: Arr[Fin[m], Fin[n], Real],  # noqa: F821
    y: Arr[Fin[m], Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        for j in y.dom[i]:
            if i > 0:
                y[i, j] = y[i - 1, j] + x[i, j]
            else:
                y[i, j] = x[i, j]


@kernel
def dep_diag_2d(
    x: Arr[Fin[m], Fin[n], Real],  # noqa: F821
    y: Arr[Fin[m], Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        for j in y.dom[i]:
            if i > 0 and j > 0:
                y[i, j] = y[i - 1, j - 1] + x[i, j]
            else:
                y[i, j] = x[i, j]


@kernel
def fused_stage_a(
    x: Arr[Fin[m], Fin[n], Real],  # noqa: F821
    tmp: Arr[Fin[m], Fin[n], Real],  # noqa: F821
):
    for i in tmp.dom:
        for j in tmp.dom[i]:
            tmp[i, j] = 2.0 * x[i, j] + 1.0


@kernel
def fused_stage_b(
    tmp: Arr[Fin[m], Fin[n], Real],  # noqa: F821
    y: Arr[Fin[m], Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        for j in y.dom[i]:
            y[i, j] = tmp[i, j] * tmp[i, j]


@program
def fused_2d_prog(x, y):
    tmp = Arr.zeros_like(x)
    fused_stage_a(x, tmp)
    fused_stage_b(tmp, y)


# {{{ Unit tests (run without pyopencl)


def test_choose_wg_tile_cpu_nvidia_amd_and_small_wg() -> None:
    cpu_dev = SimpleNamespace(
        type=2,
        max_work_group_size=4096,
        max_work_item_sizes=(4096, 4096, 4096),
    )
    nvidia_dev = SimpleNamespace(
        type=4,
        max_work_group_size=1024,
        max_work_item_sizes=(1024, 1024, 64),
        preferred_work_group_size_multiple=32,
    )
    amd_dev = SimpleNamespace(
        type=4,
        max_work_group_size=256,
        max_work_item_sizes=(256, 256, 256),
        preferred_work_group_size_multiple=64,
    )
    small_wg_dev = SimpleNamespace(
        type=4,
        max_work_group_size=16,
        max_work_item_sizes=(16, 4, 1),
    )
    asym_small_dev = SimpleNamespace(
        type=4,
        max_work_group_size=32,
        max_work_item_sizes=(8, 8, 1),
    )

    inners = (1, 4, 6, 8, 15, 64, 512)
    outers = (1, 8, 10000)

    # CPU and None always pack (1, 1)
    for out_e in outers:
        for in_e in inners:
            assert _choose_wg_tile(cpu_dev, out_e, in_e) == (1, 1)
            assert _choose_wg_tile(None, out_e, in_e) == (1, 1)

    # NVIDIA-like (32-wide, max 1024) & AMD-like (64-wide, max 256): target=64
    expected_large_outer = {
        1: (1, 64),
        4: (4, 16),
        6: (8, 8),
        8: (8, 8),
        15: (16, 4),
        64: (64, 1),
        512: (64, 1),
    }
    expected_outer_8 = {
        1: (1, 8),
        4: (4, 8),
        6: (8, 8),
        8: (8, 8),
        15: (16, 4),
        64: (64, 1),
        512: (64, 1),
    }
    expected_outer_1 = {
        1: (1, 1),
        4: (4, 1),
        6: (8, 1),
        8: (8, 1),
        15: (16, 1),
        64: (64, 1),
        512: (64, 1),
    }
    for dev in (nvidia_dev, amd_dev):
        for in_e in inners:
            assert _choose_wg_tile(dev, 10000, in_e) == expected_large_outer[in_e]
            assert _choose_wg_tile(dev, 8, in_e) == expected_outer_8[in_e]
            assert _choose_wg_tile(dev, 1, in_e) == expected_outer_1[in_e]

    # Custom target_wg=128 on NVIDIA-like
    assert _choose_wg_tile(nvidia_dev, 10000, 6, target_wg=128) == (8, 16)
    assert _choose_wg_tile(nvidia_dev, 10000, 1, target_wg=128) == (1, 128)
    assert _choose_wg_tile(nvidia_dev, 10000, 512, target_wg=128) == (128, 1)

    # Small-WG devices must respect both max_work_group_size and max_work_item_sizes
    for dev in (small_wg_dev, asym_small_dev):
        max_l0, max_l1 = dev.max_work_item_sizes[0], dev.max_work_item_sizes[1]
        for out_e in outers:
            for in_e in inners:
                in_wg, out_wg = _choose_wg_tile(dev, out_e, in_e)
                assert in_wg >= 1 and out_wg >= 1
                assert in_wg & (in_wg - 1) == 0
                assert out_wg & (out_wg - 1) == 0
                assert in_wg * out_wg <= dev.max_work_group_size
                assert in_wg <= max_l0
                if in_wg == 1:
                    assert out_wg <= max_l0
                else:
                    assert out_wg <= max_l1

    assert _choose_wg_tile(small_wg_dev, 10000, 1) == (1, 16)
    assert _choose_wg_tile(small_wg_dev, 10000, 4) == (4, 4)
    assert _choose_wg_tile(small_wg_dev, 10000, 2) == (2, 4)
    assert _choose_wg_tile(small_wg_dev, 10000, 64) == (16, 1)
    assert _choose_wg_tile(asym_small_dev, 10000, 64) == (8, 4)

    # prefer_inner=False packs outer onto l.0 first
    assert _choose_wg_tile(nvidia_dev, 10000, 6, prefer_inner=False) == (1, 64)
    assert _choose_wg_tile(nvidia_dev, 4, 64, prefer_inner=False) == (16, 4)
    assert _choose_wg_tile(nvidia_dev, 1, 64, prefer_inner=False) == (64, 1)
    assert _choose_wg_tile(nvidia_dev, 1, 1, prefer_inner=False) == (1, 1)

    # Empty / unknown extents
    assert _choose_wg_tile(nvidia_dev, 0, 6) == (1, 1)
    assert _choose_wg_tile(nvidia_dev, 100, 0) == (1, 1)
    assert _choose_wg_tile(nvidia_dev, None, 6) == (8, 8)
    assert _choose_wg_tile(nvidia_dev, 10000, None) == (64, 1)

    # _shrink_tile monotonically shrinks secondary axis first down to (1, 1)
    seq = []
    cur: tuple[int, int] | None = (8, 8)
    while cur is not None:
        seq.append(cur)
        cur = _shrink_tile(cur, prefer_inner=True)
    assert seq == [(8, 8), (8, 4), (8, 2), (8, 1), (4, 1), (2, 1), (1, 1)]


def test_eager_soundness_rejection_on_dependent_2d_loops() -> None:
    # Inner loop-carried dependence rejected immediately at schedule construction time
    # (uses target="c" so isl soundness checks run even without pyopencl installed)
    for kwargs in (
        {"device": "auto"},
        {"device": "cpu"},
        {"local_size": (4, 8)},
        {"local_size": (8, 1)},
        {"local_size": 1},
    ):
        with pytest.raises(IllegalCast):
            Schedule(dep_inner_2d, target="c").parallel_for(
                (dep_inner_2d.i, dep_inner_2d.j), **kwargs
            )

    # Outer loop-carried dependence rejected immediately
    with pytest.raises(IllegalCast):
        Schedule(dep_outer_2d, target="c").parallel_for(
            (dep_outer_2d.i, dep_outer_2d.j), device="auto"
        )

    # Diagonal loop-carried dependence rejected immediately
    with pytest.raises(IllegalCast):
        Schedule(dep_diag_2d, target="c").parallel_for(
            (dep_diag_2d.i, dep_diag_2d.j), device="auto"
        )


def test_parallel_for_2d_concrete_cpu_clamping_and_validation() -> None:
    base = Schedule(mat_affine, target="c")

    # CPU string / CL_DEVICE_TYPE_CPU -> concrete on_groups(outer), no _workgroup_plan
    s_cpu_str = base.parallel_for((mat_affine.i, mat_affine.j), device="cpu")
    assert s_cpu_str._workgroup_plan is None
    assert "on_groups" in repr(s_cpu_str)
    assert "on_items" not in repr(s_cpu_str)

    cpu_dev = SimpleNamespace(type=2, max_work_group_size=4096)
    s_cpu_dev = base.parallel_for((mat_affine.i, mat_affine.j), device=cpu_dev)
    assert s_cpu_dev._workgroup_plan is None
    assert "on_groups" in repr(s_cpu_dev) and "on_items" not in repr(s_cpu_dev)

    # Concrete local_size=(outer_wg, inner_wg) builds 2D schedule directly
    s_concrete = base.parallel_for((mat_affine.i, mat_affine.j), local_size=(4, 8))
    assert s_concrete._workgroup_plan is None
    assert s_concrete.tags["j_inner"] == "l.0"
    assert s_concrete.tags["i_inner"] == "l.1"
    assert s_concrete.tags["j_outer"] == "g.0"
    assert s_concrete.tags["i_outer"] == "g.1"
    assert _static_local_wg_size(s_concrete.kernel) == 32

    # prefer_inner=False maps outer -> l.0/g.0 and inner -> l.1/g.1
    s_outer_first = base.parallel_for(
        (mat_affine.i, mat_affine.j), local_size=(4, 8), prefer_inner=False
    )
    assert s_outer_first.tags["i_inner"] == "l.0"
    assert s_outer_first.tags["j_inner"] == "l.1"
    assert s_outer_first.tags["i_outer"] == "g.0"
    assert s_outer_first.tags["j_outer"] == "g.1"

    # Clamping concrete local_size to small GPU limits (shrinks outer first)
    small_gpu = SimpleNamespace(
        type=4, max_work_group_size=32, max_work_item_sizes=(16, 8, 1)
    )
    s_clamped = base.parallel_for(
        (mat_affine.i, mat_affine.j), device=small_gpu, local_size=(16, 16)
    )
    assert _static_local_wg_size(s_clamped.kernel) == 32

    # Adaptive plan survives specialize on host target
    s_c_auto = Schedule(poly_mat_affine, target="c").parallel_for(
        (poly_mat_affine.i, poly_mat_affine.j), device="auto"
    )
    assert s_c_auto._workgroup_plan is not None
    s_spec = s_c_auto.specialize(T=np.float64, scale_by_two=True)
    assert s_spec._workgroup_plan is not None

    # Argument validation errors
    with pytest.raises(ValueError, match="two distinct loops"):
        base.parallel_for((mat_affine.i, mat_affine.i), device="auto")
    with pytest.raises(ValueError, match="at least one loop"):
        base.parallel_for((), device="auto")
    with pytest.raises(ValueError, match="1 or 2 loops"):
        base.parallel_for((mat_affine.i, mat_affine.j, mat_affine.i), device="auto")
    with pytest.raises(ValueError, match="fallback"):
        base.parallel_for((mat_affine.i, mat_affine.j), fallback="invalid")
    with pytest.raises(ValueError, match="device string"):
        base.parallel_for((mat_affine.i, mat_affine.j), device="tpu")
    with pytest.raises(ValueError, match="local_size must be"):
        base.parallel_for((mat_affine.i, mat_affine.j), local_size=64)


# }}}


# {{{ OpenCL PoCL end-to-end tests


@pytest.fixture(scope="module")
def cl_ctx():
    cl = pytest.importorskip("pyopencl")
    return cl.create_some_context(interactive=False)


def test_opencl_2d_monomorphic_adaptive_forced_gpu_and_auto(cl_ctx) -> None:
    import pyopencl as cl
    import pyopencl.array as cla

    q = cl.CommandQueue(cl_ctx)
    fake_gpu = SimpleNamespace(
        type=4,
        max_work_group_size=256,
        max_work_item_sizes=(256, 256, 64),
        preferred_work_group_size_multiple=64,
    )

    # 1. Forced GPU device mode via AdaptiveCompiled (compiled.launch + __call__)
    sched_gpu = Schedule(mat_affine, target="opencl").parallel_for(
        (mat_affine.i, mat_affine.j), device=fake_gpu
    )
    compiled_gpu = sched_gpu.compiled(cl_ctx)
    assert isinstance(compiled_gpu, AdaptiveCompiled)

    expected_tiles = {
        1: (1, 16),  # outer=13 -> next_pow2(13)=16
        4: (4, 16),
        6: (8, 8),
        15: (16, 4),
        64: (64, 1),
    }
    m = 13
    for n, expected_tile in expected_tiles.items():
        xh = np.linspace(-2.0, 3.0, m * n, dtype=np.float64).reshape(m, n)
        bh = np.arange(m, dtype=np.float64) * 0.25
        x_d = cla.to_device(q, xh)
        b_d = cla.to_device(q, bh)
        y_d = cla.zeros(q, (m, n), np.float64)

        ev = compiled_gpu.launch(q, x_d, b_d, y_d, 2.5)
        assert isinstance(ev, cl.Event)
        assert compiled_gpu.last_event is ev
        assert ev in y_d.events
        ev.wait()
        np.testing.assert_allclose(y_d.get(), 2.5 * xh + bh[:, None], rtol=1e-12)
        assert expected_tile in compiled_gpu._variants

        # Also verify __call__ and Schedule.launch on the same shapes
        y2_d = cla.zeros(q, (m, n), np.float64)
        out = compiled_gpu(queue=q, x=x_d, b=b_d, y=y2_d, a=-1.5)
        assert out["y"] is y2_d
        compiled_gpu.last_event.wait()
        np.testing.assert_allclose(
            y2_d.get(), -1.5 * xh + bh[:, None], rtol=1e-12, atol=1e-14
        )

        y3_d = cla.zeros(q, (m, n), np.float64)
        ev3 = sched_gpu.launch(q, x=x_d, b=b_d, y=y3_d, a=3.0)
        assert isinstance(ev3, cl.Event)
        ev3.wait()
        np.testing.assert_allclose(
            y3_d.get(), 3.0 * xh + bh[:, None], rtol=1e-12, atol=1e-14
        )

    # 2. device="auto" on PoCL CPU -> packs (1, 1) cleanly and gives exact results
    sched_auto = Schedule(mat_affine, target="opencl").parallel_for(
        (mat_affine.i, mat_affine.j), device="auto"
    )
    compiled_auto = sched_auto.compiled(cl_ctx)
    assert isinstance(compiled_auto, AdaptiveCompiled)
    for n in (1, 4, 6, 15, 64):
        xh = np.arange(11 * n, dtype=np.float64).reshape(11, n)
        bh = np.ones(11, dtype=np.float64)
        y_d = cla.zeros(q, (11, n), np.float64)
        ev = compiled_auto.launch(
            q, cla.to_device(q, xh), cla.to_device(q, bh), y_d, 4.0
        )
        ev.wait()
        np.testing.assert_allclose(y_d.get(), 4.0 * xh + 1.0, rtol=1e-12)
    assert list(compiled_auto._variants.keys()) == [(1, 1)]

    # 3. Concrete 2D local_size=(4, 8) runs directly via Compiled
    sched_fixed = Schedule(mat_affine, target="opencl").parallel_for(
        (mat_affine.i, mat_affine.j), local_size=(4, 8)
    )
    compiled_fixed = sched_fixed.compiled(cl_ctx)
    assert isinstance(compiled_fixed, Compiled)
    for n in (1, 6, 15, 64):
        xh = np.arange(17 * n, dtype=np.float64).reshape(17, n)
        bh = np.arange(17, dtype=np.float64)
        y_d = cla.zeros(q, (17, n), np.float64)
        ev = sched_fixed.launch(q, cla.to_device(q, xh), cla.to_device(q, bh), y_d, 0.5)
        ev.wait()
        np.testing.assert_allclose(y_d.get(), 0.5 * xh + bh[:, None], rtol=1e-12)


def test_opencl_2d_polymorphic_and_fused_program_adaptive(cl_ctx) -> None:
    import pyopencl as cl
    import pyopencl.array as cla

    q = cl.CommandQueue(cl_ctx)
    fake_gpu = SimpleNamespace(
        type=4,
        max_work_group_size=256,
        max_work_item_sizes=(256, 256, 64),
        preferred_work_group_size_multiple=32,
    )

    # Polymorphic DType + Const with forced GPU tile mode AND device="auto"
    # Also verify retarget("opencl") preserves _WorkgroupPlan
    s_retargeted = (
        Schedule(poly_mat_affine, target="c")
        .parallel_for((poly_mat_affine.i, poly_mat_affine.j), device="auto")
        .retarget("opencl")
    )
    assert s_retargeted._workgroup_plan is not None
    assert s_retargeted.buildable == (True, "")

    for dev in (fake_gpu, "auto"):
        poly_sched = Schedule(poly_mat_affine, target="opencl").parallel_for(
            (poly_mat_affine.i, poly_mat_affine.j), device=dev
        )
        poly_compiled = poly_sched.compiled(cl_ctx)
        assert isinstance(poly_compiled, PolymorphicCompiled)

        for n in (1, 4, 6, 15, 64):
            # float32, scale_by_two=False via compiled.launch
            x32 = np.arange(9 * n, dtype=np.float32).reshape(9, n) * 0.1
            y32_d = cla.zeros(q, (9, n), np.float32)
            ev1 = poly_compiled.launch(
                q, cla.to_device(q, x32), y32_d, 3.0, scale_by_two=False
            )
            assert isinstance(ev1, cl.Event)
            assert poly_compiled.last_event is ev1
            ev1.wait()
            np.testing.assert_allclose(y32_d.get(), 3.0 * x32 + 1.0, rtol=1e-5)

            # complex128, scale_by_two=True via Schedule.launch
            xc = (np.arange(7 * n, dtype=np.float64) + 1j).reshape(7, n)
            yc_d = cla.zeros(q, (7, n), np.complex128)
            a_c = 1.5 - 0.5j
            ev2 = poly_sched.launch(
                q, cla.to_device(q, xc), yc_d, a_c, scale_by_two=True
            )
            assert isinstance(ev2, cl.Event)
            ev2.wait()
            np.testing.assert_allclose(yc_d.get(), 2.0 * a_c * xc + 1.0, rtol=1e-12)

    # Fused 2-call 2D program (sibling-call fusion down to j + 2D adaptive parallel_for)
    fused = (
        Schedule(fused_2d_prog, target="opencl")
        .fuse(fused_2d_prog.fused_stage_a.j, fused_2d_prog.fused_stage_b.j)
        .parallel_for(
            (fused_2d_prog.fused_stage_a.i, fused_2d_prog.fused_stage_a.j),
            device=fake_gpu,
        )
    )
    assert fused.buildable == (True, "")
    for n in (1, 6, 15, 64):
        xh = np.linspace(-1.0, 2.0, 13 * n, dtype=np.float64).reshape(13, n)
        y_d = cla.zeros(q, (13, n), np.float64)
        ev = fused.launch(q, x=cla.to_device(q, xh), y=y_d)
        ev.wait()
        expected = (2.0 * xh + 1.0) ** 2
        np.testing.assert_allclose(y_d.get(), expected, rtol=1e-12)


def test_opencl_2d_resplit_schedule_for_wg(cl_ctx, monkeypatch) -> None:
    import pyopencl as cl
    import pyopencl.array as cla

    import loopty.backends.compiled as compiled_mod

    q = cl.CommandQueue(cl_ctx)
    s_8x8 = Schedule(mat_affine, target="opencl").parallel_for(
        (mat_affine.i, mat_affine.j), local_size=(8, 8)
    )
    assert _static_local_wg_size(s_8x8.kernel) == 64

    xh = np.arange(15 * 12, dtype=np.float64).reshape(15, 12)
    bh = np.arange(15, dtype=np.float64)
    x_d = cla.to_device(q, xh)
    b_d = cla.to_device(q, bh)
    y_d = cla.zeros(q, (15, 12), np.float64)

    try:
        for mock_max_wg, expected_static in ((32, 32), (8, 8), (4, 4), (1, 1)):
            compiled_mod._context_bucket(cl_ctx).clear()
            monkeypatch.setattr(
                compiled_mod,
                "_query_kernel_max_wg",
                lambda _info, _dev, m=mock_max_wg: m,
            )
            c = s_8x8.compiled(q)
            assert _static_local_wg_size(c._kernel) == expected_static
            y_d.fill(0)
            ev = c.launch(q, x_d, b_d, y_d, 2.0)
            ev.wait()
            np.testing.assert_allclose(y_d.get(), 2.0 * xh + bh[:, None], rtol=1e-12)
    finally:
        compiled_mod._context_bucket(cl_ctx).clear()


def test_opencl_runtime_fallback_on_invalid_wg_size_and_caching(
    cl_ctx, monkeypatch
) -> None:
    import pyopencl as cl
    import pyopencl.array as cla

    q = cl.CommandQueue(cl_ctx)
    fake_gpu = SimpleNamespace(
        type=4,
        max_work_group_size=256,
        max_work_item_sizes=(256, 256, 64),
        preferred_work_group_size_multiple=64,
    )

    sched = Schedule(mat_affine, target="opencl").parallel_for(
        (mat_affine.i, mat_affine.j), device=fake_gpu, fallback="shrink"
    )
    compiled = sched.compiled(cl_ctx)
    assert isinstance(compiled, AdaptiveCompiled)

    # Intercept Compiled._invoke to fail with CL_INVALID_WORK_GROUP_SIZE for
    # any compiled variant whose static local WG product exceeds 8.
    orig_invoke = Compiled._invoke
    attempts: list[int] = []

    def flaky_invoke(self_c: Compiled, *args: Any, **kwargs: Any) -> Any:
        wg = _static_local_wg_size(self_c._kernel) or 1
        attempts.append(wg)
        if wg > 8:
            raise cl.LogicError(
                "clEnqueueNDRangeKernel failed: INVALID_WORK_GROUP_SIZE"
            )
        return orig_invoke(self_c, *args, **kwargs)

    monkeypatch.setattr(Compiled, "_invoke", flaky_invoke)

    m, n = 32, 6  # _choose_wg_tile -> (8, 8) (product 64)
    xh = np.arange(m * n, dtype=np.float64).reshape(m, n)
    bh = np.linspace(0.0, 1.0, m, dtype=np.float64)
    x_d = cla.to_device(q, xh)
    b_d = cla.to_device(q, bh)
    y_d = cla.zeros(q, (m, n), np.float64)

    # First launch shrinks (8,8)=64 -> (8,4)=32 -> (8,2)=16 -> (8,1)=8 and succeeds!
    ev1 = compiled.launch(q, x_d, b_d, y_d, 3.0)
    ev1.wait()
    np.testing.assert_allclose(y_d.get(), 3.0 * xh + bh[:, None], rtol=1e-12)
    assert attempts == [64, 32, 16, 8]
    assert compiled._fallback_map[(8, 8)] == (8, 1)

    # Second launch goes directly to cached (8, 1) without hitting LogicError again!
    attempts.clear()
    y_d.fill(0)
    ev2 = compiled.launch(q, x_d, b_d, y_d, 5.0)
    ev2.wait()
    np.testing.assert_allclose(y_d.get(), 5.0 * xh + bh[:, None], rtol=1e-12)
    assert attempts == [8]

    # Now fail ALL local WG > 1 with OUT_OF_RESOURCES -> shrinks all the way to (1, 1)!
    def fail_all_local(self_c: Compiled, *args: Any, **kwargs: Any) -> Any:
        wg = _static_local_wg_size(self_c._kernel) or 1
        attempts.append(wg)
        if wg > 1:
            raise cl.RuntimeError(
                "clEnqueueNDRangeKernel failed: OUT_OF_RESOURCES"
            )
        return orig_invoke(self_c, *args, **kwargs)

    monkeypatch.setattr(Compiled, "_invoke", fail_all_local)
    compiled2 = sched.compiled(cl_ctx)
    attempts.clear()
    ev3 = compiled2.launch(q, x_d, b_d, y_d, 7.0)
    ev3.wait()
    np.testing.assert_allclose(y_d.get(), 7.0 * xh + bh[:, None], rtol=1e-12)
    assert attempts[-1] == 1
    assert compiled2._fallback_map[(8, 8)] == (1, 1)

    # Subsequent launch hits cached (1, 1) immediately
    attempts.clear()
    ev4 = compiled2.launch(q, x_d, b_d, y_d, 9.0)
    ev4.wait()
    np.testing.assert_allclose(y_d.get(), 9.0 * xh + bh[:, None], rtol=1e-12)
    assert attempts == [1]

    # fallback="error" re-raises immediately without shrinking
    sched_err = Schedule(mat_affine, target="opencl").parallel_for(
        (mat_affine.i, mat_affine.j), device=fake_gpu, fallback="error"
    )
    compiled_err = sched_err.compiled(cl_ctx)
    attempts.clear()
    with pytest.raises(cl.RuntimeError, match="OUT_OF_RESOURCES"):
        compiled_err.launch(q, x_d, b_d, y_d, 1.0)
    assert attempts == [64]


def test_opencl_adaptive_checking_once_and_concurrent_threads(cl_ctx) -> None:
    import pyopencl as cl
    import pyopencl.array as cla

    q = cl.CommandQueue(cl_ctx)
    fake_gpu = SimpleNamespace(
        type=4,
        max_work_group_size=256,
        max_work_item_sizes=(256, 256, 64),
    )
    sched = Schedule(gather_2d, target="opencl").parallel_for(
        (gather_2d.i, gather_2d.j), device=fake_gpu
    )
    compiled = sched.compiled(cl_ctx).checking_once("idx")
    assert isinstance(compiled, AdaptiveCompiled)
    assert any("first use of this buffer" in line for line in compiled.contract)
    assert "once per buffer" in repr(compiled)

    k, m = 10, 12
    idx_h = np.array([i % k for i in range(m)], dtype=np.int32)
    idx_d = cla.to_device(q, idx_h)

    # Run across multiple inner widths sharing the same compiled & idx_d buffer
    for n in (1, 6, 15):
        table_h = np.arange(k * n, dtype=np.float64).reshape(k, n)
        table_d = cla.to_device(q, table_h)
        out_d = cla.zeros(q, (m, n), np.float64)
        ev = compiled.launch(q, table_d, idx_d, out_d)
        ev.wait()
        np.testing.assert_allclose(out_d.get(), table_h[idx_h])

    # Concurrent threads launching different inner extents on the same AdaptiveCompiled
    def worker(tid: int) -> None:
        tq = cl.CommandQueue(cl_ctx)
        n = (1, 4, 6, 15)[tid % 4]
        table_h = (np.arange(k * n, dtype=np.float64) + tid).reshape(k, n)
        table_d = cla.to_device(tq, table_h)
        out_d = cla.zeros(tq, (m, n), np.float64)
        ev = compiled.launch(tq, table_d, idx_d, out_d)
        assert compiled.last_event is ev
        ev.wait()
        np.testing.assert_allclose(out_d.get(queue=tq), table_h[idx_h])

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(worker, tid) for tid in range(4)]
        for fut in futs:
            fut.result()


# }}}
