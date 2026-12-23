"""Tests for 0.8.0 OpenCL ergonomics: caches, queues, strides, and LaunchPlan."""

from __future__ import annotations

import gc
from types import SimpleNamespace

import numpy as np
import pytest
from lanky.ledger import Status
from lanky.prelude import Real

from loopty import (
    Arr,
    Const,
    Distinct,
    DType,
    Fin,
    IllegalCast,
    Schedule,
    kernel,
    program,
    reduce_sum,
)
from loopty.pipeline.launches import launch_plan

T = DType("T", default=Real, kind="inexact")


@kernel
def scale_1d(
    x: Arr[Fin[n], T],  # noqa: F821
    y: Arr[Fin[n], T],  # noqa: F821
    a: T,
    *,
    accumulate: Const[bool] = False,
):
    for i in y.dom:
        if accumulate:
            y[i] += a * x[i]
        else:
            y[i] = a * x[i]


@kernel
def scale_2d(
    x: Arr[Fin[m], Fin[n], Real],  # noqa: F821
    y: Arr[Fin[m], Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        for j in y.dom[i]:
            y[i, j] = 2.0 * x[i, j] + 1.0


@kernel
def gather_1d(
    x: Arr[Fin[m], Real],  # noqa: F821
    idx: Arr[Fin[n], Fin[m]],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = x[idx[i]]


@kernel
def scatter_distinct_1d(
    x: Arr[Fin[n], Real],  # noqa: F821
    idx: Arr[Fin[n], Distinct[Fin[m]]],  # noqa: F821
    y: Arr[Fin[m], Real],  # noqa: F821
):
    for i in x.dom:
        y[idx[i]] = x[i]


# Multi-phase OpenCL pipeline with distinct grids & intermediate Arr.zeros buffer
@kernel
def mp_box_reduce(
    x: Arr[Fin[nb], Fin[m], T],  # noqa: F821
    tmp: Arr[Fin[nb], T],  # noqa: F821
):
    for b in tmp.dom:
        tmp[b] = reduce_sum(x[b, j] for j in x.dom[b])


@kernel
def mp_target_eval(
    tmp: Arr[Fin[nb], T],  # noqa: F821
    tgt_box: Arr[Fin[nt], Fin[nb]],  # noqa: F821
    out: Arr[Fin[nt], T],  # noqa: F821
    *,
    scale_by_two: Const[bool] = False,
):
    for t in out.dom:
        if scale_by_two:
            out[t] = 2.0 * tmp[tgt_box[t]]
        else:
            out[t] = tmp[tgt_box[t]]


@program
def mp_pipeline(x, tgt_box, out, *, scale_by_two: Const[bool] = False):
    tmp = Arr.zeros((x.dom.size,), dtype=T)
    mp_box_reduce(x, tmp)
    mp_target_eval(tmp, tgt_box, out, scale_by_two=scale_by_two)


# Scatter-add intermediates: 1D (multi-phase) and 2D (single-kernel)
@kernel
def scatter_add_1d(
    idx: Arr[Fin[m], Fin[n]],  # noqa: F821
    val: Arr[Fin[m], Real],  # noqa: F821
    tmp: Arr[Fin[n], Real],  # noqa: F821
):
    for k in idx.dom:
        tmp[idx[k]] += val[k]


@kernel
def double_1d(
    tmp: Arr[Fin[n], Real],  # noqa: F821
    out: Arr[Fin[n], Real],  # noqa: F821
):
    for i in out.dom:
        out[i] = 2.0 * tmp[i]


@program
def scatter_add_prog_1d(idx, val, out):
    tmp = Arr.zeros_like(out)
    scatter_add_1d(idx, val, tmp)
    double_1d(tmp, out)


@kernel
def scatter_add_2d(
    idx: Arr[Fin[nb], Fin[m], Fin[n]],  # noqa: F821
    val: Arr[Fin[nb], Fin[m], Real],  # noqa: F821
    tmp: Arr[Fin[nb], Fin[n], Real],  # noqa: F821
):
    for b in val.dom:
        for k in val.dom[b]:
            tmp[b, idx[b, k]] += val[b, k]


@kernel
def double_2d(
    tmp: Arr[Fin[nb], Fin[n], Real],  # noqa: F821
    out: Arr[Fin[nb], Fin[n], Real],  # noqa: F821
):
    for b in out.dom:
        for j in out.dom[b]:
            out[b, j] = 2.0 * tmp[b, j]


@program
def scatter_add_prog_2d(idx, val, out):
    tmp = Arr.zeros_like(out)
    scatter_add_2d(idx, val, tmp)
    double_2d(tmp, out)


@kernel
def sequential_dep(
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        if i > 0:
            y[i] = y[i - 1] + x[i]


@program
def mp_illegal_phase(x, z):
    tmp = Arr.zeros((x.dom.size,), dtype=T)
    mp_box_reduce(x, tmp)
    sequential_dep(tmp, z)


# {{{ Host-only / device-mock tests (always run even without pyopencl)


def test_parallel_for_cpu_gpu_and_clamping() -> None:
    sched = Schedule(scale_2d, target="c")

    # CPU device -> on_groups only
    cpu_dev = SimpleNamespace(type=2, max_work_group_size=4096)
    s_cpu = sched.parallel_for(scale_2d.i, device=cpu_dev)
    assert "on_groups" in repr(s_cpu)
    assert "on_items" not in repr(s_cpu)

    # local_size=1 -> on_groups even on GPU
    gpu_dev = SimpleNamespace(type=4, max_work_group_size=256)
    s_one = sched.parallel_for(scale_2d.i, device=gpu_dev, local_size=1)
    assert "on_groups" in repr(s_one)
    assert "on_items" not in repr(s_one)

    # GPU default -> split(64) + on_groups + on_items
    s_gpu = sched.parallel_for(scale_2d.i, device=gpu_dev)
    assert "split" in repr(s_gpu) and "64" in repr(s_gpu)
    assert "on_groups" in repr(s_gpu) and "on_items" in repr(s_gpu)

    # GPU clamping: local_size=512 on max_work_group_size=192 -> clamped to 128
    small_gpu = SimpleNamespace(type=4, max_work_group_size=192)
    s_clamped = sched.parallel_for(scale_2d.i, device=small_gpu, local_size=512)
    assert "128" in repr(s_clamped)

    # CommandQueue / Context duck-typing
    q_like = SimpleNamespace(device=gpu_dev)
    s_q = sched.parallel_for(scale_2d.i, device=q_like)
    assert "on_items" in repr(s_q)


def test_scatter_add_2d_intermediate_single_kernel_opencl_schedule() -> None:
    # Verifies flow.access_relation per-axis affine precision and
    # _move_visible_zeros fix for 2D scatter-add intermediates.
    s = Schedule(scatter_add_prog_2d, target="opencl")
    s1 = s.fuse(scatter_add_prog_2d.scatter_add_2d.b, scatter_add_prog_2d.double_2d.b)
    s2 = s1.split(scatter_add_prog_2d.scatter_add_2d.b, 4)
    s3 = s2.on_groups(scatter_add_prog_2d.scatter_add_2d.b.outer).on_items(
        scatter_add_prog_2d.scatter_add_2d.b.inner
    )
    assert s3.buildable == (True, "")
    assert all(f.status is not Status.REFUTED for f in s3.facts())


# }}}


# {{{ OpenCL tests (run on PoCL)


@pytest.fixture(scope="module")
def cl_ctx():
    cl = pytest.importorskip("pyopencl")
    return cl.create_some_context(interactive=False)


def test_context_scoped_compiled_cache_multi_queue_and_weakref(cl_ctx) -> None:
    import pyopencl as cl
    import pyopencl.array as cla

    from loopty.backends.compiled import _CONTEXT_CACHE
    from loopty.backends.device_contract import _Kernels

    spec = scale_1d.specialize(T=np.float64, accumulate=False)
    sched = Schedule(spec, target="opencl").on_groups(spec.i)

    q1 = cl.CommandQueue(cl_ctx)
    q2 = cl.CommandQueue(cl_ctx)

    # Compile with Context AND with CommandQueues -> share the exact same _CompiledCore!
    c_ctx = sched.compiled(cl_ctx)
    c_q1 = sched.compiled(q1)
    c_q2 = sched.compiled(q2)
    assert c_ctx._core is c_q1._core is c_q2._core
    assert c_ctx.queue is None
    assert c_ctx.context is cl_ctx

    x_d = cla.to_device(q1, np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64))
    y_d = cla.zeros(q1, 4, np.float64)

    # Context-compiled call infers queue from first device array
    c_ctx(x=x_d, y=y_d, a=3.0)
    np.testing.assert_allclose(y_d.get(), [3.0, 6.0, 9.0, 12.0])

    # Explicit per-call queue= override on another queue in the same context
    y2_d = cla.zeros(q2, 4, np.float64)
    c_q1(queue=q2, x=x_d, y=y2_d, a=5.0)
    np.testing.assert_allclose(y2_d.get(queue=q2), [5.0, 10.0, 15.0, 20.0])
    # Contract's bound queue and wait_for were NOT mutated
    assert c_q1._contract.queue is q1
    assert c_q1._contract.wait_for is None

    # Queue from another context is refused
    other_ctx = cl.create_some_context(interactive=False)
    other_q = cl.CommandQueue(other_ctx)
    with pytest.raises(TypeError, match="another OpenCL context"):
        c_ctx(queue=other_q, x=x_d, y=y_d, a=1.0)

    # Weak context cache releases temporary contexts on GC
    def _make_tmp_ctx_ref():
        tmp_ctx = cl.create_some_context(interactive=False)
        tmp_compiled = sched.compiled(tmp_ctx)
        _Kernels(tmp_ctx).most_hits()
        assert tmp_ctx in _CONTEXT_CACHE
        assert tmp_ctx in _Kernels._made
        del tmp_compiled
        return __import__("weakref").ref(tmp_ctx)

    ctx_ref = _make_tmp_ctx_ref()
    gc.collect()
    assert ctx_ref() is None


def test_out_of_order_queue_event_chaining(cl_ctx) -> None:
    import pyopencl as cl
    import pyopencl.array as cla

    ooo_q = cl.CommandQueue(
        cl_ctx,
        properties=cl.command_queue_properties.OUT_OF_ORDER_EXEC_MODE_ENABLE,
    )
    sched = Schedule(scale_1d, target="opencl").on_groups(scale_1d.i)
    call = sched.compiled(cl_ctx)

    n = 128
    host_x = np.linspace(1.0, 10.0, n, dtype=np.float64)
    x_d = cla.to_device(ooo_q, host_x)
    y_d = cla.zeros(ooo_q, n, np.float64)
    z_d = cla.zeros(ooo_q, n, np.float64)

    # Chain two calls via wait_for and last_event on an out-of-order queue
    call(queue=ooo_q, wait_for=[*x_d.events, *y_d.events], x=x_d, y=y_d, a=2.0)
    ev1 = call.last_event
    assert ev1 is not None
    call(queue=ooo_q, wait_for=[ev1, *z_d.events], x=y_d, y=z_d, a=3.0)
    ev2 = call.last_event
    assert ev2 is not None
    ev2.wait()
    np.testing.assert_allclose(z_d.get(queue=ooo_q), 6.0 * host_x, rtol=1e-12)


def test_checking_once_slice_identity_avoids_redundant_reductions(cl_ctx) -> None:
    import pyopencl as cl
    import pyopencl.array as cla

    q = cl.CommandQueue(cl_ctx)
    sched = Schedule(gather_1d, target="opencl").on_groups(gather_1d.i)
    call = sched.compiled(q).checking_once("idx")

    x_d = cla.to_device(q, np.arange(10, dtype=np.float64))
    idx_buf = cla.to_device(q, np.array([0, 2, 4, 6, 8, 1, 3, 5], dtype=np.int32))
    y_d = cla.zeros(q, 4, np.float64)

    # Repeated zero-copy slices idx_buf[:4] create new pyopencl.Array wrappers
    # every call, yet must check idx ONLY ONCE.
    for _ in range(5):
        call(x=x_d, idx=idx_buf[:4], y=y_d)
    assert call._contract.runs["idx"] == 1
    np.testing.assert_allclose(y_d.get(), [0.0, 2.0, 4.0, 6.0])

    # Different offset slice triggers a fresh check
    call(x=x_d, idx=idx_buf[1:5], y=y_d)
    assert call._contract.runs["idx"] == 2
    np.testing.assert_allclose(y_d.get(), [2.0, 4.0, 6.0, 8.0])

    # Different length slice triggers a fresh check
    y3_d = cla.zeros(q, 3, np.float64)
    call(x=x_d, idx=idx_buf[:3], y=y3_d)
    assert call._contract.runs["idx"] == 3


def test_polymorphic_opencl_dispatch_and_readonly_int_promotion(cl_ctx) -> None:
    import pyopencl as cl
    import pyopencl.array as cla

    q = cl.CommandQueue(cl_ctx)
    sched = Schedule(scale_1d, target="opencl").on_groups(scale_1d.i)
    call = sched.compiled(cl_ctx)

    # complex128 with accumulate=True
    xh = (np.arange(8) + 1j * np.arange(8, 16)).astype(np.complex128)
    yh = np.full(8, 2.0 - 1j, dtype=np.complex128)
    x_d = cla.to_device(q, xh)
    y_d = cla.to_device(q, yh)
    call(x=x_d, y=y_d, a=1.5 + 0.5j, accumulate=True)
    np.testing.assert_allclose(y_d.get(), yh + (1.5 + 0.5j) * xh, rtol=1e-12)

    # float32 with accumulate=False
    x32 = cla.to_device(q, np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))
    y32 = cla.zeros(q, 4, np.float32)
    call(x=x32, y=y32, a=2.5, accumulate=False)
    np.testing.assert_allclose(y32.get(), [2.5, 5.0, 7.5, 10.0], rtol=1e-6)

    # Read-only int64 input promoted cleanly on device when output is float64
    xi64 = cla.to_device(q, np.array([1, 2, 3, 4], dtype=np.int64))
    yf64 = cla.zeros(q, 4, np.float64)
    call(x=xi64, y=yf64, a=3.0, accumulate=False)
    np.testing.assert_allclose(yf64.get(), [3.0, 6.0, 9.0, 12.0])

    # Written int64 output is NEVER silently copied
    yi64 = cla.zeros(q, 4, np.int64)
    with pytest.raises(TypeError, match="holds int64"):
        call(x=xi64, y=yi64, a=2.0, accumulate=False)


def test_opencl_strided_and_negative_stride_views_and_aliasing(cl_ctx) -> None:
    import pyopencl as cl
    import pyopencl.array as cla

    q = cl.CommandQueue(cl_ctx)
    spec = scale_1d.specialize(T=np.float64, accumulate=False)
    call_1d = Schedule(spec, target="opencl").on_groups(spec.i).compiled(q)

    host_x = np.arange(12, dtype=np.float64)
    buf_x = cla.to_device(q, host_x)
    buf_y = cla.zeros(q, 12, np.float64)

    # Positive stride, reversed, and negative-step slice (reads & in-place writes)
    for sl in (slice(1, None, 2), slice(None, None, -1), slice(10, 1, -2)):
        buf_y.fill(0)
        call_1d(x=buf_x[sl], y=buf_y[sl], a=2.5)
        want = np.zeros(12, dtype=np.float64)
        want[sl] = 2.5 * host_x[sl]
        np.testing.assert_allclose(buf_y.get(), want)

    # Disjoint reversed halves of ONE buffer are allowed!
    shared = cla.to_device(q, np.arange(12, dtype=np.float64))
    call_1d(x=shared[:6][::-1], y=shared[6:][::-1], a=10.0)
    expected_shared = np.arange(12, dtype=np.float64)
    expected_shared[6:][::-1] = 10.0 * expected_shared[:6][::-1]
    np.testing.assert_allclose(shared.get(), expected_shared)

    # Overlapping reversed slices of ONE buffer are refused by true _extent!
    with pytest.raises(ValueError, match="share storage"):
        call_1d(x=shared[:8][::-1], y=shared[4:][::-1], a=2.0)

    # 2D strided & reversed views
    call_2d = (
        Schedule(scale_2d, target="opencl").on_groups(scale_2d.i).compiled(q)
    )
    h2 = np.arange(24, dtype=np.float64).reshape(4, 6)
    x2_d = cla.to_device(q, h2)
    y2_d = cla.zeros(q, (4, 6), np.float64)
    call_2d(x=x2_d[:, ::2], y=y2_d[:, ::2])
    want2 = np.zeros((4, 6), dtype=np.float64)
    want2[:, ::2] = 2.0 * h2[:, ::2] + 1.0
    np.testing.assert_allclose(y2_d.get(), want2)

    y2_d.fill(0)
    call_2d(x=x2_d[::-1, ::-1], y=y2_d[::-1, ::-1])
    np.testing.assert_allclose(y2_d.get(), 2.0 * h2 + 1.0)

    # Checked sorts (Fin[m] and Distinct[Fin[m]]) on reversed / strided views
    call_g = (
        Schedule(gather_1d, target="opencl").on_groups(gather_1d.i).compiled(q)
    )
    vals_d = cla.to_device(
        q, np.array([10.0, 20.0, 30.0, 40.0, 50.0], dtype=np.float64)
    )
    idx_d = cla.to_device(q, np.array([0, 99, 2, 88, 4, 77], dtype=np.int32))
    out_g = cla.zeros(q, 3, np.float64)
    # Valid strided Fin slice: [0, 2, 4] (skips out-of-bounds 99, 88, 77!)
    call_g(x=vals_d, idx=idx_d[::2], y=out_g)
    np.testing.assert_allclose(out_g.get(), [10.0, 30.0, 50.0])
    # Reversed slice with an out-of-bounds entry IS caught!
    with pytest.raises(ValueError, match="not a value of Fin"):
        call_g(x=vals_d, idx=idx_d[1::2][::-1], y=out_g)

    # Distinct[Fin[m]] on reversed view
    call_sc = (
        Schedule(scatter_distinct_1d, target="opencl")
        .on_groups(scatter_distinct_1d.i)
        .compiled(q)
    )
    d_idx = cla.to_device(q, np.array([3, 1, 4, 0, 2], dtype=np.int32))
    d_in = cla.to_device(q, np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64))
    d_out = cla.zeros(q, 5, np.float64)
    call_sc(x=d_in, idx=d_idx[::-1], y=d_out)
    want_sc = np.zeros(5, dtype=np.float64)
    for pos, dst in enumerate([2, 0, 4, 1, 3]):
        want_sc[dst] = pos + 1.0
    np.testing.assert_allclose(d_out.get(), want_sc)

    dup_idx = cla.to_device(q, np.array([1, 2, 1, 0], dtype=np.int32))
    with pytest.raises(ValueError, match="Distinct"):
        call_sc(x=d_in[:4], idx=dup_idx[::-1], y=d_out)

    # Indirectly indexed (loopy shape=None) strided & reversed reads and writes
    vals_rev_src = cla.to_device(q, np.array([50.0, 40.0, 30.0, 20.0, 10.0]))
    out_g2 = cla.zeros(q, 3, np.float64)
    call_g(x=vals_rev_src[::-1], idx=idx_d[::2], y=out_g2)
    np.testing.assert_allclose(out_g2.get(), [10.0, 30.0, 50.0])

    d_out_rev_buf = cla.zeros(q, 5, np.float64)
    call_sc(x=d_in, idx=d_idx, y=d_out_rev_buf[::-1])
    want_rev = np.zeros(5, dtype=np.float64)
    for pos, dst in enumerate([3, 1, 4, 0, 2]):
        want_rev[dst] = pos + 1.0
    np.testing.assert_allclose(d_out_rev_buf.get()[::-1], want_rev)



def test_work_group_size_safeguard_on_opencl(cl_ctx, monkeypatch) -> None:
    import pyopencl as cl
    import pyopencl.array as cla

    import loopty.backends.compiled as compiled_mod

    q = cl.CommandQueue(cl_ctx)
    spec = scale_1d.specialize(T=np.float64, accumulate=False)

    # 1. Explicitly exceed PoCL's max WORK_GROUP_SIZE (4096) with wg=8192
    huge = (
        Schedule(spec, target="opencl")
        .split(spec.i, 8192)
        .on_groups(spec.i.outer)
        .on_items(spec.i.inner)
    )
    call_huge = huge.compiled(q)
    x_d = cla.to_device(q, np.arange(20, dtype=np.float64))
    y_d = cla.zeros(q, 20, np.float64)
    call_huge(x=x_d, y=y_d, a=3.0)
    np.testing.assert_allclose(y_d.get(), 3.0 * np.arange(20, dtype=np.float64))

    # 2. Mock low kernel WORK_GROUP_SIZE=16 for wg=64 -> re-splits cleanly to 16
    compiled_mod._context_bucket(cl_ctx).clear()
    monkeypatch.setattr(compiled_mod, "_query_kernel_max_wg", lambda _info, _dev: 16)
    s64 = (
        Schedule(spec, target="opencl")
        .split(spec.i, 64)
        .on_groups(spec.i.outer)
        .on_items(spec.i.inner)
    )
    call_16 = s64.compiled(q)
    assert compiled_mod._static_local_wg_size(call_16._kernel) == 16
    y_d.fill(0)
    call_16(x=x_d, y=y_d, a=4.0)
    np.testing.assert_allclose(y_d.get(), 4.0 * np.arange(20, dtype=np.float64))

    # 3. Mock WORK_GROUP_SIZE=1 -> falls back cleanly to on_groups
    compiled_mod._context_bucket(cl_ctx).clear()
    monkeypatch.setattr(compiled_mod, "_query_kernel_max_wg", lambda _info, _dev: 1)
    call_1 = s64.compiled(q)
    assert compiled_mod._static_local_wg_size(call_1._kernel) == 1
    y_d.fill(0)
    call_1(x=x_d, y=y_d, a=5.0)
    np.testing.assert_allclose(y_d.get(), 5.0 * np.arange(20, dtype=np.float64))


def test_multiphase_opencl_launch_plan_distinct_grids_and_pooling(cl_ctx) -> None:
    import pyopencl as cl
    import pyopencl.array as cla

    q = cl.CommandQueue(cl_ctx)
    ooo_q = cl.CommandQueue(
        cl_ctx,
        properties=cl.command_queue_properties.OUT_OF_ORDER_EXEC_MODE_ENABLE,
    )

    # Distinct parallel grids: phase 0 over nb boxes, phase 1 over nt targets,
    # connected by an intermediate Arr.zeros((nb,), dtype=T) device buffer!
    base = Schedule(mp_pipeline, target="opencl")
    plan = (
        launch_plan(base, after=mp_pipeline.mp_box_reduce)
        .schedule_phase(0, lambda s: s.on_groups(mp_pipeline.mp_box_reduce.b))
        .schedule_phase(
            1,
            lambda s: s.parallel_for(
                mp_pipeline.mp_target_eval.t, device=cl_ctx.devices[0]
            ),
        )
    )
    assert len(plan.phase_schedules) == 2
    assert len(plan.launches) == 2
    assert all(f.status is not Status.REFUTED for f in plan.facts())

    # Also test schedules= keyword form
    plan_kw = launch_plan(
        base,
        after=mp_pipeline.mp_box_reduce,
        schedules=(
            lambda s: s.on_groups(mp_pipeline.mp_box_reduce.b),
            lambda s: s.on_groups(mp_pipeline.mp_target_eval.t),
        ),
    )
    assert len(plan_kw.phase_schedules) == 2

    # Compile with Context (polymorphic auto-dispatch across float64 & complex128)
    runner = plan.compiled(cl_ctx)
    nb, m, nt = 5, 4, 9
    tgt_box_h = np.array([0, 4, 2, 1, 3, 0, 2, 4, 1], dtype=np.int32)
    tgt_box_d = cla.to_device(q, tgt_box_h)

    # Run 1: float64, scale_by_two=False
    x_f64 = np.arange(nb * m, dtype=np.float64).reshape(nb, m)
    out_f64 = cla.zeros(q, nt, np.float64)
    runner(
        queue=q,
        x=cla.to_device(q, x_f64),
        tgt_box=tgt_box_d,
        out=out_f64,
        scale_by_two=False,
    )
    expected_f64 = x_f64.sum(axis=1)[tgt_box_h]
    np.testing.assert_allclose(out_f64.get(), expected_f64, rtol=1e-12)

    # Run 2: complex128, scale_by_two=True, on out-of-order queue!
    x_c128 = (
        np.arange(nb * m).reshape(nb, m)
        + 1j * np.arange(nb * m, 2 * nb * m).reshape(nb, m)
    ).astype(np.complex128)
    x_c128_d = cla.to_device(ooo_q, x_c128)
    tgt_ooo = cla.to_device(ooo_q, tgt_box_h)
    out_c128 = cla.zeros(ooo_q, nt, np.complex128)
    runner(
        queue=ooo_q,
        wait_for=[*x_c128_d.events, *tgt_ooo.events, *out_c128.events],
        x=x_c128_d,
        tgt_box=tgt_ooo,
        out=out_c128,
        scale_by_two=True,
    )
    assert runner.last_event is not None
    runner.last_event.wait()
    expected_c128 = 2.0 * x_c128.sum(axis=1)[tgt_box_h]
    np.testing.assert_allclose(out_c128.get(queue=ooo_q), expected_c128, rtol=1e-12)

    # Verify independent ISL rejection of an illegal cast inside a phase!
    illegal_base = Schedule(mp_illegal_phase, target="opencl")
    with pytest.raises(IllegalCast):
        launch_plan(illegal_base, after=mp_illegal_phase.mp_box_reduce).schedule_phase(
            1, lambda s: s.on_groups(mp_illegal_phase.sequential_dep.i)
        )


def test_multiphase_opencl_scatter_add_intermediate_zeroing(cl_ctx) -> None:
    import pyopencl as cl
    import pyopencl.array as cla

    q = cl.CommandQueue(cl_ctx)
    # 1D scatter-add intermediate across phases:
    # Phase 0 accumulates into tmp[idx[k]] += val[k], Phase 1 doubles tmp in parallel!
    plan = (
        launch_plan(
            Schedule(scatter_add_prog_1d, target="opencl"),
            after=scatter_add_prog_1d.scatter_add_1d,
        )
        .schedule_phase(1, lambda s: s.on_groups(scatter_add_prog_1d.double_1d.i))
    )
    runner = plan.compiled(q)

    # Run twice with different inputs to verify pooled intermediate tmp is re-zeroed!
    idx_d = cla.to_device(q, np.array([0, 2, 0, 3, 2, 2], dtype=np.int32))
    for scale in (1.0, 5.0):
        val_h = scale * np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64)
        out_d = cla.zeros(q, 4, np.float64)
        runner(idx=idx_d, val=cla.to_device(q, val_h), out=out_d)
        expected = np.zeros(4, dtype=np.float64)
        np.add.at(expected, [0, 2, 0, 3, 2, 2], val_h)
        np.testing.assert_allclose(out_d.get(), 2.0 * expected, rtol=1e-12)

    # 2D scatter-add single-kernel split+on_groups+on_items on OpenCL
    s2d = (
        Schedule(scatter_add_prog_2d, target="opencl")
        .fuse(scatter_add_prog_2d.scatter_add_2d.b, scatter_add_prog_2d.double_2d.b)
        .split(scatter_add_prog_2d.scatter_add_2d.b, 4)
        .on_groups(scatter_add_prog_2d.scatter_add_2d.b.outer)
        .on_items(scatter_add_prog_2d.scatter_add_2d.b.inner)
    )
    c2d = s2d.compiled(q)
    idx2_h = np.array([[0, 1, 0], [2, 2, 1], [0, 0, 2]], dtype=np.int32)
    val2_h = np.array(
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], dtype=np.float64
    )
    out2_d = cla.zeros(q, (3, 3), np.float64)
    c2d(idx=cla.to_device(q, idx2_h), val=cla.to_device(q, val2_h), out=out2_d)
    want2 = np.zeros((3, 3), dtype=np.float64)
    for b in range(3):
        np.add.at(want2[b], idx2_h[b], val2_h[b])
    np.testing.assert_allclose(out2_d.get(), 2.0 * want2, rtol=1e-12)


# }}}
