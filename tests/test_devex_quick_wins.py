"""Focused tests for the DevEx Quick-Win wave."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import loopty
from loopty import (
    Arr,
    Bool,
    Complex,
    Const,
    Distinct,
    DType,
    Fin,
    IllegalCast,
    Int,
    LaunchPlan,
    Nat,
    Ragged,
    Real,
    Rows,
    Schedule,
    TraceError,
    UnbuildableSchedule,
    argmax,
    argmin,
    dims,
    kernel,
    launch_plan,
    program,
    reduce_sum,
)
from loopty.backends.compiled import PerformanceWarning
from loopty.perf.tools import check_against_native, inspect

pytest.importorskip("loopy")

n, m, k = dims("n m k")
T = DType("T", default=Real, kind="inexact")
T_no_default = DType("T_no_default", kind="inexact")


# {{{ OpenCL fixture


@pytest.fixture(scope="module")
def queue():
    cl = pytest.importorskip("pyopencl")
    try:
        ctx = cl.create_some_context(interactive=False)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"no OpenCL device: {exc}")
    q = cl.CommandQueue(ctx)
    if not q.device.double_fp_config:
        pytest.skip("OpenCL device lacks binary64")
    return q


# }}}


# {{{ Kernels & programs


@kernel
def gather_u32(idx: Arr[n, Fin[m]], src: Arr[m, Real], out: Arr[n, Real]):
    for i in out.dom:
        out[i] = src[idx[i]]


@kernel
def scatter_u32(
    dst: Arr[n, Distinct[Fin[m]]], src: Arr[n, Real], out: Arr[m, Real]
):
    for i in dst.dom:
        out[dst[i]] = src[i]


@kernel
def spmv_csr(
    col: Arr[n, Ragged("csr"), Fin[m]],
    val: Arr[n, Ragged("csr"), Real],
    x: Arr[m, Real],
    y: Arr[n, Real],
):
    for r in y.dom:
        y[r] = reduce_sum(val[r, j] * x[col[r, j]] for j in val.dom[r])


@kernel
def relabel_unconstrained(idx: Arr[n, Fin[m]], out: Arr[n, Real]):
    for i in out.dom:
        out[i] = 1.0 * idx[i]


@kernel
def scale_1d(x: Arr[n, Real], out: Arr[n, Real]):
    for i in out.dom:
        out[i] = 2.0 * x[i]


@kernel
def scale_2d(x: Arr[n, m, Real], out: Arr[n, m, Real]):
    for i, j in out.dom:
        out[i, j] = 3.0 * x[i, j]


@kernel
def poly_scale(
    idx: Arr[n, Fin[m]],
    src: Arr[m, T],
    out: Arr[n, T],
    alpha: T,
    shift: Const[bool] = False,
):
    for i in out.dom:
        out[i] = alpha * src[idx[i]] + (1.0 if shift else 0.0)


@kernel
def poly_float_only(x: Arr[n, T_no_default], out: Arr[n, T_no_default]):
    for i in out.dom:
        out[i] = x[i]


@kernel
def row_argmin_gen(a: Arr[n, m, Real], idx_out: Arr[n, Int]):
    for i in idx_out.dom:
        if a.dom[i].size > 0:
            idx_out[i] = argmin(a[i, j] for j in a.dom[i])
        else:
            idx_out[i] = -1


@kernel
def row_argmax_gen(a: Arr[n, m, Real], idx_out: Arr[n, Int]):
    for i in idx_out.dom:
        if a.dom[i].size > 0:
            idx_out[i] = argmax(a[i, j] for j in a.dom[i])
        else:
            idx_out[i] = -1


@kernel
def const4_argmin_gen(a: Arr[n, Fin[4], Real], idx_out: Arr[n, Int]):
    for i in idx_out.dom:
        idx_out[i] = argmin(a[i, j] for j in Fin[4])


@kernel
def const4_argmax_gen(a: Arr[n, Fin[4], Real], idx_out: Arr[n, Int]):
    for i in idx_out.dom:
        idx_out[i] = argmax(a[i, j] for j in Fin[4])


@kernel
def fin_argmax_gen(x: Arr[m, Real], out: Arr[Fin[1], Int]):
    if x.dom.size > 0:
        out[0] = argmax(x[j] for j in x.dom)
    else:
        out[0] = -1


@kernel
def stage_a(idx: Arr[n, Fin[m]], src: Arr[m, T], tmp: Arr[n, T]):
    for i in tmp.dom:
        tmp[i] = src[idx[i]]


@kernel
def stage_b(tmp: Arr[n, T], out: Arr[n, T]):
    for i in out.dom:
        out[i] = 2.0 * tmp[i]


@program
def two_stage_poly(idx, src, out):
    tmp = Arr.zeros_like(out)
    stage_a(idx, src, tmp)
    stage_b(tmp, out)


@kernel
def jacobi_1d(u: Arr[n, m, Real]):
    for t in Fin[n - 1]:
        for i in Fin[m]:
            if i > 0 and i + 1 < m:
                u[t + 1, i] = 0.5 * (u[t, i - 1] + u[t, i + 1])


# }}}


# {{{ 1. uint32 index acceptance & zero-size launches


def test_uint32_indices_host_c() -> None:
    call = Schedule(gather_u32, target="c").compiled()
    src = np.array([10.0, 20.0, 30.0, 40.0, 50.0], dtype=np.float64)
    idx_u32 = np.array([4, 0, 2, 1, 3], dtype=np.uint32)
    out = np.zeros(5, dtype=np.float64)
    call(idx=idx_u32, src=src, out=out)
    np.testing.assert_allclose(out, src[idx_u32])

    # Distinct[Fin[m]] scatter with uint32
    sc_call = Schedule(scatter_u32, target="c").compiled()
    dst_u32 = np.array([3, 1, 4, 0], dtype=np.uint32)
    vals = np.array([1.5, 2.5, 3.5, 4.5], dtype=np.float64)
    sc_out = np.zeros(5, dtype=np.float64)
    sc_call(dst=dst_u32, src=vals, out=sc_out)
    want = np.zeros(5, dtype=np.float64)
    want[dst_u32] = vals
    np.testing.assert_allclose(sc_out, want)

    # CSR SpMV with uint32 col indices
    spmv_call = Schedule(spmv_csr, target="c").compiled()
    col_u32 = np.array([0, 2, 1, 2, 3], dtype=np.uint32)
    off = np.array([0, 2, 2, 5], dtype=np.int32)
    v = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    x = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    y = np.zeros(3, dtype=np.float64)
    spmv_call(col=Rows(col_u32, offsets=off), val=Rows(v, offsets=off), x=x, y=y)
    np.testing.assert_allclose(y, [70.0, 0.0, 380.0])

    # Out-of-bounds and duplicate refusals for uint32
    with pytest.raises(ValueError, match="not a value of Fin"):
        call(idx=np.array([0, 5], dtype=np.uint32), src=src, out=np.zeros(2))
    with pytest.raises(ValueError, match="occurs in more than one cell"):
        sc_call(
            dst=np.array([2, 0, 2], dtype=np.uint32),
            src=np.ones(3),
            out=np.zeros(5),
        )
    # Unconstrained uint32 >= 2**31 refused on host
    rel_call = Schedule(relabel_unconstrained, target="c").compiled()
    with pytest.raises(ValueError, match="32-bit"):
        rel_call(idx=np.array([0, 2**31 + 5], dtype=np.uint32), out=np.zeros(2))

    # checking_once caches uint32 buffer separately from int32 view
    once = Schedule(gather_u32, target="c").compiled().checking_once("idx")
    once(idx=idx_u32, src=src, out=out)
    once(idx=idx_u32, src=src, out=out)
    assert once._contract.runs["idx"] == 1
    once(idx=idx_u32.view(np.int32), src=src, out=out)
    assert once._contract.runs["idx"] == 2


def test_uint32_indices_opencl(queue) -> None:
    import pyopencl.array as cla

    sched = Schedule(gather_u32, target="opencl").on_groups(gather_u32.i)
    src_h = np.array([10.0, 20.0, 30.0, 40.0, 50.0], dtype=np.float64)
    idx_h = np.array([4, 1, 3, 0, 2], dtype=np.uint32)
    src_d = cla.to_device(queue, src_h)
    idx_d = cla.to_device(queue, idx_h)
    out_d = cla.zeros(queue, 5, np.float64)

    ev = sched.launch(queue, idx=idx_d, src=src_d, out=out_d, checking_once=("idx",))
    ev.wait()
    np.testing.assert_allclose(out_d.get(), src_h[idx_h])

    # Distinct[Fin[m]] scatter with uint32 on OpenCL
    sc_sched = Schedule(scatter_u32, target="opencl").on_groups(scatter_u32.i)
    dst_h = np.array([3, 0, 4, 1], dtype=np.uint32)
    vals_h = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    sc_out_d = cla.zeros(queue, 5, np.float64)
    ev = sc_sched.launch(
        queue,
        dst=cla.to_device(queue, dst_h),
        src=cla.to_device(queue, vals_h),
        out=sc_out_d,
    )
    ev.wait()
    want = np.zeros(5, dtype=np.float64)
    want[dst_h] = vals_h
    np.testing.assert_allclose(sc_out_d.get(), want)

    # Out-of-bounds and duplicate uint32 refused on device
    with pytest.raises(ValueError, match="not a value of Fin"):
        sched.launch(
            queue,
            idx=cla.to_device(queue, np.array([0, 5], dtype=np.uint32)),
            src=src_d,
            out=cla.zeros(queue, 2, np.float64),
        )
    with pytest.raises(ValueError, match="occurs in more than one cell"):
        sc_sched.launch(
            queue,
            dst=cla.to_device(queue, np.array([2, 1, 2], dtype=np.uint32)),
            src=cla.to_device(queue, np.ones(3, dtype=np.float64)),
            out=cla.zeros(queue, 5, np.float64),
        )
    rel_sched = Schedule(relabel_unconstrained, target="opencl").on_groups(
        relabel_unconstrained.i
    )
    with pytest.raises(ValueError, match="32-bit"):
        rel_sched.launch(
            queue,
            idx=cla.to_device(queue, np.array([0, 2**31 + 3], dtype=np.uint32)),
            out=cla.zeros(queue, 2, np.float64),
        )


def test_zero_size_launches_host_c() -> None:
    call_1d = Schedule(scale_1d, target="c").compiled()
    x0 = np.zeros(0, dtype=np.float64)
    o0 = np.zeros(0, dtype=np.float64)
    res = call_1d(x=x0, out=o0)
    assert res["out"] is o0
    assert call_1d.launch(None, x=x0, out=o0) is None

    call_2d = Schedule(scale_2d, target="c").compiled()
    assert call_2d.launch(None, x=np.zeros((0, 4)), out=np.zeros((0, 4))) is None
    assert call_2d.launch(None, x=np.zeros((4, 0)), out=np.zeros((4, 0))) is None


def test_zero_size_launches_opencl(queue, monkeypatch) -> None:
    import pyopencl as cl
    import pyopencl.array as cla

    # 1. Compiled.launch + Compiled.__call__ with n == 0 never calls executor
    comp_1d = Schedule(scale_1d, target="opencl").on_groups(scale_1d.i).compiled(queue)

    def _boom(*_args, **_kwargs):
        raise AssertionError("executor must not be invoked for zero-size launch")

    monkeypatch.setattr(comp_1d, "_executor", _boom)
    x0 = cla.empty(queue, (0,), np.float64)
    o0 = cla.empty(queue, (0,), np.float64)
    prev = cl.enqueue_marker(queue)
    ev = comp_1d.launch(queue, x=x0, out=o0, wait_for=[prev], auto_events=True)
    assert isinstance(ev, cl.Event)
    assert comp_1d.last_event is ev
    assert ev in o0.events
    ev.wait()

    out_dict = comp_1d(queue=queue, x=x0, out=o0)
    assert out_dict["out"] is o0
    assert isinstance(comp_1d.last_event, cl.Event)

    # 2. AdaptiveCompiled.launch with 2D zero along either axis
    adap = (
        Schedule(scale_2d, target="opencl")
        .parallel_for((scale_2d.i, scale_2d.j), device="auto")
        .compiled(queue)
    )
    for shape in ((0, 5), (5, 0), (0, 0)):
        xd = cla.empty(queue, shape, np.float64)
        od = cla.empty(queue, shape, np.float64)
        ev2 = adap.launch(queue, x=xd, out=od, auto_events=True)
        assert isinstance(ev2, cl.Event)
        assert ev2 in od.events
        assert adap.last_event is ev2
        ev2.wait()

    # 3. PolymorphicCompiled.launch with n == 0
    poly = (
        Schedule(poly_scale, target="opencl")
        .on_groups(poly_scale.i)
        .compiled(queue)
    )
    idx0 = cla.empty(queue, (0,), np.uint32)
    src_d = cla.to_device(queue, np.array([1.0, 2.0], dtype=np.float32))
    out0 = cla.empty(queue, (0,), np.float32)
    ev3 = poly.launch(queue, idx=idx0, src=src_d, out=out0, alpha=np.float32(2.0))
    assert isinstance(ev3, cl.Event)
    assert ev3 in out0.events
    ev3.wait()

    # 4. Ragged CSR: n == 0 skips safely, while n == 3, m == 0 STILL zeroes y!
    spmv_sched = Schedule(spmv_csr, target="opencl").on_groups(spmv_csr.r)
    off0 = cla.to_device(queue, np.array([0], dtype=np.int32))
    empty_col = cla.empty(queue, (0,), np.int32)
    empty_val = cla.empty(queue, (0,), np.float64)
    y0 = cla.empty(queue, (0,), np.float64)
    ev4 = spmv_sched.launch(
        queue,
        col=Rows(empty_col, offsets=off0),
        val=Rows(empty_val, offsets=off0),
        x=cla.empty(queue, (0,), np.float64),
        y=y0,
    )
    assert isinstance(ev4, cl.Event)
    ev4.wait()

    off3 = cla.to_device(queue, np.zeros(4, dtype=np.int32))
    y3 = cla.to_device(queue, np.array([9.0, 8.0, 7.0], dtype=np.float64))
    ev5 = spmv_sched.launch(
        queue,
        col=Rows(empty_col, offsets=off3),
        val=Rows(empty_val, offsets=off3),
        x=cla.empty(queue, (0,), np.float64),
        y=y3,
    )
    ev5.wait()
    np.testing.assert_allclose(y3.get(), [0.0, 0.0, 0.0])


# }}}


# {{{ 2. Core exports, signature consistency, generator argmin/argmax & parity


def test_core_reexports_match_canonical_objects() -> None:
    from lanky.prelude import Bool as LBool
    from lanky.prelude import Complex as LComplex
    from lanky.prelude import Int as LInt
    from lanky.prelude import Nat as LNat
    from lanky.prelude import Real as LReal

    from loopty.pipeline.launches import LaunchPlan as LLaunchPlan
    from loopty.pipeline.launches import launch_plan as l_launch_plan

    assert Real is LReal
    assert Nat is LNat
    assert Int is LInt
    assert Bool is LBool
    assert Complex is LComplex
    assert LaunchPlan is LLaunchPlan
    assert launch_plan is l_launch_plan
    for sym in ("Real", "Nat", "Int", "Bool", "Complex", "LaunchPlan", "launch_plan"):
        assert sym in loopty.__all__


def test_parallel_for_gpu_and_parallel_reduce_auto() -> None:
    # parallel_for(..., device="gpu") works for 1D and 2D (case-insensitive)
    s1 = Schedule(scale_1d, target="opencl").parallel_for(scale_1d.i, device="gpu")
    assert any("split(" in h for h in s1.history)
    assert any("on_items(" in h for h in s1.history)

    s1_upper = Schedule(scale_1d, target="opencl").parallel_for(
        scale_1d.i, device="GPU"
    )
    assert s1_upper.history == s1.history

    s2 = Schedule(scale_2d, target="opencl").parallel_for(
        (scale_2d.i, scale_2d.j), device="gpu"
    )
    assert s2._workgroup_plan is not None
    assert s2._workgroup_plan.device == "gpu"

    with pytest.raises(ValueError, match="'auto', 'cpu', or 'gpu'"):
        Schedule(scale_1d, target="opencl").parallel_for(scale_1d.i, device="tpu")

    # parallel_reduce(..., device="auto") works on C (width=1) and OpenCL (width=64)
    sr_c = Schedule(spmv_csr, target="c").parallel_reduce(spmv_csr.j, device="auto")
    assert sr_c.history == ()  # width=1 on C is sequential no-op

    sr_ocl = (
        Schedule(spmv_csr, target="opencl")
        .on_groups(spmv_csr.r)
        .parallel_reduce(spmv_csr.j, device="auto")
    )
    assert any("parallel_reduce" in h and "width=64" in h for h in sr_ocl.history)

    with pytest.raises(ValueError, match="'auto', 'cpu', or 'gpu'"):
        Schedule(spmv_csr, target="opencl").parallel_reduce(spmv_csr.j, device="tpu")


def test_argmin_argmax_generator_syntax_native_and_c() -> None:
    a = np.array(
        [
            [3.0, 1.0, 1.0, 4.0],
            [5.0, 5.0, 2.0, -7.0],
            [-2.0, 9.0, 9.0, 0.0],
        ],
        dtype=np.float64,
    )
    want_min = np.array([1, 3, 0], dtype=np.int64)
    want_max = np.array([3, 0, 1], dtype=np.int64)

    # Symbolic domain: native + C
    for fn, want in ((row_argmin_gen, want_min), (row_argmax_gen, want_max)):
        native_out = np.zeros(3, dtype=np.int64)
        fn(a, native_out)
        np.testing.assert_array_equal(native_out, want)

        c_out = np.zeros(3, dtype=np.int64)
        Schedule(fn, target="c").compiled()(a=a, idx_out=c_out)
        np.testing.assert_array_equal(c_out, want)

    # Constant Fin[4]: native + C
    for fn, want in ((const4_argmin_gen, want_min), (const4_argmax_gen, want_max)):
        native_out = np.zeros(3, dtype=np.int64)
        fn(a, native_out)
        np.testing.assert_array_equal(native_out, want)

        c_out = np.zeros(3, dtype=np.int64)
        Schedule(fn, target="c").compiled()(a=a, idx_out=c_out)
        np.testing.assert_array_equal(c_out, want)

    # 1D Fin[m] generator domain: native + C
    xv = np.array([2.0, 7.0, 7.0, -5.0, -1.0], dtype=np.float64)
    nat_r = np.zeros(1, dtype=np.int64)
    fin_argmax_gen(xv, nat_r)
    np.testing.assert_array_equal(nat_r, [1])

    c_r = np.zeros(1, dtype=np.int64)
    Schedule(fin_argmax_gen, target="c").compiled()(x=xv, out=c_r)
    np.testing.assert_array_equal(c_r, [1])

    # Error handling
    with pytest.raises(ValueError, match="empty domain"):
        argmin(x for x in [])
    with pytest.raises(TypeError, match="body callable"):
        argmin(Fin[4])
    with pytest.raises(TraceError, match="truth values"):
        argmin(x > 0 for x in [1, 2, 3])
    with pytest.raises(TraceError, match="complex"):
        argmax(complex(x, 1.0) for x in [1, 2, 3])


def test_argmin_argmax_generator_opencl(queue) -> None:
    import pyopencl.array as cla

    a = np.array([[4.0, 1.0, 1.0, 9.0], [-3.0, 2.0, -3.0, 0.0]], dtype=np.float64)
    a_d = cla.to_device(queue, a)

    for fn, want in ((row_argmin_gen, [1, 0]), (row_argmax_gen, [3, 1])):
        out_d = cla.zeros(queue, 2, np.int64)
        ev = Schedule(fn, target="opencl").on_groups(fn.i).launch(
            queue, a=a_d, idx_out=out_d
        )
        ev.wait()
        np.testing.assert_array_equal(out_d.get(), want)

    for fn, want in ((const4_argmin_gen, [1, 0]), (const4_argmax_gen, [3, 1])):
        out_d = cla.zeros(queue, 2, np.int64)
        ev = Schedule(fn, target="opencl").on_groups(fn.i).launch(
            queue, a=a_d, idx_out=out_d
        )
        ev.wait()
        np.testing.assert_array_equal(out_d.get(), want)


def test_eager_rejection_of_reserved_kernel_param_names() -> None:
    with pytest.raises(TypeError, match="queue"):

        @kernel
        def bad_queue(queue: Arr[n, Real], out: Arr[n, Real]):
            for i in out.dom:
                out[i] = queue[i]

    with pytest.raises(TypeError, match="wait_for"):

        @kernel
        def bad_wait_for(wait_for: Arr[n, Real], out: Arr[n, Real]):
            for i in out.dom:
                out[i] = wait_for[i]

    with pytest.raises(TypeError, match="queue"):

        @program
        def bad_prog(queue, out):
            scale_1d(queue, out)


def test_compiled_launch_checking_once_and_wrapper_parity(queue) -> None:
    import pyopencl.array as cla

    # 1. Compiled.launch(..., checking_once=...) caches contract check
    comp = Schedule(gather_u32, target="opencl").on_groups(gather_u32.i).compiled(queue)
    idx_d = cla.to_device(queue, np.array([2, 0, 1], dtype=np.int32))
    src_d = cla.to_device(queue, np.array([10.0, 20.0, 30.0], dtype=np.float64))
    out_d = cla.zeros(queue, 3, np.float64)

    for _ in range(3):
        ev = comp.launch(queue, idx=idx_d, src=src_d, out=out_d, checking_once=("idx",))
        ev.wait()
    cached_view = comp._launch_once_cache[("idx",)]
    assert cached_view._contract.runs["idx"] == 1
    assert comp.last_event is ev
    np.testing.assert_allclose(out_d.get(), [30.0, 10.0, 20.0])

    # 2. PolymorphicCompiled parity (.dtypes, .offsets_dtypes, .contract, .facts, tools)
    poly = Schedule(poly_scale, target="opencl").on_groups(poly_scale.i).compiled(queue)
    assert poly.dtypes["src"] == np.dtype(np.float64)  # default T=Real
    assert poly.offsets_dtypes == {}
    assert any("idx" in line for line in poly.contract)
    assert len(poly.facts()) >= 1
    rep = inspect(poly)
    assert "poly_scale" in rep.kernel_name
    parity = check_against_native(
        poly,
        idx=np.array([1, 0, 2], dtype=np.int32),
        src=np.array([1.0, 2.0, 3.0], dtype=np.float32),
        out=np.zeros(3, dtype=np.float32),
        alpha=np.float32(2.0),
        queue=queue,
        strict=True,
    )
    assert parity.ok

    # PolymorphicCompiled reflects most-recently-used specialization once launched
    poly_f = (
        Schedule(poly_float_only, target="opencl")
        .on_groups(poly_float_only.i)
        .compiled(queue)
    )
    assert poly_f.dtypes["x"] == np.dtype(np.float64)
    xd = cla.to_device(queue, np.array([1.0, 2.0], dtype=np.float32))
    od = cla.zeros(queue, 2, np.float32)
    poly_f.launch(queue, x=xd, out=od).wait()
    assert poly_f.dtypes["x"] == np.dtype(np.float32)
    assert inspect(poly_f).target == "opencl"

    # 3. _MultiPhaseCompiled & _PolymorphicMultiPhaseCompiled parity
    plan = launch_plan(
        Schedule(two_stage_poly, target="opencl"),
        after=two_stage_poly.stage_a,
        schedules=[
            lambda s: s.on_groups(two_stage_poly.stage_a.i),
            lambda s: s.on_groups(two_stage_poly.stage_b.i),
        ],
    )
    poly_mp = plan.compiled(queue)
    assert poly_mp.dtypes["src"] == np.dtype(np.float64)
    assert any("idx" in line for line in poly_mp.contract)
    assert len(poly_mp.facts()) >= 1
    assert inspect(poly_mp).target == "opencl"
    ev_mp = poly_mp.launch(
        queue, idx=idx_d, src=src_d, out=out_d, checking_once=("idx",)
    )
    ev_mp.wait()
    assert poly_mp.last_event is ev_mp
    np.testing.assert_allclose(out_d.get(), [60.0, 20.0, 40.0])

    mp_parity = check_against_native(
        poly_mp,
        idx=np.array([2, 0, 1], dtype=np.int32),
        src=np.array([10.0, 20.0, 30.0], dtype=np.float64),
        out=np.zeros(3, dtype=np.float64),
        queue=queue,
        strict=True,
    )
    assert mp_parity.ok

    spec_mp = plan.specialize(T=np.float64).compiled(queue)
    assert any("idx" in line for line in spec_mp.contract)
    assert len(spec_mp.facts()) >= 1


# }}}


# {{{ 3. Actionable diagnostics: unbuildable_step, structured blocks, PerformanceWarning


def test_unbuildable_step_and_structured_diagnostics() -> None:
    s0 = Schedule(spmv_csr, target="opencl")
    assert s0.unbuildable_step is None

    s1 = s0.on_groups(spmv_csr.r)
    assert s1.buildable[0]
    assert s1.unbuildable_step is None

    s2 = s1.split(spmv_csr.j, 32)
    assert s2.buildable[0]
    assert s2.unbuildable_step is None

    # Step 3 flips buildable -> False
    s3 = s2.on_items(spmv_csr.j.inner)
    assert not s3.buildable[0]
    assert s3.unbuildable_step == "on_items(spmv_csr.j.inner)"

    # Subsequent step preserves the exact step that broke buildability
    s4 = s3.realize(spmv_csr.y, tree=True)
    assert not s4.buildable[0]
    assert s4.unbuildable_step == "on_items(spmv_csr.j.inner)"

    with pytest.raises(UnbuildableSchedule) as exc_info:
        s4.require_buildable()
    err = exc_info.value
    assert err.step == "on_items(spmv_csr.j.inner)"
    msg = str(err)
    assert "Error:" in msg
    assert "Where: on_items(spmv_csr.j.inner)" in msg
    assert "Fix:" in msg
    assert "ragged fiber" in msg


def test_illegal_cast_structured_diagnostic() -> None:
    s = Schedule(jacobi_1d, target="c", sizes={"n": 8, "m": 8})
    with pytest.raises(IllegalCast) as exc_info:
        s.tile(jacobi_1d.t, jacobi_1d.i, 4, 4)
    err = exc_info.value
    msg = str(err)
    assert msg.startswith("tile(jacobi_1d.t, jacobi_1d.i, 4, 4) illegal:")
    assert err.summary == msg.splitlines()[0]
    assert "\nError: IllegalCast" in msg
    assert "\nWhere: " in msg
    assert "\nWitness: " in msg
    assert "\nFix: " in msg


def test_repeated_uncached_device_check_emits_one_time_performance_warning(
    queue, monkeypatch
) -> None:
    import pyopencl.array as cla

    monkeypatch.delenv("LOOPTY_NO_PERF_WARNINGS", raising=False)
    sched = Schedule(gather_u32, target="opencl").on_groups(gather_u32.i)
    comp = sched.compiled(queue)

    idx_d = cla.to_device(queue, np.array([2, 0, 1, 3], dtype=np.int32))
    src_d = cla.to_device(queue, np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64))
    out_d = cla.zeros(queue, 4, np.float64)

    # First 3 launches: no PerformanceWarning
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always", PerformanceWarning)
        for _ in range(3):
            comp.launch(queue, idx=idx_d, src=src_d, out=out_d).wait()
    perf = [w for w in rec if issubclass(w.category, PerformanceWarning)]
    assert len(perf) == 0

    # 4th launch: emits exactly ONE PerformanceWarning; 5th & 6th do not repeat
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always", PerformanceWarning)
        for _ in range(3):
            comp.launch(queue, idx=idx_d, src=src_d, out=out_d).wait()
    perf = [w for w in rec if issubclass(w.category, PerformanceWarning)]
    assert len(perf) == 1
    assert "checking_once" in str(perf[0].message)
    assert "'idx'" in str(perf[0].message)

    # With checking_once=('idx',): 0 warnings across 6 launches on a fresh buffer
    idx_d2 = cla.to_device(queue, np.array([3, 1, 0, 2], dtype=np.int32))
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always", PerformanceWarning)
        for _ in range(6):
            comp.launch(
                queue, idx=idx_d2, src=src_d, out=out_d, checking_once=("idx",)
            ).wait()
    perf = [w for w in rec if issubclass(w.category, PerformanceWarning)]
    assert len(perf) == 0

    # With LOOPTY_NO_PERF_WARNINGS=1: 0 warnings across 6 launches on a fresh buffer
    idx_d3 = cla.to_device(queue, np.array([1, 2, 3, 0], dtype=np.int32))
    monkeypatch.setenv("LOOPTY_NO_PERF_WARNINGS", "1")
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always", PerformanceWarning)
        for _ in range(6):
            comp.launch(queue, idx=idx_d3, src=src_d, out=out_d).wait()
    perf = [w for w in rec if issubclass(w.category, PerformanceWarning)]
    assert len(perf) == 0


# }}}
