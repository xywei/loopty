"""Tests for PR-U3: bench, compare_schedules, inspect, parity, trace, diagnostics."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from lanky.prelude import Int, Nat, Real

import loopty.perf.tools
from loopty import (
    Arr,
    Const,
    DType,
    Fin,
    IllegalCast,
    Rows,
    Schedule,
    kernel,
    reduce_sum,
)
from loopty.backends.executor import LoopyExecutor, _compare, agreement, differences
from loopty.perf.tools import (
    BenchResult,
    CompareReport,
    InspectReport,
    LaunchRecord,
    OutputParity,
    ParityReport,
    RooflineEstimate,
    bench,
    check_against_native,
    compare_schedules,
    inspect,
    trace_launches,
)
from loopty.perf.tools.inspect_tools import compare_arrays
from loopty.pipeline.launches import launch_plan

T = DType("T", default=Real, kind="inexact")


# {{{ Test kernels & programs


@kernel
def axpy(
    x: Arr[Fin[n], T],  # noqa: F821
    y: Arr[Fin[n], T],  # noqa: F821
    a: T,
):
    for i in y.dom:
        y[i] = a * x[i] + y[i]


@kernel
def scale_bias(
    x: Arr[Fin[n], T],  # noqa: F821
    y: Arr[Fin[n], T],  # noqa: F821
    a: T,
    *,
    bias: Const[int] = 0,
):
    for i in y.dom:
        y[i] = a * x[i] + bias


@kernel
def spmv(
    cnt: Arr[Fin[nrows], Nat],  # noqa: F821
    val: Arr[Fin[nrows], Fin[cnt], Real],  # noqa: F821
    col: Arr[Fin[nrows], Fin[cnt], Fin[ncols]],  # noqa: F821
    x: Arr[Fin[ncols], Real],  # noqa: F821
    y: Arr[Fin[nrows], Real],  # noqa: F821
):
    for r in y.dom:
        y[r] = reduce_sum(val[r, j] * x[col[r, j]] for j in val.dom[r])


@kernel
def gather_checked(
    x: Arr[Fin[m], Real],  # noqa: F821
    idx: Arr[Fin[n], Fin[m]],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = 2.0 * x[idx[i]]


@kernel(non_polyhedral=True)
def gather_undecided(
    x: Arr[Fin[m], Real],  # noqa: F821
    idx: Arr[Fin[n], Int],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = x[idx[i]]


@kernel
def complex_fma(
    x: Arr[Fin[n], T],  # noqa: F821
    y: Arr[Fin[n], T],  # noqa: F821
    z: Arr[Fin[n], T],  # noqa: F821
):
    for i in z.dom:
        z[i] = x[i] * y[i] + z[i]


@kernel
def exact_sum_kernel(
    x: Arr[Fin[n], Fin[m], Real.exact],  # noqa: F821
    y: Arr[Fin[n], Real.exact],  # noqa: F821
):
    for i in y.dom:
        y[i] = reduce_sum(x[i, j] for j in x.dom[i])


@kernel
def exact_scatter_kernel(
    x: Arr[Fin[n], Real.exact],  # noqa: F821
    dst: Arr[Fin[n], Fin[m]],  # noqa: F821
    y: Arr[Fin[m], Real.exact],  # noqa: F821
):
    for i in x.dom:
        y[dst[i]] += x[i]


@kernel
def guarded_reduction(
    mask: Arr[Fin[nrows], Int],  # noqa: F821
    x: Arr[Fin[nrows], Fin[m], Real],  # noqa: F821
    y: Arr[Fin[nrows], Real],  # noqa: F821
):
    for r in y.dom:
        if mask[r] > 0:
            y[r] = reduce_sum(x[r, j] for j in x.dom[r])
        else:
            y[r] = 0.0


@kernel
def fused_ax0(
    A0: Arr[Fin[4], Fin[4], Real],
    u: Arr[Fin[nb], Fin[4], Fin[4], Real],  # noqa: F821
    t1: Arr[Fin[nb], Fin[4], Fin[4], Real],  # noqa: F821
):
    for b in t1.dom:
        for i in t1.dom[b]:
            for j in t1.dom[b, i]:
                t1[b, i, j] = reduce_sum(A0[i, k] * u[b, k, j] for k in A0.dom[i])


@kernel
def fused_ax1(
    A1: Arr[Fin[4], Fin[4], Real],
    t1: Arr[Fin[nb], Fin[4], Fin[4], Real],  # noqa: F821
    out: Arr[Fin[nb], Fin[4], Fin[4], Real],  # noqa: F821
):
    for b in out.dom:
        for i in out.dom[b]:
            for j in out.dom[b, i]:
                out[b, i, j] = reduce_sum(A1[j, k] * t1[b, i, k] for k in A1.dom[j])


@kernel
def fused_2d_prog(A0, A1, u, out):
    t1 = Arr.zeros((u.dom.size, 4, 4), dtype=np.float64)
    fused_ax0(A0, u, t1)
    fused_ax1(A1, t1, out)


@kernel
def mat_scale(
    x: Arr[Fin[m], Fin[n], Real],  # noqa: F821
    y: Arr[Fin[m], Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        for j in y.dom[i]:
            y[i, j] = 2.0 * x[i, j]


@kernel
def mp_stage1(
    x: Arr[Fin[nb], Fin[m], Real],  # noqa: F821
    tmp: Arr[Fin[nb], Real],  # noqa: F821
):
    for b in tmp.dom:
        tmp[b] = reduce_sum(x[b, j] for j in x.dom[b])


@kernel
def mp_stage2(
    tmp: Arr[Fin[nb], Real],  # noqa: F821
    y: Arr[Fin[nb], Real],  # noqa: F821
):
    for b in y.dom:
        y[b] = 2.0 * tmp[b]


@kernel
def mp_two_stage(x, y):
    tmp = Arr.zeros((x.dom.size,), dtype=np.float64)
    mp_stage1(x, tmp)
    mp_stage2(tmp, y)


# }}}


# {{{ Host (C target) tests


def test_lazy_exports_present() -> None:
    for name in (
        "bench",
        "compare_schedules",
        "BenchResult",
        "CompareReport",
        "RooflineEstimate",
        "inspect",
        "InspectReport",
        "check_against_native",
        "OutputParity",
        "ParityReport",
        "LaunchRecord",
        "LaunchTracer",
        "trace_launches",
        "tune",
        "TuneCandidate",
        "TuneResult",
        "device_fingerprint",
        "clear_tune_cache",
    ):
        assert name in loopty.perf.tools.__all__
        assert getattr(loopty.perf.tools, name) is not None
    assert callable(loopty.perf.tools.bench)
    assert callable(loopty.perf.tools.tune)
    assert callable(loopty.perf.tools.inspect)
    assert callable(loopty.perf.tools.check_against_native)


def test_parity_report_worst_index_and_nan_detection() -> None:
    want = np.arange(12, dtype=np.float64).reshape(3, 4)
    got = want.copy()
    got[2, 3] += 0.25

    op = compare_arrays("y", got, want, rtol=1e-6, atol=1e-9)
    assert isinstance(op, OutputParity)
    assert not op.ok
    assert op.worst_index == (2, 3)
    assert op.got_at_worst == pytest.approx(11.25)
    assert op.want_at_worst == pytest.approx(11.0)
    assert op.max_abs_err == pytest.approx(0.25)
    assert op.got_nans == 0
    assert op.got_infs == 0

    rep = ParityReport(kernel_name="demo", target="c", outputs={"y": op})
    assert not rep.ok
    assert not bool(rep)
    with pytest.raises(AssertionError, match=r"\(2, 3\)"):
        rep.raise_if_failed()

    # NaN detection pinpoints exact NaN location
    got_nan = want.copy()
    got_nan[1, 2] = np.nan
    got_nan[0, 1] = np.inf
    op_nan = compare_arrays("y", got_nan, want, rtol=1e-6, atol=1e-9)
    assert not op_nan.ok
    assert op_nan.got_nans == 1
    assert op_nan.got_infs == 1
    assert op_nan.want_nans == 0
    assert op_nan.want_infs == 0
    # First non-finite mismatch in row-major order is (0, 1) (Inf)
    assert op_nan.worst_index == (0, 1)
    assert math.isinf(op_nan.got_at_worst)

    got_only_nan = want.copy()
    got_only_nan[1, 2] = np.nan
    op_only_nan = compare_arrays("y", got_only_nan, want, rtol=1e-6, atol=1e-9)
    assert not op_only_nan.ok
    assert op_only_nan.got_nans == 1
    assert op_only_nan.worst_index == (1, 2)
    assert math.isnan(op_only_nan.got_at_worst)
    assert "NaNs got=1/want=0" in str(op_only_nan)


def test_executor_compare_and_agreement_preserve_worst_index() -> None:
    want = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    got = want.copy()
    got[1, 2] += 0.5

    cmp = _compare(got, want, "approx")
    agree, diff, tol = cmp
    assert not agree
    assert diff == pytest.approx(0.5)
    assert tol > 0.0
    assert cmp.worst_index == (1, 2)
    assert cmp.got_at_worst == pytest.approx(6.5)
    assert cmp.want_at_worst == pytest.approx(6.0)

    spec = scale_bias.specialize(T=np.float64, bias=0)
    sched = Schedule(spec, target="c")
    fact = agreement(spec.term, sched, {"y": got}, {"y": want})
    detail = fact.provenance["outputs"]["y"]
    assert detail["worst_index"] == [1, 2]
    assert detail["got_at_worst"] == pytest.approx(6.5)
    assert detail["want_at_worst"] == pytest.approx(6.0)
    verbose_lines = differences(fact, verbose=True)
    assert any("(1, 2)" in line and "6.5" in line for line in verbose_lines)


def test_check_against_native_host_dense_ragged_and_non_mutating() -> None:
    # Dense NumPy + polymorphic Const
    sched = Schedule(scale_bias, target="c")
    x = np.linspace(1.0, 8.0, 16, dtype=np.float64)
    y = np.full(16, -99.0, dtype=np.float64)
    y_before = y.copy()

    rep = check_against_native(sched, x, y, 2.5, bias=3, strict=True)
    assert isinstance(rep, ParityReport)
    assert rep.ok
    assert rep.outputs["y"].max_abs_err <= 1e-12
    # Caller's buffer must NOT be mutated
    np.testing.assert_array_equal(y, y_before)

    # Ragged Arr on C target
    cnt = np.array([2, 0, 3, 1], dtype=np.int64)
    offs = np.array([0, 2, 2, 5, 6], dtype=np.int32)
    vals = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64)
    cols = np.array([0, 2, 1, 3, 0, 2], dtype=np.int32)
    x_vec = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    y_out = np.zeros(4, dtype=np.float64)

    spmv_sched = Schedule(spmv, target="c")
    rep_rag = check_against_native(
        spmv_sched,
        cnt=cnt,
        val=Arr(vals, offs),
        col=Arr(cols, offs),
        x=x_vec,
        y=y_out,
        strict=True,
    )
    assert rep_rag.ok
    np.testing.assert_array_equal(y_out, np.zeros(4))

    # LoopyExecutor.differential preserves worst_index
    fact = LoopyExecutor(target="c").differential(
        scale_bias.specialize(T=np.float64, bias=3),
        Schedule(scale_bias.specialize(T=np.float64, bias=3), target="c"),
        {"x": x, "y": y, "a": 2.5},
    )
    assert fact.status.value == "tested"
    assert "worst_index" in fact.provenance["outputs"]["y"]


def test_inspect_host_and_static_local_memory() -> None:
    spec = axpy.specialize(T=np.float64)
    sched = Schedule(spec, target="c")
    rep = inspect(sched)
    assert isinstance(rep, InspectReport)
    assert rep.target == "c"
    assert "axpy" in rep.code
    assert rep.local_mem_bytes == 0
    assert rep.barrier_count == 0
    assert rep.pocl_opt_disabled is False
    assert "InspectReport(axpy" in str(rep)

    # inspect(compiled) also works on C
    comp_rep = inspect(sched.compiled())
    assert comp_rep.code == rep.code

    # Static OpenCL schedule with fuse_stages __local memory & barriers
    ocl_sched = Schedule(fused_2d_prog, target="opencl").fuse_stages(
        (fused_2d_prog.fused_ax0.b, fused_2d_prog.fused_ax1.b),
        shared=(fused_2d_prog.t1,),
        memory="local",
        group_axis=0,
    )
    ocl_rep = inspect(ocl_sched)
    assert ocl_rep.target == "opencl"
    assert ocl_rep.local_mem_bytes >= 16 * 8  # 4x4 float64 = 128 bytes
    assert ocl_rep.barrier_count >= 1
    assert len(ocl_rep.barrier_locations) == ocl_rep.barrier_count
    assert "barrier(" in ocl_rep.code


def test_trace_launches_host_summary_chrome_json_and_contract_warning(tmp_path) -> None:
    from loopty.perf.tools.launch_trace import _ACTIVE_TRACER

    assert _ACTIVE_TRACER.get() is None

    sched = Schedule(gather_checked, target="c")
    comp = sched.compiled()
    x = np.arange(32, dtype=np.float64)
    idx = np.arange(16, dtype=np.int32)
    y = np.zeros(16, dtype=np.float64)

    # Without checking_once -> CallContract runs value check on idx -> warning
    with trace_launches() as tr:
        assert _ACTIVE_TRACER.get() is tr
        comp(x=x, idx=idx, y=y)
        comp.launch(None, x, idx, y)
    assert _ACTIVE_TRACER.get() is None

    recs = tr.records
    assert len(recs) == 2
    assert all(isinstance(r, LaunchRecord) for r in recs)
    assert recs[0].kernel_name == "gather_checked"
    assert recs[0].shapes["x"] == (32,)
    assert recs[0].shapes["idx"] == (16,)
    assert recs[0].host_ms >= 0.0
    assert recs[0].device_ms is None
    assert "idx" in recs[0].checked_args
    assert recs[0].unchecked_args == ()

    summary = tr.summary()
    assert "gather_checked" in summary
    assert "Contract check warnings:" in summary
    assert "checking_once('idx')" in summary

    # Chrome/Perfetto JSON validity
    trace_file = tmp_path / "host_trace.json"
    written = tr.to_chrome_trace(trace_file)
    assert written == trace_file
    data = json.loads(trace_file.read_text(encoding="utf-8"))
    assert "traceEvents" in data
    x_events = [e for e in data["traceEvents"] if e.get("ph") == "X"]
    assert len(x_events) == 2
    assert x_events[0]["name"] == "gather_checked"
    assert x_events[0]["args"]["shapes"]["x"] == [32]

    # With checking_once("idx"): first call checks idx, second call skips it
    comp_once = comp.checking_once("idx")
    with trace_launches() as tr2:
        comp_once(x=x, idx=idx, y=y)
        comp_once(x=x, idx=idx, y=y)
    recs2 = tr2.records
    assert len(recs2) == 2
    assert recs2[1].checked_args == ()
    assert "idx" in recs2[1].unchecked_args


def test_bench_and_roofline_host_real_complex_and_ragged() -> None:
    # 1. Real AXPY: y[i] = a * x[i] + y[i] -> 2*n FLOPs, 3*8*n bytes
    n = 1024
    x = np.ones(n, dtype=np.float64)
    y = np.ones(n, dtype=np.float64)
    axpy_real = Schedule(axpy.specialize(T=np.float64), target="c")

    res = bench(axpy_real, x=x, y=y, a=2.0, warmup=2, repeat=5, reset_outputs=True)
    assert isinstance(res, BenchResult)
    assert res.target == "c"
    assert res.repeat == 5
    assert len(res.host_times_ms) == 5
    assert res.host_median_ms > 0.0
    assert res.device_median_ms is None
    assert not res.contract_check_in_loop
    # reset_outputs=True prevents accumulating across repeats; last run = 3.0
    np.testing.assert_allclose(y, 3.0)

    rf = res.roofline
    assert isinstance(rf, RooflineEstimate)
    assert rf.flops == 2 * n
    assert rf.bytes_moved == 3 * n * 8  # read x, read y, write y
    assert rf.arithmetic_intensity == pytest.approx((2 * n) / (3 * n * 8))
    assert rf.achieved_gflops > 0.0
    assert rf.achieved_gb_s > 0.0
    assert "Roofline" in str(res)

    # 2. Complex FMA: complex * = 6, + = 2 -> 8*n FLOPs
    xc = np.ones(n, dtype=np.complex128) + 1j
    yc = np.ones(n, dtype=np.complex128) + 2j
    zc = np.ones(n, dtype=np.complex128) + 3j
    fma_cplx = Schedule(complex_fma.specialize(T=np.complex128), target="c")
    res_c = bench(fma_cplx, x=xc, y=yc, z=zc, warmup=1, repeat=3)
    assert res_c.roofline is not None
    assert res_c.roofline.flops == 8 * n
    assert res_c.roofline.bytes_moved == 4 * n * 16  # read x, y, z + write z

    # 3. Ragged SpMV: 2 * nnz FLOPs
    cnt = np.array([3, 1, 4, 2], dtype=np.int64)
    offs = np.array([0, 3, 4, 8, 10], dtype=np.int32)
    vals = np.ones(10, dtype=np.float64)
    cols = np.array([0, 1, 2, 3, 0, 1, 2, 3, 1, 2], dtype=np.int32)
    xv = np.ones(4, dtype=np.float64)
    yv = np.zeros(4, dtype=np.float64)
    res_rag = bench(
        Schedule(spmv, target="c"),
        cnt=cnt,
        val=Arr(vals, offs),
        col=Arr(cols, offs),
        x=xv,
        y=yv,
        warmup=1,
        repeat=3,
    )
    assert res_rag.roofline is not None
    assert res_rag.roofline.flops == 2 * 10

    # 4. Contract check warning inside bench loop
    gx = np.arange(32, dtype=np.float64)
    gidx = np.arange(16, dtype=np.int32)
    gy = np.zeros(16, dtype=np.float64)
    g_comp = Schedule(gather_checked, target="c").compiled()
    res_warn = bench(g_comp, x=gx, idx=gidx, y=gy, warmup=1, repeat=3)
    assert res_warn.contract_check_in_loop is True
    assert "idx" in res_warn.contract_checked_args
    assert "WARNING: CallContract" in str(res_warn)

    res_clean = bench(
        g_comp.checking_once("idx"), x=gx, idx=gidx, y=gy, warmup=1, repeat=3
    )
    assert res_clean.contract_check_in_loop is False


def test_compare_schedules_host_markdown_json_and_verify() -> None:
    spec = scale_bias.specialize(T=np.float64, bias=1)
    s_base = Schedule(spec, target="c")
    s_split = Schedule(spec, target="c").split(spec.i, 8)

    n = 512
    inputs = {
        "x": np.linspace(0.0, 1.0, n, dtype=np.float64),
        "y": np.zeros(n, dtype=np.float64),
        "a": 3.0,
    }
    report = compare_schedules(
        {"base": s_base, "split8": s_split},
        inputs,
        warmup=1,
        repeat=5,
        verify=True,
    )
    assert isinstance(report, CompareReport)
    assert report.baseline_name == "base"
    assert report.all_verified is True
    assert len(report.entries) == 2
    assert report.entries[0].speedup == pytest.approx(1.0)
    assert report.entries[1].parity_ok is True
    assert report.entries[1].max_abs_err == pytest.approx(0.0)

    md = report.to_markdown()
    assert "| Schedule |" in md
    assert "| base |" in md
    assert "| split8 |" in md
    assert "baseline" in md
    assert "PASS" in md

    parsed = json.loads(report.to_json())
    assert parsed["baseline"] == "base"
    assert parsed["all_verified"] is True
    assert len(parsed["entries"]) == 2
    assert parsed["entries"][0]["roofline"]["flops"] == 2 * n

    text = str(report)
    assert "base" in text and "split8" in text


def test_actionable_exactness_illegal_cast_hints() -> None:
    # 1. Parallel tag on exact reduction
    s1 = Schedule(exact_sum_kernel, target="opencl").on_groups(exact_sum_kernel.i)
    with pytest.raises(IllegalCast) as exc1:
        s1.on_items(exact_sum_kernel.j)
    msg1 = str(exc1.value)
    assert "reassociates an exact reduction" in msg1
    assert "exactness='reassoc'" in msg1
    assert "sequential" in msg1

    # 2. realize(..., tree=True) on exact reduction
    s2 = Schedule(exact_sum_kernel, target="c")
    with pytest.raises(IllegalCast) as exc2:
        s2.realize(exact_sum_kernel.y, tree=True)
    msg2 = str(exc2.value)
    assert "reduction tree reassociates it" in msg2
    assert "exactness='reassoc'" in msg2
    assert "tree=False" in msg2

    # 3. atomic(...) on exact scatter
    s3 = Schedule(exact_scatter_kernel, target="opencl")
    with pytest.raises(IllegalCast) as exc3:
        s3.atomic(exact_scatter_kernel.y)
    msg3 = str(exc3.value)
    assert "which reassociates it" in msg3
    assert "exactness='reassoc'" in msg3
    assert "sequential" in msg3


# }}}


# {{{ OpenCL PoCL device tests


@pytest.fixture(scope="module")
def cl_ctx():
    cl = pytest.importorskip("pyopencl")
    return cl.create_some_context(interactive=False)


def test_opencl_check_against_native_dense_and_ragged(cl_ctx) -> None:
    import pyopencl as cl
    import pyopencl.array as cla

    q = cl.CommandQueue(cl_ctx)

    # Dense OpenCL array + polymorphic schedule
    x_h = np.linspace(1.0, 10.0, 32, dtype=np.float32)
    y_h = np.full(32, -7.0, dtype=np.float32)
    x_d = cla.to_device(q, x_h)
    y_d = cla.to_device(q, y_h)

    sched = Schedule(scale_bias, target="opencl").on_groups(scale_bias.i)
    rep = check_against_native(
        sched,
        x_d,
        y_d,
        2.0,
        queue=q,
        bias=5,
        rtol=1e-6,
        atol=1e-6,
        strict=True,
    )
    assert rep.ok
    assert rep.target == "opencl"
    # Caller's device buffer must NOT have been mutated
    np.testing.assert_array_equal(y_d.get(queue=q), y_h)

    # Ragged Rows on OpenCL PoCL
    cnt_h = np.array([2, 0, 3, 1], dtype=np.int64)
    offs_h = np.array([0, 2, 2, 5, 6], dtype=np.int32)
    val_h = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64)
    col_h = np.array([0, 2, 1, 3, 0, 2], dtype=np.int32)
    xv_h = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    yv_h = np.zeros(4, dtype=np.float64)

    spmv_sched = Schedule(spmv, target="opencl").on_groups(spmv.r)
    rep_rag = check_against_native(
        spmv_sched,
        cnt=cla.to_device(q, cnt_h),
        val=Rows(cla.to_device(q, val_h), offsets=cla.to_device(q, offs_h)),
        col=Rows(cla.to_device(q, col_h), offsets=cla.to_device(q, offs_h)),
        x=cla.to_device(q, xv_h),
        y=cla.to_device(q, yv_h),
        queue=q,
        strict=True,
    )
    assert rep_rag.ok


def test_opencl_inspect_local_mem_pocl_opt_disabled_and_resplit(cl_ctx) -> None:
    import pyopencl as cl

    q = cl.CommandQueue(cl_ctx)

    # 1. Local memory + barriers + device occupancy metrics via fuse_stages
    s_loc = Schedule(fused_2d_prog, target="opencl").fuse_stages(
        (fused_2d_prog.fused_ax0.b, fused_2d_prog.fused_ax1.b),
        shared=(fused_2d_prog.t1,),
        memory="local",
        group_axis=0,
    )
    rep_loc = inspect(s_loc, queue=q)
    assert isinstance(rep_loc, InspectReport)
    assert rep_loc.target == "opencl"
    assert rep_loc.local_mem_bytes >= 16 * 8
    assert rep_loc.barrier_count >= 1
    assert rep_loc.device_name is not None and len(rep_loc.device_name) > 0
    assert rep_loc.max_work_group_size is not None and rep_loc.max_work_group_size > 0
    assert rep_loc.preferred_wg_multiple is not None
    assert rep_loc.preferred_wg_multiple >= 1
    assert rep_loc.kernel_local_mem_size is not None
    assert rep_loc.kernel_private_mem_size is not None
    assert rep_loc.resplit_applied is False
    assert "Work-group info:" in str(rep_loc)

    # 2. Guarded reduction on PoCL 7.x triggers -cl-opt-disable warning
    s_guard = Schedule(guarded_reduction, target="opencl").on_groups(
        guarded_reduction.r
    )
    rep_guard = inspect(s_guard, queue=q)
    is_pocl7 = "PoCL 7." in q.device.platform.version
    if is_pocl7:
        assert rep_guard.pocl_opt_disabled is True
        assert "-cl-opt-disable" in str(rep_guard)
        assert "WARNING" in str(rep_guard)

    # 3. Resplit safeguard triggered when local WG > device max_work_group_size
    max_wg = int(q.device.max_work_group_size)
    oversize = max_wg * 2
    spec = scale_bias.specialize(T=np.float64, bias=0)
    s_over = (
        Schedule(spec, target="opencl")
        .split(spec.i, oversize)
        .on_groups(spec.i.outer)
        .on_items(spec.i.inner)
    )
    comp_over = s_over.compiled(q)
    rep_over = inspect(comp_over)
    assert rep_over.resplit_applied is True
    assert "resplit" in str(rep_over).lower()


def test_opencl_trace_launches_profiling_non_profiling_adaptive_and_multiphase(
    cl_ctx, tmp_path
) -> None:
    import pyopencl as cl
    import pyopencl.array as cla

    prof_q = cl.CommandQueue(
        cl_ctx, properties=cl.command_queue_properties.PROFILING_ENABLE
    )
    plain_q = cl.CommandQueue(cl_ctx)

    spec = scale_bias.specialize(T=np.float64, bias=2)
    sched = (
        Schedule(spec, target="opencl")
        .split(spec.i, 16)
        .on_groups(spec.i.outer)
        .on_items(spec.i.inner)
    )
    comp = sched.compiled(prof_q)
    x_d = cla.to_device(prof_q, np.arange(256, dtype=np.float64))
    y_d = cla.zeros(prof_q, 256, np.float64)

    # 1. Profiling queue captures device_ms, global_size, local_size, and Chrome JSON
    with trace_launches(prof_q) as tr:
        comp.launch(prof_q, x_d, y_d, 3.0)
        comp(queue=prof_q, x=x_d, y=y_d, a=3.0)
    recs = tr.records
    assert len(recs) == 2
    for r in recs:
        assert r.kernel_name.startswith("scale_bias")
        assert r.device_ms is not None and r.device_ms >= 0.0
        assert r.host_ms >= 0.0
        assert r.global_size == (256,)
        assert r.local_size == (16,)
        assert "T=float64" in r.specialization
    summary = tr.summary()
    assert "scale_bias" in summary
    assert "n/a" not in summary

    trace_path = tmp_path / "ocl_trace.json"
    tr.to_chrome_trace(trace_path)
    parsed = json.loads(trace_path.read_text(encoding="utf-8"))
    pids = {e["pid"] for e in parsed["traceEvents"] if e.get("ph") == "X"}
    assert pids == {1, 2}

    # 2. Non-profiling queue gracefully yields device_ms=None when profile=False
    comp_plain = sched.compiled(plain_q)
    x_p = cla.to_device(plain_q, np.arange(64, dtype=np.float64))
    y_p = cla.zeros(plain_q, 64, np.float64)
    with trace_launches(plain_q, profile=False) as tr_plain:
        comp_plain.launch(plain_q, x_p, y_p, 2.0)
    assert len(tr_plain.records) == 1
    assert tr_plain.records[0].device_ms is None

    # 3. Non-profiling queue with profile=True captures device_ms AND stays synchronized
    y_p.fill(0)
    with trace_launches(plain_q, profile=True) as tr_prof:
        comp_plain(queue=plain_q, x=x_p, y=y_p, a=4.0)
    assert tr_prof.records[0].device_ms is not None
    assert tr_prof.records[0].device_ms >= 0.0
    np.testing.assert_allclose(y_p.get(queue=plain_q), 4.0 * np.arange(64) + 2.0)

    # 4. CallContract warning on OpenCL index array without checking_once
    g_sched = Schedule(gather_checked, target="opencl").on_groups(gather_checked.i)
    g_comp = g_sched.compiled(prof_q)
    gx_d = cla.to_device(prof_q, np.arange(32, dtype=np.float64))
    gidx_d = cla.to_device(prof_q, np.arange(16, dtype=np.int32))
    gy_d = cla.zeros(prof_q, 16, np.float64)
    with trace_launches(prof_q) as tr_contract:
        g_comp(queue=prof_q, x=gx_d, idx=gidx_d, y=gy_d)
    assert "idx" in tr_contract.records[0].checked_args
    assert "Contract check warnings:" in tr_contract.summary()

    # 5. AdaptiveCompiled (parallel_for) recorded cleanly with tile info
    adap_sched = Schedule(mat_scale, target="opencl").parallel_for(
        (mat_scale.i, mat_scale.j), device="auto"
    )
    adap_comp = adap_sched.compiled(prof_q)
    ax_d = cla.to_device(prof_q, np.ones((8, 16), dtype=np.float64))
    ay_d = cla.zeros(prof_q, (8, 16), np.float64)
    with trace_launches(prof_q) as tr_adap:
        adap_comp.launch(prof_q, ax_d, ay_d)
    assert len(tr_adap.records) == 1
    assert tr_adap.records[0].kernel_name == "mat_scale"
    assert "tile=" in tr_adap.records[0].specialization
    assert tr_adap.records[0].device_ms is not None
    assert inspect(adap_comp).target == "opencl"

    # 6. Multi-phase compiled runner recorded cleanly
    mp_sched = Schedule(mp_two_stage, target="opencl")
    mp_plan = (
        launch_plan(mp_sched, after=mp_two_stage.mp_stage1)
        .schedule_phase(0, lambda s: s.on_groups(mp_two_stage.mp_stage1.b))
        .schedule_phase(1, lambda s: s.on_groups(mp_two_stage.mp_stage2.b))
    )
    mp_comp = mp_plan.compiled(prof_q)
    mpx = cla.to_device(prof_q, np.ones((8, 4), dtype=np.float64))
    mpy = cla.zeros(prof_q, 8, np.float64)
    with trace_launches(prof_q) as tr_mp:
        mp_comp(queue=prof_q, x=mpx, y=mpy)
    assert len(tr_mp.records) == 2
    assert all(r.device_ms is not None for r in tr_mp.records)
    assert "phase 1/2" in tr_mp.records[0].specialization
    assert "phase 2/2" in tr_mp.records[1].specialization
    np.testing.assert_allclose(mpy.get(queue=prof_q), np.full(8, 8.0))
    mp_rep = inspect(mp_comp)
    assert mp_rep.target == "opencl"
    assert "Phase 1/2" in mp_rep.code and "Phase 2/2" in mp_rep.code


def test_opencl_bench_compare_schedules_and_roofline(cl_ctx) -> None:
    import pyopencl as cl
    import pyopencl.array as cla

    plain_q = cl.CommandQueue(cl_ctx)  # non-profiling to test auto-profiling

    n = 2048
    spec = axpy.specialize(T=np.float64)
    s_groups = Schedule(spec, target="opencl").on_groups(spec.i)
    s_tiled = (
        Schedule(spec, target="opencl")
        .split(spec.i, 32)
        .on_groups(spec.i.outer)
        .on_items(spec.i.inner)
    )

    x_d = cla.to_device(plain_q, np.ones(n, dtype=np.float64))
    y_d = cla.to_device(plain_q, np.full(n, 2.0, dtype=np.float64))

    res = bench(s_tiled, x=x_d, y=y_d, a=3.0, queue=plain_q, warmup=2, repeat=5)
    assert res.target == "opencl"
    assert res.device_median_ms is not None and res.device_median_ms >= 0.0
    assert res.host_median_ms > 0.0
    assert res.launch_overhead_pct is not None and res.launch_overhead_pct >= 0.0
    assert res.roofline is not None
    assert res.roofline.time_basis == "device_median"
    assert res.roofline.flops == 2 * n
    assert res.roofline.bytes_moved == 3 * n * 8
    assert res.roofline.achieved_gflops >= 0.0
    assert res.roofline.achieved_gb_s >= 0.0

    # Compare schedules with interleaved rounds + parity verification
    cmp_rep = compare_schedules(
        {"groups": s_groups, "tiled32": s_tiled},
        {"x": x_d, "y": y_d, "a": 3.0},
        queue=plain_q,
        warmup=1,
        repeat=4,
        verify=True,
    )
    assert cmp_rep.all_verified is True
    assert cmp_rep.entries[0].result.device_median_ms is not None
    assert cmp_rep.entries[1].result.device_median_ms is not None
    assert cmp_rep.entries[1].parity_ok is True
    md = cmp_rep.to_markdown()
    assert "Dev med (ms)" in md
    assert "tiled32" in md
    jdata = json.loads(cmp_rep.to_json())
    assert len(jdata["entries"]) == 2


def test_opencl_refuse_on_values_names_offending_access_and_line(cl_ctx) -> None:
    import pyopencl as cl
    import pyopencl.array as cla

    q = cl.CommandQueue(cl_ctx)
    sched = Schedule(gather_undecided, target="opencl").on_groups(gather_undecided.i)
    comp = sched.compiled(q)

    x_d = cla.to_device(q, np.arange(8, dtype=np.float64))
    idx_d = cla.to_device(q, np.arange(4, dtype=np.int64))
    y_d = cla.zeros(q, 4, np.float64)

    with pytest.raises(ValueError) as exc_info:
        comp(queue=q, x=x_d, idx=idx_d, y=y_d)

    msg = str(exc_info.value)
    assert "whose safety its argument values decide" in msg
    assert "Offending checks" in msg
    assert "x[idx[i]]" in msg
    assert "test_bench_inspect_parity_trace.py:" in msg


# }}}
