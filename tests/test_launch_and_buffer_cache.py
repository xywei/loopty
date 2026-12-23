"""Tests for .launch(), auto_events, thread safety, and buffer-keyed checking_once."""

from __future__ import annotations

import gc
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pytest
from lanky.prelude import Nat, Real

import loopty
from loopty import (
    Arr,
    Const,
    DType,
    Fin,
    Rows,
    Schedule,
    invalidate_checked,
    kernel,
    program,
    reduce_sum,
)
from loopty.pipeline.launches import launch_plan

T = DType("T", default=Real, kind="inexact")


@kernel
def scale_add(
    x: Arr[Fin[n], T],  # noqa: F821
    y: Arr[Fin[n], T],  # noqa: F821
    a: T,
    *,
    bias: Const[int] = 0,
):
    for i in y.dom:
        y[i] = a * x[i] + bias


@kernel
def gather_vals(
    x: Arr[Fin[m], Real],  # noqa: F821
    idx: Arr[Fin[n], Fin[m]],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = x[idx[i]]


@kernel
def gather_vals_scaled(
    x: Arr[Fin[m], Real],  # noqa: F821
    col_idx: Arr[Fin[n], Fin[m]],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = 2.0 * x[col_idx[i]]


@kernel
def ragged_scale(
    cnt: Arr[Fin[nrows], Nat],  # noqa: F821
    src: Arr[Fin[nrows], Fin[cnt], Real],  # noqa: F821
    dst: Arr[Fin[nrows], Fin[cnt], Real],  # noqa: F821
    row_sum: Arr[Fin[nrows], Real],  # noqa: F821
):
    for r in row_sum.dom:
        for j in src.dom[r]:
            dst[r, j] = 3.0 * src[r, j]
        row_sum[r] = reduce_sum(src[r, j] for j in src.dom[r])


@kernel
def mp_reduce(
    x: Arr[Fin[nb], Fin[m], T],  # noqa: F821
    tmp: Arr[Fin[nb], T],  # noqa: F821
):
    for b in tmp.dom:
        tmp[b] = reduce_sum(x[b, j] for j in x.dom[b])


@kernel
def mp_gather(
    tmp: Arr[Fin[nb], T],  # noqa: F821
    tgt_box: Arr[Fin[nt], Fin[nb]],  # noqa: F821
    out: Arr[Fin[nt], T],  # noqa: F821
    *,
    double: Const[bool] = False,
):
    for t in out.dom:
        if double:
            out[t] = 2.0 * tmp[tgt_box[t]]
        else:
            out[t] = tmp[tgt_box[t]]


@program
def mp_prog(x, tgt_box, out, *, double: Const[bool] = False):
    tmp = Arr.zeros((x.dom.size,), dtype=T)
    mp_reduce(x, tmp)
    mp_gather(tmp, tgt_box, out, double=double)


# {{{ Host tests (run even without pyopencl)


def test_export_invalidate_checked() -> None:
    assert loopty.invalidate_checked is invalidate_checked
    assert "invalidate_checked" in loopty.__all__
    # Safe no-op on None
    invalidate_checked(None)


def test_host_buffer_keyed_checking_once_invalidate_and_gc(monkeypatch) -> None:
    import loopty.backends.device_contract as dc
    import loopty.ir.contract as contract_mod

    calls = 0
    orig_element_types = contract_mod.element_types

    def spy_element_types(types, supplied, sizes, extents):
        nonlocal calls
        if "idx" in types or "col_idx" in types:
            calls += 1
        return orig_element_types(types, supplied, sizes, extents)

    monkeypatch.setattr(dc, "element_types", spy_element_types)

    sched = Schedule(gather_vals, target="c")
    x = np.arange(10, dtype=np.float64)
    idx = np.array([0, 2, 4, 6], dtype=np.int32)
    y = np.zeros(4, dtype=np.float64)

    # First launch checks idx
    ev = sched.launch(None, x, idx, y, checking_once=("idx",))
    assert ev is None
    assert calls == 1
    np.testing.assert_allclose(y, [0.0, 2.0, 4.0, 6.0])

    # Second launch on the same schedule skips re-checking
    sched.launch(None, x=x, idx=idx, y=y, checking_once=("idx",))
    assert calls == 1

    # Fresh Schedule without caching Compiled STILL skips re-checking!
    fresh_sched = Schedule(gather_vals, target="c")
    fresh_sched.launch(None, x=x, idx=idx, y=y, checking_once=("idx",))
    assert calls == 1

    # Different kernel with same Fin[m] sort ALSO reuses the buffer proof!
    other_sched = Schedule(gather_vals_scaled, target="c")
    other_sched.launch(None, x=x, col_idx=idx, y=y, checking_once="col_idx")
    assert calls == 1
    np.testing.assert_allclose(y, [0.0, 4.0, 8.0, 12.0])

    # Shrinking bounds (m=5) invalidates the Fin[10] proof and catches idx[3] == 6!
    short_x = np.arange(5, dtype=np.float64)
    with pytest.raises(ValueError, match="not a value of Fin"):
        sched.launch(None, x=short_x, idx=idx, y=y, checking_once=("idx",))
    assert calls == 2

    # In-place mutation + invalidate_checked forces re-check and catches invalid index!
    idx[1] = 99
    invalidate_checked(idx)
    with pytest.raises(ValueError, match="not a value of Fin"):
        sched.launch(None, x=x, idx=idx, y=y, checking_once=("idx",))
    assert calls == 3

    # GC eviction of host buffer token & proofs
    gc.collect()
    base_cache_len = len(dc._BUFFER_PROOF_CACHE)
    base_host_len = len(dc._HOST_BUFFER_TOKENS)

    def _run_temp() -> None:
        tmp_idx = np.array([1, 3, 5, 7], dtype=np.int32)
        sched.launch(None, x=x, idx=tmp_idx, y=y, checking_once=("idx",))
        assert len(dc._BUFFER_PROOF_CACHE) == base_cache_len + 1
        assert len(dc._HOST_BUFFER_TOKENS) == base_host_len + 1

    _run_temp()
    gc.collect()
    assert len(dc._BUFFER_PROOF_CACHE) == base_cache_len
    assert len(dc._HOST_BUFFER_TOKENS) == base_host_len


def test_host_concurrent_threads_compiled_call_and_launch() -> None:
    spec = scale_add.specialize(T=np.float64, bias=1)
    sched = Schedule(spec, target="c")
    compiled = sched.compiled()

    def worker(tid: int) -> None:
        x = np.arange(32, dtype=np.float64) + tid
        y1 = np.zeros(32, dtype=np.float64)
        y2 = np.zeros(32, dtype=np.float64)
        for step in range(8):
            a = float(tid + step + 1)
            out = compiled(x=x, y=y1, a=a)
            assert out["y"] is y1
            assert compiled.last_event is None
            np.testing.assert_allclose(y1, a * x + 1.0)
            ev = sched.launch(None, x, y2, a)
            assert ev is None
            np.testing.assert_allclose(y2, a * x + 1.0)

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(worker, tid) for tid in range(6)]
        for fut in futures:
            fut.result()


def test_launch_argument_validation_errors() -> None:
    spec = scale_add.specialize(T=np.float64, bias=0)
    sched = Schedule(spec, target="c")
    compiled = sched.compiled()
    x = np.arange(4, dtype=np.float64)
    y = np.zeros(4, dtype=np.float64)

    with pytest.raises(TypeError, match="takes at most 3 positional arguments"):
        compiled.launch(None, x, y, 2.0, 99.0)

    with pytest.raises(TypeError, match="got multiple values for argument 'x'"):
        compiled.launch(None, x, x=x, y=y, a=2.0)

    with pytest.raises(TypeError, match="C schedule and runs on the host"):
        sched.launch("not-a-queue", x, y, 2.0)

    with pytest.raises(TypeError, match="checking_once expects"):
        sched.launch(None, x, y, 2.0, checking_once=123)


# }}}


# {{{ OpenCL device tests


@pytest.fixture(scope="module")
def cl_ctx():
    cl = pytest.importorskip("pyopencl")
    return cl.create_some_context(interactive=False)


def test_compiled_and_schedule_launch_monomorphic_and_polymorphic(cl_ctx) -> None:
    import pyopencl as cl
    import pyopencl.array as cla

    q = cl.CommandQueue(cl_ctx)

    # 1. Monomorphic compiled.launch & schedule.launch (positional, keyword, mixed)
    spec = scale_add.specialize(T=np.float64, bias=2)
    sched = Schedule(spec, target="opencl").on_groups(spec.i)
    compiled = sched.compiled(cl_ctx)

    xh = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    x_d = cla.to_device(q, xh)
    y_d = cla.zeros(q, 4, np.float64)

    # Legacy __call__ still returns dict[str, Any]
    legacy_out = compiled(queue=q, x=x_d, y=y_d, a=3.0)
    assert isinstance(legacy_out, dict) and legacy_out["y"] is y_d
    assert isinstance(compiled.last_event, cl.Event)
    np.testing.assert_allclose(y_d.get(), 3.0 * xh + 2.0)

    # Positional .launch returns cl.Event directly and attaches to y_d.events
    y_d.fill(0)
    ev1 = compiled.launch(q, x_d, y_d, 4.0)
    assert isinstance(ev1, cl.Event)
    assert ev1 in y_d.events
    assert compiled.last_event is ev1
    ev1.wait()
    np.testing.assert_allclose(y_d.get(), 4.0 * xh + 2.0)

    # Mixed positional + keyword with single cl.Event wait_for on Schedule.launch
    marker = cl.enqueue_marker(q)
    ev2 = sched.launch(q, x_d, y=y_d, a=5.0, wait_for=marker)
    assert isinstance(ev2, cl.Event)
    assert ev2 in y_d.events
    ev2.wait()
    np.testing.assert_allclose(y_d.get(), 5.0 * xh + 2.0)

    # 2. Polymorphic DType/Const Schedule.launch and PolymorphicCompiled.launch
    poly_sched = Schedule(scale_add, target="opencl").on_groups(scale_add.i)
    poly_compiled = poly_sched.compiled(cl_ctx)

    # float32 + bias=5
    x32 = cla.to_device(q, np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))
    y32 = cla.zeros(q, 4, np.float32)
    ev3 = poly_compiled.launch(q, x32, y32, 2.0, bias=5)
    assert isinstance(ev3, cl.Event)
    assert ev3 in y32.events
    assert poly_compiled.last_event is ev3
    ev3.wait()
    np.testing.assert_allclose(y32.get(), [7.0, 9.0, 11.0, 13.0], rtol=1e-6)

    # complex128 via Schedule.launch + read-only int64 promotion!
    xi64 = cla.to_device(q, np.array([1, 2, 3, 4], dtype=np.int64))
    yc128 = cla.zeros(q, 4, np.complex128)
    ev4 = poly_sched.launch(q, x=xi64, y=yc128, a=1.0 + 2.0j, bias=1)
    assert isinstance(ev4, cl.Event)
    assert ev4 in yc128.events
    ev4.wait()
    np.testing.assert_allclose(
        yc128.get(), (1.0 + 2.0j) * np.array([1, 2, 3, 4]) + 1.0, rtol=1e-12
    )


def test_launch_auto_events_chaining_on_ooo_queue(cl_ctx) -> None:
    import pyopencl as cl
    import pyopencl.array as cla

    ooo_q = cl.CommandQueue(
        cl_ctx,
        properties=cl.command_queue_properties.OUT_OF_ORDER_EXEC_MODE_ENABLE,
    )
    spec = scale_add.specialize(T=np.float64, bias=1)
    sched = Schedule(spec, target="opencl").on_groups(spec.i)
    compiled = sched.compiled(cl_ctx)

    n = 256
    host_x = np.linspace(1.0, 10.0, n, dtype=np.float64)
    x_d = cla.to_device(ooo_q, host_x)
    y_d = cla.zeros(ooo_q, n, np.float64)
    z_d = cla.zeros(ooo_q, n, np.float64)
    w_d = cla.zeros(ooo_q, n, np.float64)

    # Producer -> Consumer -> Consumer with NO explicit wait_for!
    # auto_events=True automatically chains via cla.Array.events without duplicating!
    e1 = compiled.launch(ooo_q, x=x_d, y=y_d, a=2.0)
    assert isinstance(e1, cl.Event) and y_d.events.count(e1) == 1
    e2 = sched.launch(ooo_q, x=y_d, y=z_d, a=3.0)
    assert isinstance(e2, cl.Event) and z_d.events.count(e2) == 1
    e3 = compiled.launch(ooo_q, x=z_d, y=w_d, a=0.5)
    assert isinstance(e3, cl.Event) and w_d.events.count(e3) == 1
    e3.wait()

    expected = 0.5 * (3.0 * (2.0 * host_x + 1.0) + 1.0) + 1.0
    np.testing.assert_allclose(w_d.get(queue=ooo_q), expected, rtol=1e-12)

    # Verify auto_events=True forwards arg .events to contract checks while
    # auto_events=False forwards only explicit wait_for
    seen_contract_waits: list[Any] = []
    orig_for_call = compiled._contract.for_call

    def spy_for_call(*, queue=None, wait_for=None):
        seen_contract_waits.append(list(wait_for) if wait_for is not None else None)
        return orig_for_call(queue=queue, wait_for=wait_for)

    compiled._contract.for_call = spy_for_call
    try:
        marker_in = cl.enqueue_marker(ooo_q)
        w_d.add_event(marker_in)
        out_auto = cla.zeros(ooo_q, n, np.float64)
        e_auto = compiled.launch(ooo_q, x=w_d, y=out_auto, a=1.0, auto_events=True)
        assert marker_in in (seen_contract_waits[-1] or ())
        e_auto.wait()

        out_manual = cla.zeros(ooo_q, n, np.float64)
        explicit_ev = cl.enqueue_marker(ooo_q)
        e_manual = compiled.launch(
            ooo_q,
            x=w_d,
            y=out_manual,
            a=1.0,
            wait_for=explicit_ev,
            auto_events=False,
        )
        assert isinstance(e_manual, cl.Event)
        assert seen_contract_waits[-1] == [explicit_ev]
        assert marker_in not in seen_contract_waits[-1]
        e_manual.wait()
        np.testing.assert_allclose(
            out_manual.get(queue=ooo_q), expected + 1.0, rtol=1e-12
        )
    finally:
        compiled._contract.for_call = orig_for_call

    # Verify _collect_arg_events handles sequences/tuples of device arrays
    from loopty.backends.compiled import _collect_arg_events

    collected: list[object] = []
    _collect_arg_events({"seq": (x_d, [y_d, z_d])}, collected)
    assert e1 in collected and e2 in collected


def test_launch_ragged_rows_input_and_output_events(cl_ctx) -> None:
    import pyopencl as cl
    import pyopencl.array as cla

    ooo_q = cl.CommandQueue(
        cl_ctx,
        properties=cl.command_queue_properties.OUT_OF_ORDER_EXEC_MODE_ENABLE,
    )
    sched = Schedule(ragged_scale, target="opencl").on_groups(ragged_scale.r)

    cnt_h = np.array([2, 0, 3, 1], dtype=np.int64)
    off_h = np.array([0, 2, 2, 5, 6], dtype=np.int32)
    src_h = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64)

    cnt_d = cla.to_device(ooo_q, cnt_h)
    off_d = cla.to_device(ooo_q, off_h)
    src_d = cla.to_device(ooo_q, src_h)
    dst_d = cla.zeros(ooo_q, len(src_h), np.float64)
    row_sum_d = cla.zeros(ooo_q, len(cnt_h), np.float64)

    # Launch with Rows input AND Rows output on OOO queue with zero explicit wait_for
    evt = sched.launch(
        ooo_q,
        cnt=cnt_d,
        src=Rows(src_d, offsets=off_d),
        dst=Rows(dst_d, offsets=off_d),
        row_sum=row_sum_d,
        checking_once=("cnt", "src"),
    )
    assert isinstance(evt, cl.Event)
    # Output event attached to both dense output AND ragged Rows.values output!
    assert evt in row_sum_d.events
    assert evt in dst_d.events
    evt.wait()

    np.testing.assert_allclose(dst_d.get(queue=ooo_q), 3.0 * src_h)
    np.testing.assert_allclose(row_sum_d.get(queue=ooo_q), [3.0, 0.0, 12.0, 6.0])


def test_launch_multiphase_plan_monomorphic_and_polymorphic(cl_ctx) -> None:
    import pyopencl as cl
    import pyopencl.array as cla

    ooo_q = cl.CommandQueue(
        cl_ctx,
        properties=cl.command_queue_properties.OUT_OF_ORDER_EXEC_MODE_ENABLE,
    )

    base = Schedule(mp_prog, target="opencl")
    plan = (
        launch_plan(base, after=mp_prog.mp_reduce)
        .schedule_phase(0, lambda s: s.on_groups(mp_prog.mp_reduce.b))
        .schedule_phase(1, lambda s: s.on_groups(mp_prog.mp_gather.t))
    )

    nb, m, nt = 5, 4, 8
    x_h = np.arange(nb * m, dtype=np.float64).reshape(nb, m)
    tgt_h = np.array([0, 4, 2, 1, 3, 0, 2, 4], dtype=np.int32)

    x_d = cla.to_device(ooo_q, x_h)
    tgt_d = cla.to_device(ooo_q, tgt_h)
    mid_d = cla.zeros(ooo_q, nt, np.float64)
    final_d = cla.zeros(ooo_q, nt, np.float64)

    # 1. Polymorphic LaunchPlan.launch chains into a downstream consumer automatically
    ev_mp = plan.launch(
        ooo_q,
        x=x_d,
        tgt_box=tgt_d,
        out=mid_d,
        double=True,
        checking_once=("tgt_box",),
    )
    assert isinstance(ev_mp, cl.Event)
    assert ev_mp in mid_d.events

    # Downstream consumer kernel reads mid_d with NO explicit wait_for
    consumer = Schedule(scale_add, target="opencl").on_groups(scale_add.i)
    ev_cons = consumer.launch(ooo_q, x=mid_d, y=final_d, a=0.5, bias=10)
    assert isinstance(ev_cons, cl.Event)
    assert ev_cons in final_d.events
    ev_cons.wait()

    expected_mid = 2.0 * x_h.sum(axis=1)[tgt_h]
    np.testing.assert_allclose(mid_d.get(queue=ooo_q), expected_mid, rtol=1e-12)
    np.testing.assert_allclose(
        final_d.get(queue=ooo_q), 0.5 * expected_mid + 10.0, rtol=1e-12
    )

    # 2. Monomorphic _MultiPhaseCompiled.launch (positional args)
    mono_plan = plan.specialize({T: np.float64}, double=False)
    mono_runner = mono_plan.compiled(cl_ctx)
    out2 = cla.zeros(ooo_q, nt, np.float64)
    ev_mono = mono_runner.launch(ooo_q, x_d, tgt_d, out2)
    assert isinstance(ev_mono, cl.Event)
    assert ev_mono in out2.events
    assert mono_runner.last_event is ev_mono
    ev_mono.wait()
    np.testing.assert_allclose(
        out2.get(queue=ooo_q), x_h.sum(axis=1)[tgt_h], rtol=1e-12
    )


def test_concurrent_multithreaded_last_event_and_launch(cl_ctx) -> None:
    import pyopencl as cl
    import pyopencl.array as cla

    spec = scale_add.specialize(T=np.float64, bias=1)
    sched = Schedule(spec, target="opencl").on_groups(spec.i)
    compiled = sched.compiled(cl_ctx)

    poly_sched = Schedule(scale_add, target="opencl").on_groups(scale_add.i)
    poly_compiled = poly_sched.compiled(cl_ctx)

    mp_plan = (
        launch_plan(Schedule(mp_prog, target="opencl"), after=mp_prog.mp_reduce)
        .schedule_phase(0, lambda s: s.on_groups(mp_prog.mp_reduce.b))
        .schedule_phase(1, lambda s: s.on_groups(mp_prog.mp_gather.t))
        .specialize({T: np.float64}, double=False)
    )
    mp_runner = mp_plan.compiled(cl_ctx)

    n_threads = 6
    barrier = threading.Barrier(n_threads)
    seen_events: dict[int, list[int]] = {}
    lock = threading.Lock()

    def worker(tid: int) -> None:
        q = cl.CommandQueue(cl_ctx)
        xh = np.arange(64, dtype=np.float64) + tid * 10.0
        x_d = cla.to_device(q, xh)
        y1_d = cla.zeros(q, 64, np.float64)
        y2_d = cla.zeros(q, 64, np.float64)
        y3_d = cla.zeros(q, 64, np.float64)

        nb, m, nt = 4, 3, 6
        mx_h = np.arange(nb * m, dtype=np.float64).reshape(nb, m) + tid
        tgt_h = np.array([0, 1, 2, 3, 1, 0], dtype=np.int32)
        mx_d = cla.to_device(q, mx_h)
        tgt_d = cla.to_device(q, tgt_h)
        mp_out = cla.zeros(q, nt, np.float64)

        thread_ev_ptrs: list[int] = []
        barrier.wait()

        for step in range(5):
            a = float(tid + step + 1)

            # 1. Legacy __call__ -> thread-local last_event must not be clobbered!
            out = compiled(queue=q, x=x_d, y=y1_d, a=a)
            ev_legacy = compiled.last_event
            assert out["y"] is y1_d
            assert isinstance(ev_legacy, cl.Event)
            thread_ev_ptrs.append(ev_legacy.int_ptr)
            ev_legacy.wait()
            np.testing.assert_allclose(y1_d.get(queue=q), a * xh + 1.0, rtol=1e-12)

            # 2. Direct compiled.launch(...)
            ev_direct = compiled.launch(q, x_d, y2_d, a)
            assert isinstance(ev_direct, cl.Event)
            assert compiled.last_event is ev_direct
            ev_direct.wait()
            np.testing.assert_allclose(y2_d.get(queue=q), a * xh + 1.0, rtol=1e-12)

            # 3. Polymorphic compiled.launch(...)
            ev_poly = poly_compiled.launch(q, x=x_d, y=y3_d, a=a, bias=2)
            assert isinstance(ev_poly, cl.Event)
            assert poly_compiled.last_event is ev_poly
            ev_poly.wait()
            np.testing.assert_allclose(y3_d.get(queue=q), a * xh + 2.0, rtol=1e-12)

            # 4. Multi-phase _MultiPhaseCompiled.launch(...)
            ev_mp = mp_runner.launch(q, x=mx_d, tgt_box=tgt_d, out=mp_out)
            assert isinstance(ev_mp, cl.Event)
            assert mp_runner.last_event is ev_mp
            ev_mp.wait()
            np.testing.assert_allclose(
                mp_out.get(queue=q), mx_h.sum(axis=1)[tgt_h], rtol=1e-12
            )

        with lock:
            seen_events[tid] = thread_ev_ptrs

    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        futures = [pool.submit(worker, tid) for tid in range(n_threads)]
        for fut in futures:
            fut.result()

    # Every thread observed distinct cl.Event objects across all launches
    assert len(seen_events) == n_threads
    assert all(len(ptrs) == 5 for ptrs in seen_events.values())


def test_device_buffer_keyed_checking_once_invalidate_and_gc(
    cl_ctx, monkeypatch
) -> None:
    import pyopencl as cl
    import pyopencl.array as cla

    import loopty.backends.device_contract as dc

    q = cl.CommandQueue(cl_ctx)
    sched = Schedule(gather_vals, target="opencl").on_groups(gather_vals.i)

    check_count = 0
    orig_check_elements = dc._check_elements

    def spy_check_elements(pending, name, typ, value, sizes, extents):
        nonlocal check_count
        if name in ("idx", "col_idx"):
            check_count += 1
        return orig_check_elements(pending, name, typ, value, sizes, extents)

    monkeypatch.setattr(dc, "_check_elements", spy_check_elements)

    x_d = cla.to_device(q, np.arange(10, dtype=np.float64))
    idx_d = cla.to_device(q, np.array([0, 2, 4, 6, 8, 1], dtype=np.int32))
    y_d = cla.zeros(q, 4, np.float64)

    # 1. First Schedule.launch checks idx_d[:4]
    ev = sched.launch(q, x=x_d, idx=idx_d[:4], y=y_d, checking_once=("idx",))
    ev.wait()
    assert check_count == 1
    np.testing.assert_allclose(y_d.get(), [0.0, 2.0, 4.0, 6.0])

    # 2. Second Schedule.launch skips re-checking
    ev = sched.launch(q, x=x_d, idx=idx_d[:4], y=y_d, checking_once=("idx",))
    ev.wait()
    assert check_count == 1

    # 3. Brand-new Schedule (no cached Compiled!) STILL skips re-checking!
    fresh_sched = Schedule(gather_vals, target="opencl").on_groups(gather_vals.i)
    ev = fresh_sched.launch(q, x=x_d, idx=idx_d[:4], y=y_d, checking_once=("idx",))
    ev.wait()
    assert check_count == 1

    # 4. Different kernel with identical Fin[m] contract STILL reuses buffer proof!
    other_sched = Schedule(gather_vals_scaled, target="opencl").on_groups(
        gather_vals_scaled.i
    )
    ev = other_sched.launch(
        q, x=x_d, col_idx=idx_d[:4], y=y_d, checking_once=("col_idx",)
    )
    ev.wait()
    assert check_count == 1
    np.testing.assert_allclose(y_d.get(), [0.0, 4.0, 8.0, 12.0])

    # 5. Different offset slice triggers a fresh check, then caches it too
    ev = sched.launch(q, x=x_d, idx=idx_d[1:5], y=y_d, checking_once=("idx",))
    ev.wait()
    assert check_count == 2
    ev = sched.launch(q, x=x_d, idx=idx_d[1:5], y=y_d, checking_once=("idx",))
    ev.wait()
    assert check_count == 2

    # 6. Shrinking bounds m=5 forces re-check and catches idx_d[3] == 6 >= 5
    short_x = cla.to_device(q, np.arange(5, dtype=np.float64))
    with pytest.raises(ValueError, match="not a value of Fin"):
        sched.launch(q, x=short_x, idx=idx_d[:4], y=y_d, checking_once=("idx",))
    assert check_count == 3

    # 7. Mutate idx_d in place + invalidate_checked(idx_d) catches invalid index!
    bad_val = np.array([99], dtype=np.int32)
    cl.enqueue_copy(q, idx_d.base_data, bad_val).wait()
    invalidate_checked(idx_d)
    with pytest.raises(ValueError, match="not a value of Fin"):
        sched.launch(q, x=x_d, idx=idx_d[:4], y=y_d, checking_once=("idx",))
    assert check_count == 4

    # Restore valid value, re-verify, then test invalidate_checked(raw cl.Buffer)
    cl.enqueue_copy(q, idx_d.base_data, np.array([0], dtype=np.int32)).wait()
    ev = sched.launch(q, x=x_d, idx=idx_d[:4], y=y_d, checking_once=("idx",))
    ev.wait()
    assert check_count == 5
    cl.enqueue_copy(q, idx_d.base_data, bad_val).wait()
    invalidate_checked(idx_d.base_data)
    with pytest.raises(ValueError, match="not a value of Fin"):
        sched.launch(q, x=x_d, idx=idx_d[:4], y=y_d, checking_once=("idx",))
    assert check_count == 6

    # 8. Sub-buffer invalidation via invalidate_checked(parent_buf)
    align = max(q.device.mem_base_addr_align // 8, 128)
    parent = cla.to_device(
        q, np.zeros(align // 4 + 8, dtype=np.int32)
    )
    sub = parent.base_data.get_sub_region(align, 4 * 4)
    sub_arr = cla.Array(q, shape=(4,), dtype=np.int32, data=sub)
    ev = sched.launch(q, x=x_d, idx=sub_arr, y=y_d, checking_once=("idx",))
    ev.wait()
    assert check_count == 7
    ev = sched.launch(q, x=x_d, idx=sub_arr, y=y_d, checking_once=("idx",))
    ev.wait()
    assert check_count == 7
    # Mutate sub-buffer through parent and invalidate parent!
    cl.enqueue_copy(
        q, parent.base_data, np.array([77], dtype=np.int32), dst_offset=align
    ).wait()
    invalidate_checked(parent)
    with pytest.raises(ValueError, match="not a value of Fin"):
        sched.launch(q, x=x_d, idx=sub_arr, y=y_d, checking_once=("idx",))
    assert check_count == 8

    # 9. Weak eviction on GC: freeing a buffer evicts its cached proofs cleanly!
    del parent, sub, sub_arr
    gc.collect()
    baseline_proofs = len(dc._BUFFER_PROOF_CACHE)
    baseline_tokens = len(dc._LIVE_DEVICE_TOKENS)

    def _use_ephemeral_buffer() -> None:
        ephemeral = cla.to_device(q, np.array([1, 2, 3, 4], dtype=np.int32))
        e = sched.launch(q, x=x_d, idx=ephemeral, y=y_d, checking_once=("idx",))
        e.wait()
        assert len(dc._BUFFER_PROOF_CACHE) == baseline_proofs + 1
        assert len(dc._LIVE_DEVICE_TOKENS) == baseline_tokens + 1

    _use_ephemeral_buffer()
    gc.collect()
    assert len(dc._BUFFER_PROOF_CACHE) == baseline_proofs
    assert len(dc._LIVE_DEVICE_TOKENS) == baseline_tokens


def test_schedule_and_plan_launch_weak_context_eviction() -> None:
    cl = pytest.importorskip("pyopencl")
    import pyopencl.array as cla

    spec = scale_add.specialize(T=np.float64, bias=0)
    sched = Schedule(spec, target="opencl").on_groups(spec.i)
    mp_plan = (
        launch_plan(Schedule(mp_prog, target="opencl"), after=mp_prog.mp_reduce)
        .schedule_phase(0, lambda s: s.on_groups(mp_prog.mp_reduce.b))
        .schedule_phase(1, lambda s: s.on_groups(mp_prog.mp_gather.t))
        .specialize({T: np.float64}, double=False)
    )

    def _run_on_tmp_ctx():
        tmp_ctx = cl.create_some_context(interactive=False)
        tmp_q = cl.CommandQueue(tmp_ctx)
        x_d = cla.to_device(tmp_q, np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64))
        y_d = cla.zeros(tmp_q, 4, np.float64)
        ev = sched.launch(tmp_q, x=x_d, y=y_d, a=2.0)
        ev.wait()
        np.testing.assert_allclose(y_d.get(queue=tmp_q), [2.0, 4.0, 6.0, 8.0])

        mx_d = cla.to_device(tmp_q, np.ones((2, 3), dtype=np.float64))
        tgt_d = cla.to_device(tmp_q, np.array([0, 1], dtype=np.int32))
        out_d = cla.zeros(tmp_q, 2, np.float64)
        ev2 = mp_plan.launch(tmp_q, x=mx_d, tgt_box=tgt_d, out=out_d)
        ev2.wait()
        np.testing.assert_allclose(out_d.get(queue=tmp_q), [3.0, 3.0])

        return weakref.ref(tmp_ctx)

    ctx_ref = _run_on_tmp_ctx()
    gc.collect()
    assert ctx_ref() is None


# }}}
