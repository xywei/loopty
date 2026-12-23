"""Tests for automatic ``int32 | int64`` index-width polymorphism (PR-U2).

Any ``Arr[..., Fin[m]]`` or ``Arr[..., Distinct[Fin[m]]]`` (dense, ragged CSR,
input, or output) seamlessly accepts either ``np.int32`` or ``np.int64`` at
launch time via lazy, thread-safe variant specialization on both C and OpenCL.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from lanky.prelude import Int, Nat, Real

import loopty.backends.compiled as compiled_mod
from loopty import (
    Arr,
    Const,
    Distinct,
    DType,
    Fin,
    Ragged,
    Rows,
    Schedule,
    kernel,
    let,
    program,
    reduce_sum,
)
from loopty.pipeline.launches import launch_plan

pytest.importorskip("loopy")

T = DType("T", default=Real, kind="inexact")


# {{{ kernels


@kernel
def gather_1d(
    idx: Arr[Fin[n], Fin[m]],  # noqa: F821
    src: Arr[Fin[m], Real],  # noqa: F821
    out: Arr[Fin[n], Real],  # noqa: F821
):
    for i in out.dom:
        out[i] = src[idx[i]]


@kernel
def gather_2d(
    idx: Arr[Fin[n], Fin[m]],  # noqa: F821
    src: Arr[Fin[m], Fin[k], Real],  # noqa: F821
    out: Arr[Fin[n], Fin[k], Real],  # noqa: F821
):
    for i in out.dom:
        for j in out.dom[i]:
            out[i, j] = src[idx[i], j]


@kernel
def scatter_distinct(
    dst: Arr[Fin[n], Distinct[Fin[m]]],  # noqa: F821
    src: Arr[Fin[n], Real],  # noqa: F821
    out: Arr[Fin[m], Real],  # noqa: F821
):
    for i in dst.dom:
        out[dst[i]] = src[i]


@kernel
def inverse_id_map(
    mapped: Arr[Fin[n], Distinct[Fin[m]]],  # noqa: F821
    inv_ids: Arr[Fin[m], Fin[n]],  # noqa: F821
):
    for i in mapped.dom:
        inv_ids[mapped[i]] = i


@kernel
def csr_spmv(
    col: Arr[Fin[n], Ragged["csr"], Fin[m]],  # noqa: F821, UP037
    val: Arr[Fin[n], Ragged["csr"], Real],  # noqa: F821, UP037
    x: Arr[Fin[m], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for r in y.dom:
        y[r] = reduce_sum(val[r, j] * x[col[r, j]] for j in val.dom[r])


@kernel
def poly_gather(
    idx: Arr[Fin[n], Fin[m]],  # noqa: F821
    src: Arr[Fin[m], T],  # noqa: F821
    out: Arr[Fin[n], T],  # noqa: F821
    scale: T,
    add_one: Const[bool] = False,
):
    for i in out.dom:
        val = let(src[idx[i]])
        out[i] = scale * val + (1.0 if add_one else 0.0)


@kernel
def relabel_wide(
    idx: Arr[Fin[n], Fin[m]],  # noqa: F821
    out: Arr[Fin[n], Real],  # noqa: F821
):
    """Unconstrained ``m``: verifies 64-bit values >= 2**31 survive intact."""
    for i in out.dom:
        out[i] = 1.0 * idx[i]


@kernel
def strict_nat(
    c: Arr[Fin[n], Nat],  # noqa: F821
    out: Arr[Fin[n], Int],  # noqa: F821
):
    for i in out.dom:
        out[i] = c[i] + 1


@kernel
def scale_stage(
    tmp: Arr[Fin[n], Real],  # noqa: F821
    out: Arr[Fin[n], Real],  # noqa: F821
):
    for i in out.dom:
        out[i] = 2.0 * tmp[i]


@program
def two_stage_gather(idx, src, out):
    tmp = Arr.zeros_like(out)
    gather_1d(idx, src, tmp)
    scale_stage(tmp, out)


# }}}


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


# {{{ C host tests


def test_c_gather_int32_and_int64_on_same_compiled_and_launch() -> None:
    sched = Schedule(gather_1d, target="c")
    call = sched.compiled()
    src = np.array([10.0, 20.0, 30.0, 40.0, 50.0], dtype=np.float64)
    indices = [4, 1, 3, 0, 2, 1]
    expected = src[indices]

    # Same Compiled handle accepts both int32 and int64 seamlessly
    for dt in (np.int32, np.int64, np.int32, np.int64):
        idx = np.array(indices, dtype=dt)
        out = np.zeros(len(indices), dtype=np.float64)
        call(idx=idx, src=src, out=out)
        np.testing.assert_allclose(out, expected)

    # Same Schedule.launch(None, ...) handle accepts both int32 and int64
    for dt in (np.int32, np.int64):
        idx = np.array(indices, dtype=dt)
        out = np.zeros(len(indices), dtype=np.float64)
        sched.launch(None, idx, src, out)
        np.testing.assert_allclose(out, expected)

    # 2D gather
    call_2d = Schedule(gather_2d, target="c").compiled()
    src2 = np.arange(15, dtype=np.float64).reshape(5, 3)
    for dt in (np.int32, np.int64):
        idx = np.array(indices, dtype=dt)
        out2 = np.zeros((len(indices), 3), dtype=np.float64)
        call_2d(idx=idx, src=src2, out=out2)
        np.testing.assert_allclose(out2, src2[indices])


def test_c_scatter_distinct_and_output_index_array() -> None:
    # Distinct scatter
    call_sc = Schedule(scatter_distinct, target="c").compiled()
    src = np.array([1.5, 2.5, 3.5, 4.5], dtype=np.float64)
    dst_vals = [5, 1, 3, 0]
    expected_sc = np.zeros(6, dtype=np.float64)
    expected_sc[dst_vals] = src
    for dt in (np.int32, np.int64):
        out = np.zeros(6, dtype=np.float64)
        call_sc(dst=np.array(dst_vals, dtype=dt), src=src, out=out)
        np.testing.assert_allclose(out, expected_sc)

    # Output index array: inverse_id_map with all 4 combinations of (mapped, inv_ids)
    call_inv = Schedule(inverse_id_map, target="c").compiled()
    expected_inv = np.zeros(6, dtype=np.int64)
    for i, m in enumerate(dst_vals):
        expected_inv[m] = i
    for mapped_dt in (np.int32, np.int64):
        for inv_dt in (np.int32, np.int64):
            mapped = np.array(dst_vals, dtype=mapped_dt)
            inv = np.zeros(6, dtype=inv_dt)
            call_inv(mapped=mapped, inv_ids=inv)
            np.testing.assert_array_equal(inv, expected_inv.astype(inv_dt))


def test_c_csr_spmv_all_four_col_and_offset_combinations() -> None:
    call = Schedule(csr_spmv, target="c").compiled()
    val_arr = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    x = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    expected = np.array([70.0, 0.0, 380.0], dtype=np.float64)

    for col_dt in (np.int32, np.int64):
        for off_dt in (np.int32, np.int64):
            col = np.array([0, 2, 1, 2, 3], dtype=col_dt)
            off = np.array([0, 2, 2, 5], dtype=off_dt)
            y = np.zeros(3, dtype=np.float64)
            call(
                col=Rows(col, offsets=off),
                val=Rows(val_arr, offsets=off),
                x=x,
                y=y,
            )
            np.testing.assert_allclose(y, expected)

    # All-empty CSR with int64 col and int64 offsets
    empty_col = np.zeros(0, dtype=np.int64)
    empty_val = np.zeros(0, dtype=np.float64)
    zero_off = np.zeros(4, dtype=np.int64)
    y_empty = np.ones(3, dtype=np.float64)
    call(
        col=Rows(empty_col, offsets=zero_off),
        val=Rows(empty_val, offsets=zero_off),
        x=x,
        y=y_empty,
    )
    np.testing.assert_allclose(y_empty, 0.0)


def test_c_wide_int64_values_past_32bit_and_codegen() -> None:
    import loopy as lp

    from loopty.verify.isl_reading import declining

    call = Schedule(relabel_wide, target="c").compiled()
    big = np.array([0, 2**31 + 5, 2**40 + 7], dtype=np.int64)
    out = np.zeros(3, dtype=np.float64)
    call(idx=big, out=out)
    np.testing.assert_array_equal(out, big.astype(np.float64))

    # Inspect generated C code for 2D gather: int64 uses int64_t, int32 keeps int32_t
    sched_2d = Schedule(gather_2d, target="c")
    with declining():
        base_code = lp.generate_code_v2(sched_2d.kernel).device_code()
        wide_kernel = compiled_mod._with_variant(
            sched_2d.kernel, (), (), (("idx", np.dtype(np.int64)),)
        )
        wide_code = lp.generate_code_v2(wide_kernel).device_code()
    assert "int32_t const *__restrict__ idx" in base_code
    assert "int64_t const *__restrict__ idx" in wide_code


def test_c_polymorphic_and_prepare_with_int64_indices() -> None:
    call = Schedule(poly_gather, target="c").compiled()
    for val_dt, scale, add_one in (
        (np.float32, 2.0, False),
        (np.float64, -3.0, True),
    ):
        src = np.array([1, 2, 3, 4], dtype=val_dt)
        for idx_dt in (np.int32, np.int64):
            idx = np.array([3, 1, 0, 2, 3], dtype=idx_dt)
            out = np.zeros(5, dtype=val_dt)
            call(idx=idx, src=src, out=out, scale=scale, add_one=add_one)
            want = (scale * src[idx] + (1.0 if add_one else 0.0)).astype(val_dt)
            np.testing.assert_allclose(out, want, rtol=1e-6)

    # Compiled.prepare() on host with int64 index array
    c_gather = Schedule(gather_1d, target="c").compiled()
    idx64 = np.array([2, 0, 1], dtype=np.int64)
    src = np.array([10.0, 20.0, 30.0], dtype=np.float64)
    out = np.zeros(3, dtype=np.float64)
    step = c_gather.prepare(idx=idx64, src=src, out=out)
    np.testing.assert_allclose(out, [30.0, 10.0, 20.0])
    src[:] = [100.0, 200.0, 300.0]
    step()
    np.testing.assert_allclose(out, [300.0, 100.0, 200.0])


def test_c_checking_once_bounds_distinct_and_refusals() -> None:
    # 1. checking_once distinguishes int32 vs int64 buffers and same-buffer views
    call = Schedule(gather_1d, target="c").compiled().checking_once("idx")
    src = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    out = np.zeros(4, dtype=np.float64)
    idx32 = np.array([0, 1, 2, 3], dtype=np.int32)
    idx64 = np.array([3, 2, 1, 0], dtype=np.int64)

    call(idx=idx32, src=src, out=out)
    call(idx=idx32, src=src, out=out)
    assert call._contract.runs["idx"] == 1

    call(idx=idx64, src=src, out=out)
    call(idx=idx64, src=src, out=out)
    assert call._contract.runs["idx"] == 2

    # Same backing storage viewed as int32 vs int64: distinct proof signatures!
    raw = np.array([1, 0, 2, 0], dtype=np.int32)
    out4 = np.zeros(4, dtype=np.float64)
    call(idx=raw, src=src, out=out4)
    assert call._contract.runs["idx"] == 3
    as64 = raw.view(np.int64)  # holds [1, 2] on little-endian
    out2 = np.zeros(2, dtype=np.float64)
    call(idx=as64, src=src, out=out2)
    assert call._contract.runs["idx"] == 4
    call(idx=as64, src=src, out=out2)
    assert call._contract.runs["idx"] == 4

    # 2. Out-of-bounds caught for BOTH int32 and int64
    for dt in (np.int32, np.int64):
        with pytest.raises(ValueError, match="not a value of Fin"):
            call(idx=np.array([0, 4], dtype=dt), src=src, out=np.zeros(2))
        with pytest.raises(ValueError, match="not a value of Fin"):
            call(idx=np.array([-1, 0], dtype=dt), src=src, out=np.zeros(2))

    # 3. Duplicate Distinct caught for BOTH int32 and int64
    call_sc = Schedule(scatter_distinct, target="c").compiled().checking_once("dst")
    for dt in (np.int32, np.int64):
        with pytest.raises(ValueError, match="occurs in more than one cell"):
            call_sc(
                dst=np.array([2, 0, 2], dtype=dt),
                src=np.ones(3),
                out=np.zeros(4),
            )

    # 4. Unsupported index dtypes refused; Nat remains strict int64
    for bad_dt in (np.int16, np.uint8, np.float64):
        with pytest.raises(TypeError, match="holds "):
            call(idx=np.array([0, 1], dtype=bad_dt), src=src, out=np.zeros(2))

    call_nat = Schedule(strict_nat, target="c").compiled()
    with pytest.raises(TypeError, match="holds int32"):
        call_nat(c=np.array([1, 2], dtype=np.int32), out=np.zeros(2, dtype=np.int64))


def test_c_variant_cache_hits_and_thread_safety(monkeypatch) -> None:
    call = Schedule(gather_1d, target="c").compiled()
    src = np.arange(16, dtype=np.float64)
    orig = compiled_mod._with_variant
    builds: list[tuple] = []

    def spy(kernel, strided_ranks, offset_dtypes=(), index_dtypes=()):
        builds.append((strided_ranks, offset_dtypes, index_dtypes))
        return orig(kernel, strided_ranks, offset_dtypes, index_dtypes)

    monkeypatch.setattr(compiled_mod, "_with_variant", spy)

    # Default int32 uses base executor: 0 variant builds
    idx32 = np.arange(16, dtype=np.int32)[::-1].copy()
    for _ in range(3):
        out = np.zeros(16, dtype=np.float64)
        call(idx=idx32, src=src, out=out)
        np.testing.assert_allclose(out, src[idx32])
    assert len(builds) == 0

    # Concurrent mixed int32 and int64 calls: exactly ONE int64 variant build
    idx64 = idx32.astype(np.int64)

    def worker(k: int) -> None:
        idx = idx64 if k % 2 == 0 else idx32
        out = np.zeros(16, dtype=np.float64)
        call(idx=idx, src=src, out=out)
        np.testing.assert_allclose(out, src[idx])

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker, range(32)))

    assert len(builds) == 1
    assert builds[0][2] == (("idx", np.dtype(np.int64)),)


# }}}


# {{{ OpenCL PoCL tests


def test_opencl_gather_scatter_inv_map_and_launch(queue) -> None:
    import pyopencl.array as cla

    # 1. Gather on Compiled AND Schedule.launch with int32 & int64
    sched_g = Schedule(gather_1d, target="opencl").on_groups(gather_1d.i)
    call_g = sched_g.compiled(queue.context)
    src_h = np.array([10.0, 20.0, 30.0, 40.0, 50.0], dtype=np.float64)
    indices = [4, 0, 2, 1, 3, 2]
    expected = src_h[indices]
    src_d = cla.to_device(queue, src_h)

    for dt in (np.int32, np.int64, np.int32, np.int64):
        idx_d = cla.to_device(queue, np.array(indices, dtype=dt))
        out_d = cla.zeros(queue, len(indices), np.float64)
        call_g(queue=queue, idx=idx_d, src=src_d, out=out_d)
        np.testing.assert_allclose(out_d.get(), expected)

        out_l = cla.zeros(queue, len(indices), np.float64)
        ev = sched_g.launch(queue, idx_d, src_d, out_l)
        ev.wait()
        np.testing.assert_allclose(out_l.get(), expected)

    # 2. Strided & reversed int64 index view on OpenCL
    idx64_buf = cla.to_device(queue, np.array([0, 4, 1, 3, 2, 0], dtype=np.int64))
    out_rev = cla.zeros(queue, 3, np.float64)
    call_g(queue=queue, idx=idx64_buf[::-2], src=src_d, out=out_rev)
    np.testing.assert_allclose(out_rev.get(), src_h[[0, 3, 4]])

    # 3. Scatter (Distinct[Fin[m]])
    call_sc = (
        Schedule(scatter_distinct, target="opencl")
        .on_groups(scatter_distinct.i)
        .compiled(queue)
    )
    dst_vals = [5, 1, 3, 0]
    vals_h = np.array([1.5, 2.5, 3.5, 4.5], dtype=np.float64)
    vals_d = cla.to_device(queue, vals_h)
    expected_sc = np.zeros(6, dtype=np.float64)
    expected_sc[dst_vals] = vals_h
    for dt in (np.int32, np.int64):
        out_d = cla.zeros(queue, 6, np.float64)
        dst_d = cla.to_device(queue, np.array(dst_vals, dtype=dt))
        call_sc(dst=dst_d, src=vals_d, out=out_d)
        np.testing.assert_allclose(out_d.get(), expected_sc)

    # 4. Output index array: inverse_id_map across all 4 (mapped, inv) combinations
    call_inv = (
        Schedule(inverse_id_map, target="opencl")
        .on_groups(inverse_id_map.i)
        .compiled(queue)
    )
    expected_inv = np.zeros(6, dtype=np.int64)
    for i, m in enumerate(dst_vals):
        expected_inv[m] = i
    for mapped_dt in (np.int32, np.int64):
        for inv_dt in (np.int32, np.int64):
            mapped_d = cla.to_device(queue, np.array(dst_vals, dtype=mapped_dt))
            inv_d = cla.zeros(queue, 6, inv_dt)
            call_inv(mapped=mapped_d, inv_ids=inv_d)
            np.testing.assert_array_equal(inv_d.get(), expected_inv.astype(inv_dt))


def test_opencl_csr_spmv_all_four_combinations_and_wide_values(queue) -> None:
    import loopy as lp
    import pyopencl.array as cla

    from loopty.verify.isl_reading import declining

    sched = Schedule(csr_spmv, target="opencl").on_groups(csr_spmv.r)
    call = sched.compiled(queue)
    val_d = cla.to_device(queue, np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64))
    x_d = cla.to_device(queue, np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64))
    expected = np.array([70.0, 0.0, 380.0], dtype=np.float64)

    for col_dt in (np.int32, np.int64):
        for off_dt in (np.int32, np.int64):
            col_d = cla.to_device(queue, np.array([0, 2, 1, 2, 3], dtype=col_dt))
            off_d = cla.to_device(queue, np.array([0, 2, 2, 5], dtype=off_dt))
            y_d = cla.zeros(queue, 3, np.float64)
            call(
                col=Rows(col_d, offsets=off_d),
                val=Rows(val_d, offsets=off_d),
                x=x_d,
                y=y_d,
            )
            np.testing.assert_allclose(y_d.get(), expected)

    # Large 64-bit index values >= 2**31 on OpenCL without truncation
    call_w = (
        Schedule(relabel_wide, target="opencl")
        .on_groups(relabel_wide.i)
        .compiled(queue)
    )
    big = np.array([0, 2**31 + 5, 2**40 + 7], dtype=np.int64)
    out_d = cla.zeros(queue, 3, np.float64)
    call_w(idx=cla.to_device(queue, big), out=out_d)
    np.testing.assert_array_equal(out_d.get(), big.astype(np.float64))

    # Generated OpenCL code uses 64-bit long indexing for int64 variant
    sched_2d = Schedule(gather_2d, target="opencl").on_groups(gather_2d.i)
    with declining():
        base_cl = lp.generate_code_v2(sched_2d.kernel).device_code()
        wide_cl = lp.generate_code_v2(
            compiled_mod._with_variant(
                sched_2d.kernel, (), (), (("idx", np.dtype(np.int64)),)
            )
        ).device_code()
    assert "__global int const *__restrict__ idx" in base_cl
    assert "__global long const *__restrict__ idx" in wide_cl
    assert "as_long(" in wide_cl


def test_opencl_polymorphic_adaptive_and_multiphase(queue) -> None:
    import pyopencl.array as cla

    # 1. PolymorphicCompiled (DType + Const) with mixed int32/int64 indices
    poly_call = (
        Schedule(poly_gather, target="opencl")
        .on_groups(poly_gather.i)
        .compiled(queue.context)
    )
    for val_dt, scale, add_one in (
        (np.float32, 2.0, False),
        (np.complex128, 1.0 - 1.5j, True),
    ):
        src_h = np.array([1, 2, 3, 4], dtype=val_dt)
        src_d = cla.to_device(queue, src_h)
        for idx_dt in (np.int32, np.int64):
            idx_h = np.array([3, 0, 2, 1], dtype=idx_dt)
            idx_d = cla.to_device(queue, idx_h)
            out_d = cla.zeros(queue, 4, val_dt)
            poly_call(
                queue=queue,
                idx=idx_d,
                src=src_d,
                out=out_d,
                scale=scale,
                add_one=add_one,
            )
            want = (scale * src_h[idx_h] + (1.0 if add_one else 0.0)).astype(val_dt)
            np.testing.assert_allclose(out_d.get(), want, rtol=1e-6)

    # 2. AdaptiveCompiled (Schedule.parallel_for) with mixed int32/int64 indices
    adaptive_sched = Schedule(gather_2d, target="opencl").parallel_for(
        (gather_2d.i, gather_2d.j)
    )
    adaptive_call = adaptive_sched.compiled(queue)
    src2_h = np.arange(20, dtype=np.float64).reshape(5, 4)
    src2_d = cla.to_device(queue, src2_h)
    indices = [4, 2, 0, 3, 1, 2]
    for idx_dt in (np.int32, np.int64):
        idx_d = cla.to_device(queue, np.array(indices, dtype=idx_dt))
        out2_d = cla.zeros(queue, (len(indices), 4), np.float64)
        ev = adaptive_call.launch(queue, idx_d, src2_d, out2_d)
        ev.wait()
        np.testing.assert_allclose(out2_d.get(), src2_h[indices])

    # 3. Multi-phase LaunchPlan (_MultiPhaseCompiled) with int32 & int64 indices
    prog_sched = Schedule(two_stage_gather, target="opencl")
    plan = (
        launch_plan(prog_sched, after=(two_stage_gather.gather_1d,))
        .schedule_phase(0, lambda s: s.on_groups(two_stage_gather.gather_1d.i))
        .schedule_phase(1, lambda s: s.on_groups(two_stage_gather.scale_stage.i))
    )
    mp_call = plan.compiled(queue)
    src1_h = np.array([10.0, 20.0, 30.0, 40.0, 50.0], dtype=np.float64)
    src1_d = cla.to_device(queue, src1_h)
    for idx_dt in (np.int32, np.int64):
        idx_d = cla.to_device(queue, np.array(indices, dtype=idx_dt))
        out1_d = cla.zeros(queue, len(indices), np.float64)
        mp_call(idx=idx_d, src=src1_d, out=out1_d)
        np.testing.assert_allclose(out1_d.get(), 2.0 * src1_h[indices])


def test_opencl_checking_once_cache_hits_and_threads(queue, monkeypatch) -> None:
    import pyopencl as cl
    import pyopencl.array as cla

    # 1. checking_once distinguishes int32 vs int64 & catches errors in both widths
    call = (
        Schedule(gather_1d, target="opencl")
        .on_groups(gather_1d.i)
        .compiled(queue)
        .checking_once("idx")
    )
    src_d = cla.to_device(queue, np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64))
    out_d = cla.zeros(queue, 4, np.float64)
    idx32_d = cla.to_device(queue, np.array([0, 1, 2, 3], dtype=np.int32))
    idx64_d = cla.to_device(queue, np.array([3, 2, 1, 0], dtype=np.int64))

    call(idx=idx32_d, src=src_d, out=out_d)
    call(idx=idx32_d, src=src_d, out=out_d)
    assert call._contract.runs["idx"] == 1

    call(idx=idx64_d, src=src_d, out=out_d)
    call(idx=idx64_d, src=src_d, out=out_d)
    assert call._contract.runs["idx"] == 2

    # Same device buffer viewed as int32 vs int64
    raw_d = cla.to_device(queue, np.array([1, 0, 2, 0], dtype=np.int32))
    call(idx=raw_d, src=src_d, out=out_d)
    assert call._contract.runs["idx"] == 3
    view64_d = cla.Array(
        queue, shape=(2,), dtype=np.int64, data=raw_d.base_data
    )
    out2_d = cla.zeros(queue, 2, np.float64)
    call(idx=view64_d, src=src_d, out=out2_d)
    assert call._contract.runs["idx"] == 4
    call(idx=view64_d, src=src_d, out=out2_d)
    assert call._contract.runs["idx"] == 4

    # Out-of-bounds and duplicate Distinct errors in both int32 and int64
    for dt in (np.int32, np.int64):
        with pytest.raises(ValueError, match="not a value of Fin"):
            call(
                idx=cla.to_device(queue, np.array([0, 4], dtype=dt)),
                src=src_d,
                out=cla.zeros(queue, 2, np.float64),
            )
        with pytest.raises(ValueError, match="not a value of Fin"):
            call(
                idx=cla.to_device(queue, np.array([-1, 0], dtype=dt)),
                src=src_d,
                out=cla.zeros(queue, 2, np.float64),
            )

    call_sc = (
        Schedule(scatter_distinct, target="opencl")
        .on_groups(scatter_distinct.i)
        .compiled(queue)
        .checking_once("dst")
    )
    for dt in (np.int32, np.int64):
        with pytest.raises(ValueError, match="occurs in more than one cell"):
            call_sc(
                dst=cla.to_device(queue, np.array([1, 2, 1], dtype=dt)),
                src=cla.to_device(queue, np.ones(3, dtype=np.float64)),
                out=cla.zeros(queue, 4, np.float64),
            )

    # 2. Variant cache hit count & thread safety on OpenCL
    fresh_ctx = cl.create_some_context(interactive=False)
    call_mt = (
        Schedule(gather_1d, target="opencl")
        .on_groups(gather_1d.i)
        .compiled(fresh_ctx)
    )
    orig = compiled_mod._with_variant
    builds: list[tuple] = []

    def spy(kernel, strided_ranks, offset_dtypes=(), index_dtypes=()):
        builds.append((strided_ranks, offset_dtypes, index_dtypes))
        return orig(kernel, strided_ranks, offset_dtypes, index_dtypes)

    monkeypatch.setattr(compiled_mod, "_with_variant", spy)

    src_h = np.arange(16, dtype=np.float64)
    idx_h = np.arange(16, dtype=np.int32)[::-1].copy()

    def worker(k: int) -> None:
        q_local = cl.CommandQueue(fresh_ctx)
        dt = np.int64 if k % 2 == 0 else np.int32
        src_l = cla.to_device(q_local, src_h)
        idx_l = cla.to_device(q_local, idx_h.astype(dt))
        out_l = cla.zeros(q_local, 16, np.float64)
        ev = call_mt.launch(q_local, idx_l, src_l, out_l)
        ev.wait()
        np.testing.assert_allclose(out_l.get(), src_h[idx_h])

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(worker, range(18)))

    assert len(builds) == 1
    assert builds[0][2] == (("idx", np.dtype(np.int64)),)


# }}}
