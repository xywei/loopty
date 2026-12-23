"""Tests for count-free CSR via Ragged + Rows(values, offsets=starts)."""

from __future__ import annotations

import numpy as np
import pytest
from lanky.ledger import Status
from lanky.prelude import Nat, Real

from loopty import (
    Arr,
    DType,
    Fin,
    Ragged,
    Rows,
    Schedule,
    TraceError,
    decided_facts,
    kernel,
    program,
    reduce_sum,
)

T = DType("T", default=Real, kind="inexact")


@kernel
def csr_row_sum(
    val: Arr[Fin[n], Ragged, T],  # noqa: F821
    out: Arr[Fin[n], T],  # noqa: F821
):
    for r in out.dom:
        out[r] = reduce_sum(val[r, j] for j in val.dom[r])


@kernel
def csr_spmv_shared(
    col: Arr[Fin[n], Ragged["csr"], Fin[m]],  # noqa: F821, UP037
    val: Arr[Fin[n], Ragged["csr"], T],  # noqa: F821, UP037
    x: Arr[Fin[m], T],  # noqa: F821
    y: Arr[Fin[n], T],  # noqa: F821
):
    for r in y.dom:
        y[r] = reduce_sum(val[r, j] * x[col[r, j]] for j in val.dom[r])


@kernel
def csr_explicit_starts(
    starts: Arr[Fin[n + 1], Nat],  # noqa: F821
    val: Arr[Fin[n], Ragged[starts], Real],  # noqa: F821
    out: Arr[Fin[n], Real],  # noqa: F821
):
    for r in out.dom:
        out[r] = reduce_sum(val[r, j] for j in val.dom[r])


@kernel
def csr_scale_in_place_no_dense(
    a: Arr[Fin[n], Ragged["fam"], Real],  # noqa: F821, UP037
    b: Arr[Fin[n], Ragged["fam"], Real],  # noqa: F821, UP037
):
    """No dense array pins n; nrows must be inferred from len(offsets) - 1."""
    for r in a.dom:
        for j in a.dom[r]:
            b[r, j] = 3.0 * a[r, j]


@program
def csr_pipeline(col, val, x, y):
    scaled = Arr.zeros_like(x)
    csr_spmv_shared(col, val, x, y)
    _ = scaled


@program
def csr_spmv_then_double(col, val, x, y):
    csr_spmv_shared(col, val, x, y)


def test_arr_ragged_from_offsets() -> None:
    starts = np.array([0, 2, 2, 5], dtype=np.int32)
    vals = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    arr = Arr.ragged(offsets=starts, values=vals)
    assert arr.is_ragged
    assert arr.dom.size == 3
    np.testing.assert_array_equal(arr.offsets, [0, 2, 2, 5])
    np.testing.assert_array_equal(arr.counts, [2, 0, 3])
    assert arr[0, 1] == 2.0
    assert arr[2, 2] == 5.0

    zeros = Arr.ragged(offsets=starts, dtype=np.complex128)
    assert zeros.numpy().dtype == np.complex128
    assert zeros.numpy().shape == (5,)

    with pytest.raises(TypeError, match="either cnt or offsets"):
        Arr.ragged([2, 0, 3], offsets=starts)
    with pytest.raises(TypeError, match="requires cnt or offsets"):
        Arr.ragged()
    with pytest.raises(ValueError, match="start at 0"):
        Arr.ragged(offsets=[1, 3, 5])
    with pytest.raises(ValueError, match="non-decreasing"):
        Arr.ragged(offsets=[0, 3, 2, 5])


def test_count_free_ragged_facts_and_native_runs() -> None:
    for kern in (
        csr_row_sum,
        csr_spmv_shared,
        csr_explicit_starts,
        csr_scale_in_place_no_dense,
    ):
        term_facts = decided_facts(kern.term)
        assert all(f.status is not Status.REFUTED for f in term_facts)
        kern_facts = kern.facts()
        assert all(f.status is not Status.REFUTED for f in kern_facts)
        sched = Schedule(kern, target="c")
        assert sched.buildable == (True, "")
        assert all(f.status is not Status.REFUTED for f in sched.facts())

    # Native count-free execution
    starts = np.array([0, 2, 2, 5], dtype=np.int64)
    col = Arr.ragged(offsets=starts, values=np.array([0, 2, 1, 2, 3], dtype=np.int32))
    val = Arr.ragged(
        offsets=starts, values=np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    )
    x = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    y = np.zeros(3, dtype=np.float64)
    csr_spmv_shared(col, val, x, y)
    np.testing.assert_allclose(y, [70.0, 0.0, 380.0])

    # Explicit starts native run
    y_exp = np.zeros(3, dtype=np.float64)
    csr_explicit_starts(starts, val, y_exp)
    np.testing.assert_allclose(y_exp, [3.0, 0.0, 12.0])

    # No dense array pins n -> inferred from len(offsets) - 1
    out_rag = Arr.ragged(offsets=starts, dtype=np.float64)
    csr_scale_in_place_no_dense(val, out_rag)
    np.testing.assert_allclose(out_rag.numpy(), 3.0 * val.numpy())


def test_count_free_ragged_compiled_c_int32_and_int64_offsets() -> None:
    call = Schedule(csr_spmv_shared.specialize(T=np.float64), target="c").compiled()
    col_vals = np.array([0, 2, 1, 2, 3], dtype=np.int32)
    val_vals = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    x = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    for off_dtype in (np.int32, np.int64):
        starts = np.array([0, 2, 2, 5], dtype=off_dtype)
        y = np.zeros(3, dtype=np.float64)
        call(
            col=Rows(col_vals, offsets=starts),
            val=Rows(val_vals, offsets=starts),
            x=x,
            y=y,
        )
        np.testing.assert_allclose(y, [70.0, 0.0, 380.0])

    # No dense array pinning n on C compiled call
    call_nd = Schedule(csr_scale_in_place_no_dense, target="c").compiled()
    for off_dtype in (np.int32, np.int64):
        starts = np.array([0, 2, 2, 5], dtype=off_dtype)
        out_v = np.zeros(5, dtype=np.float64)
        call_nd(
            a=Rows(val_vals, offsets=starts),
            b=Rows(out_v, offsets=starts),
        )
        np.testing.assert_allclose(out_v, 3.0 * val_vals)


def test_count_free_ragged_in_program() -> None:
    starts = np.array([0, 2, 2, 5], dtype=np.int64)
    col = Arr.ragged(offsets=starts, values=np.array([0, 2, 1, 2, 3], dtype=np.int32))
    val = Arr.ragged(
        offsets=starts, values=np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    )
    x = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    y = np.zeros(3, dtype=np.float64)
    prog_spec = csr_spmv_then_double.specialize(T=np.float64)
    assert all(f.status is not Status.REFUTED for f in prog_spec.facts())
    Schedule(prog_spec, target="c").compiled()(
        col=Rows(col.numpy().astype(np.int32), offsets=starts),
        val=Rows(val.numpy(), offsets=starts),
        x=x,
        y=y,
    )
    np.testing.assert_allclose(y, [70.0, 0.0, 380.0])


def test_invalid_ragged_annotations_refused() -> None:
    @kernel
    def bad_1d(a: Arr[Ragged, Real]):  # noqa: F821
        for i in a.dom:
            a[i] = 0.0

    with pytest.raises(TraceError, match="two-axis ragged array"):
        _ = bad_1d.term


def test_count_free_ragged_opencl_int32_and_int64_offsets() -> None:
    cl = pytest.importorskip("pyopencl")
    import pyopencl.array as cla

    ctx = cl.create_some_context(interactive=False)
    q = cl.CommandQueue(ctx)

    # Polymorphic count-free CSR SpMV on OpenCL with int32 & int64 offsets
    sched = Schedule(csr_spmv_shared, target="opencl").on_groups(csr_spmv_shared.r)
    assert all(f.status is not Status.REFUTED for f in sched.facts())
    call = sched.compiled(ctx)

    col_h = np.array([0, 2, 1, 2, 3], dtype=np.int32)
    val_h = np.array([1.0 + 1j, 2.0, 3.0 - 1j, 4.0, 5.0 + 2j], dtype=np.complex128)
    x_h = np.array([10.0, 20.0 + 1j, 30.0, 40.0 - 2j], dtype=np.complex128)
    expected = np.array(
        [
            val_h[0] * x_h[0] + val_h[1] * x_h[2],
            0.0 + 0.0j,
            val_h[2] * x_h[1] + val_h[3] * x_h[2] + val_h[4] * x_h[3],
        ],
        dtype=np.complex128,
    )

    col_d = cla.to_device(q, col_h)
    val_d = cla.to_device(q, val_h)
    x_d = cla.to_device(q, x_h)

    for off_dtype in (np.int32, np.int64):
        starts_d = cla.to_device(q, np.array([0, 2, 2, 5], dtype=off_dtype))
        y_d = cla.zeros(q, 3, np.complex128)
        call(
            col=Rows(col_d, offsets=starts_d),
            val=Rows(val_d, offsets=starts_d),
            x=x_d,
            y=y_d,
        )
        np.testing.assert_allclose(y_d.get(), expected, rtol=1e-12)

    # Unsupported offset dtype (int16) is still refused
    bad_starts = cla.to_device(q, np.array([0, 2, 2, 5], dtype=np.int16))
    with pytest.raises(TypeError, match="offsets of col are int16"):
        call(
            col=Rows(col_d, offsets=bad_starts),
            val=Rows(val_d, offsets=bad_starts),
            x=x_d,
            y=cla.zeros(q, 3, np.complex128),
        )

    # nrows inference with NO dense array on OpenCL with int64 offsets
    sched_nd = Schedule(csr_scale_in_place_no_dense, target="opencl").on_groups(
        csr_scale_in_place_no_dense.r
    )
    call_nd = sched_nd.compiled(q)
    a_d = cla.to_device(q, np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64))
    b_d = cla.zeros(q, 5, np.float64)
    starts64_d = cla.to_device(q, np.array([0, 2, 2, 5], dtype=np.int64))
    call_nd(a=Rows(a_d, offsets=starts64_d), b=Rows(b_d, offsets=starts64_d))
    np.testing.assert_allclose(b_d.get(), [3.0, 6.0, 9.0, 12.0, 15.0])
