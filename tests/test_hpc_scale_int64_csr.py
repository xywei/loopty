"""Tests for #950: int64 CSR row_ptr default + polymorphic int32/int64 Fin/col_idx."""

from __future__ import annotations

import numpy as np
import pytest
from lanky.prelude import Int, Nat, Real

from loopty import (
    Arr,
    Distinct,
    Fin,
    Ragged,
    Rows,
    Schedule,
    emit_code,
    kernel,
    reduce_sum,
)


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
def csr_row_lengths_count_free(
    val: Arr[Fin[n], Ragged["csr"], Real],  # noqa: F821, UP037
    lengths: Arr[Fin[n], Int],  # noqa: F821
    first_val: Arr[Fin[1], Real],
):
    """Read row lengths directly from int64 CSR row_ptr and row 0's first entry."""
    for r in lengths.dom:
        lengths[r] = val.dom[r].size
        if r == 0:
            if val.dom[r].size > 0:
                first_val[0] = val[r, 0]


@kernel
def csr_row_lengths_explicit(
    starts: Arr[Fin[n + 1], Nat],  # noqa: F821
    lengths: Arr[Fin[n], Int],  # noqa: F821
):
    for r in lengths.dom:
        lengths[r] = starts[r + 1] - starts[r]


@kernel
def wide_fin_copy(
    idx: Arr[Fin[n], Fin[2**48]],  # noqa: F821
    out: Arr[Fin[n], Int],  # noqa: F821
):
    for i in out.dom:
        out[i] = idx[i]


@kernel
def scatter_distinct_wide(
    dst: Arr[Fin[n], Distinct[Fin[m]]],  # noqa: F821
    src: Arr[Fin[n], Real],  # noqa: F821
    out: Arr[Fin[m], Real],  # noqa: F821
):
    for i in dst.dom:
        out[dst[i]] = src[i]


def test_ragged_csr_row_ptr_lowers_to_int64_by_default_across_c_opencl_cuda() -> None:
    c_code = emit_code(Schedule(csr_spmv, target="c"))
    assert "int64_t const *__restrict__ off_csr" in c_code
    assert "int32_t const *__restrict__ col" in c_code

    ocl_sched = Schedule(csr_spmv, target="opencl").on_groups(csr_spmv.r)
    ocl_code = emit_code(ocl_sched)
    assert "long const *__restrict__ off_csr" in ocl_code
    assert "int const *__restrict__ col" in ocl_code

    cuda_sched = Schedule(csr_spmv, target="cuda").on_groups(csr_spmv.r)
    cuda_code = emit_code(cuda_sched)
    assert (
        "long long const *__restrict__ off_csr" in cuda_code
        or "int64_t const *__restrict__ off_csr" in cuda_code
        or "long const *__restrict__ off_csr" in cuda_code
    )


def test_native_c_polymorphic_int32_and_int64_fin_and_csr_offsets() -> None:
    fn = Schedule(csr_spmv, target="c").compile_c()
    # Base kernel uses int64_t row_ptr and int32_t col_idx
    assert "int64_t const *__restrict__ off_csr" in fn.c_source
    assert "int32_t const *__restrict__ col" in fn.c_source

    val = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    x = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    expected = np.array([70.0, 0.0, 380.0], dtype=np.float64)

    # Small/medium int32 col + int64 offsets: zero variant builds
    col32 = np.array([0, 2, 1, 2, 3], dtype=np.int32)
    off64 = np.array([0, 2, 2, 5], dtype=np.int64)
    y = np.zeros(3, dtype=np.float64)
    fn(col=Rows(col32, offsets=off64), val=Rows(val, offsets=off64), x=x, y=y)
    np.testing.assert_allclose(y, expected)
    assert fn._variants == {}

    # Large int64 col + int64 offsets: lazily builds int64 col variant, zero-copy
    col64 = np.array([0, 2, 1, 2, 3], dtype=np.int64)
    y64 = np.zeros(3, dtype=np.float64)
    fn(col=Rows(col64, offsets=off64), val=Rows(val, offsets=off64), x=x, y=y64)
    np.testing.assert_allclose(y64, expected)
    assert len(fn._variants) == 1
    variant = next(iter(fn._variants.values()))
    assert "int64_t const *__restrict__ col" in variant.c_source

    # bind() works zero-copy with int64 col AND int64 offsets
    y_bind = np.zeros(3, dtype=np.float64)
    bound = fn.bind(
        col=Rows(col64, offsets=off64), val=Rows(val, offsets=off64), x=x, y=y_bind
    )
    bound()
    np.testing.assert_allclose(y_bind, expected)

    # Also supports legacy int32 offsets on count-free CSR seamlessly
    off32 = np.array([0, 2, 2, 5], dtype=np.int32)
    y32 = np.zeros(3, dtype=np.float64)
    fn(col=Rows(col32, offsets=off32), val=Rows(val, offsets=off32), x=x, y=y32)
    np.testing.assert_allclose(y32, expected)


def test_native_c_wide_int64_fin_values_past_2_31_no_overflow() -> None:
    fn = Schedule(wide_fin_copy, target="c").compile_c()
    big = np.array([0, 2**31 - 1, 2**31, 2**31 + 17, 2**40 + 12345], dtype=np.int64)
    out = np.zeros(big.size, dtype=np.int64)
    fn(idx=big, out=out)
    np.testing.assert_array_equal(out, big)

    # Distinct scatter still catches duplicates for both int32 and int64
    sc = Schedule(scatter_distinct_wide, target="c").compile_c()
    for dt in (np.int32, np.int64):
        out_s = np.zeros(5, dtype=np.float64)
        sc(
            dst=np.array([4, 1, 3], dtype=dt),
            src=np.array([1.0, 2.0, 3.0], dtype=np.float64),
            out=out_s,
        )
        np.testing.assert_allclose(out_s, [0.0, 2.0, 0.0, 3.0, 1.0])


def test_over_2_31_int64_csr_offsets_execute_without_wrapping_native_c() -> None:
    # Offsets well past 2^31 - 1 (2,147,483,647)
    big_offsets = np.array(
        [0, 1, 2**31 + 17, 2**31 + 25, 2**33 + 100], dtype=np.int64
    )
    expected_lengths = np.diff(big_offsets)

    # 1. Explicit starts: Arr[Fin[n + 1], Nat]
    fn_exp = Schedule(csr_row_lengths_explicit, target="c").compile_c()
    out_exp = np.zeros(4, dtype=np.int64)
    fn_exp(starts=big_offsets, lengths=out_exp)
    np.testing.assert_array_equal(out_exp, expected_lengths)

    # 2. Count-free Ragged["csr"] with synthetic int64_t off_csr
    fn_cf = Schedule(csr_row_lengths_count_free, target="c").compile_c(
        check_contract=False
    )
    assert "int64_t const *__restrict__ off_csr" in fn_cf.c_source
    row0_val = np.array([42.5], dtype=np.float64)
    out_cf = np.zeros(4, dtype=np.int64)
    first_val = np.zeros(1, dtype=np.float64)
    fn_cf(
        val=Rows(row0_val, offsets=big_offsets),
        lengths=out_cf,
        first_val=first_val,
    )
    np.testing.assert_array_equal(out_cf, expected_lengths)
    assert first_val[0] == 42.5


def test_over_2_31_int64_csr_offsets_opencl() -> None:
    cl = pytest.importorskip("pyopencl")
    import pyopencl.array as cla

    try:
        ctx = cl.create_some_context(interactive=False)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"no OpenCL device: {exc}")
    q = cl.CommandQueue(ctx)

    sched = Schedule(csr_row_lengths_explicit, target="opencl").on_groups(
        csr_row_lengths_explicit.r
    )
    call = sched.compiled(q)
    big_offsets = np.array(
        [0, 1, 2**31 + 17, 2**31 + 25, 2**33 + 100], dtype=np.int64
    )
    starts_d = cla.to_device(q, big_offsets)
    out_d = cla.zeros(q, 4, np.int64)
    call(starts=starts_d, lengths=out_d)
    np.testing.assert_array_equal(out_d.get(), np.diff(big_offsets))
