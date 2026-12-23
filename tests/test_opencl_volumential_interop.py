"""OpenCL device-slice views, dtypes, CSR layouts, and Volumential kernel patterns."""

# ruff: noqa: F821
from __future__ import annotations

import numpy as np
import pytest
from lanky.prelude import Complex, Fin, Nat, Real

from loopty import Arr, Distinct, Rows, Schedule, kernel, program, reduce_sum
from loopty.verify.oracle import IslOracle
from loopty.verify.typing import facts_for


@pytest.fixture(scope="module")
def queue():
    cl = pytest.importorskip("pyopencl")
    try:
        context = cl.create_some_context(interactive=False)
    except Exception as exc:  # noqa: BLE001 - no platform, no device
        pytest.skip(f"no OpenCL device: {exc}")
    made = cl.CommandQueue(context)
    if not made.device.double_fp_config:
        pytest.skip("the OpenCL device lacks binary64")
    return made


def _all_decided(kern) -> None:
    """Assert every obligation of ``kern`` is decided by type or by isl."""
    oracle = IslOracle()
    for fact in facts_for(kern.term):
        if fact.status.value == "decided":
            continue
        assert fact.status.value == "assumed", fact
        verdict = oracle.decide(fact.term)
        assert verdict.ok, f"{fact.kind}: {fact.statement} -> {verdict}"


# {{{ representative Volumential kernels


@kernel
def list4_geometry_apply(
    out: Arr[Fin[n_out_boxes], Fin[ncoeff], np.float64],
    weights: Arr[Fin[n_weights], np.float64],
    gather: Arr[Fin[n_src_rows], Fin[ncoarse], Fin[n_weights]],
    dst_box: Arr[Fin[n_rows], Distinct[Fin[n_out_boxes]]],
    pairs: Arr[Fin[n_rows], Nat],
    off: Arr[Fin[n_rows + 1], Nat],
    matrix_ids: Arr[Fin[n_rows], Fin[pairs], Fin[n_mats]],
    source_rows: Arr[Fin[n_rows], Fin[pairs], Fin[n_src_rows]],
    matrices: Arr[Fin[n_mats], Fin[ncoeff], Fin[ncoarse], np.float64],
):
    """Volumential list4_geometry_apply over a level's CSR pairs."""
    for row in dst_box.dom:
        for k in out.dom[0]:
            out[dst_box[row], k] = reduce_sum(
                matrices[matrix_ids[row, pair], k, c]
                * weights[gather[source_rows[row, pair], c]]
                for pair in matrix_ids.dom[row]
                for c in gather.dom[0]
            )


@kernel
def batched_matvec_f64_acc(
    x: Arr[Fin[n_src_boxes], Fin[n_in], np.float64],
    mat: Arr[Fin[n_out], Fin[n_in], np.float64],
    src_idx: Arr[Fin[n_boxes], Fin[n_src_boxes]],
    dst_idx: Arr[Fin[n_boxes], Distinct[Fin[n_dst_boxes]]],
    out: Arr[Fin[n_dst_boxes], Fin[n_out], np.float64],
):
    """Volumential batched_matvec (float64, in-place accumulate, Distinct scatter)."""
    for b in src_idx.dom:
        for r in mat.dom:
            out[dst_idx[b], r] = out[dst_idx[b], r] + reduce_sum(
                mat[r, c] * x[src_idx[b], c] for c in mat.dom[r]
            )


@kernel
def batched_matvec_c128_acc(
    x: Arr[Fin[n_src_boxes], Fin[n_in], np.complex128],
    mat: Arr[Fin[n_out], Fin[n_in], np.complex128],
    src_idx: Arr[Fin[n_boxes], Fin[n_src_boxes]],
    dst_idx: Arr[Fin[n_boxes], Distinct[Fin[n_dst_boxes]]],
    out: Arr[Fin[n_dst_boxes], Fin[n_out], np.complex128],
):
    """Volumential batched_matvec (complex128, in-place accumulate)."""
    for b in src_idx.dom:
        for r in mat.dom:
            out[dst_idx[b], r] = out[dst_idx[b], r] + reduce_sum(
                mat[r, c] * x[src_idx[b], c] for c in mat.dom[r]
            )


@kernel
def parity_batched_matvec_c128(
    x: Arr[Fin[n_src_boxes], Fin[n_in], np.complex128],
    row_cnt: Arr[Fin[n_out], Nat],
    mat_vals: Arr[Fin[n_out], Fin[row_cnt], np.complex128],
    col_idx: Arr[Fin[n_out], Fin[row_cnt], Fin[n_in]],
    src_idx: Arr[Fin[n_boxes], Fin[n_src_boxes]],
    dst_idx: Arr[Fin[n_boxes], Distinct[Fin[n_dst_boxes]]],
    out: Arr[Fin[n_dst_boxes], Fin[n_out], np.complex128],
):
    """Volumential parity_batched_matvec (sparse CSR rows per box, complex128)."""
    for b in src_idx.dom:
        for r in mat_vals.dom:
            out[dst_idx[b], r] = out[dst_idx[b], r] + reduce_sum(
                mat_vals[r, k] * x[src_idx[b], col_idx[r, k]]
                for k in mat_vals.dom[r]
            )


@kernel
def compressed_list1_csr(
    T: Arr[Fin[n_mats], Fin[n_q], Fin[n_q], np.float64],
    src: Arr[Fin[n_sboxes], Fin[n_q], np.float64],
    pairs: Arr[Fin[n_tboxes], Nat],
    pair_sbox: Arr[Fin[n_tboxes], Fin[pairs], Fin[n_sboxes]],
    pair_cid: Arr[Fin[n_tboxes], Fin[pairs], Fin[n_mats]],
    pair_scale: Arr[Fin[n_tboxes], Fin[pairs], np.float64],
    u_H: Arr[Fin[n_tboxes], Fin[n_q], np.float64],
):
    """Volumential compressed_list1_csr over target boxes."""
    for tbox in u_H.dom:
        for t in u_H.dom[tbox]:
            u_H[tbox, t] = u_H[tbox, t] + reduce_sum(
                T[pair_cid[tbox, p], s, t]
                * src[pair_sbox[tbox, p], s]
                * pair_scale[tbox, p]
                for p in pair_sbox.dom[tbox]
                for s in src.dom[0]
            )


@kernel
def tensor_contract_1d_f64(
    x: Arr[Fin[n_outer], Fin[n_in], Fin[n_inner], np.float64],
    mat: Arr[Fin[n_out], Fin[n_in], np.float64],
    out: Arr[Fin[n_outer], Fin[n_out], Fin[n_inner], np.float64],
):
    """DMK 1D separable tensor contraction along the middle axis (float64)."""
    for o in out.dom:
        for r in mat.dom:
            for i in x.dom[0, 0]:
                out[o, r, i] = reduce_sum(mat[r, c] * x[o, c, i] for c in mat.dom[r])


@kernel
def tensor_contract_1d_c128(
    x: Arr[Fin[n_outer], Fin[n_in], Fin[n_inner], np.complex128],
    mat: Arr[Fin[n_out], Fin[n_in], np.complex128],
    out: Arr[Fin[n_outer], Fin[n_out], Fin[n_inner], np.complex128],
):
    """DMK 1D separable tensor contraction along the middle axis (complex128)."""
    for o in out.dom:
        for r in mat.dom:
            for i in x.dom[0, 0]:
                out[o, r, i] = reduce_sum(mat[r, c] * x[o, c, i] for c in mat.dom[r])


@kernel
def axpy_dot_c128(
    a: Arr[Fin[n], Fin[m], np.complex128],
    x: Arr[Fin[m], np.complex128],
    y: Arr[Fin[n], np.complex128],
):
    for i in y.dom:
        y[i] = y[i] + reduce_sum(a[i, j] * x[j] for j in x.dom)


@kernel
def axpy_dot_c64(
    a: Arr[Fin[n], Fin[m], np.complex64],
    x: Arr[Fin[m], np.complex64],
    y: Arr[Fin[n], np.complex64],
):
    for i in y.dom:
        y[i] = y[i] + reduce_sum(a[i, j] * x[j] for j in x.dom)


@kernel
def axpy_dot_f32(
    a: Arr[Fin[n], Fin[m], np.float32],
    x: Arr[Fin[m], np.float32],
    y: Arr[Fin[n], np.float32],
):
    for i in y.dom:
        y[i] = y[i] + reduce_sum(a[i, j] * x[j] for j in x.dom)


@kernel
def axpy_dot_i64(
    a: Arr[Fin[n], Fin[m], np.int64],
    x: Arr[Fin[m], np.int64],
    y: Arr[Fin[n], np.int64],
):
    for i in y.dom:
        y[i] = y[i] + reduce_sum(a[i, j] * x[j] for j in x.dom)


@kernel
def complex_scalar_scale(
    x: Arr[Fin[n], Complex], alpha: Complex, y: Arr[Fin[n], Complex]
):
    for i in y.dom:
        y[i] = alpha * x[i]


@kernel
def rag_sum_i32_implicit(
    cnt: Arr[Fin[n], Nat],
    vals: Arr[Fin[n], Fin[cnt], Real],
    y: Arr[Fin[n], Real],
):
    for r in y.dom:
        y[r] = reduce_sum(vals[r, j] for j in vals.dom[r])


@kernel
def rag_sum_i64_explicit(
    cnt: Arr[Fin[n], Nat],
    off: Arr[Fin[n + 1], Nat],
    vals: Arr[Fin[n], Fin[cnt], Real],
    y: Arr[Fin[n], Real],
):
    for r in y.dom:
        y[r] = reduce_sum(vals[r, j] for j in vals.dom[r])


@kernel
def rag_sum_i32_explicit(
    cnt: Arr[Fin[n], np.int32],
    off: Arr[Fin[n + 1], np.int32],
    vals: Arr[Fin[n], Fin[cnt], Real],
    y: Arr[Fin[n], Real],
):
    for r in y.dom:
        y[r] = reduce_sum(vals[r, j] for j in vals.dom[r])


# }}}


# {{{ target-independent checks (run without pyopencl too)


def test_volumential_kernels_obligations_and_opencl_schedules_buildable() -> None:
    """Every Volumential kernel's obligations are decided and GPU schedules build."""
    for kern in (
        list4_geometry_apply,
        batched_matvec_f64_acc,
        batched_matvec_c128_acc,
        parity_batched_matvec_c128,
        compressed_list1_csr,
        tensor_contract_1d_f64,
        tensor_contract_1d_c128,
    ):
        _all_decided(kern)

    schedules = [
        Schedule(list4_geometry_apply, target="opencl").on_groups(
            list4_geometry_apply.row
        ),
        Schedule(list4_geometry_apply, target="opencl")
        .on_groups(list4_geometry_apply.row)
        .on_items(list4_geometry_apply.k),
        Schedule(list4_geometry_apply, target="opencl")
        .on_groups(list4_geometry_apply.row)
        .split(list4_geometry_apply.k, 4)
        .on_items(list4_geometry_apply.k.inner),
        Schedule(batched_matvec_c128_acc, target="opencl")
        .on_groups(batched_matvec_c128_acc.b)
        .on_items(batched_matvec_c128_acc.r),
        Schedule(parity_batched_matvec_c128, target="opencl")
        .split(parity_batched_matvec_c128.r, 4)
        .on_groups(parity_batched_matvec_c128.r.outer, axis=0)
        .on_items(parity_batched_matvec_c128.r.inner)
        .on_groups(parity_batched_matvec_c128.b, axis=1),
        Schedule(compressed_list1_csr, target="opencl").on_groups(
            compressed_list1_csr.tbox
        ),
        Schedule(compressed_list1_csr, target="opencl")
        .on_groups(compressed_list1_csr.tbox)
        .on_items(compressed_list1_csr.t),
        Schedule(compressed_list1_csr, target="opencl")
        .on_groups(compressed_list1_csr.tbox)
        .split(compressed_list1_csr.t, 4)
        .on_groups(compressed_list1_csr.t.outer, axis=1)
        .on_items(compressed_list1_csr.t.inner),
        Schedule(tensor_contract_1d_c128, target="opencl")
        .on_groups(tensor_contract_1d_c128.o)
        .on_items(tensor_contract_1d_c128.r),
    ]
    for sched in schedules:
        assert sched.buildable == (True, ""), (sched, sched.buildable)
        assert all(f.status.value == "decided" for f in sched.facts()), sched.facts()


# }}}


# {{{ OpenCL device tests


@pytest.mark.parametrize(
    ("kern", "dtype"),
    [
        (axpy_dot_c128, np.complex128),
        (axpy_dot_c64, np.complex64),
        (axpy_dot_f32, np.float32),
        (axpy_dot_i64, np.int64),
    ],
)
def test_opencl_dtypes_and_nonzero_offset_slices(queue, kern, dtype) -> None:
    import pyopencl.array as cla

    call = Schedule(kern, target="opencl").on_groups(kern.i).compiled(queue)
    n, m = 5, 4
    if np.issubdtype(dtype, np.complexfloating):
        base_a = (np.arange(2 + n * m) + 1j * np.arange(1, 3 + n * m)).astype(dtype)
        base_x = (np.arange(3 + m) - 2j * np.arange(3 + m)).astype(dtype)
        base_y = (np.arange(4 + n) + 0.5j * np.arange(4 + n)).astype(dtype)
    elif np.issubdtype(dtype, np.floating):
        base_a = np.linspace(0.25, 4.0, 2 + n * m, dtype=dtype)
        base_x = np.linspace(-1.0, 2.5, 3 + m, dtype=dtype)
        base_y = np.linspace(1.0, 3.0, 4 + n, dtype=dtype)
    else:
        base_a = np.arange(1, 3 + n * m, dtype=dtype)
        base_x = np.arange(2, 5 + m, dtype=dtype)
        base_y = np.arange(10, 14 + n, dtype=dtype)

    a_buf = cla.to_device(queue, base_a)
    x_buf = cla.to_device(queue, base_x)
    y_buf = cla.to_device(queue, base_y.copy())

    a_view = a_buf[2:].reshape(n, m)
    x_view = x_buf[3:]
    y_view = y_buf[2 : 2 + n]
    assert a_view.offset > 0 and x_view.offset > 0 and y_view.offset > 0

    got = call(a=a_view, x=x_view, y=y_view)
    assert got["y"] is y_view
    expected = base_y.copy()
    expected[2 : 2 + n] = base_y[2 : 2 + n] + base_a[2:].reshape(n, m) @ base_x[3:]
    actual = y_buf.get()
    assert actual.dtype == np.dtype(dtype)
    if np.issubdtype(dtype, np.integer):
        np.testing.assert_array_equal(actual, expected)
    else:
        rtol = 1e-5 if dtype in (np.float32, np.complex64) else 1e-12
        np.testing.assert_allclose(actual, expected, rtol=rtol, atol=rtol)


def test_opencl_complex_sort_and_scalar(queue) -> None:
    import pyopencl.array as cla

    call = (
        Schedule(complex_scalar_scale, target="opencl")
        .on_groups(complex_scalar_scale.i)
        .compiled(queue)
    )
    buf = cla.to_device(
        queue, (np.arange(10) + 1j * np.arange(10, 20)).astype(np.complex128)
    )
    x_view = buf[1:5]
    y_view = buf[5:9]
    alpha = 1.5 - 2.25j
    call(x=x_view, alpha=alpha, y=y_view)
    np.testing.assert_allclose(y_view.get(), alpha * x_view.get(), rtol=1e-12)


def test_opencl_refuses_strided_and_unaligned_views_and_overlapping_subbuffers(
    queue,
) -> None:
    import pyopencl.array as cla

    call = (
        Schedule(complex_scalar_scale, target="opencl")
        .on_groups(complex_scalar_scale.i)
        .compiled(queue)
    )
    # Strided OpenCL dense views are supported zero-copy in 0.8.0
    host = (np.arange(12) + 1j * np.arange(12, 24)).astype(np.complex128)
    buf = cla.to_device(queue, host)
    strided = buf[::2]
    assert not strided.flags.c_contiguous
    out = cla.zeros(queue, 6, np.complex128)
    call(x=strided, alpha=2.0 - 1.0j, y=out)
    np.testing.assert_allclose(out.get(), (2.0 - 1.0j) * host[::2], rtol=1e-12)

    # Unaligned byte offset (offset=1 on 16-byte complex128)
    raw = cla.zeros(queue, 80, np.uint8)
    unaligned = cla.Array(
        queue, shape=(4,), dtype=np.complex128, data=raw.base_data, offset=1
    )
    with pytest.raises(TypeError, match="not aligned to its complex128 element size"):
        call(x=unaligned, alpha=1.0 + 0j, y=cla.zeros(queue, 4, np.complex128))

    # Overlapping OpenCL sub-buffers sharing one parent buffer are refused
    align = max(queue.device.mem_base_addr_align // 8, 128)
    parent = cla.zeros(queue, align // 16 + 16, np.complex128)
    sub_a = parent.base_data.get_sub_region(align, 4 * 16)
    sub_b = parent.base_data.get_sub_region(align, 4 * 16)
    arr_a = cla.Array(queue, shape=(4,), dtype=np.complex128, data=sub_a)
    arr_b = cla.Array(queue, shape=(4,), dtype=np.complex128, data=sub_b)
    with pytest.raises(ValueError, match="share storage"):
        call(x=arr_a, alpha=1.0 + 0j, y=arr_b)


def test_opencl_ragged_csr_int32_int64_empty_and_offset_views(queue) -> None:
    import pyopencl.array as cla

    # 1. Implicit int32 offsets with padded offset slices for cnt, vals, offsets, y
    call_32 = (
        Schedule(rag_sum_i32_implicit, target="opencl")
        .on_groups(rag_sum_i32_implicit.r)
        .compiled(queue)
    )
    assert call_32.offsets_dtypes == {"vals": np.dtype(np.int32)}

    cnt_buf = cla.to_device(queue, np.array([99, 2, 0, 3, 88], dtype=np.int64))
    off_buf = cla.to_device(queue, np.array([77, 0, 2, 2, 5, 66], dtype=np.int32))
    val_buf = cla.to_device(
        queue, np.array([999.0, 1.0, 2.0, 3.0, 4.0, 5.0, 888.0], dtype=np.float64)
    )
    y_buf = cla.to_device(queue, np.full(5, -1.0, dtype=np.float64))

    call_32(
        cnt=cnt_buf[1:4],
        vals=Rows(val_buf[1:6], offsets=off_buf[1:5]),
        y=y_buf[1:4],
    )
    np.testing.assert_allclose(y_buf.get(), [-1.0, 3.0, 0.0, 12.0, -1.0])

    # Strided offsets slice is still refused
    with pytest.raises(TypeError, match="offsets of vals are strided"):
        call_32(
            cnt=cnt_buf[1:4],
            vals=Rows(val_buf[1:6], offsets=off_buf[::2]),
            y=y_buf[1:4],
        )

    # Non-decreasing offset-sliced offsets with off[0] == 2 != 0 are caught
    with pytest.raises(ValueError, match="offsets must start at 0, not 2"):
        call_32(
            cnt=cnt_buf[1:4],
            vals=Rows(val_buf[1:6], offsets=off_buf[2:6]),
            y=y_buf[1:4],
        )

    # All-empty rows (0 pairs total) and 0 rows
    zero_vals = cla.empty(queue, 0, np.float64)
    zero_off = cla.to_device(queue, np.array([5, 0, 0, 0, 0, 9], dtype=np.int32))[1:5]
    zero_cnt = cla.to_device(queue, np.array([5, 0, 0, 0, 9], dtype=np.int64))[1:4]
    y_empty = cla.to_device(queue, np.array([7.0, 7.0, 7.0], dtype=np.float64))
    call_32(cnt=zero_cnt, vals=Rows(zero_vals, offsets=zero_off), y=y_empty)
    np.testing.assert_allclose(y_empty.get(), [0.0, 0.0, 0.0])

    call_32(
        cnt=cla.empty(queue, 0, np.int64),
        vals=Rows(zero_vals, offsets=zero_off[:1]),
        y=cla.empty(queue, 0, np.float64),
    )

    # 2. Explicit int64 (Nat) offsets with offset slices and 0 pairs
    call_64 = (
        Schedule(rag_sum_i64_explicit, target="opencl")
        .on_groups(rag_sum_i64_explicit.r)
        .compiled(queue)
    )
    assert call_64.offsets_dtypes == {"vals": np.dtype(np.int64)}
    off64_buf = cla.to_device(queue, np.array([55, 0, 2, 2, 5, 44], dtype=np.int64))
    y64_buf = cla.zeros(queue, 5, np.float64)
    call_64(
        cnt=cnt_buf[1:4],
        off=off64_buf[1:5],
        vals=Rows(val_buf[1:6], offsets=off64_buf[1:5]),
        y=y64_buf[1:4],
    )
    np.testing.assert_allclose(y64_buf.get(), [0.0, 3.0, 0.0, 12.0, 0.0])

    # 3. Explicit int32 offsets + int32 counts
    call_e32 = (
        Schedule(rag_sum_i32_explicit, target="opencl")
        .on_groups(rag_sum_i32_explicit.r)
        .compiled(queue)
    )
    cnt32_buf = cla.to_device(queue, np.array([99, 2, 0, 3, 88], dtype=np.int32))
    ye32_buf = cla.zeros(queue, 5, np.float64)
    call_e32(
        cnt=cnt32_buf[1:4],
        off=off_buf[1:5],
        vals=Rows(val_buf[1:6], offsets=off_buf[1:5]),
        y=ye32_buf[1:4],
    )
    np.testing.assert_allclose(ye32_buf.get(), [0.0, 3.0, 0.0, 12.0, 0.0])


def test_volumential_list4_geometry_apply_on_opencl_with_offset_views(queue) -> None:
    import pyopencl.array as cla

    sched_cpu = Schedule(list4_geometry_apply, target="opencl").on_groups(
        list4_geometry_apply.row
    )
    sched_gpu = (
        Schedule(list4_geometry_apply, target="opencl")
        .on_groups(list4_geometry_apply.row)
        .on_items(list4_geometry_apply.k)
    )
    sched_gpu_split = (
        Schedule(list4_geometry_apply, target="opencl")
        .on_groups(list4_geometry_apply.row)
        .split(list4_geometry_apply.k, 4)
        .on_items(list4_geometry_apply.k.inner)
    )

    rng = np.random.default_rng(42)
    n_out_boxes, n_rows, ncoeff, ncoarse = 8, 5, 6, 4
    n_weights, n_src_rows, n_mats = 20, 7, 3
    starts = np.array([0, 2, 2, 5, 6, 8], dtype=np.int64)
    counts = np.diff(starts).astype(np.int64)
    n_pairs = int(starts[-1])
    mat_ids = rng.integers(0, n_mats, size=n_pairs, dtype=np.int32)
    src_rows = rng.integers(0, n_src_rows, size=n_pairs, dtype=np.int32)
    dst_box_h = np.array([6, 1, 4, 0, 7], dtype=np.int32)
    gather_h = rng.integers(0, n_weights, size=(n_src_rows, ncoarse), dtype=np.int32)
    weights_h = rng.standard_normal(n_weights)
    matrices_h = rng.standard_normal((n_mats, ncoeff, ncoarse))

    expected = np.zeros((n_out_boxes, ncoeff), dtype=np.float64)
    for r in range(n_rows):
        for p in range(starts[r], starts[r + 1]):
            expected[dst_box_h[r]] += (
                matrices_h[mat_ids[p]] @ weights_h[gather_h[src_rows[p]]]
            )

    # Nonzero-offset views matching Volumential level slices (e.g. mpoles[a:b])
    pad = 3
    weights_buf = cla.to_device(queue, np.concatenate([np.full(pad, -9.0), weights_h]))
    weights_view = weights_buf[pad:]
    starts_d = cla.to_device(queue, starts)
    counts_d = cla.to_device(queue, counts)
    gather_d = cla.to_device(queue, gather_h)
    dst_box_d = cla.to_device(queue, dst_box_h)
    mat_ids_d = cla.to_device(queue, mat_ids)
    src_rows_d = cla.to_device(queue, src_rows)
    matrices_d = cla.to_device(queue, matrices_h)

    for sched in (sched_cpu, sched_gpu, sched_gpu_split):
        call = sched.compiled(queue).checking_once(
            "gather", "dst_box", "pairs", "matrix_ids", "source_rows"
        )
        out_full = cla.zeros(queue, (pad + n_out_boxes) * ncoeff, np.float64)
        out_level = out_full[pad * ncoeff :].reshape(n_out_boxes, ncoeff)
        assert out_level.offset == pad * ncoeff * 8
        for _ in range(2):
            call(
                out=out_level,
                weights=weights_view,
                gather=gather_d,
                dst_box=dst_box_d,
                pairs=counts_d,
                off=starts_d,
                matrix_ids=Rows(mat_ids_d, offsets=starts_d),
                source_rows=Rows(src_rows_d, offsets=starts_d),
                matrices=matrices_d,
            )
        np.testing.assert_allclose(out_level.get(), expected, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(out_full[: pad * ncoeff].get(), 0.0)


def test_volumential_batched_matvec_and_parity_on_opencl(queue) -> None:
    import pyopencl.array as cla

    rng = np.random.default_rng(7)
    n_src_boxes, n_dst_boxes, n_in, n_out = 9, 10, 6, 4
    src_idx_buf = cla.to_device(queue, np.array([99, 0, 3, 2, 8, 5], dtype=np.int32))
    dst_idx_buf = cla.to_device(queue, np.array([99, 9, 1, 6, 2, 0], dtype=np.int32))
    src_idx_v = src_idx_buf[1:]
    dst_idx_v = dst_idx_buf[1:]

    for kern, dtype in [
        (batched_matvec_f64_acc, np.float64),
        (batched_matvec_c128_acc, np.complex128),
    ]:
        call = (
            Schedule(kern, target="opencl")
            .on_groups(kern.b)
            .on_items(kern.r)
            .compiled(queue)
        )
        if dtype is np.complex128:
            x_h = rng.standard_normal((n_src_boxes, n_in)) + 1j * rng.standard_normal(
                (n_src_boxes, n_in)
            )
            mat_h = rng.standard_normal((n_out, n_in)) + 1j * rng.standard_normal(
                (n_out, n_in)
            )
            out_init = rng.standard_normal(
                (n_dst_boxes, n_out)
            ) + 1j * rng.standard_normal((n_dst_boxes, n_out))
        else:
            x_h = rng.standard_normal((n_src_boxes, n_in))
            mat_h = rng.standard_normal((n_out, n_in))
            out_init = rng.standard_normal((n_dst_boxes, n_out))

        expected = out_init.copy()
        for b, (sb, db) in enumerate(
            zip([0, 3, 2, 8, 5], [9, 1, 6, 2, 0], strict=True)
        ):
            expected[db] += mat_h @ x_h[sb]

        # Offset views for x and out
        x_full = cla.to_device(
            queue, np.concatenate([np.zeros((2, n_in), dtype=dtype), x_h])
        )
        out_full = cla.to_device(
            queue, np.concatenate([np.zeros((2, n_out), dtype=dtype), out_init])
        )
        x_view = x_full[2:]
        out_view = out_full[2:]
        call(
            x=x_view,
            mat=cla.to_device(queue, mat_h),
            src_idx=src_idx_v,
            dst_idx=dst_idx_v,
            out=out_view,
        )
        np.testing.assert_allclose(out_view.get(), expected, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(out_full[:2].get(), 0)

        # Duplicate in offset Distinct slice is caught by device_contract
        bad_dst = cla.to_device(queue, np.array([99, 1, 1, 6, 2, 0], dtype=np.int32))[
            1:
        ]
        with pytest.raises(ValueError, match="index 1 occurs in more than one cell"):
            call(
                x=x_view,
                mat=cla.to_device(queue, mat_h),
                src_idx=src_idx_v,
                dst_idx=bad_dst,
                out=out_view,
            )

    # Parity sparse-row batched matvec (complex128) with 2D split GPU grid
    parity_call = (
        Schedule(parity_batched_matvec_c128, target="opencl")
        .split(parity_batched_matvec_c128.r, 2)
        .on_groups(parity_batched_matvec_c128.r.outer, axis=0)
        .on_items(parity_batched_matvec_c128.r.inner)
        .on_groups(parity_batched_matvec_c128.b, axis=1)
        .compiled(queue)
    )
    row_starts = np.array([0, 2, 2, 5, 6], dtype=np.int32)
    row_cnt = np.diff(row_starts).astype(np.int64)
    nnz = int(row_starts[-1])
    mat_vals = rng.standard_normal(nnz) + 1j * rng.standard_normal(nnz)
    col_idx = rng.integers(0, n_in, size=nnz, dtype=np.int32)
    x_c = rng.standard_normal((n_src_boxes, n_in)) + 1j * rng.standard_normal(
        (n_src_boxes, n_in)
    )
    out_c = rng.standard_normal((n_dst_boxes, n_out)) + 1j * rng.standard_normal(
        (n_dst_boxes, n_out)
    )
    exp_c = out_c.copy()
    for sb, db in zip([0, 3, 2, 8, 5], [9, 1, 6, 2, 0], strict=True):
        for r in range(n_out):
            for k in range(row_starts[r], row_starts[r + 1]):
                exp_c[db, r] += mat_vals[k] * x_c[sb, col_idx[k]]

    rs_d = cla.to_device(queue, row_starts)
    out_cd = cla.to_device(queue, out_c.copy())
    parity_call(
        x=cla.to_device(queue, x_c),
        row_cnt=cla.to_device(queue, row_cnt),
        mat_vals=Rows(cla.to_device(queue, mat_vals), offsets=rs_d),
        col_idx=Rows(cla.to_device(queue, col_idx), offsets=rs_d),
        src_idx=src_idx_v,
        dst_idx=dst_idx_v,
        out=out_cd,
    )
    np.testing.assert_allclose(out_cd.get(), exp_c, rtol=1e-12, atol=1e-12)


def test_volumential_compressed_list1_csr_on_opencl(queue) -> None:
    import pyopencl.array as cla

    rng = np.random.default_rng(99)
    n_tboxes, n_sboxes, n_mats, n_q = 5, 7, 4, 8
    starts = np.array([0, 3, 3, 5, 6, 9], dtype=np.int32)
    counts = np.diff(starts).astype(np.int64)
    n_pairs = int(starts[-1])
    T_h = rng.standard_normal((n_mats, n_q, n_q))
    src_h = rng.standard_normal((n_sboxes, n_q))
    p_sbox = rng.integers(0, n_sboxes, size=n_pairs, dtype=np.int32)
    p_cid = rng.integers(0, n_mats, size=n_pairs, dtype=np.int32)
    p_scale = rng.standard_normal(n_pairs)
    u_init = rng.standard_normal((n_tboxes, n_q))

    expected = u_init.copy()
    for tb in range(n_tboxes):
        for p in range(starts[tb], starts[tb + 1]):
            expected[tb] += (src_h[p_sbox[p]] @ T_h[p_cid[p]]) * p_scale[p]

    starts_d = cla.to_device(queue, starts)
    counts_d = cla.to_device(queue, counts)
    T_d = cla.to_device(queue, T_h)
    src_d = cla.to_device(queue, src_h)
    ps_d = cla.to_device(queue, p_sbox)
    pc_d = cla.to_device(queue, p_cid)
    psc_d = cla.to_device(queue, p_scale)

    schedules = [
        Schedule(compressed_list1_csr, target="opencl").on_groups(
            compressed_list1_csr.tbox
        ),
        Schedule(compressed_list1_csr, target="opencl")
        .on_groups(compressed_list1_csr.tbox)
        .on_items(compressed_list1_csr.t),
        Schedule(compressed_list1_csr, target="opencl")
        .on_groups(compressed_list1_csr.tbox)
        .split(compressed_list1_csr.t, 4)
        .on_groups(compressed_list1_csr.t.outer, axis=1)
        .on_items(compressed_list1_csr.t.inner),
    ]
    for sched in schedules:
        call = sched.compiled(queue)
        u_full = cla.to_device(queue, np.concatenate([np.zeros((2, n_q)), u_init]))
        u_view = u_full[2:]
        call(
            T=T_d,
            src=src_d,
            pairs=counts_d,
            pair_sbox=Rows(ps_d, offsets=starts_d),
            pair_cid=Rows(pc_d, offsets=starts_d),
            pair_scale=Rows(psc_d, offsets=starts_d),
            u_H=u_view,
        )
        np.testing.assert_allclose(u_view.get(), expected, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(u_full[:2].get(), 0.0)


def test_volumential_tensor_contract_1d_on_opencl(queue) -> None:
    import pyopencl.array as cla

    rng = np.random.default_rng(123)
    n_outer, n_in, n_out, n_inner = 4, 5, 6, 3

    for kern, dtype in [
        (tensor_contract_1d_f64, np.float64),
        (tensor_contract_1d_c128, np.complex128),
    ]:
        call = (
            Schedule(kern, target="opencl")
            .on_groups(kern.o)
            .on_items(kern.r)
            .compiled(queue)
        )
        if dtype is np.complex128:
            x_h = rng.standard_normal(
                (n_outer, n_in, n_inner)
            ) + 1j * rng.standard_normal((n_outer, n_in, n_inner))
            mat_h = rng.standard_normal((n_out, n_in)) + 1j * rng.standard_normal(
                (n_out, n_in)
            )
        else:
            x_h = rng.standard_normal((n_outer, n_in, n_inner))
            mat_h = rng.standard_normal((n_out, n_in))
        expected = np.einsum("rc,oci->ori", mat_h, x_h)

        out_full = cla.zeros(queue, (1 + n_outer, n_out, n_inner), dtype)
        out_view = out_full[1:]
        call(
            x=cla.to_device(queue, x_h),
            mat=cla.to_device(queue, mat_h),
            out=out_view,
        )
        np.testing.assert_allclose(out_view.get(), expected, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(out_full[:1].get(), 0)


def test_opencl_multi_launch_plan_supports_nonzero_offset_slices(queue) -> None:
    import pyopencl.array as cla

    from loopty.pipeline.launches import launch_plan

    @kernel
    def step1(x: Arr[Fin[n], Real], mid: Arr[Fin[n], Real]):
        for i in mid.dom:
            mid[i] = 2.0 * x[i]

    @kernel
    def step2(mid: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
        for i in y.dom:
            y[i] = mid[i] + 1.0

    @program
    def two_steps(x, y):
        mid = Arr.zeros((x.dom.size,))
        step1(x, mid)
        step2(mid, y)

    plan = launch_plan(Schedule(two_steps, target="opencl"), after=two_steps.step1)
    assert len(plan.launches) == 2
    call = plan.compiled(queue)
    x_buf = cla.to_device(queue, np.arange(10, dtype=np.float64))
    y_buf = cla.zeros(queue, 10, np.float64)
    call(x=x_buf[2:7], y=y_buf[3:8])
    expected = np.zeros(10, dtype=np.float64)
    expected[3:8] = 2.0 * np.arange(2, 7, dtype=np.float64) + 1.0
    np.testing.assert_allclose(y_buf.get(), expected)


def test_detached_local_root_domain_precedes_lane_dependent_child() -> None:
    """Pass 1 of _prepare_opencl_local orders detached root domains before children."""
    from loopty import emit_code, scratch

    @kernel
    def per_box_lane_reduce(
        x: Arr[Fin[nb], Fin[n_q], np.float32],
        out: Arr[Fin[nb], np.float32],
    ):
        n_bt = (out.dom.size + 15) // 16
        tile_buf = scratch((n_bt, 16, 16), np.float32)
        n_col = x.dom[0].size
        for bt in tile_buf.dom:
            for bi in tile_buf.dom[bt]:
                for lane in tile_buf.dom[bt, bi]:
                    b_idx = bt * 16 + bi
                    if b_idx < out.dom.size and lane < n_col:
                        tile_buf[bt, bi, lane] = reduce_sum(
                            x[b_idx, k * 16 + lane]
                            for k in Fin[(n_col - 1 - lane) // 16 + 1]
                        )
            for bo in tile_buf.dom[bt]:
                b_out = bt * 16 + bo
                if b_out < out.dom.size and n_col >= 16:
                    out[b_out] = reduce_sum(
                        tile_buf[bt, bo, t] for t in tile_buf.dom[bt, bo]
                    )

    sched = (
        Schedule(per_box_lane_reduce, target="opencl")
        .contract(per_box_lane_reduce.tile_buf, memory="local")
        .on_groups(per_box_lane_reduce.bt)
        .on_items(per_box_lane_reduce.lane, per_box_lane_reduce.bo)
    )
    assert sched.buildable == (True, ""), sched.buildable
    code = emit_code(sched)
    assert "__local float" in code


def test_same_expr_avoids_pymbolic_getinitargs_deprecation() -> None:
    """_same_expr uses dataclasses.fields without emitting pymbolic warnings."""
    import warnings

    import pymbolic.primitives as prim

    from loopty.ir.term import _same_expr

    a = prim.Sum((prim.Variable("i"), 1))
    b = prim.Sum((prim.Variable("i"), 1))
    c = prim.Sum((prim.Variable("j"), 1))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert _same_expr(a, b) is True
        assert _same_expr(a, c) is False
    dep = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert dep == [], dep


# }}}
