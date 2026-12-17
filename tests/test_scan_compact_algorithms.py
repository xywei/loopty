"""Tests for scan_sum, compact, compact_indices, csr_bin, and loopty.stdlib.algorithms.

Covers both host NumPy and OpenCL (PoCL 7.1+) execution across edge cases,
multi-block prefix sums, stability guarantees, CSR pipelines, lazy imports,
and weak per-context cache eviction.
"""

from __future__ import annotations

import gc
import subprocess
import sys

import numpy as np
import pytest

import loopty
from loopty import (
    Rows,
    compact,
    compact_indices,
    csr_bin,
    last_event,
    scan_sum,
)
from loopty.stdlib.algorithms import (
    lower_bound,
    radix_sort_pairs,
    segmented_sort,
    unique_sorted,
)

# {{{ Helpers & OpenCL fixture


@pytest.fixture(scope="module")
def ocl_queue():
    cl = pytest.importorskip("pyopencl")
    try:
        ctx = cl.create_some_context(interactive=False)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"no OpenCL device: {exc}")
    return cl.CommandQueue(ctx)


def _to_backend(arr: np.ndarray, queue):
    if queue is None:
        return arr.copy()
    import pyopencl.array as cla

    return cla.to_device(queue, np.ascontiguousarray(arr))


def _to_host(arr) -> np.ndarray:
    if isinstance(arr, np.ndarray):
        return arr
    return arr.get()


def _ref_scan(arr: np.ndarray, *, exclusive: bool, with_total: bool) -> np.ndarray:
    dt = np.dtype(np.int64) if arr.dtype == np.bool_ else arr.dtype
    n = len(arr)
    if not exclusive:
        return np.cumsum(arr, dtype=dt)
    if with_total:
        out = np.empty(n + 1, dtype=dt)
        out[0] = 0
        if n > 0:
            np.cumsum(arr, dtype=dt, out=out[1:])
        return out
    out = np.empty(n, dtype=dt)
    if n > 0:
        out[0] = 0
        if n > 1:
            np.cumsum(arr[:-1], dtype=dt, out=out[1:])
    return out


# }}}


# {{{ 0. Lazy imports and top-level exports


def test_top_level_exports_and_lazy_import_hygiene() -> None:
    for name in ("scan_sum", "compact", "compact_indices", "csr_bin", "last_event"):
        assert name in loopty.__all__
        assert getattr(loopty, name) is not None

    # Importing loopty and running host algorithms must not import loopy/islpy/pyopencl.
    probe = (
        "import sys, numpy as np, loopty\n"
        "from loopty.stdlib.algorithms import lower_bound, radix_sort_pairs, "
        "segmented_sort, unique_sorted\n"
        "a = np.array([1, 2, 3], dtype=np.int32)\n"
        "_ = loopty.scan_sum(a, exclusive=True, with_total=True)\n"
        "_ = loopty.compact(a, np.array([True, False, True]))\n"
        "_ = loopty.csr_bin(np.array([1, 0, 1], dtype=np.int32), 2)\n"
        "_ = radix_sort_pairs(a)\n"
        "_ = unique_sorted(a)\n"
        "_ = lower_bound(a, a)\n"
        "_ = segmented_sort(a, np.array([0, 2, 3], dtype=np.int32))\n"
        "loaded = [m for m in ('loopy', 'islpy', 'pyopencl') if m in sys.modules]\n"
        "print(','.join(loaded))\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=True
    )
    assert res.stdout.strip() == ""


# }}}


# {{{ 1. scan_sum (host + OpenCL)


@pytest.mark.parametrize("n", [0, 1, 2, 127, 128, 129, 1000, 70000])
@pytest.mark.parametrize(
    ("exclusive", "with_total"),
    [(False, False), (True, False), (True, True)],
)
@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.float32, np.float64])
def test_scan_sum_host(n: int, exclusive: bool, with_total: bool, dtype) -> None:
    rng = np.random.default_rng(42 + n)
    if np.issubdtype(dtype, np.floating):
        arr = rng.uniform(-1.0, 1.0, size=n).astype(dtype)
    else:
        arr = rng.integers(0, 7, size=n, dtype=dtype)
    got = scan_sum(arr, exclusive=exclusive, with_total=with_total)
    exp = _ref_scan(arr, exclusive=exclusive, with_total=with_total)
    assert isinstance(got, np.ndarray)
    assert got.dtype == exp.dtype
    assert got.shape == exp.shape
    assert last_event() is None
    if np.issubdtype(dtype, np.floating):
        rtol = 1e-4 if dtype is np.float32 else 1e-11
        atol = 1e-4 if dtype is np.float32 else 1e-11
        np.testing.assert_allclose(got, exp, rtol=rtol, atol=atol)
    else:
        np.testing.assert_array_equal(got, exp)


def test_scan_sum_host_inplace_bool_and_errors() -> None:
    # Unsigned and bool
    u = np.array([1, 2, 3, 4], dtype=np.uint32)
    got_u = scan_sum(u, exclusive=True, with_total=True)
    assert got_u.dtype == np.uint32
    np.testing.assert_array_equal(got_u, [0, 1, 3, 6, 10])

    b = np.array([True, False, True, True], dtype=np.bool_)
    got_b = scan_sum(b, exclusive=True, with_total=True)
    assert got_b.dtype == np.int64
    np.testing.assert_array_equal(got_b, [0, 1, 1, 2, 3])

    # In-place inclusive and exclusive
    a1 = np.array([2, 3, 5, 7], dtype=np.int32)
    r1 = scan_sum(a1, out=a1)
    assert r1 is a1
    np.testing.assert_array_equal(a1, [2, 5, 10, 17])

    a2 = np.array([2, 3, 5, 7], dtype=np.int32)
    r2 = scan_sum(a2, exclusive=True, out=a2)
    assert r2 is a2
    np.testing.assert_array_equal(a2, [0, 2, 5, 10])

    # Validation errors
    with pytest.raises(ValueError, match="with_total=True requires exclusive=True"):
        scan_sum(a1, exclusive=False, with_total=True)
    with pytest.raises(ValueError, match="1-D"):
        scan_sum(np.zeros((2, 3), dtype=np.int32))
    with pytest.raises(ValueError, match="must have shape"):
        scan_sum(a1, out=np.zeros(2, dtype=np.int32))


@pytest.mark.parametrize("n", [0, 1, 2, 127, 128, 129, 1000, 70000])
@pytest.mark.parametrize(
    ("exclusive", "with_total"),
    [(False, False), (True, False), (True, True)],
)
@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.float32, np.float64])
def test_scan_sum_opencl(
    ocl_queue, n: int, exclusive: bool, with_total: bool, dtype
) -> None:
    import pyopencl as cl
    import pyopencl.array as cla

    if dtype is np.float64 and not ocl_queue.device.double_fp_config:
        pytest.skip("device lacks fp64")

    rng = np.random.default_rng(100 + n)
    if np.issubdtype(dtype, np.floating):
        arr = rng.uniform(-0.5, 0.5, size=n).astype(dtype)
    else:
        arr = rng.integers(0, 5, size=n, dtype=dtype)
    arr_d = cla.to_device(ocl_queue, arr)
    marker = cl.enqueue_marker(ocl_queue)
    got_d = scan_sum(
        arr_d,
        exclusive=exclusive,
        with_total=with_total,
        queue=ocl_queue,
        wait_for=marker,
    )
    assert isinstance(got_d, cla.Array)
    assert got_d.dtype == np.dtype(dtype)
    if n > 0 or with_total:
        ev = last_event()
        assert isinstance(ev, cl.Event)
        assert ev in got_d.events
    got = got_d.get()
    exp = _ref_scan(arr, exclusive=exclusive, with_total=with_total)
    if np.issubdtype(dtype, np.floating):
        # Multi-block tree reassociates float sums differently from sequential cumsum.
        rtol = 1e-3 if dtype is np.float32 else 1e-10
        atol = 1e-3 if dtype is np.float32 else 1e-10
        np.testing.assert_allclose(got, exp, rtol=rtol, atol=atol)
    else:
        np.testing.assert_array_equal(got, exp)


def test_scan_sum_opencl_inplace_uint_bool_and_slices(ocl_queue) -> None:
    import pyopencl.array as cla

    # uint32 & uint64
    for dt in (np.uint32, np.uint64):
        arr = np.arange(1, 300, dtype=dt)
        got = scan_sum(cla.to_device(ocl_queue, arr), exclusive=True, with_total=True)
        assert got.dtype == dt
        np.testing.assert_array_equal(
            got.get(), _ref_scan(arr, exclusive=True, with_total=True)
        )

    # bool -> int64
    b = np.array([True, False, True, True, False], dtype=np.bool_)
    got_b = scan_sum(cla.to_device(ocl_queue, b), exclusive=True, with_total=True)
    assert got_b.dtype == np.int64
    np.testing.assert_array_equal(got_b.get(), [0, 1, 1, 2, 3, 3])

    # In-place scan on single-block and multi-block
    for n in (16, 400):
        arr = np.arange(1, n + 1, dtype=np.int32)
        d = cla.to_device(ocl_queue, arr)
        r = scan_sum(d, exclusive=True, out=d)
        assert r is d
        np.testing.assert_array_equal(
            d.get(), _ref_scan(arr, exclusive=True, with_total=False)
        )

    # Non-zero offset slices on both input and pre-allocated output
    big_in = cla.to_device(ocl_queue, np.arange(500, dtype=np.int32))
    big_out = cla.zeros(ocl_queue, 500, np.int32)
    sub_in = big_in[17:340]
    sub_out = big_out[5 : 5 + len(sub_in) + 1]
    res = scan_sum(sub_in, exclusive=True, with_total=True, out=sub_out)
    assert res is sub_out
    np.testing.assert_array_equal(
        sub_out.get(),
        _ref_scan(np.arange(17, 340, dtype=np.int32), exclusive=True, with_total=True),
    )


# }}}


# {{{ 2. compact & compact_indices (host + OpenCL)


@pytest.mark.parametrize("use_opencl", [False, True])
@pytest.mark.parametrize("mode", ["empty", "all_false", "all_true", "mixed", "large"])
@pytest.mark.parametrize(
    "dtype", [np.int32, np.int64, np.float32, np.float64, np.complex128]
)
def test_compact_1d_and_2d(request, use_opencl: bool, mode: str, dtype) -> None:
    q = request.getfixturevalue("ocl_queue") if use_opencl else None
    if (
        q is not None
        and dtype in (np.float64, np.complex128)
        and not q.device.double_fp_config
    ):
        pytest.skip("device lacks fp64")

    rng = np.random.default_rng(2026)
    if mode == "empty":
        n = 0
        mask = np.zeros(0, dtype=np.bool_)
    elif mode == "all_false":
        n = 64
        mask = np.zeros(n, dtype=np.bool_)
    elif mode == "all_true":
        n = 64
        mask = np.ones(n, dtype=np.bool_)
    elif mode == "mixed":
        n = 150
        mask = rng.integers(0, 2, size=n).astype(np.bool_)
    else:
        n = 4096
        mask = rng.integers(0, 3, size=n, dtype=np.int32)  # non-0/1 integer mask

    if np.issubdtype(dtype, np.complexfloating):
        v1 = (rng.normal(size=n) + 1j * rng.normal(size=n)).astype(dtype)
        v2 = (rng.normal(size=(n, 3)) + 1j * rng.normal(size=(n, 3))).astype(dtype)
    elif np.issubdtype(dtype, np.floating):
        v1 = rng.normal(size=n).astype(dtype)
        v2 = rng.normal(size=(n, 3)).astype(dtype)
    else:
        v1 = rng.integers(-50, 50, size=n, dtype=dtype)
        v2 = rng.integers(-50, 50, size=(n, 3), dtype=dtype)

    v1_b = _to_backend(v1, q)
    v2_b = _to_backend(v2, q)
    m_b = _to_backend(mask, q)

    got1 = _to_host(compact(v1_b, m_b, queue=q))
    got2 = _to_host(compact(v2_b, m_b, queue=q))
    bool_m = mask.astype(bool)
    np.testing.assert_array_equal(got1, v1[bool_m])
    np.testing.assert_array_equal(got2, v2[bool_m])
    assert got1.dtype == np.dtype(dtype)
    assert got2.dtype == np.dtype(dtype)


@pytest.mark.parametrize("use_opencl", [False, True])
@pytest.mark.parametrize("idx_dtype", [np.int32, np.int64])
def test_compact_indices(request, use_opencl: bool, idx_dtype) -> None:
    q = request.getfixturevalue("ocl_queue") if use_opencl else None
    rng = np.random.default_rng(77)
    for mask in (
        np.array([], dtype=np.bool_),
        np.zeros(20, dtype=np.int32),
        np.ones(20, dtype=np.int8),
        rng.integers(0, 4, size=1000, dtype=np.int32),
    ):
        got = compact_indices(_to_backend(mask, q), dtype=idx_dtype, queue=q)
        assert got.dtype == np.dtype(idx_dtype)
        np.testing.assert_array_equal(
            _to_host(got), np.flatnonzero(mask).astype(idx_dtype)
        )


# }}}


# {{{ 3. csr_bin (host + OpenCL)


@pytest.mark.parametrize("use_opencl", [False, True])
@pytest.mark.parametrize("stable", [False, True])
@pytest.mark.parametrize("offsets_dtype", [np.int32, np.int64])
def test_csr_bin_perm_values_and_rows(
    request, use_opencl: bool, stable: bool, offsets_dtype
) -> None:
    q = request.getfixturevalue("ocl_queue") if use_opencl else None
    rng = np.random.default_rng(314)
    n = 1500
    n_bins = 25
    # Leave bins 0, 7, 13, 24 completely empty!
    active_bins = np.array(
        [b for b in range(n_bins) if b not in (0, 7, 13, 24)], dtype=np.int32
    )
    bin_ids = rng.choice(active_bins, size=n).astype(np.int32)
    vals = (rng.normal(size=n) + 1j * rng.normal(size=n)).astype(np.complex128)
    if q is not None and not q.device.double_fp_config:
        vals = rng.normal(size=n).astype(np.float32)

    bids_b = _to_backend(bin_ids, q)
    vals_b = _to_backend(vals, q)

    # 1. Permutation form
    offs, perm = csr_bin(
        bids_b, n_bins, stable=stable, offsets_dtype=offsets_dtype, queue=q
    )
    offs_h = _to_host(offs)
    perm_h = _to_host(perm)
    assert offs_h.dtype == np.dtype(offsets_dtype)
    assert len(offs_h) == n_bins + 1
    assert offs_h[0] == 0 and offs_h[-1] == n
    assert np.all(np.diff(offs_h) >= 0)
    # Check empty bins
    for eb in (0, 7, 13, 24):
        assert offs_h[eb] == offs_h[eb + 1]
    # Check each bin's membership and stability
    for b in range(n_bins):
        expected_idx = np.flatnonzero(bin_ids == b)
        got_idx = perm_h[offs_h[b] : offs_h[b + 1]]
        if stable:
            np.testing.assert_array_equal(got_idx, expected_idx)
        else:
            np.testing.assert_array_equal(np.sort(got_idx), expected_idx)

    # 2. Values + as_rows=True
    rows = csr_bin(
        bids_b,
        n_bins,
        values=vals_b,
        stable=stable,
        as_rows=True,
        offsets_dtype=offsets_dtype,
        queue=q,
    )
    assert isinstance(rows, Rows)
    assert rows.nrows == n_bins
    assert rows.on_device == use_opencl
    r_offs = _to_host(rows.offsets)
    r_vals = _to_host(rows.values)
    np.testing.assert_array_equal(r_offs, offs_h)
    for b in range(n_bins):
        expected_vals = vals[bin_ids == b]
        got_vals = r_vals[r_offs[b] : r_offs[b + 1]]
        if stable:
            np.testing.assert_array_equal(got_vals, expected_vals)
        else:
            np.testing.assert_array_equal(
                np.sort(
                    got_vals.view(
                        np.float64 if vals.dtype == np.complex128 else vals.dtype
                    )
                ),
                np.sort(
                    expected_vals.view(
                        np.float64 if vals.dtype == np.complex128 else vals.dtype
                    )
                ),
            )


@pytest.mark.parametrize("use_opencl", [False, True])
def test_csr_bin_edge_cases_and_bounds_check(request, use_opencl: bool) -> None:
    q = request.getfixturevalue("ocl_queue") if use_opencl else None

    # Empty input with non-empty bins and 0 bins
    empty_b = _to_backend(np.array([], dtype=np.int32), q)
    offs, perm = csr_bin(empty_b, 5, queue=q)
    np.testing.assert_array_equal(_to_host(offs), [0, 0, 0, 0, 0, 0])
    assert len(_to_host(perm)) == 0

    offs0, perm0 = csr_bin(empty_b, 0, queue=q)
    np.testing.assert_array_equal(_to_host(offs0), [0])
    assert len(_to_host(perm0)) == 0

    # int64 bin_ids
    bids64 = np.array([3, 1, 3, 0, 1], dtype=np.int64)
    offs64, perm64 = csr_bin(_to_backend(bids64, q), 4, stable=True, queue=q)
    np.testing.assert_array_equal(_to_host(offs64), [0, 1, 3, 3, 5])
    np.testing.assert_array_equal(_to_host(perm64), [3, 1, 4, 0, 2])

    # Out-of-bounds bin_ids must raise ValueError
    bad32 = _to_backend(np.array([0, 4, 1], dtype=np.int32), q)
    with pytest.raises(ValueError):
        csr_bin(bad32, 4, queue=q)

    bad64 = _to_backend(np.array([0, -1, 1], dtype=np.int64), q)
    with pytest.raises(ValueError):
        csr_bin(bad64, 4, queue=q)


# }}}


# {{{ 4a. radix_sort_pairs (host + OpenCL)


@pytest.mark.parametrize("use_opencl", [False, True])
@pytest.mark.parametrize("key_dtype", [np.int32, np.uint32, np.int64, np.uint64])
def test_radix_sort_pairs_dtypes_and_stability(
    request, use_opencl: bool, key_dtype
) -> None:
    q = request.getfixturevalue("ocl_queue") if use_opencl else None
    rng = np.random.default_rng(999)
    n = 1500
    if key_dtype is np.int32:
        keys = rng.integers(0, 1 << 20, size=n, dtype=np.int32)
    elif key_dtype is np.uint32:
        keys = rng.integers(0, 1 << 31, size=n, dtype=np.uint32) + np.uint32(1 << 31)
        keys[::3] = rng.integers(0, 100, size=len(keys[::3]), dtype=np.uint32)
    elif key_dtype is np.int64:
        keys = rng.integers(0, 1 << 50, size=n, dtype=np.int64)
    else:
        keys = rng.integers(0, 1 << 62, size=n, dtype=np.uint64)
        keys[::2] |= np.uint64(1 << 63)

    # Force lots of duplicate keys to thoroughly test stability!
    keys[100:400] = keys[100] % 7
    payload = np.arange(n, dtype=np.int64) * 10 + 3
    payload_2d = np.stack([payload, -payload], axis=1).astype(np.float32)

    keys_b = _to_backend(keys, q)
    payload_b = _to_backend(payload, q)
    payload_2d_b = _to_backend(payload_2d, q)

    exp_perm = np.argsort(keys, kind="stable")
    exp_keys = keys[exp_perm]

    # Keys only
    sk_only = _to_host(radix_sort_pairs(keys_b, queue=q))
    np.testing.assert_array_equal(sk_only, exp_keys)

    # Keys + return_perm
    sk_p, perm = radix_sort_pairs(keys_b, return_perm=True, queue=q)
    np.testing.assert_array_equal(_to_host(sk_p), exp_keys)
    np.testing.assert_array_equal(_to_host(perm), exp_perm)

    # Keys + 1D values (strict stability check!)
    sk_v, sv = radix_sort_pairs(keys_b, payload_b, queue=q)
    np.testing.assert_array_equal(_to_host(sk_v), exp_keys)
    np.testing.assert_array_equal(_to_host(sv), payload[exp_perm])

    # Keys + 2D values
    sk_v2, sv2 = radix_sort_pairs(keys_b, payload_2d_b, queue=q)
    np.testing.assert_array_equal(_to_host(sk_v2), exp_keys)
    np.testing.assert_array_equal(_to_host(sv2), payload_2d[exp_perm])


@pytest.mark.parametrize("use_opencl", [False, True])
def test_radix_sort_pairs_edge_cases_and_bits(request, use_opencl: bool) -> None:
    q = request.getfixturevalue("ocl_queue") if use_opencl else None

    # n=0 and n=1
    for n in (0, 1):
        k = np.arange(n, dtype=np.int32)
        v = np.arange(n, dtype=np.float32)
        sk, sv, perm = radix_sort_pairs(
            _to_backend(k, q), _to_backend(v, q), return_perm=True, queue=q
        )
        np.testing.assert_array_equal(_to_host(sk), k)
        np.testing.assert_array_equal(_to_host(sv), v)
        np.testing.assert_array_equal(_to_host(perm), np.arange(n, dtype=np.int32))

    # Explicit small bits (Morton-code style)
    rng = np.random.default_rng(123)
    k12 = rng.integers(0, 1 << 12, size=600, dtype=np.uint32)
    v12 = np.arange(600, dtype=np.int32)
    sk12, sv12 = radix_sort_pairs(
        _to_backend(k12, q), _to_backend(v12, q), bits=12, queue=q
    )
    exp_p = np.argsort(k12, kind="stable")
    np.testing.assert_array_equal(_to_host(sk12), k12[exp_p])
    np.testing.assert_array_equal(_to_host(sv12), v12[exp_p])


# }}}


# {{{ 4b. unique_sorted (host + OpenCL)


@pytest.mark.parametrize("use_opencl", [False, True])
@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint64, np.float64])
def test_unique_sorted(request, use_opencl: bool, dtype) -> None:
    q = request.getfixturevalue("ocl_queue") if use_opencl else None
    if q is not None and dtype is np.float64 and not q.device.double_fp_config:
        pytest.skip("device lacks fp64")

    cases = [
        np.array([], dtype=dtype),
        np.array([42], dtype=dtype),
        np.array([7, 7, 7, 7, 7], dtype=dtype),
        np.array([1, 2, 3, 4, 5], dtype=dtype),
        np.array([0, 0, 1, 3, 3, 3, 9, 10, 10], dtype=dtype),
        np.sort(np.random.default_rng(55).integers(0, 40, size=2500)).astype(dtype),
    ]
    for arr in cases:
        arr_b = _to_backend(arr, q)
        u_only = _to_host(unique_sorted(arr_b, queue=q))
        u_c, cnt = unique_sorted(arr_b, return_counts=True, queue=q)
        u_f, first = unique_sorted(arr_b, return_first=True, queue=q)
        u_cf, cnt2, first2 = unique_sorted(
            arr_b, return_counts=True, return_first=True, queue=q
        )

        exp_u, exp_first, exp_cnt = np.unique(
            arr, return_index=True, return_counts=True
        )
        np.testing.assert_array_equal(u_only, exp_u)
        np.testing.assert_array_equal(_to_host(u_c), exp_u)
        np.testing.assert_array_equal(_to_host(u_f), exp_u)
        np.testing.assert_array_equal(_to_host(u_cf), exp_u)
        np.testing.assert_array_equal(_to_host(cnt), exp_cnt)
        np.testing.assert_array_equal(_to_host(cnt2), exp_cnt)
        np.testing.assert_array_equal(_to_host(first), exp_first)
        np.testing.assert_array_equal(_to_host(first2), exp_first)


# }}}


# {{{ 4c. lower_bound (host + OpenCL)


@pytest.mark.parametrize("use_opencl", [False, True])
@pytest.mark.parametrize(
    "val_dtype", [np.int32, np.int64, np.uint64, np.float32, np.float64]
)
@pytest.mark.parametrize("out_dtype", [np.int32, np.int64])
def test_lower_bound(request, use_opencl: bool, val_dtype, out_dtype) -> None:
    q = request.getfixturevalue("ocl_queue") if use_opencl else None
    if q is not None and val_dtype is np.float64 and not q.device.double_fp_config:
        pytest.skip("device lacks fp64")

    # Duplicates + boundary queries (< min, == min, == max, > max, interior)
    sorted_vals = np.array([2, 5, 5, 5, 10, 15, 20, 20], dtype=val_dtype)
    queries = np.array([0, 1, 2, 3, 5, 6, 10, 15, 19, 20, 21, 100], dtype=val_dtype)
    got = lower_bound(
        _to_backend(sorted_vals, q),
        _to_backend(queries, q),
        dtype=out_dtype,
        queue=q,
    )
    assert got.dtype == np.dtype(out_dtype)
    np.testing.assert_array_equal(
        _to_host(got), np.searchsorted(sorted_vals, queries, side="left")
    )

    # Empty sorted_arr, empty queries, singleton sorted_arr
    empty = np.array([], dtype=val_dtype)
    got_empty_s = lower_bound(
        _to_backend(empty, q), _to_backend(queries, q), dtype=out_dtype, queue=q
    )
    np.testing.assert_array_equal(
        _to_host(got_empty_s), np.zeros(len(queries), dtype=out_dtype)
    )

    got_empty_q = lower_bound(
        _to_backend(sorted_vals, q), _to_backend(empty, q), dtype=out_dtype, queue=q
    )
    assert len(_to_host(got_empty_q)) == 0

    single = np.array([10], dtype=val_dtype)
    got_single = lower_bound(
        _to_backend(single, q), _to_backend(queries, q), dtype=out_dtype, queue=q
    )
    np.testing.assert_array_equal(
        _to_host(got_single), np.searchsorted(single, queries, side="left")
    )

    # Large random test
    rng = np.random.default_rng(777)
    if np.issubdtype(val_dtype, np.floating):
        big_s = np.sort(rng.normal(size=5000)).astype(val_dtype)
        big_q = rng.normal(scale=2.0, size=1000).astype(val_dtype)
    elif val_dtype is np.uint64:
        big_s = np.sort(rng.integers(0, 10000, size=5000, dtype=np.uint64))
        big_q = rng.integers(0, 11000, size=1000, dtype=np.uint64)
    else:
        big_s = np.sort(rng.integers(-5000, 5000, size=5000, dtype=val_dtype))
        big_q = rng.integers(-6000, 6000, size=1000, dtype=val_dtype)
    got_big = lower_bound(
        _to_backend(big_s, q), _to_backend(big_q, q), dtype=out_dtype, queue=q
    )
    np.testing.assert_array_equal(
        _to_host(got_big), np.searchsorted(big_s, big_q, side="left")
    )


# }}}


# {{{ 4d. segmented_sort (host + OpenCL)


@pytest.mark.parametrize("use_opencl", [False, True])
@pytest.mark.parametrize("val_dtype", [np.int32, np.int64, np.float32, np.float64])
@pytest.mark.parametrize("off_dtype", [np.int32, np.int64])
def test_segmented_sort_flat_and_rows(
    request, use_opencl: bool, val_dtype, off_dtype
) -> None:
    q = request.getfixturevalue("ocl_queue") if use_opencl else None
    if q is not None and val_dtype is np.float64 and not q.device.double_fp_config:
        pytest.skip("device lacks fp64")

    rng = np.random.default_rng(808)
    # Mix of empty (0), singleton (1), small (<=32), and Shell-sort (>32) rows
    row_lengths = [0, 1, 0, 2, 5, 17, 0, 32, 33, 1, 85, 0, 140, 3, 0]
    offs = np.zeros(len(row_lengths) + 1, dtype=off_dtype)
    np.cumsum(row_lengths, out=offs[1:])
    total = int(offs[-1])
    if np.issubdtype(val_dtype, np.floating):
        vals = rng.normal(size=total).astype(val_dtype)
    else:
        vals = rng.integers(-100, 100, size=total, dtype=val_dtype)

    expected = vals.copy()
    for r in range(len(row_lengths)):
        expected[offs[r] : offs[r + 1]].sort()

    # Flat (values, offsets) out-of-place
    vals_b = _to_backend(vals, q)
    offs_b = _to_backend(offs, q)
    got_b = segmented_sort(vals_b, offs_b, queue=q)
    np.testing.assert_array_equal(_to_host(got_b), expected)
    # Input must be untouched when inplace=False
    np.testing.assert_array_equal(_to_host(vals_b), vals)

    # Rows input out-of-place + inplace
    rows_in = Rows(vals_b, offsets=offs_b)
    rows_out = segmented_sort(rows_in, queue=q)
    assert isinstance(rows_out, Rows)
    np.testing.assert_array_equal(_to_host(rows_out.values), expected)
    np.testing.assert_array_equal(_to_host(rows_in.values), vals)

    rows_same = segmented_sort(rows_in, inplace=True, queue=q)
    assert rows_same is rows_in
    np.testing.assert_array_equal(_to_host(rows_in.values), expected)

    # Edge case: 0 rows (offsets = [0])
    empty_vals = _to_backend(np.array([], dtype=val_dtype), q)
    empty_offs = _to_backend(np.array([0], dtype=off_dtype), q)
    res_empty = segmented_sort(empty_vals, empty_offs, queue=q)
    assert len(_to_host(res_empty)) == 0


# }}}


# {{{ 5. End-to-end CSR canonicalization pipeline & context weak-cache GC


def test_opencl_csr_bin_to_segmented_sort_pipeline(ocl_queue) -> None:
    """Volumential-style List-1 CSR build + row canonicalization on device."""
    rng = np.random.default_rng(2027)
    n_boxes = 40
    n_edges = 800
    target_boxes = rng.integers(0, n_boxes, size=n_edges, dtype=np.int32)
    source_boxes = rng.integers(0, n_boxes * 4, size=n_edges, dtype=np.int32)

    rows_d = csr_bin(
        _to_backend(target_boxes, ocl_queue),
        n_boxes,
        values=_to_backend(source_boxes, ocl_queue),
        as_rows=True,
        queue=ocl_queue,
    )
    canon_d = segmented_sort(rows_d, queue=ocl_queue)
    assert isinstance(canon_d, Rows) and canon_d.on_device

    offs_h = canon_d.offsets.get()
    vals_h = canon_d.values.get()
    for b in range(n_boxes):
        expected_row = np.sort(source_boxes[target_boxes == b])
        np.testing.assert_array_equal(vals_h[offs_h[b] : offs_h[b + 1]], expected_row)


def test_opencl_context_weak_cache_eviction() -> None:
    cl = pytest.importorskip("pyopencl")
    import pyopencl.array as cla

    import loopty.stdlib.algorithms as alg

    gc.collect()
    base_len = len(alg._CL_CACHE)

    def _run_in_ephemeral_context() -> None:
        ctx = cl.create_some_context(interactive=False)
        q = cl.CommandQueue(ctx)
        arr = cla.to_device(q, np.array([1, 3, 5, 7], dtype=np.int32))
        _ = lower_bound(arr, arr, queue=q)
        assert ctx in alg._CL_CACHE

    _run_in_ephemeral_context()
    gc.collect()
    assert len(alg._CL_CACHE) == base_len


# }}}
