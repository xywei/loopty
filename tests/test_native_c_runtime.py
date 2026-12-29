# ruff: noqa: F821
"""Tests for Loopty's generic zero-copy Native-C host execution runtime."""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import textwrap
import weakref
from pathlib import Path

import numpy as np
import pytest
from lanky.ledger import Status

from loopty import (
    Arr,
    DType,
    Fin,
    Ragged,
    Real,
    Rows,
    Schedule,
    decided_facts,
    dims,
    invalidate_checked,
    kernel,
    reduce_sum,
)
from loopty.backends import disk_cache as _disk_cache
from loopty.backends.fast_math import MathPolicy
from loopty.backends.native_c import (
    BoundNativeCKernel,
    CompilerCapabilities,
    HostScratchPool,
    NativeCKernel,
    NativeCUnavailableError,
    cached_native_c_kernel,
    clear_native_c_cache,
    compile_native_c,
    find_c_compiler,
    host_cpu_fingerprint,
    native_c_available,
    parse_c_entrypoint,
    probe_c_compiler,
)

m_d, n_d, k_d = dims("m n k")
T_any = DType("T_any", default=np.float64)


@kernel
def _axpy_gen(
    x: Arr[Fin[n_d], T_any],
    y: Arr[Fin[n_d], T_any],
    alpha: T_any,
    out: Arr[Fin[n_d], T_any],
):
    for i in out.dom:
        out[i] = alpha * x[i] + y[i]


@kernel
def _add2d_f64(
    a: Arr[Fin[m_d], Fin[n_d], np.float64],
    b: Arr[Fin[m_d], Fin[n_d], np.float64],
    out: Arr[Fin[m_d], Fin[n_d], np.float64],
):
    for i, j in out.dom:
        out[i, j] = a[i, j] + b[i, j]


@kernel
def _bool_mask_f64(
    x: Arr[Fin[n_d], np.float64],
    mask: Arr[Fin[n_d], np.bool_],
    enable: np.bool_,
    out: Arr[Fin[n_d], np.float64],
):
    for i in out.dom:
        out[i] = x[i] if (mask[i] and enable) else 0.0


@kernel
def _int_affine(
    x: Arr[Fin[n_d], T_any],
    scale: T_any,
    bias: T_any,
    out: Arr[Fin[n_d], T_any],
):
    for i in out.dom:
        out[i] = x[i] * scale + bias


@kernel
def _spmv_csr(
    vals: Arr[Fin[m_d], Ragged("csr"), np.float64],
    cols: Arr[Fin[m_d], Ragged("csr"), Fin[n_d]],
    x: Arr[Fin[n_d], np.float64],
    y: Arr[Fin[m_d], np.float64],
):
    for r in y.dom:
        y[r] = reduce_sum(vals[r, j] * x[cols[r, j]] for j in vals.dom[r])


@kernel
def _gather1d(
    src: Arr[Fin[n_d], np.float64],
    idx: Arr[Fin[m_d], Fin[n_d]],
    out: Arr[Fin[m_d], np.float64],
):
    for i in out.dom:
        out[i] = src[idx[i]]


@kernel
def _gemm_f64(
    A: Arr[Fin[m_d], Fin[k_d], np.float64],
    B: Arr[Fin[k_d], Fin[n_d], np.float64],
    C: Arr[Fin[m_d], Fin[n_d], np.float64],
):
    for i, j in C.dom:
        C[i, j] = reduce_sum(A[i, t] * B[t, j] for t in A.dom[i])


@kernel
def _exact_fma(
    x: Arr[Fin[n_d], Real.exact],
    y: Arr[Fin[n_d], Real.exact],
):
    for i in y.dom:
        y[i] = x[i] * 2.0 + 1.0


@kernel
def _body_temp_scale(
    a: Arr[Fin[m_d], Fin[n_d], np.float32],
    b: Arr[Fin[m_d], Fin[n_d], np.float32],
    out: Arr[Fin[m_d], Fin[n_d], np.float32],
):
    tmp: Arr[Fin[m_d], Fin[n_d], np.float32]
    for i1, j1 in tmp.dom:
        tmp[i1, j1] = a[i1, j1] + b[i1, j1]
    for i2, j2 in out.dom:
        out[i2, j2] = tmp[i2, j2] * 3.0


@pytest.fixture
def isolated_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    from loopty.backends import native_c as _nc

    root = tmp_path / "loopty_nc_cache"
    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(root))
    monkeypatch.delenv("LOOPTY_NO_DISK_CACHE", raising=False)
    _disk_cache.clear_disk_cache(tiers=("native_libs",))
    _disk_cache.reset_disk_cache_session_stats()
    with _nc._CACHE_LOCK:
        _nc._LOADED_LIB_CACHE.clear()
        _nc._SCHEDULE_KERNEL_CACHE.clear()
    yield root
    with _nc._CACHE_LOCK:
        _nc._LOADED_LIB_CACHE.clear()
        _nc._SCHEDULE_KERNEL_CACHE.clear()


def _assert_zero_refuted(obj) -> None:
    if isinstance(obj, Schedule):
        facts = obj.facts()
    else:
        facts = decided_facts(obj.term)
    refuted = [f for f in facts if f.status is Status.REFUTED]
    assert refuted == [], f"unexpected REFUTED facts: {refuted}"


# ---------------------------------------------------------------------------
# Lazy import boundary & compiler discovery / capability probing
# ---------------------------------------------------------------------------


def test_lazy_import_boundary_preserved() -> None:
    """Importing loopty.backends.native_c imports no heavy backends or NumPy."""
    probe = textwrap.dedent(
        """
        import json, sys
        import loopty.backends.native_c as nc
        heavy = ("loopy", "islpy", "numpy", "pyopencl")
        loaded = [m for m in heavy if m in sys.modules]
        print(json.dumps({
            "loaded": loaded,
            "has_api": hasattr(nc, "compile_native_c"),
        }))
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["has_api"] is True
    assert out["loaded"] == []


def test_compiler_probing_and_capabilities() -> None:
    cc = find_c_compiler()
    assert cc is not None
    assert native_c_available() is True

    caps = probe_c_compiler()
    assert isinstance(caps, CompilerCapabilities)
    assert caps.compiler == cc
    assert caps.version_tag
    assert caps.machine
    assert caps.kind in ("gcc", "clang", "cc")
    # Cached hit returns identical instance
    assert probe_c_compiler() is caps

    fp = host_cpu_fingerprint()
    assert len(fp) == 12
    assert all(ch in "0123456789abcdef" for ch in fp)


def test_missing_compiler_raises_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_native_c_cache()
    monkeypatch.setattr(
        "loopty.backends.native_c.find_c_compiler", lambda *a, **kw: None
    )
    assert native_c_available() is False
    sched = Schedule(_add2d_f64, target="c")
    with pytest.raises(NativeCUnavailableError):
        sched.compile_c()


def test_parse_c_entrypoint_handles_qualifiers_and_complex() -> None:
    src = (
        "#include <complex.h>\n"
        "static inline double helper(double x) { return x; }\n"
        "void my_kernel(\n"
        "    int32_t const n,\n"
        "    double complex const *__restrict__ x,\n"
        "    float _Complex const alpha,\n"
        "    bool const flag,\n"
        "    double *restrict out\n"
        ")\n{\n}\n"
    )
    fn_name, params = parse_c_entrypoint(src)
    assert fn_name == "my_kernel"
    assert [p.name for p in params] == ["n", "x", "alpha", "flag", "out"]
    assert [p.dtype for p in params] == [
        np.dtype(np.int32),
        np.dtype(np.complex128),
        np.dtype(np.complex64),
        np.dtype(np.bool_),
        np.dtype(np.float64),
    ]
    assert [p.is_pointer for p in params] == [False, True, False, False, True]
    assert [p.is_const for p in params] == [True, True, True, True, False]


# ---------------------------------------------------------------------------
# All dtypes: FP64, FP32, complex64/128 (arrays & scalars), integers, bool
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dtype", "alpha", "rtol"),
    [
        (np.float64, 2.5, 1e-13),
        (np.float32, -1.25, 1e-6),
        (np.complex128, complex(1.5, -2.25), 1e-13),
        (np.complex64, complex(-0.75, 3.5), 1e-5),
    ],
)
def test_real_and_complex_arrays_and_scalars(
    isolated_cache: Path, dtype, alpha, rtol: float
) -> None:
    k = _axpy_gen.specialize(T_any=np.dtype(dtype))
    _assert_zero_refuted(k)
    sched = Schedule(k, target="c")
    _assert_zero_refuted(sched)

    knl = sched.compile_c()
    assert isinstance(knl, NativeCKernel)
    rng = np.random.default_rng(42)
    n = 37
    if np.issubdtype(dtype, np.complexfloating):
        base = np.float64 if dtype is np.complex128 else np.float32
        x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(dtype)
        y = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(dtype)
        out = np.full(n, np.nan + 1j * np.nan, dtype=dtype)
        _ = base
    else:
        x = rng.standard_normal(n).astype(dtype)
        y = rng.standard_normal(n).astype(dtype)
        out = np.full(n, np.nan, dtype=dtype)

    knl(x=x, y=y, alpha=alpha, out=out)
    assert knl.call_count == 1
    expected = dtype(alpha) * x + y
    np.testing.assert_allclose(out, expected, rtol=rtol, atol=rtol)

    # Positional argument call parity
    out2 = np.zeros_like(out)
    knl(x, y, alpha, out2)
    assert knl.call_count == 2
    np.testing.assert_allclose(out2, expected, rtol=rtol, atol=rtol)


@pytest.mark.parametrize(
    "dtype",
    [
        np.int8,
        np.uint8,
        np.int16,
        np.uint16,
        np.int32,
        np.uint32,
        np.int64,
        np.uint64,
    ],
)
def test_integer_dtypes_arrays_and_scalars(isolated_cache: Path, dtype) -> None:
    k = _int_affine.specialize(T_any=np.dtype(dtype))
    _assert_zero_refuted(k)
    knl = Schedule(k, target="c").compile_c()

    x = np.array([0, 1, 2, 3, 4, 5], dtype=dtype)
    out = np.zeros_like(x)
    knl(x=x, scale=3, bias=2, out=out)
    np.testing.assert_array_equal(out, x * dtype(3) + dtype(2))


def test_bool_arrays_and_scalars(isolated_cache: Path) -> None:
    _assert_zero_refuted(_bool_mask_f64)
    knl = Schedule(_bool_mask_f64, target="c").compile_c()

    x = np.array([1.5, -2.5, 3.0, 4.25, -5.0], dtype=np.float64)
    mask = np.array([True, False, True, False, True], dtype=np.bool_)
    out = np.full_like(x, np.nan)

    knl(x=x, mask=mask, enable=True, out=out)
    np.testing.assert_array_equal(out, np.where(mask, x, 0.0))

    knl(x=x, mask=mask, enable=False, out=out)
    np.testing.assert_array_equal(out, np.zeros_like(x))


# ---------------------------------------------------------------------------
# Strided arrays (<arr>_stride<ax>), zero-copy views & contiguity checks
# ---------------------------------------------------------------------------


def test_strided_views_zero_copy_inputs_and_outputs(isolated_cache: Path) -> None:
    _assert_zero_refuted(_add2d_f64)
    knl = Schedule(_add2d_f64, target="c").compile_c(strided=True)
    param_names = {p.name for p in knl.c_params}
    assert {"a_stride0", "a_stride1", "out_stride0", "out_stride1"} <= param_names

    rng = np.random.default_rng(7)
    big_a = rng.standard_normal((12, 16))
    big_b = rng.standard_normal((12, 16))
    big_out = np.full((12, 16), -999.0)

    # Non-contiguous strided slice views (step > 1 along both axes)
    a_view = big_a[1:11:2, 2:14:3]
    b_view = big_b[1:11:2, 2:14:3]
    out_view = big_out[1:11:2, 2:14:3]
    assert not a_view.flags.c_contiguous
    assert not out_view.flags.c_contiguous

    knl(a=a_view, b=b_view, out=out_view)
    np.testing.assert_allclose(out_view, a_view + b_view)
    # Untouched cells outside the strided view must remain sentinel -999.0
    assert big_out[0, 0] == -999.0
    assert big_out[1, 0] == -999.0

    # Transposed Fortran-order views (zero-copy in place!)
    f_a = np.asfortranarray(rng.standard_normal((7, 5)))
    f_b = np.asfortranarray(rng.standard_normal((7, 5)))
    f_out = np.asfortranarray(np.full((7, 5), np.nan))
    knl(a=f_a, b=f_b, out=f_out)
    np.testing.assert_allclose(f_out, f_a + f_b)


def test_contiguous_kernel_coerces_const_input_and_rejects_bad_output(
    isolated_cache: Path,
) -> None:
    knl = Schedule(_add2d_f64, target="c").compile_c()
    a_nc = np.arange(24, dtype=np.float64).reshape(4, 6)[:, ::2]
    b_c = np.ones((4, 3), dtype=np.float64)
    out_c = np.empty((4, 3), dtype=np.float64)

    # Const non-contiguous input is coerced cleanly
    knl(a=a_nc, b=b_c, out=out_c)
    np.testing.assert_allclose(out_c, a_nc + b_c)

    # Non-contiguous output rejected cleanly
    out_nc = np.empty((4, 6), dtype=np.float64)[:, ::2]
    with pytest.raises(ValueError, match="C-contiguous"):
        knl(a=b_c, b=b_c, out=out_nc)

    # Read-only output rejected cleanly
    out_ro = np.zeros((4, 3), dtype=np.float64)
    out_ro.setflags(write=False)
    with pytest.raises(ValueError, match="writeable"):
        knl(a=b_c, b=b_c, out=out_ro)


# ---------------------------------------------------------------------------
# Ragged CSR arrays & zero-length safe dummy pointers
# ---------------------------------------------------------------------------


def test_ragged_csr_rows_arr_and_explicit_offsets(isolated_cache: Path) -> None:
    _assert_zero_refuted(_spmv_csr)
    knl = Schedule(_spmv_csr, target="c").compile_c()

    off = np.array([0, 2, 2, 5], dtype=np.int32)
    vals_flat = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    cols_flat = np.array([0, 3, 1, 2, 3], dtype=np.int32)
    x = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    expected = np.array([1.0 * 10 + 2.0 * 40, 0.0, 3.0 * 20 + 4.0 * 30 + 5.0 * 40])

    # 1) Rows wrapper
    y1 = np.full(3, np.nan, dtype=np.float64)
    knl(vals=Rows(vals_flat, offsets=off), cols=Rows(cols_flat, offsets=off), x=x, y=y1)
    np.testing.assert_allclose(y1, expected)

    # 2) loopty.Arr ragged wrapper
    y2 = np.full(3, np.nan, dtype=np.float64)
    knl(vals=Arr(vals_flat, off), cols=Arr(cols_flat, off), x=x, y=y2)
    np.testing.assert_allclose(y2, expected)

    # 3) Raw flat arrays + explicit off_csr keyword
    y3 = np.full(3, np.nan, dtype=np.float64)
    knl(vals=vals_flat, cols=cols_flat, x=x, y=y3, off_csr=off)
    np.testing.assert_allclose(y3, expected)

    # 4) Empty ragged values (all rows empty -> dummy pointers, zero output)
    off_empty = np.array([0, 0, 0], dtype=np.int32)
    empty_vals = Rows(np.zeros(0, dtype=np.float64), offsets=off_empty)
    empty_cols = Rows(np.zeros(0, dtype=np.int32), offsets=off_empty)
    y_empty = np.full(2, np.nan, dtype=np.float64)
    knl(vals=empty_vals, cols=empty_cols, x=x, y=y_empty)
    np.testing.assert_array_equal(y_empty, np.zeros(2, dtype=np.float64))

    # 5) Zero rows (m == 0)
    off_zero = np.array([0], dtype=np.int32)
    y_zero = np.empty(0, dtype=np.float64)
    knl(
        vals=Rows(np.zeros(0, dtype=np.float64), offsets=off_zero),
        cols=Rows(np.zeros(0, dtype=np.int32), offsets=off_zero),
        x=x,
        y=y_zero,
    )
    assert y_zero.shape == (0,)


def test_zero_length_dense_arrays(isolated_cache: Path) -> None:
    knl = Schedule(_add2d_f64, target="c").compile_c()
    for shape in ((0, 5), (4, 0), (0, 0)):
        a = np.empty(shape, dtype=np.float64)
        b = np.empty(shape, dtype=np.float64)
        out = np.empty(shape, dtype=np.float64)
        knl(a=a, b=b, out=out)
        assert out.shape == shape


# ---------------------------------------------------------------------------
# OpenMP parallelism, exactness & body-local heap temporaries
# ---------------------------------------------------------------------------


def test_openmp_parallel_gemm_and_host_isa(isolated_cache: Path) -> None:
    _assert_zero_refuted(_gemm_f64)
    sched = (
        Schedule(_gemm_f64, target="c")
        .expand_reduction(_gemm_f64.C)
        .parallel(_gemm_f64.C.i)
        .simd(_gemm_f64.C.j)
        .with_host_isa()
    )
    _assert_zero_refuted(sched)

    knl = sched.compile_c()
    caps = probe_c_compiler()
    assert caps is not None
    if caps.supports_openmp:
        assert "-fopenmp" in knl.compile_flags
    if caps.supports_march_native:
        assert "-march=native" in knl.compile_flags

    rng = np.random.default_rng(123)
    A = rng.standard_normal((64, 48))
    B = rng.standard_normal((48, 56))
    C = np.full((64, 56), np.nan)
    knl(A=A, B=B, C=C)
    assert np.all(np.isfinite(C))
    np.testing.assert_allclose(C, A @ B, rtol=1e-12, atol=1e-12)

    # Portable compilation omits -march=native
    knl_port = sched.compile_c(native=False)
    assert "-march=native" not in knl_port.compile_flags


def test_exact_schedule_forbids_fast_math_and_contraction(
    isolated_cache: Path,
) -> None:
    _assert_zero_refuted(_exact_fma)
    sched = Schedule(_exact_fma, target="c").with_host_isa(contract=False)
    _assert_zero_refuted(sched)

    knl = sched.compile_c()
    assert "-ffp-contract=off" in knl.compile_flags
    assert "-fno-fast-math" in knl.compile_flags
    assert "-fcx-limited-range" not in knl.compile_flags

    x = np.linspace(-3.0, 3.0, 17, dtype=np.float64)
    y = np.full_like(x, np.nan)
    knl(x=x, y=y)
    np.testing.assert_array_equal(y, x * 2.0 + 1.0)

    with pytest.raises(ValueError, match="cannot weaken"):
        sched.compile_c(fast_math=True)
    with pytest.raises(ValueError, match="forbids floating-point contraction"):
        sched.compile_c(contract=True)
    with pytest.raises(ValueError, match="cannot weaken"):
        sched.compile_c(math_policy=MathPolicy("approx"))


def test_body_local_heap_temporary_backed_by_scratch_pool(
    isolated_cache: Path,
) -> None:
    _assert_zero_refuted(_body_temp_scale)
    sched = Schedule(_body_temp_scale, target="c")
    _assert_zero_refuted(sched)

    knl = sched.compile_c()
    rng = np.random.default_rng(9)
    a = rng.standard_normal((20, 32)).astype(np.float32)
    b = rng.standard_normal((20, 32)).astype(np.float32)
    out = np.full_like(a, np.nan)

    knl(a=a, b=b, out=out)
    np.testing.assert_allclose(out, (a + b) * 3.0, rtol=1e-6, atol=1e-6)
    assert "tmp" in knl.scratch_pool
    first_ptr = int(knl.scratch_pool.get("tmp", a.shape, np.float32).ctypes.data)

    # Repeated invocation reuses the same aligned scratch buffer (zero realloc)
    out2 = np.full_like(a, np.nan)
    knl(a=a, b=b, out=out2)
    second_ptr = int(knl.scratch_pool.get("tmp", a.shape, np.float32).ctypes.data)
    assert first_ptr == second_ptr
    np.testing.assert_allclose(out2, (a + b) * 3.0, rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# HostScratchPool unit tests
# ---------------------------------------------------------------------------


def test_host_scratch_pool_alignment_growth_and_reuse() -> None:
    pool = HostScratchPool(alignment=64)
    assert pool.alignment == 64
    assert len(pool) == 0

    buf1 = pool.get("work", (100, 8), np.float64)
    assert buf1.shape == (100, 8)
    assert buf1.dtype == np.dtype(np.float64)
    assert buf1.flags.c_contiguous
    assert int(buf1.ctypes.data) % 64 == 0
    ptr1 = int(buf1.ctypes.data)

    # Smaller / equal view reuses exact same backing allocation
    buf2 = pool.get("work", (50, 4), np.float32, zero=True)
    assert int(buf2.ctypes.data) == ptr1
    assert np.all(buf2 == 0)

    # Larger view grows and remains 64-byte aligned
    buf3 = pool.get("work", (4096,), np.complex128)
    assert int(buf3.ctypes.data) % 64 == 0
    assert pool.total_bytes >= 4096 * 16
    assert "work" in pool

    # Zero-length shape returns valid empty array without disturbing slot
    empty = pool.get("work", (0, 4), np.float64)
    assert empty.shape == (0, 4)

    pool.clear("work")
    assert len(pool) == 0

    with pytest.raises(ValueError, match="power of two"):
        HostScratchPool(alignment=48)


# ---------------------------------------------------------------------------
# checking_once, shape-binding fast path, bind() & error checks
# ---------------------------------------------------------------------------


def test_checking_once_and_invalidate_checked(isolated_cache: Path) -> None:
    _assert_zero_refuted(_gather1d)
    sched = Schedule(_gather1d, target="c")
    _assert_zero_refuted(sched)

    # Default checking_once=True auto-memoizes read-only checked input `idx`
    knl = sched.compile_c()
    assert knl.contract is not None
    assert "idx" in knl.contract.once

    src = np.arange(10, dtype=np.float64) * 2.0
    idx = np.array([9, 0, 4, 2], dtype=np.int32)
    out = np.full(4, np.nan, dtype=np.float64)

    knl(src=src, idx=idx, out=out)
    np.testing.assert_array_equal(out, src[idx])
    assert knl.contract.runs["idx"] == 1

    # Second call with same live idx buffer hits checking_once cache (no rescan)
    knl(src=src, idx=idx, out=out)
    assert knl.contract.runs["idx"] == 1

    # Explicit invalidation triggers re-check on next call
    invalidate_checked(idx)
    knl(src=src, idx=idx, out=out)
    assert knl.contract.runs["idx"] == 2

    # Out-of-bounds index is caught before entering C
    bad_idx = np.array([0, 10, 1, 2], dtype=np.int32)
    with pytest.raises(ValueError, match="Fin"):
        knl(src=src, idx=bad_idx, out=out)

    # checking_once=False re-checks on every call
    knl_strict = sched.compile_c(checking_once=False)
    assert knl_strict.contract is not None
    knl_strict(src=src, idx=idx, out=out)
    knl_strict(src=src, idx=idx, out=out)
    assert knl_strict.contract.runs["idx"] == 2

    # .checking_once("idx") shares compiled .so and memoizes
    knl_once = knl_strict.checking_once("idx")
    assert knl_once.so_path == knl_strict.so_path
    idx2 = np.array([1, 3, 5, 7], dtype=np.int32)
    knl_once(src=src, idx=idx2, out=out)
    knl_once(src=src, idx=idx2, out=out)
    assert knl_once.contract is not None
    assert knl_once.contract.runs["idx"] == 1


def test_shape_binding_fast_path_and_bound_kernel(isolated_cache: Path) -> None:
    knl = Schedule(_add2d_f64, target="c").compile_c()
    a = np.ones((4, 5), dtype=np.float64)
    b = np.full((4, 5), 2.0, dtype=np.float64)
    out = np.zeros((4, 5), dtype=np.float64)

    knl(a=a, b=b, out=out)
    assert knl._last_shape_plan is not None
    first_plan = knl._last_shape_plan

    # Identical shapes hit cached shape plan
    a2 = np.full((4, 5), 3.0, dtype=np.float64)
    knl(a=a2, b=b, out=out)
    assert knl._last_shape_plan is first_plan
    np.testing.assert_array_equal(out, a2 + b)

    # Changing shapes updates shape plan seamlessly
    a3 = np.full((3, 7), 4.0, dtype=np.float64)
    b3 = np.full((3, 7), 5.0, dtype=np.float64)
    out3 = np.zeros((3, 7), dtype=np.float64)
    knl(a=a3, b=b3, out=out3)
    assert knl._last_shape_plan is not first_plan
    np.testing.assert_array_equal(out3, a3 + b3)

    # Shape mismatch raises ValueError
    with pytest.raises(ValueError, match="dimension"):
        knl(a=a, b=b3, out=out)

    # BoundNativeCKernel fast path over fixed buffers
    bound = knl.bind(a=a, b=b, out=out)
    assert isinstance(bound, BoundNativeCKernel)
    out.fill(0.0)
    bound()
    np.testing.assert_array_equal(out, a + b)
    a[...] = 10.0
    bound()
    np.testing.assert_array_equal(out, a + b)

    # Mutating bound buffer metadata raises clearly
    a.setflags(write=False)
    with pytest.raises(ValueError, match="prepared buffer changed layout"):
        bound()


# ---------------------------------------------------------------------------
# Persistent disk cache (cross-process hit) & cache helpers
# ---------------------------------------------------------------------------


def test_cross_process_disk_cache_hit_and_disabled_mode(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cross_proc_cache"
    env = dict(os.environ)
    env["LOOPTY_CACHE_DIR"] = str(cache_dir)
    env.pop("LOOPTY_NO_DISK_CACHE", None)

    script = textwrap.dedent(
        """
        import json, numpy as np
        from loopty import Arr, Fin, Schedule, dims, kernel
        from loopty.backends import disk_cache as _disk_cache

        (n,) = dims("n")

        @kernel
        def scale_vec(
            x: Arr[Fin[n], np.float64],
            out: Arr[Fin[n], np.float64],
        ):
            for i in out.dom:
                out[i] = x[i] * 2.5

        _disk_cache.reset_disk_cache_session_stats()
        knl = Schedule(scale_vec, target="c").compile_c()
        x = np.arange(8, dtype=np.float64)
        out = np.zeros(8, dtype=np.float64)
        knl(x=x, out=out)
        stats = _disk_cache.disk_cache_stats()["session"]["native_libs"]
        print(json.dumps({
            "so": str(knl.so_path),
            "sum": float(out.sum()),
            "hits": stats["hits"],
            "writes": stats["writes"],
        }))
        """
    )

    p1 = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        check=True,
        timeout=120,
    )
    r1 = json.loads(p1.stdout.strip().splitlines()[-1])
    assert r1["sum"] == pytest.approx(2.5 * sum(range(8)))
    assert r1["writes"] >= 1

    # Second process must hit Tier-1 persistent native_libs cache with 0 writes!
    p2 = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        check=True,
        timeout=120,
    )
    r2 = json.loads(p2.stdout.strip().splitlines()[-1])
    assert r2["sum"] == pytest.approx(2.5 * sum(range(8)))
    assert r2["so"] == r1["so"]
    assert r2["hits"] >= 1
    assert r2["writes"] == 0

    # LOOPTY_NO_DISK_CACHE=1 still compiles and runs cleanly via ephemeral dir
    env_off = dict(env)
    env_off["LOOPTY_NO_DISK_CACHE"] = "1"
    p3 = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env_off,
        check=True,
        timeout=120,
    )
    r3 = json.loads(p3.stdout.strip().splitlines()[-1])
    assert r3["sum"] == pytest.approx(2.5 * sum(range(8)))
    assert r3["writes"] == 0


def test_cached_native_c_kernel_and_retargeting(isolated_cache: Path) -> None:
    built = 0

    def _builder() -> Schedule:
        nonlocal built
        built += 1
        # Even a non-C schedule is retargeted automatically by compile_native_c
        return Schedule(_add2d_f64, target="opencl")

    k1 = cached_native_c_kernel(("add2d", "f64"), _builder)
    k2 = cached_native_c_kernel(("add2d", "f64"), _builder)
    assert k1 is k2
    assert built == 1

    a = np.ones((2, 3), dtype=np.float64)
    b = np.full((2, 3), 4.0, dtype=np.float64)
    out = np.zeros((2, 3), dtype=np.float64)
    k1(a=a, b=b, out=out)
    np.testing.assert_array_equal(out, a + b)

    # Also test direct compile_native_c + clear_native_c_cache(remove_disk=True)
    k3 = compile_native_c(Schedule(_add2d_f64, target="c"))
    assert k3.so_path.exists()
    clear_native_c_cache(remove_disk=True)
    assert not k3.so_path.exists()


def test_bind_releases_bound_arrays_immediately_while_kernel_cached(
    isolated_cache: Path,
) -> None:
    """``NativeCKernel.bind()`` must not retain strong references to caller arrays.

    Regression test: ``_prepare_invocation(..., for_bind=True)`` previously
    stashed bound arrays on ``self._last_bind_meta`` without clearing it,
    keeping caller scratch arrays alive until kernel eviction.
    """
    knl = cached_native_c_kernel(
        ("add2d_bind_lifetime", "f64"),
        lambda: Schedule(_add2d_f64, target="c"),
    )

    a = np.ones((4, 5), dtype=np.float64)
    b = np.full((4, 5), 2.0, dtype=np.float64)
    out = np.zeros((4, 5), dtype=np.float64)
    ref_a = weakref.ref(a)
    ref_b = weakref.ref(b)
    ref_out = weakref.ref(out)

    bound = knl.bind(a=a, b=b, out=out)
    bound()
    np.testing.assert_array_equal(out, a + b)
    assert not hasattr(knl, "_last_bind_meta")

    del bound, a, b, out
    gc.collect()

    assert ref_a() is None
    assert ref_b() is None
    assert ref_out() is None
    assert knl.call_count == 1


def test_bind_replace_and_swap_release_old_arrays(isolated_cache: Path) -> None:
    """``BoundNativeCKernel.replace()`` and override calls must not leak old buffers."""
    knl = Schedule(_add2d_f64, target="c").compile_c()

    a1 = np.ones((3, 4), dtype=np.float64)
    b1 = np.full((3, 4), 2.0, dtype=np.float64)
    out1 = np.zeros((3, 4), dtype=np.float64)
    ref_a1 = weakref.ref(a1)
    ref_b1 = weakref.ref(b1)
    ref_out1 = weakref.ref(out1)

    bound1 = knl.bind(a=a1, b=b1, out=out1)
    bound1()
    np.testing.assert_array_equal(out1, 3.0)

    a2 = np.full((3, 4), 5.0, dtype=np.float64)
    ref_a2 = weakref.ref(a2)
    bound2 = bound1.replace(a=a2)
    bound2()
    np.testing.assert_array_equal(out1, 7.0)

    # Dropping bound1 and a1 must immediately free a1 even while bound2 lives.
    del bound1, a1
    gc.collect()
    assert ref_a1() is None

    # Temporary override call must not retain the overridden array.
    a3 = np.full((3, 4), 9.0, dtype=np.float64)
    ref_a3 = weakref.ref(a3)
    bound2(a=a3)
    np.testing.assert_array_equal(out1, 11.0)
    del a3
    gc.collect()
    assert ref_a3() is None

    del bound2, a2, b1, out1
    gc.collect()
    assert ref_a2() is None
    assert ref_b1() is None
    assert ref_out1() is None


def test_bind_variant_and_value_checked_replace_release_arrays(
    isolated_cache: Path,
) -> None:
    """Polymorphic variant ``bind()`` and value-checked slow validation do not leak."""
    knl = Schedule(_gather1d, target="c").compile_c(checking_once=False)

    src = np.arange(10, dtype=np.float64) * 3.0
    idx = np.array([2, 0, 7, 1], dtype=np.int64)
    out = np.zeros(4, dtype=np.float64)
    ref_src = weakref.ref(src)
    ref_idx = weakref.ref(idx)
    ref_out = weakref.ref(out)

    bound = knl.bind(src=src, idx=idx, out=out)
    bound()
    np.testing.assert_array_equal(out, src[idx])
    assert not hasattr(knl, "_last_bind_meta")
    assert all(not hasattr(v, "_last_bind_meta") for v in knl._variants.values())

    # Value-checked replace() triggers _slow_val -> _prepare_invocation(for_bind=True)
    idx2 = np.array([9, 4, 3, 0], dtype=np.int64)
    ref_idx2 = weakref.ref(idx2)
    bound2 = bound.replace(idx=idx2)
    bound2()
    np.testing.assert_array_equal(out, src[idx2])
    assert all(not hasattr(v, "_last_bind_meta") for v in knl._variants.values())

    del bound, idx
    gc.collect()
    assert ref_idx() is None

    del bound2, src, idx2, out
    gc.collect()
    assert ref_src() is None
    assert ref_idx2() is None
    assert ref_out() is None


def test_public_helper_ergonomics_exports() -> None:
    """``detect_host_c_isa``, ``HostCIsa``, and ``resolve_sizes`` are exposed."""
    import loopty
    import loopty.backends.c_isa_simd as c_isa_simd
    import loopty.backends.native_c as native_c
    import loopty.ir.contract as contract

    assert loopty.detect_host_c_isa is c_isa_simd.detect_host_c_isa
    assert loopty.HostCIsa is c_isa_simd.HostCIsa
    assert native_c.detect_host_c_isa is c_isa_simd.detect_host_c_isa
    assert native_c.HostCIsa is c_isa_simd.HostCIsa
    assert loopty.resolve_sizes is contract.resolve_sizes
    assert len(loopty.__all__) <= 100

    isa = loopty.detect_host_c_isa()
    assert isinstance(isa, loopty.HostCIsa)
    assert isinstance(isa.arch, str) and isa.arch

    sizes = loopty.resolve_sizes(
        _add2d_f64.arg_types,
        {"a": np.zeros((3, 5), dtype=np.float64)},
    )
    assert sizes == {"m": 3, "n": 5}
