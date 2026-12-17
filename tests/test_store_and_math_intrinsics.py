"""Tests for PR-U1: ``loopty.store``, constant-``Fin`` ``reduce_min``/``reduce_max``,
and ``loopty.math`` bitwise + special functions across native, C, and OpenCL PoCL.
"""

from __future__ import annotations

import math as python_math

import numpy as np
import pytest
from lanky.ledger import Status
from lanky.prelude import Bool, Int, Real

from loopty import (
    Arr,
    Const,
    DType,
    Fin,
    Schedule,
    TraceError,
    kernel,
    reduce_max,
    reduce_min,
    reduce_sum,
    store,
)
from loopty.executor import LoopyExecutor, emit_code
from loopty.math import (
    bit_and,
    bit_or,
    bit_xor,
    clz,
    erf,
    erfc,
    exp1,
    isfinite,
    lshift,
    popcount,
    rint,
    rshift,
    where,
)

pytest.importorskip("loopy")


def _opencl() -> None:
    cl = pytest.importorskip("pyopencl")
    try:
        if not any(platform.get_devices() for platform in cl.get_platforms()):
            pytest.skip("no OpenCL device")
    except cl.LogicError:
        pytest.skip("no OpenCL device")


# =========================================================================
# 1. loopty.store(out, idx, val, *, accumulate=False)
# =========================================================================

T_INEXACT = DType("T", default=Real, kind="inexact")


@kernel
def store_1d(
    x: Arr[Fin[n], T_INEXACT],  # noqa: F821
    out: Arr[Fin[n], T_INEXACT],  # noqa: F821
    accumulate: Const[bool] = False,
):
    for i in out.dom:
        store(out, i, 2.0 * x[i], accumulate=accumulate)


@kernel
def store_3d_reduce(
    a: Arr[Fin[nb], Fin[no], Fin[nk], T_INEXACT],  # noqa: F821
    b: Arr[Fin[nk], Fin[nr], T_INEXACT],  # noqa: F821
    out: Arr[Fin[nb], Fin[no], Fin[nr], T_INEXACT],  # noqa: F821
    accumulate: Const[bool] = False,
):
    for bi in out.dom:
        for oi in out.dom[bi]:
            for ri in out.dom[bi, oi]:
                val = reduce_sum(a[bi, oi, ki] * b[ki, ri] for ki in b.dom)
                store(out, (bi, oi, ri), val, accumulate=accumulate)


@kernel
def store_scatter_atomic(
    idx: Arr[Fin[m], Fin[n]],  # noqa: F821
    vals: Arr[Fin[m], Real],  # noqa: F821
    out: Arr[Fin[n], Real],  # noqa: F821
    accumulate: Const[bool] = True,
):
    for i in idx.dom:
        store(out, idx[i], vals[i], accumulate=accumulate)


def test_store_1d_trace_kind_and_location() -> None:
    k_assign = store_1d.specialize(accumulate=False)
    k_accum = store_1d.specialize(accumulate=True)
    assert k_assign.term.stmts[0].kind == "assign"
    assert k_accum.term.stmts[0].kind == "accumulate"
    assert "test_store_and_math_intrinsics.py" in k_assign.term.stmts[0].where
    assert "test_store_and_math_intrinsics.py" in k_accum.term.stmts[0].where


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("accumulate", [False, True])
def test_store_1d_native_and_c(dtype, accumulate: bool) -> None:
    rng = np.random.default_rng(10)
    x = rng.normal(size=8).astype(dtype)
    init = rng.normal(size=8).astype(dtype)
    if np.issubdtype(dtype, np.complexfloating):
        x = x + 1j * rng.normal(size=8)
        init = init + 1j * rng.normal(size=8)
    expected = init + 2.0 * x if accumulate else 2.0 * x

    kern = store_1d.specialize(T=dtype, accumulate=accumulate)
    out_native = Arr.from_numpy(init.copy())
    kern(x=Arr.from_numpy(x), out=out_native)
    np.testing.assert_allclose(out_native.numpy(), expected, rtol=1e-14, atol=1e-14)

    compiled = LoopyExecutor().run(kern, x=x, out=init.copy())["out"]
    np.testing.assert_allclose(compiled, expected, rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("accumulate", [False, True])
def test_store_3d_reduce_native_and_c(dtype, accumulate: bool) -> None:
    rng = np.random.default_rng(11)
    a = rng.normal(size=(2, 3, 4)).astype(dtype)
    b = rng.normal(size=(4, 5)).astype(dtype)
    init = rng.normal(size=(2, 3, 5)).astype(dtype)
    if np.issubdtype(dtype, np.complexfloating):
        a = a + 1j * rng.normal(size=(2, 3, 4))
        b = b + 1j * rng.normal(size=(4, 5))
        init = init + 1j * rng.normal(size=(2, 3, 5))
    prod = np.einsum("bok,kr->bor", a, b)
    expected = init + prod if accumulate else prod

    kern = store_3d_reduce.specialize(T=dtype, accumulate=accumulate)
    assert kern.term.stmts[0].kind == ("accumulate" if accumulate else "assign")

    out_native = Arr.from_numpy(init.copy())
    kern(a=Arr.from_numpy(a), b=Arr.from_numpy(b), out=out_native)
    np.testing.assert_allclose(out_native.numpy(), expected, rtol=1e-13, atol=1e-13)

    compiled = LoopyExecutor().run(kern, a=a, b=b, out=init.copy())["out"]
    np.testing.assert_allclose(compiled, expected, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("accumulate", [False, True])
def test_store_opencl_1d_and_3d(dtype, accumulate: bool) -> None:
    _opencl()
    rng = np.random.default_rng(12)
    x = rng.normal(size=8).astype(dtype)
    init = rng.normal(size=8).astype(dtype)
    if np.issubdtype(dtype, np.complexfloating):
        x = x + 1j * rng.normal(size=8)
        init = init + 1j * rng.normal(size=8)
    expected = init + 2.0 * x if accumulate else 2.0 * x

    kern1 = store_1d.specialize(T=dtype, accumulate=accumulate)
    got1 = LoopyExecutor(target="opencl").run(kern1, x=x, out=init.copy())["out"]
    np.testing.assert_allclose(got1, expected, rtol=1e-14, atol=1e-14)

    a = rng.normal(size=(2, 3, 4)).astype(dtype)
    b = rng.normal(size=(4, 5)).astype(dtype)
    init3 = rng.normal(size=(2, 3, 5)).astype(dtype)
    if np.issubdtype(dtype, np.complexfloating):
        a = a + 1j * rng.normal(size=(2, 3, 4))
        b = b + 1j * rng.normal(size=(4, 5))
        init3 = init3 + 1j * rng.normal(size=(2, 3, 5))
    prod = np.einsum("bok,kr->bor", a, b)
    expected3 = init3 + prod if accumulate else prod

    kern3 = store_3d_reduce.specialize(T=dtype, accumulate=accumulate)
    got3 = LoopyExecutor(target="opencl").run(kern3, a=a, b=b, out=init3.copy())["out"]
    np.testing.assert_allclose(got3, expected3, rtol=1e-13, atol=1e-13)


def test_store_preserves_atomic_accumulation() -> None:
    kern = store_scatter_atomic.specialize(accumulate=True)
    assert kern.term.stmts[0].kind == "accumulate"
    sched = Schedule(kern).atomic(kern.out)
    idx = np.array([0, 1, 0, 2, 1, 0], dtype=np.int32)
    vals = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64)
    out = np.array([10.0, 20.0, 30.0], dtype=np.float64)
    got = LoopyExecutor().run(sched, idx=idx, vals=vals, out=out.copy())["out"]
    np.testing.assert_allclose(got, [20.0, 27.0, 34.0])


def test_store_refuses_symbolic_accumulate() -> None:
    @kernel
    def bad_store(
        x: Arr[Fin[n], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
        acc: Bool,
    ):
        for i in out.dom:
            store(out, i, x[i], accumulate=acc)

    with pytest.raises(TraceError, match="Const\\[bool\\]"):
        bad_store.trace()


# =========================================================================
# 2. Constant-Fin reduce_min / reduce_max
# =========================================================================


T_NUM = DType("T_NUM", default=Real)
T_INT = DType("T_INT", default=Int, kind="integer")


@kernel
def const_fin_1(
    x: Arr[Fin[n], Fin[1], T_NUM],  # noqa: F821
    lo: Arr[Fin[n], T_NUM],  # noqa: F821
    hi: Arr[Fin[n], T_NUM],  # noqa: F821
):
    for i in lo.dom:
        lo[i] = reduce_min(x[i, d] for d in Fin[1])
        hi[i] = reduce_max(x[i, d] for d in Fin[1])


@kernel
def const_fin_2(
    x: Arr[Fin[n], Fin[2], T_NUM],  # noqa: F821
    lo: Arr[Fin[n], T_NUM],  # noqa: F821
    hi: Arr[Fin[n], T_NUM],  # noqa: F821
):
    for i in lo.dom:
        lo[i] = reduce_min(x[i, d] for d in Fin[2])
        hi[i] = reduce_max(x[i, d] for d in Fin[2])


@kernel
def const_fin_3(
    x: Arr[Fin[n], Fin[3], T_NUM],  # noqa: F821
    lo: Arr[Fin[n], T_NUM],  # noqa: F821
    hi: Arr[Fin[n], T_NUM],  # noqa: F821
):
    for i in lo.dom:
        lo[i] = reduce_min(x[i, d] for d in Fin[3])
        hi[i] = reduce_max(x[i, d] for d in Fin[3])


@kernel
def const_fin_4(
    x: Arr[Fin[n], Fin[4], T_NUM],  # noqa: F821
    lo: Arr[Fin[n], T_NUM],  # noqa: F821
    hi: Arr[Fin[n], T_NUM],  # noqa: F821
):
    for i in lo.dom:
        lo[i] = reduce_min(x[i, d] for d in Fin[4])
        hi[i] = reduce_max(x[i, d] for d in Fin[4])


_CONST_FIN_KERNELS = {1: const_fin_1, 2: const_fin_2, 3: const_fin_3, 4: const_fin_4}


def _make_const_fin_extreme_kernels(dim: int, dtype: type):
    return _CONST_FIN_KERNELS[dim].specialize(T_NUM=dtype)


@pytest.mark.parametrize("dim", [1, 2, 3, 4])
@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.float32, np.float64])
def test_const_fin_reduce_min_max_native_and_c(dim: int, dtype) -> None:
    kern = _make_const_fin_extreme_kernels(dim, dtype)
    rng = np.random.default_rng(100 + dim)
    if np.issubdtype(dtype, np.integer):
        x = rng.integers(-1000, 1000, size=(7, dim), dtype=dtype)
    else:
        x = rng.normal(size=(7, dim)).astype(dtype)

    lo_nat = Arr.zeros(7, dtype)
    hi_nat = Arr.zeros(7, dtype)
    kern(x=Arr.from_numpy(x), lo=lo_nat, hi=hi_nat)
    np.testing.assert_array_equal(lo_nat.numpy(), x.min(axis=1))
    np.testing.assert_array_equal(hi_nat.numpy(), x.max(axis=1))

    res = LoopyExecutor().run(
        kern, x=x, lo=np.zeros(7, dtype), hi=np.zeros(7, dtype)
    )
    np.testing.assert_array_equal(res["lo"], x.min(axis=1))
    np.testing.assert_array_equal(res["hi"], x.max(axis=1))

    fact = LoopyExecutor().differential(
        kern,
        Schedule(kern),
        {"x": Arr.from_numpy(x), "lo": Arr.zeros(7, dtype), "hi": Arr.zeros(7, dtype)},
    )
    assert fact.status is Status.TESTED, fact.provenance


@pytest.mark.parametrize("dim", [1, 2, 3, 4])
@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.float32, np.float64])
def test_const_fin_reduce_min_max_opencl(dim: int, dtype) -> None:
    _opencl()
    kern = _make_const_fin_extreme_kernels(dim, dtype)
    rng = np.random.default_rng(200 + dim)
    if np.issubdtype(dtype, np.integer):
        x = rng.integers(-1000, 1000, size=(7, dim), dtype=dtype)
    else:
        x = rng.normal(size=(7, dim)).astype(dtype)

    sched = Schedule(kern, target="opencl").tag(kern.i, "g.0")
    res = LoopyExecutor(target="opencl").run(
        sched, x=x, lo=np.zeros(7, dtype), hi=np.zeros(7, dtype)
    )
    np.testing.assert_array_equal(res["lo"], x.min(axis=1))
    np.testing.assert_array_equal(res["hi"], x.max(axis=1))


def test_const_fin_reduce_refuses_complex_bool_and_empty() -> None:
    @kernel
    def bad_complex(
        z: Arr[Fin[n], Fin[3], np.complex128],  # noqa: F821
        out: Arr[Fin[n], np.complex128],  # noqa: F821
    ):
        for i in out.dom:
            out[i] = reduce_max(z[i, d] for d in Fin[3])

    @kernel
    def bad_bool(
        b: Arr[Fin[n], Fin[3], Bool],  # noqa: F821
        out: Arr[Fin[n], Bool],  # noqa: F821
    ):
        for i in out.dom:
            out[i] = reduce_min(b[i, d] for d in Fin[3])

    with pytest.raises(TraceError, match="complex numbers have no order"):
        bad_complex.trace()
    with pytest.raises(TraceError, match="truth values"):
        bad_bool.trace()
    with pytest.raises(ValueError, match="has no terms"):
        reduce_min(d for d in Fin[0])


# =========================================================================
# 3. Bitwise & Morton Intrinsics
# =========================================================================


@kernel
def _bitwise_ops_generic(
    a: Arr[Fin[n], T_INT],  # noqa: F821
    b: Arr[Fin[n], T_INT],  # noqa: F821
    s: Arr[Fin[n], T_INT],  # noqa: F821
    out_bin: Arr[Fin[n], Fin[5], T_INT],  # noqa: F821
    out_cnt: Arr[Fin[n], Fin[2], np.int32],  # noqa: F821
):
    for i in a.dom:
        out_bin[i, 0] = bit_and(a[i], b[i])
        out_bin[i, 1] = bit_or(a[i], b[i])
        out_bin[i, 2] = bit_xor(a[i], b[i])
        out_bin[i, 3] = lshift(a[i], s[i])
        out_bin[i, 4] = rshift(a[i], s[i])
        out_cnt[i, 0] = popcount(a[i])
        out_cnt[i, 1] = clz(a[i])


def _make_bitwise_kernel(dtype: type):
    return _bitwise_ops_generic.specialize(T_INT=dtype)


@kernel
def bitwise_in_guard(
    a: Arr[Fin[n], np.uint32],  # noqa: F821
    out: Arr[Fin[n], np.int32],  # noqa: F821
):
    for i in out.dom:
        if bit_and(a[i], 1) != 0:
            out[i] = popcount(a[i]) + clz(i)


@kernel
def morton_2d_roundtrip(
    xs: Arr[Fin[n], np.uint32],  # noqa: F821
    ys: Arr[Fin[n], np.uint32],  # noqa: F821
    codes: Arr[Fin[n], np.uint64],  # noqa: F821
    dx: Arr[Fin[n], np.uint32],  # noqa: F821
    dy: Arr[Fin[n], np.uint32],  # noqa: F821
):
    """2D Morton (Z-order) 32->64 encode and 64->32 decode."""
    for i in codes.dom:
        x = bit_and(bit_or(xs[i], np.uint64(0)), 0xFFFFFFFF)
        x = bit_and(bit_or(x, lshift(x, 16)), 0x0000FFFF0000FFFF)
        x = bit_and(bit_or(x, lshift(x, 8)), 0x00FF00FF00FF00FF)
        x = bit_and(bit_or(x, lshift(x, 4)), 0x0F0F0F0F0F0F0F0F)
        x = bit_and(bit_or(x, lshift(x, 2)), 0x3333333333333333)
        x = bit_and(bit_or(x, lshift(x, 1)), 0x5555555555555555)

        y = bit_and(bit_or(ys[i], np.uint64(0)), 0xFFFFFFFF)
        y = bit_and(bit_or(y, lshift(y, 16)), 0x0000FFFF0000FFFF)
        y = bit_and(bit_or(y, lshift(y, 8)), 0x00FF00FF00FF00FF)
        y = bit_and(bit_or(y, lshift(y, 4)), 0x0F0F0F0F0F0F0F0F)
        y = bit_and(bit_or(y, lshift(y, 2)), 0x3333333333333333)
        y = bit_and(bit_or(y, lshift(y, 1)), 0x5555555555555555)

        c = bit_or(x, lshift(y, 1))
        codes[i] = c

        ux = bit_and(c, 0x5555555555555555)
        ux = bit_and(bit_or(ux, rshift(ux, 1)), 0x3333333333333333)
        ux = bit_and(bit_or(ux, rshift(ux, 2)), 0x0F0F0F0F0F0F0F0F)
        ux = bit_and(bit_or(ux, rshift(ux, 4)), 0x00FF00FF00FF00FF)
        ux = bit_and(bit_or(ux, rshift(ux, 8)), 0x0000FFFF0000FFFF)
        ux = bit_and(bit_or(ux, rshift(ux, 16)), 0x00000000FFFFFFFF)
        dx[i] = ux

        uy = bit_and(rshift(c, 1), 0x5555555555555555)
        uy = bit_and(bit_or(uy, rshift(uy, 1)), 0x3333333333333333)
        uy = bit_and(bit_or(uy, rshift(uy, 2)), 0x0F0F0F0F0F0F0F0F)
        uy = bit_and(bit_or(uy, rshift(uy, 4)), 0x00FF00FF00FF00FF)
        uy = bit_and(bit_or(uy, rshift(uy, 8)), 0x0000FFFF0000FFFF)
        uy = bit_and(bit_or(uy, rshift(uy, 16)), 0x00000000FFFFFFFF)
        dy[i] = uy


@kernel
def morton_lcp_level(
    c1: Arr[Fin[n], np.uint64],  # noqa: F821
    c2: Arr[Fin[n], np.uint64],  # noqa: F821
    lcp: Arr[Fin[n], np.int32],  # noqa: F821
    high_mask_out: Arr[Fin[n], np.uint64],  # noqa: F821
):
    """Longest common prefix of two 64-bit Morton codes + high-bit mask (> 2**63)."""
    for i in lcp.dom:
        lcp[i] = clz(bit_xor(c1[i], c2[i]))
        high_mask_out[i] = bit_and(c1[i], 0xFFFFFFFF00000000)


def _bitwise_inputs(dtype: type) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if dtype is np.int32:
        a = np.array([0, 1, -1, 0x55555555, -0x1234567, 0x7FFFFFFF], dtype=dtype)
        b = np.array([0, 3, 0x0F0F0F0F, 0x33333333, -7, 1], dtype=dtype)
        s = np.array([0, 1, 4, 15, 31, 32], dtype=dtype)
    elif dtype is np.uint32:
        a = np.array([0, 1, 0xFFFFFFFF, 0x80000000, 0x00F0A501, 7], dtype=dtype)
        b = np.array([0xFF, 3, 0x0F0F0F0F, 0x7FFFFFFF, 0x00FF00FF, 5], dtype=dtype)
        s = np.array([0, 1, 4, 16, 31, 32], dtype=dtype)
    elif dtype is np.int64:
        a = np.array(
            [0, 1, -1, 0x5555555555555555, -(1 << 40), (1 << 62)], dtype=dtype
        )
        b = np.array([0, 7, 0x0F0F0F0F0F0F0F0F, 0x33333333, -3, 1], dtype=dtype)
        s = np.array([0, 1, 8, 32, 63, 64], dtype=dtype)
    else:  # np.uint64
        a = np.array(
            [0, 1, (1 << 64) - 1, 1 << 63, 0xF00DCAFE12345678, 0x100], dtype=dtype
        )
        b = np.array(
            [0xFF, 3, 0x0F0F0F0F0F0F0F0F, (1 << 63) - 1, 0xFFFFFFFF00000000, 1],
            dtype=dtype,
        )
        s = np.array([0, 1, 12, 32, 63, 64], dtype=dtype)
    return a, b, s


@pytest.mark.parametrize("dtype", [np.int32, np.uint32, np.int64, np.uint64])
def test_bitwise_ops_native_and_c(dtype) -> None:
    kern = _make_bitwise_kernel(dtype)
    a, b, s = _bitwise_inputs(dtype)
    n = len(a)
    out_bin_nat = Arr.zeros((n, 5), dtype)
    out_cnt_nat = Arr.zeros((n, 2), np.int32)
    kern(
        a=Arr.from_numpy(a),
        b=Arr.from_numpy(b),
        s=Arr.from_numpy(s),
        out_bin=out_bin_nat,
        out_cnt=out_cnt_nat,
    )
    bits = 8 * np.dtype(dtype).itemsize
    assert out_cnt_nat.numpy()[0, 0] == 0
    assert out_cnt_nat.numpy()[0, 1] == bits
    assert out_cnt_nat.numpy()[1, 0] == 1
    assert out_cnt_nat.numpy()[1, 1] == bits - 1
    assert out_cnt_nat.numpy()[2, 0] == bits
    assert out_cnt_nat.numpy()[2, 1] == 0

    res = LoopyExecutor().run(
        kern,
        a=a,
        b=b,
        s=s,
        out_bin=np.zeros((n, 5), dtype),
        out_cnt=np.zeros((n, 2), np.int32),
    )
    np.testing.assert_array_equal(res["out_bin"], out_bin_nat.numpy())
    np.testing.assert_array_equal(res["out_cnt"], out_cnt_nat.numpy())

    code = emit_code(kern)
    assert "&" in code and "|" in code and "^" in code
    if bits == 64:
        assert "__builtin_popcountll" in code and "__builtin_clzll" in code
    else:
        assert "__builtin_popcount(" in code and "__builtin_clz(" in code

    fact = LoopyExecutor().differential(
        kern,
        Schedule(kern),
        {
            "a": Arr.from_numpy(a),
            "b": Arr.from_numpy(b),
            "s": Arr.from_numpy(s),
            "out_bin": Arr.zeros((n, 5), dtype),
            "out_cnt": Arr.zeros((n, 2), np.int32),
        },
    )
    assert fact.status is Status.TESTED, fact.provenance


@pytest.mark.parametrize("dtype", [np.int32, np.uint32, np.int64, np.uint64])
def test_bitwise_ops_opencl(dtype) -> None:
    _opencl()
    kern = _make_bitwise_kernel(dtype)
    a, b, s = _bitwise_inputs(dtype)
    n = len(a)
    out_bin_nat = Arr.zeros((n, 5), dtype)
    out_cnt_nat = Arr.zeros((n, 2), np.int32)
    kern(
        a=Arr.from_numpy(a),
        b=Arr.from_numpy(b),
        s=Arr.from_numpy(s),
        out_bin=out_bin_nat,
        out_cnt=out_cnt_nat,
    )
    code = LoopyExecutor(target="opencl").emit_code(kern)
    assert "popcount(" in code and "clz(" in code
    res = LoopyExecutor(target="opencl").run(
        kern,
        a=a,
        b=b,
        s=s,
        out_bin=np.zeros((n, 5), dtype),
        out_cnt=np.zeros((n, 2), np.int32),
    )
    np.testing.assert_array_equal(res["out_bin"], out_bin_nat.numpy())
    np.testing.assert_array_equal(res["out_cnt"], out_cnt_nat.numpy())


def test_bitwise_in_guard_c() -> None:
    a = np.array([0, 1, 2, 3, 7, 15, 16, 31], dtype=np.uint32)
    nat = Arr.zeros(len(a), np.int32)
    bitwise_in_guard(a=Arr.from_numpy(a), out=nat)
    c_got = LoopyExecutor().run(bitwise_in_guard, a=a, out=np.zeros(len(a), np.int32))[
        "out"
    ]
    np.testing.assert_array_equal(c_got, nat.numpy())


def test_bitwise_in_guard_opencl() -> None:
    _opencl()
    a = np.array([0, 1, 2, 3, 7, 15, 16, 31], dtype=np.uint32)
    nat = Arr.zeros(len(a), np.int32)
    bitwise_in_guard(a=Arr.from_numpy(a), out=nat)
    ocl_got = LoopyExecutor(target="opencl").run(
        bitwise_in_guard, a=a, out=np.zeros(len(a), np.int32)
    )["out"]
    np.testing.assert_array_equal(ocl_got, nat.numpy())


def test_morton_encode_decode_and_lcp_native_and_c() -> None:
    xs = np.array([0, 1, 2, 3, 0x1234, 0xFFFF, 0x89ABCDEF, 0xFFFFFFFF], dtype=np.uint32)
    ys = np.array([0, 0, 1, 5, 0x5678, 0x00FF, 0x01234567, 0xFFFFFFFF], dtype=np.uint32)
    n = len(xs)

    codes_nat = Arr.zeros(n, np.uint64)
    dx_nat = Arr.zeros(n, np.uint32)
    dy_nat = Arr.zeros(n, np.uint32)
    morton_2d_roundtrip(
        xs=Arr.from_numpy(xs),
        ys=Arr.from_numpy(ys),
        codes=codes_nat,
        dx=dx_nat,
        dy=dy_nat,
    )
    np.testing.assert_array_equal(dx_nat.numpy(), xs)
    np.testing.assert_array_equal(dy_nat.numpy(), ys)
    # Check exact interleaved bit pattern for (xs[1]=1, ys[1]=0) -> 1 and (2, 1) -> 6
    assert codes_nat.numpy()[0] == 0
    assert codes_nat.numpy()[1] == 1
    assert codes_nat.numpy()[2] == 6
    assert codes_nat.numpy()[-1] == (1 << 64) - 1

    c_res = LoopyExecutor().run(
        morton_2d_roundtrip,
        xs=xs,
        ys=ys,
        codes=np.zeros(n, np.uint64),
        dx=np.zeros(n, np.uint32),
        dy=np.zeros(n, np.uint32),
    )
    np.testing.assert_array_equal(c_res["codes"], codes_nat.numpy())
    np.testing.assert_array_equal(c_res["dx"], xs)
    np.testing.assert_array_equal(c_res["dy"], ys)

    c1 = codes_nat.numpy()
    c2 = np.roll(c1, 1)
    lcp_nat = Arr.zeros(n, np.int32)
    mask_nat = Arr.zeros(n, np.uint64)
    morton_lcp_level(
        c1=Arr.from_numpy(c1),
        c2=Arr.from_numpy(c2),
        lcp=lcp_nat,
        high_mask_out=mask_nat,
    )
    lcp_c = LoopyExecutor().run(
        morton_lcp_level,
        c1=c1,
        c2=c2,
        lcp=np.zeros(n, np.int32),
        high_mask_out=np.zeros(n, np.uint64),
    )
    np.testing.assert_array_equal(lcp_c["lcp"], lcp_nat.numpy())
    np.testing.assert_array_equal(lcp_c["high_mask_out"], mask_nat.numpy())


def test_morton_encode_decode_and_lcp_opencl() -> None:
    _opencl()
    xs = np.array([0, 1, 2, 3, 0x1234, 0xFFFF, 0x89ABCDEF, 0xFFFFFFFF], dtype=np.uint32)
    ys = np.array([0, 0, 1, 5, 0x5678, 0x00FF, 0x01234567, 0xFFFFFFFF], dtype=np.uint32)
    n = len(xs)
    codes_nat = Arr.zeros(n, np.uint64)
    morton_2d_roundtrip(
        xs=Arr.from_numpy(xs),
        ys=Arr.from_numpy(ys),
        codes=codes_nat,
        dx=Arr.zeros(n, np.uint32),
        dy=Arr.zeros(n, np.uint32),
    )
    ocl_res = LoopyExecutor(target="opencl").run(
        morton_2d_roundtrip,
        xs=xs,
        ys=ys,
        codes=np.zeros(n, np.uint64),
        dx=np.zeros(n, np.uint32),
        dy=np.zeros(n, np.uint32),
    )
    np.testing.assert_array_equal(ocl_res["codes"], codes_nat.numpy())
    np.testing.assert_array_equal(ocl_res["dx"], xs)
    np.testing.assert_array_equal(ocl_res["dy"], ys)

    c1 = codes_nat.numpy()
    c2 = np.roll(c1, 1)
    lcp_nat = Arr.zeros(n, np.int32)
    mask_nat = Arr.zeros(n, np.uint64)
    morton_lcp_level(
        c1=Arr.from_numpy(c1),
        c2=Arr.from_numpy(c2),
        lcp=lcp_nat,
        high_mask_out=mask_nat,
    )
    lcp_ocl = LoopyExecutor(target="opencl").run(
        morton_lcp_level,
        c1=c1,
        c2=c2,
        lcp=np.zeros(n, np.int32),
        high_mask_out=np.zeros(n, np.uint64),
    )
    np.testing.assert_array_equal(lcp_ocl["lcp"], lcp_nat.numpy())
    np.testing.assert_array_equal(lcp_ocl["high_mask_out"], mask_nat.numpy())


def test_bitwise_refuses_non_integer_and_mixed_uint64() -> None:
    with pytest.raises(TypeError, match="integer operands"):
        bit_and(1.5, 2)
    with pytest.raises(TypeError, match="integer operands"):
        popcount(True)
    with pytest.raises(TypeError, match="integer operands"):
        clz(2.0)

    @kernel
    def bad_float_bit(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):  # noqa: F821
        for i in out.dom:
            out[i] = bit_and(x[i], 1)

    @kernel
    def bad_mixed_uint64(
        u: Arr[Fin[n], np.uint64],  # noqa: F821
        s: Arr[Fin[n], Int],  # noqa: F821
        out: Arr[Fin[n], np.uint64],  # noqa: F821
    ):
        for i in out.dom:
            out[i] = bit_or(u[i], s[i])

    with pytest.raises(TraceError, match="requires integer operands"):
        bad_float_bit.trace()
    with pytest.raises(TraceError, match="mixes uint64 and signed"):
        bad_mixed_uint64.trace()


# =========================================================================
# 4. Floating-Point Special Functions: isfinite, rint, erf, erfc, exp1
# =========================================================================


@kernel
def isfinite_modes(
    x: Arr[Fin[n], Real],  # noqa: F821
    flags: Arr[Fin[n], Bool],  # noqa: F821
    clamped: Arr[Fin[n], Real],  # noqa: F821
    guarded: Arr[Fin[n], Real],  # noqa: F821
):
    for i in x.dom:
        flags[i] = isfinite(x[i])
        clamped[i] = where(isfinite(x[i]), x[i], -999.0)
        if isfinite(x[i]):
            guarded[i] = x[i] + 1.0


@kernel
def isfinite_guard_only(
    x: Arr[Fin[n], Real],  # noqa: F821
    out: Arr[Fin[n], Real],  # noqa: F821
):
    """isfinite used ONLY inside an if-guard (tests guard codegen fallback)."""
    for i in out.dom:
        if isfinite(x[i]):
            out[i] = x[i] * 2.0


@kernel
def special_float64(
    x: Arr[Fin[n], Real],  # noqa: F821
    out_rint: Arr[Fin[n], Real],  # noqa: F821
    out_erf: Arr[Fin[n], Real],  # noqa: F821
    out_erfc: Arr[Fin[n], Real],  # noqa: F821
    out_exp1: Arr[Fin[n], Real],  # noqa: F821
):
    for i in x.dom:
        out_rint[i] = rint(x[i])
        out_erf[i] = erf(x[i])
        out_erfc[i] = erfc(x[i])
        out_exp1[i] = exp1(x[i])


@kernel
def special_float32(
    x: Arr[Fin[n], np.float32],  # noqa: F821
    out_rint: Arr[Fin[n], np.float32],  # noqa: F821
    out_erf: Arr[Fin[n], np.float32],  # noqa: F821
    out_erfc: Arr[Fin[n], np.float32],  # noqa: F821
    out_exp1: Arr[Fin[n], np.float32],  # noqa: F821
):
    for i in x.dom:
        out_rint[i] = rint(x[i])
        out_erf[i] = erf(x[i])
        out_erfc[i] = erfc(x[i])
        out_exp1[i] = exp1(x[i])


def test_isfinite_native_and_c() -> None:
    x = np.array([-np.inf, -1.5, -0.0, 0.0, 3.25, np.inf, np.nan], dtype=np.float64)
    n = len(x)
    flags_nat = Arr.zeros(n, np.bool_)
    clamped_nat = Arr.zeros(n, np.float64)
    guarded_nat = Arr.zeros(n, np.float64)
    isfinite_modes(
        x=Arr.from_numpy(x), flags=flags_nat, clamped=clamped_nat, guarded=guarded_nat
    )
    want_flags = np.array([False, True, True, True, True, False, False])
    want_clamped = np.where(want_flags, x, -999.0)
    want_guarded = np.where(want_flags, x + 1.0, 0.0)
    np.testing.assert_array_equal(flags_nat.numpy(), want_flags)
    np.testing.assert_array_equal(clamped_nat.numpy(), want_clamped)
    np.testing.assert_array_equal(guarded_nat.numpy(), want_guarded)

    c_code = emit_code(isfinite_modes)
    assert "isfinite(" in c_code
    c_res = LoopyExecutor().run(
        isfinite_modes,
        x=x,
        flags=np.zeros(n, np.bool_),
        clamped=np.zeros(n, np.float64),
        guarded=np.zeros(n, np.float64),
    )
    np.testing.assert_array_equal(c_res["flags"], want_flags)
    np.testing.assert_array_equal(c_res["clamped"], want_clamped)
    np.testing.assert_array_equal(c_res["guarded"], want_guarded)

    g_nat = Arr.zeros(n, np.float64)
    isfinite_guard_only(x=Arr.from_numpy(x), out=g_nat)
    g_c = LoopyExecutor().run(isfinite_guard_only, x=x, out=np.zeros(n, np.float64))[
        "out"
    ]
    np.testing.assert_array_equal(g_c, g_nat.numpy())


def test_isfinite_opencl() -> None:
    _opencl()
    x = np.array([-np.inf, -1.5, -0.0, 0.0, 3.25, np.inf, np.nan], dtype=np.float64)
    n = len(x)
    want_flags = np.array([False, True, True, True, True, False, False])
    want_clamped = np.where(want_flags, x, -999.0)
    want_guarded = np.where(want_flags, x + 1.0, 0.0)
    ocl_code = LoopyExecutor(target="opencl").emit_code(isfinite_modes)
    assert "isfinite(" in ocl_code
    ocl_res = LoopyExecutor(target="opencl").run(
        isfinite_modes,
        x=x,
        flags=np.zeros(n, np.bool_),
        clamped=np.zeros(n, np.float64),
        guarded=np.zeros(n, np.float64),
    )
    np.testing.assert_array_equal(ocl_res["flags"], want_flags)
    np.testing.assert_array_equal(ocl_res["clamped"], want_clamped)
    np.testing.assert_array_equal(ocl_res["guarded"], want_guarded)

    g_nat = Arr.zeros(n, np.float64)
    isfinite_guard_only(x=Arr.from_numpy(x), out=g_nat)
    g_ocl = LoopyExecutor(target="opencl").run(
        isfinite_guard_only, x=x, out=np.zeros(n, np.float64)
    )["out"]
    np.testing.assert_array_equal(g_ocl, g_nat.numpy())


@kernel
def k_rint64(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    for i in y.dom:
        y[i] = rint(x[i])


@kernel
def k_rint32(x: Arr[Fin[n], np.float32], y: Arr[Fin[n], np.float32]):  # noqa: F821
    for i in y.dom:
        y[i] = rint(x[i])


def test_rint_ties_to_even_native_and_c() -> None:
    vals64 = np.array([-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5, 4.2, -4.8])
    want64 = np.rint(vals64)
    assert "rint(" in emit_code(k_rint64)
    assert "rintf(" in emit_code(k_rint32)

    nat64 = Arr.zeros(len(vals64))
    k_rint64(x=Arr.from_numpy(vals64), y=nat64)
    np.testing.assert_array_equal(nat64.numpy(), want64)
    c64 = LoopyExecutor().run(k_rint64, x=vals64, y=np.zeros_like(vals64))["y"]
    np.testing.assert_array_equal(c64, want64)

    vals32 = vals64.astype(np.float32)
    want32 = np.rint(vals32)
    c32 = LoopyExecutor().run(k_rint32, x=vals32, y=np.zeros_like(vals32))["y"]
    np.testing.assert_array_equal(c32, want32)


def test_rint_ties_to_even_opencl() -> None:
    _opencl()
    vals64 = np.array([-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5, 4.2, -4.8])
    vals32 = vals64.astype(np.float32)
    ocl64 = LoopyExecutor(target="opencl").run(
        k_rint64, x=vals64, y=np.zeros_like(vals64)
    )["y"]
    np.testing.assert_array_equal(ocl64, np.rint(vals64))
    ocl32 = LoopyExecutor(target="opencl").run(
        k_rint32, x=vals32, y=np.zeros_like(vals32)
    )["y"]
    np.testing.assert_array_equal(ocl32, np.rint(vals32))


def test_special_functions_f64_and_f32_native_and_c() -> None:
    x64 = np.concatenate([
        np.array([1e-10, 1e-6, 1e-3, 0.25, 0.5, 0.999, 1.0, 1.001, 1.5, 2.0, 2.5, 3.5]),
        np.geomspace(4.0, 100.0, 20),
    ])
    n = len(x64)
    nat64 = {
        "x": Arr.from_numpy(x64),
        "out_rint": Arr.zeros(n),
        "out_erf": Arr.zeros(n),
        "out_erfc": Arr.zeros(n),
        "out_exp1": Arr.zeros(n),
    }
    special_float64(**nat64)
    c64 = LoopyExecutor().run(
        special_float64,
        x=x64,
        out_rint=np.zeros(n),
        out_erf=np.zeros(n),
        out_erfc=np.zeros(n),
        out_exp1=np.zeros(n),
    )
    np.testing.assert_array_equal(c64["out_rint"], np.rint(x64))
    np.testing.assert_allclose(
        c64["out_erf"], [python_math.erf(v) for v in x64], rtol=1e-14, atol=1e-15
    )
    np.testing.assert_allclose(
        c64["out_erfc"], [python_math.erfc(v) for v in x64], rtol=1e-14, atol=1e-300
    )
    np.testing.assert_allclose(
        c64["out_exp1"], nat64["out_exp1"].numpy(), rtol=1e-14, atol=0.0
    )

    x32 = np.geomspace(1e-6, 50.0, 20).astype(np.float32)
    n32 = len(x32)
    nat32 = {
        "x": Arr.from_numpy(x32),
        "out_rint": Arr.zeros(n32, np.float32),
        "out_erf": Arr.zeros(n32, np.float32),
        "out_erfc": Arr.zeros(n32, np.float32),
        "out_exp1": Arr.zeros(n32, np.float32),
    }
    special_float32(**nat32)
    c32 = LoopyExecutor().run(
        special_float32,
        x=x32,
        out_rint=np.zeros(n32, np.float32),
        out_erf=np.zeros(n32, np.float32),
        out_erfc=np.zeros(n32, np.float32),
        out_exp1=np.zeros(n32, np.float32),
    )
    np.testing.assert_array_equal(c32["out_rint"], np.rint(x32))
    np.testing.assert_allclose(c32["out_erf"], nat32["out_erf"].numpy(), rtol=1e-6)
    np.testing.assert_allclose(c32["out_erfc"], nat32["out_erfc"].numpy(), rtol=1e-6)
    np.testing.assert_allclose(c32["out_exp1"], nat32["out_exp1"].numpy(), rtol=1e-6)

    fact = LoopyExecutor().differential(
        special_float64,
        Schedule(special_float64),
        {
            "x": Arr.from_numpy(x64),
            "out_rint": Arr.zeros(n),
            "out_erf": Arr.zeros(n),
            "out_erfc": Arr.zeros(n),
            "out_exp1": Arr.zeros(n),
        },
    )
    assert fact.status is Status.TESTED, fact.provenance


def test_special_functions_f64_and_f32_opencl() -> None:
    _opencl()
    x64 = np.concatenate([
        np.array([1e-10, 1e-6, 1e-3, 0.25, 0.5, 0.999, 1.0, 1.001, 1.5, 2.0, 2.5, 3.5]),
        np.geomspace(4.0, 100.0, 20),
    ])
    n = len(x64)
    nat64 = {
        "x": Arr.from_numpy(x64),
        "out_rint": Arr.zeros(n),
        "out_erf": Arr.zeros(n),
        "out_erfc": Arr.zeros(n),
        "out_exp1": Arr.zeros(n),
    }
    special_float64(**nat64)
    ocl64 = LoopyExecutor(target="opencl").run(
        special_float64,
        x=x64,
        out_rint=np.zeros(n),
        out_erf=np.zeros(n),
        out_erfc=np.zeros(n),
        out_exp1=np.zeros(n),
    )
    np.testing.assert_array_equal(ocl64["out_rint"], np.rint(x64))
    np.testing.assert_allclose(ocl64["out_erf"], nat64["out_erf"].numpy(), rtol=1e-13)
    np.testing.assert_allclose(
        ocl64["out_erfc"], nat64["out_erfc"].numpy(), rtol=1e-13, atol=1e-300
    )
    np.testing.assert_allclose(
        ocl64["out_exp1"], nat64["out_exp1"].numpy(), rtol=1e-14, atol=0.0
    )

    x32 = np.geomspace(1e-6, 50.0, 20).astype(np.float32)
    n32 = len(x32)
    nat32 = {
        "x": Arr.from_numpy(x32),
        "out_rint": Arr.zeros(n32, np.float32),
        "out_erf": Arr.zeros(n32, np.float32),
        "out_erfc": Arr.zeros(n32, np.float32),
        "out_exp1": Arr.zeros(n32, np.float32),
    }
    special_float32(**nat32)
    ocl32 = LoopyExecutor(target="opencl").run(
        special_float32,
        x=x32,
        out_rint=np.zeros(n32, np.float32),
        out_erf=np.zeros(n32, np.float32),
        out_erfc=np.zeros(n32, np.float32),
        out_exp1=np.zeros(n32, np.float32),
    )
    np.testing.assert_array_equal(ocl32["out_rint"], np.rint(x32))
    np.testing.assert_allclose(ocl32["out_erf"], nat32["out_erf"].numpy(), rtol=1e-5)
    np.testing.assert_allclose(ocl32["out_erfc"], nat32["out_erfc"].numpy(), rtol=1e-5)
    np.testing.assert_allclose(ocl32["out_exp1"], nat32["out_exp1"].numpy(), rtol=1e-5)


def test_exp1_accuracy_against_scipy_across_full_range() -> None:
    sc = pytest.importorskip("scipy.special")

    @kernel
    def k_exp1(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
        for i in y.dom:
            y[i] = exp1(x[i])

    xs = np.concatenate([
        np.array([
            1e-12, 1e-10, 1e-8, 0.5, 1.0, 1.0 + 1e-12, 1.5, 2.0, 4.0, 10.0, 100.0
        ]),
        np.geomspace(1e-10, 100.0, 200),
        np.geomspace(100.0, 700.0, 40),
    ])
    want = sc.exp1(xs)

    nat = Arr.zeros(len(xs))
    k_exp1(x=Arr.from_numpy(xs), y=nat)
    rel_nat = np.max(np.abs(nat.numpy() - want) / np.abs(want))
    assert rel_nat < 1e-13, f"native exp1 max rel err = {rel_nat:.3e}"

    got_c = LoopyExecutor().run(k_exp1, x=xs, y=np.zeros_like(xs))["y"]
    rel_c = np.max(np.abs(got_c - want) / np.abs(want))
    assert rel_c < 1e-13, f"C exp1 max rel err = {rel_c:.3e}"

    try:
        _opencl()
    except pytest.skip.Exception:
        return
    got_ocl = LoopyExecutor(target="opencl").run(k_exp1, x=xs, y=np.zeros_like(xs))[
        "y"
    ]
    rel_ocl = np.max(np.abs(got_ocl - want) / np.abs(want))
    assert rel_ocl < 1e-13, f"OpenCL exp1 max rel err = {rel_ocl:.3e}"
