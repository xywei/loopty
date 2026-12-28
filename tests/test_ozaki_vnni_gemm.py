# ruff: noqa: F821
"""Tests for Ozaki I INT8-VNNI -> FP64 GEMM and triangular ozaki_slice wiring."""

from __future__ import annotations

import functools
import platform
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from lanky.ledger import Status

from loopty import Arr, DType, Fin, Real, dims, emit_code, kernel, reduce_sum
from loopty.backends.c_isa_simd import (
    CCompiledOzakiFP64Gemm,
    OzakiGemmTimings,
    compile_c_ozaki_fp64_gemm,
    detect_c_ozaki_fp64_gemm,
    detect_c_ozaki_sliced_term,
    emit_c_ozaki_fp64_gemm_source,
)
from loopty.derive import derive
from loopty.derive.accuracy import ozaki_slice
from loopty.math import where
from loopty.pipeline.arena import _find_c_compiler

_IS_X86_64 = platform.machine().lower() in ("x86_64", "amd64")

_b, _m, _k, _n = dims("b m k n")
_T = DType("T", default=Real, kind="floating")


@kernel
def _gemm_nn_fp64(
    A: Arr[Fin[_m], Fin[_k], _T],
    B: Arr[Fin[_k], Fin[_n], _T],
    C: Arr[Fin[_m], Fin[_n], _T],
):
    for i, j in C.dom:
        C[i, j] = reduce_sum(A[i, t] * B[t, j] for t in A.dom[i])


@kernel
def _gemm_nt_fp64(
    A: Arr[Fin[_m], Fin[_k], _T],
    B: Arr[Fin[_n], Fin[_k], _T],
    C: Arr[Fin[_m], Fin[_n], _T],
):
    for i, j in C.dom:
        C[i, j] = reduce_sum(A[i, t] * B[j, t] for t in A.dom[i])


@kernel
def _batched_gemm_fp64(
    A: Arr[Fin[_b], Fin[_m], Fin[_k], _T],
    B: Arr[Fin[_b], Fin[_k], Fin[_n], _T],
    C: Arr[Fin[_b], Fin[_m], Fin[_n], _T],
):
    for bi, i, j in C.dom:
        C[bi, i, j] = reduce_sum(A[bi, i, t] * B[bi, t, j] for t in A.dom[bi, i])


@kernel
def _batched_shared_b_gemm_fp64(
    A: Arr[Fin[_b], Fin[_m], Fin[_k], _T],
    B: Arr[Fin[_k], Fin[_n], _T],
    C: Arr[Fin[_b], Fin[_m], Fin[_n], _T],
):
    for bi, i, j in C.dom:
        C[bi, i, j] = reduce_sum(A[bi, i, t] * B[t, j] for t in A.dom[bi, i])


@kernel
def _guarded_gemm_fp64(
    A: Arr[Fin[_m], Fin[_k], _T],
    B: Arr[Fin[_k], Fin[_n], _T],
    C: Arr[Fin[_m], Fin[_n], _T],
):
    for i, j in C.dom:
        C[i, j] = reduce_sum(
            where(t <= i, A[i, t] * B[t, j], 0.0) for t in A.dom[i]
        )


def _exact_matmul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Exact rational matrix product evaluated to nearest float64."""
    m, k = A.shape
    _, n = B.shape
    af = [[Fraction(float(A[i, t])) for t in range(k)] for i in range(m)]
    bf = [[Fraction(float(B[t, j])) for j in range(n)] for t in range(k)]
    out = np.zeros((m, n), dtype=np.float64)
    for i in range(m):
        for j in range(n):
            acc = Fraction(0)
            for t in range(k):
                acc += af[i][t] * bf[t][j]
            out[i, j] = float(acc)
    return out


def _compile_asm(c_source: str, isa_flags: list[str]) -> str:
    cc = _find_c_compiler()
    with tempfile.TemporaryDirectory(prefix="loopty_ozaki_asm_") as td:
        src = Path(td) / "kernel.c"
        asm = Path(td) / "kernel.s"
        src.write_text(c_source, encoding="utf-8")
        cmd = [
            cc,
            "-O3",
            "-ffp-contract=off",
            *isa_flags,
            "-S",
            str(src),
            "-o",
            str(asm),
        ]
        done = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if done.returncode != 0:
            pytest.skip(f"compiler {cc} does not accept {isa_flags}: {done.stderr}")
        return asm.read_text(encoding="utf-8")


def _max_rel_err(got: np.ndarray, ref: np.ndarray) -> float:
    if got.size == 0:
        return 0.0
    scale = float(np.max(np.abs(ref)))
    if scale == 0.0:
        return float(np.max(np.abs(got - ref)))
    # Scale before Frobenius/L2 norm to avoid overflow on 1e250+ extreme-exponent tests
    num = float(np.linalg.norm(((got - ref) / scale).ravel()))
    den = float(np.linalg.norm((ref / scale).ravel()))
    return num / den


def test_ozaki_vnni_lazy_import_and_codegen_asm() -> None:
    probe = """import sys
import loopty
from loopty.backends.c_isa_simd import (
    compile_c_ozaki_fp64_gemm,
    emit_c_ozaki_fp64_gemm_source,
)
for mod in ("loopy", "islpy", "pyopencl"):
    assert mod not in sys.modules, f"{mod} eagerly imported"
src = emit_c_ozaki_fp64_gemm_source(slices=8, truncate_triangular=True)
assert "_mm512_dpbusd_epi32" in src
assert "vdotq_s32" in src
assert "_mm256_maddubs_epi16" in src
"""
    subprocess.run([sys.executable, "-c", probe], check=True)

    src = emit_c_ozaki_fp64_gemm_source(slices=8, truncate_triangular=True)
    assert "36 INT8 slice GEMMs" in src
    if _IS_X86_64:
        asm = _compile_asm(
            src, ["-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512vnni"]
        )
        assert "vpdpbusd" in asm


@functools.cache
def _cached_ozaki(
    slices: int,
    *,
    truncate_triangular: bool = True,
    trans_b: bool = False,
    native: bool = True,
    openmp: bool = True,
    extra_flags: tuple[str, ...] = (),
) -> CCompiledOzakiFP64Gemm:
    return compile_c_ozaki_fp64_gemm(
        slices=slices,
        truncate_triangular=truncate_triangular,
        trans_b=trans_b,
        native=native,
        openmp=openmp,
        extra_flags=extra_flags,
    )


_OZAKI_PARITY_SHAPES = (
    (0, 8, 8),
    (8, 0, 8),
    (8, 8, 0),
    (1, 1, 1),
    (7, 13, 19),
    (37, 67, 131),
    (64, 64, 64),
)


@pytest.mark.parametrize("trans_b", [False, True])
def test_ozaki_vnni_native_vs_portable_bit_exact_parity(trans_b: bool) -> None:
    fn_nat = _cached_ozaki(
        slices=8, truncate_triangular=True, trans_b=trans_b, native=True, openmp=True
    )
    port_flags = (
        ("-mno-avx512vnni", "-mno-avx512f", "-mno-avx2") if _IS_X86_64 else ()
    )
    fn_port = _cached_ozaki(
        slices=8,
        truncate_triangular=True,
        trans_b=trans_b,
        native=False,
        openmp=True,
        extra_flags=port_flags,
    )

    for m, n, k in _OZAKI_PARITY_SHAPES:
        rng = np.random.default_rng(500 + m * 17 + n * 7 + k * 3 + int(trans_b))
        A = rng.standard_normal((m, k))
        B = rng.standard_normal((n, k) if trans_b else (k, n))
        # Inject exact zero row/col to test zero-row / zero-col bias cancellation
        if m >= 3 and k >= 1:
            A[1, :] = 0.0
        if n >= 3 and k >= 1:
            if trans_b:
                B[2, :] = 0.0
            else:
                B[:, 2] = 0.0

        C_nat, timings = fn_nat.run_timed(A, B)
        C_port = fn_port(A, B)
        assert isinstance(timings, OzakiGemmTimings)
        assert timings.split_s >= 0.0
        assert timings.vnni_gemm_s >= 0.0
        assert timings.recombine_s >= 0.0
        assert timings.total_s >= 0.0
        assert np.array_equal(C_nat, C_port)

        ref = A @ B.T if trans_b else A @ B
        if m > 0 and n > 0 and k > 0:
            assert _max_rel_err(C_nat, ref) < 1e-14
        else:
            assert np.array_equal(C_nat, ref)


def test_ozaki_vnni_accuracy_ladder_and_extreme_exponents() -> None:
    rng = np.random.default_rng(2026)
    A = rng.standard_normal((96, 128))
    B = rng.standard_normal((128, 80))
    ref = A @ B

    errs: dict[int, float] = {}
    for slices in (4, 6, 8, 10):
        fn = _cached_ozaki(slices=slices, truncate_triangular=True)
        assert fn.n_slice_products == slices * (slices + 1) // 2
        C = fn(A, B)
        errs[slices] = _max_rel_err(C, ref)

    assert errs[4] < 1e-6
    assert errs[6] < 1e-10
    assert errs[8] < 1e-14
    assert errs[10] < 1e-15
    assert errs[10] <= errs[8] <= errs[6] <= errs[4]

    # Extreme exponent scaling (both tiny ~1e-200 and huge ~1e+150)
    fn8 = _cached_ozaki(slices=8, truncate_triangular=True)
    for scale_a, scale_b in ((1e-200, 1e-100), (1e150, 1e100), (1e-305, 1e305)):
        As = A[:16, :16] * scale_a
        Bs = B[:16, :16] * scale_b
        Cs = fn8(As, Bs)
        assert np.all(np.isfinite(Cs))
        assert _max_rel_err(Cs, As @ Bs) < 1e-14


def test_ozaki_vnni_ill_conditioned_and_super_fp64_s10() -> None:
    """Verify S=8..10 on ill-conditioned (cond ~ 1e12, 1e15) GEMMs & cancellation."""
    fn8 = _cached_ozaki(slices=8, truncate_triangular=True)
    fn10 = _cached_ozaki(slices=10, truncate_triangular=True)

    for cond_exp in (12, 15):
        rng = np.random.default_rng(100 + cond_exp)
        n = 16
        # Construct ill-conditioned matrix A = U @ diag(s) @ V^T with cond = 10^cond_exp
        u, _ = np.linalg.qr(rng.standard_normal((n, n)))
        v, _ = np.linalg.qr(rng.standard_normal((n, n)))
        sigmas = np.geomspace(1.0, 10.0 ** (-cond_exp), n)
        A = (u * sigmas[None, :]) @ v.T
        B = v @ np.diag(1.0 / sigmas) @ u.T  # A @ B ~= I (catastrophic cancellation!)

        exact_ref = _exact_matmul(A, B)
        fp64_blas = A @ B
        err_fp64 = _max_rel_err(fp64_blas, exact_ref)

        err_s8 = _max_rel_err(fn8(A, B), exact_ref)
        err_s10 = _max_rel_err(fn10(A, B), exact_ref)

        # S=10 (70 mantissa bits) beats naive FP64 on cond ~ 1e12 and 1e15!
        assert err_s10 < err_fp64
        # S=8 (56 mantissa bits) achieves FP64-grade accuracy (~cond * 2^-53)
        assert err_s8 < max(10.0 * err_fp64, 1e-14 * (10.0**cond_exp))
        if cond_exp == 12:
            assert err_s10 < 1e-6
        else:
            assert err_s10 < 1e-3

        # Large terms that cancel. Whether A_can @ B_can loses them too depends on
        # whether the processor's BLAS fuses the multiply and the add.
        scale = 10.0 ** (cond_exp / 2.0)
        A_can = np.array(
            [
                [scale, 1.0, -scale, 1.0, scale * 0.5, -scale * 0.5],
                [-scale, 2.5, scale, -1.5, -scale * 0.25, scale * 0.25],
            ],
            dtype=np.float64,
        )
        B_can = np.array(
            [
                [scale, -scale],
                [1.0, 2.0],
                [scale, -scale],
                [1.0, 3.0],
                [scale * 0.5, scale * 0.5],
                [scale * 0.5, scale * 0.5],
            ],
            dtype=np.float64,
        )
        exact_can = _exact_matmul(A_can, B_can)
        oz10_can = fn10(A_can, B_can)
        err_can_s10 = float(np.max(np.abs(oz10_can - exact_can)))
        assert err_can_s10 <= 1e-14 * float(np.max(np.abs(exact_can)))


def test_ozaki_slice_triangular_isl_and_vnni_integration() -> None:
    rng = np.random.default_rng(99)
    A = rng.standard_normal((24, 32))
    B = rng.standard_normal((32, 20))
    BT = np.ascontiguousarray(B.T)
    ref = A @ B

    # 1. Composable Derivation -> Schedule -> compile_c() pipeline
    sched_nn = (
        derive(_gemm_nn_fp64)
        .factor("C", method="ozaki", slices=8, slice_dtype="int8", triangular=True)
        .schedule(target="c")
    )
    assert all(f.status is not Status.REFUTED for f in sched_nn.facts())
    low_nn = detect_c_ozaki_sliced_term(sched_nn.term, origin_term=_gemm_nn_fp64.term)
    assert low_nn is not None
    assert low_nn.slices == 8 and low_nn.truncate_triangular is True
    assert "_mm512_dpbusd_epi32" in emit_code(sched_nn)

    comp = sched_nn.compile_c()
    assert isinstance(comp, CCompiledOzakiFP64Gemm)
    assert comp.slices == 8
    assert comp.truncate_triangular is True
    assert comp.trans_b is False
    C_out = np.zeros((24, 20), dtype=np.float64)
    comp(A=A, B=B, C=C_out)
    assert _max_rel_err(C_out, ref) < 1e-14

    # sched.compiled() also dispatches automatically on target="c"
    comp_auto = sched_nn.compiled()
    assert isinstance(comp_auto, CCompiledOzakiFP64Gemm)
    C_auto = np.zeros((24, 20), dtype=np.float64)
    comp_auto(A=A, B=B, C=C_auto)
    assert np.array_equal(C_auto, C_out)

    # 2. Transposed-B GEMM through derive().factor(...).schedule().compile_c()
    d_nt = derive(_gemm_nt_fp64).factor(
        "C", method="ozaki", slices=8, slice_dtype="int8", triangular=True
    )
    assert all(f.status is not Status.REFUTED for f in d_nt.facts)
    comp_nt = d_nt.schedule().compile_c()
    assert isinstance(comp_nt, CCompiledOzakiFP64Gemm)
    assert comp_nt.slices == 8
    assert comp_nt.truncate_triangular is True
    assert comp_nt.trans_b is True
    C_nt = np.zeros((24, 20), dtype=np.float64)
    comp_nt(A=A, B=BT, C=C_nt)
    assert _max_rel_err(C_nt, ref) < 1e-14

    # 3. 3D Batched GEMM (both batched B and shared B) through composable pipeline
    Ab = rng.standard_normal((4, 18, 28))
    Bb = rng.standard_normal((4, 28, 22))
    Cb = np.zeros((4, 18, 22), dtype=np.float64)
    comp_bat = (
        derive(_batched_gemm_fp64)
        .factor("C", method="ozaki", slices=8, slice_dtype="int8", triangular=True)
        .schedule()
        .compile_c()
    )
    assert isinstance(comp_bat, CCompiledOzakiFP64Gemm)
    comp_bat(A=Ab, B=Bb, C=Cb)
    assert _max_rel_err(Cb, Ab @ Bb) < 1e-14

    Bs = rng.standard_normal((28, 22))
    Cs = np.zeros((4, 18, 22), dtype=np.float64)
    comp_sb = (
        derive(_batched_shared_b_gemm_fp64)
        .factor("C", method="ozaki", slices=8, slice_dtype="int8", triangular=True)
        .schedule()
        .compile_c()
    )
    assert isinstance(comp_sb, CCompiledOzakiFP64Gemm)
    comp_sb(A=Ab, B=Bs, C=Cs)
    assert _max_rel_err(Cs, Ab @ Bs[None, :, :]) < 1e-14

    # 4. Direct ozaki_slice + non-VNNI IR fallback cross-check (0 REFUTED ISL)
    dk, ev = ozaki_slice(
        _gemm_nn_fp64, slices=8, slice_dtype="int8", triangular=True
    )
    # the numbers are compared, and nothing checks the error bound
    assert ev.verified is False and ev.refuted_count == 0
    assert ev.higham_report["truncate_triangular"] is True
    assert ev.higham_report["slice_products_computed"] == 36
    assert all(f.status is not Status.REFUTED for f in dk.facts())
    C_ir = np.zeros((24, 20), dtype=np.float64)
    dk.compile_c(vnni=False)(A=A, B=B, C=C_ir)
    assert _max_rel_err(C_ir, ref) < 1e-14

    # 5. TCB domain-contract gate rejects guarded/masked GEMM
    assert detect_c_ozaki_fp64_gemm(_guarded_gemm_fp64.term) is None
    with pytest.raises(ValueError, match="TCB gate"):
        compile_c_ozaki_fp64_gemm(slices=8, kernel=_guarded_gemm_fp64)


# {{{ what the slices keep


def _sliced(slices: int, triangular: bool, dtype: str = "int8"):
    return derive(_gemm_nn_fp64).factor(
        "C", method="ozaki", slices=slices, slice_dtype=dtype, triangular=triangular
    )


def _paths(derived):
    """The GEMM of the slices, and the C of the kernel as it was derived."""
    plain = derived.schedule(target="c")
    plain._disable_ozaki_vnni = True
    vnni = derived.schedule(target="c").compile_c()
    assert isinstance(vnni, CCompiledOzakiFP64Gemm)
    return vnni, plain.compile_c()


def _product(fn, A, B):
    C = np.full((A.shape[0], B.shape[1]), 7.0)
    fn(A=A, B=B, C=C)
    return C


def _bound_of(derived) -> float:
    (step,) = derived.audit().steps
    assert step.error_bound.per == "length * max|a| * max|b| of the sum"
    return step.error_bound.max_abs


@functools.cache
def _cached_paths(slices: int, triangular: bool):
    return _paths(_sliced(slices, triangular))


@pytest.mark.parametrize("triangular", [False, True])
@pytest.mark.parametrize("slices", [2, 4, 8])
def test_the_error_stays_below_the_stated_bound(slices: int, triangular: bool) -> None:
    """Entries of very different size in a row, against exact fractions."""
    derived = _sliced(slices, triangular)
    bound = Fraction(_bound_of(derived))
    rng = np.random.default_rng(slices)
    cases = [(np.array([[1.0, 1e-20]]), np.array([[1e-20], [1.0]]))]
    for spread in (0, 6, 30, 200):
        for _ in range(4):
            A = rng.standard_normal((3, 9)) * 2.0 ** rng.integers(
                -spread, spread + 1, (3, 9)
            )
            B = rng.standard_normal((9, 4)) * 2.0 ** rng.integers(
                -spread, spread + 1, (9, 4)
            )
            cases.append((A, B))
    fns = _cached_paths(slices, triangular)
    for A, B in cases:
        for fn in fns:
            C = _product(fn, A, B)
            for i, j in np.ndindex(C.shape):
                row = [Fraction(float(v)) for v in A[i]]
                column = [Fraction(float(v)) for v in B[:, j]]
                right = sum(a * b for a, b in zip(row, column, strict=True))
                most = len(row) * max(map(abs, row)) * max(map(abs, column))
                assert abs(Fraction(float(C[i, j])) - right) <= bound * most


def test_a_small_entry_beside_a_large_one_is_cut_off() -> None:
    """The bound is not relative to the result, and the report does not say so."""
    derived = _sliced(4, False)
    A, B = np.array([[1.0, 1e-20]]), np.array([[1e-20], [1.0]])
    for fn in _cached_paths(4, False):
        assert _product(fn, A, B)[0, 0] == 0.0
    assert "length * max|a| * max|b| of the sum" in derived.explain()
    assert derived.audit().soundness_tier.value == "BOUNDED_APPROX"


def test_a_value_without_slices_never_gives_a_number() -> None:
    vnni, plain = _cached_paths(8, True)
    for which in ("A", "B"):
        for place in ((0, 0), (0, 4)):
            for value in (np.nan, np.inf, -np.inf):
                A, B = np.ones((2, 5)), np.ones((5, 2))
                (A if which == "A" else B.T)[place] = value
                with pytest.raises(
                    ValueError, match=rf"{which}\[.*finite numbers only"
                ):
                    _product(vnni, A, B)
                C = _product(plain, A, B)
                hit = C[0] if which == "A" else C[:, 0]
                rest = C[1] if which == "A" else C[:, 1]
                assert not np.isfinite(hit).any()
                np.testing.assert_array_equal(rest, 5.0)


def test_the_gemm_checks_its_arrays_as_every_call_does() -> None:
    vnni, _plain = _cached_paths(8, True)
    A, B = np.ones((2, 3)), np.ones((3, 2))
    with pytest.raises(TypeError, match="A holds complex numbers"):
        _product(vnni, A + 1j, B)
    with pytest.raises(ValueError, match="'C' .* must be a C-contiguous float64"):
        vnni(A=A, B=B, C=np.zeros((2, 2), dtype=np.float32))
    np.testing.assert_array_equal(_product(vnni, A.astype(np.float32), B), A @ B)
    strided = np.zeros((4, 2))
    vnni(A=A, B=B, C=strided[::2])
    np.testing.assert_array_equal(strided[::2], A @ B)


@pytest.mark.parametrize("dtype, longest", [("fp16", 1024), ("int8", 524287)])
def test_a_sum_longer_than_its_slices_are_exact_for_is_refused(dtype, longest) -> None:
    schedule = _sliced(4, False, dtype).schedule(target="c")
    schedule._disable_ozaki_vnni = True
    fn = schedule.compile_c()
    A, B = np.ones((1, longest)), np.ones((longest, 1))
    assert _product(fn, A, B)[0, 0] == longest
    A, B = np.ones((1, longest + 1)), np.ones((longest + 1, 1))
    with pytest.raises(ValueError, match=str(longest)):
        _product(fn, A, B)


@pytest.mark.parametrize("slices", [2, 4, 8])
def test_the_slices_keep_the_same_on_a_device(slices: int) -> None:
    cl = pytest.importorskip("pyopencl")
    cla = pytest.importorskip("pyopencl.array")
    try:
        queue = cl.CommandQueue(cl.create_some_context(interactive=False))
    except cl.Error as error:
        pytest.skip(f"no OpenCL device: {error}")
    derived = _sliced(slices, True)
    fn = derived.schedule(target="opencl").compiled(queue)
    rng = np.random.default_rng(3)
    A, B = rng.standard_normal((3, 7)), rng.standard_normal((7, 4))
    C = cla.to_device(queue, np.full((3, 4), 7.0))
    fn(A=cla.to_device(queue, A), B=cla.to_device(queue, B), C=C)
    most = 7 * np.abs(A).max(axis=1)[:, None] * np.abs(B).max(axis=0)
    assert (np.abs(C.get() - A @ B) <= (_bound_of(derived) + 1e-15) * most).all()
    A[1, 6] = np.nan
    fn(A=cla.to_device(queue, A), B=cla.to_device(queue, B), C=C)
    assert (np.isnan(C.get()).all(axis=1) == [False, True, False]).all()


# }}}
