# SPDX-License-Identifier: MIT
"""End-to-end tests for First-Class Typed C / Fortran FFI."""

import ctypes.util
import gc
import shutil
import subprocess
import weakref
from pathlib import Path

import numpy as np
import pytest

import loopty
from loopty import (
    Arr,
    Fin,
    ForeignFunc,
    Int,
    LIRForeignCall,
    NonPolyhedralError,
    Real,
    dims,
    foreign,
    kernel,
)
from loopty.backends.aot import AOTExternalCFunc, AOTExternalCModule
from loopty.ir.foreign import FOREIGN_EVIDENCE_LABEL
from loopty.ir.lir import (
    F64,
    I32,
    I64,
    LIRBinary,
    LIRBufferSlice,
    LIRConst,
    LIRFor,
    LIRKernel,
    LIRParam,
    LIRStore,
    LIRVar,
    emit_c,
    verify_lir,
)
from loopty.ir.lir_schedule import LIRSchedule, LIRTransformError


def _compile_shared_lib(tmp_path: Path, name: str, c_code: str) -> Path:
    """Compile a small C99 shared library into ``tmp_path`` for real FFI tests."""
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    assert cc is not None, "C compiler required for FFI tests"
    c_path = tmp_path / f"{name}.c"
    so_path = tmp_path / f"lib{name}.so"
    c_path.write_text(c_code, encoding="utf-8")
    proc = subprocess.run(
        [
            cc,
            "-std=c99",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fPIC",
            "-shared",
            str(c_path),
            "-o",
            str(so_path),
            "-lm",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Failed to compile test lib {name}:\n{proc.stderr}"
    return so_path


@pytest.fixture(scope="module")
def c_abi_lib(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Real C-ABI shared library with GEMM, row-axpy, dot, and pure/impure helpers."""
    tmp_dir = tmp_path_factory.mktemp("c_abi_ffi")
    code = r"""
#include <stdint.h>
#include <stddef.h>

/* Row-major C = A (m x k) @ B (k x n) */
void c_gemm_rm(
    int64_t m, int64_t n, int64_t k,
    const double *a, const double *b, double *c
) {
    for (int64_t i = 0; i < m; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            double acc = 0.0;
            for (int64_t p = 0; p < k; ++p) {
                acc += a[i * k + p] * b[p * n + j];
            }
            c[i * n + j] = acc;
        }
    }
}

/* Thread-safe 1D vector transform: out[j] = alpha * x[j] + beta */
void c_row_affine(
    int64_t n, double alpha, double beta, const double *x, double *out
) {
    for (int64_t j = 0; j < n; ++j) {
        out[j] = alpha * x[j] + beta;
    }
}

/* Pure scalar-returning dot product */
double c_dot_pure(int64_t n, const double *x, const double *y) {
    double s = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        s += x[i] * y[i];
    }
    return s;
}

/* Stateful counter to verify hoisting calls pure function once, not N times */
static int64_t g_call_counter = 0;

void c_reset_counter(void) {
    g_call_counter = 0;
}

int64_t c_get_counter(void) {
    return g_call_counter;
}

double c_counted_sum(int64_t n, const double *x) {
    g_call_counter += 1;
    double s = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        s += x[i];
    }
    return s;
}
"""
    return _compile_shared_lib(tmp_dir, "test_c_abi", code)


@pytest.fixture(scope="module")
def fortran_abi_lib(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Real Fortran-ABI shared library (by-ptr scalars, trailing '_', col-major)."""
    tmp_dir = tmp_path_factory.mktemp("fortran_abi_ffi")
    code = r"""
#include <stdint.h>
#include <stddef.h>

/*
 * Standard Fortran BLAS dgemm_ ABI:
 * - trailing underscore symbol
 * - ALL scalars (char, int32_t, double) passed by pointer
 * - hidden trailing size_t length args for CHARACTER params (gfortran ABI)
 * - column-major ('F') matrix storage: A(i, p) = a[i + p * lda]
 */
void fort_dgemm_(
    const char *transa,
    const char *transb,
    const int32_t *m_p,
    const int32_t *n_p,
    const int32_t *k_p,
    const double *alpha_p,
    const double *a,
    const int32_t *lda_p,
    const double *b,
    const int32_t *ldb_p,
    const double *beta_p,
    double *c,
    const int32_t *ldc_p,
    size_t transa_len,
    size_t transb_len
) {
    (void)transa_len;
    (void)transb_len;
    const int32_t m = *m_p;
    const int32_t n = *n_p;
    const int32_t k = *k_p;
    const double alpha = *alpha_p;
    const double beta = *beta_p;
    const int32_t lda = *lda_p;
    const int32_t ldb = *ldb_p;
    const int32_t ldc = *ldc_p;
    const int ta = (*transa == 'T' || *transa == 't');
    const int tb = (*transb == 'T' || *transb == 't');

    for (int32_t j = 0; j < n; ++j) {
        for (int32_t i = 0; i < m; ++i) {
            double acc = 0.0;
            for (int32_t p = 0; p < k; ++p) {
                double av = ta ? a[p + i * lda] : a[i + p * lda];
                double bv = tb ? b[j + p * ldb] : b[p + j * ldb];
                acc += av * bv;
            }
            c[i + j * ldc] = alpha * acc + beta * c[i + j * ldc];
        }
    }
}

/* Fortran-ABI column-major scale-and-add: y(i) = a * x(i) + y(i) */
void fort_daxpy_(
    const int32_t *n_p,
    const double *alpha_p,
    const double *x,
    double *y
) {
    const int32_t n = *n_p;
    const double alpha = *alpha_p;
    for (int32_t i = 0; i < n; ++i) {
        y[i] += alpha * x[i];
    }
}
"""
    return _compile_shared_lib(tmp_dir, "test_fortran_abi", code)


# ---------------------------------------------------------------------------
# 1. Declarative Contract Validation & LIR Verifier Tests
# ---------------------------------------------------------------------------


def test_foreign_contract_validation_refuses_inconsistent_specs() -> None:
    m, n = dims("m n")

    # Unknown read parameter
    with pytest.raises(ValueError, match="unknown parameter 'missing'"):
        @foreign(symbol="f_bad", reads=("missing",), writes=("y",))
        def _bad1(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]) -> None: ...

    # Scalar listed in writes
    with pytest.raises(ValueError, match="must be an array buffer"):
        @foreign(symbol="f_bad", reads=("x",), writes=("n",))
        def _bad2(n: Int, x: Arr[Fin[n], Real]) -> None: ...

    # Undeclared buffer parameter (neither read nor written)
    with pytest.raises(ValueError, match="must appear in reads, writes, or in_out"):
        @foreign(symbol="f_bad", reads=("x",), writes=())
        def _bad3(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]) -> None: ...

    # pure=True with non-empty writes rejected unless pure_out_buffer=True
    with pytest.raises(ValueError, match="pure_out_buffer=True"):
        @foreign(symbol="f_bad", reads=("x",), writes=("y",), pure=True)
        def _bad4(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]) -> None: ...

    # pure=True with pure_out_buffer=True succeeds
    @foreign(
        symbol="f_ok",
        reads=("x",),
        writes=("y",),
        pure=True,
        pure_out_buffer=True,
    )
    def ok_pure_out(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]) -> None: ...
    assert ok_pure_out.pure is True
    assert ok_pure_out.evidence == FOREIGN_EVIDENCE_LABEL

    # pure=True with non-empty in_out always rejected
    with pytest.raises(ValueError, match="pure=True cannot be combined"):
        @foreign(symbol="f_bad", in_out=("x",), pure=True)
        def _bad5(x: Arr[Fin[n], Real]) -> None: ...

    # Invalid ABI / invalid symbol / dishonest evidence rejected
    with pytest.raises(ValueError, match="Invalid @foreign abi"):
        @foreign(symbol="f_bad", abi="rust", reads=("x",))  # type: ignore[arg-type]
        def _bad6(x: Arr[Fin[n], Real]) -> None: ...

    with pytest.raises(ValueError, match="Invalid ForeignFunc symbol"):
        @foreign(symbol="123-bad", reads=("x",))
        def _bad7(x: Arr[Fin[n], Real]) -> None: ...

    with pytest.raises(ValueError, match="honest evidence"):
        @foreign(symbol="f_bad", reads=("x",), evidence="ISL-decided")
        def _bad8(x: Arr[Fin[n], Real]) -> None: ...

    # Per-arg layout via Arr[..., "F"] and layout dict
    @foreign(
        symbol="fort_mix",
        abi="fortran",
        reads=("a", "b"),
        writes=("c",),
        layout={"b": "C"},
    )
    def mix_fn(
        a: Arr[Fin[m], Fin[n], Real, "F"],  # noqa: F821
        b: Arr[Fin[m], Fin[n], Real],
        c: Arr[Fin[m], Fin[n], Real],
    ) -> None: ...

    assert isinstance(mix_fn, ForeignFunc)
    assert mix_fn.c_symbol == "fort_mix_"
    assert mix_fn.param_by_name("a").layout == "F"
    assert mix_fn.param_by_name("b").layout == "C"
    assert mix_fn.param_by_name("c").layout == "F"


def test_verify_lir_foreign_call_checks_mutability_types_and_layout() -> None:
    n = dims("n")[0]

    @foreign(symbol="c_scale", abi="c", reads=("x",), writes=("y",))
    def c_scale(
        n: Int, x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]
    ) -> None: ...

    # Writing to a read-only input buffer must fail verify_lir!
    bad_ro = LIRKernel(
        name="bad_ro",
        params=(
            LIRParam("n", I64),
            LIRParam("x", F64, (LIRVar("n", I64),), readonly=True),
            LIRParam("y", F64, (LIRVar("n", I64),), readonly=True),
        ),
        body=(LIRForeignCall(c_scale, (LIRVar("n", I64), "x", "y")),),
    )
    errs = verify_lir(bad_ro)
    assert any("read-only" in e for e in errs), errs

    # Conflicting C vs F layout must fail verify_lir!
    bad_layout = LIRKernel(
        name="bad_layout",
        params=(
            LIRParam("n", I64),
            LIRParam("x", F64, (LIRVar("n", I64),), readonly=True, layout="F"),
            LIRParam("y", F64, (LIRVar("n", I64),), readonly=False, layout="C"),
        ),
        body=(LIRForeignCall(c_scale, (LIRVar("n", I64), "x", "y")),),
    )
    errs_l = verify_lir(bad_layout)
    assert any("incompatible with foreign parameter" in e for e in errs_l), errs_l

    # Undefined buffer & scalar-passed-to-buffer must fail verify_lir!
    bad_undef = LIRKernel(
        name="bad_undef",
        params=(LIRParam("n", I64),),
        body=(LIRForeignCall(c_scale, (LIRVar("n", I64), "missing_x", "missing_y")),),
    )
    errs_u = verify_lir(bad_undef)
    assert len(errs_u) >= 2


# ---------------------------------------------------------------------------
# 2. (a) Direct @loopty.foreign via CallPlan + .bind() (C & Fortran ABIs)
# ---------------------------------------------------------------------------


def test_direct_foreign_c_abi_callplan_and_entry_checks(c_abi_lib: Path) -> None:
    m, n, k = dims("m n k")

    @foreign(
        symbol="c_gemm_rm",
        library=c_abi_lib,
        abi="c",
        reads=("a", "b"),
        writes=("c",),
        thread_safe=True,
    )
    def gemm_c(
        m: Int,
        n: Int,
        k: Int,
        a: Arr[Fin[m], Fin[k], Real],
        b: Arr[Fin[k], Fin[n], Real],
        c: Arr[Fin[m], Fin[n], Real],
    ) -> None: ...

    compiled = gemm_c.compile(cache=False)
    assert compiled.evidence == (FOREIGN_EVIDENCE_LABEL,)
    assert "dlopen" in compiled.c_source
    assert "__loopty_entry_check" in compiled.entry_check_c_source

    rng = np.random.default_rng(42)
    a = np.ascontiguousarray(rng.standard_normal((5, 7)), dtype=np.float64)
    b = np.ascontiguousarray(rng.standard_normal((7, 4)), dtype=np.float64)
    c = np.zeros((5, 4), dtype=np.float64)

    res = compiled(5, 4, 7, a, b, c)
    assert res["c"] is c
    np.testing.assert_allclose(c, a @ b, atol=1e-14, rtol=1e-14)
    assert len(compiled.layout_table) >= 1

    # Direct .call() also works
    c2 = np.zeros((5, 4), dtype=np.float64)
    gemm_c.call(5, 4, 7, a, b, c2)
    np.testing.assert_allclose(c2, a @ b, atol=1e-14, rtol=1e-14)

    # Wrong shape rejected in compiled C99 entry check!
    bad_b = np.zeros((6, 4), dtype=np.float64)
    with pytest.raises(ValueError, match="shape/extent mismatch"):
        compiled(5, 4, 7, a, bad_b, c)

    # Wrong layout (Fortran-order array passed to C-layout param) rejected in C99!
    a_f = np.asfortranarray(a)
    with pytest.raises(ValueError, match="expected C-contiguous"):
        compiled(5, 4, 7, a_f, b, c)

    # Overlapping / aliased buffer (output aliases input) rejected in C99!
    sq = np.ascontiguousarray(rng.standard_normal((4, 4)), dtype=np.float64)
    sq_b = np.ascontiguousarray(rng.standard_normal((4, 4)), dtype=np.float64)
    with pytest.raises(ValueError, match="overlapping aliased buffers"):
        compiled(4, 4, 4, sq, sq_b, sq)

    # Read-only output buffer rejected
    c_ro = np.zeros((5, 4), dtype=np.float64)
    c_ro.flags.writeable = False
    with pytest.raises(ValueError, match="not writeable"):
        compiled(5, 4, 7, a, b, c_ro)

    # .bind() + zero-copy buffer swap
    c3 = np.zeros((5, 4), dtype=np.float64)
    bound = compiled.bind(5, 4, 7, a, b, c3)
    assert bound.evidence == (FOREIGN_EVIDENCE_LABEL,)
    bound()
    np.testing.assert_allclose(c3, a @ b, atol=1e-14, rtol=1e-14)

    c4 = np.zeros((5, 4), dtype=np.float64)
    bound(c=c4)
    np.testing.assert_allclose(c4, a @ b, atol=1e-14, rtol=1e-14)


def test_direct_foreign_fortran_abi_pass_by_ptr_and_f_layout(
    fortran_abi_lib: Path,
) -> None:
    m, n, k = dims("m n k")

    # Note: symbol="fort_dgemm" without trailing '_' -> auto-mangled to "fort_dgemm_"!
    @foreign(
        symbol="fort_dgemm",
        library=fortran_abi_lib,
        abi="fortran",
        reads=("a", "b"),
        in_out=("c",),
        thread_safe=True,
    )
    def fort_dgemm(
        transa: str,
        transb: str,
        m: I32,
        n: I32,
        k: I32,
        alpha: Real,
        a: Arr[Fin[m], Fin[k], Real, "F"],  # noqa: F821
        lda: I32,
        b: Arr[Fin[k], Fin[n], Real, "F"],  # noqa: F821
        ldb: I32,
        beta: Real,
        c: Arr[Fin[m], Fin[n], Real, "F"],  # noqa: F821
        ldc: I32,
    ) -> None: ...

    assert fort_dgemm.c_symbol == "fort_dgemm_"
    compiled = fort_dgemm.compile(cache=False)
    assert "size_t" in compiled.c_source  # hidden Fortran CHARACTER length args

    rng = np.random.default_rng(7)
    a = np.asfortranarray(rng.standard_normal((6, 5)), dtype=np.float64)
    b = np.asfortranarray(rng.standard_normal((5, 4)), dtype=np.float64)
    c_init = np.asfortranarray(rng.standard_normal((6, 4)), dtype=np.float64)
    c = c_init.copy(order="F")

    compiled("N", "N", 6, 4, 5, 2.5, a, 6, b, 5, -0.5, c, 6)
    expected = 2.5 * (a @ b) - 0.5 * c_init
    np.testing.assert_allclose(c, expected, atol=1e-14, rtol=1e-14)

    # C-contiguous (non-F) array must be rejected by compiled C99 F-layout check!
    a_c = np.ascontiguousarray(a)
    with pytest.raises(ValueError, match="expected Fortran-contiguous"):
        compiled("N", "N", 6, 4, 5, 1.0, a_c, 6, b, 5, 0.0, c, 6)


def test_real_openblas_dgemm_if_available() -> None:
    lib_name = ctypes.util.find_library("openblas")
    if lib_name is None:
        pytest.skip("OpenBLAS shared library not available on this host")

    m, n, k = dims("m n k")

    @foreign(
        symbol="dgemm_",
        library=lib_name,
        abi="fortran",
        reads=("a", "b"),
        in_out=("c",),
        thread_safe=True,
    )
    def blas_dgemm(
        transa: str,
        transb: str,
        m: I32,
        n: I32,
        k: I32,
        alpha: Real,
        a: Arr[Fin[m], Fin[k], Real, "F"],  # noqa: F821
        lda: I32,
        b: Arr[Fin[k], Fin[n], Real, "F"],  # noqa: F821
        ldb: I32,
        beta: Real,
        c: Arr[Fin[m], Fin[n], Real, "F"],  # noqa: F821
        ldc: I32,
    ) -> None: ...

    rng = np.random.default_rng(11)
    a = np.asfortranarray(rng.standard_normal((4, 3)))
    b = np.asfortranarray(rng.standard_normal((3, 5)))
    c = np.zeros((4, 5), dtype=np.float64, order="F")
    blas_dgemm.compile(cache=False)("N", "N", 4, 5, 3, 1.0, a, 4, b, 3, 0.0, c, 4)
    np.testing.assert_allclose(c, a @ b, atol=1e-13, rtol=1e-13)


# ---------------------------------------------------------------------------
# 3. (b) LIRForeignCall + parallelize_disjoint (succeeds vs refuses)
# ---------------------------------------------------------------------------


def test_parallelize_disjoint_across_foreign_call(c_abi_lib: Path) -> None:
    n = dims("n")[0]

    @foreign(
        symbol="c_row_affine",
        library=c_abi_lib,
        abi="c",
        reads=("x",),
        writes=("out",),
        thread_safe=True,
    )
    def row_affine_safe(
        n: Int,
        alpha: Real,
        beta: Real,
        x: Arr[Fin[n], Real],
        out: Arr[Fin[n], Real],
    ) -> None: ...

    @foreign(
        symbol="c_row_affine",
        library=c_abi_lib,
        abi="c",
        reads=("x",),
        writes=("out",),
        thread_safe=False,
    )
    def row_affine_unsafe(
        n: Int,
        alpha: Real,
        beta: Real,
        x: Arr[Fin[n], Real],
        out: Arr[Fin[n], Real],
    ) -> None: ...

    # 1. thread_safe=True + disjoint row slices -> SUCCEEDS + OpenMP pragma!
    knl_safe = LIRKernel(
        name="batch_row_affine",
        params=(
            LIRParam("batch", I64),
            LIRParam("ncols", I64),
            LIRParam("alpha", F64),
            LIRParam("beta", F64),
            LIRParam(
                "x", F64, (LIRVar("batch", I64), LIRVar("ncols", I64)), readonly=True
            ),
            LIRParam(
                "out", F64, (LIRVar("batch", I64), LIRVar("ncols", I64)), readonly=False
            ),
        ),
        body=(
            LIRFor(
                var="i",
                start=0,
                stop=LIRVar("batch", I64),
                body=(
                    LIRForeignCall(
                        spec=row_affine_safe,
                        args=(
                            LIRVar("ncols", I64),
                            LIRVar("alpha", F64),
                            LIRVar("beta", F64),
                            LIRBufferSlice("x", indices=(LIRVar("i", I64),)),
                            LIRBufferSlice("out", indices=(LIRVar("i", I64),)),
                        ),
                    ),
                ),
            ),
        ),
    )

    sched = LIRSchedule(knl_safe).parallelize_disjoint("i")
    assert sched.evidence == (FOREIGN_EVIDENCE_LABEL,)
    assert sched.history[-1].evidence == FOREIGN_EVIDENCE_LABEL
    c_src = sched.emit_c(openmp=True)
    assert "#pragma omp parallel for" in c_src

    compiled = sched.compile(openmp=True)
    try:
        assert compiled.evidence == (FOREIGN_EVIDENCE_LABEL,)
        rng = np.random.default_rng(19)
        x = np.ascontiguousarray(rng.standard_normal((16, 12)))
        out = np.zeros_like(x)
        compiled.execute(
            {"batch": 16, "ncols": 12, "alpha": 3.0, "beta": -1.25, "x": x, "out": out}
        )
        np.testing.assert_allclose(out, 3.0 * x - 1.25, atol=1e-14, rtol=1e-14)
    finally:
        compiled.close()

    # 2. thread_safe=False -> REFUSES cleanly even with disjoint row slices!
    knl_unsafe = LIRKernel(
        name="batch_row_affine_unsafe",
        params=knl_safe.params,
        body=(
            LIRFor(
                var="i",
                start=0,
                stop=LIRVar("batch", I64),
                body=(
                    LIRForeignCall(
                        spec=row_affine_unsafe,
                        args=(
                            LIRVar("ncols", I64),
                            LIRVar("alpha", F64),
                            LIRVar("beta", F64),
                            LIRBufferSlice("x", indices=(LIRVar("i", I64),)),
                            LIRBufferSlice("out", indices=(LIRVar("i", I64),)),
                        ),
                    ),
                ),
            ),
        ),
    )
    with pytest.raises(LIRTransformError, match="not declared thread_safe=True"):
        LIRSchedule(knl_unsafe).parallelize_disjoint("i")

    # 3. thread_safe=True but OVERLAPPING writes (constant row 0) -> REFUSES!
    knl_overlap = LIRKernel(
        name="batch_row_overlap",
        params=knl_safe.params,
        body=(
            LIRFor(
                var="i",
                start=0,
                stop=LIRVar("batch", I64),
                body=(
                    LIRForeignCall(
                        spec=row_affine_safe,
                        args=(
                            LIRVar("ncols", I64),
                            LIRVar("alpha", F64),
                            LIRVar("beta", F64),
                            LIRBufferSlice("x", indices=(LIRVar("i", I64),)),
                            LIRBufferSlice("out", indices=(LIRConst(0, I64),)),
                        ),
                    ),
                ),
            ),
        ),
    )
    with pytest.raises(LIRTransformError, match="not proved disjoint"):
        LIRSchedule(knl_overlap).parallelize_disjoint("i")


# ---------------------------------------------------------------------------
# 4. (c) hoist_invariant across LIRForeignCall (pure=True vs pure=False)
# ---------------------------------------------------------------------------


def test_hoist_invariant_foreign_call_pure_vs_impure(c_abi_lib: Path) -> None:
    n = dims("n")[0]

    @foreign(
        symbol="c_counted_sum",
        library=c_abi_lib,
        abi="c",
        reads=("x",),
        writes=(),
        pure=True,
    )
    def counted_sum_pure(n: Int, x: Arr[Fin[n], Real]) -> Real: ...

    @foreign(
        symbol="c_counted_sum",
        library=c_abi_lib,
        abi="c",
        reads=("x",),
        writes=(),
        pure=False,
    )
    def counted_sum_impure(n: Int, x: Arr[Fin[n], Real]) -> Real: ...

    @foreign(symbol="c_reset_counter", library=c_abi_lib, abi="c")
    def reset_counter() -> None: ...

    @foreign(symbol="c_get_counter", library=c_abi_lib, abi="c")
    def get_counter() -> Int: ...

    def _make_kernel(ffunc: ForeignFunc) -> LIRKernel:
        return LIRKernel(
            name=f"hoist_test_{ffunc.name}",
            params=(
                LIRParam("m", I64),
                LIRParam("n", I64),
                LIRParam("x", F64, (LIRVar("n", I64),), readonly=True),
                LIRParam("out", F64, (LIRVar("m", I64),), readonly=False),
            ),
            body=(
                LIRFor(
                    var="i",
                    start=0,
                    stop=LIRVar("m", I64),
                    body=(
                        LIRForeignCall(
                            spec=ffunc,
                            args=(LIRVar("n", I64), "x"),
                            result="s",
                            result_dtype=F64,
                        ),
                        LIRStore(
                            buffer="out",
                            indices=(LIRVar("i", I64),),
                            value=LIRBinary(
                                "+",
                                LIRVar("s", F64),
                                LIRConst(1.0, F64),
                                F64,
                            ),
                        ),
                    ),
                ),
            ),
        )

    # 1. pure=False -> REFUSES cleanly!
    with pytest.raises(LIRTransformError, match="not declared pure=True"):
        LIRSchedule(_make_kernel(counted_sum_impure)).hoist_invariant("i", target="s")

    # 2. pure=True -> HOISTS cleanly with 0-trip guard and calls foreign fn ONCE!
    sched = LIRSchedule(_make_kernel(counted_sum_pure)).hoist_invariant("i", target="s")
    assert sched.history[-1].evidence == FOREIGN_EVIDENCE_LABEL
    assert sched.evidence == (FOREIGN_EVIDENCE_LABEL,)

    reset_fn = reset_counter.compile(cache=False)
    get_fn = get_counter.compile(cache=False)
    compiled = sched.compile()
    try:
        x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
        out = np.zeros(10, dtype=np.float64)
        reset_fn()
        compiled.execute({"m": 10, "n": 4, "x": x, "out": out})
        assert get_fn() == 1, "Hoisted pure foreign call must execute exactly once"
        np.testing.assert_allclose(out, np.full(10, 11.0), atol=1e-14)

        # 0-trip loop guard: must execute 0 times when m == 0!
        out_empty = np.zeros(0, dtype=np.float64)
        reset_fn()
        compiled.execute({"m": 0, "n": 4, "x": x, "out": out_empty})
        assert get_fn() == 0, "Zero-trip guard must prevent speculative FFI call"
    finally:
        compiled.close()


# ---------------------------------------------------------------------------
# 5. (d) Single-.so Stage Composition: @kernel -> LIRForeignCall -> @kernel
# ---------------------------------------------------------------------------


def test_single_so_stage_composition_polyhedral_and_foreign(c_abi_lib: Path) -> None:
    m, n, k = dims("m n k")

    @kernel
    def pre_scale(
        x: Arr[Fin[m], Fin[k], Real],
        out: Arr[Fin[m], Fin[k], Real],
        s: Real,
    ):
        for i in Fin[m]:
            for j in Fin[k]:
                out[i, j] = x[i, j] * s

    @foreign(
        symbol="c_gemm_rm",
        library=c_abi_lib,
        abi="c",
        reads=("a", "b"),
        writes=("c",),
        thread_safe=True,
    )
    def gemm_stage(
        m: Int,
        n: Int,
        k: Int,
        a: Arr[Fin[m], Fin[k], Real],
        b: Arr[Fin[k], Fin[n], Real],
        c: Arr[Fin[m], Fin[n], Real],
    ) -> None: ...

    @kernel
    def post_bias(
        c: Arr[Fin[m], Fin[n], Real],
        out: Arr[Fin[m], Fin[n], Real],
        bias: Real,
    ):
        for i in Fin[m]:
            for j in Fin[n]:
                out[i, j] = c[i, j] + bias

    # Plain @kernel calling @foreign without non_polyhedral=True must refuse!
    @kernel
    def plain_calling_foreign(
        a: Arr[Fin[m], Fin[k], Real],
        b: Arr[Fin[k], Fin[n], Real],
        out: Arr[Fin[m], Fin[n], Real],
    ):
        gemm_stage(m, n, k, a, b, out)

    with pytest.raises(NonPolyhedralError, match="non_polyhedral=True"):
        plain_calling_foreign.to_lir()

    # @kernel(non_polyhedral=True) composes all 3 stages into ONE single .so!
    @kernel(non_polyhedral=True)
    def composed_pipeline(
        a: Arr[Fin[m], Fin[k], Real],
        b: Arr[Fin[k], Fin[n], Real],
        out: Arr[Fin[m], Fin[n], Real],
        s: Real,
        bias: Real,
    ):
        a_scaled = Arr.zeros((m, k), dtype=Real)
        c_tmp = Arr.zeros((m, n), dtype=Real)
        pre_scale(a, a_scaled, s)
        gemm_stage(m, n, k, a_scaled, b, c_tmp)
        post_bias(c_tmp, out, bias)

    lowered = composed_pipeline.to_lir()
    sched = LIRSchedule(lowered.kernel, _callees=lowered.callees)
    assert sched.has_foreign_calls is True
    assert sched.evidence == (FOREIGN_EVIDENCE_LABEL,)
    assert FOREIGN_EVIDENCE_LABEL in sched.explain()

    # Compile via cached zero-loopy single-.so route (with CallPlan!)
    compiled = sched.compile(cache=True)
    assert compiled.evidence == (FOREIGN_EVIDENCE_LABEL,)
    assert "ISL-decided" not in compiled.evidence
    assert "Lean-proved" not in compiled.evidence
    # All 3 stages live in ONE single C99 translation unit / shared library:
    assert "static void pre_scale(" in compiled.c_source
    assert "static void post_bias(" in compiled.c_source
    assert "lir.foreign_call: c_gemm_rm" in compiled.c_source

    rng = np.random.default_rng(123)
    a = np.ascontiguousarray(rng.standard_normal((8, 6)))
    b = np.ascontiguousarray(rng.standard_normal((6, 5)))
    out = np.zeros((8, 5), dtype=np.float64)

    compiled(a=a, b=b, out=out, s=1.75, bias=-0.4)
    expected = (a * 1.75) @ b - 0.4
    max_err = float(np.max(np.abs(out - expected)))
    assert max_err <= 1e-14


# ---------------------------------------------------------------------------
# 6. (e) AOTExternalCModule Unified Under @loopty.foreign(library=ext_mod)
# ---------------------------------------------------------------------------


def test_aot_external_c_module_unified_under_foreign() -> None:
    ext_mod = AOTExternalCModule(
        name="quad_helpers",
        c_source=r"""
#include <stdint.h>
void ext_axpby(int64_t n, double a, const double *x, double b, double *y) {
    for (int64_t i = 0; i < n; ++i) {
        y[i] = a * x[i] + b * y[i];
    }
}
""",
        functions=(
            AOTExternalCFunc(
                name="ext_axpby",
                arg_names=("n", "a", "x", "b", "y"),
                arg_dtypes=(
                    "int64",
                    "float64",
                    "const float64*",
                    "float64",
                    "float64*",
                ),
            ),
        ),
    )

    n = dims("n")[0]

    @foreign(
        symbol="ext_axpby",
        library=ext_mod,
        abi="c",
        reads=("x",),
        in_out=("y",),
        thread_safe=True,
    )
    def axpby_ext(
        n: Int,
        a: Real,
        x: Arr[Fin[n], Real],
        b: Real,
        y: Arr[Fin[n], Real],
    ) -> None: ...

    assert axpby_ext.library_kind == "external_module"
    assert axpby_ext.external_module_sha256 == ext_mod.source_sha256

    # 1. Direct CallPlan compile embeds the module into the SAME single .so!
    compiled = axpby_ext.compile(cache=False)
    assert compiled.external_module_sha256 == ext_mod.source_sha256
    assert ext_mod.source_sha256 in compiled.c_source
    assert compiled.evidence == (FOREIGN_EVIDENCE_LABEL,)

    x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    y = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    compiled(4, 2.5, x, 0.5, y)
    exp_y = 2.5 * x + 0.5 * np.array([10.0, 20.0, 30.0, 40.0])
    np.testing.assert_allclose(y, exp_y, atol=1e-14)

    # 2. Embedded inside an LIRKernel + LIRSchedule.compile() into ONE single .so!
    knl = LIRKernel(
        name="run_ext_mod",
        params=(
            LIRParam("n", I64),
            LIRParam("a", F64),
            LIRParam("x", F64, (LIRVar("n", I64),), readonly=True),
            LIRParam("b", F64),
            LIRParam("y", F64, (LIRVar("n", I64),), readonly=False),
        ),
        body=(
            LIRForeignCall(
                axpby_ext,
                (
                    LIRVar("n", I64),
                    LIRVar("a", F64),
                    "x",
                    LIRVar("b", F64),
                    "y",
                ),
            ),
        ),
    )
    c_src = emit_c(knl)
    assert f"sha256={ext_mod.source_sha256}" in c_src
    sched = LIRSchedule(knl)
    assert sched.evidence == (FOREIGN_EVIDENCE_LABEL,)
    y2 = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    sched.execute({"n": 4, "a": 3.0, "x": x, "b": 2.0, "y": y2})
    np.testing.assert_allclose(y2, 3.0 * x + 2.0, atol=1e-14)

    # Unknown symbol in AOTExternalCModule must fail at definition time!
    with pytest.raises(ValueError, match="not found in AOTExternalCModule"):
        @foreign(symbol="does_not_exist", library=ext_mod, reads=("x",))
        def _missing(x: Arr[Fin[n], Real]) -> None: ...


# ---------------------------------------------------------------------------
# 7. (f) Honest Evidence Provenance & AOT Integration
# ---------------------------------------------------------------------------


def test_provenance_strictly_reports_external_ffi_unverified(
    c_abi_lib: Path, tmp_path: Path
) -> None:
    n = dims("n")[0]

    @foreign(
        symbol="c_dot_pure",
        library=c_abi_lib,
        abi="c",
        reads=("x", "y"),
        writes=(),
        pure=True,
        thread_safe=True,
    )
    def dot_ffi(n: Int, x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]) -> Real: ...

    knl = LIRKernel(
        name="dot_driver",
        params=(
            LIRParam("n", I64),
            LIRParam("x", F64, (LIRVar("n", I64),), readonly=True),
            LIRParam("y", F64, (LIRVar("n", I64),), readonly=True),
            LIRParam("out", F64, (LIRConst(1, I64),), readonly=False),
        ),
        body=(
            LIRForeignCall(
                dot_ffi,
                (LIRVar("n", I64), "x", "y"),
                result="d",
                result_dtype=F64,
            ),
            LIRStore("out", (LIRConst(0, I64),), LIRVar("d", F64)),
        ),
    )
    sched = LIRSchedule(knl)
    assert sched.evidence == (FOREIGN_EVIDENCE_LABEL,)
    assert "ISL-decided" not in sched.evidence
    assert "Lean-proved" not in sched.evidence

    # Cached compile also preserves honest provenance
    cached = sched.compile(cache=True)
    assert cached.evidence == (FOREIGN_EVIDENCE_LABEL,)
    assert "ISL-decided" not in cached.evidence
    assert "Lean-proved" not in cached.evidence

    x = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    y = np.array([4.0, 5.0, 6.0], dtype=np.float64)
    out = np.zeros(1, dtype=np.float64)
    cached(n=3, x=x, y=y, out=out)
    assert abs(out[0] - 32.0) <= 1e-14

    # Top-level exports are accessible cleanly
    assert loopty.foreign is foreign
    assert loopty.ForeignFunc is ForeignFunc


# ---------------------------------------------------------------------------
# 8. (g) weakref.ref GC Test (Zero Array Leak on .bind() and CallPlan)
# ---------------------------------------------------------------------------


def test_foreign_bind_and_callplan_zero_array_leak(c_abi_lib: Path) -> None:
    n = dims("n")[0]

    @foreign(
        symbol="c_row_affine",
        library=c_abi_lib,
        abi="c",
        reads=("x",),
        writes=("out",),
        thread_safe=True,
    )
    def row_affine(
        n: Int,
        alpha: Real,
        beta: Real,
        x: Arr[Fin[n], Real],
        out: Arr[Fin[n], Real],
    ) -> None: ...

    compiled = row_affine.compile(cache=False)

    # 1. Direct call must not retain any references to arrays in LayoutTable.
    x0 = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    y0 = np.zeros(4, dtype=np.float64)
    rx0 = weakref.ref(x0)
    ry0 = weakref.ref(y0)
    compiled(4, 2.0, 1.0, x0, y0)
    np.testing.assert_allclose(y0, [3.0, 5.0, 7.0, 9.0])
    del x0, y0
    gc.collect()
    assert rx0() is None, "Direct foreign call leaked input array reference"
    assert ry0() is None, "Direct foreign call leaked output array reference"

    # 2. .bind() + .replace() must release replaced arrays immediately, and
    #    deleting bound must release all bound arrays immediately!
    x1 = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    y1 = np.zeros(4, dtype=np.float64)
    rx1 = weakref.ref(x1)
    ry1 = weakref.ref(y1)
    bound = compiled.bind(4, 0.5, 2.0, x1, y1)
    bound()
    np.testing.assert_allclose(y1, [7.0, 12.0, 17.0, 22.0])

    x2 = np.array([2.0, 4.0, 6.0, 8.0], dtype=np.float64)
    y2 = np.zeros(4, dtype=np.float64)
    rx2 = weakref.ref(x2)
    ry2 = weakref.ref(y2)
    bound.replace(x=x2, out=y2)
    del x1, y1
    gc.collect()
    assert rx1() is None, "BoundForeignCall.replace() leaked old input array"
    assert ry1() is None, "BoundForeignCall.replace() leaked old output array"

    bound()
    np.testing.assert_allclose(y2, [3.0, 4.0, 5.0, 6.0])
    del bound, x2, y2
    gc.collect()
    assert rx2() is None, "Deleting BoundForeignCall leaked input array"
    assert ry2() is None, "Deleting BoundForeignCall leaked output array"


# ---------------------------------------------------------------------------
# 9. Link-time -l Linking, Real gfortran ABI, and Zero-loopy Isolation
# ---------------------------------------------------------------------------


def test_link_time_library_flag_and_zero_dlopen(c_abi_lib: Path) -> None:
    n = dims("n")[0]

    @foreign(
        symbol="c_dot_pure",
        library="-ltest_c_abi",
        abi="c",
        reads=("x", "y"),
        writes=(),
        pure=True,
        thread_safe=True,
    )
    def dot_linked(n: Int, x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]) -> Real: ...

    assert dot_linked.library_kind == "link_lib"
    assert dot_linked.library_link_flag == "-ltest_c_abi"

    lib_dir = str(c_abi_lib.parent)
    compiled = dot_linked.compile(
        extra_cflags=(f"-L{lib_dir}", f"-Wl,-rpath,{lib_dir}"),
        cache=False,
    )
    assert "extern double c_dot_pure(" in compiled.c_source
    assert "dlopen" not in compiled.c_source
    x = np.array([1.5, -2.0, 4.0], dtype=np.float64)
    y = np.array([2.0, 3.0, 0.5], dtype=np.float64)
    assert abs(compiled(3, x, y) - float(np.dot(x, y))) <= 1e-14


def test_real_gfortran_compiled_subroutine_if_available(tmp_path: Path) -> None:
    gfortran = shutil.which("gfortran")
    if gfortran is None:
        pytest.skip("gfortran not available on this host")

    f90_src = """
subroutine f90_matvec(trans, m, n, alpha, a, x, y)
    implicit none
    character(len=1), intent(in) :: trans
    integer(kind=4), intent(in) :: m, n
    real(kind=8), intent(in) :: alpha
    real(kind=8), intent(in) :: a(m, n)
    real(kind=8), intent(in) :: x(*)
    real(kind=8), intent(out) :: y(*)
    integer(kind=4) :: i, j
    real(kind=8) :: acc
    if (trans == 'T' .or. trans == 't') then
        do j = 1, n
            acc = 0.0d0
            do i = 1, m
                acc = acc + a(i, j) * x(i)
            end do
            y(j) = alpha * acc
        end do
    else
        do i = 1, m
            acc = 0.0d0
            do j = 1, n
                acc = acc + a(i, j) * x(j)
            end do
            y(i) = alpha * acc
        end do
    end if
end subroutine f90_matvec
"""
    f90_path = tmp_path / "f90_mv.f90"
    so_path = tmp_path / "libf90_mv.so"
    f90_path.write_text(f90_src, encoding="utf-8")
    proc = subprocess.run(
        [gfortran, "-O2", "-fPIC", "-shared", str(f90_path), "-o", str(so_path)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"gfortran compile failed:\n{proc.stderr}"

    m, n = dims("m n")

    @foreign(
        symbol="f90_matvec",
        library=so_path,
        abi="fortran",
        reads=("a", "x"),
        writes=("y",),
        thread_safe=True,
    )
    def f90_matvec(
        trans: str,
        m: I32,
        n: I32,
        alpha: Real,
        a: Arr[Fin[m], Fin[n], Real, "F"],  # noqa: F821
        x: Arr[Fin[n], Real, "F"],  # noqa: F821
        y: Arr[Fin[m], Real, "F"],  # noqa: F821
    ) -> None: ...

    compiled = f90_matvec.compile(cache=False)
    rng = np.random.default_rng(99)
    a = np.asfortranarray(rng.standard_normal((5, 4)), dtype=np.float64)
    x = np.asfortranarray(rng.standard_normal(4), dtype=np.float64)
    y = np.zeros(5, dtype=np.float64, order="F")
    compiled("N", 5, 4, 2.25, a, x, y)
    np.testing.assert_allclose(y, 2.25 * (a @ x), atol=1e-14, rtol=1e-14)


def test_foreign_ir_zero_loopy_import_isolation() -> None:
    import sys

    probe = """
import sys
import loopty.ir.foreign
import loopty.ir.lir._foreign_c
import loopty.ir.lir
forbidden = ("loopy", "islpy", "loopty.backends", "loopty.schedule", "loopty.pipeline")
found = [m for m in forbidden if m in sys.modules]
assert not found, f"Unexpected imports: {found}"
"""
    subprocess.run([sys.executable, "-c", probe], check=True)
