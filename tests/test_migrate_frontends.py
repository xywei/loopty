"""Tests for Phase 2 frontends in :mod:`loopty.migrate`.

Covers NumPy, SciPy, JAX, Numba, Cython, and Julia lifters, live differential
verification, CLI auto-detection, and lazy-import hygiene.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from loopty import (
    from_cython,
    from_jax,
    from_julia,
    from_numba,
    from_numpy,
    from_scipy,
    verify_migration,
)
from loopty.cli import main as cli_main

# {{{ Lazy import hygiene (all Phase 1 + Phase 2 symbols)


def test_phase2_lazy_import_hygiene() -> None:
    probe = """import sys
import loopty
import loopty.migrate
for name in (
    "from_numpy", "from_scipy", "from_jax",
    "from_numba", "from_cython", "from_julia",
    "from_loopy", "from_opencl", "from_cuda",
    "verify_migration", "MigrationDraft", "MigrationCertificate",
):
    getattr(loopty, name)
    getattr(loopty.migrate, name)
bad = [m for m in ("loopy", "islpy", "pyopencl", "scipy") if m in sys.modules]
assert not bad, f"eagerly imported: {bad}"
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


# }}}


# {{{ NumPy frontend (live verify_migration(orig_np_fn, draft))


def test_from_numpy_einsum_gemm_and_batched_matmul() -> None:
    def gemm_np(A, B):
        return np.einsum("ik,kj->ij", A, B)

    draft = from_numpy(gemm_np)
    assert draft.source_kind == "numpy"
    assert "reduce_sum(" in draft.kernel_source
    cert = verify_migration(gemm_np, draft)
    assert cert.passed is True
    assert cert.obligations_summary["refuted"] == 0
    assert cert.differential_passed is True
    assert cert.max_abs_err is not None and cert.max_abs_err < 1e-11

    def batched_gemm_np(A, B):
        return np.einsum("bij,bjk->bik", A, B)

    draft_b = from_numpy(batched_gemm_np)
    assert "reduce_sum(" in draft_b.kernel_source
    cert_b = verify_migration(batched_gemm_np, draft_b)
    assert cert_b.passed is True
    assert cert_b.obligations_summary["refuted"] == 0
    assert cert_b.differential_passed is True
    assert cert_b.max_abs_err is not None and cert_b.max_abs_err < 1e-11

    def outer_np(a, b):
        return np.einsum("i,j->ij", a, b)

    draft_o = from_numpy(outer_np)
    cert_o = verify_migration(outer_np, draft_o)
    assert cert_o.passed is True
    assert cert_o.max_abs_err is not None and cert_o.max_abs_err == 0.0

    def dot_np(a, b):
        return np.einsum("i,i->", a, b)

    draft_d = from_numpy(dot_np)
    cert_d = verify_migration(dot_np, draft_d)
    assert cert_d.passed is True
    assert cert_d.max_abs_err is not None and cert_d.max_abs_err < 1e-12


def test_from_numpy_axpy_where_and_axis_reductions() -> None:
    def axpy_np(x, y, alpha):
        return alpha * x + y

    draft_a = from_numpy(axpy_np)
    cert_a = verify_migration(axpy_np, draft_a)
    assert cert_a.passed is True
    assert cert_a.max_abs_err is not None and cert_a.max_abs_err < 1e-12

    def relu_where_np(x):
        return np.where(x > 0.0, x, 0.0)

    draft_w = from_numpy(relu_where_np)
    assert "where(" in draft_w.kernel_source
    cert_w = verify_migration(relu_where_np, draft_w)
    assert cert_w.passed is True
    assert cert_w.max_abs_err is not None and cert_w.max_abs_err == 0.0

    def row_sum_np(A):
        return np.sum(A, axis=1)

    draft_s = from_numpy(row_sum_np)
    assert "reduce_sum(" in draft_s.kernel_source
    cert_s = verify_migration(row_sum_np, draft_s)
    assert cert_s.passed is True
    assert cert_s.max_abs_err is not None and cert_s.max_abs_err < 1e-12

    def row_max_np(A):
        return np.max(A, axis=1)

    draft_m = from_numpy(row_max_np)
    assert "reduce_max(" in draft_m.kernel_source
    cert_m = verify_migration(row_max_np, draft_m)
    assert cert_m.passed is True
    assert cert_m.max_abs_err is not None and cert_m.max_abs_err == 0.0

    def row_mean_np(A):
        return np.mean(A, axis=1)

    draft_mean = from_numpy(row_mean_np)
    cert_mean = verify_migration(row_mean_np, draft_mean)
    assert cert_mean.passed is True
    assert cert_mean.max_abs_err is not None and cert_mean.max_abs_err < 1e-12


def test_from_numpy_1d_and_2d_stencils() -> None:
    def stencil_1d(x):
        return 0.5 * (x[:-2] + x[2:])

    draft1 = from_numpy(stencil_1d)
    assert "Fin[n + 2]" in draft1.kernel_source
    cert1 = verify_migration(stencil_1d, draft1)
    assert cert1.passed is True
    assert cert1.obligations_summary["refuted"] == 0
    assert cert1.max_abs_err is not None and cert1.max_abs_err == 0.0

    def stencil_2d(u):
        return 0.25 * (u[:-2, 1:-1] + u[2:, 1:-1] + u[1:-1, :-2] + u[1:-1, 2:])

    draft2 = from_numpy(stencil_2d)
    assert "Fin[n + 2], Fin[m + 2]" in draft2.kernel_source
    cert2 = verify_migration(stencil_2d, draft2)
    assert cert2.passed is True
    assert cert2.obligations_summary["refuted"] == 0
    assert cert2.max_abs_err is not None and cert2.max_abs_err < 1e-12


def test_from_numpy_source_string_verification() -> None:
    src = """
def matmul_np(A, B):
    return A @ B
"""
    draft = from_numpy(src)
    cert = verify_migration(src, draft, source_kind="numpy")
    assert cert.passed is True
    assert cert.differential_passed is True
    assert cert.max_abs_err is not None and cert.max_abs_err < 1e-11


# }}}


# {{{ SciPy frontend


def test_from_scipy_expit_and_softmax() -> None:
    scipy_special = pytest.importorskip("scipy.special")

    def sigmoid_sp(x):
        return scipy_special.expit(x)

    draft = from_scipy(sigmoid_sp)
    assert draft.source_kind == "scipy"
    assert "exp(" in draft.kernel_source
    cert = verify_migration(sigmoid_sp, draft)
    assert cert.passed is True
    assert cert.obligations_summary["refuted"] == 0
    assert cert.max_abs_err is not None and cert.max_abs_err < 1e-12

    def softmax_sp(x):
        return scipy_special.softmax(x, axis=-1)

    draft_sm = from_scipy(softmax_sp)
    assert "reduce_max(" in draft_sm.kernel_source
    assert "reduce_sum(" in draft_sm.kernel_source
    cert_sm = verify_migration(softmax_sp, draft_sm)
    assert cert_sm.passed is True
    assert cert_sm.max_abs_err is not None and cert_sm.max_abs_err < 1e-12


# }}}


# {{{ JAX frontend (works without jax installed)


def test_from_jax_jit_einsum_where_and_fused_softmax() -> None:
    jax_einsum_src = """
@jax.jit
def jax_gemm(A, B):
    return jnp.einsum("ik,kj->ij", A, B)
"""
    draft_g = from_jax(jax_einsum_src)
    assert draft_g.source_kind == "jax"
    assert "reduce_sum(" in draft_g.kernel_source
    cert_g = verify_migration(
        jax_einsum_src, draft_g, source_kind="jax", reference=lambda A, B: A @ B
    )
    assert cert_g.passed is True
    assert cert_g.max_abs_err is not None and cert_g.max_abs_err < 1e-11

    jax_where_src = """
@jit
def jax_clamp_scale(x, alpha):
    return jnp.where(x > 0.0, alpha * jnp.sqrt(x), 0.0)
"""
    draft_w = from_jax(jax_where_src)
    assert "where(" in draft_w.kernel_source
    assert "sqrt(" in draft_w.kernel_source
    cert_w = verify_migration(
        jax_where_src,
        draft_w,
        source_kind="jax",
        reference=lambda x, alpha: np.where(x > 0.0, alpha * np.sqrt(x), 0.0),
    )
    assert cert_w.passed is True
    assert cert_w.max_abs_err is not None and cert_w.max_abs_err < 1e-12

    jax_softmax_src = """
@jax.jit
def jax_softmax(x):
    m = jnp.max(x, axis=1, keepdims=True)
    e = jnp.exp(x - m)
    return e / jnp.sum(e, axis=1, keepdims=True)
"""
    draft_sm = from_jax(jax_softmax_src)
    assert "reduce_max(" in draft_sm.kernel_source
    assert "reduce_sum(" in draft_sm.kernel_source

    def ref_softmax(x):
        m = np.max(x, axis=1, keepdims=True)
        e = np.exp(x - m)
        return e / np.sum(e, axis=1, keepdims=True)

    cert_sm = verify_migration(
        jax_softmax_src, draft_sm, source_kind="jax", reference=ref_softmax
    )
    assert cert_sm.passed is True
    assert cert_sm.max_abs_err is not None and cert_sm.max_abs_err < 1e-12


# }}}


# {{{ Numba frontend (@njit + prange + @cuda.jit)


def test_from_numba_njit_prange_matvec_and_gemm() -> None:
    numba_mv_src = """
@numba.njit(parallel=True)
def nb_matvec(A, x, y):
    m = A.shape[0]
    k = A.shape[1]
    for i in prange(m):
        acc = 0.0
        for j in range(k):
            acc += A[i, j] * x[j]
        y[i] = acc
"""
    draft_mv = from_numba(numba_mv_src)
    assert draft_mv.source_kind == "numba"
    assert "reduce_sum(" in draft_mv.kernel_source
    assert ".parallel(nb_matvec.i)" in draft_mv.schedule_source

    def ref_mv(A, x, y):
        y[:] = A @ x

    cert_mv = verify_migration(
        numba_mv_src, draft_mv, source_kind="numba", reference=ref_mv
    )
    assert cert_mv.passed is True
    assert cert_mv.max_abs_err is not None and cert_mv.max_abs_err < 1e-12

    numba_cuda_src = """
@cuda.jit
def nb_cuda_axpy(x, y, alpha):
    i = cuda.grid(1)
    if i < y.shape[0]:
        y[i] = y[i] + alpha * x[i]
"""
    draft_cu = from_numba(numba_cuda_src)
    assert ".on_groups(nb_cuda_axpy.i.outer)" in draft_cu.schedule_source
    assert ".on_items(nb_cuda_axpy.i.inner)" in draft_cu.schedule_source

    def ref_axpy(x, y, alpha):
        y[:] = y + alpha * x

    cert_cu = verify_migration(
        numba_cuda_src, draft_cu, source_kind="numba", reference=ref_axpy
    )
    assert cert_cu.passed is True
    assert cert_cu.cost_report is not None and cert_cu.cost_report["wg"] == 64
    assert cert_cu.max_abs_err is not None and cert_cu.max_abs_err < 1e-12

    numba_cuda_2d_src = """
@cuda.jit
def nb_cuda_add2d(A, B, C):
    i, j = cuda.grid(2)
    if i < C.shape[0] and j < C.shape[1]:
        C[i, j] = A[i, j] + B[i, j]
"""
    draft_2d = from_numba(numba_cuda_2d_src)
    assert ".on_groups(nb_cuda_add2d.i.outer, axis=1)" in draft_2d.schedule_source
    assert ".on_items(nb_cuda_add2d.j.inner, axis=0)" in draft_2d.schedule_source

    def ref_add2d(A, B, C):
        C[:] = A + B

    cert_2d = verify_migration(
        numba_cuda_2d_src, draft_2d, source_kind="numba", reference=ref_add2d
    )
    assert cert_2d.passed is True
    assert cert_2d.max_abs_err is not None and cert_2d.max_abs_err == 0.0


# }}}


# {{{ Cython `.pyx` frontend


def test_from_cython_memoryviews_nogil_prange() -> None:
    pyx_src = """
cimport cython
from cython.parallel cimport prange

@cython.boundscheck(False)
@cython.wraparound(False)
cpdef void cy_gemm(
    const double[:, ::1] A,
    const double[:, ::1] B,
    double[:, ::1] C,
) nogil:
    cdef Py_ssize_t m = A.shape[0]
    cdef Py_ssize_t k = A.shape[1]
    cdef Py_ssize_t n = B.shape[1]
    cdef Py_ssize_t i, j, t
    cdef double acc = 0.0
    with nogil:
        for i in prange(m, nogil=True, schedule='static'):
            for j in range(n):
                acc = 0.0
                for t in range(k):
                    acc += A[i, t] * B[t, j]
                C[i, j] = acc
"""
    draft = from_cython(pyx_src)
    assert draft.source_kind == "cython"
    assert draft.kernel_name == "cy_gemm"
    assert "Arr[Fin[m], Fin[k], Real]" in draft.kernel_source
    assert "Arr[Fin[k], Fin[n], Real]" in draft.kernel_source
    assert "Arr[Fin[m], Fin[n], Real]" in draft.kernel_source
    assert "reduce_sum(" in draft.kernel_source
    assert ".parallel(cy_gemm.i)" in draft.schedule_source

    def ref_gemm(A, B, C):
        C[:] = A @ B

    cert = verify_migration(pyx_src, draft, source_kind="cython", reference=ref_gemm)
    assert cert.passed is True
    assert cert.obligations_summary["refuted"] == 0
    assert cert.max_abs_err is not None and cert.max_abs_err < 1e-11


# }}}


# {{{ Julia `.jl` frontend


def test_from_julia_1based_loops_simd_broadcast_gemm_and_cuda_jl() -> None:
    # 1. 1-based loop with @inbounds @simd + ifelse
    jl_axpy = """
function jl_axpy!(
    y::AbstractVector{Float64},
    x::AbstractVector{Float64},
    alpha::Float64,
)
    n = length(y)
    @inbounds @simd for i in 1:n
        y[i] = y[i] + alpha * x[i]
    end
    return nothing
end
"""
    draft_a = from_julia(jl_axpy)
    assert draft_a.source_kind == "julia"
    assert draft_a.kernel_name == "jl_axpy"
    assert "Arr[Fin[n], Real]" in draft_a.kernel_source
    assert ".simd(jl_axpy.i)" in draft_a.schedule_source

    def ref_axpy(y, x, alpha):
        y[:] = y + alpha * x

    cert_a = verify_migration(jl_axpy, draft_a, source_kind="julia", reference=ref_axpy)
    assert cert_a.passed is True
    assert cert_a.max_abs_err is not None and cert_a.max_abs_err < 1e-12

    # 2. Dotted broadcast kernel
    jl_bcast = """
function jl_bcast!(
    out::AbstractVector{Float64},
    x::AbstractVector{Float64},
    y::AbstractVector{Float64},
    alpha::Float64,
)
    out .= alpha .* x .+ y
end
"""
    draft_b = from_julia(jl_bcast)
    cert_b = verify_migration(
        jl_bcast,
        draft_b,
        source_kind="julia",
        reference=lambda out, x, y, alpha: out.__setitem__(slice(None), alpha * x + y),
    )
    assert cert_b.passed is True
    assert cert_b.max_abs_err is not None and cert_b.max_abs_err < 1e-12

    # 3. 2D GEMM with size(A, 1), @threads, and column-major warning
    jl_gemm = """
function jl_gemm!(C::Matrix{Float64}, A::Matrix{Float64}, B::Matrix{Float64})
    m = size(A, 1)
    k = size(A, 2)
    n = size(B, 2)
    Threads.@threads for i in 1:m
        for j in 1:n
            acc = zero(eltype(C))
            for t in 1:k
                acc += A[i, t] * B[t, j]
            end
            C[i, j] = acc
        end
    end
end
"""
    draft_g = from_julia(jl_gemm)
    assert "reduce_sum(" in draft_g.kernel_source
    assert ".parallel(jl_gemm.i)" in draft_g.schedule_source
    assert any("column-major" in w.lower() for w in draft_g.warnings)

    def ref_gemm(C, A, B):
        C[:] = A @ B

    cert_g = verify_migration(jl_gemm, draft_g, source_kind="julia", reference=ref_gemm)
    assert cert_g.passed is True
    assert cert_g.max_abs_err is not None and cert_g.max_abs_err < 1e-11

    # 4. CUDA.jl kernel
    jl_cuda = """
function jl_cuda_scale!(
    out::CuDeviceVector{Float32},
    x::CuDeviceVector{Float32},
    s::Float32,
)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if i <= length(out)
        out[i] = ifelse(x[i] > 0.0f0, s * x[i], 0.0f0)
    end
    return nothing
end
"""
    draft_cu = from_julia(jl_cuda)
    assert "np.float32" in draft_cu.kernel_source
    assert "where(" in draft_cu.kernel_source
    assert ".on_groups(jl_cuda_scale.i.outer)" in draft_cu.schedule_source
    assert ".on_items(jl_cuda_scale.i.inner)" in draft_cu.schedule_source

    def ref_cu(out, x, s):
        out[:] = np.where(x > np.float32(0.0), s * x, np.float32(0.0))

    cert_cu = verify_migration(jl_cuda, draft_cu, source_kind="julia", reference=ref_cu)
    assert cert_cu.passed is True
    assert cert_cu.cost_report is not None and cert_cu.cost_report["wg"] == 64
    assert cert_cu.max_abs_err is not None and cert_cu.max_abs_err < 1e-5


# }}}


# {{{ CLI auto-detection for .pyx, .jl, and .py (numpy/numba/jax)


def test_cli_migrate_auto_detects_python_cython_and_julia(tmp_path: Path) -> None:
    # 1. NumPy .py with --verify
    np_file = tmp_path / "np_stencil.py"
    np_file.write_text(
        """
import numpy as np

def stencil1d(x):
    return 0.5 * (x[:-2] + x[2:])
""",
        encoding="utf-8",
    )
    np_out = tmp_path / "np_out.py"
    np_rep = tmp_path / "np_cert.md"
    rc = cli_main(
        [
            "migrate",
            str(np_file),
            "--verify",
            "--output",
            str(np_out),
            "--report",
            str(np_rep),
        ]
    )
    assert rc == 0
    assert "Fin[n + 2]" in np_out.read_text(encoding="utf-8")
    assert "PASS" in np_rep.read_text(encoding="utf-8")

    # 2. Cython .pyx auto-detection
    pyx_file = tmp_path / "vec_add.pyx"
    pyx_file.write_text(
        """
cpdef void cy_add(const double[:] a, const double[:] b, double[:] out):
    cdef Py_ssize_t i, n = a.shape[0]
    for i in range(n):
        out[i] = a[i] + b[i]
""",
        encoding="utf-8",
    )
    pyx_out = tmp_path / "cy_out.py"
    rc_cy = cli_main(["migrate", str(pyx_file), "--output", str(pyx_out)])
    assert rc_cy == 0
    assert "@kernel" in pyx_out.read_text(encoding="utf-8")

    # 3. Julia .jl auto-detection
    jl_file = tmp_path / "scale.jl"
    jl_file.write_text(
        """
function jl_scale!(y::Vector{Float64}, x::Vector{Float64}, a::Float64)
    @inbounds @simd for i in 1:length(y)
        y[i] = a * x[i]
    end
end
""",
        encoding="utf-8",
    )
    jl_out = tmp_path / "jl_out.py"
    rc_jl = cli_main(["migrate", str(jl_file), "--output", str(jl_out)])
    assert rc_jl == 0
    assert ".simd(jl_scale.i)" in jl_out.read_text(encoding="utf-8")

    # 4. JAX .py auto-detection
    jax_file = tmp_path / "jax_dot.py"
    jax_file.write_text(
        """
import jax
import jax.numpy as jnp

@jax.jit
def jax_mv(A, x):
    return jnp.einsum("ij,j->i", A, x)
""",
        encoding="utf-8",
    )
    jax_out = tmp_path / "jax_out.py"
    rc_jax = cli_main(["migrate", str(jax_file), "--output", str(jax_out)])
    assert rc_jax == 0
    assert "reduce_sum(" in jax_out.read_text(encoding="utf-8")

    # 5. Numba .py auto-detection
    nb_file = tmp_path / "nb_scale.py"
    nb_file.write_text(
        """
from numba import njit, prange

@njit(parallel=True)
def nb_scale(x, y, a):
    for i in prange(x.shape[0]):
        y[i] = a * x[i]
""",
        encoding="utf-8",
    )
    nb_out = tmp_path / "nb_out.py"
    rc_nb = cli_main(["migrate", str(nb_file), "--output", str(nb_out)])
    assert rc_nb == 0
    assert ".parallel(nb_scale.i)" in nb_out.read_text(encoding="utf-8")
