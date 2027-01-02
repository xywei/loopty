# SPDX-License-Identifier: MIT
"""End-to-end numerical parity & benchmark tests for Loopty v0.20 Wave W3.

Covers:
1. ``loopty.linalg``: ``small_lu_solve``, ``small_inv``,
   ``small_cholesky_solve``, and ``small_rrqr_id`` (real FP64 & complex C128,
   thread-private stack scratch inside OpenMP loops, singular/non-SPD exits,
   Strong-RRQR bounded entries).
2. ``loopty.special``: ``barycentric_lagrange_val_deriv`` (exact down to
   ``d=0`` and ``1e-15`` / ``<= 1e-15`` at ``d=1e-11``),
   ``piecewise_chebyshev_eval`` (real & complex), ``solid_harmonics``
   (regular ``R_n^m`` & singular ``S_n^m``), ``miller_sph_bessel``
   (``j_n``, ``y_n``, ``i_n``, ``k_n``), and ``hankel_01``
   (``H_0^(1), H_1^(1)`` and ``J_0, J_1, Y_0, Y_1`` across ``[1e-10, 1e4]``).
3. ``csr_find`` & ``csr_segment_for`` (1D, enumerated, and 2D ragged block
   loops in ``@kernel(non_polyhedral=True)`` + ``schedule_dynamic("guided")``).
4. ``loopty.runtime.set_num_threads`` / ``get_num_threads`` context manager.
5. ``Schedule.with_ftz(mode="on"|"off"|"auto")``: ``>10x`` speedup on FP32
   ``1e-40`` subnormals, exact bit-for-bit MXCSR restore, and ``"fp_relaxed"``
   provenance across ``Schedule``, ``LIRSchedule``, and ``StageBundle``.
"""

from __future__ import annotations

import ctypes
import math
import platform
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

import loopty
from loopty import (
    Arr,
    Fin,
    Int,
    LIRSchedule,
    NonPolyhedralError,
    Real,
    Schedule,
    StageBundle,
    csr_find,
    csr_segment_for,
    dims,
    kernel,
)
from loopty.ir.csr import build_csr_find_kernel
from loopty.ir.lir import (
    C128,
    F32,
    F64,
    I64,
    AddressSpace,
    LIRAlloc,
    LIRBinary,
    LIRConst,
    LIRFor,
    LIRKernel,
    LIRLoad,
    LIRParam,
    LIRStore,
    LIRVar,
    emit_c,
    verify_lir,
)
from loopty.linalg import (
    small_cholesky_solve,
    small_inv,
    small_lu_solve,
    small_rrqr_id,
)
from loopty.runtime import get_num_threads, openmp_runtime_info, set_num_threads
from loopty.special import (
    barycentric_lagrange_val_deriv,
    barycentric_weights_and_diff_matrix,
    hankel_01,
    miller_sph_bessel,
    piecewise_chebyshev_eval,
    solid_harmonic_count,
    solid_harmonic_index,
    solid_harmonics,
)


def _compile_lir(knl, *, openmp: bool = False):
    assert verify_lir(knl) == []
    return LIRSchedule(knl).compile(openmp=openmp, cache=True)


# ---------------------------------------------------------------------------
# 1. loopty.linalg: small_lu_solve, small_inv, small_cholesky_solve, small_rrqr_id
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_small_lu_solve_parity_and_singular(dtype: type) -> None:
    rng = np.random.default_rng(101)
    k = 8
    n_blocks = 12
    lir_dt = C128 if dtype is np.complex128 else F64

    knl = small_lu_solve(k, n_rhs=1, dtype=lir_dt, batched=True, parallel=True)
    c_src = emit_c(knl, openmp=True)
    assert "malloc(" not in c_src
    assert "#pragma omp parallel for" in c_src
    compiled = _compile_lir(knl, openmp=True)

    if dtype is np.complex128:
        A = rng.standard_normal((n_blocks, k, k)) + 1j * rng.standard_normal(
            (n_blocks, k, k)
        )
        b = rng.standard_normal((n_blocks, k)) + 1j * rng.standard_normal((n_blocks, k))
    else:
        A = rng.standard_normal((n_blocks, k, k))
        b = rng.standard_normal((n_blocks, k))
    # Ensure well-conditioned blocks with nontrivial pivoting (zero on some diagonals)
    A[:, 0, 0] = 0.0
    for blk in range(n_blocks):
        A[blk] += 2.5 * np.eye(k, dtype=dtype)
        A[blk, 0, 0] = 0.0
        A[blk, 1, 0] = 3.0

    out = np.empty_like(b)
    compiled(A=A, b=b, out=out)

    ref = np.stack([np.linalg.solve(A[i], b[i]) for i in range(n_blocks)])
    rel_err = float(np.max(np.abs(out - ref)) / np.max(np.abs(ref)))
    assert rel_err <= 1e-13

    # Multi-RHS + singular info check (tests LIRBreak early exit)
    knl_mr = small_lu_solve(
        k, n_rhs=3, dtype=lir_dt, batched=True, parallel=False, with_info=True
    )
    comp_mr = _compile_lir(knl_mr)
    A_sing = A[:2].copy()
    A_sing[1, :, 2] = 0.0  # singular column 2 -> info[1] == 3
    b_mr = (
        rng.standard_normal((2, k, 3)) + 1j * rng.standard_normal((2, k, 3))
        if dtype is np.complex128
        else rng.standard_normal((2, k, 3))
    )
    out_mr = np.ones_like(b_mr)
    info = np.full(2, -1, dtype=np.int64)
    comp_mr(A=A_sing, b=b_mr, out=out_mr, info=info)
    assert int(info[0]) == 0
    assert int(info[1]) == 3
    ref0 = np.linalg.solve(A_sing[0], b_mr[0])
    assert float(np.max(np.abs(out_mr[0] - ref0)) / np.max(np.abs(ref0))) <= 1e-13
    assert float(np.max(np.abs(out_mr[1]))) == 0.0


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_small_inv_parity(dtype: type) -> None:
    rng = np.random.default_rng(202)
    k = 6
    n_blocks = 16
    lir_dt = C128 if dtype is np.complex128 else F64

    knl = small_inv(k, dtype=lir_dt, batched=True, parallel=True)
    assert "malloc(" not in emit_c(knl, openmp=True)
    compiled = _compile_lir(knl, openmp=True)

    if dtype is np.complex128:
        A = rng.standard_normal((n_blocks, k, k)) + 1j * rng.standard_normal(
            (n_blocks, k, k)
        )
    else:
        A = rng.standard_normal((n_blocks, k, k))
    A += 3.0 * np.eye(k, dtype=dtype)[None, :, :]
    A[:, 0, 0] = 0.0  # force row pivot

    out = np.empty_like(A)
    compiled(A=A, out=out)

    ref = np.stack([np.linalg.inv(A[i]) for i in range(n_blocks)])
    rel_err = float(np.max(np.abs(out - ref)) / np.max(np.abs(ref)))
    assert rel_err <= 1e-13
    eye_err = max(
        float(np.max(np.abs(A[i] @ out[i] - np.eye(k, dtype=dtype))))
        for i in range(n_blocks)
    )
    assert eye_err <= 1e-13


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_small_cholesky_solve_parity_and_non_spd(dtype: type) -> None:
    rng = np.random.default_rng(303)
    k = 7
    n_blocks = 10
    lir_dt = C128 if dtype is np.complex128 else F64

    knl = small_cholesky_solve(
        k, n_rhs=1, dtype=lir_dt, batched=True, parallel=True, with_info=True
    )
    assert "malloc(" not in emit_c(knl, openmp=True)
    compiled = _compile_lir(knl, openmp=True)

    A = np.empty((n_blocks, k, k), dtype=dtype)
    for i in range(n_blocks):
        M = (
            rng.standard_normal((k, k)) + 1j * rng.standard_normal((k, k))
            if dtype is np.complex128
            else rng.standard_normal((k, k))
        )
        A[i] = M @ M.conj().T + 2.0 * np.eye(k, dtype=dtype)
    b = (
        rng.standard_normal((n_blocks, k)) + 1j * rng.standard_normal((n_blocks, k))
        if dtype is np.complex128
        else rng.standard_normal((n_blocks, k))
    )
    # Make last block non-SPD to verify LIRBreak early exit
    A[-1, 2, 2] = -5.0

    out = np.ones_like(b)
    info = np.full(n_blocks, -1, dtype=np.int64)
    compiled(A=A, b=b, out=out, info=info)

    assert np.all(info[:-1] == 0)
    assert int(info[-1]) > 0
    assert float(np.max(np.abs(out[-1]))) == 0.0

    ref = np.stack([np.linalg.solve(A[i], b[i]) for i in range(n_blocks - 1)])
    rel_err = float(np.max(np.abs(out[:-1] - ref)) / np.max(np.abs(ref)))
    assert rel_err <= 1e-13


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_small_rrqr_id_low_rank_full_rank_and_kahan(dtype: type) -> None:
    rng = np.random.default_rng(404)
    m, n = 12, 16
    true_rank = 4
    n_blocks = 6
    lir_dt = C128 if dtype is np.complex128 else F64

    knl = small_rrqr_id(
        m, n, max_rank=12, dtype=lir_dt, batched=True, parallel=True, strong_f_bound=2.0
    )
    assert "malloc(" not in emit_c(knl, openmp=True)
    compiled = _compile_lir(knl, openmp=True)

    A = np.empty((n_blocks, m, n), dtype=dtype)
    for b in range(n_blocks - 1):
        U = (
            rng.standard_normal((m, true_rank))
            + 1j * rng.standard_normal((m, true_rank))
            if dtype is np.complex128
            else rng.standard_normal((m, true_rank))
        )
        V = (
            rng.standard_normal((true_rank, n))
            + 1j * rng.standard_normal((true_rank, n))
            if dtype is np.complex128
            else rng.standard_normal((true_rank, n))
        )
        A[b] = U @ V
    # Last block: full rank (rank = 12)
    A[-1] = (
        rng.standard_normal((m, n)) + 1j * rng.standard_normal((m, n))
        if dtype is np.complex128
        else rng.standard_normal((m, n))
    )

    rank_out = np.zeros(n_blocks, dtype=np.int64)
    piv_out = np.zeros((n_blocks, n), dtype=np.int64)
    interp_out = np.zeros((n_blocks, 12, n), dtype=dtype)
    compiled(
        A=A,
        tol=1e-12,
        rank_out=rank_out,
        piv_out=piv_out,
        interp_out=interp_out,
    )

    for b in range(n_blocks):
        r = int(rank_out[b])
        if b < n_blocks - 1:
            assert r == true_rank
        else:
            assert r == m
        skel = piv_out[b, :r]
        assert len(set(piv_out[b].tolist())) == n
        recon = A[b][:, skel] @ interp_out[b, :r, :]
        rel_err = float(np.linalg.norm(A[b] - recon) / np.linalg.norm(A[b]))
        assert rel_err <= 1e-13
        assert float(np.max(np.abs(interp_out[b, :r, :]))) <= 2.0 + 1e-12


# ---------------------------------------------------------------------------
# 2. loopty.special: barycentric, Chebyshev, solid harmonics, Bessel, Hankel
# ---------------------------------------------------------------------------


def test_barycentric_lagrange_val_deriv_near_node_and_far() -> None:
    q = 10
    nodes, _ = np.polynomial.legendre.leggauss(q)
    bary_w, diff_mat = barycentric_weights_and_diff_matrix(nodes)

    knl = barycentric_lagrange_val_deriv(q, parallel=True, dtype=F64)
    compiled = _compile_lir(knl, openmp=True)

    # Test points: exact nodes, ultra-near (1e-15, 1e-11, 1e-7, 1e-3), and far
    t = np.array(
        [
            nodes[0],
            nodes[4],
            nodes[4] + 1e-15,
            nodes[4] - 1e-15,
            nodes[3] + 1e-11,
            nodes[3] - 1e-11,
            nodes[6] + 1e-7,
            nodes[2] + 1e-3,
            nodes[5] + 0.04,
            0.0,
            0.3125,
            -0.725,
        ],
        dtype=np.float64,
    )
    l_out = np.empty((t.size, q), dtype=np.float64)
    dl_out = np.empty((t.size, q), dtype=np.float64)
    compiled(
        nodes=nodes,
        bary_w=bary_w,
        diff_mat=diff_mat,
        t=t,
        l_out=l_out,
        dl_out=dl_out,
    )

    # Exact reference via high-precision polynomial basis (degree <= q - 1)
    rng = np.random.default_rng(505)
    poly_c = rng.standard_normal(q)
    f_nodes = np.polynomial.polynomial.polyval(nodes, poly_c)
    f_exact = np.polynomial.polynomial.polyval(t, poly_c)
    df_exact = np.polynomial.polynomial.polyval(
        t, np.polynomial.polynomial.polyder(poly_c)
    )

    f_eval = l_out @ f_nodes
    df_eval = dl_out @ f_nodes

    val_rel = float(np.max(np.abs(f_eval - f_exact)) / np.max(np.abs(f_exact)))
    deriv_rel = float(np.max(np.abs(df_eval - df_exact)) / np.max(np.abs(df_exact)))
    assert val_rel <= 1e-14
    assert deriv_rel <= 1e-13

    # Exact near-node check at d = 1e-15 and d = 1e-11 (indices 2..5) using 50-digit
    # mpmath exact product evaluation of l_j(t) and l_j'(t)
    import mpmath

    with mpmath.workdps(50):
        mp_nodes = [mpmath.mpf(float(x_j)) for x_j in nodes]
        for idx in (2, 3, 4, 5):
            ti = mpmath.mpf(float(t[idx]))
            exact_l = np.empty(q, dtype=np.float64)
            exact_dl = np.empty(q, dtype=np.float64)
            for j in range(q):
                num = mpmath.mpf(1)
                den = mpmath.mpf(1)
                for k in range(q):
                    if k != j:
                        num *= ti - mp_nodes[k]
                        den *= mp_nodes[j] - mp_nodes[k]
                exact_l[j] = float(num / den)
                d_num = mpmath.mpf(0)
                for r in range(q):
                    if r == j:
                        continue
                    prod = mpmath.mpf(1)
                    for k in range(q):
                        if k != j and k != r:
                            prod *= ti - mp_nodes[k]
                    d_num += prod
                exact_dl[j] = float(d_num / den)
            rel_l = float(
                np.max(np.abs(l_out[idx] - exact_l)) / np.max(np.abs(exact_l))
            )
            rel_dl = float(
                np.max(np.abs(dl_out[idx] - exact_dl)) / np.max(np.abs(exact_dl))
            )
            assert rel_l <= 1e-15
            assert rel_dl <= 1e-15


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_piecewise_chebyshev_eval_parity(dtype: type) -> None:
    rng = np.random.default_rng(606)
    n_panels = 5
    deg = 12
    lir_dt = C128 if dtype is np.complex128 else F64

    knots = np.array([-2.0, -0.75, 0.0, 0.5, 1.25, 3.0], dtype=np.float64)
    coeffs = (
        rng.standard_normal((n_panels, deg + 1))
        + 1j * rng.standard_normal((n_panels, deg + 1))
        if dtype is np.complex128
        else rng.standard_normal((n_panels, deg + 1))
    )
    x = np.linspace(-2.0, 3.0, 200, dtype=np.float64)
    x = np.concatenate([x, knots])

    knl = piecewise_chebyshev_eval(deg, parallel=True, dtype=lir_dt)
    compiled = _compile_lir(knl, openmp=True)
    out = np.empty(x.size, dtype=dtype)
    compiled(knots=knots, coeffs=coeffs, x=x, out=out)

    ref = np.empty(x.size, dtype=dtype)
    for i, xi in enumerate(x):
        p = int(np.searchsorted(knots, xi, side="right")) - 1
        p = max(0, min(n_panels - 1, p))
        a, b = knots[p], knots[p + 1]
        u = (2.0 * xi - (a + b)) / (b - a)
        ref[i] = np.polynomial.chebyshev.chebval(u, coeffs[p])

    rel_err = float(np.max(np.abs(out - ref)) / np.max(np.abs(ref)))
    assert rel_err <= 1e-13


def test_solid_harmonics_regular_and_singular_parity() -> None:
    p = 8
    nmodes = solid_harmonic_count(p)
    pts = np.array(
        [
            [0.3, -0.4, 0.8],
            [-1.2, 0.5, -0.7],
            [0.0, 0.0, 1.5],  # +z polar axis
            [0.0, 0.0, -2.0],  # -z polar axis
            [1.1, 0.0, 0.0],  # equatorial
            [0.2, 0.9, -0.3],
        ],
        dtype=np.float64,
    )
    x = np.ascontiguousarray(pts[:, 0])
    y = np.ascontiguousarray(pts[:, 1])
    z = np.ascontiguousarray(pts[:, 2])

    knl = solid_harmonics(
        p, kind="both", normalization="orthonormal", complex_output=True, parallel=True
    )
    compiled = _compile_lir(knl, openmp=True)
    reg_out = np.empty((pts.shape[0], nmodes), dtype=np.complex128)
    sing_out = np.empty((pts.shape[0], nmodes), dtype=np.complex128)
    compiled(x=x, y=y, z=z, reg_out=reg_out, sing_out=sing_out)

    r = np.sqrt(x * x + y * y + z * z)
    theta = np.arccos(np.clip(z / r, -1.0, 1.0))
    phi = np.arctan2(y, x)

    ref_reg = np.empty_like(reg_out)
    ref_sing = np.empty_like(sing_out)
    sp = pytest.importorskip("scipy.special")
    for n_deg in range(p + 1):
        for m_ord in range(n_deg + 1):
            idx = solid_harmonic_index(n_deg, m_ord)
            ylm = sp.sph_harm_y(n_deg, m_ord, theta, phi)
            ref_reg[:, idx] = (r**n_deg) * ylm
            ref_sing[:, idx] = (r ** (-(n_deg + 1))) * ylm

    reg_rel = float(np.max(np.abs(reg_out - ref_reg)) / np.max(np.abs(ref_reg)))
    sing_rel = float(np.max(np.abs(sing_out - ref_sing)) / np.max(np.abs(ref_sing)))
    assert reg_rel <= 1e-13
    assert sing_rel <= 1e-13


def test_miller_sph_bessel_j_y_i_k_parity() -> None:
    sp = pytest.importorskip("scipy.special")
    p = 14

    # 1. Ordinary spherical Bessel j_n(x): x = 0, small x, x = pi (j_0(pi)=0), large x
    x_j = np.array(
        [0.0, 1e-8, 1e-4, 1e-2, 0.35, 1.5, math.pi, 2.0 * math.pi, 7.2, 20.0, 45.0],
        dtype=np.float64,
    )
    knl_j = miller_sph_bessel(p, kind="j", extra_terms=56, parallel=True)
    comp_j = _compile_lir(knl_j, openmp=True)
    j_out = np.empty((x_j.size, p + 1), dtype=np.float64)
    comp_j(x=x_j, j_out=j_out)

    ref_j = np.column_stack([sp.spherical_jn(n_deg, x_j) for n_deg in range(p + 1)])
    j_err = float(
        np.max(np.abs(j_out - ref_j) / np.maximum(np.abs(ref_j), 1e-300))
    )
    # Check both global max abs error and relative error on non-tiny values
    assert float(np.max(np.abs(j_out - ref_j))) <= 1e-13
    sig_mask = np.abs(ref_j) > 1e-12
    assert float(
        np.max(np.abs(j_out[sig_mask] - ref_j[sig_mask]) / np.abs(ref_j[sig_mask]))
    ) <= 1e-12
    assert math.isfinite(j_err)

    # 2. Ordinary spherical j_n & y_n on x > 0
    x_jy = np.array([0.2, 1.0, math.pi, 8.5, 25.0], dtype=np.float64)
    knl_jy = miller_sph_bessel(p, kind="jy", extra_terms=56, parallel=False)
    comp_jy = _compile_lir(knl_jy)
    jy_j = np.empty((x_jy.size, p + 1), dtype=np.float64)
    jy_y = np.empty((x_jy.size, p + 1), dtype=np.float64)
    comp_jy(x=x_jy, j_out=jy_j, y_out=jy_y)
    ref_y = np.column_stack([sp.spherical_yn(n_deg, x_jy) for n_deg in range(p + 1)])
    y_rel = float(
        np.max(np.abs(jy_y - ref_y) / np.maximum(np.abs(ref_y), 1e-12))
    )
    assert y_rel <= 1e-12

    # 3. Modified spherical Bessel i_n(x) & k_n(x)
    x_ik = np.array([1e-6, 1e-3, 0.05, 0.5, 2.0, 8.0, 20.0], dtype=np.float64)
    knl_ik = miller_sph_bessel(p, kind="ik", extra_terms=56, parallel=True)
    comp_ik = _compile_lir(knl_ik, openmp=True)
    i_out = np.empty((x_ik.size, p + 1), dtype=np.float64)
    k_out = np.empty((x_ik.size, p + 1), dtype=np.float64)
    comp_ik(x=x_ik, i_out=i_out, k_out=k_out)

    ref_i = np.column_stack([sp.spherical_in(n_deg, x_ik) for n_deg in range(p + 1)])
    ref_k = np.column_stack([sp.spherical_kn(n_deg, x_ik) for n_deg in range(p + 1)])
    i_rel = float(np.max(np.abs(i_out - ref_i) / np.maximum(np.abs(ref_i), 1e-300)))
    k_rel = float(np.max(np.abs(k_out - ref_k) / np.maximum(np.abs(ref_k), 1e-300)))
    assert i_rel <= 1e-12
    assert k_rel <= 1e-12


def test_hankel_01_and_bessel_01_parity() -> None:
    sp = pytest.importorskip("scipy.special")
    x = np.geomspace(1e-10, 1e4, 400, dtype=np.float64)

    # Complex Hankel H_0^(1), H_1^(1)
    knl_h = hankel_01(kind="hankel", parallel=True, dtype=F64)
    c_src = emit_c(knl_h, openmp=True)
    assert "j0(" not in c_src and "y0(" not in c_src  # zero non-standard POSIX calls
    comp_h = _compile_lir(knl_h, openmp=True)
    h0 = np.empty(x.size, dtype=np.complex128)
    h1 = np.empty(x.size, dtype=np.complex128)
    comp_h(x=x, h0_out=h0, h1_out=h1)

    ref_h0 = sp.hankel1(0, x)
    ref_h1 = sp.hankel1(1, x)
    rel_h0 = float(np.max(np.abs(h0 - ref_h0) / np.abs(ref_h0)))
    rel_h1 = float(np.max(np.abs(h1 - ref_h1) / np.abs(ref_h1)))
    assert rel_h0 <= 1e-12
    assert rel_h1 <= 1e-12

    # Real Bessel J_0, J_1, Y_0, Y_1
    knl_b = hankel_01(kind="bessel", parallel=False, dtype=F64)
    comp_b = _compile_lir(knl_b)
    j0 = np.empty(x.size, dtype=np.float64)
    j1 = np.empty(x.size, dtype=np.float64)
    y0 = np.empty(x.size, dtype=np.float64)
    y1 = np.empty(x.size, dtype=np.float64)
    comp_b(x=x, j0_out=j0, j1_out=j1, y0_out=y0, y1_out=y1)

    h0_scale = np.maximum(np.abs(ref_h0), 1.0)
    h1_scale = np.maximum(np.abs(ref_h1), 1.0)
    assert float(np.max(np.abs(j0 - sp.j0(x)) / h0_scale)) <= 1e-12
    assert float(np.max(np.abs(j1 - sp.j1(x)) / h1_scale)) <= 1e-12
    assert float(np.max(np.abs(y0 - sp.y0(x)) / h0_scale)) <= 1e-12
    assert float(np.max(np.abs(y1 - sp.y1(x)) / h1_scale)) <= 1e-12


# ---------------------------------------------------------------------------
# 3. CSR Lookup (csr_find) & 1D/2D Ragged Segment Loops (csr_segment_for)
# ---------------------------------------------------------------------------


def test_csr_find_and_csr_segment_for_end_to_end() -> None:
    n_rows_d, nnz_d, n_q_d, n_dof_d = dims("n_rows nnz n_q n_dof")

    # Plain @kernel without non_polyhedral=True must reject csr_find / csr_segment_for
    @kernel
    def bad_poly_csr(
        indptr: Arr[Fin[n_rows_d + 1], Int],
        indices: Arr[Fin[nnz_d], Int],
        out: Arr[Fin[n_rows_d], Int],
    ) -> None:
        for r in Fin[n_rows_d]:
            out[r] = csr_find(indptr, indices, r, 0)

    with pytest.raises(NonPolyhedralError):
        Schedule(bad_poly_csr)

    # 1. csr_find (both 4-arg forms) inside @kernel(non_polyhedral=True)
    @kernel(non_polyhedral=True)
    def csr_lookup_kernel(
        indptr: Arr[Fin[n_rows_d + 1], Int],
        indices: Arr[Fin[nnz_d], Int],
        q_rows: Arr[Fin[n_q_d], Int],
        q_cols: Arr[Fin[n_q_d], Int],
        out_form1: Arr[Fin[n_q_d], Int],
        out_form2: Arr[Fin[n_q_d], Int],
    ) -> None:
        for q in Fin[n_q_d]:
            r = q_rows[q]
            c = q_cols[q]
            out_form1[q] = csr_find(indptr, indices, r, c)
            out_form2[q] = csr_find(indices, indptr[r], indptr[r + 1], c)

    indptr = np.array([0, 3, 3, 7, 9], dtype=np.int64)
    indices = np.array([0, 2, 5, 1, 3, 4, 7, 0, 6], dtype=np.int64)
    q_rows = np.array([0, 0, 0, 1, 2, 2, 2, 3, 3], dtype=np.int64)
    q_cols = np.array([0, 5, 3, 0, 1, 4, 9, 6, 2], dtype=np.int64)

    # Native Python reference run for both csr_find forms
    py_f1 = np.array(
        [csr_find(indptr, indices, int(r), int(c)) for r, c in zip(q_rows, q_cols)],
        dtype=np.int64,
    )
    py_f2 = np.array(
        [
            csr_find(indices, int(indptr[r]), int(indptr[r + 1]), int(c))
            for r, c in zip(q_rows, q_cols)
        ],
        dtype=np.int64,
    )
    expected = np.array([0, 2, -1, -1, 3, 5, -1, 8, -1], dtype=np.int64)
    np.testing.assert_array_equal(py_f1, expected)
    np.testing.assert_array_equal(py_f2, expected)

    # Compiled LIR C99 run + build_csr_find_kernel
    c_f1 = np.full(q_rows.size, -99, dtype=np.int64)
    c_f2 = np.full(q_rows.size, -99, dtype=np.int64)
    comp_lookup = Schedule(csr_lookup_kernel).compile(openmp=False, cache=True)
    comp_lookup(
        indptr=indptr,
        indices=indices,
        q_rows=q_rows,
        q_cols=q_cols,
        out_form1=c_f1,
        out_form2=c_f2,
    )
    np.testing.assert_array_equal(c_f1, expected)
    np.testing.assert_array_equal(c_f2, expected)

    knl_bs = build_csr_find_kernel(parallel=True)
    comp_bs = _compile_lir(knl_bs, openmp=True)
    bs_out = np.full(q_rows.size, -99, dtype=np.int64)
    comp_bs(
        indptr=indptr,
        indices=indices,
        query_rows=q_rows,
        query_cols=q_cols,
        out_pos=bs_out,
    )
    np.testing.assert_array_equal(bs_out, expected)

    # 2. 1D + 2D variable-size ragged block loop via csr_segment_for (OMG-BIE pattern)
    @kernel(non_polyhedral=True)
    def csr_ragged_2d_block_apply(
        leaf_ptr: Arr[Fin[n_rows_d + 1], Int],
        x: Arr[Fin[n_dof_d], Real],
        out: Arr[Fin[n_dof_d], Real],
    ) -> None:
        for leaf in Fin[n_rows_d]:
            for p in csr_segment_for(leaf_ptr, leaf):
                out[p] = 0.0
            for p, q in csr_segment_for(leaf_ptr, leaf, leaf):
                diff = float(p - q)
                out[p] += x[q] / (1.0 + diff * diff)

    leaf_ptr = np.array([0, 4, 4, 9, 15], dtype=np.int64)
    rng = np.random.default_rng(707)
    x_vec = rng.standard_normal(15)
    py_out = np.empty(15, dtype=np.float64)
    for leaf in range(leaf_ptr.size - 1):
        for p in csr_segment_for(leaf_ptr, leaf):
            py_out[p] = 0.0
        for p, q in csr_segment_for(leaf_ptr, leaf, leaf):
            diff = float(p - q)
            py_out[p] += x_vec[q] / (1.0 + diff * diff)

    sched_2d = Schedule(csr_ragged_2d_block_apply).schedule_dynamic(
        "leaf", policy="guided", waive_reason="leaf_ptr monotonic disjoint segments"
    )
    c_out = np.empty(15, dtype=np.float64)
    sched_2d.compile(openmp=True, cache=True)(leaf_ptr=leaf_ptr, x=x_vec, out=c_out)
    assert float(np.max(np.abs(c_out - py_out))) <= 1e-14


# ---------------------------------------------------------------------------
# 4. loopty.runtime.set_num_threads / get_num_threads Context Manager
# ---------------------------------------------------------------------------


def test_runtime_set_num_threads_context_manager() -> None:
    orig = get_num_threads()
    assert orig >= 1
    info = openmp_runtime_info()
    assert info.num_threads == orig

    with pytest.raises(ValueError):
        set_num_threads(0)
    with pytest.raises(ValueError):
        set_num_threads(-2)

    with set_num_threads(2) as guard:
        assert int(guard) == 2
        assert guard.previous == orig
        assert get_num_threads() == 2
        with set_num_threads(1):
            assert get_num_threads() == 1
        assert get_num_threads() == 2
    assert get_num_threads() == orig

    # Verify restoration even if body raises
    with pytest.raises(RuntimeError, match="boom"):
        with set_num_threads(3):
            assert get_num_threads() == 3
            raise RuntimeError("boom")
    assert get_num_threads() == orig


# ---------------------------------------------------------------------------
# 5. Schedule.with_ftz(): >10x FP32 Subnormal Speedup, MXCSR Restore, Provenance
# ---------------------------------------------------------------------------


def _build_mxcsr_reader_lib(tmp_dir: Path) -> ctypes.CDLL:
    c_file = tmp_dir / "mxcsr_probe.c"
    so_file = tmp_dir / "libmxcsr_probe.so"
    c_file.write_text(
        "#include <stdint.h>\n"
        "#if defined(__x86_64__) || defined(_M_X64) || defined(__SSE__)\n"
        "#include <xmmintrin.h>\n"
        "uint32_t read_mxcsr(void) { return (uint32_t)_mm_getcsr(); }\n"
        "#else\n"
        "uint32_t read_mxcsr(void) { return 0u; }\n"
        "#endif\n",
        encoding="utf-8",
    )
    subprocess.run(
        ["cc", "-std=c99", "-O2", "-fPIC", "-shared", str(c_file), "-o", str(so_file)],
        check=True,
    )
    lib = ctypes.CDLL(str(so_file))
    lib.read_mxcsr.argtypes = []
    lib.read_mxcsr.restype = ctypes.c_uint32
    return lib


def test_schedule_with_ftz_modes_provenance_mxcsr_restore_and_speedup(
    tmp_path: Path,
) -> None:
    (n,) = dims("n")

    @kernel
    def fp64_copy(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]) -> None:
        for i in Fin[n]:
            out[i] = x[i] * 0.5

    # Dynamic-step LIRKernel so GCC cannot constant-fold away the subnormal chain
    priv = AddressSpace.PRIVATE
    n_v = LIRVar("n", I64)
    steps_v = LIRVar("steps", I64)
    i_v = LIRVar("i", I64)
    v_v = LIRVar("v", F32)
    xi_v = LIRLoad("x", (i_v,), F32)
    fp32_subnormal_stress = LIRKernel(
        name="fp32_subnormal_stress",
        params=(
            LIRParam("x", F32, shape=(n_v,), readonly=True),
            LIRParam("out", F32, shape=(n_v,), readonly=False),
            LIRParam("n", I64),
            LIRParam("steps", I64),
        ),
        body=(
            LIRFor(
                "i",
                LIRConst(0, I64),
                n_v,
                body=(
                    LIRAlloc("v", F32, shape=(), address_space=priv, init=xi_v),
                    LIRFor(
                        "s",
                        LIRConst(0, I64),
                        steps_v,
                        body=(
                            LIRStore(
                                "v",
                                (),
                                LIRBinary(
                                    "+",
                                    LIRBinary("*", v_v, LIRConst(0.5, F32), F32),
                                    LIRBinary("/", xi_v, LIRConst(1.0001, F32), F32),
                                    F32,
                                ),
                                priv,
                            ),
                        ),
                    ),
                    LIRStore("out", (i_v,), v_v),
                ),
            ),
        ),
    )
    verify_lir(fp32_subnormal_stress)

    @kernel
    def fp32_affine_scale(
        x: Arr[Fin[n], np.float32],
        out: Arr[Fin[n], np.float32],
    ) -> None:
        for i in Fin[n]:
            out[i] = x[i] * np.float32(0.5)

    # 1. Mode validation & auto selection
    with pytest.raises(ValueError, match="with_ftz"):
        Schedule(fp64_copy).with_ftz("invalid")

    @dataclass(frozen=True)
    class _FakeCert:
        status: str

    assert not Schedule(fp64_copy).with_ftz("auto").ftz_enabled
    assert Schedule(fp64_copy).with_ftz("on").ftz_enabled
    cert_sub = _FakeCert("SUBNORMAL_RISK")
    assert Schedule(fp64_copy).with_ftz("auto", float_cert=cert_sub).ftz_enabled
    assert Schedule(fp32_affine_scale).with_ftz("auto").ftz_enabled
    assert not Schedule(fp32_affine_scale).with_ftz("on").with_ftz("off").ftz_enabled

    # 2. Provenance tagging on affine Schedule, LIRSchedule, and StageBundle
    aff_off = (
        Schedule(fp32_affine_scale).with_ftz("off").compile(openmp=False, cache=True)
    )
    aff_on = (
        Schedule(fp32_affine_scale).with_ftz("auto").compile(openmp=False, cache=True)
    )
    assert "fp_relaxed" not in aff_off.evidence
    assert "fp_relaxed" in aff_on.evidence
    assert "_mm_setcsr" in aff_on.c_source

    sb = StageBundle(
        {"affine_ftz": Schedule(fp32_affine_scale).with_ftz("on")},
        name="ftz_bundle_test",
        openmp=False,
    ).compile()
    assert "fp_relaxed" in sb.evidence["affine_ftz"]

    # 3. Exact MXCSR restore + speedup on FP32 1e-40 subnormals on x86_64
    sched_ieee = Schedule(fp32_subnormal_stress).with_ftz("off")
    sched_ftz = Schedule(fp32_subnormal_stress).with_ftz("on")
    comp_ieee = sched_ieee.compile(openmp=False, cache=True)
    comp_ftz = sched_ftz.compile(openmp=False, cache=True)
    assert "fp_relaxed" not in comp_ieee.evidence
    assert "fp_relaxed" in comp_ftz.evidence

    N = 16384
    n_steps = 48
    x_sub = np.full(N, np.float32(1e-40), dtype=np.float32)
    out_ieee = np.empty(N, dtype=np.float32)
    out_ftz = np.empty(N, dtype=np.float32)

    mxcsr_lib = _build_mxcsr_reader_lib(tmp_path)
    mxcsr_before = int(mxcsr_lib.read_mxcsr())

    # Warm up both
    comp_ieee(x=x_sub, out=out_ieee, steps=n_steps)
    comp_ftz(x=x_sub, out=out_ftz, steps=n_steps)

    # Verify exact MXCSR restore after FTZ call (and post-call subnormals preserved!)
    mxcsr_after = int(mxcsr_lib.read_mxcsr())
    assert mxcsr_after == mxcsr_before
    # Check FTZ+DAZ bits (0x8040) were NOT left set
    assert (mxcsr_after & 0x8040) == (mxcsr_before & 0x8040)
    # Normal IEEE subnormals still work in host Python/NumPy after the call
    assert float(np.float32(1e-40) * np.float32(1.0)) > 0.0

    # FTZ flushed subnormal result to 0 while IEEE preserved non-zero subnormal
    if platform.machine() in ("x86_64", "AMD64"):
        assert float(out_ftz[0]) == 0.0
        assert float(out_ieee[0]) > 0.0

        # Measure paired medians on FP32 1e-40 subnormals. Intel microcode-assist
        # CPUs see >10x (typically 50x-700x); AMD Zen 2+ handles subnormals in
        # hardware with a smaller (~1.5x-2x) penalty.
        ieee_times: list[float] = []
        ftz_times: list[float] = []
        for _ in range(5):
            t0 = time.perf_counter()
            comp_ieee(x=x_sub, out=out_ieee, steps=n_steps)
            ieee_times.append(time.perf_counter() - t0)

            t0 = time.perf_counter()
            comp_ftz(x=x_sub, out=out_ftz, steps=n_steps)
            ftz_times.append(time.perf_counter() - t0)

        t_ieee = sorted(ieee_times)[len(ieee_times) // 2]
        t_ftz = sorted(ftz_times)[len(ftz_times) // 2]
        speedup = t_ieee / max(t_ftz, 1e-12)
        cpuinfo = (
            Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
            if Path("/proc/cpuinfo").is_file()
            else ""
        )
        min_speedup = 10.0 if "GenuineIntel" in cpuinfo else 1.1
        assert speedup > min_speedup, (
            f"Expected >{min_speedup}x speedup on FP32 1e-40 subnormals with "
            f"FTZ+DAZ, got {speedup:.2f}x "
            f"(ieee={t_ieee * 1e3:.3f} ms, ftz={t_ftz * 1e3:.3f} ms)"
        )


def test_lazy_imports_and_all_surface() -> None:
    assert len(loopty.__all__) <= 100
    probe = """
import sys, time
t0 = time.perf_counter()
import loopty
dt_ms = (time.perf_counter() - t0) * 1000.0
assert dt_ms < 150.0, f"import loopty took {dt_ms:.1f} ms"
for mod in ("loopy", "scipy", "loopty.linalg", "loopty.special"):
    assert mod not in sys.modules, f"{mod} eagerly loaded"
assert hasattr(loopty.linalg, "small_lu_solve")
assert hasattr(loopty.special, "hankel_01")
"""
    subprocess.run([sys.executable, "-c", probe], check=True)
