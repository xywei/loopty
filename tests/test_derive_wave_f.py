"""Comprehensive Native-C, ISL, and accuracy tests for ``loopty.derive`` Wave F.

Covers all three Wave F modules:
1. ``loopty.derive.structured``: ``low_rank_update`` (Woodbury, Sherman-Morrison,
   cyclic tridiagonal Thomas, Broyden, L-BFGS), ``levinson_toeplitz`` (symmetric,
   general, Björck-Pereyra Vandermonde), ``cyclic_reduction``,
   ``householder_reflect`` (overflow-safe reflector + compact WY), and
   ``iterative_refine`` (mixed-precision FP32-LU + FP64 residual refinement).
2. ``loopty.derive.spectral``: ``poisson_ewald_split`` (Jacobi ``theta_3`` modular
   + ``SL(2, Z)`` + 1D/3D Ewald), ``functional_reduce`` (Kummer ``1F1``, ``2F1``
   Pfaff/Euler/Möbius, Gamma reflection/duplication, ``erfcx`` & ``I_0e``),
   ``dct_bluestein_reduce`` (Makhoul DCT-II/DST-II + Bluestein prime-N DFT),
   ``wavelet_lifting`` (Haar, CDF 5/3 integer+real, db2, CDF 9/7),
   ``euler_maclaurin`` (zeta, harmonic, alternating Boole-Euler),
   ``oscillatory_quadrature`` (Filon-CC & Levin at ``omega = 100..10000``),
   ``addition_theorem_factor`` (3D Legendre & 2D Graf), and ``regge_racah_fold``
   (72 Regge symmetries + Schulten-Gordon Wigner 3j recurrence).
3. ``loopty.derive.dynamics``: ``symplectic_split`` (Verlet/Strang FSAL,
   Yoshida4 10,000-orbit energy conservation, ADI Peaceman-Rachford 2D),
   ``phase_amplitude_ode`` (constant & Airy in O(1) steps independent of omega),
   ``counter_rng`` (SplitMix64 & Philox2x32 + ``Schedule.parallel_for``),
   ``sobol_gray_recurrence`` (1-XOR bit-exact QMC), ``sorting_network_branchless``
   (N in {2,3,4,5,6,8,16} + Zero-One Principle + zero-branch C),
   ``montgomery_mul`` (division-free REDC mod NTT primes), and
   ``bit_reversal_permute`` (branchless involutive SWAR).
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from lanky.ledger import Status

pytest.importorskip("scipy")
from scipy import fft as sfft  # noqa: E402
from scipy import linalg as sla  # noqa: E402
from scipy import special  # noqa: E402

from loopty import Schedule, decided_facts, emit_code  # noqa: E402
from loopty.derive import dynamics, spectral, structured  # noqa: E402
from loopty.derive.dynamics import (  # noqa: E402
    SORTING_NETWORKS,
    bit_reversal_permute,
    counter_rng,
    montgomery_mul,
    phase_amplitude_ode,
    sobol_direction_numbers,
    sobol_gray_recurrence,
    sorting_network_branchless,
    symplectic_split,
)
from loopty.derive.spectral import (
    addition_theorem_factor,
    canonicalize_wigner3j,
    dct_bluestein_reduce,
    euler_maclaurin,
    functional_reduce,
    oscillatory_quadrature,
    poisson_ewald_split,
    regge_racah_fold,
    sl2z_fundamental_domain,
    wavelet_lifting,
)
from loopty.derive.structured import (
    DerivedKernel,
    TransformEvidence,
    cyclic_reduction,
    householder_reflect,
    iterative_refine,
    levinson_toeplitz,
    low_rank_update,
)


def _assert_valid_evidence(
    res: DerivedKernel,
    *,
    expected_name: str,
    expected_tier: str,
) -> None:
    """Check TransformEvidence schema, unpackability, and 0 REFUTED ISL facts."""
    kern, ev = res
    assert kern is res.kernel
    assert isinstance(ev, TransformEvidence)
    assert ev.name == expected_name
    assert ev.tier == expected_tier
    # each of these formulas is assumed from the literature
    assert ev.verified is False
    assert len(ev.ledger_facts) >= 1
    refuted = [
        f
        for f in ev.ledger_facts
        if getattr(getattr(f, "status", None), "value", None) == "refuted"
    ]
    assert not refuted, refuted
    checked = decided_facts(kern.term)
    assert not [f for f in checked if f.status == Status.REFUTED]


# =========================================================================
# 0. Module Registry & Evidence API Contract
# =========================================================================


def test_derive_methods_registries_complete() -> None:
    """Each Wave F module exposes a complete DERIVE_METHODS registry."""
    assert set(structured.DERIVE_METHODS) == {
        "low_rank_update",
        "levinson_toeplitz",
        "cyclic_reduction",
        "householder_reflect",
        "iterative_refine",
        "sparse_matvec",
    }
    assert set(spectral.DERIVE_METHODS) == {
        "poisson_ewald_split",
        "functional_reduce",
        "dct_bluestein_reduce",
        "wavelet_lifting",
        "euler_maclaurin",
        "oscillatory_quadrature",
        "addition_theorem_factor",
        "regge_racah_fold",
    }
    assert set(dynamics.DERIVE_METHODS) == {
        "symplectic_split",
        "phase_amplitude_ode",
        "counter_rng",
        "sobol_gray_recurrence",
        "sorting_network_branchless",
        "montgomery_mul",
        "bit_reversal_permute",
    }
    for mod in (structured, spectral, dynamics):
        for name, fn in mod.DERIVE_METHODS.items():
            assert callable(fn), f"{mod.__name__}.DERIVE_METHODS[{name!r}] not callable"


# =========================================================================
# 1. structured.py — Structured Linear Algebra & Low-Rank Updates
# =========================================================================


def test_low_rank_update_cyclic_tridiag_and_woodbury() -> None:
    rng = np.random.default_rng(101)

    # 1a. O(N) cyclic (periodic) tridiagonal Thomas via rank-1 corner split
    n = 24
    a = rng.uniform(-0.3, 0.3, n)
    b = rng.uniform(3.0, 5.0, n)
    c = rng.uniform(-0.3, 0.3, n)
    rhs = rng.standard_normal(n)
    A = np.diag(b) + np.diag(a[1:], -1) + np.diag(c[:-1], 1)
    A[n - 1, 0] = a[0]
    A[0, n - 1] = c[n - 1]

    res_cyc = low_rank_update(mode="cyclic_tridiag")
    _assert_valid_evidence(
        res_cyc, expected_name="low_rank_update", expected_tier="Exact"
    )
    x = np.zeros(n)
    res_cyc.compile()(a=a, b=b, c=c, rhs=rhs, x=x)
    assert np.max(np.abs(x - np.linalg.solve(A, rhs))) < 1e-13

    # 1b. Rank-1 Sherman-Morrison
    res_sm = low_rank_update(mode="sherman_morrison")
    _assert_valid_evidence(
        res_sm, expected_name="low_rank_update", expected_tier="Exact"
    )
    A0 = np.diag(rng.uniform(2.0, 4.0, n))
    u = rng.standard_normal(n)
    v = rng.standard_normal(n)
    y = np.linalg.solve(A0, rhs)
    z = np.linalg.solve(A0, u)
    x_sm = np.zeros(n)
    res_sm.compile()(y=y, z=z, v=v, x=x_sm)
    assert np.max(np.abs(x_sm - np.linalg.solve(A0 + np.outer(u, v), rhs))) < 1e-13

    # 1c. General rank-k Woodbury
    k = 4
    U = rng.standard_normal((n, k))
    V = rng.standard_normal((n, k))
    C = np.diag([1.5, -0.7, 2.3, 0.9])
    Z = np.linalg.solve(A0, U)
    res_w = low_rank_update(mode="woodbury")
    _assert_valid_evidence(
        res_w, expected_name="low_rank_update", expected_tier="Exact"
    )
    x_w = np.zeros(n)
    res_w.compile()(y=y, Z=Z, V=V, C_inv=np.linalg.inv(C), x=x_w)
    ref_w = np.linalg.solve(A0 + U @ C @ V.T, rhs)
    assert np.max(np.abs(x_w - ref_w)) < 1e-12


def test_low_rank_update_broyden_and_lbfgs() -> None:
    rng = np.random.default_rng(102)
    n = 8

    # Broyden rank-1 Jacobian & Sherman-Morrison inverse-Jacobian update
    B = np.eye(n) + 0.1 * rng.standard_normal((n, n))
    dx = rng.standard_normal(n)
    df = rng.standard_normal(n)
    res_b = low_rank_update(mode="broyden")
    _assert_valid_evidence(
        res_b, expected_name="low_rank_update", expected_tier="Exact"
    )
    B_out = np.zeros_like(B)
    res_b.compile()(B=B, dx=dx, df=df, B_out=B_out)
    assert np.allclose(B_out @ dx, df, atol=1e-13)

    res_bi = low_rank_update(mode="broyden_inverse")
    _assert_valid_evidence(
        res_bi, expected_name="low_rank_update", expected_tier="Exact"
    )
    H = np.linalg.inv(B)
    H_out = np.zeros_like(H)
    res_bi.compile()(H=H, dx=dx, df=df, H_out=H_out)
    assert np.allclose(H_out, np.linalg.inv(B_out), atol=1e-12)

    # L-BFGS two-loop O(mN) recursion vs explicit dense BFGS H_m
    m = 5
    P = rng.standard_normal((n, n))
    SPD = P.T @ P + np.eye(n)
    S = rng.standard_normal((m, n))
    Y = S @ SPD
    rho = np.array([1.0 / np.dot(Y[i], S[i]) for i in range(m)])
    g = rng.standard_normal(n)

    res_lb = low_rank_update(mode="lbfgs")
    _assert_valid_evidence(
        res_lb, expected_name="low_rank_update", expected_tier="Exact"
    )
    r = np.zeros(n)
    res_lb.compile()(S=S, Y=Y, rho=rho, g=g, r=r)

    H_ref = (np.dot(S[-1], Y[-1]) / np.dot(Y[-1], Y[-1])) * np.eye(n)
    for i in range(m):
        Vi = np.eye(n) - rho[i] * np.outer(S[i], Y[i])
        H_ref = Vi @ H_ref @ Vi.T + rho[i] * np.outer(S[i], S[i])
    assert np.max(np.abs(r - H_ref @ g)) < 1e-12


def test_levinson_toeplitz_and_vandermonde() -> None:
    rng = np.random.default_rng(103)
    n = 12
    b = rng.standard_normal(n)

    # Symmetric Levinson-Durbin
    r_sym = np.array([6.0] + [0.45**k for k in range(1, n)])
    T_sym = sla.toeplitz(r_sym)
    res_sym = levinson_toeplitz(mode="symmetric")
    _assert_valid_evidence(
        res_sym, expected_name="levinson_toeplitz", expected_tier="Exact"
    )
    x_sym = np.zeros(n)
    res_sym.compile()(r=r_sym, b=b, x=x_sym)
    assert np.max(np.abs(x_sym - np.linalg.solve(T_sym, b))) < 1e-12

    # General non-symmetric Toeplitz
    col = np.array([7.0, *rng.uniform(-0.3, 0.3, n - 1)])
    row = np.array([7.0, *rng.uniform(-0.3, 0.3, n - 1)])
    T_gen = sla.toeplitz(col, row)
    res_gen = levinson_toeplitz(mode="general")
    _assert_valid_evidence(
        res_gen, expected_name="levinson_toeplitz", expected_tier="Exact"
    )
    x_gen = np.zeros(n)
    res_gen.compile()(col=col, row=row, b=b, x=x_gen)
    assert np.max(np.abs(x_gen - np.linalg.solve(T_gen, b))) < 1e-12

    # Björck-Pereyra Vandermonde dual (V a = y) & primal (V^T w = q)
    nodes = np.linspace(-1.0, 1.0, 8)
    V = np.vander(nodes, increasing=True)
    y_v = rng.standard_normal(8)
    res_vd = levinson_toeplitz(mode="vandermonde", variant="dual")
    _assert_valid_evidence(
        res_vd, expected_name="levinson_toeplitz", expected_tier="Exact"
    )
    coeffs = np.zeros(8)
    res_vd.compile()(nodes=nodes, y=y_v, coeffs=coeffs)
    assert np.max(np.abs(V @ coeffs - y_v)) < 1e-12

    res_vp = levinson_toeplitz(mode="vandermonde", variant="primal")
    _assert_valid_evidence(
        res_vp, expected_name="levinson_toeplitz", expected_tier="Exact"
    )
    w = np.zeros(8)
    res_vp.compile()(nodes=nodes, q=y_v, w=w)
    assert np.max(np.abs(V.T @ w - y_v)) < 1e-12


def test_cyclic_reduction_tridiag() -> None:
    rng = np.random.default_rng(104)
    res_cr = cyclic_reduction(max_n=32)
    _assert_valid_evidence(
        res_cr, expected_name="cyclic_reduction", expected_tier="Exact"
    )
    fn_cr = res_cr.compile()
    for n in (7, 16, 25):
        a = rng.uniform(-0.4, 0.4, n)
        a[0] = 0.0
        b = rng.uniform(3.0, 5.0, n)
        c = rng.uniform(-0.4, 0.4, n)
        c[-1] = 0.0
        d = rng.standard_normal(n)
        A = np.diag(b) + np.diag(a[1:], -1) + np.diag(c[:-1], 1)
        x = np.zeros(n)
        stages = int(math.ceil(math.log2(max(2, n))))
        fn_cr(a=a, b=b, c=c, d=d, num_stages=stages, x=x)
        assert np.max(np.abs(x - np.linalg.solve(A, d))) < 1e-13


def test_householder_reflect_overflow_safe_and_compact_wy() -> None:
    rng = np.random.default_rng(105)
    res_r = householder_reflect(mode="reflector")
    _assert_valid_evidence(
        res_r, expected_name="householder_reflect", expected_tier="AccuracyRescue"
    )
    refl_fn = res_r.compile()

    # Extreme overflow (1e250) and underflow (1e-250) vectors
    for scale in (1e250, 1e-250, 1.0):
        x_ext = np.array([1.0, 2.0, -3.0, 4.0]) * scale
        v = np.zeros(4)
        beta = np.zeros(1)
        norm = np.zeros(1)
        refl_fn(x=x_ext, v=v, beta_out=beta, norm_out=norm)
        assert np.isfinite(norm[0]) and np.isfinite(beta[0])
        assert abs(norm[0] - math.sqrt(30.0) * scale) < 1e-13 * scale
        H = np.eye(4) - beta[0] * np.outer(v, v)
        Hx = H @ x_ext
        assert np.max(np.abs(Hx[1:])) < 1e-13 * scale

    # Compact WY block accumulation & BLAS-3 application
    n, k, m = 8, 3, 5
    V_mat = np.zeros((n, k))
    betas = np.zeros(k)
    H_prod = np.eye(n)
    for j in range(k):
        col = rng.standard_normal(n)
        vh = np.zeros(n)
        bh = np.zeros(1)
        nh = np.zeros(1)
        refl_fn(x=col, v=vh, beta_out=bh, norm_out=nh)
        V_mat[:, j] = vh
        betas[j] = bh[0]
        H_prod = H_prod @ (np.eye(n) - bh[0] * np.outer(vh, vh))

    W = np.zeros((n, k))
    Y = np.zeros((n, k))
    householder_reflect(mode="compact_wy").compile()(
        V=V_mat, betas=betas, W=W, Y=Y
    )
    A = rng.standard_normal((n, m))
    A_out = np.zeros((n, m))
    householder_reflect(mode="apply_wy").compile()(W=W, Y=Y, A=A, A_out=A_out)
    assert np.max(np.abs(A_out - H_prod @ A)) < 1e-13


def test_iterative_refine_mixed_precision() -> None:
    rng = np.random.default_rng(106)
    n = 12
    U, _ = np.linalg.qr(rng.standard_normal((n, n)))
    V, _ = np.linalg.qr(rng.standard_normal((n, n)))
    A = U @ np.diag(np.geomspace(1.0, 1e-5, n)) @ V.T
    x_true = rng.standard_normal(n)
    b = A @ x_true

    x_fp32 = np.linalg.solve(
        A.astype(np.float32), b.astype(np.float32)
    ).astype(np.float64)
    err32 = np.linalg.norm(x_fp32 - x_true) / np.linalg.norm(x_true)

    res_ir = iterative_refine(iterations=3)
    _assert_valid_evidence(
        res_ir, expected_name="iterative_refine", expected_tier="AccuracyRescue"
    )
    x_ref = np.zeros(n, dtype=np.float64)
    res_ir.compile()(A=A, b=b, x=x_ref)
    err_ref = np.linalg.norm(x_ref - x_true) / np.linalg.norm(x_true)

    assert err32 > 1e-5
    assert err_ref < 1e-10
    assert err_ref < err32 * 1e-6


# =========================================================================
# 2. spectral.py — Dual-Space, Functional Reductions, Spectral & Oscillatory
# =========================================================================


def test_poisson_ewald_split_theta3_sl2z_and_ewald() -> None:
    # Jacobi theta_3 modular transformation (4 terms hit FP64 everywhere!)
    res_th = poisson_ewald_split(mode="theta3_modular", num_terms=4)
    _assert_valid_evidence(
        res_th, expected_name="poisson_ewald_split", expected_tier="BoundedApprox"
    )
    assert res_th.evidence.max_error_bound is not None
    assert res_th.evidence.max_error_bound < 1e-15

    z = np.array([0.0, 0.25, 0.37, -0.15, 0.5])
    t = np.array([0.01, 0.05, 0.5, 1.0, 3.0])
    out = np.zeros_like(z)
    res_th.compile()(z=z, t=t, num_terms=4, out=out)
    ref = np.array(
        [
            1.0
            + 2.0
            * sum(
                math.exp(-math.pi * ti * n * n) * math.cos(2.0 * math.pi * n * zi)
                for n in range(1, 200)
            )
            for zi, ti in zip(z, t, strict=True)
        ]
    )
    assert np.allclose(out, ref, rtol=1e-13, atol=1e-13)

    # SL(2, Z) fundamental-domain reduction
    tau_red, mat, steps = sl2z_fundamental_domain(0.37 + 0.01j)
    assert abs(tau_red.real) <= 0.5 + 1e-12
    assert abs(tau_red) >= 1.0 - 1e-12
    assert mat[0][0] * mat[1][1] - mat[0][1] * mat[1][0] == 1
    assert steps > 0

    # 1D periodic Gaussian dual-space split
    res_1d = poisson_ewald_split(mode="ewald_1d", num_terms=5, box_length=2.0)
    _assert_valid_evidence(
        res_1d, expected_name="poisson_ewald_split", expected_tier="BoundedApprox"
    )
    r_1d = np.array([0.0, 0.3, -0.7, 1.2])
    sig_1d = np.array([0.05, 0.5, 2.0, 8.0])
    out_1d = np.zeros_like(r_1d)
    res_1d.compile()(r=r_1d, sigma=sig_1d, box_length=2.0, num_terms=5, out=out_1d)
    ref_1d = np.array(
        [
            sum(math.exp(-s * (ri + 2.0 * n) ** 2) for n in range(-120, 121))
            for ri, s in zip(r_1d, sig_1d, strict=True)
        ]
    )
    assert np.allclose(out_1d, ref_1d, rtol=1e-13)

    # 3D Coulomb Ewald: NaCl Madelung constant + alpha-invariance
    pos = np.array(
        [
            [0, 0, 0], [1, 1, 0], [1, 0, 1], [0, 1, 1],
            [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1],
        ],
        dtype=np.float64,
    )
    q = np.array([1, 1, 1, 1, -1, -1, -1, -1], dtype=np.float64)
    res_3d = poisson_ewald_split(
        mode="ewald_3d", box_length=2.0, alpha=2.2, n_cut=2, k_cut=5
    )
    _assert_valid_evidence(
        res_3d, expected_name="poisson_ewald_split", expected_tier="BoundedApprox"
    )
    fn_3d = res_3d.compile()
    phi1 = np.zeros(8)
    phi2 = np.zeros(8)
    fn_3d(pos=pos, q=q, box_length=2.0, alpha=2.2, n_cut=2, k_cut=5, phi=phi1)
    fn_3d(pos=pos, q=q, box_length=2.0, alpha=3.0, n_cut=2, k_cut=8, phi=phi2)
    madelung_nacl = 1.7475645946331822
    assert abs(-phi1[0] - madelung_nacl) < 1e-10
    assert np.max(np.abs(phi1 - phi2)) < 1e-9


def test_functional_reduce_all_rules() -> None:
    # Kummer M(a, b, z) = e^z M(b - a, b, -z) (z = -30 without cancellation!)
    z_k = np.array([-30.0, -10.0, -1.0, 0.5, 5.0])
    out_k = np.zeros_like(z_k)
    res_k = functional_reduce(rule="kummer_first")
    _assert_valid_evidence(
        res_k, expected_name="functional_reduce", expected_tier="AccuracyRescue"
    )
    res_k.compile()(a=1.5, b=4.0, z=z_k, max_terms=120, out=out_k)
    assert np.allclose(out_k, special.hyp1f1(1.5, 4.0, z_k), rtol=1e-12)

    # 2F1 Pfaff, Euler, and full Möbius reductions
    z_p = np.array([-0.8, -0.3, 0.2, 0.45])
    out_p = np.zeros_like(z_p)
    functional_reduce(rule="hypergeom_pfaff").compile()(
        a=0.4, b=0.7, c=1.8, z=z_p, max_terms=80, out=out_p
    )
    assert np.allclose(out_p, special.hyp2f1(0.4, 0.7, 1.8, z_p), rtol=1e-12)

    z_eu = np.array([-0.4, 0.0, 0.25, 0.45])
    out_eu = np.zeros_like(z_eu)
    functional_reduce(rule="hypergeom_euler").compile()(
        a=0.4, b=0.7, c=1.8, z=z_eu, max_terms=80, out=out_eu
    )
    assert np.allclose(out_eu, special.hyp2f1(0.4, 0.7, 1.8, z_eu), rtol=1e-12)

    z_m = np.array([-3.0, -0.8, 0.25, 0.75, 0.92])
    out_m = np.zeros_like(z_m)
    functional_reduce(rule="hypergeom_mobius").compile()(
        a=0.4, b=0.7, c=1.8, z=z_m, max_terms=80, out=out_m
    )
    assert np.allclose(out_m, special.hyp2f1(0.4, 0.7, 1.8, z_m), rtol=1e-12)

    # Gamma reflection & Legendre duplication
    z_g = np.array([-2.3, -0.4, 0.25, 1.5, 4.2])
    out_g = np.zeros_like(z_g)
    functional_reduce(rule="gamma_reflection").compile()(z=z_g, out=out_g)
    assert np.allclose(out_g, special.gamma(z_g), rtol=1e-13)

    z_gd = np.array([0.3, 0.7, 1.4, 2.6])
    out_gd = np.zeros_like(z_gd)
    functional_reduce(rule="gamma_duplication").compile()(z=z_gd, out=out_gd)
    assert np.allclose(out_gd, special.gamma(2.0 * z_gd), rtol=1e-13)

    # exponential_scale_factor: erfcx & bessel_i0e at x = 1000 (where exp overflows!)
    x_e = np.array([0.5, 3.0, 10.0, 100.0, 1000.0])
    out_e = np.zeros_like(x_e)
    functional_reduce(rule="exponential_scale_factor", func="erfcx").compile()(
        x=x_e, out=out_e
    )
    assert np.allclose(out_e, special.erfcx(x_e), rtol=1e-13)

    out_i0 = np.zeros_like(x_e)
    functional_reduce(
        rule="exponential_scale_factor", func="bessel_i0e"
    ).compile()(x=x_e, out=out_i0, series_terms=32)
    assert np.allclose(out_i0, special.i0e(x_e), rtol=1e-13)


def test_dct_dst_and_bluestein_prime_n() -> None:
    rng = np.random.default_rng(201)
    x16 = rng.standard_normal(16)

    res_dct = dct_bluestein_reduce(mode="dct2", n=16)
    _assert_valid_evidence(
        res_dct, expected_name="dct_bluestein_reduce", expected_tier="Exact"
    )
    out_dct = np.zeros(16)
    res_dct.compile()(x=x16, log2_n=4, out=out_dct)
    assert np.max(np.abs(out_dct - sfft.dct(x16, type=2))) < 1e-13
    # The same kernel on one value: the halves of the reordering share a cell.
    for mode, reference in (("dct2", sfft.dct), ("dst2", sfft.dst)):
        one = np.zeros(1)
        dct_bluestein_reduce(mode=mode, n=16).compile()(
            x=np.array([0.7]), log2_n=0, out=one
        )
        assert abs(one[0] - reference(np.array([0.7]), type=2)[0]) < 1e-15

    res_dst = dct_bluestein_reduce(mode="dst2", n=16)
    _assert_valid_evidence(
        res_dst, expected_name="dct_bluestein_reduce", expected_tier="Exact"
    )
    out_dst = np.zeros(16)
    res_dst.compile()(x=x16, log2_n=4, out=out_dst)
    assert np.max(np.abs(out_dst - sfft.dst(x16, type=2))) < 1e-13

    # Bluestein Chirp-z on prime lengths N = 17, 29, 37
    res_b = dct_bluestein_reduce(mode="bluestein", n=17)
    _assert_valid_evidence(
        res_b, expected_name="dct_bluestein_reduce", expected_tier="Exact"
    )
    run_blue = res_b.auxiliary["compile_bluestein"]()
    for p_n in (17, 29, 37):
        xr = rng.standard_normal(p_n)
        xi = rng.standard_normal(p_n)
        or_, oi_ = run_blue(xr, xi)
        assert np.max(np.abs((or_ + 1j * oi_) - np.fft.fft(xr + 1j * xi))) < 1e-12


def test_wavelet_lifting_all_families_roundtrip() -> None:
    rng = np.random.default_rng(202)
    x = rng.standard_normal(16)

    for fam in ("haar", "cdf53", "db2", "cdf97"):
        res = wavelet_lifting(family=fam, integer=False)
        _assert_valid_evidence(
            res, expected_name="wavelet_lifting", expected_tier="Exact"
        )
        s = np.zeros(8)
        d = np.zeros(8)
        x_rec = np.zeros(16)
        res.compile()(x=x, s=s, d=d)
        Schedule(res.auxiliary["inverse_kernel"]).compiled()(s=s, d=d, x=x_rec)
        assert np.max(np.abs(x_rec - x)) < 1e-13

    # Integer-reversible CDF 5/3: 0-bit exact round-trip!
    res_int = wavelet_lifting(family="cdf53", integer=True)
    _assert_valid_evidence(
        res_int, expected_name="wavelet_lifting", expected_tier="Exact"
    )
    xi = rng.integers(-10_000, 10_000, size=16, dtype=np.int64)
    si = np.zeros(8, dtype=np.int64)
    di = np.zeros(8, dtype=np.int64)
    xir = np.zeros(16, dtype=np.int64)
    res_int.compile()(x=xi, s=si, d=di)
    Schedule(res_int.auxiliary["inverse_kernel"]).compiled()(s=si, d=di, x=xir)
    assert np.array_equal(xi, xir)


def test_euler_maclaurin_zeta_harmonic_and_boole() -> None:
    s_arr = np.array([2.0, 3.0, 4.0])
    a_arr = np.ones(3)
    ref_z = np.array(
        [math.pi**2 / 6.0, float(special.zeta(3.0, 1.0)), math.pi**4 / 90.0]
    )

    em = euler_maclaurin(mode="zeta", cutoff=16, order=6)
    _assert_valid_evidence(
        em, expected_name="euler_maclaurin", expected_tier="BoundedApprox"
    )
    assert em.evidence.max_error_bound is not None
    assert em.evidence.max_error_bound < 1e-12
    out_z = np.zeros(3)
    em.compile()(
        s=s_arr, a=a_arr, coeffs=em.auxiliary["coeffs"], cutoff=16, out=out_z
    )
    assert np.max(np.abs(out_z - ref_z)) < 1e-13

    # Harmonic H_n
    hm = euler_maclaurin(mode="harmonic", order=6, n_min=20.0)
    _assert_valid_evidence(
        hm, expected_name="euler_maclaurin", expected_tier="BoundedApprox"
    )
    n_vals = np.array([20.0, 50.0, 100.0])
    out_h = np.zeros(3)
    hm.compile()(n_vals=n_vals, coeffs=hm.auxiliary["coeffs"], out=out_h)
    ref_h = np.array([sum(1.0 / k for k in range(1, int(nv) + 1)) for nv in n_vals])
    assert np.max(np.abs(out_h - ref_h)) < 1e-13

    # Alternating Boole-Euler for Dirichlet eta(s) = (1 - 2^{1-s}) zeta(s)
    boole = euler_maclaurin(mode="boole_alternating", cutoff=16, order=6)
    _assert_valid_evidence(
        boole, expected_name="euler_maclaurin", expected_tier="BoundedApprox"
    )
    out_b = np.zeros(3)
    boole.compile()(
        s=s_arr, a=a_arr, coeffs=boole.auxiliary["coeffs"], even_cutoff=16, out=out_b
    )
    ref_eta = (1.0 - 2.0 ** (1.0 - s_arr)) * ref_z
    assert np.max(np.abs(out_b - ref_eta)) < 1e-13


def test_oscillatory_quadrature_filon_and_levin_high_omega() -> None:
    a, b = 0.0, 1.0

    # Filon-Clenshaw-Curtis at omega = 5, 100, 1000, 10000 with O(1)=16 nodes
    res_fcc = oscillatory_quadrature(method="filon_cc", num_nodes=16)
    _assert_valid_evidence(
        res_fcc, expected_name="oscillatory_quadrature", expected_tier="BoundedApprox"
    )
    fn_fcc = res_fcc.compile()
    t_ref = res_fcc.auxiliary["nodes_ref"]
    x_nodes = 0.5 * (a + b) + 0.5 * (b - a) * t_ref
    f_re = np.exp(x_nodes)
    f_im = np.zeros_like(f_re)
    for omega in (5.0, 100.0, 1000.0, 10000.0):
        or_ = np.zeros(1)
        oi_ = np.zeros(1)
        fn_fcc(f_re=f_re, f_im=f_im, a=a, b=b, omega=omega, out_re=or_, out_im=oi_)
        exact = (np.exp(1.0 + 1j * omega) - 1.0) / (1.0 + 1j * omega)
        assert abs((or_[0] + 1j * oi_[0]) - exact) < 1e-12

    # Levin collocation with nonlinear phase g(x) = x + 0.3 x^2 at omega=100..10000
    res_lev = oscillatory_quadrature(method="levin", num_nodes=16)
    _assert_valid_evidence(
        res_lev, expected_name="oscillatory_quadrature", expected_tier="BoundedApprox"
    )
    fn_lev = res_lev.compile()
    D_ref = res_lev.auxiliary["diff_matrix"]
    g_vals = x_nodes + 0.3 * x_nodes**2
    gp_vals = 1.0 + 0.6 * x_nodes
    p_x = np.cos(x_nodes)
    pp_x = -np.sin(x_nodes)
    for omega in (100.0, 1000.0, 10000.0):
        or_ = np.zeros(1)
        oi_ = np.zeros(1)
        fn_lev(
            D_ref=D_ref,
            f_re=pp_x,
            f_im=omega * gp_vals * p_x,
            g_vals=g_vals,
            gp_vals=gp_vals,
            a=a,
            b=b,
            omega=omega,
            out_re=or_,
            out_im=oi_,
        )
        exact = np.cos(1.0) * np.exp(1j * omega * 1.3) - np.cos(0.0)
        assert abs((or_[0] + 1j * oi_[0]) - exact) < 1e-10


def test_addition_theorem_factor_3d_legendre_and_2d_graf() -> None:
    rng = np.random.default_rng(203)

    # 3D Legendre / spherical-harmonic O(N^2) -> O(p^2 N)
    src3 = rng.uniform(-0.3, 0.3, (25, 3))
    q3 = rng.standard_normal(25)
    tgt3 = rng.uniform(1.5, 2.5, (20, 3)) * rng.choice([-1.0, 1.0], (20, 3))
    phi3 = np.zeros(20)
    res3 = addition_theorem_factor(
        theorem="legendre_3d", order=12, separation_ratio=0.4
    )
    _assert_valid_evidence(
        res3, expected_name="addition_theorem_factor", expected_tier="BoundedApprox"
    )
    res3.compile()(
        src=src3, q=q3, tgt=tgt3, norm_table=res3.auxiliary["norm_table"], phi=phi3
    )
    diff3 = tgt3[:, None, :] - src3[None, :, :]
    ref3 = np.sum(q3[None, :] / np.linalg.norm(diff3, axis=2), axis=1)
    assert np.max(np.abs(phi3 - ref3) / np.abs(ref3)) < 1e-10

    # 2D Graf/Bessel addition theorem O(N^2) -> O(p N)
    src2 = rng.uniform(-0.5, 0.5, (20, 2))
    q2 = rng.standard_normal(20)
    tgt2 = rng.uniform(-0.8, 0.8, (15, 2))
    phi2 = np.zeros(15)
    res2 = addition_theorem_factor(theorem="graf_2d", order=14, max_kr=3.0)
    _assert_valid_evidence(
        res2, expected_name="addition_theorem_factor", expected_tier="BoundedApprox"
    )
    res2.compile()(
        src=src2,
        q=q2,
        tgt=tgt2,
        wavenumber=2.0,
        p_dim=res2.auxiliary["p_dim"],
        m_start=res2.auxiliary["m_start"],
        phi=phi2,
    )
    diff2 = tgt2[:, None, :] - src2[None, :, :]
    ref2 = np.sum(
        q2[None, :] * special.j0(2.0 * np.linalg.norm(diff2, axis=2)), axis=1
    )
    assert np.max(np.abs(phi2 - ref2)) < 1e-12


def test_regge_racah_fold_wigner3j() -> None:
    # 72 Regge symmetries: odd permutation with odd J=9 flips phase sign
    c1, s1 = canonicalize_wigner3j(2, 3, 4, 1, -2, 1)
    c2, s2 = canonicalize_wigner3j(3, 2, 4, -2, 1, 1)
    assert c1 == c2 and s1 == -s2
    # Forbidden m1 + m2 + m3 != 0 gives phase 0
    _, s_bad = canonicalize_wigner3j(2, 3, 4, 1, 1, 1)
    assert s_bad == 0

    # Schulten-Gordon midpoint-matched recurrence vs exact Racah sum
    res_w = regge_racah_fold()
    _assert_valid_evidence(
        res_w, expected_name="regge_racah_fold", expected_tier="AccuracyRescue"
    )
    def exact_w3j(j1: int, j2: int, j3: int, m1: int, m2: int, m3: int) -> float:
        tri = math.sqrt(
            math.factorial(j1 + j2 - j3)
            * math.factorial(j1 - j2 + j3)
            * math.factorial(-j1 + j2 + j3)
            / math.factorial(j1 + j2 + j3 + 1)
        )
        pref = (
            ((-1) ** (j1 - j2 - m3))
            * tri
            * math.sqrt(
                math.factorial(j1 + m1)
                * math.factorial(j1 - m1)
                * math.factorial(j2 + m2)
                * math.factorial(j2 - m2)
                * math.factorial(j3 + m3)
                * math.factorial(j3 - m3)
            )
        )
        t_lo = max(0, j2 - j3 - m1, j1 - j3 + m2)
        t_hi = min(j1 + j2 - j3, j1 - m1, j2 + m2)
        total = 0.0
        for t in range(t_lo, t_hi + 1):
            total += ((-1) ** t) / (
                math.factorial(t)
                * math.factorial(j3 - j2 + t + m1)
                * math.factorial(j3 - j1 + t - m2)
                * math.factorial(j1 + j2 - j3 - t)
                * math.factorial(j1 - t - m1)
                * math.factorial(j2 - t + m2)
            )
        return pref * total

    # Every case with j2, j3 <= 4. It has the ones whose middle value is zero
    # by parity, and the ones whose range starts at j1 = 0.
    run = res_w.compile()
    for j2, j3 in itertools.product(range(5), repeat=2):
        for m2 in range(-j2, j2 + 1):
            for m3 in range(-j3, j3 + 1):
                m1 = -(m2 + m3)
                j_min = max(abs(j2 - j3), abs(m1))
                js = range(j_min, j2 + j3 + 1)
                w3j = np.zeros(len(js))
                run(j2=j2, j3=j3, m2=m2, m3=m3, j_min=j_min, out=w3j)
                ref = np.array([exact_w3j(j1, j2, j3, m1, m2, m3) for j1 in js])
                assert np.max(np.abs(w3j - ref)) < 1e-13, (j2, j3, m2, m3)
                # Orthogonality sum_{j1} (2*j1 + 1) * W3j^2 == 1
                weights = 2 * np.array(js) + 1
                assert abs(float(np.sum(weights * w3j**2)) - 1.0) < 1e-13


# =========================================================================
# 3. dynamics.py — Symplectic Integrators, Phase-Amplitude, Parallel QMC & Bits
# =========================================================================


@pytest.mark.parametrize("system", ["harmonic", "kepler"])
@pytest.mark.parametrize("scheme", ["verlet", "strang", "yoshida4"])
def test_symplectic_split_takes_exactly_n_steps(scheme: str, system: str) -> None:
    """No steps give the start values back, and n steps are n times one step."""
    knl = symplectic_split(scheme=scheme, system=system).kernel
    run = Schedule(knl, target="c").compiled()
    shape = (3, 2) if system == "kepler" else (3,)
    rng = np.random.default_rng(791)
    q0, p0 = 1.0 + rng.random(shape), rng.random(shape)
    force = {"mu" if system == "kepler" else "omega2": 2.5}

    def state(q: np.ndarray, p: np.ndarray, n_steps: int) -> list[np.ndarray]:
        out = [np.full(shape, np.nan), np.full(shape, np.nan)]
        run(q0=q, p0=p, dt=0.1, n_steps=n_steps, q_out=out[0], p_out=out[1], **force)
        return out

    np.testing.assert_array_equal(state(q0, p0, 0), [q0, p0])
    one_by_one = [q0, p0]
    for n_steps in range(1, 5):
        one_by_one = state(*one_by_one, 1)
        np.testing.assert_allclose(state(q0, p0, n_steps), one_by_one, rtol=1e-13)


def test_symplectic_split_verlet_yoshida4_and_adi() -> None:
    # 10,000 Kepler orbits with Yoshida 4th-order: zero secular energy drift!
    ecc = 0.5
    q0 = np.array([[1.0 - ecc, 0.0]])
    p0 = np.array([[0.0, math.sqrt((1.0 + ecc) / (1.0 - ecc))]])
    E0 = float(0.5 * np.sum(p0**2) - 1.0 / np.linalg.norm(q0))
    dt = (2.0 * math.pi) / 100.0

    res_y4 = symplectic_split(scheme="yoshida4", system="kepler", dt_ref=dt)
    _assert_valid_evidence(
        res_y4, expected_name="symplectic_split", expected_tier="BoundedApprox"
    )
    fn_y4 = res_y4.compile()
    qo = np.zeros_like(q0)
    po = np.zeros_like(p0)
    fn_y4(q0=q0, p0=p0, mu=1.0, dt=dt, n_steps=100_000, q_out=qo, p_out=po)
    E_1k = float(0.5 * np.sum(po**2) - 1.0 / np.linalg.norm(qo))
    fn_y4(q0=q0, p0=p0, mu=1.0, dt=dt, n_steps=1_000_000, q_out=qo, p_out=po)
    E_10k = float(0.5 * np.sum(po**2) - 1.0 / np.linalg.norm(qo))
    # Bounded shadow Hamiltonian with zero secular growth over 10,000 orbits
    assert abs(E_1k - E0) < 2e-4
    assert abs(E_10k - E0) < 2e-4

    # Velocity Verlet / Strang FSAL
    res_v = symplectic_split(scheme="verlet", system="kepler", dt_ref=dt)
    _assert_valid_evidence(
        res_v, expected_name="symplectic_split", expected_tier="BoundedApprox"
    )
    assert res_v.auxiliary["fsal_fused"] is True
    res_v.compile()(q0=q0, p0=p0, mu=1.0, dt=dt, n_steps=10_000, q_out=qo, p_out=po)
    Ev = float(0.5 * np.sum(po**2) - 1.0 / np.linalg.norm(qo))
    assert abs(Ev - E0) < 1e-2

    # ADI Peaceman-Rachford 2D diffusion at unconditionally stable large CFL r > 5
    nx = 33
    xs = np.linspace(0.0, 1.0, nx)
    dx = xs[1] - xs[0]
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    u0 = np.sin(math.pi * X) * np.sin(math.pi * Y)
    dt_adi = 0.005
    r_adi = dt_adi / (dx * dx)  # ~5.12 >> 0.5
    u_out = np.zeros_like(u0)
    res_adi = symplectic_split(scheme="adi_peaceman_rachford", dt_ref=dt_adi)
    _assert_valid_evidence(
        res_adi, expected_name="symplectic_split", expected_tier="BoundedApprox"
    )
    res_adi.compile()(u_in=u0, rx=r_adi, ry=r_adi, n_steps=20, u_out=u_out)
    u_exact = u0 * math.exp(-2.0 * math.pi**2 * (20 * dt_adi))
    assert np.max(np.abs(u_out - u_exact)) < 1e-3


def test_phase_amplitude_ode_o1_steps_independent_of_omega() -> None:
    res_pa = phase_amplitude_ode(potential="airy", n_steps_ref=16)
    _assert_valid_evidence(
        res_pa, expected_name="phase_amplitude_ode", expected_tier="BoundedApprox"
    )
    fn_pa = res_pa.compile()

    # Constant frequency q(x) = omega^2: exact to 0 ulp in ONE step at omega=10000!
    Mo, tho, yco, yso = (np.zeros(1) for _ in range(4))
    fn_pa(
        a=0.0, b=1.0, omega=10000.0, is_airy=0, n_steps=1,
        M_out=Mo, theta_out=tho, y_cos_out=yco, y_sin_out=yso,
    )
    assert abs(tho[0] - 10000.0) < 1e-11
    assert abs(Mo[0] - 0.01) < 1e-15

    # Airy ODE y'' + omega^2 x y = 0 on [1, 2] at omega = 1000 in only 16 steps!
    omega_a = 1000.0
    fn_pa(
        a=1.0, b=2.0, omega=omega_a, is_airy=1, n_steps=16,
        M_out=Mo, theta_out=tho, y_cos_out=yco, y_sin_out=yso,
    )
    ai_b, _, bi_b, _ = special.airy(-(omega_a ** (2.0 / 3.0)) * 2.0)
    M_b_exact = math.sqrt(math.pi * (ai_b**2 + bi_b**2)) / (omega_a ** (1.0 / 3.0))
    assert abs(Mo[0] - M_b_exact) / M_b_exact < 1e-13


def test_counter_rng_stateless_and_parallel_for() -> None:
    # SplitMix64: bit-identical across serial & parallel schedules
    res_sm = counter_rng(algorithm="splitmix64")
    _assert_valid_evidence(
        res_sm, expected_name="counter_rng", expected_tier="Exact"
    )
    raw_ser = np.zeros(2048, dtype=np.uint64)
    u_ser = np.zeros(2048)
    res_sm.compile()(
        seed=np.uint64(42), counter_base=np.uint64(0),
        raw_out=raw_ser, uniform_out=u_ser,
    )
    assert np.all((u_ser >= 0.0) & (u_ser < 1.0))
    assert abs(float(np.mean(u_ser)) - 0.5) < 0.03

    # Verify parallel schedules succeed (zero loop-carried dependence!):
    # 1) GPU/device parallel_for (OpenCL target, 0 REFUTED ISL facts)
    sched_gpu_par = res_sm.schedule(target="opencl").parallel_for(res_sm.kernel.i)
    assert not [f for f in sched_gpu_par.facts() if f.status == Status.REFUTED]
    # 2) Host CPU parallel/vectorized execution matches serial bit-for-bit
    sched_cpu_vec = res_sm.schedule().split(res_sm.kernel.i, 8)
    raw_par = np.zeros(2048, dtype=np.uint64)
    u_par = np.zeros(2048)
    sched_cpu_vec.compiled()(
        seed=np.uint64(42), counter_base=np.uint64(0),
        raw_out=raw_par, uniform_out=u_par,
    )
    assert np.array_equal(raw_ser, raw_par)

    # Philox-2x32-10
    res_ph = counter_rng(algorithm="philox2x32")
    _assert_valid_evidence(
        res_ph, expected_name="counter_rng", expected_tier="Exact"
    )
    o0 = np.zeros(2048, dtype=np.uint32)
    o1 = np.zeros(2048, dtype=np.uint32)
    uph = np.zeros(2048)
    res_ph.compile()(
        key_in=np.uint32(13), counter_hi=np.uint32(0), counter_base=np.uint32(0),
        out0=o0, out1=o1, uniform_out=uph, n_rounds=10,
    )
    assert np.all((uph >= 0.0) & (uph < 1.0))
    assert abs(float(np.mean(uph)) - 0.5) < 0.03


def test_sobol_gray_recurrence_bit_exact() -> None:
    res_sob = sobol_gray_recurrence(dim=4)
    _assert_valid_evidence(
        res_sob, expected_name="sobol_gray_recurrence", expected_tier="Exact"
    )
    dir_nums = res_sob.auxiliary["direction_numbers"]
    raw_s = np.zeros((256, 4), dtype=np.uint32)
    pts_s = np.zeros((256, 4))
    res_sob.compile()(dir_nums=dir_nums, raw_out=raw_s, points_out=pts_s)

    for n_i in range(256):
        g = (n_i + 1) ^ ((n_i + 1) >> 1)
        for d_i in range(4):
            expected = np.uint32(0)
            for b_i in range(32):
                if (g >> b_i) & 1:
                    expected ^= dir_nums[d_i, b_i]
            assert raw_s[n_i, d_i] == expected
    # QMC low-discrepancy integration test on [0, 1]^4: int prod(2*x_d) = 1.0
    qmc_est = float(np.mean(np.prod(2.0 * pts_s, axis=1)))
    assert abs(qmc_est - 1.0) < 0.03


def test_sobol_direction_numbers_are_the_published_ones() -> None:
    """Joe and Kuo's table, as scipy has it, in all eight dimensions (#792)."""
    table = sobol_direction_numbers(8)
    first = ((1,), (1, 3), (1, 3, 1), (1, 1, 1), (1, 1, 3, 3), (1, 3, 5, 13),
             (1, 1, 5, 5, 17))
    for row, numbers in zip(table[1:], first, strict=True):
        assert [int(row[k]) >> (31 - k) for k in range(len(numbers))] == list(numbers)

    sobol = sobol_gray_recurrence(dim=8)
    raw, points = np.zeros((255, 8), np.uint32), np.zeros((255, 8))
    sobol.compile()(dir_nums=table, raw_out=raw, points_out=points)
    qmc = pytest.importorskip("scipy.stats").qmc
    published = qmc.Sobol(8, scramble=False, bits=32).random(256)
    np.testing.assert_array_equal(points, published[1:])  # the kernel skips the origin


def test_sorting_network_branchless_zero_one_principle_and_c() -> None:
    # Exhaustive Zero-One Principle proof over all 2^N binary vectors for N in {2..16}
    for n_w, pairs in SORTING_NETWORKS.items():
        idx = np.arange(1 << n_w, dtype=np.uint32)
        bits = (
            (idx[:, None] >> np.arange(n_w, dtype=np.uint32)[None, :]) & 1
        ).astype(np.int8)
        for a, b in pairs:
            lo = np.minimum(bits[:, a], bits[:, b])
            hi = np.maximum(bits[:, a], bits[:, b])
            bits[:, a] = lo
            bits[:, b] = hi
        assert np.all(bits[:, :-1] <= bits[:, 1:])

    res_sn = sorting_network_branchless(n=16)
    _assert_valid_evidence(
        res_sn, expected_name="sorting_network_branchless", expected_tier="Exact"
    )
    # Zero conditional branches in emitted C!
    c_code = emit_code(res_sn.schedule())
    assert "if (" not in c_code

    fn_sn = res_sn.compile()
    rng = np.random.default_rng(301)
    for n_w in (2, 3, 4, 5, 6, 8, 16):
        r_n = sorting_network_branchless(n=n_w)
        x_in = rng.standard_normal((32, n_w))
        y_out = np.zeros_like(x_in)
        fn_sn(
            x=x_in,
            pair_a=r_n.auxiliary["pair_a"],
            pair_b=r_n.auxiliary["pair_b"],
            y=y_out,
        )
        assert np.array_equal(y_out, np.sort(x_in, axis=1))


def test_montgomery_mul_division_free_exact() -> None:
    moduli = (998244353, 1000000007, 2013265921)
    res0 = montgomery_mul(modulus=moduli[0])
    _assert_valid_evidence(
        res0, expected_name="montgomery_mul", expected_tier="Exact"
    )
    c_code = emit_code(res0.schedule())
    assert " / " not in c_code and " % " not in c_code

    to_m = Schedule(res0.auxiliary["to_domain_kernel"]).compiled()
    mul_m = res0.compile()
    from_m = Schedule(res0.auxiliary["from_domain_kernel"]).compiled()

    for modulus in moduli:
        rng = np.random.default_rng(302 + modulus % 17)
        res_m = res0 if modulus == moduli[0] else montgomery_mul(modulus=modulus)
        M_u = res_m.auxiliary["modulus"]
        mp_u = res_m.auxiliary["m_prime"]
        r2_u = res_m.auxiliary["r2_mod_m"]

        a_u = rng.integers(0, modulus, size=64, dtype=np.uint32)
        b_u = rng.integers(0, modulus, size=64, dtype=np.uint32)
        am = np.zeros(64, dtype=np.uint32)
        bm = np.zeros(64, dtype=np.uint32)
        cm = np.zeros(64, dtype=np.uint32)
        c_out = np.zeros(64, dtype=np.uint32)
        to_m(x=a_u, modulus=M_u, m_prime=mp_u, r2_mod_m=r2_u, x_mont=am)
        to_m(x=b_u, modulus=M_u, m_prime=mp_u, r2_mod_m=r2_u, x_mont=bm)
        mul_m(a_mont=am, b_mont=bm, modulus=M_u, m_prime=mp_u, out_mont=cm)
        from_m(x_mont=cm, modulus=M_u, m_prime=mp_u, x_out=c_out)
        expected = (
            a_u.astype(np.uint64) * b_u.astype(np.uint64) % np.uint64(modulus)
        ).astype(np.uint32)
        assert np.array_equal(c_out, expected)


def test_bit_reversal_permute_involutive_and_exact() -> None:
    res_br = bit_reversal_permute(n=32)
    _assert_valid_evidence(
        res_br, expected_name="bit_reversal_permute", expected_tier="Exact"
    )
    fn_br = res_br.compile()
    x = np.arange(32, dtype=np.float64)
    y = np.zeros(32)
    z = np.zeros(32)
    fn_br(x=x, log2_n=5, y=y)
    fn_br(x=y, log2_n=5, y=z)
    assert np.array_equal(z, x)
    # 5-bit bit-reversals: 1 (00001) -> 16 (10000), 3 (00011) -> 24 (11000)
    assert y[1] == 16.0 and y[3] == 24.0
