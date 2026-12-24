# ruff: noqa: F821
"""Comprehensive verification suite for Wave E ``loopty.derive.predicates``.

Tests all 8 Wave E mathematical & numerical primitives:
1. ``shewchuk_predicate`` (orient2d, orient3d, incircle, insphere, det2, det3)
2. ``christoffel_darboux`` (Legendre, Chebyshev T/U, Hermite, Laguerre, Jacobi, custom)
3. ``log_semiring`` (logsumexp, max_plus, min_plus; T=2000 HMM Forward-Backward/Viterbi)
4. ``barycentric_interp`` (Chebyshev 1st/2nd, Gauss-Legendre, Floater-Hormann, Runge)
5. ``qr_least_squares`` (Householder QR, Läuchli/Hilbert conditioning rescue, Tikhonov)
6. ``golub_welsch`` (Legendre, Chebyshev, Hermite, Laguerre, Jacobi vs NumPy/exact)
7. ``singularity_subtract`` (ln|x-y|, |x-y|^-1/2, |x-y|^-alpha, custom)
8. ``branchless_bsearch`` (power-of-2 & non-power-of-2, right/left, SIMD branchless C)

Every compiled Native-C kernel is verified to have 0 REFUTED ISL obligations.
"""

from __future__ import annotations

import ast
import math
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from lanky.induction import Case
from lanky.ledger import Status
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, decided_facts, kernel, reduce_sum, waive
from loopty.backends.executor import emit_code
from loopty.derive import predicates as P
from loopty.verify.decided import basis_of

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sign(val: float) -> int:
    if val > 0.0:
        return 1
    if val < 0.0:
        return -1
    return 0


def _assert_zero_refuted(derived: P.DerivedKernel) -> None:
    # what these compute is from the literature: assumed, and not refuted
    assert derived.evidence.verified is False
    assert derived.evidence.refuted_count == 0
    isl_facts = decided_facts(derived.kernel.term)
    refuted = [f for f in isl_facts if f.status is Status.REFUTED]
    assert refuted == [], f"Found REFUTED ISL facts: {refuted}"


# ---------------------------------------------------------------------------
# 0. Registry, Evidence Metadata & AST Guardrail
# ---------------------------------------------------------------------------


def test_derive_methods_registry_and_evidence_schema() -> None:
    expected = {
        "shewchuk_predicate",
        "christoffel_darboux",
        "log_semiring",
        "barycentric_interp",
        "qr_least_squares",
        "golub_welsch",
        "singularity_subtract",
        "branchless_bsearch",
    }
    assert set(P.DERIVE_METHODS.keys()) == expected
    for name, fn in P.DERIVE_METHODS.items():
        assert callable(fn), name
        res = fn()
        assert isinstance(res, P.DerivedKernel)
        ev = res.evidence
        assert isinstance(ev, P.TransformEvidence)
        assert ev.name == name
        assert isinstance(ev.tier, str) and len(ev.tier) > 0
        assert ev.verified is False
        assert ev.refuted_count == 0
        assert len(ev.ledger_facts) >= 1


def test_predicates_obeys_isl_bridge_ast_guardrail() -> None:
    src_path = Path(P.__file__)
    tree = ast.parse(src_path.read_bytes(), filename=str(src_path))
    forbidden_modules = {"loopy.symbolic", "loopy.isl_helpers"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert (node.module or "") not in forbidden_modules
        elif isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name not in forbidden_modules


# ---------------------------------------------------------------------------
# 1. shewchuk_predicate (NR Ch. 21, Tier: AccuracyRescue)
# ---------------------------------------------------------------------------


def test_eft_building_blocks_exact_vs_fraction() -> None:
    rng = np.random.default_rng(123)
    vals = rng.uniform(-1e6, 1e6, size=100)
    for i in range(0, 100, 2):
        a, b = float(vals[i]), float(vals[i + 1])
        s, es = P.two_sum(a, b)
        assert Fraction(s) + Fraction(es) == Fraction(a) + Fraction(b)
        d, ed = P.two_diff(a, b)
        assert Fraction(d) + Fraction(ed) == Fraction(a) - Fraction(b)
        p, ep = P.two_prod(a, b)
        assert Fraction(p) + Fraction(ep) == Fraction(a) * Fraction(b)

    # Expansion sum & scale_expansion exactness
    e = [1e-16, 1.0, 1e16]
    f = [-1e16, -1.0, 2e-16]
    total = P.expansion_sum(e, f)
    assert sum(Fraction(v) for v in total) == (
        sum(Fraction(v) for v in e) + sum(Fraction(v) for v in f)
    )
    assert P.expansion_sign(total) == 1

    scaled = P.scale_expansion([1e-16, 1.0], 3.141592653589793)
    assert sum(Fraction(v) for v in scaled) == (
        (Fraction(1e-16) + Fraction(1.0)) * Fraction(3.141592653589793)
    )


def test_shewchuk_orient2d_adversarial_collinear_vs_fraction() -> None:
    derived = P.shewchuk_predicate("orient2d")
    _assert_zero_refuted(derived)
    assert derived.evidence.tier == P.SoundnessTier.ACCURACY_RESCUE.value
    compiled = derived.compile()

    rng = np.random.default_rng(2025)
    n = 200
    ax = np.empty(n)
    ay = np.empty(n)
    bx = np.empty(n)
    by = np.empty(n)
    cx = np.empty(n)
    cy = np.empty(n)

    for k in range(n):
        if k < 40:
            # Exact collinear points with huge translation
            t1, t2 = float(k + 1), float(2 * k + 3)
            cx[k], cy[k] = 1e6 + 0.5, -1e6 + 0.25
            ax[k], ay[k] = cx[k] + t1 * 0.5, cy[k] + t1 * 0.25
            bx[k], by[k] = cx[k] + t2 * 0.5, cy[k] + t2 * 0.25
        elif k < 140:
            # Classic Shewchuk killer triples with |det| ~ 2^-104 (~5e-32):
            # (1 + s*2^-52)*(1 - s*2^-52) - 1*1 = -s^2 * 2^-104, which rounds to
            # exact 0.0 in naive FP64 while Stage-2 EFT recovers the exact sign!
            u = float((k % 7) + 1) * np.finfo(np.float64).eps
            cx[k], cy[k] = 0.0, 0.0
            if k % 2 == 0:
                ax[k], ay[k] = 1.0 + u, 1.0
                bx[k], by[k] = 1.0, 1.0 - u
            else:
                ax[k], ay[k] = 1.0, 1.0 - u
                bx[k], by[k] = 1.0 + u, 1.0
        else:
            # General non-degenerate points (Stage 1 fast filter)
            ax[k], ay[k] = rng.uniform(-100.0, 100.0, size=2)
            bx[k], by[k] = rng.uniform(-100.0, 100.0, size=2)
            cx[k], cy[k] = rng.uniform(-100.0, 100.0, size=2)

    out = np.full(n, np.nan)
    compiled(ax=ax, ay=ay, bx=bx, by=by, cx=cx, cy=cy, out=out)

    naive_wrong = 0
    for k in range(n):
        ref = P.exact_predicate_sign(
            "orient2d", ax[k], ay[k], bx[k], by[k], cx[k], cy[k]
        )
        assert _sign(float(out[k])) == ref, (k, out[k], ref)
        naive_det = (ax[k] - cx[k]) * (by[k] - cy[k]) - (ay[k] - cy[k]) * (
            bx[k] - cx[k]
        )
        if _sign(float(naive_det)) != ref:
            naive_wrong += 1

    # Confirm our adversarial inputs genuinely broke naive FP64!
    assert naive_wrong > 0


def test_shewchuk_orient3d_adversarial_coplanar_vs_fraction() -> None:
    derived = P.shewchuk_predicate("orient3d")
    _assert_zero_refuted(derived)
    compiled = derived.compile()

    rng = np.random.default_rng(303)
    n = 60
    coords = [np.empty(n) for _ in range(12)]
    ax, ay, az, bx, by, bz, cx, cy, cz, dx, dy, dz = coords

    for k in range(n):
        if k < 15:
            # Exact coplanar (z = 0.5*x + 0.25*y + 1.0)
            pts = rng.integers(-8, 9, size=(4, 2)).astype(np.float64)
            for idx, (x_arr, y_arr, z_arr) in enumerate(
                ((ax, ay, az), (bx, by, bz), (cx, cy, cz), (dx, dy, dz))
            ):
                x_arr[k] = pts[idx, 0]
                y_arr[k] = pts[idx, 1]
                z_arr[k] = 0.5 * pts[idx, 0] + 0.25 * pts[idx, 1] + 1.0
        elif k < 45:
            # Adversarial near-coplanar with 1e-16 perturbation + large offset
            off = 64.0 + k
            dx[k], dy[k], dz[k] = off, off, off
            ax[k], ay[k], az[k] = off + 1.0, off + 0.0, off + 0.0
            bx[k], by[k], bz[k] = off + 0.0, off + 1.0, off + 0.0
            eps = (1e-15 if k % 2 == 0 else -1e-15) * ((k % 5) + 1)
            cx[k], cy[k], cz[k] = off + 1.0, off + 1.0, off + eps
        else:
            for arr in coords:
                arr[k] = rng.uniform(-10.0, 10.0)

    out = np.full(n, np.nan)
    compiled(
        ax=ax, ay=ay, az=az,
        bx=bx, by=by, bz=bz,
        cx=cx, cy=cy, cz=cz,
        dx=dx, dy=dy, dz=dz,
        out=out,
    )
    for k in range(n):
        ref = P.exact_predicate_sign(
            "orient3d",
            ax[k], ay[k], az[k],
            bx[k], by[k], bz[k],
            cx[k], cy[k], cz[k],
            dx[k], dy[k], dz[k],
        )
        assert _sign(float(out[k])) == ref, (k, out[k], ref)


def test_shewchuk_incircle_adversarial_cocircular_vs_fraction() -> None:
    derived = P.shewchuk_predicate("incircle")
    _assert_zero_refuted(derived)
    compiled = derived.compile()

    rng = np.random.default_rng(404)
    n = 60
    ax = np.empty(n)
    ay = np.empty(n)
    bx = np.empty(n)
    by = np.empty(n)
    cx = np.empty(n)
    cy = np.empty(n)
    dx = np.empty(n)
    dy = np.empty(n)

    for k in range(n):
        if k < 15:
            # Exact cocircular on circle of radius 5 centered at (off, -off)
            off = float(10 * k)
            ax[k], ay[k] = off + 5.0, -off + 0.0
            bx[k], by[k] = off + 0.0, -off + 5.0
            cx[k], cy[k] = off - 5.0, -off + 0.0
            dx[k], dy[k] = off + 3.0, -off - 4.0
        elif k < 45:
            # Nearly cocircular: 1e-15 perturbation + large translation
            off = 50.0 + float(k)
            ax[k], ay[k] = off + 1.0, off + 0.0
            bx[k], by[k] = off + 0.0, off + 1.0
            cx[k], cy[k] = off - 1.0, off + 0.0
            eps = 1e-15 * ((k % 7) - 3)
            dx[k], dy[k] = off + 0.0, off - 1.0 + eps
        else:
            ax[k], ay[k], bx[k], by[k], cx[k], cy[k], dx[k], dy[k] = rng.uniform(
                -20.0, 20.0, size=8
            )

    out = np.full(n, np.nan)
    compiled(ax=ax, ay=ay, bx=bx, by=by, cx=cx, cy=cy, dx=dx, dy=dy, out=out)
    for k in range(n):
        ref = P.exact_predicate_sign(
            "incircle", ax[k], ay[k], bx[k], by[k], cx[k], cy[k], dx[k], dy[k]
        )
        assert _sign(float(out[k])) == ref, (k, out[k], ref)


def test_shewchuk_insphere_adversarial_cospherical_vs_fraction() -> None:
    derived = P.shewchuk_predicate("insphere")
    _assert_zero_refuted(derived)
    compiled = derived.compile()

    rng = np.random.default_rng(505)
    n = 40
    ax = np.full(n, 1.0)
    ay = np.zeros(n)
    az = np.zeros(n)
    bx = np.full(n, -1.0)
    by = np.zeros(n)
    bz = np.zeros(n)
    cx = np.zeros(n)
    cy = np.full(n, 1.0)
    cz = np.zeros(n)
    dx = np.zeros(n)
    dy = np.zeros(n)
    dz = np.full(n, 1.0)
    ex = np.zeros(n)
    ey = np.zeros(n)
    ez = np.full(n, -1.0)

    for k in range(n):
        if k % 4 == 0:
            # Exact cospherical
            pass
        elif k % 4 == 1:
            ez[k] = -1.0 + 1e-15 * (k + 1)
        elif k % 4 == 2:
            ez[k] = -1.0 - 1e-15 * (k + 1)
        else:
            u = rng.normal(size=3)
            u /= np.linalg.norm(u)
            ex[k], ey[k], ez[k] = u[0], u[1], u[2]
            off = 100.0
            for arr in (ax, bx, cx, dx, ex):
                arr[k] += off
            for arr in (ay, by, cy, dy, ey):
                arr[k] -= off

    out = np.full(n, np.nan)
    compiled(
        ax=ax, ay=ay, az=az,
        bx=bx, by=by, bz=bz,
        cx=cx, cy=cy, cz=cz,
        dx=dx, dy=dy, dz=dz,
        ex=ex, ey=ey, ez=ez,
        out=out,
    )
    for k in range(n):
        ref = P.exact_predicate_sign(
            "insphere",
            ax[k], ay[k], az[k],
            bx[k], by[k], bz[k],
            cx[k], cy[k], cz[k],
            dx[k], dy[k], dz[k],
            ex[k], ey[k], ez[k],
        )
        assert _sign(float(out[k])) == ref, (k, out[k], ref)


def test_shewchuk_general_det2_and_det3_vs_fraction() -> None:
    d2 = P.shewchuk_predicate("det", dim=2)
    _assert_zero_refuted(d2)
    c2 = d2.compile()
    m2 = np.array(
        [
            [[1.0 + 1e-16, 1.0], [1.0, 1.0 - 1e-16]],  # det = -1e-32 < 0!
            [[1.0, 2.0], [2.0, 4.0]],  # exact 0
            [[3.0, 1.0], [1.0, 2.0]],  # +5
        ],
        dtype=np.float64,
    )
    out2 = np.zeros(3)
    c2(m=m2, out=out2)
    for k in range(3):
        assert _sign(float(out2[k])) == P.exact_predicate_sign("det", m2[k])

    d3 = P.shewchuk_predicate("det", dim=3)
    _assert_zero_refuted(d3)
    c3 = d3.compile()
    m3 = np.array(
        [
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]],  # exact 0
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0 + 1e-15]],
            [[2.0, 0.0, 1.0], [1.0, 3.0, 0.0], [0.0, 1.0, 4.0]],
        ],
        dtype=np.float64,
    )
    out3 = np.zeros(3)
    c3(m=m3, out=out3)
    for k in range(3):
        assert _sign(float(out3[k])) == P.exact_predicate_sign("det", m3[k])


# ---------------------------------------------------------------------------
# 2. christoffel_darboux (DLMF Ch. 18 & Ch. 14, Exact + AccuracyRescue)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("family_name", "kwargs", "x_pts"),
    [
        ("legendre", {}, np.array([-0.8, -0.3, 0.0, 0.4, 0.9])),
        ("chebyshev_t", {}, np.array([-0.75, -0.2, 0.1, 0.55, 0.85])),
        ("chebyshev_u", {}, np.array([-0.7, -0.25, 0.0, 0.45, 0.8])),
        ("hermite", {}, np.array([-1.5, -0.5, 0.0, 0.7, 1.2])),
        ("laguerre", {"alpha": 0.0}, np.array([0.2, 0.8, 1.5, 2.5, 4.0])),
        ("laguerre", {"alpha": 1.5}, np.array([0.3, 1.0, 2.0, 3.2, 4.5])),
        ("jacobi", {"alpha": 0.5, "beta": 1.5}, np.array([-0.7, -0.2, 0.1, 0.5, 0.85])),
    ],
)
def test_christoffel_darboux_families_off_diag_near_diag_and_exact_diag(
    family_name: str, kwargs: dict[str, float], x_pts: np.ndarray
) -> None:
    degree = 10
    derived_cf = P.christoffel_darboux(
        family_name, degree=degree, mode="closed_form", verify="cas", **kwargs
    )
    _assert_zero_refuted(derived_cf)
    cert = derived_cf.evidence.metadata["induction_certificate"]
    assert isinstance(cert["case"], Case)
    assert cert["base_case_verified"] is True
    assert cert["max_favard_rel_error"] < 1e-12

    fam: P.OrthogonalPolyFamily = derived_cf.aux["family"]
    compiled_cf = derived_cf.compile()

    # Build combined test vector covering:
    # - well-separated off-diagonal pairs
    # - near-diagonal |x - y| = 1e-12
    # - exact diagonal |x - y| = 0
    x_list = []
    y_list = []
    for xi in x_pts:
        x_list.extend([xi, xi, xi])
        y_list.extend([xi - 0.37, xi + 1e-12, xi])
    x_arr = np.array(x_list, dtype=np.float64)
    y_arr = np.array(y_list, dtype=np.float64)

    ref = fam.naive_kernel_sum(x_arr, y_arr, degree)
    pn_x, pn1_x, dpn_x, dpn1_x = fam.evaluate_with_derivs(x_arr, degree)
    pn_y, pn1_y, dpn_y, dpn1_y = fam.evaluate_with_derivs(y_arr, degree)

    out_cf = np.full_like(x_arr, np.nan)
    compiled_cf(
        x=x_arr, y=y_arr,
        pn_x=pn_x, pn1_x=pn1_x, dpn_x=dpn_x, dpn1_x=dpn1_x,
        pn_y=pn_y, pn1_y=pn1_y, dpn_y=dpn_y, dpn1_y=dpn1_y,
        out=out_cf,
    )
    rel_err_cf = np.max(np.abs(out_cf - ref) / np.maximum(1.0, np.abs(ref)))
    assert rel_err_cf < 1e-13, f"{family_name} closed_form rel_err={rel_err_cf:.3e}"

    # Also test self_contained mode across ALL separations including 1e-7, 1e-12, 0
    derived_sc = P.christoffel_darboux(
        family_name, degree=degree, mode="self_contained", near_diag_eps=1e-4, **kwargs
    )
    _assert_zero_refuted(derived_sc)
    compiled_sc = derived_sc.compile()
    x_sc = np.array([x_pts[1], x_pts[1], x_pts[2], x_pts[2], x_pts[3]])
    y_sc = np.array([x_pts[3], x_pts[1] + 1e-7, x_pts[2] + 1e-12, x_pts[2], x_pts[0]])
    ref_sc = fam.naive_kernel_sum(x_sc, y_sc, degree)
    out_sc = np.full_like(x_sc, np.nan)
    compiled_sc(x=x_sc, y=y_sc, out=out_sc)
    rel_err_sc = np.max(np.abs(out_sc - ref_sc) / np.maximum(1.0, np.abs(ref_sc)))
    assert rel_err_sc < 1e-13, f"{family_name} self_contained rel_err={rel_err_sc:.3e}"


def test_christoffel_darboux_custom_recurrence_family() -> None:
    # Shifted Legendre polynomials P_k(2x - 1) on [0, 1], weight w(x) = 1:
    # (k+1) q_{k+1} = (2k+1)(2x - 1) q_k - k q_{k-1}, h_k = 1 / (2k + 1)
    shifted_leg = P.OrthogonalPolyFamily(
        name="ShiftedLegendre",
        A=lambda k: 2.0 * (2 * k + 1) / (k + 1),
        B=lambda k: -(2 * k + 1) / (k + 1),
        C=lambda k: k / (k + 1),
        h=lambda k: 1.0 / (2 * k + 1),
        domain=(0.0, 1.0),
    )
    derived = P.christoffel_darboux(
        shifted_leg, degree=12, mode="self_contained", near_diag_eps=1e-4
    )
    _assert_zero_refuted(derived)
    compiled = derived.compile()
    x = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    y = np.array([0.8, 0.3 + 1e-12, 0.5, 0.7 + 1e-6, 0.2])
    out = np.zeros_like(x)
    compiled(x=x, y=y, out=out)
    ref = shifted_leg.naive_kernel_sum(x, y, 12)
    np.testing.assert_allclose(out, ref, rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# 3. log_semiring (NR Ch. 16, Tier: AccuracyRescue)
# ---------------------------------------------------------------------------


@kernel
def _hmm_backward_prob(
    trans: Arr[Fin[s], Fin[s], Real],
    emit: Arr[Fin[t], Fin[s], Real],
    beta: Arr[Fin[t], Fin[s], Real],
):
    for rev, j in emit.dom:
        step = emit.dom.size - 1 - rev
        if rev == 0:
            beta[step, j] = 1.0
        else:
            beta[step, j] = reduce_sum(
                trans[j, nxt] * emit[step + 1, nxt] * beta[step + 1, nxt]
                for nxt in trans.dom[j]
            )


def _reference_log_hmm_forward(
    log_pi: np.ndarray, log_tr: np.ndarray, log_em: np.ndarray
) -> np.ndarray:
    t_len, s_len = log_em.shape
    out = np.empty((t_len, s_len), dtype=np.float64)
    out[0] = log_pi + log_em[0]
    for t in range(1, t_len):
        scores = out[t - 1][:, None] + log_tr  # (S, S)
        m = np.max(scores, axis=0)
        out[t] = log_em[t] + m + np.log(np.sum(np.exp(scores - m), axis=0))
    return out


def _reference_viterbi(
    log_pi: np.ndarray, log_tr: np.ndarray, log_em: np.ndarray
) -> np.ndarray:
    t_len, s_len = log_em.shape
    out = np.empty((t_len, s_len), dtype=np.float64)
    out[0] = log_pi + log_em[0]
    for t in range(1, t_len):
        out[t] = log_em[t] + np.max(out[t - 1][:, None] + log_tr, axis=0)
    return out


def test_log_semiring_homomorphism_and_hmm_t2000_no_underflow() -> None:
    rng = np.random.default_rng(77)
    s_len = 5
    pi = rng.dirichlet(np.ones(s_len))
    trans = rng.dirichlet(np.ones(s_len), size=s_len)

    # 1. Exact homomorphism check on short T = 10 sequence
    t_short = 10
    emit_short = rng.dirichlet(np.ones(s_len), size=t_short)
    alpha_prob = np.zeros((t_short, s_len))
    Schedule(P._hmm_forward_prob_kernel).compile()(
        pi=pi, trans=trans, emit=emit_short, alpha=alpha_prob
    )
    derived_fwd = P.log_semiring(P._hmm_forward_prob_kernel, mode="logsumexp")
    _assert_zero_refuted(derived_fwd)
    compiled_fwd = derived_fwd.compile()
    alpha_log = np.zeros((t_short, s_len))
    compiled_fwd(
        pi=np.log(pi),
        trans=np.log(trans),
        emit=np.log(emit_short),
        alpha=alpha_log,
    )
    np.testing.assert_allclose(alpha_log, np.log(alpha_prob), rtol=1e-13, atol=1e-13)

    # 2. T = 2000 HMM Forward-Backward stress test: naive underflows to exact 0.0!
    t_long = 2000
    emit_long = rng.dirichlet(np.ones(s_len), size=t_long)
    alpha_naive = np.zeros((t_long, s_len))
    Schedule(P._hmm_forward_prob_kernel).compile()(
        pi=pi, trans=trans, emit=emit_long, alpha=alpha_naive
    )
    assert np.all(alpha_naive[-1] == 0.0), (
        "Naive probability-space must underflow at T=2000"
    )

    alpha_lse = np.zeros((t_long, s_len))
    log_pi, log_tr, log_em = np.log(pi), np.log(trans), np.log(emit_long)
    compiled_fwd(pi=log_pi, trans=log_tr, emit=log_em, alpha=alpha_lse)
    ref_fwd = _reference_log_hmm_forward(log_pi, log_tr, log_em)
    assert np.all(np.isfinite(alpha_lse))
    np.testing.assert_allclose(alpha_lse, ref_fwd, rtol=1e-13, atol=1e-12)

    # Lift Backward kernel too and check Forward-Backward log-likelihood invariance!
    derived_bwd = P.log_semiring(_hmm_backward_prob, mode="logsumexp")
    _assert_zero_refuted(derived_bwd)
    compiled_bwd = derived_bwd.compile()
    beta_lse = np.zeros((t_long, s_len))
    compiled_bwd(trans=log_tr, emit=log_em, beta=beta_lse)
    assert np.all(np.isfinite(beta_lse))
    joint = alpha_lse + beta_lse
    m_j = np.max(joint, axis=1, keepdims=True)
    log_Z = (m_j[:, 0]) + np.log(np.sum(np.exp(joint - m_j), axis=1))
    np.testing.assert_allclose(log_Z, log_Z[0], rtol=1e-12, atol=1e-10)

    # 3. Tropical Viterbi (max_plus) on T = 2000
    derived_vit = P.log_semiring(P._hmm_forward_prob_kernel, mode="max_plus")
    _assert_zero_refuted(derived_vit)
    compiled_vit = derived_vit.compile()
    viterbi_out = np.zeros((t_long, s_len))
    compiled_vit(pi=log_pi, trans=log_tr, emit=log_em, alpha=viterbi_out)
    ref_vit = _reference_viterbi(log_pi, log_tr, log_em)
    np.testing.assert_allclose(viterbi_out, ref_vit, rtol=1e-13, atol=1e-12)

    # 4. Tropical shortest path (min_plus)
    derived_min = P.log_semiring(P._hmm_forward_prob_kernel, mode="min_plus")
    _assert_zero_refuted(derived_min)
    compiled_min = derived_min.compile()
    cost_pi = rng.uniform(0.1, 2.0, size=s_len)
    cost_tr = rng.uniform(0.1, 2.0, size=(s_len, s_len))
    cost_em = rng.uniform(0.1, 2.0, size=(50, s_len))
    min_out = np.zeros((50, s_len))
    compiled_min(pi=cost_pi, trans=cost_tr, emit=cost_em, alpha=min_out)
    ref_min = np.empty((50, s_len))
    ref_min[0] = cost_pi + cost_em[0]
    for t in range(1, 50):
        ref_min[t] = cost_em[t] + np.min(ref_min[t - 1][:, None] + cost_tr, axis=0)
    np.testing.assert_allclose(min_out, ref_min, rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# 4. barycentric_interp (NR Ch. 3 & DLMF Ch. 3, Exact + AccuracyRescue)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "extra"),
    [
        ("chebyshev_1st", {}),
        ("chebyshev_2nd", {}),
        ("gauss_legendre", {}),
        ("floater_hormann", {"order": 4}),
    ],
)
def test_barycentric_interp_polynomial_exactness_and_node_guard(
    kind: str, extra: dict[str, int]
) -> None:
    n = 15
    derived = P.barycentric_interp(weights=kind, n=n, interval=(-1.0, 1.0), **extra)
    _assert_zero_refuted(derived)
    compiled = derived.compile()

    nodes = derived.aux["nodes"]
    # Degree-4 polynomial (exact for all polynomial rules and FH order >= 4)
    def poly(x: np.ndarray) -> np.ndarray:
        return 1.5 * x**4 - 0.75 * x**3 + 2.0 * x**2 - 0.5 * x + 3.0
    values = poly(nodes)

    # Queries include exact nodes (testing NaN-free coincidence guard) + interior points
    xq = np.concatenate([nodes[:4], np.linspace(-0.97, 0.97, 25), nodes[-3:]])
    out = np.full_like(xq, np.nan)
    compiled(values=values, xq=xq, out=out)

    assert np.all(np.isfinite(out))
    # Exact node hits must match bit-for-bit!
    np.testing.assert_array_equal(out[:4], values[:4])
    np.testing.assert_array_equal(out[-3:], values[-3:])
    np.testing.assert_allclose(out, poly(xq), rtol=1e-13, atol=1e-13)


def test_barycentric_runge_function_stability_vs_naive_vandermonde() -> None:
    def runge(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + 25.0 * x * x)
    xq = np.linspace(-1.0, 1.0, 201)
    exact = runge(xq)

    # Equispaced n = 31: naive Vandermonde polynomial blows up (Runge phenomenon!)
    n_eq = 31
    x_eq = np.linspace(-1.0, 1.0, n_eq)
    y_eq = runge(x_eq)
    vander_coeffs = np.linalg.solve(np.vander(x_eq), y_eq)
    naive_err = float(np.max(np.abs(np.polyval(vander_coeffs, xq) - exact)))
    assert naive_err > 10.0, f"Expected Runge blowup, got {naive_err}"

    # Pole-free Floater-Hormann on the EXACT same equispaced nodes stays accurate!
    d_fh = P.barycentric_interp(weights="floater_hormann", n=n_eq, order=4)
    _assert_zero_refuted(d_fh)
    out_fh = np.zeros_like(xq)
    d_fh.compile()(values=y_eq, xq=xq, out=out_fh)
    fh_err = float(np.max(np.abs(out_fh - exact)))
    assert fh_err < 1e-3, f"Floater-Hormann Runge error too large: {fh_err}"

    # Chebyshev 2nd kind with n = 81 achieves spectral accuracy < 1e-6!
    d_ch = P.barycentric_interp(weights="chebyshev_2nd", n=81)
    _assert_zero_refuted(d_ch)
    out_ch = np.zeros_like(xq)
    d_ch.compile()(values=runge(d_ch.aux["nodes"]), xq=xq, out=out_ch)
    ch_err = float(np.max(np.abs(out_ch - exact)))
    assert ch_err < 1e-6, f"Chebyshev-2nd Runge error too large: {ch_err}"


# ---------------------------------------------------------------------------
# 5. qr_least_squares (NR Ch. 2, 15, 19, Tier: AccuracyRescue)
# ---------------------------------------------------------------------------


def test_qr_least_squares_lauchli_and_hilbert_conditioning_rescue() -> None:
    derived = P.qr_least_squares(method="householder", tikhonov=False)
    _assert_zero_refuted(derived)
    compiled = derived.compile()

    # 1. Classic Läuchli matrix with eps = 1e-8 (eps^2 = 1e-16 < eps_mach!)
    eps = 1e-8
    a_lauchli = np.array(
        [
            [1.0, 1.0, 1.0],
            [eps, 0.0, 0.0],
            [0.0, eps, 0.0],
            [0.0, 0.0, eps],
        ],
        dtype=np.float64,
    )
    x_true = np.array([1.0, -2.0, 3.0], dtype=np.float64)
    b_lauchli = a_lauchli @ x_true

    # Normal equations A^T A is numerically singular (all entries == 1.0 in FP64)!
    ata = a_lauchli.T @ a_lauchli
    try:
        x_normal = np.linalg.solve(ata, a_lauchli.T @ b_lauchli)
        normal_err = float(np.linalg.norm(x_normal - x_true) / np.linalg.norm(x_true))
    except np.linalg.LinAlgError:
        normal_err = float("inf")
    assert normal_err > 1e-1, (
        f"Normal equations should lose all digits, got {normal_err}"
    )

    # Householder QR preserves kappa(A) ~ 1e8 and recovers x_true to < 1e-7!
    x_qr = np.full(3, np.nan)
    compiled(a=a_lauchli, b=b_lauchli, x=x_qr)
    qr_err = float(np.linalg.norm(x_qr - x_true) / np.linalg.norm(x_true))
    assert qr_err < 1e-7, f"QR Läuchli rel err={qr_err:.3e}"

    # 2. Hilbert-like rectangular matrix (m = 16, n = 6)
    m_h, n_h = 16, 6
    i_idx = np.arange(1, m_h + 1, dtype=np.float64)[:, None]
    j_idx = np.arange(1, n_h + 1, dtype=np.float64)[None, :]
    a_hilb = 1.0 / (i_idx + j_idx - 1.0)
    x_h_true = np.linspace(1.0, -1.0, n_h)
    b_hilb = a_hilb @ x_h_true
    x_h_norm = np.linalg.solve(a_hilb.T @ a_hilb, a_hilb.T @ b_hilb)
    norm_h_err = float(np.linalg.norm(x_h_norm - x_h_true))
    x_h_qr = np.zeros(n_h)
    compiled(a=a_hilb, b=b_hilb, x=x_h_qr)
    qr_h_err = float(np.linalg.norm(x_h_qr - x_h_true))
    assert qr_h_err < 1e-8
    assert qr_h_err < norm_h_err * 1e-2


def test_qr_least_squares_tikhonov_augmented() -> None:
    derived = P.qr_least_squares(method="householder", tikhonov=True)
    _assert_zero_refuted(derived)
    compiled = derived.compile()

    rng = np.random.default_rng(99)
    a_mat = rng.normal(size=(12, 4))
    reg_l = np.eye(4, dtype=np.float64)
    b_vec = rng.normal(size=12)
    lam = 1e-4
    sqrt_lam = math.sqrt(lam)

    # Exact augmented system reference via numpy lstsq
    a_aug = np.vstack([a_mat, sqrt_lam * reg_l])
    b_aug = np.concatenate([b_vec, np.zeros(4)])
    x_ref, *_ = np.linalg.lstsq(a_aug, b_aug, rcond=None)

    x_out = np.full(4, np.nan)
    compiled(a=a_mat, reg_l=reg_l, b=b_vec, sqrt_lam=sqrt_lam, x=x_out)
    np.testing.assert_allclose(x_out, x_ref, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# 6a. golub_welsch (DLMF Ch. 18, NR Ch. 4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("family_name", "ref_fn", "n"),
    [
        ("legendre", np.polynomial.legendre.leggauss, 16),
        ("chebyshev_t", np.polynomial.chebyshev.chebgauss, 16),
        ("hermite", np.polynomial.hermite.hermgauss, 14),
        ("laguerre", np.polynomial.laguerre.laggauss, 12),
    ],
)
def test_golub_welsch_matches_numpy_reference_to_1e14(
    family_name: str, ref_fn: object, n: int
) -> None:
    derived = P.golub_welsch(family_name, n=n)
    _assert_zero_refuted(derived)
    nodes = derived.aux["nodes"]
    weights = derived.aux["weights"]

    ref_x, ref_w = ref_fn(n)  # type: ignore[operator]
    order = np.argsort(ref_x)
    ref_x, ref_w = ref_x[order], ref_w[order]
    np.testing.assert_allclose(nodes, ref_x, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(weights, ref_w, rtol=1e-14, atol=1e-14)

    # Verify compiled Loopty quadrature contraction kernel on exact degree-(2n-1) test
    compiled = derived.compile()
    fvals = np.vstack([np.ones(n), nodes, nodes**2])
    out = np.zeros(3)
    compiled(fvals=fvals, out=out)
    expected = np.array(
        [np.sum(ref_w), np.sum(ref_w * ref_x), np.sum(ref_w * ref_x**2)]
    )
    np.testing.assert_allclose(out, expected, rtol=1e-14, atol=1e-14)


def test_golub_welsch_jacobi_exact_polynomial_integration() -> None:
    alpha, beta = 0.5, 1.5
    n = 10
    derived = P.golub_welsch("jacobi", n=n, alpha=alpha, beta=beta)
    _assert_zero_refuted(derived)
    nodes = derived.aux["nodes"]
    weights = derived.aux["weights"]

    # Exact integral of (1 - x)^alpha (1 + x)^beta * (1 - x)^k on [-1, 1]:
    # = 2^(alpha + beta + k + 1) * B(alpha + k + 1, beta + 1)
    for k in range(2 * n):
        approx = float(np.sum(weights * ((1.0 - nodes) ** k)))
        exact = math.exp(
            (alpha + beta + k + 1.0) * math.log(2.0)
            + math.lgamma(alpha + k + 1.0)
            + math.lgamma(beta + 1.0)
            - math.lgamma(alpha + beta + k + 2.0)
        )
        assert abs(approx - exact) / max(1.0, abs(exact)) < 1e-13


# ---------------------------------------------------------------------------
# 6b. singularity_subtract (NR Ch. 19 §19.3)
# ---------------------------------------------------------------------------


def test_singularity_subtract_log_and_inv_sqrt_accuracy() -> None:
    # Gauss-Legendre nodes/weights on [-1, 1]
    n = 40
    gw = P.golub_welsch("legendre", n=n)
    x = gw.aux["nodes"]
    w = gw.aux["weights"]

    # 1. Log kernel K(x, y) = ln|x - y|
    d_log = P.singularity_subtract(kernel_kind="log", interval=(-1.0, 1.0))
    _assert_zero_refuted(d_log)
    c_log = d_log.compile()

    # Constant function u(y) = 2.5 -> exact to machine precision!
    u_const = np.full(n, 2.5)
    out_const = np.zeros(n)
    c_log(x=x, w=w, u=u_const, out=out_const)
    exact_const = 2.5 * (
        (x + 1.0) * (np.log(x + 1.0) - 1.0) + (1.0 - x) * (np.log(1.0 - x) - 1.0)
    )
    np.testing.assert_allclose(out_const, exact_const, rtol=1e-14, atol=1e-14)

    # Smooth u(y) = y -> exact analytic integral of y * ln|x - y| on [-1, 1]:
    # int_{-1}^1 y ln|x - y| dy =
    #   ((1 - x^2)/2)*ln((1 - x)/(1 + x)) + ... compute via exact antiderivative
    # F(y) = ((y^2 - x^2)/2)*ln|y - x| - y^2/4 - x*y/2
    def _exact_log_y(xv: np.ndarray) -> np.ndarray:
        def _anti(yv: float) -> np.ndarray:
            return (
                0.5 * (yv * yv - xv * xv) * np.log(np.abs(yv - xv))
                - 0.25 * yv * yv
                - 0.5 * xv * yv
            )

        return _anti(1.0) - _anti(-1.0)

    out_lin = np.zeros(n)
    c_log(x=x, w=w, u=x, out=out_lin)
    ref_lin = _exact_log_y(x)
    # Compare vs naive punctured quadrature (dropping diagonal)
    diff = np.abs(x[:, None] - x[None, :])
    np.fill_diagonal(diff, 1.0)
    naive_log = (
        np.where(np.eye(n, dtype=bool), 0.0, np.log(diff)) * (x * w)[None, :]
    ).sum(axis=1)
    sub_err = float(np.max(np.abs(out_lin - ref_lin)))
    naive_err = float(np.max(np.abs(naive_log - ref_lin)))
    assert sub_err < 1e-4
    assert sub_err < naive_err * 0.05

    # 2. Inverse-square-root kernel |x - y|^{-1/2}
    d_isq = P.singularity_subtract(kernel_kind="inv_sqrt", interval=(-1.0, 1.0))
    _assert_zero_refuted(d_isq)
    c_isq = d_isq.compile()
    out_isq_const = np.zeros(n)
    c_isq(x=x, w=w, u=np.ones(n), out=out_isq_const)
    exact_isq_const = 2.0 * (np.sqrt(x + 1.0) + np.sqrt(1.0 - x))
    np.testing.assert_allclose(out_isq_const, exact_isq_const, rtol=1e-14, atol=1e-14)

    # u(y) = y with |x - y|^{-1/2}: exact integral on [-1, 1]
    # int_{-1}^1 y |x - y|^{-1/2} dy =
    #   x * 2*(sqrt(1+x)+sqrt(1-x)) + (2/3)*((1-x)^(3/2) - (1+x)^(3/2))
    out_isq_lin = np.zeros(n)
    c_isq(x=x, w=w, u=x, out=out_isq_lin)
    exact_isq_lin = (
        x * 2.0 * (np.sqrt(1.0 + x) + np.sqrt(1.0 - x))
        + (2.0 / 3.0) * ((1.0 - x) ** 1.5 - (1.0 + x) ** 1.5)
    )
    naive_isq = (
        np.where(np.eye(n, dtype=bool), 0.0, 1.0 / np.sqrt(diff)) * (x * w)[None, :]
    ).sum(axis=1)
    sub_isq_err = float(np.max(np.abs(out_isq_lin - exact_isq_lin)))
    naive_isq_err = float(np.max(np.abs(naive_isq - exact_isq_lin)))
    assert sub_isq_err < 1e-2
    assert sub_isq_err < naive_isq_err * 0.1

    # 3. General power |x - y|^{-0.3} & custom kernel
    d_pow = P.singularity_subtract(
        kernel_kind="power", interval=(-1.0, 1.0), power_alpha=0.3
    )
    _assert_zero_refuted(d_pow)
    out_pow = np.zeros(n)
    d_pow.compile()(x=x, w=w, u=np.ones(n), out=out_pow)
    exact_pow = ((1.0 + x) ** 0.7 + (1.0 - x) ** 0.7) / 0.7
    np.testing.assert_allclose(out_pow, exact_pow, rtol=1e-14, atol=1e-14)

    d_cust = P.singularity_subtract(kernel_kind="custom")
    _assert_zero_refuted(d_cust)
    out_cust = np.zeros(n)
    k_mat = np.where(np.eye(n, dtype=bool), 0.0, np.log(diff))
    d_cust.compile()(
        k_mat=k_mat,
        w=w,
        u=x,
        moment=(x + 1.0) * (np.log(x + 1.0) - 1.0)
        + (1.0 - x) * (np.log(1.0 - x) - 1.0),
        out=out_cust,
    )
    np.testing.assert_allclose(out_cust, out_lin, rtol=1e-14, atol=1e-14)


# ---------------------------------------------------------------------------
# 6c. branchless_bsearch (NR Ch. 3, Tier: Exact)
# ---------------------------------------------------------------------------


@contextmanager
def _bsearch_reads_accepted(derived: Any) -> Iterator[None]:
    """Accept the two table reads isl cannot decide, for a text that checks none.

    Both indices are clamped into the table by a conditional, which is not
    affine. A compiled call checks them on its arguments; the C text does not.
    """
    owed = basis_of(derived.schedule(), checked_by_calls=False).open
    assert {fact.kind for fact in owed} <= {"in-bounds"}
    with ExitStack() as accepted:
        for fact in owed:
            accepted.enter_context(
                waive(fact.id, reason="the index is clamped into the table")
            )
        yield


@pytest.mark.parametrize("size", [1, 7, 16, 100, 1024, 1337])
@pytest.mark.parametrize("side", ["right", "left"])
def test_branchless_bsearch_exact_parity_and_branchless_c(
    size: int, side: str
) -> None:
    derived = P.branchless_bsearch(size=size, side=side)
    _assert_zero_refuted(derived)
    compiled = derived.compile()

    rng = np.random.default_rng(size * 17 + (0 if side == "right" else 1))
    table = np.sort(rng.uniform(-50.0, 50.0, size=size))
    if size >= 5:
        # Inject duplicate keys to stress right vs left tie-breaking
        table[size // 2] = table[size // 2 - 1]

    queries = np.concatenate(
        [
            np.array(
                [
                    -100.0,
                    table[0] - 1e-9,
                    table[0],
                    table[-1],
                    table[-1] + 1e-9,
                    100.0,
                ]
            ),
            table[rng.integers(0, size, size=min(20, size))],
            rng.uniform(-55.0, 55.0, size=40),
        ]
    )
    out = np.full(queries.shape[0], -1, dtype=np.int64)
    compiled(table=table, queries=queries, out=out)

    expected = np.clip(np.searchsorted(table, queries, side=side) - 1, 0, size - 1)
    np.testing.assert_array_equal(out, expected)

    # Confirm emitted C has a fixed-depth loop and zero data-dependent while/break
    with _bsearch_reads_accepted(derived):
        c_code = emit_code(derived.schedule())
    assert "while" not in c_code
    assert "?" in c_code  # branchless conditional select (cmov)
