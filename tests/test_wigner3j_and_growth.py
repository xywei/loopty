# ruff: noqa: F821
"""Tests for Wigner 3j fix (#739) and LegendreQ / per-point / growth() (#715)."""

from __future__ import annotations

import math
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from lanky.ledger import Status

from loopty import Arr, Fin, Real, Schedule, decided_facts, derive, dims, kernel
from loopty.derive import (
    ChebyshevT,
    DerivationRefusal,
    GrowthHotspot,
    GrowthReport,
    LegendreP,
    LegendreQ,
    PointDirectionReport,
    PointRecurrenceResult,
    SoundnessTier,
    SphericalBesselI,
    SphericalBesselK,
    analyze_point_direction,
    growth,
)
from loopty.derive.spectral import regge_racah_fold
from loopty.ir.library import library
from loopty.math import cosh, log, sinh

N_DIM, P_DIM = dims("N_DIM P_DIM")


# ---------------------------------------------------------------------------
# Reference helpers
# ---------------------------------------------------------------------------


def _exact_racah_wigner3j(
    j1: int, j2: int, j3: int, m1: int, m2: int, m3: int
) -> float:
    """Exact Racah formula for integer Wigner 3j using exact rational arithmetic."""
    if m1 + m2 + m3 != 0:
        return 0.0
    if (
        j1 < 0
        or j2 < 0
        or j3 < 0
        or abs(m1) > j1
        or abs(m2) > j2
        or abs(m3) > j3
        or j3 < abs(j1 - j2)
        or j3 > j1 + j2
    ):
        return 0.0

    tri_num = (
        math.factorial(j1 + j2 - j3)
        * math.factorial(j1 - j2 + j3)
        * math.factorial(-j1 + j2 + j3)
    )
    tri_den = math.factorial(j1 + j2 + j3 + 1)
    m_prod = (
        math.factorial(j1 + m1)
        * math.factorial(j1 - m1)
        * math.factorial(j2 + m2)
        * math.factorial(j2 - m2)
        * math.factorial(j3 + m3)
        * math.factorial(j3 - m3)
    )
    t_lo = max(0, j2 - j3 - m1, j1 - j3 + m2)
    t_hi = min(j1 + j2 - j3, j1 - m1, j2 + m2)
    total = Fraction(0)
    for t in range(t_lo, t_hi + 1):
        denom = (
            math.factorial(t)
            * math.factorial(j3 - j2 + t + m1)
            * math.factorial(j3 - j1 + t - m2)
            * math.factorial(j1 + j2 - j3 - t)
            * math.factorial(j1 - t - m1)
            * math.factorial(j2 - t + m2)
        )
        total += Fraction((-1) ** t, denom)
    if total == 0:
        return 0.0
    sign = (-1) ** (j1 - j2 - m3)
    mag = math.sqrt(float(Fraction(tri_num * m_prod, tri_den)))
    return float(sign * mag * float(total))


def _exact_legendre_q(n: int, x: float) -> np.ndarray:
    """High-precision reference for Q_0(x)..Q_n(x) (mpmath or stdlib decimal)."""
    try:
        import mpmath as mp

        with mp.workdps(50):
            if abs(x) > 1.0:
                return np.array(
                    [
                        float(mp.re(mp.legenq(k, 0, mp.mpf(x), type=3)))
                        for k in range(n + 1)
                    ],
                    dtype=np.float64,
                )
            mx = mp.mpf(x)
            q0 = mp.atanh(mx)
            vals = [q0]
            if n >= 1:
                vals.append(mx * q0 - 1)
            for k in range(2, n + 1):
                vals.append(((2 * k - 1) * mx * vals[-1] - (k - 1) * vals[-2]) / k)
            return np.array([float(v) for v in vals], dtype=np.float64)
    except ImportError:
        import decimal

        with decimal.localcontext() as ctx:
            ctx.prec = 220
            dx = decimal.Decimal.from_float(float(x))
            one = decimal.Decimal(1)
            half = decimal.Decimal("0.5")
            if abs(x) > 1.0:
                q0 = half * ((dx + one) / (dx - one)).ln()
            else:
                q0 = half * ((one + dx) / (one - dx)).ln()
            vals = [q0]
            if n >= 1:
                vals.append(dx * q0 - one)
            for k in range(2, n + 1):
                vals.append(
                    ((2 * k - 1) * dx * vals[-1] - (k - 1) * vals[-2])
                    / decimal.Decimal(k)
                )
            return np.array([float(v) for v in vals], dtype=np.float64)


# ---------------------------------------------------------------------------
# 1. #739: Wigner 3j regge_racah_fold exhaustive verification (1,296 cases)
# ---------------------------------------------------------------------------


def test_wigner3j_issue739_reproducers_and_exhaustive_1296() -> None:
    """All 1,296 valid (j2, j3, m2, m3) cases with 0 <= j2, j3 <= 5 pass (< 1e-13)."""
    res = regge_racah_fold()
    assert not res.evidence.verified  # assumed from the literature: compared below
    refuted = [f for f in decided_facts(res.kernel.term) if f.status == Status.REFUTED]
    assert not refuted, refuted

    run = Schedule(res.kernel, target="c").compiled()

    # Issue #739 explicit reproducer 1: parity zero at midpoint (m1=m2=m3=0)
    out1 = np.zeros(3)
    run(j2=1, j3=1, m2=0, m3=0, j_min=0, out=out1)
    ref1 = np.array([-1.0 / math.sqrt(3.0), 0.0, math.sqrt(2.0 / 15.0)])
    np.testing.assert_allclose(out1, ref1, atol=1e-14)

    # Issue #739 explicit reproducer 2: j_min = 0 with m2 = -1, m3 = 1
    out2 = np.zeros(3)
    run(j2=1, j3=1, m2=-1, m3=1, j_min=0, out=out2)
    ref2 = np.array(
        [1.0 / math.sqrt(3.0), -1.0 / math.sqrt(6.0), 1.0 / math.sqrt(30.0)]
    )
    np.testing.assert_allclose(out2, ref2, atol=1e-14)

    # Exhaustive check across ALL 1,296 valid combinations for 0 <= j2, j3 <= 5
    total = 0
    max_err = 0.0
    for j2 in range(6):
        for j3 in range(6):
            for m2 in range(-j2, j2 + 1):
                for m3 in range(-j3, j3 + 1):
                    total += 1
                    m1 = -(m2 + m3)
                    j_min = max(abs(j2 - j3), abs(m1))
                    j_max = j2 + j3
                    n_j = j_max - j_min + 1
                    out = np.zeros(n_j)
                    run(j2=j2, j3=j3, m2=m2, m3=m3, j_min=j_min, out=out)
                    ref = np.array(
                        [
                            _exact_racah_wigner3j(j_min + k, j2, j3, m1, m2, m3)
                            for k in range(n_j)
                        ]
                    )
                    err = float(np.max(np.abs(out - ref)))
                    if err > max_err:
                        max_err = err
                    assert err < 1e-13, (
                        f"Wigner 3j mismatch at j2={j2}, j3={j3}, m2={m2}, m3={m3}: "
                        f"max_err={err:.3e}"
                    )
                    weights = 2 * np.arange(j_min, j_max + 1) + 1
                    assert abs(float(np.sum(weights * out * out)) - 1.0) < 1e-13

    assert total == 1296
    assert max_err < 1e-13


def test_wigner3j_sympy_crosscheck_and_large_j() -> None:
    """Cross-check against SymPy wigner_3j on j_min=0, parity zeros, and large j."""
    wigner_mod = pytest.importorskip("sympy.physics.wigner")
    wigner_3j = wigner_mod.wigner_3j

    run = Schedule(regge_racah_fold().kernel, target="c").compiled()
    cases = [
        (0, 0, 0, 0),
        (1, 1, 0, 0),
        (1, 1, -1, 1),
        (2, 2, 0, 0),
        (2, 2, -2, 2),
        (3, 3, 0, 0),
        (5, 5, 0, 0),
        (5, 5, -3, 3),
        (10, 10, 0, 0),
        (10, 10, -5, 5),
        (15, 12, 0, 0),
        (20, 20, 0, 0),
        (20, 20, -10, 10),
        (12, 13, 3, -7),
    ]
    for j2, j3, m2, m3 in cases:
        m1 = -(m2 + m3)
        j_min = max(abs(j2 - j3), abs(m1))
        j_max = j2 + j3
        n_j = j_max - j_min + 1
        out = np.zeros(n_j)
        run(j2=j2, j3=j3, m2=m2, m3=m3, j_min=j_min, out=out)
        ref = np.array(
            [float(wigner_3j(j_min + k, j2, j3, m1, m2, m3)) for k in range(n_j)]
        )
        assert float(np.max(np.abs(out - ref))) < 1e-13


# ---------------------------------------------------------------------------
# 2. #715: LegendreQ family, adaptive Miller depth, and to_recurrence lowering
# ---------------------------------------------------------------------------


def test_legendre_q_recurrence_accuracy_and_adaptive_depth() -> None:
    """LegendreQ.recurrence achieves < 1e-14 accuracy on [1.001, 100.0] for n=0..30."""
    xs = np.array([1.001, 1.005, 1.01, 1.1, 1.5, 2.0, 5.0, 10.0, 50.0, 100.0])
    q_res = LegendreQ.recurrence(30, at=xs, tol=1e-15)

    assert isinstance(q_res, PointRecurrenceResult)
    assert q_res.family == "LegendreQ"
    assert q_res.order == 30
    assert q_res.values.shape == (len(xs), 31)
    assert all(d == "down" for d in q_res.directions)
    assert q_res.max_lost_digits < 1e-6
    assert "LegendreQ" in q_res.summary()

    # Near x = 1+ requires much deeper Miller start than large x
    assert q_res.start_depths[0] > 300
    assert q_res.start_depths[0] > q_res.start_depths[3] > q_res.start_depths[5]
    assert q_res.start_depths[5] >= q_res.start_depths[-1]

    for i, x in enumerate(xs):
        ref = _exact_legendre_q(30, float(x))
        rel_err = float(
            np.max(np.abs(q_res.values[i] - ref) / np.maximum(np.abs(ref), 1e-300))
        )
        assert rel_err < 1e-14, f"LegendreQ rel_err={rel_err:.3e} at x={x}"

    # Cross-check against scipy.special.lqn where scipy is accurate (x >= 1.5)
    try:
        from scipy.special import lqn

        for i, x in enumerate(xs):
            q_sp, _ = lqn(30, float(x))
            rel_sp = float(
                np.max(
                    np.abs(q_res.values[i] - q_sp) / np.maximum(np.abs(q_sp), 1e-300)
                )
            )
            tol_sp = 1e-14 if x >= 1.5 else 1e-11
            assert rel_sp < tol_sp, f"vs scipy.lqn rel={rel_sp:.3e} at x={x}"
    except ImportError:
        pass

    # Negative x < -1 and oscillatory |x| < 1
    q_neg = LegendreQ.recurrence(20, at=-2.0, tol=1e-15)
    assert q_neg.direction == "down"
    ref_neg = _exact_legendre_q(20, -2.0)
    np.testing.assert_allclose(q_neg.values, ref_neg, rtol=1e-14, atol=0.0)

    q_osc = LegendreQ.recurrence(20, at=0.5, tol=1e-15)
    assert q_osc.direction == "up"
    assert q_osc.start_depth == 0
    ref_osc = _exact_legendre_q(20, 0.5)
    np.testing.assert_allclose(q_osc.values, ref_osc, atol=1e-14)

    # Singularity at |x| == 1 raises ValueError
    with pytest.raises(ValueError, match="singularity"):
        LegendreQ.recurrence(5, at=1.0)
    with pytest.raises(ValueError, match="singularity"):
        LegendreQ.recurrence(5, at=-1.0)


@library(c="test_wigner_growth_lqn", within=1e-14)
def _lqn_lib_fn(k: int, x: float) -> float:
    return float(LegendreQ.recurrence(int(k), at=float(x)).values[int(k)])


@kernel
def _legendre_q_table(
    x: Arr[Fin[N_DIM], Real], out: Arr[Fin[N_DIM], Fin[P_DIM], Real]
):
    for i, k in out.dom:
        out[i, k] = _lqn_lib_fn(k, x[i])


def test_legendre_q_to_recurrence_guard_compile_and_lean() -> None:
    """LegendreQ integrates into derive().to_recurrence() with stability guard & C."""
    # Upward must be refused on |x| > 1
    with pytest.raises(DerivationRefusal, match="exponentially unstable"):
        derive(_legendre_q_table).to_recurrence(
            "out",
            "k",
            family=LegendreQ,
            direction="up",
            domain={"x": (1.5, 10.0), "n": (0, 15)},
        )

    # Auto/down lowers via backward Miller ratio (ACCURACY_RESCUE, 0 REFUTED)
    d_q = derive(_legendre_q_table).to_recurrence(
        "out",
        "k",
        family=LegendreQ,
        direction="auto",
        domain={"x": (1.2, 20.0)},
    )
    assert d_q.soundness_tier is SoundnessTier.ACCURACY_RESCUE
    assert d_q.steps[0].metadata["direction"] == "down"
    assert d_q.report().refuted_count == 0

    xs = np.array([1.2, 2.0, 5.0, 20.0])
    out = np.zeros((len(xs), 20))
    d_q.schedule(target="c").compiled()(x=xs, out=out)
    ref = LegendreQ.recurrence(19, at=xs, tol=1e-15).values
    rel_err = float(np.max(np.abs(out - ref) / np.abs(ref)))
    assert rel_err < 1e-14

    # verify="lean" builds a lanky.induction certificate when sympy is installed
    try:
        import sympy  # noqa: F401

        d_lean = derive(_legendre_q_table).to_recurrence(
            "out",
            "k",
            family=LegendreQ,
            domain={"x": (1.5, 5.0)},
            verify="lean",
        )
        uses = [f.provenance.get("lanky_certificate_uses", 0) for f in d_lean.facts]
        assert max(uses) >= 2
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# 3. #715: Per-point direction selection across 3-term families
# ---------------------------------------------------------------------------


def test_per_point_direction_selection_across_families() -> None:
    """Per-point direction, depth, amplification, and lost_digits for 5 families."""
    # SphericalBesselI switches direction PER POINT within a single call!
    pts_bi = np.array([0.5, 2.0, 20.0])
    bi = SphericalBesselI.recurrence(5, at=pts_bi, tol=1e-14)
    assert bi.directions == ("down", "down", "up")
    assert bi.start_depths[0] > 5 and bi.start_depths[1] > 5
    assert bi.start_depths[2] == 0
    assert bi.reports[0].upward_amplification > 1e8
    assert bi.reports[2].upward_amplification < 10.0
    try:
        from scipy.special import spherical_in

        ref_bi = np.array(
            [[spherical_in(k, float(x)) for k in range(6)] for x in pts_bi]
        )
        np.testing.assert_allclose(bi.values, ref_bi, rtol=1e-13, atol=0.0)
    except ImportError:
        pass

    # LegendreQ switches direction per point between |x| < 1 and |x| > 1
    lq_reps = analyze_point_direction(LegendreQ, 12, [0.4, 1.05, 5.0], tol=1e-15)
    assert isinstance(lq_reps, tuple) and len(lq_reps) == 3
    assert [r.direction for r in lq_reps] == ["up", "down", "down"]
    assert lq_reps[0].start_depth == 0
    assert lq_reps[1].start_depth > lq_reps[2].start_depth > 12

    # SphericalBesselK always prefers upward (0 lost digits)
    bk = SphericalBesselK.recurrence(10, at=[0.5, 2.0, 10.0], tol=1e-15)
    assert bk.directions == ("up", "up", "up")
    assert bk.start_depths == (0, 0, 0)
    assert bk.max_lost_digits == 0.0
    assert bk.reports[0].downward_amplification > 1e10
    try:
        from scipy.special import spherical_kn

        ref_bk = np.array(
            [[spherical_kn(k, float(x)) for k in range(11)] for x in [0.5, 2.0, 10.0]]
        )
        np.testing.assert_allclose(bk.values, ref_bk, rtol=1e-13, atol=0.0)
    except ImportError:
        pass

    # ChebyshevT and LegendreP choose upward across both [-1, 1] and |x| > 1
    for fam in (ChebyshevT, LegendreP):
        rep = fam.direction_at(10, 0.4)
        assert isinstance(rep, PointDirectionReport)
        assert rep.direction == "up"
        assert rep.start_depth == 0
        res_both = fam.recurrence(10, at=[-0.6, 0.3, 2.0], tol=1e-15)
        assert res_both.directions == ("up", "up", "up")
        assert res_both.reports[2].downward_amplification > 1e10


# ---------------------------------------------------------------------------
# 4. #715: Multi-index recurrence error-amplification growth(...)
# ---------------------------------------------------------------------------


@kernel
def _legendre_q_upward_kernel(x: Real, Q: Arr[Fin[16], Real]):
    for k in Q.dom:
        if k == 0:
            Q[k] = 0.5 * log((x + 1.0) / (x - 1.0))
        elif k == 1:
            Q[k] = x * Q[0] - 1.0
        else:
            Q[k] = ((2.0 * k - 1.0) * x * Q[k - 1] - (k - 1.0) * Q[k - 2]) / (1.0 * k)


@kernel
def _bessel_i_upward_kernel(x: Real, out: Arr[Fin[12], Real]):
    for k in out.dom:
        if k == 0:
            out[k] = sinh(x) / x
        elif k == 1:
            out[k] = (x * cosh(x) - sinh(x)) / (x * x)
        else:
            out[k] = out[k - 2] - ((2.0 * k - 1.0) / x) * out[k - 1]


@library(c="test_wigner_growth_sin", within=1e-14)
def _sin_lib_fn(k: int, x: float) -> float:
    return float(SphericalBesselI.recurrence(int(k), at=float(x)).values[int(k)])


@kernel
def _bessel_i_table(
    x: Arr[Fin[N_DIM], Real], out: Arr[Fin[N_DIM], Fin[P_DIM], Real]
):
    for i, k in out.dom:
        out[i, k] = _sin_lib_fn(k, x[i])


def test_growth_legendre_q_stable_downward_vs_unstable_upward() -> None:
    """growth() detects (x + sqrt(x^2-1))^{2n} blowup upward vs O(1) downward."""
    # Unstable upward LegendreQ at x = 1.5 and x = 2.0 (n = 15)
    for x_val in (1.5, 2.0):
        g_up = growth(_legendre_q_upward_kernel, wrt="Q", at=x_val)
        assert isinstance(g_up, GrowthReport)
        assert g_up.worst is not None
        assert isinstance(g_up.worst, GrowthHotspot)
        assert g_up.worst.target == "Q"
        assert g_up.worst.index == (15,)
        assert len(g_up.steps) == 16
        xi = x_val + math.sqrt(x_val * x_val - 1.0)
        asym = xi ** (2 * 15)
        # Exact ratio P_15(x)*Q_0(x)/Q_15(x) is Theta((x + sqrt(x^2-1))^{2*15})
        assert 0.05 * asym < g_up.max_factor < 20.0 * asym
        assert abs(g_up.lost_digits - math.log10(g_up.max_factor)) < 1e-9
        assert "Q" in g_up.summary()

    # Stable downward Miller LegendreQ via to_recurrence
    d_down = derive(_legendre_q_table).to_recurrence(
        "out", "k", family=LegendreQ, domain={"x": (1.5, 10.0)}
    )
    g_down = growth(d_down, wrt="out", at=2.0, sizes={"P_DIM": 16})
    assert g_down.max_factor < 2.0
    assert g_down.lost_digits < 0.5


def test_growth_spherical_bessel_i_upward_vs_miller_downward() -> None:
    """growth() separates unstable upward i_n (n > x) from stable Miller downward."""
    g_up = growth(_bessel_i_upward_kernel, wrt="out", at=0.5)
    assert g_up.max_factor > 1e20
    assert g_up.lost_digits > 20.0
    assert g_up.worst is not None
    assert g_up.worst.target == "out"
    assert g_up.worst.index == (11,)

    # Same upward kernel at large x = 50 (n < x): much smaller growth
    g_up_large_x = growth(_bessel_i_upward_kernel, wrt="out", at=50.0)
    assert g_up_large_x.lost_digits < 1.5

    # Downward Miller recurrence at x = 0.5: O(1) amplification, ~0 lost digits
    d_bi = derive(_bessel_i_table).to_recurrence(
        "out",
        "k",
        family=SphericalBesselI,
        domain={"x": (0.4, 3.0), "n": (0, 11)},
    )
    g_down = growth(d_bi, wrt="out", at=0.5, sizes={"P_DIM": 12})
    assert g_down.max_factor < 2.0
    assert g_down.lost_digits < 0.5


@kernel
def _euler_volume_rows_coupled_2d(
    xi: Real,
    a: Arr[Fin[6], Fin[6], Real],
    b: Arr[Fin[6], Fin[6], Real],
    c: Arr[Fin[6], Fin[6], Real],
):
    """Coupled 2-index, 3-target linear recurrence (modeled on #715 use case)."""
    for m in Fin.loop(6):
        for n in Fin.loop(6):
            if m == 0 and n == 0:
                a[0, 0] = 0.5 * log((xi + 1.0) / (xi - 1.0))
                b[0, 0] = 1.0 / xi
                c[0, 0] = 1.0 / (xi * xi)
            elif m == 0:
                # Row a subtracts coupled b (amplifying); b, c contract smoothly
                a[0, n] = xi * a[0, n - 1] - b[0, n - 1]
                b[0, n] = (b[0, n - 1] + 0.25 * c[0, n - 1]) / xi
                c[0, n] = c[0, n - 1] / (xi + 1.0)
            elif n == 0:
                a[m, 0] = xi * a[m - 1, 0] - c[m - 1, 0]
                b[m, 0] = (b[m - 1, 0] + 0.5 * c[m - 1, 0]) / xi
                c[m, 0] = c[m - 1, 0] / (xi + 1.0)
            else:
                a[m, n] = (
                    xi * a[m - 1, n]
                    - 0.5 * a[m, n - 1]
                    - b[m, n - 1]
                    - 0.25 * c[m - 1, n - 1]
                )
                b[m, n] = (0.5 * b[m - 1, n] + 0.5 * b[m, n - 1]) / xi
                c[m, n] = (0.25 * c[m - 1, n] + 0.25 * c[m, n - 1]) / xi


@kernel
def _coupled_3d_volume_table(xi: Real, V: Arr[Fin[5], Fin[5], Fin[5], Real]):
    """Coupled 3-index linear recurrence V[i, j, k] with alternating amplification."""
    for i in Fin.loop(5):
        for j in Fin.loop(5):
            for k in Fin.loop(5):
                if i == 0 and j == 0 and k == 0:
                    V[0, 0, 0] = 1.0 / xi
                elif i == 0 and j == 0:
                    V[0, 0, k] = V[0, 0, k - 1] / (xi + 1.0)
                elif i == 0 and k == 0:
                    V[0, j, 0] = V[0, j - 1, 0] / (xi + 1.0)
                elif j == 0 and k == 0:
                    V[i, 0, 0] = V[i - 1, 0, 0] / (xi + 1.0)
                elif i == 0:
                    V[0, j, k] = xi * V[0, j - 1, k] - V[0, j, k - 1]
                elif j == 0:
                    V[i, 0, k] = xi * V[i - 1, 0, k] - V[i, 0, k - 1]
                elif k == 0:
                    V[i, j, 0] = xi * V[i - 1, j, 0] - V[i, j - 1, 0]
                else:
                    V[i, j, k] = (
                        xi * V[i - 1, j, k]
                        - V[i, j - 1, k]
                        - V[i, j, k - 1]
                    )


@kernel
def _stable_3d_volume_table(xi: Real, V: Arr[Fin[5], Fin[5], Fin[5], Real]):
    """Strictly positive contracting 3-index linear recurrence V[i, j, k]."""
    for i in Fin.loop(5):
        for j in Fin.loop(5):
            for k in Fin.loop(5):
                if i == 0 and j == 0 and k == 0:
                    V[0, 0, 0] = 1.0
                elif i == 0 and j == 0:
                    V[0, 0, k] = V[0, 0, k - 1] / (xi + 1.0)
                elif i == 0 and k == 0:
                    V[0, j, 0] = V[0, j - 1, 0] / (xi + 1.0)
                elif j == 0 and k == 0:
                    V[i, 0, 0] = V[i - 1, 0, 0] / (xi + 1.0)
                elif i == 0:
                    V[0, j, k] = (V[0, j - 1, k] + V[0, j, k - 1]) / (2.0 * xi)
                elif j == 0:
                    V[i, 0, k] = (V[i - 1, 0, k] + V[i, 0, k - 1]) / (2.0 * xi)
                elif k == 0:
                    V[i, j, 0] = (V[i - 1, j, 0] + V[i, j - 1, 0]) / (2.0 * xi)
                else:
                    V[i, j, k] = (
                        V[i - 1, j, k] + V[i, j - 1, k] + V[i, j, k - 1]
                    ) / (3.0 * xi)


def test_growth_coupled_2d_and_3d_multi_index_recurrences() -> None:
    """growth() works on coupled 2-index (a, b, c) and 3-index V[i, j, k] tables."""
    # Exact #715 call pattern: growth(euler_volume_rows, wrt=("a", "b", "c"), at=xi)
    xi = np.array([1.5, 2.5, 4.0])
    g2 = growth(_euler_volume_rows_coupled_2d, wrt=("a", "b", "c"), at=xi)
    assert g2.targets == ("a", "b", "c")
    assert set(g2.factors.keys()) == {"a", "b", "c"}
    assert g2["a"] == g2.factors["a"]
    assert g2.per_point_factors["a"].shape == (3,)
    # Coupled `a` has cancellations; positive contracting `b` and `c` stay ~O(1)
    assert g2.factors["a"] > g2.factors["b"]
    assert g2.factors["b"] < 2.0
    assert g2.factors["c"] < 2.0
    assert g2.worst is not None
    assert g2.worst.target == "a"
    assert len(g2.worst.index) == 2
    assert len(g2.steps) == 3 * 36 * 3  # 3 points * 36 cells * 3 targets

    # Coupled 3-index unstable vs stable volume table
    g3_bad = growth(_coupled_3d_volume_table, wrt="V", at=2.0)
    g3_ok = growth(_stable_3d_volume_table, wrt="V", at=2.0)
    assert g3_bad.worst is not None and len(g3_bad.worst.index) == 3
    assert g3_ok.worst is not None and len(g3_ok.worst.index) == 3
    assert g3_ok.max_factor < 1.5
    assert g3_ok.lost_digits < 0.2
    assert g3_bad.max_factor > g3_ok.max_factor

    # Unit perturbation mode (raw Jacobian sensitivity |G_{t,s}|)
    g3_unit = growth(
        _coupled_3d_volume_table, wrt="V", at=2.0, perturbation="unit"
    )
    assert g3_unit.perturbation == "unit"
    assert g3_unit.max_factor > 10.0


# ---------------------------------------------------------------------------
# 5. Lazy-import boundary verification
# ---------------------------------------------------------------------------


def test_lazy_import_boundary_with_legendre_q_and_growth() -> None:
    """Importing loopty.derive, LegendreQ, and growth loads zero heavy deps."""
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    probe = f"""import sys
sys.path.insert(0, {src_dir!r})
import loopty
import loopty.derive
from loopty.derive import (
    LegendreQ,
    growth,
    GrowthReport,
    PointDirectionReport,
    PointRecurrenceResult,
    analyze_point_direction,
)
heavy = ('loopy', 'islpy', 'numpy', 'pyopencl', 'lanky', 'sympy', 'scipy', 'mpmath')
loaded = [m for m in heavy if m in sys.modules]
assert not loaded, f"unexpected eager imports: {{loaded}}"
"""
    subprocess.run([sys.executable, "-c", probe], check=True)
