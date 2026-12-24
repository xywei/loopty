"""Tests for ``loopty.derive.series``: DLMF & Numerical Recipes transforms.

Compiles and executes every transform via Loopty's Native C backend, asserting
``0 REFUTED`` ISL obligations, native-vs-compiled parity, certified error bounds,
and DLMF/NR accuracy stress tests against ``scipy.special`` and exact identities.
"""

from __future__ import annotations

import math
import subprocess
import sys

import numpy as np
import pytest

sp = pytest.importorskip("scipy.special")

from loopty import Arr, Schedule  # noqa: E402
from loopty.backends.executor import LoopyExecutor, emit_code  # noqa: E402
from loopty.derive.series import (  # noqa: E402
    DERIVE_METHODS,
    IntervalGuard,
    RegimeSpec,
    SeriesDerivationResult,
    SeriesRefusal,
    accelerate,
    agm_reduce,
    bessel_j_olver,
    bessel_ratio_cf,
    carlson_rf,
    continued_fraction,
    de_quadrature,
    derive_erfc_stitched,
    derive_exp1_stitched,
    economize,
    erfc_cf,
    exp1_cf,
    horner_with_derivs,
    incomplete_beta_cf,
    incomplete_gamma_cf,
    olver_recurrence,
    real_fft_pack,
    spherical_bessel_i_olver,
    stitch_regimes,
    two_real_fft,
)

pytest.importorskip("loopy")


def _assert_verified(
    res: SeriesDerivationResult,
    expected_tier: str | None = None,
    *,
    verified: bool = False,
) -> None:
    """``verified`` is false where the formula is from the literature and assumed."""
    assert res.verified is verified
    assert res.refuted_count == 0
    assert len(res.ledger_facts) > 0
    if expected_tier is not None:
        assert res.tier == expected_tier


# {{{ 1. Modified Lentz Continued Fractions (DLMF §3.10 / NR §5.2)


def test_continued_fraction_exp1_and_erfc_vs_scipy() -> None:
    # exp1_cf on x >= 1.5 (and even-contracted halving loop iterations!)
    res_e1 = continued_fraction(exp1_cf(), steps=90)
    _assert_verified(res_e1, "ACCURACY_RESCUE")
    code = emit_code(res_e1.kernel)
    assert "for (" in code and "1e-30" in code

    xs = np.array([1.2, 2.0, 5.0, 10.0, 25.0, 60.0], dtype=np.float64)
    out_c = res_e1.run(x=xs, out=np.zeros_like(xs))["out"]
    want = sp.exp1(xs)
    rel_err = np.max(np.abs(out_c - want) / np.abs(want))
    assert rel_err < 1e-13, f"exp1_cf rel_err={rel_err:.3e}"

    # Native parity
    out_nat = Arr.zeros(len(xs))
    res_e1.kernel(Arr.from_numpy(xs), out_nat)
    np.testing.assert_allclose(out_c, out_nat.numpy(), rtol=1e-14, atol=1e-30)

    # erfc_cf on x >= 2.0
    res_erfc = continued_fraction(erfc_cf(), steps=80)
    _assert_verified(res_erfc, "ACCURACY_RESCUE")
    xe = np.array([2.0, 3.0, 4.5, 6.0, 10.0], dtype=np.float64)
    out_erfc = res_erfc.run(x=xe, out=np.zeros_like(xe))["out"]
    want_erfc = sp.erfc(xe)
    rel_err_erfc = np.max(np.abs(out_erfc - want_erfc) / np.abs(want_erfc))
    assert rel_err_erfc < 1e-13, f"erfc_cf rel_err={rel_err_erfc:.3e}"


def test_continued_fraction_even_and_odd_contraction_exact_parity() -> None:
    # 20 uncontracted steps == 10 even-contracted steps (f_20)
    # 21 uncontracted steps == 10 odd-contracted steps (f_21)
    xs = np.array([1.0, 2.5, 6.0, 15.0], dtype=np.float64)
    r20 = continued_fraction(exp1_cf(), steps=20, contraction="none")
    r10_even = continued_fraction(exp1_cf(), steps=10, contraction="even")
    r21 = continued_fraction(exp1_cf(), steps=21, contraction="none")
    r10_odd = continued_fraction(exp1_cf(), steps=10, contraction="odd")
    for r in (r20, r10_even, r21, r10_odd):
        _assert_verified(r, "ACCURACY_RESCUE")

    y20 = r20.run(x=xs, out=np.zeros_like(xs))["out"]
    y10_e = r10_even.run(x=xs, out=np.zeros_like(xs))["out"]
    y21 = r21.run(x=xs, out=np.zeros_like(xs))["out"]
    y10_o = r10_odd.run(x=xs, out=np.zeros_like(xs))["out"]

    np.testing.assert_allclose(y10_e, y20, rtol=1e-13, atol=1e-18)
    np.testing.assert_allclose(y10_o, y21, rtol=1e-13, atol=1e-18)
    assert r10_even.metadata["effective_convergent_order"] == 20
    assert r10_odd.metadata["effective_convergent_order"] == 21


def test_continued_fraction_gamma_beta_bessel_recipes() -> None:
    # Upper regularized incomplete gamma Q(a, x)
    a_g = 3.5
    res_g = continued_fraction(incomplete_gamma_cf(a_g), steps=60)
    _assert_verified(res_g, "ACCURACY_RESCUE")
    xg = np.array([5.0, 8.0, 15.0, 30.0], dtype=np.float64)
    got_g = res_g.run(x=xg, out=np.zeros_like(xg))["out"]
    want_g = sp.gammaincc(a_g, xg)
    np.testing.assert_allclose(got_g, want_g, rtol=1e-13)

    # Regularized incomplete beta I_x(a, b)
    a_b, b_b = 2.5, 4.0
    res_b = continued_fraction(incomplete_beta_cf(a_b, b_b), steps=60)
    _assert_verified(res_b, "ACCURACY_RESCUE")
    xb = np.array([0.05, 0.15, 0.3, 0.4], dtype=np.float64)
    got_b = res_b.run(x=xb, out=np.zeros_like(xb))["out"]
    want_b = sp.betainc(a_b, b_b, xb)
    np.testing.assert_allclose(got_b, want_b, rtol=1e-12)

    # Bessel ratio J_nu(x) / J_{nu-1}(x)
    nu = 5.0
    res_j = continued_fraction(bessel_ratio_cf(nu), steps=50)
    _assert_verified(res_j, "ACCURACY_RESCUE")
    xj = np.array([0.5, 1.5, 3.0, 8.0], dtype=np.float64)
    got_j = res_j.run(x=xj, out=np.zeros_like(xj))["out"]
    want_j = sp.jv(nu, xj) / sp.jv(nu - 1.0, xj)
    np.testing.assert_allclose(got_j, want_j, rtol=1e-13)


# }}}


# {{{ 2. Chebyshev Economization (NR §5.11 / DLMF §3.11)


@pytest.mark.parametrize("eval_mode", ["clenshaw", "horner"])
def test_economize_reduces_degree_with_certified_linf_bound(eval_mode: str) -> None:
    # Degree-18 Maclaurin polynomial for exp(x) on [-1, 1]
    coeffs = [1.0 / math.factorial(k) for k in range(19)]
    tol = 1e-8
    res = economize(coeffs, domain=(-1.0, 1.0), tol=tol, eval_mode=eval_mode)
    _assert_verified(res, "BOUNDED_APPROX")

    deg_before = res.metadata["degree_before"]
    deg_after = res.metadata["degree_after"]
    assert deg_before == 18
    assert deg_after <= 11  # Significant degree reduction!
    assert res.max_error_bound <= tol

    # Evaluate original polynomial and economized compiled C kernel on dense grid
    xs = np.linspace(-1.0, 1.0, 501, dtype=np.float64)
    got = res.run(x=xs, out=np.zeros_like(xs))["out"]
    # Exact original degree-18 polynomial
    orig = np.zeros_like(xs)
    for c in reversed(coeffs):
        orig = orig * xs + c
    actual_max_err = float(np.max(np.abs(got - orig)))
    assert actual_max_err <= res.max_error_bound + 1e-14
    assert actual_max_err <= tol

    # Also test shifted/scaled interval [0, 2]
    res_shifted = economize(coeffs, domain=(0.0, 2.0), tol=1e-6, eval_mode=eval_mode)
    _assert_verified(res_shifted, "BOUNDED_APPROX")
    assert res_shifted.metadata["degree_after"] < 18
    x2 = np.linspace(0.0, 2.0, 201, dtype=np.float64)
    got2 = res_shifted.run(x=x2, out=np.zeros_like(x2))["out"]
    orig2 = np.zeros_like(x2)
    for c in reversed(coeffs):
        orig2 = orig2 * x2 + c
    assert float(np.max(np.abs(got2 - orig2))) <= res_shifted.max_error_bound + 1e-13


# }}}


# {{{ 3. Horner with Simultaneous Derivatives (NR §5.3)


def test_horner_with_derivs_exact_vs_symbolic_derivatives() -> None:
    # p(x) = 3 - 2x + 5x^2 - 0.5x^3 + 4x^4 - x^5 + 0.25x^6
    coeffs = [3.0, -2.0, 5.0, -0.5, 4.0, -1.0, 0.25]
    order = 4
    res = horner_with_derivs(coeffs, order=order)
    _assert_verified(res, "EXACT")
    assert res.max_error_bound == 0.0

    xs = np.array([-2.5, -1.0, 0.0, 0.75, 1.5, 3.0], dtype=np.float64)
    got = res.run(x=xs, out=np.zeros((len(xs), order + 1), dtype=np.float64))["out"]

    # Independent polynomial derivatives via numpy.polynomial.polynomial
    from numpy.polynomial import polynomial as poly

    cur = np.array(coeffs, dtype=np.float64)
    for k in range(order + 1):
        want_k = poly.polyval(xs, cur)
        np.testing.assert_allclose(got[:, k], want_k, rtol=1e-13, atol=1e-13)
        cur = poly.polyder(cur)


# }}}


# {{{ 4. Sequence & Series Convergence Acceleration (DLMF §3.9 / NR §5.1, §5.3)


def test_accelerate_euler_wynn_aitken_levin_richardson() -> None:
    # 1. Euler / van Wijngaarden transform on ln(2) and pi/4
    m_euler = 24
    terms_ln2 = np.array([[((-1.0) ** k) / (k + 1.0) for k in range(m_euler)]])
    terms_pi4 = np.array([[((-1.0) ** k) / (2.0 * k + 1.0) for k in range(m_euler)]])
    res_euler = accelerate("euler", n_terms=m_euler, input_kind="terms")
    _assert_verified(res_euler, "ACCURACY_RESCUE")

    got_ln2 = float(res_euler.run(seq=terms_ln2, out=np.zeros(1))["out"][0])
    got_pi4 = float(res_euler.run(seq=terms_pi4, out=np.zeros(1))["out"][0])
    naive_ln2_err = abs(float(np.sum(terms_ln2)) - math.log(2.0))
    euler_ln2_err = abs(got_ln2 - math.log(2.0))
    assert euler_ln2_err < 1e-11, f"euler ln2 err={euler_ln2_err:.3e}"
    assert (
        naive_ln2_err / euler_ln2_err > 1e9
    )  # Dramatic acceleration vs naive 24 terms!
    assert abs(got_pi4 - math.pi / 4.0) < 1e-11

    # 2. Wynn epsilon-algorithm on ln(2) and pi/4 (15 terms -> ~1e-12 vs naive ~3e-2)
    m_wynn = 15
    seq_w = np.array(
        [
            [((-1.0) ** k) / (k + 1.0) for k in range(m_wynn)],
            [((-1.0) ** k) / (2.0 * k + 1.0) for k in range(m_wynn)],
        ],
        dtype=np.float64,
    )
    res_wynn = accelerate("wynn", n_terms=m_wynn, input_kind="terms")
    _assert_verified(res_wynn, "ACCURACY_RESCUE")
    got_w = res_wynn.run(seq=seq_w, out=np.zeros(2))["out"]
    assert abs(got_w[0] - math.log(2.0)) < 1e-10
    assert abs(got_w[1] - math.pi / 4.0) < 1e-9

    # 3. Aitken Delta^2 (iterated) on geometric/alternating sequence
    m_ait = 9
    s_ln2 = np.cumsum([((-1.0) ** k) / (k + 1.0) for k in range(m_ait)])[None, :]
    res_ait = accelerate(
        "aitken", n_terms=m_ait, input_kind="partial_sums", aitken_order=3
    )
    _assert_verified(res_ait, "ACCURACY_RESCUE")
    got_ait = float(res_ait.run(seq=s_ln2, out=np.zeros(1))["out"][0])
    assert abs(got_ait - math.log(2.0)) < 1e-6
    assert abs(got_ait - math.log(2.0)) < 1e-4 * abs(s_ln2[0, -1] - math.log(2.0))

    # 4. Levin u-transform on slowly convergent zeta(2) = sum_{k>=1} 1/k^2 = pi^2 / 6
    m_levin = 12
    terms_z2 = np.array([[1.0 / ((k + 1.0) ** 2) for k in range(m_levin)]])
    res_levin = accelerate("levin_u", n_terms=m_levin, input_kind="terms")
    _assert_verified(res_levin, "ACCURACY_RESCUE")
    got_z2 = float(res_levin.run(seq=terms_z2, out=np.zeros(1))["out"][0])
    target_z2 = math.pi**2 / 6.0
    naive_z2_err = abs(float(np.sum(terms_z2)) - target_z2)
    levin_z2_err = abs(got_z2 - target_z2)
    assert levin_z2_err < 1e-10, f"Levin u err={levin_z2_err:.3e}"
    assert naive_z2_err / levin_z2_err > 1e9  # 12 terms beat 10^10 naive terms!

    # 5. Richardson / Romberg extrapolation on trapezoid for int_0^1 exp(x) dx = e - 1
    m_rich = 6
    trap = []
    for k in range(m_rich):
        n_sub = 2**k
        grid = np.linspace(0.0, 1.0, n_sub + 1)
        y = np.exp(grid)
        h = 1.0 / n_sub
        trap.append(h * (0.5 * y[0] + np.sum(y[1:-1]) + 0.5 * y[-1]))
    res_rich = accelerate(
        "richardson", n_terms=m_rich, input_kind="partial_sums", ratio=2.0, power=2
    )
    _assert_verified(res_rich, "ACCURACY_RESCUE")
    got_rich = float(res_rich.run(seq=np.array([trap]), out=np.zeros(1))["out"][0])
    exact_int = math.e - 1.0
    assert abs(got_rich - exact_int) < 1e-14
    assert abs(trap[-1] - exact_int) > 1e-5  # Unaccelerated trapezoid is > 1e-5 off!


def test_accelerate_generator_mode() -> None:
    # Generator mode: van Wijngaarden Euler transform of ln(1 + x)
    res = accelerate(
        "euler",
        n_terms=24,
        term_fn=lambda k, x: ((-1.0) ** int(k)) * (x ** (int(k) + 1)) / (k + 1.0),
    )
    _assert_verified(res, "ACCURACY_RESCUE")
    xs = np.array([0.2, 0.5, 0.9, 1.0], dtype=np.float64)
    got = res.run(x=xs, out=np.zeros_like(xs))["out"]
    np.testing.assert_allclose(got, np.log1p(xs), rtol=1e-11)


# }}}


# {{{ 5. Verified Piecewise Regime Stitching (DLMF Ch. 2-3 / NR Ch. 6 / Herbie)


@pytest.mark.parametrize("mode", ["branchless", "fast_path"])
def test_stitch_regimes_exp1_3_textbook_regimes(mode: str) -> None:
    res = derive_exp1_stitched(domain=(1e-6, 100.0), tol=1e-13, mode=mode)
    _assert_verified(res, "BOUNDED_APPROX", verified=True)
    assert res.max_error_bound < 1e-13
    assert len(res.metadata["regimes"]) == 3

    code = emit_code(res.kernel)
    assert " ? " in code  # Branchless select in C!

    xs = np.concatenate(
        [
            np.geomspace(1e-6, 1.0, 25),
            np.array([0.999999, 1.0, 1.000001, 37.999999, 38.0, 38.000001]),
            np.geomspace(1.01, 100.0, 40),
        ]
    )
    got = res.run(x=xs, out=np.zeros_like(xs))["out"]
    want = sp.exp1(xs)
    rel_err = float(np.max(np.abs(got - want) / np.abs(want)))
    assert rel_err < 1e-13, f"stitched exp1 rel_err={rel_err:.3e}"

    if mode == "fast_path":
        guards = res.metadata["guards"]
        dispatch = res.metadata["dispatch"]
        assert len(guards) == 3
        # Verify IntervalGuard matches homogeneous arrays in each regime
        x_small = np.linspace(1e-5, 0.8, 16)
        x_mid = np.linspace(2.0, 30.0, 16)
        x_large = np.linspace(40.0, 90.0, 16)
        assert guards[0].eval_runtime({"x": x_small}) is True
        assert guards[0].eval_runtime({"x": x_mid}) is False
        assert guards[1].eval_runtime({"x": x_mid}) is True
        assert guards[2].eval_runtime({"x": x_large}) is True
        # CompiledDispatch selects the right specialized branch and runs cleanly
        compiled_disp = dispatch.compiled()
        assert compiled_disp.select_branch({"x": x_small})[0] == "power_series"
        assert compiled_disp.select_branch({"x": x_mid})[0] == "modified_lentz_cf"
        assert compiled_disp.select_branch({"x": x_large})[0] == "asymptotic_expansion"
        assert compiled_disp.select_branch({"x": xs})[0] == "fallback"
        for arr in (x_small, x_mid, x_large, xs):
            out_d = compiled_disp(x=arr, out=np.zeros_like(arr))["out"]
            want_d = sp.exp1(arr)
            assert float(np.max(np.abs(out_d - want_d) / np.abs(want_d))) < 1e-13

        # Verify IntervalGuard works with Schedule.fast_path directly
        g = IntervalGuard("x", 1.0, 38.0)
        fp_sched = Schedule(res.kernel).fast_path(
            g, lambda s: s, verify_equivalence=False
        )
        fp_compiled = fp_sched.compiled()
        out_fp = fp_compiled(x=x_mid, out=np.zeros_like(x_mid))["out"]
        np.testing.assert_allclose(out_fp, sp.exp1(x_mid), rtol=1e-13)


def test_stitch_regimes_erfc_showcase() -> None:
    res = derive_erfc_stitched(domain=(0.0, 20.0), tol=1e-13)
    _assert_verified(res, "BOUNDED_APPROX", verified=True)
    xs = np.concatenate(
        [
            np.linspace(0.0, 1.5, 16),
            np.linspace(1.5, 6.5, 20),
            np.linspace(6.5, 20.0, 20),
        ]
    )
    got = res.run(x=xs, out=np.zeros_like(xs))["out"]
    want = sp.erfc(xs)
    rel_err = float(np.max(np.abs(got - want) / np.abs(want)))
    assert rel_err < 1e-13, f"stitched erfc rel_err={rel_err:.3e}"


def test_stitch_regimes_refuses_gap_and_under_accurate_regime() -> None:
    # 1. Domain gap must raise SeriesRefusal
    gapped = [
        ((0.0, 1.0), lambda x: x),
        ((1.5, 3.0), lambda x: x),
    ]
    with pytest.raises(SeriesRefusal, match="gap"):
        stitch_regimes(gapped, domain=(0.0, 3.0), tol=1e-6, reference=lambda x: x)

    # 2. Under-accurate regime (1-term Taylor for exp on [0, 1]) raises SeriesRefusal
    inaccurate = [
        RegimeSpec(0.0, 1.0, lambda x: 1.0 + x, name="linear_exp"),
    ]
    with pytest.raises(SeriesRefusal, match="exceeds tol"):
        stitch_regimes(
            inaccurate,
            domain=(0.0, 1.0),
            tol=1e-4,
            reference=math.exp,
            error_mode="abs",
        )


# }}}


# {{{ 6. Miller-Olver Recurrence Solver (DLMF §3.6(v))


def test_olver_bessel_j_and_spherical_i_vs_upward_blowup() -> None:
    # 1. Bessel J_n(x), n=0..20 across [0.5, 6.0], including J_0 zero (~2.4048)!
    max_order = 20
    res_j = bessel_j_olver(max_order=max_order, domain=(0.5, 6.0), tol=1e-13)
    _assert_verified(res_j, "ACCURACY_RESCUE")
    assert res_j.metadata["olver_N"] > max_order

    xs = np.array([0.5, 1.0, 2.404825557695773, 4.0, 6.0], dtype=np.float64)
    got_j = res_j.run(x=xs, out=np.zeros((len(xs), max_order + 1)))["out"]
    for idx, xv in enumerate(xs):
        want = np.array([sp.jv(k, xv) for k in range(max_order + 1)])
        err = float(np.max(np.abs(got_j[idx] - want)))
        assert err < 1e-13, f"Olver J_n({xv}) err={err:.3e}"

    # Demonstrate naive upward recurrence explodes on J_n(1.0) for n=20!
    x_test = 1.0
    up = [float(sp.jv(0, x_test)), float(sp.jv(1, x_test))]
    for k in range(1, max_order):
        up.append((2.0 * k / x_test) * up[k] - up[k - 1])
    naive_err = abs(up[max_order] - float(sp.jv(max_order, x_test)))
    assert naive_err > 1e5  # Catastrophic upward instability!

    # 2. Modified spherical Bessel i_n(x) for n = 0..15 across x in [0.3, 5.0]
    m_i = 15
    res_i = spherical_bessel_i_olver(max_order=m_i, domain=(0.3, 5.0), tol=1e-13)
    _assert_verified(res_i, "ACCURACY_RESCUE")
    xi = np.array([0.3, 1.0, 2.5, 5.0], dtype=np.float64)
    got_i = res_i.run(x=xi, out=np.zeros((len(xi), m_i + 1)))["out"]
    for idx, xv in enumerate(xi):
        want_i = np.array([sp.spherical_in(k, xv) for k in range(m_i + 1)])
        err_i = float(np.max(np.abs(got_i[idx] - want_i)))
        assert err_i < 1e-13, f"Olver i_n({xv}) err={err_i:.3e}"

    # Verify upward recurrence also explodes catastrophically on i_n(0.5)
    x_i = 0.5
    up_i = [float(sp.spherical_in(0, x_i)), float(sp.spherical_in(1, x_i))]
    for k in range(1, m_i):
        up_i.append(up_i[k - 1] - ((2.0 * k + 1.0) / x_i) * up_i[k])
    exact_i15 = float(sp.spherical_in(m_i, x_i))
    assert abs(up_i[m_i] - exact_i15) > 1e3
    assert abs(up_i[m_i] - exact_i15) / abs(exact_i15) > 1e20

    # Refusal when max_N is too small to reach tol
    with pytest.raises(SeriesRefusal, match="Olver truncation failed"):
        olver_recurrence(
            a_fn=lambda k, x: -2.0 * k / x,
            b_fn=lambda k, x: 1.0,
            max_order=20,
            domain=(5.0, 10.0),
            normalization="neumann",
            tol=1e-14,
            max_N=22,
        )


# }}}


# {{{ 7. Quadratically Convergent AGM & Carlson Duplication (DLMF §19.8, §19.15)


def test_agm_and_carlson_rf_vs_scipy_ellipk() -> None:
    # 1. Gauss AGM -> K(m) = pi / (2 * AGM(1, sqrt(1 - m)))
    res_k = agm_reduce(steps=6, ellipk=True, max_ratio=1e3)
    _assert_verified(res_k, "BOUNDED_APPROX")
    assert res_k.max_error_bound < 1e-14

    ms = np.array([0.0, 0.01, 0.25, 0.5, 0.9, 0.99, 0.9999], dtype=np.float64)
    got_k = res_k.run(m=ms, out=np.zeros_like(ms))["out"]
    want_k = sp.ellipk(ms)
    np.testing.assert_allclose(got_k, want_k, rtol=1e-14)

    # Raw AGM(a, b)
    res_agm = agm_reduce(steps=6, ellipk=False)
    _assert_verified(res_agm, "BOUNDED_APPROX")
    a0 = np.array([1.0, 2.0, 5.0], dtype=np.float64)
    b0 = np.array([math.sqrt(2.0), 1.0, 0.5], dtype=np.float64)
    got_agm = res_agm.run(a0=a0, b0=b0, out=np.zeros_like(a0))["out"]
    # Gauss's constant: 1 / AGM(1, sqrt(2)) = 0.834626841674073186...
    assert abs(1.0 / got_agm[0] - 0.8346268416740732) < 1e-15

    # 2. Carlson R_F(x, y, z): K(m) = R_F(0, 1 - m, 1) in 5 steps (FP64 for m<=0.99)!
    res_rf = carlson_rf(steps=5, max_ratio=1e2)
    _assert_verified(res_rf, "BOUNDED_APPROX")
    ms_std = ms[:-1]
    got_rf_k = res_rf.run(
        x=np.zeros_like(ms_std),
        y=1.0 - ms_std,
        z=np.ones_like(ms_std),
        out=np.zeros_like(ms_std),
    )["out"]
    np.testing.assert_allclose(got_rf_k, sp.ellipk(ms_std), rtol=1e-14)

    # 6 steps hits full FP64 even at extreme aspect ratio m = 0.9999 (ratio 1e4)!
    res_rf6 = carlson_rf(steps=6, max_ratio=1e4)
    _assert_verified(res_rf6, "BOUNDED_APPROX")
    got_rf6 = res_rf6.run(
        x=np.zeros_like(ms),
        y=1.0 - ms,
        z=np.ones_like(ms),
        out=np.zeros_like(ms),
    )["out"]
    np.testing.assert_allclose(got_rf6, want_k, rtol=1e-14)

    # General Carlson R_F(x, y, z) symmetry + known identities:
    # R_F(x, x, x) = 1 / sqrt(x); R_F(1, 2, 0) = K(0.5) / sqrt(2)
    xv = np.array([4.0, 1.0, 2.0], dtype=np.float64)
    yv = np.array([4.0, 2.0, 0.0], dtype=np.float64)
    zv = np.array([4.0, 0.0, 1.0], dtype=np.float64)
    got_sym = res_rf.run(x=xv, y=yv, z=zv, out=np.zeros(3))["out"]
    assert abs(got_sym[0] - 0.5) < 1e-15
    assert abs(got_sym[1] - got_sym[2]) < 1e-15  # Permutation symmetry
    assert abs(got_sym[1] - float(sp.ellipk(0.5)) / math.sqrt(2.0)) < 1e-14


# }}}


# {{{ 8. Real-FFT Packing (NR §12.3) & Double-Exponential Quadrature (NR §4.5)


def test_real_fft_pack_exact_dft_parity() -> None:
    res = real_fft_pack()
    _assert_verified(res, "EXACT")
    assert res.max_error_bound == 0.0

    pack_k = res.metadata["pack_kernel"]
    unpack_k = res.metadata["unpack_kernel"]

    rng = np.random.default_rng(42)
    for n_pts in (16, 64, 128):
        m = n_pts // 2
        f = rng.standard_normal(n_pts).astype(np.float64)
        packed = LoopyExecutor().run(pack_k, f=f, h_re=np.zeros(m), h_im=np.zeros(m))
        H = np.fft.fft(packed["h_re"] + 1j * packed["h_im"])
        unpacked = LoopyExecutor().run(
            unpack_k,
            H_re=np.ascontiguousarray(H.real),
            H_im=np.ascontiguousarray(H.imag),
            F_re=np.zeros(m + 1),
            F_im=np.zeros(m + 1),
        )
        got = unpacked["F_re"] + 1j * unpacked["F_im"]
        want = np.fft.rfft(f)
        max_err = float(np.max(np.abs(got - want)))
        assert max_err < 1e-14, f"real_fft_pack N={n_pts} err={max_err:.3e}"


def test_two_real_fft_exact_dft_parity() -> None:
    res = two_real_fft()
    _assert_verified(res, "EXACT")
    assert res.max_error_bound == 0.0

    pack_k = res.metadata["pack_kernel"]
    unpack_k = res.metadata["unpack_kernel"]

    rng = np.random.default_rng(123)
    for n_pts in (17, 64, 128):
        f = rng.standard_normal(n_pts).astype(np.float64)
        g = rng.standard_normal(n_pts).astype(np.float64)
        packed = LoopyExecutor().run(
            pack_k, f=f, g=g, h_re=np.zeros(n_pts), h_im=np.zeros(n_pts)
        )
        H = np.fft.fft(packed["h_re"] + 1j * packed["h_im"])
        unpacked = LoopyExecutor().run(
            unpack_k,
            H_re=np.ascontiguousarray(H.real),
            H_im=np.ascontiguousarray(H.imag),
            F_re=np.zeros(n_pts),
            F_im=np.zeros(n_pts),
            G_re=np.zeros(n_pts),
            G_im=np.zeros(n_pts),
        )
        got_f = unpacked["F_re"] + 1j * unpacked["F_im"]
        got_g = unpacked["G_re"] + 1j * unpacked["G_im"]
        want_f = np.fft.fft(f)
        want_g = np.fft.fft(g)
        assert float(np.max(np.abs(got_f - want_f))) < 1e-14
        assert float(np.max(np.abs(got_g - want_g))) < 1e-14


def test_de_quadrature_singular_integrals_under_1e13() -> None:
    from loopty.math import log, sqrt

    # 1. int_{-1}^{1} (1 - x^2)^{-1/2} dx = pi (endpoint algebraic singularities!)
    res_pi = de_quadrature(
        lambda x, dl, dh: 1.0 / sqrt(dl * dh),
        domain=(-1.0, 1.0),
        n_nodes=45,
        t_max=3.7,
        pass_distances=True,
    )
    _assert_verified(res_pi, "BOUNDED_APPROX")
    got_pi = res_pi.metadata["evaluate"]()
    assert abs(got_pi - math.pi) < 1e-13, f"DE pi err={abs(got_pi - math.pi):.3e}"

    # 2. int_{0}^{1} ln(x) / sqrt(x) dx = -4 (logarithmic + algebraic singularity at 0!)
    res_log = de_quadrature(
        lambda x: log(x) / sqrt(x),
        domain=(0.0, 1.0),
        n_nodes=45,
        t_max=3.7,
        pass_distances=False,
    )
    _assert_verified(res_log, "BOUNDED_APPROX")
    got_log = res_log.metadata["evaluate"]()
    assert abs(got_log - (-4.0)) < 1e-13, f"DE log/sqrt err={abs(got_log + 4.0):.3e}"

    # 3. Batched parameterized singular integral: int_0^1 x^(p - 1) dx = 1 / p
    from loopty.math import pow as l_pow

    res_batch = de_quadrature(
        lambda x, p: l_pow(x, p - 1.0),
        domain=(0.0, 1.0),
        n_nodes=45,
        t_max=3.7,
        batched=True,
    )
    _assert_verified(res_batch, "BOUNDED_APPROX")
    ps = np.array([0.5, 0.75, 1.0, 2.0, 3.5], dtype=np.float64)
    got_batch = res_batch.metadata["evaluate"](ps)
    np.testing.assert_allclose(got_batch, 1.0 / ps, rtol=1e-13)


# }}}


# {{{ 9. Registry, lazy-import boundary, and Real-polymorphism


def test_derive_methods_registry_and_lazy_import_boundary() -> None:
    expected = {
        "continued_fraction",
        "economize",
        "horner_with_derivs",
        "accelerate",
        "stitch_regimes",
        "olver_recurrence",
        "agm_reduce",
        "carlson_rf",
        "real_fft_pack",
        "two_real_fft",
        "de_quadrature",
    }
    assert expected.issubset(DERIVE_METHODS.keys())
    for fn in DERIVE_METHODS.values():
        assert callable(fn)

    # Importing loopty.derive.series must not eagerly import heavy deps
    subprocess.run(
        [
            sys.executable,
            "-c",
            """import sys
import loopty.derive.series as s
for heavy in ("loopy", "islpy", "sympy", "scipy", "numpy"):
    assert heavy not in sys.modules, f"{heavy} eagerly imported!"
assert "continued_fraction" in s.DERIVE_METHODS
""",
        ],
        check=True,
    )


# }}}
