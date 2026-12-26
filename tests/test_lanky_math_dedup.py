# ruff: noqa: F821
"""Tests for deduplicating interval arithmetic & math bounds into ``lanky`` (#963)."""

from __future__ import annotations

import math
from fractions import Fraction

import lanky.intervals as li
import lanky.known as lk
import numpy as np
import pytest
from lanky.ledger import Status

from loopty import Arr, Fin, Real, derive, kernel, reduce_sum, table
from loopty.derive import approx, structured, tricks
from loopty.derive.accuracy import (
    _exact_fma_scalar,
    equilibrate,
    equilibrate_operator,
    equilibrate_operator_pair,
)
from loopty.derive.approx import (
    Interval,
    certify_max_error,
    certify_polynomial_rounding,
    minimax_approx,
    newton_refine,
    pade_approx,
)
from loopty.derive.recurrence import FourierCosSin, SphericalBesselI
from loopty.ir.library import library
from loopty.math import cos, exp, sqrt, tanh


@library(c="dedup_test_spherical_in", within=1e-14)
def spherical_in(k: int, x: float) -> float:
    from scipy.special import spherical_in as sp_spherical_in

    return float(sp_spherical_in(k, x))


@kernel
def k_exp(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
    for i in out.dom:
        out[i] = exp(x[i])


@kernel
def k_tanh(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
    for i in out.dom:
        out[i] = tanh(x[i])


@kernel
def k_rsqrt(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
    for i in out.dom:
        out[i] = 1.0 / sqrt(x[i])


@kernel
def k_poly(c: Arr[Fin[p], Real], x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
    for i in out.dom:
        out[i] = reduce_sum(c[k] * x[i] ** k for k in c.dom)


@kernel
def k_cheb_sum(c: Arr[Fin[p], Real], x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
    for i in out.dom:
        out[i] = reduce_sum(c[k] * cos(k * x[i]) for k in c.dom)


@kernel
def k_sph_i(x: Arr[Fin[n], Real], out: Arr[Fin[n], Fin[p], Real]):
    for i, k in out.dom:
        out[i, k] = spherical_in(k, x[i])


@kernel
def k_givens(
    a: Arr[Fin[n], Real],
    b: Arr[Fin[n], Real],
    c: Arr[Fin[n], Real],
    s: Arr[Fin[n], Real],
    r: Arr[Fin[n], Real],
):
    for i in a.dom:
        r[i] = sqrt(a[i] * a[i] + b[i] * b[i])
        c[i] = a[i] / r[i]
        s[i] = b[i] / r[i]


# ---------------------------------------------------------------------------
# 1. Exact Fraction / lanky.intervals soundness & API boundary
# ---------------------------------------------------------------------------


def test_interval_delegates_to_lanky_intervals_with_exact_fractions() -> None:
    assert "_FloatHintInterval" not in approx.__all__

    a = Interval(Fraction(1, 3), Fraction(1, 2))
    assert a.lo_exact == Fraction(1, 3)
    assert a.hi_exact == Fraction(1, 2)
    assert Fraction(a.lo) <= a.lo_exact <= a.hi_exact <= Fraction(a.hi)

    lanky_iv = a.as_lanky()
    assert isinstance(lanky_iv, li.Interval)
    assert lanky_iv.lo == Fraction(1, 3)
    assert lanky_iv.hi == Fraction(1, 2)

    # Minkowski subtraction must NOT collapse independent equal enclosures to 0
    diff = a - a
    assert diff.lo_exact <= Fraction(-1, 6)
    assert diff.hi_exact >= Fraction(1, 6)

    # Point intervals unwrap to exact Fractions in as_lanky()
    pt = Interval.point(Fraction(5, 7))
    assert pt.as_lanky() == Fraction(5, 7)

    # Round-trip from lanky.intervals.Interval (128-bit exact enclosure of e)
    exp_iv = Interval.from_lanky(li.exp_value(Fraction(1)))
    e_series = sum((Fraction(1, math.factorial(k)) for k in range(50)), Fraction(0))
    assert exp_iv.lo_exact < e_series < exp_iv.hi_exact
    assert exp_iv.hi_exact - exp_iv.lo_exact < Fraction(1, 1 << 120)
    assert exp_iv.lo <= math.e <= exp_iv.hi


@pytest.mark.parametrize(
    ("name", "point"),
    [
        ("exp", Fraction(3, 5)),
        ("log", Fraction(7, 4)),
        ("sin", Fraction(5, 4)),
        ("cos", Fraction(5, 4)),
        ("tanh", Fraction(3, 4)),
        ("sigmoid", Fraction(-2, 3)),
        ("gelu", Fraction(-3, 4)),
        ("erf", Fraction(4, 3)),
        ("atan", Fraction(5, 3)),
        ("erfcx", Fraction(7, 1)),
        ("rcp", Fraction(3, 2)),
        ("rsqrt", Fraction(5, 2)),
        ("cbrt", Fraction(7, 3)),
    ],
)
def test_builtin_dual_enclosures_contain_exact_values(
    name: str, point: Fraction
) -> None:
    scalar_fn, dual_fn = approx._builtin_dual(name)
    iv = Interval(point - Fraction(1, 64), point + Fraction(1, 64))
    jet_iv = dual_fn(iv)
    jet_pt = dual_fn(Interval.point(point))

    # Point enclosure must lie strictly inside interval enclosure
    assert jet_iv.val.lo_exact <= jet_pt.val.lo_exact
    assert jet_pt.val.hi_exact <= jet_iv.val.hi_exact

    # Reference float64 value must agree with exact point enclosure to ~1e-14
    ref = scalar_fn(float(point))
    assert abs(float(jet_pt.val.mid_exact) - ref) <= 1e-13 * max(1.0, abs(ref))
    assert jet_iv.val.lo <= ref + 1e-14
    assert ref - 1e-14 <= jet_iv.val.hi


def test_certify_max_error_removes_libm_ulp_trust_gap() -> None:
    dk_h, ev_h = minimax_approx(
        k_exp, func="exp", domain=(-1.0, 1.0), tol=1e-7, eval_scheme="horner"
    )
    dk_e, ev_e = minimax_approx(
        k_exp, func="exp", domain=(-1.0, 1.0), tol=1e-7, eval_scheme="estrin"
    )

    for dk, ev, scheme, ref_name in (
        (dk_h, ev_h, "horner", "lanky.known.horner_rounding_bound"),
        (dk_e, ev_e, "estrin", "lanky.known.estrin_rounding_bound"),
    ):
        assert ev.verified
        assert ev.higham_report["certification_method"] == "lanky.intervals"
        assert isinstance(ev.higham_report["exact_bound_fraction"], Fraction)
        assert isinstance(ev.higham_report["rounding_bound_exact"], Fraction)
        assert isinstance(ev.higham_report["total_error_bound_exact"], Fraction)
        assert (
            ev.higham_report["total_error_bound_exact"]
            == ev.higham_report["exact_bound_fraction"]
            + ev.higham_report["rounding_bound_exact"]
        )

        # No unsound "trusts the math library to a few units in the last place" claim!
        (bound_fact,) = [f for f in ev.ledger_facts if f.kind == "derive-bound"]
        assert bound_fact.status is Status.DECIDED
        assert "trusts the math library" not in bound_fact.statement
        assert "lanky.intervals" in bound_fact.statement
        assert bound_fact.provenance["certification_backend"] == "lanky.intervals"
        assert isinstance(bound_fact.provenance["exact_bound_fraction"], Fraction)

        # Certified rounding-bound fact from lanky.intervals
        (round_fact,) = [f for f in ev.ledger_facts if f.kind == "rounding-bound"]
        assert round_fact.status is Status.DECIDED
        assert round_fact.provenance["scheme"] == scheme
        assert ref_name in round_fact.provenance["lanky_known_refs"]

        # lanky.known references wired on both TransformEvidence and DerivedKernel
        assert ref_name in ev.lanky_known_refs
        assert ref_name in dk.lanky_known_refs


def test_certify_polynomial_rounding_native_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coeffs = [Fraction(1), Fraction(1), Fraction(1, 2), Fraction(1, 6), Fraction(1, 24)]
    domain = (Fraction(-1), Fraction(1))
    approx_err = Fraction(1, 1000)

    for scheme in ("horner", "estrin"):
        cert_live, total_live, backend_live = certify_polynomial_rounding(
            coeffs, domain, approx_err, scheme=scheme, fma=True, pieces=8
        )
        assert isinstance(cert_live.bound, Fraction)
        assert cert_live.bound > 0
        assert total_live == approx_err + cert_live.bound
        if hasattr(li, "certify_polynomial_approximation"):
            assert backend_live == "lanky.intervals"
            assert isinstance(cert_live, li.RoundingCertificate)
        else:
            assert backend_live == "lanky.intervals (fallback)"

        # Explicitly verify empirical FP64 evaluation stays well within certified bound
        xs = np.linspace(-1.0, 1.0, 2001, dtype=np.float64)
        c_f = [float(c) for c in coeffs]
        for x in xs:
            exact_val = sum(c * (Fraction(float(x)) ** k) for k, c in enumerate(coeffs))
            if scheme == "horner":
                acc = c_f[-1]
                for c in reversed(c_f[:-1]):
                    acc = _exact_fma_scalar(float(x), acc, c)
            else:
                x2 = float(x) * float(x)
                x4 = x2 * x2
                p01 = _exact_fma_scalar(float(x), c_f[1], c_f[0])
                p23 = _exact_fma_scalar(float(x), c_f[3], c_f[2])
                p03 = _exact_fma_scalar(x2, p23, p01)
                acc = _exact_fma_scalar(x4, c_f[4], p03)
            assert abs(Fraction(acc) - exact_val) <= cert_live.bound

        # Graceful fallback when lanky < 0.12.1 lacks certify_polynomial_approximation
        monkeypatch.delattr(li, "certify_polynomial_approximation", raising=False)
        cert_fb, total_fb, backend_fb = certify_polynomial_rounding(
            coeffs, domain, approx_err, scheme=scheme, fma=True, pieces=8
        )
        assert backend_fb == "lanky.intervals (fallback)"
        assert isinstance(cert_fb.bound, Fraction)
        assert cert_fb.bound > 0
        assert total_fb == approx_err + cert_fb.bound
        # Fallback and native exact Fraction bounds should match closely
        if hasattr(li, "horner_rounding_bound"):
            assert abs(float(cert_fb.bound - cert_live.bound)) <= 1e-18
        monkeypatch.undo()


def test_pade_and_newton_use_exact_lanky_intervals() -> None:
    dk_p, ev_p = pade_approx(
        k_tanh, func="tanh", domain=(-2.0, 2.0), num_deg=5, den_deg=4, tol=1e-5
    )
    assert ev_p.higham_report["certification_method"] == "lanky.intervals"
    assert isinstance(ev_p.higham_report["exact_bound_fraction"], Fraction)
    assert "lanky.known.horner_rounding_bound" in dk_p.lanky_known_refs
    assert "lanky.known.quotient_perturbation_bound" in dk_p.lanky_known_refs

    dk_n, ev_n = newton_refine(
        k_rsqrt, op="rsqrt", steps=2, method="halley", domain=(0.5, 2.0), tol=1e-6
    )
    assert ev_n.higham_report["certification_method"] == "lanky.intervals"
    assert isinstance(ev_n.higham_report["exact_bound_fraction"], Fraction)
    assert "lanky.known.horner_rounding_bound" in dk_n.lanky_known_refs

    # Direct certify_max_error with exact lanky.intervals dual functions
    _, exp_dual = approx._builtin_dual("exp")
    bound, worst = certify_max_error(
        exp_dual,
        lambda x: approx._eval_poly_dual(
            [1.0, 1.0, 0.5, 1.0 / 6.0, 1.0 / 24.0, 1.0 / 120.0], x
        ),
        (-0.5, 0.5),
    )
    # Remainder on [-0.5, 0.5] is <= exp(0.5) * 0.5^6 / 720 ~ 3.6e-5
    assert 1e-5 < bound < 1e-4
    assert -0.5 <= worst[0] < worst[1] <= 0.5


# ---------------------------------------------------------------------------
# 2. lanky.known references in recurrence, equilibration, and orthogonal steps
# ---------------------------------------------------------------------------


def test_recurrence_derivations_reference_lanky_known() -> None:
    d_horner = derive(k_poly).horner("out", "k")
    assert "lanky.known.horner_rounding_bound" in d_horner.lanky_known_refs
    horner_fact = next(f for f in d_horner.facts if f.kind == "derive-horner")
    assert "lanky.known.horner_rounding_bound" in horner_fact.provenance[
        "lanky_known_refs"
    ]

    d_estrin = derive(k_poly).estrin("out", "k")
    assert "lanky.known.estrin_rounding_bound" in d_estrin.lanky_known_refs
    estrin_fact = next(f for f in d_estrin.facts if f.kind == "derive-estrin")
    assert "lanky.known.estrin_rounding_bound" in estrin_fact.provenance[
        "lanky_known_refs"
    ]

    d_clenshaw = derive(k_cheb_sum).clenshaw("out", "k", family=FourierCosSin)
    assert "lanky.known.downward_recurrence_rounding_all" in d_clenshaw.lanky_known_refs
    clenshaw_fact = next(f for f in d_clenshaw.facts if f.kind == "derive-clenshaw")
    assert (
        "lanky.known.downward_recurrence_rounding_all"
        in clenshaw_fact.provenance["lanky_known_refs"]
    )

    d_down = derive(k_sph_i).to_recurrence(
        "out", "k", family=SphericalBesselI, direction="down"
    )
    assert "lanky.known.downward_recurrence_rounding_all" in d_down.lanky_known_refs
    assert "lanky.known.downward_recurrence_start" in d_down.lanky_known_refs
    assert "lanky.known.downward_recurrence_divisor" in d_down.lanky_known_refs
    assert "lanky.known.quotient_perturbation_bound" in d_down.lanky_known_refs


def test_equilibration_and_orthogonal_transforms_reference_lanky_known() -> None:
    rng = np.random.default_rng(42)
    scales = np.array([1e-6, 1.0, 1e6, 1e3], dtype=np.float64)
    A = rng.standard_normal((4, 4)) * scales[None, :]
    B = rng.standard_normal((4, 4)) / scales[None, :]

    eq_both = equilibrate_operator(A, axis="both", radix2=True)
    both_refs = eq_both.certificate.provenance["lanky_known_refs"]
    assert "lanky.known.radix2_similarity_condition_bound" in both_refs
    assert "lanky.known.radix2_diagonal_norm_bound" in both_refs
    assert "lanky.known.power_of_two_keeps_digits" in both_refs
    assert "lanky.known.power_of_two_moves_range" in both_refs
    assert eq_both.certificate.provenance["exponent_span"] >= 0

    eq_pair = equilibrate_operator_pair(B, A, radix2=True)
    pair_refs = eq_pair.certificate.provenance["lanky_known_refs"]
    assert "lanky.known.radix2_similarity_condition_bound" in pair_refs
    assert "lanky.known.radix2_diagonal_norm_bound" in pair_refs

    dk_pair, ev_pair = equilibrate(pair=(B, A), radix2=True)
    assert "lanky.known.radix2_similarity_condition_bound" in ev_pair.lanky_known_refs
    assert "lanky.known.radix2_similarity_condition_bound" in dk_pair.lanky_known_refs

    # In-place table equilibration
    W = table(A, dtype=np.float64)

    @kernel
    def k_matvec(x: Arr[Fin[4], Real], y: Arr[Fin[4], Real]):
        for i in y.dom:
            y[i] = reduce_sum(W[i, j] * x[j] for j in x.dom)

    dk_tbl, ev_tbl = equilibrate(k_matvec, axis="both", radix2=True)
    assert "lanky.known.radix2_similarity_condition_bound" in dk_tbl.lanky_known_refs
    assert "lanky.known.power_of_two_keeps_digits" in ev_tbl.lanky_known_refs

    # Orthogonal transforms: Givens & Householder
    dk_giv, ev_giv = tricks.stable_givens(k_givens)
    assert "lanky.known.orthogonal_preserves_condition" in ev_giv.lanky_known_refs
    assert "lanky.known.orthogonal_preserves_norm" in dk_giv.lanky_known_refs

    dk_hh = structured.householder_reflect(mode="apply_wy")
    assert "lanky.known.orthogonal_preserves_condition" in dk_hh.lanky_known_refs
    assert "lanky.known.orthogonal_preserves_norm" in dk_hh.evidence.lanky_known_refs


def test_lanky_known_claims_resolve_live_fact_ids_when_present() -> None:
    """On lanky>=0.12.1, wired lanky.known refs resolve to real Claim fact_ids."""
    expected = (
        "horner_rounding_bound",
        "estrin_rounding_bound",
        "downward_recurrence_rounding_all",
        "orthogonal_preserves_condition",
        "radix2_similarity_condition_bound",
    )
    from loopty.derive.accuracy import _resolve_lanky_known_refs

    refs, fact_ids = _resolve_lanky_known_refs(*expected)
    assert len(refs) == len(expected)
    for name in expected:
        full = f"lanky.known.{name}"
        assert full in refs
        if hasattr(lk, name):
            claim = getattr(lk, name)
            assert fact_ids[full] == claim.fact_id
            assert fact_ids[full].startswith(f"claim:lanky.known.{name}@")
