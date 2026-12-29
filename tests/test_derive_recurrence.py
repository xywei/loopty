# ruff: noqa: F821
"""Tests & Volumential Wave-11 T2E microbenchmark for loopty.derive and recurrence."""

from __future__ import annotations

import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from lanky.ledger import Status

from loopty import (
    Arr,
    Complex,
    Derivation,
    Fin,
    Real,
    Schedule,
    decided_facts,
    derive,
    dims,
    emit_code,
    emit_wasm_c,
    kernel,
    reduce_sum,
    trace_precision,
)
from loopty.derive import (
    AssocLegendreP,
    ChebyshevT,
    ChebyshevU,
    DerivationRefusal,
    DerivationStep,
    ErrorBound,
    FourierCosSin,
    LegendreP,
    MonomialPower,
    SoundnessTier,
    SphericalBesselI,
    SphericalBesselK,
    register_derivation_method,
)
from loopty.ir.library import library
from loopty.math import arccos, cos, ipow, sin

n, p, M, N = dims("n p M N")


def _assert_zero_refuted(sched_or_deriv) -> None:
    if isinstance(sched_or_deriv, Derivation):
        rep = sched_or_deriv.report()
        assert rep.refuted_count == 0
        assert not rep.all_proved  # nothing here is proved of the numbers
        term = sched_or_deriv.term
    else:
        facts = sched_or_deriv.facts()
        refuted = [f for f in facts if f.status == Status.REFUTED]
        assert not refuted, refuted
        term = sched_or_deriv.term
    isl_facts = decided_facts(term)
    refuted_isl = [f for f in isl_facts if f.status == Status.REFUTED]
    assert not refuted_isl, refuted_isl


# ---------------------------------------------------------------------------
# Reference library placeholders & textbook @kernels
# ---------------------------------------------------------------------------


def _eval_chebyt_ref(k: int, x: np.ndarray) -> np.ndarray:
    return np.cos(k * np.arccos(x))


def _eval_chebyu_ref(k: int, x: np.ndarray) -> np.ndarray:
    theta = np.arccos(x)
    return np.sin((k + 1) * theta) / np.sin(theta)


def _eval_legendre_ref(k: int, x: np.ndarray | float) -> Any:
    if k == 0:
        return np.ones_like(x) if isinstance(x, np.ndarray) else 1.0
    if k == 1:
        return np.array(x, dtype=np.float64) if isinstance(x, np.ndarray) else float(x)
    p0 = np.ones_like(x) if isinstance(x, np.ndarray) else 1.0
    p1 = np.array(x, dtype=np.float64) if isinstance(x, np.ndarray) else float(x)
    for d in range(2, k + 1):
        p2 = ((2 * d - 1) * x * p1 - (d - 1) * p0) / d
        p0, p1 = p1, p2
    return p1


@library(c="derive_test_legendre_p", within=1e-14)
def legendre_p(k: int, x: float) -> float:
    return float(_eval_legendre_ref(int(k), float(x)))


@library(c="derive_test_assoc_legendre_p", within=1e-14)
def assoc_legendre_p(k: int, m: int, x: float) -> float:
    from scipy.special import lpmv

    deg = int(m) + int(k)
    norm = math.sqrt(
        (2 * deg + 1)
        / 2.0
        * math.factorial(deg - int(m))
        / math.factorial(deg + int(m))
    )
    return float(norm * ((-1) ** int(m)) * lpmv(int(m), deg, float(x)))


@library(c="derive_test_spherical_kn", within=1e-14)
def spherical_kn_fn(k: int, x: float) -> float:
    from scipy.special import spherical_kn

    return float(spherical_kn(k, x))


@library(c="derive_test_spherical_in", within=1e-14)
def spherical_in_fn(k: int, x: float) -> float:
    from scipy.special import spherical_in

    return float(spherical_in(k, x))


@kernel
def radial_t2e_sym(
    c: Arr[Fin[p], np.float64],
    lam: Arr[Fin[n], np.float64],
    out: Arr[Fin[n], np.float64],
):
    for i in out.dom:
        out[i] = reduce_sum(c[d] * ipow(lam[i], d) for d in c.dom)


@kernel
def radial_t2e_real(
    c: Arr[Fin[p], Real],
    lam: Arr[Fin[n], Real],
    out: Arr[Fin[n], Real],
):
    for i in out.dom:
        out[i] = reduce_sum(c[d] * ipow(lam[i], d) for d in c.dom)


@kernel
def radial_t2e_fixed8(
    c: Arr[Fin[8], np.float64],
    lam: Arr[Fin[n], np.float64],
    out: Arr[Fin[n], np.float64],
):
    for i in out.dom:
        out[i] = reduce_sum(c[d] * ipow(lam[i], d) for d in c.dom)


@kernel
def azimuthal_t2e(
    a: Arr[Fin[M], np.float64],
    b: Arr[Fin[M], np.float64],
    phi: Arr[Fin[n], np.float64],
    out: Arr[Fin[n], np.float64],
):
    for i in out.dom:
        out[i] = reduce_sum(
            a[m] * cos(m * phi[i]) + b[m] * sin(m * phi[i]) for m in a.dom
        )


@kernel
def cosine_only_series(
    a: Arr[Fin[M], np.float64],
    phi: Arr[Fin[n], np.float64],
    out: Arr[Fin[n], np.float64],
):
    for i in out.dom:
        out[i] = reduce_sum(a[m] * cos(m * phi[i]) for m in a.dom)


@kernel
def cheb_t_series(
    c: Arr[Fin[p], np.float64],
    x: Arr[Fin[n], np.float64],
    out: Arr[Fin[n], np.float64],
):
    for i in out.dom:
        out[i] = reduce_sum(c[k] * cos(k * arccos(x[i])) for k in c.dom)


@kernel
def cheb_u_series(
    c: Arr[Fin[p], np.float64],
    x: Arr[Fin[n], np.float64],
    out: Arr[Fin[n], np.float64],
):
    for i in out.dom:
        out[i] = reduce_sum(
            c[k] * (sin((k + 1) * arccos(x[i])) / sin(arccos(x[i]))) for k in c.dom
        )


@kernel
def legendre_series(
    c: Arr[Fin[p], np.float64],
    x: Arr[Fin[n], np.float64],
    out: Arr[Fin[n], np.float64],
):
    for i in out.dom:
        out[i] = reduce_sum(c[k] * legendre_p(k, x[i]) for k in c.dom)


@kernel
def cheb_t_table(
    x: Arr[Fin[n], np.float64],
    out: Arr[Fin[n], Fin[p], np.float64],
):
    for i, k in out.dom:
        out[i, k] = cos(k * arccos(x[i]))


@kernel
def power_table(
    x: Arr[Fin[n], np.float64],
    out: Arr[Fin[n], Fin[p], np.float64],
):
    for i, k in out.dom:
        out[i, k] = ipow(x[i], k)


@kernel
def fourier_cos_table(
    phi: Arr[Fin[n], np.float64],
    out: Arr[Fin[n], Fin[p], np.float64],
):
    for i, k in out.dom:
        out[i, k] = cos(k * phi[i])


@kernel
def bessel_k_table(
    x: Arr[Fin[n], np.float64],
    out: Arr[Fin[n], Fin[p], np.float64],
):
    for i, k in out.dom:
        out[i, k] = spherical_kn_fn(k, x[i])


@kernel
def bessel_i_table(
    x: Arr[Fin[n], np.float64],
    out: Arr[Fin[n], Fin[p], np.float64],
):
    for i, k in out.dom:
        out[i, k] = spherical_in_fn(k, x[i])


@kernel
def assoc_leg_m2_table(
    x: Arr[Fin[n], np.float64],
    out: Arr[Fin[n], Fin[p], np.float64],
):
    for i, k in out.dom:
        out[i, k] = assoc_legendre_p(k, 2, x[i])


@kernel
def assoc_leg_m120_table(
    x: Arr[Fin[n], np.float64],
    out: Arr[Fin[n], Fin[p], np.float64],
):
    for i, k in out.dom:
        out[i, k] = assoc_legendre_p(k, 120, x[i])


@kernel
def cmatvec_c128(
    A: Arr[Fin[M], Fin[N], Complex],
    x: Arr[Fin[N], Complex],
    y: Arr[Fin[M], Complex],
):
    for i in y.dom:
        y[i] = reduce_sum(A[i, j] * x[j] for j in A.dom[i])


@kernel
def sym_matvec_f64(
    A: Arr[Fin[M], Fin[N], np.float64],
    x: Arr[Fin[N], np.float64],
    y: Arr[Fin[M], np.float64],
):
    for i in y.dom:
        y[i] = reduce_sum(A[i, j] * x[j] for j in A.dom[i])


# ---------------------------------------------------------------------------
# 1. Lazy import boundary & core Derivation framework
# ---------------------------------------------------------------------------


def test_derive_preserves_lazy_import_boundary() -> None:
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    probe = f"""import sys
sys.path.insert(0, {src_dir!r})
import loopty
import loopty.derive
import loopty.derive.recurrence
heavy = ('loopy', 'islpy', 'numpy', 'pyopencl', 'lanky', 'sympy')
loaded = [m for m in heavy if m in sys.modules]
assert not loaded, f"unexpected eager imports: {{loaded}}"
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


def test_top_level_lazy_exports_and_bounded_approx_contract() -> None:
    import loopty

    assert loopty.derive is derive
    assert loopty.Derivation is Derivation

    # BOUNDED_APPROX requires a mandatory ErrorBound
    with pytest.raises(DerivationRefusal, match="ErrorBound"):
        DerivationStep(
            name="approx_step",
            tier=SoundnessTier.BOUNDED_APPROX,
            target="out",
            axis=None,
            proof_mode="cas",
            status="decided",
            summary="missing bound",
        )
    with pytest.raises(DerivationRefusal, match="finite non-negative"):
        ErrorBound(max_abs=-1e-3)
    with pytest.raises(DerivationRefusal, match="finite non-negative"):
        ErrorBound(max_rel=float("nan"))

    eb = ErrorBound(max_abs=1e-12, domain="[-1, 1]")
    st = DerivationStep(
        name="approx_step",
        tier=SoundnessTier.BOUNDED_APPROX,
        target="out",
        axis=None,
        proof_mode="cas",
        status="decided",
        summary="valid approx",
        error_bound=eb,
    )
    assert st.error_bound is eb


def test_derivation_handoff_to_schedule_precision_and_trace_precision() -> None:
    d = derive(radial_t2e_real).horner("out", "d")
    _assert_zero_refuted(d)
    rep = d.report()
    assert rep.soundness_tier is SoundnessTier.EXACT
    assert "horner" in rep.summary()

    sched = d.schedule(target="c")
    _assert_zero_refuted(sched)
    assert sched.derivation_report is not None
    assert any(f.kind == "derive-horner" for f in sched.facts())

    # Precision refinement preserves derivation facts & report
    sched_fp64 = sched.precision("fp64")
    assert sched_fp64.derivation_report is not None
    assert any(f.kind == "derive-horner" for f in sched_fp64.facts())

    # trace_precision executes derived Schedule cleanly
    rng = np.random.default_rng(1)
    c_val = rng.standard_normal(6)
    lam_val = rng.uniform(-0.8, 0.8, size=8)
    out_val = np.zeros(8)
    tp = trace_precision(
        sched,
        {"c": c_val, "lam": lam_val, "out": out_val},
        candidate_precision="fp32",
        reference_precision="fp64",
        tol=1e-5,
    )
    assert tp.passed


def test_derivation_split_complex_fold_symmetric_and_extension_hook() -> None:
    # split_complex on Derivation
    d_c = derive(cmatvec_c128).split_complex()
    assert d_c.report().refuted_count == 0
    assert not d_c.report().all_proved  # the formulas are tested
    assert d_c.steps[0].name == "split_complex"
    assert d_c.steps[0].tier is SoundnessTier.EXACT
    sc_c = d_c.schedule(target="c")
    assert any(f.kind == "split-complex" for f in sc_c.facts())

    # fold_symmetric on Derivation
    rng = np.random.default_rng(9)
    b = rng.standard_normal((6, 6))
    A_sym = 0.5 * (b + b[::-1, ::-1])
    x = rng.standard_normal(6)
    d_s = derive(sym_matvec_f64).fold_symmetric("j", parity="even_odd", matrix=A_sym)
    assert d_s.report().refuted_count == 0
    assert not d_s.report().all_proved  # the folded sum is tested
    assert d_s.steps[0].name == "fold_symmetric"
    out = np.zeros(6)
    d_s.schedule(target="c").compiled()(A=A_sym, x=x, y=out)
    np.testing.assert_allclose(out, A_sym @ x, atol=1e-13)

    # Extension hook for modular waves (Wave B / Wave C)
    def _dummy_wave_ext(self: Derivation) -> str:
        return f"ext:{self.term.name}"

    register_derivation_method("_test_wave_hook", _dummy_wave_ext)
    try:
        assert derive(radial_t2e_sym)._test_wave_hook() == "ext:radial_t2e_sym"
    finally:
        delattr(Derivation, "_test_wave_hook")


# ---------------------------------------------------------------------------
# 2. Polynomial schemes: Horner, Estrin, Paterson-Stockmeyer
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def _radial_poly_schemes() -> dict[str, tuple[Derivation, Schedule, Any]]:
    """Derive, ISL-check, and compile symbolic radial_t2e_sym schemes once."""
    schemes: dict[str, tuple[Derivation, Schedule, Any]] = {}
    for name, d_obj in (
        ("horner", derive(radial_t2e_sym).horner("out", "d")),
        ("estrin", derive(radial_t2e_sym).estrin("out", "d")),
        (
            "paterson_stockmeyer",
            derive(radial_t2e_sym).paterson_stockmeyer("out", "d", block_size=3),
        ),
    ):
        _assert_zero_refuted(d_obj)
        sc = d_obj.schedule(target="c")
        _assert_zero_refuted(sc)
        schemes[name] = (d_obj, sc, sc.compiled())
    return schemes


def test_horner_estrin_paterson_stockmeyer_accuracy_and_edge_cases(
    _radial_poly_schemes: dict[str, tuple[Derivation, Schedule, Any]],
) -> None:
    rng = np.random.default_rng(42)
    lam = rng.uniform(-0.95, 0.95, size=24)

    for p_len in (0, 1, 2, 5, 11, 16):
        c = rng.standard_normal(p_len)
        ref = (
            sum(c[d] * (lam**d) for d in range(p_len))
            if p_len > 0
            else np.zeros_like(lam)
        )
        for _d_obj, _sc, compiled_fn in _radial_poly_schemes.values():
            out = np.zeros_like(lam)
            compiled_fn(c=c, lam=lam, out=out)
            np.testing.assert_allclose(out, ref, atol=1e-13)

    # Static-degree Estrin binary tree (Fin[8])
    c8 = rng.standard_normal(8)
    ref8 = sum(c8[d] * (lam**d) for d in range(8))
    d_est8 = derive(radial_t2e_fixed8).estrin("out", "d")
    _assert_zero_refuted(d_est8)
    sc8 = d_est8.schedule(target="c")
    c_src8 = emit_code(sc8)
    assert "ipow" not in c_src8 and "pow(" not in c_src8
    out8 = np.zeros_like(lam)
    sc8.compiled()(c=c8, lam=lam, out=out8)
    np.testing.assert_allclose(out8, ref8, atol=1e-13)


# ---------------------------------------------------------------------------
# 3. Clenshaw across ChebyshevT, ChebyshevU, LegendreP, FourierCosSin + ring_buffer
# ---------------------------------------------------------------------------


def test_clenshaw_families_with_ring_buffer_registers() -> None:
    rng = np.random.default_rng(17)
    x = rng.uniform(-0.9, 0.9, size=20)
    c = rng.standard_normal(12)

    cases = [
        (
            ChebyshevT,
            cheb_t_series,
            sum(c[k] * _eval_chebyt_ref(k, x) for k in range(len(c))),
        ),
        (
            ChebyshevU,
            cheb_u_series,
            sum(c[k] * _eval_chebyu_ref(k, x) for k in range(len(c))),
        ),
        (
            LegendreP,
            legendre_series,
            sum(c[k] * _eval_legendre_ref(k, x) for k in range(len(c))),
        ),
    ]
    for fam, knl, ref in cases:
        d_cl = derive(knl).clenshaw("out", "k", family=fam)
        _assert_zero_refuted(d_cl)
        sc = d_cl.schedule(target="c").ring_buffer("b", "t", mode="registers")
        _assert_zero_refuted(sc)
        assert sc.ring_buffers["b"].window == 3
        c_src = emit_code(sc)
        assert "acos" not in c_src and "arccos" not in c_src
        out = np.zeros_like(x)
        sc.compiled()(c=c, x=x, out=out)
        np.testing.assert_allclose(out, ref, atol=1e-13)

    # Cosine-only Fourier series via Goertzel-Clenshaw
    phi = rng.uniform(-np.pi, np.pi, size=20)
    ref_cos = sum(c[m] * np.cos(m * phi) for m in range(len(c)))
    sc_cos = (
        derive(cosine_only_series)
        .clenshaw("out", "m", family=FourierCosSin)
        .schedule(target="c")
        .ring_buffer("u", "t", mode="registers")
    )
    _assert_zero_refuted(sc_cos)
    out_cos = np.zeros_like(phi)
    sc_cos.compiled()(a=c, phi=phi, out=out_cos)
    np.testing.assert_allclose(out_cos, ref_cos, atol=1e-13)


# ---------------------------------------------------------------------------
# 4. to_recurrence across all stdlib families + stability guards + verify="lean"
# ---------------------------------------------------------------------------


def test_to_recurrence_auto_detect_and_all_families() -> None:
    rng = np.random.default_rng(23)
    x = rng.uniform(-0.85, 0.85, size=8)
    p_len = 10

    # Auto-detect ChebyshevT
    d_ct = derive(cheb_t_table).to_recurrence("out", "k")
    _assert_zero_refuted(d_ct)
    assert d_ct.steps[0].metadata["family"] == "ChebyshevT"
    out_ct = np.zeros((len(x), p_len))
    d_ct.schedule(target="c").compiled()(x=x, out=out_ct)
    ref_ct = np.array(
        [[float(_eval_chebyt_ref(k, np.asarray(xi))) for k in range(p_len)] for xi in x]
    )
    np.testing.assert_allclose(out_ct, ref_ct, atol=1e-13)

    # Auto-detect MonomialPower
    d_pw = derive(power_table).to_recurrence("out", "k")
    _assert_zero_refuted(d_pw)
    assert d_pw.steps[0].metadata["family"] == "MonomialPower"
    out_pw = np.zeros((len(x), p_len))
    d_pw.schedule(target="c").compiled()(x=x, out=out_pw)
    ref_pw = np.array([[xi**k for k in range(p_len)] for xi in x])
    np.testing.assert_allclose(out_pw, ref_pw, atol=1e-13)

    # Auto-detect FourierCosSin table
    d_fc = derive(fourier_cos_table).to_recurrence("out", "k")
    _assert_zero_refuted(d_fc)
    assert d_fc.steps[0].metadata["family"] == "FourierCosSin"
    out_fc = np.zeros((len(x), p_len))
    d_fc.schedule(target="c").compiled()(phi=x, out=out_fc)
    ref_fc = np.array([[math.cos(k * xi) for k in range(p_len)] for xi in x])
    np.testing.assert_allclose(out_fc, ref_fc, atol=1e-13)

    # Reduction + to_recurrence + ring_buffer(registers)
    c = rng.standard_normal(p_len)
    d_red = derive(radial_t2e_sym).to_recurrence("out", "d", family=MonomialPower)
    _assert_zero_refuted(d_red)
    buf_name = d_red.metadata["recurrence_buffer"]
    sc_red = d_red.schedule(target="c").ring_buffer(buf_name, "d", mode="registers")
    _assert_zero_refuted(sc_red)
    assert sc_red.ring_buffers[buf_name].window == 2
    out_red = np.zeros_like(x)
    sc_red.compiled()(c=c, lam=x, out=out_red)
    ref_red = sum(c[d] * (x**d) for d in range(p_len))
    np.testing.assert_allclose(out_red, ref_red, atol=1e-13)


def test_assoc_legendre_scale_normalized_and_overflow_safe() -> None:
    x = np.array([-0.75, -0.25, 0.35, 0.8])

    d_al2 = derive(assoc_leg_m2_table).to_recurrence("out", "k", family=AssocLegendreP)
    _assert_zero_refuted(d_al2)
    out2 = np.zeros((4, 8))
    d_al2.schedule(target="c").compiled()(x=x, out=out2)
    try:
        from scipy.special import lpmv

        ref2 = np.zeros((4, 8))
        for i, xi in enumerate(x):
            for k in range(8):
                deg = 2 + k
                norm = math.sqrt(
                    (2 * deg + 1)
                    / 2.0
                    * math.factorial(deg - 2)
                    / math.factorial(deg + 2)
                )
                ref2[i, k] = norm * lpmv(2, deg, xi)
        np.testing.assert_allclose(out2, ref2, atol=1e-13)
    except ImportError:
        # Pure-math check for m=2, k=0 (n=2): sqrt(15/16) * (1 - x^2)
        np.testing.assert_allclose(
            out2[:, 0], math.sqrt(15.0 / 16.0) * (1.0 - x**2), atol=1e-13
        )

    # High order m=120: unnormalized (2m-1)!! overflows FP64 around m=150;
    # orthonormalized AssocLegendreP stays O(1) finite!
    d_al120 = derive(assoc_leg_m120_table).to_recurrence(
        "out", "k", family=AssocLegendreP
    )
    _assert_zero_refuted(d_al120)
    out120 = np.zeros((4, 10))
    d_al120.schedule(target="c").compiled()(x=x, out=out120)
    assert np.all(np.isfinite(out120))
    assert np.max(np.abs(out120)) > 1e-6


def test_spherical_bessel_k_and_i_stability_guards_and_miller() -> None:
    xp = np.array([0.4, 0.7, 1.5, 3.0])

    # SphericalBesselK upward stable; downward refused
    with pytest.raises(DerivationRefusal, match="downward recurrence is unstable"):
        derive(bessel_k_table).to_recurrence(
            "out", "k", family=SphericalBesselK, direction="down"
        )
    d_bk = derive(bessel_k_table).to_recurrence("out", "k", family=SphericalBesselK)
    _assert_zero_refuted(d_bk)
    out_bk = np.zeros((4, 12))
    d_bk.schedule(target="c").compiled()(x=xp, out=out_bk)
    try:
        from scipy.special import spherical_kn

        ref_bk = np.array([[spherical_kn(k, xi) for k in range(12)] for xi in xp])
        np.testing.assert_allclose(out_bk, ref_bk, rtol=1e-13, atol=0.0)
    except ImportError:
        # Pure-math exact check for k_0, k_1, and recurrence residual
        k0_ref = (math.pi / (2.0 * xp)) * np.exp(-xp)
        np.testing.assert_allclose(out_bk[:, 0], k0_ref, rtol=1e-13)
        np.testing.assert_allclose(out_bk[:, 1], k0_ref * (1.0 + 1.0 / xp), rtol=1e-13)

    # SphericalBesselI upward MUST be refused when n > x or domain is uncertified
    with pytest.raises(DerivationRefusal, match="exponentially unstable"):
        derive(bessel_i_table).to_recurrence(
            "out",
            "k",
            family=SphericalBesselI,
            direction="up",
            domain={"x": (0.4, 3.0), "n": (0, 11)},
        )
    with pytest.raises(DerivationRefusal, match="exponentially unstable"):
        derive(bessel_i_table).to_recurrence(
            "out", "k", family=SphericalBesselI, direction="up"
        )

    # SphericalBesselI auto/down lowers to backward Miller ratio (ACCURACY_RESCUE)
    d_bi = derive(bessel_i_table).to_recurrence(
        "out",
        "k",
        family=SphericalBesselI,
        direction="auto",
        domain={"x": (0.4, 3.0), "n": (0, 11)},
    )
    _assert_zero_refuted(d_bi)
    assert d_bi.soundness_tier is SoundnessTier.ACCURACY_RESCUE
    assert d_bi.steps[0].metadata["direction"] == "down"

    out_bi = np.zeros((4, 12))
    d_bi.schedule(target="c").compiled()(x=xp, out=out_bi)
    try:
        from scipy.special import spherical_in

        ref_bi = np.array([[spherical_in(k, xi) for k in range(12)] for xi in xp])
        np.testing.assert_allclose(out_bi, ref_bi, rtol=1e-13, atol=0.0)
    except ImportError:
        # Exact Wronskian check: i_n(x)*k_{n+1}(x) + i_{n+1}(x)*k_n(x) == pi/(2 x^2)
        wronskian = out_bi[:, :-1] * out_bk[:, 1:] + out_bi[:, 1:] * out_bk[:, :-1]
        expected_w = np.broadcast_to(
            (math.pi / (2.0 * xp * xp))[:, None], wronskian.shape
        )
        np.testing.assert_allclose(wronskian, expected_w, rtol=1e-13)


def test_verify_lean_produces_lanky_induction_certificates() -> None:
    """verify='lean' uses lanky.induction.find_certificate across families."""
    pytest.importorskip("sympy")
    for d_obj in (
        derive(radial_t2e_sym).horner("out", "d", verify="lean"),
        derive(azimuthal_t2e).clenshaw("out", "m", family=FourierCosSin, verify="lean"),
        derive(cheb_t_table).to_recurrence(
            "out", "k", family=ChebyshevT, verify="lean"
        ),
        derive(bessel_k_table).to_recurrence(
            "out", "k", family=SphericalBesselK, verify="lean"
        ),
        derive(bessel_i_table).to_recurrence(
            "out",
            "k",
            family=SphericalBesselI,
            direction="auto",
            domain={"x": (0.4, 3.0), "n": (0, 11)},
            verify="lean",
        ),
    ):
        _assert_zero_refuted(d_obj)
        fact = next(
            f for f in d_obj.facts if "lanky_certificate_uses" in f.provenance
        )
        assert fact.provenance["lanky_certificate_uses"] >= 2
        assert isinstance(fact.provenance["lanky_induction_certificate"], list)
        # the cases Lean would be asked about were found, and Lean was not asked
        assert fact.provenance["lean_ran"] is False
        assert "lean" not in fact.decided_by.lower()
        assert fact.status is Status.DECIDED
        assert fact.is_heuristic  # by SymPy


# ---------------------------------------------------------------------------
# 5. Real-world Volumential Wave-11 T2E verification & microbenchmark
# ---------------------------------------------------------------------------


def test_volumential_wave11_azimuthal_and_radial_t2e_accuracy_and_speedup(
    _radial_poly_schemes: dict[str, tuple[Derivation, Schedule, Any]],
) -> None:
    """Mirror Volumential Wave-11 azimuthal & radial T2E: accuracy + C speedup."""
    rng = np.random.default_rng(2026)

    # --- Azimuthal T2E: sum_{m=0}^{M-1} (a_m cos(m*phi) + b_m sin(m*phi)) ---
    n_pts = 16384
    n_modes = 24
    a = rng.standard_normal(n_modes)
    b = rng.standard_normal(n_modes)
    phi = rng.uniform(-np.pi, np.pi, size=n_pts)

    sched_az_ref = Schedule(azimuthal_t2e, target="c")
    sched_az_opt = (
        derive(azimuthal_t2e)
        .clenshaw("out", "m", family=FourierCosSin)
        .schedule(target="c")
        .ring_buffer("u", "t", mode="registers")
        .ring_buffer("v", "t", mode="registers")
    )
    _assert_zero_refuted(sched_az_opt)

    # Inspect generated C: 1 cos() + 1 sin() total, shift registers u_r0..2, v_r0..2
    c_az = emit_code(sched_az_opt)
    assert c_az.count("cos(") == 1
    assert c_az.count("sin(") == 1
    assert "u_r0" in c_az and "v_r0" in c_az
    # Wasm emission works too
    assert "u_r0" in emit_wasm_c(sched_az_opt)

    fn_az_ref = sched_az_ref.compiled()
    fn_az_opt = sched_az_opt.compiled()
    out_az_ref = np.zeros(n_pts)
    out_az_opt = np.zeros(n_pts)
    fn_az_ref(a=a, b=b, phi=phi, out=out_az_ref)
    fn_az_opt(a=a, b=b, phi=phi, out=out_az_opt)
    az_max_err = float(np.max(np.abs(out_az_opt - out_az_ref)))
    az_rel_err = az_max_err / max(1.0, float(np.max(np.abs(out_az_ref))))
    assert az_rel_err < 1e-14, (
        f"Azimuthal T2E rel_err={az_rel_err:.3e}, abs_err={az_max_err:.3e}"
    )

    # Microbenchmark (median of 5 runs): Goertzel-Clenshaw beats direct trig!
    def _bench(fn, **kw) -> float:
        fn(**kw)  # warmup
        times = []
        for _ in range(5):
            t0 = time.perf_counter()
            for _ in range(10):
                fn(**kw)
            times.append(time.perf_counter() - t0)
        return float(np.median(times))

    t_az_ref = _bench(fn_az_ref, a=a, b=b, phi=phi, out=out_az_ref)
    t_az_opt = _bench(fn_az_opt, a=a, b=b, phi=phi, out=out_az_opt)
    az_speedup = t_az_ref / t_az_opt
    assert az_speedup > 2.0, (
        f"Expected >2x speedup on azimuthal T2E Goertzel-Clenshaw, "
        f"got {az_speedup:.2f}x"
    )

    # --- Radial T2E: sum_{d=0}^{p-1} c_d * lam^d -> Horner & Estrin ---
    deg = 16
    c_rad = rng.standard_normal(deg)
    lam = rng.uniform(-0.85, 0.85, size=n_pts)

    sched_rad_ref = Schedule(radial_t2e_sym, target="c")
    _d_h, sched_rad_horner, fn_rad_horner = _radial_poly_schemes["horner"]
    _d_e, sched_rad_estrin, fn_rad_estrin = _radial_poly_schemes["estrin"]

    # Zero power calls in emitted C
    for s_opt in (sched_rad_horner, sched_rad_estrin):
        c_rad_src = emit_code(s_opt)
        assert "pow(" not in c_rad_src and "ipow" not in c_rad_src

    fn_rad_ref = sched_rad_ref.compiled()
    out_r_ref = np.zeros(n_pts)
    out_r_hor = np.zeros(n_pts)
    out_r_est = np.zeros(n_pts)
    fn_rad_ref(c=c_rad, lam=lam, out=out_r_ref)
    fn_rad_horner(c=c_rad, lam=lam, out=out_r_hor)
    fn_rad_estrin(c=c_rad, lam=lam, out=out_r_est)

    assert float(np.max(np.abs(out_r_hor - out_r_ref))) < 1e-13
    assert float(np.max(np.abs(out_r_est - out_r_ref))) < 1e-13

    t_rad_ref = _bench(fn_rad_ref, c=c_rad, lam=lam, out=out_r_ref)
    t_rad_hor = _bench(fn_rad_horner, c=c_rad, lam=lam, out=out_r_hor)
    t_rad_est = _bench(fn_rad_estrin, c=c_rad, lam=lam, out=out_r_est)
    rad_speedup = t_rad_ref / min(t_rad_hor, t_rad_est)
    assert rad_speedup > 1.15, (
        f"Expected >1.15x speedup on radial T2E Horner/Estrin, got {rad_speedup:.2f}x"
    )
