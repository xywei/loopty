"""Cross-wave integration tests for the unified ``loopty.derive`` API.

Verifies:
- 100% lazy import boundary (zero eager heavy dependencies).
- All verbs, and ``.compensated_sum()``.
- Pipeable ``loopty.derive.rules`` composition (``|``) and immutability.
- Uniform ``.explain()`` table output and ``.audit()`` verification gate.
- End-to-end multi-step composition into ``Schedule`` + ``ring_buffer`` +
  ``compile_c()`` with numerical execution parity.
"""

from __future__ import annotations

import importlib
import importlib.util
import math
import subprocess
import sys

import numpy as np
import pytest
from lanky.ledger import Fact, Status, fact_id

import loopty
from loopty import (
    Arr,
    Complex,
    Fin,
    Int,
    Real,
    derive,
    dims,
    kernel,
    reduce_max,
    reduce_sum,
)
from loopty.derive import (
    DerivationError,
    DerivationRefusal,
    DerivationStep,
    ErrorBound,
    FourierCosSin,
    MonomialPower,
    SoundnessTier,
    SphericalBesselI,
    rules,
)
from loopty.ir.library import library
from loopty.math import arccos, cos, erfc, exp, ipow, sin, sqrt

N, K, M, D, B = dims("N K M D B")


@library(c="unified_test_spherical_in", within=1e-14)
def _spherical_in_fn(k: int, x: float) -> float:
    from scipy.special import spherical_in

    return float(spherical_in(k, x))


# ---------------------------------------------------------------------------
# Reusable minimal kernels for cross-wave testing
# ---------------------------------------------------------------------------


@kernel
def _seed_kernel(x: Arr[N, Real], out: Arr[N, Real]) -> None:
    for i in Fin.loop(N):
        out[i] = x[i]


@kernel
def _poly_sum_kernel(
    c: Arr[K, Real], x: Arr[N, Real], out: Arr[N, Real]
) -> None:
    for i in Fin.loop(N):
        out[i] = reduce_sum(c[k] * ipow(x[i], k) for k in Fin.loop(K))


@kernel
def _cheb_sum_kernel(
    c: Arr[K, Real], x: Arr[N, Real], out: Arr[N, Real]
) -> None:
    for i in Fin.loop(N):
        out[i] = reduce_sum(c[k] * cos(k * x[i]) for k in Fin.loop(K))


@kernel
def _cos_table_kernel(
    phi: Arr[N, Real], tbl: Arr[N, K, Real]
) -> None:
    for i in Fin.loop(N):
        for k in Fin.loop(K):
            tbl[i, k] = cos(k * phi[i])


@kernel
def _bessel_i_kernel(x: Arr[N, Real], out: Arr[N, K, Real]) -> None:
    for i in Fin.loop(N):
        for k in Fin.loop(K):
            out[i, k] = ipow(x[i], k)


@kernel
def _sph_bessel_i_kernel(x: Arr[N, Real], out: Arr[N, K, Real]) -> None:
    for i in Fin.loop(N):
        for k in Fin.loop(K):
            out[i, k] = _spherical_in_fn(k, x[i])


@kernel
def _cancel_and_dop_kernel(
    x: Arr[N, Real],
    a: Arr[N, Real],
    b: Arr[N, Real],
    c: Arr[N, Real],
    d: Arr[N, Real],
    y1: Arr[N, Real],
    y2: Arr[N, Real],
) -> None:
    for i in Fin.loop(N):
        y1[i] = exp(x[i]) - 1.0
        y2[i] = a[i] * b[i] - c[i] * d[i]


@kernel
def _row_sum_kernel(a: Arr[N, K, Real], out: Arr[N, Real]) -> None:
    for i in Fin.loop(N):
        out[i] = reduce_sum(a[i, k] for k in Fin.loop(K))


@kernel
def _dot_kernel(
    a: Arr[N, K, Real], b: Arr[N, K, Real], out: Arr[N, Real]
) -> None:
    for i in Fin.loop(N):
        out[i] = reduce_sum(a[i, k] * b[i, k] for k in Fin.loop(K))


@kernel
def _trig_kernel(x: Arr[N, Real], out: Arr[N, Real]) -> None:
    for i in Fin.loop(N):
        out[i] = sin(x[i])


@kernel
def _exp_kernel(x: Arr[N, Real], out: Arr[N, Real]) -> None:
    for i in Fin.loop(N):
        out[i] = exp(x[i])


@kernel
def _rcp_kernel(x: Arr[N, Real], out: Arr[N, Real]) -> None:
    for i in Fin.loop(N):
        out[i] = 1.0 / sqrt(x[i])


@kernel
def _pow_div_kernel(x: Arr[N, Real], out: Arr[N, Real]) -> None:
    for i in Fin.loop(N):
        out[i] = (x[i] ** 5) / 2.0


@kernel
def _complex_scale_kernel(
    z: Arr[N, Complex], w: Arr[N, Complex], out: Arr[N, Complex]
) -> None:
    for i in Fin.loop(N):
        out[i] = z[i] * w[i]


@kernel
def _complex_mul_real_kernel(
    ar: Arr[N, Real],
    ai: Arr[N, Real],
    br: Arr[N, Real],
    bi: Arr[N, Real],
    cr: Arr[N, Real],
    ci: Arr[N, Real],
) -> None:
    for i in Fin.loop(N):
        cr[i] = ar[i] * br[i] - ai[i] * bi[i]
        ci[i] = ar[i] * bi[i] + ai[i] * br[i]


@kernel
def _sym_matvec_kernel(
    A: Arr[N, K, Real], x: Arr[K, Real], y: Arr[N, Real]
) -> None:
    for i in Fin.loop(N):
        y[i] = reduce_sum(A[i, k] * x[k] for k in Fin.loop(K))


@kernel
def _softmax_kernel(x: Arr[N, K, Real], out: Arr[N, K, Real]) -> None:
    mx: Arr[N, Real]
    sm: Arr[N, Real]
    if K > 0:
        for i in Fin.loop(N):
            mx[i] = reduce_max(x[i, j] for j in Fin.loop(K))  # noqa: F821
            sm[i] = reduce_sum(exp(x[i, j] - mx[i]) for j in Fin.loop(K))  # noqa: F821
            for k in Fin.loop(K):
                out[i, k] = exp(x[i, k] - mx[i]) / sm[i]  # noqa: F821


@kernel
def _variance_kernel(x: Arr[N, K, Real], var: Arr[N, Real]) -> None:
    for i in Fin.loop(N):
        mu = reduce_sum(x[i, j] for j in Fin.loop(K)) / K
        var[i] = reduce_sum((x[i, k] - mu) * (x[i, k] - mu) for k in Fin.loop(K)) / K


@kernel
def _conv3_kernel(
    x: Arr[N + 2, Real], w: Arr[3, Real], out: Arr[N, Real]
) -> None:
    for i in Fin.loop(N):
        out[i] = x[i] * w[0] + x[i + 1] * w[1] + x[i + 2] * w[2]


@kernel
def _poly4_kernel(a: Arr[4, Real], b: Arr[4, Real], out: Arr[7, Real]) -> None:
    for k in out.dom:
        out[k] = reduce_sum(a[i] * b[j] for i in a.dom for j in b.dom if i + j == k)


def _wht_sign(i, j):
    """-1 to the number of bits that ``i`` and ``j`` share, below 8."""
    out = 1
    for bit in (1, 2, 4):
        out = out * (1 - 2 * ((i // bit) % 2) * ((j // bit) % 2))
    return out


@kernel
def _wht8_kernel(x: Arr[8, Real], out: Arr[8, Real]) -> None:
    for i in Fin.loop(8):
        out[i] = reduce_sum(_wht_sign(i, j) * x[j] for j in x.dom)


@kernel
def _erfcx_kernel(x: Arr[N, Real], out: Arr[N, Real]) -> None:
    for i in Fin.loop(N):
        out[i] = exp(x[i] * x[i]) * erfc(x[i])


@kernel
def _angle_kernel(
    u: Arr[N, D, Real], v: Arr[N, D, Real], out: Arr[N, Real]
) -> None:
    for i in Fin.loop(N):
        dp = reduce_sum(u[i, k] * v[i, k] for k in Fin.loop(D))
        nu = sqrt(reduce_sum(u[i, k] * u[i, k] for k in Fin.loop(D)))
        nv = sqrt(reduce_sum(v[i, k] * v[i, k] for k in Fin.loop(D)))
        out[i] = arccos(dp / (nu * nv))


@kernel
def _heron_kernel(
    a: Arr[N, Real], b: Arr[N, Real], c: Arr[N, Real], out: Arr[N, Real]
) -> None:
    for i in Fin.loop(N):
        s = 0.5 * (a[i] + b[i] + c[i])
        out[i] = sqrt(s * (s - a[i]) * (s - b[i]) * (s - c[i]))


@kernel
def _givens_kernel(
    a: Arr[N, Real],
    b: Arr[N, Real],
    c: Arr[N, Real],
    s: Arr[N, Real],
    r: Arr[N, Real],
) -> None:
    for i in Fin.loop(N):
        rr = sqrt(a[i] * a[i] + b[i] * b[i])
        c[i] = a[i] / rr
        s[i] = b[i] / rr
        r[i] = rr


def _spread(value):
    """The low 16 bits of ``value``, at the even places."""
    return sum(((value // 2**b) % 2) * 4**b for b in range(16))


def _every_other_bit(code):
    """The 16 bits at the even places of ``code``."""
    return sum(((code // 4**b) % 2) * 2**b for b in range(16))


@kernel
def _morton_seed(
    x: Arr[N, Int], y: Arr[N, Int], out: Arr[N, Int]
) -> None:
    for i in Fin.loop(N):
        out[i] = _spread(x[i]) + 2 * _spread(y[i])


@kernel
def _morton_decode_seed(
    code: Arr[N, Int], out_x: Arr[N, Int], out_y: Arr[N, Int]
) -> None:
    for i in Fin.loop(N):
        out_x[i] = _every_other_bit(code[i])
        out_y[i] = _every_other_bit(code[i] // 2)


@kernel
def _log_semi_kernel(a: Arr[N, K, Real], out: Arr[N, Real]) -> None:
    for i in Fin.loop(N):
        out[i] = reduce_sum(a[i, k] for k in Fin.loop(K))


@kernel
def _cancel_plus_sum_kernel(
    x: Arr[N, K, Real], out: Arr[N, Real]
) -> None:
    for i in Fin.loop(N):
        out[i] = reduce_sum(exp(x[i, k]) - 1.0 for k in Fin.loop(K))


# ---------------------------------------------------------------------------
# 1. Strict Lazy-Import Boundary
# ---------------------------------------------------------------------------


def test_lazy_import_boundary_zero_heavy_deps() -> None:
    probe = """
import sys
import loopty
import loopty.derive
from loopty import derive
from loopty.derive import (
    Derivation,
    DerivationError,
    DerivationRefusal,
    DerivationReport,
    DerivationStep,
    ErrorBound,
    SoundnessTier,
    rules,
)

# Composing pipeable rules must stay 100% lazy too.
recipe = (
    rules.stabilize()
    | rules.clenshaw("w_re", axis="m")
    | rules.compensated_sum("acc")
    | rules.approximate("phi", tol=1e-6, method="minimax")
    | rules.factor("M", method="symmetric")
    | rules.accelerate("S", method="levin_u")
    | rules.reduce_domain("f", rule="kummer")
    | rules.solve_structured("A", structure="toeplitz")
    | rules.integrate("q", method="golub_welsch")
    | rules.parallelize_math("rng", method="counter_rng")
)
assert len(recipe) == 10

heavy = ("loopy", "islpy", "numpy", "scipy", "sympy", "pyopencl", "lanky", "pymbolic")
loaded = [m for m in heavy if m in sys.modules]
assert not loaded, f"Eagerly loaded heavy dependencies: {loaded}"
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


def test_lazy_submodule_exports() -> None:
    ld = importlib.import_module("loopty.derive")
    from loopty.derive import CliffordAlgebra, clifford

    assert ld.rules is rules
    assert ld.clifford is clifford
    assert hasattr(clifford, "CliffordAlgebra")
    assert ld.CliffordAlgebra is CliffordAlgebra
    if importlib.util.find_spec("sympy") is not None:
        from loopty.derive import PDEOperator, pde_recurrence

        assert ld.pde_recurrence is pde_recurrence
        assert hasattr(pde_recurrence, "laplace_3d")
        assert ld.PDEOperator is PDEOperator


# ---------------------------------------------------------------------------
# 2. Verb 1: .evaluate()
# ---------------------------------------------------------------------------


def _rests_on(made: loopty.Derivation, known: str) -> None:
    """The numbers of ``made`` are only ``tested``, or ``assumed``, and it says so."""
    report = made.audit()
    assert report.refuted_count == 0
    assert not report.all_proved
    assert made.steps[-1].evidence == known
    assert known in made.explain()


def _audited(made: loopty.Derivation) -> str:
    """What the last step of ``made`` says it knows, after an audit it passes.

    The status is that of the weakest fact about the numbers, and nothing below
    ``decided`` lets the report say that all is proved.
    """
    report = made.audit()
    assert report.refuted_count == 0
    if not made.steps:
        return "proved" if report.all_proved else "open"
    evidence = made.steps[-1].evidence
    assert not report.all_proved
    assert evidence in made.explain()
    return evidence


def test_verb_evaluate_all_methods() -> None:
    # Wave A: horner, estrin, paterson_stockmeyer, clenshaw, goertzel
    d_horner = derive(_poly_sum_kernel).evaluate("out", axis="k", method="horner")
    assert d_horner.audit().refuted_count == 0
    assert d_horner.steps[-1].name == "horner"

    d_estrin = derive(_poly_sum_kernel).evaluate("out", axis="k", method="estrin")
    assert d_estrin.audit().refuted_count == 0
    assert d_estrin.steps[-1].name == "estrin"

    d_ps = derive(_poly_sum_kernel).evaluate(
        "out", axis="k", method="paterson_stockmeyer"
    )
    assert d_ps.audit().refuted_count == 0

    d_clenshaw = derive(_cheb_sum_kernel).evaluate(
        "out", axis="k", method="clenshaw", family=FourierCosSin
    )
    assert d_clenshaw.audit().refuted_count == 0

    d_goertzel = derive(_cheb_sum_kernel).evaluate(
        "out", axis="k", method="goertzel"
    )
    assert d_goertzel.audit().refuted_count == 0

    # Wave D: horner_with_derivs, lentz / continued_fraction
    d_hd = derive(_seed_kernel).evaluate(
        [1.0, -2.0, 3.0, 0.5], method="horner_with_derivs", order=2
    )
    assert _audited(d_hd) == "assumed"
    assert d_hd.soundness_tier is SoundnessTier.EXACT

    d_lentz = derive(_seed_kernel).evaluate("exp1", method="lentz", steps=12)
    assert _audited(d_lentz) == "assumed"

    # Wave E: barycentric
    d_bary = derive(_seed_kernel).evaluate(
        "out", method="barycentric", weights="chebyshev_2nd", n=8
    )
    assert _audited(d_bary) == "assumed"

    # Wave B: decasteljau
    d_decast = derive(_poly_sum_kernel).evaluate(
        "out", method="decasteljau", degree=4, from_monomial=True
    )
    _rests_on(d_decast, "tested")


# ---------------------------------------------------------------------------
# 3. Verb 2: .recurrence()
# ---------------------------------------------------------------------------


def test_verb_recurrence_all_solvers() -> None:
    pytest.importorskip("scipy")
    d_auto = derive(_cos_table_kernel).recurrence(
        "tbl", "k", family=FourierCosSin, solver="auto"
    )
    assert _audited(d_auto) == "tested"

    d_up = derive(_bessel_i_kernel).recurrence(
        "out", "k", family=MonomialPower, solver="up"
    )
    assert _audited(d_up) == "tested"

    # Miller / down on SphericalBesselI
    d_miller = derive(_sph_bessel_i_kernel).recurrence(
        "out",
        "k",
        family=SphericalBesselI,
        solver="miller",
        domain=(0.5, 10.0),
    )
    assert _audited(d_miller) == "tested"

    # Wave D: Olver BVP
    d_olver = derive(_seed_kernel).recurrence(
        "bessel_j",
        solver="olver",
        max_order=8,
        domain=(0.5, 4.0),
        tol=1e-10,
    )
    assert _audited(d_olver) == "assumed"

    # Wave C: PDE-Taylor symbolic recurrence (requires optional sympy)
    if importlib.util.find_spec("sympy") is not None:
        d_pde = derive(_seed_kernel).recurrence(
            "laplace_3d", solver="pde_taylor", order=3
        )
        assert _audited(d_pde) == "tested"
        assert "pde_result" in d_pde.metadata
        assert "ring_buffer_hint" in d_pde.metadata


# ---------------------------------------------------------------------------
# 4. Verb 3: .stabilize() + shortcut .compensated_sum()
# ---------------------------------------------------------------------------


def test_verb_stabilize_all_methods() -> None:
    # Auto rescues BOTH cancellation + kahan_fma
    d_auto = derive(_cancel_and_dop_kernel).stabilize()
    assert len(d_auto.steps) == 2
    assert d_auto.soundness_tier is SoundnessTier.ACCURACY_RESCUE
    _rests_on(d_auto, "tested")

    # Auto on clean kernel is a safe no-op
    d_noop = derive(_seed_kernel).stabilize()
    assert len(d_noop.steps) == 0
    assert _audited(d_noop) == "proved"

    # Explicit cancellation & kahan_fma
    _rests_on(
        derive(_cancel_and_dop_kernel).stabilize("y1", method="cancellation"),
        "tested",
    )
    assert (
        _audited(derive(_cancel_and_dop_kernel).stabilize("y2", method="kahan_fma"))
        == "tested"
    )

    # Compensated sum (via verb AND direct shortcut)
    for scheme in ("kahan", "neumaier", "klein"):
        d_cs = derive(_row_sum_kernel).stabilize(
            "out", method="compensated_sum", scheme=scheme
        )
        assert _audited(d_cs) == "tested"
    d_klein = derive(_row_sum_kernel).compensated_sum("out", method="klein")
    assert _audited(d_klein) == "tested"

    # Dot2, cody_waite, double_double
    assert _audited(derive(_dot_kernel).stabilize("out", method="dot2")) == "tested"
    assert (
        _audited(derive(_trig_kernel).stabilize("out", method="cody_waite"))
        == "assumed"
    )
    assert (
        _audited(derive(_row_sum_kernel).stabilize("out", method="double_double"))
        == "tested"
    )

    # Wave E: shewchuk, log_semiring, qr
    assert (
        _audited(derive(_seed_kernel).stabilize("orient2d", method="shewchuk"))
        == "assumed"
    )
    assert (
        _audited(
            derive(_log_semi_kernel).stabilize(
                "out", method="log_semiring", mode="logsumexp"
            )
        )
        == "assumed"
    )
    assert _audited(derive(_seed_kernel).stabilize("A", method="qr")) == "assumed"

    # Wave B tricks: welford, online_softmax, erfcx, kahan_angle/heron, stable_givens
    assert (
        _audited(derive(_variance_kernel).stabilize("var", method="welford"))
        == "tested"
    )
    _rests_on(
        derive(_softmax_kernel).stabilize("out", method="online_softmax"),
        "tested",
    )
    assert _audited(derive(_erfcx_kernel).stabilize("out", method="erfcx")) == "tested"
    _rests_on(derive(_angle_kernel).stabilize("out", method="kahan_angle"), "tested")
    _rests_on(derive(_heron_kernel).stabilize("out", method="kahan_heron"), "tested")
    _rests_on(derive(_givens_kernel).stabilize("c", method="stable_givens"), "tested")


# ---------------------------------------------------------------------------
# 5. Verb 4: .approximate()
# ---------------------------------------------------------------------------


def test_verb_approximate_all_methods_and_mandatory_tol() -> None:
    # Missing or non-positive tol MUST be refused for bounded approx methods
    with pytest.raises(DerivationRefusal):
        derive(_exp_kernel).approximate(
            "out", method="minimax", func="exp", domain=(-1.0, 1.0)
        )
    with pytest.raises(DerivationRefusal):
        derive(_exp_kernel).approximate(
            "out", tol=0.0, method="minimax", func="exp", domain=(-1.0, 1.0)
        )

    # Minimax (explicit + auto)
    d_mm = derive(_exp_kernel).approximate(
        "out", tol=1e-5, method="minimax", func="exp", domain=(-1.0, 1.0)
    )
    rep_mm = d_mm.audit()
    assert rep_mm.soundness_tier is SoundnessTier.BOUNDED_APPROX
    assert rep_mm.error_bounds and rep_mm.error_bounds[0].max_abs is not None
    assert rep_mm.error_bounds[0].max_abs <= 1e-5

    # Pade
    d_pade = derive(_exp_kernel).approximate(
        "out",
        tol=1e-4,
        method="pade",
        func="exp",
        domain=(-0.5, 0.5),
        num_deg=3,
        den_deg=3,
    )
    assert d_pade.audit().soundness_tier is SoundnessTier.BOUNDED_APPROX

    # Newton & Halley
    d_newt = derive(_rcp_kernel).approximate(
        "out",
        tol=1e-3,
        method="newton",
        op="rsqrt",
        steps=2,
        domain=(0.5, 2.0),
    )
    assert _audited(d_newt) == "tested"

    d_hal = derive(_rcp_kernel).approximate(
        "out",
        tol=1e-3,
        method="halley",
        op="rsqrt",
        steps=2,
        domain=(0.5, 2.0),
    )
    assert _audited(d_hal) == "tested"

    # Economize
    coeffs = [1.0 / math.factorial(k) for k in range(12)]
    d_econ = derive(_seed_kernel).approximate(
        coeffs, tol=1e-6, method="economize", domain=(-1.0, 1.0)
    )
    assert d_econ.audit().soundness_tier is SoundnessTier.BOUNDED_APPROX

    # Stitch regimes
    d_stitch = derive(_seed_kernel).approximate(
        "erfc", tol=1e-11, method="stitch", domain=(0.0, 10.0)
    )
    assert _audited(d_stitch) == "tested"

    # Exact Tier 1 base_change & strength_reduce
    d_bc = derive(_exp_kernel).approximate("out", method="base_change")
    assert d_bc.audit().soundness_tier is SoundnessTier.EXACT

    d_sr = derive(_pow_div_kernel).approximate("out", method="strength_reduce")
    assert d_sr.audit().soundness_tier is SoundnessTier.EXACT


# ---------------------------------------------------------------------------
# 6. Verb 5: .factor()
# ---------------------------------------------------------------------------


def test_verb_factor_all_methods() -> None:
    # Symmetric & complex_split
    A_sym = np.array(
        [[1.0, 2.0, 2.0, 1.0], [3.0, 4.0, 4.0, 3.0]], dtype=np.float64
    )
    d_sym = derive(_sym_matvec_kernel).factor(
        "k", method="symmetric", parity="even", matrix=A_sym
    )
    _rests_on(d_sym, "tested")

    d_cs = derive(_complex_scale_kernel).factor(method="complex_split")
    assert d_cs.audit().refuted_count == 0
    assert not d_cs.audit().all_proved  # its formulas are tested
    assert "tested" in d_cs.explain()

    # Wave B tricks: gauss_3m, winograd, karatsuba, butterfly
    d_3m = derive(_complex_mul_real_kernel).factor("cr", method="gauss_3m")
    _rests_on(d_3m, "tested")
    _rests_on(derive(_conv3_kernel).factor("out", method="winograd"), "tested")
    _rests_on(
        derive(_poly4_kernel).factor("out", method="karatsuba", length=4),
        "tested",
    )
    _rests_on(derive(_wht8_kernel).factor("out", method="butterfly", size=8), "tested")

    # Wave D: real_fft, two_real_fft
    assert _audited(derive(_seed_kernel).factor(method="real_fft")) == "assumed"
    assert _audited(derive(_seed_kernel).factor(method="two_real_fft")) == "assumed"

    # Wave F: dct_via_fft, bluestein, wavelet_lifting, addition_theorem, regge_racah
    assert _audited(derive(_seed_kernel).factor(method="dct_via_fft", n=8)) == "assumed"
    assert _audited(derive(_seed_kernel).factor(method="bluestein", n=7)) == "assumed"
    assert (
        _audited(derive(_seed_kernel).factor(method="wavelet_lifting", family="db2"))
        == "assumed"
    )
    assert (
        _audited(
            derive(_seed_kernel).factor(
                method="addition_theorem", theorem="legendre_3d", order=6
            )
        )
        == "assumed"
    )
    assert _audited(derive(_seed_kernel).factor(method="regge_racah")) == "assumed"

    # Wave E: christoffel_darboux
    assert (
        _audited(
            derive(_seed_kernel).factor(
                "legendre", method="christoffel_darboux", degree=6
            )
        )
        == "assumed"
    )

    # Wave B accuracy: ozaki
    assert (
        _audited(derive(_dot_kernel).factor("out", method="ozaki", slices=4))
        == "tested"
    )


# ---------------------------------------------------------------------------
# 7. Verb 6: .accelerate()
# ---------------------------------------------------------------------------


def test_verb_accelerate_all_methods() -> None:
    for m in ("auto", "euler", "aitken", "wynn", "levin_u", "richardson"):
        d = derive(_seed_kernel).accelerate("S", method=m, n_terms=8)
        assert _audited(d) == "assumed"

    assert (
        _audited(
            derive(_seed_kernel).accelerate(
                "S", method="euler_maclaurin", mode="zeta", cutoff=8, order=4
            )
        )
        == "assumed"
    )
    assert (
        _audited(
            derive(_seed_kernel).accelerate(
                "S", method="poisson_ewald", mode="theta3_modular"
            )
        )
        == "assumed"
    )


# ---------------------------------------------------------------------------
# 8. Verb 7: .reduce_domain()
# ---------------------------------------------------------------------------


def test_verb_reduce_domain_all_rules() -> None:
    for r in (
        "kummer",
        "pfaff",
        "euler_2f1",
        "mobius",
        "gamma_reflection",
        "gamma_duplication",
        "exp_scale",
    ):
        d = derive(_seed_kernel).reduce_domain("f", rule=r)
        assert _audited(d) == "assumed"

    assert (
        _audited(derive(_seed_kernel).reduce_domain("K", rule="agm", steps=5))
        == "assumed"
    )
    assert (
        _audited(derive(_seed_kernel).reduce_domain("RF", rule="carlson", steps=4))
        == "assumed"
    )
    assert (
        _audited(derive(_trig_kernel).reduce_domain("out", rule="cody_waite"))
        == "assumed"
    )


# ---------------------------------------------------------------------------
# 9. Verb 8: .solve_structured()
# ---------------------------------------------------------------------------


def test_verb_solve_structured_all_structures() -> None:
    for s in (
        "low_rank",
        "woodbury",
        "cyclic_tridiag",
        "broyden",
        "lbfgs",
        "toeplitz",
        "vandermonde",
        "cyclic_reduction",
        "householder",
        "iterative_refine",
    ):
        d = derive(_seed_kernel).solve_structured("A", structure=s)
        assert _audited(d) == "assumed"


# ---------------------------------------------------------------------------
# 10. Verb 9: .integrate() & .parallelize_math()
# ---------------------------------------------------------------------------


def test_verb_integrate_and_parallelize_math_all_methods() -> None:
    # integrate
    d_de = derive(_seed_kernel).integrate(
        lambda x: 1.0 / (1.0 + x * x),
        method="de_tanh_sinh",
        domain=(-1.0, 1.0),
        n_nodes=25,
    )
    assert _audited(d_de) == "assumed"

    assert (
        _audited(derive(_seed_kernel).integrate("legendre", method="golub_welsch", n=6))
        == "assumed"
    )
    for m in ("filon", "levin"):
        assert (
            _audited(derive(_seed_kernel).integrate("I", method=m, num_nodes=12))
            == "assumed"
        )
    assert (
        _audited(
            derive(_seed_kernel).integrate(
                "I", method="singularity_subtract", kernel_kind="log"
            )
        )
        == "assumed"
    )
    for m in ("verlet", "strang", "yoshida4", "adi", "phase_amplitude"):
        assert _audited(derive(_seed_kernel).integrate("y", method=m)) == "assumed"

    # parallelize_math
    for m in ("counter_rng", "sobol_gray", "montgomery", "bit_reversal"):
        assert (
            _audited(derive(_seed_kernel).parallelize_math("p", method=m))
            == "assumed"
        )
    assert (
        _audited(
            derive(_seed_kernel).parallelize_math("p", method="sorting_network", n=8)
        )
        == "assumed"
    )
    assert (
        _audited(
            derive(_seed_kernel).parallelize_math(
                "p", method="branchless_bsearch", size=16
            )
        )
        == "assumed"
    )
    _rests_on(
        derive(_morton_seed).parallelize_math("out", method="morton_encode", dims=2),
        "tested",
    )
    _rests_on(
        derive(_morton_decode_seed).parallelize_math(
            "out_x", method="morton_decode", dims=2
        ),
        "tested",
    )


# ---------------------------------------------------------------------------
# 11. Pipeable Rules (|), Immutability, .explain(), .audit()
# ---------------------------------------------------------------------------


def test_rules_pipe_immutability_explain_and_audit() -> None:
    d0 = derive(_cancel_plus_sum_kernel)
    recipe = rules.stabilize() | rules.compensated_sum("out", method="neumaier")
    assert len(recipe) == 2
    assert "|" in repr(recipe)

    d_final = d0 | recipe
    # Immutability: d0 unchanged
    assert len(d0.steps) == 0
    assert len(d_final.steps) == 2

    # Readable explain table
    table = d_final.explain()
    for col in ("Step", "Method", "Tier", "Evidence", "Max Error Bound", "Notes"):
        assert col in table
    assert "ACCURACY_RESCUE" in table
    assert "0 steps" in d0.explain()

    # Audit passes cleanly
    rep = d_final.audit()
    assert rep.refuted_count == 0
    assert not rep.all_proved  # cancellation_rescue is compared, not decided

    # Audit refuses a REFUTED ledger fact
    bad_fact = Fact(
        id=fact_id("test_refuted", "0 == 1"),
        kind="derivation",
        statement="0 == 1",
        status=Status.REFUTED,
        where="test:1",
    )
    d_bad = loopty.Derivation(
        d_final.kernel,
        _term=d_final.term,
        _origin=d_final.origin,
        _steps=d_final.steps,
        _facts=(*d_final.facts, bad_fact),
    )
    with pytest.raises(DerivationRefusal, match="REFUTED"):
        d_bad.audit()

    # Audit refuses BOUNDED_APPROX exceeding tol
    bad_step = DerivationStep(
        name="bad_approx",
        tier=SoundnessTier.BOUNDED_APPROX,
        target="out",
        axis=None,
        proof_mode="algebraic",
        status="certified",
        summary="bound > tol",
        error_bound=ErrorBound(max_abs=1e-2),
        metadata={"tol": 1e-6},
    )
    d_bad_tol = loopty.Derivation(
        d_final.kernel,
        _term=d_final.term,
        _origin=d_final.origin,
        _steps=(bad_step,),
        _facts=(),
    )
    with pytest.raises(DerivationRefusal, match="exceeds tol"):
        d_bad_tol.audit()


def test_invalid_verb_dispatch_raises_derivation_error() -> None:
    d = derive(_seed_kernel)
    with pytest.raises(DerivationError):
        d.evaluate("out", method="nonexistent")
    with pytest.raises(DerivationError):
        d.recurrence("out", "k", solver="nonexistent")
    with pytest.raises(DerivationError):
        d.stabilize("out", method="nonexistent")
    with pytest.raises(DerivationError):
        d.approximate("out", tol=1e-3, method="nonexistent")
    with pytest.raises(DerivationError):
        d.factor("out", method="nonexistent")
    with pytest.raises(DerivationError):
        d.accelerate("out", method="nonexistent")
    with pytest.raises(DerivationError):
        d.reduce_domain("out", rule="nonexistent")
    with pytest.raises(DerivationError):
        d.solve_structured("out", structure="nonexistent")
    with pytest.raises(DerivationError):
        d.integrate("out", method="nonexistent")
    with pytest.raises(DerivationError):
        d.parallelize_math("out", method="nonexistent")


# ---------------------------------------------------------------------------
# 12. End-to-End Multi-Step Derive -> Schedule -> Ring Buffer -> compile_c()
# ---------------------------------------------------------------------------


def test_end_to_end_derive_stabilize_compensated_sum_compile_c() -> None:
    recipe = rules.stabilize() | rules.compensated_sum("out", method="neumaier")
    d = derive(_cancel_plus_sum_kernel) | recipe
    rep = d.audit()
    assert rep.refuted_count == 0
    assert rep.soundness_tier is SoundnessTier.ACCURACY_RESCUE

    compiled = d.schedule().compile_c()
    rng = np.random.default_rng(7)
    x = rng.uniform(-1e-8, 1e-8, size=(4, 64)).astype(np.float64)
    out = np.zeros(4, dtype=np.float64)
    compiled(x=x, out=out)

    expected = np.sum(np.expm1(x), axis=1)
    np.testing.assert_allclose(out, expected, rtol=1e-13, atol=1e-20)


def test_end_to_end_derive_clenshaw_ring_buffer_compile_c() -> None:
    # Textbook cosine series -> stabilize -> Goertzel-Clenshaw -> ISL-verified
    # register ring buffer -> zero-copy Native-C execution!
    d = (
        derive(_cheb_sum_kernel)
        .stabilize()
        .evaluate("out", axis="k", method="clenshaw", family=FourierCosSin)
    )
    assert _audited(d) == "tested"
    sched = d.schedule().ring_buffer("u", "t", mode="registers")
    compiled = sched.compile_c()

    rng = np.random.default_rng(42)
    c = rng.normal(size=12).astype(np.float64)
    x = rng.uniform(0.1, 2.5, size=16).astype(np.float64)
    out = np.zeros(16, dtype=np.float64)
    compiled(c=c, x=x, out=out)

    ks = np.arange(12, dtype=np.float64)
    expected = np.cos(x[:, None] * ks[None, :]) @ c
    np.testing.assert_allclose(out, expected, rtol=1e-12, atol=1e-12)


def test_end_to_end_derive_clenshaw_compile_c() -> None:
    d = (
        derive(_cheb_sum_kernel)
        .stabilize()
        .evaluate("out", axis="k", method="clenshaw", family=FourierCosSin)
    )
    assert _audited(d) == "tested"
    compiled = d.schedule().compile_c()

    rng = np.random.default_rng(99)
    c = rng.normal(size=10).astype(np.float64)
    x = rng.uniform(0.05, 3.0, size=8).astype(np.float64)
    out = np.zeros(8, dtype=np.float64)
    compiled(c=c, x=x, out=out)

    ks = np.arange(10, dtype=np.float64)
    expected = np.cos(x[:, None] * ks[None, :]) @ c
    np.testing.assert_allclose(out, expected, rtol=1e-12, atol=1e-12)


def test_dim_generic_and_clifford_coexist_with_derive() -> None:
    from loopty.derive import clifford
    from loopty.ir import dim_generic

    # 2D hypercube butterfly + Clifford Cl(3,0,0) reflection
    x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    y = dim_generic.hypercube_butterfly(2, x)
    x_back = dim_generic.hypercube_butterfly(2, y, inverse=True)
    np.testing.assert_allclose(x_back, x, rtol=1e-13, atol=1e-13)

    cl3 = clifford.CliffordAlgebra(3, 0, 0)
    errs = clifford.verify_clifford_identities(cl3)
    assert all(e < 1e-12 for e in errs.values())
