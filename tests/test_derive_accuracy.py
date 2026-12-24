# ruff: noqa: F821
"""Tests & adversarial accuracy stress tests for ``loopty.derive.accuracy`` (Tier 2)."""

from __future__ import annotations

import decimal
import math
from fractions import Fraction

import numpy as np
import pytest
from lanky.ledger import Status
from lanky.terms import Var

from loopty import Arr, Fin, Real, Schedule, decided_facts, kernel, reduce_sum
from loopty.derive.accuracy import (
    DERIVE_METHODS,
    DerivationError,
    TransformEvidence,
    cancellation_rescue,
    cody_waite,
    compensated_dot,
    compensated_sum,
    dd_add,
    dd_mul,
    double_double,
    fast_two_sum,
    kahan_diff_of_products,
    ozaki_slice,
    two_prod,
    two_sum,
)
from loopty.math import cos, exp, log, rint, sqrt

n = Var("n")
m = Var("m")
_PI_OVER_2 = math.pi / 2.0


# ---------------------------------------------------------------------------
# Module-level @kernel definitions
# ---------------------------------------------------------------------------


@kernel
def eft_prod_kernel(
    x: Arr[Fin[n], Real],
    y: Arr[Fin[n], Real],
    hi: Arr[Fin[n], Real],
    lo: Arr[Fin[n], Real],
):
    for i in Fin[n]:
        p_i, e_i = two_prod(x[i], y[i])
        hi[i] = p_i
        lo[i] = e_i


@kernel
def naive_sum(x: Arr[Fin[n], Real], out: Arr[Fin[1], Real]):
    out[0] = reduce_sum(x[i] for i in Fin[n])


@kernel
def row_sum(x: Arr[Fin[m], Fin[n], Real], out: Arr[Fin[m], Real]):
    for i in Fin[m]:
        out[i] = reduce_sum(x[i, j] for j in Fin[n])


@kernel
def dot_fp32(
    a: Arr[Fin[n], np.float32],
    b: Arr[Fin[n], np.float32],
    out: Arr[Fin[1], np.float32],
):
    out[0] = reduce_sum(a[i] * b[i] for i in Fin[n])


@kernel
def det2x2(
    a: Arr[Fin[n], Real],
    b: Arr[Fin[n], Real],
    c: Arr[Fin[n], Real],
    d: Arr[Fin[n], Real],
    out: Arr[Fin[n], Real],
):
    for i in Fin[n]:
        out[i] = a[i] * b[i] - c[i] * d[i]


@kernel
def k_expm1(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
    for i in Fin[n]:
        out[i] = exp(x[i]) - 1.0


@kernel
def k_log1p(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
    for i in Fin[n]:
        out[i] = log(1.0 + x[i])


@kernel
def k_hypot(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
    for i in Fin[n]:
        out[i] = sqrt(x[i] * x[i] + y[i] * y[i])


@kernel
def k_half(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
    for i in Fin[n]:
        out[i] = 1.0 - cos(x[i])


@kernel
def k_rat(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
    for i in Fin[n]:
        out[i] = sqrt(x[i] * x[i] + 1.0) - x[i]


@kernel
def k_lae(a: Arr[Fin[n], Real], b: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
    for i in Fin[n]:
        out[i] = log(exp(a[i]) + exp(b[i]))


@kernel
def k_sp(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
    for i in Fin[n]:
        out[i] = log(1.0 + exp(x[i]))


@kernel
def k_quad(
    a: Arr[Fin[n], Real],
    b: Arr[Fin[n], Real],
    c: Arr[Fin[n], Real],
    out: Arr[Fin[n], Real],
):
    for i in Fin[n]:
        out[i] = (-b[i] + sqrt(b[i] * b[i] - 4.0 * a[i] * c[i])) / (2.0 * a[i])


@kernel
def naive_reduce(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
    for i in Fin[n]:
        out[i] = x[i] - rint(x[i] / _PI_OVER_2) * _PI_OVER_2


@kernel
def ill_dot(a: Arr[Fin[n], Real], b: Arr[Fin[n], Real], out: Arr[Fin[1], Real]):
    out[0] = reduce_sum(a[i] * b[i] for i in Fin[n])


def _assert_verified(
    dk, ev: TransformEvidence, *, expected_tier: str, values: Status = Status.TESTED
) -> None:
    """``values`` is what is known of the numbers where a comparison is all there is."""
    assert isinstance(ev, TransformEvidence)
    # the bound of a bounded approximation is worked out by hand and not checked
    compared = values is Status.TESTED
    assert ev.verified is (compared and expected_tier != "bounded_approx")
    assert ev.tier == expected_tier
    assert len(ev.ledger_facts) >= 1
    for f in ev.ledger_facts:
        if f.kind == "rounding-bound":
            assert f.status is Status.ASSUMED
            continue
        compared = f.provenance.get("oracle") == "random numbers"
        assert f.status is (values if compared else Status.DECIDED), f.statement
    isl_facts = decided_facts(dk.term)
    refuted = [f for f in isl_facts if f.status == Status.REFUTED]
    assert not refuted, f"ISL refuted obligations: {refuted}"
    all_facts = dk.facts()
    assert not [f for f in all_facts if f.status == Status.REFUTED]


# ---------------------------------------------------------------------------
# 1. EFT building blocks (native + symbolic composition inside @kernel)
# ---------------------------------------------------------------------------


def test_eft_building_blocks_exact_scalar_and_symbolic() -> None:
    a = 1.0 + 2.0**-27
    b = 2.0**-40 + 2.0**-52
    s, e = two_sum(a, b)
    assert Fraction(s) + Fraction(e) == Fraction(a) + Fraction(b)

    s2, e2 = fast_two_sum(a, b)
    assert Fraction(s2) + Fraction(e2) == Fraction(a) + Fraction(b)

    with pytest.raises(DerivationError, match="precondition"):
        fast_two_sum(1e-10, 1.0)

    p, ep = two_prod(math.pi, math.e)
    assert Fraction(p) + Fraction(ep) == Fraction(math.pi) * Fraction(math.e)

    dd_s = dd_add((1e16, 0.0), (1.0, 0.0))
    dd_s = dd_add(dd_s, (-1e16, 0.0))
    assert dd_s[0] + dd_s[1] == 1.0

    dd_p = dd_mul((math.pi, 0.0), (math.e, 0.0))
    exact_pe = Fraction(math.pi) * Fraction(math.e)
    err_dd = abs(float(Fraction(dd_p[0]) + Fraction(dd_p[1]) - exact_pe))
    assert err_dd < 1e-30

    comp = Schedule(eft_prod_kernel, target="c").compiled()
    xs = np.array([math.pi, 1.0 + 1e-8, 3.7], dtype=np.float64)
    ys = np.array([math.e, 1.0 - 1e-8, 1.3], dtype=np.float64)
    hi_o = np.zeros_like(xs)
    lo_o = np.zeros_like(xs)
    comp(x=xs, y=ys, hi=hi_o, lo=lo_o)
    for xv, yv, hv, lv in zip(xs, ys, hi_o, lo_o, strict=True):
        assert Fraction(float(hv)) + Fraction(float(lv)) == Fraction(
            float(xv)
        ) * Fraction(float(yv))


# ---------------------------------------------------------------------------
# 2. Compensated summation (Kahan, Neumaier, Klein)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["kahan", "neumaier", "klein"])
def test_compensated_sum_adversarial_cancellation(method: str) -> None:
    dk, ev = compensated_sum(naive_sum, method=method)
    _assert_verified(dk, ev, expected_tier="accuracy_rescue")
    if method != "kahan":  # its source gives no constant
        report = ev.higham_report
        assert report["derived_error_bound"] < report["naive_error_bound"]

    comp = dk.compile_c()
    xs_kahan = np.array([1e16, 1.0, 1.0, 1.0, 1.0, -1e16], dtype=np.float64)
    naive_val = float(sum(xs_kahan))
    out = np.zeros(1, dtype=np.float64)
    comp(x=xs_kahan, out=out)
    assert naive_val == 0.0
    assert out[0] == 4.0

    if method in ("neumaier", "klein"):
        xs_neu = np.array([1.0, 1e16, 1.0, -1e16], dtype=np.float64)
        out2 = np.zeros(1, dtype=np.float64)
        comp(x=xs_neu, out=out2)
        assert float(sum(xs_neu)) == 0.0
        assert out2[0] == 2.0

    if method == "klein":
        xs_klein = np.array([1e16, 1.0, 1e-15, -1e16, -1.0], dtype=np.float64)
        out3 = np.zeros(1, dtype=np.float64)
        comp(x=xs_klein, out=out3)
        assert abs(out3[0] - 1e-15) < 1e-29


def test_compensated_sum_2d_batched_rows() -> None:
    dk, ev = compensated_sum(row_sum, target="out", method="neumaier")
    _assert_verified(dk, ev, expected_tier="accuracy_rescue")

    xs = np.array(
        [
            [1.0, 1e16, 1.0, -1e16],
            [2.5, 1e16, 3.5, -1e16],
            [1e16, 0.25, -1e16, 0.75],
        ],
        dtype=np.float64,
    )
    out = np.zeros(3, dtype=np.float64)
    dk.compile_c()(x=xs, out=out)
    np.testing.assert_allclose(out, [2.0, 6.0, 1.0], rtol=0.0, atol=1e-15)


# ---------------------------------------------------------------------------
# 3. Ogita-Rump-Oishi Dot2 compensated dot product (FP64-grade in FP32!)
# ---------------------------------------------------------------------------


def test_compensated_dot_fp64_grade_in_fp32() -> None:
    dk, ev = compensated_dot(dot_fp32)
    _assert_verified(dk, ev, expected_tier="accuracy_rescue")
    assert ev.higham_report["effective_precision_bits"] == 48

    a = np.array([1e7, 1.0, -1e7, 1.0, 1e7, 0.5, -1e7, 0.5], dtype=np.float32)
    b = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    exact = float(np.dot(a.astype(np.float64), b.astype(np.float64)))
    naive_out = np.zeros(1, dtype=np.float32)
    Schedule(dot_fp32, target="c").compiled()(a=a, b=b, out=naive_out)

    dot2_out = np.zeros(1, dtype=np.float32)
    dk.compile_c()(a=a, b=b, out=dot2_out)

    assert abs(float(naive_out[0]) - exact) >= 0.5
    assert float(dot2_out[0]) == exact

    rng = np.random.default_rng(42)
    v = rng.standard_normal(64).astype(np.float32)
    a2 = np.concatenate(([np.float32(1e4)], v, [np.float32(-1e4)])).astype(np.float32)
    b2 = np.concatenate(([np.float32(1e4 + 0.125)], v, [np.float32(1e4)])).astype(
        np.float32
    )
    exact2 = float(
        sum(
            Fraction(float(x)) * Fraction(float(y)) for x, y in zip(a2, b2, strict=True)
        )
    )
    naive2 = np.zeros(1, dtype=np.float32)
    Schedule(dot_fp32, target="c").compiled()(a=a2, b=b2, out=naive2)
    dot2_2 = np.zeros(1, dtype=np.float32)
    dk.compile_c()(a=a2, b=b2, out=dot2_2)
    err_naive = abs(float(naive2[0]) - exact2)
    err_dot2 = abs(float(dot2_2[0]) - exact2)
    assert err_dot2 < 1e-4 * max(err_naive, 1.0)
    assert err_dot2 <= 2e-4


# ---------------------------------------------------------------------------
# 4. Kahan difference of products (<= 1.5 ulp near cancellation)
# ---------------------------------------------------------------------------


def test_kahan_diff_of_products_cancellation_stress() -> None:
    dk, ev = kahan_diff_of_products(det2x2)
    _assert_verified(dk, ev, expected_tier="accuracy_rescue")
    assert ev.higham_report["max_ulp_bound"] == 1.5

    a = np.array([33962.035, 1.0 + 2.0**-26, 94906265.625], dtype=np.float64)
    b = np.array([-30438.8, 1.0 - 2.0**-26, 94906267.0], dtype=np.float64)
    c = np.array([41563.4, 1.0, 94906265.625 + 1.0], dtype=np.float64)
    d = np.array([-24872.0, 1.0, 94906266.0], dtype=np.float64)

    naive_out = np.zeros_like(a)
    Schedule(det2x2, target="c").compiled()(a=a, b=b, c=c, d=d, out=naive_out)

    kahan_out = np.zeros_like(a)
    dk.compile_c()(a=a, b=b, c=c, d=d, out=kahan_out)

    for i in range(len(a)):
        exact = float(
            Fraction(float(a[i])) * Fraction(float(b[i]))
            - Fraction(float(c[i])) * Fraction(float(d[i]))
        )
        ulp = float(np.spacing(abs(exact))) if exact != 0.0 else 1e-300
        err_kahan = abs(float(kahan_out[i]) - exact)
        assert err_kahan <= 1.5 * ulp + 1e-300

    exact2 = float(
        Fraction(float(a[2])) * Fraction(float(b[2]))
        - Fraction(float(c[2])) * Fraction(float(d[2]))
    )
    assert abs(float(naive_out[2]) - exact2) > 0.1
    assert abs(float(kahan_out[2]) - exact2) == 0.0


# ---------------------------------------------------------------------------
# 5. Herbie-style cancellation_rescue (all 8 rules)
# ---------------------------------------------------------------------------


def test_cancellation_rescue_all_eight_rules() -> None:
    xs = np.array([1e-15, -1e-15, 1e-12], dtype=np.float64)

    # 1. expm1
    dk, ev = cancellation_rescue(k_expm1, rules="expm1")
    _assert_verified(dk, ev, expected_tier="accuracy_rescue")
    out_r = np.zeros_like(xs)
    dk.compile_c()(x=xs, out=out_r)
    np.testing.assert_allclose(out_r, np.expm1(xs), rtol=1e-15)
    assert (
        abs((math.exp(1e-15) - 1.0) - math.expm1(1e-15)) / abs(math.expm1(1e-15)) > 0.05
    )

    # 2. log1p
    dk, ev = cancellation_rescue(k_log1p, rules="log1p")
    _assert_verified(dk, ev, expected_tier="accuracy_rescue")
    out_r = np.zeros_like(xs)
    dk.compile_c()(x=xs, out=out_r)
    np.testing.assert_allclose(out_r, np.log1p(xs), rtol=1e-15)

    # 3. hypot (overflow rescue at 1e200!)
    dk, ev = cancellation_rescue(k_hypot, rules="hypot")
    _assert_verified(dk, ev, expected_tier="accuracy_rescue")
    hx = np.array([3e200, 3e-200], dtype=np.float64)
    hy = np.array([4e200, 4e-200], dtype=np.float64)
    ho = np.zeros_like(hx)
    dk.compile_c()(x=hx, y=hy, out=ho)
    np.testing.assert_allclose(ho, [5e200, 5e-200], rtol=1e-14)

    # 4. half_angle: 1 - cos(x)
    dk, ev = cancellation_rescue(k_half, rules="half_angle")
    _assert_verified(dk, ev, expected_tier="accuracy_rescue")
    ax = np.array([1e-8, 1e-10], dtype=np.float64)
    ao = np.zeros_like(ax)
    dk.compile_c()(x=ax, out=ao)
    assert 1.0 - math.cos(1e-10) == 0.0
    np.testing.assert_allclose(ao, 0.5 * ax * ax, rtol=1e-14)

    # 5. rationalize: sqrt(x*x + 1) - x (safe for BOTH x = +1e8 and x = -1e8!)
    dk, ev = cancellation_rescue(k_rat, rules="rationalize")
    _assert_verified(dk, ev, expected_tier="accuracy_rescue")
    rx = np.array([1e8, 1e10, -1e8], dtype=np.float64)
    ro = np.zeros_like(rx)
    dk.compile_c()(x=rx, out=ro)
    assert math.sqrt(1e10**2 + 1.0) - 1e10 == 0.0
    np.testing.assert_allclose(ro, [0.5e-8, 0.5e-10, 2e8], rtol=1e-13)

    # 6. log_add_exp (overflow rescue at 1000.0!)
    dk, ev = cancellation_rescue(k_lae, rules="log_add_exp")
    _assert_verified(dk, ev, expected_tier="accuracy_rescue")
    la = np.array([1000.0, -1000.0], dtype=np.float64)
    lb = np.array([1000.0, -1001.0], dtype=np.float64)
    lo = np.zeros_like(la)
    dk.compile_c()(a=la, b=lb, out=lo)
    np.testing.assert_allclose(
        lo, [1000.0 + math.log(2.0), -1000.0 + math.log1p(math.exp(-1.0))], rtol=1e-14
    )

    # 7. softplus: log(1 + exp(x)) (overflow rescue at x = 1000.0!)
    dk, ev = cancellation_rescue(k_sp, rules="softplus")
    _assert_verified(dk, ev, expected_tier="accuracy_rescue")
    sx = np.array([1000.0, 0.0, -1000.0], dtype=np.float64)
    so = np.zeros_like(sx)
    dk.compile_c()(x=sx, out=so)
    np.testing.assert_allclose(so, [1000.0, math.log(2.0), 0.0], rtol=1e-14, atol=1e-15)

    # 8. citardauq stable quadratic root
    dk, ev = cancellation_rescue(k_quad, rules="citardauq")
    _assert_verified(dk, ev, expected_tier="accuracy_rescue")
    qa = np.array([1.0, 1.0], dtype=np.float64)
    qb = np.array([1e8, -1e8], dtype=np.float64)
    qc = np.array([1.0, 1.0], dtype=np.float64)
    qo = np.zeros_like(qa)
    dk.compile_c()(a=qa, b=qb, c=qc, out=qo)
    naive_root = (-1e8 + math.sqrt(1e16 - 4.0)) / 2.0
    exact_root = -1.0 / (1e8 * 0.5 + math.sqrt(0.25e16 - 1.0))
    assert abs(naive_root - exact_root) / abs(exact_root) > 1e-2
    assert abs(float(qo[0]) - exact_root) / abs(exact_root) < 1e-14
    assert abs(float(qo[1]) - 1e8) / 1e8 < 1e-14


# ---------------------------------------------------------------------------
# 6. Cody-Waite range reduction, Double-Double, and Ozaki mantissa slicing
# ---------------------------------------------------------------------------


def test_cody_waite_high_precision_range_reduction() -> None:
    dk, ev = cody_waite(naive_reduce, period="pi_over_2", parts=3)
    _assert_verified(dk, ev, expected_tier="accuracy_rescue")
    assert ev.higham_report["effective_period_bits"] == 159

    with decimal.localcontext() as ctx:
        ctx.prec = 80
        pi_over_2_dec = decimal.Decimal(
            "1.570796326794896619231321691639751442098584699687552910487472296"
        )
        xs = np.array([1e8, 1e9, 1e10], dtype=np.float64)
        exact_rem = []
        for xv in xs:
            xd = decimal.Decimal.from_float(float(xv))
            k = (xd / pi_over_2_dec).to_integral_value(rounding=decimal.ROUND_HALF_EVEN)
            exact_rem.append(float(xd - k * pi_over_2_dec))
        exact_rem_arr = np.array(exact_rem, dtype=np.float64)

    naive_out = np.zeros_like(xs)
    Schedule(naive_reduce, target="c").compiled()(x=xs, out=naive_out)
    cw_out = np.zeros_like(xs)
    dk.compile_c()(x=xs, out=cw_out)

    err_naive = float(np.max(np.abs(naive_out - exact_rem_arr)))
    err_cw = float(np.max(np.abs(cw_out - exact_rem_arr)))
    assert err_naive > 1e-7
    assert err_cw < 1e-14


def test_double_double_accumulator_promotion() -> None:
    dk, ev = double_double(ill_dot, accumulators=["out"])
    _assert_verified(dk, ev, expected_tier="accuracy_rescue")
    assert ev.higham_report["effective_mantissa_bits"] == 106

    a = np.array([1e8, 1.0, -1e8, 1.0], dtype=np.float64)
    b = np.array([1e8, 1.0, 1e8, 1.0], dtype=np.float64)
    naive_out = np.zeros(1, dtype=np.float64)
    Schedule(ill_dot, target="c").compiled()(a=a, b=b, out=naive_out)
    dd_out = np.zeros(1, dtype=np.float64)
    dk.compile_c()(a=a, b=b, out=dd_out)
    assert naive_out[0] == 1.0
    assert dd_out[0] == 2.0


@pytest.mark.parametrize("slice_dtype,slices", [("int8", 8), ("fp16", 7)])
def test_ozaki_slice_fp64_grade_dot_via_low_precision_slices(
    slice_dtype: str, slices: int
) -> None:
    dk, ev = ozaki_slice(ill_dot, slices=slices, slice_dtype=slice_dtype)
    _assert_verified(dk, ev, expected_tier="bounded_approx")
    assert ev.higham_report["bound_per"] == "length * max|a| * max|b| of the sum"

    rng = np.random.default_rng(7)
    a = rng.standard_normal(32)
    b = rng.standard_normal(32)
    exact = float(
        sum(Fraction(float(x)) * Fraction(float(y)) for x, y in zip(a, b, strict=True))
    )
    oz_out = np.zeros(1, dtype=np.float64)
    comp = dk.compile_c()
    comp(a=a, b=b, out=oz_out)
    assert abs(float(oz_out[0]) - exact) < 1e-13 * abs(exact)

    if slice_dtype == "int8":
        a_bad = np.array([1e8, 1.0, -1e8, 1.0], dtype=np.float64)
        b_bad = np.array([1e8, 1.0, 1e8, 1.0], dtype=np.float64)
        oz_bad = np.zeros(1, dtype=np.float64)
        comp(a=a_bad, b=b_bad, out=oz_bad)
        assert abs(float(oz_bad[0]) - 2.0) < 1e-12


def test_accuracy_derive_methods_registry() -> None:
    expected = {
        "compensated_sum",
        "compensated_dot",
        "kahan_diff_of_products",
        "cancellation_rescue",
        "cody_waite",
        "double_double",
        "ozaki_slice",
    }
    assert expected <= set(DERIVE_METHODS)
    assert all(callable(fn) for fn in DERIVE_METHODS.values())
