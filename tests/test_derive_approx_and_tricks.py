# ruff: noqa: F821
"""Tests & stress tests for ``loopty.derive.approx`` and ``loopty.derive.tricks``."""

from __future__ import annotations

import math

import numpy as np
import pytest
from lanky.ledger import Status
from lanky.terms import Var

from loopty import (
    Arr,
    Fin,
    Real,
    Schedule,
    decided_facts,
    dims,
    kernel,
    reduce_max,
    reduce_sum,
)
from loopty.derive.accuracy import DerivationError, TransformEvidence
from loopty.derive.approx import (
    DERIVE_METHODS as APPROX_METHODS,
)
from loopty.derive.approx import (
    ApproximationCertificationError,
    addition_chain,
    base_change,
    granlund_montgomery_u32,
    minimax_approx,
    newton_refine,
    pade_approx,
    strength_reduce,
)
from loopty.derive.tricks import (
    DERIVE_METHODS as TRICKS_METHODS,
)
from loopty.derive.tricks import (
    chan_parallel_merge,
    decasteljau,
    erfcx_tail_safe,
    factor_butterfly,
    gauss_3m,
    kahan_heron_area,
    kahan_vector_angle,
    karatsuba_poly,
    morton_decode,
    morton_encode,
    online_softmax,
    stable_givens,
    welford_variance,
    winograd_conv1d,
)
from loopty.math import (
    arccos,
    arctan,
    bit_and,
    bit_or,
    erf,
    erfc,
    exp,
    log,
    lshift,
    rshift,
    sin,
    sqrt,
    tanh,
)
from loopty.math import (
    pow as l_pow,
)

n = Var("n")
m = Var("m")
d = Var("d")


# ---------------------------------------------------------------------------
# Module-level @kernel definitions
# ---------------------------------------------------------------------------


@kernel
def k_rsqrt(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
    for i in Fin[n]:
        out[i] = 1.0 / sqrt(x[i])


@kernel
def k_rcp(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
    for i in Fin[n]:
        out[i] = 1.0 / x[i]


@kernel
def k_cbrt(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
    for i in Fin[n]:
        out[i] = l_pow(x[i], 1.0 / 3.0)


@kernel
def k_exp(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
    for i in Fin[n]:
        out[i] = exp(x[i])


@kernel
def k_tanh(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
    for i in Fin[n]:
        out[i] = tanh(x[i])


@kernel
def k_gelu(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
    for i in Fin[n]:
        out[i] = 0.5 * x[i] * (1.0 + erf(x[i] / 1.4142135623730951))


@kernel
def k_sigmoid(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
    for i in Fin[n]:
        out[i] = 1.0 / (1.0 + exp(-x[i]))


@kernel
def k_sin(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
    for i in Fin[n]:
        out[i] = sin(x[i])


@kernel
def k_atan(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
    for i in Fin[n]:
        out[i] = arctan(x[i])


@kernel
def k_erfcx(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
    for i in Fin[n]:
        out[i] = exp(x[i] * x[i]) * erfc(x[i])


@kernel
def k_trans(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
    for i in Fin[n]:
        out[i] = exp(x[i]) + log(y[i]) + l_pow(y[i], x[i])


@kernel
def k_pow15(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
    for i in Fin[n]:
        out[i] = (x[i] ** 15) / 8.0


@kernel
def k_udiv_3(x: Arr[Fin[n], np.uint32], out: Arr[Fin[n], np.uint32]):
    for i in Fin[n]:
        out[i] = x[i] // np.uint32(3)


@kernel
def k_udiv_7(x: Arr[Fin[n], np.uint32], out: Arr[Fin[n], np.uint32]):
    for i in Fin[n]:
        out[i] = x[i] // np.uint32(7)


@kernel
def k_udiv_10(x: Arr[Fin[n], np.uint32], out: Arr[Fin[n], np.uint32]):
    for i in Fin[n]:
        out[i] = x[i] // np.uint32(10)


@kernel
def k_udiv_16(x: Arr[Fin[n], np.uint32], out: Arr[Fin[n], np.uint32]):
    for i in Fin[n]:
        out[i] = x[i] // np.uint32(16)


@kernel
def k_udiv_137(x: Arr[Fin[n], np.uint32], out: Arr[Fin[n], np.uint32]):
    for i in Fin[n]:
        out[i] = x[i] // np.uint32(137)


@kernel
def naive_sm(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
    s: Arr[Fin[1], Real]
    s[0] = reduce_sum(exp(x[j]) for j in Fin[n])
    for j in Fin[n]:
        out[j] = exp(x[j]) / s[0]


@kernel
def safe_sm_2d(x: Arr[Fin[m], Fin[n], Real], out: Arr[Fin[m], Fin[n], Real]):
    mx: Arr[Fin[m], Real]
    sm: Arr[Fin[m], Real]
    if n > 0:
        for i in Fin[m]:
            mx[i] = reduce_max(x[i, j] for j in Fin[n])
            sm[i] = reduce_sum(exp(x[i, j] - mx[i]) for j in Fin[n])
            for j in Fin[n]:
                out[i, j] = exp(x[i, j] - mx[i]) / sm[i]


@kernel
def naive_var(x: Arr[Fin[n], Real], out: Arr[Fin[1], Real]):
    s1: Arr[Fin[1], Real]
    s2: Arr[Fin[1], Real]
    s1[0] = reduce_sum(x[i] for i in Fin[n])
    s2[0] = reduce_sum(x[i] * x[i] for i in Fin[n])
    out[0] = s2[0] / n - (s1[0] / n) * (s1[0] / n)


@kernel
def cmul_4m(
    ar: Arr[Fin[n], Real],
    ai: Arr[Fin[n], Real],
    br: Arr[Fin[n], Real],
    bi: Arr[Fin[n], Real],
    or_: Arr[Fin[n], Real],
    oi: Arr[Fin[n], Real],
):
    for i in Fin[n]:
        or_[i] = ar[i] * br[i] - ai[i] * bi[i]
        oi[i] = ar[i] * bi[i] + ai[i] * br[i]


@kernel
def conv3(x: Arr[Fin[n + 2], Real], w: Arr[Fin[3], Real], out: Arr[Fin[n], Real]):
    for i in Fin[n]:
        out[i] = x[i] * w[0] + x[i + 1] * w[1] + x[i + 2] * w[2]


@kernel
def poly4(a: Arr[Fin[4], Real], b: Arr[Fin[4], Real], out: Arr[Fin[7], Real]):
    for k in out.dom:
        out[k] = reduce_sum(a[i] * b[j] for i in a.dom for j in b.dom if i + j == k)


def both_set(i, j, bit):
    """1 where ``i`` and ``j`` both have the bit worth ``bit``."""
    return ((i // bit) % 2) * ((j // bit) % 2)


@kernel
def wht8(x: Arr[Fin[8], Real], out: Arr[Fin[8], Real]):
    for i in out.dom:
        out[i] = reduce_sum(
            (1 - 2 * both_set(i, j, 1))
            * (1 - 2 * both_set(i, j, 2))
            * (1 - 2 * both_set(i, j, 4))
            * x[j]
            for j in x.dom
        )


@kernel
def naive_angle(
    u: Arr[Fin[m], Fin[d], Real],
    v: Arr[Fin[m], Fin[d], Real],
    out: Arr[Fin[m], Real],
):
    for i in Fin[m]:
        dp = reduce_sum(u[i, k] * v[i, k] for k in Fin[d])
        nu = sqrt(reduce_sum(u[i, k] * u[i, k] for k in Fin[d]))
        nv = sqrt(reduce_sum(v[i, k] * v[i, k] for k in Fin[d]))
        out[i] = arccos(dp / (nu * nv))


@kernel
def naive_heron(
    a: Arr[Fin[n], Real],
    b: Arr[Fin[n], Real],
    c: Arr[Fin[n], Real],
    out: Arr[Fin[n], Real],
):
    for i in Fin[n]:
        s = 0.5 * (a[i] + b[i] + c[i])
        out[i] = sqrt(s * (s - a[i]) * (s - b[i]) * (s - c[i]))


@kernel
def naive_givens(
    a: Arr[Fin[n], Real],
    b: Arr[Fin[n], Real],
    c: Arr[Fin[n], Real],
    s: Arr[Fin[n], Real],
    r: Arr[Fin[n], Real],
):
    for i in Fin[n]:
        rr = sqrt(a[i] * a[i] + b[i] * b[i])
        c[i] = a[i] / rr
        s[i] = b[i] / rr
        r[i] = rr


def moved(value, frm, to):
    """The bit number ``frm`` of ``value``, at the place ``to``."""
    bit = bit_and(rshift(value, np.uint32(frm)), np.uint32(1))
    return lshift(bit, np.uint32(to))


def spread(value, bits, dims, axis):
    """The first ``bits`` bits of ``value``, one at every place ``dims * b + axis``."""
    out = moved(value, 0, axis)
    for b in range(1, bits):
        out = bit_or(out, moved(value, b, dims * b + axis))
    return out


def gather(code, bits, dims, axis):
    """What ``spread`` put into ``code``."""
    out = moved(code, axis, 0)
    for b in range(1, bits):
        out = bit_or(out, moved(code, dims * b + axis, b))
    return out


@kernel
def m2_enc(
    x: Arr[Fin[n], np.uint32],
    y: Arr[Fin[n], np.uint32],
    out: Arr[Fin[n], np.uint32],
):
    for i in Fin[n]:
        out[i] = bit_or(spread(x[i], 16, 2, 0), spread(y[i], 16, 2, 1))


@kernel
def m2_dec(
    code: Arr[Fin[n], np.uint32],
    x: Arr[Fin[n], np.uint32],
    y: Arr[Fin[n], np.uint32],
):
    for i in Fin[n]:
        x[i] = gather(code[i], 16, 2, 0)
        y[i] = gather(code[i], 16, 2, 1)


@kernel
def m3_enc(
    x: Arr[Fin[n], np.uint32],
    y: Arr[Fin[n], np.uint32],
    z: Arr[Fin[n], np.uint32],
    out: Arr[Fin[n], np.uint32],
):
    for i in Fin[n]:
        out[i] = bit_or(
            bit_or(spread(x[i], 10, 3, 0), spread(y[i], 10, 3, 1)),
            spread(z[i], 10, 3, 2),
        )


@kernel
def m3_dec(
    code: Arr[Fin[n], np.uint32],
    x: Arr[Fin[n], np.uint32],
    y: Arr[Fin[n], np.uint32],
    z: Arr[Fin[n], np.uint32],
):
    for i in Fin[n]:
        x[i] = gather(code[i], 10, 3, 0)
        y[i] = gather(code[i], 10, 3, 1)
        z[i] = gather(code[i], 10, 3, 2)


@kernel
def bezier3(t: Arr[Fin[n], Real], ctrl: Arr[Fin[4], Real], out: Arr[Fin[n], Real]):
    for i in Fin[n]:
        s = 1.0 - t[i]
        out[i] = (
            s * s * s * ctrl[0]
            + 3.0 * t[i] * s * s * ctrl[1]
            + 3.0 * t[i] * t[i] * s * ctrl[2]
            + t[i] * t[i] * t[i] * ctrl[3]
        )


@kernel
def cubic(t: Arr[Fin[n], Real], ctrl: Arr[Fin[4], Real], out: Arr[Fin[n], Real]):
    for i in Fin[n]:
        out[i] = reduce_sum(ctrl[k] * t[i] ** k for k in ctrl.dom)


def _assert_verified(
    dk, ev: TransformEvidence, *, expected_tier: str, values: Status = Status.TESTED
) -> None:
    """``values`` is what is known of the numbers where a comparison is all there is."""
    assert isinstance(ev, TransformEvidence)
    assert ev.verified is (values is Status.TESTED)
    assert ev.tier == expected_tier
    assert len(ev.ledger_facts) >= 1
    for f in ev.ledger_facts:
        compared = f.provenance.get("oracle") == "random numbers"
        assert f.status is (values if compared else Status.DECIDED), f.statement
    isl_facts = decided_facts(dk.term)
    refuted = [f for f in isl_facts if f.status == Status.REFUTED]
    assert not refuted, f"ISL refuted obligations: {refuted}"


# ===========================================================================
# PART 1: loopty.derive.approx (Tier 3 certified approximations & strength red)
# ===========================================================================


@pytest.mark.parametrize(
    "op,method,steps,tol",
    [
        ("rsqrt", "newton", 2, 1e-4),
        ("rsqrt", "halley", 2, 1e-6),
        ("rcp", "newton", 3, 1e-6),
        ("rcp", "halley", 2, 1e-6),
        ("cbrt", "newton", 2, 1e-6),
        ("cbrt", "halley", 1, 1e-5),
    ],
)
def test_newton_refine_certified_bounds_and_c_execution(
    op: str, method: str, steps: int, tol: float
) -> None:
    domain = (0.5, 2.0)
    knl_map = {"rsqrt": k_rsqrt, "rcp": k_rcp, "cbrt": k_cbrt}
    ref_map = {
        "rsqrt": lambda xs: 1.0 / np.sqrt(xs),
        "rcp": lambda xs: 1.0 / xs,
        "cbrt": np.cbrt,
    }

    dk, ev = newton_refine(
        knl_map[op], op=op, steps=steps, method=method, domain=domain, tol=tol
    )
    _assert_verified(dk, ev, expected_tier="bounded_approx")
    assert ev.max_error_bound is not None
    assert ev.max_error_bound <= tol

    xs = np.linspace(domain[0], domain[1], 1025, dtype=np.float64)
    out = np.zeros_like(xs)
    dk.compile_c()(x=xs, out=out)
    actual_err = float(np.max(np.abs(out - ref_map[op](xs))))
    assert actual_err <= ev.max_error_bound


def test_newton_refine_refuses_uncertifiable_tol() -> None:
    with pytest.raises(ApproximationCertificationError, match="L_inf error"):
        newton_refine(
            k_rsqrt,
            op="rsqrt",
            steps=1,
            method="newton",
            domain=(0.25, 4.0),
            tol=1e-12,
        )


@pytest.mark.parametrize(
    "func_name,domain,tol,eval_scheme",
    [
        ("exp", (-1.0, 1.0), 1e-7, "horner"),
        ("exp", (-1.0, 1.0), 1e-7, "estrin"),
        ("tanh", (-2.0, 2.0), 1e-5, "horner"),
        ("gelu", (-3.0, 3.0), 1e-4, "estrin"),
        ("sigmoid", (-3.0, 3.0), 1e-5, "horner"),
        ("sin", (-1.5, 1.5), 1e-8, "horner"),
        ("atan", (-1.0, 1.0), 1e-6, "estrin"),
        ("erfcx", (0.0, 3.0), 1e-5, "horner"),
    ],
)
def test_minimax_approx_certified_and_compiled(
    func_name: str, domain: tuple[float, float], tol: float, eval_scheme: str
) -> None:
    knl_map = {
        "exp": k_exp,
        "tanh": k_tanh,
        "gelu": k_gelu,
        "sigmoid": k_sigmoid,
        "sin": k_sin,
        "atan": k_atan,
        "erfcx": k_erfcx,
    }
    ref_map = {
        "exp": np.exp,
        "tanh": np.tanh,
        "gelu": lambda xs: np.array(
            [0.5 * v * (1.0 + math.erf(v / math.sqrt(2.0))) for v in xs]
        ),
        "sigmoid": lambda xs: 1.0 / (1.0 + np.exp(-xs)),
        "sin": np.sin,
        "atan": np.arctan,
        "erfcx": lambda xs: np.array([math.exp(v * v) * math.erfc(v) for v in xs]),
    }

    dk, ev = minimax_approx(
        knl_map[func_name],
        func=func_name,
        domain=domain,
        tol=tol,
        max_degree=16,
        eval_scheme=eval_scheme,
    )
    _assert_verified(dk, ev, expected_tier="bounded_approx")
    assert ev.max_error_bound is not None
    assert ev.max_error_bound <= tol

    xs = np.linspace(domain[0], domain[1], 1025, dtype=np.float64)
    out = np.zeros_like(xs)
    dk.compile_c()(x=xs, out=out)
    actual_err = float(np.max(np.abs(out - ref_map[func_name](xs))))
    assert actual_err <= ev.max_error_bound


def test_minimax_approx_refuses_when_max_degree_insufficient() -> None:
    with pytest.raises(ApproximationCertificationError, match="could not reach"):
        minimax_approx(k_exp, func="exp", domain=(-3.0, 3.0), tol=1e-10, max_degree=3)


def test_pade_approx_certified_pole_free_and_refusal() -> None:
    dk, ev = pade_approx(
        k_tanh, func="tanh", domain=(-3.0, 3.0), num_deg=5, den_deg=4, tol=1e-5
    )
    _assert_verified(dk, ev, expected_tier="bounded_approx")
    assert ev.higham_report["certified_min_abs_denominator"] > 0.1
    assert ev.max_error_bound is not None and ev.max_error_bound <= 1e-5

    xs = np.linspace(-3.0, 3.0, 1025, dtype=np.float64)
    out = np.zeros_like(xs)
    dk.compile_c()(x=xs, out=out)
    assert float(np.max(np.abs(out - np.tanh(xs)))) <= ev.max_error_bound

    with pytest.raises(ApproximationCertificationError, match="L_inf error"):
        pade_approx(
            k_tanh, func="tanh", domain=(-3.0, 3.0), num_deg=1, den_deg=1, tol=1e-8
        )


def test_base_change_exp_log_pow() -> None:
    dk, ev = base_change(k_trans)
    _assert_verified(dk, ev, expected_tier="exact")
    xs = np.array([0.5, 1.2, -0.7], dtype=np.float64)
    ys = np.array([1.5, 2.5, 3.5], dtype=np.float64)
    out = np.zeros_like(xs)
    dk.compile_c()(x=xs, y=ys, out=out)
    want = np.exp(xs) + np.log(ys) + np.power(ys, xs)
    np.testing.assert_allclose(out, want, rtol=1e-13)


def test_strength_reduce_addition_chain_reciprocal_and_granlund_montgomery() -> None:
    assert len(addition_chain(15)) == 5
    assert len(addition_chain(23)) == 6

    dk, ev = strength_reduce(k_pow15)
    _assert_verified(dk, ev, expected_tier="exact")
    rules = {r["rule"]: r for r in ev.higham_report["reductions"]}
    assert rules["addition_chain"]["muls"] == 5
    assert rules["reciprocal_const"]["bit_exact"] is True

    xs = np.array([0.5, 1.1, -1.2, 2.0], dtype=np.float64)
    out = np.zeros_like(xs)
    dk.compile_c()(x=xs, out=out)
    np.testing.assert_allclose(out, (xs**15) / 8.0, rtol=1e-14)

    udiv_cases = [
        (3, k_udiv_3),
        (7, k_udiv_7),
        (10, k_udiv_10),
        (16, k_udiv_16),
        (137, k_udiv_137),
    ]
    for d_const, k_udiv in udiv_cases:
        plan = granlund_montgomery_u32(d_const)
        if d_const == 7:
            assert plan.add_indicator is True
        if d_const == 16:
            assert plan.is_power_of_two is True and plan.shift == 4

        dk_d, ev_d = strength_reduce(k_udiv)
        _assert_verified(dk_d, ev_d, expected_tier="exact")
        test_u = np.array(
            [0, 1, d_const - 1, d_const, d_const + 1, 123456789, 2**31 - 1, 2**32 - 1],
            dtype=np.uint32,
        )
        out_u = np.zeros_like(test_u)
        dk_d.compile_c()(x=test_u, out=out_u)
        np.testing.assert_array_equal(out_u, test_u // np.uint32(d_const))


# ===========================================================================
# PART 2: loopty.derive.tricks (Cross-Domain Gems)
# ===========================================================================


def test_online_softmax_overflow_free_1d_and_2d() -> None:
    dk, ev = online_softmax(naive_sm)
    _assert_verified(dk, ev, expected_tier="accuracy_rescue")

    logits = np.array([1000.0, 1001.0, 1002.0], dtype=np.float64)
    out = np.zeros_like(logits)
    dk.compile_c()(x=logits, out=out)
    shifted = logits - np.max(logits)
    want = np.exp(shifted) / np.sum(np.exp(shifted))
    np.testing.assert_allclose(out, want, rtol=1e-14)
    assert abs(float(np.sum(out)) - 1.0) < 1e-15

    dk2, ev2 = online_softmax(safe_sm_2d)
    _assert_verified(dk2, ev2, expected_tier="accuracy_rescue")
    x2 = np.array(
        [[1000.0, 1001.0, 999.0], [-1000.0, -999.0, -1001.0]], dtype=np.float64
    )
    o2 = np.zeros_like(x2)
    dk2.compile_c()(x=x2, out=o2)
    for row_i in range(2):
        s_r = x2[row_i] - np.max(x2[row_i])
        np.testing.assert_allclose(
            o2[row_i], np.exp(s_r) / np.sum(np.exp(s_r)), rtol=1e-14
        )


rows, cols = dims("rows cols")


@kernel
def _row_variances(
    x: Arr[Fin[rows], Fin[cols], np.float64], var: Arr[Fin[rows], np.float64]
):
    for i in var.dom:
        mean = reduce_sum(x[i, j] for j in Fin[cols]) / cols
        var[i] = reduce_sum((x[i, k] - mean) ** 2 for k in Fin[cols]) / cols


@kernel
def _prefix_means(
    x: Arr[Fin[rows], Fin[cols], np.float64], var: Arr[Fin[rows], np.float64]
):
    for i in var.dom:
        var[i] = reduce_sum(
            (x[i, k] - reduce_sum(x[i, j] for j in Fin[k])) ** 2 for k in Fin[cols]
        )


def test_welford_variance_of_a_mean_written_inside_the_sum() -> None:
    """The mean is a sum in a sum, and the steps are not in the outer one."""
    made, evidence = welford_variance(_row_variances)
    _assert_verified(made, evidence, expected_tier="accuracy_rescue")
    x = 1e6 + np.random.default_rng(5).standard_normal((3, 7))
    var = np.zeros(3)
    made.compile_c()(x=x, var=var)
    np.testing.assert_allclose(var, x.var(axis=1), rtol=1e-9)
    native = np.zeros(3)
    made(x=x, var=native)
    np.testing.assert_allclose(native, x.var(axis=1), rtol=1e-9)


def test_welford_variance_refuses_a_sum_over_part_of_the_row() -> None:
    with pytest.raises(DerivationError, match="depend on k"):
        welford_variance(_prefix_means)


def test_welford_variance_catastrophic_cancellation_and_chan_merge() -> None:
    dk, ev = welford_variance(naive_var, ddof=0)
    _assert_verified(dk, ev, expected_tier="accuracy_rescue")

    rng = np.random.default_rng(123)
    deltas = rng.standard_normal(512)
    xs = 1e9 + deltas
    # True variance of the float64 array xs (computed via exact shifted mean)
    exact_var = float(np.mean((xs - np.mean(xs)) ** 2))

    naive_out = np.zeros(1, dtype=np.float64)
    Schedule(naive_var, target="c").compiled()(x=xs, out=naive_out)
    wf_out = np.zeros(1, dtype=np.float64)
    dk.compile_c()(x=xs, out=wf_out)

    # Naive has O(kappa^2 * u) ~ 100 error; Welford has O(kappa * u) ~ 1e-7.
    assert abs(float(naive_out[0]) - exact_var) > 10.0
    assert abs(float(wf_out[0]) - exact_var) < 1e-7

    dk_c, ev_c = chan_parallel_merge()
    _assert_verified(
        dk_c, ev_c, expected_tier="accuracy_rescue", values=Status.ASSUMED
    )
    a_blk, b_blk = xs[:200], xs[200:]
    na = np.array([float(len(a_blk))], dtype=np.float64)
    nb = np.array([float(len(b_blk))], dtype=np.float64)
    ma = np.array([float(np.mean(a_blk))], dtype=np.float64)
    mb = np.array([float(np.mean(b_blk))], dtype=np.float64)
    m2a = np.array([float(np.sum((a_blk - ma[0]) ** 2))], dtype=np.float64)
    m2b = np.array([float(np.sum((b_blk - mb[0]) ** 2))], dtype=np.float64)
    no, mo, m2o = np.zeros(1), np.zeros(1), np.zeros(1)
    dk_c.compile_c()(
        n_a=na,
        mean_a=ma,
        m2_a=m2a,
        n_b=nb,
        mean_b=mb,
        m2_b=m2b,
        n_out=no,
        mean_out=mo,
        m2_out=m2o,
    )
    assert no[0] == 512.0
    assert abs(float(m2o[0] / no[0]) - exact_var) < 1e-7


def test_gauss_3m_winograd_karatsuba_butterfly() -> None:
    dk_g, ev_g = gauss_3m(cmul_4m)
    _assert_verified(dk_g, ev_g, expected_tier="exact")
    assert ev_g.higham_report["muls_after"] == 3
    assert ev_g.higham_report["stability_ratio_3m_over_4m"] > 2.0
    rng = np.random.default_rng(11)
    ar, ai = rng.standard_normal(16), rng.standard_normal(16)
    br, bi = rng.standard_normal(16), rng.standard_normal(16)
    or_, oi = np.zeros(16), np.zeros(16)
    dk_g.compile_c()(ar=ar, ai=ai, br=br, bi=bi, or_=or_, oi=oi)
    np.testing.assert_allclose(or_, ar * br - ai * bi, rtol=1e-14)
    np.testing.assert_allclose(oi, ar * bi + ai * br, rtol=1e-14)

    dk_w, ev_w = winograd_conv1d(conv3)
    _assert_verified(dk_w, ev_w, expected_tier="exact")
    assert ev_w.higham_report["muls_per_tile_after"] == 4
    comp_w = dk_w.compile_c()
    w = np.array([0.25, -0.5, 1.25], dtype=np.float64)
    for length in (1, 2, 16, 17):
        x = rng.standard_normal(length + 2)
        out = np.zeros(length)
        comp_w(x=x, w=w, out=out)
        want = np.convolve(x, w[::-1], mode="valid")
        np.testing.assert_allclose(out, want, rtol=1e-14)

    dk_k, ev_k = karatsuba_poly(poly4, length=4)
    _assert_verified(dk_k, ev_k, expected_tier="exact")
    assert ev_k.higham_report["muls_after"] == 9
    pa = np.array([1.5, -2.0, 3.25, 0.5], dtype=np.float64)
    pb = np.array([-0.5, 4.0, -1.0, 2.0], dtype=np.float64)
    po = np.zeros(7, dtype=np.float64)
    dk_k.compile_c()(a=pa, b=pb, out=po)
    np.testing.assert_allclose(po, np.convolve(pa, pb), rtol=1e-14)

    dk_b, ev_b = factor_butterfly(wht8, size=8)
    _assert_verified(dk_b, ev_b, expected_tier="exact")
    assert ev_b.higham_report["muls_after"] == 0
    h2 = np.array([[1.0, 1.0], [1.0, -1.0]])
    h8 = np.kron(np.kron(h2, h2), h2)
    xv = rng.standard_normal(8)
    ov = np.zeros(8)
    dk_b.compile_c()(x=xv, out=ov)
    np.testing.assert_allclose(ov, h8 @ xv, rtol=1e-14)


def test_kahan_vector_angle_and_heron_and_stable_givens() -> None:
    dk_a, ev_a = kahan_vector_angle(naive_angle)
    _assert_verified(dk_a, ev_a, expected_tier="accuracy_rescue")

    thetas = np.array([1e-8, math.pi - 1e-8, 0.5, math.pi / 2.0], dtype=np.float64)
    u = np.array([[1.0, 0.0, 0.0] for _ in thetas], dtype=np.float64)
    v = np.array([[math.cos(t), math.sin(t), 0.0] for t in thetas], dtype=np.float64)
    assert math.acos(min(1.0, float(np.dot(u[0], v[0])))) == 0.0
    out_a = np.zeros(len(thetas), dtype=np.float64)
    dk_a.compile_c()(u=u, v=v, out=out_a)
    np.testing.assert_allclose(out_a, thetas, rtol=1e-14)

    dk_h, ev_h = kahan_heron_area(naive_heron)
    _assert_verified(dk_h, ev_h, expected_tier="accuracy_rescue")
    # Classic Kahan needle triangle: (1e5, 1e5 - 1e-6, 2e-6) -> naive loses >6 digits!
    a = np.array([3.0, 1e5, 1e7], dtype=np.float64)
    b = np.array([4.0, 1e5 - 1e-6, 1e7 - 1e-8], dtype=np.float64)
    c = np.array([5.0, 2e-6, 2e-8], dtype=np.float64)
    out_h = np.zeros(3, dtype=np.float64)
    dk_h.compile_c()(a=a, b=b, c=c, out=out_h)
    from fractions import Fraction

    want_h = []
    for av, bv, cv in zip(a, b, c, strict=True):
        fa, fb, fc = Fraction(float(av)), Fraction(float(bv)), Fraction(float(cv))
        fs = (fa + fb + fc) / 2
        want_h.append(math.sqrt(float(fs * (fs - fa) * (fs - fb) * (fs - fc))))
    want_h_arr = np.array(want_h, dtype=np.float64)
    naive_h = np.zeros(3, dtype=np.float64)
    Schedule(naive_heron, target="c").compiled()(a=a, b=b, c=c, out=naive_h)
    assert abs(naive_h[2] - want_h_arr[2]) / want_h_arr[2] > 1e-3
    np.testing.assert_allclose(out_h, want_h_arr, rtol=1e-12)

    dk_gv, ev_gv = stable_givens(naive_givens)
    _assert_verified(dk_gv, ev_gv, expected_tier="accuracy_rescue")
    ga = np.array([3e250, 3e-250, 0.0, -3.0], dtype=np.float64)
    gb = np.array([4e250, 4e-250, 0.0, 4.0], dtype=np.float64)
    gc, gs, gr = np.zeros(4), np.zeros(4), np.zeros(4)
    dk_gv.compile_c()(a=ga, b=gb, c=gc, s=gs, r=gr)
    np.testing.assert_allclose(gc * gc + gs * gs, np.ones(4), rtol=1e-14)
    np.testing.assert_allclose(gc * ga + gs * gb, gr, rtol=1e-14)
    assert np.all(np.abs(-gs * ga + gc * gb) <= 1e-14 * np.abs(gr) + 1e-300)
    assert np.all(np.isfinite(gr))
    np.testing.assert_allclose(np.abs(gr), [5e250, 5e-250, 0.0, 5.0], rtol=1e-14)


@kernel
def power_sum(
    c: Arr[Fin[K], np.float64], x: Arr[Fin[N], np.float64], out: Arr[Fin[N], np.float64]
):
    for i in out.dom:
        out[i] = reduce_sum(c[k] * x[i] ** k for k in c.dom)


def test_decasteljau_tells_the_points_from_the_coefficients() -> None:
    """The coefficients come first here, and were taken for the points."""
    derived, _ = decasteljau(power_sum, degree=4, from_monomial=True)
    assert not [f for f in derived.facts() if f.status is Status.REFUTED]
    c = np.array([1.0, -2.5, 3.0, -1.25, 0.5])
    x = np.linspace(0.0, 1.0, 9)
    out = np.zeros_like(x)
    derived.compile_c()(c=c, x=x, out=out)
    np.testing.assert_allclose(out, np.polyval(c[::-1], x), rtol=1e-13)
    # another length is another degree
    with pytest.raises(ValueError, match="needs K == 5"):
        derived.compile_c()(c=c[:4], x=x, out=out)


def test_morton_2d_3d_decasteljau_and_erfcx_tail_safe() -> None:
    dk_e2, ev_e2 = morton_encode(m2_enc, dims=2)
    dk_d2, ev_d2 = morton_decode(m2_dec, dims=2)
    _assert_verified(dk_e2, ev_e2, expected_tier="exact")
    _assert_verified(dk_d2, ev_d2, expected_tier="exact")
    ux = np.array([0, 1, 2, 3, 5, 12345, 65535], dtype=np.uint32)
    uy = np.array([0, 0, 1, 3, 7, 54321, 65535], dtype=np.uint32)
    code2 = np.zeros_like(ux)
    dk_e2.compile_c()(x=ux, y=uy, out=code2)
    rx, ry = np.zeros_like(ux), np.zeros_like(uy)
    dk_d2.compile_c()(code=code2, x=rx, y=ry)
    np.testing.assert_array_equal(rx, ux)
    np.testing.assert_array_equal(ry, uy)
    assert int(code2[2]) == 6

    dk_e3, ev_e3 = morton_encode(m3_enc, dims=3)
    dk_d3, ev_d3 = morton_decode(m3_dec, dims=3)
    _assert_verified(dk_e3, ev_e3, expected_tier="exact")
    _assert_verified(dk_d3, ev_d3, expected_tier="exact")
    ux3 = np.array([0, 1, 5, 511, 1023], dtype=np.uint32)
    uy3 = np.array([0, 2, 7, 256, 1023], dtype=np.uint32)
    uz3 = np.array([0, 3, 9, 777, 1023], dtype=np.uint32)
    code3 = np.zeros_like(ux3)
    dk_e3.compile_c()(x=ux3, y=uy3, z=uz3, out=code3)
    rx3, ry3, rz3 = np.zeros_like(ux3), np.zeros_like(uy3), np.zeros_like(uz3)
    dk_d3.compile_c()(code=code3, x=rx3, y=ry3, z=rz3)
    np.testing.assert_array_equal(rx3, ux3)
    np.testing.assert_array_equal(ry3, uy3)
    np.testing.assert_array_equal(rz3, uz3)

    dk_dc, ev_dc = decasteljau(bezier3, degree=3)
    _assert_verified(dk_dc, ev_dc, expected_tier="accuracy_rescue")
    ts = np.linspace(0.0, 1.0, 17, dtype=np.float64)
    ctrl = np.array([0.0, 1.0, -0.5, 2.0], dtype=np.float64)
    out_dc = np.zeros_like(ts)
    dk_dc.compile_c()(t=ts, ctrl=ctrl, out=out_dc)
    want_dc = (
        (1 - ts) ** 3 * ctrl[0]
        + 3 * (1 - ts) ** 2 * ts * ctrl[1]
        + 3 * (1 - ts) * ts**2 * ctrl[2]
        + ts**3 * ctrl[3]
    )
    np.testing.assert_allclose(out_dc, want_dc, rtol=1e-14, atol=1e-15)

    dk_dcm, ev_dcm = decasteljau(cubic, degree=3, from_monomial=True)
    _assert_verified(dk_dcm, ev_dcm, expected_tier="accuracy_rescue")
    mono = np.array([1.0, -2.5, 3.0, -1.25], dtype=np.float64)
    out_dcm = np.zeros_like(ts)
    dk_dcm.compile_c()(t=ts, ctrl=mono, out=out_dcm)
    want_mono = mono[0] + mono[1] * ts + mono[2] * ts**2 + mono[3] * ts**3
    np.testing.assert_allclose(out_dcm, want_mono, rtol=1e-14, atol=1e-15)

    dk_ex, ev_ex = erfcx_tail_safe(k_erfcx)
    _assert_verified(dk_ex, ev_ex, expected_tier="accuracy_rescue")
    assert ev_ex.max_error_bound is None
    ex = np.array(
        [-1.0, 0.0, 2.0, 4.0, 5.0, 30.0, 1000.0, 1e50, 1e100], dtype=np.float64
    )
    naive_o = np.zeros_like(ex)
    Schedule(k_erfcx, target="c").compiled()(x=ex, out=naive_o)
    assert np.isnan(naive_o[5]) and np.isnan(naive_o[8])

    safe_o = np.zeros_like(ex)
    dk_ex.compile_c()(x=ex, out=safe_o)
    assert np.all(np.isfinite(safe_o))
    np.testing.assert_allclose(
        safe_o[:4], [math.exp(v * v) * math.erfc(v) for v in ex[:4]], rtol=1e-14
    )
    inv_sqrt_pi = 1.0 / math.sqrt(math.pi)
    asymp_30 = inv_sqrt_pi / 30.0 * (1.0 - 0.5 / 900.0 + 0.75 / 810000.0)
    assert abs(safe_o[5] - asymp_30) / safe_o[5] < 1e-8
    np.testing.assert_allclose(safe_o[6:], inv_sqrt_pi / ex[6:], rtol=1e-6)


def test_approx_and_tricks_derive_methods_registries() -> None:
    expected_approx = {
        "newton_refine",
        "minimax_approx",
        "pade_approx",
        "base_change",
        "strength_reduce",
    }
    expected_tricks = {
        "online_softmax",
        "welford_variance",
        "chan_parallel_merge",
        "gauss_3m",
        "winograd_conv1d",
        "karatsuba_poly",
        "factor_butterfly",
        "kahan_vector_angle",
        "kahan_heron_area",
        "stable_givens",
        "morton_encode",
        "morton_decode",
        "decasteljau",
        "erfcx_tail_safe",
    }
    assert expected_approx <= set(APPROX_METHODS)
    assert expected_tricks <= set(TRICKS_METHODS)
    assert all(callable(fn) for fn in APPROX_METHODS.values())
    assert all(callable(fn) for fn in TRICKS_METHODS.values())
