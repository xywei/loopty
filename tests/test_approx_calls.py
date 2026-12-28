"""Calls of ``exp``, ``cos`` and ``sin`` as polynomials, with two bounds that hold."""

from __future__ import annotations

import math
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
from lanky.ledger import Status

from loopty import Arr, Fin, Real, derive, dims, kernel, let, reduce_sum
from loopty.derive import approx, approx_calls
from loopty.derive.accuracy import DerivationError
from loopty.derive.approx_calls import Plan, approximate_calls, bounds, make_plan
from loopty.math import cos, exp, sin, sqrt

n, m = dims("n m")


@kernel
def yukawa(
    x: Arr[Fin[n], Real],
    y: Arr[Fin[m], Real],
    w: Arr[Fin[m], Real],
    kappa: Real,
    pot: Arr[Fin[n], Real],
):
    for i in pot.dom:
        pot[i] = 0.0
        for j in w.dom:
            r = let(sqrt((x[i] - y[j]) ** 2 + 1.0))
            pot[i] += exp(-kappa * r) / r * w[j]


@kernel
def yukawa_sum(
    x: Arr[Fin[n], Real],
    y: Arr[Fin[m], Real],
    w: Arr[Fin[m], Real],
    pot: Arr[Fin[n], Real],
):
    for i in pot.dom:
        pot[i] = reduce_sum(w[j] * exp(-((x[i] - y[j]) ** 2)) for j in w.dom)


@kernel
def waves(x: Arr[Fin[n], Real], re: Arr[Fin[n], Real], im: Arr[Fin[n], Real]):
    for i in x.dom:
        re[i] = 2 * cos(3 * x[i]) / (1 + x[i])
        im[i] = 2 * sin(3 * x[i]) / (1 + x[i])


@kernel
def plain_exp(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
    for i in out.dom:
        out[i] = exp(x[i])


@kernel
def single_exp(x: Arr[Fin[n], np.float32], out: Arr[Fin[n], np.float32]):
    for i in out.dom:
        out[i] = exp(x[i])


@kernel
def plain_cos(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
    for i in out.dom:
        out[i] = cos(x[i])


@kernel
def plain_sin(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
    for i in out.dom:
        out[i] = sin(x[i])


def _compiled(derivation):
    return derivation.schedule(target="c").with_host_isa().compile_c()


def _parts(derivation):
    facts = {fact.kind: fact for fact in derivation.facts}
    return facts["derive-bound"], facts["rounding-bound"]


@pytest.mark.parametrize(
    ("knl", "func", "domain", "tol", "scheme"),
    [
        (plain_exp, "exp", (-8.0, 0.0), 1e-12, "estrin"),
        (plain_exp, "exp", (-1.0, 2.0), 1e-9, "horner"),
        (plain_exp, "exp", (-40.0, 0.0), 1e-6, "estrin"),
        (single_exp, "exp", (-8.0, 0.0), 1e-5, "estrin"),
        (plain_cos, "cos", (0.0, 50.0), 1e-12, "estrin"),
        (plain_cos, "cos", (-2.0, 1.0), 1e-12, "horner"),
        (plain_sin, "sin", (-50.0, 50.0), 1e-12, "estrin"),
        (plain_sin, "sin", (0.0, 1e4), 1e-9, "estrin"),
    ],
)
def test_the_largest_error_seen_is_below_the_two_parts(knl, func, domain, tol, scheme):
    fast = derive(knl).approximate(func, tol, domain=domain, eval_scheme=scheme)
    approximation, rounding = _parts(fast)
    assert approximation.status is Status.DECIDED
    assert rounding.status is Status.DECIDED
    bound = approximation.provenance["approximation"] + rounding.provenance["rounding"]
    assert bound <= tol * 1.01

    kind = np.float32 if knl is single_exp else np.float64
    x = np.linspace(*domain, 200_001).astype(kind)
    out = np.zeros_like(x)
    _compiled(fast)(x=x, out=out)
    seen = float(np.max(np.abs(out - getattr(np, func)(x.astype(np.longdouble)))))
    assert seen <= bound
    assert bound <= 3 * seen


@pytest.mark.parametrize(
    ("knl", "func", "domain"),
    [(plain_exp, "exp", (-8.0, 0.0)), (plain_cos, "cos", (0.0, 50.0))],
)
def test_opencl_stays_below_the_bounds_too(knl, func, domain):
    cl = pytest.importorskip("pyopencl")
    cla = pytest.importorskip("pyopencl.array")
    try:
        devices = [d for p in cl.get_platforms() for d in p.get_devices()]
    except cl.Error:
        devices = []
    devices = [d for d in devices if d.double_fp_config]
    if not devices:
        pytest.skip("no OpenCL device with doubles")
    queue = cl.CommandQueue(cl.Context(devices[:1]))
    fast = derive(knl).approximate(func, 1e-12, domain=domain)
    x = np.linspace(*domain, 20_001)
    x[0] = domain[1] + 1
    out = cla.to_device(queue, np.zeros_like(x))
    fast.schedule(target="opencl").compiled(queue)(x=cla.to_device(queue, x), out=out)
    result = out.get()
    assert np.isnan(result[0])
    assert np.max(np.abs(result[1:] - getattr(np, func)(x[1:]))) <= 1e-12


def test_the_code_calls_no_library():
    fast = derive(yukawa).approximate("exp", 1e-10, domain=(-8.0, 0.0))
    code = _compiled(fast).c_source
    assert "exp(" not in code.replace("yukawa_exp(", "")
    assert "fma(" in code
    assert "static" not in code and "const double" not in code  # and holds no table


@pytest.mark.parametrize("knl", [yukawa, yukawa_sum])
def test_a_call_inside_a_formula_or_a_sum_is_replaced(knl):
    fast = derive(knl).approximate("exp", 1e-12, domain=(-9.0, 0.0))
    rng = np.random.default_rng(1)
    given = {
        "x": rng.uniform(0, 1, 20),
        "y": rng.uniform(1, 2, 30),
        "w": rng.uniform(-1, 1, 30),
    }
    if knl is yukawa:
        given["kappa"] = 3.0
    slow, new = np.zeros(20), np.zeros(20)
    knl(**given, pot=slow)
    _compiled(fast)(**given, pot=new)
    assert np.max(np.abs(new - slow)) <= 1e-12 * np.sum(np.abs(given["w"]))
    assert (
        fast.steps[-1].evidence == "tested"
    )  # the weakest: the two kernels were compared


def test_cos_and_sin_share_the_reduction():
    fast = (
        derive(waves)
        .approximate("cos", 1e-12, domain=(0.0, 40.0))
        .approximate("sin", 1e-12, domain=(0.0, 40.0))
    )
    x = np.linspace(0, 13, 500)
    re, im = np.zeros_like(x), np.zeros_like(x)
    compiled = _compiled(fast)
    compiled(x=x, re=re, im=im)
    assert np.max(np.abs(re - 2 * np.cos(3 * x) / (1 + x))) < 3e-12
    assert np.max(np.abs(im - 2 * np.sin(3 * x) / (1 + x))) < 3e-12
    assert compiled.c_source.count("0.3183098861837907") == 1


def test_outside_of_the_interval_the_result_is_nan_or_the_library_s():
    x = np.array([-8.0, 0.0, np.nextafter(0.0, 1.0), -8.1, 700.0, np.nan, np.inf])
    out = np.zeros_like(x)
    _compiled(derive(plain_exp).approximate("exp", 1e-9, domain=(-8.0, 0.0)))(
        x=x, out=out
    )
    assert np.isfinite(out[:2]).all()
    assert np.isnan(out[2:]).all()
    asked = derive(plain_exp).approximate(
        "exp", 1e-9, domain=(-8.0, 0.0), outside="call"
    )
    _compiled(asked)(x=x, out=out)
    np.testing.assert_allclose(out[2:], np.exp(x[2:]), rtol=1e-14)


# {{{ faults that have to be caught


def _known(plan, bound):
    """Whether the claim that ``plan`` is within ``bound`` still goes through."""
    found = bounds(plan)
    return found.approximation + found.rounding <= Fraction(bound)


@pytest.mark.parametrize(
    ("func", "domain"),
    [("exp", (-8.0, 0.0)), ("cos", (0.0, 50.0)), ("sin", (0.0, 50.0))],
)
def test_a_changed_coefficient_is_caught(func, domain):
    plan, found = make_plan(func, domain, 1e-12)
    assert _known(plan, 1e-12)
    for index in range(plan.degree + 1):
        changed = list(plan.coefficients)
        changed[index] += 1e-10
        wrong = replace(plan, coefficients=tuple(changed))
        assert not _known(wrong, 1e-12) or abs(1e-10 * plan.center**index) < 1e-13
        if index < 3:
            inner = Fraction(found.approximation)
            assert not approx_calls._decided_by_lanky(wrong, inner)


def test_a_polynomial_for_a_narrower_interval_is_caught():
    plan, _ = make_plan("exp", (-1.0, 0.0), 1e-12)
    assert not _known(replace(plan, low=-2.0), 1e-12)
    plan, _ = make_plan("cos", (0.0, 1.0), 1e-12)
    with pytest.raises(
        DerivationError, match="is for angles up to 1, and the interval"
    ):
        bounds(replace(plan, high=3.0))
    plan, _ = make_plan("cos", (0.0, 50.0), 1e-12)
    with pytest.raises(DerivationError, match="for angles up to 1.5"):
        bounds(replace(plan, reach=1.5))


@pytest.mark.parametrize("func", ["cos", "sin"])
def test_a_wrong_constant_of_the_reduction_is_caught(func, monkeypatch):
    plan, _ = make_plan(func, (0.0, 50.0), 1e-12)
    first, second = plan.half_turn
    assert not _known(replace(plan, half_turn=(first,)), 1e-15)
    assert not _known(replace(plan, half_turn=(first, second + 1e-12)), 1e-12)
    with pytest.raises(DerivationError, match="constant of the reduction is wrong"):
        bounds(replace(plan, per_half_turn=0.32))
    # and no such plan is made
    wrong = (first, -second), plan.per_half_turn
    monkeypatch.setattr(approx_calls, "_split_pi", lambda bits: wrong)
    with pytest.raises(DerivationError, match="no polynomial for"):
        make_plan(func, (0.0, 50.0), 1e-15)
    monkeypatch.setattr(
        approx_calls, "_split_pi", lambda bits: ((3.14159265,), wrong[1])
    )
    with pytest.raises(DerivationError, match="no polynomial for"):
        make_plan(func, (0.0, 50.0), 1e-9)


def test_pi_is_between_its_two_fractions():
    below, above = approx_calls._pi()
    assert below < above < below + Fraction(1, 10**50)
    assert float(below) == float(above) == math.pi
    # sin(pi) = 0 to more digits than a float holds
    assert abs(approx_calls._value("sin", (below + above) / 2)) < Fraction(1, 10**45)


# }}}


# {{{ what each part says


class _Exact:
    """Runs the formula on fractions, without rounding."""

    def number(self, value):
        return Fraction(value)

    def mul(self, a, b):
        return a * b

    def fma(self, a, b, c, size=None):
        assert size is None or abs(a * b + c) <= size
        return a * b + c

    def rint(self, a):
        return Fraction(round(a))

    def sign(self, k):
        return -1 if k % 2 else 1

    def keep(self, value):
        return value


@pytest.mark.parametrize(
    ("knl", "func", "domain"),
    [
        (plain_exp, "exp", (-20.0, 0.0)),
        (plain_cos, "cos", (0.0, 50.0)),
        (plain_cos, "cos", (0.0, 5.0)),
        (plain_sin, "sin", (-9.0, 50.0)),
    ],
)
def test_rounding_alone_stays_below_its_part(knl, func, domain):
    plan, found = make_plan(func, domain, 1e-10)
    x = np.random.default_rng(2).uniform(*domain, 400)
    out = np.zeros_like(x)
    _compiled(derive(knl).approximate(func, 1e-10, domain=domain))(x=x, out=out)
    seen = max(
        abs(
            Fraction(float(got))
            - approx_calls._evaluate(plan, Fraction(float(at)), _Exact())
        )
        for at, got in zip(x, out, strict=True)
    )
    assert 0 < seen <= found.rounding <= 60 * seen


def test_what_lanky_does_not_decide_says_tested(monkeypatch):
    monkeypatch.setattr(approx_calls, "_decided_by_lanky", lambda plan, bound: "")
    approximation, rounding = _parts(
        derive(plain_exp).approximate("exp", 1e-9, domain=(-8.0, 0.0))
    )
    assert approximation.status is Status.TESTED
    assert "which is no bound" in approximation.statement
    assert rounding.status is Status.DECIDED


def test_fast_math_is_refused():
    """It would void the rounding part, and the NaN outside of the interval."""
    fast = derive(plain_exp).approximate("exp", 1e-9, domain=(-8.0, 0.0))
    with pytest.raises(ValueError, match="approximate_calls"):
        fast.schedule(target="c").compile_c(fast_math=True)


def test_the_two_parts_are_never_one_number():
    fast = derive(plain_exp).approximate("exp", 1e-9, domain=(-8.0, 0.0))
    approximation, rounding = _parts(fast)
    assert "Rounding is not counted here" in approximation.statement
    assert "-ffast-math, voids it" in rounding.statement
    assert (
        "(decided)" in fast.steps[-1].summary and "rounding" in fast.steps[-1].summary
    )


def test_a_tolerance_below_the_rounding_is_refused():
    with pytest.raises(DerivationError, match="from rounding"):
        derive(plain_exp).approximate("exp", 1e-17, domain=(-8.0, 0.0))


def test_what_is_missing_is_said():
    with pytest.raises(DerivationError, match="needs domain="):
        derive(plain_exp).approximate("exp", 1e-9)
    with pytest.raises(DerivationError, match="plain_exp does not call sin"):
        approximate_calls(plain_exp, "sin", 1e-9, domain=(0.0, 1.0))
    with pytest.raises(DerivationError, match="low < high"):
        derive(plain_exp).approximate("exp", 1e-9, domain=(1.0, 1.0))
    with pytest.raises(DerivationError, match="outside must be"):
        derive(plain_exp).approximate("exp", 1e-9, domain=(0.0, 1.0), outside="clamp")


@pytest.mark.parametrize("target", ["pot", None])
@pytest.mark.parametrize("take", [approx.minimax_approx, approx.pade_approx])
def test_a_whole_statement_is_not_replaced_for_a_call_inside(take, target):
    # the polynomial stood in place of the whole sum, and the fact said ``assumed``
    given = {"num_deg": 6, "den_deg": 6} if take is approx.pade_approx else {}
    with pytest.raises(DerivationError, match=r'approximate\("exp", tol, domain='):
        take(yukawa_sum, target, func="exp", domain=(-1.0, 0.0), tol=1e-6, **given)


def test_a_plan_reads_as_a_sentence():
    plan = Plan("exp", -8.0, 0.0, (1.0, 1.0, 0.5), -0.25, squarings=4)
    assert str(plan) == (
        "exp on [-8, 0] is a polynomial of degree 2 in x / 16, squared 4 times"
    )


def test_argument_error_propagation_in_bounds_and_derive():
    # Exact Lipschitz bound propagation for exp, cos, sin
    plan_exp, b_exp = make_plan("exp", (-8.0, 0.0), 1e-10, arg_error=1e-11)
    assert b_exp.argument_error >= Fraction(1, 10**11)
    assert b_exp.total <= Fraction(1, 10**10)

    plan_cos, b_cos = make_plan(
        "cos", (0.0, 50.0), 1e-10, arg_error=Fraction(1, 10**11)
    )
    assert b_cos.argument_error == Fraction(1, 10**11)
    assert b_cos.total <= Fraction(1, 10**10)

    # Perturbed arguments stay inside the total certified bound
    fast = derive(plain_exp).approximate(
        "exp", 1e-9, domain=(-8.0, 0.0), arg_error=1e-10
    )
    facts_by_kind = {f.kind: f for f in fast.facts}
    assert "argument-error-bound" in facts_by_kind
    arg_fact = facts_by_kind["argument-error-bound"]
    assert arg_fact.status is Status.DECIDED
    total_bound = (
        facts_by_kind["derive-bound"].provenance["approximation"]
        + facts_by_kind["rounding-bound"].provenance["rounding"]
        + arg_fact.provenance["argument_error"]
    )
    assert total_bound <= 1e-9 * 1.01

    x_true = np.linspace(-7.9, -0.1, 10_000)
    dx = 1e-10 * np.cos(np.arange(x_true.size))
    x_hat = x_true + dx
    out = np.zeros_like(x_hat)
    _compiled(fast)(x=x_hat, out=out)
    seen = float(np.max(np.abs(out - np.exp(x_true))))
    assert seen <= total_bound

    # When arg_error alone exceeds tol, derivation refuses cleanly
    with pytest.raises(DerivationError, match="argument error propagation"):
        derive(plain_exp).approximate("exp", 1e-10, domain=(-8.0, 0.0), arg_error=2e-10)

    # Negative arg_error is refused
    with pytest.raises(DerivationError, match="arg_error must be"):
        make_plan("exp", (-8.0, 0.0), 1e-10, arg_error=-1e-12)


@pytest.mark.parametrize("target", ["opencl", "cuda"])
@pytest.mark.parametrize(
    ("knl", "func", "domain"),
    [
        (plain_exp, "exp", (-8.0, 0.0)),
        (plain_cos, "cos", (0.0, 50.0)),
        (plain_sin, "sin", (-50.0, 50.0)),
    ],
)
def test_opencl_and_cuda_codegen_emit_pure_fma_polynomials(target, knl, func, domain):
    from loopty import emit_code

    fast = derive(knl).approximate(func, 1e-12, domain=domain)
    sched = fast.schedule(target=target).on_groups(fast.kernel.i)
    assert sched.buildable == (True, "")
    code = emit_code(sched)
    # Remove kernel entrypoint name before checking for library call
    scrubbed = code.replace(f"{fast.kernel.term.name}(", "")
    assert f"{func}(" not in scrubbed
    assert "fma(" in code


# }}}
