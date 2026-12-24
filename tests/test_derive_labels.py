"""What a derived step says it knows is what something checked, and no more.

Each test plants one way in which a step could say more than that: a status nobody
set, a bound from samples, a verifier nobody checked, a formula from the literature.
"""

from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from lanky.ledger import Fact, Status

from loopty import Arr, Fin, Real, Schedule, derive, dims, kernel, reduce_sum
from loopty.derive import (
    ChebyshevT,
    DerivationRefusal,
    DerivationStep,
    ErrorBound,
    MonomialPower,
    SoundnessTier,
    accuracy,
    approx,
    predicates,
    recurrence,
    series,
    structured,
)
from loopty.derive._dispatch import ingest_result
from loopty.ir.library import library
from loopty.math import cos, exp, ipow
from loopty.schedule.streaming import IllegalStreaming, cited_fact, cited_facts_for
from loopty.verify.proof_gate import proof_gate

n, p = dims("n p")


@library(c="label_test_cheb_t", within=1e-14)
def cheb_t(k: int, x: float) -> float:
    return math.cos(k * math.acos(x))


@kernel
def horner_sum(c: Arr[Fin[p], Real], x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        y[i] = reduce_sum(c[k] * ipow(x[i], k) for k in c.dom)


@kernel
def powers(x: Arr[Fin[n], Real], out: Arr[Fin[n], Fin[p], Real]):
    for i in x.dom:
        for k in Fin[p]:
            out[i, k] = ipow(x[i], k)


@kernel
def expo(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
    for i in out.dom:
        out[i] = exp(x[i])


@kernel
def angles(phi: Arr[Fin[n], Real], out: Arr[Fin[n], Fin[p], Real]):
    for i in phi.dom:
        for k in Fin[p]:
            out[i, k] = cos(k * phi[i])


@kernel
def cheb_sum(c: Arr[Fin[p], Real], x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        y[i] = reduce_sum(c[k] * cheb_t(k, x[i]) for k in c.dom)


@kernel
def seed(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
    for i in out.dom:
        out[i] = x[i]


def step(**given) -> DerivationStep:
    said = {
        "name": "planted", "tier": SoundnessTier.EXACT, "target": "out", "axis": None,
        "proof_mode": "cas", "status": "proved", "summary": "a planted step",
    }
    return DerivationStep(**{**said, **given})


def fact(status: Status, kind: str = "derive-transform", **given) -> Fact:
    given = {"id": f"{kind}:planted", "statement": "a planted claim", **given}
    return Fact(kind=kind, status=status, **given)


# {{{ a step says what its facts say


def test_a_step_without_evidence_is_assumed() -> None:
    assert step(status="proved").status == "assumed"
    assert step(status="decided").status == "assumed"


def test_the_indexing_does_not_stand_for_the_identity() -> None:
    cells = fact(Status.DECIDED, "derive-cells", decided_by="isl")
    assert step(facts=(cells,)).status == "assumed"
    compared = fact(Status.TESTED)
    assert step(facts=(cells, compared)).status == "tested"


def test_a_step_is_as_strong_as_its_weakest_fact_and_what_that_rests_on() -> None:
    proved = fact(Status.PROVED, rests_on=("claim:planted",))
    assert step(facts=(proved,)).status == "assumed"  # the claim is nowhere to be read
    claim = fact(Status.TESTED, "claim", id="claim:planted")
    assert step(facts=(proved, claim)).status == "tested"


def test_a_lower_status_stays_as_it_was_said() -> None:
    assert step(status="tested", facts=(fact(Status.PROVED),)).status == "tested"


def test_all_proved_follows_the_weakest_link() -> None:
    made = derive(horner_sum).horner("y", "k")
    report = made.report()
    assert report.refuted_count == 0
    # exactly what the steps say: one that is not decided takes the word away
    assert not report.all_proved
    assert made.steps[-1].evidence in made.explain()
    assert made.steps[-1].evidence != "decided"


# }}}


# {{{ an error bound


def test_an_estimate_from_samples_is_no_bound() -> None:
    def bell(x: float) -> float:
        return math.exp(x)

    made = approx.minimax_approx(
        expo, func=bell, domain=(-1.0, 1.0), tol=1e-6, max_degree=12
    )
    (row,) = [f for f in made.evidence.ledger_facts if "estimated" in f.statement]
    assert row.status is Status.TESTED
    assert "no bound" in row.statement


def test_an_enclosure_stays_decided_and_says_what_it_is_about() -> None:
    """The control of the case above: interval arithmetic does give a bound."""
    made = approx.minimax_approx(
        expo, func="exp", domain=(-1.0, 1.0), tol=1e-6, max_degree=12
    )
    (row,) = [f for f in made.evidence.ledger_facts if f.kind == "derive-bound"]
    assert row.status is Status.DECIDED
    assert row.decided_by == "interval arithmetic"
    assert "off by at most" in row.statement
    assert "Rounding in the kernel is not counted" in row.statement


@pytest.mark.parametrize("take", [approx.minimax_approx, approx.pade_approx])
def test_a_bound_from_a_callers_enclosure_is_assumed(take) -> None:
    """The enclosure is that of exp, and the function has a spike of height 5."""
    def spike(x: float) -> float:
        return math.exp(x) + (5.0 if abs(x - 0.123456789) < 1e-9 else 0.0)

    enclosure = approx._builtin_dual("exp")[1]
    made = take(
        expo, func=spike, interval_func=enclosure, domain=(-1.0, 1.0), tol=1e-3
    )
    (row,) = [f for f in made.evidence.ledger_facts if f.kind == "derive-bound"]
    assert (row.status, row.decided_by) == (Status.ASSUMED, None)
    assert "only if the interval_func encloses the function" in row.statement
    for said in (row.provenance, made.evidence.higham_report):
        assert "claimed_max_error" in said
        assert not {"certified_bound", "certified_max_error"} & set(said)
    step = derive(expo).approximate(
        "out", 1e-3, method=take.__name__.partition("_")[0], func=spike,
        interval_func=enclosure, domain=(-1.0, 1.0),
    ).steps[-1]
    assert step.status == "assumed"
    assert step.error_bound.evidence == "assumed"


def test_a_bound_without_evidence_says_so() -> None:
    bound = ErrorBound(max_abs=1e-3)
    assert bound.evidence == "assumed"
    assert replace(bound, evidence="tested").text() == "max_abs~1.00e-03 (estimated)"
    with pytest.raises(DerivationRefusal):
        step(tier=SoundnessTier.BOUNDED_APPROX)


# }}}


# {{{ a recurrence


def test_a_family_without_a_verifier_is_assumed() -> None:
    family = replace(MonomialPower, cas_verifier=None)
    made = derive(powers).to_recurrence("out", "k", family=family)
    row = next(f for f in made.facts if f.kind == "derive-recurrence")
    assert row.status is Status.ASSUMED
    assert made.steps[-1].status == "assumed"


def test_the_word_of_a_callers_verifier_is_not_evidence() -> None:
    family = replace(MonomialPower, name="Trusted", cas_verifier=lambda: (True, "yes"))
    made = derive(powers).to_recurrence("out", "k", family=family)
    row = next(f for f in made.facts if f.kind == "derive-recurrence")
    assert row.status is Status.ASSUMED


def test_a_changed_copy_of_a_built_in_family_is_assumed() -> None:
    """Its verifier checks the built-in coefficients and not the ones it has."""
    rule = MonomialPower.step_rule
    family = replace(MonomialPower, step_rule=lambda *given: 2.0 * rule(*given))
    made = derive(powers).to_recurrence("out", "k", family=family)
    row = next(f for f in made.facts if f.kind == "derive-recurrence")
    assert (row.status, row.decided_by) == (Status.ASSUMED, None)
    assert "not one of them" in row.provenance["reason"]


def test_a_changed_clenshaw_coefficient_is_assumed() -> None:
    pytest.importorskip("sympy")
    family = replace(ChebyshevT, clenshaw_alpha=lambda k, x: 3 * x)
    changed, own = (
        next(
            f for f in derive(cheb_sum).clenshaw("y", "k", family=given).facts
            if f.kind == "derive-clenshaw"
        )
        for given in (family, ChebyshevT)
    )
    assert (changed.status, changed.decided_by) == (Status.ASSUMED, None)
    assert own.status is not Status.ASSUMED


@pytest.mark.parametrize("name", ["MonomialPower", "FourierCosSin", "ChebyshevT"])
def test_a_built_in_name_is_no_evidence_without_sympy(name) -> None:
    family = getattr(recurrence, name)
    changed = replace(family, step_rule=lambda *given: given[0])
    check = recurrence._fallback_verify_family_without_sympy
    assert (check(family)[1], check(changed)[1]) == ("tested", "assumed")
    scheme = recurrence._fallback_verify_polynomial_scheme_without_sympy
    assert scheme("clenshaw", family=changed)[:2] == ("assumed", None)


def test_a_simplification_by_sympy_is_heuristic() -> None:
    pytest.importorskip("sympy")
    made = derive(powers).to_recurrence("out", "k", family=MonomialPower)
    row = next(f for f in made.facts if f.kind == "derive-recurrence")
    assert row.status is Status.DECIDED
    assert row.is_heuristic
    assert "isl" not in row.decided_by


def test_lean_is_not_named_where_lean_did_not_run() -> None:
    pytest.importorskip("sympy")
    made = derive(powers).to_recurrence(
        "out", "k", family=MonomialPower, verify="lean"
    )
    row = next(f for f in made.facts if f.kind == "derive-recurrence")
    assert row.provenance["lean_ran"] is False
    assert "lean" not in str(row.decided_by).lower()
    assert "lean" not in made.steps[-1].proof_mode


def test_a_recurrence_from_a_pde_is_no_proof() -> None:
    pytest.importorskip("sympy")
    made = derive(seed).recurrence("laplace_3d", solver="pde_taylor", order=3)
    assert made.steps[-1].status == "tested"
    assert made.steps[-1].facts
    assert not made.report().all_proved


# }}}


# {{{ formulas from the literature, and matrices


@pytest.mark.parametrize(
    "take",
    [
        lambda d: d.stabilize("orient2d", method="shewchuk"),
        lambda d: d.reduce_domain("K", rule="agm", steps=5),
        lambda d: d.integrate("I", method="filon", num_nodes=12),
        lambda d: d.parallelize_math("p", method="sorting_network", n=8),
        lambda d: d.factor(method="dct_via_fft", n=8),
        lambda d: d.integrate("traj", method="verlet"),
    ],
    ids=["predicate", "series", "quadrature", "structure", "transform", "integrator"],
)
def test_a_formula_nobody_checked_is_assumed(take) -> None:
    made = take(derive(seed))
    assert made.steps[-1].status == "assumed"
    assert not made.audit().all_proved
    said = [f for f in made.steps[-1].facts if not f.kind.endswith("-cells")]
    assert any(f.status is Status.ASSUMED for f in said)


def test_a_moment_of_a_rule_does_not_stand_for_its_exactness() -> None:
    made = derive(seed).integrate("legendre", method="golub_welsch", n=8)
    facts = {f.kind: f for f in made.steps[-1].facts}
    assert facts["golub-welsch-gauss-rule"].status is Status.TESTED
    assert facts["gauss-rule-exactness"].status is Status.ASSUMED
    assert made.steps[-1].status == "assumed"


def test_a_wrong_norm_is_not_called_an_integral() -> None:
    """The weights add up to 10, and the integral of 1 over [-1, 1] is 2."""
    family = predicates.orthogonal_family("legendre")
    right = family.h
    family = replace(family, h=lambda k: 5.0 * right(k))
    made = predicates.golub_welsch(family, n=8)
    (row,) = [
        f for f in made.evidence.ledger_facts if f.kind == "golub-welsch-gauss-rule"
    ]
    assert "integral of 1" not in row.statement
    assert "that the family states" in row.statement


@pytest.mark.parametrize(
    "take, side",
    [
        (
            lambda d: d.factor("legendre", method="christoffel_darboux", degree=6),
            "christoffel-darboux-induction",
        ),
        (
            lambda d: d.recurrence(
                "bessel_j", solver="olver", max_order=8, domain=(0.5, 4.0), tol=1e-10
            ),
            "olver-truncation-bound",
        ),
    ],
    ids=["christoffel_darboux", "olver"],
)
def test_a_side_quantity_does_not_stand_for_the_kernel(take, side) -> None:
    last = take(derive(seed)).steps[-1]
    facts = {f.kind: f for f in last.facts}
    assert facts[side].status is Status.TESTED
    assert facts["derive-transform"].status is Status.ASSUMED
    assert last.status == "assumed"


@pytest.mark.parametrize(
    "take",
    [
        lambda a: accuracy.equilibrate(matrix=a),
        lambda a: accuracy.equilibrate(matrix=a, radix2=False),
        lambda a: accuracy.equilibrate(pair=(a, a)),
        lambda a: structured.sparse_matvec(matrix=a, tol=1e-14),
    ],
    ids=["matrix", "rounded", "pair", "sparse"],
)
def test_the_entries_do_not_stand_for_the_kernel(take) -> None:
    facts = take(np.array([[1.0, 3.0], [2.0, 5.0]])).evidence.ledger_facts
    (kernel_row,) = [f for f in facts if f.kind == "derive-transform"]
    assert (kernel_row.status, kernel_row.decided_by) == (Status.ASSUMED, None)
    assert "was not run" in kernel_row.statement
    entries = [f for f in facts if f.decided_by == "comparison of the entries"]
    assert entries


def test_equilibration_compares_entries_and_checks_no_proof() -> None:
    equilibrate_operator = accuracy.equilibrate_operator
    matrix = np.array([[1.0, 3.0], [2.0, 5.0]])
    exact = equilibrate_operator(matrix).certificate
    assert (exact.status, exact.decided_by) == (
        Status.DECIDED, "comparison of the entries"
    )
    assert equilibrate_operator(matrix, radix2=False).certificate.status is (
        Status.TESTED
    )


def test_a_sparse_pack_within_a_tolerance_is_tested() -> None:
    matrix = np.array([[1.0, 1e-20], [0.0, 1.0]])
    row = structured.pack_sparse_verified(matrix, tol=1e-14, mode="relative")
    assert row.certificate.status is Status.TESTED


# }}}


# {{{ gates


def test_a_minimum_holds_for_a_derived_step_too() -> None:
    family = replace(MonomialPower, cas_verifier=None)
    made = derive(powers).to_recurrence("out", "k", family=family)
    schedule = Schedule(made)
    reason, weakest, _ = proof_gate(schedule, [], minimum="tested")
    assert reason is not None
    assert "below tested" in reason
    assert weakest == "assumed"
    # an assumption that the kernel as written has not is refused without a minimum,
    # and accepted where the caller names it
    assert "was not checked" in proof_gate(schedule, [])[0]
    assert proof_gate(schedule, schedule.facts())[0] is None


# }}}


# {{{ ``verified`` of a result


def evidence(*facts: Fact, tier: str = "Exact") -> structured.TransformEvidence:
    return structured.TransformEvidence(name="planted", tier=tier, ledger_facts=facts)


def test_verified_says_no_more_than_the_facts() -> None:
    cells = fact(Status.DECIDED, "derive-cells", decided_by="isl")
    assert not evidence().verified
    assert not evidence(cells).verified  # the indexing is not the claim
    assert not evidence(cells, fact(Status.ASSUMED)).verified
    assert not evidence(
        fact(Status.DECIDED, "sparse-pack"), fact(Status.ASSUMED)
    ).verified
    for status in (Status.TESTED, Status.DECIDED, Status.PROVED):
        assert evidence(cells, fact(status)).verified
    resting = fact(Status.PROVED, rests_on=("claim:nowhere",))
    assert not evidence(resting).verified


def test_a_failed_check_is_told_apart_from_a_missing_one() -> None:
    assumed = evidence(fact(Status.ASSUMED))
    failed = evidence(fact(Status.TESTED), fact(Status.REFUTED, "derive-cells"))
    assert (assumed.verified, assumed.refuted_count) == (False, 0)
    assert (failed.verified, failed.refuted_count) == (False, 1)


@pytest.mark.parametrize("tier", ["BoundedApprox", "bounded_approx", "BOUNDED_APPROX"])
def test_a_bounded_approximation_needs_a_fact_for_its_bound(tier: str) -> None:
    values = fact(Status.TESTED)
    assert not evidence(values, tier=tier).verified
    assert evidence(values, fact(Status.TESTED, "derive-bound"), tier=tier).verified
    assert not evidence(
        values, fact(Status.ASSUMED, "derive-bound"), tier=tier
    ).verified


def test_verified_cannot_be_set() -> None:
    with pytest.raises(TypeError, match="verified"):
        structured.TransformEvidence(  # type: ignore[call-arg]
            name="planted", tier="Exact", verified=True
        )


def test_results_from_the_literature_are_not_verified() -> None:
    for made in (
        predicates.shewchuk_predicate("orient2d").evidence,
        predicates.golub_welsch(n=4).evidence,  # its check is on the weights alone
        structured.cyclic_reduction().evidence,
        series.agm_reduce(),
    ):
        assert not made.verified
        assert made.refuted_count == 0


def test_a_compared_result_is_verified() -> None:
    @kernel
    def total(x: Arr[Fin[n], Real], out: Arr[Fin[1], Real]):
        out[0] = reduce_sum(x[i] for i in x.dom)

    _, said = accuracy.compensated_sum(total)
    assert said.verified


def test_derive_goes_on_with_an_assumed_step_and_stops_at_a_failed_one() -> None:
    made = predicates.golub_welsch(n=4)
    given = {"verb": "integrate", "method": "golub_welsch"}
    step_ = ingest_result(derive(seed), made, **given).steps[-1]
    assert step_.status == "assumed"
    wrong = fact(Status.REFUTED, statement="the weights add up")
    planted = replace(made, evidence=replace(made.evidence, ledger_facts=(wrong,)))
    with pytest.raises(DerivationRefusal, match="the weights add up"):
        ingest_result(derive(seed), planted, **given)


# }}}


# {{{ a claim that cannot be looked up


def test_a_named_claim_that_is_missing_is_refused() -> None:
    with pytest.raises(IllegalStreaming, match="cannot be looked up"):
        cited_fact(("loopty.stdlib.attention", "no_such_claim"))
    with pytest.raises(IllegalStreaming, match="cannot be looked up"):
        cited_fact(("loopty.no_such_module", "merged_parts"))


def test_what_is_no_claim_is_refused() -> None:
    with pytest.raises(IllegalStreaming, match="no claim"):
        cited_fact(("math", "pi"))


def test_a_step_does_not_drop_a_claim_it_rests_on() -> None:
    planted = SimpleNamespace(
        kind="split_reduce", cited=(("loopty.stdlib.attention", "no_such_claim"),),
    )
    with pytest.raises(IllegalStreaming, match="cannot be looked up"):
        cited_facts_for(planted)


# }}}
