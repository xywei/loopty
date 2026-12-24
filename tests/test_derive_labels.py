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
    DerivationRefusal,
    DerivationStep,
    ErrorBound,
    MonomialPower,
    SoundnessTier,
    approx,
    structured,
)
from loopty.math import exp, ipow
from loopty.schedule.streaming import IllegalStreaming, cited_fact, cited_facts_for
from loopty.verify.proof_gate import proof_gate

n, p = dims("n p")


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


def test_moments_of_a_rule_in_floating_point_are_tested() -> None:
    made = derive(seed).integrate("legendre", method="golub_welsch", n=8)
    assert made.steps[-1].status == "tested"


def test_equilibration_compares_entries_and_checks_no_proof() -> None:
    from loopty.derive.accuracy import equilibrate_operator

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
