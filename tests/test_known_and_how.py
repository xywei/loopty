# ruff: noqa: F821
"""A step whose algebra nothing decides says that it was compared, or assumed."""

from __future__ import annotations

import numpy as np
import pytest
from lanky.ledger import Status

from loopty import Arr, Fin, Real, Schedule, kernel, reduce_sum
from loopty.derive import accuracy, tricks
from loopty.schedule import algebraic
from loopty.schedule.helpers import IllegalCast
from loopty.verify.same_values import compare


@kernel
def product(
    ar: Arr[Fin[n], Real], ai: Arr[Fin[n], Real],
    br: Arr[Fin[n], Real], bi: Arr[Fin[n], Real],
    cr: Arr[Fin[n], Real], ci: Arr[Fin[n], Real],
):
    for i in cr.dom:
        cr[i] = ar[i] * br[i] - ai[i] * bi[i]
        ci[i] = ar[i] * bi[i] + ai[i] * br[i]


@kernel
def first_only(a: Arr[Fin[4], Real], b: Arr[Fin[4], Real], out: Arr[Fin[7], Real]):
    for k in out.dom:
        out[k] = a[0] * b[0]


@kernel
def convolution(a: Arr[Fin[4], Real], b: Arr[Fin[4], Real], out: Arr[Fin[7], Real]):
    for k in out.dom:
        out[k] = reduce_sum(a[i] * b[j] for i in a.dom for j in b.dom if i + j == k)


@kernel
def matvec(A: Arr[Fin[m], Fin[n], Real], x: Arr[Fin[n], Real], y: Arr[Fin[m], Real]):
    for i in y.dom:
        y[i] = reduce_sum(A[i, j] * x[j] for j in x.dom)


def known(facts) -> dict:
    return {fact.kind: fact for fact in facts}


def test_a_derivation_has_one_fact_for_the_cells_and_one_for_the_numbers() -> None:
    facts = known(tricks.gauss_3m(product).evidence.ledger_facts)
    assert facts["derive-cells"].status is Status.DECIDED
    assert facts["derive-cells"].decided_by == "isl"
    assert facts["derive-transform"].status is Status.TESTED
    assert "not proved" in facts["derive-transform"].statement


def test_a_wrong_identity_is_not_tested(monkeypatch: pytest.MonkeyPatch) -> None:
    # the three differences of Gauss's formula, each with a plus
    monkeypatch.setattr(tricks, "_make_sub_expr", tricks._make_add)
    fact = known(tricks.gauss_3m(product).evidence.ledger_facts)["derive-transform"]
    assert fact.status is Status.ASSUMED
    assert "gives other numbers" in fact.statement


def test_an_algorithm_put_in_the_place_of_a_body() -> None:
    """karatsuba_poly() never reads the body, so the body may ask for something else."""
    asked = tricks.karatsuba_poly(convolution).evidence.ledger_facts
    assert known(asked)["derive-transform"].status is Status.TESTED
    other = tricks.karatsuba_poly(first_only).evidence.ledger_facts
    assert known(other)["derive-transform"].status is Status.ASSUMED


def test_a_matrix_compared_entry_by_entry_is_decided() -> None:
    made = accuracy.equilibrate(matrix=np.array([[1.0, 1e6], [2.0, 3e6]]))
    fact = known(made.evidence.ledger_facts)["derive.exact"]
    assert fact.status is Status.DECIDED
    assert fact.decided_by == "comparison of the entries"
    rounded = accuracy.equilibrate(matrix=np.array([[1.0, 1e6]]), radix2=False)
    facts = known(rounded.evidence.ledger_facts)
    assert facts["equilibrate-approx"].status is Status.TESTED
    # the kernel over those entries was not run
    assert facts["derive-transform"].status is Status.ASSUMED


PARITIES = ["even_odd", "anti_even_odd", "even", "odd", "alternating"]


@pytest.mark.parametrize("parity", PARITIES)
def test_a_folded_sum_is_compared(parity: str) -> None:
    facts = known(Schedule(matvec).fold_symmetric(matvec.j, parity=parity).facts())
    assert facts["fold-symmetric-cells"].status is Status.DECIDED
    assert facts["fold-symmetric"].status is Status.TESTED
    assert facts["fold-symmetric"].provenance["max_difference"] < 1e-12


def test_a_fold_that_is_wrong_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    # the drawn matrix keeps no symmetry, as if the fold had used the wrong one
    monkeypatch.setattr(algebraic, "_symmetrise", lambda given, guards: None)
    with pytest.raises(IllegalCast, match="differs from matvec"):
        Schedule(matvec).fold_symmetric(matvec.j)


def test_two_terms_with_other_arguments_are_not_compared() -> None:
    seen = compare(matvec.term, product.term)
    assert not seen.agree and "different arguments" in seen.reason
