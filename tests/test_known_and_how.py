# ruff: noqa: F821
"""A step whose algebra nothing decides says that it was compared, or assumed."""

from __future__ import annotations

import numpy as np
import pytest
from lanky.ledger import Status

from loopty import Arr, Fin, Real, Schedule, kernel, reduce_sum
from loopty.derive import accuracy, tricks
from loopty.math import bit_or, erfc, exp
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


@kernel
def identity(x: Arr[Fin[8], Real], out: Arr[Fin[8], Real]):
    for i in out.dom:
        out[i] = x[i]


@kernel
def joined(
    x: Arr[Fin[n], np.uint32], y: Arr[Fin[n], np.uint32], out: Arr[Fin[n], np.uint32]
):
    for i in out.dom:
        out[i] = bit_or(x[i], y[i])


@kernel
def copied(
    code: Arr[Fin[n], np.uint32], x: Arr[Fin[n], np.uint32], y: Arr[Fin[n], np.uint32]
):
    for i in x.dom:
        x[i] = code[i]
        y[i] = code[i]


@kernel
def cubic(t: Arr[Fin[n], Real], a: Arr[Fin[4], Real], out: Arr[Fin[n], Real]):
    for i in out.dom:
        out[i] = reduce_sum(a[k] * t[i] ** k for k in a.dom)


@kernel
def bell_times_erfc(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
    for i in out.dom:
        out[i] = exp(-x[i] * x[i]) * erfc(x[i])


def test_an_algorithm_put_in_the_place_of_a_body() -> None:
    asked = tricks.karatsuba_poly(convolution).evidence
    assert known(asked.ledger_facts)["derive-transform"].status is Status.TESTED
    assert asked.verified
    assert tricks.decasteljau(cubic, from_monomial=True).evidence.verified


@pytest.mark.parametrize(
    ("step", "body", "formula"),
    [
        (tricks.karatsuba_poly, first_only,
         r"out\[k\] is the sum of a\[i\] \* b\[k - i\], and out has 7 cells"),
        (tricks.factor_butterfly, identity,
         r"out\[i\] is the sum of \(-1\)\*\*popcount\(i & j\) \* x\[j\] over j < 8"),
        (tricks.morton_encode, joined,
         r"16 bits of x, y: bit b of input number c goes to bit 2 \* b \+ c of out"),
        (tricks.morton_decode, copied,
         r"output number c, in the order x, y, is bit 2 \* b \+ c of code, for b < 16"),
        (tricks.decasteljau, cubic, r"comb\(3, k\) .* pass from_monomial=True"),
        (tricks.erfcx_tail_safe, bell_times_erfc, r"exp\(x\*x\) \* erfc\(x\)"),
    ],
)
def test_a_body_that_computes_something_else_is_refused(step, body, formula) -> None:
    """These steps do not read the body, so they run it and say what it has to be."""
    with pytest.raises(accuracy.DerivationError, match=formula) as refused:
        step(body)
    assert "on drawn inputs the numbers differ" in str(refused.value)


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
