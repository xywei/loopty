# ruff: noqa: F821
"""The rounding bounds of the accuracy steps, on numbers that test them."""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest
from lanky.ledger import Status

from loopty import Arr, Fin, Real, Schedule, derive, kernel, reduce_sum
from loopty.derive import accuracy, tricks
from loopty.math import erfc, exp
from loopty.verify.proof_gate import proof_gate

F32 = np.float32
U32 = Fraction(1, 2**24)


@kernel
def total(x: Arr[Fin[n], F32], out: Arr[Fin[1], F32]):
    out[0] = reduce_sum(x[i] for i in x.dom)


@kernel
def total_of_100(x: Arr[Fin[100], F32], out: Arr[Fin[1], F32]):
    out[0] = reduce_sum(x[i] for i in x.dom)


@kernel
def dot(x: Arr[Fin[n], F32], y: Arr[Fin[n], F32], out: Arr[Fin[1], F32]):
    out[0] = reduce_sum(x[i] * y[i] for i in x.dom)


@kernel
def det(
    a: Arr[Fin[n], F32], b: Arr[Fin[n], F32], c: Arr[Fin[n], F32], d: Arr[Fin[n], F32],
    out: Arr[Fin[n], F32],
):
    for i in out.dom:
        out[i] = a[i] * b[i] - c[i] * d[i]


@kernel
def reduced(x: Arr[Fin[n], F32], out: Arr[Fin[n], F32]):
    for i in out.dom:
        out[i] = x[i]


@kernel
def variance(x: Arr[Fin[n], Real], out: Arr[Fin[1], Real]):
    s: Arr[Fin[2], Real]
    s[0] = reduce_sum(x[i] for i in x.dom)
    s[1] = reduce_sum(x[i] * x[i] for i in x.dom)
    out[0] = s[1] / n - (s[0] / n) * (s[0] / n)


@kernel
def scaled_erfc(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
    for i in out.dom:
        out[i] = exp(x[i] * x[i]) * erfc(x[i])


def bound_of(evidence):
    found = [f for f in evidence.ledger_facts if f.kind == "rounding-bound"]
    assert len(found) <= 1
    return found[0] if found else None


def drawn(rng, size: int) -> np.ndarray:
    """Numbers of many sizes whose sum nearly cancels."""
    half = rng.standard_normal(size // 2) * 10.0 ** rng.uniform(-4, 4, size // 2)
    x = np.concatenate([half, -half * (1 + 1e-6 * rng.standard_normal(size // 2))])
    return rng.permutation(x).astype(F32)


def exactly(values) -> Fraction:
    return sum((Fraction(float(v)) for v in values), Fraction(0))


@pytest.mark.parametrize("method", ["neumaier", "klein"])
def test_a_compensated_sum_keeps_its_bound(method: str) -> None:
    size = 20_000  # the old bound, 2u + n u**2, was too small at this length
    made, evidence = accuracy.compensated_sum(total, method=method, n_est=size)
    run = made.compile_c()
    limit = Fraction(evidence.max_error_bound)
    assert limit >= U32
    rng = np.random.default_rng(5)
    for _ in range(5):
        x, out = drawn(rng, size), np.zeros(1, F32)
        run(x=x, out=out)
        assert abs(Fraction(float(out[0])) - exactly(x)) <= limit * exactly(abs(x))


def test_dot2_keeps_its_bound() -> None:
    made, evidence = accuracy.compensated_dot(dot, n_est=2000)
    run = made.compile_c()
    rng = np.random.default_rng(6)
    for _ in range(5):
        x, y, out = drawn(rng, 2000), drawn(rng, 2000), np.zeros(1, F32)
        run(x=x, y=y, out=out)
        terms = [
            Fraction(float(a)) * Fraction(float(b)) for a, b in zip(x, y, strict=True)
        ]
        size = sum(abs(t) for t in terms)
        error = abs(Fraction(float(out[0])) - sum(terms))
        assert error <= Fraction(evidence.max_error_bound) * size


def test_a_difference_of_products_keeps_its_bound() -> None:
    made, evidence = accuracy.kahan_diff_of_products(det)
    assert evidence.max_error_bound == 2.0**-23
    rng = np.random.default_rng(7)
    a, b, c = (rng.uniform(1, 2, 4000).astype(F32) for _ in range(3))
    d, out = (a.astype(float) * b / c).astype(F32), np.zeros(4000, F32)
    made.compile_c()(a=a, b=b, c=c, d=d, out=out)
    for got, *four in zip(out, a, b, c, d, strict=True):
        p, q, r, s = (Fraction(float(v)) for v in four)
        right = p * q - r * s
        assert abs(Fraction(float(got)) - right) <= 2 * U32 * abs(right)


def test_a_bound_says_what_it_asks_and_is_assumed() -> None:
    fact = bound_of(accuracy.compensated_dot(dot, n_est=50).evidence)
    assert fact.status is Status.ASSUMED
    assert "the sum has at most n_est = 50 terms" in fact.statement
    assert "nothing over- or underflows" in fact.statement
    assert "keeps each operation as written" in fact.statement
    assert "proposition 5.5" in fact.statement
    # the numbers were compared, and that is a fact of its own
    evidence = accuracy.compensated_dot(dot).evidence
    assert evidence.verified
    numbers = [f for f in evidence.ledger_facts if f.kind == "derive-transform"]
    assert numbers[0].status is Status.TESTED
    assert "error" not in numbers[0].statement.split(":")[0]


def test_a_sum_of_a_fixed_length_counts_its_own_terms() -> None:
    evidence = accuracy.compensated_sum(total_of_100, n_est=7).evidence
    assert evidence.higham_report["n_est"] == 100
    assert "n_est" not in bound_of(evidence).statement


def test_a_step_without_a_bound_that_fits_states_none() -> None:
    for evidence in (
        accuracy.cody_waite(reduced).evidence,
        accuracy.double_double(dot).evidence,
        tricks.welford_variance(variance).evidence,
        tricks.erfcx_tail_safe(scaled_erfc).evidence,
    ):
        assert evidence.max_error_bound is None
        assert bound_of(evidence) is None
        assert any("states no bound" in f.statement for f in evidence.ledger_facts)
    # the source gives this one with a constant it does not name
    kahan = accuracy.compensated_sum(total, method="kahan").evidence
    assert kahan.max_error_bound is None
    assert "O(n * u**2)" in bound_of(kahan).statement


def test_the_gate_names_the_bound_and_takes_it_when_it_is_accepted() -> None:
    schedule = Schedule(derive(total).stabilize("out", method="compensated_sum"))
    assert "the error is at most" in proof_gate(schedule, [])[0]
    assert proof_gate(schedule, schedule.facts(), minimum="tested")[0] is None


def test_cody_waite_splits_the_period_in_the_type_of_the_result() -> None:
    """In fp32 the first part was rounded and the rest did not make up for it."""
    made, evidence = accuracy.cody_waite(reduced, period="pi_over_2", parts=3)
    parts = evidence.higham_report["chunks"]
    assert all(float(F32(part)) == part for part in parts)
    assert abs(math.fsum([*parts, -math.pi / 2])) < 1e-16
    assert evidence.higham_report["effective_period_bits"] == 72
    x = np.array([10, 100, 1000, 5000], F32)
    out = np.zeros(4, F32)
    made.compile_c()(x=x, out=out)
    k = np.rint(x.astype(float) / (math.pi / 2))
    np.testing.assert_allclose(out, x - k * (math.pi / 2), rtol=2e-7, atol=1e-10)
