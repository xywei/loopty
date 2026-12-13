"""Restrictions on the first optional scalar rewrite provider."""

from __future__ import annotations

import pytest
from benchmarks.experiments import egraphs
from benchmarks.experiments.egraphs import RewriteSearch, propose
from lanky import claim
from lanky.prelude import Nat, Real

from loopty import Arr, Fin, Schedule, kernel


@claim
def collect(
    a: Real, b: Real, x: Real
) -> (  # noqa: F821
    a * x + b * x == (a + b) * x  # noqa: F821
):
    pass


@claim
def guarded(x: Real, zero: x == 0) -> x + x == x:  # noqa: F821
    pass


@claim
def integer_sum(x: Nat, y: Nat) -> x + y == y + x:  # noqa: F821
    pass


@claim
def reciprocal(x: Real, y: Real) -> x / y == x * (1 / y):  # noqa: F821
    pass


@kernel
def transpose(
    a: Arr[Fin[n], Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        for j in y.dom[i]:
            y[i, j] = a[i, j] * a[i, j] + a[j, i] * a[j, i]


@kernel
def common(
    a: Arr[Fin[n], Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        for j in y.dom[i]:
            y[i, j] = a[i, j] * a[i, j] + a[j, i] * a[i, j]


@kernel
def column(
    a: Arr[Fin[n], Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = a[i, 0] * a[i, i] + a[i, i] * a[i, i]


@pytest.mark.parametrize("field", ["rounds", "depth", "attempts"])
@pytest.mark.parametrize("limit", [0, -1, 1.5, True])
def test_positive_integer_limits(field, limit):
    with pytest.raises(ValueError, match=field):
        RewriteSearch(transpose.y, (collect,), **{field: limit})


def test_stable_rule_order():
    with pytest.raises(ValueError, match="nonempty"):
        RewriteSearch(transpose.y, ())
    rules = [collect]
    request = RewriteSearch(transpose.y, rules)
    rules.clear()
    assert request.using == (collect,)


@pytest.fixture
def backend():
    pytest.importorskip("egglog")
    pytest.importorskip("lanky.derivation")


@pytest.mark.parametrize("rule", [guarded, integer_sum, reciprocal])
def test_rule_subset(backend, rule):
    with pytest.raises(ValueError, match="unconditional Real|binary sums"):
        propose(Schedule(transpose), RewriteSearch(transpose.y, (rule,)))


def test_indices_stay_distinct(backend):
    assert propose(Schedule(transpose), RewriteSearch(transpose.y, (collect,))) is None
    assert propose(Schedule(column), RewriteSearch(column.y, (collect,))) is None


def test_graph_budget_stops_before_extraction(backend, monkeypatch):
    base = Schedule(common)
    request = RewriteSearch(common.y, (collect,))
    assert propose(base, request) is not None
    monkeypatch.setattr(egraphs, "_MAX_ROWS", 1)
    assert propose(base, request) is None
