"""Pointwise factoring stays inside one summand under the original binders."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from benchmarks.experiments.egraphs import RewriteSearch, propose
from lanky import claim
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel, reduce_sum

pytest.importorskip("egglog")
pytest.importorskip("lanky.derivation")


@claim
def collect(
    a: Real, b: Real, x: Real
) -> (  # noqa: F821
    a * x + b * x == (a + b) * x  # noqa: F821
):
    """Distributivity on each term of the sum."""


@kernel
def upper(
    a: Arr[Fin[n], Real],  # noqa: F821
    b: Arr[Fin[n], Real],  # noqa: F821
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = reduce_sum(a[i] * x[j] + b[j] * x[j] for j in x.dom if j >= i)


def test_factor_under_a_guarded_sum():
    base = Schedule(upper, target="c")
    result = propose(base, RewriteSearch(upper.y, (collect,)))
    assert result is not None
    assert result.history == ("rewrite(upper.y, by=collect)",)
    before = base.term.stmts[0].expr
    after = result.term.stmts[0].expr
    assert before.inames == after.inames == ("j",)
    assert before.exactness == after.exactness == "approx"
    assert before.domain is after.domain
    assert before.loop_domain is after.loop_domain
    assert before.loop_domain is not None
    assert after.body is not before.body
    (match,) = result.rewrites[0].steps[0].matches
    assert [name for name, _ in match.within] == ["j"]

    a, b, x = np.random.default_rng(12).normal(size=(3, 5))
    expected = np.triu((a[:, None] + b) * x).sum(axis=1)
    for schedule in (base, result):
        y = np.zeros(5)
        schedule.compiled()(a=a.copy(), b=b.copy(), x=x.copy(), y=y)
        np.testing.assert_allclose(y, expected, atol=1e-14, rtol=1e-14)


def test_replay_that_widens_the_sum_is_rejected(monkeypatch):
    base = Schedule(upper)
    original = base.rewrite

    def widen(*args, **kwargs):
        result = original(*args, **kwargs)
        (stmt,) = result.term.stmts
        widened = replace(stmt.expr, domain=stmt.expr.loop_domain)
        changed = replace(result.term, stmts=(replace(stmt, expr=widened),))
        return Schedule(upper, _term=changed)

    monkeypatch.setattr(base, "rewrite", widen)
    assert propose(base, RewriteSearch(upper.y, (collect,))) is None


def test_exact_reduction_is_outside_search():
    term = upper.term
    (stmt,) = term.stmts
    exact = replace(stmt, expr=replace(stmt.expr, exactness="exact"))
    base = Schedule(upper, _term=replace(term, stmts=(exact,)))
    assert propose(base, RewriteSearch(upper.y, (collect,))) is None
