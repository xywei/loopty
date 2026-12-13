"""Only the diagonal licenses treating x[i] and x[j] as one scalar."""

from __future__ import annotations

import numpy as np
import pytest
from benchmarks.experiments.egraphs import RewriteSearch, propose
from lanky import claim
from lanky.prelude import Real

from loopty import Arr, Fin, IllegalRewrite, Schedule, kernel
from loopty.proof_gate import proof_gate


@claim
def collect(
    a: Real, b: Real, x: Real
) -> (  # noqa: F821
    a * x + b * x == (a + b) * x  # noqa: F821
):
    """Distributivity."""


@kernel
def diagonal(
    a: Arr[Fin[n], Real],  # noqa: F821
    b: Arr[Fin[n], Real],  # noqa: F821
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        for j in y.dom[i]:
            if i == j:
                y[i, j] = a[i] * x[i] + b[j] * x[j]


@kernel
def triangular(
    a: Arr[Fin[n], Real],  # noqa: F821
    b: Arr[Fin[n], Real],  # noqa: F821
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        for j in y.dom[i]:
            if i <= j:
                y[i, j] = a[i] * x[i] + b[j] * x[j]


def test_explicit_replay():
    base = Schedule(diagonal, target="c")
    with pytest.raises(IllegalRewrite):
        base.rewrite(diagonal.y, by=collect)
    with pytest.raises(IllegalRewrite, match=r"read different cells at .*i="):
        Schedule(triangular).rewrite(triangular.y, by=collect, equal_reads=True)
    result = base.rewrite(diagonal.y, by=collect, equal_reads=True)
    a, b, x = np.random.default_rng(17).normal(size=(3, 4))
    args = dict(a=a.copy(), b=b.copy(), x=x.copy(), y=np.zeros((4, 4)))
    reason, _, facts = proof_gate(
        result.example(**args), base.facts(), minimum="tested"
    )
    assert reason is None, reason
    (condition,) = [f for f in facts if f.kind == "rewrite-condition"]
    assert "where i == j" in condition.statement
    assert condition.decided_by == "isl"
    assert condition.status.value == "decided"
    (equality,) = [f for f in facts if f.kind == "rewrite"]
    assert condition.id in equality.rests_on
    assert not equality.term.lean_obligation().declined
    result.compiled()(**args)
    np.testing.assert_allclose(args["y"], np.diag((a + b) * x))


def test_lean_rewrites_with_the_checked_alias():
    from lanky.obligations import attempts, part_statement

    result = Schedule(diagonal).rewrite(diagonal.y, by=collect, equal_reads=True)
    equality = next(f for f in result.facts() if f.kind == "rewrite")
    (part,) = equality.term.lean_obligation().parts
    statement = part_statement(part, "diag")
    alias, identity = (statement.hypotheses[r.hypothesis] for r in part.hints.rewrites)
    assert alias[1] == "i = j"
    assert "a * x + b * x" in identity[1]
    assert any(
        f"only [{alias[0]}, {identity[0]}]" in script
        for _, script in attempts(part, statement)
    )


def test_search_respects_the_guard():
    pytest.importorskip("egglog")
    pytest.importorskip("lanky.derivation")
    assert (
        propose(Schedule(triangular), RewriteSearch(triangular.y, (collect,))) is None
    )
    result = propose(Schedule(diagonal), RewriteSearch(diagonal.y, (collect,)))
    assert result is not None
    assert result.history == ("rewrite(diagonal.y, by=collect, equal_reads=True)",)


def test_replay_cannot_drop_the_source_guard(monkeypatch):
    from dataclasses import replace

    pytest.importorskip("egglog")
    pytest.importorskip("lanky.derivation")
    base = Schedule(diagonal)
    original = base.rewrite

    def unguard(*args, **kwargs):
        replay = original(*args, **kwargs)
        (stmt,) = replay.term.stmts
        changed = replace(replay.term, stmts=(replace(stmt, guard=None),))
        return Schedule(diagonal, _term=changed)

    monkeypatch.setattr(base, "rewrite", unguard)
    assert propose(base, RewriteSearch(diagonal.y, (collect,))) is None
