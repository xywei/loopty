"""The graph proposes a contraction, the ordinary claim must replay it."""

from __future__ import annotations

import itertools
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from benchmarks.experiments.contractions import propose_contraction
from lanky.check import import_path
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.verify.proof_gate import proof_gate

pytest.importorskip("egglog")
known = pytest.importorskip("lanky.known")
if not hasattr(known, "two_passes"):
    pytest.skip("requires lanky.known.two_passes", allow_module_level=True)


@kernel
def rectangular(
    L: Arr[Fin[m], Fin[p], Real],  # noqa: F821
    R: Arr[Fin[n], Fin[q], Real],  # noqa: F821
    V: Arr[Fin[p], Fin[q], Real],  # noqa: F821
    Y: Arr[Fin[m], Fin[n], Real],  # noqa: F821
):
    for row, col in Y.dom:
        Y[row, col] = reduce_sum(
            L[row, a] * R[col, b] * V[a, b] for a in L.dom[row] for b in R.dom[col]
        )


def test_renamed_rectangular_axes_and_fresh_intermediate():
    base = Schedule(rectangular)
    result = propose_contraction(base, rectangular.Y)
    assert result is not None
    (change,) = result.rewrites
    (kept,) = change.kept
    assert kept.name != "V"
    assert kept.spelled == ("r", "col")
    assert [len(stmt.expr.inames) for stmt in result.term.stmts] == [1, 1]
    rng = np.random.default_rng(42)
    args = dict(
        L=rng.normal(size=(3, 5)),
        R=rng.normal(size=(4, 2)),
        V=rng.normal(size=(5, 2)),
        Y=np.zeros((3, 4)),
    )
    reason, _, facts = proof_gate(
        result.example(**args), base.facts(), minimum="tested"
    )
    assert reason is None, reason
    (row,) = [f for f in facts if f.kind == "rewrite"]
    goal = row.term.lean_obligation()
    assert not goal.declined
    assert known.two_passes.fact_id in goal.rests_on
    result.compiled()(**args)
    np.testing.assert_allclose(args["Y"], args["L"] @ args["V"] @ args["R"].T)


@kernel
def transposed(
    A: Arr[Fin[n], Fin[n], Real],  # noqa: F821
    B: Arr[Fin[n], Fin[n], Real],  # noqa: F821
    U: Arr[Fin[n], Fin[n], Real],  # noqa: F821
    Y: Arr[Fin[n], Fin[n], Real],  # noqa: F821
):
    for i, j in Y.dom:
        Y[i, j] = reduce_sum(
            A[i, r] * B[j, s] * U[s, r] for r in A.dom[i] for s in B.dom[j]
        )


def test_equal_extents_dont_hide_a_transposed_read():
    assert propose_contraction(Schedule(transposed), transposed.Y) is None


def test_exact_reduction_is_outside_search():
    term = rectangular.term
    (stmt,) = term.stmts
    exact = replace(stmt, expr=replace(stmt.expr, exactness="exact"))
    base = Schedule(rectangular, _term=replace(term, stmts=(exact,)))
    assert propose_contraction(base, rectangular.Y) is None


def test_replay_must_produce_the_extracted_expression(monkeypatch):
    base = Schedule(rectangular)
    step = SimpleNamespace(after=base.term)
    stale = SimpleNamespace(rewrites=(SimpleNamespace(steps=(step,)),))
    monkeypatch.setattr(base, "rewrite", lambda *args, **kwargs: stale)
    assert propose_contraction(base, rectangular.Y) is None


@kernel
def triangular(
    A: Arr[Fin[m], Fin[p], Real],  # noqa: F821
    B: Arr[Fin[n], Fin[q], Real],  # noqa: F821
    U: Arr[Fin[p], Fin[q], Real],  # noqa: F821
    Y: Arr[Fin[m], Fin[n], Real],  # noqa: F821
):
    for i, j in Y.dom:
        Y[i, j] = reduce_sum(
            A[i, r] * B[j, s] * U[r, s] for r in A.dom[i] for s in B.dom[j] if s >= r
        )


def test_guarded_reduction_is_outside_search():
    assert propose_contraction(Schedule(triangular), triangular.Y) is None


def test_search_measures_baseline_and_automatic_contraction():
    demo = import_path(
        Path(__file__).resolve().parents[1] / "benchmarks/sum_factorization.py"
    )
    report = demo.search_report(
        2,
        timing={"rounds": 1, "repeat": 1, "warmup": 0},
        clock=itertools.count(step=100).__next__,
    )
    data = json.loads(json.dumps(report, allow_nan=False))
    assert data["sizes"] == {"m": 2, "n": 2}
    assert data["accuracy_shape"] == [3, 4]
    assert not data["dropped"]
    baseline, staged = data["points"]
    assert baseline["baseline"] and not staged["baseline"]
    assert "by=two_passes" in staged["recipe"] and "keep=" in staged["recipe"]
    assert staged["weakest"] in {"tested", "decided", "proved", "certified"}
    for point in data["points"]:
        assert point["wall"]["median_ns"] == 100
        assert point["error"]["max"] <= data["within"]


@pytest.mark.parametrize("blocks", [(0,), (-2,), (True,), (1.5,), 4])
def test_invalid_blocks(blocks):
    from benchmarks.experiments.egraphs import ContractionSearch

    with pytest.raises(ValueError, match="blocks"):
        ContractionSearch(rectangular.Y, blocks=blocks)


def test_optional_blocks_preserve_unblocked_and_rename_axes():
    from benchmarks.experiments.egraphs import ContractionSearch, proposals

    base = Schedule(rectangular)
    (plain,) = proposals(base, ContractionSearch(rectangular.Y))
    options = proposals(base, ContractionSearch(rectangular.Y, blocks=(2, 3, 2)))
    assert len(options) == 3
    assert plain.history == options[0].history
    for width, plan in zip((2, 3), options[1:], strict=True):
        assert plan.history[-2:] == (
            f"split(rectangular.V_0.s, {width})",
            f"split(rectangular.a, {width})",
        )
        assert not plan.assumptions
    assert proposals(Schedule(transposed), ContractionSearch(transposed.Y, (2,))) == ()


def test_blocked_rectangular_search_replays_both_tail_splits():
    from benchmarks.experiments.egraphs import ContractionSearch
    from benchmarks.experiments.search import search

    rng = np.random.default_rng(17)
    args = dict(
        L=rng.normal(size=(3, 5)),
        R=rng.normal(size=(4, 7)),
        V=rng.normal(size=(5, 7)),
        Y=np.zeros((3, 4)),
    )
    frontier = search(
        rectangular,
        inputs=args,
        accuracy_inputs=args,
        rewrite=ContractionSearch(rectangular.Y, blocks=(3,)),
        minimum_rewrite="tested",
        precompute=False,
        middle=False,
        budget=3,
        timing={"rounds": 1, "repeat": 1, "warmup": 0},
        clock=itertools.count(step=100).__next__,
    )
    assert not frontier.dropped, frontier.dropped
    assert len(frontier.points) == 3
    (blocked,) = [point for point in frontier.points if "split(" in point.recipe]
    scope = dict(
        Schedule=Schedule, rectangular=rectangular, two_passes=known.two_passes
    )
    replay = eval(blocked.recipe, scope)
    assert replay.history == blocked.steps
    assert blocked.recipe.count("split(") == 2
    reason, _, facts = proof_gate(
        replay.example(**args), Schedule(rectangular).facts(), minimum="tested"
    )
    assert reason is None
    assert any(f.kind == "rewrite" for f in facts)
    replay.compiled()(**args)
    np.testing.assert_allclose(args["Y"], args["L"] @ args["V"] @ args["R"].T)
