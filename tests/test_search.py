"""The search: dominance and ties, the gates, the protocol, and one real smoke run."""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import pytest
from benchmarks.experiments.search import Frontier, Point, dominated, spearman
from benchmarks.experiments.timing import Timing, disjoint, timed
from lanky.ledger import Fact, Status
from lanky.prelude import Real

from loopty import Arr, Fin, kernel
from loopty.verify.proof_gate import proof_gate

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def point(recipe: str, error: float, median: float, spread: float = 1.0, **kw) -> Point:
    return Point(
        recipe=recipe,
        steps=(recipe,),
        error={"max": error, "p99": error, "bits": 0.0},
        wall={"median_ns": median, "iqr_ns": [median - spread, median + spread]},
        first_call_s=0.0,
        weakest="decided",
        artifact="decided",
        **kw,
    )


# {{{ the frontier


def test_a_point_slower_and_no_more_accurate_is_dominated() -> None:
    fast = point("fast", 1e-14, 100.0)
    slow = point("slow", 1e-14, 200.0)
    assert dominated(slow, [fast, slow])
    assert not dominated(fast, [fast, slow])


def test_times_whose_ranges_overlap_tie() -> None:
    first = point("first", 1e-14, 100.0, spread=10.0)
    second = point("second", 1e-14, 105.0, spread=10.0)
    assert not dominated(first, [first, second])
    assert not dominated(second, [first, second])
    assert not disjoint(first.iqr, second.iqr)


def test_a_faster_less_accurate_point_stays_on_the_frontier() -> None:
    exact = point("exact", 1e-16, 300.0)
    table = point("table", 1e-12, 100.0)
    frontier = Frontier(kernel="k", platform={}, within=1e-10, points=[exact, table])
    assert [p.recipe for p in frontier.pareto] == ["table", "exact"]


def test_best_respects_within_and_prefers_the_kernel_as_written_on_a_tie() -> None:
    baseline = point("as written", 1e-16, 100.0, spread=5.0, baseline=True)
    tied = point("tied", 1e-16, 101.0, spread=5.0)
    quick = point("quick", 1e-9, 10.0)
    frontier = Frontier(
        kernel="k", platform={}, within=1e-12, points=[baseline, tied, quick]
    )
    assert frontier.best().recipe == "as written"
    assert frontier.best(within=1e-8).recipe == "quick"
    assert "as written" in frontier.table()


def test_the_rank_correlation() -> None:
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [40, 30, 20, 10]) == pytest.approx(-1.0)
    assert spearman([1, 2], [1, 2]) is None


# }}}


# {{{ the proof gate


class _Facts:
    """A stand-in for a schedule: only its facts are asked."""

    def __init__(self, facts) -> None:
        self._facts = facts

    def facts(self):
        return tuple(self._facts)


def test_a_refuted_fact_drops_a_candidate_with_its_reason() -> None:
    fact = Fact(
        id="cast:k:split:monotone",
        kind="monotone",
        statement="the order runs every dependence forward",
        status=Status.REFUTED,
        provenance={"reason": "S0 at i=1 reads what S1 at i=2 writes"},
    )
    reason, _weakest, _facts = proof_gate(_Facts([fact]), [])
    assert reason is not None and "S0 at i=1" in reason


def test_an_equality_resting_on_an_assumption_drops_a_candidate() -> None:
    fact = Fact(
        id="precompute:k@1:precompute(k.y):rewrite:tables",
        kind="rewrite",
        statement="precompute(...): y is unchanged",
        status=Status.DECIDED,
        decided_by="loopty",
        rests_on=("in-bounds:missing",),
    )
    reason, weakest, _facts = proof_gate(_Facts([fact]), [])
    assert reason is not None and "below decided" in reason
    assert weakest == "assumed"


def test_a_bound_that_reached_no_point_drops_a_candidate() -> None:
    fact = Fact(
        id="tabulate:k@1:tabulate(k.y):tabulation-bound",
        kind="tabulation-bound",
        statement="exp(x) is read from a table within 1e-16",
        status=Status.TESTED,
        provenance={"goal_reached": 0},
    )
    reason, _weakest, _facts = proof_gate(_Facts([fact]), [])
    assert reason is not None and "0 points" in reason


def test_an_assumption_the_kernel_as_written_has_too_is_no_reason() -> None:
    from loopty.verify.decided import DecidedFact

    fact = DecidedFact(id="a", kind="claim", statement="p", status=Status.ASSUMED)
    reason, _weakest, _facts = proof_gate(_Facts([fact]), [fact])
    assert reason is None
    reason, _weakest, _facts = proof_gate(_Facts([fact]), [])
    assert reason is not None and "assumed" in reason


# }}}


# {{{ the timing protocol


def test_the_protocol_with_an_injected_clock() -> None:
    ticks = itertools.count(0, 10)
    calls = {"a": lambda: None, "b": lambda: None}
    resets: dict[str, int] = {"a": 0}

    def reset() -> None:
        resets["a"] += 1

    found = timed(
        calls,
        warmup=2,
        rounds=3,
        repeat=4,
        seed=1,
        resets={"a": reset},
        clock=ticks.__next__,
    )
    assert set(found) == {"a", "b"}
    assert all(isinstance(value, Timing) for value in found.values())
    assert len(found["a"].samples) == 12
    assert found["a"].median == 10.0
    assert found["a"].iqr == (10.0, 10.0)
    # two warm-ups and twelve timed calls, each reset first
    assert resets["a"] == 14


# }}}


# {{{ one real search


def test_a_real_search_of_the_example_at_a_small_budget() -> None:
    pytest.importorskip("mpmath")
    from benchmarks.experiments.platform import synthetic
    from benchmarks.experiments.search import search
    from lanky.check import import_path

    from loopty.math import exp

    if str(EXAMPLES) not in sys.path:
        sys.path.insert(0, str(EXAMPLES))
    module = import_path(str(EXAMPLES / "gaussian_pairs.py"))
    frontier = search(
        module.pairs,
        inputs=module.make_inputs(ne=8),
        accuracy_inputs=module.make_inputs(),
        platform=synthetic(),
        within=1e-12,
        tabulate={exp: (-30.0, 0.0)},
        budget=4,
        timing={"warmup": 1, "rounds": 1, "repeat": 2},
    )
    assert any(point.baseline for point in frontier.points), frontier.dropped
    assert frontier.best() is not None
    assert frontier.best().recipe.startswith("Schedule(pairs")
    assert len(frontier.points) + len(frontier.dropped) <= 4 + len(frontier.dropped)
    text = frontier.table()
    assert "synthetic" in text
    data = frontier.to_json()
    assert data["platform"]["label"] == "synthetic"
    assert data["best"] is not None


# }}}


def test_shared_cache_does_not_reuse_accuracy_across_inputs() -> None:
    pytest.importorskip("mpmath")
    import numpy as np
    from benchmarks.experiments.search import search

    @kernel
    def cancellation(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
        for i in y.dom:
            y[i] = (x[i] + 1.0) - x[i]

    def fixture(value):
        return {"x": np.full(4, value), "y": np.zeros(4)}

    def run(value, cache):
        return search(
            cancellation,
            inputs=fixture(1.0),
            accuracy_inputs=fixture(value),
            schedules={"split": lambda s: s.split(cancellation.i, 2)},
            precompute=False,
            within=1e-12,
            cache=cache,
            timing={"warmup": 0, "rounds": 1, "repeat": 2},
        )

    shared = {}
    good = run(1.0, shared)
    (candidate,) = [p for p in good.points if not p.baseline]
    assert candidate.error["max"] == 0
    reused = run(2.0**54, shared)
    fresh = run(2.0**54, {})
    for result in (fresh, reused):
        assert not any(p.recipe == candidate.recipe for p in result.points)
        (dropped,) = [d for d in result.dropped if d.recipe == candidate.recipe]
        assert dropped.gate == "accuracy"
        assert dropped.error["max"] == 1
