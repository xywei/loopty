"""Try the factored interaction table on a small, unprofiled budget."""

import itertools
from pathlib import Path

import pytest
from benchmarks.experiments.egraphs import RewriteSearch
from benchmarks.experiments.search import _work, precompute_options, search
from lanky.check import import_path

from loopty import Schedule


@pytest.fixture(scope="module")
def bench():
    pytest.importorskip("egglog")
    pytest.importorskip("lanky.derivation")
    return import_path(
        str(Path(__file__).resolve().parents[1] / "benchmarks/gaussian_pair_rewrite.py")
    )


def test_four_slots_include_the_factored_interaction_table(bench):
    pytest.importorskip("mpmath")
    fn = bench.pairs
    result = search(
        fn,
        inputs=bench.fixture(elements=8, neighbors=3, nodes=3, classes=3, columns=2),
        accuracy_inputs=bench.fixture(
            elements=2, neighbors=2, nodes=2, classes=2, columns=1
        ),
        rewrite=RewriteSearch(fn.y, (bench.combine,)),
        rank_by_work=True,
        budget=4,
        timing={"warmup": 0, "rounds": 1, "repeat": 1},
        clock=itertools.count(step=100).__next__,
    )
    assert len(result.points) == 4, result.dropped
    assert result.points[0].baseline
    rewrite = ("rewrite(pairs.y, by=combine)",)
    assert result.points[1].steps == rewrite
    table = "precompute(pairs.y, over=(pairs.q, pairs.s, pairs.cls))"
    assert any(point.steps == (*rewrite, table) for point in result.points[2:])
    assert result.unmeasured
    assert all(point.predicted_ns is None for point in result.points)
    assert all(row["predicted_ns"] is None for row in result.unmeasured)
    assert all(point.median == 100 for point in result.points)


def test_table_requires_strictly_fewer_cells_than_evaluations(bench):
    factored = bench.replay(Schedule(bench.pairs))

    def has_table(classes):
        sizes = dict(ne=2, nk=2, nm=2, nq=3, nc=classes)
        return any(
            tuple(map(repr, over)) == ("pairs.q", "pairs.s", "pairs.cls")
            for _, over, _, _ in precompute_options(factored, sizes)
        )

    # nc * nq² cells for ne * nk * nm * nq² evaluations.
    assert has_table(7)
    assert not has_table(8)


def test_work_charges_for_filling_the_table_and_declines_unknown_sizes(bench):
    plans = bench.schedules()
    (plain,) = plans["rewrite"]
    (joint,) = plans["joint"]
    sizes = dict(ne=8, nk=3, nm=2, nq=3)
    # The same number of interactions can reuse a small table, but a fill
    # per interaction already costs more than evaluating directly.
    small = dict(sizes, nc=3)
    full = dict(sizes, nc=8 * 3 * 2)
    assert _work(joint, small) < _work(plain, small)
    assert _work(joint, full) > _work(plain, full)
    assert _work(joint, sizes) is None
