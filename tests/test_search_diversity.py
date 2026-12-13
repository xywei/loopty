"""Budget selection after reserving the original kernel's slot."""

from benchmarks.experiments.search import Candidate, _rank_alternatives


def option(kind, ns=None):
    return Candidate(kind, lambda: None, kind, predicted_ns=ns)


def test_plain_rewrite_survives_cheaper_table_variants():
    plain = option("rewrite+baseline", 99)
    table = option("rewrite+precompute", 2)
    split_table = option("rewrite+precompute+cast", 1)
    fused = option("rewrite+precompute+middle", 6)
    split = option("baseline+cast", 7)
    split_rewrite = option("rewrite+baseline+cast", 8)
    other_table = option("precompute", 3)
    ranked = _rank_alternatives(
        [table, split, plain, split_table, fused, split_rewrite, other_table]
    )
    # With four slots including the source we can measure both storage
    # strategies and the plain rewrite. Additional slots admit loop variants.
    assert ranked[:3] == [plain, split_table, fused]
    assert ranked[3:] == [split, table, other_table, split_rewrite]


def test_ties_and_unknown_costs_preserve_enumeration_within_a_family():
    plain = option("rewrite+baseline")
    first = option("baseline+cast")
    second = option("baseline+cast")
    third = option("rewrite+baseline+cast")
    choices = [plain, first, second, third]
    assert _rank_alternatives(choices) == [plain, first, second, third]
    first.predicted_ns = second.predicted_ns = third.predicted_ns = 4
    assert _rank_alternatives(choices) == [plain, first, second, third]


def test_ordinary_search_and_no_replay_keep_global_model_order():
    choices = [
        option("precompute", 1),
        option("precompute", 2),
        option("baseline+cast"),
    ]
    assert _rank_alternatives(choices[::-1]) == choices
    assert _rank_alternatives([]) == []


def test_small_budget_reserves_source_and_then_rewrite(monkeypatch):
    from pathlib import Path

    import pytest
    from benchmarks.experiments.egraphs import RewriteSearch
    from benchmarks.experiments.search import search
    from lanky.check import import_path

    pytest.importorskip("egglog")
    pytest.importorskip("lanky.derivation")
    path = Path(__file__).resolve().parents[1] / "benchmarks/egraph_search.py"
    bench = import_path(str(path))

    def favor_tables(schedule, platform, sizes):
        return 1 if any("precompute" in step for step in schedule.history) else 99

    monkeypatch.setattr("benchmarks.experiments.search.predict", favor_tables)
    for budget in (1, 2):
        result = search(
            bench.outer,
            inputs=bench.fixture(bench.outer, 4),
            accuracy_inputs=bench.fixture(bench.outer, 4),
            rewrite=RewriteSearch(bench.outer.y, (bench.collect,)),
            budget=budget,
            timing={"warmup": 0, "rounds": 1, "repeat": 2},
        )
        assert len(result.points) == budget, result.dropped
        assert result.points[0].baseline
        if budget == 2:
            assert result.points[1].steps == ("rewrite(outer.y, by=collect)",)
        assert len(result.unmeasured) == 4 - budget
        assert any(c["predicted_ns"] == 1 for c in result.unmeasured)


def test_four_slots_reach_a_table_even_when_loop_splits_are_cheaper():
    plain = option("rewrite+baseline", 10)
    split = option("baseline+cast", 10)
    split_rewrite = option("rewrite+baseline+cast", 9)
    table = option("rewrite+precompute", 24)
    ranked = _rank_alternatives([plain, split, split_rewrite, table])
    assert ranked == [plain, split_rewrite, table, split]
