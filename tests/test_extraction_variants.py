"""Additional root variants share one replay budget and retain named steps."""

from pathlib import Path

import pytest
from benchmarks.experiments.egraphs import (
    ContractionSearch,
    RewriteSearch,
    proposals,
    propose,
)
from lanky.check import import_path

from loopty import Schedule

probe = import_path(
    str(Path(__file__).resolve().parents[1] / "scripts/egraph_probe.py")
)
rules = (probe.swap, probe.factor)


@pytest.mark.parametrize("variants", [True, 0, -1, 1.5])
def test_positive_variant_count(variants):
    with pytest.raises(ValueError, match="variants"):
        RewriteSearch(probe.pair.y, rules, variants=variants)


def test_absent_or_unsupported():
    base = Schedule(probe.pair)
    assert proposals(base, None) == ()
    assert proposals(base, ContractionSearch(probe.pair.y)) == ()


@pytest.mark.parametrize("extractor", ["tree", "greedy-dag"])
def test_variants_include_preferred_and_cache_paths_separately(extractor, monkeypatch):
    egglog = pytest.importorskip("egglog")
    pytest.importorskip("lanky.derivation")
    cache = {}
    base = Schedule(probe.pair)
    single = RewriteSearch(probe.pair.y, rules, extractor=extractor)
    request = RewriteSearch(probe.pair.y, rules, extractor=extractor, variants=2)
    preferred = propose(base, single, cache=cache)
    alternatives = proposals(base, request, cache=cache)
    assert alternatives[0].history == preferred.history
    assert len(alternatives) == len({s.history for s in alternatives}) == 2
    assert all(s.rewrites for s in alternatives)

    monkeypatch.setattr(
        egglog.EGraph, "run", lambda *a: pytest.fail("unexpected saturation")
    )
    fresh = Schedule(probe.pair)
    replay = proposals(fresh, request, cache=cache)
    assert [s.history for s in replay] == [s.history for s in alternatives]
    for new, old in zip(replay, alternatives, strict=True):
        assert new.traced is fresh.traced
        assert new.rewrites[0] is not old.rewrites[0]
    assert len(proposals(fresh, single, cache=cache)) == 1


def test_attempts_shared_across_all_extracted_targets(monkeypatch):
    pytest.importorskip("egglog")
    pytest.importorskip("lanky.derivation")
    calls = []
    original = Schedule.rewrite

    def count(schedule, where, **kwargs):
        calls.append(kwargs["by"])
        return original(schedule, where, **kwargs)

    monkeypatch.setattr(Schedule, "rewrite", count)
    request = RewriteSearch(probe.pair.y, rules, variants=8, attempts=5)
    result = proposals(Schedule(probe.pair), request)
    assert 0 < len(calls) <= request.attempts
    assert result[0].history == (
        "rewrite(pair.y, by=swap)",
        "rewrite(pair.y, by=factor)",
    )


def test_no_change_is_not_a_variant():
    pytest.importorskip("egglog")
    pytest.importorskip("lanky.derivation")
    request = RewriteSearch(probe.pair.y, (probe.factor,), variants=2)
    assert proposals(Schedule(probe.pair), request) == ()


def test_storage_search_keeps_both_replayed_recipes():
    pytest.importorskip("egglog")
    pytest.importorskip("lanky.derivation")
    from benchmarks.experiments.search import candidates

    base = Schedule(probe.pair)
    request = RewriteSearch(probe.pair.y, rules, variants=2)
    choices = candidates(
        base,
        sizes={"n": 8},
        tabulate=None,
        within=1e-12,
        schedules=None,
        precompute=False,
        rewrite=request,
    )
    histories = [option.build().history for option in choices]
    assert histories[0] == ()
    assert histories[1:] == [s.history for s in proposals(base, request)]
    assert len(histories) == 3
