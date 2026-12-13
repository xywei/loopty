"""A cached plan still needs replay, fresh arguments and evidence."""

from pathlib import Path

import numpy as np
import pytest
from benchmarks.experiments.egraphs import RewriteSearch, propose
from benchmarks.experiments.timing import prepare
from lanky.check import import_path

from loopty import Schedule

ROOT = Path(__file__).resolve().parents[1]
bench = import_path(str(ROOT / "benchmarks/egraph_search.py"))


def test_executor_reuse_rebinds_inputs_and_separates_sizes():
    cache = {}
    fn = bench.outer
    schedule = Schedule(fn)
    first = prepare(schedule, bench.fixture(fn, 4), cache=cache)
    args = bench.fixture(fn, 4)
    args["a"] += 9
    second = prepare(Schedule(fn), args, cache=cache)
    assert second.executor is first.executor
    assert not np.shares_memory(first.call["y"], second.call["y"])
    expected = np.outer(args["a"] + args["b"], args["x"])
    np.testing.assert_allclose(second.results()["y"], expected)
    assert (
        prepare(schedule, bench.fixture(fn, 5), cache=cache).executor
        is not first.executor
    )
    assert (
        prepare(schedule, args, cache=cache, platform_key="other").executor
        is not first.executor
    )
    split = schedule.split(fn.i, 2)
    assert prepare(split, args, cache=cache).executor is not first.executor


@pytest.mark.parametrize("extractor", ["tree", "greedy-dag"])
def test_path_hit_replays_without_saturation(extractor, monkeypatch):
    egglog = pytest.importorskip("egglog")
    pytest.importorskip("lanky.derivation")
    cache = {}
    fn = bench.outer
    request = RewriteSearch(fn.y, (bench.collect,), extractor=extractor)
    first = propose(Schedule(fn), request, cache=cache)
    assert first is not None
    monkeypatch.setattr(
        egglog.EGraph, "run", lambda *a: pytest.fail("unexpected saturation")
    )
    base = Schedule(fn)
    replay = propose(base, request, cache=cache)
    assert replay is not first
    assert replay.traced is base.traced
    assert replay.history == first.history
    assert replay.rewrites[0] is not first.rewrites[0]


def test_bad_extractor():
    with pytest.raises(ValueError, match="extractor"):
        RewriteSearch(bench.outer.y, (bench.collect,), extractor="unknown")


def test_cached_alias_does_not_escape_its_guard():
    pytest.importorskip("egglog")
    pytest.importorskip("lanky.derivation")
    guards = import_path(str(ROOT / "tests/test_scoped_replay.py"))
    cache = {}
    for kernel in (guards.diagonal, guards.triangular):
        request = RewriteSearch(kernel.y, (guards.collect,))
        replay = propose(Schedule(kernel), request, cache=cache)
        assert (replay is not None) == (kernel is guards.diagonal)
    assert cache
