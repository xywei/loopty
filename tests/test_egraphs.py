"""Integration tests with the optional egglog backend and Lanky's replay."""

from pathlib import Path

import numpy as np
import pytest
from benchmarks.experiments.egraphs import RewriteSearch, propose
from benchmarks.experiments.search import candidates, search
from lanky.check import import_path

from loopty import Schedule

pytest.importorskip("egglog")
pytest.importorskip("lanky.derivation")

ROOT = Path(__file__).resolve().parents[1]
probe = import_path(str(ROOT / "scripts/egraph_probe.py"))
bench = import_path(str(ROOT / "benchmarks/egraph_search.py"))


def test_two_steps_and_replay_budget():
    base = Schedule(probe.pair, target="c")
    rules = (probe.swap, probe.factor)
    assert propose(base, RewriteSearch(probe.pair.y, rules, depth=1)) is None
    assert propose(base, RewriteSearch(probe.pair.y, rules, attempts=1)) is None
    result = propose(base, RewriteSearch(probe.pair.y, rules))
    assert result.history == ("rewrite(pair.y, by=swap)", "rewrite(pair.y, by=factor)")
    assert result.traced is base.traced
    for change, rule in zip(result.rewrites, rules, strict=True):
        assert change.steps[0].identity.fact_id == rule.fact_id


def test_storage_after_factoring():
    base = Schedule(bench.outer, target="c")
    options = candidates(
        base,
        sizes={"n": 8, "m": 16},
        tabulate=None,
        within=1e-12,
        schedules=None,
        rewrite=RewriteSearch(bench.outer.y, (bench.collect,)),
    )
    assert options[0].kind == "baseline"
    assert "precompute" not in [c.kind for c in options]
    (fused,) = [c.build() for c in options if c.kind == "rewrite+precompute+middle"]
    assert [step.split("(")[0] for step in fused.history] == [
        "rewrite",
        "precompute",
        "fuse",
        "contract",
    ]


def test_accuracy_and_evidence_are_independent():
    pair = probe.pair
    inputs = {k: np.ones(4) for k in "xaby"}

    def run(check, minimum):
        return search(
            pair,
            inputs=inputs,
            accuracy_inputs=check,
            rewrite=RewriteSearch(pair.y, (probe.swap, probe.factor)),
            minimum_rewrite=minimum,
            precompute=False,
            schedules={"split": lambda s: s.split(pair.i, 2)},
            timing={"warmup": 0, "rounds": 1, "repeat": 2},
        )

    accepted = run(inputs, "tested")
    assert any(
        "rewrite" in p.recipe and "split" in p.recipe for p in accepted.points
    ), accepted.dropped
    assert all(p.weakest != "assumed" for p in accepted.points if "rewrite" in p.recipe)
    strict = run(inputs, "certified")
    assert any(p.baseline for p in strict.points)
    assert any(
        d.gate == "proof" and "below certified" in d.reason for d in strict.dropped
    )
    extreme = dict(
        x=np.full(4, 0.25), a=np.full(4, 1e308), b=np.full(4, 1e308), y=np.zeros(4)
    )
    rejected = run(extreme, "tested")
    assert not any("rewrite" in p.recipe for p in rejected.points)
    assert any(
        d.gate == "proof" and "inf compiled" in d.reason for d in rejected.dropped
    ), rejected.dropped
