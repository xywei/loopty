"""Smoke check the optional row-reduction benchmark without timing it."""

from pathlib import Path

import numpy as np
import pytest
from benchmarks.experiments.egraphs import RewriteSearch, propose
from lanky.check import import_path

from loopty import Schedule


def test_weighted_rows_replay():
    pytest.importorskip("egglog")
    pytest.importorskip("lanky.derivation")
    path = Path(__file__).resolve().parents[1] / "benchmarks/egraph_search.py"
    bench = import_path(str(path))
    fn = bench.weighted_rows
    base = Schedule(fn, target="c")
    replay = propose(base, RewriteSearch(fn.y, (bench.collect,)))
    assert replay is not None
    assert replay.history == ("rewrite(weighted_rows.y, by=collect)",)
    inputs = bench.fixture(fn, 5)
    assert inputs["x"].shape == (5, 16)
    expected = inputs["x"] @ (inputs["a"] + inputs["b"])
    table = replay.precompute(fn.y, over=(fn.j,))
    for schedule in (base, replay, table):
        inputs["y"].fill(np.nan)
        schedule.compiled()(**inputs)
        np.testing.assert_allclose(inputs["y"], expected, atol=1e-14, rtol=1e-14)
