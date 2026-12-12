"""Application-level replay and hand table placement on tiny periodic cells."""

from pathlib import Path

import numpy as np
import pytest
from lanky.check import import_path

from loopty import Schedule
from loopty.executor import emit_code


@pytest.fixture(scope="module")
def bench():
    pytest.importorskip("egglog")
    pytest.importorskip("lanky.derivation")
    return import_path(
        str(Path(__file__).resolve().parents[1] / "benchmarks/gaussian_pair_rewrite.py")
    )


def test_gaussian_pair_variants(bench):
    plans = bench.schedules()
    assert set(plans) == {"source", "hand", "rewrite", "joint"}
    assert plans["rewrite"][0].history == ("rewrite(pairs.y, by=combine)",)
    assert [s.split("(")[0] for s in plans["joint"][0].history] == [
        "rewrite",
        "precompute",
    ]
    inputs = bench.fixture(elements=7, neighbors=5, nodes=4, classes=3, columns=2)
    expected = bench.reference(**inputs)
    for stages in plans.values():
        inputs["y"].fill(np.nan)
        bench._prepare(stages, inputs, None)()
        np.testing.assert_allclose(inputs["y"], expected, rtol=1e-13, atol=1e-13)


def test_device_table_handoff_on_host(bench):
    # Check the device schedule shape without selecting an OpenCL platform.
    plans = bench.schedules("opencl")
    for stages in plans.values():
        for schedule in stages:
            schedule.require_buildable()
            assert emit_code(schedule)
    make, apply = plans["hand"]
    assert make.source is bench.fill and apply.source is bench.apply_table
    assert plans["joint"][1].rewrites

    # Also compare the two-stage algorithm numerically on the C target.
    inputs = bench.fixture()
    expected = bench.reference(**inputs)
    inputs["G"] = np.full((4, 4, 4), np.nan)
    make = Schedule(bench.fill, target="c")
    apply = Schedule(bench.apply_table, target="c")
    for candidate in (apply, bench.replay(apply)):
        inputs["y"].fill(np.nan)
        inputs["G"].fill(np.nan)
        bench._prepare((make, candidate), inputs, None)()
        np.testing.assert_allclose(inputs["y"], expected, rtol=1e-13, atol=1e-13)
