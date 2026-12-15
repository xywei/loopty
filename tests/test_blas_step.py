"""Check the image application and the reported cuBLAS comparison offline."""

import csv
from pathlib import Path
from statistics import median

import numpy as np
import pytest
from examples.steps.step_6 import (
    SIDES,
    dense,
    low_pass,
    sample,
    selected,
    two_passes,
)

from loopty import Schedule


@pytest.fixture(scope="module")
def plan():
    return Schedule(dense, target="c").rewrite(dense.Y, by=two_passes, keep=("V",))


def test_stripe_cutoff(plan):
    image = sample()
    coeff, restored = low_pass(plan, image, 3)
    assert coeff.shape == (3, 3)
    stripe = 3 * np.cos(23 * np.pi * (np.arange(32) + 0.5) / 32)
    np.testing.assert_allclose(restored, image - stripe, atol=1e-12, rtol=0)
    _, unfiltered = low_pass(plan, image, 24)
    np.testing.assert_allclose(unfiltered, image, atol=1e-12, rtol=0)


def test_noncontiguous_integer_frame(plan):
    frame = np.arange(64).reshape(8, 8).T[::-1]
    _, field = low_pass(plan, frame, 1)
    np.testing.assert_allclose(field, frame.mean(), atol=1e-12, rtol=0)


@pytest.mark.parametrize(
    "image,keep",
    [
        (np.zeros((8, 4)), 4),
        (np.full((8, 8), np.nan), 4),
        (sample(), 0),
        (sample(), 33),
    ],
)
def test_filter_rejects_invalid_inputs(plan, image, keep):
    with pytest.raises(ValueError):
        low_pass(plan, image, keep)


def test_fixed_choices_against_both_orders(plan):
    docs = Path(__file__).resolve().parents[1] / "docs"
    with (docs / "device-runs/step02-gpu.csv").open() as source:
        trials = list(csv.DictReader(source))
    page = (docs / "step-6.md").read_text()
    for n in SIDES:
        schedule = selected(plan, n).name
        custom, library = [], []
        for seed in (2026, 2027, 2028):
            rows = [r for r in trials if int(r["n"]) == n and int(r["seed"]) == seed]
            assert [r["method"] for r in rows if r["selected"] == "1"] == [schedule]
            times = {r["method"]: float(r["median_ns"]) for r in rows}
            custom.append(times[schedule])
            library.append(min(times["cuBLAS-0"], times["cuBLAS-1"]))
            assert custom[-1] < library[-1]
        ratio = median(library) / median(custom)
        assert f"| {n} | `{schedule}` |" in page
        assert f"| {ratio:.2f}× |" in page
