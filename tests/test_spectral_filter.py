"""Small deterministic correctness cases only, never run the timing harness."""

import math

import numpy as np
import pytest
from benchmarks import spectral_filter as study


@pytest.mark.parametrize(
    "rates",
    [
        study.GRID,
        study.WATER,
        np.ones(16),
        study.GRID * (1 + 0.01 * np.sin(np.arange(1, 17))),
    ],
)
@pytest.mark.parametrize("target", [0.5, 0.01, 0.95])
def test_near_ties(rates, target):
    cut = study.inverse(rates, target)
    x = np.array([0.0, np.nextafter(cut, 0.0), cut, np.nextafter(cut, np.inf), cut * 2])
    expected = np.array([False, False, True, True, True])
    np.testing.assert_array_equal(x >= cut, expected)

    def total(sample):
        return study.reference(sample, rates)

    np.testing.assert_array_equal(study.classify(x, total(x), rates, target), expected)
    bounds = study.Envelope.build(rates, target)
    table = study.Table.build(rates, cut * 1.5, cells=9)
    for mask in [
        bounds.masks(x),
        bounds.evaluate(x, study.geometric, target),
        table.masks(x, target),
    ]:
        yes, possible = mask
        assert not yes[1:4].any() and possible[1:4].all()
        actual = study.fallback(x, mask, total, rates, target)
        np.testing.assert_array_equal(actual, expected)


def test_direct_and_factored():
    # Include x=0, where a naive geometric-series quotient would return 0/0.
    x = np.array([0.0, 1e-16, 1.0, 5.0, 50.0, 600.0, 1e6])
    grid = study.reference(x, study.GRID)
    actual = study.native(study.factored)(x)
    np.testing.assert_allclose(actual, grid, rtol=1e-13, atol=1e-15)
    assert actual[0] == 1 and actual[-1] == 0
    np.testing.assert_allclose(study.geometric(x), grid, rtol=1e-13, atol=1e-15)
    water = study.native(study.direct, rates=study.WATER)(x)
    np.testing.assert_allclose(water, study.reference(x, study.WATER), rtol=1e-13)
    assert abs(study.inverse(np.ones(16)) - math.log(2)) <= math.ulp(math.log(2))


def test_chord_and_envelope_guards():
    x = np.linspace(0.0, 50.0, 111)
    rates = study.WATER
    values = study.reference(x, rates)
    bounds = study.Envelope.build(rates)
    assert np.all(study.geometric(bounds.fast * x) <= values + study.GUARD)
    assert np.all(study.geometric(bounds.slow * x) >= values - study.GUARD)
    table = study.Table.build(rates, 50.0, cells=8)
    chord = np.interp(x, np.linspace(0.0, 50.0, 9), table.values)
    assert np.min(chord - values) >= -study.GUARD
    assert np.max(chord - values) <= table.error + study.GUARD
    for masks in [bounds.masks(x), table.masks(x)]:
        selected = []

        def run(part):
            selected.extend(part)
            return study.reference(part, rates)

        expected = x[masks[1] & ~masks[0]]
        actual = study.fallback(x, masks, run, rates)
        np.testing.assert_array_equal(selected, expected)
        np.testing.assert_array_equal(actual, values < 0.5)


def test_no_fallback_when_bounds_decide():
    x = np.array([0.0, 100.0])

    def reject(part):
        pytest.fail("unexpected direct call")

    result = study.fallback(
        x, study.Envelope.build(study.GRID).masks(x), reject, study.GRID
    )
    np.testing.assert_array_equal(result, [False, True])


@pytest.mark.parametrize(
    "rates",
    [np.ones(15), np.zeros(16), -np.ones(16), np.full(16, np.nan), np.full(16, np.inf)],
)
def test_invalid_calibration(rates):
    with pytest.raises(ValueError, match="rates"):
        study.inverse(rates)


def test_invalid_threshold():
    for target in [0, 1, -0.5, np.nan]:
        with pytest.raises(ValueError, match="threshold"):
            study.inverse(study.GRID, target)
    with pytest.raises(ValueError, match="interval"):
        study.Table.build(study.GRID, 0)
