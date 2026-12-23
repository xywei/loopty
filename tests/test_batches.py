"""Check both local callbacks and the actual process boundary without SSH."""

from itertools import product

import numpy as np
import pytest
from benchmarks.fixtures import ray_batch as rays

from loopty.pipeline.instructions import Group
from loopty.stdlib.batches import Batch, Link, Profile


def test_cost_includes_both_directions_but_no_idle_message():
    p = Profile(10, 20, 0.1, Link(0.2, 20), Link(0.3, 10))
    assert p.seconds(0, sent=2, received=4) == 0
    assert p.seconds(10, sent=2, received=4) == pytest.approx(6.6)
    with pytest.raises(ValueError, match="limit"):
        p.seconds(21, sent=0, received=0)
    for bad in [0, -1, np.inf, np.nan]:
        with pytest.raises(ValueError):
            Link(0.1, bad)
        with pytest.raises(ValueError):
            Profile(bad, 1)


def test_minimax_integer_cuts_against_exhaustive_search():
    profiles = {"a": Profile(2, 5), "b": Profile(9, 7, 0.7), "c": Profile(4, 6)}
    for n in range(1, 19):
        best = min(
            max(
                p.seconds(k, sent=8, received=8)
                for p, k in zip(profiles.values(), counts, strict=True)
            )
            for counts in product(range(6), range(8), range(7))
            if sum(counts) == n
        )
        plan = rays.choose(n, profiles)
        assert plan.seconds(profiles, sent=8, received=8) == pytest.approx(best)
    with pytest.raises(ValueError):
        rays.choose(19, profiles)


def test_idle_worker_and_active_worker():
    for n, cuts in [(120, (0, 41, 120, 120)), (1200, (0, 159, 472, 1200))]:
        batch = rays.choose(n, rays.scenario())
        assert batch.cuts == cuts
        rays.validate(batch)
        assert len(batch.protocol().matches) == 2 * len(batch.active)


def test_isolation_and_assembly():
    group = Group("pairs", ("first", "idle", "second"))
    batch = Batch(group, (0, 2, 2, 5))
    original = np.arange(10.0).reshape(5, 2)
    data = original.copy()

    def replace(x):
        x[:] = -1
        return x

    y = batch.run(data, {"first": replace, "second": lambda x: x * 2})
    np.testing.assert_array_equal(data, original)
    np.testing.assert_array_equal(y[2:], 2 * original[2:])
    assert np.all(y[:2] == -1)
    with pytest.raises(ValueError, match="shape"):
        batch.run(data, {"first": replace, "second": lambda x: x[:1]})
    with pytest.raises(ValueError, match="row"):
        batch.run(data[:-1], {})
    for cuts in ((1, 2, 3, 5), (0, 2, 1, 3), (0, 2, 5), (0, 2, False, 4)):
        with pytest.raises(ValueError):
            Batch(group, cuts)


def test_rates_span_many_orders_of_magnitude():
    profiles = {str(i): Profile(r, 1) for i, r in enumerate((1e-25, 1e20, 1e30))}
    assert rays.choose(1, profiles).cuts == (0, 0, 0, 1)
