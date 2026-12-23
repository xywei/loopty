"""Measure worker stages without timing assertions. Check reduction contracts."""

from fractions import Fraction
from operator import add

import numpy as np
import pytest
from benchmarks.fixtures import force_sum, offload

from loopty.pipeline.instructions import Group
from loopty.stdlib.batches import Profile
from loopty.stdlib.calibration import Sample, fit, measure
from loopty.stdlib.collectives import broadcast, reduce
from loopty.stdlib.observations import ErrorBudget
from loopty.stdlib.workers import Worker


def test_independent_stage_costs_and_outliers():
    here, there = offload.example()
    assert offload.first_win(here, there) == 2267
    assert offload.first_win(there, here) == 1
    assert offload.first_win(here, here) is None
    assert offload.first_win(here, Profile(10, 0)) is None
    assert there.rate == pytest.approx(1e6)
    assert there.upload.bandwidth == pytest.approx(8e6)
    assert there.download.bandwidth == pytest.approx(16e6)
    assert offload.seconds(there, 4000) == pytest.approx(0.0134)
    p = fit(
        [Sample(10, 0.2), Sample(10, 0.2), Sample(10, 80.0), Sample(20, 0.3)],
        limit=500,
    )
    assert p.startup == pytest.approx(0.1)
    assert p.rate == pytest.approx(100)
    assert p.upload is p.download is None


def test_malformed_measurements():
    with pytest.raises(ValueError, match="different"):
        fit([Sample(1, 10), Sample(1, 12)], limit=10)
    with pytest.raises(ValueError, match="mix"):
        fit([Sample(1, 10), Sample(2, 14, 1, 5)], limit=10)
    with pytest.raises(ValueError, match="positive upload"):
        fit([Sample(1, 1, 3, 2), Sample(2, 3, 3, 4)], limit=10)
    for bad in [-1, 0, True]:
        with pytest.raises(ValueError, match="positive"):
            Sample(bad, 1)
    for bad in [-1, np.nan, np.inf]:
        with pytest.raises(ValueError, match="finite"):
            Sample(1, bad)
    with pytest.raises(ValueError, match="both directions"):
        Sample(1, 1, 1)


def test_independent_process_and_measurement_boundaries():
    with Worker(offload.__file__).connect() as peer:
        x = np.linspace(0, 10, 5)
        sample, result = measure(peer, "run", x, clock=iter([1, 3, 6, 10]).__next__)
        assert sample == Sample(5, 3, 2, 4)
        np.testing.assert_allclose(result, offload.reference(x), atol=1e-13)


def test_worker_failure_retains_first_error():
    class Failed:
        def put(self, data):
            return "buffer"

        def apply(self, operation, handle):
            raise TimeoutError("worker stalled")

        def release(self, handle):
            assert handle == "buffer"
            raise ConnectionError("disconnected")

    with pytest.raises(TimeoutError, match="worker stalled") as captured:
        measure(Failed(), "run", [1.0])
    assert "disconnected" in captured.value.__notes__[0]


def test_offloaded_force():
    with Worker(force_sum.__file__).connect() as peer:
        assert force_sum.check(peer) == Fraction(1, 2**53)


def test_gather_rejects_duplicate_or_missing_members():
    team = Group("values", ("a", "b"))
    op = reduce(team, add)
    accuracy = dict(reference=4, budget=ErrorBudget())
    with pytest.raises(ValueError, match="duplicate"):
        op.gather([("a", 1), ("a", 2), ("b", 2)], **accuracy)
    with pytest.raises(ValueError, match="exactly one"):
        op.gather([("a", 4)], **accuracy)
    with pytest.raises(ValueError, match="reduction"):
        broadcast(team, root="a").gather([("a", 4)], **accuracy)
    with pytest.raises(ValueError, match="error budget"):
        op.gather([("a", 1), ("b", 2)], **accuracy)


def test_gather_uses_logical_order_and_checks_tree_against_original():
    parts = [("a", 1.0), ("b", 2.0**-54), ("c", -1.0), ("d", 2.0**-54)]
    limits = dict(reference=force_sum.REFERENCE, budget=ErrorBudget(atol=2.0**-54))
    assert force_sum.order().gather(reversed(parts), **limits) == 2.0**-54
    with pytest.raises(ValueError, match="error budget"):
        force_sum.order(tree=True).gather(parts, **limits)
