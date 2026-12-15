"""Bounded proposal searches and workload replay for camera search."""

import json

import numpy as np
import pytest
from benchmarks.fixtures import camera_search as camera


def test_algebra_and_placement_change_together():
    base = camera.rank(camera.modeled(["plain"]))
    all_options = camera.rank(camera.modeled(camera.RECIPES))
    assert len(base) == 5 and len(all_options) == 56
    assert base[0]["desk_quarters"] == 2
    assert all_options[0]["desk_quarters"] == 3
    assert all_options[0]["recipes"] == {"desk": "both", "helper": "lanes"}
    assert all_options[0]["seconds"] < base[0]["seconds"]
    # With more delay the rewrite makes the desktop fast enough to finish
    # without offloading any of the work. Both schedules use the same input.
    for recipes, desk in [(["plain"], 3), (camera.RECIPES, 4)]:
        choice = camera.rank(camera.modeled(recipes, delay=0.018))[0]
        assert choice["desk_quarters"] == desk
        batch = camera.placement(choice)
        assert set(batch.active) == set(choice["recipes"])
        assert batch.protocol().check().ok


def test_saved_costs_reproduce_placement_and_evidence():
    record = json.loads(json.dumps(camera.search(["plain", "both"])))
    assert record["checks"]["both"] != "-"
    assert camera.search(saved=record) == record
    record["choices"][0]["desk_quarters"] = -1
    with pytest.raises(ValueError, match="ranking"):
        camera.search(saved=record)
    record["plans"]["unknown"] = {}
    with pytest.raises(ValueError, match="known"):
        camera.search(saved=record)


def test_validation_for_recorded_measurements():
    samples = camera.modeled(["plain"])
    for costs in samples.values():
        for entry in costs["plain"]:
            entry *= 3
    report = dict(mode="measured", samples=samples)
    registry = {"plain": camera.RECIPES["plain"]}
    assert camera.observations(report, registry) == samples
    for bad in [np.inf, np.nan, 0.0, -1.0]:
        samples["helper"]["plain"][0][0] = bad
        with pytest.raises(ValueError, match="positive"):
            camera.observations(report, registry)


def test_held_out_verification_catches_helper_failure():
    def right(x):
        return x * (x + 3)

    choice = camera.rank(camera.modeled(camera.RECIPES))[0]
    tasks = {"desk": {"both": right}, "helper": {"lanes": np.zeros_like}}
    with pytest.raises(AssertionError):
        camera.verify(choice, tasks)


def test_desk_only_winner_skips_dispatch(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("local-only execution should not create a batch")

    monkeypatch.setattr(camera.Batch, "run", unexpected)
    choice = camera.rank(camera.modeled(camera.RECIPES, delay=0.018))[0]
    camera.verify(choice, {"desk": {"both": lambda x: x * (x + 3)}})
