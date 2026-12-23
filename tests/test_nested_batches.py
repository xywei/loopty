"""Overlap, hierarchical placement and failure handling across adapters."""

from threading import Event

import numpy as np
import pytest
from benchmarks.fixtures import batch_recovery, nested_placement, strip_stream

from loopty.pipeline.instructions import Group
from loopty.stdlib.batches import Batch
from loopty.stdlib.staging import Rotation
from loopty.stdlib.workers import Worker


def test_prefetch_interleaves_without_running_ahead():
    # Fetch 1 needs data from consume 0 and vice versa. Neither can finish
    # in isolation. Fetch 2 cannot start until consume 0 releases its slot.
    second = Event()
    release = Event()
    consumed = []
    fetched = []

    def fetch(i):
        fetched.append(i)
        if i == 1:
            second.set()
            assert release.wait(5)
        if i > 1:
            assert consumed[i - 2] == i - 2
        return (i,)

    def consume(i, value):
        if i == 0:
            assert second.wait(5)
            release.set()
        assert value == (i,)
        consumed.append(i)

    Rotation(2, 2).prefetch(10, fetch=fetch, consume=consume)
    assert consumed == fetched == list(range(10))


def test_prefetch_drain_after_consumer_failure():
    calls = []

    def consume(i, value):
        raise RuntimeError("consumer failed")

    with pytest.raises(RuntimeError, match="consumer failed"):
        Rotation(2, 3).prefetch(10, fetch=calls.append, consume=consume)
    assert sorted(calls) == [0, 1]


def test_hierarchy_is_relative_to_each_parent():
    top = Batch(Group("hosts", ("h1", "h2")), (0, 2, 8))
    middle = Batch(Group("devices", ("a", "b")), (0, 3, 6))
    bottom = Batch(Group("teams", ("a", "b")), (0, 1, 3))
    teams = bottom.bind({"a": lambda x: 2 * x, "b": lambda x: 3 * x})
    hosts = top.bind(
        {"h1": lambda x: x, "h2": middle.bind({"a": lambda x: -x, "b": teams})}
    )
    assert hosts.leaves == {
        ("h1",): slice(0, 2),
        ("h2", "a"): slice(2, 5),
        ("h2", "b", "a"): slice(5, 6),
        ("h2", "b", "b"): slice(6, 8),
    }
    np.testing.assert_array_equal(hosts(np.arange(8)), [0, 1, -2, -3, -4, 10, 18, 21])
    with pytest.raises(ValueError, match="parent slice"):
        top.bind({"h1": teams, "h2": lambda x: x})


def test_recovery_keeps_input_and_completed_results():
    batch = Batch(Group("nodes", ("a", "b", "c", "spare")), (0, 2, 4, 6, 6))
    data = np.arange(6.0)
    completed, attempts = [], []

    def lost(x):
        x *= 0
        raise ConnectionError("lost reply")

    def spare(x):
        raise TimeoutError()

    def still_live(x):
        completed.append(x.tolist())
        return x * 2

    def backup(who, s, live):
        attempts.append((who, s, live))
        return live[-1]

    result = batch.run(
        data,
        {"a": still_live, "b": lost, "c": lost, "spare": spare},
        reschedule=backup,
    )
    np.testing.assert_array_equal(result, 2 * np.arange(6.0))
    np.testing.assert_array_equal(data, np.arange(6.0))
    assert completed == [[0, 1], [2, 3], [4, 5]]
    assert attempts == [
        ("b", slice(2, 4), ("a", "spare")),
        ("spare", slice(2, 4), ("a",)),
        ("c", slice(4, 6), ("a",)),
    ]


def test_recovery_refuses_application_failures_and_invalid_assignments():
    batch = Batch(Group("nodes", ("a", "b")), (0, 2, 2))
    data = np.arange(2.0)

    def fail(x):
        raise ConnectionError("gone")

    def backup(who, s, live):
        return live[0]

    with pytest.raises(ConnectionError, match="gone"):
        batch.run(data, {"a": fail, "b": np.copy})
    with pytest.raises(ConnectionError, match="no live"):
        batch.run(data, {"a": fail, "b": fail}, reschedule=backup)
    with pytest.raises(ValueError, match="live worker"):
        batch.run(data, {"a": fail, "b": np.copy}, reschedule=lambda *args: "a")
    with pytest.raises(ValueError, match="shape"):
        batch.run(data, {"a": fail, "b": lambda x: x[:0]}, reschedule=backup)
    with pytest.raises(ValueError, match="shape"):
        batch.run(data, {"a": lambda x: x[:0], "b": np.copy}, reschedule=backup)


@pytest.mark.parametrize("source", [strip_stream, nested_placement, batch_recovery])
def test_persistent_process(source):
    with Worker(source.__file__).connect() as session:

        def run(x):
            return session.call("run", x)

        if source is nested_placement:
            source.check(run, source.cpu())
        else:
            source.check(run)
