import pytest

from loopty.pipeline.instructions import Group
from loopty.stdlib.batches import Batch
from loopty.stdlib.calibration import Timings
from loopty.stdlib.placement import RowCopy, redistribute
from loopty.stdlib.timing import critical_path
from loopty.stdlib.topology import Topology

TEAM = Group("team", ("a", "b", "c"))


def test_transfer_only_changed_rows():
    n = 10**12
    source = Batch(TEAM, (0, 0, 4, n))
    target = Batch(TEAM, (0, 7, 8, n))
    result = redistribute(source, target, bytes_per_row=2)
    assert result.copies == (
        RowCopy("b", "a", slice(0, 4), 8),
        RowCopy("c", "a", slice(4, 7), 6),
        RowCopy("c", "b", slice(7, 8), 2),
    )
    assert result.peak_bytes == {"a": 14, "b": 10, "c": (n - 4) * 2}
    assert result.protocol().check().ok
    for batch in [source, Batch(TEAM, (0, 0, 0, 0))]:
        stay = redistribute(batch, batch, bytes_per_row=2)
        assert not stay.copies
        assert critical_path(stay.protocol(), {}).seconds == 0


def test_check_capacity_and_connectivity():
    source = Batch(TEAM, (0, 2, 3, 3))
    target = Batch(Group("other", ("b", "a")), (0, 2, 3))
    with pytest.raises(ValueError, match="missing direct link a -> b"):
        redistribute(
            source,
            target,
            bytes_per_row=2,
            topology=Topology(TEAM, frozenset({("b", "a")})),
        )
    with pytest.raises(ValueError, match="b needs 6"):
        redistribute(source, target, bytes_per_row=2, capacities={"a": 6, "b": 5})
    with pytest.raises(ValueError, match="row count"):
        redistribute(source, Batch(TEAM, (0, 0, 0, 4)), bytes_per_row=2)


def test_serial_service_without_serializing_posts():
    protocol = Batch(TEAM, (0, 1, 2, 2)).protocol()
    a, b = [e.name for e in protocol.plan.events if e.name.endswith("/send")]
    x, y = [e.name for e in protocol.plan.events if e.name.endswith("/run")]
    durations = {a: 4, b: 4, x: 3, y: 7}
    assert critical_path(protocol, durations).seconds == 11
    order = critical_path(protocol, durations, serialize=[(a, b)])
    assert order.seconds == 15
    assert order.ends[a] == order.starts[b] == order.starts[x] == 4
    assert order.starts[y] == 8
    assert [k for k in order.path if k in durations] == [a, b, y]
    assert critical_path(protocol, durations, serialize=[(b, a)]).seconds == 11
    with pytest.raises(ValueError):
        critical_path(protocol, durations, serialize=[(x, a)])
    with pytest.raises(ValueError, match="send"):
        critical_path(protocol, {protocol.matches[0][1]: 1})
    for costs in ({"typo": 1}, {a: -1}, {a: float("nan")}):
        with pytest.raises(ValueError):
            critical_path(protocol, costs)


def test_empirical_summary():
    t = Timings("sample", (8, 4, 7, 6))
    assert t.miss_rate(7) == 0.25
    assert t.quantile(0.5) == 6
    assert t.quantile(1) == 8
    assert Timings("test", tuple(range(1, 101))).quantile(0.07) == 7
    for values in ((), (True,), (float("inf"),), (-1,)):
        with pytest.raises(ValueError):
            Timings("sample", values)
    for p in (0, 1.01, float("nan")):
        with pytest.raises(ValueError):
            t.quantile(p)
    with pytest.raises(ValueError):
        t.miss_rate(float("inf"))
