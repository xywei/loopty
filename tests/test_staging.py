"""Finite ring protocols and resident-block ceilings on hypothetical devices."""

import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from benchmarks.fixtures.fused_output import (
    OPTIONS,
    cuda_source,
    device_resources,
    residency,
)

from loopty.stdlib.physical import View
from loopty.stdlib.resources import Amount, Resource, occupancy
from loopty.stdlib.staging import Rotation
from loopty.stdlib.synchronization import substitute


@pytest.mark.parametrize("stages,slots", [(1, 1), (1, 2), (3, 3), (3, 4), (5, 8)])
@pytest.mark.parametrize("count", [0, 1, 2, 15])
def test_warmup_drain_and_multiple_wraps(stages, slots, count):
    rotation = Rotation(stages, slots)
    plan = rotation.plan(count)
    plan.check().require()
    copies = [e for e in plan.events if e.asynchronous]
    waits = [e for e in plan.events if e.completes]
    reads = [e for e in plan.events if not e.asynchronous and e.reads]
    assert len(copies) == len(waits) == len(reads) == count
    for i, (copy, wait, read) in enumerate(zip(copies, waits, reads, strict=True)):
        assert copy.reads == (f"ring/input[{i}]",)
        assert copy.writes == read.reads == (f"ring/scratch[{i % slots}]",)
        assert wait.completes == (copy.name,)
        # The copy of panel i waits behind at most stages - 1 newer issues.
        prefix = plan.events[: plan.events.index(wait)]
        assert sum(e.asynchronous for e in prefix) == min(count, i + stages)


@pytest.mark.parametrize("slots", [3, 4])
def test_both_handoffs_are_needed(slots):
    rotation = Rotation(3, slots)
    plan = rotation.plan(7, name="A", scratch=View("block", 8))
    publish = next(edge for edge in plan.syncs if edge.before == "A/wait/0")
    protect = next(edge for edge in plan.syncs if edge.before == "A/read/0")
    assert protect.after == f"A/copy/{slots}"
    with pytest.raises(ValueError, match=r"block\[8\].*read after write"):
        plan.transform(substitute((publish,)))
    with pytest.raises(ValueError, match=r"block\[8\].*write after read"):
        plan.transform(substitute((protect,)))


def test_sharing_a_real_allocation_requires_ordering():
    ring = Rotation(2, 2)
    a = ring.plan(5, name="A", scratch=View("pool"))
    b = ring.plan(5, name="B", scratch=View("pool", 2))
    a.then(b).check().require()
    c = ring.plan(5, name="C", scratch=View("pool", 1))
    assert a.then(c).check().witness.resource == "pool[1]"
    with pytest.raises(ValueError, match="overlaps"):
        ring.plan(5, source=View("pool"), scratch=View("pool", 4))


def test_invalid_geometry():
    with pytest.raises(ValueError, match="stage"):
        Rotation(3, 2)
    with pytest.raises(ValueError, match="stage"):
        Rotation(True, 2)
    with pytest.raises(ValueError, match="warmup"):
        Rotation(3, 3).read_slot(1)
    with pytest.raises(ValueError, match="count"):
        Rotation(3, 3).plan(-1)


def test_residency_bounds_preserve_unknowns_and_ties():
    active = Resource("workers", "workers", "unit")
    scratch = Resource("local", "bytes", "unit")
    unknown = Resource("queues", "entries", "unit")
    demands = [Amount(r, 4, "model") for r in (active, scratch, unknown)]
    report = occupancy(demands, [], active=active)
    assert report.blocks is report.fraction is None
    assert not report.limiting
    assert report.unknown == (active, scratch, unknown)
    limits = [Amount(r, 10, "hypothetical") for r in (active, scratch)]
    report = occupancy(demands, limits, active=active)
    assert report.blocks == 2 and report.fraction == 0.8
    assert report.limiting == (active, scratch)
    assert report.unknown == (unknown,)
    limits.append(Amount(unknown, 3, "hypothetical"))
    report = occupancy(demands, limits, active=active)
    assert report.blocks == 0 and report.fraction == 0
    assert report.limiting == (unknown,)


def test_residency_zero_cost_and_missing_active_capacity():
    active = Resource("workers", "workers", "unit")
    scratch = Resource("local", "bytes", "unit")
    slots = Resource("instructions", "entries", "unit")
    demands = [
        Amount(active, 8, "model"),
        Amount(scratch, 0, "model"),
        Amount(slots, 2, "model"),
    ]
    report = occupancy(demands, [Amount(slots, 6, "target")], active=active)
    assert report.blocks == 3 and report.fraction is None
    assert report.unknown == (active,)
    with pytest.raises(ValueError, match="positive"):
        occupancy(demands, [], active=scratch)
    with pytest.raises(ValueError, match="integer"):
        occupancy(demands, [Amount(slots, 2.5, "target")], active=active)
    elsewhere = Resource("cache", "bytes", "device")
    with pytest.raises(ValueError, match="scope"):
        occupancy([*demands, Amount(elsewhere, 1, "model")], [], active=active)


def test_step04_application_and_driver_query():
    tile = OPTIONS["wide_three"]
    assert "constexpr int L = 3;" in cuda_source(4096, 4096, tile)
    assert tile.rotation.release_barrier
    assert not OPTIONS["spare"].rotation.release_barrier
    report = residency(
        tile,
        216,
        threads_per_unit=2048,
        registers_per_unit=65536,
        shared_per_unit=192 * 1024,
    )
    assert report.blocks == 2 and report.fraction == 0.125
    assert [r.name for r in report.limiting] == ["registers"]

    def query(ptr, threads, dynamic):
        assert (ptr, threads, dynamic) == (99, 128, 36864)
        return 1

    raw = SimpleNamespace(
        attributes=dict(num_regs=216, local_size_bytes=0, shared_size_bytes=16),
        kernel=SimpleNamespace(ptr=99),
    )
    attrs = dict(
        MaxThreadsPerMultiProcessor=2048, MaxSharedMemoryPerMultiprocessor=73728
    )
    cuda = SimpleNamespace(Device=lambda: SimpleNamespace(attributes=attrs))
    unloaded = device_resources(SimpleNamespace(cuda=cuda), raw, tile)
    assert unloaded["driver_blocks_per_sm"] is None
    cuda.driver = SimpleNamespace(occupancyMaxActiveBlocksPerMultiprocessor=query)
    result = device_resources(SimpleNamespace(cuda=cuda), raw, tile)
    assert result["blocks_per_sm_bound"] == 1
    assert result["limiting"] == ["shared memory"]
    assert result["unknown"] == ["registers"]
    assert result["driver_blocks_per_sm"] == 1


def test_staging_guide():
    page = Path(__file__).parents[1] / "docs" / "staging.md"
    snippets = re.findall(r"^```python\n(.*?)^```$", page.read_text(), re.M | re.S)
    assert snippets
    exec(compile("\n".join(snippets), str(page), "exec"), {})
