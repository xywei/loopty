from __future__ import annotations

import pytest
from benchmarks.fixtures.packet_decoder import exchange, mixed
from benchmarks.fixtures.smooth_signal import place, smooth
from examples.typed_gemm import matmul
from lanky.prelude import Real
from scripts.graphs import graph_report

from loopty import Arr, Fin, Schedule, kernel
from loopty.pipeline.instructions import Group
from loopty.pipeline.launches import launch_plan
from loopty.pipeline.transfers import Space
from loopty.stdlib.placement import Cell, partition
from loopty.stdlib.topology import Topology


@pytest.mark.parametrize(
    "n,workers,width", [(1, 2, 3), (2, 3, 1), (5, 2, 1), (13, 3, 4), (17, 4, 3)]
)
def test_two_level_ownership(n, workers, width):
    from benchmarks.fixtures.smooth_signal import check

    check(n, workers, width)
    p = place(n, workers, width, distributed=True)
    strip = (n + workers - 1) // workers
    written = []
    for w in p.work:
        rows = [c.index[0] for c in w.tile.writes]
        written.extend(rows)
        assert all(i // strip == w.worker.index for i in rows)
        data = {}
        for move in w.copies:
            assert move.destination == w.worker
            for index, cell in zip(move.offsets, move.cells, strict=True):
                assert index not in data
                assert move.source.index == cell.index[0] // strip
                data[index] = cell
        assert tuple(data[i] for i in range(len(data))) == w.tile.reads
    assert written == list(range(1, n - 1))


def test_directed_link_and_space():
    s = Schedule(smooth).split(smooth.i, 6)
    part = partition(s, at=(smooth.i.outer,), sizes=dict(n=12))
    group = Group("ranks", ("a", "b"))
    with pytest.raises(ValueError, match="needs 7"):
        part.place(group, scratch=Space("cache", "worker", 6))
    with pytest.raises(ValueError, match="outside"):
        part.place(group, assign=lambda t: -1)
    links = Topology(group, frozenset({("a", "b")}))
    with pytest.raises(ValueError, match="missing direct link b -> a"):
        part.place(group, topology=links, owner=lambda c: c.index[0] // 6)
    bad = s.assume(smooth.n >= 13)
    with pytest.raises(ValueError, match="assumption"):
        partition(bad, at=(smooth.i.outer,), sizes=dict(n=12))


def test_reduction_with_two_sources_and_short_tile():
    k = matmul
    plan = Schedule(k).tile(k.i, k.j, 3, 4)
    part = partition(plan, at=(k.i.outer, k.j.outer), sizes=dict(m=4, n=5, k=2))
    last = part.tiles[-1]
    assert last.writes == (Cell("C", (3, 4)),)
    assert set(last.reads) == {
        Cell("A", (3, 0)),
        Cell("A", (3, 1)),
        Cell("B", (0, 4)),
        Cell("B", (1, 4)),
    }
    p = part.place(Group("grid", ("a", "b")))
    assert not p.protocol.matches
    assert p.lower(lambda mapped: mapped.work) == p.work


@kernel
def previous(x: Arr[Fin[n], Real]):  # noqa: F821
    for i in x.dom:
        if i > 0:
            x[i] = x[i - 1]


def test_interacting_tiles_are_refused():
    with pytest.raises(ValueError, match="changes during"):
        partition(Schedule(previous), at=(previous.i,), sizes={"n": 4})


def test_graph_links_reports_and_borrows():
    p = place(12, distributed=True)
    graphs = graph_report(p)["views"]
    send, recv = p.protocol.matches[0]
    wait = p.protocol.completions()[recv]
    assert ["step/" + send, "step/" + recv, "payload"] in graphs["values"]["edges"]
    assert ["step/" + send, "step/" + wait, "peer must post"] in graphs["execution"][
        "edges"
    ]
    assert ["step/" + recv, "step/" + wait, "borrow ends"] in graphs["derivations"][
        "edges"
    ]
    for v in graphs.values():
        assert all("step/" + e.name in v["nodes"] for e in p.protocol.plan.events)
        assert all(a in v["nodes"] and b in v["nodes"] for a, b, _ in v["edges"])


def test_generated_packet_barriers():
    assert len(launch_plan(mixed()).launches) == 1
    assert [len(launch_plan(s).launches[0].barriers) for s in exchange()] == [2, 1]
