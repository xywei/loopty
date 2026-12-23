import pytest

from loopty import Schedule
from loopty.pipeline.transfers import Space, transfers
from loopty.schedule.storage import UnsupportedStoragePlan
from test_movement import scale as k


def chain():
    s = Schedule(k)
    p = s.storage(s.part(k.y.read(k.x), over=(k.i, k.t)))
    a = p.stage(name="input", memory=Space("dram", "device", 32))
    b = p.stage(
        name="tile",
        source=a,
        at=(k.i,),
        memory=Space("sram", "cluster", 8),
        placement=lambda i, t: t % 8,
    )
    c = p.stage(name="fragment", source=b, at=(k.i,), memory=Space("rf", "lane", 8))
    return s, p, {a: lambda i, t: 16 * i + t, b: lambda j: j ^ 1, c: lambda i, t: t % 8}


def test_emit_two_isa_moves_and_simulate():
    s, p, layouts = chain()
    cells = [(1, t) for t in range(8, 16)]
    first, second = transfers(p, cells, layouts=layouts)
    assert first.writes == second.reads == (1, 0, 3, 2, 5, 4, 7, 6)
    pools = {"dram": list(range(32)), "sram": [None] * 8, "rf": [None] * 8}
    for op in first, second:
        src, dst = op.source.memory.name, op.destination.memory.name
        for i, j in zip(op.reads, op.writes, strict=True):
            pools[dst][j] = pools[src][i]
    assert pools["rf"] == list(range(24, 32))
    assert p.inspect()["stages"][1]["memory"]["scope"] == "cluster"
    with pytest.raises(UnsupportedStoragePlan, match="external"):
        s.materialize(p)


def test_tile_validation():
    _, p, layouts = chain()
    with pytest.raises(ValueError, match="rank 2"):
        transfers(p, [(1,)], layouts=layouts)
    with pytest.raises(ValueError, match="overlaps"):
        transfers(p, [(0, 1), (0, 9)], layouts=layouts)
    with pytest.raises(ValueError, match="outside dram"):
        transfers(p, [(2, 0)], layouts=layouts)
    with pytest.raises(ValueError, match="each stage"):
        transfers(p, [(0, 0)], layouts={})
    with pytest.raises(ValueError, match="positive"):
        Space("sram", "cluster", -1)
