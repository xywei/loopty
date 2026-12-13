"""Full-tile ownership and panel addressing across 2×2 warp geometries."""

from dataclasses import replace

import pytest
from benchmarks.kernels.async_checks import check
from benchmarks.kernels.async_program import AsyncProgram
from benchmarks.kernels.traversal import BlockTraversal


def _plan(tm=2, tn=2, depth=8):
    return AsyncProgram(
        3 * 32 * tm,
        2 * 16 * tn,
        5 * depth,
        depth,
        3,
        depth + 4,
        16 * tn + 4,
        2,
        tiles_m=tm,
        tiles_n=tn,
        group_rows=2,
        swizzle=("A", "B"),
    )


@pytest.mark.parametrize("tm", [2, 4])
@pytest.mark.parametrize("tn", [2, 4])
@pytest.mark.parametrize("depth", [8, 16])
def test_cooperative_tiles(tm, tn, depth):
    p = _plan(tm, tn, depth)
    assert check(p)
    assert (p.warp_m, p.warp_n) == (16 * tm, 8 * tn)
    assert (p.block_m, p.block_n) == (32 * tm, 16 * tn)
    assert p.traversal == BlockTraversal(3, 2, 2)
    assert p.shared_bytes == 8 * 3 * (32 * tm * (depth + 4) + depth * (16 * tn + 4))

    # Include every physical word of each paired transfer. A retained
    # padding element must never be part of a pair, even with swizzling.
    for operand, rows, cols in (("A", 32 * tm, depth), ("B", depth, 16 * tn)):
        writes = []
        for r in range(p.rounds(operand)):
            for t in range(128):
                i, j = p.copy_coords(operand, t, r)
                j = p.shared_col(operand, i, j)
                writes.extend(((i, j), (i, j + 1)))
        assert sorted(writes) == [(i, j) for i in range(rows) for j in range(cols)]


@pytest.mark.parametrize("tm,tn", [(2, 2), (2, 4), (4, 2), (4, 4)])
def test_fragment_grid_partitions_output(tm, tn):
    p = _plan(tm, tn)
    # Enumerate the four output registers of m16n8k8 per thread.
    cells = []
    for t in range(128):
        warp, lane = divmod(t, 32)
        for x in range(tm):
            for y in range(tn):
                for reg in range(4):
                    row = (warp // 2) * p.warp_m + x * 16 + lane // 4 + 8 * (reg // 2)
                    col = (warp % 2) * p.warp_n + y * 8 + 2 * (lane % 4) + reg % 2
                    cells.append((row, col))
    assert sorted(cells) == [(i, j) for i in range(p.block_m) for j in range(p.block_n)]
    # The final tile reaches the last element of every matrix.
    i, j = p.traversal.coords(5)
    assert (i + 1) * p.block_m == p.m and (j + 1) * p.block_n == p.n


@pytest.mark.parametrize(
    "change,reason",
    [
        ({"warp_rows": True}, "warp_rows"),
        ({"warp_rows": 0}, "warp_rows"),
        ({"warp_rows": 3}, "warp_rows"),
        ({"warp_rows": 4.0}, "warp_rows"),
        ({"tiles_m": True}, "tiles_m"),
        ({"tiles_m": 3}, "tiles_m"),
        ({"tiles_n": 2.0}, "tiles_n"),
        ({"tiles_n": 1}, "tiles_n"),
        ({"m": 96}, "64 rows"),
        ({"n": 48}, "32 columns"),
        ({"pitch_b": 30}, "B pitch"),
        ({"m": 2**25}, "32-bit"),
        ({"n": 2**26}, "32-bit"),
        ({"k": 2**25}, "32-bit"),
    ],
)
def test_unsupported_geometry(change, reason):
    with pytest.raises(ValueError, match=reason):
        check(replace(_plan(), **change))


@pytest.mark.parametrize(
    "name,wrong,reason",
    [
        ("warp_cols", 1, "four warps"),
        ("warp_n", 32, "warp dimensions"),
        ("warp_m", 64, "warp dimensions"),
        ("block_n", 64, "block dimensions"),
        ("block_m", 128, "block dimensions"),
        ("traversal", BlockTraversal(1, 1), "cover the matrix"),
    ],
)
def test_mutated_dimensions(monkeypatch, name, wrong, reason):
    monkeypatch.setattr(AsyncProgram, name, property(lambda self: wrong))
    with pytest.raises(ValueError, match=reason):
        check(_plan())


def test_wrong_number_of_transfer_threads(monkeypatch):
    p = replace(_plan(), warp_rows=4, m=256, pitch_b=16)
    assert p.copy_threads("B") == 64
    assert p.rounds("B") == 1
    assert check(p)
    monkeypatch.setattr(AsyncProgram, "copy_threads", lambda self, operand: 128)
    with pytest.raises(ValueError, match="B transfer thread count"):
        check(p)
