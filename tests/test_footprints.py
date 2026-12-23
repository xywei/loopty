"""A tile's exact reads are the image of its transformed statement instances."""

from __future__ import annotations

import pytest
from examples.typed_gemm import matmul
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel, layout
from loopty.pipeline.transfers import Space, transfers
from loopty.schedule.footprints import footprint


@kernel
def blur(
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        if i > 0 and i + 1 < y.dom.size:
            y[i] = (x[i - 1] + x[i + 1]) / 2


@layout
def swapped(row: Fin[3], col: Fin[2]) -> Fin[6]:
    return 3 * col + row


def test_boundary_tiles_match_literal_reads_including_holes():
    s = Schedule(blur).split(blur.i, 4)
    tile = footprint(s, blur.x, at=(blur.i.outer,))
    for n in (0, 1, 2, 3, 4, 7, 8, 9, 10, 11, 12):
        for t in range(4):
            reads = {
                (j,) for i in range(1, n - 1) if i // 4 == t for j in (i - 1, i + 1)
            }
            assert tile.cells(t, n=n) == tuple(sorted(reads))
    assert tile.cells(2, n=10) == ((7,), (9,))
    assert not s.windows


def test_compose_shapes_and_transfer_the_halo():
    s = Schedule(blur).split(blur.i, 4)
    tile = footprint(s, blur.x, at=(blur.i.outer,))
    address = tile.layout(
        lambda i: i % 6, lambda j: (j // 2, j % 2), swapped, capacity=6
    )
    plan = s.storage(blur.x)
    a = plan.stage(name="input", memory=Space("dram", "device", 11))
    b = plan.stage(name="tile", memory=Space("sram", "group", 6), source=a)
    (move,) = transfers(plan, tile.cells(1, n=11), layouts={a: lambda i: i, b: address})
    assert move.reads == (3, 4, 5, 6, 7, 8)
    assert move.writes == (4, 2, 5, 0, 3, 1)
    assert address(3) == address(9)
    padded = tile.layout(address, lambda j: j + j // 3, capacity=7)
    assert padded(3) == 5
    with pytest.raises(ValueError, match="does not cover"):
        address(-1)


def test_distinguish_missing_coverage_collisions_and_capacity():
    s = Schedule(blur).split(blur.i, 4)
    tile = footprint(s, blur.x, at=(blur.i.outer,))
    with pytest.raises(ValueError, match="not injective.*n="):
        tile.layout(lambda i: i % 5, capacity=5)
    with pytest.raises(ValueError, match="outside capacity 5"):
        tile.layout(lambda i: i % 6, capacity=5)
    with pytest.raises(ValueError, match="not total"):
        tile.layout(lambda i: (i // 2, i % 2), swapped, capacity=6)
    small = footprint(s.assume(blur.n <= 4), blur.x, at=(blur.i.outer,))
    address = small.layout(lambda i: i % 4, capacity=4)
    assert address(3) == 3
    with pytest.raises(ValueError, match="not total"):
        tile.layout(address, capacity=4)


def test_project_reduction_and_preserve_axis_order():
    k = matmul
    s = Schedule(k).tile(k.i, k.j, 4, 2).on_groups(k.i.outer)
    tile = footprint(s, k.A, at=(k.j.outer, k.i.outer))
    assert tile.cells(0, 1, k=3, m=5, n=2) == ((4, 0), (4, 1), (4, 2))
    assert tile.cells(1, 0, k=3, m=5, n=2) == ()
    assert tile.cells(0, 1, k=0, m=5, n=2) == ()


@kernel
def guarded(
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        if x[i] > 0:
            y[i] = x[i]


def test_unsupported_questions_are_refused():
    s = Schedule(blur)
    with pytest.raises(ValueError, match="read-only"):
        footprint(s, blur.y, at=())
    with pytest.raises(ValueError, match="twice"):
        footprint(s, blur.x, at=(blur.i, blur.i))
    with pytest.raises(ValueError, match="exact affine"):
        footprint(Schedule(guarded), guarded.x, at=())
    with pytest.raises(ValueError, match="parameters"):
        footprint(s, blur.x, at=()).cells()
    with pytest.raises(ValueError, match="integer coordinates"):
        footprint(s, blur.x, at=()).cells(0, n=8)
