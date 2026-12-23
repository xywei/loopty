"""Access regions and nonuniform assignment of a scheduled loop."""

from __future__ import annotations

import islpy as isl
import pytest
from benchmarks.fixtures.smooth_signal import smooth
from benchmarks.fixtures.symbolic_strip import blur, large, plan
from examples.typed_gemm import matmul

from loopty import Schedule
from loopty.pipeline.instructions import Group
from loopty.stdlib import placement
from loopty.stdlib.placement import partition, regions, strips

PAIR = Group("pair", ("east", "west"))


def test_row_effects_with_unbound_image_shape():
    maps = regions(plan(), at=(blur.row,))
    assert maps.reads["photo"].is_equal(
        isl.Map("[h,w] -> { [i] -> [r,c] : 0<i<h-1 and i-1<=r<=i+1 and 0<=c<w }")
    )
    assert maps.writes["clean"].is_equal(
        isl.Map("[h,w] -> { [i] -> [i,c] : 0<i<h-1 and 0<=c<w }")
    )
    assert maps.writes["clean"].is_injective()


def test_large_grid_does_not_enumerate(monkeypatch):
    def fail(*args):
        pytest.fail("explicit cell enumeration")

    monkeypatch.setattr(placement, "points_at", fail)
    a, b, c = large().work
    assert [sum(m.count for m in w.copies) for w in (a, b, c)] == [
        1_000_000,
        2_000_000,
        1_000_000,
    ]
    assert b.reads["photo"].is_equal(
        isl.Set("{ [r,c] : 499999 <= r <= 800000 and 0<=c<1000000 }")
    )
    assert a.copies[0].source == b.worker
    assert b.copies[1].destination == b.worker


@pytest.mark.parametrize("cuts", [(0, 0, 0), (0, 1, 2), (0, 1, 12), (0, 5, 13)])
def test_same_cells_as_explicit_partition(cuts):
    sizes = {"n": cuts[-1]}
    schedule = Schedule(smooth)
    explicit = partition(schedule, at=(smooth.i,), sizes=sizes)
    result = strips(
        schedule, at=smooth.i, group=PAIR, cuts=cuts, owners={smooth.x: 0}, sizes=sizes
    )
    for job in result.work:
        tiles = [t for t in explicit.tiles if job.start <= t.point[0] < job.stop]
        reads = {c.index[0] for t in tiles for c in t.reads}
        writes = {c.index[0] for t in tiles for c in t.writes}
        expected = reads - set(range(job.start, job.stop))
        for cells, indices in [(job.reads["x"], reads), (job.writes["y"], writes)]:
            assert cells.count_val().to_python() == len(indices)
            for idx in indices:
                assert isl.Set(f"{{ [{idx}] }}").is_subset(cells)
        assert sum(c.count for c in job.copies) == len(expected)
        for copy in job.copies:
            assert copy.array == "x" and copy.source != job.worker
            assert all(isl.Set(f"{{ [{i}] }}").is_subset(copy.cells) for i in expected)


def test_repeated_cut_skips_a_worker_and_routes_past_it():
    result = strips(
        Schedule(smooth),
        at=smooth.i,
        group=Group("three", ("a", "b", "c")),
        cuts=(0, 3, 3, 8),
        sizes={"n": 8},
        owners={smooth.x: 0},
    )
    a, b, c = result.work
    assert b.reads["x"].is_empty() and b.writes["y"].is_empty() and not b.copies
    assert a.copies[0].source == c.worker and c.copies[0].source == a.worker


def test_split_gemm_with_replicated_inputs_and_projected_k():
    p = Schedule(matmul).split(matmul.i, 3)
    result = strips(
        p, at=matmul.i.outer, cuts=(0, 2, 3), sizes=dict(m=7, n=5, k=2), group=PAIR
    )
    first, last = result.work
    assert not first.copies and not last.copies
    assert last.reads["A"].is_equal(isl.Set("{ [6,j] : 0 <= j < 2 }"))
    assert first.reads["B"].is_equal(last.reads["B"])
    assert last.writes["C"].is_equal(isl.Set("{ [6,j] : 0 <= j < 5 }"))


@pytest.mark.parametrize(
    "cuts,owners,message",
    [
        ((0, 3), {}, "one interval"),
        ((0, True, 8), {}, "integer cuts"),
        ((0, 9, 8), {}, "ordered"),
        ((0, 3, 6), {}, "output coordinates"),
        ((0, 3, 7), {smooth.x: 0}, "without an owner"),
        ((0, 3, 8), {smooth.x: 1}, "ownership dimension"),
        ((0, 3, 8), {smooth.y: 0}, "input"),
    ],
)
def test_bad_strips_refused(cuts, owners, message):
    with pytest.raises(ValueError, match=message):
        strips(
            Schedule(smooth),
            at=smooth.i,
            group=PAIR,
            cuts=cuts,
            sizes=dict(n=8),
            owners=owners,
        )


def test_respect_assumptions():
    with pytest.raises(ValueError, match="assumption"):
        strips(
            Schedule(smooth).assume(smooth.n >= 10),
            at=smooth.i,
            group=PAIR,
            cuts=(0, 4, 8),
            sizes=dict(n=8),
        )
