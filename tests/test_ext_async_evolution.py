"""Exercise async search and portable schedule replay without a GPU."""

import json
from dataclasses import replace
from random import Random

import pytest
from benchmarks.kernels import Gemm, Mma, tuning
from benchmarks.kernels.plan import AsyncCopy

from evolution_driver import Evolution

DIRECT = Mma(sm=90, warps=(2, 2), tiles_m=4, tiles_n=4, instruction="m16n8k8")
STAGED = DIRECT.stage("A", "B")


def _trial(schedule):
    return tuning.Trial(schedule, 2.0, (1.0,), 0.0, ())


def _children(*parents, limit=100):
    policy = Evolution(parents)
    trials = tuple(map(_trial, parents))
    return policy.children(trials, parents, Random(12), limit)


def test_async_report_rebuilds_hashable_recipes_and_reads_legacy_reports():
    schedule = replace(STAGED, movement=AsyncCopy(stages=3, depth=16, padding=(4, 2)))
    selection = tuning.Selection((_trial(schedule), _trial(DIRECT)), (), None)
    report = json.loads(json.dumps(selection.to_json()))
    report["trials"][0]["schedule"]["movement"].pop("swizzle")
    report["trials"][1]["schedule"].pop("movement")
    seeds = Evolution.from_report(report).initial
    assert seeds == (schedule, DIRECT)
    assert set(seeds) == {schedule, DIRECT}
    with pytest.raises(ValueError, match="allow_mma"):
        Gemm(128, 64, 16).build(seeds[0])
    assert Gemm(128, 64, 16, allow_mma=True).build(seeds[0]).checks
    assert report["trials"][0]["schedule"]["movement"]["padding"] == [4, 2]
    report["trials"][0]["schedule"]["movement"] = "async"
    with pytest.raises(ValueError, match="recipe"):
        Evolution.from_report(report)


def test_async_neighbors_include_direct_and_synchronous_comparisons():
    parent = STAGED.copy_async()
    assert parent in _children(DIRECT)
    assert parent in _children(STAGED)
    children = _children(parent)
    assert DIRECT in children and STAGED in children
    assert parent not in children
    assert len(children) == len(set(children))
    copies = {c.movement for c in children if c.movement is not None}
    assert parent.movement == AsyncCopy()
    assert {copy.stages for copy in copies} == {1, 2, 3}
    assert {copy.depth for copy in copies} == {8, 16}
    assert all(copy.bytes == 16 for copy in copies)
    assert {
        ((0, 4), ("A",)),
        ((0, 0), ("B",)),
        ((0, 0), ("A", "B")),
        ((0, 0), ()),
        ((2, 4), ()),
        ((4, 4), ()),
    } <= {(copy.padding, copy.swizzle) for copy in copies}
    assert _children(parent, limit=2) == children[:2]
    problem = Gemm(256, 128, 16, allow_mma=True)
    for child in children:
        if child.movement is not None:
            assert problem.build(child).checks


@pytest.mark.parametrize(
    "other",
    [
        Mma(sm=80),
        replace(DIRECT, instruction="m8n8k4"),
        replace(DIRECT, tiles_m=1),
        replace(DIRECT, tiles_n=1),
        replace(DIRECT, warps=(4, 2)),
    ],
)
def test_async_crossover_respects_geometry_and_staging(other):
    assert all(s.movement is None for s in _children(other))
    for child in _children(STAGED.copy_async(), other):
        if child.movement is not None:
            assert child.grid in ((1, 4), (2, 2), (4, 1))
            assert child.group_rows in (1, 2, 4, 8)
            assert child.tiles_m in (2, 4) and child.tiles_n in (2, 4)
            assert (
                replace(
                    child,
                    tiles_m=4,
                    tiles_n=4,
                    warps=(2, 2),
                    movement=None,
                    group_rows=1,
                )
                == STAGED
            )


def test_async_parents_cross_padding_and_pipeline():
    first = replace(STAGED, movement=AsyncCopy(stages=1, padding=(4, 8)))
    second = replace(STAGED, movement=AsyncCopy(stages=3, padding=(2, 0)))
    crossed = replace(STAGED, movement=AsyncCopy(stages=3, padding=(4, 0)))
    assert crossed not in _children(first)
    assert crossed not in _children(second)
    assert crossed in _children(first, second)


def test_swizzled_report_replay_preserves_custom_policy():
    schedule = replace(STAGED, movement=AsyncCopy(padding=(0, 4), swizzle=("A",)))
    selection = tuning.Selection((_trial(schedule),), (), None)
    report = json.loads(json.dumps(selection.to_json()))

    def propose(parents, rng):
        assert parents[0].schedule == schedule
        yield parents[0].schedule.pipeline(stages=3)
        raise AssertionError("exceeded the budget")

    policy = Evolution.from_report(report, propose=propose)
    assert set(policy.initial) == {schedule}
    assert report["trials"][0]["schedule"]["movement"]["swizzle"] == ["A"]
    trials = tuple(map(_trial, policy.initial))
    assert policy.children(trials, policy.initial, Random(1), 1) == (
        schedule.pipeline(stages=3),
    )


def test_async_crossover_keeps_each_operands_padding_and_swizzle_together():
    first = replace(
        STAGED, movement=AsyncCopy(stages=1, padding=(4, 6), swizzle=("A",))
    )
    second = replace(
        STAGED, movement=AsyncCopy(stages=3, padding=(6, 4), swizzle=("B",))
    )
    combined = replace(
        STAGED, movement=AsyncCopy(stages=3, padding=(4, 4), swizzle=("A", "B"))
    )
    plain = replace(STAGED, movement=AsyncCopy(stages=1, padding=(6, 6)))
    children = _children(first, second)
    assert combined in children
    assert plain in children
    assert Gemm(128, 64, 16, allow_mma=True).build(combined).checks


def test_async_geometry_search_and_launch():
    p = Gemm(256, 128, 16, allow_mma=True)
    children = _children(STAGED.copy_async())
    assert {(c.tiles_m, c.tiles_n) for c in children if c.movement} == {
        (2, 2),
        (2, 4),
        (4, 2),
        (4, 4),
    }
    for m in (2, 4):
        for n in (2, 4):
            s = replace(STAGED, tiles_m=m, tiles_n=n).copy_async(padding=(0, 0))
            k = p.build(s)
            assert k.launch == (256 // (32 * m) * (128 // (16 * n)), 128)
            assert k.shared_bytes == 2 * 8 * 8 * (32 * m + 16 * n)
            assert f"{32 * m} × {16 * n} block tile" in k.explain()


def test_panel_unroll_is_a_replayable_hint():
    p = Gemm(256, 128, 40, allow_mma=True)
    s = STAGED.copy_async(padding=(0, 0), swizzle=("A", "B")).pipeline(stages=3)
    baseline = p.build(s)
    choices = _children(s)
    for factor in (1, 2, 3, 4, 6, 8):
        candidate = s.pipeline(stages=3, unroll=factor)
        assert candidate == s or candidate in choices
        k = p.build(candidate)
        assert k.launch == baseline.launch and k.shared_bytes == baseline.shared_bytes
        assert k.source() == baseline.source().replace(
            "#pragma unroll 1", f"#pragma unroll {factor}"
        )
        assert candidate.pipeline(stages=2).movement.unroll == factor
        report = tuning.Selection((_trial(candidate),), (), None).to_json()
        assert Evolution.from_report(json.loads(json.dumps(report))).initial == (
            candidate,
        )
        report["trials"][0]["schedule"]["movement"].pop("unroll")
        assert Evolution.from_report(report).initial == (s,)
    assert s.pipeline(stages=3, unroll=3) in _children(
        STAGED.copy_async(padding=(0, 0), swizzle=("A", "B"))
    )
    for bad in (0, True, 2.0, -1, 9, "2"):
        with pytest.raises(ValueError, match="unroll"):
            p.build(s.pipeline(stages=3, unroll=bad))
