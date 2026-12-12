"""Exercise async search and portable schedule replay without a GPU."""

import json
from dataclasses import replace
from random import Random

import pytest

from loopty.loopy_ext import Evolution, Gemm, Mma, tuning
from loopty.loopy_ext.plan import AsyncCopy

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
    assert (0, 0) in {copy.padding for copy in copies}
    assert _children(parent, limit=2) == children[:2]
    problem = Gemm(128, 64, 16, allow_mma=True)
    for child in children:
        if child.movement is not None:
            assert problem.build(child).checks


@pytest.mark.parametrize(
    "other",
    [
        Mma(sm=80),
        replace(DIRECT, instruction="m8n8k4"),
        replace(DIRECT, tiles_m=2),
        replace(DIRECT, tiles_n=2),
        replace(DIRECT, warps=(4, 1)),
    ],
)
def test_async_crossover_respects_geometry_and_staging(other):
    assert all(s.movement is None for s in _children(other))
    for child in _children(STAGED.copy_async(), other):
        if child.movement is not None:
            assert replace(child, movement=None) == STAGED


def test_async_parents_cross_padding_and_pipeline():
    first = replace(STAGED, movement=AsyncCopy(stages=1, padding=(4, 8)))
    second = replace(STAGED, movement=AsyncCopy(stages=3, padding=(2, 0)))
    crossed = replace(STAGED, movement=AsyncCopy(stages=3, padding=(4, 0)))
    assert crossed not in _children(first)
    assert crossed not in _children(second)
    assert crossed in _children(first, second)
