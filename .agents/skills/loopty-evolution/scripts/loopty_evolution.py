"""Optional caller-owned search policy for Loopty kernel experiments.

Put the skill's scripts directory on PYTHONPATH and import Evolution.
Edit the mutations here or supply a custom propose(parents, rng) function.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from itertools import islice
from random import Random

from benchmarks.kernels import Gemm, Mma, Simd
from benchmarks.kernels.tuning import (
    Selection,
    Trial,
    measurement_session,
    schedules_from_report,
)


def _neighbors(s):
    if isinstance(s, Simd):
        for rows in (2, 4, 6, 8):
            yield replace(s, rows=rows)
        for vectors in (1, 2, 4):
            yield replace(s, pack=True, vectors=vectors)
        for depth in (64, 256, 1024, 2048, None):
            yield s.packed(block_k=depth)
        for width in (2, 4, 8):
            yield replace(s, width=width)
        if s.vectors == 1:
            yield replace(s, pack=False, block_k=None)
    elif s.movement is not None:
        for grid in ((1, 4), (2, 2), (4, 1)):
            if grid != s.grid:
                yield replace(s, warps=grid)
        for m in (2, 4):
            for n in (2, 4):
                yield replace(s, tiles_m=m, tiles_n=n)
        yield replace(s, movement=None, split_before=None, group_rows=1)
        yield replace(
            s,
            movement=None,
            split_before=None,
            group_rows=1,
            stage_a=False,
            stage_b=False,
        )
        for rows in (1, 2, 4, 8):
            yield s.group_blocks(rows=rows)
        for stages in (1, 2, 3):
            yield s.pipeline(stages=stages)
            yield s.pipeline(stages=stages, unroll=stages)
        for factor in (1, 2, 3, 4, 6, 8):
            yield s.pipeline(stages=s.movement.stages, unroll=factor)
        for depth in (8, 16):
            yield replace(s, movement=replace(s.movement, depth=depth))
        # Keep plain layouts as controls for each swizzled variant.
        for padding, swizzle in (
            ((0, 0), ()),
            ((2, 0), ()),
            ((0, 8), ()),
            ((2, 8), ()),
            ((0, 4), ()),
            ((2, 4), ()),
            ((4, 4), ()),
            ((0, 4), ("A",)),
            ((0, 0), ("B",)),
            ((0, 0), ("A", "B")),
        ):
            movement = replace(s.movement, padding=padding, swizzle=swizzle)
            yield replace(s, movement=movement)
    else:
        if s.supports_async:
            yield s.stage("A", "B").copy_async()
        if s.sm >= 90:
            yield replace(
                s, instruction="m16n8k8" if s.instruction == "m8n8k4" else "m8n8k4"
            )
        for grid in ((1, 1), (1, 2), (1, 4), (2, 2), (4, 1), (2, 4), (4, 2)):
            yield replace(s, warps=grid)
        for size in (1, 2, 4):
            yield replace(s, tiles_m=size)
            yield replace(s, tiles_n=size)
        for a, b in ((True, True), (False, True), (True, False), (False, False)):
            yield replace(s, stage_a=a, stage_b=b)


def _cross(left, right):
    if isinstance(left, Simd):
        return replace(
            left, pack=right.pack, block_k=right.block_k, vectors=right.vectors
        )
    if left.movement is not None and right.movement is not None:
        movement = replace(
            left.movement,
            stages=right.movement.stages,
            unroll=right.movement.unroll,
            padding=(left.movement.padding[0], right.movement.padding[1]),
            swizzle=tuple(
                operand
                for operand, parent in (("A", left), ("B", right))
                if operand in parent.movement.swizzle
            ),
        )
        return replace(left, movement=movement, group_rows=right.group_rows)
    # Transfer the warp grid and staging together. A different instruction
    # or register tile may require falling back to synchronous staging.
    child = replace(
        left,
        warps=right.warps,
        stage_a=right.stage_a,
        stage_b=right.stage_b,
        movement=None,
        group_rows=1,
        split_before=None,
    )
    if right.movement is not None and child.supports_async:
        return replace(child, movement=right.movement, group_rows=right.group_rows)
    return child


@dataclass(frozen=True)
class Evolution:
    """Start with proposals, then sample mutations and crossovers of fast trials.

    An optional propose(parents, rng) supplies the next batch instead.
    Parents are Trial records ordered by measured time. The same checks
    apply to every proposal, including user-supplied strategies.
    """

    initial: Iterable[Simd | Mma]
    population: int = 4
    parents: int = 2
    propose: Callable[[tuple[Trial, ...], Random], Iterable[Simd | Mma]] | None = None

    def __post_init__(self):
        if any(type(x) is not int or x < 1 for x in (self.population, self.parents)):
            raise ValueError("population and parents must be positive integers")

    @classmethod
    def from_report(cls, report: dict, **options) -> Evolution:
        """Seed a fresh search from prior winners. Timings are never reused."""
        return cls(schedules_from_report(report), **options)

    def run(
        self, problem: Gemm, a, b, *, reference, budget=8, seed=0, **options
    ) -> Selection:
        """Measure a bounded search on fixed arrays and one numerical contract.

        Pass the same timing, backend and tolerance options as Gemm.tune.
        The budget counts submitted recipes, including rejected proposals.
        Every batch remeasures the retained bindings in shuffled order.
        """
        if type(budget) is not int or budget < 1:
            raise ValueError("budget must be a positive integer")
        measure = measurement_session(
            problem, a, b, reference=reference, seed=seed, **options
        )
        rng = Random(seed)
        initial = iter(self.initial)
        seen = []
        remaining = budget
        candidates = tuple(islice(initial, min(remaining, self.population)))
        while True:
            selection = measure(candidates)
            seen.extend(candidates)
            remaining -= len(candidates)
            if not remaining:
                return selection
            limit = min(remaining, self.population)
            if any(isinstance(t.schedule, (Simd, Mma)) for t in selection.trials):
                candidates = self.children(selection.trials, seen, rng, limit)
            else:
                candidates = tuple(islice(initial, limit))
            if not candidates:
                return selection

    def children(self, trials, seen, rng, limit):
        parents = tuple(t for t in trials if isinstance(t.schedule, (Simd, Mma)))[
            : self.parents
        ]
        if not parents:
            return ()
        if self.propose is not None:
            return tuple(islice(self.propose(parents, rng), limit))
        options = {}
        for trial in parents:
            s = trial.schedule
            for other in parents:
                if other is not trial and type(s) is type(other.schedule):
                    options[_cross(s, other.schedule)] = None
            options.update(dict.fromkeys(_neighbors(s)))
        new = [s for s in options if s not in seen]
        rng.shuffle(new)
        # If the grid cannot fill one resident wave, spend one proposal on
        # the smallest compatible tile. Measurement still decides the winner.
        for trial in parents:
            s = trial.schedule
            if (
                isinstance(s, Mma)
                and s.movement is not None
                and trial.resources
                and trial.resources[0].grid_waves < 1
            ):
                smaller = replace(s, tiles_m=2, tiles_n=2)
                if smaller in new:
                    new.remove(smaller)
                    new.insert(0, smaller)
                    break
        return tuple(new[:limit])
