"""Bounded proposal generation. Only measured, accepted schedules can breed."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import islice
from typing import TYPE_CHECKING

from .plan import Mma, Simd

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from random import Random

    from .tuning import Trial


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
    else:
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
    return replace(
        left, warps=right.warps, stage_a=right.stage_a, stage_b=right.stage_b
    )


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
        if report.get("version") != 1:
            raise ValueError("unsupported tuning report version")
        seeds = []
        for row in report["trials"]:
            if row["kind"] == "vendor":
                continue
            params = dict(row["schedule"])
            if row["kind"] == "Mma":
                if isinstance(params.get("warps"), list):
                    params["warps"] = tuple(params["warps"])
                seeds.append(Mma(**params))
            elif row["kind"] == "Simd":
                seeds.append(Simd(**params))
            else:
                raise ValueError("unknown schedule in tuning report")
        return cls(tuple(seeds), **options)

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
                if other is not trial:
                    options[_cross(s, other.schedule)] = None
            options.update(dict.fromkeys(_neighbors(s)))
        new = [s for s in options if s not in seen]
        rng.shuffle(new)
        return tuple(new[:limit])
