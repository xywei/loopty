"""Finite transfer plans for external target adapters.

Addresses and capacities count elements of one value. Callers supply one
simultaneously live tile, physical layouts and an instruction emitter.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from loopty.storage import Stage, StoragePlan


@dataclass(frozen=True)
class Space:
    """A named pool with one allocation per instance of the given scope."""

    name: str
    scope: str
    capacity: int

    def __post_init__(self):
        if any(
            not isinstance(s, str) or not s.strip() for s in (self.name, self.scope)
        ):
            raise ValueError("a space needs a name and an ownership scope")
        if type(self.capacity) is not int or self.capacity <= 0:
            raise ValueError("capacity must be a positive integer in elements")


@dataclass(frozen=True)
class Transfer:
    source: Stage
    destination: Stage
    cells: tuple[tuple[int, ...], ...]
    reads: tuple[int, ...]
    writes: tuple[int, ...]


def transfers(
    plan: StoragePlan,
    cells: Iterable[tuple[int, ...]],
    *,
    layouts: Mapping[Stage, Callable[..., int]],
) -> tuple[Transfer, ...]:
    """Resolve explicit edges and check one concrete tile before emitting code.

    A stage's placement maps a logical cell to a slot. Its layout maps that
    slot to a physical element offset within the named pool. All supplied
    cells and stages are treated as live together, in one owner per pool.
    """
    from pymbolic import evaluate

    stages = plan.stages
    if len(stages) < 2 or any(s.source is None for s in stages[1:]):
        raise ValueError("expected one source and explicit transfers from it")
    if set(stages) != set(layouts):
        raise ValueError("supply one layout for each stage of this plan")
    rank = plan.rank
    tile = tuple(cells)
    if not tile or any(
        not isinstance(c, tuple)
        or len(c) != rank
        or any(type(i) is not int or i < 0 for i in c)
        for c in tile
    ):
        raise ValueError(f"supply a nonempty tile of rank {rank} index tuples")
    pools: dict[str, Space] = {}
    used: dict[tuple[str, int], str] = {}
    offsets = {}
    moves = []
    for stage in stages:
        pool = stage.memory
        if not isinstance(pool, Space):
            raise ValueError(f"give {stage.name} an explicit Space")
        if pools.setdefault(pool.name, pool) != pool:
            raise ValueError(f"inconsistent definitions for space {pool.name}")
        addresses = []
        for cell in tile:
            slot = (
                cell
                if stage.placement is None
                else tuple(evaluate(expr) for expr in stage.placement.at(cell))
            )
            offset = layouts[stage](*slot)
            if type(offset) is not int or not 0 <= offset < pool.capacity:
                raise ValueError(f"{stage.name}{cell} outside {pool.name} at {offset}")
            key = (pool.name, offset)
            if key in used:
                raise ValueError(
                    f"{stage.name}{cell} overlaps {used[key]} at {pool.name}[{offset}]"
                )
            used[key] = f"{stage.name}{cell}"
            addresses.append(offset)
        offsets[stage] = tuple(addresses)
        if stage.source is not None:
            moves.append(
                Transfer(
                    stage.source, stage, tile, offsets[stage.source], offsets[stage]
                )
            )
    return tuple(moves)
