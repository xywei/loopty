"""Translate concrete element offsets into resources for finite effect checks."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from loopty.effects import Event
from loopty.transfers import Space, Transfer


@dataclass(frozen=True)
class View:
    """A pool's origin in a named allocation, in elements of one type.

    Include the physical owner in the allocation name for replicated memory.
    Two views alias where their allocation names and absolute offsets agree.
    """

    allocation: str
    base: int = 0

    def __post_init__(self):
        if not isinstance(self.allocation, str) or not self.allocation.strip():
            raise ValueError("supply a nonempty allocation name")
        if type(self.base) is not int or self.base < 0:
            raise ValueError("base must be a nonnegative element offset")

    def resources(self, offsets: Iterable[int]) -> tuple[str, ...]:
        """Name the distinct physical elements touched, independent of lane order."""
        indices = set()
        for offset in offsets:
            if type(offset) is not int or offset < 0:
                raise ValueError("expected nonnegative integer offsets")
            indices.add(self.base + offset)
        return tuple(f"{self.allocation}[{i}]" for i in sorted(indices))


def transfer_event(
    name: str,
    agent: str,
    move: Transfer,
    *,
    bindings: Mapping[Space, View],
    asynchronous: bool = False,
) -> Event:
    """Derive reads and writes from one edge produced by transfers()."""

    def resolve(pool, offsets):
        if not isinstance(pool, Space) or pool not in bindings:
            raise ValueError(f"missing physical view for {pool!r}")
        if len(offsets) != len(move.cells) or any(
            type(i) is not int or not 0 <= i < pool.capacity for i in offsets
        ):
            raise ValueError(f"invalid offsets for {pool.name}")
        names = bindings[pool].resources(offsets)
        if len(names) != len(offsets):
            raise ValueError(f"overlapping live cells in {pool.name}")
        return names

    if not move.cells or move.destination.source is not move.source:
        raise ValueError("expected a nonempty storage transfer edge")
    reads = resolve(move.source.memory, move.reads)
    writes = resolve(move.destination.memory, move.writes)
    if not set(reads).isdisjoint(writes):
        raise ValueError("physical views overlap within one transfer")
    return Event(name, agent, reads=reads, writes=writes, asynchronous=asynchronous)
