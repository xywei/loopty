"""Translate concrete element offsets into resources for finite effect checks."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

from loopty.effects import Event
from loopty.stdlib.progress import Protocol, handoff
from loopty.stdlib.resources import Amount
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


@dataclass(frozen=True)
class PitchedRows:
    """Address rows of equal width with unused elements between rows.

    Both call forms accept symbolic indices for Schedule.contract and
    concrete indices for transfers. The caller supplies valid coordinates.
    """

    width: int
    padding: int = 0

    def __post_init__(self):
        if type(self.width) is not int or self.width <= 0:
            raise ValueError("expected a positive row width")
        if type(self.padding) is not int or self.padding < 0:
            raise ValueError("expected nonnegative padding")

    def __call__(self, row, column):
        return row * (self.width + self.padding) + column

    def flat(self, index):
        """Address an element given its index before padding."""
        return index + (index // self.width) * self.padding


@dataclass(frozen=True)
class Banks:
    """Service demand of one simultaneous read, measured in distinct words.

    Supply a target's word-to-bank function to override round-robin striping.
    The model assumes same-word broadcast. Split a wider instruction into its
    hardware transactions first. Stores need a separate alias check.
    """

    count: int
    word_bytes: int
    bank_of: Callable[[int], int] | None = None

    def __post_init__(self):
        if any(type(v) is not int or v <= 0 for v in (self.count, self.word_bytes)):
            raise ValueError("expected positive integer bank count and word size")
        if self.bank_of is not None and not callable(self.bank_of):
            raise TypeError("expected a word-to-bank function")

    def reads(self, offsets: Iterable[int], *, element_bytes: int) -> tuple[int, ...]:
        """Count words per bank for element offsets in a word-aligned allocation."""
        if type(element_bytes) is not int or element_bytes <= 0:
            raise ValueError("expected positive integer element size")
        words = set()
        for index in offsets:
            if type(index) is not int or index < 0:
                raise ValueError("expected nonnegative element offsets")
            start = index * element_bytes
            end = start + element_bytes - 1
            words.update(range(start // self.word_bytes, end // self.word_bytes + 1))
        demand = [0] * self.count
        for word in words:
            bank = word % self.count if self.bank_of is None else self.bank_of(word)
            if type(bank) is not int or not 0 <= bank < self.count:
                raise ValueError(f"invalid bank {bank!r} for word {word}")
            demand[bank] += 1
        return tuple(demand)


def route(name: str, *stops: tuple[str, str]) -> Protocol:
    """Relay one payload through (agent, allocation) pairs in order.

    Use an asynchronous copy within an agent and paired posts between
    agents. The destination of each hop supplies the next hop. Distinct
    physical buffers must have distinct allocation names. Backends own
    the actual data movement and must support the indicated transfers.
    """
    if not isinstance(name, str) or not name.strip() or len(stops) < 2:
        raise ValueError("supply a route name and at least two stops")
    if any(not isinstance(stop, tuple) or len(stop) != 2 for stop in stops):
        raise ValueError("supply (agent, allocation) pairs")
    result = None
    for i, ((sender, src), (receiver, dest)) in enumerate(zip(stops, stops[1:])):
        move = Event(
            f"{name}/{i}", sender, reads=(src,), writes=(dest,), asynchronous=True
        )
        part = handoff(move, receiver=None if sender == receiver else receiver)
        result = part if result is None else result.then(part)
    result.check().require()
    return result


def peak_storage(
    protocol: Protocol, allocations: Mapping[str, Amount], *, retain: Iterable[str] = ()
) -> tuple[Amount, ...]:
    """Bound storage by physical resource for every allowed event order.

    Describe each accessed allocation once in integer units. Assume allocation
    on first write, or at entry if first read. Reclaim after last use
    including asynchronous completion unless explicitly retained. Shared
    buffers count throughout. Sum independent agents' peaks conservatively.
    """
    protocol.check().require()
    if isinstance(retain, str) or not (keep := set(retain)) <= allocations.keys():
        raise ValueError("retain must name known allocations")
    events = protocol.plan.events
    releases = protocol.completions()
    positions = {e.name: i for i, e in enumerate(events)}
    uses = {}
    for i, event in enumerate(events):
        end = positions[releases[event.name]] if event.asynchronous else i
        for key in set(event.reads + event.writes):
            if key not in allocations:
                raise ValueError(f"missing allocation {key}")
            start, last, agents = uses.get(
                key, (0 if key in event.reads else i, i, set())
            )
            agents.update((event.agent, events[end].agent))
            uses[key] = start, max(end, last), agents
    if uses.keys() != allocations.keys():
        raise ValueError("unused allocation")

    # One agent has a fixed event order. Charge both buffers while a
    # copy is in flight, including its issue and completion events.
    changes = {}
    for key, amount in allocations.items():
        if type(amount.value) is not int:
            raise ValueError("use integer storage quantities, such as bytes")
        start, last, agents = uses[key]
        if len(agents) > 1:
            start, last = 0, len(events)
        if key in keep:
            last = len(events)
        agent = next(iter(agents)) if len(agents) == 1 else None
        pool = changes.setdefault(amount.resource, {}).setdefault(agent, {})
        pool[start] = pool.get(start, 0) + amount.value
        pool[last + 1] = pool.get(last + 1, 0) - amount.value

    def peak(pool):
        current = highest = 0
        for i in sorted(pool):
            current += pool[i]
            highest = max(highest, current)
        return highest

    return tuple(
        Amount(resource, sum(map(peak, agents.values())), "protocol storage bound")
        for resource, agents in changes.items()
    )
