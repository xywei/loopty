"""Finite happens-before checks for declared memory effects.

Input order defines the required order of conflicting effects. It supplies
execution order only *within* each agent. Between agents the caller must
declare synchronization guarantees. A resource names one alias class,
including the physical owner when allocations are distinct.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import KW_ONLY, dataclass


def validate_name(value: str) -> None:
    """Validate that ``value`` is a nonempty string identifier."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("expected a nonempty name")


_name = validate_name


def _names(values: Iterable[str]) -> tuple[str, ...]:
    if isinstance(values, str):
        raise TypeError("pass a tuple of names, for example ('tile',)")
    names = tuple(values)
    for value in names:
        _name(value)
    if len(set(names)) != len(names):
        raise ValueError("duplicate names in an effect or scope")
    return names


@dataclass(frozen=True)
class Event:
    """One operation on a serial agent. Completions precede its own accesses."""

    name: str
    agent: str
    _: KW_ONLY
    reads: tuple[str, ...] = ()
    writes: tuple[str, ...] = ()
    asynchronous: bool = False
    completes: tuple[str, ...] = ()

    def __post_init__(self):
        _name(self.name)
        _name(self.agent)
        if type(self.asynchronous) is not bool:
            raise TypeError("asynchronous must be True or False")
        for field in ("reads", "writes", "completes"):
            object.__setattr__(self, field, _names(getattr(self, field)))


@dataclass(frozen=True)
class Sync:
    """An ordering edge. None covers every resource, () only control flow."""

    before: str
    after: str
    _: KW_ONLY
    participants: tuple[str, ...]
    resources: tuple[str, ...] | None = None
    endpoints: tuple[str, str] | None = None

    def __post_init__(self):
        _name(self.before)
        _name(self.after)
        object.__setattr__(self, "participants", _names(self.participants))
        if self.endpoints is not None:
            if isinstance(self.endpoints, str):
                raise TypeError("endpoints must be a pair of agents")
            a, b = self.endpoints
            _name(a)
            _name(b)
            object.__setattr__(self, "endpoints", (a, b))
        if self.resources is not None:
            object.__setattr__(self, "resources", _names(self.resources))


def barrier(
    before: Iterable[Event],
    after: Iterable[Event],
    *,
    participants: Iterable[str],
    resources: Iterable[str] | None = None,
) -> tuple[Sync, ...]:
    """One rendezvous, with one arrival and departure per named agent."""
    group = _names(participants)
    scope = None if resources is None else _names(resources)
    arrivals, departures = tuple(before), tuple(after)
    _index(arrivals + departures)
    for events in (arrivals, departures):
        if not group or sorted(e.agent for e in events) != sorted(group):
            raise ValueError("each barrier participant must arrive and depart once")
    return tuple(
        Sync(
            a.name,
            b.name,
            participants=group,
            resources=scope,
            endpoints=(a.agent, b.agent),
        )
        for a in arrivals
        for b in departures
    )


@dataclass(frozen=True)
class Witness:
    before: str
    after: str | None
    resource: str | None
    reason: str


@dataclass(frozen=True)
class Check:
    witness: Witness | None = None

    @property
    def ok(self) -> bool:
        return self.witness is None

    def require(self) -> None:
        w = self.witness
        if w is not None:
            edge = w.before if w.after is None else f"{w.before} -> {w.after}"
            where = "" if w.resource is None else f" on {w.resource}"
            raise ValueError(f"{edge}{where}: {w.reason}")


def _index(events):
    by_name = {e.name: e for e in events}
    if len(by_name) != len(events):
        raise ValueError("event names must be unique")
    return by_name


def check(
    events: Iterable[Event],
    syncs: Iterable[Sync] = (),
    *,
    reference: Iterable[Event] | None = None,
) -> Check:
    """Check a proposed execution in topological order.

    Supply the original reference when reordering events. Resource access
    sets must agree, but agent assignment, asynchronous implementation and
    effect-free handoffs can change. This checks declared ordering, not
    equivalence of event implementations, hardware realization or liveness.
    """
    events = tuple(events)
    by_name = _index(events)
    source = events if reference is None else tuple(reference)
    if reference is not None:

        def effects(sequence):
            return {
                name: (set(e.reads), set(e.writes))
                for name, e in _index(sequence).items()
                if e.reads or e.writes
            }

        if effects(source) != effects(events):
            raise ValueError("reference and candidate must declare the same effects")

    position = {e.name: i for i, e in enumerate(events)}
    incoming = {e.name: [] for e in events}
    last = {}
    done = {}
    for event in events:
        if event.agent in last:
            incoming[event.name].append((last[event.agent], None))
        last[event.agent] = event.name
        for issue in event.completes:
            if issue not in by_name or not by_name[issue].asynchronous:
                raise ValueError(f"{issue} is not an asynchronous issue")
            if issue in done:
                raise ValueError(f"{issue} has more than one completion")
            done[issue] = event.name

    for sync in syncs:
        a, b = sync.before, sync.after
        if a not in by_name or b not in by_name:
            raise ValueError(f"unknown event in {a} -> {b}")
        if position[a] >= position[b]:
            return Check(Witness(a, b, None, "synchronization runs backwards"))
        agents = by_name[a].agent, by_name[b].agent
        if sync.endpoints is not None and sync.endpoints != agents:
            return Check(Witness(a, b, None, "endpoint assignment changed"))
        if not set(agents) <= set(sync.participants):
            return Check(Witness(a, b, None, "scope excludes an endpoint agent"))
        incoming[b].append((a, sync.resources))

    def ordered(a, b, resource):
        if position[a] >= position[b]:
            return False
        pending = [b]
        seen = set()
        while pending:
            node = pending.pop()
            if node in seen:
                continue
            seen.add(node)
            for pred, scope in incoming[node]:
                if scope is not None and resource is not None and resource not in scope:
                    continue
                if pred == a:
                    return True
                if position[pred] > position[a]:
                    pending.append(pred)
        return False

    for event in events:
        if event.asynchronous:
            a = event.name
            b = done.get(a)
            if b is None:
                return Check(Witness(a, None, None, "missing completion"))
            for resource in (*event.reads, *event.writes) or (None,):
                if not ordered(a, b, resource):
                    return Check(Witness(a, b, resource, "unordered completion"))

    # Check the preceding write and all reads since it. Transitivity covers
    # older conflicts because every leg must order the same resource.
    writes = {}
    reads = {}
    for event in source:
        for resource in dict.fromkeys((*event.reads, *event.writes)):
            previous = []
            if resource in writes:
                kind = (
                    "read after write"
                    if resource in event.reads
                    else "write after write"
                )
                previous.append((writes[resource], kind))
            if resource in event.writes:
                previous.extend(
                    (r, "write after read") for r in reads.pop(resource, [])
                )
                writes[resource] = event.name
            else:
                reads.setdefault(resource, []).append(event.name)
            for issue, kind in previous:
                a = done.get(issue, issue)
                if a != event.name and not ordered(a, event.name, resource):
                    return Check(Witness(a, event.name, resource, f"unordered {kind}"))
    return Check()
