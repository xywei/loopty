"""Estimate elapsed time on an explicit protocol and fixed resource orders."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from graphlib import TopologicalSorter
from math import isfinite
from types import MappingProxyType

from loopty.stdlib.progress import Protocol


@dataclass(frozen=True)
class CriticalPath:
    seconds: float
    path: tuple[str, ...]
    starts: Mapping[str, float]
    ends: Mapping[str, float]


def critical_path(
    protocol: Protocol,
    durations: Mapping[str, float],
    *,
    serialize: Iterable[Iterable[str]] = (),
) -> CriticalPath:
    """Evaluate a fixed schedule. Unpriced events take zero seconds.

    Charge asynchronous service to the local issue or matched send.
    Service starts once both endpoints have posted. It gates both
    completions without blocking subsequent posts. The receive post
    itself costs zero. Other durations belong to synchronous events.

    Each sequence in serialize orders exclusive uses of a resource, e.g.
    the send names sharing an uplink. This does not assume a fair split
    of bandwidth or search for an optimal order. Cyclic orders fail.
    """
    if protocol.pools:
        raise ValueError("timing requires fixed orders instead of dynamic credits")
    deps = {k: set(v) for k, v in protocol.dependencies().items()}
    if not durations.keys() <= deps.keys():
        raise ValueError("unknown event in durations")
    if any(
        type(t) not in (int, float) or not isfinite(t) or t < 0
        for t in durations.values()
    ):
        raise ValueError("expected nonnegative finite durations")
    if any(durations.get(b, 0) for _, b in protocol.matches):
        raise ValueError("charge matched transfers to the send")

    # Turn each asynchronous service into a node distinct from its post.
    # Use internal tuple keys so no user event can shadow one.
    release = protocol.completions()
    services = {}
    for name in protocol.local:
        services[name] = (name,)
    for a, b in protocol.matches:
        services[a] = (a, b)
    for name, posts in services.items():
        deps[posts] = set(posts)
        for post in posts:
            deps[release[post]].add(posts)
    for order in serialize:
        if isinstance(order, str):
            raise ValueError("supply a sequence of event names for each resource")
        previous = None
        for name in order:
            if name not in deps or not isinstance(name, str):
                raise ValueError("unknown event in resource order")
            key = services.get(name, name)
            if previous is not None:
                deps[key].add(previous)
            previous = key

    # Collapse a post into its service for the public report. All
    # prerequisites still distinguish posting from service completion.
    starts, ends, parent = {}, {}, {}
    for key in TopologicalSorter(deps).static_order():
        pred = max(deps[key], key=lambda k: (ends[k], str(k)), default=None)
        parent[key] = pred
        start = ends[pred] if pred is not None else 0.0
        name = key[0] if isinstance(key, tuple) else key
        cost = 0 if key in services else durations.get(name, 0)
        ends[key] = start + cost
        if key not in services:
            starts[name] = start
    terminal = max(ends, key=lambda k: (ends[k], str(k)), default=None)
    path = []
    while terminal is not None:
        if terminal not in services:
            path.append(terminal[0] if isinstance(terminal, tuple) else terminal)
        terminal = parent[terminal]
    finish = {name: ends[services.get(name, name)] for name in starts}
    return CriticalPath(
        max(finish.values(), default=0.0),
        tuple(reversed(path)),
        MappingProxyType(starts),
        MappingProxyType(finish),
    )
