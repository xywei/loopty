"""Estimate elapsed time on an explicit protocol and fixed resource orders."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from graphlib import TopologicalSorter
from types import MappingProxyType

from loopty.runtime._common import check_real
from loopty.runtime.progress import Protocol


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
    """Evaluate a fixed schedule. Unpriced events take zero seconds."""
    if protocol.pools:
        raise ValueError("timing requires fixed orders instead of dynamic credits")
    deps = {k: set(v) for k, v in protocol.dependencies().items()}
    if not durations.keys() <= deps.keys():
        raise ValueError("unknown event in durations")
    for t in durations.values():
        check_real(t, "expected nonnegative finite durations")
    if any(durations.get(b, 0) for _, b in protocol.matches):
        raise ValueError("charge matched transfers to the send")

    release = protocol.completions()
    services = {
        **{name: (name,) for name in protocol.local},
        **{a: (a, b) for a, b in protocol.matches},
    }
    for posts in services.values():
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

    starts, ends, parent = {}, {}, {}
    for key in TopologicalSorter(deps).static_order():
        pred = max(deps[key], key=lambda k: (ends[k], str(k)), default=None)
        parent[key] = pred
        start = ends[pred] if pred is not None else 0.0
        name = key[0] if isinstance(key, tuple) else key
        ends[key] = start + (0 if key in services else durations.get(name, 0))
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
