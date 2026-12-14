"""Finite rendezvous protocols over execution plans with fixed matching."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from types import MappingProxyType

from loopty.execution import ExecutionPlan


@dataclass(frozen=True)
class Progress:
    """A feasible order or a cyclic wait, including its repeated endpoint."""

    prefix: tuple[str, ...]
    cycle: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.cycle

    def require(self) -> None:
        if self.cycle:
            raise ValueError("cyclic rendezvous: " + " -> ".join(self.cycle))


def prerequisites(plan: ExecutionPlan, matches: Iterable[tuple[str, str]]):
    """Predecessors when completing a request requires both ends to be posted.

    Every asynchronous event in this model is a point-to-point request.
    Entries in matches are (send, receive) issue names. Other operations
    and explicit synchronization edges have the plan's usual semantics.
    """
    plan.check().require()
    events = {e.name: e for e in plan.events}
    partners = {}
    for send, receive in matches:
        for name, peer in ((send, receive), (receive, send)):
            if name not in events or not events[name].asynchronous:
                raise ValueError(f"expected asynchronous issue {name}")
            if name in partners:
                raise ValueError(f"request {name} matched twice")
            partners[name] = peer
        a, b = events[send], events[receive]
        if not a.reads or a.writes or not b.writes or b.reads:
            raise ValueError("pair a read-only send with a write-only receive")

    needed = {name: set() for name in events}
    last = {}
    for e in plan.events:
        if e.agent in last:
            needed[e.name].add(last[e.agent])
        last[e.agent] = e.name
        if e.asynchronous and e.name not in partners:
            raise ValueError(f"unmatched request {e.name}")
        for issue in e.completes:
            if events[issue].agent != e.agent:
                raise ValueError(f"request {issue} must complete on its own agent")
            if issue not in partners:
                raise ValueError(f"unmatched request {issue}")
            needed[e.name].update((issue, partners[issue]))
    for edge in plan.syncs:
        needed[edge.after].add(edge.before)
    return MappingProxyType({k: tuple(sorted(v)) for k, v in needed.items()})


def check_progress(plan: ExecutionPlan, matches: Iterable[tuple[str, str]]) -> Progress:
    """Check progress for finite, one-shot actions with monotone prerequisites.

    Each step removes one event. Every maximal execution finishes exactly
    when this graph has no cycle, assuming enabled operations can execute.
    This statement excludes unmodeled waits, wildcard matching and loops.
    """
    graph = TopologicalSorter(prerequisites(plan, matches))
    cycle = ()
    try:
        graph.prepare()
    except CycleError as error:
        cycle = tuple(error.args[1])
    prefix = []
    while graph.is_active():
        ready = graph.get_ready()
        prefix.extend(ready)
        graph.done(*ready)
    return Progress(tuple(prefix), cycle)
