"""Target-supplied connectivity for explicitly point-to-point synchronization."""

from __future__ import annotations

from dataclasses import dataclass

from loopty.execution import ExecutionPlan
from loopty.instructions import Group


@dataclass(frozen=True)
class Topology:
    """A finite set of agents and directed communication links among them."""

    group: Group
    links: frozenset[tuple[str, str]]

    def __post_init__(self):
        members = set(self.group.members)
        links = frozenset(self.links)
        for pair in links:
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise ValueError("supply (source, destination) pairs")
            if not members.issuperset(pair):
                raise ValueError(f"link {pair} reaches outside {self.group.name}")
        object.__setattr__(self, "links", links)

    def require_direct(self, plan: ExecutionPlan) -> None:
        """Require a physical link for each cross-agent Sync in a checked plan.

        For adapters implementing one signal per edge. A target that realizes
        barriers collectively or relays signals must check its own routing.
        """
        members = set(self.group.members)
        agents = {event.name: event.agent for event in plan.events}
        if not members.issuperset(agents.values()):
            raise ValueError(f"agent outside {self.group.name}")
        for edge in plan.syncs:
            if not members.issuperset(edge.participants):
                raise ValueError(f"participants outside {self.group.name}")
            a, b = agents[edge.before], agents[edge.after]
            if a != b and (a, b) not in self.links:
                raise ValueError(f"missing direct link {a} -> {b}")
