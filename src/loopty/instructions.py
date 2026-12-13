"""Finite participant groups and target-supplied instruction effects."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Concatenate

from loopty.effects import _name, _names
from loopty.execution import ExecutionPlan


@dataclass(frozen=True)
class Group:
    """An ordered set of agents. Several groups can share an agent."""

    name: str
    members: tuple[str, ...]

    def __post_init__(self):
        _name(self.name)
        object.__setattr__(self, "members", _names(self.members))
        if not self.members:
            raise ValueError("a group needs at least one agent")

    def subgroup(self, name: str, members: Iterable[str]) -> Group:
        """Select agents by identity, in the requested order."""
        child = Group(name, _names(members))
        if not set(child.members).issubset(self.members):
            raise ValueError(f"{name} contains agents outside {self.name}")
        return child


@dataclass(frozen=True)
class Instruction[**P]:
    """Expand adapter-defined operands into a scoped execution plan fragment.

    A collective must include an event on each member. Check ordering on
    the assembled plan, since completion may belong to another fragment.
    """

    name: str
    effects: Callable[Concatenate[Group, P], ExecutionPlan]
    collective: bool = field(default=False, kw_only=True)

    def __post_init__(self):
        _name(self.name)
        if not callable(self.effects) or type(self.collective) is not bool:
            raise TypeError(
                "expected a callable effect builder and a boolean collective flag"
            )

    def __call__(
        self, group: Group, /, *args: P.args, **kwargs: P.kwargs
    ) -> ExecutionPlan:
        plan = self.effects(group, *args, **kwargs)
        if not isinstance(plan, ExecutionPlan):
            raise TypeError(f"{self.name} must describe an ExecutionPlan")
        members = set(group.members)
        active = {event.agent for event in plan.events}
        if not active <= members or any(
            not members.issuperset(edge.participants) for edge in plan.syncs
        ):
            raise ValueError(f"{self.name} reaches outside {group.name}")
        if self.collective and active != members:
            raise ValueError(f"{self.name} is missing participants in {group.name}")
        return plan
