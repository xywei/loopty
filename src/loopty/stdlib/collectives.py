"""Ordered reductions and broadcasts built from finite point-to-point handoffs."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

from loopty.effects import Event, _name
from loopty.execution import ExecutionPlan
from loopty.instructions import Group
from loopty.stdlib.progress import Protocol, handoff

__all__ = ["broadcast", "reduce"]


def _pairs(members, tree):
    # An active owner holds one contiguous interval of the original order.
    # Append the right interval to the left. Carry an unpaired last owner
    # unchanged, so that no identity or commutativity law is needed.
    if not tree:
        for right in members[1:]:
            yield right, members[0]
        return
    while len(members) > 1:
        yield from zip(members[1::2], members[::2], strict=False)
        members = members[::2]


@dataclass(frozen=True)
class _Collective:
    group: Group
    name: str
    root: str
    combine: Callable | None
    tree: bool
    reassociate: bool
    distribute: bool

    def __post_init__(self):
        _name(self.name)
        if self.root not in self.group.members:
            raise ValueError(f"{self.root} is outside {self.group.name}")
        if type(self.tree) is not bool or type(self.reassociate) is not bool:
            raise TypeError("tree and reassociate must be booleans")
        if self.combine is not None:
            if self.root != self.group.members[0]:
                raise ValueError("the first member owns the reduction")
            if self.tree and not self.reassociate:
                raise ValueError("a tree needs permission to reassociate the reduction")

    def slot(self, member: str) -> str:
        """The worker's local value before and after the operation."""
        if member not in self.group.members:
            raise ValueError(f"{member} is outside {self.group.name}")
        return f"{self.name}/slot/{member}"

    @property
    def inputs(self) -> tuple[str, ...]:
        return self.group.members if self.combine is not None else (self.root,)

    @property
    def outputs(self) -> tuple[str, ...]:
        return self.group.members if self.distribute else (self.root,)

    def broadcast(self) -> _Collective:
        """Send the reduction result back along the reversed edges."""
        return replace(self, distribute=True)

    @property
    def transfers(self) -> tuple[tuple[str, str], ...]:
        """Sender and receiver for every value, in one legal order."""
        members = (self.root, *(m for m in self.group.members if m != self.root))
        pairs = tuple(_pairs(members, self.tree))
        forward = pairs if self.combine is not None else ()
        back = tuple((b, a) for a, b in reversed(pairs)) if self.distribute else ()
        return forward + back

    @property
    def protocol(self) -> Protocol:
        """Borrow a source until send completion. Merge only after receipt."""
        start = tuple(
            Event(f"{self.name}/input/{a}", a, reads=(self.slot(a),))
            for a in self.inputs
        )
        events, matches = list(start), []
        for i, (sender, receiver) in enumerate(self.transfers):
            name = f"{self.name}/{i}"
            slot = self.slot(receiver)
            merge = self.combine is not None and i < len(self.inputs) - 1
            dest = f"{name}/incoming" if merge else slot
            move = Event(
                name,
                sender,
                reads=(self.slot(sender),),
                writes=(dest,),
                asynchronous=True,
            )
            pair = handoff(move, receiver=receiver)
            events.extend(pair.plan.events)
            matches.extend(pair.matches)
            if merge:
                events.append(
                    Event(f"{name}/merge", receiver, reads=(slot, dest), writes=(slot,))
                )
        return Protocol(ExecutionPlan(tuple(events)), tuple(matches))

    def evaluate(self, values: Mapping[str, Any]) -> dict[str, Any]:
        """Simulate pure operations on immutable values, keyed by input member."""
        if set(values) != set(self.inputs):
            raise ValueError(f"expected exactly one input from each of {self.inputs}")
        self.protocol.check().require()
        slots = dict(values)
        for i, (sender, receiver) in enumerate(self.transfers):
            value = slots[sender]
            if self.combine is not None and i < len(self.inputs) - 1:
                value = self.combine(slots[receiver], value)
            slots[receiver] = value
        return {m: slots[m] for m in self.outputs}


def reduce(
    group: Group,
    combine: Callable,
    *,
    name: str = "reduce",
    tree: bool = False,
    reassociate: bool = False,
) -> _Collective:
    """Fold pure binary combine in group order, returning to the first worker.

    The default is a left fold. A tree changes parentheses while retaining
    operand order. Set reassociate=True only if the caller permits that change,
    for instance by an associative law or an explicit tolerance for rounding.
    This permission is a premise, never a proof about an arbitrary callable.
    Give distinct collectives distinct names when composing their protocols.
    """
    if not callable(combine):
        raise TypeError("supply a binary operation")
    return _Collective(group, name, group.members[0], combine, tree, reassociate, False)


def broadcast(group: Group, *, root: str, name: str = "broadcast") -> _Collective:
    """Replicate one worker's value over a binary tree, without arithmetic."""
    return _Collective(group, name, root, None, True, False, True)
