"""Ordered reductions and broadcasts built from finite point-to-point handoffs."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from loopty.schedule.recipes._common import check_bool

if TYPE_CHECKING:
    from loopty.pipeline.instructions import Group
    from loopty.runtime.observations import ErrorBudget
    from loopty.runtime.progress import Protocol

__all__ = ["broadcast", "reduce"]


def _pairs(members, tree):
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
        from loopty.pipeline.effects import validate_name

        validate_name(self.name)
        if self.root not in self.group.members:
            raise ValueError(f"{self.root} is outside {self.group.name}")
        check_bool(self.tree, "tree and reassociate must be booleans")
        check_bool(self.reassociate, "tree and reassociate must be booleans")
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
        from loopty.pipeline.effects import Event
        from loopty.pipeline.execution import ExecutionPlan
        from loopty.runtime.progress import Protocol, handoff

        events = [
            Event(f"{self.name}/input/{a}", a, reads=(self.slot(a),))
            for a in self.inputs
        ]
        matches = []
        for i, (sender, receiver) in enumerate(self.transfers):
            name, slot = f"{self.name}/{i}", self.slot(receiver)
            merge = self.combine is not None and i < len(self.inputs) - 1
            dest = f"{name}/incoming" if merge else slot
            move = Event(
                name, sender, reads=(self.slot(sender),),
                writes=(dest,), asynchronous=True,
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

    def gather(
        self,
        arrivals: Iterable[tuple[str, Any]],
        *,
        reference: Any,
        budget: ErrorBudget,
    ) -> Any:
        """Check a finite numerical reduction at the coordinator against reference."""
        if self.combine is None:
            raise ValueError("gather requires a reduction")
        values = {}
        for member, value in arrivals:
            if member in values:
                raise ValueError(f"duplicate contribution from {member}")
            values[member] = value
        total = self.evaluate(values)[self.root]
        check = budget(total, reference)
        if not check.equal:
            raise ValueError(f"reduction exceeds error budget: {check.witness}")
        return total


def reduce(
    group: Group,
    combine: Callable,
    *,
    name: str = "reduce",
    tree: bool = False,
    reassociate: bool = False,
) -> _Collective:
    """Fold pure binary combine in group order, returning to the first worker."""
    if not callable(combine):
        raise TypeError("supply a binary operation")
    return _Collective(group, name, group.members[0], combine, tree, reassociate, False)


def broadcast(group: Group, *, root: str, name: str = "broadcast") -> _Collective:
    """Replicate one worker's value over a binary tree, without arithmetic."""
    return _Collective(group, name, root, None, True, False, True)
