"""A finite execution order above individual schedules and launch plans."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace

from loopty.effects import Check, Event, Sync, check


@dataclass(frozen=True)
class ExecutionPlan:
    """Named operations in submission order. Keep the source across edits."""

    events: tuple[Event, ...]
    syncs: tuple[Sync, ...] = ()
    _reference: tuple[Event, ...] | None = field(default=None, repr=False, kw_only=True)

    def __post_init__(self):
        object.__setattr__(self, "events", tuple(self.events))
        object.__setattr__(self, "syncs", tuple(self.syncs))
        object.__setattr__(self, "_reference", tuple(self.reference))

    @property
    def reference(self) -> tuple[Event, ...]:
        """Source order that defines the required conflicts."""
        return self.events if self._reference is None else self._reference

    def check(self) -> Check:
        return check(self.events, self.syncs, reference=self.reference)

    def then(
        self, other: ExecutionPlan, *, syncs: Iterable[Sync] = ()
    ) -> ExecutionPlan:
        """Concatenate fragments without implicitly fencing different agents.

        Check the assembled plan to diagnose incomplete handoffs. Event names
        must be unique across fragments. Equal resource names identify aliases.
        """
        return ExecutionPlan(
            self.events + other.events,
            self.syncs + tuple(syncs) + other.syncs,
            _reference=self.reference + other.reference,
        )

    def transform(
        self, *steps: Callable[[ExecutionPlan], ExecutionPlan]
    ) -> ExecutionPlan:
        """Check each recipe result, even when it constructs a fresh plan."""
        current = self
        for step in steps:
            candidate = step(current)
            if not isinstance(candidate, ExecutionPlan):
                raise TypeError("a plan transform must return an ExecutionPlan")
            current = replace(candidate, _reference=self.reference)
            current.check().require()
        return current

    def lower[T](self, adapter: Callable[[ExecutionPlan], T]) -> T:
        """Pass a valid plan to a backend responsible for realizing the edges."""
        self.check().require()
        return adapter(self)
