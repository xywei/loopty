"""Check finite plan edits, compare both orders and reuse local checks."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import KW_ONLY, dataclass

from loopty.effects import Event, Sync
from loopty.execution import ExecutionPlan

type Edit = Callable[[ExecutionPlan], ExecutionPlan]
type Snapshot = tuple[Event | Sync | str, ...]


@dataclass(frozen=True)
class Condition:
    """A pure predicate whose only input is the selected immutable data."""

    name: str
    observe: Callable[[ExecutionPlan], Snapshot]
    accepts: Callable[[Snapshot], bool]

    def _validate(self, values: Snapshot) -> Snapshot:
        if type(values) is not tuple or any(
            type(v) not in (Event, Sync, str) for v in values
        ):
            raise TypeError(f"{self.name} needs a tuple of events, syncs or names")
        return values

    def establish(self, plan: ExecutionPlan) -> Evidence:
        return Evidence(self, self.observe(plan))


@dataclass(frozen=True)
class Evidence:
    """A successful condition check tied to the exact input it inspected."""

    condition: Condition
    inputs: Snapshot

    def __post_init__(self):
        self.condition._validate(self.inputs)
        if self.condition.accepts(self.inputs) is not True:
            raise ValueError(f"condition failed: {self.condition.name}")

    def reusable(self, plan: ExecutionPlan) -> bool:
        return self.inputs == self.condition._validate(self.condition.observe(plan))

    def refresh(self, plan: ExecutionPlan) -> Evidence:
        inputs = self.condition._validate(self.condition.observe(plan))
        return self if inputs == self.inputs else Evidence(self.condition, inputs)


type Requirement = Condition | Evidence


def _establish(item: Requirement, plan: ExecutionPlan) -> Evidence:
    return item.refresh(plan) if isinstance(item, Evidence) else item.establish(plan)


@dataclass(frozen=True)
class Contract:
    """A plan edit with preconditions, postconditions and invariants."""

    name: str
    edit: Edit
    _: KW_ONLY
    requires: tuple[Requirement, ...] = ()
    ensures: tuple[Requirement, ...] = ()
    preserves: tuple[Requirement, ...] = ()

    def __post_init__(self):
        for key in ("requires", "ensures", "preserves"):
            object.__setattr__(self, key, tuple(getattr(self, key)))

    def __call__(self, plan: ExecutionPlan) -> ExecutionPlan:
        try:
            for item in self.requires:
                _establish(item, plan)
            facts = tuple(_establish(item, plan) for item in self.preserves)
            result = plan.transform(self.edit)
            for fact in facts:
                fact.refresh(result)
            for item in self.ensures:
                _establish(item, result)
            return result
        except ValueError as error:
            raise ValueError(f"{self.name}: {error}") from error


@dataclass(frozen=True)
class Trial:
    """The checked prefix of one two-step attempt and any refusal."""

    first: ExecutionPlan | None
    result: ExecutionPlan | None
    refusal: str | None = None

    @property
    def failed_step(self) -> int | None:
        if self.first is None:
            return 1
        return 2 if self.result is None else None


@dataclass(frozen=True)
class Comparison:
    forward: Trial
    reverse: Trial
    commutes: bool

    @property
    def individually_valid(self) -> bool:
        return self.forward.first is not None and self.reverse.first is not None


def compare_orders(
    plan: ExecutionPlan,
    first: Edit,
    second: Edit,
    *,
    observe: Callable[[ExecutionPlan], object] = lambda p: p,
) -> Comparison:
    """Try two pure edits in both orders on one valid source.

    Record ValueError refusals. Propagate programming errors. Equality of
    observations requires two successful routes, including intermediate checks.
    """

    def run(a: Edit, b: Edit) -> Trial:
        middle = None
        try:
            middle = plan.transform(a)
            return Trial(middle, middle.transform(b))
        except ValueError as error:
            return Trial(middle, None, str(error))

    plan.check().require()
    forward = run(first, second)
    reverse = run(second, first)
    return Comparison(
        forward,
        reverse,
        forward.result is not None
        and reverse.result is not None
        and observe(forward.result) == observe(reverse.result),
    )
