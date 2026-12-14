"""Compare explicit resource demands with limits in the same units and scope."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Resource:
    """A target-defined quantity, such as cache bytes per cluster."""

    name: str
    unit: str
    scope: str

    def __post_init__(self):
        if any(
            not isinstance(s, str) or not s.strip()
            for s in (self.name, self.unit, self.scope)
        ):
            raise ValueError("a resource needs a name, unit and scope")


@dataclass(frozen=True)
class Amount:
    """One observation, estimate or specification with its origin."""

    resource: Resource
    value: int | float
    source: str

    def __post_init__(self):
        if not isinstance(self.resource, Resource):
            raise TypeError("expected a Resource")
        if (
            type(self.value) not in (int, float)
            or self.value < 0
            or (type(self.value) is float and not isfinite(self.value))
        ):
            raise ValueError("expected a finite nonnegative amount")
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("supply the source of the amount")


@dataclass(frozen=True)
class Comparison:
    demand: Amount
    limit: Amount | None

    def __post_init__(self):
        if self.limit is not None and self.demand.resource != self.limit.resource:
            raise ValueError("demand and limit must describe the same resource")

    @property
    def fits(self) -> bool | None:
        """None means the corresponding limit is unknown."""
        return None if self.limit is None else self.demand.value <= self.limit.value


def compare_resources(
    demands: Iterable[Amount], limits: Iterable[Amount]
) -> tuple[Comparison, ...]:
    """Pair by resource in demand order. The caller defines concurrent demand."""

    def index(amounts):
        found = {}
        for amount in amounts:
            if amount.resource in found:
                raise ValueError(f"duplicate amount for {amount.resource}")
            found[amount.resource] = amount
        return found

    capacities = index(limits)
    return tuple(
        Comparison(demand, capacities.get(key))
        for key, demand in index(demands).items()
    )
