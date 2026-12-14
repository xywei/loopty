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


@dataclass(frozen=True)
class Occupancy:
    """Bounds for identical blocks sharing one unit, keeping the input sources."""

    comparisons: tuple[Comparison, ...]
    active: Resource

    def __post_init__(self):
        if not self.comparisons or any(
            c.demand.resource.scope != self.active.scope for c in self.comparisons
        ):
            raise ValueError("all demands must share one capacity scope")
        if len({c.demand.resource for c in self.comparisons}) != len(self.comparisons):
            raise ValueError("duplicate demand in occupancy model")
        for c in self.comparisons:
            if type(c.demand.value) is not int or (
                c.limit is not None and type(c.limit.value) is not int
            ):
                raise ValueError("occupancy requires integer amounts")
        if not any(
            c.demand.resource == self.active and c.demand.value
            for c in self.comparisons
        ):
            raise ValueError("supply a positive demand for the active resource")

    @property
    def ceilings(self) -> dict[Resource, int]:
        """Maximum blocks per unit for each known, positively used resource."""
        return {
            c.demand.resource: c.limit.value // c.demand.value
            for c in self.comparisons
            if c.limit is not None and c.demand.value
        }

    @property
    def blocks(self) -> int | None:
        """Upper bound using known limits. None means no finite bound known."""
        return min(self.ceilings.values(), default=None)

    @property
    def limiting(self) -> tuple[Resource, ...]:
        """All constraints attaining the bound, including ties."""
        ceilings = self.ceilings
        bound = min(ceilings.values(), default=None)
        return tuple(r for r, n in ceilings.items() if n == bound)

    @property
    def unknown(self) -> tuple[Resource, ...]:
        return tuple(
            c.demand.resource
            for c in self.comparisons
            if c.limit is None and c.demand.value
        )

    @property
    def fraction(self) -> float | None:
        """Fraction of the active resource occupied at this upper bound."""
        row = next(c for c in self.comparisons if c.demand.resource == self.active)
        blocks = self.blocks
        if blocks is None or row.limit is None or not row.limit.value:
            return None
        return (blocks * row.demand.value) / row.limit.value


def occupancy(
    demands: Iterable[Amount], limits: Iterable[Amount], *, active: Resource
) -> Occupancy:
    """Bound resident blocks using per-block demands against per-unit limits.

    Supply additive integer demands charged to the same unit. Include any
    known allocation rounding and per-block overhead. Each omitted constraint
    can lower actual residency. No rates or timing estimates are inferred.
    """
    return Occupancy(compare_resources(demands, limits), active)


@dataclass(frozen=True)
class ByteBudget:
    """Declared peak payload bytes at one level of a streaming computation.

    Charge every simultaneously live copy (including prefetched records) in
    per_record. Use reserved for fixed allocations. The caller models temporary
    storage and runtime overhead as needed. This does not enforce an OS limit.
    """

    scope: str
    capacity: int
    per_record: int
    reserved: int = 0

    def __post_init__(self):
        if not isinstance(self.scope, str) or not self.scope.strip():
            raise ValueError("name the memory scope")
        if (
            any(
                type(n) is not int or n < 0
                for n in (self.capacity, self.per_record, self.reserved)
            )
            or not self.per_record
        ):
            raise ValueError("expected integer byte counts and a positive row cost")
        if self.reserved > self.capacity:
            raise ValueError(f"fixed storage exceeds {self.scope} budget")

    @property
    def rows(self) -> int:
        return (self.capacity - self.reserved) // self.per_record


def chunks(extent: int | slice, *limits: ByteBudget):
    """Yield consecutive global slices meeting every supplied payload budget.

    Pass the same limits together when they constrain the same chunk. Call
    chunks on an outer slice to subdivide it for another stage. Each step
    needs independent records, or explicit handling of boundary dependencies.
    """
    if type(extent) is int:
        extent = slice(0, extent)
    if (
        not isinstance(extent, slice)
        or extent.step is not None
        or type(extent.start) is not int
        or type(extent.stop) is not int
        or not 0 <= extent.start <= extent.stop
    ):
        raise ValueError("expected a nonnegative count or ordered [start, stop) slice")
    if not limits:
        raise ValueError("supply at least one byte budget")
    if extent.start == extent.stop:
        return
    tightest = min(limits, key=lambda b: b.rows)
    if not tightest.rows:
        raise ValueError(f"one record exceeds {tightest.scope} budget")
    for start in range(extent.start, extent.stop, tightest.rows):
        yield slice(start, min(start + tightest.rows, extent.stop))
