"""Compare explicit resource demands with limits in the same units and scope."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from loopty.runtime._common import check_ints, check_name, check_real


@dataclass(frozen=True)
class Resource:
    """A target-defined quantity, such as cache bytes per cluster."""

    name: str
    unit: str
    scope: str

    def __post_init__(self):
        for s in (self.name, self.unit, self.scope):
            check_name(s, "a resource needs a name, unit and scope")


@dataclass(frozen=True)
class Amount:
    """One observation, estimate or specification with its origin."""

    resource: Resource
    value: int | float
    source: str

    def __post_init__(self):
        if not isinstance(self.resource, Resource):
            raise TypeError("expected a Resource")
        check_real(self.value, "expected a finite nonnegative amount")
        check_name(self.source, "supply the source of the amount")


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
    """Bound resident blocks using per-block demands against per-unit limits."""
    return Occupancy(compare_resources(demands, limits), active)


@dataclass(frozen=True)
class ByteBudget:
    """Declared peak payload bytes at one level of a streaming computation."""

    scope: str
    capacity: int
    per_record: int
    reserved: int = 0

    def __post_init__(self):
        check_name(self.scope, "name the memory scope")
        check_ints(
            (self.capacity, self.per_record, self.reserved),
            "expected integer byte counts and a positive row cost",
            lo=0,
        )
        if not self.per_record:
            raise ValueError("expected integer byte counts and a positive row cost")
        if self.reserved > self.capacity:
            raise ValueError(f"fixed storage exceeds {self.scope} budget")

    @property
    def rows(self) -> int:
        return (self.capacity - self.reserved) // self.per_record


def chunks(extent: int | slice, *limits: ByteBudget):
    """Yield consecutive global slices meeting every supplied payload budget."""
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
