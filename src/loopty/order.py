"""Decide laws about serial loop order on a common source domain."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import islpy as isl

from loopty.oracle import _sample_pair_full
from loopty.schedule import Schedule, _time_map
from loopty.window import earlier

Instance = tuple[str, dict[str, int]]


@dataclass(frozen=True)
class OrderWitness:
    """Only the named side orders first strictly before second at these sizes."""

    side: Literal["left", "right"]
    first: Instance
    second: Instance
    parameters: dict[str, int]


@dataclass(frozen=True)
class OrderComparison:
    witness: OrderWitness | None

    @property
    def equal(self) -> bool:
        return self.witness is None


def _before(plan: Schedule) -> isl.Map:
    if plan._tags or any(plan._outside.values()):
        raise ValueError("compare_order requires serial, untagged statement instances")
    time = _time_map(plan._layout, plan._order, plan._tags)
    stamps = plan._reindex.apply_range(time).intersect_domain(plan._origin)
    if not stamps.is_single_valued() or not stamps.domain().is_equal(plan._origin):
        raise ValueError("each original instance must have one logical time")
    return earlier(stamps, plan._origin)


def common_domain(
    left: Schedule, right: Schedule, *, allow_removed: bool = False
) -> None:
    a, b = left._origin_layout, right._origin_layout
    if (
        left.source is not right.source
        or left.term is not right.term
        or a.stmt_ids != b.stmt_ids
        or a.coords != b.coords
        or (allow_removed and not left._gone <= right._gone)
    ):
        raise ValueError("apply both recipes to the same source term and domain")
    domain = left._origin
    if allow_removed:
        for sid in right._gone - left._gone:
            domain = domain.subtract(domain.fix_val(isl.dim_type.set, 0, a.index(sid)))
    if not domain.is_equal(right._origin):
        raise ValueError("apply both recipes to the same source term and domain")


_common_domain = common_domain


def compare_order(left: Schedule, right: Schedule) -> OrderComparison:
    """Compare strict logical order, irrespective of names and schedule depth.

    Apply two recipes to one base. This compares statement instances only,
    without a claim about reduction terms, addresses, code or runtime.
    """
    _common_domain(left, right)
    lhs, rhs = _before(left), _before(right)
    for side, difference in (("left", lhs.subtract(rhs)), ("right", rhs.subtract(lhs))):
        sample = _sample_pair_full(difference)
        if sample is not None:
            (first, second), sizes = sample
            return OrderComparison(
                OrderWitness(
                    side, left._name_instance(first), left._name_instance(second), sizes
                )
            )
    return OrderComparison(None)
