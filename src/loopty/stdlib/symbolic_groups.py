"""Check independent repetitions of a finite group plan with isl."""

from __future__ import annotations

from collections.abc import Mapping
from itertools import combinations_with_replacement

import islpy as isl

from loopty import oracle
from loopty.execution import ExecutionPlan
from loopty.instructions import Group
from loopty.stdlib.physical import View


def _addresses(instances, view, offsets):
    """Relate group coordinates to absolute element offsets in one allocation."""
    if not isinstance(view, View) or not isinstance(offsets, isl.Map):
        raise TypeError("bind each resource to a View and an isl.Map")
    if (
        not offsets.get_space()
        .domain()
        .tuple_is_equal(isl.dim_type.set, instances.get_space(), isl.dim_type.set)
    ):
        raise ValueError("offset map must start at the group coordinates")
    if set(offsets.get_var_names(isl.dim_type.param)) - set(
        instances.get_var_names(isl.dim_type.param)
    ):
        raise ValueError("declare all size parameters on the group domain")
    if offsets.dim(isl.dim_type.out) != 1 or offsets.range().is_wrapping():
        raise ValueError("expected one element offset dimension")
    relative = offsets.intersect_domain(instances).reset_tuple_id(isl.dim_type.out)
    if not relative.domain().is_equal(instances):
        raise ValueError("supply offsets for every group instance")
    cells = relative.range()
    if (
        not cells.is_bounded()
        or not cells.upper_bound_val(isl.dim_type.set, 0, -1).is_empty()
    ):
        raise ValueError("expected a bounded set of nonnegative offsets per size")
    shift = isl.Map(f"{{ [i] -> [i + {view.base}] }}", context=instances.get_ctx())
    return relative.apply_range(shift)


def check_repeated(
    group: Group,
    plan: ExecutionPlan,
    instances: isl.Set,
    *,
    bindings: Mapping[str, tuple[View, isl.Map]],
) -> oracle.Verdict:
    """Can independent instances run concurrently with these physical views?

    A binding maps each instance to every element touched for that resource.
    Only one instance's accesses to the same resource inherit plan order.
    Treat different logical resources as distinct even within one instance,
    except when both are read-only. The caller supplies allocation identities,
    the complete footprints and the assumption of independent agents.
    """
    members = set(group.members)
    if any(e.agent not in members for e in plan.events) or any(
        not members.issuperset(edge.participants) for edge in plan.syncs
    ):
        raise ValueError(f"plan reaches outside {group.name}")
    plan.check().require()
    if not instances.is_bounded():
        raise ValueError("group coordinates must be bounded for fixed sizes")
    writes = {r for e in plan.events for r in e.writes}
    names = writes | {r for e in plan.events for r in e.reads}
    if names != bindings.keys():
        raise ValueError("bind exactly the resources used by the plan")
    addresses = {name: _addresses(instances, *bindings[name]) for name in names}
    for a, b in combinations_with_replacement(sorted(names), 2):
        if a not in writes and b not in writes:
            continue
        pool = bindings[a][0].allocation
        if pool != bindings[b][0].allocation:
            continue
        same_cell = addresses[a].apply_range(addresses[b].reverse())
        if a == b:
            same_cell = same_cell.subtract(instances.identity())
        result = oracle.decide(oracle.Empty(same_cell))
        if not result.ok:
            return oracle.Verdict(
                False,
                result.witness,
                f"{a} and {b} overlap in {pool}: {result.detail}",
                result.parameters,
            )
    return oracle.Verdict(True, detail="independent group instances")
