"""Hardware placement observed in loopy's realized local reductions."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import islpy as isl
import loopy as lp
import pymbolic.primitives as prim
from loopy.kernel.data import LocalInameTag
from loopy.kernel.tools import get_hw_axis_base_for_codegen
from loopy.symbolic import ArrayAccessFinder, Reduction

from loopty.named import as_isl


@dataclass(frozen=True)
class BodyAxis:
    loop: str
    component: int
    rank: int
    base: int
    lower: int
    upper: int


@dataclass
class ReductionEndpoints:
    writers: dict[tuple[str, str], int] = field(default_factory=dict)
    body_axes: dict[tuple[str, str, str], BodyAxis] = field(default_factory=dict)
    stores: dict[tuple[str, str], tuple] = field(default_factory=dict)

    def body_item(
        self, axis: str, array: str, reader: str, read: tuple, writer: str, write: tuple
    ) -> int | None:
        """The item reading a cell the opposite endpoint writes at a constant index."""
        binding = self.body_axes.get((reader, array, axis))
        actual = self.stores.get((writer, array))
        if binding is None or actual is None:
            return None
        if (
            len(read) != binding.rank
            or len(write) != len(actual)
            or len(write) != len(read)
        ):
            return None
        i = binding.component
        value = write[i]
        if not isinstance(value, int) or isinstance(value, bool):
            return None
        if not binding.lower <= value <= binding.upper:
            return None
        if actual[i] != value or read[i] != prim.Variable(binding.loop):
            return None
        return value - binding.base


def _axis_loop(entry: Any, insn: Any, axis: str) -> str | None:
    names = [
        name
        for name in insn.within_inames
        if any(
            isinstance(tag, LocalInameTag) and str(tag) == axis
            for tag in entry.iname_tags(name)
        )
    ]
    return names[0] if len(names) == 1 else None


def _constant_base(entry: Any, loop: str) -> int | None:
    base = as_isl(get_hw_axis_base_for_codegen(entry, loop))
    if isinstance(base, isl.Aff) and base.is_cst():
        value = base.get_constant_val()
        if value.is_int():
            return value.to_python()
    return None


def _subscript(expr: Any) -> tuple[str, tuple] | None:
    if isinstance(expr, prim.Subscript) and isinstance(expr.aggregate, prim.Variable):
        return expr.aggregate.name, expr.index_tuple
    return None


def _fixed_interval(entry: Any, loop: str) -> tuple[int, int] | None:
    """Every value in one constant interval occurs at every outer instance."""
    domain = as_isl(entry.get_inames_domain(frozenset({loop})))
    if not isinstance(domain, isl.BasicSet | isl.Set):
        return None
    if isinstance(domain, isl.BasicSet):
        domain = domain.to_set()
    i = domain.find_dim_by_name(isl.dim_type.set, loop)
    if i < 0:
        return None
    lower, upper = domain.dim_min_val(i), domain.dim_max_val(i)
    if not lower.is_int() or not upper.is_int():
        return None
    full = domain.eliminate(isl.dim_type.set, i, 1)
    full = full.lower_bound_val(isl.dim_type.set, i, lower)
    full = full.upper_bound_val(isl.dim_type.set, i, upper)
    if not domain.is_equal(full):
        return None
    return lower.to_python(), upper.to_python()


def _writer_item(entry: Any, insn: Any, axis: str) -> int | None:
    loop = _axis_loop(entry, insn, axis)
    if loop is None:
        return None
    interval = _fixed_interval(entry, loop)
    base = _constant_base(entry, loop)
    if interval is None or interval[0] != interval[1] or base is None:
        return None
    return interval[0] - base


def _body_axis(
    original: Any, realized: Any, old: Any, axis: str, ancestors: Mapping[str, Any]
) -> tuple[str, BodyAxis] | None:
    reduction = old.expression
    if not isinstance(reduction, Reduction) or len(reduction.inames) != 1:
        return None
    read = _subscript(reduction.expr)
    if read is None:
        return None
    (loop,) = reduction.inames
    array, indices = read
    components = [k for k, index in enumerate(indices) if index == prim.Variable(loop)]
    if len(components) != 1:
        return None
    base = _constant_base(realized, loop)
    interval = _fixed_interval(realized, loop)
    if base is None or interval is None:
        return None
    loads = []
    for ancestor in ancestors[old.id] - original.id_to_insn.keys():
        insn = realized.id_to_insn[ancestor]
        if isinstance(insn, lp.Assignment):
            reads = ArrayAccessFinder(array)(insn.expression)
            if reads:
                loads.append((insn, reads))
    if not loads or not all(
        reads == {reduction.expr}
        and _axis_loop(realized, insn, axis) == loop
        and insn.predicates == old.predicates
        for insn, reads in loads
    ):
        return None
    return array, BodyAxis(loop, components[0], len(indices), base, *interval)


def inspect_reductions(
    original: Any, realized: Any, ids: Mapping[str, str], summed: Mapping[str, Any]
) -> ReductionEndpoints:
    """Inspect original assignments, their retained writers and actual body loads.

    A result writer must still perform its original store on a singleton local
    axis. For a body load we support a direct one-axis sum of a subscript. Every
    generated ancestor that reads its array must use the same subscript on the
    reduction's local loop, with the same predicates and hardware base. The
    two endpoint descriptions are independent.
    """
    endpoints = ReductionEndpoints()
    ancestors = realized.recursive_insn_dep_map()
    for stmt, insn_id in ids.items():
        old = original.id_to_insn.get(insn_id)
        new = realized.id_to_insn.get(insn_id)
        if not isinstance(old, lp.Assignment) or not isinstance(new, lp.Assignment):
            continue
        store = _subscript(old.assignee)
        if store is None or old.assignee != new.assignee:
            continue
        array, indices = store
        endpoints.stores[stmt, array] = indices
        for axis in summed.get(stmt, ()):
            writer = _writer_item(realized, new, axis)
            if writer is not None:
                endpoints.writers[stmt, axis] = writer
            body = _body_axis(original, realized, old, axis, ancestors)
            if body is not None:
                array_read, binding = body
                endpoints.body_axes[stmt, array_read, axis] = binding
    return endpoints


def local_reduction_endpoints(
    kernel: Any,
    ids: Mapping[str, str],
    summed: Mapping[str, Any],
    parallel_reduce_axes: Mapping[str, Any] | None = None,
) -> ReductionEndpoints:
    """Read the exact reduction realization when the OpenCL backend supplies it."""
    if kernel is None or not isinstance(
        kernel.default_entrypoint.target, lp.OpenCLTarget
    ):
        return ReductionEndpoints()
    if not any(axis.startswith("l.") for axes in summed.values() for axis in axes):
        return ReductionEndpoints()
    endpoints = ReductionEndpoints()
    if parallel_reduce_axes:
        # Two-phase parallel_reduce always writes back on lane 0 (tid == 0).
        for stmt, axes in parallel_reduce_axes.items():
            for axis in axes:
                if axis.startswith("l."):
                    endpoints.writers[stmt, axis] = 0
    try:
        realized = lp.realize_reduction(kernel)
        observed = inspect_reductions(
            kernel.default_entrypoint, realized.default_entrypoint, ids, summed
        )
        observed.writers.update(endpoints.writers)
        return observed
    except (lp.LoopyError, isl.Error, ValueError, NotImplementedError):
        # A reduction the backend cannot realize still has its conservative
        # source check and its independent buildability verdict.
        return endpoints
