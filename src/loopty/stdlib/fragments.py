"""Split a checked sum and distribute instruction operands over lanes and slots.

All coordinates are zero based. These maps describe one finite lowering.
A backend must still implement the arithmetic and synchronize partial sums.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import reduce
from operator import add

import islpy as isl
import loopy as lp
from loopy.library.reduction import SumReductionOperation

from loopty import Schedule
from loopty.explain import specialize_domain
from loopty.named import as_isl_set
from loopty.stdlib.coordinates import Correspondence

__all__ = ["fragment", "split_sum"]


def _positive(numbers):
    if not numbers or any(type(n) is not int or n <= 0 for n in numbers):
        raise ValueError("expected positive integer extents")


def _box(shape, names=None):
    names = names or [f"d{i}" for i in range(len(shape))]
    bounds = " and ".join(f"0 <= {x} < {n}" for x, n in zip(names, shape, strict=True))
    return isl.Set(f"{{ [{','.join(names)}] : {bounds} }}")


def _map(domain, shape, indices):
    relation = reduce(isl.Map.flat_range_product, (i.as_map() for i in indices))
    return Correspondence(domain, _box(shape), relation.intersect_domain(domain))


@dataclass(frozen=True)
class _Fragment:
    shape: tuple[int, ...]
    indices: tuple[isl.PwAff, ...]
    accesses: Correspondence
    reuse: int = 1

    def at(self, lane: int, slot: int, *tile: int) -> tuple[int, ...]:
        """The operand coordinate used by this instruction instance."""
        result = self.accesses.image(lane, slot, *tile)
        if not result:
            raise ValueError("outside the fragment")
        return result[0]

    def owners(self, *cell: int) -> tuple[tuple[int, ...], ...]:
        """All (lane, slot, *tile) uses of one operand coordinate."""
        return self.accesses.inverse().image(*cell)

    def repeat(self, grid, *, axes):
        """Tile a fragment. Each grid axis advances one operand axis or reuses it."""
        grid, axes = tuple(grid), tuple(axes)
        _positive(grid)
        moved = [a for a in axes if a is not None]
        if (
            len(grid) != len(axes)
            or any(type(a) is not int or not 0 <= a < len(self.shape) for a in moved)
            or len(moved) != len(set(moved))
        ):
            raise ValueError("give each grid axis a distinct operand axis or None")
        shape, reuse = list(self.shape), self.reuse
        domain = self.accesses.source
        start = domain.dim(isl.dim_type.set) - 2
        names = [f"tile{i + start}" for i in range(len(grid))]
        domain = domain.flat_product(_box(grid, names))
        variables = isl.affs_from_space(domain.get_space())
        indices = [e.add_dims(isl.dim_type.in_, len(grid)) for e in self.indices]
        for n, name, axis in zip(grid, names, axes, strict=True):
            if axis is None:
                reuse *= n
            else:
                indices[axis] = indices[axis] + shape[axis] * variables[name]
                shape[axis] *= n
        for i in range(2 + start, 2 + start + len(grid)):
            dim = domain.get_dim_id(isl.dim_type.set, i)
            indices = [e.set_dim_id(isl.dim_type.in_, i, dim) for e in indices]
        # Every new use has an inverse by division and remainder on the
        # advanced coordinates. Unused grid axes multiply the preimage size.
        accesses = _map(domain, shape, indices)
        return _Fragment(tuple(shape), tuple(indices), accesses, reuse)


def fragment(shape, *, lanes: int, slots: int, at) -> _Fragment:
    """Check a one-to-one map from (lane, slot) onto a dense operand.

    at receives two isl expressions supporting +, -, integer scaling, //
    and %. Use a tuple of coordinates, even for a vector.
    """
    shape = tuple(shape)
    _positive(shape)
    _positive((lanes, slots))
    domain = _box((lanes, slots), ("lane", "slot"))
    variables = isl.affs_from_space(domain.get_space())
    values = tuple(at(variables["lane"], variables["slot"]))
    indices = tuple(variables[0] + x if type(x) is int else x for x in values)
    if len(indices) != len(shape) or any(
        not isinstance(x, isl.PwAff) or x.dim(isl.dim_type.param) for x in indices
    ):
        raise ValueError("expected one integer expression per operand axis")
    accesses = _map(domain, shape, indices)
    if not accesses.bijective:
        raise ValueError("each operand cell needs exactly one (lane, slot) owner")
    return _Fragment(shape, indices, accesses)


@dataclass(frozen=True)
class _Split:
    schedule: Schedule
    extent: int
    parts: int
    chunk: int
    part_stride: int
    step: int
    rounds: int
    accesses: Correspondence

    def terms(self, part: int):
        """Indices contributing to a partial sum, in the order visited."""
        if type(part) is not int or not 0 <= part < self.parts:
            raise ValueError("outside the partition")
        for r in range(self.rounds):
            k = self.part_stride * part + self.step * r
            if k >= self.extent:
                break
            yield from range(k, min(self.extent, k + self.chunk))

    def owner(self, k: int) -> int:
        result = self.accesses.inverse().image(k)
        if not result:
            raise ValueError("outside the reduction")
        return result[0][0]

    def partials(self, summand):
        """Reference evaluation in Python, one scalar per part."""
        return tuple(
            reduce(add, (summand(k) for k in self.terms(p)), 0)
            for p in range(self.parts)
        )

    def combine(self, partials):
        """Reduce partial results in ascending part order."""
        partials = tuple(partials)
        if len(partials) != self.parts:
            raise ValueError("expected one partial result per part")
        return reduce(add, partials, 0)

    def evaluate(self, summand):
        return self.combine(self.partials(summand))


def _extent(plan, of, sizes):
    name = plan._array(of, "split_sum")
    entry = plan.kernel.default_entrypoint
    writes = [i for i in entry.instructions if name in i.assignee_var_names()]
    if len(writes) != 1 or not isinstance(writes[0], lp.Assignment):
        raise ValueError("expected one assignment to the selected output")
    (write,) = writes
    expr = write.expression
    if (
        write.predicates
        or not isinstance(expr, lp.Reduction)
        or type(expr.operation) is not SumReductionOperation
        or len(expr.inames) != 1
        or write.reduction_inames() != set(expr.inames)
    ):
        raise ValueError("expected one unguarded, single-axis sum")
    (axis,) = expr.inames
    domain = as_isl_set(entry.get_inames_domain(write.within_inames | {axis}))
    domain = domain.intersect_params(as_isl_set(entry.assumptions))
    if set(sizes) != set(plan.term.sizes) or any(
        type(v) is not int or v < 0 for v in sizes.values()
    ):
        raise ValueError(f"expected nonnegative integer sizes for {plan.term.sizes}")
    domain = specialize_domain(domain, sizes)
    if domain.is_empty() or not domain.is_box():
        raise ValueError("expected a nonempty rectangular domain at these sizes")
    i = domain.find_dim_by_name(isl.dim_type.set, axis)
    last = domain.dim_max_val(i)
    if not (domain.dim_min_val(i).is_zero() and last.is_int()):
        raise ValueError("expected a finite reduction starting at zero")
    return last.to_python() + 1


def split_sum(
    plan: Schedule, *, of, sizes, parts: int, chunk: int = 1, order="blocked"
) -> _Split:
    """Assign chunks of a reduction to parts and check exact term coverage.

    Blocked partitions give each part a contiguous run of chunks. Cyclic
    partitions take turns. A final chunk can be short and parts can be
    empty. Schedule.realize checks permission to change the association.
    """
    _positive((parts, chunk))
    extent = _extent(plan, of, sizes)
    schedule = plan.realize(of, tree=True)
    rounds = (extent + chunk * parts - 1) // (chunk * parts)
    if order == "blocked":
        stride, step = rounds * chunk, chunk
    elif order == "cyclic":
        stride, step = chunk, parts * chunk
    else:
        raise ValueError("choose blocked or cyclic order")
    domain = _box((parts, rounds, chunk), ("part", "round", "offset"))
    v = isl.affs_from_space(domain.get_space())
    k = v["part"] * stride + v["round"] * step + v["offset"]
    valid = domain.intersect(k.lt_set(v[0] + extent))
    accesses = _map(valid, (extent,), (k,))
    if not accesses.bijective:
        raise ValueError("every reduction term must occur exactly once")
    return _Split(schedule, extent, parts, chunk, stride, step, rounds, accesses)
