"""Read-only input cells grouped by coordinates of a transformed schedule."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import islpy as isl

from loopty.ir import flow
from loopty.ir.expr import IF_TYPES
from loopty.ir.handles import Array, Loop
from loopty.ir.layout import Layout
from loopty.ir.term import ArrType, Reduction
from loopty.ir.trace import _nodes
from loopty.schedule import Schedule, _Layout
from loopty.verify import oracle, window


def _at(relation: isl.Map, coordinates: tuple[int, ...]) -> isl.Set:
    rank = relation.dim(isl.dim_type.in_)
    if len(coordinates) != rank or any(type(c) is not int for c in coordinates):
        raise ValueError(f"expected {rank} integer coordinates")
    for i, c in enumerate(coordinates):
        relation = relation.fix_val(isl.dim_type.in_, i, c)
    return relation.range()


def points_at(
    relation: isl.Map, coordinates: tuple[int, ...], sizes: dict[str, int]
) -> tuple[tuple[int, ...], ...]:
    names = relation.get_var_names(isl.dim_type.param)
    if set(sizes) != set(names) or any(type(v) is not int for v in sizes.values()):
        raise ValueError(f"expected integer values for parameters {names}")
    for i, name in enumerate(names):
        relation = relation.fix_val(isl.dim_type.param, i, sizes[name])
    cells = _at(relation, coordinates)
    if not cells.is_bounded():
        raise ValueError("cannot enumerate an unbounded image")
    rank = cells.dim(isl.dim_type.set)
    result = []

    def add(p: isl.Point) -> None:
        result.append(
            tuple(
                p.get_coordinate_val(isl.dim_type.set, i).to_python()
                for i in range(rank)
            )
        )

    cells.foreach_point(add)
    return tuple(sorted(result))


@dataclass(frozen=True)
class TileLayout:
    """The captured, parameter-free cell-to-offset map for a transfer adapter."""

    relation: isl.Map

    def __post_init__(self) -> None:
        if (
            self.relation.dim(isl.dim_type.param)
            or self.relation.dim(isl.dim_type.out) != 1
            or not self.relation.is_single_valued()
        ):
            raise ValueError("a tile layout maps each cell to one fixed offset")

    def __call__(self, *cell: int) -> int:
        point = oracle.sample_point(_at(self.relation, cell))
        if point is None:
            raise ValueError(f"layout does not cover {cell}")
        return point[0]


@dataclass(frozen=True)
class TileFootprint:
    """The relation from tile coordinates to the union of source cells read."""

    relation: isl.Map

    def cells(self, *tile: int, **sizes: int) -> tuple[tuple[int, ...], ...]:
        """Enumerate a single tile at concrete sizes in lexicographic order."""
        return _points_at(self.relation, tile, sizes)

    def layout(self, *steps: Any, capacity: int) -> TileLayout:
        """Compose static index maps and check capacity and per-tile injectivity."""
        if not steps or type(capacity) is not int or capacity <= 0:
            raise ValueError("give one or more layout steps and a positive capacity")
        cells = self.relation.range()
        rank = cells.dim(isl.dim_type.set)
        mapping = None
        for step in steps:
            if isinstance(step, TileLayout):
                transform = step.relation
                if transform.dim(isl.dim_type.in_) != rank:
                    raise ValueError(f"expected a tile layout of rank {rank}")
            elif isinstance(step, Layout):
                if step.size_names() or step.rank != rank:
                    raise ValueError(f"expected a fixed layout of rank {rank}")
                transform = step.relation().intersect_range(step.addresses())
            else:
                transform = window.placement_of(step, rank, "tile", "layout").isl_map()
            mapping = transform if mapping is None else mapping.apply_range(transform)
            rank = mapping.dim(isl.dim_type.out)
        if rank != 1:
            raise ValueError("the final layout must return one element offset")
        addresses = self.relation.range_map().apply_range(mapping)
        # Retain the tile when checking collisions. A shared halo cell may
        # appear in distinct tiles, and each tile has its own allocation.
        by_tile = self.relation.domain_map().flat_range_product(addresses)
        unique = oracle.is_bijection_on(by_tile, self.relation.wrap())
        if not unique:
            if unique.unproved:
                raise ValueError(
                    "could not decide whether tile layout is bijective within "
                    f"the isl operation quota: {unique.reason or unique.detail}"
                )
            raise ValueError(f"invalid tile layout: {unique.detail}")
        valid = isl.Set(f"{{ [i] : 0 <= i < {capacity} }}")
        bounds = oracle.is_subset(addresses.range(), valid)
        if not bounds:
            if bounds.unproved:
                raise ValueError(
                    f"could not decide whether tile layout fits capacity "
                    f"{capacity} within the isl operation quota: "
                    f"{bounds.reason or bounds.detail}"
                )
            raise ValueError(f"outside capacity {capacity}: {bounds.detail}")
        return TileLayout(mapping.intersect_domain(cells.project_out_all_params()))


def exact_access(access: window.Access, origin: _Layout, name: str) -> isl.Map:
    """Original statement instances to cells, rejecting widened approximations."""
    stmt = access.stmt
    if (
        stmt.unnarrowed
        or access.part == "row"
        or not window.affine_indices(access.indices)
        or any(
            isinstance(node, IF_TYPES)
            or (isinstance(node, Reduction) and node.unnarrowed)
            for node in _nodes(stmt.expr)
        )
    ):
        raise ValueError(f"{name} needs exact affine reads and guards")
    return window.uniform_access(
        stmt,
        origin.index(stmt.id),
        origin.width,
        access.inames,
        access.domain,
        access.indices,
    )


def footprint(
    schedule: Schedule, array: Array, *, at: tuple[Loop, ...]
) -> TileFootprint:
    """Group exact affine reads by the current loops named in at."""
    term = schedule.term
    name = schedule._array(array, "footprint")
    typ = dict(term.params).get(name)
    if (
        not isinstance(typ, ArrType)
        or any(typ.ragged)
        or any(stmt.assignee.array == name for stmt in term.stmts)
    ):
        raise ValueError("footprint needs a read-only non-ragged input")
    if schedule.substituted or term.reflected or term.evaluations:
        raise ValueError("footprint requires direct reads on exact affine domains")
    return _grouped(schedule, name, typ, at, window.accesses(term, name, term.stmts))


def grouped(schedule, name, typ, at, accesses):
    """Use the same projection for exact input and output cell sets."""
    axes = tuple(schedule._loop(axis, "footprint") for axis in at)
    if len(set(axes)) != len(axes):
        raise ValueError("a tile axis was selected twice")
    origin, current = schedule._origin_layout, schedule._layout
    result = None
    for access in accesses:
        stmt = access.stmt
        reads = _exact_access(access, origin, name)
        coords = current.coords[stmt.id]
        if not set(axes) <= set(coords):
            raise ValueError(f"every access to {name} must run on all tile axes")
        target = ", ".join(f"x{coords.index(axis)}" for axis in axes)
        tile = isl.Map(f"{{ [{current.dims('x')}] -> [{target}] }}")
        here = schedule._reindex.apply_range(tile).intersect_domain(schedule._origin)
        cells = here.reverse().apply_range(reads)
        result = cells if result is None else result.union(cells)
    if result is None:
        raise ValueError(f"no reads of {name}")
    bounds = oracle.is_subset(result.range(), flow.cell_set(typ))
    if not bounds:
        if bounds.unproved:
            raise ValueError(
                f"could not decide whether footprint for {name} is in bounds "
                f"within the isl operation quota: {bounds.reason or bounds.detail}"
            )
        raise ValueError(f"out-of-bounds footprint for {name}: {bounds.detail}")
    return TileFootprint(result.coalesce())


_points_at = points_at
_exact_access = exact_access
_grouped = grouped
