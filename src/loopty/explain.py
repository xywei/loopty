"""Explain a concrete statement instance using a schedule's checked maps."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

import islpy as isl

from loopty import window
from loopty.affine_handles import _statements
from loopty.footprints import _at, _exact_access
from loopty.handles import Array, Call, Kept, Statement
from loopty.oracle import sample_point
from loopty.schedule import Schedule, _replaying, _time_map

__all__ = [
    "Explanation",
    "Lifetime",
    "Visit",
    "explain",
    "specialize_domain",
    "traversal",
]


def traversal(schedule: Schedule, sid: str) -> isl.Map:
    # Project the uniform instance space down to this statement's axes,
    # permuted from canonical storage order into the schedule's loop order.
    layout = schedule._layout
    coords = layout.coords[sid]
    axes = [name for name in schedule.order if name in coords]
    if len(axes) != len(coords):
        raise ValueError("expected all statement coordinates in the loop nest")
    out = ", ".join(f"x{coords.index(name)}" for name in axes)
    projection = isl.Map(
        f"{{ [{layout.dims('x')}] -> [{out}] : s={layout.index(sid)} }}"
    )
    for i, name in enumerate(axes):
        projection = projection.set_dim_name(isl.dim_type.out, i, name)
    return schedule._reindex.intersect_domain(schedule._origin).apply_range(projection)


_traversal = traversal


def _label(values):
    return ", ".join(f"{k}={v}" for k, v in values.items())


def _cell(values):
    return "[" + ", ".join(map(str, values)) + "]"


@dataclass(frozen=True)
class Visit:
    """Coordinates in traversal order, absent before a producer is introduced."""

    edit: str
    coordinates: dict[str, int] | None
    tags: dict[str, str]
    evidence: list[list[str]]
    description: str


@dataclass(frozen=True)
class Lifetime:
    """Consumers are distinct statement instances, including reduction readers."""

    cell: list[int]
    slot: list[int]
    previous: list[int] | None
    next: list[int] | None
    writer: str
    readers: int
    first_read: str | None
    last_read: str | None


@dataclass(frozen=True)
class Explanation:
    """A point's journey and the interval in which its slot is in use."""

    array: str
    statement: str
    point: dict[str, int]
    sizes: dict[str, int]
    steps: list[Visit]
    lifetime: Lifetime | None

    def to_dict(self) -> dict:
        """Independent, JSON-compatible data for tutorials and inspectors."""
        return asdict(self)

    def __str__(self):
        lines = [f"{self.array} at {_label(self.point) or 'scalar'}"]
        if self.sizes:
            lines.append(f"Sizes    {_label(self.sizes)}")
        for step in self.steps:
            lines.append(step.edit)
            if step.coordinates is not None:
                where = _label(step.coordinates) or "scalar"
                if step.tags:
                    where += f" ({_label(step.tags)})"
                lines.append("    " + where)
            lines.append("    " + step.description)
            if step.evidence:
                lines.append(
                    "    "
                    + ", ".join(f"{kind} ({status})" for kind, status in step.evidence)
                )
        life = self.lifetime
        if life is not None:
            occupants = [
                self.array + _cell(x)
                for x in (life.previous, life.cell, life.next)
                if x is not None
            ]
            lines.append(f"Slot {_cell(life.slot)}    " + " → ".join(occupants))
            lines.append(f"    Write {self.array}{_cell(life.cell)} at {life.writer}")
            if life.readers:
                lines.append(
                    f"    {life.readers} reader iterations from {life.first_read}"
                    f" through {life.last_read}"
                    if life.readers > 1
                    else f"    One reader iteration at {life.first_read}"
                )
            else:
                lines.append("    No readers at these sizes")
            if life.next is not None:
                lines.append(f"    Reuse for {self.array}{_cell(life.next)}")
        return "\n".join(lines)


def _prefixes(plan):
    # Use existing parent snapshots first. Some edits (e.g. an assumption)
    # leave no Step. Reconstruct missing prefixes with the retargeting recipe.
    saved = {len(r.parent.history): r.parent for r in plan._records}
    saved.update({len(r.schedule.history): r.schedule for r in plan._rewrites})
    saved[len(plan.history)] = plan
    current = saved.get(0)
    if current is None:
        current = Schedule(plan.source, target=plan.target, sizes=dict(plan._sizes))
    yield current
    for i, (edit, where) in enumerate(zip(plan._steps, plan._steps_at, strict=True), 1):
        if i in saved:
            current = saved[i]
        else:
            current = _replaying(current, [edit], [where])
        if current.history != plan.history[:i]:
            raise ValueError("cannot reconstruct the same schedule prefix")
        yield current


def _select(plan, of):
    if isinstance(of, Kept):
        name = plan._array(of, "explain")
        ids = [
            stmt.id
            for stmt in plan.term.stmts
            if stmt.assignee.array == name and stmt.id not in plan._gone
        ]
    elif of is None:
        ids = [s for s in plan._layout.stmt_ids if s not in plan._gone]
    else:
        ids = _statements(plan, of, "explain")
    if len(ids) != 1:
        raise ValueError("select one scheduled statement with of=")
    return plan.term.stmt(ids[0])


def specialize_domain(relation, sizes):
    for i, name in enumerate(relation.get_var_names(isl.dim_type.param)):
        if name not in sizes:
            raise ValueError(f"missing parameter {name} in a schedule prefix")
        relation = relation.fix_val(isl.dim_type.param, i, sizes[name])
    return relation


_specialize = specialize_domain


def _instance(plan, stmt, point):
    names = stmt.spelled or stmt.inames
    if set(names) != point.keys() or len(names) != len(point):
        raise ValueError(f"expected source coordinates {names}")
    origin = plan._origin_layout
    return (
        origin.index(stmt.id),
        *(point[n] for n in names),
        *([0] * (origin.width - len(names))),
    )


def _describe(operation, coords, previous):
    if coords is None:
        return "This statement has not been introduced yet."
    if operation == "original":
        return "Read the original loop indices from left to right."
    if previous is None:
        return "This edit introduces the selected statement."
    if operation in {"split", "tile"} and coords != previous:
        return "The outer index selects a block. The inner index counts within it."
    if operation == "interchange" and list(coords) != list(previous):
        return "The same loops now run in this nesting order."
    return {
        "assume": "Restrict the sizes for which the schedule is valid.",
        "fuse": "Run the two loop bodies under one shared loop.",
        "contract": "Reuse storage once all readers have finished.",
        "substitute": "Compute the substituted value inside its readers.",
        "rewrite": "Change the formula. The coordinates alone cannot prove it.",
        "simd": "Allow independent iterations to run in vector lanes.",
        "parallel": "Allow independent iterations to run on separate workers.",
    }.get(
        operation,
        "The selected coordinates are unchanged."
        if list(coords.items()) == list(previous.items())
        else "These coordinates identify the same source iteration.",
    )


def _visits(plan, stmt, point, sizes):
    previous, known = None, set()
    for snapshot in _prefixes(plan):
        # Cast decisions only. facts() can execute a rewrite's example.
        evidence = [
            [fact.kind, fact.status.value]
            for fact in snapshot._facts
            if fact.id not in known
        ]
        known = {fact.id for fact in snapshot._facts}
        edit = snapshot.history[-1] if snapshot.history else "original"
        coords, tags = None, {}
        if stmt.id in snapshot._layout.coords and stmt.id not in snapshot._gone:
            source = snapshot.term.stmt(stmt.id)
            if source.assignee.array != stmt.assignee.array:
                raise ValueError("statement identity changed across a rewrite")
            instance = _instance(snapshot, source, point)
            mapping = _specialize(_traversal(snapshot, stmt.id), sizes)
            image = _at(mapping, instance)
            if image.is_empty() or not image.is_singleton():
                raise ValueError(
                    f"point or sizes outside the scheduled domain at {edit}"
                )
            axes = mapping.get_var_names(isl.dim_type.out)
            labels = [snapshot._shown(axis).split(".", 1)[-1] for axis in axes]
            if len(set(labels)) != len(labels):
                raise ValueError("ambiguous coordinate labels")
            coords = dict(zip(labels, sample_point(image), strict=True))
            tags = {
                label: snapshot.tags[a]
                for label, a in zip(labels, axes, strict=True)
                if a in snapshot.tags
            }
        elif previous is not None:
            raise ValueError("selected statement disappeared across edits")
        operation = snapshot._steps[-1][0] if snapshot.history else "original"
        yield Visit(
            edit, coords, tags, evidence, _describe(operation, coords, previous)
        )
        previous = coords


def _lifetime(plan, stmt, point, sizes):
    """Query the selected slot with isl. Never enumerate an entire loop nest."""
    name = stmt.assignee.array
    stage = plan.windows.get(name)
    if stage is None:
        return None
    if (
        plan.tags
        or any(plan._outside.values())
        or plan.substituted
        or plan.term.evaluations
        or plan.term.reflected
        or stage.versioned
        or len(stage.producers) != 1
        or stage.producers[0].id != stmt.id
    ):
        raise ValueError("slot lifetime needs one serial, direct, unversioned producer")
    origin = plan._origin_layout
    active = _specialize(plan._origin, sizes)
    stamps = plan._reindex.apply_range(_time_map(plan._layout, plan.order, {}))
    stamps = stamps.intersect_domain(active)
    writes = reads = None
    for access in window.window_accesses(plan.term, stage):
        cells = _specialize(_exact_access(access, origin, name), sizes)
        cells = cells.intersect_domain(active)
        if access.kind == "write":
            writes = cells
        else:
            reads = cells if reads is None else reads.union(cells)
    if writes is None or not writes.is_injective() or not writes.is_single_valued():
        raise ValueError("slot lifetime needs a unique writer per cell")

    instance = _instance(plan, stmt, point)
    cell = sample_point(_at(writes, instance))
    if cell is None:
        raise ValueError("no write at this iteration")
    placement = stage.placement.isl_map()
    slot = _at(placement, cell)
    occupants = placement.intersect_range(slot).domain()
    same_slot = writes.intersect_range(occupants).reverse().apply_range(stamps)
    tick = _at(stamps, instance)
    before = same_slot.range().lex_lt_set(tick).domain().lexmax()
    after = same_slot.range().lex_gt_set(tick).domain().lexmin()

    def occupant(edge):
        cells = same_slot.intersect_range(edge).domain()
        return list(sample_point(cells)) if not cells.is_empty() else None

    def label(event):
        sid, *indices = event
        op = plan.term.stmt(origin.stmt_ids[sid])
        values = dict(zip(op.spelled or op.inames, indices, strict=False))
        return f"{op.assignee.array} via {op.id}({_label(values)})"

    readers, first, last = 0, None, None
    if reads is not None:
        uses = stamps.intersect_domain(_at(reads.reverse(), cell))
        times = uses.range()
        if not times.is_empty():
            if not times.is_bounded() or not uses.is_bijective():
                raise ValueError("need finite ordered reads")
            if (
                not times.lex_le_set(tick).is_empty()
                or not times.lex_ge_set(after).is_empty()
            ):
                raise ValueError("a read falls outside this slot lifetime")
            readers = times.count_val().to_python()
            first = label(sample_point(uses.intersect_range(times.lexmin()).domain()))
            last = label(sample_point(uses.intersect_range(times.lexmax()).domain()))
    return Lifetime(
        list(cell),
        list(sample_point(slot)),
        occupant(before),
        occupant(after),
        label(instance),
        readers,
        first,
        last,
    )


def explain(
    schedule: Schedule,
    *,
    point: Mapping[str, int],
    sizes: Mapping[str, int] | None = None,
    of: Array | Call | Statement | None = None,
) -> Explanation:
    """Follow one source iteration through a checked schedule.

    The point gives original loop indices, not destination array indices.
    Pass concrete integer sizes for the domain parameters. Only a surviving
    statement with stable identity can be selected. A contracted array also
    needs a serial schedule with a single exact affine writer.
    """
    stmt = _select(schedule, of)
    point = dict(point)
    sizes = {} if sizes is None else dict(sizes)
    if any(type(v) is not int for v in point.values()):
        raise ValueError("expected integer source coordinates")
    names = schedule._origin.get_var_names(isl.dim_type.param)
    # A reduction length may not appear in the outer statement domain.
    # Accept it alongside the traversal parameters. If a window's reads use
    # the length, _specialize requires it too.
    if (
        not set(names) <= sizes.keys() <= set(names).union(schedule.term.sizes)
        or any(type(v) is not int or v < 0 for v in sizes.values())
    ):
        raise ValueError(f"expected nonnegative integer sizes for {names}")
    return Explanation(
        stmt.assignee.array,
        stmt.id,
        point,
        sizes,
        list(_visits(schedule, stmt, point, sizes)),
        _lifetime(schedule, stmt, point, sizes),
    )
