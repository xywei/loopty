"""Point correspondences, including traversal coordinates of scheduled statements."""

from __future__ import annotations

from dataclasses import dataclass

import islpy as isl

from loopty import window
from loopty.affine_handles import _statements
from loopty.footprints import _exact_access, _points_at
from loopty.handles import Array, Call, Statement
from loopty.order import _common_domain
from loopty.schedule import Schedule


@dataclass(frozen=True)
class Correspondence:
    """Related points of two declared sets, including partial and branching maps.

    Coordinates are positional. The caller supplies the meaning of an arbitrary
    relation. Only correspondence() matches actual scheduled statement instances.
    """

    source: isl.Set
    target: isl.Set
    relation: isl.Map

    def __post_init__(self):
        if not self.relation.domain().is_subset(self.source):
            raise ValueError("relation extends outside the source")
        if not self.relation.range().is_subset(self.target):
            raise ValueError("relation extends outside the target")

    def then(self, other: Correspondence) -> Correspondence:
        """Join through an identical intermediate point set and axis order."""
        if not self.target.is_equal(other.source) or self.target.get_var_names(
            isl.dim_type.set
        ) != other.source.get_var_names(isl.dim_type.set):
            raise ValueError("intermediate sets and coordinate names must match")
        return Correspondence(
            self.source, other.target, self.relation.apply_range(other.relation)
        )

    def inverse(self) -> Correspondence:
        """Reverse the links, retaining every preimage when several exist."""
        return Correspondence(self.target, self.source, self.relation.reverse())

    @property
    def unmatched(self) -> isl.Set:
        """Source points with no target."""
        return self.source.subtract(self.relation.domain())

    @property
    def branching(self) -> isl.Set:
        """Source points with at least two distinct targets."""
        pairs = self.relation.range_product(self.relation)
        return pairs.subtract_range(self.target.identity().wrap()).domain()

    @property
    def bijective(self) -> bool:
        """Every point on either side has exactly one partner."""
        return (
            self.relation.is_bijective()
            and self.unmatched.is_empty()
            and self.inverse().unmatched.is_empty()
        )

    def image(self, *point: int, **sizes: int) -> tuple[tuple[int, ...], ...]:
        """Enumerate a small finite image in lexicographic order at concrete sizes."""
        return _points_at(self.relation, point, sizes)


def _traversal(schedule: Schedule, sid: str) -> isl.Map:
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


def _uses(before: Schedule, after: Schedule, producer: str, reader: str) -> isl.Map:
    """Join direct writes and reads through the original logical cell."""
    term = before.term
    name = term.stmt(producer).assignee.array
    if producer not in after._gone or name not in after.substituted:
        raise ValueError("at= requires a producer removed by substitution")
    if term.evaluations or term.reflected:
        raise ValueError("correspondence needs exact affine accesses")
    # Leave this producer visible. Expand other substituted arrays so the
    # surviving statement includes uses through an intermediate as well.
    through = tuple(a for a in after.substituted if a != name)
    if through:
        from loopty.storage_input import composed_source

        term = composed_source(term, through)
    pair = [term.stmt(producer), term.stmt(reader)]
    writes = reads = None
    for access in window.accesses(term, name, pair):
        cells = _exact_access(access, before._origin_layout, name)
        cells = cells.intersect_domain(before._origin)
        if access.kind == "write":
            writes = cells
        elif access.stmt.id == reader:
            reads = cells if reads is None else reads.union(cells)
    if reads is None:
        raise ValueError("at= must select a reader of the substituted array")
    if (
        writes is None
        or not writes.is_injective()
        or not reads.range().is_subset(writes.range())
    ):
        raise ValueError("each read needs a unique producer")
    return writes.apply_range(reads.reverse())


def correspondence(
    before: Schedule,
    after: Schedule,
    *,
    of: Array | Call | Statement | None = None,
    at: Array | Call | Statement | None = None,
) -> Correspondence:
    """Match statement instances or follow a substitution into a reader.

    Coordinates follow loop order, including parallel axes. This describes
    the schedule's represented domain, without inferring a serial execution
    order, reduction terms, values, or which data-dependent guards succeed.
    """
    _common_domain(before, after, allow_removed=True)
    if of is None:
        ids = [sid for sid in before._layout.stmt_ids if sid not in before._gone]
    else:
        ids = _statements(before, of, "correspondence")
    if len(ids) != 1:
        raise ValueError("select one scheduled statement with of=")
    (sid,) = ids
    left = _traversal(before, sid)
    links = left.reverse()
    if at is not None:
        readers = _statements(after, at, "correspondence")
        if len(readers) != 1:
            raise ValueError("select one scheduled reader with at=")
        (reader,) = readers
        links = links.apply_range(_uses(before, after, sid, reader))
        sid = reader
    elif sid in after._gone:
        raise ValueError("select a reader of the substituted value with at=")
    right = _traversal(after, sid)
    return Correspondence(left.range(), right.range(), links.apply_range(right))
