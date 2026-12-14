"""Point correspondences, including traversal coordinates of scheduled statements."""

from __future__ import annotations

from dataclasses import dataclass

import islpy as isl

from loopty.affine_handles import _statements
from loopty.footprints import _points_at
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


def correspondence(
    before: Schedule,
    after: Schedule,
    *,
    of: Array | Call | Statement | None = None,
) -> Correspondence:
    """Match one statement across two schedules by original instance identity.

    Coordinates follow loop order, including parallel axes. This describes
    the schedule's represented domain, without inferring a serial execution
    order, reduction terms, values, or which data-dependent guards succeed.
    """
    _common_domain(before, after)
    if of is None:
        ids = [sid for sid in before._layout.stmt_ids if sid not in before._gone]
    else:
        ids = _statements(before, of, "correspondence")
    if len(ids) != 1:
        raise ValueError("select one scheduled statement with of=")
    (sid,) = ids
    left, right = _traversal(before, sid), _traversal(after, sid)
    return Correspondence(
        left.range(), right.range(), left.reverse().apply_range(right)
    )
