"""Compare slot coordinates at the active accesses of two window placements."""

from __future__ import annotations

from dataclasses import dataclass

from loopty import window
from loopty.handles import Array, Kept
from loopty.oracle import _sample_pair_full
from loopty.order import Instance, _common_domain
from loopty.schedule import Schedule


@dataclass(frozen=True)
class SlotWitness:
    """A source instance touches this cell at different window coordinates."""

    instance: Instance
    kind: str
    cell: tuple[int, ...]
    left: tuple[int, ...]
    right: tuple[int, ...]
    parameters: dict[str, int]


@dataclass(frozen=True)
class SlotComparison:
    witness: SlotWitness | None

    @property
    def equal(self) -> bool:
        return self.witness is None


def compare_slots(
    left: Schedule, right: Schedule, *, array: Array | Kept
) -> SlotComparison:
    """Do the placements of this array agree on every accessed cell?

    Compare logical coordinates in a window. Allocation, ownership, strides,
    physical addresses and iteration order are independent questions.
    """
    _common_domain(left, right)
    name = left._array(array, "compare_slots")
    if name not in left.windows or name not in right.windows:
        raise ValueError("compare_slots needs a window for the array on each side")
    if left.substituted or right.substituted:
        raise ValueError("compare_slots requires the original accesses")
    a, b = left.windows[name], right.windows[name]
    lhs, rhs = a.placement.isl_map(), b.placement.isl_map()
    pair = lhs.flat_range_product(rhs)
    if len(a.placement.slots) == len(b.placement.slots):
        # The placement language gives total functions on integer cells.
        pair = pair.intersect_domain(lhs.subtract(rhs).domain())

    layout = left._origin_layout
    for access in window.window_accesses(left.term, a):
        if access.stmt.unnarrowed or not window.affine_indices(access.indices):
            raise ValueError("compare_slots requires exact affine accesses")
        cells = window.uniform_access(
            access.stmt,
            layout.index(access.stmt.id),
            layout.width,
            access.inames,
            access.domain,
            access.indices,
        ).intersect_domain(left._origin)
        # Retain the cell alongside both slots even when one instance reads
        # multiple cells, e.g. in a reduction.
        sample = _sample_pair_full(cells.range_map().apply_range(pair))
        if sample is not None:
            (point, slots), sizes = sample
            width = 1 + layout.width
            cut = len(a.placement.slots)
            return SlotComparison(
                SlotWitness(
                    left._name_instance(point[:width]),
                    access.kind,
                    point[width:],
                    slots[:cut],
                    slots[cut:],
                    sizes,
                )
            )
    return SlotComparison(None)
