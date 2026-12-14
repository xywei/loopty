"""Place tiles or symbolic strips of an array computation on an ordered group.

Use regions to inspect symbolic access maps and strips to cut one scheduled
coordinate into intervals without enumerating cells. Use partition for small
tiles needing explicit scratch slots and an inspectable execution protocol.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

import islpy as isl
from pymbolic import evaluate

from loopty import Schedule, window
from loopty.effects import Event
from loopty.execution import ExecutionPlan
from loopty.footprints import _grouped, _points_at
from loopty.handles import Array, Loop
from loopty.instructions import Group
from loopty.stdlib.batches import Batch
from loopty.stdlib.physical import View
from loopty.stdlib.progress import Protocol, handoff
from loopty.stdlib.topology import Topology
from loopty.term import ArrType
from loopty.transfers import Space


@dataclass(frozen=True)
class Cell:
    array: str
    index: tuple[int, ...]

    def __str__(self):
        return f"{self.array}[{','.join(map(str, self.index))}]"


@dataclass(frozen=True)
class Tile:
    point: tuple[int, ...]
    reads: tuple[Cell, ...]
    writes: tuple[Cell, ...]


@dataclass(frozen=True)
class Worker:
    group: Group
    index: int

    def __post_init__(self):
        if type(self.index) is not int or not 0 <= self.index < len(self.group.members):
            raise ValueError(f"worker {self.index} outside {self.group.name}")

    @property
    def name(self) -> str:
        return self.group.members[self.index]


@dataclass(frozen=True)
class Copy:
    """One ordered packet of cells copied to the specified scratch offsets."""

    issue: Event
    source: Worker
    destination: Worker
    cells: tuple[Cell, ...]
    offsets: tuple[int, ...]

    @property
    def remote(self):
        return self.source != self.destination


@dataclass(frozen=True)
class Work:
    tile: Tile
    worker: Worker
    copies: tuple[Copy, ...]
    compute: Event


@dataclass(frozen=True)
class Placement:
    schedule: Schedule
    group: Group
    scratch: Space
    work: tuple[Work, ...]
    protocol: Protocol

    def lower(self, adapter):
        """Run a target adapter on the checked copies and computations."""
        self.protocol.check().require()
        return adapter(self)


@dataclass(frozen=True)
class Partition:
    schedule: Schedule
    tiles: tuple[Tile, ...]

    def place(
        self,
        group: Group,
        *,
        assign: Callable[[Tile], int] | None = None,
        owner: Callable[[Cell], int] | None = None,
        scratch: Space | None = None,
        topology: Topology | None = None,
        name: str = "tile",
    ) -> Placement:
        """Stage exact reads into a worker-local pool before each computation.

        By default each worker can read all inputs locally. Supply owner to
        distribute inputs, and assign to override round-robin tile placement.
        Worker indices refer to the order in group.members. Use a distinct
        name per operation when composing plans. External cells with equal
        names denote the same logical allocation.
        """
        if topology is not None and topology.group != group:
            raise ValueError("topology must describe the selected group")
        if not isinstance(name, str) or not name.isidentifier():
            raise ValueError("choose an identifier for the operation")
        space = scratch or Space(
            "scratch",
            "worker",
            max(1, max((len(t.reads) for t in self.tiles), default=0)),
        )
        if space.scope != "worker":
            raise ValueError("scratch needs one allocation per worker")
        if not space.name.isidentifier():
            raise ValueError("choose an identifier for the scratch space")
        work = []
        protocol = Protocol(ExecutionPlan(()))
        owners = {}
        for number, tile in enumerate(self.tiles):
            worker = Worker(
                group,
                assign(tile) if assign is not None else number % len(group.members),
            )
            if len(tile.reads) > space.capacity:
                raise ValueError(
                    f"tile {tile.point} needs {len(tile.reads)} slots in {space.name}"
                )
            # The cell order, independent of which worker supplies it, is
            # the local layout. Reuse the same offsets on the next tile.
            buffer = View(f"{space.name}/{worker.name}")
            packets = defaultdict(list)
            for offset, cell in enumerate(tile.reads):
                if owner is not None and cell not in owners:
                    owners[cell] = Worker(group, owner(cell))
                packets[owners.get(cell, worker)].append(offset)
            moves = []
            for source, indices in packets.items():
                remote = source != worker
                if (
                    remote
                    and topology is not None
                    and (source.name, worker.name) not in topology.links
                ):
                    raise ValueError(
                        f"missing direct link {source.name} -> {worker.name}"
                    )
                cells = tuple(tile.reads[i] for i in indices)
                issue = Event(
                    f"{name}/{number}/copy/{source.index}",
                    source.name,
                    reads=tuple(map(str, cells)),
                    writes=buffer.resources(indices),
                    asynchronous=True,
                )
                moves.append(Copy(issue, source, worker, cells, tuple(indices)))
                fragment = handoff(issue, receiver=worker.name if remote else None)
                protocol = protocol.then(fragment)
            compute = Event(
                f"{name}/{number}/compute",
                worker.name,
                reads=buffer.resources(range(len(tile.reads))),
                writes=tuple(map(str, tile.writes)),
            )
            protocol = protocol.then(Protocol(ExecutionPlan((compute,))))
            work.append(Work(tile, worker, tuple(moves), compute))
        protocol.check().require()
        return Placement(self.schedule, group, space, tuple(work), protocol)


@dataclass(frozen=True)
class Regions:
    """Scheduled coordinates to exact logical cells, keyed by array name."""

    reads: Mapping[str, isl.Map]
    writes: Mapping[str, isl.Map]


def regions(schedule: Schedule, *, at: tuple[Loop, ...]) -> Regions:
    """Project accesses onto the chosen axes with size parameters still free.

    Interpret the maps under the schedule's assumptions. A map describes
    accesses only, without assigning ownership or proving independence.
    """
    term = schedule.term
    if (
        term.temporaries
        or term.reflected
        or term.evaluations
        or schedule.substituted
        or term.requirements
        or term.post
    ):
        raise ValueError(
            "expected direct array effects without temporaries or contracts"
        )
    reads, writes = {}, {}
    for name, typ in term.params:
        if not isinstance(typ, ArrType) or any(typ.ragged):
            raise ValueError("expected dense array arguments")
        accesses = window.accesses(term, name, term.stmts)
        if not accesses:
            continue
        if len({a.kind for a in accesses}) != 1:
            raise ValueError(f"{name} changes during the computation")
        writing = accesses[0].kind == "write"
        cells = _grouped(schedule, name, typ, at, accesses)
        (writes if writing else reads)[name] = cells.relation
    return Regions(MappingProxyType(reads), MappingProxyType(writes))


def _value(n: int) -> isl.Val:
    # A symbolic partition can be much larger than a C long.
    return isl.Val.read_from_str(isl.DEFAULT_CONTEXT, str(n))


def _fixed(schedule, at, sizes):
    term = schedule.term
    if set(sizes) != set(term.sizes) or any(
        type(v) is not int or v < 0 for v in sizes.values()
    ):
        raise ValueError(f"expected nonnegative integer sizes for {term.sizes}")
    if any(not evaluate(condition, sizes) for condition in schedule.assumptions):
        raise ValueError("sizes violate a schedule assumption")
    effects = regions(schedule, at=at)

    def bind(m):
        # E.g. the output of a reduction can omit the reduction extent.
        for i, name in enumerate(m.get_var_names(isl.dim_type.param)):
            m = m.fix_val(isl.dim_type.param, i, _value(sizes[name]))
        return m.project_out_all_params()

    return Regions(
        {k: bind(m) for k, m in effects.reads.items()},
        {k: bind(m) for k, m in effects.writes.items()},
    )


def partition(
    schedule: Schedule, *, at: tuple[Loop, ...], sizes: Mapping[str, int]
) -> Partition:
    """Derive all read and write cells per tile at fixed sizes.

    Supports independent outputs, immutable dense inputs and exact affine
    effects. Choose nested outer loops for a hierarchy of tile coordinates.
    """
    effects = _fixed(schedule, at, sizes)
    reads, writes = defaultdict(list), defaultdict(list)
    for arrays, dest in ((effects.reads, reads), (effects.writes, writes)):
        for name, relation in arrays.items():
            domain = isl.Map.from_range(relation.domain())
            for point in _points_at(domain, (), {}):
                cells = _points_at(relation, point, {})
                dest[point].extend(Cell(name, idx) for idx in cells)
    if reads.keys() - writes.keys():
        raise ValueError("every tile must have an output")
    seen = set()
    tiles = []
    for point in sorted(writes):
        for cell in writes[point]:
            if cell in seen:
                raise ValueError(f"multiple tiles write {cell}")
            seen.add(cell)
        tiles.append(Tile(point, tuple(reads[point]), tuple(writes[point])))
    return Partition(schedule, tuple(tiles))


@dataclass(frozen=True)
class RegionCopy:
    """An exact, possibly nonrectangular set to transfer between workers."""

    source: Worker
    destination: Worker
    array: str
    cells: isl.Set

    @property
    def count(self) -> int:
        return self.cells.count_val().to_python()


@dataclass(frozen=True)
class Strip:
    worker: Worker
    start: int
    stop: int
    reads: Mapping[str, isl.Set]
    writes: Mapping[str, isl.Set]
    copies: tuple[RegionCopy, ...]


@dataclass(frozen=True)
class Strips:
    schedule: Schedule
    group: Group
    work: tuple[Strip, ...]


def _slice(cells: isl.Set, axis: int, start: int, stop: int) -> isl.Set:
    cells = cells.lower_bound_val(isl.dim_type.set, axis, _value(start))
    return cells.upper_bound_val(isl.dim_type.set, axis, _value(stop - 1))


def strips(
    schedule: Schedule,
    *,
    at: Loop,
    group: Group,
    cuts: tuple[int, ...],
    sizes: Mapping[str, int],
    owners: Mapping[Array, int] | None = None,
) -> Strips:
    """Assign half-open intervals of one scheduled axis in worker order.

    cuts=(0, 4, 10) gives the first worker coordinates 0..3 and the
    second 4..9. Equal adjacent cuts leave one worker idle. For inputs
    in owners, apply the same cuts to the indicated array dimension,
    e.g. owners={k.image: 0} for row distribution. Other inputs are
    assumed replicated. Copies describe only the remote input cells.

    The returned sets contain logical indices. Buffers must be distinct.
    Adapters still choose how to pack data and order communication.
    """
    if (
        len(cuts) != len(group.members) + 1
        or any(type(x) is not int for x in cuts)
        or any(a > b for a, b in zip(cuts, cuts[1:]))
    ):
        raise ValueError("supply ordered integer cuts defining one interval per worker")
    effects = _fixed(schedule, (at,), sizes)
    intervals = tuple(zip(cuts, cuts[1:]))
    axes = {}
    for array, axis in (owners or {}).items():
        name = schedule._array(array, "strips")
        if name not in effects.reads:
            raise ValueError(f"{name} must be an input with direct reads")
        cells = effects.reads[name].range()
        if type(axis) is not int or not 0 <= axis < cells.dim(isl.dim_type.set):
            raise ValueError(f"invalid ownership dimension for {name}")
        if not cells.is_subset(_slice(cells, axis, cuts[0], cuts[-1])):
            raise ValueError(f"cuts leave some reads of {name} without an owner")
        axes[name] = axis

    active = isl.Set.empty(isl.Space.set_alloc(isl.DEFAULT_CONTEXT, 0, 1))
    for relation in effects.writes.values():
        active = active.union(relation.domain())
    if not active.is_subset(_slice(active, 0, cuts[0], cuts[-1])):
        raise ValueError("cuts do not cover all scheduled output coordinates")
    if any(not m.domain().is_subset(active) for m in effects.reads.values()):
        raise ValueError("every input access needs an output coordinate")

    seen = {}
    work = []
    for index, (start, stop) in enumerate(intervals):
        worker = Worker(group, index)
        interval = _slice(active, 0, start, stop)

        def image(arrays):
            return {
                name: m.intersect_domain(interval).range().coalesce()
                for name, m in arrays.items()
            }

        reads, writes = image(effects.reads), image(effects.writes)
        for name, cells in writes.items():
            if name in seen and not seen[name].is_disjoint(cells):
                raise ValueError(f"multiple workers write {name} at the same cell")
            seen[name] = cells if name not in seen else seen[name].union(cells)
        copies = []
        for name, axis in axes.items():
            for src, (lo, hi) in enumerate(intervals):
                if src == index:
                    continue
                cells = _slice(reads[name], axis, lo, hi)
                if not cells.is_empty():
                    copies.append(RegionCopy(Worker(group, src), worker, name, cells))
        work.append(
            Strip(
                worker,
                start,
                stop,
                MappingProxyType(reads),
                MappingProxyType(writes),
                tuple(copies),
            )
        )
    return Strips(schedule, group, tuple(work))


@dataclass(frozen=True)
class RowCopy:
    """A half-open global interval of unchanged records."""

    source: str
    destination: str
    rows: slice
    nbytes: int


@dataclass(frozen=True)
class Redistribution:
    copies: tuple[RowCopy, ...]
    peak_bytes: Mapping[str, int]

    def protocol(self, name: str = "move") -> Protocol:
        """A direct rendezvous per packet in global row order."""
        events, matches = [], []
        for move in self.copies:
            key = f"{name}/{move.rows.start}-{move.rows.stop}"
            issue = Event(
                key,
                move.source,
                reads=(key + "/source",),
                writes=(key + "/destination",),
                asynchronous=True,
            )
            pair = handoff(issue, receiver=move.destination)
            events.extend(pair.plan.events)
            matches.extend(pair.matches)
        result = Protocol(ExecutionPlan(tuple(events)), tuple(matches))
        result.check().require()
        return result


def redistribute(
    source: Batch,
    target: Batch,
    *,
    bytes_per_row: int,
    topology: Topology | None = None,
    capacities: Mapping[str, int] | None = None,
) -> Redistribution:
    """Move only changed owners between two ordered partitions of one array.

    Equal member names denote the same storage owner, even across groups.
    Keep the original inputs until all arrivals complete. Reuse local rows
    as views and allocate one new buffer per incoming range. Packing,
    network buffers and materializing a contiguous target are separate costs.
    """
    if source.cuts[-1] != target.cuts[-1]:
        raise ValueError("both partitions must cover the same row count")
    if type(bytes_per_row) is not int or bytes_per_row < 1:
        raise ValueError("expected positive bytes per row")

    old, new = source.active, target.active
    if topology is not None and not (old.keys() | new.keys()) <= set(
        topology.group.members
    ):
        raise ValueError("owner outside topology")
    peak = {m: (s.stop - s.start) * bytes_per_row for m, s in old.items()}
    copies = []
    # Each interval ends at a cut from one or both partitions. Neither
    # iterator ever moves backwards or visits individual records.
    left, right = iter(old.items()), iter(new.items())
    start = finish_left = finish_right = 0
    while start < source.cuts[-1]:
        if start == finish_left:
            sender, span = next(left)
            finish_left = span.stop
        if start == finish_right:
            receiver, span = next(right)
            finish_right = span.stop
        end = min(finish_left, finish_right)
        if sender != receiver:
            if topology is not None and (sender, receiver) not in topology.links:
                raise ValueError(f"missing direct link {sender} -> {receiver}")
            size = (end - start) * bytes_per_row
            copies.append(RowCopy(sender, receiver, slice(start, end), size))
            peak[receiver] = peak.get(receiver, 0) + size
        start = end
    if capacities is not None:
        for member, n in peak.items():
            limit = capacities.get(member)
            if type(limit) is not int or limit < n:
                raise ValueError(f"{member} needs {n} bytes")
    return Redistribution(tuple(copies), MappingProxyType(peak))
