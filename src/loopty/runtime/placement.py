"""Place tiles or symbolic strips of an array computation on an ordered group."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

import islpy as isl

from loopty import Schedule
from loopty.ir.expr import eval_expr
from loopty.ir.handles import Array, Loop
from loopty.ir.term import ArrType
from loopty.pipeline.effects import Event
from loopty.pipeline.execution import ExecutionPlan
from loopty.pipeline.instructions import Group
from loopty.pipeline.transfers import Space
from loopty.runtime._common import check_int, check_name, check_sizes, isl_val
from loopty.runtime.batches import Batch
from loopty.runtime.physical import View
from loopty.runtime.progress import Protocol, handoff
from loopty.runtime.topology import Topology
from loopty.schedule.footprints import grouped, points_at
from loopty.verify import window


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
        check_int(
            self.index,
            f"worker {self.index} outside {self.group.name}",
            hi=len(self.group.members) - 1,
        )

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
        """Stage exact reads into a worker-local pool before each computation."""
        if topology is not None and topology.group != group:
            raise ValueError("topology must describe the selected group")
        check_name(name, "choose an identifier for the operation", identifier=True)
        space = scratch or Space(
            "scratch",
            "worker",
            max(1, max((len(t.reads) for t in self.tiles), default=0)),
        )
        if space.scope != "worker":
            raise ValueError("scratch needs one allocation per worker")
        check_name(
            space.name, "choose an identifier for the scratch space", identifier=True
        )
        work, protocol, owners = [], Protocol(ExecutionPlan(())), {}
        for number, tile in enumerate(self.tiles):
            worker = Worker(
                group,
                assign(tile) if assign is not None else number % len(group.members),
            )
            if len(tile.reads) > space.capacity:
                raise ValueError(
                    f"tile {tile.point} needs {len(tile.reads)} slots in {space.name}"
                )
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
                protocol = protocol.then(
                    handoff(issue, receiver=worker.name if remote else None)
                )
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
    """Project accesses onto the chosen axes with size parameters still free."""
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
        target = writes if accesses[0].kind == "write" else reads
        target[name] = grouped(schedule, name, typ, at, accesses).relation
    return Regions(MappingProxyType(reads), MappingProxyType(writes))


def _fixed(schedule, at, sizes):
    check_sizes(sizes, schedule.term.sizes)
    if any(not eval_expr(condition, sizes) for condition in schedule.assumptions):
        raise ValueError("sizes violate a schedule assumption")
    effects = regions(schedule, at=at)

    def bind(m):
        for i, name in enumerate(m.get_var_names(isl.dim_type.param)):
            m = m.fix_val(isl.dim_type.param, i, isl_val(sizes[name]))
        return m.project_out_all_params()

    return Regions(
        {k: bind(m) for k, m in effects.reads.items()},
        {k: bind(m) for k, m in effects.writes.items()},
    )


def partition(
    schedule: Schedule, *, at: tuple[Loop, ...], sizes: Mapping[str, int]
) -> Partition:
    """Derive all read and write cells per tile at fixed sizes."""
    effects = _fixed(schedule, at, sizes)
    reads, writes = defaultdict(list), defaultdict(list)
    for arrays, dest in ((effects.reads, reads), (effects.writes, writes)):
        for name, relation in arrays.items():
            domain = isl.Map.from_range(relation.domain())
            for point in points_at(domain, (), {}):
                dest[point].extend(
                    Cell(name, idx) for idx in points_at(relation, point, {})
                )
    if reads.keys() - writes.keys():
        raise ValueError("every tile must have an output")
    seen, tiles = set(), []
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
    lo = cells.lower_bound_val(isl.dim_type.set, axis, isl_val(start))
    return lo.upper_bound_val(isl.dim_type.set, axis, isl_val(stop - 1))


def strips(
    schedule: Schedule,
    *,
    at: Loop,
    group: Group,
    cuts: tuple[int, ...],
    sizes: Mapping[str, int],
    owners: Mapping[Array, int] | None = None,
) -> Strips:
    """Assign half-open intervals of one scheduled axis in worker order."""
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
        check_int(
            axis,
            f"invalid ownership dimension for {name}",
            hi=cells.dim(isl.dim_type.set) - 1,
        )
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

    seen, work = {}, []
    for index, (start, stop) in enumerate(intervals):
        worker = Worker(group, index)
        interval = _slice(active, 0, start, stop)
        reads = {
            n: m.intersect_domain(interval).range().coalesce()
            for n, m in effects.reads.items()
        }
        writes = {
            n: m.intersect_domain(interval).range().coalesce()
            for n, m in effects.writes.items()
        }
        for name, cells in writes.items():
            if name in seen and not seen[name].is_disjoint(cells):
                raise ValueError(f"multiple workers write {name} at the same cell")
            seen[name] = cells if name not in seen else seen[name].union(cells)
        copies = [
            RegionCopy(Worker(group, src), worker, name, cells)
            for name, axis in axes.items()
            for src, (lo, hi) in enumerate(intervals)
            if src != index
            and not (cells := _slice(reads[name], axis, lo, hi)).is_empty()
        ]
        work.append(
            Strip(
                worker, start, stop,
                MappingProxyType(reads), MappingProxyType(writes), tuple(copies),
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
    """Move only changed owners between two ordered partitions of one array."""
    if source.cuts[-1] != target.cuts[-1]:
        raise ValueError("both partitions must cover the same row count")
    check_int(bytes_per_row, "expected positive bytes per row", lo=1)

    old, new = source.active, target.active
    if topology is not None and not (old.keys() | new.keys()) <= set(
        topology.group.members
    ):
        raise ValueError("owner outside topology")
    peak = {m: (s.stop - s.start) * bytes_per_row for m, s in old.items()}
    copies = []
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
            check_int(capacities.get(member), f"{member} needs {n} bytes", lo=n)
    return Redistribution(tuple(copies), MappingProxyType(peak))
