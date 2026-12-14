"""Place finite tiles of a scheduled array computation on an ordered group.

The partition describes logical cells. Placement chooses workers and physical
scratch slots. The resulting protocol can be inspected before any adapter runs.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import islpy as isl
from pymbolic import evaluate

from loopty import Schedule, window
from loopty.effects import Event
from loopty.execution import ExecutionPlan
from loopty.footprints import _grouped, _points_at
from loopty.handles import Loop
from loopty.instructions import Group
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


def partition(
    schedule: Schedule, *, at: tuple[Loop, ...], sizes: Mapping[str, int]
) -> Partition:
    """Derive all read and write cells per tile at fixed sizes.

    Supports independent outputs, immutable dense inputs and exact affine
    effects. Choose nested outer loops for a hierarchy of tile coordinates.
    """
    term = schedule.term
    if set(sizes) != set(term.sizes) or any(
        type(v) is not int or v < 0 for v in sizes.values()
    ):
        raise ValueError(f"expected nonnegative integer sizes for {term.sizes}")
    if any(not evaluate(condition, sizes) for condition in schedule.assumptions):
        raise ValueError("sizes violate a schedule assumption")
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
    reads, writes = defaultdict(list), defaultdict(list)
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
        # Keep coordinates grouped when projecting the scheduled iteration
        # space. This also handles a final tile with only a few live points.
        domain = isl.Map.from_range(cells.relation.domain())
        # Output coordinates can project away a reduction extent.
        used = {k: sizes[k] for k in domain.get_var_names(isl.dim_type.param)}
        for point in _points_at(domain, (), used):
            dest = writes if writing else reads
            dest[point].extend(Cell(name, idx) for idx in cells.cells(*point, **used))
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
