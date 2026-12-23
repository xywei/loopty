"""smooth signal. Smooth a line of temperature readings on one or more workers.

    python smooth_signal.py
    mpiexec -n 2 python smooth_signal.py --mpi

Use Loopty, Lanky, NumPy and a C compiler. Only the second command
needs mpi4py and MPI. Read the first two functions for the serial version.
"""

from __future__ import annotations

import argparse

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.pipeline.instructions import Group
from loopty.pipeline.transfers import Space
from loopty.stdlib.placement import partition


# 1. Each sensor gets half its own reading and a quarter of each neighbor's.
# The two end sensors have only one neighbor. Leave their readings unchanged.
@kernel
def smooth(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    for i in y.dom:
        if i > 0 and i + 1 < y.dom.size:
            y[i] = (x[i - 1] + 2.0 * x[i] + x[i + 1]) * 0.25


def serial(x):
    y = x.copy()
    Schedule(smooth).compiled()(x=x, y=y)
    return y


# 2. Give each worker a strip of the line. Subdivide each strip into
# tiles that fit in a small work area. With strip=6 and width=3, sensor 8
# belongs to strip 1, tile 0, position 2 since 8 = 1*6 + 0*3 + 2.
# The final tile can be shorter. Only actual reads generate movement.
def place(n, workers=2, width=3, *, distributed=False):
    if n < 1 or workers < 1:
        raise ValueError("use positive sizes")
    strip = (n + workers - 1) // workers
    i = smooth.i
    plan = Schedule(smooth).split(i, strip).split(i.inner, width)
    tiles = partition(plan, at=(i.outer, i.inner.outer), sizes={"n": n})
    team = Group("sensors", tuple(f"worker{j}" for j in range(workers)))
    return tiles.place(
        team,
        assign=lambda tile: tile.point[0],
        owner=(lambda cell: cell.index[0] // strip) if distributed else None,
        scratch=Space("samples", "worker", width + 2),
    )


# 3. One adapter realizes the checked copies in plan order. Without MPI,
# simulate all workers, each with a private scratch array. With MPI, each
# process keeps only its own input strip. All processes see the same packet
# order. The nonblocking send and receive have matching partners and each
# side waits before advancing, so tag zero suffices on this communicator.
def execute(placed, inputs, comm=None):
    rank = None if comm is None else comm.rank
    storage = {
        i: np.empty(placed.scratch.capacity)
        for i in range(len(placed.group.members))
        if rank is None or i == rank
    }
    outputs = {}
    run = Schedule(smooth).compiled()
    for work in placed.work:
        target = work.worker.index
        for move in work.copies:
            source = move.source.index
            if rank is None or rank == source:
                data = np.array([inputs[c.index[0]] for c in move.cells])
                if rank is not None and move.remote:
                    comm.Isend(data, dest=target, tag=0).Wait()
            if rank is None or rank == target:
                if rank is not None and move.remote:
                    data = np.empty(len(move.cells))
                    comm.Irecv(data, source=source, tag=0).Wait()
                storage[target][list(move.offsets)] = data
        if rank is not None and rank != target:
            continue

        # Translation proof for this kernel. For outputs a through b, the
        # sorted input cells are exactly a-1 through b+1. Subtract a-1
        # from every index. Local positions 1 through b-a+1 now execute
        # the very same formula. A tile of width w needs at most w+2 slots.
        indices = [c.index[0] for c in work.tile.writes]
        cells = [c.index[0] for c in work.tile.reads]
        if (
            cells != list(range(indices[0] - 1, indices[-1] + 2))
            or cells[1:-1] != indices
        ):
            raise ValueError("expected contiguous outputs with one neighbor per side")
        x = storage[target][: len(cells)]
        y = np.empty_like(x)
        run(x=x, y=y)
        outputs.update(zip(indices, y[1:-1], strict=True))
    return outputs


def check(n=12, workers=2, width=3, comm=None):
    if comm is not None:
        workers = comm.size
    root = comm is None or comm.rank == 0
    x = np.arange(n, dtype=np.float64) ** 2 if root else None
    if comm is None:
        inputs = dict(enumerate(x))
    else:
        strip = (n + workers - 1) // workers
        pieces = None
        if root:
            pieces = [
                dict(enumerate(x[j * strip : (j + 1) * strip], start=j * strip))
                for j in range(workers)
            ]
        inputs = comm.scatter(pieces, root=0)
    modes = (False, True) if comm is None else (True,)
    for remote in modes:
        placed = place(n, workers, width, distributed=remote)
        output = placed.lower(lambda p: execute(p, inputs, comm))
        pieces = [output] if comm is None else comm.gather(output, root=0)
        if root:
            # Check coverage independently, including any empty strips.
            ids = sorted(i for piece in pieces for i in piece)
            assert ids == list(range(1, n - 1))
            result = x.copy()
            for piece in pieces:
                for i, value in piece.items():
                    result[i] = value
            expected = x.copy()
            expected[1:-1] = 0.25 * (x[:-2] + 2 * x[1:-1] + x[2:])
            np.testing.assert_array_equal(result, expected)
            np.testing.assert_array_equal(serial(x), expected)
            count = sum(len(m.cells) for w in placed.work for m in w.copies if m.remote)
            print("Values from peers", count, "Result", result)


def walkthrough():
    plan = place(12).schedule
    for i in (5, 6, 10):
        yield plan.explain(point={"i": i}, sizes={"n": 12})


def timelines():
    yield "Shared input", place(12)
    yield "Distributed input", place(12, distributed=True)


def implementation():
    placed = place(12, distributed=True)
    return {
        "Samples obtained from peers": ", ".join(
            str(c) for w in placed.work for m in w.copies if m.remote for c in m.cells
        ),
        "Scratch per worker": f"{placed.scratch.capacity} reusable doubles.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpi", action="store_true")
    args = parser.parse_args()
    if args.mpi:
        from mpi4py import MPI

        check(comm=MPI.COMM_WORLD)
    else:
        check()
