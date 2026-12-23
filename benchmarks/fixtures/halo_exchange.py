"""halo exchange. Exchange rows once for two updates of a periodic grid.

Save this file anywhere. Install Loopty with the matching Lanky release,
NumPy and a C compiler. Run the small check first with Python alone.

    python halo_exchange.py
    mpiexec -n 2 python halo_exchange.py --mpi
mpiexec -n 2 python halo_exchange.py --mpi --rows 32 --width 64 --rounds 31 --batch 100

Only the last two commands need mpi4py and MPI. Each parallel process (rank)
owns a stripe. Give each rank one CPU core. No files or tuning data are read.
"""

from __future__ import annotations

import argparse
import random
import statistics

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.pipeline.effects import Event
from loopty.pipeline.execution import ExecutionPlan
from loopty.stdlib.progress import Credits, Protocol
from loopty.stdlib.synchronization import delay


# 1. Mathematics. A "stencil" updates each cell using the same small pattern
# of neighbors. Each column is independent. The row above the grid is its
# last row and the row below it is its first. Use a fresh output at each
# step so every cell sees its neighbors at the same instant.
def reference(grid):
    for _ in range(2):
        north = np.roll(grid, 1, axis=0)
        south = np.roll(grid, -1, axis=0)
        grid = (north + 2.0 * grid + south) * 0.25
    return grid


# Fin means a finite range of indices. The four 2-D arrays have the same
# shape. Three are read-only views of the input, shifted by one row.
@kernel
def smooth(
    north: Arr[Fin[h], Fin[w], Real],
    center: Arr[Fin[h], Fin[w], Real],
    south: Arr[Fin[h], Fin[w], Real],
    out: Arr[Fin[h], Fin[w], Real],
):
    for i, j in out.dom:
        out[i, j] = (north[i, j] + 2.0 * center[i, j] + south[i, j]) * 0.25


# 2. Proof of the change in communication.
#
# Number one rank's rows [0, n). A "halo" is a copy of neighboring rows.
# A usual two-step algorithm exchanges one halo row on either side twice.
# Instead, exchange TWO rows on each side once.
#
#      time 0      [-2, n+2)   input including two halos on each side
#      time 1      [-1, n+1)   compute two redundant rows in total
#      time 2      [ 0, n  )   return exactly the rows owned by this rank
#
# At time zero all these rows equal the periodic reference by the exchange.
# Shrinking an interval by one at each end leaves all three arguments of
# each retained output inside the old interval. Induction gives the same
# output as two global updates. The grouping of additions is unchanged.
#
# Split time 1 once more. Rows [1,n-1) use only [0,n). They can run while
# messages are in flight. The two strips [-1,1) and [n-1,n+1) need the halos.
# These three sets partition [-1,n+1) exactly for n >= 3. Waiting before
# computing the strips guarantees their halos have arrived.
def exchange(size):
    """Describe the two-row exchange. Event names include the owning rank."""
    if size < 2:
        raise ValueError("use at least two ranks")
    plan = Protocol(ExecutionPlan(()))
    for r in range(size):
        up, down = (r - 1) % size, (r + 1) % size
        agent = str(r)

        # Each send borrows local data for reading. Each receive has
        # exclusive write access to a different halo until wait completes.
        requests = (
            Event(f"north{r}", agent, writes=(f"top{r}",), asynchronous=True),
            Event(f"south{r}", agent, writes=(f"bottom{r}",), asynchronous=True),
            Event(f"up{r}", agent, reads=(f"local{r}",), asynchronous=True),
            Event(f"down{r}", agent, reads=(f"local{r}",), asynchronous=True),
        )
        # Our top two rows fill the upper rank's bottom halo, and vice versa.
        # Pairs can refer to later fragments. Check only after joining them.
        pairs = ((f"up{r}", f"south{up}"), (f"down{r}", f"north{down}"))
        posts = Protocol(ExecutionPlan(requests), pairs)
        work = (
            Event(f"wait{r}", agent, completes=tuple(e.name for e in requests)),
            Event(f"inner{r}", agent, reads=(f"local{r}",), writes=(f"mid{r}",)),
            Event(
                f"edges{r}",
                agent,
                reads=(f"local{r}", f"top{r}", f"bottom{r}"),
                writes=(f"rim{r}",),
            ),
            Event(
                f"finish{r}",
                agent,
                reads=(f"mid{r}", f"rim{r}"),
                writes=(f"out{r}",),
            ),
        )
        plan = plan.then(posts).then(Protocol(ExecutionPlan(work)))
    plan.check().require()
    return plan


def schedules(size):
    # 3. Change only the order of events. Moving a wait across a read of
    # its receive buffer would be illegal. The effect checker tests every
    # edit against the original conflicts. The progress checker also needs
    # both ends of each pair to post before either wait can complete.
    serial = exchange(size)
    # On two ranks we can exhaustively inspect the cross-rank interleavings.
    # Limit each rank to exactly four outstanding requests. In this model
    # the fifth post would block until a slot is returned by a wait.
    if size == 2:
        limits = [
            Credits(
                f"rank{r}",
                4,
                tuple(
                    e.name
                    for e in serial.plan.events
                    if e.agent == str(r) and e.asynchronous
                ),
            )
            for r in range(size)
        ]
        serial = serial.limited(*limits)
        serial.check().require()
    overlap = serial.transform(
        *(delay(f"wait{r}", until=f"inner{r}") for r in range(size))
    )
    return serial, overlap


def local_schedule():
    # 4. Implement the local arithmetic. Schedule holds changes to how
    # a kernel runs. SIMD asks the compiler to process neighboring columns
    # in one machine instruction. Iterations write distinct cells and only
    # read earlier time levels. Loopty checks the requested independence.
    # The host ISA picks the current CPU. Keep separate multiply and add.
    return Schedule(smooth).simd(smooth.j).with_host_isa(contract=False)


def prepare(old, mid, out):
    call = local_schedule().compiled()

    def bind(source, target):
        # prepare checks the shapes and runs once, then keeps the buffers
        # for repeated calls. All variants use this same compiled kernel.
        return call.prepare(
            north=source[:-2], center=source[1:-1], south=source[2:], out=target
        )

    return {
        "shallow": bind(old[1:-1], mid[1:-1]),
        "whole": bind(old, mid),
        "inner": bind(old[2:-2], mid[2:-2]),
        "top": bind(old[:4], mid[:2]),
        "bottom": bind(old[-4:], mid[-2:]),
        "finish": bind(mid, out),
    }


def exchange_rows(a, depth):
    """Views in the order north receive, south receive, send up, send down."""
    return a[:depth], a[-depth:], a[depth : 2 * depth], a[-2 * depth : -depth]


def variants(comm, old, mid, compute, plans, persistent):
    # 5. Lower only the exact plans constructed above.
    # In MPI mode both directions can have the same peer. Tags distinguish
    # data traveling up (1) from data traveling down (2).
    from mpi4py import MPI

    r = comm.rank
    up, down = (r - 1) % comm.size, (r + 1) % comm.size

    def blocking(a, depth):
        top, bottom, first, last = exchange_rows(a, depth)
        comm.Sendrecv(first, up, 1, bottom, down, 1)
        comm.Sendrecv(last, down, 2, top, up, 2)

    def twice():
        blocking(old[1:-1], 1)
        compute["shallow"]()
        blocking(mid, 1)
        compute["finish"]()

    def once():
        blocking(old, 2)
        compute["whole"]()
        compute["finish"]()

    # Persistent MPI requests reuse the same buffer bindings across calls.
    # Start them only after all four views are ready. Waitall completes all
    # of them before the halo is read or the requests are started again.
    top, bottom, first, last = exchange_rows(old, 2)
    persistent.extend(
        (
            comm.Recv_init(top, up, 2),
            comm.Recv_init(bottom, down, 1),
            comm.Send_init(first, up, 1),
            comm.Send_init(last, down, 2),
        )
    )

    def start():
        MPI.Prequest.Startall(persistent)

    def wait():
        MPI.Request.Waitall(persistent)

    # After the wait the complete input is available. The partition in
    # section 2 proves that fusing inner, top and bottom into one call
    # writes exactly the same cells with the same shifted arguments.
    # This variant pays for one call instead of three on the first update.
    def compact():
        start()
        wait()
        compute["whole"]()
        compute["finish"]()

    def split(protocol):
        actions = {
            f"wait{r}": (wait,),
            f"inner{r}": (compute["inner"],),
            f"edges{r}": (compute["top"], compute["bottom"]),
            f"finish{r}": (compute["finish"],),
        }
        local = [e for e in protocol.plan.events if e.agent == str(r)]
        # Startall implements the common prefix of four independent posts.
        expected = [f"{key}{r}" for key in ("north", "south", "up", "down")]
        assert [e.name for e in local[:4]] == expected
        steps = [start]
        for event in local[4:]:
            steps.extend(actions[event.name])

        def run():
            for step in steps:
                step()

        return run

    return {
        "two exchanges": twice,
        "one exchange": once,
        "persistent": compact,
        "wait first": split(plans[0]),
        "overlap": split(plans[1]),
    }


def measure(comm, runs, rounds, batch):
    from mpi4py import MPI

    # 6. Wall time of a warm batch, including communication and arithmetic.
    # The slowest rank determines elapsed time. Every rank independently
    # regenerates the same shuffled order so matching calls stay aligned.
    order = list(runs)
    rng = random.Random(17)
    samples = {name: [] for name in runs}
    for _ in range(rounds):
        rng.shuffle(order)
        for name in order:
            run = runs[name]
            comm.Barrier()
            begin = MPI.Wtime()
            for _ in range(batch):
                run()
            seconds = (MPI.Wtime() - begin) / batch
            samples[name].append(comm.allreduce(seconds, op=MPI.MAX))
    if comm.rank == 0:
        for name, times in samples.items():
            print(f"{name:>15} {statistics.median(times) * 1e6:.3f} us")


def check(rows=5, width=7, *, comm=None, rounds=0, batch=100):
    if rows < 3 or width < 1 or rounds < 0 or batch < 1:
        raise ValueError("need rows >= 3, width >= 1, rounds >= 0, batch >= 1")
    if rounds and comm is None:
        raise ValueError("use mpiexec and --mpi to time communication")
    rank, size = (0, 2) if comm is None else (comm.rank, comm.size)
    plans = schedules(size)
    # Keep the whole grid for checking only. Rank-specific data catches a
    # reversed exchange. Each rank owns separate input and output arrays.
    grid = np.random.default_rng(42).normal(size=(size * rows, width))
    stripe = slice(rank * rows, (rank + 1) * rows)
    expected = reference(grid)[stripe]
    old = np.zeros((rows + 4, width))
    old[2:-2] = grid[stripe]
    mid = np.zeros((rows + 2, width))
    out = np.zeros((rows, width))
    compute = prepare(old, mid, out)

    def simulate():
        compute["inner"]()
        old[:2] = grid[-2:]
        old[-2:] = grid[rows : rows + 2]
        compute["top"]()
        compute["bottom"]()
        compute["finish"]()

    handles = []
    try:
        runs = (
            {"simulated overlap": simulate}
            if comm is None
            else variants(comm, old, mid, compute, plans, handles)
        )
        for name, run in runs.items():
            # Invalidate old answers before each check. Benchmark repetitions
            # use the same initial stripe, each computing exactly two steps.
            old[:2] = old[-2:] = np.nan
            mid.fill(np.nan)
            out.fill(np.nan)
            run()
            # If a rank fails, all ranks exit before the next exchange.
            if comm is not None:
                passed = np.allclose(out, expected, rtol=1e-14, atol=1e-14)
                if not all(comm.allgather(passed)):
                    raise AssertionError(f"{name} disagrees with the periodic grid")
            else:
                np.testing.assert_allclose(out, expected, rtol=1e-14, atol=1e-14)
            if rank == 0:
                print("Checked", name)
        if rounds:
            measure(comm, runs, rounds, batch)
    finally:
        for request in handles:
            request.Free()


def walkthrough():
    plan = local_schedule()
    for i in (0, 2):
        yield plan.explain(point={"i": i, "j": 1}, sizes={"h": 4, "w": 3})


def timelines():
    serial, overlap = schedules(2)
    yield "Wait first", serial
    yield "Overlap", overlap


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpi", action="store_true")
    parser.add_argument(
        "--separate-nodes",
        action="store_true",
        help="require one rank per shared-memory domain (use with --mpi)",
    )
    parser.add_argument("--rows", type=int, default=5)
    parser.add_argument("--width", type=int, default=7)
    parser.add_argument("--rounds", type=int, default=0)
    parser.add_argument("--batch", type=int, default=100)
    args = parser.parse_args()
    world = None
    if args.mpi:
        from mpi4py import MPI

        world = MPI.COMM_WORLD
        # Ask MPI which ranks can share memory. Check collectively before
        # the first message, so a misplaced rank cannot strand its peer.
        if args.separate_nodes:
            local = world.Split_type(MPI.COMM_TYPE_SHARED)
            try:
                separate = world.allreduce(local.size, op=MPI.MAX) == 1
            finally:
                local.Free()
            if not separate:
                parser.error("expected one rank per shared-memory domain")
            if world.rank == 0:
                print(
                    "Verified separate shared-memory domains for", world.size, "ranks"
                )
    elif args.separate_nodes:
        parser.error("use --separate-nodes with --mpi")
    elif args.rounds:
        parser.error("use mpiexec and --mpi to time communication")
    check(args.rows, args.width, comm=world, rounds=args.rounds, batch=args.batch)
