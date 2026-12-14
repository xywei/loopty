# Step 05 · Exchange rows once for two updates

[All walkthroughs](showcases.md) · [Previous · Fuse GPU outputs](step-04.md) · [Next · Integrate rays](step-06.md)

Two workers smooth a grid. Each owns half the rows. Along the dividing
line, one worker needs a row from the other. Can they keep working for
two steps after exchanging messages just once?

[Save the complete example](../examples/steps/step_05.py) and run
`python step_05.py` with Loopty, Lanky, NumPy and a C compiler. This checks
the schedule for two workers and runs one worker with simulated neighbors.
The MPI commands below run both workers.

## Follow one number

Each cell gets half its own value and a quarter from each vertical
neighbor. The same small pattern, repeated at every cell, is a **stencil**.
Rows wrap around from bottom to top.

```text
     4      ×  ¼
     8      ×  ½      →    6
     4      ×  ¼
```

The second update needs three results from the first update. Together
those depend on five original rows. Look at the top edge of a worker's
stripe. To produce its first row after two updates, it needs the first
three rows of its stripe plus two rows from the previous worker.

```text
Local row       -2    -1     0     1     2
Start            ●     ●     ●     ●     ●
First update           ●     ●     ●
Second update                ●
```

The copied rows outside the stripe form a **halo**. Each worker (an MPI
*rank*) sends two rows to each neighbor in one exchange. A one-row halo
would require a second exchange in the middle. Both approaches transfer
the same number of values.

## Why two extra rows on each side are enough

Number the owned rows from 0 through `n-1`. With a halo on each side,
the initial local grid agrees with the global grid from row −2 through
`n+1`. Wherever three consecutive rows agree, their middle row agrees
after one update. Apply that argument twice.

| After | First correct row | Last correct row | What the rank computes |
| --- | ---: | ---: | --- |
| Exchange | −2 | n+1 | Nothing yet |
| First update | −1 | n | Owned rows plus two extra rows |
| Second update | 0 | n−1 | Exactly the owned rows |

This trades two rows of extra arithmetic for one fewer exchange. You can
apply the same argument to wider halos and more updates, provided the
neighbors supply every required row.

## Read the two schedules

Choose **Execution · Overlap** and advance to `inner0`. The list shows which buffers the requests still hold. Compare with **Execution · Wait first**. Both use the [same protocol checks as local copies](hierarchy.md).

<div id="trace"></div>

Inside each rank, the `smooth` kernel writes a new array from three
shifted views of the old one. Each output cell has a single writer and
the inputs stay unchanged during the call.

```python
from examples.steps.step_05 import smooth
from loopty import Schedule

plan = Schedule(smooth).simd(smooth.j).with_host_isa(contract=False)
```

1. `Schedule(smooth)` starts from the Python definition.
2. `simd(smooth.j)` lets the compiler process adjacent columns together.
   Loopty checks that one column never needs a result from another.
3. `with_host_isa(contract=False)` targets the current CPU and keeps
   multiplication and addition separate.

Between ranks, we can choose **when to wait**. The interior rows need
only local data. Move the wait past those rows to give communication
time to make progress. The first and last strips still need the halo.

```text
Wait first    Post → Wait     → Interior → Edge strips → Second update
Overlap       Post → Interior → Wait     → Edge strips → Second update
```

The file builds each rank's events with `Protocol.then`. Composing
fragments keeps the send/receive pairs, original memory effects and
request limits. A send may still be reading its source. A receive may
still be writing its destination. The wait ends these obligations.

From the directory containing the downloaded file, try an illegal edit.

```python
from examples.steps.step_05 import schedules
from loopty.stdlib.synchronization import delay

serial, overlap = schedules(2)
print(serial.check().states, overlap.check().states)  # 49 and 57
try:
    overlap.transform(delay("wait0", until="edges0"))
except ValueError as error:
    print(error)
```

The diagnostic names the read of `top0` that could run before its data
arrives. Moving the wait past the interior is safe. Moving it past the
edge strips is unsafe.

## What happens when the queue fills?

The example gives each rank four request slots. Each post borrows a slot
until the explicit wait. Set rank 0's capacity to three.

```python
from examples.steps.step_05 import exchange
from loopty.stdlib.progress import Credits

pool = Credits("slots", 3, ("north0", "south0", "up0", "down0"))
result = exchange(2).limited(pool).check()
print(result.prefix)
print(result.blocked[0])
```

The fourth post needs a slot. Only the wait can free one, and it comes
after the fourth post. The [checker](../src/loopty/stdlib/progress.py)
returns a shortest path to deadlock. With bounds attached it explores
all reachable sets of completed events until it finds a deadlock or
exhausts the states. A search exceeding `max_states` raises an error.

These are modeled handle limits with blocking allocation. They describe
a particular queue discipline. An MPI implementation can manage its own
resources differently. The checker assumes fixed message pairs and
one-shot events. The example checks the proposed order. Correct tags,
buffer views and MPI calls remain the responsibility of the code that
implements it. See [the smaller exchange](progress.md) for the distinction
between memory safety and progress.

## Reuse a pair of buffers

The same checks apply to a pipeline. Suppose three receives target
slots 0, 1 and 0 in that order. With two request handles, delaying
the first wait until after the second post lets both transfers run
at once. Delaying it past the third post would write slot 0 while
the first receive still owns it. With just one handle, even the
second post could stall. The [double buffering test](../tests/test_rendezvous.py)
exercises both failures. A free request handle and a free destination
are separate requirements.

## Measure the trade

The table shows warm microseconds per **two updates**, including
communication and Python calls, for two ranks on one CPU host with one
core each. The observed winner used persistent MPI requests and one
contiguous loop over the whole first update. It saved **36%** at the
smaller size. At the larger size the difference was 1.8%, small enough
to warrant further runs before relying on it.

| Implementation | 32 × 64 per rank | 128 × 4,096 per rank |
| --- | ---: | ---: |
| Two one-row exchanges with Sendrecv | 32.755 | 1,616.697 |
| One two-row exchange with Sendrecv | 25.042 | 1,598.813 |
| One exchange with persistent requests | **21.075** | **1,588.379** |
| Split interior and edges, wait first | 33.857 | 1,610.926 |
| Split interior and edges, overlap | 34.438 | 1,612.631 |

A second run of the downloadable file took 20.29 versus 33.20 µs
for persistent requests and two exchanges on the small case, and
1,598.10 versus 1,620.00 µs on the large case.

The first two rows isolate the deeper halo with blocking calls. The
third binds MPI buffers once and restarts the requests each time.
Comparing the last two isolates the wait placement. On this system
overlap did not offset the cost of splitting the work into extra calls.
A network or MPI implementation with different progress behavior can
change that trade.

Install mpi4py with a matching MPI runtime. The measurements used Open MPI
6.0.0rc2 and the binding option below.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
mpiexec --bind-to core -n 2 python step_05.py --mpi --rows 32 --width 64 --rounds 31 --batch 100
mpiexec --bind-to core -n 2 python step_05.py --mpi --rows 128 --width 4096 --rounds 31 --batch 8
```

Each variant first checks its stripe against two NumPy updates of the
entire periodic grid with relative and absolute tolerances of `1e-14`.
Each timed batch repeats the same two-step problem on fixed input. The
code shuffles the order per round and reports the median of the slower
rank's time per call. Compilation, setup and validation happen outside
the timed region.

## What changed across two machines?

We ran one rank per machine with MPICH 5.0.2 and mpi4py 4.1.2.
`--separate-nodes` asks MPI to form groups that can share memory and
rejects a placement if any group has more than one rank. Replace the
host names with two machines in your allocation. Give each rank one core.

```sh
mpiexec -hosts host-a,host-b -n 2 python step_05.py --mpi --separate-nodes --rows 32 --width 64 --rounds 31 --batch 100
mpiexec -hosts host-a,host-b -n 2 python step_05.py --mpi --separate-nodes --rows 128 --width 4096 --rounds 31 --batch 8
```

Each entry gives the first run and a repeat in microseconds. We added
the placement check for the repeat. The grid sizes are per rank.

<!-- timing Two ranks on separate machines · first run / repeat -->
| Schedule | 32 × 64 | 128 × 4,096 |
| --- | ---: | ---: |
| Two exchanges | 203.68 / 210.73 | 1,849.59 / 1,777.44 |
| One exchange | 116.53 / 119.87 | 1,655.88 / 1,615.92 |
| Persistent | 90.31 / 88.08 | 1,509.15 / 1,494.44 |
| Wait first | 105.53 / 103.26 | 1,533.62 / 1,510.05 |
| Overlap | 94.83 / 93.01 | 1,474.57 / 1,455.18 |

The small grid favors reusing requests and keeping the computation
together. In the repeat this saved 122.65 µs per pair of updates, a
2.39× speedup. On the larger grid, doing interior work while messages
were in flight saved about 55 µs compared with waiting first. Only
that last comparison isolates the effect of moving the wait.
