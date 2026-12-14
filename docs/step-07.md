# Step 07 · Smooth a line of sensors

[All walkthroughs](showcases.md) · [Previous · Integrate rays](step-06.md) · [Next · Decide when to stop](step-08.md)

To quiet a noisy reading, average it with its neighbors. Give the
middle reading twice the weight of either neighbor. Copy the two ends
unchanged. Run `python step_07.py` with a C compiler to compare a serial
loop with two simulated workers.

## Draw the boundary

With twelve sensors, give each worker six positions. Let it process
three at a time. For outputs 3, 4 and 5, the first worker needs five
inputs. One lives across the boundary.

```text
worker            0         |      1
sensor    0  1  2  3  4  5  | 6  7  8  9 10 11
writes             *  *  *  |
reads           +  +  +  +  | +
```

```python
from examples.steps.step_07 import place

shared = place(12)
distributed = place(12, distributed=True)
for tile in distributed.work:
    for move in tile.copies:
        if move.remote:
            print(move.cells)
```

Only readings 6 and 5 cross the boundary, one in each direction.
Choose **Distributed input** to inspect a message. Follow its data,
the order of operations and the reasons for that order. Compare with
**Shared input** where either worker can read any sensor directly.

<div id="trace"></div>

## Which choices belong to the schedule?

In `place`, `split(i, strip)` gives a strip number and a position inside
it. `split(i.inner, width)` groups those positions into smaller tiles.
`partition` uses the two group numbers and the actual reads and writes
to find the work. `assign` chooses who computes it. `owner` says where
the original samples live. Each worker reuses `width + 2` scratch slots,
enough for a full tile and both neighbors.

Try `place(13, workers=3, width=2, distributed=True)`. The final strip
is short. The plan enumerates only real accesses at the supplied sizes.
It assumes distinct outputs and immutable inputs with affine indices
(indices built using fixed coefficients). It can be expensive on large
grids. The example initializes the untouched ends separately.

## Run on separate processes

With MPI and mpi4py, run `mpiexec -n 2 python step_07.py --mpi`.
The example's `execute` adapter reads the same plan, pairs sends with
receives and waits before reusing storage. Its explicit ordering makes
it easy to check. It leaves room to [overlap work and messages](step-05.md).
The protocol checks cover the modeled actions. Compare the output too,
since the adapter is ordinary Python. See [placement and memory](hierarchy.md).
