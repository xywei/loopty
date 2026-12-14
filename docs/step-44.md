# Step 44 · Partition a dataset

[All walkthroughs](showcases.md) · [Previous · Choose a device](step-43.md) · [Next · Share a link](step-45.md)

Five vibration sensors record seven samples each. A quiet sensor reads 8.
Which sensor saw the most vibration? Subtract 8 from each reading, square
the difference and add the squares for each sensor. A positive spike and
a negative spike both contribute energy.

Run `python step_44.py` with a C compiler. A child process serves as the
second worker. Add `--ssh lab` to use a [configured worker](step-33.md).

## Keep two computations together

The first kernel, `center`, subtracts 8 independently at every cell. This
is called a **map**. The second, `energy`, converts a row of differences
into a single number. Combining several values into one is a **reduction**.

Suppose one worker can fit only three sensors and four samples at a time.
Cut the dataset in both directions. Each rectangle is one request. The
first worker runs A while the second runs B. Then they run C and D.

```text
                  Samples
            0  1  2  3 │ 4  5  6
Sensor 0    A  A  A  A │ B  B  B
       1    A  A  A  A │ B  B  B
       2    A  A  A  A │ B  B  B
           ────────────┼─────────
       3    C  C  C  C │ D  D  D
       4    C  C  C  C │ D  D  D
```

Follow the last reading in the loop split. Sensor 4 and sample 6 land
in D at local row 1 and column 2. Try samples 3 and 4 for sensor 0 to
see the transition from A to B.

<div id="trace"></div>

## Run the pair

Try this in a checkout. Each worker compiles the same chain and feeds
the output of `center` directly to `energy`. You can inspect the chosen
slices independently with `blocks`.

```python
import numpy as np
from examples.steps import step_44
from loopty.stdlib.partitions import TileProgram, blocks
from loopty.stdlib.workers import Worker

x = np.arange(35.0).reshape(5, 7) % 16
program = TileProgram(step_44.center, step_44.energy)
print(list(blocks(x.shape, (3, 4))))
with Worker(step_44.__file__).connect() as peer:
    y = program.run(x, block=(3, 4), workers=(None, peer), reassociate=True)
np.testing.assert_array_equal(y, [203, 56, 275, 28, 275])
```

Sensors 2 and 4 tie. For sensor 0 the first four squares sum to
64 + 49 + 36 + 25 = 174. The last three sum to 16 + 9 + 4 = 29.
The coordinator adds these partial results to obtain 203. Each reading
belongs to exactly one rectangle. Every rectangle uses the same
subtraction and square as the original computation.

The peer receives 15 readings in B and D, or 120 bytes. It sends back
five partial sums, or 40 bytes. These counts exclude protocol overhead.
The intermediate differences stay on the worker. In your own trusted
script use `program.serve(__file__)` in its worker branch.

## Decide whether to split a sum

Adding partial results changes the parentheses in the sum. Floating-point
rounding can then change the answer. Here each square is a whole number
at most 64, and every partial sum is at most 448. All are represented
exactly in double precision. That justifies `reassociate=True` for this
dataset.

To keep the original sum order, use `block=(3, 7)` and omit
`reassociate`. Each worker now receives complete sensor rows. A kernel
declared exact always requires an unsplit reduction.

`TileProgram` accepts a chain of single-input, single-output pointwise
kernels, optionally ending in a sum over the last axis. Each dimension
needs its own symbolic extent. Split sums use double-precision outputs.
Blocks run in row-major order, one per worker per round. Replies are
combined in that order regardless of completion time. Both the original
array and the final output must fit on the coordinator. For dependencies
between neighboring cells see [Step 37](step-37.md).
