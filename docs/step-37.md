# Step 37 · Exchange boundary temperatures

[All walkthroughs](showcases.md) · [Previous · Keep a simulation resident](step-36.md) · [Next · Stream a recording from disk](step-38.md)

Two rods sit side by side. Both ends of each rod touch a cold bath at
zero degrees. Heat a spot near the middle and watch the heat spread.
Each column stores one rod, with eleven temperatures down its length.
At each tick an interior position keeps half its temperature and takes
one quarter from each neighbor.

Run `python step_37.py` with a C compiler. The second worker runs locally
by default. Pass `--ssh lab` to use a [configured worker](step-33.md).

## What has to cross the cut?

Split the rods just after position 5. To update position 5, the desk
needs the old temperature at 6. To update 6, the lab needs the old
temperature at 5. Each borrows one row containing both rods. Such a
borrowed border is called a **halo**.

```text
Position      0  1  2  3  4  5 | 6  7  8  9 10
Desk owns     ●  ●  ●  ●  ●  ● | ○
Lab owns                     ○ | ●  ●  ●  ●  ●
                            borrowed rows
```

Loopty follows the array reads for every owned position symbolically,
subtracts the rows already present and looks up who owns the rest.
Try positions 5 and 6 in the loop split below. Compare them with 9,
whose neighbors are both on the lab side.

<div id="trace"></div>

## Run eight ticks

Try this from a checkout. The two worker names, the cut and the number of
ticks are choices. The formula determines what each worker must send.

```python
import numpy as np
from examples.steps import step_37
from loopty.stdlib.distributed import advance
from loopty.stdlib.workers import Worker

print(step_37.implementation())  # Show the two sets of borrowed cells.
x = np.zeros((11, 2))
x[5, 0], x[6, 1] = 1.0, 2.0
with Worker(step_37.__file__).connect() as lab:
    y = advance(step_37.diffuse, x, steps=8, workers=(None, lab), cuts=(0, 6, 11))
print(y[5:7])
```

Each worker keeps its strip between ticks. The coordinator relays the
requested rows. All reads use the previous tick, even when one side
finishes early. Once both updates finish, the old strips can be released.
Each interior calculation thus uses the same three numbers as a single
whole-array update. The kernel skips the ends, which stay zero in every
fresh output. Starting with identical temperatures, this argument repeats
for every tick. The script checks all 22 values against NumPy.

## Count the traffic

| Array payload | Sent to lab | Returned by lab |
| --- | ---: | ---: |
| Five rows at start or finish | 80 B | 80 B |
| One row each way for eight ticks | 128 B | 128 B |
| Three 64-bit control integers per tick | 192 B | 0 B |
| Total | 400 B | 208 B |

The control integers select the requested interval and where to insert
the borrowed row. The counts exclude transport headers. The same control
cost applies to a row of thousands of rods.

`advance` accepts one input and one output of the same type under the
[automatic splitting rules](step-35.md). Requested boundaries must form
contiguous whole rows. Omit `cuts` for a balanced row count or give
nondecreasing boundaries, one interval per worker. Choose initial boundary
temperatures explicitly. Any cells left unwritten start at zero on the
next tick.
