# Step 35 · Distribute a kernel

[All walkthroughs](showcases.md) · [Previous · Process color images](step-34.md) · [Next · Keep a simulation resident](step-36.md)

Each apartment has an electricity meter. Subtract yesterday’s reading from
today’s to find out how much each household used. A row holds all three
apartments on one floor. Can two computers share the work?

Run `python step_35.py` with a C compiler. It starts a second process on
the same machine. Add `--ssh lab` to use a [configured worker](step-33.md).
Both ends compile the same Python kernel on their own hardware.

## Choose where to run

Try this in a checkout. The only change to the call is `workers=`.
Here `None` means the process running your program. The other entry is an
open connection to a worker.

```python
import numpy as np
from examples.steps import step_35
from loopty.stdlib.execution import evaluate
from loopty.stdlib.workers import Worker

start, end = step_35.readings()
usage = step_35.usage
here = evaluate(usage, start=start, end=end)
with Worker(step_35.__file__).connect() as peer:
    shared = evaluate(usage, start=start, end=end, workers=(None, peer))
np.testing.assert_array_equal(shared, here)
print(shared)
```

Five floors divide into two strips of three and two rows. The worker sees
the fourth floor as its first. Array indices start at zero.

| Floor index | Process | Row in process | Apartments |
| ---: | --- | ---: | --- |
| 0 | Here | 0 | 0, 1, 2 |
| 1 | Here | 1 | 0, 1, 2 |
| 2 | Here | 2 | 0, 1, 2 |
| 3 | Worker | 0 | 0, 1, 2 |
| 4 | Worker | 1 | 0, 1, 2 |

Follow floor 3 below. Splitting the loop into groups of three shows the
same change of coordinates. Switch to floor 2 to see the last local row.

<div id="trace"></div>

Each result uses just the two readings for the same apartment. Shifting
both input rows and the output row together preserves the subtraction.
Each floor belongs to one strip. Stacking the results in floor order
therefore produces the same array. The worker receives twelve numbers
and returns six. With eight bytes per number that is 96 bytes out and
48 bytes back, excluding protocol overhead. For this tiny input the point
is to check the split. Starting a worker costs more work than subtracting
fifteen pairs of numbers.

## Adapt a kernel

The script calls `serve_kernel(__file__, usage)` in its worker branch.
Use the same pattern with your own trusted script and kernel. The worker
accepts calls under a key derived from the kernel definition. No separate
implementation of the subtraction is needed.

Automatic splitting currently handles a bare `@kernel` with one direct
assignment to a fresh dense output. Arrays must have the same shape with
a symbolic row count. Reads may shift the row by a constant while keeping
other indices fixed. Loopty checks the translated write bounds for every
strip. For example, adding the floor number to the bill would give a
different answer on floor 3 after renumbering. Loopty rejects such a
formula. For custom schedules use the explicit [strip plan](step-18.md).
