# Step 27 · Keep data on workers

[All walkthroughs](showcases.md) · [Previous · Estimate when to offload](step-26.md) · [Next · Stream satellite strips](step-28.md)

Return to the hot rod from [Step 09](step-09.md). This time the
simulation runs on another computer. We want the final temperature
after 100 updates. Why carry every intermediate temperature home?

Run `python step_27.py`. Add `--ssh lab` for a [configured worker](step-25.md).

```text
Send every step        desk → worker → desk    100 times
Keep the state         desk → worker          once
                              ↻ 100 updates
                       desk ← worker          once
```

## Keep a handle

```python
import numpy as np
from examples.steps import step_27
from loopty.stdlib.workers import Worker

rod = np.zeros(1025)
rod[512] = 1.0
with Worker(step_27.__file__).connect() as worker:
    state = worker.put(rod)
    worker.apply("advance", state, repeat=100)
    result = worker.get(state)
    worker.release(state)
    print(result[512])
```

`state` identifies an array owned by this worker for the lifetime of
this connection. `apply` replaces its contents with the next result.
`get` copies the current array back. `release` frees the slot so
another upload can use the space. Exiting the session discards every
remaining slot. A handle from another session or a released slot is invalid.

## Count the bytes

A temperature takes eight bytes. The script counts the numeric payload
at the coordinator. With 1,025 points, a complete row takes 8,200 bytes.

| Strategy | Upload | Download | Total |
| --- | ---: | ---: | ---: |
| Round trip after every update | 820,000 B | 820,000 B | 1,640,000 B |
| Keep state for 100 updates | 8,200 B | 8,200 B | 16,400 B |

The second pattern moves **100 times less array data**. The count
excludes control messages, SSH framing and any copies on the worker.
It makes no prediction about elapsed time.

## What stays true?

Each update uses only the previous temperatures. Start from an identical
row and apply the same operation. The next row agrees, so induction
covers all 100 updates. Inside one update the input and output are
separate. The worker can visit points eight at a time without destroying
a neighbor's temperature. Follow points 7 and 8 across a group boundary.

<div id="trace"></div>

The script compares the final array with 100 NumPy updates.
If another machine needs a boundary reading after every update, that
dependency changes the plan. [Step 05](step-05.md) explains when
exchanging wider borders allows several local updates.
