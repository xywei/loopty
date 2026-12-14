# Step 36 · Keep a simulation resident

[All walkthroughs](showcases.md) · [Previous · Distribute a kernel](step-35.md) · [Next · Exchange boundary temperatures](step-37.md)

A heater warms the center of a metal plate. At each update we inject
heat, then spread it to the neighbors. The heater stays in the same
place. Can we send its settings once, run two different kernels
repeatedly and download only the final temperatures?

Run `python step_36.py` locally or add `--ssh lab` for a
[configured worker](step-33.md). The example starts with a cold plate
seven rows high and nine columns wide.

## Two operations per update

```text
plate ──┐
        ├── heat ──► hot ──► spread ──► next plate
source ─┘                                  │
  │                                        │
  └──────────── use again ◄────────────────┘
```

First add one unit at the center. Next each interior point keeps half
its temperature and takes one eighth from each of its four neighbors.
After the first update the center is 0.5 and its four neighbors are
0.125 each. The outer edges stay at zero.

While spreading, every point needs its neighbors' **old** values.
Separate input and output arrays preserve them. The schedule visits
rectangles of two rows and four columns. Choose **Two updates** below
to see the order that lets the second kernel use the first result.

<div id="trace"></div>

## Try a single update

```python
import numpy as np
from examples.steps import step_36
from loopty.stdlib.workers import Worker

source = np.zeros((7, 9))
source[3, 4] = 1
plate = np.zeros_like(source)

with Worker(step_36.__file__).connect() as w:
    hot = w.invoke("heat", plate, source, keep=True)
    assert w.received_bytes == 0
    assert hot.shape == (7, 9)
    result = w.invoke("spread", hot)
    w.release(hot)

assert result[3, 4] == 0.5
```

`keep=True` returns a handle. Only a small acknowledgement and array
description come back. You can pass the handle to another operation
in the same session. Inputs are isolated, so even an operation that
changes its arguments cannot overwrite a retained input.

## Let the plan manage storage

In the downloaded file, `simulation(5)` describes ten events.
Each event names the worker, its inputs in argument order and its
outputs in return order. A separate mapping binds events to registered
functions. The following snippet uses the same arrays as above.

```python
from loopty.stdlib.workers import resident

graph, operations = step_36.simulation(5)
with Worker(step_36.__file__).connect() as w:
    run = graph.lower(resident(w, operations, outputs=("plate",)))
    start, heater = w.put(plate), w.put(source)
    final = run(plate=start, source=heater)["plate"]
    result = w.get(final)
    for handle in (start, heater, final):
        w.release(handle)

assert result[3, 4] == 1.32763671875
```

The adapter walks the events backwards to find the last use of each
intermediate. For instance, `hot` can be released once `spread` finishes.
Each new write gets fresh storage. The caller still owns the original
inputs and the requested results.

The coordinator sends commands for each operation. Numeric data stays
on the worker between calls. For five updates, 1,008 bytes of arrays go
out and 504 bytes return. This count excludes control traffic. With
high network latency, group work into fewer commands where possible.

This adapter handles synchronous events on one worker. The execution
plan checks ordering. The author must bind the intended operations
and choose the correct argument order. The example compares the
whole result against five separate NumPy updates. For a plate split
across workers, continue to [Step 37](step-37.md).
