# Step 20 · Stream image strips

[All walkthroughs](showcases.md) · [Previous · Transpose a detector tile](step-19.md) · [Next · Match signal templates](step-21.md)

A camera delivers a long image in strips. Even in the dark, some columns
consistently report a small signal. Subtract that column's dark reading
from every pixel. Can the next strip arrive while the current one is
being corrected?

Run `python step_20.py` with a C compiler. One background thread copies
the strips. The main thread calls a compiled kernel. You can see how
the order changes without a GPU.

## Why two slots?

With one slot the camera has to wait for the correction to finish before
overwriting the strip. With two slots the first copy and the first
correction still need to happen in order, but the second copy can start
sooner. This is **double buffering**.

```text
Slot A      Copy 0 → Read 0    Copy 2 → Read 2
Slot B               Copy 1 → Read 1    Copy 3 → Read 3
```

```python
import numpy as np
from examples.steps.step_20 import stream

raw = np.arange(54.0).reshape(9, 6)
bias = np.arange(6.0) / 4
for stages in (1, 2):
    image = stream(raw, bias, height=2, stages=stages)
    np.testing.assert_array_equal(image, raw - bias)
```

Nine rows make four full strips and a final strip of one row. The file
only reads the active rows of a slot. In the column loop `split` makes
groups of four and `simd` allows the compiler to update independent
columns together. Six columns leave a final group of two.

<div id="trace"></div>

Compare **1 slot** with **2 slots**. Advance until the first wait.
With two slots the second copy has already started. The timeline shows
a permitted event order. The amount of overlap depends on the runtime.

## Replace the copy mechanism

`Rotation(stages=2, slots=2).run(count, issue=issue, consume=consume)`
asks for two functions. Both receive the strip number and its slot.

- `issue` starts a copy and returns a `concurrent.futures.Future`.
  Complete it only when the destination is readable.
- `consume` finishes reading the strip before returning. If the consumer
  launches asynchronous work it must wait for that work here too.

Slot `p % 2` holds strip `p`. Before issuing strip `p + 2`, the runner
has waited for and consumed strip `p`. The final iteration consumes the
last filled slot without starting an extra copy. On failure the runner
waits for outstanding copies before returning control.

The caller must give each slot independent storage and keep the sources
stable. The [rotation plan](staging.md) can also describe cooperative
device copies. [Step 04](step-04.md) shows the barriers needed when
different workers read and fill the same physical memory.
