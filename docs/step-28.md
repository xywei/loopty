# Step 28 · Stream satellite strips

[All walkthroughs](showcases.md) · [Previous · Keep data on workers](step-27.md) · [Next · Place work on devices](step-29.md)

A satellite sends an image in strips. One computer corrects the detector
offset. The other converts the corrected readings to brightness. Can we
receive the next strip while we process this one?

Run `python step_28.py` with a C compiler. It uses two threads on one
machine. With a [configured SSH worker](step-25.md) running this file,
try `python step_28.py --ssh lab`. The coordinator needs only one connection.

## Divide the work

The detector reads 32 counts even in the dark. The worker subtracts 32.
The coordinator divides the answer by 512 so that a reading of 544
means a brightness of 1. In this example a return trip includes sending
the raw measurements out and receiving the corrected strip back.

```text
Reading                  544
Worker   subtract 32     512
Desk     divide by 512     1
```

The two steps for one reading must happen in that order. Each strip
is independent of the other strips. This means the link can be busy on
strip B while the desk handles strip A.

```text
Time       1          2          3          4
Link       Fetch A    Fetch B    Fetch C
Desk                  Scale A    Scale B    Scale C
```

The diagram assumes equal durations for illustration. Real requests
take different times. A slow reply will make the desk wait.

## Set a bound

```python
import numpy as np
from examples.steps.step_28 import detector, image

raw = np.arange(25.0).reshape(5, 5) * 32
worker = detector()
for depth in (1, 2):
    result = image(raw, worker, height=2, stages=depth)
    np.testing.assert_array_equal(result, (raw - 32) / 512)
```

Five rows make two strips of two and one final row. The code flattens
each strip for transmission. Its index order is preserved on the way
back. The scale kernel groups pixels in fours, so a ten-pixel strip
ends with two active positions. The small integer readings and division
by a power of two allow an exact check.

<div id="trace"></div>

Compare **1 in flight** and **2 in flight**. Each copy represents a
complete request and reply. With two slots the second request can be
queued before the first reply has been consumed.

## Reuse the pattern

`Rotation(2, 2).prefetch(count, fetch=fetch, consume=consume)` calls
`fetch(i)` on one background thread. The caller runs `consume(i, reply)`
in order. Each reply needs independent storage until consumption
finishes. At most two strips are outstanding, including queued requests.
The runner drains accepted requests if an operation fails.

For a trivial per-pixel formula like this one, sending data over the
network can cost more than doing both operations at the desk.
[Step 22](step-22.md) explores that tradeoff. Use the same pattern
when the remote processing is expensive or the sensor data already
lives at the worker.
