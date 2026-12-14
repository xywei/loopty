# Step 30 · Recover a lost batch

[All walkthroughs](showcases.md) · [Previous · Place work on devices](step-29.md) · [Next · Sum opposing forces](step-31.md)

A freezer logs temperature in sixteenths of a degree Celsius. The
desk computer sends five readings to a laptop for conversion. The
laptop lid closes before the reply arrives. Did the calculation run?
Does it matter?

Run `python step_30.py` with a C compiler. The first run gets a reply.
The second discards a completed reply to simulate losing it. With a
[trusted worker](step-25.md) running this file you can also try
`python step_30.py --ssh lab`. There is no need to disconnect a machine.

## Keep the original input

Divide a raw reading of −320 by 16 to get −20 °C. The conversion has
no side effects. Retrying with the original reading gives the same
answer even if the laptop already computed it.

```text
Original records    0 1 2   3 4 5 6 7
First attempt       desk    laptop
Reply               saved   lost
Retry                       desk
```

Select **First attempt** to follow the expected replies. The timeline
assumes both workers stay connected. The program demonstrates how to
recover when that assumption fails.

<div id="trace"></div>

## Choose a backup explicitly

```python
import numpy as np
from examples.steps.step_30 import recover

def disconnected(x):
    x[:] = 0
    raise ConnectionError("link closed")

raw = np.arange(-320., -312.)
np.testing.assert_array_equal(recover(raw, disconnected), raw / 16)
```

Each worker receives a private copy, so losing the laptop's partly
modified buffer is harmless. The desk keeps its first three answers
and converts only the five missing readings.

By default a failed batch raises an exception. For independent, pure
work pass `reschedule=backup` to `Batch.run`. The function receives
the failed worker name, the original slice and a tuple of remaining
workers, including any idle backups with implementations. Choose a
name that can handle that slice or raise an exception. The example
chooses the desk.

## What recovery guarantees

- The coordinator waits for the first round to finish. It retries lost
  intervals one by one, using fresh copies of the original input.
- A `ConnectionError` or `TimeoutError` retires that worker for this
  batch. Every retry failure of this kind shrinks the set of choices.
  Configure deadlines on the communication adapters themselves.
- An invalid result or a computation error reported directly by an
  adapter aborts the batch. If no backup remains, the batch fails.
- A successful batch returns one result per input, in order. A
  computation might have run twice. Keep operations such as sending
  an alarm, charging a customer or incrementing a shared counter out
  of the retried function.

The coordinator needs the original readings throughout. For data
kept only on the lost worker, first arrange a surviving copy or a
way to reconstruct it.
