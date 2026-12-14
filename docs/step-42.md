# Step 42 · Place data

[All walkthroughs](showcases.md) · [Previous · Choose GPUs under a deadline](step-41.md) · [Next · Choose a device](step-43.md)

A detector measures every sample twice. Two workers share the job of
averaging each pair. East can now handle two more samples. Which rows
should cross the network?

| Global rows | Before | After | Action |
|---|---|---|---|
| 0 through 3 | west | west | Keep |
| 4 and 5 | west | east | Send 32 bytes |
| 6 through 9 | east | east | Keep |

`redistribute` walks the boundaries of two partitions. Each time a
boundary appears in either partition, compare the old and new owners.
Only a change of owner requires a packet. Run this from the checkout.

```python
from examples.steps.step_42 import move

plan = move()
assert [c.rows for c in plan.copies] == [slice(4, 6)]
assert plan.peak_bytes == {"west": 96, "east": 96}
```

Each pair takes 16 bytes. West keeps six pairs until delivery finishes.
East holds four local pairs plus the two arrivals. The check covers
raw records. Budget extra space for results, packing or network buffers.
A missing directed link or insufficient capacity stops the plan.

<div id="trace"></div>

Follow rows 4, 5 and 6, then inspect the one handoff. Each mean reads
only its own pair, so changing workers preserves the result. The file
simulates two workers locally, checks every output was written once
and compares with NumPy. Run `python step_42.py` with Loopty, Lanky,
NumPy and a C compiler.
