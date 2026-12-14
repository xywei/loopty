# Step 45 · Share a link

[All walkthroughs](showcases.md) · [Previous · Partition a dataset](step-44.md) · [Next · Estimate deadline risk](step-46.md)

Two workers convert rainfall rates to totals for a quarter hour. Each
needs a 4 MB upload over the same 1 MB/s connection. Only one upload
can use the link at a time. Which goes first?

| Upload order | North ready | South ready | Both ready |
|---|---:|---:|---:|
| Separate links for comparison | 8 s | 12 s | 12 s |
| North first | 8 s | 16 s | 16 s |
| South first | 12 s | 12 s | 12 s |

South takes seven seconds to compute and north takes three. Each reply
takes one second over an independent connection. Start south first and
north's four-second upload fits inside south's computation.

```python
from examples.steps.step_45 import estimate

plans = estimate()
assert plans["north first"].seconds == 16
assert plans["south first"].seconds == 12
print(plans["north first"].path)
```

The **critical path** is a chain of events that determines when the
last result arrives. `critical_path` uses durations in seconds and
treats omitted durations as zero. Pass `serialize=[sends]` to order
transfers on the shared link. Charge transfer time to the send.
Service can start once both ends have requested it. The model assumes
exclusive use in the specified order.

<div id="trace"></div>

Inspect the protocol and a five-reading slice. The final reading falls
outside the first group of four. Multiplying it by one quarter works
independently of upload order. Run `python step_45.py` with Loopty,
Lanky, NumPy and a C compiler to check this on small local arrays.
All timings are illustrative.
