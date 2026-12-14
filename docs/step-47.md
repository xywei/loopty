# Step 47 · Price a fleet

[All walkthroughs](showcases.md) · [Previous · Estimate deadline risk](step-46.md) · [Next · Rehearse a rental](step-48.md)

You have three units of quota. One small machine uses one unit.
A large machine uses two. Launch both at once to correct nine sensor
readings. What does the provider charge?

| Machine | Samples | Elapsed | Billed | Hourly rate | Charge |
| --- | --- | ---: | ---: | ---: | ---: |
| Small | 0–2 | 43 s | 60 s | $0.36 | $0.0060 |
| Large | 3–8 | 67 s | 67 s | $0.72 | $0.0134 |

The last result arrives after 67 seconds. Each reservation has its own
one-minute minimum. The combined bill is $0.0194. Times and prices here
are illustrative. The nine samples make it easy to audit ownership.

```python
from examples.steps.step_47 import manifest, check

report = manifest()
check(report)
print(report["nano_usd"] / 1_000_000_000)
```

## Check the proposed launch

Run `python step_47.py --save plan.json`. Each job records its slice,
price, usable bytes and duration. The rate is expressed in billionths
of a dollar per hour so tiny charges survive rounding. Times use
nanoseconds, except for the Unix timestamps that date the offer.

Try `manifest(quota=2)` or `manifest(now=120)`. The first exceeds
shared quota. The second misses the quote’s acceptance window.
A spending cap checks estimated cost. A real deployment also needs
a way to stop spending if execution overruns.

## Check the math separately

Subtract four from each reading. Each worker can use local indices
because the offset stays constant. The diagram shows groups of four
on the original array. Each slice restarts grouping at zero, so the
smaller worker has a short first group.

<div id="trace"></div>

The file checks coverage and replays both slices locally. Use
[Step 41](step-41.md) to search candidate assignments and
[Step 46](step-46.md) to choose a time allowance from repeated runs.
