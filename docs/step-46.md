# Step 46 · Estimate deadline risk

[All walkthroughs](showcases.md) · [Previous · Share a link](step-45.md) · [Next · Price a fleet](step-47.md)

Every ten seconds a production line needs a fresh position reading from
every sensor. Two workers usually finish sooner than one. How often
does the line wait past its deadline?

| Plan | Median | 95th percentile | Later than 10 s |
|---|---:|---:|---:|
| Two workers | 7 s | 14 s | 4 of 20 |
| Local | 9 s | 9 s | 0 of 20 |

These are **synthetic trials**. Worker A is late twice and worker B is
late twice, on different runs. Pair readings from the same run and wait
for the slower worker before recording each elapsed time. If both delays
always occurred together, only two runs would finish late.

```python
from examples.steps.step_46 import trials

shared, local = trials()
assert shared.quantile(0.95) == 14
assert shared.miss_rate(10) == 0.2
assert local.miss_rate(10) == 0
```

For your own plan, collect complete elapsed times under comparable
conditions and pass them to `Timings(plan, seconds)`. The 95th percentile
selects the 19th shortest run out of 20. A finish exactly at the deadline
counts as on time. These statistics describe the sample. Even zero misses
in twenty runs leaves uncertainty about the next run.

<div id="trace"></div>

Follow the split into groups of four and the wait for both halves.
Every position depends only on its own sensor count. Run
`python step_46.py` with Loopty, Lanky, NumPy and a C compiler to
compare the split and local computations with NumPy.
