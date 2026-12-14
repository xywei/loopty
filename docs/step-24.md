# Step 24 · Replay a filter schedule

[All walkthroughs](showcases.md) · [Previous · Measure a thin pipe wall](step-23.md) · [Next · Run on another machine](step-25.md)

Suppose an agent reports a faster image filter. Can you see what it
changed, rerun the checks and try its suggestion on a different image?
Run these commands with a C compiler in the folder containing the
downloaded file.

```sh
python step_24.py --save filter.json
python step_24.py --replay filter.json
```

## What stays fixed?

The filter smooths one row at a time. Each output gives half the
weight to its center and a quarter to either neighbor.

```text
input             4     8    20
weight           1/4   1/2   1/4
contribution      1  +  4  +  5  =  10
```

The driver generates integer brightness values from 0 through 255.
Every weighted sum before division fits in ten bits. Division by four
is exact in binary here. We can require exact agreement with NumPy.

## What can an agent change?

| Recipe | Decision |
| --- | --- |
| `plain` | Keep the original loop order |
| `vector` | Invite the CPU to process adjacent columns together |
| `blocks` | Group four rows and sixteen columns, then vectorize inside each group |

In the small example the image has five output rows and seventeen
columns. Follow its bottom right pixel. It is the only active pixel
in its group. That makes it a useful test of the boundary code.

<div id="trace"></div>

## Keep the decisions and evidence together

```python
from examples.steps.step_24 import RECIPES, filter_row
from loopty import Schedule
from loopty.stdlib.transforms import record, replay
import json

base = Schedule(filter_row)
candidate = RECIPES["blocks"](base)
saved = record("blocks", candidate)
print(saved["history"])
for fact in saved["facts"]:
    print(fact["kind"], fact["status"])
restored = replay(base, RECIPES, json.loads(json.dumps(saved)))
assert restored.key == candidate.key
```

The JSON describes the schedule, size hints, step history and schedule
facts, including their cited prerequisites. It also contains a SHA-256
digest of the generated source. Replay looks up the name in the supplied
local mapping, rebuilds the schedule and compares those fields. Changing
the tile width in `tile` and replaying an older record should fail.
Review changed code or evidence before creating a replacement record.

Allow only recipes you trust. They run locally. The saved text never
runs as Python. A matching digest says the generated text agrees.
It cannot authenticate a record, prove an implementation correct or
predict how a different compiler or processor will perform. The example
reruns the chosen schedule on an independent image with a new seed
and shape. Preserve the original driver and environment alongside the JSON.

## Optional · Select by measurement

The small demonstration always chooses `blocks`. To make a measured
choice on your CPU, use a free core and run

```sh
python step_24.py --bench --save trial.json
```

The driver checks all three candidates, then times prepared calls on
256 rows of 1,025 output pixels in 31 shuffled rounds. The report
retains each timing in nanoseconds, including slower candidates.
Preparation, allocation and reference checks are outside the timing.
The driver chooses the lowest median. A new machine needs a new run.
This is a tuning result on one workload. The independent replay tests
correctness only.

## What if the simplest version wins?

<!-- timing Image filter · 256 by 1,025 output pixels on one AVX2 core -->
| Candidate | Median µs |
| --- | ---: |
| Plain | 192.917 |
| Vector | 193.473 |
| Blocks | 261.133 |

The driver saved `plain` as the fastest in this run. A separate process
replayed it and checked the new image. The first two medians differ by
less than one percent, too little to infer a reliable lead here. The
blocked version took about 35% longer than plain. Keep the original
schedule among the candidates so the agent can choose it.
