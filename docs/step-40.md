# Step 40 · Tune a lab workload

[All walkthroughs](showcases.md) · [Previous · Resume a simulation](step-39.md) · [Next · Choose GPUs under a deadline](step-41.md)

A detector sends 32 counts per row. We want one number per row, the
sum of its squared counts. A laptop can help, but sending it a few rows
may take longer than doing the arithmetic. How many rows should it get?

```python
from examples.steps.step_40 import experiment

report = experiment([])
print(report["assignment"])
```

With illustrative costs, give four of eight equal parts to each machine.
The first takes `4 × 80 = 320` time units using blocks of eight rows.
The second takes `240 + 4 × 40 = 400` with a plain loop. Running together
takes 400 units. Move one part back and the times become 400 and 360,
a tie for the same overall finish. The file keeps the first optimum it finds.

<div id="trace"></div>

The blocked loop changes the order of work across rows. Each row still
uses all 32 channels. The largest possible sum is `32 × 255²`, small
enough that these integer operations are exact in double precision.

## Test the prediction

```bash
python step_40.py --local --save trial.json
python step_40.py --ssh lab --ssh home --save cluster.json
```

The first command uses a child process. The second needs two
[prepared workers](step-33.md). For each worker, measure both recipes at
all eight slice sizes, including transfers. Keep the fastest predicted
finish for each number of completed parts as workers are added. A worker
can get zero parts. This assumes independent costs. Shared links, thread
overhead and contention can change the result.

Check a fresh input, alternate the proposed assignment and the original
local loop, and require a 5% median improvement after warmup. Keep the
samples, recipes and decision in the report. This search policy lives in
the example. An [agent](https://github.com/xywei/loopty/blob/main/.agents/skills/loopty-cluster/SKILL.md)
can extend the candidate list and repeat the comparison.

| One x86-64 run, 8,192 rows, child process available | Median of seven |
| --- | ---: |
| Original local loop | 308.5 µs |
| Proposed assignment, all parts on the same local loop | 317.6 µs |

Both chose the same arithmetic. The small timing difference gives no
reason to change the original. A faster processor elsewhere helps only
when it saves enough time to cover the extra work.
