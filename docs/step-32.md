# Step 32 · Optimize a camera response

[All walkthroughs](showcases.md) · [Previous · Sum opposing forces](step-31.md) · [Next · Prepare a worker](step-33.md)

A camera sends 32,768 pixel counts to a desktop. A second computer can
help correct them. Should it get half the picture? What if an agent finds
a faster way to do the correction on the desktop?

Run `python step_32.py` with Loopty, Lanky, NumPy and a C compiler.
The default uses **illustrative costs** and runs both parts locally.
You can use the same program with a real helper over SSH.

## One equation, four implementations

A pixel reading `x` is an integer from 0 through 4,095. The camera's
correction is `x² + 3x`. For a reading of 5, that gives `25 + 15 = 40`.
Collect the common factor and the calculation becomes `(5 + 3) × 5 = 40`.

| Proposal | What changes | What the agent checks |
| --- | --- | --- |
| `plain` | Keep the original kernel | Include the baseline in every comparison |
| `factor` | Compute `(x + 3) × x` | Replay the distributive law as a `@claim` |
| `lanes` | Split into groups of eight and request SIMD | Different pixels write different cells |
| `both` | Factor first, then group | Recheck the complete schedule |

SIMD lets one processor instruction work on several numbers at once.
The compiler chooses the actual instructions. Follow pixel 16 in a
17-pixel strip. It belongs to group 2 at position 0. The other seven
positions in that group have no work.

<div id="trace"></div>

The rewrite passes the example's `tested` evidence threshold. Here we
can also check the complete range of individual readings. All intermediate
integers fit in 25 bits, well within the exact integer range of 64-bit
floating point. The driver runs every admitted local recipe on all 4,096
values against integer arithmetic. Each output depends on its own
input only. Splitting into consecutive slices preserves that pairing.

## Decide how much to send

Choose **Original** and **All proposals** in the diagram to compare
the batches. The desktop gets zero, one, two, three or four quarters
of the picture. Each active machine can use its own recipe. With both
machines active that makes 3 × 4 × 4 options. The eight single-machine
choices bring the total to 56.

```python
from examples.steps.step_32 import RECIPES, modeled, rank

for menu in [["plain"], ["plain", "lanes"], RECIPES]:
    print(rank(modeled(menu))[0])

print(rank(modeled(RECIPES, delay=0.018))[0])
```

With the example's 9 ms round trip, the predicted results are

| Allowed changes | Desktop pixels | Helper pixels | Predicted time |
| --- | ---: | ---: | ---: |
| Placement only | 16,384 | 16,384 | 13.27 ms |
| Placement and grouping | 16,384 | 16,384 | 10.96 ms |
| All proposals | 24,576 | 8,192 | 9.98 ms |

The desktop chooses `both` and the helper chooses `lanes`. Their jobs
can run concurrently, so the time estimate uses the later finish.

```text
Desktop  [compute 24,576 pixels          ]                 8.53 ms
Helper   [round trip + 8,192 inputs and outputs + compute] 9.98 ms
```

Raise the round trip to 18 ms. With the original kernel it still pays
to send a quarter of the picture. With `both`, the desktop alone could
finish in 11.38 ms, before an answer could come back.

## Give an agent a bounded experiment

The human fixes the allowed inputs, required exactness and machines.
An agent can start with one proposed change, examine the ranking and
then try a combination. These commands use the simulator.

```sh
python step_32.py --try lanes --save first.json
python step_32.py --try lanes factor both --save camera.json
python step_32.py --replay camera.json
```

The report keeps the alternative placements and their costs alongside
the recipe names, schedule evidence and generated source fingerprints.
Replay uses the local recipe registry, reconstructs the ranking and
checks the winning batch against a fresh image. The file can never
select a network host. Model predictions are recomputed. Historical
timing samples are supplied data and cannot establish a speedup on
another machine.

## Try a trusted helper

Follow [the worker setup](step-25.md) and put this same file on the
helper as `~/loopty-worker/step_32.py`. Only the desktop initiates SSH.
With your configured alias, run

```sh
python step_32.py --ssh helper --save live.json
```

After one warm-up, the driver times each worker, recipe and slice size
three times in shuffled order. Each remote sample includes the round
trip. From those medians the driver predicts a joint completion time.
It freezes the choice, uses a second seed, and times the entire winning
batch against running `plain` directly on the desktop. Seven alternating
rounds include dispatch and gathering when a helper participates. A
desktop-only choice calls the chosen kernel directly. Use `--local`
instead of `--ssh helper` to measure a child process on this machine. Initialization,
compilation, calibration and correctness checks are outside those times.

Look at `held_out` for those measurements in seconds. They can disagree
with the predicted ranking because sharing a link or dispatching even
one local task has a cost. Keep a loss in the report too. To repeat
correctness checks on a remote helper, specify `--ssh` again alongside
`--replay`. Replay preserves the historical timings.

## A measured decision to stay local

On an AVX2 host with a second local process as the helper, the search
chose `factor` on the desktop for all 32,768 pixels. Here are the
median times on the fresh image, in microseconds.

<!-- timing Camera · 32,768 pixel counts · local subprocess available -->
| Original desktop | Selected desktop | Sent to helper |
| ---: | ---: | ---: |
| 314.508 | 311.341 | 0 pixels |

A difference of about one percent is too small to claim a reliable
speedup from this run. It did uncover a cost missing from the first
model. An earlier version sent the desktop-only choice through a thread
pool and copied the batch. That took 825.315 µs against 317.289 µs for
the original call in that trial. Now a desktop-only choice takes the
direct path. The timings above describe local processes. Real SSH
links need their own measurements.
