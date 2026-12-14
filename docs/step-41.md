# Step 41 · Choose GPUs under a deadline

[All walkthroughs](showcases.md) · [Previous · Tune a lab workload](step-40.md) · [Next · Place data](step-42.md)

You have 96 independent images. An eight-GPU machine can finish in
290 seconds in this example. If you have ten minutes, can you pay less?
Move the deadline to see which instances the program selects. These
are **offline estimates**. No cloud account is needed.

<div id="rental"></div>

| Time allowed | Illustrative fleet | Finish | Estimated cost |
| ---: | --- | ---: | ---: |
| 300 s | One 8× H200, eight L4, four A100 | 282 s | $2.479 |
| 420 s | Eight L4, three A100 | 420 s | $1.455 |
| 600 s | Eight L4 | 590 s | $1.091 |
| 960 s | Five L4 | 950 s | $1.058 |

Compare with $3.293 for the eight H200s alone. The 600-second plan
has only ten seconds to spare. If you need a minute for uncertainty,
try a 540-second planning limit. Each row assumes enough simultaneous
quota and independent bandwidth. Shared storage can make that optimistic.

## Make the frame fit

Each pixel has two measurements. Save their squared length, `x² + y²`.
Two inputs and one output at eight bytes each take 24 bytes per pixel.
With 2³² pixels, each frame needs 96 GiB. A smaller GPU can process eight
successive strips of 12 GiB each. The strips arrive and leave separately.
Each GPU must fit one strip plus its own runtime and scratch space.

The file also groups eight **pixels** per inner loop. This second split
changes how a strip is traversed. Step through pixel 16 in a tiny
17-pixel frame to see how the last group avoids an extra write.

<div id="trace"></div>

A pixel never reads a neighbor. Disjoint strips cover each pixel once,
and a local index refers to the same pixel in input and output. The file
checks both whole and uneven strips on a CPU. A simulation that crosses
strip boundaries needs an [exchange](step-37.md) and a different cost model.

## Inspect the assignment

```python
from examples.steps.step_41 import OFFERS, choose

plan = choose(OFFERS, 600)
print(plan["jobs"][0])  # start included, stop excluded
print(plan["micro_usd"] / 1_000_000)
```

For every available instance, try skipping it or giving it a number of
frames and a recipe that fits. Eight GPUs take two rounds to handle nine
frames. Charge for the entire instance through both rounds. Discard any
option that finishes late. For each number of frames assigned, keep the
cheapest partial plan, breaking ties by finish time. This works because
the next instance has independent costs and runs concurrently.
A result of `None` means no combination fits these assumptions.

```bash
python step_41.py --export offers.json
python step_41.py --offers offers.json --deadline 600 --reserve 60 --save plan.json
```

## Replace the assumptions

- Enter your available bundle count, GPUs per bundle and **usable** GiB
  per GPU. Check aggregate quotas separately. The solver treats offers as
  independently available. Add a separate offer for single H200s if allowed.
- Measure `whole` and `streamed` seconds per round on representative
  inputs. Include input and output traffic in `transfer_seconds` at the
  planned concurrency. Add startup and teardown. A round moves up to
  96 GiB per active GPU. Even the 15-second example assumes fast nearby
  storage. Reprice remote data before trusting any savings.
- Use integer millionths of a US dollar. `compute_per_second` covers
  the whole bundle and is rounded in time by `minimum_bill` and
  `billing_quantum`. `storage_per_second` uses actual elapsed seconds.
  `transfer_per_frame` includes both directions.
- The GPU portion uses a [Modal pricing](https://modal.com/pricing)
  snapshot of $0.001386 per H200-second, $0.000608 per A100 40 GB-second
  and $0.000206 per L4-second. Speeds, availability and additional costs
  are illustrative. Add actual host CPU and memory charges and refresh
  prices. The marketplace pair is fictional. For [Vast.ai](https://docs.vast.ai/guides/instances/pricing)
  use individual offers and account for bandwidth and storage that
  continues after stopping an instance.

The manifest allocates frames only. A real runner would need to check
availability, spend limits and data permissions, validate outputs, and
release resources even on failure. The file makes no provider calls.
