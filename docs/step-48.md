# Step 48 · Rehearse a rental

[All walkthroughs](showcases.md) · [Previous · Price a fleet](step-47.md) · [Next · Meter a real workload](step-49.md)

One supplier prices a GPU by the second and lists CPU and RAM
separately. Another quotes a whole machine by the hour. Compare
the cost of finishing the same job. No account or API key is needed.

```python
from examples.steps.step_48 import SNAPSHOTS, preview

for row in SNAPSHOTS:
    result = preview(row, now=100)
    print(result["nano_usd"] / 1e9, result["on_success_or_failure"])
```

| Alternative | Assumed lifetime | Estimated cost |
| --- | ---: | ---: |
| Modal L4 with one core and 2 GiB host RAM | 70 s | $0.015648 |
| Illustrative Vast.ai offer | 95 s | $0.012667 |

The cheaper alternative leaves just five seconds before the 100-second
limit. Try `now=110` for the second row. Its quote has already expired.

## Replace the snapshots

```bash
python step_48.py --export snapshots.json
python step_48.py --snapshots snapshots.json --now 100 --save preview.json
```

Use real Unix timestamps for your own snapshots. Add your estimates
for total lifetime, usable GPU memory after overhead, quote validity,
and any additional charges in `extra_usd`. The two entries are separate
alternatives. Each assumes quota for one GPU and one-second billing.

- The Modal adapter multiplies the GPU, physical core and memory
  rates from [Modal pricing](https://modal.com/pricing) by the requested
  quantities. Check the rates for your deployment.
- The Vast adapter accepts a single available GPU. Copy `id`, `num_gpus`,
  `rentable`, `rented`, `gpu_ram` and `dph_total` from a
  [search result](https://docs.vast.ai/api-reference/search/search-offers).
  Include [storage and network charges](https://docs.vast.ai/guides/instances/pricing)
  that fall outside the quoted rate. Stopping a machine can leave storage
  charges running.

## Practice the failure path

For a one-ohm load the power is the voltage squared. Two arrays of
2³⁰ double-precision samples occupy 16 GiB. The local check uses nine
samples to exercise the final partial group of eight.

<div id="trace"></div>

The rehearsal runs cleanup even when the local check raises an exception.
It only prints the cleanup action. A real runner would need an external
timeout, a spending limit and confirmation of resource release if the
coordinator disappears. Neither adapter creates or deletes cloud resources.
