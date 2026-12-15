---
name: loopty-evolution
description: Run bounded, agent-directed optimization experiments on Loopty kernels. Use to evolve schedules, propose mutations from measured parents, compare to BLAS, or restart from trial reports. Includes an optional editable Python driver.
---

# Evolve schedules from measured evidence

Agree on the [typed kernel](../loopty-kernels/SKILL.md), shapes, device,
numerical permissions and measurement budget. Keep one reference and data
set fixed for each comparison. Include a vendor control when permitted.
Follow the workspace's compute instructions before scheduling runs.

## Choose how to make proposals

For a finite list of recipes use `problem.tune(recipes, ...)`. To decide
between batches yourself, use `benchmarks.kernels.tuning.measurement_session`.
The optional [driver](scripts/loopty_evolution.py) runs a population loop for
SIMD and MMA schedules. From a Loopty checkout with dependencies installed,
make the driver and [example](../../../examples/typed_gemm.py) importable.

```sh
export PYTHONPATH="$PWD:$PWD/.agents/skills/loopty-evolution/scripts:$PWD/examples${PYTHONPATH:+:$PYTHONPATH}"
```

Here is a bounded CPU example. Use inputs representative of the workload
before drawing performance conclusions.

```python
import json
import numpy as np
from loopty import Schedule
from benchmarks.kernels import Simd, specialize
from loopty_evolution import Evolution
from typed_gemm import matmul

p = specialize(Schedule(matmul), m=32, n=32, k=32)
rng = np.random.default_rng(42)
a, b = (rng.integers(-3, 4, (32, 32)).astype(float) for _ in range(2))
seeds = [Simd(rows=2), Simd(rows=4)]
policy = Evolution(seeds, population=2)
selection = policy.run(p, a, b, reference=a @ b, budget=6, seed=17,
                       include_blas=True)
saved = json.dumps(selection.to_json(), allow_nan=False)
restart = Evolution.from_report(json.loads(saved), population=2)
```

For CUDA use device arrays, authorized arithmetic and compatible MMA
recipes. Supply `bias=` when needed. With `resources=True`, the driver
can try a smaller tile when a parent's grid fills less than one wave.
Check the [profile](../loopty-gpu-profiling/SKILL.md) before attributing a win.

## Interpret a generation

- Inspect refusals and [verify](../loopty-verification/SKILL.md) correctness
  before interpreting timings. Keep rewrite evidence separate from numerical
  agreement. For algebraic changes use [egraphs](../loopty-egraphs/SKILL.md)
  and replay the rewrite on the original schedule before specialization.
- Set `Evolution(seeds, propose=fn)` to supply your own strategy.
  `fn(parents, rng)` receives ranked nonvendor trials and yields schedules.
  Record a hypothesis and change one factor at a time for causal comparisons.
  Edit mutations in the driver when a different search would help.
- Each submission consumes budget, including refusals. Each generation
  remeasures retained bindings together in shuffled order. Bound memory
  and elapsed time as well as proposals. Stop when the budget is spent,
  the next generation is empty or gains are within measurement noise.
- Save the report alongside shapes, seed, reference, environment and device.
  Call `restart.run(...)` with fresh arrays and reference to recheck and
  remeasure previous recipes. [Benchmark](../loopty-benchmarking/SKILL.md)
  promising results independently on held-out inputs and nearby sizes.

## Combine independent proposals

When parallel agent work is authorized, give proposers the same source
revision, plan, numerical contract and remaining budget. Partition by
hypothesis, for example placement versus synchronization. Ask each for a
named replayable edit, its preconditions and expected effect, plus a
counterexample or disconfirming measurement. Keep proposals separate
until they can be replayed against that common parent.

For finite `ExecutionPlan` edits, try both orders with
[compare_orders](../../../docs/contracts.md). For a batch of proposals,
run the [pair checker](scripts/check_pairs.py) on a trusted module exporting
`base` and a dictionary `edits` of pure unary callables. Add the skill's
scripts directory to `PYTHONPATH` as above.

```sh
python -m check_pairs my_proposals --budget 12 > pairs.json
```

Each pair consumes one comparison from this budget. Report untried pairs.
The report carries the source events and guarantees, reference order,
proposal names, first refusal and stage per direction. Preserve the proposal
module and commit ID alongside the report. A successful diamond proves
agreement for these plan objects only. Recheck every prefix of the actual
combined recipe, including combinations of three or more edits. Keep a
valid single branch when a merge fails. For `Schedule` changes, use
`compare_order` or `compare_slots` only for the corresponding observation
and repeat the numerical checks on the compiled result.

Select a winner per shape on tuning seeds, freeze its recipe, then compare
that selection with the complete vendor operation on new seeds. Record
first call, steady-state samples, dtype, error, toolchain and launch mode.
Keep measured hardware results separate from modeled costs. If a different
candidate wins on the fresh seeds it is a hypothesis for the next round.

## Replay one named recipe

See [filter replay](../../../benchmarks/fixtures/filter_replay.py) for a standalone driver.
Use `loopty.stdlib.transforms.record(name, schedule)` for each candidate.
Replay with `replay(base, trusted_recipes, saved)` and inspect any drift
in the schedule, fact summaries or emitted source. Keep the mapping of
allowed Python callables in the local driver. Recheck on independent inputs.
For a small numerical sample use [thin wall](../../../benchmarks/fixtures/thin_wall.py)
to check every edit against one fixed reference and application tolerance.

## Search local recipes and placement together

Use [camera search](../../../benchmarks/fixtures/camera_search.py) as a bounded example.
Run `python benchmarks/fixtures/camera_search.py --try lanes --save first.json`,
then compare with `--try factor lanes both --save combined.json`.
The default prices are illustrative. Inspect `choices` for shifts in the
best partition and `checks` for the weakest rewrite evidence. Compare
against placement alone by running `--try plain`. Record the input
domain that makes each rewrite safe and retain the unmodified local
kernel. Keep the search policy in the driver.

With an approved worker, use `--ssh ALIAS` for real measurements.
Count all active worker, recipe and size combinations against the budget.
The full camera search uses 32 combinations with four calls each, then
eight paired rounds for the frozen winner and direct local baseline.
Compare `held_out` in seconds, including remote transfer and assembly.
Keep SSH aliases and addresses out of shared evidence. Replay with
`--replay combined.json` to check the recorded choice locally. Repeating
a measured search requires a fresh run on the intended hardware.

## Save and replay a research record

Keep one [record](scripts/research_record.py) per bounded batch, including
negative results. Save either `Selection.to_json()` as a JSON file or the
JSON lines from [benchmarks.host_suite](../../../benchmarks/host_suite.py).
Supply a short context file. Replace the example values with actual run
details before packing.

```json
{
  "method": "manual",
  "hypothesis": "Packing B improves reuse across rows.",
  "revision": "<source commit>",
  "workload": "matmul 32x32x32 FP64, NumPy reference, input seed 42",
  "device": "<processor model and thread count>",
  "environment": "<compiler, Python, library and driver versions>",
  "contract": "Exact accumulation, rtol=0, atol=0",
  "reproduce": "python -m my_driver",
  "seed": 17,
  "budget": 6,
  "submitted": 6
}
```

Keep the actual driver, kernel definitions and generated artifacts with
the record. Use `--artifact` repeatedly to hash them. Preserve any
counterexample, failed proof, timing spread and interpretation in extra
context fields. Use `method` to distinguish manual, e-graph and evolutionary
proposals. When combining branches, preserve each parent's complete file.

```sh
python -m research_record pack context.json --selection selection.json \
    --artifact my_driver.py > manual.json
python -m research_record pack combination.json --host suite.jsonl \
    --parent manual.json --parent egraph.json > combined.json
python -m research_record replay combined.json --budget 2 > cases.json
python -m research_record replay manual.json --budget 2 > seeds.json
```

- `budget` bounds case submissions for the host suite and recipe submissions
  for tuning. Count duplicates and refusals in `submitted`. Vendor controls
  are separate. The script checks the reported count against the visible
  minimum. The tuning report can omit duplicates. Set time, memory and
  proposal limits in the driver before running it.
- Inputs and parent files are data. The script checks parent and replay
  digests, records parent IDs and never executes a saved command. Hashes
  identify content. They cannot establish authorship or correctness.
- After reviewing cost and restoring the workload, pass each object from
  `cases.json` to `benchmarks.host_suite.measure(**case)`. Pass the contents
  of `seeds.json` to `Evolution.from_report` and set a fresh run budget.
  Replay exports only case parameters or accepted nonvendor recipes.
  Repeat the algebraic rewrites from the versioned driver, check all
  evidence again and remeasure on fresh buffers. Use a new experiment
  record for any held-out seed or changed hardware.

## Turn a measured schedule into a walkthrough

For a worked example, keep the proposal engine outside the downloaded
program. Start from examples/steps/step_6.py for a finite-sum rewrite
or benchmarks/fixtures/halo_exchange.py for a message protocol. Recheck proposed orders with
Rendezvous.transform, including attached capacity limits. A state limit
is inconclusive. For an example of an external solver proposing a
permutation see examples/distributed/order.pl and propose.py.

1. State the shape, precision, permitted arithmetic, resource limits and
   strongest applicable library path before timing. Include packing and
   any input-dependent preprocessing on both paths. Use the same timing
   boundary, thread count, residence and replay mode.
2. Use separate discovery and evaluation seeds. Record the selected
   method per shape before evaluating. A change prompted by evaluation
   requires a new evaluation set. Retain losses and inconclusive ties.
3. Put the typed kernel, comments explaining each changed index and
   dependence, derivation, evidence checks, implementation and timing
   harness in one examples/steps/step_N.py. Import installed libraries
   only. Name the assumptions at every handwritten lowering boundary.
4. Run the copied file from a clean temporary directory. Its default
   command should check a small example without specialized hardware.
   Add docs/step-N.md, register the slug in scripts/build_docs.py and
   link the result from docs/steps.md. The site builder publishes
   the file and highlights its contents automatically.

For heterogeneous placement, see [Plan a workload](../loopty-cluster/SKILL.md).
