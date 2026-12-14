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
