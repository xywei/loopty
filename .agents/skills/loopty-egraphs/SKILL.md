---
name: loopty-egraphs
description: Generate and check Loopty rewrite or placement proposals with optional egglog equality saturation. Use for factoring, extracting shared expressions or dense contractions, comparing e-graphs with manual rewrites and debugging failed replay.
---

# Use equality saturation as a proposal source

Follow [setup and supported rules](../../../docs/egraphs.md) for egglog and
Lanky derivation support. From the checkout try the common-factor example.

```python
from benchmarks.egraph_search import collect, outer
from loopty import Schedule
from benchmarks.experiments.egraphs import RewriteSearch, propose

base = Schedule(outer, target="c")
candidate = propose(base, RewriteSearch(outer.y, using=(collect,)))
if candidate is None:
    print("No replayed proposal. Keep the original schedule.")
```

1. Identify one assignment or summand. Supply unconditional Lanky equalities
   over real addition and multiplication. Start with read-only array elements.
   Unary `exp`, `sin` and `cos` calls are opaque. Check index domains and
   bounded indirections. Keep guarded reads within their valid domain.
2. Bound the experiment. Defaults allow four rounds, checked against a soft
   10,000-row limit between rounds. Compare tree extraction with
   `extractor="greedy-dag"` for shared work. Record proposal time separately.
3. Inspect replay through directed `Schedule.rewrite` steps. The default
   path depth is three with 64 attempts. Extraction can succeed while replay
   fails. Inspect [effective evidence](../loopty-verification/SKILL.md) for
   each accepted step and preserve floating-point permissions. Use
   `minimum_rewrite` in search to specify the evidence threshold.
4. Compare the control, manual rewrite and replayed proposal at equal budgets.
   Factoring `a[i] * x[j] + b[i] * x[j]` exposes a sum reusable across `j`.
   Try [precomputing](../loopty-transformations/SKILL.md) that sum separately.
   Measure the fill and reads. Select candidates in the experiment.

For two-pass dense products see `ContractionSearch` in the guide. For
[extension schedules](../../../docs/loopy-extensions.md) compare
`egraph_placements(problem, schedule, rounds=1)` with direct enumeration
through `problem.placements`. Retain the seed and check placement legality
and output semantics before timing variants.
