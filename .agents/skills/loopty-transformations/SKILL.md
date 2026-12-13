---
name: loopty-transformations
description: Compose or troubleshoot Loopty schedule steps for a typed kernel. Use for precompute versus recomputation, storage plans, tabulation, loop tiling, SIMD and matching matrix products to specialized CPU or CUDA lowering.
---

# Compose a schedule

Start from the [typed kernel](../loopty-kernels/SKILL.md). Keep a control
and give each variant a reproducible recipe. For the matrix product there,
a register tile and a product match are two independent experiments.

```python
from loopty import Schedule

base = Schedule(mm, target="c")
tiled = base.register_tile(mm.i, mm.j, rows=2, cols=3)
product = base.specialize(m=3, n=4, k=7)
```

The match recognizes a contraction and binds concrete sizes. Inspect its
operand mapping and arithmetic requirements before choosing a backend.
Check the [extension guide](../../../docs/loopy-extensions.md) for supported
layouts, dtypes and target capabilities. Test nonmultiples of the tile and
keep a fallback for shapes a specialized path refuses.

1. Make term changes first. Apply `rewrite` with a checked claim,
   `precompute`, `substitute` or `tabulate` before casts such as `split`
   and `tile`. A refusal identifies an obligation or an ordering constraint.
2. Estimate uses per distinct value, fill traffic, read locality and bytes
   touched between a fill and its uses. Compare arithmetic cost with reads
   at the expected cache level. Check for lost vectorization after fusion.
3. Choose a small set of alternatives. Recheck each schedule and measure
   complete work including fills, packing and any output processing.

| Situation | Candidate |
| --- | --- |
| Expensive part reused often | `precompute(where, over=..., name=...)` with every varying axis |
| Cheap value read randomly from a large table | `substitute(table)` |
| Explicit storage lifetime | `part(...)`, `storage(part).stage(...)`, then `materialize(plan)` |
| Only a slice fits in cache | Precompute, `fuse` the fill, then `contract` the table |
| Approximation allowed over a justified interval | `tabulate(where, f, domain=..., within=...)` and check the sampled bound |

Precompute can store a whole subterm or a leading product such as
`G(d) * W[s]` in `G(d) * W[s] * u[i]`. Changing grouping to expose a
factor requires separate justification. See [storage plans](../../../docs/storage-plans.md)
and the [Gaussian pairs experiment](references/gaussian-pairs.md) for a
worked comparison across cache sizes and CPUs.
