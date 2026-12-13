---
name: loopty-transformations
description: Compose or troubleshoot Loopty schedule steps for a typed kernel. Use for precompute versus recomputation, storage plans, tabulation, loop tiling, SIMD and matching matrix products to specialized CPU or CUDA lowering.
---

# Compose a schedule

Start from the [typed kernel](../loopty-kernels/SKILL.md). Keep a control
and give each variant a reproducible recipe. For the matrix product there,
compose tiling with explicit inner-loop tags.

```python
from loopty import Schedule

base = Schedule(mm, target="c")
tiled = base.tile(mm.i, mm.j, 2, 3).tag({mm.i.inner: "ilp", mm.j.inner: "ilp"})
```

The optional `loopty.stdlib.transforms.register_tile` wraps the same steps.
Use [compose and variants](../../../docs/composing.md) to reuse steps and
apply a named family lazily to a fixed base. Keep the original refusal and
witness when a candidate fails. The [element guide](../../../docs/elements.html)
lists related operations and their limits.

For workload-specific experiments, inspect the operand mapping and arithmetic requirements separately.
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
| Only a slice fits in cache | Request a private stage with `at=` the shared outer loops. Check the resulting fill, fusion and window |
| Approximation allowed over a justified interval | `tabulate(where, f, domain=..., within=...)` and check the sampled bound |

Precompute can store a whole subterm or a leading product such as
`G(d) * W[s]` in `G(d) * W[s] * u[i]`. Changing grouping to expose a
factor requires separate justification. See [storage plans](../../../docs/storage-plans.md)
and the [Gaussian pairs experiment](references/gaussian-pairs.md) for a
worked comparison across cache sizes and CPUs.
