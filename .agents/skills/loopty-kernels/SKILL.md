---
name: loopty-kernels
description: Write and debug typed Python kernels in Loopty and Lanky. Use for new @kernel definitions, array domains, reductions, indirections, input fixtures and converting a mathematical specification such as GEMM into executable source.
---

# Write the mathematical kernel

Keep the reference small enough to review. For example, save this matrix
product in a Python file so the frontend can read its source.

```python
from __future__ import annotations
from lanky.prelude import Real
from loopty import Arr, Fin, kernel, reduce_sum

@kernel
def mm(A: Arr[Fin[m], Fin[k], Real], B: Arr[Fin[k], Fin[n], Real],
       C: Arr[Fin[m], Fin[n], Real]):
    for i, j in C.dom:
        C[i, j] = reduce_sum(A[i, t] * B[t, j] for t in A.dom[i])
```

- The annotations share the inner dimension `k`. The output parameter
  determines the write domain. `A.dom[i]` supplies the reduction index.
  Try distinct rectangular dimensions to reveal swapped axes.
- Use bounded `Fin` entries for indirect indices and generate valid values.
  Use `loopty.math` for supported functions. Give each intermediate quantity
  its own statement when that makes the computation easier to check.
- Choose output semantics from the caller's requirements. Reserve
  `Real.exact` for bitwise obligations. Function calls or division inside a
  sum require approximation permissions. Keep the original grouping.
- Supply small `example_inputs()` and production `make_inputs(**sizes)`
  fixtures. Cover boundary indices, tails, negative values and the
  expensive path, including arguments where functions avoid underflow.
- Follow the [quickstart](../../../docs/quickstart.md) to run `lanky check`
  and `loopty run` on the file with fixtures. See
  [array expressions](../../../docs/array-expressions.md) for indexing.

For a runnable fixture see [typed GEMM](../../../examples/typed_gemm.py).
Its second kernel adds a per-column bias `b[j]` after reduction and applies
`loopty.stdlib.activations.relu` to clamp negative results to zero. Keep these operations
in the specification whenever the caller needs them.

## Continue from the same source

Use [transformations](../loopty-transformations/SKILL.md) for storage,
tiling and specialized lowering, [egraphs](../loopty-egraphs/SKILL.md)
for optional proposal generation, and [verification](../loopty-verification/SKILL.md)
to interpret evidence. Use [benchmarking](../loopty-benchmarking/SKILL.md)
to compare implementations and [GPU profiling](../loopty-gpu-profiling/SKILL.md)
to explain bottlenecks. Use [evolution](../loopty-evolution/SKILL.md) for iterative experiments
where the agent chooses the next proposals.
