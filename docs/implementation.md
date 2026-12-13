# Choose a target implementation

Suppose a kernel computes `x[i] * y[i] + z[i]`. You want to try one fused
multiply-add in C while keeping the kernel as the reference. Declare the
target symbol and its Python meaning, then select the assignment to replace.

```python
from __future__ import annotations

import numpy as np
from lanky.prelude import Real
from loopty import Arr, Fin, Schedule, kernel, library
from loopty.executor import emit_code


@kernel
def combine(
    x: Arr[Fin[n], Real],
    y: Arr[Fin[n], Real],
    z: Arr[Fin[n], Real],
    out: Arr[Fin[n], Real],
):
    for i in x.dom:
        out[i] = x[i] * y[i] + z[i]


@library(c="fma", within=1e-14)
def fused_combine(x: Real, y: Real, z: Real) -> Real:
    return x * y + z


k = combine
base = Schedule(k, target="c")
candidate = base.implement(k.out, using=fused_combine, inputs=(k.x, k.y, k.z))
print(emit_code(candidate))
for fact in candidate.facts():
    print(fact.status.value, fact.statement)
```

The generated assignment calls `fma(x[i], y[i], z[i])`. The original
schedule still compiles the original expression. Apply loop transformations
after selecting an implementation.

```python
run = candidate.split(k.i, 2).compiled()
x = np.array([1.0, 2.0, -3.0])
y = np.array([0.5, -0.25, 4.0])
z = np.array([1.5, 3.0, -1.0])
out = np.empty_like(x)
run(x=x, y=y, z=z, out=out)
np.testing.assert_allclose(out, x * y + z, rtol=1e-14, atol=1e-14)
```

## What the evidence covers

- **Decided** — Loopty substitutes the actual indexed reads into the
  Python reference and checks structural equality with the selected
  right-hand side. Swapping the first two inputs fails even though
  multiplication commutes. Use a separate rewrite for an algebraic step.
- **Assumed** — The target symbol must agree with that reference on the
  inputs in use. The declared allowance is
  `abs(actual - reference) <= within * (abs(reference) + 1)`.
  The proof gate rejects this new assumption against the original schedule.

A fused operation rounds once. With large products and cancellation, the
separately rounded expression can differ from the fused result by more than
the example allows. Check the contract for your input range. The small run
above only checks those three cells. Inspect the generated machine code and
measure on the intended target before claiming a speedup.

## Which regions can I select?

Start with a final `Real` array written by one assignment and never read by
another statement. Each array in `inputs` must supply one distinct scalar
read in the expression. Repeated uses of the same read are fine. A reduction,
a conditional expression, multiple different reads of a named input, or
an exact output falls outside this first substitution rule. Retargeting
replays the step and checks for a corresponding symbol on the new target.
