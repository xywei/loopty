# Choose a target implementation

Use `Schedule.implement` to lower a scalar expression to a target function.
Here the Python kernel computes `x[i] * y[i] + z[i]`. One schedule uses a
fused multiply-add in C. The kernel remains the reference for both.

```python
from __future__ import annotations

import numpy as np
from lanky.prelude import Real
from loopty import Arr, Fin, Schedule, kernel, library
from loopty.backends.executor import emit_code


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

The generated assignment calls `fma(x[i], y[i], z[i])`. Apply loop
transformations after selecting an implementation.

```python
run = candidate.split(k.i, 2).compiled()
x = np.array([1.0, 2.0, -3.0])
y = np.array([0.5, -0.25, 4.0])
z = np.array([1.5, 3.0, -1.0])
out = np.empty_like(x)
run(x=x, y=y, z=z, out=out)
np.testing.assert_allclose(out, x * y + z, rtol=1e-14, atol=1e-14)
```

## Select part of an assignment

The same declaration applies inside a larger expression. In the following
kernel, `x[i]` is an argument to the fused operation and `x[0]` scales
the result. The [selector](selection.md) determines which reads supply
the arguments.

```python
@kernel
def weighted_combine(
    x: Arr[Fin[n], Real],
    y: Arr[Fin[n], Real],
    z: Arr[Fin[n], Real],
    out: Arr[Fin[n], Real],
):
    for i in x.dom:
        out[i] = (x[i] * y[i] + z[i]) * x[0]


k = weighted_combine
region = k.out.read(k.x) * k.out.read(k.y) + k.out.read(k.z)
weighted = Schedule(k).implement(
    region, using=fused_combine, inputs=(k.x, k.y, k.z),
)
print(emit_code(weighted))
print(weighted.facts()[-1].statement)
```

The generated code multiplies the result of `fma` by `x[0]`. Passing the
whole output `k.out` would leave two distinct reads of `x` in the region,
so Loopty would reject that selection.

## What the evidence covers

- **Decided** — Loopty substitutes the actual indexed reads into the
  Python reference and checks structural equality with the selected
  expression. Swapping the first two inputs fails even though
  multiplication commutes. Use a separate rewrite for an algebraic step.
- **Assumed** — The target symbol must agree with that reference on the
  inputs in use. The declared allowance is
  `abs(actual - reference) <= within * (abs(reference) + 1)`.
- **Assumed for a nested call** — The complete output must also agree with
  the original kernel under its per-element tolerance. A later multiplication
  or cancellation can amplify the error in the selected region. Loopty
  records this separate obligation as `implementation-output`.

The proof gate rejects new assumptions against the original schedule.

A fused operation rounds once. With large products and cancellation, the
separately rounded expression can differ from the fused result by more than
the example allows. The numerical check above covers three cells. Test the
contract on the intended input range and measure on the target device.

## Which regions can I select?

Choose a final `Real` array with one assignment and no readers. You can
select the whole assignment or one expression inside it. Each array in
`inputs` must supply one distinct scalar read in the selected expression.
Repeated uses of that read are allowed. Reductions, conditional expressions,
index replacements and exact outputs are unsupported. Retargeting replays
the step and checks for a corresponding symbol on the new target.
