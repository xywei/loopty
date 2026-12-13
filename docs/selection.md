# Select an expression

A kernel can contain several computations that could move out of the same
loop. Name the one you want by what it computes and what it reads.

```python
from __future__ import annotations

from lanky.prelude import Real
from loopty import Arr, Fin, Schedule, kernel
from loopty.math import exp

@kernel
def blend(
    x: Arr[Fin[m], Real],
    z: Arr[Fin[m], Real],
    w: Arr[Fin[n], Real],
    y: Arr[Fin[m], Fin[n], Real],
):
    for i, j in y.dom:
        y[i, j] = (exp(x[i]) + exp(z[i])) * w[j]

s = Schedule(blend, target="c")
left = blend.y.call(exp, reading=blend.x)
table = s.precompute(left, over=blend.i, name="T")
```

The fill computes `T[i] = exp(x[i])`. The consumer computes
`(T[i] + exp(z[i])) * w[j]`. Passing `blend.y` in place of `left` would
select the whole sum because both exponentials depend only on `i`.

## Try a different lifetime

Start from the same schedule and put just the selected value in private
storage for one iteration of `i`. All iterations of `j` can reuse it.

```python
part = s.part(left, over=blend.i)
plan = s.storage(part)
plan.stage(name="T", at=(blend.i,), memory="private")
local = s.materialize(plan)
assert local.windows["T"].private
```

To stage the input itself, use `blend.y.read(blend.x)` in place of
`left`. This moves the read of `x[i]` and leaves the exponential in the
consumer. See [storage plans](storage-plans.md) for placement and lifetime
constraints.

## What makes a match unique?

- `y.call(exp)` selects a single occurrence of the Loopty math function
  in the expression writing `y`. In this example it finds two and fails.
  `reading=` keeps only calls that read the named array, including reads
  inside nested expressions.
- `y.read(x)` selects one distinct load. Repeated reads of `x[i]` share a
  table. A writer reading both `x[i]` and `x[j]` is ambiguous.
- Resolution uses the current schedule when applying `part` or
  `precompute`. After storing `left`, trying to store it again in the
  same writer finds no match. Handles from another kernel are refused.

Loopty checks uniqueness before checking `over=`. A selector cannot
authorize an unsafe move or silently pick the first eligible expression.
The resulting schedule records the selector in its history and carries
the usual precomputation checks in `facts()`.
