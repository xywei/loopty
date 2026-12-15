# Keep several sums in flight

Imagine filling a table one square at a time. For each square you
fetch the same long list of numbers as its neighbors. A **register tile**
keeps a small rectangle of running totals in the CPU's working storage.
A **panel** holds an input strip close together in memory. You can use
a tile on its own or add panels for inputs that several rows need.

## Try a weighted sum

Suppose each measurement has a correction that depends on the row and
a weight that depends on the column. For each cell, correct every
measurement, multiply by its weight and add the results. Save both
blocks together and run them with Loopty, Lanky, NumPy and GCC installed.

```python
from __future__ import annotations
import numpy as np
from lanky.prelude import Real
from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.stdlib.tiles import register_tile

@kernel
def combine(
    correction: Arr[Fin[m], Fin[k], Real],
    reading: Arr[Fin[k], Fin[n], Real],
    weight: Arr[Fin[k], Fin[n], Real],
    total: Arr[Fin[m], Fin[n], Real],
):
    for i, j in total.dom:
        total[i, j] = reduce_sum(
            (correction[i, t] + reading[t, j]) * weight[t, j]
            for t in correction.dom[i]
        )

fixed = (Schedule(combine)
         .assume(combine.m == 3)
         .assume(combine.n == 5)
         .assume(combine.k == 7)
         .with_host_isa(contract=False))

tile = register_tile(fixed, combine.i, combine.j, rows=2, lanes=4)
packed = tile.pack(combine.reading, combine.weight, depth=3)
print(packed.panel_bytes)  # 2 panels × 3 terms × 4 lanes × 8 bytes = 192
```

A lane holds one number of a [CPU vector](host-vectors.md). With four
lanes and the default of one vector per row, a tile covers two rows and
four columns. The last column and last row test both boundaries.

```text
            j=0   1   2   3     4
      i=0   ┌──────────────┐   ┌───┐
            │    tile A    │   │ B │
        1   └──────────────┘   └───┘
        2   [    tile C    ]   [ D ]

Travel order     A → C       then       B → D
```

The change of order lets A and C use the same pair of panels. On the
first pass, the two panels contain columns 0 through 3 and terms 0
through 2. Store these partial sums before refilling the panels with
terms 3 through 5. One final term remains. On the right edge only the
first lane is valid. The generated loads read just this lane and the
stores leave the next row alone.

```python
rng = np.random.default_rng(71)
a = rng.random((3, 7))
b = rng.random((7, 5))
w = rng.random((7, 5))
expected = ((a[:, :, None] + b[None, :, :]) * w).sum(axis=1)

for candidate in (tile, packed):
    y = np.full((3, 5), np.nan)
    candidate.compiled()(correction=a, reading=b, weight=w, total=y)
    np.testing.assert_allclose(y, expected, rtol=1e-14)

print(*packed.schedule.history, sep="\n")
print(packed.source)
```

## How to check the implementation

- Follow the [schedule](explain.md) to inspect the tile and interchange.
  Every output belongs to exactly one row group and column group. There
  are no dependencies between output cells.
- Look for `lt_acc` in the generated C. Each lane begins with zero or
  the last saved partial sum and adds the next terms in order. A depth
  boundary stores the running total without regrouping the terms.
- The input strip indexed by `[t, j]` is independent of row `i`. Only
  the actual row and column extents can be copied. Once all row groups
  finish using a panel, its storage is available for the next strip.
- The adapter checks the domain and the access pattern before emitting
  C. The scalar schedule has Loopty's usual checks. Correctness of the
  C emitter and compiler still requires testing. The compiler decides
  which partial sums fit in registers.

## Supported inputs

Start with a C schedule and fix all positive extents with `assume` or
literal shapes. You can use `with_host_isa` to control contraction. The
adapter accepts one rectangular sum of additions and multiplications on
dense, disjoint FP64 arrays. Write to `[i, j]` and read direct indices
`[i, t]`, `[t, j]`, `[i]` or `[t]`. At least one input must use
`[t, j]`. Specify the strips to pack together in a single call.

Choose 1–16 rows, 1–4 vectors per row and 2, 4 or 8 lanes per vector.
The combined panel allocation is limited to 512 KiB. Larger panels trade
more stack space for fewer partial writes. Wider tiles can overwhelm
the available registers. [The packed product](../benchmarks/fixtures/packed_product.py) compares several shapes.
