# Compute one answer per cycle

Picture five sensors. Four form a ring. A quarter-turn reverses their
readings. The fifth is fixed in the middle. Knowing one reading on
the ring tells us the other three.

```text
           0 (+3)
           ↘
  2 (−3)   4 (0)   3 (−3)
           1 (+3)

Quarter-turn     0 → 3 → 1 → 2 → 0      4 → 4
```

A **permutation** sends each position to another position, hitting
each destination exactly once. The positions visited before returning
to the start form a **cycle**. Here the ring and the center form two
cycles. We can choose one **representative** of each cycle and compute
just those two outputs.

## Describe the movement and signs

The following program runs on a CPU. Save it in a file with Loopty,
NumPy, Lanky and a C compiler installed.

```python
from __future__ import annotations

import numpy as np
from lanky.prelude import Real
from loopty import Arr, Fin, Schedule, kernel
from loopty.stdlib.symmetry import Permutation, permute

@kernel
def weighted(x: Arr[Fin[n], Real], d: Arr[Fin[r], Real], y: Arr[Fin[r], Real]):
    for z in y.dom:
        y[z] = 0.0
    for i in x.dom:
        for j in y.dom:
            y[j] = y[j] + x[i] * d[j]

# Position 0 goes to 3, position 1 goes to 2, and so on.
turn = Permutation((3, 2, 0, 1, 4))
assert turn.cycles() == ((0, 3, 1, 2), (4,))
assert turn.then(turn).image == (1, 0, 3, 2, 4)

# Permit regrouping of the sum. Rotate its three terms in step with
# the five output positions. The weights stay fixed under this rotation.
s = Schedule(weighted).realize(weighted.y, tree=True)
plan = permute(
    s, weighted.y,
    reduction=Permutation((1, 2, 0)),
    columns=turn,
    signs={weighted.x: +1, weighted.d: -1},
)
assert plan.output_sign == -1
assert plan.representatives == (0, 4)

x = np.array([2., 2., 2.])
d = np.array([3., 3., -3., -3., 0.])
y = np.empty_like(d)
run = plan.prepare(x=x, d=d, y=y, rtol=0, atol=0)
run()
np.testing.assert_array_equal(y, [18, 18, -18, -18, 0])
```

The sign `+1` means a value stays the same after one move. The sign
`-1` means it changes sign. Multiplying the signs gives `-1` for the
contribution to the output. The checker derives that result from the
scheduled expression. Try changing `d[4]` to `1` before preparation.
The center moves to itself and its value must equal its own negative.
Only zero passes this check.

For a half-turn, `turn.then(turn)` composes the index maps. The input
sign of `d` for a half-turn is `+1` since it changes sign twice.
Supply signs for the particular move you want the checker to verify.

## Why does reconstruction work?

Write `F(i,j)` for a single contribution, `R` for the permutation of
the terms and `C` for the permutation of the outputs. Suppose the
checker derives `F(R(i), C(j)) = s × F(i,j)`. Over the reals, wherever
the operations are defined, the following equalities hold.

```text
y[C(j)] = sum over i of F(i, C(j))
        = sum over i of F(R(i), C(j))     every term appears once
        = s × sum over i of F(i, j)
        = s × y[j]
```

Every step around a cycle multiplies the output by `s`. If `s = -1`
and a cycle has odd length, one lap negates the starting value. The
reconstruction therefore uses zero throughout that cycle.

## What gets checked?

- The checker accepts a dense host calculation with two independent
  axes, a zero-initialized FP64 sum, direct vector references and
  supported pointwise temporaries. It checks the full index rectangle
  and refuses incompatible signs in a sum or an unsupported expression.
- Each input must match the length and signed permutation of its axis.
  Preparation copies and checks the data, runs the full kernel and
  compares against the reconstructed result with the given tolerances.
  Prepare again to use different inputs. The prepared call uses the
  private copies.
- The algebraic argument allows a reordering of terms. Floating-point
  rounding can change. The concrete comparison covers this particular
  input. The small integers in this example permit a zero tolerance.
- The reduced kernel keeps every term of the sum. Each reuse computes
  one column per cycle and gathers the answers in output order. For short
  sums, reconstruction can cost more than computing every column.

For a simpler reversal of two antisymmetric grids, [Step 06](step-06.md)
uses `reflect`. That specialization shares the sign checker and can
reconstruct the answer with two contiguous slices.
