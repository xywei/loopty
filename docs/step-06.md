# Step 06 · Integrate reflected rays

[All walkthroughs](showcases.md) · [Previous · Exchange fewer messages](step-05.md)

A ray passes at a horizontal distance `d` from the center of a symmetric
object. A second ray at `-d` sees the same object in reverse. Can we get
both answers from one calculation?

```text
offset        -3     -2     -1      0     +1     +2     +3
compute        A      B      C      D
reflect                                    C      B      A
```

Run `python step_06.py` with Loopty, NumPy, Lanky and GCC installed. The
small check covers odd and even numbers of rays. For the numerical rule
and a version that saves every sample, see [batched quadrature](rays.md).

## From samples to running sums

Each ray has one contribution per midpoint `t`. The transformed position
is `p = sinh(t)` and the weight is `w = cosh(t)`. Add
`w / sqrt(1 + (p - d)²)` to the ray's running total. At the end multiply
by the spacing between midpoints.

```python
from examples.steps.step_06 import rays
from loopty import Schedule

ordered = Schedule(rays)
across_rays = ordered.simd(rays.j)
native = across_rays.with_host_isa(contract=False)
```

Read the schedule in three lines. The original visits one midpoint
after another. At any midpoint, ray `j` reads and writes only its own
total. `simd` asks the CPU to process adjacent rays together. The last line
targets this CPU's instructions while keeping multiplication and addition
separate. Swapping `j` for `i` in the SIMD request would let two midpoint
updates overwrite the same partial sum.

## When can we reflect?

Negate both `t` and `d`. The position changes sign. The weight stays the
same. Squaring removes the sign change in `p - d`. Reversing the list of
midpoints therefore gives the same sum over the reals. In floating point
the last bits can differ. The example checks relative error against NumPy
at `1e-13` and reports the integration error separately using the exact
antiderivative `asinh(x - d)`.

Before preparing a repeated call we check that both arrays are exactly
symmetric. They must remain fixed. Only the first half, including any
center ray, needs to run. A reverse copy fills the other half. For
arbitrary offsets the full SIMD schedule still applies.

## Measure the transformation

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskset -c 0 python step_06.py --bench 4096 --nodes 128
taskset -c 0 python step_06.py --bench 4095 --nodes 129
```

Pick a free core. The table gives median microseconds per unscaled sum
over 21 shuffled rounds on one AVX2 core. All paths recompute the weights
and write all outputs. The reflected path pays for the reverse copy.
Compilation, the once-per-input symmetry check, binding and final scaling
are outside the timed interval.

| Nodes × rays | NumPy table | C, one ray at a time | Loopty, all rays | Loopty, reflected |
| --- | ---: | ---: | ---: | ---: |
| 128 × 4,096 | 6,564.28 | 2,845.42 | 2,860.38 | **1,450.69** |
| 129 × 4,095 | 6,326.20 | 2,870.75 | 2,883.94 | **1,461.86** |

The two full traversals took nearly the same time. Exploiting symmetry
saved almost half the work. The same identity could also speed up a C
implementation that currently evaluates every ray.
