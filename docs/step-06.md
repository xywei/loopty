# Step 06 · Integrate reflected rays

[All walkthroughs](showcases.md) · [Previous · Exchange fewer messages](step-05.md) · [Next · Smooth readings](step-07.md)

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

Select rays 1 and 5 to compare the mirror positions. Expand the implementation details to see the [permutation cycles](symmetry.md).

<div id="trace"></div>

Negate both `t` and `d`. The position changes sign. The weight stays the
same. Squaring removes the sign change in `p - d`. Reversing the list of
midpoints therefore gives the same sum over the reals. In floating point
the last bits can differ. The example checks relative error against NumPy
at `1e-13` and reports the integration error separately using the exact
antiderivative `asinh(x - d)`.

## Check the specialization

In a checkout, add this block after `native` above. The [reflection
checker](../src/loopty/stdlib/symmetry.py) follows the actual array
assignments in the scheduled kernel.

```python
import numpy as np
from loopty.stdlib.symmetry import reflect

tree = native.realize(rays.out, tree=True)
reflected = reflect(tree, rays.out)
print(dict(reflected.parity))

t = np.array([-0.75, -0.25, 0.25, 0.75])
offset = np.arange(-3., 4.) / 6
out = np.empty_like(offset)
run = reflected.prepare(t=t, offset=offset, out=out, rtol=1e-13, atol=0.)
run()
np.testing.assert_array_equal(out, out[::-1])
```

Why request a reduction tree if we still add each ray's samples in order?
Reflecting a ray takes the answer obtained by adding its partner's
samples **in reverse order**. `realize` records permission to change the
grouping and order of a floating-point sum. It refuses exact accumulations.

The checker follows three steps.

1. Check the index sets. The update visits the full rectangle of samples
   and rays. Flipping both indices maps it onto itself. Dense storage,
   pointwise local arrays and a single zero-initialized sum keep the
   correspondence unambiguous.
2. Propagate signs through the expression. In the printed record, `-1`
   means **odd** (the value changes sign) and `+1` means **even** (it
   stays the same). Each contribution must be even.
3. Copy the input vectors and check that each equals its own negated
   reversal. Compute all rays once and compare them against the half
   calculation plus reflection at the requested tolerances. Only then
   return the prepared call.

| Quantity | After reversing both grids | Sign |
| --- | --- | --- |
| `t` and `offset` | Both negated | −1 |
| `points = sinh(t)` | Negated | −1 |
| `weights = cosh(t)` | Unchanged | +1 |
| `points - offset` | Negated | −1 |
| `1 + (points - offset)²` | Unchanged | +1 |
| Weight divided by `sqrt(1 + (points - offset)²)` | Unchanged | +1 |

For seven rays, the prefix includes the center exactly once. Four sums
and a reverse copy produce all seven values. The prepared call uses
private input snapshots. Changing the original arrays leaves those
snapshots untouched. Prepare again to use new grids.

Try changing the first offset to `-0.4` before preparation. The guard
rejects the asymmetric grid. The full SIMD schedule still handles such
inputs. The parity argument applies to real expressions where the
operations are defined. The FP64 comparison covers the fixed input
and this implementation. It gives no error bound for other inputs.

## Measure the transformation

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskset -c 0 python step_06.py --bench 4096 --nodes 128
taskset -c 0 python step_06.py --bench 4095 --nodes 129
```

Pick a free core. The table gives median microseconds per unscaled sum
over 21 shuffled rounds on one AVX2 core. All paths recompute the weights
and write all outputs. The reflected path pays for the reverse copy.
Compilation, input snapshots, binding, the initial comparison against
the full kernel and final scaling are outside the timed interval.

<!-- timing AVX2 · one core, unscaled sums on fixed inputs -->
| Nodes × rays | NumPy table | C, one ray at a time | Loopty, all rays | Loopty, reflected |
| --- | ---: | ---: | ---: | ---: |
| 128 × 4,096 | 6,046.31 | 2,645.69 | 2,657.34 | **1,364.67** |
| 129 × 4,095 | 5,880.89 | 2,666.51 | 2,700.95 | **1,373.02** |

The two full traversals took nearly the same time. Exploiting symmetry
saved almost half the work. The same identity could also speed up a C
implementation that currently evaluates every ray.
