# Step 11 · Reuse a camera calibration

[All walkthroughs](showcases.md) · [Previous · Weighted graph](step-10.md) · [Next · Packet processing](step-12.md)

A camera splits incoming light equally between two filtered paths.
Each pixel sees different filters. Over a series of exposures the
brightness changes, while the filters stay fixed. How many filter
calculations are necessary?

[Download the program](../examples/steps/step_11.py) and run
`python step_11.py` with Loopty, Lanky, NumPy and a C compiler.
The tiny camera has three pixels and four exposures.

## One pixel at a time

A filter with optical depth `d` lets through a fraction `exp(-d)`
of the incoming light. A clear filter lets everything through.
A depth of about 0.693 lets half through. If the two paths have
these depths, every exposure sends three quarters of its light
to this pixel.

```text
Exposure        0       4       8      12
Clear path      0       2       4       6
Half path       0       1       2       3
Pixel total     0       3       6       9
```

The kernel writes one formula for each pixel `i` and exposure `j`.

```text
image[i,j] = (exp(-near[i]) + exp(-far[i])) * 0.5 * light[j]
              └──────── same for every j ────────┘
```

## Choose what to save

From a checkout, run the snippets below together. `call` finds a call
to a mathematical function in the expression writing `image`. Both
filters use `exp`. Specify which one by choosing the input it reads.

```python
from examples.steps.step_11 import camera
from loopty import Schedule
from loopty.math import exp

direct = Schedule(camera)
first = camera.image.call(exp, reading=camera.near)
second = camera.image.call(exp, reading=camera.far)
both = first + second
table = direct.precompute(both, over=camera.i, name="T")
inline = table.substitute(table.T)
```

`both` selects the sum of the calls. It depends on `i` alone. Store
one value per pixel in `T`, then use `T[i]` wherever this sum appears.
`substitute` reverses that choice. Each schedule remains available for
comparison. Replacing `both` by the whole formula would require the
exposure index too, because `light[j]` changes with `j`.

## How small can the table get?

Once all four exposures of a pixel are done, its filter value can
be discarded. Keep a single private slot, reused by successive pixels.

```python
storage = direct.storage(direct.part(both, over=camera.i))
storage.stage(name="T", at=(camera.i,), memory="private")
local = direct.materialize(storage)
report = local.explain(of=local.T, point={"i": 1}, sizes={"m": 3, "n": 4})
assert report.lifetime.slot == [0]
assert report.lifetime.readers == 4
print(*local.history, sep="\n")
```

Follow `T` from the first edit. `precompute` adds a producer.
`fuse` brings production and consumption into one loop over pixels.
`contract` assigns every filter value to slot zero. At **Result**,
inspect who occupied the slot earlier and who gets it next.

<div id="trace"></div>

The expression reads only the fixed depths for the current pixel.
Computing it once therefore supplies exactly the values needed for all
exposures. Every read of the current value finishes before the next
pixel overwrites it. Loopty checks the access order and slot reuse.
The program also checks all four schedules against a NumPy calculation
which evaluates the two paths separately.

## What changed?

| Schedule | Exponential evaluations in the source for 3 × 4 | Temporary filter values |
| --- | ---: | ---: |
| Direct or substituted | 24 | 0 |
| Whole table | 6 | 3 |
| Fused private slot | 6 | 1 |

For 256 pixels and 1,024 exposures the scheduled count falls from
524,288 exponential evaluations to 512. A compiler may also move
invariant calculations out of a loop. Measure before drawing any
conclusions about execution time.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 0 python step_11.py --bench 256 1024
```

Choose a free core. Each timing includes the table fill when present.
The program reports median microseconds over 31 shuffled rounds.
For other patterns see [expression selection](selection.md) and
[storage plans](storage-plans.md).

## One measured run

<!-- timing Camera · 256 pixels by 1,024 exposures on one AVX2 core -->
| Schedule | Median µs |
| --- | ---: |
| Direct | 3,792.243 |
| Table | 118.425 |
| Inline again | 3,793.422 |
| Private slot | 116.518 |

On this single core the private slot was 32.55× faster than the direct
FP64 Loopty computation. The table came close. Both saved repeated
exponentials across 1,024 exposures. Inlining brought the cost back.
Try fewer exposures to see how much reuse matters.
