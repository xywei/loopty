# Step 4. Computing optical transmission

A filter must block more than half of the incident light. The supplier
offers thicknesses in increments of 0.01 mm. To select the thinnest
acceptable filter, compute the fraction of light transmitted through
the material at each thickness.

The detector averages 16 wavelength bands. Each bar shows one band's
transmission. The horizontal line marks 50% for an individual band.
The acceptance criterion applies to the mean across all bands.

<div id="spectrometer"></div>

With the default absorption rates, a 1 mm sample transmits 61.26% of
the light. The first thickness that passes is **1.48 mm**. Doubling
the absorption strength halves the required thickness because the
transmission depends on the product of thickness and absorption rate.

## 1. Set up a thickness grid and a reference answer

Start with a new file named `solver_4.py`. Append the Python blocks in
order. You need [Loopty, NumPy and a C compiler](setup.md). You can
complete the selection on a CPU and inspect the GPU schedule without
installing a GPU driver.

A band with absorption rate `r` per millimeter transmits a fraction
`exp(−x × r)` at thickness `x` millimeters. We assume equal incident
intensity, uniform material and no scattering or reflection. Each band
has four identical sensors. Start with a direct calculation over all
64 sensors so we have a reference for subsequent changes.

```python
from __future__ import annotations

import numpy as np
from lanky.prelude import Real
from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.math import exp

depths = np.arange(801, dtype=np.float64) / 100
rates = np.arange(1, 17, dtype=np.float64) / 16
```

Integer step numbers give exactly 801 positions, including 0 and 8 mm.
At position 100 the thickness is 1 mm. The first band transmits
`exp(−1/16) ≈ 0.9394`, while the last transmits `exp(−1) ≈ 0.3679`.
We need the mean of all the readings in that row.

```text
                sensor bank 1        bank 2       bank 3       bank 4
depth 0.00      1   …   1            1 … 1        1 … 1        1 … 1    →  1.0000
depth 1.00      .94 …  .37           same         same         same     →  0.6126
                └ 16 bands ┘                                            row mean
```

In NumPy, `x[part, None]` adds a column axis. Multiplying that column by
the row of 64 rates produces a table with one row per depth. The
reference limits the temporary to 4,096 rows for larger inputs.

<!-- include: reference -->
```python
def reference(x, rates):
    # Keep all 64 terms for the independent NumPy check. Work in small
    # pieces so a million samples never require a million-by-64 table.
    full = np.tile(rates, 4)
    result = np.empty_like(x)
    for start in range(0, len(x), 4096):
        part = slice(start, start + 4096)
        result[part] = np.exp(-x[part, None] * full).mean(axis=1)
    return result
```

```python
expected = reference(depths, rates)
np.testing.assert_allclose(expected[[0, 100, 200]], [1, .612573, .405874],
                           rtol=0, atol=5e-7)
print(expected[[0, 100, 200]])
```

Run `python solver_4.py`. The three entries correspond to a blank,
1 mm and 2 mm. The blank should transmit all the light.

## 2. Write one reduction per sample

Call the sum over 16 bands `S`. The four banks give `(4 × S) / 64 = S / 16`
over the reals. This saves 48 exponential evaluations per sample. Different
sensor gains or independent noise would invalidate the substitution.
We will check the effect of floating-point rounding against the full table.

First compute just the sum. A **kernel** specifies what to compute over
indexed arrays. In `Arr[Fin[n], Real]`, `Fin[n]` gives the legal indices
`0` through `n−1`. Repeating `n` ties the output length to the number of
depths. The rate array has its own length `m`. Postponed annotations let
Loopty read these symbolic sizes from the function signature.

<!-- include: total -->
```python
@kernel
def total(depth: Arr[Fin[n], Real], rates: Arr[Fin[m], Real], out: Arr[Fin[n], Real]):
    for i in depth.dom:
        out[i] = reduce_sum(exp(-depth[i] * rates[j]) for j in rates.dom)
```

`depth.dom` visits each input position `i`. For that fixed position,
`reduce_sum` accumulates the terms indexed by `j` and produces one
number. No other position writes `out[i]`. Loopty reads this expression
when constructing the kernel, so use `loopty.math.exp` inside it and
NumPy's `np.exp` in the reference.

```python
sums = np.full_like(depths, np.nan)
sum_bands = Schedule(total).compiled()
sum_bands(depth=depths, rates=rates, out=sums)
np.testing.assert_allclose(sums / 16, expected, rtol=1e-13, atol=1e-15)
assert sums[0] == 16
```

The default schedule generates CPU code. `compiled()` returns a callable
that writes into the array supplied as `out`. Starting with NaNs makes
an unwritten entry visible in the comparison.

## 3. Normalize in the kernel and select the filter

The preceding version makes a second pass over the sums in Python.
Move the division to the expression that writes the output. Fix the
rate array length at 16 so the denominator matches the number of bands.

<!-- include: transmission -->
```python
@kernel
def transmission(
    depth: Arr[Fin[n], Real], rates: Arr[Fin[16], Real], out: Arr[Fin[n], Real]
):
    for i in depth.dom:
        out[i] = reduce_sum(exp(-depth[i] * rates[j]) for j in rates.dom) / 16.0
```

<!-- include: validate -->
```python
def validate(depth, rates):
    if depth.ndim != 1 or not len(depth) or rates.shape != (16,):
        raise ValueError("expected one or more depths and exactly 16 rates")
    if any(not np.isfinite(a).all() or np.any(a < 0) for a in (depth, rates)):
        raise ValueError("expected finite, nonnegative depths and rates")
```

```python
validate(depths, rates)
signal = np.empty_like(depths)
scan = Schedule(transmission).compiled()
scan(depth=depths, rates=rates, out=signal)
np.testing.assert_allclose(signal, expected, rtol=1e-13, atol=1e-15)

passing = np.flatnonzero(signal < 0.5)
if not passing.size:
    raise ValueError("No thickness on this grid meets the limit")
first = passing[0]
for i in range(max(0, first - 1), first + 1):
    print(f"{depths[i]:.2f} mm   {signal[i]:.4%}")
```

The grid is in increasing order, so the first passing entry is the
thinnest available filter. Check both sides of the transition.

```text
1.47 mm   50.0164%
1.48 mm   49.8102%
```

Change the rate scale to `2` by multiplying `rates` by two **before**
computing `expected`. The continuous cutoff halves, and the discrete
answer rounds up to the next passing grid point. Recompute the three
reference values in section 1 or remove that calibration-specific check.
For production use, include cut tolerances and measurement uncertainty.

The browser also shows how rounding each band and partial sum to 32 bits
affects a decision near the threshold. The tolerances above apply to
the tested double-precision inputs.

## 4. Assign samples to GPU work items

A 512 × 512 thickness map contains 262,144 samples. We can process
independent samples in parallel. Keep each sum within one work item
so no partial sums have to cross a work group boundary.

<!-- include: plan -->
```python
def plan(kernel=transmission, width=0):
    if not width:
        return Schedule(kernel)
    # i = group * width + item is unique by integer division. Each item
    # sums a complete ray in order. Split guards inactive items at the end.
    i = kernel.i
    return (
        Schedule(kernel, target="opencl")
        .split(i, width)
        .on_groups(i.outer)
        .on_items(i.inner)
    )
```

Read the schedule from top to bottom. `width=0` keeps the CPU schedule.
A positive width requests OpenCL. `split` replaces the index `i` with
two coordinates. `on_groups` assigns the outer coordinate to a work
group and `on_items` assigns the inner one to a work item in that group.

```text
sample i       0     1     …    63   │  64     —      …     —
group          0     0     …     0   │   1     1      …     1
item           0     1     …    63   │   0     1      …    63
action        sum   sum    …   sum   │  sum   skip    …   skip
```

Each rectangle below represents one work item. Green items evaluate
the kernel and gray items skip it. Change the count from 64 to 65 to
see the cost of a partially occupied group. Then reduce the width to 16.

<div class="application" id="ray-map"></div>

For 65 samples and width 64, division with remainder gives the unique
coordinates `(i // 64, i % 64)`. The guard excludes positions past the
end. Inspect the first item of the second group without launching it.

```python
gpu_plan = plan(width=64)
report = gpu_plan.explain(point={"i": 64}, sizes={"n": 65})
print(report.to_dict()["steps"][-1]["coordinates"])
```

Select samples 63 and 64 in the trace. Compare the coordinates before
and after the split. The band index remains within the same sum.

<div id="trace"></div>

## 5. Run a calibrated scan with the full program

Download both CSV files above. With [Loopty and a C compiler](setup.md)
installed, use the first command to evaluate the selected thickness and
calibration. The second generates a reproducible synthetic scan with
the default calibration.

```bash
python step_4.py --input depths.csv --rates calibration.csv --output scan.csv
python step_4.py --rows 262144 --output synthetic.csv
```

The sample CSV includes a blank, the selected thickness and twice that
thickness. At the default settings, the results rounded to six decimal
places are as follows.

| Thickness in mm | Fraction transmitted |
| ---: | ---: |
| 0 | 1.000000 |
| 1 | 0.612573 |
| 2 | 0.405874 |

Replace `depths.csv` with your own single column headed `depth_mm`.
Use a second file with the header `rate_per_mm` and 16 absorption rates,
one per band. Both columns take finite, nonnegative numbers. The result
preserves the input order. Read `transmission` as a fraction from zero to
one. The command checks the scan and prints timing and error statistics.

## 6. Account for allocations and transfers

The first GPU implementation returned the sums to the CPU for division
and allocated input and output buffers on every scan. The next two
variants first move the division to the GPU, then reuse the buffers.
All GPU variants keep the calibration on the device.

| Complete scan, warm median | Run A | Run B |
| --- | ---: | ---: |
| Native C on CPU | 31.670 ms | 31.493 ms |
| GPU, fresh buffers, divide on CPU | 2.074 ms | 2.018 ms |
| GPU, fresh buffers, divide on GPU | 1.712 ms | 1.598 ms |
| GPU, reuse one full pair of buffers | **1.502 ms** | **1.425 ms** |
| GPU, four chunks, one slot | 2.757 ms | 2.783 ms |
| GPU, four chunks, two slots in A and three in B | 2.220 ms | 2.118 ms |

For this scan, moving the division and reusing a full pair of buffers
reduced the median time in run A by 28%. Both timings include the
return transfer to the host.

## 7. Process a scan in smaller blocks

A full pair needs 4 MiB of GPU storage for the two arrays. One slot for
65,536 samples needs 1 MiB. Two slots can run this same scan with half
the full pair's storage, plus the shared table and runtime overhead.
The benchmark keeps several alternatives alive together, so its total
memory use will be higher.

```text
slot A    upload 0 → compute 0 → download 0 → reuse for chunk 2
slot B       upload 1 → compute 1 → download 1 → reuse for chunk 3
```

A slot owns a queue that executes those arrows in order. Separate queues
allow overlap. The driver and hardware decide how much occurs. Each
chunk reads independent depths, shares only the constant table, and
writes its own output slice. The last chunk can be shorter. Reusing a
slot waits for its download, so new input cannot overwrite an active
buffer. Two slots saved about 19% over one in run A. The extra launches
still made this slower than one full scan.

If the preceding and following computations run on the GPU, the data
can stay on the device. With both transfers excluded, launch through
completion took 0.430 ms in A and 0.422 ms in B. In the example,
`upload` supplies the input, `launch().wait()` performs the timed work
and `download` collects a snapshot for verification outside the timer.

## 8. Reuse the pipeline in Python

The same `Pipeline` accepts other schedules. Give it an in-order OpenCL
queue, read-only arrays in `fixed` and the shape and type of each output
**per row**. Here the empty shape `()` means one number per sample.
The first batch establishes the input type and row shape. Later batches
can have a different row count.

```python
from loopty.stdlib.staging import Pipeline

def process_scans(queue, rates, batches):
    pipe = Pipeline(
        plan(width=64), queue, rows=65536, slots=2,
        fixed={"rates": rates}, outputs={"out": ((), np.float64)},
    )
    for batch in batches:
        yield pipe(depth=batch)["out"]
```

Supply nonempty, contiguous NumPy arrays of double precision and feed
one batch at a time from a single thread. The caller must ensure each
chunk is an independent problem that writes every output. This works for
a scan. A blur that reads across the chunk boundary would need
[neighboring rows](step-3.md).

## 9. Repeat the comparison

Install PyOpenCL and select a GPU supporting double precision. To list
devices, run the following in a shell. For a key such as `opencl:0:0`,
pass the platform and device indices `0:0` to `--gpu`.

```sh
python - <<'PY'
from loopty.stdlib.devices import discover

for device in discover(opencl=True):
    if device.fp64 and "GPU" in device.kind:
        print(device.key, device.name)
PY
```

```bash
python step_4.py --gpu 0:0 --rows 262144 --chunk 65536 --slots 2 --save scan2.json
python step_4.py --gpu 0:0 --rows 262144 --chunk 65536 --slots 3 --save scan3.json
```

Both runs used NVIDIA OpenCL driver 470.256.02 and a two-logical-thread
host limit. Run A started with a fresh application cache. The table
reports medians of seven warm calls in shuffled order. Each timed call
starts with depths in host memory and ends with the mean back on the
host. File I/O, setup, compilation, calibration upload, warmup and
verification are outside the timer. The separate resident trial ran
last. Across both scans the largest observed absolute difference from
the 64-term reference was 4.45 × 10⁻¹⁶ or less.
[Inspect the raw measurements](https://github.com/xywei/loopty/blob/main/docs/application-runs.json).

## 10. Select the output needed by the application

The timings above cover a full transmission map. A sorting line may
need only a pass decision for each sample. With fixed absorption rates,
one can solve for the cutoff once and compare each thickness against
it. [Computing a transmission map or a pass decision](spectral-study.md)
compares the alternatives for three calibrations, including measured
absorption coefficients for water.
