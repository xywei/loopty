# Simulate a spectrometer

Your supplier can cut a filter to the nearest hundredth of a millimetre.
You need it to block more than half the incoming light. How thin can you
make it?

Set **Thickness** to 1 mm. The detector still sees 61% of the light.
Try 2 mm, then find the first thickness that passes. Each bar shows how
much light gets through in one of 16 bands. The line halfway up the
chart marks 50% for an individual band. The detector averages all 16.

<div id="spectrometer"></div>

At the starting absorption strength, **1.48 mm** is the first passing
setting. A stronger absorber lets you use a thinner filter. Try doubling
the strength. Can you explain why doubling thickness has the same effect?

## Take the experiment to your bench

Save both CSV files above and download the example. Run it with Loopty,
NumPy and a C compiler. The first command uses your chosen thickness and
calibration. The second creates a reproducible synthetic scan.

```bash
python step_53.py --input depths.csv --rates calibration.csv --output scan.csv
python step_53.py --rows 262144 --output synthetic.csv
```

The sample CSV contains a blank, your sample and a sample twice as thick.
For the initial controls the output, rounded here, should look like this.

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

This simplified model assumes equal incident intensity per band, a
uniform material and no scattering or reflection. It predicts a mean
signal. To choose a production thickness you would also need measured
calibration, cut tolerances and a margin for measurement uncertainty.

## Why the shortcut works

A beam crossing `x` millimetres retains a fraction `exp(−x × rate)`.
Only the product matters, explaining the slider experiment. Our model
has four identical sensors per band. Let `S` be the sum of the 16
fractions. Averaging 64 sensors gives `(4 × S) / 64 = S / 16`.

This equality lets us skip 48 exponentials per sample. It requires
identical copies. Four independent, noisy measurements of the same
band would still be worth keeping. To test the shortcut, the example
independently evaluates all 64 contributions in NumPy.

Here is a calibration check you can run in a checkout. Set every rate to
one. Every band now gives the same result, so the mean at one millimetre
must be `exp(−1)`.

```python
import numpy as np
from examples.steps.step_53 import cpu

scan = cpu(np.ones(16))
signal = scan(np.array([0.0, 1.0, 2.0]))
np.testing.assert_allclose(signal, [1.0, np.exp(-1), np.exp(-2)])
```

**What if a reading is close to the cutoff?** The browser rounds each
band and running sum to 32 bits in its second calculation. Python and the
compiled kernels use 64 bits. Rounding can move a value across a threshold
even when the algebra is exact. The example checks every result with
relative tolerance 10⁻¹³ and absolute tolerance 10⁻¹⁵. This test covers the
supplied data. It gives no universal error bound for future scans.

## A fast calculation can still leave you waiting

A scan of 262,144 positions could represent a 512 × 512 thickness map.
After [removing repeated work](step-49.md), why did the GPU still take
about two milliseconds? The detector needs the **mean**, but we were
sending back sums and dividing on the CPU. We also allocated new GPU
memory on every scan.

Start with one ray per GPU work item, a small independent task. Gather
64 adjacent items into a group. Item 0 in group 1 handles ray 64.
Choose ray 64 below to see why only one item in the final group of this
65-ray example writes a result. Each item finishes its own sum and
division without waiting for another item.

<div id="trace"></div>

Now move the division onto that same item. Keep the calibration on the
device and reuse space for input and output. The first three GPU rows
below change one thing at a time.

| Complete scan, warm median | Run A | Run B |
| --- | ---: | ---: |
| Native C on CPU | 31.670 ms | 31.493 ms |
| GPU, fresh buffers, divide on CPU | 2.074 ms | 2.018 ms |
| GPU, fresh buffers, divide on GPU | 1.712 ms | 1.598 ms |
| GPU, reuse one full pair of buffers | **1.502 ms** | **1.425 ms** |
| GPU, four chunks, one slot | 2.757 ms | 2.783 ms |
| GPU, four chunks, two slots in A and three in B | 2.220 ms | 2.118 ms |

**For scans this size, keep the full pair if it fits.** Moving the
division and reusing storage cut about 28% from the first GPU time in
run A. The result still crosses back to the host.

## When memory is tight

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

**If the next calculation runs on the GPU**, there is a different
timing to consider. With inputs already uploaded and results left on
the device, launch through completion took 0.430 ms in A and 0.422 ms
in B. This excludes both transfers. In the example, `upload` sets the
resident input, `launch().wait()` computes it and `download` collects a
snapshot for verification outside that timer.

## When the detector needs only a decision

Try the [spectral investigation](spectral-study.md) with measured water absorption coefficients. It compares a full scan with solving a fixed threshold once, including cases where the setup cost outweighs any savings.

## Reuse the pipeline in Python

The same `Pipeline` accepts other schedules. Give it an in-order OpenCL
queue, read-only arrays in `fixed` and the shape and type of each output
**per row**. Here the empty shape `()` means one number per sample.
The first batch establishes the input type and row shape. Later batches
can have a different row count.

```python
from examples.steps.step_53 import plan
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
a scan. A blur that reads across the chunk boundary would need extra
[neighbor data](step-37.md).

## Repeat the comparison

Use [device discovery](step-43.md) to select an OpenCL GPU supporting
double precision. Replace `0:0` with your platform and device indices.

```bash
python step_53.py --gpu 0:0 --rows 262144 --chunk 65536 --slots 2 --save scan2.json
python step_53.py --gpu 0:0 --rows 262144 --chunk 65536 --slots 3 --save scan3.json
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

For context, monitoring the entire session, including the warehouse
experiment and CPU checks, sampled 634 MiB peak GPU memory and about
3% average utilization at 150 ms intervals. This is too coarse to
characterize an individual scan. PyVkFFT was absent.
