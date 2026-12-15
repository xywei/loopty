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

## Run a calibrated scan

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

This simplified model assumes equal incident intensity per band, a
uniform material and no scattering or reflection. It predicts a mean
signal. To choose a production thickness you would also need measured
calibration, cut tolerances and a margin for measurement uncertainty.

## Reduce the number of exponential evaluations

For a band with absorption rate `r` per millimeter, the transmitted
fraction at thickness `x` millimeters is `exp(−x × r)`. In the model,
four identical sensors measure each of the 16 bands. If `S` is the sum
of the 16 transmitted fractions, the mean over all 64 sensors is
`(4 × S) / 64 = S / 16`.

The kernel therefore evaluates 16 exponentials per sample, saving
48 evaluations. This simplification relies on identical sensor responses.
If the readings have independent noise or different gains, replacing
all four readings with one changes the calculation. The NumPy reference
evaluates all 64 terms to check the simplified model.

To check the calibration in a checkout, set all rates to one. Every
band then has the same transmission, so the mean must equal `exp(−x)`.

```python
import numpy as np
from examples.steps.step_4 import cpu

scan = cpu(np.ones(16))
signal = scan(np.array([0.0, 1.0, 2.0]))
np.testing.assert_allclose(signal, [1.0, np.exp(-1), np.exp(-2)])
```

The browser shows how rounding each band and partial sum to 32 bits
affects the mean. Even a small difference can change a decision near
the cutoff. The Python program uses 64-bit arithmetic and compares the
result against NumPy with relative tolerance 10⁻¹³ and absolute
tolerance 10⁻¹⁵. These tolerances apply to the tested data.

## Map samples to GPU work items

A 512 × 512 thickness map contains 262,144 samples. Each GPU work item
computes a complete sum for one sample, also called a ray. The schedule
splits the ray index `i` into `group = i // 64` and `item = i % 64`.
The calls `on_groups` and `on_items` assign those indices to the OpenCL
work group and its local work item.

For 65 rays, ray 64 belongs to group 1, item 0. The remaining 63 items
in the group skip the computation. Each active item owns one output, so
it can divide its sum by 16 without waiting for another item.

<div id="trace"></div>

## Account for allocations and transfers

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

## Process a scan in smaller blocks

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

## Reuse the pipeline in Python

The same `Pipeline` accepts other schedules. Give it an in-order OpenCL
queue, read-only arrays in `fixed` and the shape and type of each output
**per row**. Here the empty shape `()` means one number per sample.
The first batch establishes the input type and row shape. Later batches
can have a different row count.

```python
import numpy as np
from examples.steps.step_4 import plan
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

## Repeat the comparison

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

## Select the output needed by the application

The timings above cover a full transmission map. A sorting line may
need only a pass decision for each sample. With fixed absorption rates,
one can solve for the cutoff once and compare each thickness against
it. [Computing a transmission map or a pass decision](spectral-study.md)
compares the alternatives for three calibrations, including measured
absorption coefficients for water.
