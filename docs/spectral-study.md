# Computing a transmission map or a pass decision

The model in [Step 4](step-4.md) can serve two purposes. A coating
laboratory may need the fraction of light transmitted at each location.
A sorting line may need only the locations where transmission falls
below 50%. The output determines which calculations can be omitted.

For a **transmission map**, equally spaced absorption rates allow a
single exponential evaluation per sample. For a **pass decision**, a
fixed calibration and target allow one calculation of the cutoff
thickness for an entire batch, even with irregular rates.

## Compare setup and execution costs

Choose the output and calibration below. The bars show median times
from nine rounds in randomized order on the same inputs. The two batch
sizes represent 1,024 samples and a 512 × 512 image. The narrow depth
range tests decisions near the cutoff.

<div class="application" id="study"></div>

With the water calibration and 262,144 uniformly distributed depths,
solving for the cutoff took 4.43 ms. Applying it to one batch took
0.101 ms, compared with 32.145 ms for a direct native CPU calculation
of all 16 bands and the decision.

For 1,024 depths, the corresponding setup cost was 4.23 ms and the
warm batch times were 3.72 µs for comparison and 474 µs for direct
calculation. If the direct kernel is already compiled, recovering
the setup cost takes about nine batches at those medians. Changing
the calibration or target incurs the setup cost again.

## Calibration data

For nonnegative depth `x` and positive absorption rates `rⱼ` the model
is the equal-weight mean of `exp(−rⱼ x)` for 16 distinct channels.
It neglects scattering and interactions between bands.

We use three calibrations. The first has `rⱼ = j/16` for `j = 1…16`.
The second perturbs each rate by the relative amount `0.01 sin(j)`.
Both use inverse millimeters. The third takes pure-water absorption
coefficients at 400, 420, …, 700 nm from
[NASA Ocean Optics Protocols, volume IV, corrected Table 1.1](https://oceandata.sci.gsfc.nasa.gov/files/resources/docs/technical/volivch1err1.pdf),
which attributes these measurements to Pope and Fry. Depth here is
in meters. Only the coefficients are empirical. Depth maps are synthetic,
and the equal band weights do not represent a particular instrument.

## Compute the full map

For the grid, set `q = exp(−x/16)`. Then

```text
16 T(x) = q + q² + … + q¹⁶
        = q (1 + q) (1 + q²) (1 + q⁴) (1 + q⁸).
```

Choose either term in each parenthesis. The four choices encode each
exponent from zero through fifteen exactly once in binary. The leading
factor shifts the exponents by one. This product works at zero depth,
where dividing by `1 − q` would be undefined. The two irregular rate
sets fail the identity, so the benchmark excludes that candidate.

| Full map, uniform grid calibration | 1,024 depths | 262,144 depths |
| --- | ---: | ---: |
| Direct NumPy | 232 µs | 65.210 ms |
| Factored NumPy | 43 µs | 5.736 ms |
| Direct native CPU | 335 µs | 31.491 ms |
| Factored native CPU | 289 µs | 3.123 ms |
| Direct GPU | 557 µs | 1.465 ms |
| Factored GPU | 515 µs | 1.409 ms |

For the large grid scan, divide direct time by factored time within each
round. The CPU ratios range from 9.64 to 10.88. The GPU ratios range
from 0.91 to 1.14, including slowdowns. These are observed ranges on
one system. A different host or device can reverse a small difference.
The [buffer experiment](step-4.md) separates reusable storage from
the effect of leaving data on the GPU.

## Classify samples against a fixed target

With positive absorption rates, every term decreases continuously
from one toward zero as depth increases. The mean therefore crosses
each target strictly between zero and one exactly once.

The implementation brackets that point and bisects the interval.
It refines the endpoints to adjacent double-precision depths for which
the higher-precision comparison gives different decisions. The smaller
depth has transmission at least equal to the target. The larger depth
is the first passing value. Each subsequent decision reduces to
`depth >= cutoff`. For the water example the cutoff is about 9.648 m.

Two alternative approaches retain a direct path when uncertain.

- **Rate bounds.** Bound each rate relative to its grid counterpart by
  `a ≤ rⱼ/(j/16) ≤ b`. Then `T_grid(bx) ≤ T(x) ≤ T_grid(ax)`.
  Test both limits per ray, or precompute both crossing depths.
  Recalculate uncertain values from all 16 rates.
- **Interpolation.** Tabulate 4,097 values. A chord of width `h` lies
  above the convex transmission curve. Its excess is at most
  `h² mean(rⱼ²)/8` since the second derivative is bounded by the
  mean squared rate. Evaluate the full sum if the uncertainty interval
  straddles the threshold.

| Water, 262,144 decisions | Uniform | Within 2 mm of cutoff |
| --- | ---: | ---: |
| Native sum and classify | 32.145 ms | 32.216 ms |
| Precomputed rate bounds with fallback | 28.635 ms | 32.939 ms |
| Linear table with fallback | 5.519 ms | 6.292 ms |
| Single inverse and comparisons, warm | 0.101 ms | 0.099 ms |

For water the precomputed bounds required direct evaluation at
215,218 of 262,144 uniform depths and at every depth near the cutoff.
Interpolation required direct evaluation at one uniform depth and
4,856 depths near the cutoff. A single precomputed cutoff avoids both
fallbacks, but supplies only the decision. The timings in this table
therefore compare methods returning the same Boolean output.

## Reproduce the timings

From a development checkout run the [benchmark](../benchmarks/spectral_filter.py)
for each batch size. Omit `--gpu 0:0` for CPU-only trials, or replace
the indices with those of the OpenCL GPU selected in [Step 4](step-4.md).

```sh
python benchmarks/spectral_filter.py --rows 1024 --repeats 9 --gpu 0:0 --save small.json
python benchmarks/spectral_filter.py --rows 262144 --repeats 9 --gpu 0:0 --save large.json
```

[Raw trials](spectral-study.json) include setup and priming times, seed 71,
sample vectors of elapsed times, calibration arrays and errors. Uniform
depths cover [0,5) mm or [0,50) m. The stress test samples within 0.002
depth units on either side of each calibration’s own cutoff. A single
native CPU thread and an FP64 OpenCL GPU used the same input arrays.
The host was capped at two logical threads. The first process had fresh
application caches. The GPU driver version was 470.256.02. Warm GPU
times include uploading depths and downloading outputs. The rate table
and buffers persist.

## Check the numerical results

The numerical reference evaluates the 16 terms in blocks with NumPy.
Every method producing a map passed relative and absolute tolerances of
10⁻¹³ and 10⁻¹⁵. The largest observed absolute discrepancy was below
9 × 10⁻¹⁶. No decision disagreed with the reference. Values within
10⁻¹³ of the threshold are refined using 70-digit decimal arithmetic.
The [edge tests](../tests/test_spectral_filter.py) include adjacent
representable inputs. The inequalities above concern real arithmetic.
The floating-point guard is empirical and the decimal tie break shares
code with the reference. Neither establishes correct rounding everywhere.

[Band transmission methods](https://agupubs.onlinelibrary.wiley.com/doi/10.1029/90JD01945)
also use weighted exponentials to represent complex spectra. Here the
16 rates are supplied directly. Using these calculations to specify
a physical filter would require independent measurements, wavelength-
dependent detector response, manufacturing tolerances and an estimate
of false acceptance rates under calibration drift.
