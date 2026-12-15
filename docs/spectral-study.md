# How much of a spectrum do we need to compute?

A coating lab wants a transmission map. A sorting line wants one bit
per location. Does more than half the light get absorbed? Both start
from the [same 16-channel spectrometer](step-53.md). They have different
contracts, so they admit different optimizations.

**For a full map**, reducing 16 exponentials to one helped on a CPU
when the absorption rates formed an exact grid. On a GPU the time for
a scan including transfers barely moved. **For a fixed pass criterion**,
precomputing one cutoff worked even when the grid identity broke down.

## Explore the measurements

Choose the required output before comparing methods. The bars show
warm medians from nine shuffled rounds on the same inputs. Expand the
range from a small batch to a full 512 × 512 image. Try the water
calibration and focus on depths close to the decision boundary.

<div class="application" id="study"></div>

The inverse method pays to solve the cutoff once. For water and the
larger scan this took 4.43 ms, compared with 0.10 ms for a warm batch
of comparisons. For 1,024 depths, the direct native decision took
0.474 ms warm. Paying the full 4.23 ms inversion cost to answer that
one small query would be expensive, even though the comparison itself
took under 4 µs. Include compilation and calibration frequency when
choosing how to deploy a method.

## The two output contracts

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

### A numerical value at each pixel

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
The [buffer experiment](step-53.md) separates reusable storage from
the effect of leaving data on the GPU.

### A Boolean decision at each pixel

When calibration and target are fixed, every term decreases with depth,
so the mean crosses the target exactly once. Bracket that point, bisect
and refine to adjacent binary64 depths on opposite sides. Accept every
depth at least as large as the first passing one. The threshold for the
water example is approximately 9.648 m. A new target or calibration
requires a new inversion.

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

For water the precomputed bounds sent 215,218 of 262,144 uniform depths
back to the direct calculation. For the narrow range every depth needed
it. The table sent back one and 4,856 respectively. With a single fixed
threshold the inverse avoids both kinds of fallback. That shortcut
cannot supply the full numerical map. Comparing it to a map generator
as if they returned the same output would overstate the result.

## Reproduce and challenge the result

From a development checkout run the [benchmark](../benchmarks/spectral_filter.py)
for each batch size. Omit `--gpu 0:0` for CPU-only trials, or replace
the indices with the [selected OpenCL GPU](step-43.md).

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
and buffers persist. Across the two runs coarse 150 ms samples recorded
632 MiB peak GPU memory and under 1% mean utilization including all CPU
trials. These samples cannot resolve individual kernels.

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
16 rates are supplied. The study does not fit a band model or establish
novelty of the geometric identity. A physical filter-design claim would
require independent measurements, wavelength-dependent detector response,
manufacturing tolerances and false-pass rates under calibration drift.
