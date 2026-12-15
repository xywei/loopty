# Meter a real workload

[Technique reference](recipes.md) · Related project · [Simulate a spectrometer](step-53.md)

A lab needs the mean transmission of light through a material for
262,144 rays. Can a cheaper algorithm change which device you would rent?
We ran every option below on physical hardware. **Runtime is measured.
The bill is simulated.** No cloud resources were rented.

## Try a different bill

Choose how many calls share a warm reservation. Set a minimum billable
duration and a deadline for the entire batch. The display multiplies
each measured median by the call count. Ties favor the quicker option.

<div id="meter-lab"></div>

A single warm request costs less on the GPU under continuous billing.
With a one-second minimum, either device finishes well before the meter
stops. The CPU has the lower hourly rate. Batching can reverse the choice
again. These projections exclude initial setup, storage and network costs.

## Remove repeated work

Each ray has a depth `x`. A channel with rate `r` transmits `exp(−xr)`.
There are 64 channels, but the same 16 rates repeat four times.

```text
original    (A + B + ... + P) repeated four times, divided by 64
reduced     (A + B + ... + P) once, divided by 16
```

The means agree over the reals. Floating-point sums can round differently.
The file checks every result against all 64 channels in NumPy, with
relative tolerance 10⁻¹³ and absolute tolerance 10⁻¹⁵. This is a numerical
test on the given inputs. A bitwise contract would rule out the rewrite.

```python
from examples.steps.step_49 import experiment

report = experiment(rows=37)
print(report["selected"])
```

A GPU group handles consecutive rays. Each item computes one complete
mean. Step through a group of 16 and inspect ray 16, which starts the
next group. The benchmark tries groups of 64 and 128.

<div id="trace"></div>

## What changed on hardware

First compare the original and reduced formulas on one CPU core.

| Native C, AVX2 with FMA | First full call | Warm median | Simulated nano-USD per call |
| --- | ---: | ---: | ---: |
| 64 channels | 169.78 ms | 130.62 ms | 2,292 |
| 16 channels | 35.19 ms | 35.22 ms | 618 |

On a second machine with an AVX CPU, the same single-threaded test
went from 158.25 to 40.62 ms warm (first calls 158.93 and 40.97 ms).
At the same reference tariff, that is 2,776 versus 713 nano-USD.

Now compare the options that reserve a GPU.

| OpenCL, double precision | First full call | Warm median | Simulated nano-USD per call |
| --- | ---: | ---: | ---: |
| 64 channels, group 64 | 2.100 ms | 2.195 ms | 143 |
| 16 channels, group 64 | 2.001 ms | 2.079 ms | 135 |
| 16 channels, group 128 | 2.108 ms | 2.093 ms | 136 |
| 16 channels, group 64, CPU takes 1/64 | 3.435 ms | 2.370 ms | 154 |

Removing three quarters of the exponential evaluations saved about
73% of CPU time and 5% of GPU time in this run. Both GPU versions
still upload depths, launch work, download results and normalize on the
host. The timings include these operations. They do not isolate which
one dominates. The two group sizes were close enough to warrant a rerun
before preferring one across machines.

## Where did the GPU time go?

In a separate diagnostic run we synchronized the queue after allocating
and uploading, then again after the kernel. Each column below is the
median of nine individual stage times after warmup.

| Channels | Upload and allocate | Dispatch and compute | Download | Normalize on CPU |
| --- | ---: | ---: | ---: | ---: |
| 64 | 697 µs | 578 µs | 422 µs | 374 µs |
| 16 | 694 µs | 469 µs | 416 µs | 374 µs |

The rewrite saved time inside the compute stage. The other three stages
took about 1.48 ms together in either case. Extra synchronization changes
the measurement, so the columns need not sum to the earlier timings.
The [spectrometer experiment](step-53.md) moves the division onto the GPU,
reuses the buffers and measures the cost of keeping results there. It
also tests overlapping transfers when memory limits the batch size.

We also timed the entire search process from Python startup to exit
in a fresh application cache. Its 4.662 seconds included compilation,
reference calculations, exploration and checks. At the combined rate,
that reservation would cost $0.000302 under continuous billing. The
reduced GPU recipe took 2.081 ms warm in that repeat. Search and
one-time costs matter when the workload runs only a few times.

## Reproduce the experiment

```bash
python step_49.py --rows 262144 --save cpu.json
python step_49.py --gpu 0:0 --rows 262144 --deadline-ns 200000000 --save trials.json
```

Use [Step 43](step-43.md) to identify the platform and GPU. Replace
`0:0` with the indices for your device. Set `--gpu-hour` in nano-USD.
The default small run only needs a CPU and C compiler.

1. Build and prime each recipe. Time its first full call separately.
2. Use three warm calls to rank the two formulas. Mutate the cheaper
   GPU parent by changing group size or moving a prefix to the CPU.
3. Validate every recipe on fresh depths for seven shuffled rounds.
   The script selects the cheapest training estimate whose training
   and validation calls all meet the 200 ms limit in the command above.
   The interactive calculator instead explores median-based scenarios.
4. Inspect [raw measurements](https://github.com/xywei/loopty/blob/main/docs/meter.json).
   OpenCL context setup alone took 606 ms. A cold request with a 200 ms
   deadline would have failed before compilation. The first GPU build
   and small priming call took another 432 ms with fresh application caches.

The GPU run used NVIDIA OpenCL driver 470.256.02, one native compute
thread plus a helper for mixed trials, and no PyVkFFT. Across the short
experiment, 150 ms monitoring samples showed a 624 MiB peak and about
1% average GPU utilization including compilation, CPU tests and checks.
This sampling interval cannot resolve a two-millisecond kernel.

## Set a fair comparison price

On 14 December 2026 the [GPU rental index](https://www.gpuzone.com/gpus/titan-v)
showed a median of $0.17 per GPU-hour across just two offers.
[Modal](https://modal.com/pricing) listed $0.0000131 per physical core-second
and $0.00000222 per GiB-second. One core plus 2 GiB comes to $0.063144/hour.
The GPU scenario adds the accelerator to that host allowance for
$0.233144/hour. This is a synthetic tariff for reserved capacity. The CPU
rate is a cloud proxy for both generations. Check whether a marketplace
quote already includes the host before adding it. A nano-USD is one
billionth of a dollar. Each reservation rounds up once.
