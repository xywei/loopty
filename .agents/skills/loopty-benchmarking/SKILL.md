---
name: loopty-benchmarking
description: Measure Loopty kernels and compare schedules or BLAS libraries fairly. Use for platform calibration, python -m benchmarks.experiments search, warm and cold timings, throughput, variability, accuracy reports and verification of speedup claims.
---

# Compare equivalent work

Fix shapes, layout, arithmetic permissions, reference, tolerance, thread
count, execution mode and budget before timing. Save a plain kernel control.
For GEMM include a tuned CPU BLAS or cuBLAS baseline at the same precision.
For a fused test include the same bias addition and ReLU in the reference
and baseline. Disclose whether packing, allocations, transfers, compilation
and graph capture are inside the timed interval. Separate eager and graph runs.

1. [Verify](../loopty-verification/SKILL.md) every candidate. Record failures,
   seeds and error statistics. Use small high-precision cases spanning the
   production argument range and validate actual timed shapes too.
2. Use an idle machine. Pin single-thread comparisons to a CPU and limit
   OpenMP and BLAS threads. Record vendor, build ISA, flags, library versions
   and platform key. Recalibrate after changing the build. For device timing
   [synchronize and profile separately](../loopty-gpu-profiling/SKILL.md).
3. Separate first call from warm samples. A cached build can make first call
   much shorter than full compilation. Size work to resolve dispatch overhead.
   Warm up, shuffle candidates across rounds and retain the samples.
4. Report median, interquartile range and ratios against a named control
   within each platform key. Repeat near ties in fresh processes and validate
   the leading recipe on held-out inputs. Include regressions and noisy runs.

## Single-thread C platform search

From the repository root, create a private platform directory and choose a
label. Platform files identify the processor. Keep them outside the checkout.

```sh
mkdir -p ~/platforms
python -m benchmarks.experiments platform measure --out ~/platforms/local.json --label local
python -m benchmarks.experiments search examples/gaussian_pairs.py --kernel pairs \
  --platform ~/platforms/local.json --within 1e-12 \
  --sizes ne=16384,nk=4,nq=4,nc=4,nm=4 --json out.json
```

Set `--within` from application needs. Supply `--tabulate` only with a
justified range. Inspect `frontier.table()` for gates, measured points and
unmeasured candidates. The model prioritizes trials under a limited budget.
Increase `--budget` or narrow the set if a promising control went unmeasured.
Use `python -m benchmarks.experiments search --compare A.json B.json` to inspect separate runs.

The [search protocol](../../../docs/precompute-search.md) uses three warmups
and three shuffled rounds of seven calls. Look for disjoint ranges and
median differences above 3%. Prefer the shorter exact recipe for near ties.
A control varying by over 10% flags noise. Keep trial selection, stopping
rules and history with the experiment. See the [benchmark drivers](../../../benchmarks/README.md)
for other comparisons.
