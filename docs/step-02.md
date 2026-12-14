# Step 02 · Factor a contraction

[All walkthroughs](showcases.md) · [Previous · Exchange neighbors](step-01.md) · [Next · Pack a CPU matrix](step-03.md)

Compute `Y = A @ U @ B.T`, where `@` multiplies matrices and `.T` exchanges
rows and columns. Written out directly, each entry of `Y` sums products
over two indices. The inner part never looks at the output row `i`.

```text
Direct    Y[i,j] = sum over r,s of A[i,r] × U[r,s] × B[j,s]

First     V[r,j] = sum over s of U[r,s] × B[j,s]
Then      Y[i,j] = sum over r of A[i,r] × V[r,j]
```

For square matrices of side 8, the direct form adds up 4,096 terms.
Keeping `V` lets us reuse the inner sums across all eight rows. The two
passes together add up 1,024 terms. **Both BLAS calls already use this
shortcut.** The race is about how efficiently each implementation runs it.

## Check the rewrite

Start with a rectangular example so that a missing transpose is easier to
spot. Compare the original [Python kernel](../benchmarks/sum_factorization.py)
to two ordinary matrix products. Then ask Loopty to record the rewrite.

```python
import numpy as np
from benchmarks.sum_factorization import dense, fixture, two_passes
from loopty import Arr, Schedule

data = fixture(m=3, n=4)
dense(**{name: Arr.from_numpy(value) for name, value in data.items()})
V = data["U"] @ data["B"].T
np.testing.assert_allclose(data["Y"], data["A"] @ V)

plan = Schedule(dense, target="c").rewrite(dense.Y, by=two_passes, keep=("V",))
print(plan.history)
```

`keep` names the intermediate result. An e-graph can hold alternative
expressions for the same computation and suggest this identity. Here we
replay the choice explicitly. The recorded rewrite had **tested** status.
Regrouping finite sums over real numbers can change rounding in FP64.

## Compare the fixed choices

| Target | Side | Selected schedule | Time | Fastest library pair | Speedup |
| --- | ---: | --- | ---: | ---: | ---: |
| CPU AVX2 | 8 | `fused4x4_u2` | 115.73 ns | oneMKL 445.11 ns | 3.85× |
| CPU AVX2 | 16 | `fused4x4_u2` | 859.01 ns | oneMKL 992.28 ns | 1.16× |
| CPU AVX-512 | 8 | `egraph` | 29.43 ns | OpenBLAS 95.99 ns | 3.26× |
| CPU AVX-512 | 16 | `egraph` | 168.01 ns | OpenBLAS 328.55 ns | 1.96× |
| CPU AVX-512 | 32 | `fused4x8_right_u4` | 3,557.95 ns | OpenBLAS 1,141.15 ns | 0.32× |
| GPU | 32 | `local16` | 12.42 µs | cuBLAS 22.70 µs | 1.83× |
| GPU | 64 | `local16` | 21.24 µs | cuBLAS 35.78 µs | 1.68× |
| GPU | 128 | `local16` | 39.10 µs | cuBLAS 22.78 µs | 0.58× |

A nanosecond (ns) is one thousandth of a microsecond (µs). The GPU
`local16` implementation uses two hand-composed OpenCL stages with extra
Loopy transformations. Its timings measure that implementation. The CPU
`egraph` entry measures generated C. The [full sweep](device-runs/contractions.csv)
includes every size from [the comparison](https://github.com/xywei/loopty/pull/520)
for the selected Loopty candidates. Separate hand-written controls are excluded.

## Repeat the experiment

Use [the driver setup](../benchmarks/README.md) with one CPU core, LP64
OpenBLAS and oneMKL. The original runs used OpenBLAS 0.3.34 and oneMKL 2025.3.
For GPU use `device=gpu` with OpenCL and CUDA pointing to the same GPU
(cuBLAS 11605 in this run). Replace core 0 with an available core.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_THREADING_LAYER=SEQUENTIAL MKL_INTERFACE_LAYER=LP64
device=cpu
taskset -c 0 python -m benchmarks.blas_compare "$device" --seed 29 --rounds 7 --batch-ms 6 > tune.jsonl
taskset -c 0 python -m benchmarks.blas_compare "$device" --seed 2026 --rounds 13 --batch-ms 10 > hold.jsonl
python benchmarks/blas_report.py tune.jsonl hold.jsonl > comparison.csv
```

Select with seed 29. Evaluate those choices on seed 2026 against the faster
library order, including eager and graph replay on GPU. Each time is the
median wall time per contraction in shuffled native batches, with buffers
resident and GPU synchronization once per batch. Search and compilation
are excluded. Each process checks two inputs per size against a long-double
reference. The CSV reports maximum absolute error divided by the largest
absolute reference value.

Try locating the first loss on each processor. At what size would you switch
to the library if you had only the tuning samples?
