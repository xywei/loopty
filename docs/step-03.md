# Step 03 · Pack a CPU matrix

[All walkthroughs](showcases.md) · [Previous · Factor a contraction](step-02.md) · [Next · Fuse GPU outputs](step-04.md)

A matrix product `C = A @ B` computes many dot products. Follow one row
of `A`. Its first number contributes to **every column** of the first
output row. We can use it 32 times before moving to the next number.

## Start with the computation

Here is the [typed Python kernel](../examples/typed_gemm.py). Each `Fin`
describes an index with a fixed number of positions. The types say which
dimensions match. Only the inner dimension `k` disappears in the sum.

```python
from __future__ import annotations

from lanky.prelude import Real
from loopty import Arr, Fin, Schedule, kernel, reduce_sum

@kernel
def matmul(
    A: Arr[Fin[m], Fin[k], Real],
    B: Arr[Fin[k], Fin[n], Real],
    C: Arr[Fin[m], Fin[n], Real],
):
    for i, j in C.dom:
        C[i, j] = reduce_sum(A[i, t] * B[t, j] for t in A.dom[i])
```

Save both Python blocks to the same file. The second asks the
[benchmark extension](../benchmarks/kernels/match.py) to recognize this
sum, fix its sizes and generate C.

```python
from benchmarks.kernels import Simd, specialize

problem = specialize(Schedule(matmul), m=128, n=128, k=128, allow_fma=True)
tile = Simd(rows=4, width=8, vectors=4, native=True, contract=True)
source = problem.build(tile.packed(block_k=2048)).source()
assert "out_0_0" in source
print(source[:400])
```

Look for names like `out_0_0`. They hold running sums for a small output
rectangle called a tile. One vector instruction can work on eight doubles
at a time on AVX-512. Four vectors cover 32 columns. Four rows reuse those
same 32 values from `B`.

```text
One step along k
    4 entries of A    ×    32 adjacent entries of B
                       ↓
                 4 × 32 running sums
```

**Packing** copies strips of `B` into the order the inner loop will read.
We pay for that copy inside each call. The schedule permits fused
multiply-add (FMA), which can round once for a multiply and add together.
The benchmark's explicit permission matters for floating-point results.

## Which rectangle wins?

These are warm medians in microseconds for row-major FP64 on one pinned
AVX-512 core. Dimensions are output rows, output columns and inner length.
NumPy with OpenBLAS was the fastest of the three library paths on every row.

| M × N × K | 4 × 32 | 8 × 16 | NumPy | oneMKL | BLIS | NumPy / 4 × 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 × 128 × 128 | 38.82 | 39.43 | 45.62 | 77.95 | 217.41 | 1.18× |
| 512 × 512 × 512 | 2,013 | 2,095 | 2,630 | 4,284 | 12,660 | 1.31× |
| 1,024 × 1,024 × 1,024 | 15,780 | 16,171 | 20,137 | 34,692 | 101,153 | 1.28× |
| 513 × 769 × 257 | 1,582 | 1,545 | 1,896 | 3,102 | 10,556 | 1.20× |
| 2,048 × 128 × 512 | 1,938 | 1,950 | 2,664 | 4,774 | 12,652 | 1.38× |
| 128 × 2,048 × 512 | 2,114 | 2,234 | 2,588 | 4,203 | 12,845 | 1.22× |

Both rectangles hold 128 sums. The taller one wins on the uneven shape.
Try counting the leftover columns for each tile. The sweep alone cannot
attribute the difference to edge handling.

## Would it pay off for one call?

For side 128 the first 4 × 32 call took **552 ms**, including compilation.
NumPy took **88 µs**. Saving about 6.8 µs per warm call would need roughly
81,000 more calls to catch up if those rates held. Check the
[first calls and all seven samples](device-runs/packing.csv) before
choosing a schedule for a short job.

The [layout sweep](https://github.com/xywei/loopty/pull/528) used one seed.
In an [earlier holdout](https://github.com/xywei/loopty/pull/527) with
a **different** inner block length of 128, the 4 × 32 tile lost at side
4,096, taking 1.253 s against NumPy's 1.227 s. A [separate confirmation run](device-runs/blocking.csv)
with seed 339 tested the 2,048 setting at that size. It took 1.023 s
against 1.224 s for NumPy (1.20×). Compare each setting to its own
baseline. The inputs and timing drivers changed between runs.

## Repeat the experiment

Use a free core in your affinity mask in place of 0, sequential oneMKL
and serial BLIS with LP64 CBLAS. Verify the OpenBLAS backend with
`python -c 'import numpy as np; np.show_config()'`.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 BLIS_NUM_THREADS=1
export MKL_THREADING_LAYER=SEQUENTIAL MKL_INTERFACE_LAYER=LP64
taskset -c 0 python -m benchmarks.blas_layouts cpu \
    128x128x128 512x512x512 1024x1024x1024 513x769x257 2048x128x512 128x2048x512 \
    --cblas libmkl_rt.so.2 --cblas libblis.so.4 --seed 17
taskset -c 0 python -m benchmarks.blas_extension cpu 4096 --holdout
taskset -c 0 python -m benchmarks.blas_layouts cpu 4096x4096x4096 --seed 339
```

The [layout driver](../benchmarks/blas_layouts.py) preallocates output,
checks against NumPy (`rtol=1e-12`, `atol=1e-10`) and shuffles each warm
round. It also checks the reference with two long-double projections.
The recorded run used NumPy 2.5.5 and predates later buffer binding changes.
The second command runs the separate [holdout driver](../benchmarks/blas_extension.py).
The third retests the 2,048 setting with the current layout driver. The
original confirmation used the benchmark tuner with one proposal and NumPy.
