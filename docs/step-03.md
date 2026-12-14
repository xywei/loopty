# Step 03 · Pack a CPU matrix

[All walkthroughs](showcases.md) · [Previous · Factor a contraction](step-02.md) · [Next · Fuse GPU outputs](step-04.md)

A matrix product `C = A @ B` computes many dot products. Follow one row
of `A`. Its first number contributes to **every column** of the first
output row. We can use it 32 times before moving to the next number.

## Start with the computation

Run `python step_03.py` with GCC installed. The small check uses 7 rows,
35 columns and 9 terms per dot product. Each dimension leaves a partial
tile. Read `matmul` first. `Fin[m]` means positions 0 through `m-1`.
Each answer `C[i,j]` sums products across the shared dimension `k`.

From a checkout, follow the schedule of one answer.

```python
from examples.steps.step_03 import tile, source

plan = tile(rows=4, lanes=8, vectors=4)
print(plan.history)
print(source(7, 35, 9, rows=4, lanes=8, vectors=4, depth=3))
```

The edit `tile(i, j, 4, 32)` groups outputs into rectangles. Find
`C[6,34]` by dividing each coordinate into a quotient and remainder.

| Coordinate | Division | Meaning |
| --- | --- | --- |
| Row 6 | `6 = 4 × 1 + 2` | Second row tile, third row inside it |
| Column 34 | `34 = 32 × 1 + 2` | Second column tile, third column inside it |
| Offset 2 | `2 = 8 × 0 + 2` | First vector, third lane |

Here the last rectangle has just three valid rows and three valid
columns. We pad missing input columns with zeros and store only valid
answers. `update` keeps a running sum for each lane. For depth three,
the first block sums terms 0–2. The next starts from that result and
adds terms 3–5. The last adds 6–8. This accounts for every term once.

Loopty checks the tile transformation. The example implements packing
and register operations separately in C. It tests that code against the
typed definition, the compiled schedule, NumPy and two projections.
On AVX-512, four vectors cover 32 columns. Four rows reuse the same
32 values from `B`.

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

## Try the standalone implementation

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 0 python step_03.py --lanes 4 --rows 6 --vectors 2 --seed 339 \
    --bench 32 64 96 128 256 512 1024 513x769x257
```

Use a free CPU core. This AVX2 schedule holds six rows and two vectors
of four columns. We used seed 17 to try register shapes and kept 6 × 8
for the run below. Each cell is a warm median in microseconds over 11
shuffled rounds. NumPy and the example overwrite the same buffer.

| Side | Packed | NumPy | NumPy / packed |
| ---: | ---: | ---: | ---: |
| 32 | 5.70 | 8.74 | 1.53× |
| 64 | 21.50 | 27.79 | 1.29× |
| 96 | 61.84 | 68.36 | 1.11× |
| 128 | 148.06 | 149.88 | 1.01× |
| 256 | 1,079.69 | 1,024.52 | 0.95× |
| 512 | 9,535.17 | 7,977.16 | 0.84× |
| 1,024 | 66,866.85 | 63,121.35 | 0.94× |
| 513 × 769 × 257 | 6,693.94 | 6,042.22 | 0.90× |

At side 128 the difference is small. Above it NumPy led on this CPU.
The first 32 × 32 call with compilation took 121 ms. The speedups
matter when the same compiled code is used many times.

## Earlier AVX-512 experiment

The original [benchmark extension](../benchmarks/kernels/cpu.py) emits
the packed loop through Loopy. The single-file version makes the C loops
explicit for reading and targets the same transformations. The figures
below belong to that earlier extension.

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
