# Step 6. Separable transforms on the GPU

A camera records a slowly varying background with narrow vertical stripes.
To estimate the background, we need to remove the stripes without
flattening the variation across the image. This example uses a 32 × 32
synthetic image where the frequencies of both signals are known.

A discrete cosine transform (DCT) represents an image as a weighted sum
of patterns. The first pattern is constant. Successive patterns oscillate
more rapidly along one axis. Retaining the first `m` patterns on each
axis leaves `m²` coefficients. Move the cutoff from 2 to 3, then from
23 to 24. Both images use the same intensity scale.

<div class="application" id="cosine-filter"></div>

The background occupies modes 0, 1 and 2. The stripes occupy mode 23.
Any cutoff from **3 through 23** recovers the background in exact arithmetic.
At 24 the reconstructed image contains the stripes again. The root mean
square (RMS) change then drops to zero. It measures how much of the input
we removed. A smaller change can mean a worse background estimate.

## Filter an array

Run the downloaded file with Loopty, Lanky, NumPy and a C compiler.
The first command reconstructs the field in the diagram. The second
accepts a square array of real samples stored with `numpy.save`.

```sh
python step_6.py --keep 4 --output background.npz
python step_6.py --input frame.npy --keep 4 --output estimate.npz
```

Supported side lengths are 8, 16, 32, 64, 128 and 256. Each output archive
contains the retained square of `coefficients` and the full `restored`
array. Four modes per axis give 16 coefficients and an RMS change of
2.12132 on the sample. The browser selects the known modes directly.
The Python file computes the forward and inverse transforms.

For measured images, estimate a cutoff on calibration frames and check
it against features you need to preserve. A square frequency cutoff
also removes fine detail in the perpendicular direction. If only a
single stripe frequency is contaminated, try zeroing its column in
`low_pass` and retaining the other columns.

## Express the two passes

For an orthonormal cosine basis `D` and input `U`, the forward transform
is `D @ U @ D.T`. The inverse uses `D.T` as its basis. Both are instances
of the same operation with one matrix per axis.

```text
Y[i,j] = sum over r,s of A[i,r] × B[j,s] × U[r,s]

V[r,j] = sum over s of B[j,s] × U[r,s]
Y[i,j] = sum over r of A[i,r] × V[r,j]
```

The inner sum is independent of `i`. Computing it once reduces the term
count on an N × N field from N⁴ to 2N³. Both cuBLAS baselines below
already use two matrix products. The remaining choices concern where
to keep `V` and how to distribute each sum across the GPU.

The file gives three checks with different scopes.

* `python step_6.py --lean` uses Lean 4 to check the finite-sum
  factorization by induction, assuming left distributivity,
  associativity of multiplication and multiplication by zero.
* Loopty records the rewrite as `tested` and checks the subsequent
  loop edits. The GPU implementation adds explicit tensor instructions
  with separate checks on index ownership and synchronization.
* The filter compares both products with NumPy. An orthonormal transform
  preserves the sum of squared entries, so the norm of the discarded
  coefficients must equal the norm of the reconstruction residual.
  The file checks this identity with a tolerance for FP64 rounding.

## Follow a column through the schedule

In the CPU implementation, a **panel** is a group of eight columns. For
column 13, integer division gives panel 1 and remainder 5. Follow that
column in the diagram, then compare it with columns 5 and 21.

<div id="trace"></div>

| Edit in `panels` | Consequence for the intermediate |
| --- | --- |
| `assume(n % 8 == 0)` | Every panel is complete. |
| `split` on each column loop | Both passes address column 13 as `8 × 1 + 5`. |
| `interchange` in each pass | All rows of a panel run before the next panel. |
| `fuse` the panel loops | The first pass finishes the panel before the second reads it. |
| `contract` the storage | Column 13 reuses slot 5 after the last read of column 5. |

Every output in column 13 depends only on column 13 of `V`. That
dependence permits the reuse. For a square array the temporary now
holds 8N entries instead of N².

## Choose how much work to give a GPU block

A GPU block groups threads that can share a small, fast memory. Within a
block, groups of 32 threads called warps execute tensor instructions
together. The CUDA code stores `T = B @ U.T`, the transpose of `V`, so
both passes can take dot products between contiguous rows.

**Fused panels.** One block produces eight rows of `T` and consumes them
on the same block. A barrier makes every producer's writes visible before
any warp starts reading. This saves a launch and a temporary in device
memory. At side 128 it also leaves just 16 blocks to occupy the GPU.

**Split sums.** Two launches let blocks work on separate output tiles.
Within a block, eight warps can share a dot product. At side 64, each
warp takes every eighth group of four terms. At side 128, each warp
takes a contiguous interval of 16 terms. Warp 3 owns terms 48–63. After
a barrier the warps combine their partial sums. These partitions cover
each term once, though addition in a different order can change rounding.

From a checkout, compare two ways to tile the same 128 × 128 output.

```python
from examples.steps.step_6 import dense, gpu_program, selected, two_passes
from loopty import Schedule

plan = Schedule(dense).rewrite(dense.Y, by=two_passes, keep=("V",))
small = selected(plan, 128)
large = gpu_program(plan, 128, tile=(32, 16), parts=8, order="blocked")
for variant in (small, large):
    variant.handoff.check().require()
    print(variant.name, variant.grid, variant.threads, variant.scratch_bytes)
assert small.grid == (8, 8) and large.grid == (8, 4)
assert small.scratch_bytes == 16384 and large.scratch_bytes == 32768
```

Each block holds eight partial results per output in shared memory.
For a 16 × 16 tile that requires 16 × 16 × 8 × 8 bytes. Doubling the
row count doubles the storage and halves the block count. The larger
tile also lets each warp reuse more right-hand inputs.

## Comparison with cuBLAS

These timings cover **one dense transform** on independent random
FP64 matrices resident on a Hopper GPU. They exclude filtering,
transfers and reconstruction. A specialized fast DCT uses additional
structure in the cosine basis and would be a separate baseline for
the complete image task.

For each input the library ran both `A @ (U @ B.T)` and `(A @ U) @ B.T`.
The table uses the faster cuBLAS order per input, then the median of
three inputs for each time column. The schedule was fixed before those
inputs were evaluated. Times are in microseconds.

<!-- timing Hopper · one resident FP64 transform in µs · historical implementation at 4329849 -->
| Side | Fixed schedule | Transform | cuBLAS | Speedup |
| ---: | --- | ---: | ---: | ---: |
| 8 | `fused` | 1.123 | 4.051 | 3.61× |
| 16 | `fused` | 1.380 | 4.991 | 3.62× |
| 32 | `fused` | 1.950 | 4.553 | 2.33× |
| 64 | `split8` | 2.836 | 5.171 | 1.82× |
| 128 | `warp16x16s8c` | 4.004 | 6.356 | 1.59× |
| 256 | `warp32x16s8c` | 8.170 | 8.450 | 1.03× |

At side 128 on seed 2026, keeping the intermediate on chip took 10.71 µs.
Two separate launches took 6.04 µs. Splitting the sums eight ways took
4.87 µs, before changing the tile geometry. The comparison shows how
the advantage of fusion can reverse as the matrix grows.

The [full record](device-runs/step02-gpu.csv) contains all candidates,
errors and inputs for the [original CUDA implementation](https://github.com/xywei/loopty/blob/4329849/examples/steps/step_02.py).
The downloadable file now generates indexing, synchronization and
stores from [fragment maps](fragments.md). At side 64 the generated
code writes pairs of values together. Rerun the comparison before
relying on the historical margins, especially the 3% at side 256.

### Two controls for interpreting fusion

An independent [matrix product experiment](device-runs/step04-gpu.csv)
computed `max(0, A @ B + bias)`. Each output column has its own offset
(bias). The maximum with zero is a rectified linear unit (ReLU).
Applying both operations in registers can save a write and reread of
the product. The library comparison includes cuBLAS DGEMM followed by
one kernel and cuBLASLt algorithms with fused or separate ReLU.

| Output side | Terms per sum | Fixed schedule | Time (µs) | Fastest library (µs) | Faster on |
| ---: | ---: | --- | ---: | ---: | ---: |
| 1,024 | 32 | `small` | 9.96 | 11.72 | 3 of 3 |
| 1,024 | 1,024 | `four` | 49.90 | 49.97 | 2 of 3 |
| 4,096 | 4,096 | `wide_three` | 3,062.26 | 2,968.42 | 0 of 3 |

The advantage was 1.18× for short sums. For 1,024 terms the difference
was about 0.1%. At 4,096 the library was faster on all inputs.
The [driver](https://github.com/xywei/loopty/blob/4949d19/examples/steps/step_04.py)
used 13 shuffled rounds of CUDA graph replay on Hopper, choosing the
fastest available library path per input before taking medians.
See the [tile geometry data](device-runs/geometry.csv) and
[pipeline comparison](gpu.md) for earlier versions with different
candidate sets. The [current fusion driver](../benchmarks/fixtures/fused_output.py)
includes the library selection and the checks for each schedule.

A simpler [neighbor exchange](exchange.md) isolates a case with no
matrix arithmetic. On an SM70 GPU, one indexed kernel swapped adjacent
pairs of 8,388,608 doubles in 227.040 µs. Two strided cuBLAS copies
took 452.576 µs. A block barrier version took 227.234 µs. The large
difference was between one kernel and two strided copies. Changing
the synchronization within one kernel had little effect.
The [exchange driver](../benchmarks/fixtures/pair_swap.py) emits the CUDA
source and the two-copy baseline with `--cuda`.

## Reproduce the dense transform comparison

Generate the CUDA source without a device, then run the filter and
the benchmark separately. Use CuPy with cuBLAS on the library path and
a device supporting FP64 tensor instructions. The wide schedules for
128 and 256 require SM90 or later. The recorded run used CuPy 14.2
and CUDA 13.2.

```sh
python step_6.py --emit-cuda 128 > transform.cu
python step_6.py --cuda-filter --keep 4 --output gpu.npz
for seed in 29 2026 2027 2028; do
    python step_6.py --gpu 8 16 32 64 128 256 --seed "$seed"
done
```

Use seed 29 to select one schedule per side. Keep those choices fixed
for seeds 2026–2028. Each printed time is the median of 13 shuffled warm
rounds in **nanoseconds**. Divide by 1,000 to compare with the table.
CUDA events time a captured graph of 64 transforms per round.
The program checks every method against a NumPy long-double reference.
Maximum absolute error divided by peak reference magnitude must be
at most `1e-12`.

The same file includes a [single-core comparison](device-runs/step02-cpu.csv)
with OpenBLAS and oneMKL. On AVX2 the selected panel schedules were
faster than both libraries through side 128. At 256 the selected
schedule took 1.942 ms and oneMKL took 1.912 ms. To repeat, use GCC,
AVX2 with FMA, LP64 OpenBLAS and sequential LP64 oneMKL. Choose an
available core in place of 0 and omit `--mkl` for OpenBLAS alone.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_THREADING_LAYER=SEQUENTIAL MKL_INTERFACE_LAYER=LP64
for seed in 29 2026; do
    taskset -c 0 python step_6.py --cpu 8 16 32 64 128 256 --mkl --seed "$seed"
done
```
