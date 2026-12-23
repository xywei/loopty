# Step 6. Separable transforms on the GPU

A camera records a slowly varying background with narrow vertical stripes.
To estimate the background, we need to remove the stripes without
flattening the variation across the image. This example uses a 32 × 32
synthetic image where the frequencies of both signals are known.

A discrete cosine transform (DCT) represents an image as a weighted sum
of patterns. The first pattern is constant. Successive patterns oscillate
more rapidly along one axis. Retaining the first `k` patterns on each
axis leaves `k²` coefficients. Move the cutoff from 2 to 3, then from
23 to 24. Both images use the same intensity scale.

<div class="application" id="cosine-filter"></div>

The background occupies modes 0, 1 and 2. The stripes occupy mode 23.
Any cutoff from **3 through 23** recovers the background in exact arithmetic.
At 24 the reconstructed image contains the stripes again. The root mean
square (RMS) change then drops to zero. It measures how much of the input
we removed. A smaller change can mean a worse background estimate.

## 1. Define the transform

Create `solver_6.py` in an empty directory with [Loopty, Lanky, NumPy
and a C compiler](setup.md) installed. Append the Python blocks in
order. Run `python solver_6.py` after each check. The first seven
sections build a working filter on the CPU. The next two construct
and check a GPU schedule without needing a device.

Call the image `U`. Let each row of `A` or `B` hold a pattern to look
for along one axis. The entry `Y[i,j]` measures the contribution of
the pattern pair `(i,j)` to the image. Every pixel `U[r,s]` contributes
to this measurement, weighted by `A[i,r]` vertically and `B[j,s]`
horizontally.

```text
                 s = 0     s = 1     s = 2
                 B[j,0]    B[j,1]    B[j,2]
                    ↓         ↓         ↓
r = 0  A[i,0] →  U[0,0]    U[0,1]    U[0,2]  ┐
r = 1  A[i,1] →  U[1,0]    U[1,1]    U[1,2]  ┘ sum → Y[i,j]
```

Start with the direct expression `Y = A @ U @ B.T`. Here `@` multiplies
matrices and `.T` exchanges rows and columns. A rectangular
example makes a transposed index easier to spot. In the diagram `n = 2`
and `m = 3`. Each input has `n` rows and `m` columns except `A`, which
has the opposite shape. The output has the same shape as `A`.

```python
from __future__ import annotations

import numpy as np
from lanky import claim
from lanky.prelude import Fin, Fn, Nat, Real
from loopty import Arr, Schedule, kernel, reduce_sum
```

<!-- include: dense -->
```python
@kernel
def dense(
    A: Arr[Fin[m], Fin[n], Real],
    B: Arr[Fin[n], Fin[m], Real],
    U: Arr[Fin[n], Fin[m], Real],
    Y: Arr[Fin[m], Fin[n], Real],
):
    for i, j in Y.dom:
        Y[i, j] = reduce_sum(
            A[i, r] * B[j, s] * U[r, s] for r in A.dom[i] for s in B.dom[j]
        )
```

`@kernel` gives Loopty a computation to schedule. `Fin[m]` indexes
positions 0 through `m - 1`. The deferred annotations let us name
symbolic sizes `m` and `n` before choosing concrete arrays. `Y.dom`
visits each output location. For that location, `A.dom[i]` enumerates
columns of row `i` and `B.dom[j]` does the same for row `j` of `B`.
`reduce_sum` adds the weighted pixels at all pairs of those columns.

## 2. Run a case you can check by hand

Pick weights so the first output is easy to verify. The first row
of `B` adds the first two pixels in each row of `U`, giving 3 and 9.
The first row of `A` combines them as `1 × 3 + 2 × 9 = 21`.

```python
a = np.array([[1., 2.], [0., 1.], [1., 0.]])
b = np.array([[1., 1., 0.], [0., 0., 1.]])
u = np.array([[1., 2., 3.], [4., 5., 6.]])
expected = a @ (u @ b.T)
assert expected[0, 0] == 21

original = Schedule(dense, target="c")
y = np.full_like(a, np.nan)
args = dict(A=a, B=b, U=u, Y=y)
original.compiled()(**args)
np.testing.assert_array_equal(y, expected)
print(y)
```

`Schedule` starts with the operations in the kernel. `compiled()`
returns a callable that writes into `Y`. Filling the output with
`NaN` makes a missed write visible. All terms in this small example
are exactly representable in double precision.

```text
[[21. 15.]
 [ 9.  6.]
 [ 3.  3.]]
```

## 3. State the identity that permits reuse

For every output row `i` we computed the same two row sums, 3 and 9.
Name them `V[0,0]` and `V[1,0]`. For other columns do the same with
the corresponding row of `B`.

```text
Direct    Y[i,j] = Σr Σs A[i,r] × B[j,s] × U[r,s]

Pass 1    V[r,j] = Σs B[j,s] × U[r,s]    (independent of i)
Pass 2    Y[i,j] = Σr A[i,r] × V[r,j]
```

For fixed `i,j,r` write `a = A[i,r]` and `tₛ = B[j,s] × U[r,s]`.
The empty sum gives `0 = a × 0`. If we have already factored the first
`k` terms, adding one more gives `a × sum + a × tₖ = a × (sum + tₖ)`.
Associativity of multiplication lets us group each product as `a × tₛ`.
Summing over `r` proves the identity in real arithmetic. On an N × N
image the two passes visit 2N³ terms instead of N⁴.

Put the two expressions on opposite sides of `==` in the return
annotation of a Lanky claim. `Fn` describes a mathematical function of
two indices. The claim says nothing about where its values are stored.

<!-- include: two_passes -->
```python
@claim
def two_passes(
    m: Nat,
    n: Nat,
    A: Fn[Fin[m], Fin[n], Real],
    B: Fn[Fin[n], Fin[m], Real],
    U: Fn[Fin[n], Fin[m], Real],
    i: Fin[m],
    j: Fin[n],
) -> sum(A[i, r] * B[j, s] * U[r, s] for r in Fin[n] for s in Fin[m]) == sum(
    A[i, r] * sum(B[j, s] * U[r, s] for s in Fin[m]) for r in Fin[n]
):
    """Factor out the multiplier shared by every term of the inner sum."""
```

A claim states the proposition. Apply it to the assignment to `Y` with
`rewrite`. The name in `keep` asks Loopty to retain the inner sum as
an intermediate array. We will use the resulting handle `plan.V` to
schedule its production.

```python
from loopty.verify.proof_gate import proof_gate

plan = original.rewrite(dense.Y, by=two_passes, keep=("V",))
y.fill(np.nan)
plan.compiled()(**args)
np.testing.assert_array_equal(y, expected)
reason, strength, _ = proof_gate(
    plan.example(**args), original.example(**args).facts(), minimum="tested"
)
assert reason is None, reason
print("Rewrite evidence", strength)
```

Expect `tested`. The gate checks the recorded evidence against the
original assumptions. The full example also provides
`python step_6.py --lean` to check the induction above in Lean 4.
That proof assumes the three arithmetic laws. Floating-point
rounding can change when sums are regrouped, so we will test the
numerical result separately.

## 4. Divide both passes into panels

The intermediate `V` has N² entries for a square image. Each output
column reads only the corresponding column of `V`. We can therefore
compute eight columns of `V`, use them for the matching output columns,
then reuse the same space. Call a group of eight columns a **panel**.

First give each pass its own pair of indices. `plan.V.j` names the
column loop writing `V`. `dense.j` names the column loop writing `Y`.
Splitting replaces `j` with `8 × outer + inner`. At column 13, `outer`
is 1 and `inner` is 5.

```python
v = plan.V
producer, consumer = v.j, dense.j
panels = plan.assume(dense.n % 8 == 0)
panels = panels.split(producer, 8)
panels = panels.split(consumer, 8)
```

`assume` is a promise by the caller that all panels are complete. The
two-column output in section 2 no longer qualifies. Keep `plan` for
those shapes. From here use a width divisible by eight.

## 5. Schedule production just before consumption

After splitting, each row still visits all panels. `interchange` moves
the panel index outside the row loop in each pass. `fuse` then combines
the two outer loops. Only now is it safe to reuse storage with `contract`.

```text
                         time →
Separate passes          build V₀   build V₁   use V₀   use V₁
Fused panel loops        build V₀   use V₀     build V₁ use V₁
Scratch columns 0…7      └── panel 0 ──┘       └── panel 1 ──┘
```

```python
panels = panels.interchange(producer.outer, v.r)
panels = panels.interchange(consumer.outer, dense.i)
panels = panels.fuse(producer.outer, consumer.outer)
panels = panels.contract(v)
execute = panels.compiled()
```

The temporary now holds 8N entries for a square image. Follow columns
5, 13 and 21 below. They share slot 5 at different times. The last
reader of column 5 must finish before the first write to column 13.

<div id="trace"></div>

Exercise at least two panels. A single panel cannot reveal an error
when storage is reused. Use unequal dimensions again, this time with
noninteger values.

```python
rng = np.random.default_rng(5)
a = rng.normal(size=(3, 16))
b, u = rng.normal(size=(2, 16, 3))
y = np.full_like(a, np.nan)
execute(A=a, B=b, U=u, Y=y)
np.testing.assert_allclose(y, a @ (u @ b.T), atol=1e-13, rtol=1e-13)
```

## 6. Compute and filter the cosine coefficients

The cosine basis `D` has a row for each frequency. Its columns sample
the pattern at pixel centers. The constant row has a special scale so
all rows have unit length. Distinct rows are perpendicular. Consequently
`D @ D.T` is the identity and we can invert the transform using `D.T`.

<!-- include: cosine_basis -->
```python
def cosine_basis(n):
    frequency = np.arange(n)[:, None]
    position = np.arange(n) + 0.5
    basis = np.sqrt(2 / n) * np.cos(np.pi * frequency * position / n)
    basis[0] = 1 / np.sqrt(n)
    return basis
```

<!-- include: sample -->
```python
def sample():
    # A smooth background with a high-frequency stripe pattern. Frequencies
    # 0, 1 and 2 describe the background. Frequency 23 produces the stripes.
    y, x = np.mgrid[:32, :32] + 0.5
    return (
        50
        + 8 * np.cos(np.pi * y / 32)
        + 4 * np.cos(2 * np.pi * x / 32)
        + (3 * np.cos(23 * np.pi * x / 32))
    )
```

For the forward transform use `A = B = D`. For the inverse set both
to `D.T`. Reuse the compiled schedule twice. In between, replace all
but the upper left square of the coefficient matrix with zeros.

```text
image U ── D U Dᵀ ──→ coefficients ── keep 4 × 4 ──→ filtered L
                                                        │
restored image ←────────────────────── Dᵀ L D ──────────┘

Nonzero coefficients in this example

              horizontal mode
                 0        2         23
vertical    0   mean     smooth    stripes   ← discard mode 23
mode        1   smooth
```

```python
def transform(matrix, values):
    result = np.full_like(values, np.nan)
    execute(A=matrix, B=matrix, U=values, Y=result)
    return result

def filter_image(image, keep):
    image = np.ascontiguousarray(image, dtype=np.float64)
    if image.ndim != 2 or not np.isfinite(image).all():
        raise ValueError("expected a finite 2D array")
    n = image.shape[0]
    if image.shape != (n, n) or n % 8 or not 1 <= keep <= n:
        raise ValueError("use a square side divisible by 8 and a valid cutoff")
    basis = cosine_basis(n)
    coeff = transform(basis, image)
    low = np.zeros_like(coeff)
    low[:keep, :keep] = coeff[:keep, :keep]
    restored = transform(basis.T.copy(), low)
    return coeff, low, restored
```

The copy of the transpose gives the compiled kernel contiguous rows.
The two calls can use the same code because the basis is a data
argument. The choice of which coefficients to keep is ordinary NumPy
code in the host program.

## 7. Check the reconstructed image

Check the transform against an independent NumPy expression. Next,
check the result against the known clean image obtained by subtracting
the injected stripes. Finally, because the basis preserves lengths,
the energy removed in coefficient space should equal the energy of
the residual in image space.

```python
image = sample()
coeff, low, restored = filter_image(image, 4)
d = cosine_basis(32)
stripe = 3 * np.cos(23 * np.pi * (np.arange(32) + 0.5) / 32)
residual = image - restored
np.testing.assert_allclose(coeff, d @ image @ d.T, atol=1e-10, rtol=0)
np.testing.assert_allclose(restored, image - stripe, atol=1e-10, rtol=0)
np.testing.assert_allclose(np.linalg.norm(residual), np.linalg.norm(coeff - low),
                           rtol=1e-12)
print(f"RMS change {np.sqrt(np.mean(residual**2)):.5f}")
```

The expected output is `RMS change 2.12132`. Change the cutoff to 24.
The clean-image check should now fail because the filter retains the
stripes. Restore the cutoff to 4 before continuing.

### Apply the filter to your own data

The full example `step_6.py` includes a command-line interface.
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

## 8. Assign reduction terms to GPU workers

Return to `plan`, the factored schedule before CPU tiling. A GPU
**block** groups threads that can share a small, fast memory. Within
a block, groups of 32 threads called **warps** execute tensor
instructions together. The CUDA code stores `T = B @ U.T`, the transpose
of `V`, so both passes can take dot products between contiguous rows.

For a small image, one block can produce eight rows of `T` and consume
them on the same block. A barrier makes the writes visible to all warps
before they start reading. This saves one launch and a temporary in
device memory. At side 128 it leaves just 16 blocks to occupy the GPU.

An alternative uses two launches and splits each dot product over
eight warps. At side 128 each warp takes two chunks of eight terms.
Build that partition for each pass. The second split starts from
`first.schedule` to retain permission to regroup both sums.

```python
from loopty.stdlib.fragments import fragment, split_sum

options = dict(sizes={"m": 128, "n": 128}, parts=8, chunk=8, order="blocked")
first = split_sum(plan, of=plan.V, **options)
second = split_sum(first.schedule, of=dense.Y, **options)
assert list(first.terms(3)) == list(range(48, 64))
assert second.evaluate(lambda k: k) == sum(range(128))
```

```text
Warp       0       1       2       3          …      7
Terms     0…15   16…31   32…47   48…63        …   112…127
            ↓       ↓       ↓       ↓                 ↓
Shared     p₀      p₁      p₂      p₃         …      p₇
           └────────────── barrier ──────────────────┘
                       p₀ + p₁ + … + p₇ → one output
```

`split_sum` checks that each term occurs exactly once. A different
addition order can still change the final digits. For comparison, with
`order="cyclic"` and the same chunk size, warp 3 would take terms
24–31 and 88–95. The recorded 64 × 64 case uses cyclic chunks of four.

## 9. Map output cells to registers and check the handoff

One wide tensor instruction produces a 16 × 8 rectangle of partial
sums. Its 128 values occupy four registers per thread across 32 threads.
A **fragment** describes which cell belongs to each thread (lane) and
register (slot). The first four threads cover columns 0 through 7 in
rows 0 and 8. The next four cover the same columns in rows 1 and 9.

```python
from loopty.stdlib.warp import WarpSum

output = fragment(
    (16, 8), lanes=32, slots=4,
    at=lambda lane, slot: (lane // 4 + 8 * (slot // 2),
                           2 * (lane % 4) + slot % 2),
)
assert [output.at(0, s) for s in range(4)] == [(0, 0), (0, 1), (8, 0), (8, 1)]
```

`fragment` checks that every cell has exactly one owner. Repeat the
instruction twice horizontally to form a 16 × 16 tile. Compare with
two rows of instructions, which form a 32 × 16 tile. `axes=(0, 1)`
advances the row on a vertical repeat and the column on a horizontal
repeat. `WarpSum` checks the layout of adjacent output pairs and
constructs the shared-memory handoff.

```python
for height in (1, 2):
    tile = output.repeat((height, 2), axes=(0, 1))
    fold = WarpSum(second, tile)
    fold.handoff().check().require()
    rows, cols = tile.shape
    grid = (128 // cols, 128 // rows)
    print(grid, fold.threads, fold.scratch_bytes)
```

```text
(8, 8) 256 16384
(8, 4) 256 32768
```

Each block holds eight partial results per output, each occupying
eight bytes. Doubling the row count doubles the storage and halves
the number of blocks. It also lets a warp reuse more right-hand inputs.

The script now checks the mapping and communication on the CPU.
For device execution, `step_6.py` adds the input register
maps in `gpu_layout`, emits the arithmetic and stores in `_source`,
and launches the kernels in `GPUProgram.bind`. Inspect
`python step_6.py --emit-cuda 128` to see the generated indices and
the block barrier. The mapping checks cover the declared arrangement
of work. Numerical comparisons on the device check the emitted code.

## 10. Compare the dense transform with cuBLAS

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
The full example now generates indexing, synchronization and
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

### Reproduce the dense transform comparison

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
