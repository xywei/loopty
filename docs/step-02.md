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

## Follow column 13 through the schedule

Run [`python step_02.py`](../examples/steps/step_02.py) with Loopty, Lanky, NumPy and a C compiler.
Read through `check()` on the first pass. It compares an ordinary Python
evaluation and two compiled implementations to NumPy. A second case uses
three rows and sixteen columns so we can watch an entire strip of storage
get reused.

From a checkout, print the schedule and inspect its generated C.

```python
from examples.steps.step_02 import check, panels
from loopty.executor import emit_code

two_passes = check()
plan = panels(two_passes)
print(*plan.history, sep="\n")
print(emit_code(plan))
```

Think of `V` as a sheet of working paper. After writing column 13 on
that sheet, we use it to compute **all** rows of column 13 in the answer.
No other column of the answer uses it. This lets us work on eight columns
at a time with a single, smaller sheet. We call that strip a **panel**.

| Edit | How to read it | What happens to column 13? |
| --- | --- | --- |
| `rewrite(..., keep=("V",))` | Save each inner sum once | All rows of `Y[:,13]` share `V[:,13]` |
| `assume(dense.n % 8 == 0)` | Require complete panels | The second panel spans columns 8–15 |
| `split(j, 8)` | Name a panel and a position within it | `13 = 8 × 1 + 5` |
| `interchange` | Visit panels before rows in both passes | Finish all rows in panel 1 together |
| `fuse` | Run the two passes back to back on each panel | Compute `V[:,13]` and use it before advancing |
| `contract` | Reuse storage whose previous contents are no longer needed | Slot 5 used to hold column 5. It now holds column 13 |

The proof of the formula uses distributivity. Hold `i`, `j` and `r`
fixed. Multiplying the inner sum by `A[i,r]` gives exactly the terms of
the original sum for that `r`. Add over all `r` to recover the result.
The schedule preserves each column's reads because its inputs are
complete before use and stay live until its last row finishes.

Run `python step_02.py --lean` with Lean 4 installed to check the
finite-sum identity by induction. The file contains the entire proof.
It assumes left distributivity, associativity of multiplication and
`a × 0 = 0`. It needs no mathlib.

These statements concern exact arithmetic and loop order. Loopty records
the rewrite as **tested**. Floating-point grouping and fused multiply-add
can change rounding. The CPU and CUDA implementations below use manual
instructions and check their output separately.

## Inside the CPU panel

The first CPU candidate, `generated`, compiles the two-pass rewrite with
a fixed side length. `tiled` transposes all of `B` and computes several
answers at once. `panel6` uses the panel schedule above and transposes
just eight rows of `B` per panel. Every timed call includes that work.

```text
Eight rows of B  →  eight adjacent columns of transposed data
                                 ↓
U                →  eight columns of V
                                 ↓
A                →  eight columns of Y  →  next panel
```

Why six rows? An AVX2 instruction handles four doubles, so two vector
registers hold eight sums. Six rows need twelve such registers. Two more
hold the next eight input values and one holds a repeated multiplier.
That leaves one of the sixteen vector registers free. `panel4` uses four
rows. The suffix `_u2` means the compiler can perform two consecutive
reduction steps before returning to the loop condition.

## What improved on one AVX2 core?

The [previous CPU study](device-runs/contractions.csv) lost to oneMKL
at side 32 and above on AVX2. Packing and reusing a panel moves the
crossover. Here are all six sizes from a fresh held-out input. Each time
is in nanoseconds. The speedup uses the faster library, taking each
library's faster multiplication order.

| Side | Selected schedule | Selected time | OpenBLAS | oneMKL | Speedup |
| ---: | --- | ---: | ---: | ---: | ---: |
| 8 | `panel6` | 79.65 | 493.24 | 531.83 | 6.19× |
| 16 | `panel6` | 557.92 | 1,331.52 | 1,046.36 | 1.88× |
| 32 | `panel6` | 4,568.32 | 7,369.94 | 5,671.76 | 1.24× |
| 64 | `panel6` | 29,338.87 | 43,313.23 | 34,034.71 | 1.16× |
| 128 | `lookahead` | 244,690.75 | 288,680.41 | 255,907.58 | 1.05× |
| 256 | `aligned` | 1,941,598.33 | 2,049,243.67 | 1,912,041.67 | 0.98× |

At side 64 the full transpose (`tiled`) took 37.34 µs, behind oneMKL at
34.03 µs. Working eight columns at a time with six rows of sums brought
the time down to 29.34 µs. This comparison changes the tile shape as
well as the storage pattern.

At 128, `lookahead` requests the next six rows before the current tile
finishes. Its scratch space starts at a 64-byte boundary. At 256, the
selected `aligned` schedule keeps the alignment and drops the early
requests. It beat OpenBLAS but took **1.55% longer than oneMKL**.
These small margins deserve another run before choosing a production
schedule. The [full measurements](device-runs/step02-cpu.csv) retain
every candidate, including the slower ones and both library orders.

## Try two GPU schedules

For the GPU version we store the intermediate transposed.
`T = B @ U.T` is `V.T`, so `A @ T.T` gives the original answer. Both
passes now take dot products between rows. Groups of 32 GPU threads,
called warps, cooperate on 8 × 8 tiles. Each tensor instruction adds
four terms to all 64 running sums.

* `staged` computes all tiles of `T` in one launch and all tiles of `Y`
  in the next. Every tile is available to schedule independently.
* `fused` assigns an eight-column panel of the answer to one block.
  Its warps compute the corresponding eight rows of `T` into local
  scratch space. A block barrier waits for the whole panel before any
  warp reads it. Fewer blocks can run concurrently, but the temporary
  stays on the chip.

The [earlier OpenCL study](device-runs/contractions.csv) won at sides
32 and 64 against the faster of the two cuBLAS orders, then lost at 128
(39.10 vs 22.78 µs). It used a different GPU schedule and timed host
submission too. The CUDA versions above need a fresh head-to-head run
to establish their results.

## Repeat the experiment

Use the downloaded file. For the CPU run, pin one free core in place of
0. Install LP64 OpenBLAS and sequential oneMKL. Omit `--mkl` to compare
with OpenBLAS alone. For GPU use CuPy, cuBLAS on the library path and
a device supporting FP64 tensor instructions.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_THREADING_LAYER=SEQUENTIAL MKL_INTERFACE_LAYER=LP64
for seed in 29 2026; do
    taskset -c 0 python step_02.py --cpu 8 16 32 64 128 256 --mkl --seed "$seed"
    python step_02.py --gpu 8 16 32 64 128 256 --seed "$seed"
done
```

Use seed 29 to select a schedule per size. Evaluate that fixed choice on
seed 2026. A library label ending in 0 computes `U @ B.T` first. A 1
computes `A @ U` first. Compare to the faster order of every library.
Each timing is a median over 13 shuffled warm rounds. The CPU repeats
in C. The GPU uses CUDA events around a captured graph containing 64
contractions per method. Inputs stay resident. Setup, compilation and
graph capture are excluded. The error check divides the largest absolute
difference by the largest magnitude in a NumPy long-double reference.
Every method must meet `1e-12`.
