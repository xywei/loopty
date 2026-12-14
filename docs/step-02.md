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

Follow the checked schedule. Choose a cell and drag the slider back to see where it came from. Gold marks coordinates that moved or changed. At the last edit, compare the three values of <code>V</code> that share one slot.

<div id="trace"></div>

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

## Share a dot product across GPU workers

For the GPU version we store the intermediate transposed.
`T = B @ U.T` is `V.T`, so `A @ T.T` gives the original answer. Both
passes now take dot products between rows. Groups of 32 GPU threads,
called warps, initially cooperate on 8 × 8 tiles. In this version each tensor instruction adds
four terms to all 64 running sums.

* `staged` computes all tiles of `T` in one launch and all tiles of `Y`
  in the next. Every tile is available to schedule independently.
* `fused` assigns an eight-column panel of the answer to one block.
  Its warps compute the corresponding eight rows of `T` into local
  scratch space. A block barrier waits for the whole panel before any
  warp reads it. Fewer blocks can run concurrently, but the temporary
  stays on the chip.
* `split8` returns to two launches. Eight warps cooperate on a tile.
  Number the groups of four terms from zero. Warp 3 takes groups 3, 11,
  19 and so on. Each group has exactly one owner, its remainder on
  division by eight. Each warp writes its partial answers into a separate
  slice of shared memory. After a block barrier, warp zero adds the slices.
* `warp16x16s8c` uses larger tensor instructions (16 rows, eight columns,
  eight terms) and computes two neighboring fragments together. A worker
  can reuse its left input for both. The `c` assigns consecutive intervals
  to the eight warps. At side 128 each warp gets 16 terms, so warp 3
  takes terms 48 through 63. After the barrier the warps divide up the
  final additions. `warp32x16s8c` also reuses right inputs across rows.

These partitions cover every term once. Changing the order of addition
can change floating-point rounding. The algebraic proof above covers the
factorization.

## Generate the GPU version on a laptop

Ask for the CUDA source from the command line. No GPU, CUDA toolkit
or CuPy installation is needed to inspect it.

```sh
python step_02.py --emit-cuda 128
```

The first line gives the launch configuration. For side 128 a group
of 256 threads produces a 16 × 16 tile. Eight tiles fit across and
eight fit down. The same kernel runs twice on one stream. Its first
call writes `T` from `B` and `U`. Its second writes `Y` from `A` and `T`.

From a checkout, try the fixed choice and one alternate schedule for
the same kernel. The large tile has twice as many rows. Can you predict
how that changes the grid and scratch storage?

```python
from examples.steps.step_02 import dense, gpu_program, selected, two_passes
from loopty import Schedule

factored = Schedule(dense).rewrite(dense.Y, by=two_passes, keep=("V",))
chosen = selected(factored, 128)
larger = gpu_program(factored, 128, tile=(32, 16), parts=8, order="blocked")
for variant in (chosen, larger):
    variant.handoff.check().require()
    print(variant.name, variant.grid, variant.threads, variant.scratch_bytes)
assert chosen.grid == (8, 8) and larger.grid == (8, 4)
assert chosen.scratch_bytes == 16384 and larger.scratch_bytes == 32768
```

Each warp has one partial sum for each answer in the tile. With eight
warps and eight bytes per number, the smaller rectangle uses
`16 × 16 × 8 × 8 = 16,384` bytes. Doubling the rows halves the number of
blocks and doubles each block's scratch allocation.

### Follow the last addition

In the interactive diagram above, choose **Execution · Side 64**.
Follow the eight warps as they publish their partial answers and wait
for them to become visible. Only warp zero needs to read the partials
at this size. Switch to **Execution · Side 16** to see the difference.
In the fused version, every warp needs every piece of the panel.

At side 128 each thread holds four sums for each of two instructions.
The [warp lowering](../src/loopty/stdlib/warp.py) distributes the four
pairs of registers among warps 0 through 3. Each of those warps adds
eight contributions and writes its pairs of neighboring values. isl
checks that the [fragment maps](fragments.md) take each register pair to
adjacent output columns starting at an even column. The CUDA adapter
also relies on an aligned allocation, an even stride and complete tiles.

The program provides the tensor instructions and the order of the
operands. Loopty generates the chunk loop, shared storage, barrier,
addition across warps and final stores. The ownership and handoff
checks cover the declared maps and effects. The benchmark checks the
actual GPU outputs numerically.

All 40 configurations across the six sizes compiled offline for SM90
with NVRTC 12.9. Compared with [the preceding implementation](https://github.com/xywei/loopty/blob/8f061f0/examples/steps/step_02.py),
the fixed choices at sides 8, 16, 32, 128 and 256 produced identical
kernel disassembly. At side 64 the new implementation writes pairs
together and the generated instructions changed. The following table
records the [original hand-indexed study](https://github.com/xywei/loopty/blob/4329849/examples/steps/step_02.py).
Rerun the benchmark to measure the current code on your hardware.

## Did it beat cuBLAS?

On one Hopper GPU the chosen schedule beat both cuBLAS orders on each
of three fresh inputs at each size. Times below are in microseconds.
For each input take the faster library order, then take the median across
inputs for each column. [All methods, timings and errors](device-runs/step02-gpu.csv)
include the alternatives we left out of the selection.

<!-- timing Hopper · hand-indexed implementation at 4329849 vs faster cuBLAS order -->
| Side | Fixed choice | Example | cuBLAS | Speedup |
| ---: | --- | ---: | ---: | ---: |
| 8 | `fused` | 1.123 | 4.051 | 3.61× |
| 16 | `fused` | 1.380 | 4.991 | 3.62× |
| 32 | `fused` | 1.950 | 4.553 | 2.33× |
| 64 | `split8` | 2.836 | 5.171 | 1.82× |
| 128 | `warp16x16s8c` | 4.004 | 6.356 | 1.59× |
| 256 | `warp32x16s8c` | 8.170 | 8.450 | 1.03× |

At side 128 on seed 2026, `fused` took 10.71 µs, `staged` took 6.04 µs
and `split8` took 4.87 µs. Keeping a panel on chip reduces traffic, but
only 16 blocks get work in the fused version. Dividing the computation
gives the GPU more work to run concurrently. The small lead at 256
leaves little room for variation across devices or library versions.

The [earlier OpenCL study](device-runs/contractions.csv) won at sides
32 and 64 against the faster of the two cuBLAS orders, then lost at 128
(39.10 vs 22.78 µs). It used a different GPU schedule and timed host
submission too. The CUDA measurements use CuPy 14.2 and CUDA 13.2.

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
done
for seed in 29 2026 2027 2028; do
    python step_02.py --gpu 8 16 32 64 128 256 --seed "$seed"
done
```

Use seed 29 to select a schedule per size. Evaluate that fixed choice on
seed 2026 for CPU and seeds 2026 through 2028 for GPU. A library label ending in 0 computes `U @ B.T` first. A 1
computes `A @ U` first. Compare to the faster order of every library.
Each timing is a median over 13 shuffled warm rounds. The CPU repeats
in C. The GPU uses CUDA events around a captured graph containing 64
contractions per method. Inputs stay resident. Setup, compilation and
graph capture are excluded. The error check divides the largest absolute
difference by the largest magnitude in a NumPy long-double reference.
Every method must meet `1e-12`.
