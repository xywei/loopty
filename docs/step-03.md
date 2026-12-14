# Step 03 · Pack a CPU matrix

[All walkthroughs](showcases.md) · [Previous · Factor a contraction](step-02.md) · [Next · Fuse GPU outputs](step-04.md)

A matrix product `C = A @ B` computes many dot products. Follow one row
of `A`. Its first number contributes to **every column** of the first
output row. We can use it 32 times before moving to the next number.

## Start with the computation

Follow the checked schedule. Choose a cell and drag the slider back to see where it came from. Gold marks coordinates that moved or changed.

<div id="trace"></div>

Run `python step_03.py` with GCC installed. The small check uses 7 rows,
35 columns and 9 terms per dot product. The final row and column
tiles are both incomplete. Read `matmul` first. `Fin[m]` means positions 0 through `m-1`.
Each answer `C[i,j]` sums products across the shared dimension `k`.

## Read the schedule one choice at a time

Open `packed_product` in the downloaded file. The assumptions fix the
three lengths. Loopty checks those lengths at call time. The next two
operations answer different questions.

1. `register_tile` asks the CPU to keep partial sums for a small rectangle
   of outputs close to the arithmetic units. It first groups rows and
   columns, then makes the column group the outer loop. One strip of
   `B` can now serve every group of rows.
2. `pack` copies that strip into a contiguous temporary array. A depth of
   three means the copy holds at most three terms per output column.
   With 32 columns of eight-byte numbers this occupies 768 bytes.

From a checkout, follow the schedule of one answer. The first print
shows the coordinates after each edit. The second shows the generated
C. You can also run `python step_03.py --source`.

```python
from examples.steps.step_03 import packed_product

packed = packed_product(7, 35, 9, rows=4, lanes=8, vectors=4, depth=3)
print(packed.schedule.explain(point={"i": 6, "j": 34},
                              sizes={"m": 7, "n": 35, "k": 9}))
print(packed.source)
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
answers. `lt_acc` in the generated C keeps a running sum for each lane. For depth three,
the first block sums terms 0–2. The next starts from that result and
adds terms 3–5. The last adds 6–8. This accounts for every term once.

Loopty checks the tile map and interchange. The [register tile adapter](tiles.md)
checks the input footprints and implements the vector loads, partial
sums and stores. The example tests the generated code against the typed
definition, the scalar tile schedule, NumPy and two projections.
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

Pick one free CPU core in place of 0. The AVX-512 run uses four rows
and four vectors of eight columns. The AVX2 run uses six rows and two
vectors of four columns. Run the command that matches your machine.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 0 python step_03.py --lanes 8 --rows 4 --vectors 4 --seed 339 \
    --bench 32 64 96 128 256 512 1024 513x769x257
taskset -c 0 python step_03.py --lanes 4 --rows 6 --vectors 2 --seed 339 \
    --bench 32 64 96 128 256 512 1024 513x769x257
```

Each table gives median microseconds over 11 shuffled rounds on one
core. Both paths overwrite the same preallocated destination. Loopty
includes packing and the [prepared call's buffer checks](host.md) in
every timing. The last row specifies rows × columns × reduction length.
Compare the two methods within each row of the same experiment.

### AVX-512, 4 × 32 tile

<!-- timing AVX-512 · one core, earlier checked binding at 4329849 -->
| Side | Loopty | NumPy | NumPy / Loopty |
| ---: | ---: | ---: | ---: |
| 32 | 2.67 | 1.59 | 0.60× |
| 64 | 6.62 | 4.74 | 0.72× |
| 96 | 16.27 | 13.85 | 0.85× |
| 128 | 34.83 | 45.74 | 1.31× |
| 256 | 262.90 | 342.40 | 1.30× |
| 512 | 2,037.05 | 2,641.87 | 1.30× |
| 1,024 | 15,863.35 | 20,034.63 | 1.26× |
| 513 × 769 × 257 | 1,604.93 | 1,901.82 | 1.18× |

NumPy led at the three smallest sizes. Loopty won on the remaining
five shapes, including the rectangle with partial tiles. A second seed
gave 1.31× at side 128 and 1.26× at 1,024.

### AVX2, 6 × 8 tile

| Side | Loopty | NumPy | NumPy / Loopty |
| ---: | ---: | ---: | ---: |
| 32 | 11.99 | 9.12 | 0.76× |
| 64 | 27.52 | 26.58 | 0.97× |
| 96 | 64.24 | 65.77 | 1.02× |
| 128 | 144.18 | 143.03 | 0.99× |
| 256 | 967.62 | 953.88 | 0.99× |
| 512 | 8,785.40 | 7,441.94 | 0.85× |
| 1,024 | 61,677.34 | 58,555.05 | 0.95× |
| 513 × 769 × 257 | 6,705.58 | 5,641.36 | 0.84× |

Only side 96 had a consistent small edge across both input seeds.
At 128 the lead changed hands. For the complete data, including
setup and the second seed, see [the measurements](device-runs/step03-tiles.csv).

The [prepared call comparison](preparation.md) isolates a later change
to buffer checking on the same machine kernel. The tables here describe
the earlier path.

## Would it pay off for one call?

For side 128 on AVX-512 the first call, including scheduling and compilation,
took about 69 ms. A warm call saved about 11 µs. Even ignoring NumPy's
setup cost, that means roughly 6,300 calls to recover Loopty's setup cost.

The [previous example](https://github.com/xywei/loopty/blob/82fd94a/examples/steps/step_03.py)
wrote its own C loops and bound raw addresses directly. The new example
uses a reusable lowering and checks the buffers before each invocation.
This distinction can matter on small inputs. The code generator and
measurement runs also changed, so subtracting the timings cannot isolate
the cost of the checks.

## Earlier layout experiments

The [earlier comparison](https://github.com/xywei/loopty/blob/82fd94a/docs/step-03.md)
includes all shapes and commands for the old implementation. On AVX-512
the [layout sweep](device-runs/packing.csv) compared two ways to hold
128 sums. A 4 × 32 tile won on square products. An 8 × 16 tile led on the
513 × 769 × 257 case. At side 4,096 an earlier inner block of length
128 lost to NumPy. A [separate run](device-runs/blocking.csv) using
depth 2,048 took 1.023 s against NumPy's 1.224 s. The results describe
those earlier drivers. Measure your own tile and depth together before
selecting them for a new machine.
