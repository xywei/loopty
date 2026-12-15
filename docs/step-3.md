# Step 3. Estimating the cooling time of a plate

A heater leaves a hot patch at the center of a plate. The rim stays at
the temperature of a surrounding bath. A process can resume when every
point on the plate is within 12 degrees of the bath.

The model advances in discrete updates called *ticks*. The time slider
shows the temperature field after each update. White dots mark points
above the target. The dashed line separates the regions assigned to two
workers.

<div id="plate"></div>

In the first five ticks the peak falls from 80 to 55.23 degrees above
the bath, while the number of points above the target rises from 9 to
21. The heat spreads as the center cools. The peak determines when the
process can resume. The point count describes how much of the plate
still exceeds the target.

## 1. Set up the initial field

With [Loopty, NumPy and a C compiler](setup.md) installed, start an empty
file called `solver_3.py`. Append each Python block in order and run
`python solver_3.py` at the checks. The solver will return both the first
tick at which the plate meets the target and the field at that tick.

Store degrees above the bath in a two-dimensional array. A zero rim then
represents perfect contact with the bath. Rows and columns start at zero,
so the three rows `7:10` and three columns `13:16` cover nine cells.

```python
from __future__ import annotations

import numpy as np
from lanky.prelude import Real
from loopty import Arr, Fin, Schedule, kernel
```

<!-- include: sample -->
```python
def sample():
    field = np.zeros((17, 29))
    field[7:10, 13:16] = 80
    return field
```

```python
initial = sample()
assert initial.shape == (17, 29)
assert np.count_nonzero(initial > 12) == 9
```

## 2. Write the kernel for one tick

A **kernel** describes one computation over a set of indices. Here each
interior cell reads the same pattern of five values, called a *stencil*.
Divide the weighted sum by eight.

```text
              north × 1
                  |
west × 1 ─── center × 4 ─── east × 1
                  |
              south × 1

At (7, 14), the top edge of the hot patch

                  0
                  |
       80 ────── 80 ────── 80     →    (4×80 + 0 + 80 + 80 + 80) / 8 = 70
                  |
                 80
```

Use separate arrays for the current and next fields. `Fin[h]` is the
index range `0` through `h - 1`. Using the same `h` and `w` in both
`Arr` types requires matching shapes. The first import in the file defers
evaluation of the annotations, so Loopty can read these symbolic names.
The arrays here use double-precision values for `Real`.

<!-- include: cool -->
```python
@kernel
def cool(old: Arr[Fin[h], Fin[w], Real], new: Arr[Fin[h], Fin[w], Real]):
    for i, j in new.dom:
        if i > 0 and i + 1 < new.dom.size and j > 0 and j + 1 < new.dom[i].size:
            # A balanced tree of pair averages preserves a flat field
            # exactly. Left-to-right weighted addition can raise its peak.
            new[i, j] = (
                old[i, j]
                + (
                    (old[i - 1, j] + old[i + 1, j]) * 0.5
                    + (old[i, j - 1] + old[i, j + 1]) * 0.5
                )
                * 0.5
            ) * 0.5
```

`@kernel` makes the loop available to Loopty. `new.dom` supplies all
row and column pairs. The guard requires a neighbor on each side.
`new.dom.size` counts rows and `new.dom[i].size` counts columns in row
`i`. The guard skips the rim, so **the caller must initialize it to
zero** on every call.

To see the weights in the code, start with the average of north and
south and the average of west and east. Averaging those two results
gives each neighbor weight 1/4. Averaging again with the center gives
the center weight 1/2 and each neighbor weight 1/8.

## 3. Compile and check one update

A `Schedule` specifies how to visit the indices. Start with the original
loop order. Calling `compiled()` builds a CPU routine. Calling that
routine with the kernel's argument names writes into `new`. Keep the
allocation in a helper so each tick starts with a cold rim.

```python
def tick(run, field):
    result = np.zeros_like(field)
    run(old=field, new=result)
    return result

plain = Schedule(cool).compiled()
first = tick(plain, initial)
assert first[7, 14] == 70
assert first[6, 14] == 10
assert initial[7, 14] == 80
```

Row 6 starts cold and has only one hot neighbor, so it gains 80/8
degrees. These two cells test heat flowing in opposite directions.
Now compute all cells independently with NumPy slices. For example,
`a[:-2, 1:-1]` picks the northern neighbor of every interior cell.
NumPy evaluates the right side before writing the interior.

<!-- include: reference -->
```python
def reference(field, ticks):
    # Independent NumPy calculation over the whole grid. Slice assignment evaluates
    # the right side completely before changing any input cell.
    a = field.copy()
    for _ in range(ticks):
        vertical = (a[:-2, 1:-1] + a[2:, 1:-1]) * 0.5
        horizontal = (a[1:-1, :-2] + a[1:-1, 2:]) * 0.5
        a[1:-1, 1:-1] = (a[1:-1, 1:-1] + (vertical + horizontal) * 0.5) * 0.5
    return a
```

```python
np.testing.assert_array_equal(first, reference(initial, 1))
```

## 4. Change the traversal order

A tile is a small rectangle of output cells. Ask Loopty to visit two
rows and four columns together. `cool.i` and `cool.j` identify the
loops to transform. The arguments `2, 4` give their tile sizes in order.

<!-- include: plan -->
```python
def plan():
    # 2. Visit a rectangle two rows high and four columns wide, then
    # move on. Loopty checks that changing the order is legal. Reading
    # only old and writing each new cell once means no cell can see
    # another cell's result early. The guard clips incomplete tiles.
    return Schedule(cool).tile(cool.i, cool.j, 2, 4)
```

```text
                     columns 12  13  14  15
tile (3, 3)   row 6           ·   ·   ·   ·
              row 7           ·   ·   X   ·

row    7 = 2 × 3 + 1     tile row 3, offset 1
column 14 = 4 × 3 + 2    tile col 3, offset 2
```

The new loop order chooses a tile row, a tile column, then a row
and a column inside it. The original bounds and guard still apply
at partial tiles. Ask Loopty to report the coordinates of `X`.

```python
tiled = plan()
path = tiled.explain(point={"i": 7, "j": 14}, sizes={"h": 17, "w": 29})
print(path.steps[-1].coordinates)
run = tiled.compiled()
np.testing.assert_array_equal(tick(run, initial), first)
```

Compare `(7, 14)` with `(8, 14)` in the trace. Crossing a tile boundary
resets the inner row to zero.

<div id="trace"></div>

**Why the transformation is legal.** Every output has one writer.
Every read comes from the old field, which stays fixed for the tick.
Visiting a cell earlier therefore cannot change the values it reads.
Loopty checks the schedule change. The array comparison tests this
particular input. Updating in place would invalidate the argument.

## 5. Find the stopping time

A single kernel describes the spatial update. Keep the time loop in
Python because the next action depends on a value read after each
update. Test tick zero too, and set a finite limit so a caller can
distinguish reaching the target from exhausting the budget.

```python
def first_crossing(field, target, limit):
    for t in range(limit + 1):
        if field.max() <= target:
            return t, field
        if t < limit:
            field = tick(run, field)
    raise RuntimeError("target still exceeded at the tick limit")

when, final = first_crossing(initial, 12, 200)
print(when, round(float(final.max()), 2))
assert first_crossing(initial, 80, 200)[0] == 0
assert when == 36
np.testing.assert_allclose(final, reference(initial, when), rtol=1e-12, atol=1e-12)
assert reference(initial, when - 1).max() > 12
```

You should see `36 11.84`. Each weighted average lies between the
smallest and largest input in exact arithmetic. The zero rim and
nonnegative temperatures therefore make the peak nonincreasing.
Checking the two fields at ticks 35 and 36 brackets the first crossing.

| Tick | Peak above bath | Points above +12° |
| ---: | ---: | ---: |
| 0 | 80.00° | 9 |
| 5 | 55.23° | 21 |
| 20 | 20.12° | 21 |
| 35 | 12.15° | 1 |
| 36 | 11.84° | 0 |
| 40 | 10.73° | 0 |

The balanced pairs in `cool` matter here. A left-to-right sum can
increase the peak by one floating-point increment on a uniform patch.
[Finding the first threshold crossing](plate-study.md) gives the
rounding assumptions and shows how to locate the crossing with fewer
checks. To convert ticks to seconds you also need material parameters,
a physical model and calibrated grid spacing.

## 6. Split the same update across workers

The dashed line above falls between rows 8 and 9. The upper worker
needs row 9 to update row 8, and the lower worker needs row 8 to
update row 9. The borrowed row is called a *halo*. Both workers must
read it from the previous tick.

```text
old field       upper worker          lower worker

rows 0–7        owned
row 8           owned ──────────────► halo
row 9           halo  ◄────────────── owned
rows 10–16                            owned
```

Pass the original kernel to `advance`. It derives local computations
and transfers from the array reads. This is a separate execution path
from the tiled CPU call. Each `None` selects a local CPU worker, and
the cuts specify the half-open row intervals `[0, 9)` and `[9, 17)`.
Compare a five-tick interval before distributing the entire simulation.

```python
from loopty.stdlib.distributed import advance

split = advance(cool, initial, workers=(None, None), cuts=(0, 9, 17),
                steps=5, whole_rows=True)
np.testing.assert_allclose(split, reference(initial, 5), rtol=1e-12, atol=1e-12)
assert np.count_nonzero(split > 12) == 21
```

Each owned cell has the same five inputs as in the whole-grid update.
If the fields agree at one tick, exchanging the halos makes them agree
at the next. `whole_rows=True` includes the two unused rim values.
At 29 columns and eight bytes per value the payload is 232 bytes in
each direction per tick, excluding control messages and strip transfers.

**Try another partition.** Move the cut to row 7. Which two rows must
cross the boundary now? Check that the comparison still passes.
The upper worker now needs row 7 and the lower worker needs row 6.

## 7. Resume a simulation from measured temperatures

The downloaded `step_3.py` adds input validation, periodic checks and
restart files. Compare its default five-tick interval with the exact
stopping loop you wrote.

```sh
python step_3.py
python step_3.py --every 1 --threshold 12
```

At five-tick intervals the first successful check is at tick 40,
four ticks after the crossing. For a restart example, run these commands.


```sh
python step_3.py --example plate.csv
python step_3.py --input plate.csv --steps 20 --checkpoint plate.chk
python step_3.py --input plate.csv --steps 200 --checkpoint plate.chk --split --output final.csv
```

The first command creates a sample CSV. Replace its contents
with a rectangular grid of measurements, one row per line with commas
between values and no headings. Subtract the bath temperature first.
For a bath at 20°C, a reading of 65°C becomes 45. Keep the entire rim
at zero. Use at least three rows and three columns of nonnegative values.

The second command stops after 20 ticks. Each completed interval is
checked against a whole-grid NumPy calculation before replacing the
checkpoint. Restart with the same input and script. The third command
uses two local processes and resumes at tick 20. The limit of 200 includes
those first 20 ticks. The output CSV uses the same units as the input.
Check the final message to see whether the target was reached.

To run the second worker on a trusted SSH host, put the same file in
`~/loopty-worker` with a C compiler and a matching Python environment
at `~/loopty-worker/.venv/bin/python`. Replace `--split` with `--ssh lab`,
substituting the configured host alias for `lab`.

The program prints the payload bytes sent and received. On this small
grid, communication can dominate the cost of the updates. A longer
check interval reduces full-grid transfers and checkpoint writes. The
workers still exchange boundary rows every tick, and a failure can
require repeating a longer interval.
