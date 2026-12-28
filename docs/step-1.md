# Step 1. Estimating warehouse staffing

Four people have 90 minutes to pick orders before a truck leaves. On
Wednesday the warehouse ships 60 more books than on Friday. On Friday
it ships 20 more fragile items. A fragile item takes three times as long
to handle as a book, so the two shifts need the same amount of labor.

The vertical line shows the crew's capacity. Reduce the handling time
for oversize items from 120 to 108 seconds to see which shifts would
benefit from preparing those items in advance.

<div class="application" id="dispatch"></div>

At the original rates, Wednesday and Friday each exceed capacity by
**nine person-minutes**. Both shifts include 45 oversize items. Saving
12 seconds per item releases exactly 540 seconds of labor, leaving no
margin for delays.

This calculation gives a lower bound on staffing. It assumes the crew
can divide the work evenly and each person can handle any item.
Walking time, access to a shared forklift and packing capacity can
all affect the actual departure time.

## 1. Set up the order table

Create `solver_1.py` after [installing Loopty and a C compiler](setup.md).
Append the Python blocks in order. Run `python solver_1.py` after each
check. The first version runs on a CPU. The downloadable `step_1.py`
adds file handling, worker recovery and timing options.

A *wave* is a group of orders with a common deadline. Store each wave
in a row of `x`. Keep the handling times in a separate vector `w` so
you can change a rate without editing the counts.

```python
from __future__ import annotations

import numpy as np
from lanky.prelude import Real
from loopty import Arr, Fin, Schedule, kernel, reduce_sum

labels = ["Mon", "Tue", "Wed", "Thu", "Fri"]
#             books  fragile  oversize
x = np.array([[400,    100,      25],
              [500,     70,      22],
              [600,    110,      45],
              [380,    125,      18],
              [540,    130,      45]], dtype=np.float64)
w = np.array([18, 54, 120], dtype=np.float64)
```

Work through Wednesday, row 2, before writing any loops. Each entry in
the middle row below has units of person-seconds.

```text
                  books      fragile     oversize
x[2, j] × w[j]   600 × 18    110 × 54    45 × 120
                     ↓           ↓          ↓
weighted[2, j]    10,800       5,940      5,400
                     └───────────┼──────────┘
total[2]                       22,140
capacity              4 × 90 × 60 = 21,600
```

We can check all five answers independently with NumPy's `@` operator.
Each output of this matrix-vector product is the sum of one row's
products. Use integer arithmetic here so our check is independent of
the floating-point arithmetic in the compiled program.

<!-- include: reference -->
```python
def reference(x, w):
    if x.ndim != 2 or w.shape != (x.shape[1],) or not x.size:
        raise ValueError("expected one duration per column and at least one wave")
    if (
        any(
            not np.isfinite(a).all()
            or a.min() < 0
            or (a != np.floor(a)).any()
            or a.max() > 2**52
            for a in (x, w)
        )
        or int(x.max()) * int(w.max()) * len(w) > 2**52
    ):
        raise ValueError("expected small nonnegative integer counts and seconds")
    return x.astype(np.int64) @ w.astype(np.int64)
```

```python
expected = reference(x, w)
assert expected[2] == expected[4] == 22140
```

The guard in `reference` is part of the argument for exactness. Counts
and durations are nonnegative integers, and even a row filled with the
largest count and duration has a total of at most 2⁵². Every product
and partial sum therefore fits exactly in double precision. This will
matter when we divide a row between workers.

## 2. Write a kernel for one cell

A **kernel** specifies the work at each point of an array. Start with
the middle row of the diagram. Give the output the same shape as `x`
and compute one product per cell.

<!-- include: multiply -->
```python
@kernel
def multiply(
    x: Arr[Fin[n], Fin[m], Real],
    w: Arr[Fin[m], Real],
    weighted: Arr[Fin[n], Fin[m], Real],
):
    for i, j in weighted.dom:
        weighted[i, j] = x[i, j] * w[j]
```

Read the type `Arr[Fin[n], Fin[m], Real]` from left to right. It describes
an array with `n` rows, `m` columns and real entries. `Fin[m]` ranges
from 0 through `m - 1`. Reusing `m` for `w` requires one duration per
column. The first import in the file defers evaluation of annotations
so Loopty can read `n` and `m` as symbolic sizes.

`@kernel` makes the loop available to Loopty. `weighted.dom` gives
the valid pairs of indices. At position `(2, 1)` the expression reads
110 fragile items and 54 seconds per item. Run that kernel on its own
to check the entire Wednesday row.

```python
products = np.full_like(x, np.nan)
make_products = Schedule(multiply).compiled()
make_products(x=x, w=w, weighted=products)
np.testing.assert_array_equal(products[2], [10800, 5940, 5400])
```

`Schedule(multiply)` starts with the loop order in the definition.
`compiled()` builds a callable that writes into the supplied output.
Starting the array with NaNs makes an unwritten cell visible.

## 3. Sum a row and connect the two kernels

The output now has one index `r`. For each `r`, `weighted.dom[r]`
supplies the column indices `q` in that row. `reduce_sum` combines all
their values into a single number. This many-to-one operation is a
**reduction**.

<!-- include: row_sum -->
```python
@kernel
def row_sum(weighted: Arr[Fin[n], Fin[m], Real], total: Arr[Fin[n], Real]):
    for r in total.dom:
        total[r] = reduce_sum(weighted[r, q] for q in weighted.dom[r])
```

Connect the kernels with a composite `@kernel`. Name the intermediate table
`weighted` inside the program so Loopty can track its writers and
readers. Only the order counts, durations and final totals cross the
program boundary.

<!-- include: load -->
```python
@kernel
def load(x, w, total):
    weighted = Arr.zeros_like(x)
    multiply(x, w, weighted)
    row_sum(weighted, total)
```

```text
x [5 × 3] ─┐
           ├─ multiply ─▶ weighted [5 × 3] ─▶ row_sum ─▶ total [5]
w [3] ─────┘
```

Wrap compilation and output allocation in a small function. The outer
function compiles once. The returned `run` function allocates a fresh
result on each call so an earlier result remains available for comparison.

<!-- include: cpu -->
```python
def cpu(schedule):
    compiled = schedule.compiled()

    def run(x, w):
        result = np.empty(len(x))
        compiled(x=x, w=w, total=result)
        return result

    return run
```

```python
base = Schedule(load)
original = cpu(base)
np.testing.assert_array_equal(original(x, w), expected)
```

At this point the solver works. The next two edits change the amount
of storage and the order of work while keeping the same input and
output types.

## 4. Remove the table of products

Each Wednesday product is used exactly once, in Wednesday's total.
We can therefore move the sum for that row immediately after the
products for the row. This edit is **loop fusion**. The two loops
have different names, `i` and `r`. Qualify each by its call in `load`
to tell Loopty which two loops to join.

```python
by_row = base.fuse(load.multiply.i, load.row_sum.r)
np.testing.assert_array_equal(cpu(by_row)(x, w), expected)
```

Fusion changes the order. To eliminate the intermediate, **substitute**
the defining expression `x[i, j] * w[j]` at each read of `weighted`.

```python
inline = by_row.substitute(load.weighted)
solve = cpu(inline)
total = solve(x, w)
np.testing.assert_array_equal(total, expected)
print(*inline.history, sep="\n")
```

Compare the schedules after five row actions. In the original order,
all 15 products are waiting for a reader. In the fused order, Monday
and Tuesday already have totals and only Wednesday's three products
remain to be read. Substitution combines each multiplication with
its sum, so one action finishes an entire row.

<div class="application" id="row-order"></div>

The diagram counts values that still have a reader. A compiler can
reserve space for a whole array even when few entries are still needed.

The fusion check considers dependencies between iterations. Substitution
also needs a definition for every read and unchanged inputs between the
definition and the read. Those conditions hold because `multiply` writes
each cell once and neither kernel changes `x` or `w`. A second consumer
could make substitution more expensive by repeating the multiplication.

The download uses `fuse_producer` from `loopty.stdlib.transforms` to
apply these same two edits. At 32,769 waves and 128 categories, eliminating
the table removes 32,769 × 128 × 8 bytes of temporary storage, just over
32 MiB. This is the main difference between the first two timing rows below.

## 5. Convert labor into a staffing decision

For each wave divide the total by the time available per person and
round up. With positive integers, `(n + d - 1) // d` computes that ceiling.
The shortfall measures the additional work the current crew cannot cover.

<!-- include: staffing -->
```python
def staffing(labels, total, crew, minutes):
    # Divide total labor by the time available per worker and round up.
    # Workstation limits and indivisible jobs can raise this lower bound.
    if crew < 1 or minutes < 1:
        raise ValueError("crew and minutes must be positive")
    yield ["wave", "labor_seconds", "minimum_people", "shortfall_seconds"]
    for label, seconds in zip(labels, total, strict=True):
        n = int(seconds)
        yield [
            label,
            n,
            (n + minutes * 60 - 1) // (minutes * 60),
            max(0, n - crew * minutes * 60),
        ]
```

```python
report = list(staffing(labels, total, crew=4, minutes=90))
for row in report:
    print(*row, sep=",")
assert report[3] == ["Wed", 22140, 5, 540]
```

The header occupies row zero of the report, so Wednesday appears at
index 3. Try the alternative handling time from the chart. Reuse the
compiled solver with a new vector and check the result again.

```python
faster = w.copy()
faster[2] = 108
revised = solve(x, faster)
np.testing.assert_array_equal(revised, reference(x, faster))
assert revised.max() == 4 * 90 * 60
```

For a different warehouse, add one column to `x` and one duration to
`w` for each new category. For fractional durations, choose a smaller
integer unit such as milliseconds, adjust the time budget to the same
unit and recheck the bound in `reference`.

## 6. Trace a partial group of rows

How does the kernel handle five rows if we group them in fours? Start
from `multiply` alone so the effect of the edit is visible. `split`
replaces row `i` with a group number and a position within that group.

```python
grouped = Schedule(multiply).split(multiply.i, 4)
other = np.full_like(x, np.nan)
grouped.compiled()(x=x, w=w, weighted=other)
np.testing.assert_array_equal(other, products)
```

Follow column 1, the fragile items, in the diagram. Friday's row 4
becomes group 1, position 0 because `4 = 4 × 1 + 0`. The condition
`4 × group + position < 5` skips the three unused positions.

<div id="trace"></div>

## 7. Divide a wave between workers

Splitting rows leaves sums intact. Splitting columns changes which
terms we add first. For Wednesday the books and fragile items together
require 16,740 seconds. The oversize items add another 5,400 seconds.
Each worker can return just its partial total.

```text
                   columns 0 and 1      column 2
rows 0–2           worker A             worker B
Wednesday          10,800 + 5,940       5,400
                         └────────┬───────┘
coordinator                    22,140
rows 3–4           worker A             worker B
```

Use `TileProgram` to connect the same kernels by their shared array
name `weighted`. A tile contains up to three waves and two categories.
The duration vector follows the column range. `None` assigns a tile to
a local worker, so the example needs no network setup.

```python
from loopty.stdlib.partitions import TileProgram

task = TileProgram(multiply, row_sum)
partial = task.run(
    x=x, w=w, block=(3, 2), workers=(None, None), reassociate=True
)
np.testing.assert_array_equal(partial, expected)
```

`reassociate=True` gives explicit permission to regroup the sum. The
integer bound from section 1 justifies it here. With arbitrary real
measurements, rounding can make the answer depend on the grouping.

## 8. Read orders from a file and recover after a disconnect

Use the downloaded `step_1.py` for the following commands. The first
CSV row names the columns, the second gives the durations, and each
remaining row contains a label and counts. Substitute the chart's
`dispatch.csv` for `week.csv` to use your own slider settings.

```sh
python step_1.py --example week.csv
python step_1.py --csv week.csv --minutes 90 --crew 4 --output shifts.csv
```

Run `python step_1.py --interrupt` to simulate a worker disconnect.
Two local processes complete the first three waves. The coordinator
retains those results and evaluates the last two waves locally after
the simulated failure. This recovery depends on the coordinator staying
alive. [Step 3](step-3.md) shows how to save progress to disk.

To run the second process on a trusted SSH host, put the same file in
`~/loopty-worker` there. The worker needs a C compiler and a matching
environment at `~/loopty-worker/.venv/bin/python`. Replace `lab` with
your SSH alias and run `python step_1.py --ssh lab --interrupt`.

## 9. Compare execution time and cost

For a week of orders, the CPU calculation is sufficient. Replaying
many demand scenarios changes the size of the problem. The following
comparison uses 32,769 waves and 128 product categories. The extra row
tests how each schedule handles a partial block.

Omit `--device` for a CPU-only run. With PyOpenCL and a double-precision
device, use the key returned by `discover(opencl=True)` from
`loopty.stdlib.devices`. The commands run on existing hardware and
simulate rental charges.

```bash
python step_1.py --simulate 32769 128 --tune --device opencl:0:0 --save market.json
python step_1.py --replay market.json --deadline-ms 6
python step_1.py --replay market.json --deadline-ms 6 --minimum-ms 1000
```

To see how the GPU schedule assigns work, append the final Python
blocks to `solver_1.py`. The direct form below is the same expression
we obtained by substitution. The kernel now has a single row loop.

<!-- include: dot -->
```python
@kernel
def dot(x: Arr[Fin[n], Fin[m], Real], w: Arr[Fin[m], Real], total: Arr[Fin[n], Real]):
    for i in total.dom:
        total[i] = reduce_sum(x[i, j] * w[j] for j in x.dom[i])
```

```python
np.testing.assert_array_equal(cpu(Schedule(dot))(x, w), expected)
i = dot.i
groups = Schedule(dot, target="opencl").split(i, 64)
device_plan = groups.on_groups(i.outer).on_items(i.inner)
```

Here `i.outer` identifies a group of 64 rows and `i.inner` identifies
one work item in that group. Each item sums an entire row. Constructing
the schedule requires no GPU. The download's `accelerator` function
uses this plan with an OpenCL queue. The duration vector stays
on the device while blocks of orders pass through reusable buffers.
Each *slot* holds one block's inputs and outputs until the download
finishes. Additional slots allow a later upload to overlap earlier work.
The program tests a third slot at the block size with the lowest median
training time.

| Schedule | Warm median | Simulated cost per call in nano-USD |
| --- | ---: | ---: |
| CPU, product table | 14.691 ms | 258 |
| CPU, fused | 4.706 ms | 83 |
| CPU, direct sum of products | 4.756 ms | 84 |
| GPU, 4,097 rows, one slot | 8.101 ms | 525 |
| GPU, 4,097 rows, two slots | 5.630 ms | 365 |
| GPU, 8,193 rows, one slot | 5.360 ms | 348 |
| GPU, 8,193 rows, two slots | 5.202 ms | 337 |
| GPU, 8,193 rows, three slots | 4.666 ms | 303 |

The **fused CPU schedule** had the lowest simulated cost among schedules
that finished all seven warm validation calls within 6 ms. The fastest
GPU schedule was 40 µs faster at the median, less than the observed
variation across calls. Setup including the first checked call took
58 ms for the fused CPU and 224 ms for the three-slot GPU. Neither met
a 6 ms deadline from a cold start.

The [recorded trials](application-runs.json) used one native CPU thread
and a double-precision OpenCL GPU with driver 470.256.02. Each schedule
ran three training calls followed by seven validation calls on a fresh
copy of the input in reverse wave order. The timings include transfers.

The table prices each median call with no billing minimum. The assumed
hourly rates were $0.063144 for the CPU and $0.233144 for the GPU
including its host. One nano-USD is one billionth of a dollar.
All eight trials together, including setup and checks, cost a simulated
$0.000145611.

The final command applies a one-second billing minimum to the same
timings. Replay discards schedules that missed the deadline on any
validation call, then lists the fastest option and each slower option
that reduces cost. This filter describes the measured calls. Future
calls may take longer.
