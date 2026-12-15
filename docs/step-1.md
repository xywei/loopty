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

## Calculate a staffing report

A *wave* is a group of orders with a common deadline. In the input
CSV, each column after `wave` represents an item category. The
`seconds` row gives the handling time per item. Each subsequent row
gives the counts for one wave. Use nonnegative integers for both.

```text
wave,books,fragile,oversize
seconds,18,54,120
Mon,400,100,25
Tue,500,70,22
Wed,600,110,45
Thu,380,125,18
Fri,540,130,45
```

With [Loopty and a C compiler](setup.md) installed, generate the sample
and write a report. To use the settings from the chart, substitute the
downloaded `dispatch.csv` for `week.csv` in the second command.

```bash
python step_1.py --example week.csv
python step_1.py --csv week.csv --minutes 90 --crew 4 --output shifts.csv
```

The report gives total labor in seconds, minimum crew size and the
shortfall in seconds for each wave. Wednesday's row is `Wed,22140,5,540`.
The minimum crew size rounds up because each person can contribute at
most 5,400 seconds.

```text
600 × 18       110 × 54       45 × 120
 10,800     +    5,940     +    5,400     = 22,140 labor seconds
  4 people × 90 minutes × 60 seconds      = 21,600 available
```

## Eliminate the intermediate table

The program `load` expresses the calculation as two kernels.
`multiply` computes the labor for each category in each wave.
`row_sum` adds the entries across each row. In the original schedule,
the first kernel writes a table as large as the input and the second
reads every entry once.

Since only the row total is needed, both kernels can work on the same
row together. The `fused` schedule makes two changes. It combines the
row loops, then substitutes each product directly into the sum. Loopty
checks the dependencies between loops and verifies that each read has
a corresponding write. Compare the two schedules from a checkout.

```python
from examples.steps.step_1 import cpu, fused, load, sample, unpack
from loopty import Schedule

labels, x, w = unpack(sample())
print(cpu(Schedule(load))(x, w))
print(cpu(fused())(x, w))
```

A separate scheduling decision is how to group waves for processing.
The trace below groups four rows at a time in `multiply`. Follow the
fragile-item column to Friday. Row 4 starts a second group. A condition
on the row index skips the three unused positions in that group.

<div id="trace"></div>

## Divide a wave between workers

Each worker receives a subset of the columns and the corresponding
durations. It computes a partial total for each wave and returns just
those totals. The coordinator adds the partial totals, which can change
the order of addition.

For this input format the order is immaterial. The program checks that
`max(count) × max(duration) × number of categories ≤ 2⁵²`. Each product
and partial sum is a nonnegative integer within that bound, so double
precision represents it exactly. An independent integer matrix-vector
product checks every answer. For fractional durations, choose a smaller
unit such as milliseconds and recheck the bound.

Run `python step_1.py --interrupt` to simulate a worker disconnect.
Two local processes complete the first three waves. The coordinator
retains those results and evaluates the last two waves locally after
the simulated failure. This recovery depends on the coordinator staying
alive. [Step 3](step-3.md) shows how to save progress to disk.

To run the second process on a trusted SSH host, put the same file in
`~/loopty-worker` there. The worker needs a C compiler and a matching
environment at `~/loopty-worker/.venv/bin/python`. Replace `lab` with
your SSH alias and run `python step_1.py --ssh lab --interrupt`.

## Compare execution time and cost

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

On the GPU, one work item sums an entire row. The duration vector stays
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
