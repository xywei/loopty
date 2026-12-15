# Can the last truck leave on time?

Four people have 90 minutes to pick the orders for the evening truck.
Wednesday has more books than Friday. Friday has more fragile items.
Which day needs help? Would preparing the oversize items in advance
save enough time to keep the same crew?

<div class="application" id="dispatch"></div>

The vertical line marks available labor. At the original settings, both
days need **nine more person-minutes**. Try bringing oversize handling
down from 120 to 108 seconds. There are 45 oversize items on each day.
Saving 12 seconds on each frees exactly 540 seconds, closing the gap.

That leaves no slack. The model assumes interchangeable workers and
perfectly divisible work. It gives a lower bound on staffing. A shared
forklift, walking time or a packing bottleneck can still delay the truck.

## Bring your own order history

Run the file with [Loopty and a C compiler](setup.md). Use the CSV from
the calculator or generate the initial data with the first command.

```bash
python step_50.py --example week.csv
python step_50.py --csv week.csv --minutes 90 --crew 4 --output shifts.csv
```

Each row after `seconds` is a group of orders with the same cutoff.
Add a column for each category with a distinct pick time. Use measured
whole seconds per item and nonnegative integer counts. The output lists
labor seconds, minimum crew and the shortfall for every wave.

```text
wave,books,fragile,oversize
seconds,18,54,120
Mon,400,100,25
Tue,500,70,22
Wed,600,110,45
Thu,380,125,18
Fri,540,130,45
```

## From a spreadsheet to two kernels

Each cell in Wednesday's row contributes a piece of the total.

```text
600 × 18       110 × 54       45 × 120
 10,800     +    5,940     +    5,400     = 22,140 labor seconds
  4 people × 90 minutes × 60 seconds      = 21,600 available
```

The first kernel multiplies a table of counts by a single row of
durations. The second sums each row. The same duration row serves every
wave. Try both schedules in a checkout.

```python
from examples.steps.step_50 import cpu, fused, load, sample, unpack
from loopty import Schedule

labels, x, w = unpack(sample())
print(cpu(Schedule(load))(x, w))
print(cpu(fused())(x, w))
```

The original stores every product before summing. The fused schedule
brings the two loops together, then substitutes the product where the
sum reads it. Loopty checks the dependencies and whether each read has
a valid producer. The resulting program can avoid a whole table of
intermediate writes and reads.

Follow the fragile-item column through a split into groups of four waves.
Friday occupies the first position of a new group. A guard prevents
processing three nonexistent waves after it.

<div id="trace"></div>

The file rejects inputs whose worst-case sum could exceed 2⁵². All products
and partial sums are then exact in double precision. This permits merging
partial rows in a different order. A separate integer matrix-vector
product checks every answer. With fractional times, choose a new numerical
contract before splitting a sum.

## Lose a worker and finish the shipment

Run `python step_50.py --interrupt`. The first three waves finish on two
processes. The program simulates a broken connection before the next
pair and runs just that pair on the local CPU. Completed rows stay in
coordinator memory. A coordinator crash would need [a disk checkpoint](step-39.md).

Use `--ssh lab` with a [prepared worker](step-33.md) that has this same
file. Each worker receives only its assigned columns and the matching
durations. The product table stays on that machine. Try `--ssh lab --interrupt`
to exercise the same recovery path after an actual remote call.

## When does renting a GPU help?

The five-row calculation belongs on a laptop. For capacity planning
you might replay many demand scenarios across hundreds of product groups.
The following command generates 32,769 waves with 128 categories.
The extra wave exercises partial blocks. Substitute the device key from
[device discovery](step-43.md), or omit `--device` to explore CPU options.

```bash
python step_50.py --simulate 32769 128 --tune --device opencl:0:0 --save market.json
python step_50.py --replay market.json --deadline-ms 6 --minimum-ms 1000
```

The simulated marketplace meters real attempts on hardware you provide.
A CPU experiment tries eliminating the product table. On OpenCL,
a persistent duration vector serves successive blocks of orders.
One slot must finish downloading before its next upload. Two or three
slots let the next block start earlier. The search tries a third slot
at the block size with the lowest median training time.

| Measured recipe | Warm median | Replay cost in nano-USD |
| --- | ---: | ---: |
| CPU, product table | 14.691 ms | 258 |
| CPU, fused | 4.706 ms | 83 |
| CPU, direct sum of products | 4.756 ms | 84 |
| GPU, 4,097 rows, one slot | 8.101 ms | 525 |
| GPU, 4,097 rows, two slots | 5.630 ms | 365 |
| GPU, 8,193 rows, one slot | 5.360 ms | 348 |
| GPU, 8,193 rows, two slots | 5.202 ms | 337 |
| GPU, 8,193 rows, three slots | 4.666 ms | 303 |

**Choose the fused CPU for this workload.** The GPU's 40 µs median
advantage is smaller than the variation across the seven validation
calls. Both options finished every warm validation call within six
milliseconds. Even the fastest GPU option costs over three times as
much at the [reference tariffs](step-49.md). A cold six-millisecond
deadline would exclude both. Setup including the first checked call
took 58 ms for the fused CPU and 224 ms for the three-slot GPU recipe.

The [recorded trials](application-runs.json) used one native thread,
a double-precision OpenCL GPU and driver 470.256.02. We warmed each
recipe, measured three training calls and validated seven calls on a
fresh copy in reversed wave order. These timings include transfers.
The simulation priced a CPU reservation at $0.063144/hour and a GPU
with host allowance at $0.233144/hour. Full exploration including
setup and checks inside all eight reservations cost a simulated
$0.000145611. One nano-USD is one billionth of a dollar.

Replay changes the deadline and billing minimum without repeating
the experiment. It shows the fastest alternative and any slower one
that lowers the bill. If no measured candidate fits, the program says
so. Past samples cannot guarantee the next call will finish on time.
