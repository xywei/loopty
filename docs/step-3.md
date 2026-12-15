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

## Measure the effect of the checking interval

Run the same simulation twice with [Loopty and a C compiler](setup.md).

```sh
python step_3.py
python step_3.py --every 1 --threshold 12
```

| Tick | Peak above bath | Points above +12° |
| ---: | ---: | ---: |
| 0 | 80.00° | 9 |
| 5 | 55.23° | 21 |
| 20 | 20.12° | 21 |
| 35 | 12.15° | 1 |
| 40 | 10.73° | 0 |

The default check interval is five ticks. The program observes a peak
above the target at tick 35 and below it at tick 40. Checking every tick
locates the **first crossing at tick 36**. If the process needs the
crossing time itself, the default interval introduces a four-tick error
on this input. Converting ticks to seconds requires a physical model,
material parameters and a calibrated grid spacing.

## Resume a simulation from measured temperatures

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

## Update the temperature field

```text
              north × 1
                  |
west × 1 ─── center × 4 ─── east × 1
                  |
              south × 1
```

Divide the weighted sum by eight. Each position keeps half its previous
value and takes one eighth from each neighbor. This repeated pattern of
reads is called a **stencil**. The weights add to one and are nonnegative,
so the next peak cannot exceed the previous peak. Once the target holds
everywhere, the heat cannot cross back above it in this model.

The kernel evaluates this average in pairs to control rounding. It
averages north with south and east with west, combines those averages,
then averages the result with the center. A left-to-right sum can
increase the peak by one floating-point increment on a uniform patch.
[Finding the first threshold crossing](plate-study.md) explains the
rounding bound and compares two ways to recover the exact tick with
fewer checks.

The kernel reads one grid and writes a fresh grid with a zero rim.
The local schedule `Schedule(cool).tile(cool.i, cool.j, 2, 4)` visits
rectangles two rows high and four columns wide. For example, cell
`(7, 14)` lies in tile `(3, 3)` at offset `(1, 2)`, counting from zero.

<div id="trace"></div>

Reordering cells within a tick preserves the result because every
update reads the same old field. Updating the grid in place would
allow some cells to read neighbors that had already advanced.

## Exchange boundary rows between workers

In a split run each worker holds a horizontal strip for the duration of
a check interval. Each tick requires one row of old values from the
neighboring strip. This temporary extension of the local grid is called
a **halo**. The following example sets the dividing line explicitly
and compares five updates against a whole-grid calculation.

```python
import numpy as np
from examples.steps.step_3 import cool, reference, sample
from loopty.stdlib.distributed import advance

x = sample()
y = advance(cool, x, workers=(None, None), cuts=(0, 7, 17),
            steps=5, whole_rows=True)
np.testing.assert_allclose(y, reference(x, 5))
```

Rows 0 through 6 belong to the first worker. To update row 6, it
borrows row 7. The other worker borrows row 6. Loopty derives these
requests from the array reads and checks that the local guards select
the same output cells as the original grid. `whole_rows=True` allows
the transfer to include the two unused rim values. At 29 columns and
eight bytes per value that costs 232 bytes in each direction per tick,
plus control messages and the strip transfers at interval boundaries.

To run the second worker on a trusted SSH host, put the same file in
`~/loopty-worker` with a C compiler and a matching Python environment
at `~/loopty-worker/.venv/bin/python`. Replace `--split` with `--ssh lab`,
substituting the configured host alias for `lab`.

The program prints the payload bytes sent and received. On this small
grid, communication can dominate the cost of the updates. A longer
check interval reduces full-grid transfers and checkpoint writes. The
workers still exchange boundary rows every tick, and a failure can
require repeating a longer interval.
