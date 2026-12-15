# Cool a hot plate

A heater switches off, leaving a hot patch in the middle of a plate.
The rim sits in a cold bath. How many ticks must pass before **every
point is within 12 degrees of the bath**?

Drag the time slider. White dots mark points above your target.
The dashed line divides the plate between two workers. Watch what happens
on both sides when the heat starts to spread.

<div id="plate"></div>

The hottest point cools from 80 to 55.23 degrees above the bath in
five ticks. Yet the number of points above the target **rises from
9 to 21**. Heat has reached new places. Monitoring the hottest point
alone misses that change in the affected area.

## Run the model

Download the Python file on this page. With Loopty, Lanky, NumPy and
a C compiler installed, run these commands from its directory.

```sh
python step_52.py
python step_52.py --every 1 --threshold 12
```

| Tick | Peak above bath | Points above +12° |
| ---: | ---: | ---: |
| 0 | 80.00° | 9 |
| 5 | 55.23° | 21 |
| 20 | 20.12° | 21 |
| 35 | 12.15° | 1 |
| 40 | 10.73° | 0 |

By default the program checks every five ticks and reports success at
40. Checking every tick finds the first crossing at **36**, as in the
interactive model. Pick a smaller interval for finer time resolution.
A tick is one update of this idealized grid. Converting it to seconds
requires physical parameters and a calibrated grid spacing.

## Turn measurements into an input

```sh
python step_52.py --example plate.csv
python step_52.py --input plate.csv --steps 20 --checkpoint plate.chk
python step_52.py --input plate.csv --steps 200 --checkpoint plate.chk --split --output final.csv
```

The first command creates a sample spreadsheet. Replace the numbers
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

## Follow one point through the calculation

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

The Python kernel reads one grid and writes a fresh one with a zero rim.
The local schedule visits rectangles two rows high and four columns wide.
Step through the coordinates to see how a row and column become a tile
number and a position inside it.

<div id="trace"></div>

Reordering cells within a tick is safe because no update reads the
grid being written. Overwriting the old grid as you go would let some
neighbors see the new values too soon.

## Can we skip checks without missing the crossing?

The [first-passage study](plate-study.md) compares replay with retaining one integer per strip. It also explains why the kernel computes the weighted average as a tree of pair averages. With a left-to-right sum, a uniform hot patch can warm by one floating-point increment.

## Move the dividing line

The split run keeps strips on the workers for each interval. Each side
needs one old row from its neighbor every tick. That borrowed border is
called a **halo**. Try a different cut from the repository checkout.

```python
import numpy as np
from examples.steps.step_52 import cool, reference, sample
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

To use a trusted machine with the same script and dependencies installed,
replace `--split` with `--ssh lab`, using your configured SSH host.
The default example is tiny enough that communication can dominate.
The program prints payload byte counts. Larger check intervals reduce
full-grid transfers but increase the amount of work to repeat if a worker
disconnects.
