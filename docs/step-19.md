# Step 19 · Transpose a detector tile

[All walkthroughs](showcases.md) · [Previous · Divide a satellite image](step-18.md) · [Next · Stream image strips](step-20.md)

A detector sends a square image one row at a time. The next instrument
wants columns. To keep reads and writes to device memory contiguous,
a group of workers can load the image into a small shared space, meet
at a barrier and fetch each other's readings.

Run `python step_19.py`. Add `--source` to inspect the generated OpenCL.
Both checks run without a GPU.

## Why would an unused column help?

Imagine a storage room with four counters. Counter 0 serves addresses
0, 4, 8, … while counter 1 serves 1, 5, 9, … and so on.
Each worker wants one reading from the **first column**.

```text
                      Counter numbers
              Packed                 With one gap
Row 0         0  1  2  3             0  1  2  3  ·
Row 1         0  1  2  3             1  2  3  0  ·
Row 2         0  1  2  3             2  3  0  1  ·
Row 3         0  1  2  3             3  0  1  2
              ↑                      ↑
         Everyone needs 0       Four different counters
```

A memory **bank** works like a counter. The gap changes where each row
starts. It does not change what the detector measures.

```python
from examples.steps.step_19 import plan, peak
from loopty.stdlib.physical import PitchedRows

for gap in (0, 1, 2):
    layout = PitchedRows(32, padding=gap)
    print(layout(1, 0), peak(layout))
    schedule = plan(layout)
```

The **pitch** is the distance between row starts in elements.
The file uses the same placement function for bank analysis, scratch
simulation and `Schedule.contract`. A coordinate pair `(row, col)`
and its original flat index `row * 32 + col` address the same slot
through `layout(row, col)` and `layout.flat(index)` respectively.

<div id="trace"></div>

Choose output 1. Worker 1 needs input 32, stored at scratch offset 33
with the gap. Loopty checks that the slot remains intact until the read,
then checks the local barrier when the loops are mapped to workers.

## Count requests at the busiest bank

Assume one transaction of 16 doubles, 32 banks, four bytes per word,
striped by word number. Each double occupies two words. The first bank
serving row `r` in column zero is `(2 * pitch * r) % 32`.

| Pitch | First banks for rows 0, 1, 2, 3 | Peak distinct words per bank |
| ---: | --- | ---: |
| 32 | 0, 0, 0, 0 | 16 |
| 33 | 0, 2, 4, 6 | 1 |
| 34 | 0, 4, 8, 12 | 2 |

`Banks.reads` treats identical word requests as one broadcast. Pass
`bank_of=` to describe another mapping. The counts describe this model.
Actual timing depends on how the device groups requests, what other work
is running and how many groups fit after adding padding. This one-tile
OpenCL example requires FP64, 1,024 work items per group along one axis
and enough local memory for the padded tile.
