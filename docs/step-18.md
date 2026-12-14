# Step 18 · Divide a satellite image

[All walkthroughs](showcases.md) · [Previous · Find image edges](step-17.md) · [Next · Transpose a detector tile](step-19.md)

Suppose an imaging satellite sends a million scan lines, each a million
pixels across. The sensor leaves faint horizontal bands. To smooth them
out, give each pixel half its original brightness and a quarter each
from the pixels immediately above and below. Keep the outer two rows.

A trillion double-precision values take 8 TB. How much data needs to
cross the network when three workers already hold different rows?

[Download the program](../examples/steps/step_18.py) and run
`python step_18.py` with Loopty, Lanky, NumPy and a C compiler. It plans
the large image without allocating it, then simulates the transfers and
executes the filter on an 11 × 7 image.

## Find the boundary rows

Suppose one worker is faster. Give it half the rows, the next worker
three tenths and the third worker the remaining fifth. Each starts
with the original rows for its own part of the output.

```text
                 owns                  also needs
a             0 … 499,999              500,000
b       500,000 … 799,999              499,999 and 800,000
c       800,000 … 999,999              799,999
```

Each boundary requires one row in each direction. Four million pixels
move in total, or **32 MB of payload**. This calculation excludes the
initial distribution, transport overhead and any final collection.
The split illustrates a choice you can change. It carries no claim that
these are the best proportions for your network.

## How can the plan fit on a laptop?

Describe a row by its number. For an interior row `i`, all the inputs
have row number `r` between `i-1` and `i+1` and column number `c`
between zero and the image width minus one. A few inequalities describe
the entire region, even before you know the height and width.

```python
from examples.steps.step_18 import blur, plan
from loopty.stdlib.placement import regions

effects = regions(plan(), at=(blur.row,))
print(effects.reads["photo"])
print(effects.writes["clean"])
```

These maps use the integer set library (isl). The map on the first
line of output relates each scheduled row to its input pixels.
The second map relates that same row to its output pixels.
The program groups columns in fours. Follow column 6 through the last
short group in the small image. Its input rows stay the same.

<div id="trace"></div>

## Set the boundaries

Run this snippet after the one above in a checkout.

```python
from loopty.instructions import Group
from loopty.stdlib.placement import strips

jobs = strips(
    plan(), at=blur.row,
    group=Group("scanners", ("a", "b", "c")),
    cuts=(0, 500_000, 800_000, 1_000_000),
    sizes={"h": 1_000_000, "w": 1_000_000},
    owners={blur.photo: 0},
)
for job in jobs.work:
    for move in job.copies:
        print(move.source.name, "to", job.worker.name, move.count)
```

Each consecutive pair of cuts gives a starting row and a stopping row,
excluding the stop. Repeating a cut lets a worker sit out.
`owners={blur.photo: 0}` applies those cuts to the first dimension of
the original photo. Omit it if all workers already hold the full image.

The planner intersects the rows each worker needs with each peer's
input region. It checks coverage and disjoint output regions. The
example translates the indices to a local buffer and compares the
compiled result to NumPy. Translation works here because the rule uses
only relative row offsets. An adapter for a different kernel must
check its own indexing.

## Limits

Use distinct arrays, immutable inputs, exact affine accesses and one
scheduled axis for the cuts. The plan gives logical cell sets. The
execution adapter decides how to pack, send and synchronize them.
Planning compares pairs of workers, so the worker count matters even
when the image fits in a few inequalities. See [Step 07](step-07.md)
for explicit scratch slots and an MPI execution adapter.
