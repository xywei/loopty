# Step 10 · Propagate a signal on a graph

[All walkthroughs](showcases.md) · [Previous · Heat diffusion](step-09.md) · [Next · Reuse](step-11.md)

Imagine four stations receiving measurements from their neighbors.
Each station mixes the signals it receives and sends the new value
on the next tick. One station receives nothing. How can we process
the network without reserving space for every possible connection?

[Download the program](../examples/steps/step_10.py) and run
`python step_10.py` with Loopty, Lanky and NumPy. Add `--compiled` to
also run the generated C implementation with a C compiler.

## Follow two ticks

Station 1 receives one quarter of station 0's value and three quarters
of station 2's value. At the first tick that gives
`0.25 × 4 + 0.75 × 12 = 10`. At the next tick it receives new readings,
so the same rule gives `0.25 × 8 + 0.75 × 0 = 2`.

| Station | Incoming contributions | Initially | Tick 1 | Tick 2 |
| ---: | --- | ---: | ---: | ---: |
| 0 | All of 1 | 4 | 8 | 10 |
| 1 | ¼ of 0 and ¾ of 2 | 8 | 10 | 2 |
| 2 | None | 12 | 0 | 0 |
| 3 | All of 1 | 16 | 8 | 10 |

The computation is a sparse matrix-vector product. If the matrix of
weights is `A` and the initial signal is `x`, the answer after two ticks
is `A (A x)`. The file includes a small dense reference to check both
ticks. The sparse kernel visits just the four stored connections.

## Read the types as a data description

A row lists the edges coming into one station. Different lengths make
this a *ragged array*. The kernel in the download uses three kinds of
`Fin`, each describing a finite set of valid indices.

| Expression | Meaning |
| --- | --- |
| `Fin[n]` | Station numbers from 0 through n − 1 |
| `Fin[count]` as a second axis | In row i, entries from 0 through count[i] − 1 |
| `Fin[n]` as the element type of `source` | Every stored value is a valid station number |

The kernel reads `x[source[i, j]]`. The type of `source` proves the
inner number fits the array `x`, provided the input satisfies its
contract. This is useful when the actual connections are unknown
until the program runs. Try changing the first source to 4. The call
will reject a fifth station in a four-station network.

## Store only the edges that exist

Lay the lists end to end. The starts of the rows are running totals
of the preceding lengths. Computing all those totals is called a
**prefix scan**.

```text
Station              0          1           2       3
Incoming count       1          2           0       1
Source IDs          [1]       [0, 2]       []      [1]
Weights             [1]     [.25, .75]     []      [1]

Position             0      1      2       3
Flat source IDs      1      0      2       1

Row starts           0      1      3       3      4
                                   └───────┘      ↑
                                   empty row     end
```

At row `i`, the scan adds `count[i]` to `offsets[i]` to obtain
`offsets[i+1]`. Starting at zero, induction gives the sum of all earlier
counts. Counts are nonnegative, so row starts never decrease. Equal
consecutive starts mean an empty row. In the compiled call two
`Rows` objects share the scan's offsets, one for IDs and one for weights.
This is compressed sparse row storage, also called CSR.

## Which work can move?

Select `y` at row 3, then step back. The scheduled loop visits pairs
of stations. Row 3 is in pair 1 at position 1. Every station writes
one separate output and reads the old signal, so grouping the rows
leaves every weighted sum unchanged.

<div id="trace"></div>

Select `offsets` to see the scan instead. Here the previous row writes
the very number that the next row needs. In a [checkout](setup.md), try
placing those iterations in independent vector lanes.

```python
from examples.steps.step_10 import blocked, evidence, scan
from loopty import Schedule
from loopty.schedule import IllegalCast

print(blocked().history)
for fact in evidence():
    print(fact.decided_by, fact.statement)
try:
    Schedule(scan).simd(scan.i)
except IllegalCast as error:
    print(error)
```

Loopty reports two consecutive iterations and the shared offset.
A parallel scan would need a different algorithm. The program also
prints the type evidence for the indirect read and the checked
postcondition for the scan.

The `@program` named `twice` makes a temporary vector for the first
tick. Updating `x` in place would let a station see a mixture of old
and new values. The temporary keeps both time levels distinct. See
[program composition](composing.md) for more on the dependencies
between calls.
