# Step 12 · Decode two kinds of packets

[All walkthroughs](showcases.md) · [Previous · Camera](step-11.md) · [Next · Average measurements](step-13.md)

A logger delivers eight temperature readings in reverse order and four
pressure readings in forward order. The decoder reverses the first row
and scales the two streams by 0.5 and 0.1 respectively. Run
`python step_12.py` to check the formulas and inspect the generated
OpenCL plan. Add `--source` to see the code. Neither requires a GPU.

## Divide the team

```python
from examples.steps.step_12 import mixed, implementation

schedule = mixed()
print(implementation())
```

The two calls in `decode` have independent outputs. `beside` assigns
groups of workers to them in the repeating pattern below. `share=(2, 3)`
controls that pattern. `on_items` gives individual workers the columns
within a row. Workers with no column to process skip the write.

```text
group       0     1     2     3     4     5     6
packet      T0    T1    P0    P1    P2    T2    T3
```

Follow column 3 as the temperature row changes from 1 to 2. Notice the
jump over three groups assigned to pressure.

<div id="trace"></div>

## Why does the second barrier disappear?

Now suppose the device must read temperatures forward. In `exchange`
workers first copy a row into shared storage. Each needs another
worker's value, so everyone must finish writing before anyone reads.
That meeting point is a barrier.

When the group loops over rows, it also has to finish reading before
someone overwrites the row. Giving every row its own group removes
that reuse hazard. The program checks for two barriers in the first
loop body and one in the second. These counts describe generated code.
Time both versions on the intended device before choosing between them.
