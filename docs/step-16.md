# Step 16 · Record a heat pulse

[All walkthroughs](showcases.md) · [Previous · Calibrate sensors](step-15.md) · [Next · Find image edges](step-17.md)

The pulse in [Step 09](step-09.md) moved through a rod. This time
keep every snapshot so a plotting tool can show how each sensor cooled.
Run `python step_16.py` with a C compiler. The first line says a proposed
schedule is illegal. That is the first check working.

## Find the missing value

Imagine working through two updates at a time, in blocks four sensors wide.
For each interior sensor keep half its temperature and take a quarter
from each neighbor. To update sensor 3 a second time, we need all three
of the highlighted inputs, including sensor 4 across the block boundary.

```text
sensor           0 1 2 3 | 4 5 6 7 | 8
after one step       * * | *       |
                      \|/          |
after two steps        ? |         |
```

Finishing the left rectangle first would use sensor 4 too early.
The checker prints the two updates that conflict.

```python
from examples.steps.step_16 import unsafe, wave

print(unsafe())
print(wave().history)
```

## Change coordinates

Shift each update row right by its time index `t`. This is called a
skew. Choose `t=1, i=3` and `t=0, i=4` in turn. Both now have
horizontal coordinate `i+t=4`. The earlier update runs first.

<div id="trace"></div>

Why does this work everywhere? Each edge from a producer to a consumer
advances time by one and moves left one, stays put or moves right one.
In the shifted diagram the horizontal change is therefore 0, 1 or 2.
Neither coordinate goes backwards. Processing rectangular blocks in
increasing order preserves every dependency.

## Choose the file order separately

The shift only changed the visit order. The plotting tool wants eight
consecutive readings per sensor. `@layout` defines slot `8*i + t`,
so the center sensor occupies slots 32 through 39. Dividing the slot
by eight recovers the sensor number and the remainder recovers time.
The file checks that every slot is used exactly once and that the
opposite nesting gives a different layout. Finally it packs the
snapshots and compares the whole buffer with a NumPy transpose.
