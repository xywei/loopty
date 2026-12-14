# Step 15 · Calibrate sensor readings

[All walkthroughs](showcases.md) · [Previous · Price breakdown](step-14.md) · [Next · Record a heat pulse](step-16.md)

Three sensors report integer counts. Each sensor has its own gain and
offset for turning a count into volts. Can we check two implementations
against the same NumPy formula?

[Download the complete example](../examples/steps/step_15.py) and run
`python step_15.py` with Loopty, Lanky, NumPy and a C compiler.
The optional array tracer is only needed for `--trace`.

## Start with an array formula

Each row of `raw` holds the simultaneous readings. NumPy applies the
same gain and bias vectors to every row. This is **broadcasting**.

```python
from examples.steps.step_15 import readings, volts
import numpy as np

data = readings()
expected = volts(np, **data)  # raw * gain + bias
print(expected[1, 1])  # 1.9921875 volts
```

Follow the second sensor in the second row. At that instant the sensor
gave 1,024 counts. Its gain is 2/1,024 volts per count and its offset
is −8/1,024 volts.

```text
     raw         gain               bias
    1,024   ×   2/1,024      +    (−8/1,024)    =    1.9921875
```

## Choose a target operation

The typed kernel names the two indices explicitly. Time `i` selects a
row. Sensor `j` selects a column, the gain and the offset. The body
is one assignment.

```text
result[i,j] = raw[i,j] * gain[j] + bias[j]
```

A fused multiply-add computes the whole expression with one final
rounding. In the program, `@library(c="fma", within=1e-14)` gives
the C symbol, the Python reference formula and a tolerance. Run these
snippets together in a checkout.

```python
from examples.steps.step_15 import calibrate, fused
from loopty import Schedule
from loopty.executor import emit_code

k = calibrate
plan = Schedule(k).implement(
    k.result, using=fused, inputs=(k.raw, k.gain, k.bias)
)
print(emit_code(plan))
for fact in plan.facts():
    print(fact.kind, fact.status.value)
```

Now group the times in pairs. The original row number is twice the
pair number plus the position within that pair. Row two starts a
second pair by itself. Inspect it in the diagram. The selected
implementation stays the same through the split.

<div id="trace"></div>

```python
run = plan.split(k.i, 2).compiled()
actual = np.empty_like(expected)
run(**data, result=actual)
np.testing.assert_array_equal(actual, expected)
```

## What was checked?

- **Formula match, decided.** Loopty substitutes the three indexed
  reads into the scalar reference and checks that the resulting
  expression matches the assignment.
- **Library behavior, assumed.** The claimed allowance for the C
  symbol is `1e-14 * (abs(reference) + 1)`. Loopty records this
  assumption separately. A C library call may use a hardware
  instruction or a software implementation.
- **Agreement on these inputs, tested.** For this calibration, each
  intermediate is an integer divided by 1,024. The largest numerator
  magnitude is bounded by `4095 * 3 + 8`, well within the 53 bits
  available in a binary double. Every intermediate is exactly
  representable. With arbitrary gains or large opposite signs the
  two rounding orders can disagree.

## Optional route from NumPy to generated kernels

The same `volts` function can also run on symbolic arrays. To try
this path, install the Pytato version in the [array tracing guide](array-expressions.md)
and run the downloaded file.

```sh
python step_15.py --trace
```

The program prints the generated Python, loads it from a temporary
directory, compiles it and compares its result to NumPy. The temporary
file disappears afterward. Use `--source` to inspect the explicit FMA
schedule's generated C instead.

```text
Array trace       raw, gain → multiply → temporary → add bias → result
Typed schedule    raw, gain, bias → fused multiply-add        → result
```

The traced program specializes the shapes to the supplied arrays.
Its two assignments expose the intermediate result. The FMA example
uses a separate typed kernel with one assignment so that
[implementation selection](implementation.md) sees the whole expression.
The optional tracer does not automatically fuse the assignments.
