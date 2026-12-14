# Step 23 · Measure a thin pipe wall

[All walkthroughs](showcases.md) · [Previous · Simulate light absorption](step-22.md) · [Next · Replay a filter schedule](step-24.md)

How much of a pipe's cross section is metal? Subtract the area of
the hole from the area of the outer disk. Divide by π for now, so
the calculation depends only on the radii.

```text
outer radius x  ├────────────────────────┤
inner radius y  ├───────────────────────┤
                                        ↑
                              wall thickness x − y

area / π = x² − y² = (x − y)(x + y)
```

Run `python step_23.py` with a C compiler. The first candidate misses
the required accuracy. A second one passes.

## How the computer loses one unit

Choose deliberately extreme radii `x = 2²⁷ + 1` and `y = 2²⁷`.
The exact outer square is `2⁵⁴ + 2²⁸ + 1`. At this scale adjacent
double-precision numbers are four units apart. Rounding the square to
the nearest representable value loses the final one. Subtracting the
inner square makes that loss visible.

| Computation | Result | Absolute error |
| --- | ---: | ---: |
| Exact rational reference | 268,435,457 | 0 |
| Square first, then subtract | 268,435,456 | 1 |
| Multiply thickness by the sum | 268,435,457 | 0 |

In the last row both factors are exactly representable. The example
uses separate rounding for multiplication and subtraction. The result
for this pair explains why it is worth trying the rewrite.

## Set one budget for the entire recipe

```python
from fractions import Fraction
from examples.steps.step_23 import check
from loopty.stdlib.observations import ErrorBudget

budget = ErrorBudget(atol=Fraction(1, 4))
bad = budget([268435456.], [268435457])
assert bad.witness.at == (0,)
check()
```

The rule for each sample is
`abs(result − reference) ≤ atol + rtol × abs(reference)`.
The example allows a quarter of a square micrometer in the normalized
area. Its reference squares the input values using fractions. The
comparison also uses exact fractions, so an overflowing subtraction
cannot turn a failure into a pass. Nonfinite values fail the check.

```python
from examples.steps.step_23 import factored, lanes, wall
from loopty import Schedule
from loopty.stdlib.execution import evaluate
from loopty.stdlib.transforms import compose, preserving
import numpy as np

def sample(plan):
    return evaluate(plan, outer=np.array([2**27 + 1.]), inner=np.array([2.**27]))

accuracy = budget.against([268435457], observe=sample)
recipe = compose(preserving(factored, area=accuracy),
                 preserving(lanes, area=accuracy))
plan = recipe(Schedule(wall))
```

Follow the second pipe in the three-pipe program. The rewrite changes
the arithmetic. The next steps let a processor handle several pipes
at once and disable multiply-add contraction.

<div id="trace"></div>

Each guarded edit starts from the prior schedule and checks its result
against the **original reference**. If two edits each added 0.2 to
the answer, comparing each to its immediate predecessor would miss a
total error of 0.4.

Use this check outside the timing loop on small, representative samples.
It provides numerical evidence for those inputs. The distributive
argument concerns real numbers. Neither establishes a floating-point
guarantee for every radius. [Step 14](step-14.md) shows a rewrite
that overflows on a different range of inputs.
