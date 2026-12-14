# Step 13 · Average measurements without overflowing weights

[All walkthroughs](showcases.md) · [Previous · Packet processing](step-12.md) · [Next · Price breakdown](step-14.md)

A system can settle into one of five states. Each state has a different
measurement. Lower-energy states are more likely. What measurement
should we expect on average?

[Download the program](../examples/steps/step_13.py) and run
`python step_13.py` with Loopty, Lanky and NumPy. The first experiment
favors the largest measurement. The second gives equal weight to
equally distant values on either side of 2.

| State | Measurement | Energy in experiment 1 | Energy in experiment 2 |
| --- | ---: | ---: | ---: |
| A | 0 | 4 | 2 |
| B | 1 | 3 | 1 |
| C | 2 | 2 | 0 |
| D | 3 | 1 | 1 |
| E | 4 | 0 | 2 |
| **Weighted mean** | | **3.45194157** | **2.00000000** |

## Why does the choice of zero matter to a computer?

Here energy is already divided by thermal energy. Give each state its
Boltzmann weight `exp(-energy)`. Multiply each measurement by its weight,
sum the products, then divide by the sum of weights.

Changing the zero of energy by 800 units multiplies every weight by
the same factor. That factor cancels in the division. Yet on a computer
one direction of the shift can turn all the weights into zeros. The
other can make them infinite. Neither gives a usable quotient.

Try `python step_13.py --compiled` with a C compiler. The transformed
program recovers the two means even after we move one row up by 800
and the other down by 800.

## Walk two states at a time

A **score** is the negative of an energy. Call the largest score seen
so far the **peak**. Before exponentiating a score, subtract the peak.
The resulting weight is at most one. When a later state pushes the
peak higher, adjust the totals we already have.

| Experiment 1 | Scores in this block | Peak so far | Multiply the old totals by |
| --- | --- | ---: | --- |
| A, B | −4, −3 | −3 | Start both at zero |
| C, D | −2, −1 | −1 | `exp(-2)` |
| E | 0 | 0 | `exp(-1)` |

For example, A's first weight is `exp(-4 - (-3)) = exp(-1)`.
After D arrives it becomes `exp(-1) × exp(-2) = exp(-3)`. This is
exactly the value we would have used had we known the second peak
from the beginning.

Run this in a [checkout](setup.md) to inspect the loop Loopty derives.

```python
from examples.steps.step_13 import average, compact
from loopty import Schedule, running_max

batches = Schedule(average).split(average.mean.j, 2)
totals = batches.running(average.mean.j.outer, keep=("weighted", "mass"))
stable = totals.offset(average.score, by=running_max, keep="peak")
print(stable.listing())
```

1. `average.mean.j` selects both sums over the state index `j`. The
   split gives each term one block. The last block can be short.
2. `running` turns those sums into two running totals. The numerator
   is `weighted` and the denominator is `mass`.
3. `offset` keeps the two totals at the same scale. For any old peak
   `p` and new peak `q`, the identity
   `exp(score - p) × exp(p - q) = exp(score - q)` justifies the update.

The ratio needs at least one state. This example assumes finite scores
and measurements of moderate magnitude. Tiny relative weights can still
round to zero. The transformation addresses the range of exponentials.
It cannot prevent every possible loss of floating-point precision.

## How much storage can we reuse?

In the downloaded file, `compact` adds two more ideas. First, fuse the
loop producing scores with the one consuming them, so each experiment
finishes before the next begins. This lets us keep one row of scores
in `Scratch`, a temporary that Loopty allocates. Second, store each
running quantity in two alternating slots. The pattern is the same for
`peak`, `weighted` and `mass`.

```text
Block               0      1      2      3
Read old slot       0      1      0      1
Write new slot      1      0      1      0
```

Follow `score` at `i=0, j=3`. The arithmetic edits leave the location
of this score in its original loop unchanged. At **Result**, look for
the final read of slot 3. Only then may the next experiment overwrite it.

<div id="trace"></div>

The score buffer needs one row of five values. The running totals
and peak need six more values in all, independent of the number of
blocks. The input arrays and the output are additional storage.

## Check the evidence

```python
from examples.steps.step_13 import ENERGY, VALUE
from loopty import Arr

data = dict(energy=Arr.from_numpy(ENERGY), value=Arr.from_numpy(VALUE),
            mean=Arr.zeros(2))
for fact in compact().example(**data).facts():
    if fact.kind in ("derivation", "rewrite-compared", "no-clobber"):
        print(fact.status.value, fact.kind, fact.statement)
```

The [derivation checks](streaming.md) cover the real-number identities.
The compiled comparisons test the supplied inputs. Four storage checks
ask whether each old value survives until its last reader. These are
different claims. The program also compares the shifted examples with
a NumPy reference that finds the maximum over the entire row first.
