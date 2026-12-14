# Step 31 · Sum opposing forces

[All walkthroughs](showcases.md) · [Previous · Recover a lost batch](step-30.md) · [Next · Optimize a camera response](step-32.md)

Four patches on an object experience signed pressures. Some push left,
others push right. Two large forces balance. Can we still detect the
small forces?

Run `python step_31.py` with Loopty, Lanky, NumPy and a C compiler.
Add `--ssh office` after following [Step 25](step-25.md) to give the
last three patches to another machine. Every connection starts at the
coordinator.

## Preserve the identity of each contribution

Every patch covers half a square meter. Force in newtons is pressure in
pascals times area. The example chooses two very small pressures to expose
a rounding problem. Write `s` for `2⁻⁵⁴` newtons.

| Patch | Pressure in pascals | Force in newtons |
| --- | ---: | ---: |
| a | 2 | 1 |
| b | 2⁻⁵³ | s |
| c | −2 | −1 |
| d | 2⁻⁵³ | s |

All four multiplications by one half are exact for these inputs. Each
worker returns the individual forces. The coordinator can therefore
choose the order of additions, even if the worker allocation changes.

## Follow two orders

```text
Left fold       ((1 + s) + (−1)) + s    → s
Balanced tree   (1 + s) + ((−1) + s)    → 0
Exact total                              2s
```

With ordinary double precision and rounding to nearest, `1 + s` rounds
to 1. On the other side, `−1 + s` falls halfway between −1 and its
nearest neighbor toward zero. The tie goes to −1 because its last
significant bit is even. The left fold retains the last small force.
The tree loses both.

Select **Left fold** or **Balanced tree** to follow how the patches
contribute. The diagrams describe the logical reduction. In this
example the coordinator performs the additions locally.

<div id="trace"></div>

## Require accuracy as well as repeatability

```python
from fractions import Fraction
from operator import add
from examples.steps.step_31 import PATCHES, REFERENCE
from loopty.stdlib.collectives import reduce
from loopty.stdlib.observations import ErrorBudget

s = Fraction(1, 2**54)
op = reduce(PATCHES, add, tree=True, reassociate=True)
arrivals = [("d", s), ("a", 1), ("c", -1), ("b", s)]
answer = op.gather(arrivals, reference=REFERENCE, budget=ErrorBudget())
assert answer == 2*s
```

`gather` rejects duplicate, unknown or missing patch names. It combines
the values in the declared group order, irrespective of arrival order.
The tree also requires permission to regroup the terms. The default
error budget here requires exact agreement with the reference. An
out-of-budget answer raises an error.

The file converts each force to an exact fraction **before** adding.
Fractions with a common denominator can be summed by adding integers.
Both groupings now give `2⁻⁵³` newtons, about `1.11 × 10⁻¹⁶`. Converting
a rounded subtotal to a fraction later cannot recover a lost force.

This approach sends one value per patch and spends extra time on exact
arithmetic. It suits a small verification sample. A production reduction
may use larger fixed logical blocks and a nonzero [error budget](step-23.md).
Keep the block boundaries and arithmetic order stable if identical
results matter. Different local rounding, different instructions or
different input values can still change the answer.
