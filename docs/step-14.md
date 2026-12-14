# Step 14 · Price a batch of orders

[All walkthroughs](showcases.md) · [Previous · Average measurements](step-13.md) · [Next · Calibrate sensors](step-15.md)

For each product, quote several order sizes. Material costs `a` per unit
and labor costs `b`. For `x` units you can compute `a*x + b*x` or
`(a+b)*x`. The second form lets you save a rate once per product.

```python
from examples.steps.step_14 import plan, check

print(plan().history)
check()
```

Run `python step_14.py` with a C compiler. The first product costs
2 for material and 1 for labor. Its quotes for 10, 50 and 100 units
should be 30, 150 and 300. Follow a quote for the second product.

<div id="trace"></div>

## Let an agent propose a change

With `egglog==14.0.0` installed, add `--search`. An e-graph groups
expressions that agree under supplied rules. Here the example prefers
fewer operations. It recognizes the factored form and supplies the
corresponding distributive law as a `@claim`. Loopty replays that
rewrite on the indexed expression. A separate `precompute` saves
the rate. You can replace the search without changing the kernel.

## Decide which inputs matter

The example accepts tested evidence for the small quotes. Even a proof
over real numbers would leave an important question open. What happens
when the machine runs out of range?

Set both costs to `1e308` and the quantity to `0.25`. Multiplying first
gives a finite total of `5e307`. Adding first overflows to infinity.
The file checks this counterexample too. If such inputs are allowed,
reject this candidate. Set the input range and acceptable error before
asking an agent to minimize time. [Step 02](step-02.md) includes a
machine-checked real identity alongside numerical comparisons.
