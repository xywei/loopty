# Do two recipes give the same order?

Suppose a recipe splits rows, then columns. Can you move the column split earlier? Ask about **order** explicitly. Histories describe the steps taken, so they can differ even when all pairs of iterations occur in the same order.

```python
from examples.reshape_layouts import transpose as k
from loopty import Schedule
from loopty.order import compare_order
from loopty.stdlib.transforms import compose

s = Schedule(k)

def rows(p):
    return p.split(k.i, 4)

def cols(p):
    return p.split(k.j, 8)

a = compose(rows, cols)(s)
b = compose(cols, rows)(s)
assert compare_order(a, b).equal
assert compare_order(s, s.interchange(k.j, k.i).interchange(k.i, k.j)).equal

difference = compare_order(s, s.interchange(k.j, k.i))
print(difference.witness)
```

The last comparison finds two iterations whose order changes. The witness names the side on which the first precedes the second, both statement instances and a parameter assignment. Both schedules are legal for this transpose.

## What the check establishes

[The checker](../src/loopty/order.py) maps original statement instances to each plan's logical time. It asks isl whether either strict precedence relation contains a pair missing from the other. Two empty differences establish equality over the represented domain, including symbolic sizes and partial tiles.

Use a common source term and domain with serial, untagged schedules. The checker refuses unsupported cases such as interleaved reductions. It makes no claim about reduction term order, floating-point equivalence, memory use, generated instructions or runtime. Each recipe still has its [own obligations](inspect.md).
