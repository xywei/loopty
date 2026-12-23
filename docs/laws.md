# Comparing transformation recipes

A recipe is a sequence of changes to a [schedule](glossary.md#schedules).
For instance, you can break a grid into small tiles by splitting its rows
first or its columns first. To see whether the order matters, decide what
you want to stay the same.

Two recipes can visit the same points in the same order and still use different storage. Choose the relation you want to check. Here are two examples you can run from a checkout.

## Does the order of two splits matter?

One recipe splits rows and then columns. A second recipe reverses the two steps. Their histories differ. Compare their iteration orders to check whether the splits commute on this transpose.

```python
from examples.reshape_layouts import transpose as k
from loopty import Schedule
from loopty.schedule.order import compare_order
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

### What the order check establishes

[The checker](../src/loopty/schedule/order.py) maps original statement instances to each plan's logical time. It asks isl whether either strict precedence relation contains a pair missing from the other. Two empty differences establish equality over the represented domain, including symbolic sizes and partial tiles.

Use a common source term and domain with serial, untagged schedules. The checker refuses unsupported cases such as interleaved reductions. It makes no claim about reduction term order, floating-point equivalence, memory use, generated instructions or runtime. Each recipe still has its [own obligations](inspect.md).

## Do two windows use the same slots?

In the [fused flux example](../examples/fusion.py), each flux value lives for three iterations. A circular buffer with three slots suffices. Four slots also work. Both versions execute the same sequence of statements.

```python
from functools import partial
from examples.fusion import burgers_rhs as p
from loopty import Schedule
from loopty.schedule.order import compare_order
from loopty.schedule.slots import compare_slots
from loopty.stdlib.transforms import law

base = Schedule(p).fuse(p.flux.j, p.divergence.i, shift=1)

def three(s):
    return s.contract(p.f, lambda j: j % 3)

def four(s):
    return s.contract(p.f, lambda j: j % 4)

same_order = law(three, four, by=compare_order)
same_slots = law(three, four, by=partial(compare_slots, array=p.f))

assert same_order(base).equal
print(same_slots(base).witness)
assert same_slots(base.assume(p.n <= 3)).equal
```

At `j = 3`, the first recipe writes slot 0 and the second writes slot 3. The witness may show any differing access. It includes the instance, cell, both slots and a set of sizes that exhibits the difference. Under `n <= 3`, only indices 0 through 2 can occur. Both placements agree on those cells.

[The slot check](../src/loopty/schedule/slots.py) compares the logical coordinates of each active access to a windowed array on the same source term and domain. It requires exact affine accesses and refuses schedules with substituted arrays. Ownership, byte addresses, allocation size and timing are separate questions. To compare complete buffer layouts, use [`Layout.same_as`](../examples/storage_layouts.py).

## Reusing a check

[`law(left, right, by=...)`](../src/loopty/stdlib/transforms.py) returns a function of a base schedule. It applies each recipe independently and returns the comparison result, including any witness. You can supply your own comparison function. A refused transformation or an unsupported comparison raises its original error.

For commutation, compare `compose(f, g)` with `compose(g, f)`. For an inverse, compare `compose(f, undo)` with `compose()`. Each result covers the selected relation on the supplied base domain. If you use `assume`, its condition remains a requirement on callers.
