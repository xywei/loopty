# Share a sum and reuse its inputs

Imagine three people totaling a column of receipts. Which receipts does
each person get? Which numbers can they keep on hand for the next column?
A **partition** answers the first question. A **fragment** describes the
small set of numbers that a group of workers holds for one instruction.

## Divide the work

Run these Python snippets together with Loopty installed. No GPU is needed.
Suppose each row has eleven readings. A **reduction** combines them to
make one answer per row.

```python
from __future__ import annotations
from lanky.prelude import Real
from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.stdlib.fragments import split_sum

@kernel
def totals(x: Arr[Fin[m], Fin[n], Real], y: Arr[Fin[m], Real]):
    for i in y.dom:
        y[i] = reduce_sum(x[i, j] for j in x.dom[i])

division = split_sum(
    Schedule(totals), of=totals.y, sizes={"m": 2, "n": 11},
    parts=3, chunk=2, order="cyclic",
)
assert list(division.terms(0)) == [0, 1, 6, 7]
assert division.owner(10) == 2
```

`parts` counts the workers. Each takes a `chunk` of two terms at a time.
Compare the two orders on the same input.

| Worker | Cyclic, taking turns | Blocked, consecutive chunks |
| --- | --- | --- |
| 0 | 0, 1 → 6, 7 | 0, 1 → 2, 3 |
| 1 | 2, 3 → 8, 9 | 4, 5 → 6, 7 |
| 2 | 4, 5 → 10 | 8, 9 → 10 |

Each column contains every index exactly once. Try giving reading 10 the
value 100. Only the last partial sum should change.

```python
row = list(range(11))
row[10] = 100
partial = division.partials(row.__getitem__)
assert partial == (14, 22, 109)
assert division.combine(partial) == sum(row)
assert division.accesses.bijective
```

For each worker, the first chunk starts at `worker * part_stride`.
Advance by `step` each round. The last chunk may be short. If a worker
gets no terms it contributes zero. The checker uses isl to verify that
every valid (worker, round, position) maps to exactly one term and every
term has exactly one preimage. It gets the length from the selected sum
at the declared sizes and checks the schedule assumptions.

Floating-point addition can change when we add the same terms in a new
order. `division.schedule` records the call to `realize(totals.y, tree=True)`.
An output requiring exact floating-point order rejects this edit.
The map and Python evaluator are separate from the scalar schedule.
Calling `division.schedule.compiled()` does not install a parallel backend.

## Give each worker a few registers

A **lane** is one member of the group. A **slot** is a place for one
number held by that lane. Four lanes with two slots each can collectively
hold this rectangle.

```text
                lane 0   lane 1   lane 2   lane 3
       slot 0    0,0      0,1      0,2      0,3
       slot 1    1,0      1,1      1,2      1,3
```

```python
from loopty.stdlib.fragments import fragment

block = fragment((2, 4), lanes=4, slots=2,
                 at=lambda lane, slot: (slot, lane))
assert block.at(3, 1) == (1, 3)
assert block.owners(1, 3) == ((3, 1),)
```

The formula maps the physical slots to logical coordinates. A duplicate,
missing or out-of-bounds cell fails the check. Try swapping the two
coordinates and observe which bound no longer holds.

## Share a load across several instructions

Now arrange six instructions in two rows and three columns. For an
input used by a whole row, only moving **down** advances to a new part
of the input. Moving **across** reuses what we already loaded. The output
advances in both directions.

```python
left = block.repeat((2, 3), axes=(0, None))
out = block.repeat((2, 3), axes=(0, 1))
assert left.shape == (4, 4) and left.reuse == 3
assert out.shape == (4, 12) and out.reuse == 1
assert left.owners(3, 2) == ((2, 1, 1, 0), (2, 1, 1, 1), (2, 1, 1, 2))
assert out.at(2, 1, 1, 2) == (3, 10)
```

Read each owner tuple as (lane, slot, instruction row, instruction column).
The three uses of input cell (3, 2) share the same lane and slot.
`reuse` counts the logical uses per value. The actual load count depends on
how the backend keeps those values live.

## How Step 02 uses both maps

The [downloadable program](../examples/steps/step_02.py) applies
`split_sum` to both passes in [Step 02](step-02.md). At side 128,
eight warps each get two chunks of eight terms. A warp is a group of 32
CUDA threads. Each thread holds four left values, two right values per
instruction and four running totals per instruction. Two horizontally
adjacent instructions reuse the left fragment.

In `gpu_layout`, read the three formulas for the left, right and output
fragments. Then follow `split_source` into `wide_partial`. The checked
maps supply the reduction strides, loop counts, grid dimensions and
register-to-array indices in the CUDA source. The input instructions
load one left fragment per instruction row and one right fragment per
instruction column.

The current sum adapter handles a single unguarded reduction axis on a
nonempty rectangular domain starting at zero along that axis. Fragment
formulas take symbolic isl expressions with integer scaling, addition,
floor division and remainder. The example requires complete tiles.
The exact coverage checks do not verify the supplied instruction
semantics, synchronization, emitted binary or floating-point error.
The benchmark checks every CUDA path against a numerical reference.
