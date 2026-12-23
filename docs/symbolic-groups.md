# Repeat a group across a grid

Two workers can safely exchange values using two scratchpad slots. What
happens when a device runs hundreds of those pairs concurrently?

Give pair `g` the slots `2*g` and `2*g + 1`. Pair 0 gets slots 0 and 1,
pair 1 gets slots 2 and 3, and so on. If the second worker uses
`2*g + 2` instead, it can overwrite the first slot of the next pair.
A check on just one pair would miss that collision.

## Start with one pair

Run the snippets in order from a checkout. The [neighbor exchange](instructions.md)
has two senders. Each worker writes a slot, waits at a barrier and reads
the other worker's slot.

```python
from examples.execution.exchange import scratchpad
from loopty.pipeline.instructions import Group

pair = Group("pair", ("a", "b"))
plan = scratchpad(pair)
plan.check().require()
```

## Give every pair its own slots

An isl set describes which group coordinates exist. In the expression
below, `n` is the number of pairs and `g` ranges from zero through `n - 1`.
An isl map gives the element offsets for each group. Here each resource
uses one element. The [view](physical-effects.md) adds the worker's
position to the offset `2*g`.

```python
import islpy as isl
from loopty.stdlib.physical import View
from loopty.stdlib.symbolic_groups import check_repeated

groups = isl.Set("[n] -> { [g] : 0 <= g < n }")
start = isl.Map("{ [g] -> [2g] }")
views = {
    f"{pool}/{worker}": (View(pool, base=i), start)
    for pool in ("x", "slot", "y")
    for i, worker in enumerate(pair.members)
}

assert check_repeated(pair, plan, groups, bindings=views).ok
```

The three allocation names distinguish the inputs, scratchpad and outputs.
The check applies to every size in the domain without enumerating pairs.

## Find a collision

```python
broken = {**views, "slot/b": (View("slot", base=2), start)}
result = check_repeated(pair, plan, groups, bindings=broken)
assert not result.ok
print(result.detail)
(g,), (h,) = result.witness
assert 2*g == 2*h + 2
assert 0 <= h < g < result.parameters["n"]
```

The witness gives two group coordinates and a size where they conflict.
One possible answer is `g=1`, `h=0`, `n=2`. Worker `a` in pair 1 and
worker `b` in pair 0 both write slot 2. The barrier inside each pair
cannot protect that slot from the other pair.

## Check a whole tile

A resource can also name multiple elements. Here each group fills eight
elements in one of two banks. Any two consecutive groups select opposite
banks. Group 2 reuses group 0's bank.

```python
from loopty.pipeline.effects import Event
from loopty.pipeline.execution import ExecutionPlan

fill = ExecutionPlan((Event("fill", "a", writes=("tile",)),))
bank = isl.Map("{ [g] -> [i] : 8*(g % 2) <= i < 8*(g % 2) + 8 }")
tile = {"tile": (View("sram"), bank)}
two = isl.Set("[n] -> { [g] : 0 <= g < n <= 2 }")
assert check_repeated(pair, fill, two, bindings=tile).ok
assert not check_repeated(pair, fill, groups, bindings=tile).ok
```

When the groups deliberately take turns, model their ordering and
[release before reuse](physical-effects.md) explicitly.

## How the decision works

The [checker](../src/loopty/stdlib/symbolic_groups.py) first validates
the finite plan and group membership. Each instance has its own agents.
For each pair of resources in one allocation with at least one writer,
isl composes the first address relation with the inverse of the second.
The result contains the pairs of group coordinates sharing an element.
For a resource compared with itself, the checker removes the diagonal
because the finite plan already covers those accesses. Distinct resource
names have no such guarantee, even within one instance. Read-only
resources may overlap.

Each binding must cover every instance. Coordinates and footprints must
be bounded at fixed sizes, and offsets must be nonnegative. Invalid
declarations raise an exception. A valid declaration with an alias returns
a failed verdict. The caller supplies complete footprints in common
element units and identifies the physical allocations. Check allocation
capacity, emitted addresses and inter-group protocols separately.

## Reuse two banks in a pipeline

The bank example fails because group 2 can start writing before group 0
finishes. Let each group signal the next **user of the same bank**.
While group 0 works in bank 0, group 1 can still work in bank 1.

```text
bank 0      0 → 2 → 4 → 6
bank 1      1 → 3 → 5 → 7
```

Continue with `fill` and `tile` above. A handoff is a guarantee supplied
by the implementation. All accesses to that allocation by the earlier
instance must complete and become visible before the later instance
accesses it.

```python
reuse = isl.Map("{ [g] -> [g+2] }")
verdict = check_repeated(pair, fill, groups, bindings=tile,
                         handoffs={"sram": reuse})
assert verdict.ok
```

The checker restricts the edges to existing instances before following
paths. For example, group 0 can reach group 4 through group 2. A missing
group 2 breaks that path. When isl cannot establish an exact transitive
closure, only direct edges count. Every edge must advance in lexicographic
order. An order on one allocation leaves other allocations independent.

This check covers overlapping accesses under the declared whole-instance
guarantees. It cannot establish device progress, emit a barrier, or justify
a handoff that releases the bank before the last reader. For finer-grained
release points, use the [instruction stream example](adapter.md).
