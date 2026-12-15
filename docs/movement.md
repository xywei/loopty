# Move an input into private storage

Suppose every output along `j` uses the same `x[i, t]`. Should a worker keep
one value for the inner loop, or bring in the whole row before starting it?
Try both schedules on the same Python kernel.

Here *private* means that only one worker uses a copy. In the kernel
below, the index `j` changes which weight `w[j]` the worker reads.
The input `x[i, t]` stays the same as `j` changes. That makes it a
candidate for [reuse](glossary.md#memory).

```python
from __future__ import annotations

from lanky.prelude import Real
from loopty import Arr, Fin, Schedule, kernel

@kernel
def scale(
    x: Arr[Fin[m], Fin[n], Real],
    w: Arr[Fin[k], Real],
    y: Arr[Fin[m], Fin[n], Fin[k], Real],
):
    for i, t, j in y.dom:
        y[i, t, j] = x[i, t] * w[j]
```

## Pick a value and a lifetime

```python
s = Schedule(scale, target="c")
axes = (scale.i, scale.t)
read = s.part(scale.y.read(scale.x), over=axes)

def keep(at):
    plan = s.storage(read)
    plan.stage(name="cache", memory="private", at=at)
    return s.materialize(plan)

scalar = keep(axes)
row = keep((scale.i,))
```

The **value** is the cell of `x` read when writing `y`. Its coordinates
are `over=(i, t)`. A **stage** says where those values live and when to
fill that storage. The shared prefix `at` determines the lifetime.

| Fill at | Copy | Private storage | Reuse |
| --- | --- | --- | --- |
| `(i, t)` | `x[i, t]` | One scalar | All `j` for this pair |
| `(i,)` | `x[i, :]` | `n` cells | All `t, j` for this row |

For this kernel both schedules request the same number of input cells.
The row window changes the order of loads and needs more space. A compiler
may already keep the scalar in a register. Measure before choosing.

## Make the movement explicit

An input already has a residence. To show how the stage gets its values,
name that residence and pass it as the **source** of the copy.

```python
plan = s.storage(read)
original = plan.stage(name="input", memory="global")
plan.stage(name="cache", source=original, memory="private", at=axes)
assert plan.inspect()["stages"][1]["source"] == "input"
assert s.materialize(plan).key == scalar.key
```

Here `input` labels the original kernel argument. Only `cache` needs a new
allocation. Repeated identical reads within the selected expression share
the copy. Reads by other statements stay where they are.

## Check what changed

`scalar.history` shows three ordinary transforms. `precompute` inserts the
copy and redirects reads. `fuse` moves the fill into the chosen loops.
`contract` reuses slots once their values are dead. Inspect
`scalar.precomputed[0].fill`, `scalar.windows["cache"].extents` and
`scalar.facts()` for the source expression, storage size and evidence.

A guarded read of `x[i - 1]` for `i > 0` illustrates a trap. A full copy
would also read `x[-1]` at `i = 0`. Loopty checks bounds over the entire
fill before accepting the read. A placement that overwrites a live cell
also fails, during contraction.

The explicit transfer supports an immutable floating or complex input and
a private or OpenCL local destination. Multiple distinct cells of the same input in the
selected expression are ambiguous. Transfers between work items with [checked barriers](cooperative.md) support two uniform phases. Explicit
owners and asynchronous transfers need additional scheduling and
synchronization checks. Unsupported controls appear in
`plan.inspect()["lowering_limit"]` and block materialization.

See [memory spaces](hardware.md) for a scratchpad example and [storage plans](storage-plans.md) for computed values and routing.

## From device to network to storage

A worker stages a 4096-byte tile on the host, sends it to a second
machine, then saves it on disk. Use a pair of names for each stop.
The first identifies a serial agent and the second a physical allocation.

```python
from loopty.stdlib.physical import route, peak_storage
from loopty.stdlib.resources import Amount, Resource, compare_resources

path = route("tile", ("a", "device"), ("a", "staged"),
             ("b", "received"), ("b", "saved"))
sizes = {
    name: Amount(Resource(kind, "bytes", owner), 4096, "one tile")
    for name, kind, owner in [
        ("device", "GPU", "a"), ("staged", "RAM", "a"),
        ("received", "RAM", "b"), ("saved", "disk", "b"),
    ]
}
limits = [Amount(Resource("RAM", "bytes", "b"), 8192, "budget")]
bounds = peak_storage(path, sizes, retain=("saved",))
assert [c.fits for c in compare_resources(bounds, limits)] == [None, None, True, None]
```

Each change of agent creates a matched send and receive. The other hops
are local copies. Use `path.then(other)` to append another protocol before
computing the bound. An input stays live through its last use, including
any pending transfer. Each other buffer starts at its first write.
Shared allocations count for the whole run and per-agent peaks add
conservatively. Name each physical allocation once, with an owner-specific
name. The protocol checks declared effects. An adapter must implement
each hop and account separately for runtime and transport overhead.
