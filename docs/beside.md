# Run independent calls side by side

Two calls of a program can be independent: neither reads what the other
writes. On a device, each may also leave part of it idle. One call has few
pieces of work, or it holds many registers per work item; the other is
limited by memory traffic. Run them at the same time, mixed, and one can
fill what the other leaves idle.

Launching them one after the other does not mix them. Putting both on one
group axis does not either: group `i` would run piece `i` of each call, one
after the other. When the calls have different numbers of pieces, loopy
cannot generate that launch at all, because the grid would be the longer of
the two loops, a different loop for different sizes. The `buildable` fact
of such a schedule says so and points here.

## Place two calls beside each other

```python
from __future__ import annotations
from lanky.prelude import Real
from loopty import Arr, Fin, Schedule, kernel, program

@kernel
def twice(x: Arr[Fin[n], Fin[8], Real], y: Arr[Fin[n], Fin[8], Real]):
    for i, j in y.dom:
        y[i, j] = x[i, j] * 2

@kernel
def bump(u: Arr[Fin[m], Fin[4], Real], v: Arr[Fin[m], Fin[4], Real]):
    for r, c in v.dom:
        v[r, c] = u[r, c] + 1

@program
def two_calls(x, y, u, v):
    twice(x, y)
    bump(u, v)

k = two_calls
s = Schedule(k, target="opencl")
s = s.beside(k.twice.i, k.bump.r, share=(5, 3))
s = s.on_items(k.twice.j, k.bump.c)
```

Read the two steps aloud: "run the rows of `twice` beside the rows of
`bump` in one launch, five groups of `twice` for every three groups of
`bump`; then each call's columns on the work items of its group".

`beside` takes the outermost loop of each call, its loop over pieces of
work. In every round of `sum(share)` consecutive work groups, the first five
run rows of `twice` and the next three run rows of `bump`. Consecutive
groups are dispatched together, so the two calls stay mixed through the
whole launch. The step makes two loops and puts them on the launch grid:
`s.loops.slot` on group axis 0, a group's place in its round, and
`s.loops.block` on group axis 1, the round. The calls' inner loops keep
their handles. `on_items` takes one loop of each call in one step.

## What is checked

The step records two facts of its own, `independent` and `placement`, and
the cast fact `bijective` of its map.

| Fact | Holds when |
| --- | --- |
| `independent` | No cell that one call writes is read or written by another. isl decides this over the program's dependences. Every interleaving of the calls' pieces then computes what the program computes. |
| `placement` | Every group runs pieces of exactly one call, and the group index alone chooses which. The calls' slots are disjoint ranges of a round. A barrier inside a call is reached by the whole group. |
| `bijective` | Each call's pieces go to their slots one for one. |

A dependence between the calls refuses the step. The refusal names the cell
and a pair of instances:

```python
from loopty import IllegalCast

@kernel
def produce(x: Arr[Fin[n], Fin[8], Real], buf: Arr[Fin[n], Fin[8], Real]):
    for i, j in x.dom:
        buf[i, j] = x[i, j] * 2

@kernel
def read_back(buf: Arr[Fin[n], Fin[8], Real], y: Arr[Fin[n], Fin[8], Real]):
    for i, t in y.dom:
        y[i, t] = buf[i, 7 - t]

@program
def chained(x, y):
    buf = Arr.zeros_like(x)
    produce(x, buf)
    read_back(buf, y)

try:
    Schedule(chained, target="opencl").beside(chained.produce.i, chained.read_back.i)
except IllegalCast as error:
    print(error)   # ... chained.produce.i writes buf[...], which chained.read_back.i reads ...
```

The step also refuses, with a `ValueError` in words, a loop that is not the
outermost of its call, the loop of a sum, a loop that already carries a tag
(place the loops first, then tag the rest), two loops of one call, a share
that is not a positive whole number per loop, and the C target.

## Limits

- Every call needs a loop of its own on each local axis the launch uses.
  loopy runs every instruction of a kernel on every hardware axis the kernel
  uses, so a call whose statements run in no loop on `l.0` beside a call
  that has one there is reported unbuildable, with that reason. Put one of
  its loops on the axis too, as the example above does with `k.bump.c`
  (split a loop first if the call has none to spare).
- The launch's work group is as large as the larger call's along each
  local axis. Where the calls' loops on an axis have different extents, the
  smaller call's statements run on the work items their own loops cover,
  and the other work items of its groups stay idle. Registers and local
  memory are those of the merged function, so a call that needs few
  registers can lose occupancy beside one that needs many. Measure both arrangements: launching the two calls on two
  streams keeps each call's own resources and leaves the mixing to the
  hardware's dispatch.
- The number of rounds covers the longer call, so when one call runs out its
  slots are idle until the other finishes. Choose `share` from the calls'
  work, so that they finish together.
- The step mixes calls that are independent. Calls that feed each other need
  a launch boundary (see [compilation](compilation.md)) or a fusion.
