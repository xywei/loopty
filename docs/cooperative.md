# Exchange values within a work group

Imagine two workers exchanging numbers through shared storage.
Each must finish writing its own number before the other reads it.
In OpenCL, the workers are work items, the shared storage is a
scratchpad, and a local barrier lets the group wait for every write.

If the group uses the same slots again, each worker must also finish
reading before anyone overwrites its number. See the
[reuse diagram](glossary.md#synchronization).

## Two computations, one launch

This program doubles each input, then reverses the eight values in each row.
The kernel bodies have no device-specific operations.

```python
from __future__ import annotations
from lanky.prelude import Real
from loopty import Arr, Fin, Schedule, kernel, program

@kernel
def fill(x: Arr[Fin[n], Fin[8], Real], buf: Arr[Fin[n], Fin[8], Real]):
    for i, j in x.dom:
        buf[i, j] = x[i, j] * 2

@kernel
def consume(buf: Arr[Fin[n], Fin[8], Real], y: Arr[Fin[n], Fin[8], Real]):
    for i, t in y.dom:
        y[i, t] = buf[i, 7 - t]

@program
def reverse_rows(x, y):
    buf = Arr.zeros_like(x)
    fill(x, buf)
    consume(buf, y)
```

Fuse the row loops so the temporary only has to hold one row. Map both
column loops to the same local axis in one step.

```python
k = reverse_rows
s = Schedule(k, target="opencl").fuse(k.fill.i, k.consume.i)
row = s.contract(k.buf, lambda i, j: j, memory="local")
exchange = row.tag({k.fill.j: "l.0", k.consume.t: "l.0"})
```

Lane 0 writes slot 0 and reads slot 7. It must wait for lane 7 to finish
writing. It must also finish reading slot 7 before lane 7 starts the next
row. In this schedule a single group processes every row.

## Give each row its own group

```python
from loopty.pipeline.launches import launch_plan

parallel = exchange.on_groups(k.fill.i)
for plan in (exchange, parallel):
    print(launch_plan(plan).launches)
```

| Schedule | Device launches | Barriers |
| --- | --- | --- |
| `exchange` | One | Two per row, separating phases and protecting reuse |
| `parallel` | One | One per group, between fill and read |

Each group now has its own eight-element allocation. The reuse barrier is
unnecessary. A scratchpad cannot communicate between groups.

## Compose exchanges with other transformations

A group can also process a block of rows. Split the row loop and assign
only its outer part to groups.

```python
from loopty.stdlib.transforms import compose

i = k.fill.i
blocks = compose(lambda s: s.split(i, 4), lambda s: s.on_groups(i.outer))
blocked = blocks(exchange)
```

Each group processes up to four rows, reusing the same eight slots. The
inner loop still needs a reuse barrier, including when the final block is
short. Applying `blocks` to `row` before tagging the columns works too.

Every change to the launch checks the resulting order again. For example,
`blocked.assume(k.n >= 2)` records a fresh `local-barriers` fact citing
the assumption. The earlier facts describe the steps that produced
`blocked`. Replaying with `Schedule(blocked)` repeats the checks. A step
that loses a required fence fails without changing the input schedule.

## What gets checked

The [checker](../src/loopty/verify/cooperative.py) examines Loopy's linearized launch
and keeps that verified order for code generation. The `local-barriers` fact
records the check and the scheduling decision cites it as a prerequisite.
The ordinary slot and dependence checks still apply. The proof obligations
for an exchange require both phases to run in one group. The barrier check
is a backend decision, separate from the symbolic ordering claim.

The supported exchange has one unconditional writer, one unconditional
reader, a common serial nest and a single full local axis of equal width.
It requires a local memory fence between phases and another at the boundary
of repeated rounds. [Tests](../tests/test_cooperative.py) exercise both
schedules and reject missing fences, private storage and cross-group reads.
For independent lanes and custom layouts see [memory spaces](hardware.md).

## Measure the effect

The [scratchpad benchmark](../benchmarks/scratchpad.py) emits OpenCL for a
scale kernel, a permutation within a row and a matrix transpose. It checks
every result against NumPy and reports kernel event time separately for the
first launch and warm repeats.

For the transpose, compare the direct and tiled schedules before adding
the cooperative copy. The cooperative versions explicitly author a fill
and a drain in a program. The padded version changes the scratchpad slot
from `t` to `t + t // 16`. The benchmark measures complete implementations,
so timing differences alone cannot identify bank conflicts.
