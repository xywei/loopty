# Program a mesh of workers

Picture 77 desks arranged in seven rows and eleven columns. Each person
starts with a number. They can send it to the next desk on the right or
the desk below. Each person adds their number to the numbers received.
A missing neighbour contributes zero.

```text
  1 ──→ 2 ──→ 3
  ↓     ↓     ↓
  4 ──→ 5 ──→ 6      The worker holding 5 computes 5 + 2 + 4 = 11.
```

This is a **stencil**, a computation that reads the same pattern of nearby
values at each position. The [mesh simulator](../examples/accelerator/mesh.py)
implements it with two kinds of point-to-point communication. It has no
global barrier, wraparound link or shuffle instruction.

## Run both implementations

Run `python -m examples.accelerator.mesh` from a development checkout or try
a smaller mesh in Python.

```python
import numpy as np
from examples.accelerator.mesh import blocking, mesh, queued, simulator

target = mesh(2, 3)
x = np.arange(1.0, 7.0).reshape(2, 3)
plan = blocking(target.group, x.shape)
candidate = plan.transform(lambda _: queued(target.group, x.shape))

for version in (plan, candidate):
    print(version.lower(simulator(target, x)))
    # [[ 1.  3.  5.]
    #  [ 5. 11. 14.]]
```

In both implementations the original input stays intact. Each row has a
bank of scratchpad slots for messages from the north and a second, smaller
bank for messages from the west. The leftmost worker has no western
neighbour. Eleven workers therefore need just ten west slots. The first
row has no messages from the north. A [physical view](physical-effects.md)
names the bank, row and offset so the checker sees the same resource at
both ends of each message.

| Implementation | Sender | Receiver | Events on a 7 × 11 mesh |
| --- | --- | --- | --- |
| Blocking | Write the slot | Read it after the handoff | 136 sends + 77 additions |
| Queued | Start the transfer | Wait for completion before reading | 136 sends + 136 waits + 77 additions |

Both use 136 directed links. The queued version can issue more work
before completing a send. These event counts tell us nothing about
which version would run faster on a physical device.

## Separate ordering from connectivity

Try two different failures, continuing the example above.

```python
from dataclasses import replace

missing_signal = replace(candidate, syncs=candidate.syncs[1:])
print(missing_signal.check().witness.reason)  # unordered completion

missing_wire = replace(target, links=target.links - {("0,0", "0,1")})
assert candidate.check().ok
try:
    candidate.lower(simulator(missing_wire, x))
except ValueError as error:
    print(error)  # missing direct link 0,0 -> 0,1
```

The [execution plan](execution.md) checks ordering of declared accesses.
Its reference survives the change from blocking to queued transfers.
The [topology](../src/loopty/stdlib/topology.py) checks whether the device
can carry each signal directly. A route through a third worker would need
its own forwarding instructions and waits.

## Adapt the example to another device

1. Give each worker a name in a [Group](instructions.md). Supply a
   `Topology(group, links)` with directed pairs of worker names. Define
   overlapping subgroups if several different groups can cooperate.
2. Supply each [Instruction](instructions.md) with an effect builder.
   Use [Space](hardware.md) for capacities and `View` for physical addresses.
   Declare completion of each asynchronous operation and identify the data
   each signal makes visible.
3. Pass the target adapter to `plan.lower`. Call `target.require_direct(plan)`
   if each signal uses one wire. Hardware with a collective barrier can
   supply a different implementation check.
4. Verify the instructions against the reference kernel. Here the simulator
   accepts only the two displayed expansions and compares each result to a
   typed Python stencil in [tests](../tests/test_mesh.py). Each expansion
   is written by hand. The checks cover the declared ordering and physical
   links. Arithmetic equivalence is tested on finite inputs.

For a device with reusable slots and explicit DMA, see the
[two-buffer example](adapter.md).
