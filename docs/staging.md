# Overlap copies with computation

Imagine a kitchen with three trays. A cook fills the next tray while
someone else serves from an earlier one. Each tray needs two handoffs.
The food must be ready before it is served, and service must finish
before the cook refills the tray.

In [the fused product](../benchmarks/fixtures/fused_output.py), a team of GPU threads copies input data into
a small shared **scratchpad**. The team uses the data for arithmetic,
then reuses the space. One **panel** is the data needed for one step.
A **slot** is the space for one panel. Each thread contributes a part of
the copy and may need a part copied by a neighbor.

## Follow one slot

A three-stage rotation lets the team start two more copies before it
waits for the first. Think of a tick as a pass through a loop. Its
duration depends on the work and how long the wait takes.

| Tick | Start a copy | Wait for and read | What must finish before the next copy? |
| ---: | --- | --- | --- |
| 0 | Panel 0 into slot 0 | — | — |
| 1 | Panel 1 into slot 1 | — | — |
| 2 | Panel 2 into slot 2 | Panel 0 in slot 0 | Reading slot 0 |
| 3 | Panel 3 into slot 0 | Panel 1 in slot 1 | Reading slot 1 |
| 4 | Panel 4 into slot 1 | Panel 2 in slot 2 | No more copies |
| 5 | — | Panel 3 in slot 0 | — |
| 6 | — | Panel 4 in slot 1 | — |

Run the checks on a CPU with Loopty installed. Start by naming the
number of stages, the physical space and the number of panels to process.

```python
from loopty.stdlib.staging import Rotation

ring = Rotation(stages=3, slots=3)
plan = ring.plan(5)
plan.check().require()
assert ring.wait_depth == 2
assert ring.read_slot(2) == ring.read_slot(5) == 0
assert ring.release_barrier
```

The rotation creates an [execution plan](execution.md). An asynchronous
copy starts work and returns before it has necessarily finished.
A wait completes that work for the thread that issued it. The barrier
that follows makes the result visible to other threads. A second
barrier makes every reader finish before any thread starts the next
copy.

```text
Writer    copy 0 → copy 1 → copy 2 → wait 0             copy 3
                                       │                   ↑
                                       └──→ read 0 ────────┘
Reader                                     slot 0
```

The two arrows between roles represent guarantees of the barriers.
Remove the return arrow to see which read and write could collide.

```python
from loopty.stdlib.synchronization import substitute

edge = next(e for e in plan.syncs if e.before == "ring/read/0")
try:
    plan.transform(substitute((edge,)))
except ValueError as error:
    print(error)
    assert "ring/scratch[0]" in str(error)
    assert "write after read" in str(error)
else:
    raise AssertionError("the overwrite should be rejected")
```

## Can we use one fewer barrier?

Give the team a fourth slot and keep the same three stages. Panel 3
can land in slot 3 while other threads finish reading slot 0. Before
copying panel 4 into slot 0, every thread passes the barrier that
precedes reading panel 1. That barrier already protects the read of
panel 0. We can omit the barrier immediately after each read.

```python
spare = Rotation(stages=3, slots=4)
assert not spare.release_barrier
other = spare.plan(5)
other.check().require()
edge = next(e for e in other.syncs if e.before == "ring/read/0")
assert edge.after == "ring/copy/4"
```

Both rotations use one issue group per tick. The fused CUDA loop
commits empty groups while draining, which lets the final waits complete
the remaining copies. The model records the real copies and their
completion events. It assumes each barrier has the declared participants
and visibility, each read finishes synchronously, and all threads take
part in the same loop. The check covers the finite sequence supplied to
`plan`. It cannot verify that a hand-written kernel realizes those edges
or measure whether copies actually overlap arithmetic.

## How much work fits at once?

Extra slots occupy scratch space. The 64 × 64 example in the fused product uses
two rectangles per panel, each with 512 doubles. One extra slot costs
8,192 bytes per block. A **block** is the unit of work the GPU assigns
to one processing unit, called a streaming multiprocessor (SM).
If that extra slot reduces the number of blocks that fit together,
saving a barrier might still cost time.

Estimate an upper bound by dividing each per-unit capacity by what one
block needs and rounding down. The smallest answer wins. For instance,
try these hypothetical capacities with the measured register counts
from [the GPU measurements](device-runs/step04-gpu.csv).

| Choice | Threads per block | Registers per thread | Scratch per block | Blocks by threads | By registers | By scratch | Upper bound |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `small` | 128 | 64 | 24 KiB | 16 | 8 | 8 | 8 |
| `four` | 128 | 126 | 32 KiB | 16 | 4 | 6 | 4 |
| `wide_three` | 128 | 216 | 36 KiB | 16 | 2 | 5 | 2 |

From a checkout, reproduce the last row.

```python
from benchmarks.fixtures.fused_output import OPTIONS, residency

report = residency(
    OPTIONS["wide_three"],
    registers=216,
    threads_per_unit=2048,
    registers_per_unit=65536,
    shared_per_unit=192 * 1024,
)
assert report.blocks == 2
assert [r.name for r in report.limiting] == ["registers"]
assert report.fraction == 0.125
```

Two blocks of 128 threads use 256 of the 2,048 available thread slots.
This gives a 12.5% **occupancy** ceiling under these assumptions. Each
block can still perform substantial work. The number gives no direct
prediction of throughput.

When running `fused_output.py` with `--gpu`, inspect `resources` for each candidate.
The example reads the loaded kernel's register count and adds static
and dynamic shared memory. `blocks_per_sm_bound` uses the available
device limits. `unknown` lists missing capacities. When available,
`driver_blocks_per_sm` gives the CUDA driver's separate answer for the
same kernel and launch parameters. Allocation rounding, reserved space
and constraints omitted from the model can lower actual residency.
Only a timed run can settle which schedule wins.

## Adapt the model

- Supply your own [resources and limits](resources.md) to
  `loopty.stdlib.resources.occupancy(demands, limits, active=workers)`.
  Each demand counts the integer units charged to one block. All resource
  scopes should name the same capacity owner. Choose the resource whose
  fraction you want to report with `active`. A missing active limit leaves
  that fraction unknown.
- To combine two rotations with `ExecutionPlan.then`, give each a distinct
  `name`. Use the same `loopty.stdlib.physical.View` for a shared allocation
  and give offsets in whole, equal-sized panels. The combined check sees
  any overlapping slot use. The two agents represent the writer and reader
  roles of a team. Independent teams need explicit handoffs when they
  exchange data.
