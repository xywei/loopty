# Execution plans

A schedule describes the implementation of one computation. An execution plan orders calls, copies and waits across computations. A call can lower to [one or several launches](compilation.md). A library call can use a different backend entirely.

## Try a mixed execution

From a checkout, run `python -m examples.execution.mixed`. It copies seven numbers with NumPy, squares them with a compiled C kernel and sums them with NumPy. The answer is 91. The [inspector](inspect.md) shows the plan under **Mixed execution**.

```python
from dataclasses import replace
from examples.execution.mixed import plan, bindings, schedule, square

run = plan.lower(bindings(schedule.split(square.i, 4)))
print(replace(plan, syncs=()).check().witness)
```

The copy writes `x` on the I/O agent. The kernel reads it on the worker. Removing the handoff leaves those accesses unordered. The sum can use the kernel output directly because both execute on the same serial worker.

## Compose two transformations

Suppose we move the copy onto the worker. Program order now covers the handoff. We can remove it.

```python
def colocate(p):
    events = tuple(replace(e, agent="worker") for e in p.events)
    return replace(p, events=events)

def drop_handoff(p):
    return replace(p, syncs=())

serial = plan.transform(colocate, drop_handoff)
serial.check().require()
```

Reversing the two steps fails at `drop_handoff`. Each step has to preserve the conflicting accesses in the original order, even if a recipe constructs a fresh plan. If placement and synchronization must change together, return both edits from one function. To inspect a failing candidate, use `replace` and `check()` directly. Constructing an independent `ExecutionPlan` defines a new reference.

| Change | What to check again |
| --- | --- |
| Split or retag a loop | Verify the generated [scratchpad exchange](cooperative.md), including the barrier before reuse. |
| Move work to a different agent | Rebuild affected barriers and check which participants still communicate. |
| Narrow a fence | Check every conflicting resource along the whole path. |
| Start a copy asynchronously | Order the completion before any consumer or overwrite of the source. |
| Reuse two arrays in one slot | Establish the storage mapping separately and check conflicts on that physical slot. |

The [ordering check](effects.md) handles finite plans with stable named effects. A fusion that changes the visible reads or writes needs a separate equivalence argument. For symbolic loop iterations, use the schedule and storage checks inside the call.

## Bind implementations

The [host adapter](../src/loopty/stdlib/execution.py) accepts C schedules, launch plans and synchronous Python callables by event name. Resource names are keyword arguments. It checks the schedule's argument effects and conservatively rejects potentially overlapping NumPy buffers. It runs calls serially, even when the plan permits concurrency. Callback effects and completion on return are trusted. Two kernels can have identical effects and compute different values. Check numerical equivalence when selecting an implementation.

For a device example run `python -m examples.execution.device` with PyOpenCL and an OpenCL device. The [adapter](../examples/execution/device.py) submits a kernel, waits on `last_event`, downloads the output and calls NumPy. It accepts only the displayed plan.

To add a target, pass a function to `plan.lower`. It receives the checked plan and can return a callable, source code or a target IR. The adapter must implement or reject the declared participants, visibility and completions. The order check alone establishes neither hardware support nor numerical equivalence.

## Join independently authored plans

Use `then` to combine fragments that share resource names. Each event needs a unique name in the combined plan. The fragments retain their original dependence orders. Joining them adds no implicit barrier between agents.

```python
from loopty.pipeline.execution import ExecutionPlan

upload = ExecutionPlan(plan.events[:1])
work = ExecutionPlan(plan.events[1:])
assert upload.then(work).check().witness.resource == "x"
combined = upload.then(work, syncs=plan.syncs)
combined.check().require()
```

A fragment can issue a transfer that a later fragment completes. Run the check on the assembled plan before lowering it.
