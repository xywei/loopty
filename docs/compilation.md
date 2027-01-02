# From Python to device launches

A `@kernel` defines a computation — either an atomic loop nest or a multi-stage composition calling sub-`@kernel`s. A launch is one invocation of generated device code. The number of source functions and the number of launches can differ in either direction.

If you have tried [your first computation](first.md), follow one value
through the two versions below. The first loop writes it, and the second
loop reads it. Can one device launch run both loops? The
[compilation diagram](glossary.md#compilation) shows where that decision
fits between the Python definition and a run on actual arrays.

## Inspect a program

The [flux example](../examples/fusion.py) computes an intermediate array, then reads neighbours from it to form a derivative. Start in a checkout.

```python
from examples.fusion import burgers_rhs as p
from loopty import Schedule
from loopty.pipeline.launches import launch_plan

s = Schedule(p, target="opencl")
one = launch_plan(s)
two = launch_plan(s, after=p.flux)

for plan in (one, two):
    for launch in plan.launches:
        print(launch.name, launch.instructions, launch.barriers)
    print(plan.code)
```

| Plan | First launch | Second launch | Intermediate |
| --- | --- | --- | --- |
| `one` | Flux and divergence in separate loops | None | Global array |
| `two` | Flux | Divergence | Global array retained across launches |

Both versions use one Loopy translation unit and one host entry point. To execute the second version on a PyOpenCL command queue, call `run = two.compiled(queue)`, then `run(u=u, rhs=rhs)` with matching device arrays. The generated host code allocates the temporary and passes the first event as a prerequisite of the second launch. `run.last_event` tracks completion. Separate launches incur dispatch and intermediate storage costs.

One launch can still have several loops, and independent calls can run [side by side](beside.md) on separate work groups of one launch. [Fusion](../examples/fusion.py) aligns iterations of different loops. [Storage contraction](storage-plans.md) reuses temporary slots. A [work-group barrier](cooperative.md) orders local memory accesses inside a launch. A launch boundary orders complete phases across groups.

## Split a single kernel

```python
from __future__ import annotations
from lanky.prelude import Real
from loopty import Arr, Fin, Schedule, kernel
from loopty.pipeline.launches import launch_plan

@kernel
def chain(x: Arr[Fin[n], Real], a: Arr[Fin[n], Real],
          b: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in x.dom:
        a[i] = x[i] + 1
    for j in a.dom:
        b[j] = a[j] * 2
    for t in b.dom:
        y[t] = b[t] - 1

s = Schedule(chain, target="opencl")
plan = launch_plan(s, after=(chain.a, chain.b))
assert len(plan.launches) == 3
```

Here `a` and `b` are caller-provided output buffers. A cut after a single-writer array means after its writing loop. This kernel illustrates launch boundaries. Its pointwise arithmetic would usually favor fusion.

## Compilation stages

1. **Trace.** Loopty runs the Python body on symbolic arguments. [Program composition](../src/loopty/ir/compose/__init__.py) gives the calls a common term with typed arrays, loop domains and guarded statements.
2. **Schedule.** Loopty builds a [Loopy translation unit](../src/loopty/backends/lower/__init__.py). Expression transforms can change the term and rebuild the lowering. Loop and storage transforms update the implementation alongside dependency checks and evidence.
3. **Partition.** Optional boundaries separate complete phases. [The launch planner](../src/loopty/pipeline/launches) inserts global barriers, then reads the ordered calls, instruction identifiers and local barriers from Loopy’s linearization. It checks that the requested instruction groups appear in the expected launches and that each launch has a generated program.
4. **Build and execute.** Loopy generates code. The [compiled call](../src/loopty/backends/compiled/core.py) binds concrete arrays, checks contracts, and submits work to the device. The launch list describes the computation. Runtime validation may enqueue additional work.

## What a build rests on

isl decides most of what a kernel owes: every access in bounds, every read of its
own arrays after a write. A fact isl cannot decide is *undecided*, and it keeps the
reason: not affine, a limit on isl's steps (`Cause.TIME_LIMIT`), an exception and its
message, or no solver. That limit is a count of isl's operations, 1,500,000 for a
question unless `LOOPTY_ISL_MAX_OPS` says otherwise, and no clock. A fast machine and a
slow one give the same answer.

Plain `@kernel` definitions stay strictly inside the **ISL-decided** polyhedral
fragment (raising `NonPolyhedralError` on non-polyhedral constructs unless
`@kernel(non_polyhedral=True)` is explicitly declared). A build that rests on an
undecided fact warns once with its source line (`UndecidedFact`) by default. Enable
strict refusal with `LOOPTY_STRICT=1` / `LOOPTY_STRICT_SOUNDNESS=1`, a `with strict():`
block, `Schedule(..., strict_soundness=True)`, `Schedule.strict_soundness()`, or
`strict_soundness=True` on compile calls:

```python
from loopty import strict, waive

with strict():
    with waive("definedness:gather:t", reason="idx is a permutation"):
        call = Schedule(gather).compiled()
print(call.basis)  # the facts nobody proved, and why each was accepted
```

`waive` (or the fluent `Schedule.waive(name, reason=...)` method) accepts one fact, by the name the warning gives. A fact that is only
information is never warned of. An access that a compiled call checks on its
arguments is one of these. Code handed out as text makes no such check, so there the
build rests on it.

`loopty.verify.decided.basis_of(kernel)` answers without a
build. `python scripts/undecided_facts.py library` lists the undecided facts of the
library, and `examples` those of the examples.

## Current limits

Inspection supports C and OpenCL schedules. Explicit cuts support an original OpenCL schedule, at a call or a single-writer array. The planner refuses a cut through a shared loop, an empty phase, or a temporary that cannot survive the boundary. It also refuses conditional host launches and dynamic host loops. The plan records static program structure. It supplies neither an equivalence proof for arbitrary partitions nor a performance prediction.

The [simulated accelerator](adapter.md) illustrates a separate lowering path. An external adapter can consume [tile footprints](footprints.md) and [transfer records](hardware.md) and supply its own instructions. That example supports a particular kernel and a simulated device.

## Compose launches with other work

Use an [execution plan](execution.md) to connect generated calls, transfers, library calls and waits. Inspect `launch.events` for the static order of loop entries, instructions, barriers and loop exits inside a call.
