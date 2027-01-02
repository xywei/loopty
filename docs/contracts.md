# Can two plan edits run in either order?

Suppose one worker publishes a value to a second worker twice. A developer
removes the early signal. Another removes the late signal. Each version
passes its tests. What happens when you combine the edits?

## Try both routes

The [example](../examples/execution/diamond.py) has three events. The
sender writes `x`. The receiver waits at `ready`, then reads `x` at `use`.

```text
                  ready
                 ↗     ↘
              send ────→ use
```

The receiver runs `ready` before `use`. Either arrow from `send` orders
the write before the read. Try removing both from a checkout.

```python
from examples.execution.diamond import competing_removals
from loopty.stdlib.contracts import compare_orders

base, remove_early, remove_late = competing_removals()
report = compare_orders(base, remove_early, remove_late)
assert report.individually_valid
assert not report.commutes
assert report.forward.failed_step == report.reverse.failed_step == 2
print(report.forward.refusal)  # send -> use on x: unordered read after write
```

Both edits are valid in isolation. Together they remove the last path
protecting `x`. Each failed route keeps the last valid intermediate plan
in `.first`. This lets you inspect what was left after the first edit.

## State a requirement on an edit

Imagine an adapter that needs the ready signal in a particular place.
Give the edit a condition that says which events it expects. Here we
require the receiver to handle `ready` and `use` consecutively in its
own event sequence.

```python
from loopty.stdlib.contracts import Condition, Contract

def receiver_names(plan):
    return tuple(event.name for event in plan.events if event.agent == "q")

receiver = Condition("receiver sequence", receiver_names,
                     lambda names: names == ("ready", "use"))
fact = receiver.establish(base)

drop = Contract("drop late signal", remove_late, preserves=(fact,))
edited = base.transform(drop)
assert fact.refresh(edited) is fact
```

The edit changes the arrows but keeps the receiver's event names in the
same order. We can reuse the receiver check. The [ordering check](effects.md)
still runs because it depends on the arrows too.

| Argument | When the condition must hold |
| --- | --- |
| `requires` | On the input, before running the edit |
| `ensures` | On the checked result |
| `preserves` | On both, with a fresh check if the observed inputs change |

Each argument accepts a tuple of conditions or evidence from earlier checks.
Compose contracts with other edits using [`plan.transform`](execution.md).
Use a single edit for changes that must happen together, such as moving
a reader and replacing its synchronization in one step.

## Choose the comparison

Two edits can both succeed in either order but leave different plans.
For example, the last worker assignment wins.

```python
from dataclasses import replace
from loopty.pipeline.effects import Event
from loopty.pipeline.execution import ExecutionPlan

one = ExecutionPlan((Event("fill", "p", writes=("x",)),))

def assign(agent):
    def change(plan):
        event, = plan.events
        return replace(plan, events=(replace(event, agent=agent),))
    return change

a, b = assign("a"), assign("b")
comparison = compare_orders(one, a, b)
assert comparison.forward.result.events[0].agent == "b"
assert comparison.reverse.result.events[0].agent == "a"
assert not comparison.commutes

def writes(plan):
    return tuple(e.writes for e in plan.events)

assert compare_orders(one, a, b, observe=writes).commutes
```

The two routes agree on which resources are written. If placement matters,
use the default exact comparison. For a comparison of symbolic loop orders
or storage slots, see [schedule laws](laws.md).

## Technical scope

[`compare_orders`](../src/loopty/stdlib/contracts.py) validates the source
and applies each step through `ExecutionPlan.transform`, retaining the source
reference across edits. Use deterministic edits without side effects. Each
edit can run twice. The comparison records `ValueError` refusals from either
step and propagates other exceptions. An invalid starting plan raises before
either route. Two refusals never count as agreement.

By default `commutes` requires equal final plans, including event and edge
order and the reference. With `observe` it compares only the returned
observations. Both routes must still pass all intermediate checks. This
covers one finite plan under the declared effects. Numerical equivalence
and hardware support need separate evidence.

A `Condition` has an observation and a predicate. The observation selects
a flat immutable tuple of event records, synchronization edges or strings.
The predicate receives only that tuple and must return `True` to pass.
`Evidence.reusable(plan)` compares the current tuple with the stored one,
including order and duplicates. `refresh` returns the same evidence when
they match. Otherwise it checks the new tuple and returns fresh evidence
or raises. There is no global cache or lookup by condition name.

Keep predicates pure. If a capability or configuration affects an answer,
include its identity in the observed tuple or establish a new condition.
A predicate that reads mutable state behind the scenes violates the reuse
assumption. Selecting just event names can establish their order. To check
agent assignment or memory effects, select the event records themselves.

## Related runtime, proof & numerical contracts

Execution-plan contracts (`Condition`, `Contract`, `compare_orders`) sit beside
Loopty's kernel- and pipeline-level contracts:

- **Call-time contracts (`CheckedCallGate` & `RuntimeBoundsChecker`)**: Enforce
  shapes, `.assume(...)` size conditions, typed index arrays (`Fin[m]`,
  `Distinct[Fin[m]]`), and vectorized multi-D/ragged runtime bounds across all
  C, LIR, `StageBundle`, and AOT wrappers. `assumptions_of(schedule)` lists
  [what a call has to keep](verification-and-numerics.md#what-a-call-has-to-keep)
  and who checks it.
- **Proof-backed disjointness & MPI contracts**:
  `DisjointWriteContract.from_lean_witness(...)` requires compiler-generated
  SHA-256 `LeanProofWitness` tokens under `lanky >= 0.18.0`'s absorbing-`REFUTED`
  lattice, and MPI schedules enforce semantic `RankInvarianceObligation` checks.
- **Numerical & FFI contracts**: Cross-stage `PrecisionBudget` propagation
  (`StageBundle(..., target_tol=...)` / `propagate_precision_budget`),
  compile-time cancellation linting (`lint_numerics` /
  `Schedule.check_cancellation()`), multi-backend differential testing
  (`loopty.testing.check_backends_agree`), and typed `@loopty.foreign` FFI
  effect contracts (`reads`/`writes`/`in_out`, `thread_safe`, `pure`).

See [Soundness, precision & numerics](verification-and-numerics.md),
[Lean checks](lean-checks.md), and
[AOT libraries, `StageBundle`, wheels & FFI](aot.md).
