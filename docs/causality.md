# Which steps can trade places?

Two workers share a sheet of paper. A writes 4 in box `x`. B writes 7 in box `y`. A adds the numbers on the sheet. Can either worker go first and still guarantee 11?

<div id="paper" hidden>
<div class="controls">
<label><input type="checkbox" id="handoff" checked> A waits for B before adding</label>
<button type="button" id="restart">Start over</button>
</div>
<div class="workers">
<div><strong>Worker A</strong>
<button type="button" data-step="write x">Write x = 4<small></small></button>
<button type="button" data-step="add">Add x + y<small></small></button>
</div>
<div><strong>Worker B</strong>
<button type="button" data-step="write y">Write y = 7<small></small></button>
<span id="signal"></span>
</div>
</div>
<div class="sheet" aria-label="Shared memory">
<div>x<b id="box-x">0</b></div>
<div>y<b id="box-y">0</b></div>
<div>Total<b id="box-total">–</b></div>
</div>
<div aria-live="polite" aria-atomic="true">
<p id="run"></p>
<p id="observation"></p>
</div>
<div id="judgment">
<strong id="verdict"></strong>
<span id="explain"></span>
<code id="witness"></code>
</div>
</div>

## Try both orders

Choose **Write x**, then **Write y**, then **Add**. Start over and let B go first. Both runs give 11. The two writes touch different boxes, so they are **independent**. Each write has to happen before the addition that uses it. Those two requirements are the **dependencies**. Preserving them while other steps change places is what we mean by preserving *causality*.

The boxes are the computer’s memory. In this example each worker takes one complete step at a time. Worker A follows its own instructions in order, so it always writes `x` before adding. A needs a signal from B to know when `y` is ready. That signal and the guarantee that A can see B’s number form a **handoff**.

## Take away the handoff

Uncheck **A waits for B before adding**. That resets the sheet. Choose **Write x**, **Add**, then **Write y**. A reads the initial zero in `y` and records 4. B arrives too late. Changing `y` leaves the recorded total untouched.

Start over with the wait still off. Let B go first this time. You can get 11, yet Loopty still reports a conflict. **One correct run leaves other possible orders untested.** The checker names a pair of steps and the box they share. This explanation of a failed check is called a *witness*.

## What Loopty checks

A programmer describes which boxes each step reads and writes. Loopty calls a step an `Event`, a worker an *agent*, and a box a *resource*. Here is the same example in Python.

```python
from dataclasses import replace
from loopty.pipeline.effects import Event, Sync
from loopty.pipeline.execution import ExecutionPlan

x = Event("write x", "A", writes=("x",))
y = Event("write y", "B", writes=("y",))
add = Event("add", "A", reads=("x", "y"), writes=("total",))

handoff = Sync("write y", "add", participants=("B", "A"), resources=("y",))
plan = ExecutionPlan((x, y, add), (handoff,))
plan.check().require()

swapped = replace(plan, events=(y, x, add))
swapped.check().require()

early = replace(plan, syncs=())
print(early.check().witness)
```

The original list records which writes the addition must see. Across workers, listing a write earlier gives no guarantee that it finishes first. Loopty follows each worker’s own order and the handoffs between workers to check whether the required order holds. `replace` keeps the original list as a reference while changing the proposed plan.

The [example generator](../scripts/causality.py) saves Loopty’s checks for both plans and lists the possible turns in this small model. The browser plays out your choices. The numbers illustrate the consequence of an early read. The checker uses only the declared accesses and ordering guarantees. A real computer also needs an implementation of each handoff.

Next, [inspect a copy and a calculation](inspect.md#follow-a-synchronization-edge) or [try changing a handoff](effects.md).
