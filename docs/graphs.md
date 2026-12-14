# One exchange, three graphs

Four workers swap numbers in pairs. Worker **b** needs the number from **a**. Why might it also wait for **c**?

<label>Open a local report <input id="open-graphs" type="file" accept=".json"></label>
<button id="restore-graphs" hidden>Restore exchange</button>
<p id="graph-error" role="alert"></p>
<div id="portable" hidden></div>

<div id="graphs" hidden>
<div class="modes" role="group" aria-label="Graph view">
<button data-graph="values">Values</button>
<button data-graph="execution">Execution</button>
<button data-graph="derivations">Derivations</button>
</div>
<label>Plan <select id="variant"></select></label>
<p id="question"></p>
<div id="network"><svg aria-hidden="true"></svg></div>
<div id="reading" aria-live="polite"></div>
</div>

## Follow one number

Select **Receive b** in **Values**. The arrows follow numbers from sender to receiver. Worker a puts 0 in its slot, a place to hold the number until b reads it. Each pair exchanges values independently.

Keep that selection and switch to **Execution**. An arrow now means “must finish before.” With the group barrier, every worker waits for every send. Select **Direct links** in the plan menu. Worker b waits for a’s number and for its own earlier send. The other pair can progress independently. Four handoffs plus four arrows for the workers’ own order give eight execution arrows.

## Find the longest wait

Each step has an illustrative cost in ticks. The **critical path**, shown in purple, is the longest chain of ordered steps. Under the group barrier, sending from c takes five ticks and receiving at b takes four more. Direct links remove that dependency. The longest chain now takes seven ticks. These costs assume all ready workers can run together. They illustrate a scheduling constraint, without predicting hardware speed.

## Compare two routes

In **Derivations** each node is a plan. Each arrow changes which senders a pair waits for. Try switching a and b to direct links first, then c and d. Reverse the edits. The paths meet in a **diamond** because both checked routes reach the same plan. Intermediate plans describe ordering guarantees. A device would need a way to realize those guarantees.

Select **Drop a → b** and switch back to **Execution**. The dashed line marks the missing handoff. The checker gives a *witness*, the write and read of the same slot that can now occur out of order.

The [example generator](../scripts/graphs.py) checks both routes and simulates the [neighbor exchange](instructions.md#swap-neighbors) on one input. The value graph shows the intended transfers even when a plan fails. Only accepted plans have simulation results. [Try two workers by hand](causality.md) or [inspect another plan](inspect.md).

## Inspect your own work

From a checkout, export a kernel, a schedule or an execution plan. The [exporter](../scripts/graph_report.py) collects schedule evidence, which may run examples. Use trusted Python inputs.

```python
from examples.execution.mixed import plan, schedule, square
from scripts.graphs import export_graphs

export_graphs(square, "kernel.json")
export_graphs(schedule.split(square.i, 4), "split.json")
export_graphs(plan, "plan.html", costs={"copy": 2, "square": 4, "sum": 1})
```

Open the JSON above to explore a node and its immediate neighbors. Follow an incoming or outgoing edge, or use the node menu to jump between disconnected parts. The selected operation carries across **Values** and **Execution**. The HTML file includes the same local viewer and works offline. Both formats contain names, descriptions and saved evidence. The viewer displays the supplied report without rechecking it.

* **Values** connects variables to their readers and writers. A variable can cover many array elements. These edges alone cannot tell which assignment produced a particular element.
* **Execution** shows explicit Loopy instruction dependencies for buildable schedules before code generation. Loops can introduce additional ordering. For execution plans it shows consecutive operations on each agent and declared synchronization edges. Supply nonnegative integer costs for every synchronous event to see one critical path on a valid plan. Asynchronous plans omit timing.
* **Derivations** follows recorded schedule steps and supporting facts. For an execution plan it shows the reference order, candidate and check result. A single plan retains no history of intermediate edits.

Use `graph_report(obj)` from `scripts.graphs` to obtain the same data as a Python dictionary. For generated launches and barriers, open the [schedule inspector](inspect.md).

[Step 07](step-07.md) shows all three views for a single sensor reading.
Select **Distributed input** and advance one event to follow a transfer.
