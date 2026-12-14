# Inspect a schedule

A Jacobi stencil reads two neighbours from the preceding time step. Try **Tile** to find a read that happens too soon. Compare **Skew then tile** to see how shifting each row before tiling changes the evidence.

<div id="report" aria-live="polite"></div>
<label>Open a local JSON report <input id="local" type="file" accept=".json"></label>
<p id="error" role="alert"></p>

## Follow a recipe

Use **Back** and **Next** to walk a recipe. Highlighted names appear in just one of the two loop lists. The panel counts changes by fact ID. Open the final evidence below to read assumptions and status. A refusal keeps the last successful step available.

The tree groups recipes by the steps shown in their histories. Collapse the skew step to hide both **Skew** and **Skew then tile**. Select a recipe to see its own evidence. A refused step can leave no completed schedule, so its branch may have no recorded history.

Select **Skew then tile** and open the first fact. Follow **Same fact ID in Skew** to compare its support there. When a prerequisite appears in the same report entry, **Requires** opens it. Shared labels and IDs help navigate the report. Check each row’s status and assumptions separately.

The step names in the selected history link to the [operation table](elements.html). The table covers a subset of operations.

## Read the result

**Checked** means the recipe returned a schedule and passed the rewrite gate at the tested threshold. **Blocked** means the gate found an evidence issue. **Refused** means a step failed. Buildability is a separate static check. The rows cover schedule changes. The original may have no rows here. Use `lanky check` on the kernel for its source obligations.

Expand a row to compare its recorded status with its effective support, including assumptions. A tested equality is still a test. This view neither compiles nor times the displayed plans.

## Inspect your own recipes

From a development checkout, copy [the recipe file](../scripts/stencil_recipes.py), define `base` and a dictionary of `recipes`, then run the [inspector](../scripts/inspect_recipes.py) on trusted Python only. Importing the file executes it, and collecting evidence may run examples.

```sh
uv run python -m scripts.inspect_recipes scripts/stencil_recipes.py --json > report.json
```

A recipe can be a callable or a tuple of callables. Use `(skew, tile)` to capture the state after each edit. A tuple with one edit needs a trailing comma. To reproduce just one branch, run

```sh
uv run python -m scripts.inspect_recipes scripts/stencil_recipes.py --only "Skew then tile"
```

Omit `--json` for terminal output. Open the JSON above to view it locally in your browser. The viewer reads the file on your device. Reload to restore the [stencil example](../examples/stencil_skew.py).

## Read a launch timeline

Select **Original**, then **Skew then tile**. Under **Static launch order**, compare the loops around instruction `S0`. Each numbered section is one host call. Within a call the viewer shows loop entry and exit, instructions and barriers in backend order. A barrier lists the synchronization scope and, where available, the memory it fences. This is a static listing. A loop body appears once regardless of its trip count.

Add `--timeline` to the inspector command to generate target code for buildable schedules. The report omits the generated code. A backend refusal leaves the recipe’s evidence intact. For a [launch plan](compilation.md) with explicit cuts, use `launch_report(plan)` from `scripts.inspect_recipes` and save its result as JSON.

## Follow a synchronization edge

Select **Mixed execution** above, then compare **Missing synchronization**. These examples are independent of the stencil. The `io` agent writes `x` and the `worker` agent reads it. Without the `copy → square` edge, the worker can read before the copy finishes.

To inspect a declared execution plan from a script, export the [mixed execution example](../examples/execution/mixed.py) from the checkout.

```python
import json
from pathlib import Path

from examples.execution.mixed import plan
from scripts.inspect_recipes import execution_report

Path("events.json").write_text(json.dumps(execution_report(plan)))
```

Open `events.json` above. To include several plans alongside your schedules, define an `executions()` function returning a dictionary of names to plans in the recipe file and pass `--json --timeline`.

Each row follows one agent in program order. Select an event to inspect reads, writes, completions and synchronization edges. Select an edge to jump to the other endpoint and compare the resources it accesses with the scope of the edge. A control-only edge carries no memory visibility.

The Python exporter runs `plan.check()` on the declared effects. The browser displays the saved result without verifying it. Use a trusted report or regenerate it from a trusted source.

The reference order shows the original sequence used to check conflicting accesses. After a transform, compare that sequence with the current rows by agent. When the check fails, the viewer highlights the events in the witness. The checker relies on the declarations. Inspect generated barriers separately with the launch timeline.
