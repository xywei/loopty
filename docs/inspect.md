# Inspect a schedule

A Jacobi stencil reads two neighbours from the preceding time step. Try **Tile** to find a read that happens too soon. Compare **Skew then tile** to see how shifting each row before tiling changes the evidence.

<div id="report" aria-live="polite"></div>
<label>Open a local JSON report <input id="local" type="file" accept=".json"></label>
<p id="error" role="alert"></p>

## Follow a recipe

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

Omit `--json` for terminal output. Open the JSON above to view it locally in your browser. The viewer reads the file on your device. Reload to restore the [stencil example](../examples/stencil_skew.py).
