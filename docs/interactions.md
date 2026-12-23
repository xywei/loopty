# When do two changes work together?

Suppose you cut a sheet of graph paper into strips of four rows and eight columns. Does cutting rows first give the same result as cutting columns first? The answer depends on what you compare. The final rectangles can agree even when the list of cuts differs.

Run the examples below in order in a [development checkout](setup.md).

## Bind an edit to a handle

A handle identifies part of a computation. Pass it to an ordinary Python function together with the current schedule. Here the same function applies to either axis of a transpose.

```python
from examples.reshape_layouts import transpose as k
from loopty import Schedule
from loopty.schedule.order import compare_order
from loopty.stdlib.transforms import at, compare_transforms, preserving

base = Schedule(k)

def split_by(n):
    return lambda s, axis: s.split(axis, n)

rows = at(k.i, split_by(4))
columns = at(k.j, split_by(8))
keep_order = preserving(rows, order=compare_order)

by_row = keep_order(base)
print(by_row.history)
```

[Handles](selection.md) can select arrays and expressions too. The operation resolves the handle against the schedule at the moment of use. A split consumes its original loop handle. Use `k.i.inner` or `k.i.outer` to work on the pieces.

The callback receives the whole schedule. A handle expresses your choice of region. It gives no guarantee that a Python callback touches only that region. Use pure callbacks and choose the observations that matter.

## Check both routes

```python
pair = compare_transforms(base, rows, columns, order=compare_order)
assert pair.commutes
assert pair.forward.result.history != pair.reverse.result.history

conflict = compare_transforms(base, rows, rows, order=compare_order)
assert conflict.individually_valid
assert conflict.forward.failed_step == 2
print(conflict.forward.refusal)
```

Each route starts from the same source and retains its first successful step. The two distinct splits commute for [serial statement order](laws.md). Repeating the row split fails because the second edit still asks for the original loop.

| Result | Interpretation |
| --- | --- |
| `pair.report is None` | An edit failed. Inspect the route's `failed_step` and `error` for any witness. |
| `pair.report.equal` | All selected observations agree on these endpoints. |
| `pair.report.equal` is false | Inspect `pair.report.results` to find the differences. |

Each named check follows the [comparison protocol](observations.md). An unsupported endpoint comparison raises its original error. Edit refusals include `ValueError`, `IllegalCast` and `IllegalRewrite`. A change rejected by `preserving` raises `Changed` with its comparison report. Wrap a [composed recipe](composing.md) to check its endpoints, or wrap each step separately to constrain intermediate schedules.

## Reuse support calculations

```python
from loopty.stdlib.observations import SupportIndex

index = SupportIndex(by_row.facts())
updated = index.refresh(columns(by_row).facts())
assert updated.reused == set(index.support)
for key, verdict in updated.support.items():
    print(key, verdict.effective, verdict.under)
```

The first split already has ledger entries. Adding a second split keeps those entries and creates new ones. The index can reuse Lanky's existing assessment of their strength and assumptions.

A removed or replaced fact invalidates its old assessment and the assessments of its transitive dependents. This includes a replacement with the same ID. A newly supplied missing premise also forces a fresh calculation. The index tracks changes to runtime check scope and heuristic trust. See `updated.invalidated` for the old assessments it discarded.

This saves work when reading a ledger. The schedule still performs all its normal checks. A cached assessment can say **assumed** or **refuted**. Reuse gives no extra proof strength.
