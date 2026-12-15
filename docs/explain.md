# Explain one schedule

A schedule can move a computation, replace its formula or reuse space
where an earlier answer lived. Pick one iteration and follow it through
the edits. The report uses the index maps that Loopty checked when the
schedule was built.

## Follow an answer

Take the matrix product from [Step 6](step-6.md). Run the following
from a [development checkout](setup.md). The matrices have four output
rows and 24 output columns. Indices start at zero.

```python
from examples.steps.step_6 import dense, panels, two_passes
from loopty import Schedule

both = Schedule(dense).rewrite(dense.Y, by=two_passes, keep=("V",))
plan = panels(both)
path = plan.explain(of=dense.Y, point={"i": 3, "j": 13},
                    sizes={"m": 4, "n": 24})
print(path)
assert path.steps[-1].coordinates == {"j.outer": 1, "i": 3, "j.inner": 5}
```

`of` selects an operation by what it writes. You can leave it out for
a single statement. `point` uses the names of the original loop indices.
For example, a transpose at `i=3, j=13` might write `out[13,3]`.
Supply the loop indices in that case too.

Read the coordinates from left to right, starting at the outermost loop.
Here are the rows in which the coordinates of this answer change.

| Visit | First loop | Second loop | Third loop |
| --- | --- | --- | --- |
| Original | row 3 | column 13 | |
| Split into panels of eight | row 3 | panel 1 | position 5 |
| Visit panels first | panel 1 | row 3 | position 5 |

Dividing 13 by 8 gives 1 with remainder 5. The split has given the column
two coordinates. The interchange lets us finish an entire panel before
moving on. A later edit can change *when* the answer gets its inputs
even if it leaves all three numbers alone.

## Who else uses this storage?

The intermediate matrix `V` is only needed eight columns at a time.
`contract` gives each value a slot in a smaller temporary array.
Try following one of those values instead.

```python
from examples.steps.step_6 import dense, panels, two_passes
from loopty import Schedule

both = Schedule(dense).rewrite(dense.Y, by=two_passes, keep=("V",))
plan = panels(both)
path = plan.explain(of=plan.V, point={"r": 2, "j": 13},
                    sizes={"m": 4, "n": 24})
print(path)
life = path.lifetime
assert life.slot == [2, 5]
assert life.previous == [2, 5] and life.next == [2, 21]
assert life.readers == 4
```

```text
                         slot [2, 5]
            ┌────────────┬────────────┬────────────┐
Occupant    │  V[2, 5]   │  V[2, 13]  │  V[2, 21]  │
            └────────────┴────────────┴────────────┘
                         ↑            ↑
                     write 13     reuse for 21
                         └─┬──────────┘
                           ↓
             Y[0,13] → Y[1,13] → Y[2,13] → Y[3,13]
             first reader                   last reader
```

Four output rows consume this value. Every one must finish reading it
before the write of column 21. Moving that write earlier could corrupt
an answer. Change `n` to 16 and the final occupant disappears. Change
`n` to 17 and the query fails because this schedule assumes complete
panels. A slot identifies a location in the window, measured in elements.
Its address in bytes depends on the eventual memory layout.

## Using the result in a tool

`path.to_dict()` returns standalone JSON-compatible data. The first
entry in `steps` represents the original schedule. Later entries record
the edit, ordered coordinates, tags, description and newly recorded
schedule facts as pairs of kind and status. An introduced temporary has
no coordinates before its first write exists. For a rewrite's mathematical
evidence, inspect `plan.facts()` separately. That operation may evaluate
the supplied example.

The report describes the represented statement domain. A data-dependent
guard can still skip an iteration. A vector or parallel tag does not
impose a serial order between lanes. Select a surviving statement with
stable identity across edits. To follow a substituted value into multiple
readers, use [correspondence](coordinates.md).

A lifetime is available for a contracted temporary with one exact writer
in a serial schedule. The query combines affine accesses, the slot map and
the schedule's logical order. It counts distinct reader iterations, even
when a single iteration reads the same cell twice. The first and last
reads bound the interval for this value. This is a schedule-level interval.
The machine may allocate registers differently or eliminate the temporary.

## Turn the report into a walkthrough

[Step 6](step-6.md) lets you scrub through the schedule of three
values that occupy one slot. Select `V` at column 13 and choose
**Result**. Its first reader uses row 0 and its last reader uses row 3.
Change the column to 21. The same slot now holds the next value.

To make your own from a checkout, put a `walkthrough()` function in
your runnable Python file. Yield one explanation per interesting point.
Here is the pattern used for a packed matrix product.

```python
from benchmarks.fixtures.packed_product import packed_product

def walkthrough():
    plan = packed_product(7, 35, 9, 4, 8, 4, 3).schedule
    for i, j in [(0, 0), (4, 32), (6, 34)]:
        yield plan.explain(point={"i": i, "j": j},
                           sizes={"m": 7, "n": 35, "k": 9})
```

Keep your example's kernel and schedule definitions in that same file
for a standalone download. The exporter loads Python, so give it only
programs you trust. Try the complete example first.

```sh
python -m scripts.walkthroughs benchmarks/fixtures/packed_product.py -o lesson.html
```

Open `lesson.html` locally. It includes the coordinate diagram, the
recorded checks, storage lifetimes where available, and the original
Python program. You can share that HTML file by itself. The diagram
uses saved results and needs no Python installation to view.

The documentation uses the same generator. From a checkout run
`python -m scripts.walkthroughs` to refresh the data when changing a
featured program. The site build verifies that the source digest
matches the published trace.

## Show workers as well as loops

A program can also supply `timelines()` yielding pairs of a title
and a [protocol](hierarchy.md). The exporter checks progress first.
The selector then offers one permitted order per protocol. Move the
slider to see the prerequisites of each event, its reads and writes,
and the buffers still held after it. A possible order illustrates the
check. It is not a recording of the device.

```python
from benchmarks.fixtures.halo_exchange import schedules

def timelines():
    serial, overlap = schedules(2)
    yield "Wait first", serial
    yield "Overlap", overlap
```

An optional `implementation()` returns a dictionary of labels and
explanations derived from the program. See [Step 6](step-6.md) for
fragment reuse and [mirrored rays](../benchmarks/fixtures/mirrored_rays.py) for mirror pairs. The HTML
export of a repository example also includes the table marked with
`<!-- timing caption -->` in its guide. Timings are historical observations.
Building a lesson never launches a benchmark.

[The smoothing fixture](../benchmarks/fixtures/smooth_signal.py) pairs a schedule with two placements. Its
`timelines()` yields each label and placement. Exporting the file
keeps the event inspector available offline.
