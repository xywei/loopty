# Loopty

**Pythonic HPC**

Write numerical kernels in typed Python. Compose schedules, explore implementations, and check transformations against their mathematical specifications.

HPC means high-performance computing. Imagine copying a table of numbers. You can work across each row, down each column, or finish a small rectangle at a time. The result can be identical even when the time it takes varies. Loopty lets you write the calculation once and try those choices separately.

<div class="paths"><a href="first.md"><b>1 · Move six numbers</b>Try three ways to copy a table. No installation needed.</a><a href="causality.md"><b>2 · Add a second worker</b>Decide who goes first. See when a missing signal changes the answer.</a></div>

Already writing kernels? Run one with NumPy, or use Loopy to translate it to C or OpenCL. The [illustrated glossary](glossary.md) explains the terminology used throughout these guides.

<div class="paths"><a href="elements.html"><b>Browse operations ↗</b>Find an operation by what you want to do.</a><a href="inspect.md"><b>Inspect a schedule ↗</b>Trace a failed tiling to a pair of iterations.</a></div>

## Schedule a transpose

A transpose turns rows into columns. The kernel below is a small function that describes that job. Here `i` is a row number, `j` is a column number and `a.dom` gives all valid pairs. A schedule chooses the order in which to visit them.

```python
from __future__ import annotations
from lanky.prelude import Real
from loopty import Arr, Fin, Schedule, kernel

@kernel
def transpose(a: Arr[Fin[n], Fin[m], Real], b: Arr[Fin[m], Fin[n], Real]):
    for i, j in a.dom:
        b[j, i] = a[i, j]
```

Call the kernel with NumPy-backed arrays to get a reference result. To change the traversal order, start from the same schedule for each variant.

```python
s = Schedule(transpose)
i, j = transpose.i, transpose.j
columns = s.interchange(j, i)
blocks = s.tile(i, j, 8, 8)
print(blocks.nest)
```

Both variants leave the original schedule intact. A transpose has independent writes, so either traversal works. For a stencil, changing the order can move a read ahead of its write. The [inspector](inspect.md) shows the two iterations involved.

[Run the transpose example](../examples/reshape_layouts.py) or [translate a kernel from Loopy or Triton](coming-from.md).

## Compose schedule recipes

A recipe takes a schedule and returns a schedule. Here `blocked` adds a tiling step to an existing recipe. Vary `width` to try different tile sizes.

```python
from loopty.stdlib.transforms import compose

def blocked(recipe, width):
    return compose(recipe, lambda p: p.tile(j, i, width, width))

def swap(p):
    return p.interchange(j, i)

candidate = blocked(swap, 8)(s)
```

Two recipes can produce the same iteration order through different steps. [Compare their orders](laws.md) over symbolic sizes, or inspect an example where they differ.

## Choose what to change

| Question | Start here |
| --- | --- |
| Which occurrence of a value do I mean? | [Select an expression](selection.md) |
| When should a copy exist? | [Plan a movement](movement.md) |
| How many device kernels run? | [Inspect the launch plan](compilation.md) |
| Which input cells belong to this tile? | [Compute its footprint](footprints.md) |
| Where does a tile fit on a device? | [Memory spaces and layouts](hardware.md) |
| Can a library function implement this part? | [Replace a scalar expression](implementation.md) |
| What makes a schedule legal? | [Inspect the evidence](inspect.md) |
| How do I explore alternatives? | [Compose recipes](composing.md) and [use an external search](egraphs.md) |

Loopty records the evidence for each step. A legality check answers whether a change respects the dependencies. Measure runtime separately on the intended hardware. See the [package guide](layers.md) for the boundary between the core, reusable recipes and external search tools.

These pages follow **main**. Use the [checkout instructions](../README.md#run-it) for the newest examples. Start with the [quickstart](quickstart.md) for a first compiled kernel.
