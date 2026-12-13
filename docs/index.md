# A periodic table for computation

Loopty is a place to write mathematics in typed Python and experiment with how a machine carries it out. The ambition is a small set of **elements** you can combine, from an index or a sum all the way to a function that transforms other transformations.

<div class="paths"><a href="elements.html"><b>Explore the elements ↗</b>Find an operation by what you want to do.</a><a href="inspect.md"><b>Inspect a schedule ↗</b>See a tiling fail, then see the fix.</a></div>

## One algorithm, many implementations

Take a transpose. The mathematical statement fits on one line. Its type tells you which indices belong to each array.

```python
from __future__ import annotations
from lanky.prelude import Real
from loopty import Arr, Fin, Schedule, kernel

@kernel
def transpose(a: Arr[Fin[n], Fin[m], Real], b: Arr[Fin[m], Fin[n], Real]):
    for i, j in a.dom:
        b[j, i] = a[i, j]
```

Call it with Loopty arrays backed by NumPy for a reference result. Now explore how to walk the same array.

```python
s = Schedule(transpose)
i, j = transpose.i, transpose.j
columns = s.interchange(j, i)
blocks = s.tile(i, j, 8, 8)
print(blocks.nest)
```

Think of these variants as **isotopes**. The same computation can have different loop orders, storage lifetimes and target mappings. Each change raises a concrete question. Can a read now run before the write it needs? Does a temporary still hold the right value? A refusal can name the two iterations that disagree.

[Run the transpose example](../examples/reshape_layouts.py) or [translate a kernel from Loopy or Triton](coming-from.md).

## Transform the transformations

A recipe is a Python function. A function can take a recipe, add another step and return a new recipe. Here one choice of loop order becomes a family of blocked implementations.

```python
from loopty.stdlib.transforms import compose

def blocked(recipe, width):
    return compose(recipe, lambda p: p.tile(j, i, width, width))

def swap(p):
    return p.interchange(j, i)

candidate = blocked(swap, 8)(s)
```

The long-term goal is to reason about higher-order structure too. For instance, when does applying a transformation across a family preserve identity and composition, as a functor should? Today you can [check specific order laws](laws.md) on symbolic domains. A general calculus of functors remains a research goal.

## Choose what to change

| Question | Start here |
| --- | --- |
| Which occurrence of a value do I mean? | [Select an expression](selection.md) |
| When should a copy exist? | [Plan a movement](movement.md) |
| Can a library function implement this part? | [Replace a scalar expression](implementation.md) |
| What makes a schedule legal? | [Inspect the evidence](inspect.md) |
| How do I explore alternatives? | [Compose recipes](composing.md) and [use an external search](egraphs.md) |

Loopty supplies the operations and records the evidence. You, an agent or an external optimizer choose what to try and measure. A successful legality check says nothing about speed. A numerical test carries less evidence than a proof. The [layer guide](layers.md) explains where each piece belongs.

These pages follow **main**. Use the [checkout instructions](../README.md#run-it) for the newest examples. Start with the [quickstart](quickstart.md) for a first compiled kernel.
