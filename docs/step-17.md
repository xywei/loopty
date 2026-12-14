# Step 17 · Find image edges

[All walkthroughs](showcases.md) · [Previous · Record a heat pulse](step-16.md) · [Next · Divide a satellite image](step-18.md)

Where does a dark object end and the bright sky begin? In a grayscale
photograph, each pixel is a brightness reading. Subtract the left pixel
from the right pixel along a row. A large jump suggests a vertical edge.

With the [development setup](setup.md) and a C compiler, run
`python step_17.py`. The first row brightens sharply once.
The second row brightens, then darkens.

```text
input     1   1   1   9   9   9
change      0   0  +8   0   0

input     3   3   8   8   2   2
change      0  +5   0  −6   0
```

## Give the formula and the picture

```python
from __future__ import annotations
import numpy as np
from lanky.prelude import Real
from loopty import Arr, Fin, Schedule, kernel
from loopty.stdlib.execution import evaluate

@kernel
def edges(image: Arr[Fin[h], Fin[w + 1], Real],
          change: Arr[Fin[h], Fin[w], Real]):
    for i, j in change.dom:
        change[i, j] = image[i, j + 1] - image[i, j]

pixels = np.array([[1., 1., 1., 9., 9., 9.], [3., 3., 8., 8., 2., 2.]])
answer = evaluate(edges, image=pixels)
np.testing.assert_array_equal(answer, np.diff(pixels, axis=1))
```

Six columns have five gaps between them. Writing `w + 1` for the
input width and `w` for the output width tells Loopty how much space
to allocate. `evaluate` infers those sizes, compiles the kernel for
the CPU and returns a fresh NumPy array.

## Optional · Change the order

```python
blocks = Schedule(edges).tile(edges.i, edges.j, 2, 4)
np.testing.assert_array_equal(evaluate(blocks, image=pixels), answer)
```

A tile groups neighboring output pixels. These tiles hold up to two
rows and four columns. Follow column 4, the final gap. It lands in
column group 1 at position 0. The remaining three slots are outside
the picture. Adjacent gaps may read the same brightness, but each
writes a distinct result, so visiting the gaps in groups is safe.

<div id="trace"></div>

## When to keep the buffers yourself

`evaluate` supports one dense, write-only output on the C target.
It starts at zero, including any cells skipped by a guard. Inputs need
the same contiguous storage and dtypes as a compiled call. For a
different initial state, multiple outputs or many frames, create a
compiled call once and pass your own arrays.

```python
run = blocks.compiled()
buffer = np.empty_like(answer)
run(image=pixels, change=buffer)
np.testing.assert_array_equal(buffer, answer)
```

See [Step 09](step-09.md) for repeating calls efficiently and
[Step 24](step-24.md) for comparing and replaying different schedules.
