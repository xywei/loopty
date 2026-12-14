# Move six numbers

Suppose a café records the number of drinks sold on Monday and Tuesday. Monday’s row contains 8 coffees, 3 teas and 9 juices. The next row contains 6, 2 and 7. You want a row for each drink so you can compare the two counts side by side.

<div id="walk" hidden>
<div role="group" aria-label="Visit order"><button data-mode="row">Across rows</button><button data-mode="column">Down columns</button><button data-mode="tile">Small rectangles</button></div>
<div class="pair"><div>Before <div id="fromGrid"></div></div><div>After <div id="toGrid"></div></div></div>
<label>Copies completed <input id="progress" type="range" min="0" max="6" value="1"></label>
<div><button id="prev">Back</button><button id="next">Next copy</button><button id="finish">Finish</button></div>
<p id="where" aria-live="polite"></p>
</div>

The original table has two rows and three columns. Once you finish, the three rows are **8 and 6**, **3 and 2**, **9 and 7**. This exchange of rows and columns is called a **transpose**.

Stop after two copies. Switch between rows and columns. Which two numbers have arrived? Finish each route. Why do the final tables agree?

## A job and a route

The job specifies where every number belongs. The route specifies when you move each number. Programmers call the job a **kernel** and a choice of route a **schedule**. Changing the route is a **transformation**.

| Route | Order of numbers copied | What stays nearby |
| --- | --- | --- |
| Rows | 8, 3, 9, 6, 2, 7 | Neighbors in the input row |
| Columns | 8, 6, 3, 2, 9, 7 | Neighbors in the output row |
| Rectangles | 8, 3, 6, 2, 9, 7 | One small region of each table |

Imagine the tables are too large for a desk. You keep most of the pages in a filing cabinet. Working on small rectangles can reduce trips to the cabinet. Computers also have small, fast places to keep nearby data. A rectangle of work is called a **tile**. The best tile size depends on the machine and the job.

## Read the Python

A table of numbers is an **array**. Python counts from zero. The 6 is in row 1, column 0. We write `a[1, 0]` to read it and `b[0, 1] = 6` to put it in the right place.

```python
from __future__ import annotations

import numpy as np
from lanky.prelude import Real
from loopty import Arr, Fin, Schedule, kernel

@kernel
def transpose(a: Arr[Fin[n], Fin[m], Real], b: Arr[Fin[m], Fin[n], Real]):
    for i, j in a.dom:
        b[j, i] = a[i, j]
```

- `@kernel` tells Loopty to read the function as a computation it can check.
- `Fin[n]` means the numbers from zero through `n - 1`. Here `n` and `m` stand for the row and column counts. `Real` describes the entries.
- `a.dom` lists the positions the loop will visit. At each position, the last line copies one number.

## Try the three routes

After [installation](setup.md), save both code blocks in the same file, in order. Run it with `python drinks.py` if you named it `drinks.py`. This step uses a C compiler, a program that translates the scheduled work into instructions for your computer.

```python
a = np.array([[8., 3., 9.], [6., 2., 7.]])
base = Schedule(transpose)
i, j = transpose.i, transpose.j

for route in (base, base.interchange(j, i), base.tile(i, j, 2, 2)):
    b = np.full((3, 2), np.nan)
    route.compiled()(a=a, b=b)
    print(b.tolist())
    np.testing.assert_array_equal(b, a.T)
```

Each route prints `[[8.0, 6.0], [3.0, 2.0], [9.0, 7.0]]`. The last line compares the table with NumPy’s transpose. This test covers these six numbers.

Why does the method work for other sizes too? Each copy reads the original table and writes a different cell in a separate table. No copy needs a value produced by another. If the two tables shared storage, that argument could fail.

**Next** · [Give two workers a calculation where order matters](causality.md), or [look up an unfamiliar term](glossary.md).

[Run the same table as a Python kernel](step-00.md).
