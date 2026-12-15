# Turn a sales table sideways

[Technique reference](recipes.md) · Related project · [Can the last truck leave on time?](step-50.md)

A café records one row per day. To order supplies, the owner wants one row
per drink. Try [moving the six numbers in your browser](first.md), or
run the complete program with [uv](https://docs.astral.sh/uv/).

```sh
uv run --script https://xywei.github.io/loopty/step_00.py
```

The file specifies its dependencies. You can also download it and run
`uv run --script step_00.py`. The first run needs no C compiler.

```text
        Tea  Milk  Juice             Day 1  Day 2
Day 1     8     3      9       Tea      8      6
Day 2     6     2      7       Milk     3      2
                               Juice    9      7
```

## Write the rule

```python
from __future__ import annotations
from lanky.prelude import Real
from loopty import Arr, Fin, kernel

@kernel
def by_drink(sales: Arr[Fin[n], Fin[m], Real],
             report: Arr[Fin[m], Fin[n], Real]):
    for day, drink in sales.dom:
        report[drink, day] = sales[day, drink]
```

`Arr` describes a table. `Fin[n]` gives the row numbers from zero up to
`n - 1`. The number of drinks, `m`, can change too. `sales.dom` visits
each pair of positions. The last line swaps them. The file checks every
entry against NumPy's transpose, `sales.T`.

## Choose the order later

Find the 7. It starts at day 1, drink 2 when counting from zero.
Use **Back** to see how the program visits it before grouping drinks
in pairs. The last pair contains just the juice. No extra sale is copied.

<div id="trace"></div>

Each entry goes to a different slot. Swapping twice recovers the
starting position, so changing the visit order is safe for separate
input and output tables. With a C compiler, add `--compile` to run all
three orders and compare the answers. See [Step 07](step-07.md) for a
case where workers need values from each other.
