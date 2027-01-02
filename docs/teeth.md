# Can your claim fail?

A kernel's claim can hold and still say very little. It may also hold of a kernel with a
mistake in it. `loopty check --teeth` looks for such claims. It breaks your kernels on
purpose, in small ways, and reports which claims and tests notice.

## Try it

Put this in `smooth.py`. Both kernels have a claim after the arrow.

```python
from __future__ import annotations

import numpy as np

from loopty import Arr, Fin, Real, Schedule, kernel


@kernel
def jumps(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]) -> all(
    y[i] * y[i] >= 0 for i in Fin[n]
):
    """The difference of each value and the one before it."""
    for i in x.dom:
        y[i] = x[i] - x[i - 1] if i > 0 else 0


@kernel
def halved(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]) -> all(
    2 * y[i] == x[i] for i in Fin[n]
):
    for i in x.dom:
        y[i] = x[i] / 2


blocks = Schedule(halved).split(halved.i, 8)
```

`loopty check smooth.py` finds nothing wrong. Now ask whether the claims could fail:

```console
$ loopty check --teeth smooth.py
smooth.py: 19 of 19 small changes tried

  NO TEETH    jumps's postcondition   rejected 0 of 8
  teeth       halved's postcondition  rejected 4 of 4
              Loopty's own checks     rejected 5 of 17

A claim with no teeth also holds of a wrong kernel:
  line 13, jumps: a bound off by one; jumps's postcondition still passes
    - for i in x.dom:
    + for i in Fin[x.dom.size - 1]:

Blind spots (8). The kernel computes something else, and nothing here rejects:
  line 13, jumps: a bound off by one; its result differs on a drawn input
    - for i in x.dom:
    + for i in Fin[x.dom.size - 1]:
  line 14, jumps: off by one; its result differs on a drawn input
    - y[i] = x[i] - x[i - 1] if i > 0 else 0
    + y[i] = x[i] - x[i - 1] if i > 1 else 0
...
```

`halved` has a good claim. The claim of `jumps` is true of any numbers at all, so it
rejects nothing. Say what each entry has to be, or write a test. A reference test is a
function named `test_*` that takes no arguments, as in pytest:

```python
def test_jumps():
    y = np.zeros(3)
    jumps(np.array([1.0, 4.0, 2.0]), y)
    assert y.tolist() == [0, 3, -2]
```

With it in the file, the report has the line

```text
  teeth       test_jumps              rejected 8 of 8
```

and no blind spot is left.

## Read the report

| Line | What it says |
| --- | --- |
| `teeth` | The claim or the test rejected at least one change. |
| `NO TEETH` | It rejected nothing, and passed under at least one change that gives a wrong kernel. |
| `unclear` | It rejected nothing. It passed under fewer than three wrong kernels, and other changes were not tried or not decided. |
| `not judged` | It could not take part. The line gives the reason. |
| `Loopty's own checks` | What Loopty checks unasked: bounds, order, writes, and each step of a schedule. |
| `Blind spots` | The changed kernel computes something else, and nothing in the file rejects it. |
| `Survived, may be equivalent` | Nothing rejects the change, and no drawn input shows a difference. |
| `Not counted` | The changed file could not be checked, or the changed schedule is a legal one. |

A claim **rejects** a change when isl refutes the claim under it, or a run of the changed
kernel breaks it. A test rejects a change when it fails.

Loopty refuses some changed kernels by itself, such as one that reads past the end of an
array. Those count for `Loopty's own checks` only. Otherwise a test that runs the kernel and
asserts nothing would seem to have teeth.

Some changes leave the kernel's meaning as it was, and that is no fault of a claim. So
Loopty runs the kernel and the changed kernel on the same drawn inputs. Only a change that
shows another result, and that Loopty's own checks let pass, is held against a claim. A
change that compiles to the same Python program is left out from the start.

## What is changed

One change is made at a time, in the body of a kernel or of a plain function it calls:

- a bound or a number off by one,
- two indices or two arguments swapped,
- a term, a factor, a sign or an update dropped,
- a guard weakened or removed, or a comparison changed,
- `+` for `-`, `*` for `/`, or `min` for `max`,
- an array of the kernel's own stored in less precision.

In a module-level `Schedule(...)`, a step is dropped, a size is changed, or two loops are
swapped. Loopty refuses such a schedule or it computes the same values, so an accepted one
counts against nothing.

Claims, tests and signatures stay as they are. So do kernels in other files. Only
postconditions and tests are judged: for an `@claim` about a plain function, use
`lanky check --teeth`.

## Choose how much to try

- `--budget N` tries at most `N` changes. The default is 24, spread over the kernels and
  the kinds of change. The first line says how many there are.
- `--seed N` picks another selection. The same seed picks the same changes.
- `--strict` exits with 1 when a claim or a test has no teeth. Use it in a test run.
- `--json OUT` writes the report as data.

A change is given up after 30 seconds, so a slow machine may decide fewer. Your file is not
written to, and the changed kernels do not enter your build cache. The changed file and its
tests do run, in a process of their own, so do not try this on a file that deletes or
overwrites things.

From Python:

```python
from loopty.verify.teeth import check_teeth

report = check_teeth("smooth.py", budget=50)
print([claim.name for claim in report.toothless])
```

## What it does not say

The report is about your claims and tests, and proves nothing about the kernels. `teeth`
means that a claim can fail, not that it says all you need: read the blind spots for that.
Lean is not asked. The kernels run natively, so a fault of a compiler is not seen here; see
[faulty compilers](compiler-faults.md) for those.

See also [Soundness, precision & numerics](verification-and-numerics.md) and
[The right value](right-values.md).
