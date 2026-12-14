# Work with explicit CPU vectors

A CPU instruction can add several pairs of numbers at once. Each position
in that group is a **lane**. A row of seven numbers with four lanes has
one complete group and three leftover numbers, called the **tail**.

```text
column      0   1   2   3     4   5   6   | next row
            └─ vector ──┘     └─ tail ─┘
```

The [host vector adapter](../src/loopty/stdlib/host_vectors.py) emits a
vector load, arithmetic and a vector store in C for each complete group.
The original loop handles the tail. This lets us try a specific group
size without requiring padding or reading beyond a row.

## A row of distances

Each row below has a different center. For every horizontal coordinate
`x`, find its distance from that center at a vertical separation of one.
Save both blocks in one file and run it in a [development checkout](setup.md)
with GCC or Clang.

```python
from __future__ import annotations

import numpy as np
from lanky.prelude import Real
from loopty import Arr, Fin, Schedule, kernel
from loopty.math import sqrt
from loopty.stdlib.host_vectors import vectorize

@kernel
def distance(
    x: Arr[Fin[m], Fin[n], Real],
    center: Arr[Fin[m], Real],
    result: Arr[Fin[m], Fin[n], Real],
):
    for i, j in result.dom:
        d = x[i, j] - center[i]
        result[i, j] = sqrt(1.0 + d * d)

base = Schedule(distance).with_host_isa(contract=False)
vectors = vectorize(base, distance.j, width=4)
print(vectors.schedule.history)
print(vectors.source)
```

The first line after the kernel requests native CPU instructions with
separate multiply and add rounding. The next chooses the column loop.
Moving one column advances by one double in memory. The row center stays
fixed, so all lanes share it. This reuse is called **broadcasting**.

```python
run = vectors.compiled()
for n in (1, 4, 7, 8):
    x = np.arange(2 * n, dtype=np.float64).reshape(2, n)
    center = np.array([2.0, 3.0])
    result = np.empty_like(x)
    run(x=x, center=center, result=result)
    np.testing.assert_allclose(result, np.hypot(1.0, x - center[:, None]))
```

## Read the schedule and generated code

1. `split(distance.j, 4)` gives each column a group and a position.
   Column 6 is group 1, position 2 because `6 = 1 × 4 + 2`.
2. `simd(distance.j.inner)` checks that these positions can execute in
   any order. Each reads its own input and writes its own output. Inspect
   `vectors.schedule.facts()` for the schedule decisions.
3. Look for `vector_size(32)` in `vectors.source`. Four doubles occupy
   32 bytes. The generated `__builtin_memcpy` reads or writes that many
   bytes without requiring vector alignment. The compiler chooses how to
   implement each copy.
4. The full-group branch requires lane bounds 0 through 3. On the last
   group of seven columns the bounds are 0 through 2, so the original loop
   evaluates just those three distances. Even the square root runs only on
   active data.

## What the adapter supports

Apply `vectorize` as the last step on a C schedule. You can first use
`assume`, `interchange`, `parallel` on an outer loop and `with_host_isa`.
The adapter accepts one unconditional assignment over a rectangular domain
of doubles, with 2, 4 or 8 lanes. Inputs may be scalar parameters, values
shared by every lane, or consecutive elements along the last axis. A
transpose, reduction, guard or extra temporary needs a different lowering.

Addition, subtraction, multiplication and division use C vector arithmetic.
The adapter applies `sqrt`, `abs`, `sin`, `cos`, `exp`, `log`, `sinh`
and `cosh` lane by lane. A compiler may combine these operations or issue
scalar calls. An explicit C vector type alone cannot establish an instruction
count, accuracy bound or speedup.

For comparison, `base.simd(distance.j)` leaves the choice of width and
tail handling to the compiler. See [CPU builds and SIMD](host.md) for
compiler diagnostics and [tests of each width](../tests/test_host_vectors.py)
for buffer boundaries and rejected cases.
