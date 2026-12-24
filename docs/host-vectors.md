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
By default the original loop handles the tail. This lets us try a specific group
size without requiring padding or reading beyond a row.

## A row of distances

Each row below has a different center. For every horizontal coordinate
`x`, find its distance from that center at a vertical separation of one.
Save the next two blocks in one file and run it in a [development checkout](setup.md)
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

## Add a row of products

A **reduction** combines many values into one. Take the dot product of
each row with the same vector. Save this example as a separate file.

```python
from __future__ import annotations

import numpy as np
from lanky.prelude import Real
from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.stdlib.host_vectors import vectorize

@kernel
def dots(
    a: Arr[Fin[m], Fin[n], Real.reassoc],
    b: Arr[Fin[n], Real.reassoc],
    y: Arr[Fin[m], Real.reassoc],
):
    for i in y.dom:
        y[i] = reduce_sum(a[i, j] * b[j] for j in b.dom)

base = Schedule(dots).with_host_isa(contract=False)
tree = base.realize(dots.y, tree=True)
op = vectorize(tree, dots.j, width=4, masked=True)
print(op.schedule.reassociated, op.source)
a = np.arange(1., 15.).reshape(2, 7)
b = np.ones(7)
y = np.empty(2)
op.compiled()(a=a, b=b, y=y)
np.testing.assert_array_equal(y, [28., 77.])
```

For the first row, picture four people each keeping a running total.
They read four numbers at a time. A mask tells the fourth person to
skip the final turn.

```text
                         Lane 0   Lane 1   Lane 2   Lane 3
First four products         1        2        3        4
Last three products         5        6        7        —
Each lane's total           6        8       10        4
Combine lanes               6 + 8 + 10 + 4 = 28
```

Every index `j` has a unique group `j // 4` and lane `j % 4`.
Each product therefore enters exactly one partial sum. An empty row
contributes zero. With `masked=False` the implementation combines the
complete groups first, then adds the remaining products one by one.

Both versions can change rounding. `Real.reassoc` allows regrouping
the additions. `realize(dots.y, tree=True)` explicitly requests this
choice and records it on the schedule. Loopty refuses a tree for an
exact floating-point sum. The `contract=False` setting separately
keeps products and additions from fusing. Compare against a suitable
numerical reference for your data, especially if terms nearly cancel.

## Keep eight sums side by side

The sum above is split over lanes and the lanes are added up at the end. Where a loop has
a sum of its own in each iteration, give each lane a whole sum instead. Then nothing is
added across lanes, and each sum adds its terms in the order you wrote.

```python
import numpy as np
from loopty import Arr, Fin, Ragged, Rows, Schedule, dims, kernel, reduce_sum

box, mode, shift = dims("box, mode, shift")

@kernel
def translate(
    near: Arr[box, Ragged("list"), Fin[box]], by: Arr[box, Ragged("list"), Fin[shift]],
    T: Arr[shift, mode, mode, np.float64], src: Arr[box, mode, np.float64],
    dst: Arr[box, mode, np.float64],
):
    for b in Fin[box]:
        for i in Fin[mode]:
            dst[b, i] = reduce_sum(
                T[by[b, e], j, i] * src[near[b, e], j]
                for e in near.dom[b] for j in Fin[mode]
            )

k = translate
fast = Schedule(k, target="c").register_tile(k.i, 8).parallel(k.b)
rows = np.array([0, 2, 3])  # box 0 has two neighbors, and box 1 has one
dst = np.empty((2, 11))
fast.compiled()(
    near=Rows(np.array([0, 1, 0]), offsets=rows), by=Rows(np.zeros(3, int), offsets=rows),
    T=np.ones((1, 11, 11)), src=np.ones((2, 11)), dst=dst,
)
assert (dst == [[22.0], [11.0]]).all()
```

`register_tile(k.i, 8)` runs eight `i` at a time inside the loops over neighbors and
modes. Their sums are in `double dst_sum_window[8]`, which a compiler can keep in one or
two registers:

```c
for (int64_t e = 0; e <= -1 + nl_ragged_near_b; ++e)
  for (int64_t j = 0; j <= -1 + mode; ++j)
    #pragma omp simd
    for (int64_t i_acc_inner = 0; i_acc_inner <= 7; ++i_acc_inner)
      dst_sum_window[i_acc_inner] = dst_sum_window[i_acc_inner] + T[...] * src[...];
```

With 11 modes the last tile has three lanes. It has code of its own below the full
tiles, whose loops always have eight.

Loopty puts this together from `expand_reduction`, `split`, `interchange`, `fuse`,
`contract` and `simd`. `print(fast)` shows them, and each one is checked. Name a loop
whose iterations sum over the same terms. `register_tile(k.b, 8)` is refused, because
each box has other neighbors. An output whose own rows have different lengths is refused
too. The loop pays off where `T` is stored with `i` last, as here, so that eight values
stand next to each other.

## Add products of bytes with one instruction

A sum of products of `int8` or `uint8` numbers has an instruction of its own on many x86
processors. `vpdpbusd` multiplies 64 pairs of bytes and adds the products in 32 bits.
`use_tensor_core` writes a sum with it:

```python
import numpy as np
from loopty import Arr, Schedule, dims, kernel, reduce_sum

m, n, k = dims("m n k")

@kernel
def scores(q: Arr[m, k, np.int8], v: Arr[n, k, np.int8], s: Arr[m, n, np.int32]):
    for i, j in s.dom:
        s[i, j] = reduce_sum(
            (np.int32(0) + q[i, r]) * (np.int32(0) + v[j, r]) for r in q.dom[i]
        )

fast = Schedule(scores, target="c").use_tensor_core(scores.s)
print(fast.facts()[-1].statement)
```

```text
vpdpbusd computes the sum in scores.s: it reads scores.q and scores.v at the places of the loop over r, and adds in int32 as the kernel does
```

The result is the same to the last bit, also where a sum leaves `int32` and wraps. The
instruction wants one unsigned and one signed operand. Where a kernel has two of a kind,
one is shifted by 128 and the difference is taken off again. A processor without AVX-512
VNNI runs a plain loop with the same result.

`np.int32(0) +` is needed. Without it NumPy, and so the kernel, adds `uint8` times `int8`
in `int16`. That is another number as soon as the sum leaves `int16`, so the step says no:

```text
use_tensor_core(narrow.s, isa='avx512_vnni') illegal: the sum is taken in int16, as NumPy
does for these numbers, and vpdpbusd adds in int32. The results differ where a sum leaves
int16
Fix: Write (np.int32(0) + q[i, r]) * (np.int32(0) + v[j, r]), if int32 is what you mean.
```

`r` has to be the last axis of both arrays, because the instruction reads neighbours in
memory. A good compiler finds the same instruction in many plain loops, with
`Schedule.with_host_isa()`. This step does not depend on that.

## Skip individual lanes safely

A **mask** says which positions are active. A partial group uses only
its first few positions. A data-dependent condition can leave gaps.
Here a negative input must leave its output untouched.

```python
from __future__ import annotations

import numpy as np
from lanky.prelude import Real
from loopty import Arr, Fin, Schedule, kernel
from loopty.math import sqrt
from loopty.stdlib.host_vectors import vectorize

@kernel
def roots(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        if x[i] > 0.0:
            y[i] = sqrt(x[i])

op = vectorize(Schedule(roots), roots.i, width=4, masked=True)
x = np.array([-1., 4., -2., 16., 25.])
y = np.full_like(x, -9.)
op.compiled()(x=x, y=y)
np.testing.assert_array_equal(y, [-9., 2., -9., 4., 5.])
```

The first group has active positions 1 and 3. The generated loop
collects these positions, computes the square roots together and stores
only those two answers. Empty groups skip the calculation. To fill unused
arithmetic lanes it repeats the first valid input, avoiding a spurious
square root of a negative number. For an unguarded tail, a bounded copy
reads only the active bytes. A masked sum excludes filler terms before
accumulation.

This implements masks in portable GCC and Clang vector code. The extra
indexing can cost more than a scalar loop. Inspect the emitted code and
measure the workload before relying on a gain.

## What the adapter supports

Apply `vectorize` as the last step on a C schedule. You can first use
`assume`, `interchange`, `parallel` on an outer loop and `with_host_isa`.
Choose one pointwise store or one unguarded sum over a single reduction
axis on a rectangular domain of doubles, with 2, 4 or 8 lanes. Inputs
may be scalar parameters, values shared by every lane, or consecutive
elements along the last axis. A transpose, nested reduction, additional
temporary or multiple writes needs a different lowering.

Addition, subtraction, multiplication and division use C vector arithmetic.
The adapter applies `sqrt`, `abs`, `sin`, `cos`, `exp`, `log`, `sinh`
and `cosh` lane by lane. A compiler may combine these operations or issue
scalar calls. An explicit C vector type alone cannot establish an instruction
count, accuracy bound or speedup.

For comparison, `base.simd(distance.j)` leaves the choice of width and
tail handling to the compiler. See [CPU builds and SIMD](host.md) for
compiler diagnostics and [tests of each width](../tests/test_host_vectors.py)
for buffer boundaries and rejected cases.
