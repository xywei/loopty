# Keep intermediate values inside a kernel

A quadrature rule may use the same position to compute several outputs. A stencil may compute a whole row before reading any of it. For the first case you can name a number. For the second you can allocate an array inside the kernel.

## One number per position

Name a value in Python and use it wherever you need it in the loop. Run this example in a [development checkout](setup.md).

```python
from __future__ import annotations
from lanky.prelude import Real
from loopty import Arr, Fin, Schedule, kernel
from loopty.executor import emit_code
from loopty.math import cosh, sinh

@kernel
def nodes(
    x: Arr[Fin[n], Real],
    y: Arr[Fin[n], Real],
    z: Arr[Fin[n], Real],
):
    for i in x.dom:
        node = sinh(x[i])
        weight = cosh(node)
        y[i] = node * weight
        z[i] = node + weight * weight

code = emit_code(Schedule(nodes))
print(code)
assert code.count("sinh(") == code.count("cosh(") == 1
```

Here the generated C computes each elementary call once per iteration. In the emitted loop, follow the private scalar holding the position to the weight calculation and both outputs.

Loopty shares identical elementary math calls over read-only inputs in unconditional expressions with matching loops and instruction dependencies. This includes repeated calls inside a single output expression. The lowering leaves conditional expressions, reductions and external library calls alone. A variable name by itself does not force every arithmetic expression into a register. Inspect generated code for your target.

A value named in an outer loop and used in an inner one, such as a quadrature node `lam = sinh(x[k])` used for every target `j`, is written by the lowering inside the inner loop. The compiler moves it out, because every C kernel is built with `-fno-math-errno`: a math call then sets no `errno`, so a call whose inputs do not change in a loop may be made once before it. Without the flag the call stays in the inner loop. On a quadrature of 64 nodes over 4,096 targets, the flag took the kernel from 43 to 2.8 ns per node and target, with the same outputs bit for bit. No loopty kernel can read `errno`, so the flag changes no value.

## An array for each invocation

When a later loop needs values from an earlier one, declare a kernel-local array at the top of the `@kernel` body using the same `Arr[...]` type syntax as parameters (preferred over the deprecated parameter-level `Scratch[...]`):

```python
from __future__ import annotations
import numpy as np
from lanky.prelude import Real
from loopty import Arr, Fin, Schedule, kernel

@kernel
def adjacent_typed(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    squares: Arr[Fin[n], Real]
    for i in x.dom:
        squares[i] = x[i] * x[i]
    for j in y.dom:
        if j > 0:
            y[j] = squares[j] + squares[j - 1]
        else:
            y[j] = squares[j]
```

Body-level `name: Arr[...]` declarations keep the function signature I/O-only and support the full `Arr[...]` type language (`Fin[...]`, `Where[...]` polyhedral domains, ragged `Fin[cnt]` axes, `Layout`, and `DType` polymorphism). Calling `adjacent_typed(x, y)` natively in Python allocates `squares` automatically from the argument sizes, while tracing registers it as a kernel temporary exposed on `adjacent_typed.squares` for `Schedule.contract`, `Schedule.cache_local`, and `Schedule.fuse` (with definedness checking that every read follows a write).

You can also allocate a zero-initialized dense temporary with the ordinary `Arr` constructors. This kernel makes a row of squares, then adds each entry to its left neighbour.

```python
from __future__ import annotations
import numpy as np
from lanky.prelude import Real
from loopty import Arr, Fin, Schedule, kernel

@kernel
def adjacent(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    squares = Arr.zeros_like(x)
    for i in x.dom:
        squares[i] = x[i] * x[i]
    for j in y.dom:
        if j > 0:
            y[j] = squares[j] + squares[j-1]
        else:
            y[j] = squares[j]

x = np.array([2., 3., 4.])
y = np.empty_like(x)
s = Schedule(adjacent)
s.compiled()(x=x, y=y)
np.testing.assert_array_equal(y, [4., 13., 25.])
print(adjacent.squares, s.history)
```

The caller supplies only `x` and `y`. The kernel owns `squares` and its initialization. Every invocation starts with zeros. Bounds checks include accesses to the temporary. Use its handle to explore [storage plans](storage-plans.md).

| Need | Write |
| --- | --- |
| Same dense shape and dtype as an argument | `Arr.zeros_like(x)` |
| Same shape with a chosen dtype | `Arr.zeros_like(x, dtype=np.float32)` |
| A pair of doubles per input | `Arr.zeros((x.dom.size, 2))` |
| Fixed-size storage | `Arr.zeros(8)` |

Declare arrays at kernel entry, outside loops, branches and inlined calls. Use nonnegative integer dimensions or dense argument extents. The available dtypes are signed 32- and 64-bit integers, single and double precision floats, and their complex counterparts. With inherited storage, pass an input whose dtype matches its declared type.

The C executor can move an array to per-call scratch storage. In that case the generated C function receives a scratch pointer internally. The Python signature stays the same. A [program](composing.md) calling the same kernel twice gives each call its own temporaries. A kernel-local array describes ownership and lifetime. Use [memory spaces](hardware.md) to describe physical placement.
