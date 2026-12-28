# Reuse a checked CPU call

Suppose the same operation runs thousands of times. The values change
but the arrays stay in place. How much of the work can we do once?

A [compiled call](host.md) accepts fresh arguments each time. A **prepared
call** keeps the actual arrays, the sizes inferred from them and any
output buffers. Preparation runs the kernel **once**, so its first
answer is already available.

## Refill an input in place

Save this example as a Python file and run it with Loopty, NumPy and
a C compiler installed.

```python
from __future__ import annotations

import numpy as np
from lanky.prelude import Real
from loopty import Arr, Fin, Schedule, kernel

@kernel
def scale(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        y[i] = 2.0 * x[i]

call = Schedule(scale).compiled()
x = np.arange(4.0)
y = np.empty_like(x)
step = call.prepare(x=x, y=y)
np.testing.assert_array_equal(y, [0, 2, 4, 6])

x[:] = [4, 3, 2, 1]
answer = step()
assert answer["y"] is y
np.testing.assert_array_equal(y, [8, 6, 4, 2])
```

The brackets in `x[:]` matter. They write into the storage that `step`
already uses. Assigning `x = np.zeros(4)` would give the name `x` to a
different array. The prepared call would keep reading the original one.

## Which checks can move?

| Work | At preparation | On each reuse |
| --- | --- | --- |
| Infer sizes and check the argument contract | Yes | Keep the same arguments |
| Check that index values, counts and offsets are legal | Yes | Caller must keep those values fixed |
| Guard the addresses, shapes, strides, dtypes and permissions of directly bound buffers | Yes | Yes |
| Clear heap temporaries and reset program checks, if present | Yes | Yes |
| Run the kernel and inspect any program check flags | Yes | Yes |

A **stride** says how many bytes separate neighbors along an axis. An
**address** locates the first value. An array that was resized can move
even if you restore its old shape. A direct binding looks up the current
address before passing saved pointers to C. If the layout changed,
prepare again. Never resize or change permissions during a call.

For a direct call on writable, C-contiguous buffers, Loopty chooses the
address lookup when preparing the call. The shape, strides and dtype
checks ensure that the same lookup still applies. A simple kernel with
no heap or program checks can skip the empty passes through that
bookkeeping. The [binding code](../src/loopty/backends/compiled/core.py) still checks
each buffer. More complicated invocations, including empty arrays,
may use Loopy's normal executor.

## When to use an ordinary call

Use `call(x=x, y=y)` if the arrays change or the values used in safety
checks can change. Loopty also refuses preparation in cases where
safety depends on inspecting the actual computation for each input.
Preparation is for host calls. On a device, see [device runs](device-runs.md).

For tiny kernels, even the remaining checks can be a substantial part
of a call. [The packed product](../benchmarks/fixtures/packed_product.py) reports both setup and warm timings.
Compare timings for the same shapes, buffers, generated code and thread
count. Include preparation in the total if you need only a few results.

## What did the shorter path save?

We ran the [packed product](../benchmarks/fixtures/packed_product.py) on one AVX2
core. The [comparison script](../benchmarks/prepared.py) uses the
[earlier binding](https://github.com/xywei/loopty/blob/4329849/src/loopty/compiled.py)
and the current binding with the same compiled kernel and resident
buffers. NumPy writes into the same preallocated output with
`np.matmul(a, b, out=c)`.

| Square side | Earlier binding (µs) | Current binding (µs) | NumPy (µs) |
| ---: | ---: | ---: | ---: |
| 8 | 5.942 | 5.289 | 1.923 |
| 16 | 6.276 | 5.605 | 2.412 |
| 32 | 8.938 | 8.264 | 5.794 |
| 64 | 25.309 | 24.267 | 25.061 |
| 96 | 64.809 | 63.556 | 67.008 |
| 128 | 150.078 | 148.876 | 148.620 |

The current path was faster than the earlier binding in all 31 rounds
at each size. Saving 0.65 µs at side 8 cut the call time by about 11%.
NumPy still had a substantial lead there. At side 128, the binding
change saved less than 1% and the two implementations were close.

Each number is the median warm time per product. Every round shuffled
the methods and timed batches of 1,000 calls through side 32 and 100
calls for larger sizes. The tile had six rows, two vectors of four
doubles per row and a requested panel depth of 128. We used Python
3.13, NumPy 2.5.3, one thread and seed 913.
