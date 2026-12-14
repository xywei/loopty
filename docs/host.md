# Understand a CPU build

A CPU can perform the same operation on several values in one instruction.
These parallel positions are **vector lanes**. A compiler chooses whether
to use them, even after you establish that iterations can run independently.

## Ask the compiler about a batch

Think of each column as one ray. At each sample along the rays, scale
all the columns. The last index varies fastest in a C-contiguous array.
This puts adjacent rays next to each other in memory.

Save the blocks in order and run the file in a [development environment](setup.md)
with GCC or Clang.

```python
from __future__ import annotations
import numpy as np
from lanky.prelude import Real
from loopty import Arr, Fin, Schedule, kernel
from loopty.artifact import vectorization_report

@kernel
def scale(x: Arr[Fin[n], Fin[r], Real],
          weight: Arr[Fin[n], Real],
          y: Arr[Fin[n], Fin[r], Real]):
    for i, j in y.dom:
        y[i, j] = weight[i] * x[i, j] + 1.0

s = Schedule(scale).simd(scale.j).with_host_isa(contract=False)
args = dict(x=np.ones((8, 128)), weight=np.arange(8.0), y=np.empty((8, 128)))
report = vectorization_report(s, args)
for line, text in enumerate(report.source.splitlines(), 1):
    print(line, text)
print(report)
```

Match the line numbers in `kernel.c` to the numbered source. Check which
loop a remark refers to. A compiler can reject the outer loop and still use
vectors on the inner loop. A message about a complicated access pattern is
a reason to inspect strides, indirect indices and branches. Try interchanging
two independent loops and compare the reports.

The report makes a checked call on private copies and rebuilds the same
source with diagnostic flags. Inspect `report.compiler` and `report.flags`.
Remarks describe the compiler's attempts. Check assembly and timings
separately. A silent compiler leaves the question open.

## Keep rounding separate from instruction selection

With `contract=False` the multiply rounds before the add. With
`contract=True` a compiler can use one fused instruction and round once.
The answers can differ when large values nearly cancel. The default
`with_host_isa()` follows the output types for compatibility. Exact outputs
prohibit contraction. Disabling contraction alone cannot guarantee identical
results across math libraries or reduction orders.

## Bind the buffers once

For many small calls, Python argument processing can cost more than the
arithmetic. `prepare` checks the arguments **and runs the first call**.
Then refill data in place and reuse the zero-argument callable.

```python
run = s.compiled()
step = run.prepare(**args)
for value in (2., 3., 4.):
    args["x"].fill(value)
    step()
    np.testing.assert_array_equal(
        args["y"], args["weight"][:, None] * args["x"] + 1
    )
```

Keep the same arrays, shapes, strides and dtypes. Index arrays, counts
and offsets used for validation must keep their values. Rebinding the
dictionary to another array leaves the prepared call using the old buffer.
Prepare again when bindings change. Use an ordinary checked call when safety
depends on changing data. See [device calls](device-runs.md) for GPU arrays.

## Measure one cost at a time

The [host suite](../benchmarks/README.md#host-workloads-and-call-overhead)
compares two paths through the same compiled kernel. Use `args19` and
`args50` to vary argument count while keeping the vector length fixed.
The work inside the kernel also grows with the number of inputs. Compare
the two call paths **within each case** to isolate the effect of binding.
For a long sequence of unrolled statements, use `cold_schedule` to separate
schedule construction from compilation and first execution.

| Question | Evidence |
| --- | --- |
| Did the schedule preserve dependencies? | [Schedule inspector](inspect.md) |
| Did a compiler try to vectorize this loop? | Compiler remarks for this build |
| Did the measured result match the reference? | Maximum absolute error and tolerances |
| Is one call path faster here? | Warm samples, repeated with another seed |
| Will a GPU block fit? | [Resource limits and device attributes](resources.md) |
