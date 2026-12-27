# Loopty ❤️ Loopy

When you split a loop in Loopty and assign its two parts to GPU workers,
you can inspect the resulting [Loopy](https://github.com/inducer/loopy)
kernel. Loopy represents the iteration domain and instructions, transforms
loops, and generates target code. Loopty adds a typed Python definition,
a runnable reference and a record of the checks behind each schedule change.

## Why build on Loopy?

Imagine handing out 129 tickets in bundles of 128. One bundle is full.
The second holds a single ticket. You could write one loop for full bundles
and a second for the remainder. Now change the bundle size to 64, or
divide a triangular table among workers. Which parts of the bookkeeping
would you want to repeat?

Loopy lets you describe the valid positions once, as a set of integer
points called the **iteration domain**. An **iname** names a coordinate
of that set. Splitting a coordinate changes how you reach the points.
Loopy tracks the bounds through the split and can generate a guard for
the last bundle. You can inspect the new domain, transform it again, or
generate code. The original computation remains available for comparison.

Loopty takes that separation of computation and schedule as its starting
point. A typed Python function supplies both a reference you can run and
the information needed to construct a Loopy translation unit. Loopty
also records why a schedule change should preserve the result. You can
follow a check back to its assumptions in the [evidence ledger](observations.md).

## One computation, two entry points

Compute `y[i] = 2 * x[i] + 1` for `0 <= i < n`. Give each OpenCL work group
128 consecutive elements and each work item one element.

| Choice | Loopy | Loopty |
| --- | --- | --- |
| Array shape | `GlobalArg(..., shape="n")` | `Arr[Fin[n], Real]` |
| Iteration domain | `{ [i] : 0 <= i < n }` | `for i in y.dom` |
| Loop to transform | Iname `"i"` | Handle `scale.i` |
| Split | `split_iname(unit, "i", 128)` | `schedule.split(scale.i, 128)` |
| Group axis 0 | `outer_tag="g.0"` | `.on_groups(scale.i.outer)` |
| Local axis 0 | `inner_tag="l.0"` | `.on_items(scale.i.inner)` |

Save the Python blocks in order in `two_paths.py`. Run `python two_paths.py`
in an [environment with Loopty installed](setup.md). The example generates
OpenCL source on the host and runs the Python reference. It needs no device
or OpenCL driver.

### Loopy

The domain names the loop index. The instruction uses it to address both
arrays. The transformation splits that index and tags both new indices in
one call.

```python
import loopy as lp
import numpy as np

unit = lp.make_kernel(
    "{ [i] : 0 <= i < n }",
    "y[i] = 2 * x[i] + 1",
    [lp.GlobalArg("x,y", np.float64, shape="n"), lp.ValueArg("n", np.int32)],
    target=lp.OpenCLTarget(),
    lang_version=(2018, 2),
)
direct = lp.split_iname(unit, "i", 128, outer_tag="g.0", inner_tag="l.0")
direct_code = lp.generate_code_v2(direct).device_code()
print(direct_code)
```

### Loopty

The two array annotations share the same symbolic length. Quoting them
delays evaluation until Loopty can resolve `n`. First call the kernel on
NumPy arrays, then build a schedule from the same function.

```python
from lanky.prelude import Real
from loopty import Arr, Fin, Schedule, kernel
from loopty.backends.executor import emit_code

@kernel
def scale(x: "Arr[Fin[n], Real]", y: "Arr[Fin[n], Real]"):
    for i in y.dom:
        y[i] = 2 * x[i] + 1

x = np.arange(129, dtype=np.float64)
y = np.empty_like(x)
scale(x, y)
np.testing.assert_array_equal(y, 2 * x + 1)

schedule = Schedule(scale, target="opencl")
mapped = (schedule.split(scale.i, 128)
          .on_groups(scale.i.outer)
          .on_items(scale.i.inner))
mapped_code = emit_code(mapped)
print(mapped_code)
```

### Inspect the common representation

```python
assert isinstance(mapped.kernel, lp.TranslationUnit)
for implementation in (direct, mapped.kernel):
    entry = implementation.default_entrypoint
    print(entry.inames)
    print(entry.instructions)

print(mapped.history)
for fact in mapped.facts():
    print(fact.kind, fact.status.value, fact.statement)
```

Both translation units map the outer index to group axis 0 and the inner
index to local axis 0. In each generated kernel, find the index equivalent
to `128 * get_group_id(0) + get_local_id(0)` and the guard that keeps it
below `n`. For `n = 129` only local ID 0 in the second group should write.
The two sources can differ in argument order, casts and spelling.

The Loopty history separates the split and two hardware mappings. The
`bijective` facts concern coverage of original iterations. The `monotone`
facts concern the order of required dependencies. The NumPy assertion
checks one reference input. Validating either generated kernel on a device
requires a separate run.

## Working with both projects

- **Writing a new kernel.** Start from the [Loopy tutorial](https://documen.tician.de/loopy/tutorial.html)
  for domains, instructions and transformation primitives. See
  [your first Loopty computation](first.md) for the typed route.
- **Using a Loopy feature directly.** Keep the translation unit as an
  explicit input to your own transforms. An independent edit to
  `mapped.kernel` falls outside the checks recorded on `mapped`.
  The [warp exchange](../examples/cuda/warp_exchange.py) uses Loopy directly
  with a collective supplied by Loopty's CUDA target.
- **Inspecting a backend.** Follow the [compilation stages](compilation.md)
  or try [GPU schedules and generated code](gpu.md) for a cooperative
  exchange with two rejected mappings.
- **Installing alongside existing Loopy code.** See the
  [supported Loopy and islpy combinations](loopy-main.md) and
  [backend compatibility notes](loopy-notes.md).
- **Zero-`loopy` AOT C99 & WebAssembly builds.** Keep `loopy` as the peer GPU
  backend while lowering CPU and WebAssembly schedules through the zero-`loopy`
  LIR pipeline and [AOT builder](aot.md).
