# Coming from Loopy, Triton or NumPy

[Loopty ❤️ Loopy](loopy.md) follows one example through both Python interfaces and explains how they fit together.

Already mapping tiles to hardware? [GPU schedules and generated code](gpu.md)
compares the OpenCL and CUDA paths and shows how to inspect barrier placement
and rejected mappings.

Start with one operation you already know. Keep a reference result, then change one scheduling choice at a time. Here the same vector addition has a CPU and a work-group schedule.

```python
from __future__ import annotations
from lanky.prelude import Real
from loopty import Arr, Fin, Schedule, kernel

@kernel
def add(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real], z: Arr[Fin[n], Real]):
    for i in z.dom:
        z[i] = x[i] + y[i]

cpu = Schedule(add, target="c").simd(add.i)
gpu = (Schedule(add, target="opencl")
       .split(add.i, 128)
       .on_groups(add.i.outer)
       .on_items(add.i.inner))
```

`Real` here uses double precision. Check device support and match your reference dtype. The OpenCL schedule describes work groups and work items. It can target any suitable OpenCL device. Inspect `gpu.nest`, `gpu.history` and `gpu.buildable` before compiling.

## From Loopy

If you normally [start with a domain and instructions](https://documen.tician.de/loopy/tutorial.html), read `Fin[n]` as the range `0 <= i < n`. Iterating over `z.dom` binds that index. Reusing `n` ties all three lengths together.

| In Loopy | Here |
| --- | --- |
| An iname such as `"i"` | A handle such as `add.i` |
| `split_iname` with an inner length | `.split(add.i, 128)` produces `outer` and `inner` handles |
| Tags `g.0` and `l.0` | `.on_groups(...)` and `.on_items(...)` |
| A transformation sequence | A [recipe](composing.md) that returns a new schedule |

Keep existing Loopy programs where you need arbitrary instructions or substitutions. Port a small region by writing its typed reference and testing it first. Loopty lowers supported schedules through Loopy. See [version compatibility](loopy-main.md) and [backend limits](loopy-notes.md).

## From Triton

In [Triton's vector addition](https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html), a program ID selects a block, offsets select elements, and masked loads and stores handle the tail. Here the outer index selects a group and the inner index selects a work item. The original domain still bounds the valid indices. Try lengths 127, 128 and 129 to exercise both sides of the boundary.

A Triton program operates on a block of values. A work item in this mapping computes one scalar. There is no one-to-one correspondence between a Triton program, a thread and a warp. Treat `128` as a choice to measure. For explicit movement see [storage plans](movement.md). For NVIDIA-specific work check the [experimental CUDA target](cuda.md).

If you use [`triton.autotune`](https://triton-lang.org/main/python-api/generated/triton.autotune.html), put your configurations in Python recipes and time the legal candidates externally. Compare equal work, dtypes, synchronization and data transfer boundaries. The [inspector](inspect.md) explains evidence before you time anything.

## From NumPy

`Arr` pairs a value with an index domain. Wrap NumPy arrays in the domains your kernel expects and call the kernel directly. Keep that output to compare with each compiled implementation. The [quickstart](quickstart.md) walks through the calls. For an expression written in terms of whole arrays, see [array tracing](array-expressions.md).
