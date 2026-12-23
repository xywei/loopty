# Loopty

**Pythonic HPC**

Write numerical kernels in typed Python. Compose schedules, explore implementations, and check transformations against their mathematical specifications.

> **Experimental & actively evolving (pre-1.0).** Loopty is early and unstable — APIs, syntax, and internals may change as we refine the compiler on real workloads. It already verifies and compiles real kernels across C, OpenCL, CUDA, and freestanding WebAssembly Relaxed SIMD (from billion-DOF 3D Fast Multipole solvers and GPU FlashAttention to a `13.7 KiB` sub-10ms edge transformer in [Step 7](step-7.md)), with much stronger capabilities in progress. Discussions, sharp criticisms, bug reports, and ideas are warmly welcome on [GitHub Issues](https://github.com/xywei/loopty/issues) and [Discussions](https://github.com/xywei/loopty/discussions).

<div class="paths routes"><div><b>Learn parallel computing</b><p>Start with a table of six numbers. No installation needed.</p><a href="first.md">Move six numbers →</a><a href="causality.md">Coordinate two workers →</a><a href="lab.md">Experiment with memory and rounding →</a></div><div><b>Develop GPU kernels</b><p>Go directly to launch geometry, data placement and synchronization.</p><a href="for-gpu-experts.md">Coming from CUDA / OpenCL / Loopy →</a><a href="gpu.md">CUDA and OpenCL mapping →</a><a href="coming-from.md">From Loopy or Triton →</a><a href="symbolic-groups.md">Check cross-group aliasing →</a></div></div>

The [steps](steps.md) include [detecting scratches in images](step-2.md),
[estimating cooling time](step-3.md), [comparing a separable transform
with cuBLAS](step-6.md), and [compiling a transformer classifier to WebAssembly](step-7.md). Each includes a complete Python program.

[Follow data from a device to another worker](hierarchy.md)
or [step through an MPI deadlock](progress.md).

[Loopty ❤️ Loopy](loopy.md) shows how Loopty builds on Loopy’s model of loops and transformations. Read [The Zen of Loopty](zen.md) (or load the [idiomatic-loopty skill](../skills/idiomatic-loopty/SKILL.md)) for the design principles and "Don't / Do" patterns shared by humans and coding agents, or explore [four optimization studies](studies.md) to see how traversal, arithmetic and memory choices affect real kernels.

Use the [illustrated glossary](glossary.md) for terminology or browse the [Elements of computation](elements.html) by task, operation or API layer.

[Follow one cell through a schedule](coordinates.md), [compare two edits](interactions.md)
or try a [custom processor mesh](mesh.md). For CPU performance, see
[vectorization and repeated calls](host.md); for browsers and Cloudflare Workers, see [WebAssembly & SIMD128](wasm.md).

## Three views of a computation

The [interactive graph explorer](graphs.md) follows one exchange between four workers. Switch views to see why a change is valid and which alternatives fail.

| Question | View | Inspect |
| --- | --- | --- |
| Which inputs contribute to an output? | Values | [Expressions and uses](selection.md) |
| Which workers have to wait? | Execution | [Events and visibility](effects.md) |
| How did the implementation change? | Derivations | [Compare transform orders](contracts.md) |

<div class="paths"><a href="elements.html"><b>Browse operations ↗</b>Find an operation by what you want to do.</a><a href="inspect.md"><b>Inspect a schedule ↗</b>Trace a failed tiling to a pair of iterations.</a></div>

## Schedule a transpose

A transpose turns rows into columns. The kernel below is a small function that describes that job. Here `i` is a row number, `j` is a column number and `a.dom` gives all valid pairs. A schedule chooses the order in which to visit them.

```python
from __future__ import annotations
from lanky.prelude import Real
from loopty import Arr, Fin, Schedule, kernel

@kernel
def transpose(a: Arr[Fin[n], Fin[m], Real], b: Arr[Fin[m], Fin[n], Real]):
    for i, j in a.dom:
        b[j, i] = a[i, j]
```

Call the kernel with NumPy-backed arrays to get a reference result. To change the traversal order, start from the same schedule for each variant.

```python
s = Schedule(transpose)
i, j = transpose.i, transpose.j
columns = s.interchange(j, i)
blocks = s.tile(i, j, 8, 8)
print(blocks.nest)
```

Both variants leave the original schedule intact. A transpose has independent writes, so either traversal works. For a stencil, changing the order can move a read ahead of its write. The [inspector](inspect.md) shows the two iterations involved.

[Run the transpose example](../examples/reshape_layouts.py) or [translate a kernel from Loopy or Triton](coming-from.md).

## Compose schedule recipes

A recipe takes a schedule and returns a schedule. Here `blocked` adds a tiling step to an existing recipe. Vary `width` to try different tile sizes.

```python
from loopty.stdlib.transforms import compose

def blocked(recipe, width):
    return compose(recipe, lambda p: p.tile(j, i, width, width))

def swap(p):
    return p.interchange(j, i)

candidate = blocked(swap, 8)(s)
```

Two recipes can produce the same iteration order through different steps. [Compare their orders](laws.md) over symbolic sizes, or inspect an example where they differ.

## Choose what to change

| Question | Start here |
| --- | --- |
| How do I write idiomatic Loopty? | [The Zen of Loopty](zen.md) & [idiomatic-loopty skill](../skills/idiomatic-loopty/SKILL.md) |
| How do I derive recurrences, Clenshaw, EFTs, minimax, or Clifford kernels? | [Mathematical derivations (`loopty.derive`)](derive.md) |
| Which occurrence of a value do I mean? | [Select an expression](selection.md) |
| When should a copy exist? | [Plan a movement](movement.md) |
| How many device kernels run? | [Inspect the launch plan](compilation.md) |
| Can two independent calls share one launch? | [Run them side by side](beside.md) |
| Which input cells belong to this tile? | [Compute its footprint](footprints.md) |
| Where does a tile fit on a device? | [Memory spaces and layouts](hardware.md) |
| Can a library function implement this part? | [Replace a scalar expression](implementation.md) |
| What makes a schedule legal? | [Inspect the evidence](inspect.md) |
| How fast can this schedule run, and what limits it? | [Roofline, profiler & contracts](roofline.md) |
| How do I fuse, quantize, or arena-lower a whole pipeline? | [Pipelines & quantization](pipelines-and-quantization.md) |
| How do I target NVIDIA CUDA or tensor cores? | [CUDA](cuda.md) |
| How do I explore alternatives? | [Compose recipes](composing.md) and [use an external search](egraphs.md) |

Loopty records the evidence for each step. A legality check answers whether a change respects the dependencies. Measure runtime separately on the intended hardware. See the [9-package design guide](layers.md) for the strict DAG across `ir`, `verify`, `backends`, `schedule`, `derive`, `pipeline`, `perf`, `migrate`, and `stdlib`.

These pages follow **main**. Use the [checkout instructions](../README.md#run-it) for the newest examples. Start with the [quickstart](quickstart.md) for a first compiled kernel.
