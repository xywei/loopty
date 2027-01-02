# Loopty

**Pythonic HPC**

Write a numerical `@kernel` in Python and run it on NumPy. Then transform it with a checked `Schedule`, check numerical soundness (`PrecisionBudget`, `lint_numerics`, ISL & Lean), and compile it for a CPU, a GPU, WebAssembly, or an ahead-of-time library via `StageBundle` and `loopty.aot`.

## Write, run, schedule, compile

A transpose turns rows into columns. In the kernel below `i` is a row number, `j` is a
column number, and `a.dom` gives all valid pairs. A schedule chooses the order in which
to visit them.

```python
import numpy as np
from loopty import Arr, Real, Schedule, dims, kernel

n, m = dims("n m")

@kernel
def transpose(a: Arr[n, m, Real], b: Arr[m, n, Real]):
    for i, j in a.dom:
        b[j, i] = a[i, j]

a = np.random.rand(100, 60)
b = np.zeros((60, 100))
transpose(a, b)                        # runs on NumPy: the reference result

s = Schedule(transpose, target="c")
i, j = transpose.i, transpose.j
blocks = s.tile(i, j, 8, 8)
print(blocks.nest)                     # the loops, from the outside in

fast = blocks.compile_c()              # needs a C compiler
out = np.zeros((60, 100))
fast(a, out)
assert (out == b).all()
```

`s.interchange(j, i)` would visit the columns first. Each step gives a new schedule and
leaves `s` as it was, so you can compare several. A transpose writes each cell once, so
any order works. In a stencil another order can move a read ahead of its write. Loopty
then refuses the step, and the [inspector](inspect.md) shows the two iterations involved.

[Install Loopty](setup.md), jump to the [cheat sheet](cheatsheet.md), or follow
the [quickstart](quickstart.md). Loopty is early research software, and names
still change. Please report what breaks in an
[issue](https://github.com/xywei/loopty/issues).

## Start from what you know

<div class="paths routes"><div><b>Learn parallel computing</b><p>Start with a table of six numbers. No installation needed.</p><a href="first.md">Move six numbers →</a><a href="causality.md">Coordinate two workers →</a><a href="lab.md">Experiment with memory and rounding →</a></div><div><b>Develop GPU kernels</b><p>Go directly to launch geometry, data placement and synchronization.</p><a href="for-gpu-experts.md">Coming from CUDA / OpenCL / Loopy →</a><a href="gpu.md">CUDA and OpenCL mapping →</a><a href="coming-from.md">From Loopy or Triton →</a><a href="symbolic-groups.md">Check cross-group aliasing →</a></div></div>

The [steps](steps.md) include [detecting scratches in images](step-2.md),
[estimating cooling time](step-3.md), [comparing a separable transform
with cuBLAS](step-6.md), and [compiling a transformer classifier to WebAssembly](step-7.md). Each includes a complete Python program.

[Follow data from a device to another worker](hierarchy.md)
or [step through an MPI deadlock](progress.md).

[Loopty ❤️ Loopy](loopy.md) shows how Loopty builds on Loopy’s model of loops and transformations. [The Zen of Loopty](zen.md) shows good and bad style side by side. [Four optimization studies](studies.md) show how traversal, arithmetic and memory choices affect real kernels.

Use the [illustrated glossary](glossary.md) for terminology or browse the [Elements of computation](elements.html) by task, operation or API layer.

[Follow one cell through a schedule](coordinates.md), [compare two edits](interactions.md)
or try a [custom processor mesh](mesh.md). For CPU performance, see
[vectorization and repeated calls](host.md); for browsers and Cloudflare Workers, see [WebAssembly & SIMD128](wasm.md).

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

[Run more layouts and traversals](../examples/reshape_layouts.py) or
[translate a kernel from Loopy or Triton](coming-from.md).

## Choose what to change

| Question | Start here |
| --- | --- |
| How do I write good Loopty? | [Cheat sheet](cheatsheet.md), [The Zen of Loopty](zen.md), [Canonical recipes](idioms.md) (`MultiFin` 1D/2D/3D), [Local arrays & static typing](typing.md) (`Optional[Arr]`), and the [skill for coding agents](../skills/idiomatic-loopty/SKILL.md) |
| Is there a ready-made verified numerical method (Krylov, FFT, ODE, Cholesky, CSR)? | [Verified numerical methods (`loopty.methods`)](methods.md) |
| How do I build self-contained `.so`/`.a`/Wasm/wheel AOT bundles, target-polymorphic `StageBundle`s (`from_specs`/`for_target`/`for_params`), `DispatchBundle`s, or call C/Fortran via `@loopty.foreign`? | [AOT libraries, `StageBundle`, wheels & FFI](aot.md) |
| Would my claim also hold of a wrong kernel? | [Can your claim fail?](teeth.md) |
| What is proved, what is tested, and what do I have to trust? | [What you can rely on](trust.md) |
| How do `CheckedCallGate`, `lanky` proof witnesses, `PrecisionBudget`, `lint_numerics`, and Lean checks guarantee soundness? | [Soundness, precision & numerics](verification-and-numerics.md) and [Lean checks](lean-checks.md) |
| What does my build assume, and did that grow since the last one? | [The verdict of a build](verdict.md) |
| How far may a result be from the real value, and what is right at a tie? | [Say how close is close enough](tolerance.md) |
| Which occurrence of a value do I mean? | [Select an expression](selection.md) |
| When should a copy exist? | [Plan a movement](movement.md) |
| How many device kernels run? | [Inspect the launch plan](compilation.md) |
| Can two independent calls share one launch? | [Run them side by side](beside.md) |
| Which input cells belong to this tile? | [Compute its footprint](footprints.md) |
| Where does a tile fit on a device? | [Memory spaces and layouts](hardware.md) |
| Can a library function implement this part? | [Replace a scalar expression](implementation.md) |
| What makes a schedule legal? | [Inspect the evidence](inspect.md) |
| How fast can this schedule run, and what limits it? | [Roofline, profiler & contracts](roofline.md) and [compiler hints & quirk benchmarks](compiler-hints.md) |
| How do I fuse, quantize, slice, or arena-lower a multi-stage `@kernel`? | [Multi-stage schedules & quantization](pipelines-and-quantization.md) |
| How do I target NVIDIA CUDA or tensor cores? | [CUDA](cuda.md) |
| How do I explore alternatives? | [Compose recipes](composing.md) and [use an external search](egraphs.md) |
| Is there a better formula for this sum or function? | [Mathematical derivations](derive.md) |

Loopty records the evidence for each step. A legality check answers whether a change respects the dependencies. Measure runtime separately on the intended hardware.

## Three views of a computation

The [interactive graph explorer](graphs.md) follows one exchange between four workers. Switch views to see why a change is valid and which alternatives fail.

| Question | View | Inspect |
| --- | --- | --- |
| Which inputs contribute to an output? | Values | [Expressions and uses](selection.md) |
| Which workers have to wait? | Execution | [Events and visibility](effects.md) |
| How did the implementation change? | Derivations | [Compare transform orders](contracts.md) |

<div class="paths"><a href="elements.html"><b>Browse operations ↗</b>Find an operation by what you want to do.</a><a href="inspect.md"><b>Inspect a schedule ↗</b>Trace a failed tiling to a pair of iterations.</a></div>

## Loopty and Lanky

[Lanky](https://github.com/xywei/lanky) is for mathematics that you write as Python and
can run. Loopty is for fast kernels. A fact goes to Lanky: a softmax stays the same when
you subtract one number from all scores. A method goes to Loopty: walk the scores block by
block and subtract the largest one so far ([streaming](streaming.md)). Loopty uses Lanky
and installs it. Lanky works without Loopty.
[Where a change belongs](layers.md) says more.

These pages follow **main**. Use the [checkout instructions](../README.md#run-it) for the newest examples.
