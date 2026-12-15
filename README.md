# Loopty

[Documentation](https://xywei.github.io/loopty/) · [Loopty ❤️ Loopy](https://xywei.github.io/loopty/loopy.html) · [Elements](https://xywei.github.io/loopty/elements.html) · [Schedule inspector](https://xywei.github.io/loopty/inspect.html) · [Coming from Loopy or Triton](https://xywei.github.io/loopty/coming-from.html)

**Pythonic HPC**

[Run your first kernel](https://xywei.github.io/loopty/step-00.html) · [Applications](https://xywei.github.io/loopty/showcases.html) · [Explore an MPI deadlock](https://xywei.github.io/loopty/progress.html)

Write numerical kernels in typed Python. Compose schedules, explore implementations, and check transformations against their mathematical specifications.

Run a kernel on NumPy or compile it with Loopy for C or OpenCL. If a transformation would make a read run before its write, the diagnostic identifies the two iterations involved.

[Execution plans](docs/execution.md) connect compiled kernels, transfers and library calls. The [synchronization checker](docs/effects.md) identifies missing handoffs between them.

New to parallel computing? [Move six numbers](https://xywei.github.io/loopty/first.html) and [coordinate two workers](https://xywei.github.io/loopty/causality.html) directly in the browser.

[CUDA and OpenCL reference](https://xywei.github.io/loopty/gpu.html) · [Three graph views](https://xywei.github.io/loopty/graphs.html) · [Transformation contracts](https://xywei.github.io/loopty/contracts.html)

## Computations and schedules

A kernel defines what to compute. A schedule specifies how to run it.
For example, the same transpose can traverse rows, traverse columns or
work in tiles. Each schedule retains its history and the checks for its steps.

A recipe is a Python function that takes a schedule and returns another one.
You can [compose recipes](docs/composing.md), generate variants and
[compare their iteration orders](docs/laws.md) over symbolic domains.
The [interactive table](https://xywei.github.io/loopty/elements.html)
groups operations by purpose and links each one to its implementation.

Reusable recipes live in `loopty.stdlib`. Search and benchmarking run
outside the [core package](docs/layers.md).

Use the [compilation guide](docs/compilation.md) to inspect how a kernel or
program maps to device launches.

See [memory spaces and layouts](docs/hardware.md) for an OpenCL scratchpad
and a transfer adapter for a custom device.

## Install

For use in your own project, install `loopty` in a Python 3.12 or 3.13
environment. Running compiled C kernels also requires a C compiler.

```sh
python -m pip install loopty
```

This installs Loopy 2025.2. Loopty also runs on Loopy's main branch, so it
installs next to a project that pins it; `loopty --version` names the Loopy
in use. See [running on Loopy main](https://github.com/xywei/loopty/blob/main/docs/loopy-main.md).

## Run it

Try the sparse matrix–vector product from a development checkout. Clone
Lanky alongside Loopty so uv can resolve the local dependency.

```sh
git clone https://github.com/xywei/lanky.git
git clone https://github.com/xywei/loopty.git
cd loopty
uv sync --group dev --python 3.13
uv run lanky check examples/spmv.py
uv run loopty run examples/spmv.py
```

Each row in this matrix can have a different number of entries. The kernel
loops over the entries that belong to row `r` and uses their column indices
to read the input vector:

```python
for r in y.dom:
    y[r] = reduce_sum(val[r, j] * x[col[r, j]] for j in val.dom[r])
```

The first command after setup explains why those accesses are valid. For
example, the declared column type `Fin[m]` places every column index inside
the length-`m` vector. The second command compiles the program and compares
its output with the native run on the example inputs. [Full kernel and worked output](https://github.com/xywei/loopty/blob/main/docs/quickstart.md)

<details>
<summary>Two excerpts from the checker</summary>

The sparse product gets its indirect-read bound from the column type.

```console
$ lanky check examples/spmv.py
...
decided  type           spmv.py:114  spmv           x[col[r, j]] is in bounds by type (col[r, j] : Fin(m))
...
```

The pair-interaction example reads a triangular array. Here isl uses the
iteration domain to check one of the reduction's subscripts.

```console
$ lanky check examples/pairs.py
...
decided  isl          pairs.py:79  pairs  f[k, p] is in bounds for every instance of e[p] = reduce_sum(...) + reduce_sum(...) (pairs.py:79)
...
```

</details>

## Explore

| If you want to… | Start here |
| --- | --- |
| Investigate an optimization claim | [Cooling and spectral decisions](https://xywei.github.io/loopty/research.html) |

| Inspect a camera frame for scratches | [Write a mask and review queue](https://xywei.github.io/loopty/step-51.html) |
| Compare CPU and GPU execution with real data | [Run a spectrometer scan](https://xywei.github.io/loopty/step-53.html) |
| Run a typed kernel with automatic output allocation | [Image edges](https://xywei.github.io/loopty/step-17.html) |
| Divide work across unequal computers | [Interactive network model](https://xywei.github.io/loopty/step-22.html) |
| Use spare hardware over SSH | [Hardware is expensive. Use what you have.](https://xywei.github.io/loopty/step-25.html) |
| Plan a workload | [Tune a lab cluster](https://xywei.github.io/loopty/step-40.html) or [compare GPU costs under a deadline](https://xywei.github.io/loopty/step-41.html) |
| Measure the cost of an optimization | [Try different billing rules on real CPU and GPU measurements](https://xywei.github.io/loopty/step-49.html) |
| Repeat an agent’s optimization and inspect its evidence | [Recipe replay](https://xywei.github.io/loopty/step-24.html) |
| See a loop interchange refused and inspect the conflicting iterations | [Stencil walkthrough](https://github.com/xywei/loopty/blob/main/docs/quickstart.md#the-stencil-and-a-transformation-that-is-refused) |
| Follow a Taylor reconstruction from its mathematical claim to its compiled schedule | [Laplace local-to-particle example](https://github.com/xywei/loopty/blob/main/examples/l2p.py) |
| Write attention with sinks as the math says it and derive FlashAttention's streaming loop from it by three schedule steps: split the sum into blocks, keep it running, offset it by the running max | [Attention example](https://github.com/xywei/loopty/blob/main/examples/attention.py) |
| Trace a NumPy-style expression into an inspectable program | [Array expressions](https://github.com/xywei/loopty/blob/main/docs/array-expressions.md) |
| Choose where an intermediate lives and check which write each read observes | [Storage plans](https://github.com/xywei/loopty/blob/main/docs/storage-plans.md) |
| Explore equivalent expressions with named claims and check the resulting schedules | [Experimental equality saturation](docs/egraphs.md) |
| Write a typed kernel and run agent-led experiments | [Kernel skills](.agents/skills/loopty-kernels/SKILL.md) · [Evolution driver](.agents/skills/loopty-evolution/SKILL.md) |
| Inspect CPU and CUDA prototypes on stock Loopy | [Benchmark kernels](docs/loopy-extensions.md) |
| Decide per machine whether to precompute a table, recompute a value or tabulate a special function | [Precompute and search](https://github.com/xywei/loopty/blob/main/docs/precompute-search.md) · [Gaussian pair example](https://github.com/xywei/loopty/blob/main/examples/gaussian_pairs.py) |
| Call a Hopper tensor core from a loopy kernel, with its contract checked (experimental, not fast yet) | [CUDA target](https://github.com/xywei/loopty/blob/main/docs/cuda.md) · [BF16 matrix product](https://github.com/xywei/loopty/blob/main/examples/cuda/gemm_bf16.py) |
| Understand which checks use isl, Lean, or a numerical comparison | [Lean and proof coverage](https://github.com/xywei/loopty/blob/main/docs/lean-checks.md) · [Device runs](https://github.com/xywei/loopty/blob/main/docs/device-runs.md) |

The [example catalogue](https://github.com/xywei/loopty/blob/main/examples/README.md) gives commands and output for
the other kernels. For toolchains and compatibility, see [installation and
optional tools](https://github.com/xywei/loopty/blob/main/docs/setup.md) and the [Loopy compatibility notes](https://github.com/xywei/loopty/blob/main/docs/loopy-notes.md).

## Project status

One release runs on Loopy 2025.2 and on Loopy's main branch, whose domains
are namedisl sets. The 2025.2 side goes when a Loopy release on namedisl is
on PyPI. Experimental storage and scheduling capabilities have explicit
coverage and adoption conditions. [Running on Loopy main](https://github.com/xywei/loopty/blob/main/docs/loopy-main.md) · [Backend roadmap](https://github.com/xywei/loopty/issues/354) · [Changelog](https://github.com/xywei/loopty/blob/main/CHANGELOG.md)

For the earlier long-form walkthrough, architecture notes, and implementation history, see the [archived project overview](https://github.com/xywei/loopty/blob/2ef8cd661e144bc789cbd376ce09cf9598e70eaa/README.md).

## AI disclosure

This project is developed with substantial assistance from AI coding agents
(Anthropic's Claude, via Claude Code). Design, direction, and review are by
Xiaoyu Wei. Generated text and code are reviewed before release, but readers
should assume AI involvement throughout.

## License

[MIT](https://github.com/xywei/loopty/blob/main/LICENSE).
