# Loopty

[Documentation](https://xywei.github.io/loopty/) · [Canonical recipes](docs/idioms.md) · [Loopty ❤️ Loopy](https://xywei.github.io/loopty/loopy.html) · [Elements](https://xywei.github.io/loopty/elements.html) · [Schedule inspector](https://xywei.github.io/loopty/inspect.html) · [Coming from Loopy or Triton](https://xywei.github.io/loopty/coming-from.html)

**Pythonic HPC**

[Run your first kernel](https://xywei.github.io/loopty/quickstart.html) · [Steps](https://xywei.github.io/loopty/steps.html) · [Explore an MPI deadlock](https://xywei.github.io/loopty/progress.html)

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

Reusable recipes live in `loopty.stdlib`. Benchmarking, device-keyed
autotuning, code/occupancy inspection, parity verification, and launch tracing
live in `loopty.tools` (`inspect`, `check_against_native`, `bench`,
`compare_schedules`, `tune`, `trace_launches`), strictly above the
[core package](docs/layers.md).

For a one-page cheat sheet of modern v0.10+ patterns (`dims`, `Arr[n, m, T]`,
`DType`/`Const`, count-free `Ragged("fam")`, `scratch()`, `parallel_for(...,
device="auto")`, and `Schedule.launch(..., checking_once=...)`), see
[Canonical Loopty Recipes](docs/idioms.md).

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
| Inspect a camera frame for scratches | [Write a mask and review queue](https://xywei.github.io/loopty/step-2.html) |
| Compare CPU and GPU execution with real data | [Run a spectrometer scan](https://xywei.github.io/loopty/step-4.html) |
| Estimate staffing and compare execution costs | [Warehouse orders](https://xywei.github.io/loopty/step-1.html) |
| Divide work across computers | [Plate cooling](https://xywei.github.io/loopty/step-3.html) |
| Detect a signal in a noisy recording | [Audio matching](https://xywei.github.io/loopty/step-5.html) |
| Compare GPU schedules with cuBLAS | [Separable transforms](https://xywei.github.io/loopty/step-6.html) |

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
