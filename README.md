# Loopty

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25638406.svg)](https://doi.org/10.5281/zenodo.25638406)

**Pythonic HPC.** Write a numerical kernel in Python and run it on NumPy.
Then schedule it and compile it for a CPU, a GPU or the browser.

```sh
python -m pip install loopty
```

```python
import numpy as np
from loopty import Arr, Real, Schedule, dims, kernel, reduce_sum

m, k, n = dims("m k n")

@kernel
def matmul(A: Arr[m, k, Real], B: Arr[k, n, Real], C: Arr[m, n, Real]):
    for i, j in C.dom:
        C[i, j] = reduce_sum(A[i, p] * B[p, j] for p in A.dom[i])

A, B = np.random.rand(30, 40), np.random.rand(40, 20)

slow = np.zeros((30, 20))
matmul(A, B, slow)                  # run it: plain Python on NumPy arrays
assert np.allclose(slow, A @ B)

tiled = Schedule(matmul, target="c").tile(matmul.i, matmul.j, 8, 8)
fast = tiled.compile_c()            # compile it: C, for this machine

out = np.zeros((30, 20))
fast(A, B, out)
assert np.allclose(out, slow)
```

The kernel says what to compute. The schedule says in which order, and where.
`Arr[m, k, Real]` is an `m` by `k` array of real numbers (`float64` here), and
`C.dom` is all index pairs of `C`.

[Cheat sheet](https://xywei.github.io/loopty/cheatsheet.html) ·
[Quickstart](https://xywei.github.io/loopty/quickstart.html) ·
[Methods catalogue](https://xywei.github.io/loopty/methods.html) ·
[AOT, `StageBundle` & FFI](https://xywei.github.io/loopty/aot.html) ·
[What you can rely on](https://xywei.github.io/loopty/trust.html) ·
[Soundness & numerics](https://xywei.github.io/loopty/verification-and-numerics.html) ·
[Documentation](https://xywei.github.io/loopty/)

> [!NOTE]
> Loopty is early research software, before version 1.0. Names and behavior still
> change. Please report what breaks in an [issue](https://github.com/xywei/loopty/issues).

## A wrong schedule is refused

The stencil `u[t + 1, i] = (u[t, i - 1] + u[t, i + 1]) / 2` computes each time level
from the one before it. Square tiles over `t` and `i` would read some values before
they are written. Loopty refuses them and names two iterations that would run in the
wrong order. It accepts the tiles once the space loop is skewed by time:

```console
$ python examples/stencil_skew.py
...
Schedule(jacobi).tile(jacobi.t, jacobi.i, 8, 8) ->
...
  witness: u[t + 1, i] = (u[t, i - 1] + u[t, i + 1]) / 2 (stencil_skew.py:61) at t=0, i=8 runs before the same statement at t=1, i=7, where nt=16, nx=16
...
accepted: Schedule(jacobi, target='c').skew(jacobi.i, by=jacobi.t).tile(jacobi.t, jacobi.i, 8, 8)
...
```

This check is about the order of reads and writes, and it holds for all array sizes.
It says nothing of rounding or of the C compiler. For those there is a test:
`loopty run` compares the compiled kernel with the NumPy run on example inputs.
[See why a schedule is refused](https://xywei.github.io/loopty/inspect.html)

## The same kernel on a GPU

Map loops to blocks and threads, and read the CUDA code. This needs no GPU:

```python
from loopty import emit_code

gpu = (
    Schedule(matmul, target="cuda")
    .tile(matmul.i, matmul.j, 16, 16)
    .on_groups(matmul.i.outer, axis=1).on_groups(matmul.j.outer, axis=0)
    .on_items(matmul.i.inner, axis=1).on_items(matmul.j.inner, axis=0)
)
print(emit_code(gpu))
```

`on_groups` is `blockIdx` and `on_items` is `threadIdx`. The
[guide for GPU programmers](https://xywei.github.io/loopty/for-gpu-experts.html) goes on
to shared memory, barriers, unrolling and register use. Other targets are
[OpenCL](https://xywei.github.io/loopty/gpu.html) and
[WebAssembly](https://xywei.github.io/loopty/wasm.html).

## A better formula

A better formula can save more time than a better loop order. `loopty.derive` is a
library of such methods. It rewrites the kernel, and you schedule the result
like any other. Here Clenshaw's recurrence takes the place of a sine and a cosine in
every term:

```python
from loopty import derive
from loopty.derive import FourierCosSin
from loopty.math import cos, sin

@kernel
def series(a: Arr[k, Real], b: Arr[k, Real], phi: Arr[n, Real], out: Arr[n, Real]):
    for i in out.dom:
        out[i] = reduce_sum(
            a[p] * cos(p * phi[i]) + b[p] * sin(p * phi[i]) for p in a.dom
        )

faster = derive(series).clenshaw("out", "p", family=FourierCosSin)
print(faster.explain())
fast_series = faster.schedule(target="c").compile_c()
```

`explain()` says how each step was checked. This one is `tested`: the old and the new
kernel gave the same numbers on a few drawn inputs.
[All methods, and what is checked of each](https://xywei.github.io/loopty/derive.html)

## Loopty and Lanky

[Lanky](https://github.com/xywei/lanky) is for mathematics that you write as Python
and can run. Loopty is for fast kernels.

- **A fact goes to Lanky.** For example: a softmax stays the same when you subtract one
  number from all scores ([online_softmax.py](https://github.com/xywei/lanky/blob/main/examples/online_softmax.py)).
- **A method goes to Loopty.** For example: walk the scores block by block and subtract
  the largest one so far ([streaming](https://xywei.github.io/loopty/streaming.html)).

Loopty uses Lanky and installs it. Lanky works without Loopty. Some older facts are
still in `loopty.stdlib`.

## Install

Loopty needs Python 3.12 or 3.13, and a C compiler to run compiled C kernels.

```sh
python -m pip install loopty
```

It is built on [Loopy](https://github.com/inducer/loopy) and installs Loopy 2025.2. It
also runs on [Loopy's main branch](https://xywei.github.io/loopty/loopy-main.html).
OpenCL, CUDA and WebAssembly need [extra tools](https://xywei.github.io/loopty/setup.html).

If you work with a coding agent, `loopty install-skill --global` gives it
[instructions for Loopty](https://github.com/xywei/loopty/blob/main/skills/idiomatic-loopty/SKILL.md).

## Run it

The examples are in the repository:

```sh
git clone https://github.com/xywei/loopty.git
cd loopty
uv sync --group dev --python 3.13
uv run python examples/spmv.py         # run a sparse matrix product on NumPy
uv run lanky check examples/spmv.py    # say what holds, and what decided it
uv run loopty run examples/spmv.py     # compile it and compare with NumPy
```

With Loopty from PyPI, check out the tag of your version instead and leave out `uv run`.

## Where to go next

| If you want to | Start here |
| --- | --- |
| See the one-page playbook (`Fin.loop`, `MultiFin`, `Optional[Arr]`, `StageBundle`, `PrecisionBudget`, `lint_numerics`) | [Cheat sheet](https://xywei.github.io/loopty/cheatsheet.html) |
| Browse verified numerical methods (`loopty.methods`: Krylov, FFT, Cholesky, ODE, CSR) | [Numerical methods catalogue](https://xywei.github.io/loopty/methods.html) |
| Ship single-`cc` target-polymorphic `StageBundle`s (`from_specs`/`for_target`/`for_params`), `DispatchBundle`s, AOT wheels, or `@loopty.foreign` C/Fortran FFI | [AOT libraries, wheels & FFI](https://xywei.github.io/loopty/aot.html) |
| Understand Soundness-by-Construction (`CheckedCallGate`, Lean proofs, `PrecisionBudget`, `lint_numerics`) | [Soundness, precision & numerics](https://xywei.github.io/loopty/verification-and-numerics.html) · [Lean checks](https://xywei.github.io/loopty/lean-checks.html) |
| Write zero-`noqa` typed kernels with `local(...)`, `Annotated[Arr, ...]`, and `Optional[Arr[...]]` | [Local arrays & static typing](https://xywei.github.io/loopty/typing.html) |
| Write one 1D/2D/3D kernel with `MultiFin`, `unroll_sum`, and `stencil_offsets` | [Canonical recipes](https://xywei.github.io/loopty/idioms.html) |
| Attach opt-in compiler hints (`Schedule.with_compiler_hint`) & ABBA quirk benchmarks | [Compiler hints & quirks](https://xywei.github.io/loopty/compiler-hints.html) |
| Learn what a kernel is, in the browser | [Your first computation](https://xywei.github.io/loopty/first.html) |
| Build a complete program, step by step | [Steps](https://xywei.github.io/loopty/steps.html) |
| See what each example prints | [Examples](https://github.com/xywei/loopty/blob/main/examples/README.md) |
| Find a schedule step by what it does | [Elements](https://xywei.github.io/loopty/elements.html) |
| Write a schedule that you can reuse | [Compose recipes](https://xywei.github.io/loopty/composing.html) |
| Join many kernels into one program | [Pipelines](https://xywei.github.io/loopty/pipelines-and-quantization.html) |
| Move existing C, Python or Loopy code | [Migration](https://xywei.github.io/loopty/migrate.html) |
| Find what limits the speed | [Roofline and profiler](https://xywei.github.io/loopty/roofline.html) |
| Write Loopty in good style | [The Zen of Loopty](https://xywei.github.io/loopty/zen.html) |
| Change Loopty itself | [Where a change belongs](https://xywei.github.io/loopty/layers.html) |

[Changelog](https://github.com/xywei/loopty/blob/main/CHANGELOG.md) ·
[Open work on the Loopy backend](https://github.com/xywei/loopty/issues/354)

## AI disclosure

This project is developed with substantial assistance from AI coding agents
(Anthropic's Claude, via Claude Code). Design, direction, and review are by
Xiaoyu Wei. Generated text and code are reviewed before release, but readers
should assume AI involvement throughout.

## Citing

If you use Loopty in your work, please cite it via its permanent Zenodo concept
DOI ([`10.5281/zenodo.25638406`](https://doi.org/10.5281/zenodo.25638406), which
always resolves to the latest release) or the metadata in
[CITATION.cff](https://github.com/xywei/loopty/blob/main/CITATION.cff) (also
available from GitHub's "Cite this repository" button):

```bibtex
@software{wei_loopty,
  author  = {Wei, Xiaoyu},
  title   = {Loopty},
  doi     = {10.5281/zenodo.25638406},
  url     = {https://github.com/xywei/loopty},
  year    = {2026}
}
```

## License

[MIT](https://github.com/xywei/loopty/blob/main/LICENSE).
