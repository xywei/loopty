# Installation and optional tools

Loopty runs on Loopy 2025.2 with islpy 2025.2.5 up to 2026.1. It supports
Python 3.12 and 3.13; 3.14 is not tested yet. Use one of those interpreters
when creating your environment.

Loopty also runs on Loopy's main branch, whose domains are namedisl sets, so
it installs next to a project that pins Loopy main. `loopty --version` names
the Loopy in use. See [Running on loopy main](loopy-main.md).

## Run examples from a release

In an activated Python 3.12 or 3.13 environment, install the package and
check out its matching example files. For example, for version 0.16.1:

```sh
python -m pip install "loopty==0.16.1"
git clone --branch v0.16.1 https://github.com/xywei/loopty.git
cd loopty
lanky check examples/spmv.py
loopty run examples/spmv.py
```

The checker can inspect the kernel without compiling it. The C execution
step needs a compiler available as `gcc`. To run a development checkout
against its matching Lanky source, use the [README commands](../README.md#run-it).

## The build cache

`Schedule(k)` traces `k`, lowers its term to a loopy kernel, finds the
dependences and cross-checks them with `loopty.ir.flow`. After the trace, that
is a function of the term, the target and the layouts, and for a kernel of a
few hundred operations it is seconds, in every process. loopty keeps it on
disk and reads it back in the next process that schedules the same term:

- Where: the directory `LOOPTY_BUILD_CACHE` names, and otherwise
  `$XDG_CACHE_HOME/loopty/builds` (`~/.cache/loopty/builds`). An empty
  `LOOPTY_BUILD_CACHE` is the same as none.
- Off: `LOOPTY_BUILD_CACHE=off`.
- Kept under: a digest of the term's whole content, the target and the
  loopy target it makes in this process (`"opencl"` is checked and not run
  where pyopencl is not installed), the layouts, the `@library` functions
  registered, and the code a build runs: the source files of loopty, lanky,
  loopy, pymbolic and pytools, read where they were imported from (a
  checkout installs loopty and lanky from their sources, so a change to
  either is another entry, whatever its version says); numpy and islpy by
  version where they came from a package index, and by their files
  otherwise; Python's version, the platform and the machine. A change to
  any of them is another entry. A term the digest cannot read (one holding
  a function with a closure, say) is built as before and not kept.
- A process in which one of those source files changes after loopty was
  imported (an edit, a pull, an autoreload) builds without the cache from
  then on, since the code it runs may not be the code on disk.
- Not kept: the trace, the steps after it (each is checked again), code
  generation and the compiler; loopy keeps the generated code in its own
  cache.
- `schedule.cached` says whether a schedule's start was read back;
  `loopty.backends.build_cache.clear()` empties the directory.

A user's processes may share the directory: an entry is written to a
temporary file and renamed into place. An entry is a pickle, and reading one
runs the code it names, so the directory must be yours alone. loopty makes
the directory it creates readable and writable by you alone, and it uses
only a directory that you own and no other user may write. It builds
without the cache in any other and says so once, with a warning
(`loopty.backends.build_cache.UnsafeBuildCache`) that names the directory and the
fix, `chmod 700` or another directory. Do not point two users at one
directory.

Nothing is removed from the directory but by `clear()`, and every change to
the source files above starts new entries beside the old: clear it now and
then. Five kernels, one of them of a few hundred operations, took 764 kB
together.

## Start-up time

A process that builds or runs a kernel imports numpy, islpy, pymbolic, loopy
and lanky before anything else. Python reads each module from its bytecode,
compiled once and kept beside the source in `__pycache__`; without it, every
module is compiled again in every process that may not write it. On one
core of a 2014 server CPU, the imports of a kernel file took 1.56 s from
source and 0.46 s from bytecode.

- pip compiles the bytecode of what it installs. uv does not by default;
  a checkout's `uv sync` does here (`[tool.uv] compile-bytecode = true` in
  `pyproject.toml`), and `uv sync --compile-bytecode`, or
  `UV_COMPILE_BYTECODE=1`, does so for any environment uv makes.
- `PYTHONDONTWRITEBYTECODE=1` in a launcher stops Python writing the
  bytecode of a module it compiles, such as the sources of an editable
  install (loopty and lanky in a checkout), so those are compiled again in
  every process. Leave it unset, or compile them once with
  `python -m compileall -q src ../lanky/src`, or point `PYTHONPYCACHEPREFIX`
  at a directory the processes can write.

`python -X importtime -c "from loopty import Schedule"` lists what an
import reads and what each module costs.

## OpenCL

Install `loopty[opencl]` in the environment that runs the examples, and
install an OpenCL driver for your device. The extra supplies PyOpenCL.
The [device runs](device-runs.md) include tested commands and device
requirements for individual examples.

## CUDA (experimental)

Install `loopty[cuda]` for `loopty.backends.cuda`, which launches kernels through
NVIDIA's `cuda.core`. Building needs the CUDA toolkit's `nvcc` (a host
compiler it accepts can be named in `LOOPTY_NVCC_CCBIN`). Only the Hopper
example needs CUTLASS. From a checkout, run `python -m examples.cuda.hopper.cutlass`
to fetch and verify the pinned release or set `LOOPTY_CUTLASS_DIR` to an
existing checkout. See the [CUDA target](cuda.md) guide.

## Lean and symbolic algebra

Lanky supplies the optional Lean and CAS checkers. Install `lanky[lean,cas]`
to enable their Python dependencies. Lean requires a compatible toolchain,
and proofs using Mathlib also require its compiled library. The checker
reports which backend each fact used. [Lanky setup](https://github.com/xywei/lanky/blob/main/docs/setup.md) · [Loopty proof coverage](lean-checks.md)
