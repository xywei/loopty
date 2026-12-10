# Installation and optional tools

Loopty runs on Loopy 2025.2 with islpy 2025.2.5 up to 2026.1. It supports
Python 3.12 and 3.13; 3.14 is not tested yet. Use one of those interpreters
when creating your environment.

Loopty also runs on Loopy's main branch, whose domains are namedisl sets, so
it installs next to a project that pins Loopy main. `loopty --version` names
the Loopy in use. See [Running on loopy main](loopy-main.md).

## Run examples from a release

In an activated Python 3.12 or 3.13 environment, install the package and
check out its matching example files. For example, for version 0.6.0:

```sh
python -m pip install "loopty==0.6.0" "lanky==0.6.0"
git clone --branch v0.6.0 https://github.com/xywei/loopty.git
cd loopty
lanky check examples/spmv.py
loopty run examples/spmv.py
```

The checker can inspect the kernel without compiling it. The C execution
step needs a compiler available as `gcc`. To run a development checkout
against its matching Lanky source, use the [README commands](../README.md#run-it).

## The build cache

`Schedule(k)` traces `k`, lowers its term to a loopy kernel, finds the
dependences and cross-checks them with `loopty.flow`. After the trace, that
is a function of the term alone, and for a kernel of a few hundred
operations it is seconds, in every process. loopty keeps it on disk and
reads it back in the next process that schedules the same term:

- Where: the directory `LOOPTY_BUILD_CACHE` names, and otherwise
  `$XDG_CACHE_HOME/loopty/builds` (`~/.cache/loopty/builds`).
- Off: `LOOPTY_BUILD_CACHE=off`.
- Kept under: a digest of the term's whole content, the target and the
  loopy target it makes in this process (`"opencl"` is checked and not run
  where pyopencl is not installed), the layouts, the `@library` functions
  registered, and the versions of Python, numpy, islpy, pymbolic, pytools,
  loopy, lanky and loopty's own source. A change to any of them is another
  entry. A term the digest cannot read (one holding a function with a
  closure, say) is built as before and not kept.
- Not kept: the trace, the steps after it (each is checked again), code
  generation and the compiler; loopy keeps the generated code in its own
  cache.
- `schedule.cached` says whether a schedule's start was read back;
  `loopty.build_cache.clear()` empties the directory.

Processes may share the directory: an entry is written to a temporary file
and renamed into place. An entry is a pickle, read back with `pickle`, so
keep the directory one only you can write; loopty makes it readable and
writable by its owner alone. Nothing is removed from it but by `clear()`;
the entries of five small kernels and one of a few hundred operations took
under a megabyte together.

## OpenCL

Install `loopty[opencl]` in the environment that runs the examples, and
install an OpenCL driver for your device. The extra supplies PyOpenCL.
The [device runs](device-runs.md) include tested commands and device
requirements for individual examples.

## Lean and symbolic algebra

Lanky supplies the optional Lean and CAS checkers. Install `lanky[lean,cas]`
to enable their Python dependencies. Lean requires a compatible toolchain,
and proofs using Mathlib also require its compiled library. The checker
reports which backend each fact used. [Lanky setup](https://github.com/xywei/lanky/blob/main/docs/setup.md) · [Loopty proof coverage](lean-checks.md)
