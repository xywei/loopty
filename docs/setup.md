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
