# Performance walkthroughs

Each walkthrough has **one downloadable Python file**. Run it without
arguments for a small correctness check on a CPU. Start with the typed
formula, follow the numbered comments through the schedule, then try the
benchmark on matching hardware. The source expands on the page as well.

Install [Loopty and its development dependencies](setup.md) first.
Some steps need a C compiler for the small check. MPI, CUDA and vendor
libraries are only needed for the corresponding experiments.

| Step | What changes? | One measured result | Where to be careful |
| --- | --- | --- | --- |
| [01 · Exchange neighbors](step-01.md) | Move each value once | 227 vs 453 µs for two cuBLAS copies | A plain indexed read ties the shuffle |
| [02 · Factor a contraction](step-02.md) | Share partial sums | 6.19× vs OpenBLAS at 8 and 1.83× vs cuBLAS at 32 | oneMKL leads at 256 and cuBLAS leads at 128 |
| [03 · Pack a CPU matrix](step-03.md) | Reuse a small rectangle of numbers | 1.53× vs NumPy at 32 on AVX2, 1.28× at 1,024 on AVX-512 | Compilation can outweigh a small warm gain |
| [04 · Fuse GPU outputs](step-04.md) | Finish the output before writing it | 49.21 vs 50.58 µs for the fastest cuBLASLt path at 1,024 | The selected schedule loses at 4,096 |
| [05 · Exchange fewer messages](step-05.md) | Use two boundary rows for two updates | 1.55× vs two MPI Sendrecv exchanges | Splitting the work to overlap communication cost more |
| [06 · Integrate reflected rays](step-06.md) | Use a symmetric quadrature rule | 1.96× vs a full C traversal | Requires mirrored midpoints and offsets |

## How to read the numbers

All six examples use double precision (FP64). BLAS is a standard set of
operations on vectors and matrices. Libraries such as OpenBLAS and cuBLAS
implement those operations for particular processors. The comparison is with
a specific way of computing the **same output** using the library.

Divide the library time by the example time to get the speedup. A value above
one favors the example. Each row describes a separate experiment with warm
buffers. Times exclude setup unless explicitly labeled. A single call, a
different shape or a different device can change the answer.

Run the snippets from a checkout with the development environment installed.
The [benchmark guide](../benchmarks/README.md) lists extra dependencies for
timing. The downloads include the hardware-specific code. Some historical runs
used earlier drivers, linked beside their results.

## Contribute a step

Put the complete program in `examples/steps/step_NN.py`.
Start with the smallest input that exposes the idea. Include a reference
answer, a runnable snippet and the command that timed the full operation.
Name the library path, record how schedules were selected, keep the timings
for losing shapes and link the measurements. Separate numerical tests from
any proofs of the transformation.
