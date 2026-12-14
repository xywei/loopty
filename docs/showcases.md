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
| [02 · Factor a contraction](step-02.md) | Share partial sums | 1.59× vs cuBLAS at 128 on Hopper | Only 1.03× at 256 on GPU. On CPU oneMKL leads at 256 |
| [03 · Pack a CPU matrix](step-03.md) | Reuse a small rectangle of numbers | 1.31× vs NumPy at 128 and 1.26× at 1,024 on AVX-512 | Most small AVX2 cases favor NumPy |
| [04 · Fuse GPU outputs](step-04.md) | Finish the output before writing it | 1.18× vs the fastest library path at 1,024 × 1,024 × 32 | Tie at 1,024 cubed and a loss at 4,096 cubed |
| [05 · Exchange fewer messages](step-05.md) | Use two boundary rows for two updates | 2.39× vs two MPI exchanges across two machines | A larger grid favors overlapping work with communication |
| [06 · Integrate reflected rays](step-06.md) | Use a symmetric quadrature rule | 1.94× vs a full C traversal | Requires mirrored midpoints and offsets |

In all six steps, use **Back** to undo one change in the diagram.
Follow a single value from the original formula to its final loop position.
In Steps 01, 04 and 05, choose **Execution** in the selector to follow
worker actions and the buffers still in use. [Export your own walkthrough](explain.md) or try [register tiles](tiles.md)
and [vector instructions](host-vectors.md) in a CPU schedule.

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
