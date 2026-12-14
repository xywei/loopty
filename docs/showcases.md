# Performance walkthroughs

Which work can we avoid? Start with four people exchanging numbers, then follow
the same question into matrix multiplication. Each step includes a small Python
example you can run without a GPU, the implementation that was timed and a way
to repeat the comparison.

| Step | What changes? | One measured result | Where to be careful |
| --- | --- | --- | --- |
| [01 · Exchange neighbors](step-01.md) | Move each value once | 227 vs 453 µs for two cuBLAS copies | A plain indexed read ties the shuffle |
| [02 · Factor a contraction](step-02.md) | Share partial sums | 3.26× vs OpenBLAS on CPU at size 8 and 1.83× vs cuBLAS on GPU at 32 | The library leads at 128 on both |
| [03 · Pack a CPU matrix](step-03.md) | Reuse a small rectangle of numbers | 1.28× vs NumPy with OpenBLAS at 1,024 | First call costs about half a second |
| [04 · Fuse GPU outputs](step-04.md) | Finish the output before writing it | 49.21 vs 50.58 µs for the fastest cuBLASLt path at 1,024 | The selected schedule loses at 4,096 |

## How to read the numbers

All four examples use double precision (FP64). BLAS is a standard set of
operations on vectors and matrices. Libraries such as OpenBLAS and cuBLAS
implement those operations for particular processors. The comparison is with
a specific way of computing the **same output** using the library.

Divide the library time by the example time to get the speedup. A value above
one favors the example. Each row describes a separate experiment with warm
buffers. Times exclude setup unless explicitly labeled. A single call, a
different shape or a different device can change the answer.

Run the snippets from a checkout with the development environment installed.
The [benchmark guide](../benchmarks/README.md) lists extra dependencies for
timing. The examples keep hardware-specific choices in the benchmark directory.

## Contribute a step

Start with the smallest input that exposes the idea. Include a reference
answer, a runnable snippet and the command that timed the full operation.
Name the library path, record how schedules were selected, keep the timings
for losing shapes and link the measurements. Separate numerical tests from
any proofs of the transformation.
