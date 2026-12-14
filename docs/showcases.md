# Find a worked example

Start with [six sales numbers](step-00.md). Run one command or try
the [browser version](first.md). If you already have a kernel, choose
a task below. Each page includes a complete Python file and a diagram
you can step through. You can start anywhere.

## Choose a task

<div id="find-step"></div>

| I want to… | Tools and concepts | What to look for |
| --- | --- | --- |
| [00 · Turn a table sideways](step-00.md) | `@kernel`, typed arrays, interchange, split | A final group of one |
| [01 · Exchange neighbors](step-01.md) | CUDA warp shuffle, instructions | Which lane supplies the value |
| [02 · Factor a contraction](step-02.md) | Lean proof, CUDA warp reduction, code generation | Reuse across matrix entries |
| [03 · Pack a CPU matrix](step-03.md) | GEMM, tiling, SIMD, register reuse | When packing pays |
| [04 · Fuse GPU outputs](step-04.md) | Bias, ReLU, tensor cores, fusion | A write saved |
| [05 · Exchange fewer messages](step-05.md) | MPI halo, overlap, progress | When a wider border helps |
| [06 · Integrate reflected rays](step-06.md) | Symmetry, quadrature, reduction | Half the samples |
| [07 · Smooth sensor readings](step-07.md) | Placement, scratch memory, MPI, graph inspection | Two remote reads |
| [08 · Decide when to stop](step-08.md) | Collective reduction, broadcast, reassociation | Local and global errors |
| [09 · Follow a heat pulse](step-09.md) | Prepared CPU calls, native sequence | Dispatch cost at three sizes |
| [10 · Propagate a signal](step-10.md) | Sparse graph, ragged ranges, scan, `@program` | A station with no neighbors |
| [11 · Reuse camera calibration](step-11.md) | Expression selection, precompute, private storage | One weight per pixel |
| [12 · Decode packets](step-12.md) | OpenCL, beside, work groups, local barriers | Why a barrier disappears |
| [13 · Average measurements](step-13.md) | Streaming reduction, numerical stability | Weights too small to represent |
| [14 · Price a batch](step-14.md) | E-graph search, `@claim`, rewrite, proof gate | A counterexample to a shortcut |
| [15 · Calibrate sensors](step-15.md) | NumPy tracing, Pytato, C intrinsics, FMA | Check two implementations |
| [16 · Record a heat pulse](step-16.md) | Wavefront, skew, tile, `@layout` | A rejected schedule and its repair |
| [17 · Find image edges](step-17.md) | Automatic output allocation, evaluate | One function call before scheduling |
| [18 · Divide a satellite image](step-18.md) | Symbolic footprints, distributed strips, halos | A trillion pixels without allocating them |
| [19 · Transpose a detector tile](step-19.md) | OpenCL, scratch layout, bank conflicts | The effect of a padded row |
| [20 · Stream image strips](step-20.md) | Asynchronous copies, double buffering, rotation | Wait before recycling a slot |
| [21 · Match signal templates](step-21.md) | CUDA tensor cores, warp fragments | Divide a contraction among warps |
| [22 · Simulate light absorption](step-22.md) | Heterogeneous cluster, SSH, OpenCL, latency, bandwidth | When to skip a fast worker |
| [23 · Measure a thin pipe wall](step-23.md) | Numerical contracts, error budget | Cancellation in a thin wall |
| [24 · Replay a filter schedule](step-24.md) | Agent search, recipe replay, evidence | Detect a changed implementation |
| [25 · Run on another machine](step-25.md) | SSH, Arm and x86, native compilation | One coordinator, no peer logins |
| [26 · Estimate when to offload](step-26.md) | Calibration, upload and download bandwidth | The break-even batch size |
| [27 · Keep data on workers](step-27.md) | Persistent worker storage, handles | 100 updates with one upload |
| [28 · Stream satellite strips](step-28.md) | Pipelining, bounded prefetch | Transfer and compute concurrently |
| [29 · Place work on devices](step-29.md) | Nested placement, CPU and OpenCL | Slice a batch across two levels |
| [30 · Recover a lost batch](step-30.md) | Failure recovery, rescheduling | Only repeat missing work |
| [31 · Sum opposing forces](step-31.md) | Distributed reduction, exact arithmetic | Handle cancellation and arrival order |
| [32 · Optimize a camera response](step-32.md) | Agent optimization, rewrite, vectorization, placement | Compare 56 combinations |
| [33 · Prepare a worker](step-33.md) | SSH, locked dependencies | Verify a native call |
| [34 · Process color images](step-34.md) | Typed arrays, multiple results | Account for every byte |
| [35 · Distribute a kernel](step-35.md) | Automatic partitioning, evaluate | Reuse a serial definition |
| [36 · Keep a simulation resident](step-36.md) | Execution plan, worker storage | Keep intermediate arrays in place |
| [37 · Exchange boundary temperatures](step-37.md) | Stencil, halo exchange | Send only the border |
| [38 · Stream a recording from disk](step-38.md) | Memory budget, chunks | Fit an uneven last block |
| [39 · Resume a simulation](step-39.md) | Checkpoint, replay | Recover after a disconnect |
| [40 · Tune a lab workload](step-40.md) | Agent tuning, placement | Test a prediction on fresh data |
| [41 · Choose GPUs under a deadline](step-41.md) | Cloud, GPU memory, streaming | Trade time for cost |
| [42 · Place data](step-42.md) | Data residency, capacity | Move only records that change owners |
| [43 · Choose a device](step-43.md) | SSH, OpenCL, device discovery | Choose a local or remote accelerator |
| [44 · Partition a dataset](step-44.md) | Multidimensional tiles, kernel composition, reductions | Combine partial sums |
| [45 · Share a link](step-45.md) | Contention, overlap, critical path | Order competing transfers |
| [46 · Estimate deadline risk](step-46.md) | Timing samples, quantiles | Count missed deadlines |
| [47 · Price a fleet](step-47.md) | Quotas, billing, reservations | Check a whole launch |
| [48 · Rehearse a rental](step-48.md) | Modal, Vast.ai, dry run | Check a quote and cleanup path |
| [49 · Meter a real workload](step-49.md) | Agent search, GPU, cost | Reprice measured calls |

For Steps 01 onward use the [development setup](setup.md). Run
`python step_07.py` for example. The small checks run on a CPU.
Some need a C compiler. Hardware libraries are optional for these checks.
The short snippets on each page assume a checkout.

## Choose what to delegate

In Step 07 you can specify the formula, the two workers, the available
memory and the required accuracy. An agent can try tile widths within
that budget. Ask it to show the moved samples, test a short final tile
and compare the result with the serial loop before timing. In Step 14
the input range itself decides whether a rewrite is acceptable.
[Step 24](step-24.md) saves an agent’s choice and rechecks it on new data.

Use **Back** to undo a change in a diagram. For steps with an execution
timeline, pick an event to inspect its inputs, ordering and evidence.
[Export your own walkthrough](explain.md) to share it offline.

## Measured comparisons

| Step | What changes? | One measured result | Where to be careful |
| --- | --- | --- | --- |
| [01 · Exchange neighbors](step-01.md) | Move each value once | 227 vs 453 µs for two cuBLAS copies | A plain indexed read ties the shuffle |
| [02 · Factor a contraction](step-02.md) | Share partial sums | 1.59× vs cuBLAS at 128 on Hopper | Only 1.03× at 256 on GPU. On CPU oneMKL leads at 256 |
| [03 · Pack a CPU matrix](step-03.md) | Reuse a small rectangle of numbers | 1.31× vs NumPy at 128 and 1.26× at 1,024 on AVX-512 | Most small AVX2 cases favor NumPy |
| [04 · Fuse GPU outputs](step-04.md) | Finish the output before writing it | 1.18× vs the fastest library path at 1,024 × 1,024 × 32 | Tie at 1,024 cubed and a loss at 4,096 cubed |
| [05 · Exchange fewer messages](step-05.md) | Use two boundary rows for two updates | 2.39× vs two MPI exchanges across two machines | A larger grid favors overlapping work with communication |
| [06 · Integrate reflected rays](step-06.md) | Use a symmetric quadrature rule | 1.94× vs a full C traversal | Requires mirrored midpoints and offsets |
| [09 · Heat pulse](step-09.md) | Run 32 updates per native call | 13.11× vs prepared Python loop at 64 points | 1.10× at 65,536 points |
| [11 · Camera calibration](step-11.md) | Save each filter result | 32.55× vs direct Loopty on one AVX2 core | Depends on reuse across exposures |

## How to read the numbers

These comparisons use double precision (FP64). BLAS is a standard set of
operations on vectors and matrices. Libraries such as OpenBLAS and cuBLAS
implement those operations for particular processors. The comparison is with
a specific way of computing the **same output** using the library.

Divide the baseline time by the example time to get the speedup. A value above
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
answer, a runnable snippet and an explanation of the schedule. For performance claims include the timing command.
Name the library path, record how schedules were selected, keep the timings
for losing shapes and link the measurements. Separate numerical tests from
any proofs of the transformation.
