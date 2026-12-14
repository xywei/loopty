# Benchmarks

Run commands from the checkout root with Loopty installed. Use
`python -m benchmarks.NAME` to resolve imports within the checkout. For
launchers that execute files by path, add the checkout root to `PYTHONPATH`.
See [the layer guide](../docs/layers.md) for the available modules.

These drivers check the answer before comparing execution times. The
[performance walkthroughs](../docs/showcases.md) include selected measurements,
their baselines and the commands to repeat them. CI runs the small walkthrough
examples without timing them. Performance varies by machine.

## blas_compare.py

Compare the square FP64 contraction from [sum_factorization.py](sum_factorization.py)
with two vendor DGEMMs. All candidates evaluate `Y = A @ U @ B.T`. The
two-pass rewrite changes the number of products from quartic to cubic.
Every BLAS baseline already uses the cubic algorithm. The benchmark measures
how efficiently each implementation executes it.

Use the development environment with Lanky's `known.two_passes`, egglog
14.0.0, GCC and G++. The CPU comparison needs LP64 OpenBLAS
(`libopenblas.so.0`) and oneMKL (`libmkl_rt.so.2`) on the library search
path. To measure one library, add `--blas openblas` or `--blas mkl`. Use
a single core and single-threaded libraries. The manual emitter selects
AVX-512 or AVX2 with FMA at compile time and falls back to scalar C elsewhere.

The GPU comparison needs PyOpenCL, OpenCL headers and loader, and an NVIDIA
device with double precision, 512 work-items per group and 34 KiB of local
memory. Set `CUDA_HOME` to the toolkit with cuBLAS and CUDA Graph support.
Expose the same single device as CUDA 0 and OpenCL 0:0. CUDA visibility
alone does not select the OpenCL device. Check the ICD and device order first.

From the repository root in a configured shell, choose one device per run.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_THREADING_LAYER=SEQUENTIAL MKL_INTERFACE_LAYER=LP64
device=cpu
# For GPU instead, set device=gpu and export CUDA_VISIBLE_DEVICES=0 PYOPENCL_CTX=0:0
taskset -c 0 python -m benchmarks.blas_compare "$device" --seed 29 --rounds 7 --batch-ms 6 > tune.jsonl
taskset -c 0 python -m benchmarks.blas_compare "$device" --seed 2026 --rounds 13 --batch-ms 10 > hold.jsonl
python benchmarks/blas_report.py tune.jsonl hold.jsonl > comparison.csv
```

Use a core in your affinity mask. Keep the machine, environment, candidate
set and sizes identical across runs. The default sweep covers squares of
side 8, 16, 32, 64, 128 and 256. Both processes benchmark every candidate.
The CSV marks the lowest tuning median in each family with `selected=1`.
Use those rows for comparison. Speedup divides the **fastest held-out BLAS
median** across both orders and all enabled library modes by that row's
held-out median. Above one means faster. The first and third quartiles
describe variation between batches in a single process.

### What the comparison measures

* Inputs and outputs are resident and reused. Time includes packing inside
  the kernel and all stages of the contraction. The C ABI calls precompiled
  code in a native loop. GPU wall time includes submitting a batch and
  waiting for completion. The event column uses CUDA stream events or the
  first OpenCL kernel start through the final kernel end. Compare wall
  medians across runtimes. Batch throughput does not measure isolated call
  latency, cold starts, Python dispatch or host transfers.
* Both `(A @ U) @ B.T` and `A @ (U @ B.T)` use transpose flags and
  preallocated scratch. GPU modes include eager cuBLAS and replay of one
  captured pair per invocation. Graph construction, compilation, proof
  checks and tuning are outside the timed region. The CPU compiler can
  propagate constant shapes into Loopty C and the manual microkernels.
  The libraries use general DGEMM interfaces.
* Before timing, two independent random inputs per size exercise the actual
  executable with NaN-filled scratch and output. The maximum absolute
  output error divided by the peak absolute reference must be at most
  `1e-12`. Through size 256 NumPy computes the reference in long double before rounding to
  FP64. Use a platform with extended precision. Batches run on the second
  input in shuffled candidate order after warmup.
* `egraph` is the retained CPU rewrite. Further CPU schedules apply Loopty
  tiling, ILP, fusion, scratch contraction and reduction unrolling. The GPU
  `loopty` family uses two separately scheduled OpenCL stages. `local16`,
  `reg32` and `reg64` also use manual Loopy transformations. The `manual`
  family is standalone C (`micro-*`) or single-launch OpenCL (`fused-*`).
  In `micro-HxW-hxw-uK`, the first tile is for AVX-512 and the second for
  AVX2. In `fused-wW-sS`, W counts columns per group and S lanes per dot.

### Evidence and limits

The e-graph proposes retaining `V = U @ B.T` via Lanky's `two_passes`
identity over reals. The CPU schedule check requires at least tested evidence
and checks an example artifact. GPU stage mapping facts are checked
separately. See the JSON evidence for the actual status and scope.
Manual emitters, composition, compiler output and floating-point rounding
remain outside that theorem. Tests check CPU index partitions and use isl
to check the fused GPU index model for each shape. Every group owns whole
columns of V, so all producers and consumers of a column share a local
barrier. Splitting a dot by residue class changes the reduction order.
Neither the real identity nor the numerical checks imply bitwise agreement.

### Large matrices and partial panels

Use `--blocked` to compare the manual schedules against both BLAS orders
at any square side from 8 through 4096. This mode skips the general Loopty
schedule suite. It retains the original manual controls where supported.
Use the CPU and GPU environment settings above.

```sh
# CPU cache blocking. Use an available core in your affinity mask.
taskset -c 0 python -m benchmarks.blas_compare cpu --blocked --sizes 128 255 256 257 512 1024 2048 --seed 37 --rounds 3 --batch-ms 4 > tune.jsonl
taskset -c 0 python -m benchmarks.blas_compare cpu --blocked --sizes 128 255 256 257 512 1024 2048 --seed 522 --rounds 5 --batch-ms 6 > hold.jsonl
python benchmarks/blas_report.py tune.jsonl hold.jsonl > cpu.csv

# GPU register tiles and local staging, plus per-stage event timings.
python -m benchmarks.blas_compare gpu --blocked --explore --sizes 64 128 256 512 1024 2048 4096 --seed 37 --rounds 3 --batch-ms 4 > gpu-tune.jsonl
python -m benchmarks.blas_compare gpu --blocked --explore --sizes 64 128 256 512 1024 2048 4096 --seed 522 --rounds 5 --batch-ms 6 > gpu-hold.jsonl
python benchmarks/blas_report.py gpu-tune.jsonl gpu-hold.jsonl > gpu.csv
```

To check transfer to a new size, choose a panel using smaller sizes, then
use e.g. `cpu --blocked --panel panel-full-128x128 --sizes 4096`. This
keeps all requested BLAS controls and only the specified manual schedule.
CPU panels are named for reduction depth and column width. Full panels
finish all rows of V before consumption. Streamed panels feed each completed
row block of V to the second product immediately. Both still allocate and
write V. The padded variant stages only the tail in private storage, keeping
SIMD lanes active without an out-of-bounds access. The three-vector variant
trades register rows for additional columns.

Each blocked GPU launch owns a two-dimensional output tile. The first
launch reads rows of B directly. The second reads contiguous columns
within rows of V. Both load their operands cooperatively and let each
thread accumulate a private fragment. Guards zero-fill missing operands
without skipping the barriers. With `--explore`, additional candidates
vary the depth and aspect ratio or use two-wide dot products without local
memory. The latter regroup the first product into even and odd terms.
Per-stage diagnostics record workgroup counts, thread counts, local bytes
and median OpenCL event durations after one warmup. They run separately
from the end-to-end timing and are not hardware occupancy measurements.

For n above 256 the full reference uses FP64 in the opposite association
from the manual kernels. Two random long-double projections independently
check that reference against the right-associated operation in quadratic
work. Every output element is still compared. This is a probabilistic
cross-check. Large batches can contain only one contraction. Allocate
sufficient host and device memory for two input fixtures, reference arrays,
device arrays and separate library workspaces.

## l2p.py

sumpy's L2P for the 2-D Laplace kernel, `examples/l2p.py`, three ways on one
tree, one set of coefficients and one device:

- sumpy's own `E2PFromSingleBox(...).get_optimized_kernel()`, which needs
  sumpy and the loopy it is written for (loopy main, on namedisl), so it runs
  in an environment of its own;
- the same algorithm written directly in plain loopy, as a kernel author
  would (loopy #970's L2P microkernel with the Laplace step put back), with
  variants that make loopty's choices, so that each cost can be told apart:
  `global` keeps every box's triangle whole, as `fused` does, and `inline`
  computes the target's scaled offsets `x` and `y` inside the sum, at every
  term, as loopty's code of the example did before it computed them once per
  target (#270). On the C target it is built with the flags loopty builds its kernels with,
  `-fwrapv -fno-math-errno` (`loopty.lower.C_FLAGS`) beside loopy's own, which
  changes the code GCC makes; `--no-wrapv` builds it with loopy's flags alone,
  without either;
- loopty's schedules of the example, written out at the order asked for,
  lowered by loopty and called as the loopy kernel they are: `fused`, which
  keeps every box's triangle in the array the program makes, and
  `windowed`, which keeps one box's in a window, as plain loopy's temporary
  of the box does (`unrolled` and `unrolled_windowed` unroll the triangle's
  loops).

```console
$ python benchmarks/l2p.py inputs --order 10 --level 6 --out in.npz
$ python benchmarks/l2p.py loopty --inputs in.npz --target c --variant unrolled --save loopty.npz
$ python benchmarks/l2p.py loopy --inputs in.npz --target c --variant unrolled --save loopy.npz
$ PYOPENCL_CTX=0 python benchmarks/l2p.py sumpy --inputs in.npz --save sumpy.npz
$ python benchmarks/l2p.py compare in.npz loopty.npz loopy.npz sumpy.npz
```

Each run prints one JSON record: the device (platform, device, driver), the
versions that compiled it, the flags the C kernel was built with, the time of the
first call (code generation and compilation, in fresh caches with `--cold`),
and the median, minimum and maximum of the timed calls after the untimed ones.
`compare` gives the largest difference between every two potentials and to
the direct sum. `example` and `record` write what `examples/l2p.py`'s
`upstream` row compares with: sumpy's own potential on the example's inputs,
`examples/l2p_sumpy.json`. The module docstring has the details.

## size_generic_calls.py

What a compiled C call costs at a set of argument sizes it has not seen,
beside a call at sizes it has. A workload whose sizes depend on its input (an
iteration on an active set that shrinks every step, rows whose lengths the
data decides) calls each kernel at many sizes, most of them once. Five small
kernels stand for it: a Newton step on an active set, a larger step of the
same kind with twelve sums through two levels of index arrays, a gathered row
sum through ragged columns, a program of two kernels joined by an array it
makes, and an elementwise kernel with nothing checked by value.

```console
$ python benchmarks/size_generic_calls.py build
$ python benchmarks/size_generic_calls.py calls --sizes 60 --repeat 50 --breakdown
$ python benchmarks/size_generic_calls.py calls --sizes 60 --profile prof/
```

`build` times the imports and each kernel's schedule and `compiled()` in one
process. `calls` builds each kernel and times four stages: `steady` (one
size, the same arrays), `fresh` (the same size, new arrays), `sweep` (new
sizes, each called once) and `revisit` (the same sizes again); `sweep`
against `revisit` is what a new size costs. `--breakdown` sums the time
inside each phase of a call by stage, and `--profile` writes a cProfile file
per kernel and stage. Each run prints one JSON record.

## egraph_search.py

Compare [optional rewrite search](../docs/egraphs.md) on a row sum reused
across 16 columns and a quadratic polynomial evaluated at each element.
Use the development environment from that guide. Pin the process to one
quiet core and set OMP_NUM_THREADS and OPENBLAS_NUM_THREADS to 1. Keep the
platform file private because it identifies the machine.

```sh
python -c 'from benchmarks.experiments.platform import measure; measure(quick=True).save("profile.json")'
python -m benchmarks.egraph_search --budget 4 --platform profile.json
python -m benchmarks.egraph_search --budget 4 --platform profile.json --reverse
```

Each line of JSON describes one search, including all measured recipes,
first calls, warm timing distributions, maximum errors, evidence, discarded
candidates and candidates left out by the budget. The elapsed seconds include
the entire search. A first call can use compiled code cached by an earlier
search. Alternate the order of the modes to see whether the choice persists.

| Mode | Candidates | Ranking before timing |
| --- | --- | --- |
| source | Original only | None |
| existing | Original and splits by 4, 8 and 16 | Platform if supplied |
| tree | Also replay the extracted expression and enumerate storage choices | Enumeration order |
| ranked | Same alternatives as tree | Measured platform |

The budget includes the original. With no platform, the driver omits ranked.
The graph uses tree extraction in both rewrite modes. Platform ranking acts
on the replayed schedules. A quick profile may leave individual operator
costs unresolved. Use a full profile for deployment decisions.

The default timing inputs have 32,768 rows. A separate eight-row fixture
checks accuracy against the original high-precision reference at a relative
tolerance of 1e-12. Seed 17 fixes the inputs and timing shuffle. These checks
do not prove a uniform error bound. Report repeated warm medians together
with search costs, failures and how often the selected recipe changed.

Add `--reduction` to include `weighted_rows`, a sum over 16 columns that
exposes a reusable vector of weights after factoring. The source, rewrite
and precomputed versions are also checked against a NumPy matrix-vector
product in [the workload test](../tests/test_egraph_workload.py). When a
rewrite is available, search reserves its plain form after the baseline,
then tries different storage and scheduling families before repeats.

Add `--gaussian` for a repeated exponential with a permuted column index.
For a matched comparison of either reduction at different widths, run
each command again with `--reverse`.

```sh
for kernel in weighted_rows gaussian; do
  for width in 4 16 64; do
    python -m benchmarks.egraph_search --only "$kernel" --columns "$width" --budget 4 --platform profile.json
  done
done
```

## Two-pass tensor contraction

Run `python -m benchmarks.sum_factorization` to compare two compiled
implementations of A U Bᵀ against NumPy. The explicit `two_passes` claim
and `keep=("V",)` instruct Loopty to store U Bᵀ. For A of shape (m, n)
and U and B of shape (n, m), this changes m²n² summands to 2mn² and
requires n² temporary cells. The script checks the resulting obligations.
Scalar equality saturation does not discover this algorithm automatically.

Run the following commands with the development Lanky library that includes
`lanky.known.two_passes`. The first asks the contraction provider to find the
decomposition. The second compares tree and greedy DAG extraction with a
separate in-memory cache per mode. Each iteration still runs the checks.

```sh
python -m benchmarks.sum_factorization --search --size 64
python -m benchmarks.egraph_search --only weighted_rows --budget 4 --dag --repeat-search 3
```

## Gaussian pair interactions and placement

```sh
python -m benchmarks.gaussian_pair_rewrite --elements 4096
PYOPENCL_CTX=0:0 python -m benchmarks.gaussian_pair_rewrite --device opencl --elements 4096
python -m benchmarks.placement_search --only weighted_rows --rows 4096 --columns 16 --tile 8
python -m benchmarks.placement_search --only pairs --rows 4096 --columns 3 --tile 8
```

Select the actual FP64 OpenCL device in `PYOPENCL_CTX`. Each Gaussian
pair run compares a direct two-density quadrature, a hand-selected table,
the replayed algebraic rewrite and their combination. Periodic neighbors
are sampled with replacement. OpenCL table fill and consumption use two
kernels in the same in-order queue. Wall times include the fill and
synchronization on resident data. Every variant is checked against NumPy at
the requested sizes. OpenCL reports no ledger strength for the two-stage
comparison. C also checks the ledger on a separate fixture.

The C placement driver checks table allocation, effective storage and lifetime
facts and agreement with NumPy before timing whole-table precomputation,
substitution and tiled consumption. Add `--check-only` to either driver to
skip warm measurements.

## Guarded layer potential

Run `python -m benchmarks.layer_rewrite --panels 30` with the development
dependencies. The single-layer QBX example has nested reductions, complex
division and nonzero conditions outside scalar search. The report records
whether a scalar proposal exists and compares the source with four explicit
alternatives under the same evidence gate. The accuracy fixture has three
targets and three sources. Timing uses the full starfish at the requested
panel count.

## Automatic Gaussian pair placement

```sh
python -m benchmarks.gaussian_pair_search --budgets 4 6 --platform profile.json
```

This compares automatic storage choices on the same two-density pair
kernel. Existing search uses the profile with no scalar rewrite. Tree
adds factoring and takes choices in enumeration order. Work adds factoring
and ranks choices by relative computation and memory accesses without a
profile. Ranked uses factoring and the measured profile. Omit the profile
to skip ranked and run existing search in enumeration order. Search order
reverses on alternate budgets. Each JSON line records one search including
elapsed time, measured recipes, errors, evidence and budget exclusions.
The reported error uses a separate five-element fixture.

## Host workloads and call overhead

From a development checkout, set the thread counts before importing NumPy.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.host_suite --native --n 64 --seed 17 > host.jsonl
python -m benchmarks.host_suite --native --n 64 --seed 91 > holdout.jsonl
python -m benchmarks.cold_schedule --statements 3 32 64 110
```

`host_suite` compares ordinary compiled calls and prepared calls on the same
buffers. Each row reports the recipe, source hash, schedule fact statuses,
flags, package versions, setup times, warm samples and error against a NumPy
reference. Both paths must pass `atol=rtol=1e-12`. The order of the two
batches is shuffled in each round. The default seven rounds each average
20 calls. Use `--cases args19 args50` for argument overhead alone.
`--native` requests host instructions with contraction disabled.

| Cases | Meaning of n |
| --- | --- |
| transpose, reduction | n rows of n + 1 elements |
| gemm, linear | n by n result with inner dimension n + 1 |
| stencil | row length over eight time levels |
| spmv, ragged | rows of length zero through three |
| batch | number of 4 × 4 matrix pairs |
| tensor | number of spectral elements |
| near_field | points in neighbouring boxes |
| args19, args50 | elements in each input and output vector |

The NumPy results check correctness. The timed ratio measures the overhead
of two paths to the same compiled computation. For vendor comparisons use
the BLAS drivers above. [Research records](../.agents/skills/loopty-evolution/SKILL.md)
retain the hypothesis, artifact digests, parents and budget for a replay.

`cold_schedule` generates a fixed number of Newton statements per point,
starts a new interpreter per size, disables the schedule cache and checks
the result against a Python loop. The separate phases cover schedule
construction, creation of the compiled call, and first execution. A backend
may compile lazily during that last phase.
