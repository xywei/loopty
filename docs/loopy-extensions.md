# CPU and CUDA benchmark kernels

The typed [kernel](../examples/typed_gemm.py) uses the installed Loopty
API. The specialized CUDA and CPU implementations below live in the
[benchmark package](../benchmarks/kernels). Run the examples from the
repository root with Loopty installed. For the reusable transformation
primitives and the boundary between layers, see [the design guide](layers.md).

## Start from typed Python

The [runnable source](../examples/typed_gemm.py) defines a matrix product
and a version with a column bias and ReLU. Here is the fused version.

```python
from __future__ import annotations
from lanky.prelude import Real
from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.stdlib.activations import relu

@kernel
def linear(A: Arr[Fin[m], Fin[k], Real], B: Arr[Fin[k], Fin[n], Real],
           b: Arr[Fin[n], Real], C: Arr[Fin[m], Fin[n], Real]):
    for i, j in C.dom:
        x = reduce_sum(A[i, t] * B[t, j] for t in A.dom[i]) + b[j]
        C[i, j] = relu(x)
```

The computation stays fixed as you vary the schedule. To reproduce the
[profiler's](../benchmarks/profile_mma.py) 1024³ CUDA source on a CPU host,
give the sizes, opt into Tensor Core arithmetic and select the layout.

```python
from benchmarks.kernels import Mma, gemms, specialize

p = specialize(Schedule(linear), m=1024, n=1024, k=1024, allow_mma=True)
tile = Mma(sm=90, warps=(2, 2), tiles_m=2, tiles_n=4, instruction="m16n8k8")
copies = tile.stage("A", "B").copy_async(depth=8, padding=(0, 0), swizzle=("A", "B"))
candidate = p.build(copies.pipeline(stages=3, unroll=3).group_blocks(rows=8))
print(candidate.source())
```

Bind device arrays once with `candidate.prepare(a, b_matrix, bias=bias)`.
For named arguments or several passes use `gemms(Schedule(linear), ...)`
and its `plan` or `prepare` method. Specialization checks dense rectangular
FP64 products, optional column bias and optional ReLU. The fused store
requires asynchronous MMA. Use the ordinary compiler for other expressions.
The lower-level `Gemm` examples below construct the backend description
directly for isolated hardware experiments.

## Start with an ordinary Loopty schedule

Use `register_tile` for two independent output loops. It composes the
existing tiling and ILP steps. Both appear in the history, undergo normal
dependence checks and can be replayed separately. An existing search can
use the same function in its `schedules=` mapping.

```python
from loopty import Schedule
from loopty.stdlib.transforms import register_tile

def tile(s):
    return register_tile(s, mm.i, mm.j, rows=4, cols=8)

plan = tile(Schedule(mm, target="c"))
print(plan.history)
```

Here `mm` is the [decorated matrix product in the integration test](../tests/test_ext_schedule.py).
This works with symbolic sizes. Physical register placement depends on the
compiler. The explicit SIMD and CUDA builders below specialize fixed
shapes separately and leave the normal compiler unchanged.

### Request full SIMD groups on C

```python
s = Schedule(copy_n, target="c").assume(copy_n.n % 4 == 0)
s = s.split(copy_n.i, 4).tag(copy_n.i.inner, "omp_simd")
```

Here `copy_n` is the [symbolic copy](../tests/test_buildable.py).
Loopty checks that every active split group has four lanes and emits
`#pragma omp simd` on the inner loop using its own C target. The host
compiler selects the actual instructions. To allow partial groups, use
`.simd(copy_n.i.inner)` instead. Both paths check for unordered
dependencies and refuse serial-only atomic updates. The separate
`c_vec` tag still requires backend support for explicit vectors.

## Try the specialized builders

```python
import numpy as np
from benchmarks.kernels import Gemm, Mma, Refusal, Simd

problem = Gemm(5, 7, 3)  # m, n, k
schedule = Simd(rows=2, width=4, pack=True)
kernel = problem.build(schedule)
a = np.arange(15, dtype=float).reshape(5, 3)
b = np.arange(21, dtype=float).reshape(3, 7)
np.testing.assert_array_equal(kernel.run(a, b), a @ b)
print(kernel.checks, kernel.compiler_flags)

for item in problem.explore([schedule, Simd(width=8), Mma(sm=90)]):
    print(item.schedule, item.reason if isinstance(item, Refusal) else item.checks)
```

`explore` consumes proposals lazily in input order. It retains refusals and
does no timing or automatic selection. Invalid requests to `build` raise
directly. To export an accepted candidate, use `kernel.source()`. The
underlying Loopy translation unit or async copy program is available as `kernel.unit`. Recheck
the index maps after any transformation.

* **CPU** uses separate contiguous FP64 matrices. Choose 1–16 rows and
  2, 4 or 8 lanes. Each vector stays live across its K block. Odd edge tiles
  use guarded stores. Packing reads B once per column panel and reserves
  up to 512 KiB on the stack. `Gemm(..., transpose_b=True)` expects
  B shaped (n,k) and requires packing on CPU. `transpose_a=True` expects
  A shaped (k,m). No whole-array transpose is needed. Compile exported C
  with the reported flags to honor the selected rounding policy.
* **CUDA** requires explicit permission for Tensor Core arithmetic, a
  caller-supplied SM target of at least 80, and full tiles. M must be a
  multiple of 8 × tiles_m, N of 8 × tiles_n × warps and K of 4. Both transpose
  options are supported. Compile for the actual device and launch
  `mma_gemm(A, B, C)` with the returned grid and block dimensions.

```python
gpu = Gemm(16, 32, 12, allow_mma=True).build(Mma(sm=90, warps=2))
assert gpu.launch == (4, 64)
print(gpu.compiler_flags, gpu.checks)
```

### Bind once and reuse buffers

`run(a, b, out=c)` and `prepare(a, b, out=c)` accept NumPy on CPU and
CuPy on CUDA. Both require disjoint, contiguous, naturally aligned FP64
arrays. Omit `out` to allocate it once per binding. The first call can
include compilation. Each subsequent call overwrites the same result.
Keep array storage, shape and dtype stable while a binding is live.

```python
import numpy as np
from benchmarks.kernels import Gemm, Simd

p = Gemm(5, 7, 129, allow_fma=True)
k = p.build(Simd(rows=4, width=8, pack=True, block_k=64,
                 contract=True, native=True))
a = np.ones((5, 129))
b = np.ones((129, 7))
c = np.empty((5, 7))
compute = k.prepare(a, b, out=c)
assert compute() is c
a *= 2
np.testing.assert_array_equal(compute(), a @ b)
```

The two FMA switches separate the application's rounding permission
(`allow_fma`) from the proposal (`contract`). Both default to false.
Contraction enables compiler fusion without enabling fast math.
`native=True` specializes the JIT to this host. With `block_k`, the packed
B panel has only min(K, block_k) rows. K blocks run in order, reloading C
after the first block. This trades extra output traffic for bounded scratch.
Do not parallelize those blocks.

For CUDA install CuPy matching the toolkit. Source generation works without
it. `sm` specifies a minimum on the current device. CuPy compiles for the
active device and launches asynchronously on its current stream. Manage
stream dependencies explicitly when using more than one stream.

```python
import cupy as cp
from benchmarks.kernels import Gemm, Mma

sm = int(cp.cuda.Device().compute_capability)
p = Gemm(16, 32, 12, allow_mma=True)
k = p.build(Mma(sm=sm, warps=2, stage_a=True))
a = cp.arange(192, dtype=cp.float64).reshape(16, 12)
b = cp.arange(384, dtype=cp.float64).reshape(12, 32)
cp.testing.assert_array_equal(k.run(a, b), a @ b)
```

With `stage_a=True`, the first warp fills a shared 8×4 panel. Two block
barriers per K step protect reads and reuse. The checker inspects writer
ownership, slot mapping, barrier scope and dependence edges. Sharing is
optional because the cost of synchronization may exceed the saved traffic.

### Reuse each load across several output vectors or fragments

```python
from benchmarks.kernels import Gemm, Mma, Simd

p = Gemm(1024, 1024, 1024, allow_fma=True, allow_mma=True)
tile = Simd(rows=4, width=8, vectors=4, native=True, contract=True)
cpu = p.build(tile.packed(block_k=2048))
layout = Mma(sm=90, warps=(2, 2), tiles_m=2, tiles_n=4, instruction="m16n8k8")
direct = p.build(layout)
shared = p.build(layout.stage("A", "B"))
print(shared.explain())
```

On CPU the tile covers rows × (width × vectors) cells. With four vectors,
each scalar A load feeds four vector updates. Choose 1, 2 or 4 vectors.
Multiple vectors require packing. Use block_k if the resulting panel would
exceed the 512 KiB limit.

On GPU, choose the instruction, the register tile per warp and the warp
grid per block independently. The default FP64 instruction covers 8×8×4
on SM80 or newer. The [larger FP64 instruction](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-fragment-mma-1688)
requires SM90 or newer. Each warp in this example owns a 32×32 output
tile (2×4 fragments). The 2×2 warp grid covers 64×64. An integer
`warps=4` means a 1×4 grid. Choose 1, 2 or 4 fragments on each axis.
GPU shapes must fit complete tiles and reduction steps.

Use `.stage("A")` to share A across warp columns, `.stage("B")` to share
B across warp rows, or chain them. The first column or row owns the
corresponding fills. Two block barriers protect reads and reuse in each
reduction step. Static panels are limited to 48 KiB. Staging can save
loads and still cost time, so compare both versions on the target device.
`explain()` shows storage, tile geometry and the checks performed.

### Overlap copies with FP64 matrix instructions

Try the same register tile with direct loads, cooperative staging, and
pipelined staging. Keep the original schedule to compare the costs.

```python
from benchmarks.kernels import Gemm, Mma

p = Gemm(4096, 4096, 4096, allow_mma=True)
tile = Mma(sm=90, warps=(2, 2), tiles_m=4, tiles_n=4, instruction="m16n8k8")
staged = tile.stage("A", "B")
copies = staged.copy_async(depth=16, padding=(2, 8))
double = copies.pipeline(stages=2)
kernel = p.build(double)
print(kernel.explain())
recipes = [tile, double, copies.pipeline(stages=3)]
```

Use `kernel.prepare(a, b)` to bind once, or pass `recipes` to `p.tune`
with CuPy arrays and a reference on the same device.
Replaying a JSON report rebuilds the copy recipe and runs the checks again.

* Arrange the four warps as 1×4, 2×2 or 4×1. Choose 2 or 4 m16n8k8
  fragments per axis independently. For `warps=(r, c)` the block height H
  is `16 * tiles_m * r` and width W is `8 * tiles_n * c`. Read both
  from `tile.block_shape`. With two fragments per axis, the three grids
  cover 32×64, 64×32 and 128×16 respectively.
* A panel spans `depth` elements of K (8 by default, or 16). Transfers
  move 16 bytes per active lane. For an 8×16 B panel the first 64 threads
  transfer the 64 pairs. All 128 threads still commit, wait and participate
  in the barriers. The two padding values add FP64 elements to
  each shared A and B row, respectively. Use nonnegative even counts.
* `stages` counts live panel pairs (1, 2 or 3, default 2). A single slot
  measures the cost without overlap. Shared memory per block is
  `8 * stages * (H * (depth + pad_a) + depth * (W + pad_b))` bytes.
  The builder caps this at 96 KiB. CuPy opts in above 48 KiB after
  checking the active device limit.
* `pipeline(stages=3, unroll=3)` requests three loop iterations per
  unrolled group. The optional hint ranges from 1 through 8 and defaults
  to 1. It changes the pragma on the panel loop. It leaves the live
  shared slots, copy order, waits and reduction order unchanged. The
  compiler handles leftover iterations, including the drain. Try matching
  the unroll factor to the stage count as well as varying it independently.
* This path requires the geometry above on SM90 or newer, both operands
  staged, no physical transposes, and positive M, N and K divisible by
  H, W and the panel depth respectively. Each matrix must contain
  fewer than 2³¹ elements. Inputs need 16-byte base alignment in addition
  to the usual dense, disjoint FP64 binding rules.

The async path uses a small CUDA emitter inside Loopty. The kernel's
`unit` is an `AsyncProgram` here. The regular SIMD and MMA paths keep
Loopy translation units. All three expose `source()`, `prepare()` and
`run()`. External CUDA callers must supply the reported `kernel.launch`
(grid x, block x) and `kernel.shared_bytes` dynamic allocation.

The checker enumerates each thread's copy pairs within one tile and
checks coverage, disjointness, pitch and alignment. All threads commit
one group per iteration, including empty groups while draining. When
consuming tile t, each thread has committed through t + stages − 1.
Waiting until at most stages − 1 groups remain completes its copies of
tile t. A block barrier publishes those copies. Another block barrier
after the reads protects the slot before reuse. The checker validates
this sequence and the periodic slot relation. It relies on the emitted
uniform synchronization and the [PTX copy-group semantics](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-cp-async-wait-group).
It does not prove the inline assembly, compiler output or numerical equality.

Use `python -m benchmarks.blas_layouts gpu 128x64x8 1024x1024x1024 4096x4096x4096 --async-panels`
to measure one to three stages against direct loads and resident matmul.
The driver skips incompatible panel depths. Warm times include dispatch
and synchronization per batch. Always compare on the intended shapes,
especially when K is short.

### Tune the shared layout without changing the input arrays

```python
padded = staged.copy_async(depth=8, padding=(4, 4))
mixed = staged.copy_async(depth=16, padding=(0, 4), swizzle=("A",))
compact = staged.copy_async(depth=16, padding=(0, 0), swizzle=("A", "B"))
print(p.build(mixed).explain())
recipes = [tile, padded, mixed, compact]
```

Padding changes the stride between shared rows. A swizzle instead uses
row bits to permute groups of four columns within a shared row. They
can be combined independently for each operand. Both the copy writer and
the fragment reader use the same physical column. Global input order
and the order of the K reduction stay fixed.

For 16-wide A panels and 64-wide B panels, the physical column is
`col ^ ((row & 3) << 2)`. For 8-wide A it is `col ^ ((row & 2) << 1)`.
The checker compares each mapping with an independent permutation table
and verifies complete 16-byte pairs. The generated-source tests trace
individual elements from transfers to every fragment register.

Run `python -m benchmarks.blas_layouts gpu 1024x1024x1024 4096x4096x4096 --shared-layouts`
to compare both depths at two stages. Padding may improve one shape
while swizzling improves another. The default has no swizzle.

### Fuse output work and tune block order independently

Here is a complete schedule for a resident FP64 product with a column
bias and ReLU. Supply dense, disjoint CuPy FP64 arrays on the same device.

```python
from benchmarks.kernels import Epilogue, Gemm, Mma

problem = Gemm(1024, 1024, 128, allow_mma=True,
               epilogue=Epilogue(scale=0.5, bias=True, relu=True))
tile = Mma(sm=90, warps=(2, 2), tiles_m=4, tiles_n=4, instruction="m16n8k8")
panels = tile.stage("A", "B").copy_async(depth=16, padding=(0, 4), swizzle=("A",))
kernel = problem.build(panels.group_blocks(rows=4))
print(kernel.explain())
# a[1024,128], b[128,1024], z[1024], out[1024,1024]
run = kernel.prepare(a, b, bias=z, out=out)
run()
```

Each store scales the finished accumulator, adds `z[j]`, then replaces
strictly negative values with positive zero. Scale and addition round
separately. The ReLU comparison preserves NaNs and signed zero. All three
steps are optional. Change the contents of `z` between calls on the same
stream or prepare again to bind another array.

Block IDs visit a band of tile rows one column at a time, which may improve
reuse of B. The default band height of one gives row-major traversal.
The checker verifies a bijection even when the final band is shorter.
This mapping leaves the GPU free to execute blocks in any order.

Both fusion and grouping currently require the SM90 asynchronous path
with complete block tiles and K divisible by the panel depth.
Unsupported schedules are refused. When replaying schedules from a tuning
report, supply the original problem and runtime inputs again. Pass
`bias=z` and a reference for the entire operation to `problem.tune`.
Its optional `include_blas=True` baseline uses array operations after matmul.

For a stronger comparison run
`python -m benchmarks.fused_gemm 1024x1024x128 4096x4096x4096 --relu`.
The driver compares resident outputs against NumPy and reports shuffled
warm batches including dispatch and synchronization. It measures CuPy
matmul plus one output kernel and, when available, cuBLASLt with up to
eight warmed algorithms across bias and broadcast-C modes. With ReLU,
it also times a bias-only cuBLASLt algorithm followed by a separate
in-place ReLU kernel, including both launches in each sample. Selection
uses five CUDA event samples per algorithm outside the timed batches.
The optional cuBLASLt helper requires nvcc, headers and libraries.
Use `--no-lt` to skip it, `--scale` to set the multiplier, or omit
`--relu` for bias alone.

### Search launch boundaries and replay with CUDA Graphs

```python
s = panels.group_blocks(rows=4)
plans = list(problem.placements(s))
# Select a specific boundary, or measure all of them.
two = problem.build(s.split_epilogue(before="relu"))
for stage in two.cuda_stages():
    print(stage.entrypoint, stage.arguments, stage.launch, stage.shared_bytes)

selection = problem.tune(
    plans, a, b, bias=z, reference=reference, execution="cuda_graph",
    rounds=11, batch=16, rtol=1e-12, atol=1e-10,
)
result = selection.run()
```

Supply a finite FP64 CuPy reference for the complete computation. Choose
tolerances appropriate for your inputs. The first candidate fuses every
step. Each subsequent candidate moves one active operation and all later
operations into a single in-place kernel. Both launches use the same
stream. The builder checks that concatenating the two sequences preserves
every operation and parameter in order. No algebraic reassociation is
permitted. A two-stage plan requires `prepare()` or the complete ordered
`cuda_stages()` list for external launches. Use each stage's `source()`
with its corresponding launch information.

Tuning defaults to `execution="eager"`. Graph mode warms each binding
on a dedicated stream before capture and validates a replay after poisoning
the output again. The first-call time includes setup. Warm times include
graph submission and synchronization per batch. CuPy matmul is excluded
in graph mode and recorded as a refusal if requested. Keep the selection
and the original arrays alive until work completes. You can change array
contents between replays with appropriate stream ordering.

Add `--geometry --warp-grids --placements` to the fused benchmark to
compare all compatible four-warp layouts, register tiles and launch
boundaries in eager mode. It includes two-launch vendor alternatives.

### Connect GEMMs and search a named launch boundary

```python
from benchmarks.kernels import Gemm, Mma, Epilogue

s = (Mma(sm=90, warps=(1, 4), tiles_m=2, tiles_n=2, instruction="m16n8k8")
     .stage("A", "B").copy_async())
p = Gemm(128, 64, 32, allow_mma=True, epilogue=Epilogue(bias=True, relu=True))
q = Gemm(128, 64, 64, allow_mma=True)
first = p.build(s.split_epilogue(before="relu"))
plan = first.plan(left="X", right="W", bias="z", output="T").then(
    q.build(s), left="T", right="V", output="Y")
print(plan.shapes)
# X[128,32], W[32,64], z[64], V[64,64] are contiguous FP64 CuPy arrays
run = plan.prepare({"X": x, "W": w, "z": z, "V": v}, execution="cuda_graph")
y = run()["Y"]
```

A plan checks each recipe, the producer order, a unique writer per result
and compatible physical shapes across uses. Supply disjoint arrays for
distinct names. Omitted results, including T, are allocated once. The
read-only results mapping includes both T and Y. As with individual
kernels, keep the bound call and its buffers alive while work is queued.
`plan.cuda_stages()` exposes all launches in order. Compile each stage
separately because entrypoint names may repeat. For a matched
`GemmChain`, use `chain.plan(schedules, allow_mma=True)` to retain the
original statement order and any restrictions on exact accumulation.

With optional egglog 14, `plan.egraph_variants("T", rounds=1)` moves
the boundary one operation in either direction or keeps it where it is.
The consumer of T stays fixed. For one product, pass
`egraph_placements(p, s, rounds=1)` from `benchmarks.kernels` directly to
`p.tune`. The graph treats operations as opaque tokens. Each extracted
sequence is checked against the original order and parameters, including
the sign of a zero scale. Three rounds span this epilogue. The ordinary
`p.placements(s)` enumerator remains available without egglog.

### Compare unrolling on complete workloads

```python
from benchmarks.kernels import Mma

tile = Mma(sm=90, warps=(2, 2), tiles_m=2, tiles_n=4, instruction="m16n8k8")
layout = (tile.stage("A", "B")
          .copy_async(depth=8, padding=(0, 0), swizzle=("A", "B"))
          .group_blocks(rows=8))
control = layout.pipeline(stages=3)
candidate = layout.pipeline(stages=3, unroll=3)
```

Run `python -m benchmarks.fused_gemm 1024x1024x1024 --relu --pipeline-pairs --cuda-graph`
to compare these two schedules alongside 64×32 and 128×64 pairs. The
three pairs use factors 3, 8 and 2 respectively against factor 1. Omit
`--cuda-graph` for eager wall times. Graph mode runs each warmed operation
on a nonblocking stream, captures it on that same stream, rechecks replay
after a fresh output fill and times complete replay batches with CUDA
events. This includes both launches of split vendor paths. CuPy matmul
is omitted in graph mode. The JSON field `timing` identifies the warm
measurement method. First-call timings always describe eager setup calls.

### Profile one generated kernel

```sh
python -m benchmarks.profile_mma 1024 1024 1024 --warp-rows 1 --emit > tile.cu
ncu --set detailed --kernel-name mma_gemm --launch-skip 1 --launch-count 1 \
    python -m benchmarks.profile_mma 1024 1024 1024 --warp-rows 1
```

For the three-stage example add
`--tiles 2 4 --depth 8 --swizzle AB --group 8 --stages 3 --unroll 3`
to the Python arguments and set `--warp-rows 2`.

The first command exports CUDA without a GPU. The second requires
Nsight Compute and permission to collect performance counters. It targets
the second of two launches checked on integer-valued inputs against a
NumPy reference. Compare warp layouts on the same problem, keeping the
panel depth, padding and pipeline stages fixed. Use the separate benchmark
for timing because profiling may replay launches.

### Exchange partial sums within a warp

For a C-contiguous FP64 CuPy array `a` of shape `(rows, cols)`, bind
one warp per row. The result is a dense vector of length `rows`.

```python
from benchmarks.kernels import WarpSum

kernel = WarpSum(*a.shape, allow_reassociation=True).build()
run = kernel.prepare(a)
sums = run()
```

Each lane adds columns 32 apart. Missing inputs contribute positive
zero, so even a short last group executes all five
[`__shfl_down_sync` exchanges](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html).
Only lane zero writes. This changes the addition order and may change
rounding or signed zeros. Use this path only when that is acceptable.
`kernel.checks` describes the coverage and participation checks.
As with GEMM, repeated calls overwrite the same destination on the
current stream. Supply `out=` to reuse your own disjoint buffer.

Run `python -m benchmarks.warp_sum 4096 77 256 1024 4096` for a resident
comparison with `cupy.sum(axis=1, out=...)`. Warm timings include Python
dispatch. Each method is checked against a host long-double sum.

### Select a schedule on real inputs

Use `matmul` from [typed GEMM](../examples/typed_gemm.py) with the
examples directory on your Python path. The method `p.tune` takes an iterable of proposed schedules. The caller supplies
a reference on the same device, numerical tolerance and a budget. Candidate
generation has no authority to enable contraction, MMA or the vendor path.

```python
import numpy as np
from loopty import Schedule
from benchmarks.kernels import Simd, specialize
from typed_gemm import matmul

p = specialize(Schedule(matmul), m=128, n=128, k=128, allow_fma=True)
rng = np.random.default_rng(17)
a, b = (rng.normal(size=(128, 128)) for _ in range(2))
reference = (a.astype(np.longdouble) @ b.astype(np.longdouble)).astype(float)
options = (Simd(rows=4, width=8, vectors=v, pack=True, native=True,
                contract=True) for v in (1, 2, 4))
selection = p.tune(options, a, b, reference=reference, rtol=1e-12,
                   atol=1e-12, include_blas=True, budget=3, rounds=7)
for trial in selection.trials:
    print(trial.schedule, trial.median_s, trial.max_error)
for refusal in selection.refused:
    print(refusal.schedule, refusal.reason)
if selection.best is not None:
    result = selection.run()
```

The budget counts proposals, including refusals. The optional matmul
candidate is extra. Setting `include_blas=True` permits the array library's
own arithmetic. Defaults require elementwise equality and omit matmul.
An error on an example can reject a proposal. Agreement on that example
supplies no general proof. Use representative inputs and validate on
independent data before deploying the selected schedule.

Each accepted trial has a separate first-call time and warm samples.
Execution order is shuffled per round. A batch contains `batch` calls,
with one synchronization at the end on CUDA. Selection sorts by median
warm time. It keeps the winning binding live and reuses its output.
`selection.run()` executes on the original arrays, which can change values
but must keep their layouts. It does not validate new data. If all options
are rejected, `best` is None. CodePy and CuPy compilation failures
during the first call become refusals. Execution failures propagate.

### Inspect CUDA launch resources

Pass `resources=True` to `problem.tune` on CUDA to collect compiler
attributes and driver occupancy limits for each accepted generated stage.
This opt-in inspection uses the compiled kernels after validation and
outside the timing intervals. The array-library candidate has no stage
observations.

```python
for stage in selection.best.resources:
    print(stage.entrypoint, stage.registers_per_thread,
          stage.dynamic_shared_bytes, stage.active_blocks_per_sm,
          stage.grid_waves)
```

`grid_waves` divides the grid size by the number of blocks the device
could hold simultaneously for this kernel in isolation. A value below one
indicates unused block capacity even if all work launches together.
These limits do not measure achieved occupancy or predict execution time.
Read `trial.resources` to decide which recipes to try next.

### Drive experiments from outside Loopty

Call `p.tune(recipes, ...)` for one batch. To compare additional proposals
against the same retained bindings, keep a measurement session open.

```python
from benchmarks.kernels.tuning import measurement_session, schedules_from_report

measure = measurement_session(p, a, b, reference=reference, seed=17,
                              rtol=1e-12, atol=1e-12, include_blas=True)
selection = measure([Simd(rows=4), Simd(rows=8)])
recipes = schedules_from_report(selection.to_json())
```

Each call takes a finite batch and retimes all accepted bindings.
Keep the inputs and reference unchanged. Reports recover recipes and
discard old scores on replay. Record shape, device and test data separately.

The [evolution skill](../.agents/skills/loopty-evolution/SKILL.md) contains
an editable driver with mutations, crossover and resource-guided proposals.
For code that previously passed `Evolution` to `p.tune`, import it from the
skill's `loopty_evolution` script and call
`policy.run(p, a, b, reference=reference, budget=8)`.

### Compare with BLAS

The [resident benchmark](../benchmarks/blas_extension.py) compares prepared
calls with NumPy or CuPy matmul using preallocated outputs. Use one pinned
CPU core, one BLAS thread and a quiet GPU. Choose the corresponding command.

```sh
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.blas_extension cpu 128 512 1024
OPENBLAS_NUM_THREADS=1 python -m benchmarks.blas_extension gpu 128 512 1024
```

Append `--holdout` to compare one frozen schedule per size with fresh data.
Each JSON line includes the first call, warm samples, errors, batch size
and rejected candidates. Warm rounds shuffle the order and include Python
dispatch, packing and one synchronization per GPU batch. Allocation, initial
compilation and host transfers are outside warm samples. These are API
measurements. A small-matrix win can reflect dispatch overhead. Inspect
the BLAS implementation linked into the installed NumPy before comparing.

To isolate data movement and instruction choice, run these comparisons
with BLAS threads limited to one and resident FP64 buffers. Repeat
`--cblas PATH` on CPU to include other LP64 CBLAS libraries configured
for serial execution.

```sh
python -m benchmarks.blas_layouts cpu 512x512x512 513x769x257
python -m benchmarks.blas_layouts gpu 4096x4096x4096
python -m benchmarks.blas_layouts gpu 1024x1024x1024 4096x4096x4096 --wide
```

### Compose after e-graph extraction

The [two-pass test](../tests/test_ext_schedule.py) takes a replayed
`ContractionSearch` result for A U Bᵀ. The regular compiler can tile both
passes with `register_tile`. To try the specialized kernels instead, match
the term after replay and before fusion. Run from the repository root with the [e-graph dependencies](egraphs.md).

```python
import numpy as np
from lanky.check import import_path
from loopty import Schedule
from benchmarks.experiments.egraphs import ContractionSearch, propose
from benchmarks.kernels import Simd, gemms

demo = import_path("benchmarks/sum_factorization.py")
staged = propose(Schedule(demo.dense, target="c"), ContractionSearch(demo.dense.Y))
assert staged is not None
buffers = demo.fixture(m=3, n=5)
expected = buffers["A"] @ buffers["U"] @ buffers["B"].T
chain = gemms(staged.example(**buffers), m=3, n=5)
run = chain.prepare(buffers, Simd(rows=2).packed())
np.testing.assert_allclose(run()["Y"], expected)
```

`gemms` applies the rewrite proof gate and rejects schedule steps it
cannot preserve. Supply all example arrays including outputs for replay.
`prepare` binds the arrays once, allocating missing intermediates. Each
call reuses the same buffers. To specialize by output, pass a mapping
such as `dict(V=Simd().packed(), Y=Simd(rows=2))`. All passes must use
the same backend and distinct names must occupy disjoint storage. For
per-pass measurements use `chain[0].tune(buffers, proposals, reference=...)`
with a reference for that pass.

The matcher checks named matrix shapes and full rectangular statement and
reduction domains at the supplied sizes. It describes products in term
order. It rejects a narrowed sum or an unfactored double reduction. It
does not certify the rewrite, authorize reassociation or schedule an arbitrary
graph. Keep the original rewrite checks and compare the assembled result.
The example materializes the retained intermediate between passes.

### What the checks establish

The builders replay isl access comparisons on the actual Loopy unit.
On CPU they check guarded output ownership and packed panel sources,
destinations and zero padding. On CUDA they check both operand fragment
maps across all K slices, unconditional participation and output registers.
A failed map comparison includes a witness when available. The checks
exclude scheduling, opaque C and PTX, machine overflow and floating-point
equivalence. In particular, the CPU microkernel's inner loads occur in C.

The [mutation tests](../tests/test_ext_coverage.py) exercise missing
guards, reversed panel rows, wrong K coordinates, duplicate output slots
and divergent MMA. To repeat the complete CUDA smoke test on SM90:

```sh
python -m benchmarks.kernels.cuda --smoke > grid.cu
nvcc -arch=sm_90 grid.cu -o grid
./grid
cuobjdump --dump-sass grid | grep DMMA
```

The smoke run matched 512 outputs and the compiled reduction contained
three chained FP64 DMMA instructions. This checks execution on exact integer
data. Performance against BLAS and rounding error on general inputs remain
separate measurements.

## Priorities

Earlier [BLAS comparisons](https://github.com/xywei/loopty/pull/520) and
[blocked kernels](https://github.com/xywei/loopty/pull/522) motivate two
parallel experiments. On CPU, generated code already used wide instructions
on a losing case. Test how long we can reuse packed operands and keep sums
in registers. On recent NVIDIA GPUs the vendor kernel used FP64 matrix
instructions while the scalar OpenCL path did not. First establish that we
can emit the same instruction family, then measure utilization and data reuse.

| Priority | Desirable | Evidence and next acceptance test |
|---|---|---|
| P0 CPU | Register tiling | `registers.register_tile(unit, rows, cols)` splits the output of a single rectangular GEMM and tags both inner loops for ILP. Tests check private accumulators, transposes and tails. Inspect spills and reuse through the entire reduction. |
| P0 CPU | Pack once per reused panel | [Executable example](../tests/test_ext_packing.py) uses substitution and precompute to copy B[j,s] into panel[s,j_inner] with unit inner stride. It checks the exact fill domain for 7 and 8 columns. Integrate with fused kernels as described below. |
| P0 CPU | Explicit vector arithmetic | `simd.outer_update(rows, width)` builds one FP64 rank-one update with 2, 4 or 8 lanes. The SIMD GEMM keeps vectors live through K. Compare compiler vectorization and explicit vectors with identical packing and FP flags. |
| P0 GPU | Warp matrix multiply | `mma.tile()` emits one FP64 8×8×4 multiply-add. The CUDA GEMM composes multiple warps across a full reduction. Optional shared A panels reuse loads across warps. |
| P0 both | Numerical contracts and dispatch | Require the permitted rounding, contraction and reduction order, layout, alias and ISA conditions. Retain the existing path on rejection. Compare with BLAS under the same contract. |
| P1 GPU | Cooperative staging and subgroup reductions | Start with synchronous shared-memory tiles. Check one owner per fill, active lanes, neutral elements, unique writers and barriers. Test non-power-of-two widths and tails. |
| P1 GPU | Overlap copies with compute | The FP64 copy-group path checks up to three slots. Three four-warp layouts are available. Partial block tiles still require separate handling. |
| P1 both | Search and measured selection | Use [e-graphs](egraphs.md) for equivalent contractions, then search tile sizes, packing, vector width and pipeline depth separately. Replay legality checks and compare generated assembly, traffic, spills and wall time. Keep a vendor option for shapes where it wins. |

### First integration problem

The packing example has one rectangular domain. In the fused contraction,
the output and reduction inames can belong to separate leaf domains. Direct
precompute over both hits Loopy's domain-tree restriction. Combining the
entire tree also risks changing which statements execute on empty reductions.

The specialized path packs before fusion. For the general scheduler, try isolating the affected producer and consumer
in a local rectangular domain. Check that projection recovers both original
iteration sets, including zero extents. Verify the fill map, its scope across
reused rows, the consumer indices and the last read before overwrite. Measure
packing cost both included and amortized. The fused path remains open.

### What a tag should mean

A Loopty schedule request should carry width or tile shape, target capabilities
and a numerical contract. Match it to a supported operation and discharge its
conditions before selecting a lowering. Record refusals. These prototypes
do not enable a general `c_vec` or tensorization tag. Loopy sees the outer stores and panel fill. The vector expression and inline PTX in `CInstruction` remain
opaque to its analysis. Neither instruction is certified by Lanky.

Keep algebraic identities and index coverage separate from floating-point
claims. For example, a blocked-sum identity alone gives no permission to fuse
a multiply and add. Require a separate license for contraction or a compatible
reference semantics. Mutation tests should reject swapped fragment coordinates,
missing lane predicates and changed accumulation order.

## Reproduce the original single-tile probes

Run the focused tests in a Loopty development environment with a C compiler.
Inspect a four-lane tile with GCC on x86. The assembly example permits FMA.

```sh
pytest -q tests/test_ext_*.py
python - <<'PY' > outer.c
import loopy as lp
from benchmarks.kernels.simd import outer_update
print(lp.generate_code_v2(outer_update(4, 4)).device_code())
PY
gcc -O3 -mavx2 -mfma -ffp-contract=fast -S outer.c -o outer.s
grep vfmadd outer.s
```

Use separate, dense row-major buffers for all four arguments. One observed
GCC build emitted four packed FP64 FMAs. A compiler may split or scalarize
vectors. Inspect each build.

For CUDA, choose the architecture of the device running the test. This
example targets SM90. The FP64 instruction requires SM80 or newer.

```sh
python -m benchmarks.kernels.mma --sm 90 --smoke > check.cu
nvcc -arch=sm_90 check.cu -o check
./check
cuobjdump --dump-sass check | grep DMMA
```

The driver launches one block of 32 threads and compares 320 FP64 outputs
across four isolated reduction coordinates and one dense input, all with
exactly representable integer arithmetic. On SM90 the check passed and
the disassembly contained `DMMA.8x8x4`. See the [PTX fragment
layout](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-fragment-mma-884-f64).
These are correctness and instruction checks. A throughput comparison needs
a complete K loop, multiple tiles, matching input layouts, warmups and
repeated timings against the vendor library.
