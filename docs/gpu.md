# GPU schedules and generated code

Use `Schedule(k, target="opencl")` for typed kernels, checked loop mappings,
scratchpad placement and launch partitioning. For a CUDA instruction called
by a group of threads, register a collective on a Loopy translation unit with
`CudaTarget(arch)`. The two entry points expose different checks. The
[specialized benchmark kernels](loopy-extensions.md) have their own builders
and execution requirements.

## Map an implementation

| Decision | OpenCL schedule | CUDA collective example | Check |
| --- | --- | --- | --- |
| Distribute tiles | `.on_groups(i)` or `g.0` | `blockIdx.x` via `g.0` | Cross-group communication needs an explicit protocol or ordered launches. |
| Distribute work inside a tile | `.on_items(j)` or `l.0` | `threadIdx.x` via `l.0` | Match the full participating domain, including edge tiles. |
| Linearize a 2D group | `l.0` and `l.1` select local axes | `thread_order="linear"`, index `x + nx*y` | The declared group index must match the physical thread order. |
| Keep per-thread state | `memory="private"` | Loopy `PRIVATE` temporary and `registers(...)` operand | Inspect compiler register and spill reports for physical allocation. |
| Share a tile | `memory="local"`, emitted `__local` | Loopy `LOCAL` temporary and `shared(...)` operand | Check ownership, shape, strides, alignment, capacity and reuse. CUDA local memory is thread-private. |
| Publish shared data | `barrier(CLK_LOCAL_MEM_FENCE)` | `__syncthreads()` in the [Hopper example](cuda.md#a-kernel-with-a-tensor-core-step) | Verify participation and memory visibility before reading, then order the final read before reuse. |
| Exchange lane values | Use a supported [cooperative exchange](cooperative.md) through scratchpad when suitable | `@collective` wrapping a warp shuffle | Validate the lane permutation. A shuffle supplies no general shared-memory fence. |
| Cross a launch boundary | `launch_plan(schedule, after=...)` | Explicit device calls and runtime dependencies | Keep the intermediate alive in globally accessible memory and enforce completion. |

For CUDA, start from the [Loopy translation unit and registered call](cuda.md).
Port the thread and operand contracts explicitly.

## Inspect OpenCL without a device

Use a [development checkout](setup.md) with Loopty installed. Save the
next two Python blocks in order in `inspect_rows.py` and run
`python inspect_rows.py`. This generates source and checks the schedule
on the host. Device execution requires an OpenCL implementation with FP64.

The producer doubles each element. The consumer reads the row in reverse.
Fuse the row loops, contract the temporary to eight doubles, then bind the
writer and reader to the same local axis.

```python
from __future__ import annotations
from lanky.prelude import Real
from loopty import Arr, Fin, IllegalCast, Schedule, kernel, program
from loopty.pipeline.launches import launch_plan

@kernel
def fill(x: Arr[Fin[n], Fin[8], Real], buf: Arr[Fin[n], Fin[8], Real]):
    for i, j in x.dom:
        buf[i, j] = 2 * x[i, j]

@kernel
def consume(buf: Arr[Fin[n], Fin[8], Real], y: Arr[Fin[n], Fin[8], Real]):
    for i, j in y.dom:
        y[i, j] = buf[i, 7 - j]

@program
def reverse_rows(x, y):
    buf = Arr.zeros_like(x)
    fill(x, buf)
    consume(buf, y)

k = reverse_rows
fused = Schedule(k, target="opencl").fuse(k.fill.i, k.consume.i)
row = fused.contract(k.buf, lambda i, j: j, memory="local")
axes = {k.fill.j: "l.0", k.consume.j: "l.0"}
serial = row.tag(axes)
parallel = serial.on_groups(k.fill.i)

for candidate, count in ((serial, 2), (parallel, 1)):
    plan = launch_plan(candidate)
    launch, = plan.launches
    assert launch.barriers == ("local",) * count
    print(launch.events)
    print(plan.code)
    facts = candidate.facts()
    fence = [f for f in facts if f.kind == "local-barriers"][-1]
    order = [f for f in facts if f.kind == "monotone"][-1]
    assert fence.id in order.rests_on
    print(fence.status, fence.id)
```

| Schedule | Launches | Allocation per group | Static local barriers |
| --- | ---: | ---: | --- |
| `serial` | 1 | 64 bytes | Two inside the row loop. One protects reuse across iterations and one separates fill from read. |
| `parallel` | 1 | 64 bytes | One between fill and read. Each group owns a distinct row. |

Inspect `__local double buf_window[8]` and the placement of the barriers
in `plan.code`. The first barrier can appear at the loop head to protect
the preceding iteration's reads. `launch.events` gives the ordered loop,
instruction and barrier records. These are static sites, so the counts
do not include loop trip counts or the number of groups.

The assertion checks that the latest order decision cites the
`local-barriers` check on the linearized launch. The ledger also retains
facts for earlier steps. Inspect the latest applicable fact after each
change. The [backend checker](../src/loopty/verify/cooperative.py) supports a
single full local axis with an unconditional producer and consumer.

## Reproduce two rejected mappings

```python
private = fused.contract(k.buf, lambda i, j: j, memory="private")
for stage, tags in ((private, axes), (row, dict.fromkeys(axes, "g.0"))):
    try:
        stage.tag(tags)
    except IllegalCast as refusal:
        print(refusal)
    else:
        raise AssertionError("unsafe mapping accepted")
```

For example, lane 7 writes the value lane 0 reads. In the first variant
each lane has a private copy. In the second the writer and reader belong
to different groups with distinct local allocations. A work-group barrier
cannot repair either ownership mismatch. The diagnostic gives a conflicting
access pair and an input size. See the [negative tests](../tests/test_cooperative.py)
for missing fences and stale generated order.

## Inspect CUDA on the same host

Run from the repository root with the development dependencies installed.

```sh
python -m examples.cuda.warp_exchange
python -m pytest -q tests/test_cuda_collective_linear.py
```

The [example](../examples/cuda/warp_exchange.py) emits a 64-thread block
with shape 16 × 4. Look for the following line in the device source.

```c
warp::exchange(&(tmp[0]), (tIdx(x) + 16 * tIdx(y)) / 32);
```

The [header](../examples/cuda/include/exchange.cuh) implements the call
with `__shfl_xor_sync`. Its XOR offset selects adjacent lanes in warp 0 and
corresponding columns across rows in warp 1. The tests exercise the NumPy
reference and refuse a missing corner of a 3D block, a group expression
that drops the z coordinate and an in-place update targeting another slot.
The device function's arithmetic still needs independent validation.
See [tile operand checks](../tests/test_cuda_collective.py) for rejected
strides, alignment and architecture.

## Choose what to measure

- **Movement.** Compare direct, private and local versions with the
  [OpenCL scratchpad harness](../benchmarks/scratchpad.py). Inspect
  the emitted index maps and local bytes. Use hardware counters before
  attributing a timing change to bank conflicts.
- **Synchronization.** Compare block barriers, warp barriers, shuffles
  and indexed loads in the [CUDA exchange study](exchange.md). When a
  transfer is asynchronous, check both completion and release before
  timing a pipeline. The [DMA example](adapter.md) demonstrates both.
- **Matrix arithmetic.** Match shape, transpose flags, input and
  accumulator precision, epilogue and output tolerance. The
  [BLAS methodology](../benchmarks/README.md#blas_comparepy) separates
  tuning from held-out evaluation. The [Hopper BF16 example](cuda.md#a-matrix-product-on-hopper)
  uses a different arithmetic contract from an FP64 comparison.

Record device, driver, compiler, architecture, launch geometry and input
shapes. Validate the executable against a reference before timing. Report
cold build cost, warm device time and synchronized end-to-end time
separately. State whether transfers, packing, temporary allocation and
graph capture are included. For instruction claims inspect the compiled
binary. Generated source alone cannot establish throughput or instruction
selection.

## Compare SM90 instruction streams offline

From a checkout with `nvcc` and `cuobjdump` on the path, run
`python -m benchmarks.panel_assembly`. It builds the same [six schedule
variants](../benchmarks/fused_gemm.py) used by the paired runtime benchmark.
Each computes a 1024 × 1024 × 1024 FP64 matrix product with bias and ReLU.
Within each pair only the requested loop unrolling changes.

The following counts come from CUDA 12.9.86 targeting `sm_90`. The
[inspection script](../benchmarks/panel_assembly.py) reports register and
spill data from `ptxas` and counts instruction sites in the disassembly.

| Panel | Unroll | Shared bytes/block | Registers/thread | Copy sites (LDGSTS) | Barrier sites (BAR) | Tensor sites (DMMA) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Small | 1 | 25,600 | 105 | 6 | 2 | 8 |
| Small | 8 | 25,600 | 120 | 48 | 16 | 64 |
| Three stages | 1 | 24,576 | 125 | 4 | 2 | 8 |
| Three stages | 3 | 24,576 | 124 | 12 | 6 | 24 |
| Large | 1 | 33,280 | 205 | 6 | 2 | 16 |
| Large | 2 | 33,280 | 208 | 12 | 4 | 32 |

All six builds reported zero spill stores and loads. Each unrolled body
contains more instruction sites while covering more work per loop trip.
Static counts cannot determine dynamic issue rates, stalls or achieved
occupancy. In particular the large panel uses almost twice as many registers
as the small control even without spills. Compare eligible warps per
scheduler and memory stalls before attributing any throughput difference
to the tensor instruction.

On a compatible device, time complete operations with
`python -m benchmarks.fused_gemm 1024x1024x1024 4096x4096x4096 --relu --pipeline-pairs --cuda-graph`.
Inspect `lt_unavailable` and `split_unavailable` before drawing a comparison
with cuBLASLt. Keep the first-call measurements separate from the steady-state
CUDA graph samples. The table above contains no device timings.

## Measure against cuBLAS and cuBLASLt

The [per-seed measurements](device-runs/panels.csv) cover the complete
resident FP64 operation `max(A @ B + bias, 0)` on one Hopper GPU. The bias is
a length-N vector broadcast over rows. The benchmark uses CuPy 14.2, CUDA
runtime 13.2 and CUDA graph replay. The offline disassembly above uses a
different compiler build. It cannot identify the precise instructions
executed in this run.

We selected one of the six schedules at each size by the median of three
seed medians. We then ran all six again on three fresh seeds, adding a
direct cuBLAS DGEMM control. The bold entries are the selections carried
forward, even where another schedule did better on the fresh seeds.

| Complete operation | 1,024 × 1,024 | 4,096 × 4,096 |
| --- | ---: | ---: |
| Three stages, unroll 3 | **49.21 µs** | 3,443.93 µs |
| Large tile, unroll 2 | 70.41 µs | **3,551.36 µs** |
| cuBLAS DGEMM + bias and ReLU kernel | 53.71 µs | 3,575.88 µs |
| cuBLASLt with bias + ReLU kernel | 50.58 µs | 3,471.32 µs |
| cuBLASLt with both operations fused | 90.28 µs | 7,196.71 µs |

At 1,024 the selected schedule took 2.7% less time than the fastest
vendor median and led on each holdout seed. At 4,096 the selected schedule
took 2.3% more time. Even its ranking against the split cuBLASLt path
changed across seeds. The three-stage candidate's lower holdout median
at 4,096 is a reason to retest it. Selecting it after seeing those
measurements would reuse the evaluation data for tuning.

Each seed uses 11 shuffled rounds of CUDA events, with 16 graph replays
per sample at 1,024 and three at 4,096. The CSV separates eager first-call
wall time from the median device time per replay. The vendor paths include
the entire output operation. cuBLASLt selects among supported algorithms
and bias modes, recorded per seed. Every first call and captured replay
used for validation passed the NumPy comparison at `rtol=1e-12` and
`atol=1e-10`. This experiment covers two square shapes and this epilogue.

Run each seed in a separate process. The optional `--dgemm` control uses
`libcublas.so.13` on Linux. It binds the handle to the stream before
capture and passes the row-major operands in reverse order for column-major
DGEMM.

```sh
for seed in 647 899 156; do
    python -m benchmarks.fused_gemm 1024x1024x1024 4096x4096x4096 \
        --relu --pipeline-pairs --cuda-graph --seed "$seed"
done
for seed in 1753 2111 3539; do
    python -m benchmarks.fused_gemm 1024x1024x1024 4096x4096x4096 \
        --relu --pipeline-pairs --cuda-graph --dgemm --seed "$seed"
done
```

[Step 6](step-6.md) compares separable transforms, output fusion and pairwise exchange with cuBLAS.
