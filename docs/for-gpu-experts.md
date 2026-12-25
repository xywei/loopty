# Coming from CUDA, OpenCL, or Loopy

**`@kernel` is the math specification (an index-space comprehension, not sequential execution order); `Schedule` is your CUDA / OpenCL control panel.**

If you write GPU kernels by hand in CUDA C, OpenCL C, Triton, or Loopy, Loopty's `@kernel` syntax can look at first glance like slow scalar Python loops. It is not. The `for` loops inside `@kernel` declare the **iteration domain** (an `isl` set) and **dataflow** of a mathematical expression — just like Loopy's domain string `{ [m, n, k] : 0 <= m < M and 0 <= n < N and 0 <= k < K }`. You decide how that index space maps onto work-groups, work-items, `__local` scratchpad, registers, unrolling, vector lanes, Split-K launches, and async DMA queues via `Schedule`, while `isl` and `lanky` machine-check every transformation before code generation.

## Why `@kernel` looks like nested loops

Four properties explain the separation between `@kernel` and `Schedule`:

1. **Declarative index space, not execution order.** Writing `for m, n in C.dom:` declares the set of output coordinates `(m, n)`. It does not commit you to row-major traversal, CPU execution, or scalar code.
2. **Parallel-by-default semantics.** Iterations have no implied ordering except where a true data dependence (RAW/WAR/WAW) exists in the array accesses — for example, a time-stepped stencil or a prefix scan. Any schedule step (`.tile`, `.interchange`, `.on_groups`, `.on_items`, `.cache_local`, `.contract`) is checked as a polyhedral cast (`bijective` + `monotone` via `isl`); if it violates a dependence, Loopty refuses it with a concrete counterexample pair of iterations.
3. **Explicit floating-point reassociation tracking.** Splitting or parallelizing a floating-point `reduce_sum` changes summation order. Loopty records `exactness` / `reassoc` facts in the schedule ledger so tolerances in differential testing are derived from the actual transformations applied, never silently relaxed.
4. **Native NumPy execution as the reference oracle.** Calling a `@kernel` directly (`gemm(A, B, C)`) runs plain Python/NumPy with zero Loopy import or compilation. Every compiled schedule can be checked against that exact specification with `loopty.perf.tools.check_against_native(...)`.

## CUDA / OpenCL ↔ Loopty cheat sheet

| CUDA / OpenCL concept | Loopty equivalent | Notes |
| --- | --- | --- |
| `blockIdx.{x,y,z}` / `get_group_id(0..2)` | `.on_groups(loop, axis=0..2)` or `.tag({loop: "g.0"})` | Checked for cross-group data races |
| `threadIdx.{x,y,z}` / `get_local_id(0..2)` | `.on_items(loop, axis=0..2)` or `.tag({loop: "l.0"})` | Map `l.0` to unit-stride inner axis |
| Portable 1D / 2D launch grid | `.parallel_for(loop, device="auto")` / `.parallel_for((i, j), device="auto")` | Auto-selects WG shape with shrink fallback |
| `__shared__` tile + `__syncthreads()` | `.cache_local(k.A, at=..., pad=(0, 1))` or `tile_2d_local(...)` | Emits `__local` + verified `barrier(CLK_LOCAL_MEM_FENCE)` |
| Bank-conflict padding (`[16][17]`) | `pad=1` or `pad=(0, 1)` on `.cache_local` / `tile_2d_local` | Pads physical stride without changing logical bounds |
| `#pragma unroll` | `.unroll(loop)` or `.unroll(loop, factor=4)` | Full or factored unrolling |
| Vectorization (`vec` / SIMD) | `.vectorize(loop, width=4)` | Splits + tags `"vec"` on OpenCL (`#pragma omp simd` on C) |
| Register accumulators / thread coarsening | `.contract(acc, memory="private")` + strided `.split` + `.unroll` | See Recipe 3 below for coalesced `2×2` blocking |
| Split-K parallel reduction | `.split(...).running(...).split_reduce(..., parts=4)` | Lowers via `launch_plan` into 2 kernels + pooled buffers |
| Async H2D double-buffered streaming | `stream_batches(sched, q, batches, slots=2, pinned=True)` | Overlaps PCIe transfers with compute on 2 queues |
| Static occupancy & coalescing check | `analyze_schedule(sched, device="generic_gpu")` / `assert_perf_budget(...)` | Runs offline without a GPU |
| Inspect generated OpenCL C | `loopty.perf.tools.inspect(sched)` / `loopty.backends.executor.emit_code(sched)` | Prints barriers, `__local`/`__private` bytes, full source |
| Drop-in Loopy / PyOpenCL interop | `sched.kernel` (`loopy.TranslationUnit`) / `sched.launch(queue, ...)` | Uses caller's `cl.CommandQueue` & `cla.Array` zero-copy |

## Hardware-control cookbook

Every snippet below runs on a CPU host with zero GPU required to generate code, check barriers, and evaluate the static cost model. To execute on an OpenCL device, pass your PyOpenCL `CommandQueue` to `sched.launch(queue, ...)`.

### 1. 1D and 2D GPU mapping (explicit and portable)

Map `g.0` and `l.0` explicitly when you want exact control over work-group dimensions, or use `.parallel_for(..., device="auto")` when you want one schedule that adapts across GPUs and CPUs:

```python
import numpy as np
from loopty import Arr, Dim, Schedule, kernel
from loopty.perf.tools import analyze_schedule

N = Dim("N")

@kernel
def saxpy(a: np.float32, x: Arr[N, np.float32], y: Arr[N, np.float32], out: Arr[N, np.float32]):
    for i in out.dom:
        out[i] = a * x[i] + y[i]

# Explicit 256-thread work-groups (blockIdx.x / threadIdx.x):
explicit_1d = (
    Schedule(saxpy, target="opencl")
    .split(saxpy.i, 256)
    .on_groups(saxpy.i.outer)
    .on_items(saxpy.i.inner)
)

# Portable alternative:
portable_1d = Schedule(saxpy, target="opencl").parallel_for(saxpy.i, device="auto")

print(analyze_schedule(explicit_1d, device="generic_gpu"))
```

Verbatim `analyze_schedule` output:

```text
CostModelReport(saxpy, target=opencl, device=generic_gpu)
  Work-group size: 256 | Occupancy: 100.0% (8 WGs/SM) | Score: 107.7
  Memory: __local=0 B, __private=0 B, est_regs=16/item, barriers=0
  Global coalescing: reads=2 coalesced / 0 strided, writes=1 coalesced / 0 strided
  Roofline/WG: 512 FLOPs, 3072 B, AI=0.167 FLOP/B
```

For 2D kernels over row-major `Arr[M, N, T]`, always bind `l.0` (`axis=0`) to the **innermost column axis** (`n.inner`) and `l.1` (`axis=1`) to the **row axis** (`m.inner`) so adjacent work-items read contiguous memory addresses.

### 2. Shared-memory (`__local`) tiling + bank-conflict padding

Start from a 6-line mathematical GEMM:

```python
import numpy as np
from loopty import Arr, Schedule, dims, kernel, reduce_sum
from loopty.backends.executor import emit_code
from loopty.stdlib.transforms import tile_2d_local
from loopty.perf.tools import analyze_schedule

M, K, N = dims("M K N")

@kernel
def gemm(A: Arr[M, K, np.float32], B: Arr[K, N, np.float32], C: Arr[M, N, np.float32]):
    for m, n in C.dom:
        C[m, n] = reduce_sum(A[m, k] * B[k, n] for k in A.dom[m])

sched = tile_2d_local(
    Schedule(gemm, target="opencl"),
    row=gemm.m, col=gemm.n, reduce=gemm.C.k,
    a=gemm.A, b=gemm.B,
    tile_m=16, tile_n=16, tile_k=16, pad=1,
)
```

`tile_2d_local` is not a black box — it is a pure Python recipe in `loopty.stdlib.transforms` that composes public `Schedule` steps. Writing those exact steps out explicitly emits **byte-for-byte identical** OpenCL C:

```python
explicit = (
    Schedule(gemm, target="opencl")
    .split(gemm.C.k, 16)
    .running(gemm.C.k.outer, keep="acc")
    .tile(gemm.m, gemm.n, 16, 16)
    .interchange(gemm.C.k.outer, gemm.m.inner)
    .cache_local(gemm.A, at=gemm.C.k.outer, name="A_loc", pad=(0, 1))
    .cache_local(gemm.B, at=gemm.C.k.outer, name="B_loc", pad=(0, 1))
)
explicit = (
    explicit.contract(explicit.acc, memory="private")
    .tag({
        gemm.n.outer: "g.0", gemm.m.outer: "g.1",
        gemm.n.inner: "l.0", gemm.m.inner: "l.1",
        explicit.A_loc.m: "l.1", explicit.A_loc.k: "l.0",
        explicit.B_loc.k: "l.1", explicit.B_loc.n: "l.0",
    })
)
assert emit_code(sched) == emit_code(explicit)
```

Verbatim excerpt of `emit_code(sched)` (equivalent to `loopy.generate_code_v2(sched.kernel).device_code()`):

```c
#define lid(N) ((int) get_local_id(N))
#define gid(N) ((int) get_group_id(N))

__kernel void __attribute__ ((reqd_work_group_size(16, 16, 1))) gemm(int const K, int const M, int const N, __global float const *__restrict__ A, __global float const *__restrict__ B, __global float *__restrict__ C)
{
  __local float A_loc_window[272];
  __local float B_loc_window[272];
  float acc_k;
  float acc_window[1];
  ...
  for (int t = 0; t <= ...; ++t)
  {
    barrier(CLK_LOCAL_MEM_FENCE) /* for A_loc_window (A_loc_fill rev-depends on acc_step_k_update) */;
    /* coalesced loads into 16x17 padded __local tiles (stride 17 = 16 + pad) */
    if (... < K && ... < M)
      A_loc_window[...(17 * lid(1) + lid(0))...] = A[...];
    if (... < K && ... < N)
      B_loc_window[...(17 * lid(1) + lid(0))...] = B[...];
    ...
    acc_k = 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE) /* for A_loc_window (acc_step_k_update depends on A_loc_fill) */;
    if (...)
    {
      for (int k = ...; k <= ...; ++k)
        acc_k = acc_k + A_loc_window[...(17 * lid(1) + (k - 16 * t))...] * B_loc_window[...(17 * (k - 16 * t) + lid(0))...];
      acc_window[0] = acc_window[0] + acc_k;
      ...
    }
  }
}
```

Note two details that experienced GPU engineers look for immediately:

- **Physical padding (`272 = 16 × 17` floats per tile):** `pad=1` turns the row stride of both `__local` tiles into `17`, eliminating 16-way shared-memory bank conflicts on column reads from `B_loc_window`, while keeping logical tile bounds `(16, 16)` untouched.
- **Wrapping index arithmetic:** The full generated OpenCL C wraps signed index expressions in `as_int(convert_uint(...))` so the OpenCL compiler cannot exploit signed-integer overflow UB when simplifying polyhedral tile guards.

Verbatim `analyze_schedule(sched, device="generic_gpu")` output:

```text
CostModelReport(gemm, target=opencl, device=generic_gpu)
  Work-group size: 256 | Occupancy: 100.0% (8 WGs/SM) | Score: 78.1
  Memory: __local=2176 B, __private=8 B, est_regs=25/item, barriers=2
  Global coalescing: reads=2 coalesced / 0 strided, writes=2 coalesced / 0 strided
  Diagnostics (1):
    - [MEDIUM] EXCESSIVE_BARRIERS: High barrier overhead (2 total, 2 inside sequential loops) — Found 2 work-group barrier(s) with 2 inside sequential loop nest(s). Suggestion: Fuse consecutive local-memory stages, increase work per barrier via tiling/coarsening, or avoid unnecessary loop-carried __local synchronization.
```

To unroll the inner `K`-tile loop on an explicit accumulation loop (`for k in A.dom[m]: C[m, n] += A[m, k] * B[k, n]`), chain `.unroll(gemm_acc.k.inner)` right onto `tile_2d_local(...)`.

### 3. Register blocking (thread coarsening) and catching strided access offline

To give each thread a `2×2` block of outputs inside a `32×32` work-group (`16×16` work-items), split each 32-element tile into `(outer=2, inner=16)` and bind `l.0` / `l.1` to the **inner** 16-wide axes while unrolling the **outer** 2-wide coarsening axes:

```python
s_coalesced = (
    Schedule(gemm, target="opencl")
    .split(gemm.m, 32).split(gemm.m.inner, 16)
    .split(gemm.n, 32).split(gemm.n.inner, 16)
    .on_groups(gemm.n.outer, axis=0).on_groups(gemm.m.outer, axis=1)
    .on_items(gemm.n.inner.inner, axis=0).on_items(gemm.m.inner.inner, axis=1)
    .unroll(gemm.m.inner.outer).unroll(gemm.n.inner.outer)
)
print(analyze_schedule(s_coalesced, device="generic_gpu"))
```

Verbatim output (zero strided accesses, 100% occupancy):

```text
CostModelReport(gemm, target=opencl, device=generic_gpu)
  Work-group size: 256 | Occupancy: 100.0% (8 WGs/SM) | Score: 100.0
  Memory: __local=0 B, __private=0 B, est_regs=26/item, barriers=0
  Global coalescing: reads=1 coalesced / 0 strided, writes=1 coalesced / 0 strided
```

Swap the split order by mistake (binding `l.0` to the outer half of `.split(gemm.n.inner, 2)`), and `analyze_schedule` flags the stride-2 warp access **before you ever touch a GPU**:

```text
  Diagnostics (1):
    - [HIGH] UNCOALESCED_GLOBAL_ACCESS: Uncoalesced global access (1 strided reads, 1 strided writes on l.0) — Detected 1 strided global read(s) and 1 strided global write(s): read B[...] has l.0 stride 2 > 1 on axis 1; write C[...] has l.0 stride 2 > 1 on axis 1. Suggestion: Map l.0 to the innermost (unit-stride) array dimension, transpose the array layout, or stage a coalesced tile through __local memory.
```

For CPU register tiles with packed strips, see [register tiles and packing](tiles.md).

### 4. Split-K parallel reduction (`split_reduce`)

When a reduction axis `K` is long relative to the output parallelism (e.g., tall-skinny GEMV, decode-phase attention, or batched reductions), split the streaming walk into `parts` parallel slices plus an associative Stage-2 merge:

```python
from loopty import launch_plan

@kernel
def gemv(A: Arr[M, K, np.float32], x: Arr[K, np.float32], y: Arr[M, np.float32]):
    for m in y.dom:
        y[m] = reduce_sum(A[m, k] * x[k] for k in A.dom[m])

s_splitk = (
    Schedule(gemv, target="opencl")
    .split(gemv.y.k, 16)
    .running(gemv.y.k.outer, keep="part")
    .split_reduce(gemv.y.k.outer, parts=4, keep="part_split")
)
plan = launch_plan(s_splitk)  # 2 device launches with pooled intermediate buffers & event chaining
```

`isl` checks that the strided slice map `t = parts * q + p` covers the original blocks bijectively, and `launch_plan` lowers Stage 1 (parallel slice accumulation into `part_split`) and Stage 2 (associative merge into `y`) into a two-kernel launch plan. On online-softmax walks (`running(...).offset(...)`, as in FlashAttention-2), `split_reduce` also cites the associative online-softmax merge lemmas through `lanky`'s `AttentionLemmaLibrary`. See [streaming derivations](streaming.md).

### 5. Double-buffered async H2D streaming (`stream_batches`)

When inputs exceed GPU memory or stream across PCIe in chunks (e.g., out-of-core contractions or multi-batch operator application), overlap host-to-device copies with kernel execution using `stream_batches` (or the reusable `DoubleBufferedStream` context):

```python
from loopty import stream_batches

# Each batch dict provides host NumPy arrays to stage into N-buffered device slots;
# fixed_kwargs holds resident device buffers (e.g. A_d and accumulator out_d).
evt = stream_batches(
    sched,
    compute_queue,
    [{"B": b_chunk} for b_chunk in host_chunks],
    transfer_queue=dma_queue,          # dedicated copy queue (auto-created if omitted)
    fixed_kwargs={"A": A_d, "out": out_d},
    slots=2,                           # double buffering (or slots=3 for triple buffering)
    pinned=True,                       # page-locked host staging buffers when supported
)
evt.wait()
```

Slot reuse is synchronized strictly with OpenCL events (`copy_evt -> compute_evt -> next copy into slot`), so the host never overwrites an in-flight slot and never blocks the pipeline with unnecessary `queue.finish()` calls.

### 6. Offline performance gates in CI (`assert_perf_budget` and `inspect`)

Turn occupancy, scratchpad, register, and coalescing targets into unit tests that run on any CPU CI runner:

```python
from loopty.perf.tools import assert_perf_budget, inspect

# Full inspection report (static __local/__private bytes, barrier sites, cost model, code):
print(inspect(sched))

# Fails loudly with PerfDiagnostic details if a refactor regresses coalescing or spills:
report = assert_perf_budget(
    sched,
    device="generic_gpu",
    max_strided_reads=0,
    max_strided_writes=0,
    max_local_bytes=4096,
    max_private_bytes=64,
    min_occupancy_pct=50.0,
)
```

For device benchmarking and persistent per-device autotuning (`bench`, `compare_schedules`, `tune`, `trace_launches`), see [Canonical Loopty Recipes](idioms.md).

## Catching subtle GPU bugs before codegen

Hand-written CUDA/OpenCL bugs — a missing `__syncthreads()`, a cross-lane race on thread-private storage, an inverted stencil tile, or a 1-off halo out-of-bounds read — usually surface as silent numerical corruption or nondeterministic hangs. Loopty and Lanky refuse them before codegen and hand back a concrete witness:

- **Cross-lane race on private storage (`IllegalCast`):** Suppose one stage writes `buf[i, j]` and the next reads `buf[i, 7 - j]` on `l.0`. Contracting `buf` into `memory="local"` automatically inserts and verifies `barrier(CLK_LOCAL_MEM_FENCE)`. Accidentally contracting it into `memory="private"` is refused immediately with the exact conflicting lanes:
  ```text
  tag({reverse_rows.fill_8.j: 'l.0', reverse_rows.rev_8.j: 'l.0'}) illegal: fill_8.S0[i=0, j=7] writes buf[0, 7], read by rev_8.S0[i_0=0, j_0=0] on another work item (at M=1, isl's choice): the loops reverse_rows.fill_8.j and reverse_rows.rev_8.j on l.0 run them on work items 7 and 0 of it, and each work item keeps a window of reverse_rows.buf of its own, which no other work item sees
  ```
- **Illegal loop tiling (`IllegalCast`):** Tiling a 1D Jacobi stencil `(t, i)` without skewing first fails with the exact pair of iterations that invert a dependence: `t=0, i=8 writes u[1, 8], read by the same statement at t=1, i=7, scheduled earlier` (see [quickstart](quickstart.md#the-stencil-and-a-transformation-that-is-refused)).
- **Out-of-bounds access (`refuted` in `loopty check --table`):** Forgetting the interior guard on `out[i] = 0.5 * (u[i - 1] + u[i + 1])` refutes both reads before any kernel is compiled:
  ```text
  REFUTED: u[i - 1] is in bounds for every instance of S0
    cells u[i - 1] reaches are cells u has, except [a0=-1] at [N=1]
  REFUTED: u[i + 1] is in bounds for every instance of S0
    cells u[i + 1] reaches are cells u has, except [a0=1] at [N=1]
  ```

## Escape hatches and incremental adoption

You never need to rewrite an application or commit to one front-end style to use Loopty:

- **Adopt one kernel at a time in PyOpenCL:** `sched.launch(queue, A=A_d, B=B_d, C=C_d, checking_once=..., auto_events=True)` runs directly on your existing `pyopencl.CommandQueue` and `pyopencl.array.Array` buffers with zero host copies and weak per-context compilation caching. Pass `checking_once=("col", "val")` for static index/CSR buffers so device contract checks run once per buffer.
- **Drop into Loopy anytime (`sched.kernel`):** Every built schedule exposes its underlying `loopy.TranslationUnit` on `sched.kernel` (`assert isinstance(sched.kernel, lp.TranslationUnit)`). Hand it to your own Loopy passes, custom targets, or `loopy.generate_code_v2(sched.kernel).device_code()` whenever you need a backend feature Loopty does not wrap yet (see [Loopty ❤️ Loopy](loopy.md)).
- **Prefer array expressions over explicit loops?** Write NumPy/einsum-style functions with an array namespace (`def heat(xp, u): ...`) and translate them via `loopty.ir.xp.program_source` (backed by Pytato at generation time) into an ordinary typed Loopty `@program` that schedules and verifies identically. See [Tracing an array expression](array-expressions.md).
- **Migrating existing CUDA, OpenCL, Loopy, NumPy/JAX/SciPy, Numba/Cython, or Julia kernels?** Use `loopty.migrate` (`from_opencl`, `from_cuda`, `from_loopy`, `from_numpy`, `from_jax`, `from_numba`, `from_cython`, `from_julia`) + `verify_migration(...)` or `loopty migrate <file> --verify` to auto-lift kernels and emit proof-backed `MigrationCertificate` review cards. See [Verified migration](migrate.md).
- **Targeting NVIDIA CUDA / Tensor Cores?** See [GPU schedules and generated code](gpu.md) and [CUDA](cuda.md) for `CudaTarget`, warp collectives, and Hopper SM90 benchmarks against cuBLAS and cuBLASLt.
- **Targeting Browsers or Cloudflare Workers?** See [WebAssembly & SIMD128](wasm.md) (`target="wasm"`) for standalone `v128` `.wasm` compilation, ES module / Worker emitters, and the 6.77 KB verified Edge-LLM showcase.
