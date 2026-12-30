# The CUDA target

For a side-by-side mapping of OpenCL and CUDA, see [GPU schedules and
generated code](gpu.md). All source inspection, contract checks, and roofline
analysis examples run offline on a CPU host.

Loopty supports two complementary CUDA workflows:

1. **Direct `Schedule(..., target="cuda")` lowering (v0.13+):** Schedule an
   ordinary `@kernel` for NVIDIA GPUs with automatic SM
   detection (`detect_cuda_arch()`), warp-shuffle reductions, checked WMMA
   tensor-core tiles (`Schedule.mma_tile`), 128-bit vector loads
   (`vector_load_preamble`), `sm_80+` `cp.async` double-buffering helpers
   (`cp_async_preamble`), and real `ptxas` register/spill inspection
   (`inspect_compiler_feedback`).
2. **Explicit `loopty.backends.cuda.CudaTarget(arch)` + `@collective` calls:** Bind
   custom C++/CuTe device functions (such as warp shuffles or Hopper
   warpgroup MMAs) with checked thread-group, alignment, and layout contracts
   on top of Loopy's CUDA code generator.

## Direct `target="cuda"` schedules

Pass `target="cuda"` (auto-detecting the active GPU's compute capability via
`detect_cuda_arch()`, falling back to `"sm_80"` offline) or an explicit
architecture string such as `target="cuda:sm_80"` or `target="cuda:sm_90a"`:

```python
import numpy as np
from loopty import Arr, Schedule, dims, kernel, reduce_sum
from loopty.backends.cuda import detect_cuda_arch
from loopty.backends.executor import emit_code

M, K, N = dims("M K N")

@kernel
def gemm(
    A: Arr[M, K, np.float16],
    B: Arr[K, N, np.float16],
    C: Arr[M, N, np.float32],
):
    for m, n in C.dom:
        C[m, n] = reduce_sum(A[m, k] * B[k, n] for k in A.dom[m])

print("Detected CUDA arch:", detect_cuda_arch())
sched = (
    Schedule(gemm, target="cuda:sm_80")
    .tile(gemm.m, gemm.n, 16, 16)
    .tag({
        gemm.n.outer: "g.0",
        gemm.m.outer: "g.1",
        gemm.n.inner: "l.0",
        gemm.m.inner: "l.1",
    })
)
cuda_src = emit_code(sched)
```

Key capabilities wired into `target="cuda"` schedules:

- **Warp-shuffle reductions (`_loopty_shfl_xor`):** `Schedule.parallel_reduce`
  and Split-K reductions lower warp-level butterfly reductions via
  `__shfl_xor_sync(0xffffffffu, val, offset)` without extra shared-memory
  round trips.
- **Checked WMMA tensor-core lowering (`Schedule.mma_tile`):** Validates tile
  dimensions `(m, n, k)`, operand/accumulator dtypes (`float16`/`bfloat16`
  and `float32`), and SM architecture via `loopty.backends.cuda.wmma.check_wmma_contract`
  before emitting `nvcuda::wmma` helpers (`wmma_helper_preamble`,
  `wmma_fused_attention_preamble`). The tiles replace the whole program, so the kernel
  is one plain product, `c[i, j] = reduce_sum(a[i, r] * b[r, j] for r in ...)`. A
  factor may be widened, `np.float32(0) + a[i, r]`.
  Anything else is refused, and the message says what to write.
- **128-bit vector loads & `cp.async` double-buffering:** `loopty.backends.cuda`
  provides aligned `float4`/`uint4` load helpers (`vector_load_preamble`) and
  `sm_80+` `cp.async.cg.shared.global` / `commit_group` / `wait_group` helpers
  (`cp_async_preamble`), emitted on demand by `CudaTarget`'s AST builder.
- **Fast `exp2f` & `ptxas` feedback:** Under `realize(..., exactness="approx")`
  or `MathPolicy(fast_transcendentals=True)`, `exp2` lowers to fast CUDA
  `exp2f`. Use `inspect_compiler_feedback(sched, target="cuda")` (or
  `parse_ptxas_output`) to read exact register counts, spill bytes, and shared
  memory directly from `nvcc -Xptxas -v` — see [Roofline, profiler &
  contracts](roofline.md).

## Modular CUDA architecture & emitter registry

CUDA hardware support is driven by a single declarative registry in
`loopty.backends.cuda` rather than scattered `sm >= N` checks. Built-in
`CudaArchSpec` entries cover Volta through Blackwell (`sm_70`, `sm_80`,
`sm_86`, `sm_89`, `sm_90`, `sm_90a`, `sm_100`, `sm_100a`, `sm_120`, `sm_120a`),
and unrecognized `sm_*` strings synthesize a conservative fallback spec that
never silently inherits architecture-locked capabilities (`wgmma`, `tcgen05`).

- **Inspect & resolve architectures:** `resolve_cuda_arch("sm_90a")` returns a
  frozen `CudaArchSpec` with `.capabilities`, `.max_smem_per_block_kb`,
  `.tmem_per_sm_kb`, `.min_ptx_isa`, `.tensor_core_families`, and
  `.default_roofline_profile`. Calling `spec.require("wgmma")` on an
  incompatible target raises an actionable `ValueError` naming supported
  alternatives (e.g. `mma_sync`, `decode_fp16_gqa`, or a custom emitter).
- **Extend with custom SKUs, emitters, and roofline profiles:** Register new
  generations or specialized SKUs with `register_cuda_arch` (or scoped
  `temporary_cuda_arch`), register capability-gated kernel emitters with
  `register_cuda_emitter` / `get_cuda_emitter` / `list_cuda_emitters`, and pair
  them with calibrated roofline models via `register_hardware_profile` in
  `loopty.perf.roofline.profiles`. For uniform cross-backend lookup across CPU,
  WebAssembly, CUDA, and custom accelerators, see
  [`loopty.backends.hw_arch`](host.md#modular-hardware-architecture-registry-looptybackendshw_arch).

```python
from dataclasses import replace
from loopty.backends.cuda import (
    CudaArchSpec,
    get_cuda_emitter,
    list_cuda_arches,
    list_cuda_emitters,
    resolve_cuda_arch,
    temporary_cuda_arch,
    temporary_cuda_emitter,
)
from loopty.perf.roofline.profiles import (
    HARDWARE_PROFILES,
    resolve_hardware_profile,
    temporary_hardware_profile,
)

# Inspect built-in SM specs (sm_70 through sm_120a) and capability-filtered emitters
sm90a = resolve_cuda_arch("sm_90a")
assert sm90a.supports("wgmma") and not resolve_cuda_arch("sm_100a").supports("wgmma")
assert any(s.arch == "sm_120a" for s in list_cuda_arches())
assert any(e.name == "fa2_mma_sync" for e in list_cuda_emitters(arch="sm_80"))

# Register a custom future SKU, a capability-gated emitter, and its roofline profile
custom_spec = CudaArchSpec(
    arch="sm_110a",
    family="custom_next",
    sm_major=11,
    sm_minor=0,
    arch_accelerated=True,
    capabilities=frozenset({"fp16", "bf16", "mma_sync", "cp_async", "custom_mma"}),
    max_smem_per_block_kb=256,
    min_ptx_isa="8.8",
    tensor_core_families=("wmma", "mma_sync", "custom_mma"),
    default_roofline_profile="custom_next_gpu",
)
custom_profile = replace(
    HARDWARE_PROFILES["generic_gpu"],
    name="custom_next_gpu",
    peak_bw_gb_s=6400.0,
    cuda_arch="sm_110a",
)

with (
    temporary_hardware_profile("custom_next_gpu", custom_profile, aliases=("sm_110a",)),
    temporary_cuda_arch(custom_spec),
    temporary_cuda_emitter(
        "custom_gemm",
        lambda arch: f"// emitted for {arch}",
        required_capabilities=("custom_mma",),
        description="Custom SKU tensor emitter",
    ),
):
    assert resolve_cuda_arch("sm_110a").supports("custom_mma")
    assert resolve_hardware_profile("sm_110a").peak_bw_gb_s == 6400.0
    emit_fn = get_cuda_emitter("custom_gemm", arch="sm_110a")
    assert emit_fn("sm_110a") == "// emitted for sm_110a"
```

## Unified diagnostics for CUDA builds (`loopty.diagnostics`)

Loopty's single-toggle [`loopty.diagnostics`](host.md#unified-single-toggle-diagnostics-looptydiagnostics)
layer maps `"off" | "perf" | "debug" | "full"` (or `LOOPTY_DIAGNOSTICS` /
`LOOPTY_TELEMETRY=1` / `LOOPTY_DEBUG=1`) onto `nvcc` flags via
`cuda_diagnostic_flags(cfg)` and parses `ptxas` register/spill/shared-memory
diagnostics into a structured `CompilerFeedback` object via
`parse_compiler_feedback(..., compiler="nvcc")`:

| Mode | `cuda_diagnostic_flags(cfg)` | Use for |
| --- | --- | --- |
| `"off"` | *(none)* | Release builds (zero added flags) |
| `"perf"` | `-lineinfo -Xptxas -v,-warn-spills,-warn-lmem-usage` | Nsight Compute line attribution + spill/register checks at full optimization |
| `"debug"` | `-g -G -lineinfo` | `cuda-gdb` device debugging |
| `"full"` | `-g -lineinfo -Xptxas -v,-warn-spills,-warn-lmem-usage` | Host symbols + device lineinfo + `ptxas` spill diagnostics |

```python
import loopty.diagnostics as ldiag

with ldiag.enable("perf") as cfg:
    flags = ldiag.cuda_diagnostic_flags(cfg)
    assert "-lineinfo" in flags and "-Xptxas" in flags

sample_ptxas = (
    "ptxas info    : Compiling entry function 'gemm_k' for 'sm_90a'\n"
    "ptxas info    : Used 64 registers, 0 bytes smem, 384 bytes cmem[0]\n"
    "ptxas info    : 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
)
fb = ldiag.parse_compiler_feedback(sample_ptxas, compiler="nvcc")
assert fb.registers == 64 and fb.zero_spills is True
```

## `float16` is computed in `float32`

NumPy rounds a sum of `float16` numbers to `float16` after every term, and so does the
kernel when you call it. The CUDA and OpenCL code reads `float16`, computes in `float32`
and rounds when it stores the result. That is faster and more accurate, but it is
another number, and the ledger says so:

```python
import numpy as np
from loopty import Arr, Schedule, dims, kernel, reduce_sum

n = dims("n")[0]

@kernel
def dot(x: Arr[n, np.float16], y: Arr[1, np.float32]):
    y[0] = reduce_sum(x[i] * x[i] for i in x.dom)

for fact in Schedule(dot, target="cuda:sm_90a").facts():
    if fact.kind == "exactness":
        print(fact.statement)
# cuda code computes dot.y with other roundings than the kernel: the kernel rounds
# each product and each partial sum to float16, as NumPy does, and the code keeps
# them in float32
```

For 5000 elements of 0.3 the kernel returns 256, because a further term is too small to
change a `float16`. The code returns about 450. To mean `float32` in the kernel as well,
write `(np.float32(0) + x[i]) * (np.float32(0) + x[i])`. Then both add the same numbers
in the same type. An array of `Real.exact` that depends on such a difference is refused.

## How large a register tile may be

`outer_product_tile` computes a block of sums at once and keeps them in the registers of
a thread. A larger block reads less memory, until it no longer fits. Then the compiler
keeps part of it in memory, and the kernel is slow without any error. A thread has
[255 registers](https://docs.nvidia.com/cuda/archive/11.5.0/pdf/Kepler_Tuning_Guide.pdf)
of 32 bits, so a `float64` takes two and a `complex128` takes four.

```python
import numpy as np
from loopty import Arr, Schedule, dims, kernel, reduce_sum
from loopty.stdlib.transforms import outer_product_tile

m, n, k = dims("m n k")

@kernel
def gemm(a: Arr[m, k, np.float64], b: Arr[k, n, np.float64], c: Arr[m, n, np.float64]):
    for i, j in c.dom:
        c[i, j] = reduce_sum(a[i, r] * b[r, j] for r in a.dom[i])

s = outer_product_tile(
    Schedule(gemm, target="cuda:sm_90a"),
    row=gemm.c.i, col=gemm.c.j, reduce=gemm.c.r, tile_m=16, tile_n=8,
)
```

```text
PerformanceWarning: outer_product_tile: a tile of 16 x 8 needs about 322 registers in
each thread (an estimate), and a thread has 255. The compiler would keep the rest in
memory, which is slow. A tile that fits: tile_m=8, tile_n=8, tile_k=1 (about 178).
on_spill='shrink' picks it for you.
```

`on_spill="refuse"` raises the same message as an error, and `on_spill="shrink"` takes the
smaller tile. The number is an estimate. It counts the running sums and the elements that
the block reads, and it was compared with `ptxas` 13.1 on three kernels and ten tile sizes
for `float32`, `float64` and `complex128`. To read what the compiler itself says, ask it.
This compiles the kernel and does not run it:

```python
from loopty.verify.contracts import assert_zero_spills

report = s.check_contracts([assert_zero_spills(ask_compiler=True)])
print(report.details["compiler"])
```

```text
ptxas reports 255 registers, 632 B of spill stores and 456 B of spill loads
```

`s.enforce_contracts(...)` raises an error instead. Without `nvcc` the estimate decides,
and the line above says that there was no compiler to ask.

## Low-level `CudaTarget` and `@collective`

In the first collective example, neighboring workers swap numbers. CUDA calls each
worker a thread and groups 32 threads into a warp. Within a warp, a
shuffle lets one thread read a value supplied by another. See the
[worker diagram](glossary.md#workers) for how threads fit into a launch.

Use `loopty.backends.cuda.CudaTarget(arch)` to generate CUDA through loopy.
The target supplies device types and an architecture for nvcc. Use
`@collective` to declare an external device function, its thread and
array contract, and a Python reference. Pass its header directories
to `compiled(t_unit, include_dirs=(header_dir,))` at build time. Plain CUDA
builds require no external headers.

## A shuffle across two rows

The [warp exchange example](../examples/cuda/warp_exchange.py) uses one
register per thread. In a 16 × 4 block, each warp spans two rows. Warp zero
exchanges adjacent lanes. Warp one exchanges corresponding columns between
its two rows. The [device function](../examples/cuda/include/exchange.cuh)
uses a shuffle. The reference body describes the same permutation on NumPy
arrays.

```python
import numpy as np
from loopty.backends.cuda import collective, group_index, registers

@collective("warp::exchange", header="exchange.cuh", threads=32,
            thread_order="linear", archs=("sm_80", "sm_90a"),
            item=registers("float32", 1, written=True),
            warp=group_index(count=2))
def exchange(item, warp):
    return item[np.arange(32) ^ (1 if warp == 0 else 16)]
```

The default `thread_order="x"` protects functions that read `threadIdx.x`
as the thread's position in the block. Choose `thread_order="linear"` for
a function that groups consecutive threads in CUDA order. For a block
with dimensions `(nx, ny, nz)` the linear index is `x + nx*y + nx*ny*z`.
Use the concrete strides in the call and omit unused dimensions. For
this block the call is

```
[r]: tmp[r] = exchange([r]: tmp[r], (x + 16*y) // 32)
```

The checker requires this group expression as written. For a block containing
a single group, zero also works. An in-place result must repeat the exact
sub-array passed to the function. The checker uses isl to require the full
Cartesian product of thread axes at every enclosing loop point. A domain
missing a corner fails even when every axis spans its complete range.

Run `python -m examples.cuda.warp_exchange` to print CUDA source on a CPU
host. To build the example on a CUDA host, pass
`include_dirs=("examples/cuda/include",)` to `compiled` from the repository
root. The contract checks the call and its layout. The behavior of the
device function remains the author's responsibility.

## Barriers of a Hopper kernel

`emit_fa3_wgmma_cuda` writes an attention kernel in which one warp loads tiles and
one or two warpgroups multiply them. They wait for each other at `mbarrier` objects.
A mistake there does not show up when the kernel is compiled. The first version of
this kernel compiled without a warning and hung on the device.

So the waits are written down once, as a list of steps. The loops of the CUDA are
printed from the list, and the same list is checked before you get the kernel:

```python
from loopty.backends.cuda.tma_wgmma import fa3_protocol
from loopty.verify import mbarrier

print(mbarrier.check(fa3_protocol(stages=2)))
```

```text
fa3_wgmma, 2 stages, 1 consumer warpgroup: every wait is answered, and every tile is read after it is written and before it is overwritten, for any number of rounds
```

This is what the check says about the first version:

```text
the kernel hangs: consumer waits at bar_full[0] in round 0, whose phase 0 still lacks
32 arrivals. cp.async.mbarrier.arrive of producer at bar_full is no arrival: it adds
one to the pending count and takes it away again. Put mbarrier.arrive after it, or use
.noinc.
```

It then lists the steps that lead there. The check knows these rules of the
[PTX manual](https://docs.nvidia.com/cuda/parallel-thread-execution/): when a phase
completes, what counts as an arrival, how many bytes a phase waits for, which phases a
parity can tell apart, that `wgmma` needs `fence.proxy.async` to see ordinary writes,
and that a warpgroup starts at a multiple of 128 threads. To check a ring of your own,
build a `mbarrier.Protocol` from `wait`, `run`, `arrive` and the other steps of the
module, and print its loops with `role_code`.

The statements inside a `run` step are not read. The check trusts the buffers that the
step names, and it trusts that the device follows the manual. The corrected kernel has
been compiled, but **it has not run on a Hopper device yet**.
[`run_fa3.py`](../examples/cuda/hopper/run_fa3.py) runs it with a time limit and compares
it with NumPy.

## A matrix product on Hopper

The [Hopper example](../examples/cuda/gemm_bf16.py) defines a BF16 matrix
product. Its [collective](../examples/cuda/hopper/mma.py), CuTe header,
CUTLASS installer and SASS checks live alongside the example in the source
checkout. The following measurements and hardware requirements refer to
that particular example.

**Where it stands.** What it builds is correct and checked, and it is slow. The
matrix product runs at 21 to 24% of cuBLAS's speed on an H200 (sizes 2048 to
8192, one session, cuBLAS at its best of the default heuristic and cuBLASLt's
fastest algorithm). The reason is known: each step of the loop over K loads two
tiles into shared memory, waits for the loads, multiplies on the tensor cores
and waits again, so loads and multiplications never overlap. The next step is
the pipelined path: TMA loads and a pipeline of stages, so that the tensor
cores work while the next tiles arrive. Until then, use this to read and check
what a tensor-core kernel looks like in loopy, not to make one fast.

The CUDA builders of [`benchmarks.kernels`](loopy-extensions.md) are a separate
line: they write their own CUDA for fixed shapes and launch it through CuPy.
This target keeps loopy's own CUDA code generator, adds calls a group of
threads makes together, and launches through `cuda.core`.

## Running the Hopper example

- An NVIDIA Hopper GPU (compute capability 9.0, built for `sm_90a`).
- The CUDA toolkit's `nvcc` on `PATH`; tested with CUDA 13.1. nvcc refuses a
  host compiler newer than it knows: if your `g++` is too new, name an older
  one in `LOOPTY_NVCC_CCBIN` (`g++-15`, say).
- CUTLASS's headers, which loopty does not ship (below).
- `pip install "loopty[cuda]"`: NVIDIA's `cuda.core`, which loads and launches
  the kernel, over the machine's CUDA 13 toolkit, and `ml_dtypes`. For CUDA
  12, install `loopty`, `"cuda-core[minimal-sysctk12]"` and `ml_dtypes`
  instead.
- Arrays on the device from any library that offers
  `__cuda_array_interface__` or DLPack: CuPy, PyTorch, JAX, Numba. The example
  uses CuPy.

## A kernel with a tensor-core step

Everything in the example's kernel but the tile step is ordinary loopy: the
grid of 128 x 128 tiles of C, the loop over K in steps of 64, the 16-byte loads
of A and B into shared memory, the zeroing of the accumulator and the stores of
the result. The tile step is one statement:

```
[r2]: acc[r2] = mma_bf16_64x128([r2]: acc[r2],
    [k1, m1]: sA[k1, m1], [k2, m2]: sB[k2, m2], tid // 128)
```

loopy writes it as one call per thread, with the addresses of the tiles:

```c
for (int kt = 0; kt <= -1 + nkt; ++kt)
{
  sA[...] = A4[...];   /* four 16-byte loads of A and four of B per thread */
  ...
  loopty::sm90::fence_shared_to_async();
  __syncthreads() /* Barrier inserted due to loaded */;
  loopty::sm90::mma_bf16_64x128(&(acc[0]), &(sA[0]), &(sB[0]), tIdx(x) / 128);
  __syncthreads() /* Barrier inserted due to used */;
}
```

`loopty::sm90::mma_bf16_64x128` is a function of the example's
[header](../examples/cuda/hopper/include/loopty/cuda/sm90.cuh), which runs CuTe's `SM90_64x128x16_F32BF16BF16_SS` over
four k-blocks of 16 and waits for it. In the SASS of the built kernel the step
is four `HGMMA.64x128x16.F32.BF16` instructions between a
`WARPGROUP.ARRIVE` and a wait, and ptxas keeps them asynchronous (it says
nothing of serializing them). The compiler unrolls the loop over K by two, so
the SASS holds three copies of the step, twelve HGMMAs in all.

From the repository root, build and call it with host arrays `a_host` and
`b_host` of shapes `(m, k)` and `(n, k)` respectively.

```python
import cupy
import loopty.backends.cuda
from examples.cuda.gemm_bf16 import gemm_kernel
from examples.cuda.hopper import cutlass
from examples.cuda.hopper.mma import bfloat16_bits

gemm = loopty.backends.cuda.compiled(gemm_kernel(), include_dirs=cutlass.include_dirs())
a = cupy.asarray(bfloat16_bits(a_host))           # (m, k) bfloat16 bits
b = cupy.asarray(bfloat16_bits(b_host))           # (n, k)
c = cupy.empty((m, n), dtype=cupy.float32)
gemm(A4=a, B4=b, C=c)                              # C = A B^T
```

## Collectives

A collective is a step a group of threads takes together. The warpgroup MMA is
one: the 128 threads of a warpgroup multiply two tiles in shared memory into an
accumulator spread over their registers, each thread calling it at the same
point with the same tiles. It is declared with `@collective`, in three parts:

```python
from loopty.backends.cuda import collective, group_index, registers, shared

@collective(
    "loopty::sm90::mma_bf16_64x128", header="loopty/cuda/sm90.cuh",
    threads=128, archs=("sm_90a",),
    acc=registers("float32", 64, written=True),
    a=shared("uint4", (8, 128), align=16),
    b=shared("uint4", (8, 128), align=16),
    wg=group_index(count=2),
)
def mma_bf16_64x128(acc, a, b, wg):
    ...  # the reference body: what the call computes, in numpy
```

- **The function it calls**, here the example's wrapper over CuTe. What it
  computes is assumed: it is the meaning of a CuTe primitive at a pinned
  CUTLASS commit, and the device tests hold it to the reference body.
- **The contract**, checked when loopy types the call, describes the arrays
  and writes the code, and refused in words when it does not hold:
  - each argument's element type and memory space (`registers`, `shared`);
  - each tile's shape and strides: the function reads a tile from the address
    of its first element with a layout of its own, so a transposed tile, or a
    window into a wider array, is refused;
  - the alignment of each tile's start (16 bytes for this layout), for every
    value of the loops the start depends on, and the array's declared
    alignment;
  - the architecture: a target that is not `sm_90a` is refused;
  - **who reaches the call**, below.
- **The reference body**, the decorated function: the call's meaning over the
  whole group, in numpy. `mma_bf16_64x128(acc, a, b, wg)` in Python runs it,
  with `acc` every thread's registers, shape `(128, 64)`.
  `mma_bf16_64x128.register(knl)` lets a loopy kernel call it.

### Who reaches the call

A collective that only some threads of a group reach compiles, and hangs on
the device: the threads that arrive wait forever for the ones that skipped it.
loopty refuses such a kernel when loopy writes it. Each rule, and its refusal:

- This Hopper function requires one thread axis (`l.0`): `mma_bf16_64x128 is
  called by groups of 128 consecutive threads; lay the block out along one
  thread axis (l.0)`.
- The block is a whole number of groups: `this kernel's block of 192 threads
  is not a whole number of groups. Make the block a multiple of 128`.
- The block has no more groups than the function has tiles for. The warpgroup
  MMA reads the tile of group `wg` at an offset of its own and checks nothing,
  and its A tile holds two warpgroups' 64 rows, so a block is 128 or 256
  threads: `has tiles for 2 groups of 128 threads ... this kernel's block of
  384 threads is 3 groups, and the threads past the first 256 would read outside
  the tiles. Make the block 256 threads or fewer`. A collective says how many
  with `group_index(count=2)`; its reference body refuses a group past that
  with a `ValueError`.
- The call is inside the loop over threads, and under no condition: `this call
  is under a condition (tid < 128); threads that skip it leave the others
  waiting forever. Move the condition off the call`.
- Every thread runs the loops around the call alike: the loop over threads
  covers the whole block at every point of those loops. A loop whose trip count
  depends on the thread is refused, with the threads it leaves out. This is
  decided with isl, exactly, over the call's domain and the kernel's
  assumptions.
- The group's index is passed as it is: `takes wg, the calling thread's group,
  as tid // 128; the call passes tid // 64`.

### What is not checked yet

- **The barriers and fences around the call.** The kernel writes them (the
  fence that makes the threads' stores visible to the tensor cores, and a block
  barrier before and after the call), and loopy places them where the kernel
  says. Nothing checks yet that they are enough. `loopty.pipeline` decides
  the barrier protocol of a TMA pipeline, the one the pipelined path will
  run, and is not applied to this kernel's synchronous loop; until the
  pipelined path calls it, kernels here are unchecked in that sense.
- **The function's meaning** is tested, not proved: see the device tests.
- **loopy's kind of callable.** loopy 2025.2 knows two kinds of callable, a
  kernel and a scalar function, and refuses any other, so a collective is a
  scalar function in loopy's eyes, with every method that would read its
  arguments as scalars replaced. It works with loopy 2025.2 and loopy's main
  branch; nothing in loopy promises it.

## The tolerance

The reference body sums each result's products exactly and rounds once. The
tensor core does not: it adds the products of each 16-deep k-block together
with the accumulator, in hardware that may truncate and align the addends
before adding. loopty's model: each block's addition is off by at most `2^-22`
of the block's magnitude and the accumulator's, so a result of depth `K` is
within

```
(K / 16) * 2^-22 * sum_k |a_ik| |b_jk|
```

of the exact sum (`examples.cuda.hopper.mma.accumulation_error_bound`). It is a model of
the hardware, not a guarantee: the device tests hold the device to it. On
integer inputs whose partial sums stay below `2^24`, every sum is exact, and
the result must equal the exact product bit for bit.

## Calling a kernel

`loopty.backends.cuda.compiled(t_unit)` builds the kernel and returns a
`CudaKernel` callable that takes its arguments by name. Nothing is copied and
nothing is converted; each array is checked against the kernel's argument and
refused in words where it differs:

- **Native narrow floats & vector packing:** `CudaKernel` validates standard
  NumPy/DLPack types plus native `bfloat16`, `float8_e4m3fn`, and `float8_e5m2`
  directly from PyTorch, JAX, `ml_dtypes`, or DLPack tensors without manual
  integer bit-casts. An argument the kernel reads as a CUDA vector type
  (`uint4`, 16 bytes) may also be passed as an array of narrower elements whose
  last axis packs into it (for example an `(m, k)` `bfloat16` tensor viewed as
  `(m, k / 8)` `uint4`).
- **Exact layout & device checks:** the shape and strides must match the kernel
  (a transposed array is refused, not copied), the base address must be aligned
  for the element type (16 bytes for `uint4`), written arrays must not be
  read-only, and every array must reside on the target device.

The sizes are read off the arrays where a shape names one (`128*nbi` rows of
`A4` give `nbi`), or passed by name. The grid and the block are loopy's.

A launch passes the parameters of the device function loopy writes, in its
order (`kernel.signature`). loopy leaves out an argument the body does not
read, such as a size that only names another array's extent, so a kernel
declared `(nout, x, unused, n, y)` whose body reads `x`, `n` and `y` is
launched with those three values. Every declared array is still checked
as above. A parameter of the generated function that no argument fills, such
as a temporary in global memory, which loopy expects its caller to allocate,
is refused when the kernel is built, with the generated declaration.

- **Direct stream handles:** A call returns once the kernel is queued on the
  legacy default stream (`stream=None`), or on `stream=` accepting a
  `cuda.core.Stream`, `torch.cuda.Stream`, CuPy `Stream` (`.ptr` /
  `.cuda_stream`), raw integer `CUstream` handle, or any object implementing
  `__cuda_stream__`.
- **CUDA-Graph-safe launches (`prepare_launch` / `launch_raw`):** On
  `CudaKernel`, call `prepared = kernel.prepare_launch(stream=s, ...)` once
  outside graph capture to load the cubin, validate all views/assumptions, and
  pack a reusable `PreparedLaunch` payload, then execute zero-overhead launches
  inside CUDA Graph capture with `kernel.launch_raw(prepared, stream=s)`. On
  `CompiledCudaKernel` (from `compile_emitted_cuda`), call `kernel.prepare()`
  before capture to pre-load cubin/function handles and dynamic shared-memory
  attributes, followed by `kernel.launch_raw(...)`.
- **Compile-time ISL & launch-shape codegen (`loopty.backends.isl_codegen`):**
  At kernel build time, `CudaKernel` (and the compiled C/OpenCL executors)
  lowers `kernel.assumptions`, symbolic array shapes/strides, and grid/block
  upper-bound expressions once via `compile_isl_set_predicate` and
  `compile_launch_shape` into compiled Python bytecode callables (and matching
  `.to_c_expr()` C99 boolean expressions). Runtime launches perform zero
  `islpy` calls even on previously unseen dynamic problem sizes.
- **Reproducibility:** `kernel.cubin_sha256` is the SHA-256 of the cubin
  launched, for a run's record, and `kernel.build` has ptxas's log and the
  SASS.

```python
import islpy as isl
from loopty.backends.isl_codegen import compile_isl_set_predicate

# Compile an ISL parameter assumption once into zero-ISL Python bytecode + C99
pred = compile_isl_set_predicate(
    isl.Set("[m, k] -> { : m >= 16 and k >= 16 and (k mod 16) = 0 }")
)
assert pred({"m": 128, "k": 64}) is True
assert pred({"m": 128, "k": 60}) is False
assert "k" in pred.to_c_expr()
```

## Builds

A build is kept on disk, in `cuda/` under the build cache's directory
(`LOOPTY_BUILD_CACHE`, else `$XDG_CACHE_HOME/loopty/builds`), under a key over
everything that decides the cubin and that loopty can read: the source; the
flags; nvcc's path and version and the `NVCC_PREPEND_FLAGS` and
`NVCC_APPEND_FLAGS` it reads; the host compiler's path and version (loopty
always names it to nvcc) and each file name and its bytes under the explicit
`include_dirs` in search order. The rules are the build
cache's: the directory is made for its owner alone, a build in a directory or
a file another user owns or may write is not read, and
`LOOPTY_BUILD_CACHE=off` builds in a temporary directory removed after.

Two builds from the same key can differ in their bytes (seen with nvcc, on one
machine, from one source). A kept build is therefore what makes a
run repeatable, and a run's record names the cubin it launched by its SHA-256
(`kernel.cubin_sha256`), not by the key alone.

## CUTLASS

The example uses CUTLASS v4.9.0, commit `0383f97e16189dd5872503395e2f9be7dcf26c3f`,
pinned in `examples.cuda.hopper.cutlass`. Run these commands in a checkout.

- `python -m examples.cuda.hopper.cutlass` (or `examples.cuda.hopper.cutlass.fetch()`) downloads
  GitHub's archive of that commit, checks its SHA-256 against the pinned one,
  and unpacks `include/` and `LICENSE.txt` into
  `$XDG_CACHE_HOME/loopty/cutlass/<commit>/`. An archive that differs is
  refused, and nothing is unpacked. `python -m examples.cuda.hopper.cutlass ARCHIVE`
  takes a copy already downloaded, checked the same way. The headers are
  compiled into device code, so the example uses the fetched copy only while it is
  still what it made: the directory, the one above it and every file in it
  belong to you and no one else can write them (the build cache's rule), and
  the headers are the pinned commit's, byte for byte. Otherwise it is refused,
  in words, with what to do: remove the directory and run
  `python -m examples.cuda.hopper.cutlass` again.
- `LOOPTY_CUTLASS_DIR` names a CUTLASS checkout or unpacked archive.

Which CUTLASS a build used is read from its headers, not taken on trust:
The example hashes every file under `include/`. Headers whose digest is the pinned
commit's are that commit; otherwise a git checkout's commit is what git says,
marked where git sees changes under `include/`; otherwise the commit is
unknown, and the digest alone names the headers. A CUTLASS other than the
pinned one, named in `LOOPTY_CUTLASS_DIR`, is used, its builds are kept apart,
and the example says so once (`OtherCutlass`); its directory is yours to look after.

## Tests

- `tests/test_cuda_collective.py`, `tests/test_cuda_build.py` and
  `tests/test_cuda_executor.py` need neither nvcc nor a device, and run in CI:
  the code loopy writes, every refusal of the contract (who reaches the call
  among them), the reference body, the build's key and kept builds, the
  CUTLASS checks, and the checks on the arrays a call is given.
- `tests/test_cuda_device.py` builds and runs on a Hopper GPU, and skips
  without nvcc, CUTLASS, `cuda.core`, CuPy or such a device: ptxas keeps the
  MMA asynchronous; the collective equals its reference body bit for bit on
  integer tiles and is within the model on random ones; and the example's
  product at 2048 is exact on integer inputs and within the model on random
  ones.

Last device run, 2026-12-13 (UTC), on an H200 (CUDA 13.1, `cuda.core` 1.3.1, loopy
2025.2, CUTLASS v4.9.0 from the pinned archive): the four device tests pass.
The example's product is exact on integer inputs at 2048 and 4096, and its
largest error on uniform random inputs is 0.013 of the model's bound at 2048
and 0.010 at 4096. ptxas reports 126 registers, no spills, and twelve HGMMAs
in the SASS.
