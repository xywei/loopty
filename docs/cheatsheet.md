# Loopty Cheat Sheet

High-density quick reference for writing, scheduling, verifying, and shipping
Loopty kernels. See [The Zen of Loopty](zen.md) for full before/after essays
and [Canonical recipes](idioms.md) for extended syntax examples.

---

## The 30-Second Loopty Mental Model

Loopty separates **what** to compute, **how** to run it, and **how to ship it**
into three orthogonal layers:

```text
@kernel (math spec, runs on NumPy)
   │   ├── Plain @kernel: ISL-decided affine loops, Arr, Fin, MultiFin, dims,
   │   │       Const, DType, Optional[Arr[...]] / Arr[...] | None
   │   └── @kernel(non_polyhedral=True): while, break/continue, early return,
   │       local_scratch, csr_find/csr_segment_for, @loopty.foreign
   │       (keep inner affine loops in plain @kernel)
   ▼
Schedule / LIRSchedule (checked execution planner)
   │   ├── Transforms: tile(tail="peel"|"guard"), batch, with_epilogue, pack,
   │   │               parallelize, vectorize, split_complex, fold_symmetric,
   │   │               with_ftz, with_compiler_hint
   │   ├── Presets:    preset="cpu_fast" | "cpu_ragged_csr" | "cpu_tensor_sweep" |
   │   │               "cpu_recurrence" | "gpu_opencl" | "gpu_cuda" | "aot_native" | "aot_wasm"
   │   └── LIR passes: hoist_invariant, parallelize_disjoint, schedule_dynamic, on_region
   ▼
StageBundle / DispatchBundle / loopty.aot (compiled artifacts)
       ├── StageBundle / StageSpec / @loopty.stage: 1 cc -> 1 cached .so,
       │       from_specs/for_target/for_params LRU cache, PrecisionBudget & lint_numerics
       ├── DispatchBundle: lazy (dtype, Const) specialization across C/OpenCL/CUDA/Wasm
       ├── .bind(*args) / .replace(...): zero-copy hot-loop dispatch with CheckedCallGate
       └── loopty.aot / loopty.aot.wheel: standalone .so/.a/.h/binary/Wasm/multi-ISA wheel (zero Python)
```

Minimal end-to-end example (runs natively on NumPy, tiles with peeled tails,
parallelizes, and compiles to C99):

```python
import numpy as np
from loopty import Arr, Fin, Real, Schedule, dims, kernel, reduce_sum

m, k, n = dims("m k n")

@kernel
def matmul(
    A: Arr[Fin[m], Fin[k], Real],
    B: Arr[Fin[k], Fin[n], Real],
    C: Arr[Fin[m], Fin[n], Real],
):
    for i, j in C.dom:
        C[i, j] = reduce_sum(A[i, t] * B[t, j] for t in A.dom[i])

# 1. Verify math natively on NumPy
a = np.linspace(0.0, 23.0, 24, dtype=np.float64).reshape(6, 4)
b = np.linspace(0.0, 19.0, 20, dtype=np.float64).reshape(4, 5)
ref = np.zeros((6, 5), dtype=np.float64)
matmul(a, b, ref)

# 2. Schedule & compile (1 untiled @kernel -> peeled SIMD + OpenMP C99)
sched = (
    Schedule(matmul, target="c")
    .tile(matmul.i, matmul.j, 4, 4, tail="peel")
    .parallelize(matmul.i.outer)
)
fast = sched.compile_c()
out = np.zeros_like(ref)
fast(a, b, out)
np.testing.assert_allclose(out, ref)
```

---

## Gotchas & Fixes Table

| Gotcha / Symptom | Why it happens | Fix (The Loopty Way) |
| --- | --- | --- |
| **`for i in Fin[16]:` emits `PerformanceWarning` or blows ISL op quota** | `Fin[k]` with a concrete `int` **unrolls in Python at trace time**, duplicating the body `k` times into the IR. | Use **`Fin.loop(k)`** for every concrete-int loop (`vec_w=8/16`, fixed recurrences) to keep a single compact IR loop. Use **`Fin.unrolled(k)`** only for tiny counts where the body needs `i` as a Python `int`. Keep `Fin[n]` for symbolic `Dim` bounds. |
| **Cloning `_cpu`, `_gpu`, `_tiled`, `_tail`, `_batch`, `_fp16`, `_1d`/`_2d`/`_3d`, or `_bias` variants** | Baking hardware/dimension/mode decisions into `@kernel` bodies breaks single-source verification and multiplies maintenance. | Author **one** untiled `@kernel` at the mathematically natural boundary with `MultiFin` / `unroll_dim` / `unroll_sum` / `stencil_offsets` (`loopty.ir.dim_generic`), `Optional[Arr[...]]` / `Arr[...] | None` (dead-branch eliminated), `Const[bool\|int\|str]`, and `Real`/`DType`. Apply `Schedule.tile(..., tail="peel"\|"guard")`, `.batch(...)`, `.with_epilogue(...)`, `.pack(...)`, `.precision(...)`, and `StageBundle.from_specs` / `.for_params(...)`. |
| **`NonPolyhedralError` on `while`, `break`/`continue`, early `return`, CSR search, or indirect indexing** | Plain `@kernel` enforces the ISL-decidable quasi-affine fragment by default so bounds proofs stay complete. | Opt in explicitly with **`@kernel(non_polyhedral=True)`** for outer non-affine control (`while`, `break`/`continue`, early `return` with automatic local-buffer cleanup, `csr_find`, `csr_segment_for`), and keep inner affine phases in plain `@kernel` helpers. Schedule with `LIRSchedule` (`.hoist_invariant`, `.parallelize_disjoint`, `.schedule_dynamic`). |
| **Stack overflow or unexpected heap `malloc` on thread-private buffers** | `local_scratch((N,), Real)` with a symbolic/large size falls back to heap `LIRAlloc` in C99; tiny stack buffers stay zero-`malloc`. | Give **`local_scratch((K,), Real)`** a small compile-time constant shape (`AddressSpace.PRIVATE`, stack-resident inside `#pragma omp parallel for`). For large/dynamic inter-stage buffers, declare body locals (`tmp: Arr[Fin[n], Real]`) and let `Schedule.arena_plan()` manage the workspace. |
| **Hand-rolled `ctypes.CDLL`, `gcc` subprocesses, or `ThreadPoolExecutor` around BLAS/LAPACK** | Bypasses layout/aliasing checks, breaks AOT bundling, and hides FFI side effects from schedules. | Declare a typed **`@loopty.foreign(symbol=..., library=..., abi="c"\|"fortran", reads=..., writes=..., in_out=..., thread_safe=..., pure=...)`** contract (compiled entry checks + OpenMP/hoisting legality + honest `"external-ffi-unverified"` provenance). |
| **High compile latency or Python call overhead across many micro-kernels** | Compiling each kernel separately invokes `cc` once per kernel and crosses Python on every stage. | Group stages in **`StageBundle.from_specs({...})`** / **`StageSpec`** or **`@loopty.stage`** (1 `cc` call, 1 cached `.so`, canonical `.for_target(...)`/`.for_params(...)` LRU cache, shared arena + `CallPlan`, public `.written_names`/`.param_names`/`.contract`). In hot loops, bind buffers once via `bound = compiled.bind(*args)` and swap inputs zero-copy via `bound.replace(...)`. |
| **10–100x x86 slowdown on tiny decaying floats or compiler heuristic cliffs** | IEEE-754 subnormals trigger x86 microcode assists; backend heuristics vary by toolchain. | Opt into scoped MXCSR FTZ+DAZ via **`Schedule.with_ftz("on"\|"auto")`** (auto-restores MXCSR on exit; tagged `"fp_relaxed"`). Attach target-checked, provenance-tagged hints via **`Schedule.with_compiler_hint(...)`** (`CompilerQuirkSpec`) and measure them with **`loopty.perf.quirks.benchmark_quirks(...)`** (see [Compiler hints & quirks](compiler-hints.md)). |
| **OpenMP + BLAS thread oversubscription or Python-loop small solves** | Nested OpenMP + multithreaded OpenBLAS thrash cores; calling NumPy/SciPy per block adds Python overhead. | Control OpenMP threads via **`with loopty.runtime.set_num_threads(n):`** and pin `OPENBLAS_NUM_THREADS=1` / `MKL_NUM_THREADS=1`. Use **`loopty.linalg`** (`small_lu_solve`, `small_inv`, `small_cholesky_solve`, `small_rrqr_id`) and **`loopty.special`** (`solid_harmonics`, `miller_sph_bessel`, `hankel_01`, `barycentric_lagrange_val_deriv`, `piecewise_chebyshev_eval`) for batched thread-private C/OpenMP kernels. |

---

## `Fin[k]` vs `Fin.loop(k)` vs `Fin.unrolled(k)`

| Spelling | Concrete `int` bound (`k = 8`) | Symbolic `Dim` bound (`n = dims("n")[0]`) | Use when |
| --- | --- | --- | --- |
| `Fin[k]` | Trace-time Python unroll (warns if `>= 24` extra statements) | Real IR loop (`0 <= i < n`) | Symbolic loop bounds & `Arr[Fin[n], Real]` annotations |
| `Fin.loop(k)` | **Real IR loop** (compact IR, no quota blowup, vectorizable) | Real IR loop (`0 <= i < n`) | **Default for any concrete-int loop** (`vec_w=8/16`, recurrences, small axes) |
| `Fin.unrolled(k)` | Explicit trace-time unroll (no `PerformanceWarning`) | `TypeError` | Tiny fixed counts needing `i` as a Python `int` (e.g. Python tuple lookup) |

```python
import numpy as np
from loopty import Arr, Fin, Real, Schedule, dims, kernel

(n,) = dims("n")

@kernel
def lane_scale(x: Arr[Fin[n], Fin[8], Real], y: Arr[Fin[n], Fin[8], Real]):
    for i in Fin[n]:
        for lane in Fin.loop(8):  # keeps 1 compact IR loop (no 8x trace blowup)
            y[i, lane] = 2.0 * x[i, lane]

fn = Schedule(lane_scale, target="c").compile_c()
x = np.ones((16, 8), dtype=np.float64)
y = np.zeros_like(x)
fn(x, y)
assert np.all(y == 2.0)
```

---

## Dimension-Generic 1D/2D/3D (`MultiFin`) & Nullable Arrays (`Optional[Arr]`)

Write **one** `@kernel` covering 1D/2D/3D and optional weight/mask arrays using
`loopty.ir.dim_generic` (`MultiFin`, `unroll_dim`, `unroll_sum`, `stencil_offsets`,
`axis_offset`, `nd_shift`, `nd_is_interior`) and `Arr[...] | None` / `Optional[Arr[...]]`
(dead-branch eliminated on `.specialize(w=None)`):

```python
from __future__ import annotations

import numpy as np
from loopty import Arr, Const, DType, Real, StageBundle, StageSpec, dims, kernel
from loopty.ir.dim_generic import (
    MultiFin,
    axis_offset,
    nd_is_interior,
    nd_shift,
    unroll_sum,
)

(n,) = dims("n")
T = DType("T", default=Real, kind="floating")

@kernel
def nd_laplacian_opt(
    u: Arr[MultiFin(dim, n), T],
    out: Arr[MultiFin(dim, n), T],
    w: Arr[MultiFin(dim, n), T] | None = None,
    dim: Const[int] = 2,
):
    for idx in MultiFin.loop(dim, u.shape):
        if nd_is_interior(idx, u.shape, margin=1):
            lap = (
                unroll_sum(
                    dim,
                    lambda a: u[nd_shift(idx, axis_offset(dim, a, -1))]
                    + u[nd_shift(idx, axis_offset(dim, a, 1))],
                )
                - (2.0 * dim) * u[idx]
            )
            out[idx] = w[idx] * lap if w is not None else lap
        else:
            out[idx] = 0.0

# Target-polymorphic StageBundle with flat-keyword lazy LRU caching:
bundle = StageBundle.from_specs(
    {"lap": StageSpec(nd_laplacian_opt, schedules={"c": "cpu_fast"})},
    name="nd_lap_bundle",
)
c2_no_w = bundle.for_params(T=np.float64, dim=2, w=None)
c3_f32 = bundle.for_params(T=np.float32, dim=3, w=True)
assert c2_no_w["lap"].written_names == frozenset({"out"})
assert c2_no_w["lap"].param_names == ("u", "out")  # `w` dropped when None!
```

See [Canonical recipes](idioms.md#9-one-dimension-generic-kernel-for-1d-2d-and-3d-multifin-unroll_sum-stencil_offsets),
[Local arrays & static typing](typing.md#nullable-array-parameters-optionalarr-and-arr-none),
and [AOT libraries, `StageBundle`, wheels & FFI](aot.md#target-polymorphic-stagebundle-stagespec-for_target-and-for_params).

---

## Single-`cc` Bundling (`StageBundle`) & Non-Polyhedral LIR

Compile multiple kernels into one `.so` in a single `cc` invocation, and use
`LIRSchedule` + `local_scratch` / `csr_find` / `csr_segment_for` when control
flow is genuinely data-dependent:

```python
import numpy as np
from loopty import Arr, Fin, Real, Schedule, StageBundle, dims, kernel

(n,) = dims("n")

@kernel
def step_add(x: Arr[Fin[n], Real], tmp: Arr[Fin[n], Real]):
    for i in tmp.dom:
        tmp[i] = x[i] + 1.0

@kernel
def step_mul(tmp: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
    for i in out.dom:
        out[i] = 3.0 * tmp[i]

bundle = StageBundle(
    {"add": Schedule(step_add, target="c"), "mul": Schedule(step_mul, target="c")},
    name="two_step_demo",
).compile()

x = np.array([1.0, 2.0, 3.0, 4.0])
tmp = np.zeros_like(x)
out = np.zeros_like(x)
bundle["add"](x, tmp)
bundle["mul"](tmp, out)
np.testing.assert_allclose(out, 3.0 * (x + 1.0))
```

Runtime OpenMP control, opt-in `Schedule.with_compiler_hint(...)`
([Compiler hints & quirks](compiler-hints.md)), and parity-gated ABBA quirk
benchmarks:

```python
import numpy as np
import loopty.runtime
from loopty import Arr, Fin, Real, Schedule, dims, kernel
from loopty.perf.quirks import benchmark_quirks, c_ftz_daz, c_funroll_loops, c_ivdep_pragma

(n,) = dims("n")

@kernel
def decay(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        y[i] = 0.5 * x[i]

sched = Schedule(decay, target="c").with_ftz("auto").with_compiler_hint(c_ivdep_pragma)
x = np.ones(64, dtype=np.float64)
y = np.zeros_like(x)

with loopty.runtime.set_num_threads(2):
    sched.compile_c()(x, y)

report = benchmark_quirks(
    Schedule(decay, target="c"),
    {"x": x, "y": y},
    quirks=(c_funroll_loops, c_ftz_daz),
    allow_fp_relaxed=True,
    warmup=1,
    reps=2,
)
tuned = report.apply_best(Schedule(decay, target="c"))
assert len(report.trials) == 2 and tuned is not None
```

---

## Precision Budgets (`PrecisionBudget`) & Cancellation Lint (`lint_numerics`)

Propagate effective rounding floors (`u_16`, `u_32`, `u_64`) across stage
boundaries and catch catastrophic cancellation (`1 - cos(x)`, `exp(x) - 1`,
expanded `|u|^2 - 2*(u·y) + |y|^2`, etc.) before compilation:

```python
from loopty import (
    Arr,
    Fin,
    PrecisionBudgetError,
    Real,
    Schedule,
    StageBundle,
    dims,
    kernel,
    lint_numerics,
    propagate_precision_budget,
)
from loopty.math import cos, exp

(n,) = dims("n")


@kernel
def unpack(leaf: Arr[Fin[n], Real], tmp: Arr[Fin[n], Real]):
    for i in Fin[n]:
        tmp[i] = leaf[i] * 1.0


@kernel
def rescale(tmp: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
    for i in Fin[n]:
        out[i] = 2.0 * tmp[i]


s_unpack = Schedule(unpack).precision({"leaf": "fp16", "tmp": "fp32"}, strict=False)
s_rescale = Schedule(rescale).precision("fp32", strict=False)
bundle = StageBundle(
    {"unpack": s_unpack, "rescale": s_rescale},
    name="fp16_budget_check",
    target_tol=1e-5,
)

# Inspect cross-stage floor propagation (or call bundle.compile() to raise PrecisionBudgetError):
prec = propagate_precision_budget(bundle, target_tol=1e-5, strict=False)
assert not prec.passed
assert prec.array_floors["out"].origin_fmt == "fp16"

try:
    bundle.compile()
except PrecisionBudgetError as exc:
    assert exc.array_name == "leaf"


# Compile-time cancellation lint on @kernel, Schedule, or StageBundle:
@kernel
def cancel_demo(
    x: Arr[Fin[n], Real],
    a: Arr[Fin[n], Real],
    b: Arr[Fin[n], Real],
):
    for i in Fin[n]:
        a[i] = 1.0 - cos(x[i])
        b[i] = exp(x[i]) - 1.0


sched_report = Schedule(cancel_demo).check_cancellation()
assert not sched_report.passed
assert {"one_minus_cos", "exp_minus_one"} <= {f.rule for f in sched_report.findings}
assert len(lint_numerics(cancel_demo).findings) == len(sched_report.findings)
```

---

## Multi-Target `DispatchBundle` & Multi-ISA `loopty.aot.wheel`

Specialize one generic `@kernel` across dtypes and `Const` parameters with
`DispatchBundle`, or package pre-compiled multi-ISA `.so` libraries with
fail-closed SHA-256 verification via `loopty.aot.wheel`:

```python
import tempfile
from pathlib import Path
import numpy as np
from loopty import Arr, Const, DType, DispatchBundle, Fin, Real, Schedule, dims, kernel
from loopty.aot.wheel import (
    AOTBundle,
    build_wheel_aot_artifacts,
    load_wheel_aot_bundle,
)

(n,) = dims("n")
T = DType("T", default=Real, kind="real_or_complex")


@kernel
def scale_add(x: Arr[Fin[n], T], y: Arr[Fin[n], T], factor: Const[int] = 2):
    for i in Fin[n]:
        y[i] = factor * x[i] + 1.0


# 1. DispatchBundle: lazy (dtype, Const) specialization + zero-copy .bind()
dispatch = DispatchBundle(scale_add, targets=("c",))
x32 = np.array([1.0, 2.0, 3.0], dtype=np.float32)
y32 = np.zeros_like(x32)
dispatch(x32, y32, factor=3)
np.testing.assert_allclose(y32, 3.0 * x32 + 1.0)

bound = dispatch.bind(x32, y32, factor=3)
bound()

# 2. loopty.aot.wheel: build multi-ISA wheel bundle -> 0-cc dlopen with SHA-256 check
@kernel
def affine_f64(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in Fin[n]:
        y[i] = 2.5 * x[i] + 1.25


with tempfile.TemporaryDirectory() as tmp:
    spec = AOTBundle(
        name="cheat_ops",
        kernels={"affine": Schedule(affine_f64)},
        openmp=False,
        verify_readback=True,
    )
    build_wheel_aot_artifacts([spec], Path(tmp), isa_targets=("generic",))
    lib = load_wheel_aot_bundle(tmp, "cheat_ops", verify_sha256=True)
    x = np.array([1.0, 2.0, 4.0])
    y = np.zeros_like(x)
    lib.affine(x=x, y=y)
    np.testing.assert_allclose(y, 2.5 * x + 1.25)
```

---

## Modular Hardware Architecture Registry (`hw_arch` & `cuda.arch`)

Resolve and extend hardware targets declaratively across CPU (`x86_64_*`,
`aarch64_*`, `riscv64_rvv`), WebAssembly (`wasm32_*`), CUDA (`sm_70`–`sm_120a`),
and custom SKUs/emitters without editing compiler internals (see
[CPU builds & SIMD](host.md#modular-hardware-architecture-registry-looptybackendshw_arch)
and [CUDA](cuda.md#modular-cuda-architecture-emitter-registry)):

```python
from loopty.backends.cuda import (
    CudaArchSpec,
    get_cuda_emitter,
    resolve_cuda_arch,
    temporary_cuda_arch,
    temporary_cuda_emitter,
)
from loopty.backends.hw_arch import (
    CpuArchSpec,
    WasmArchSpec,
    detect_cpu_arch,
    resolve_hardware_arch,
)
from loopty.perf.roofline.profiles import HARDWARE_PROFILES, temporary_hardware_profile

host = detect_cpu_arch()                         # CpuArchSpec for active CPU
wasm = resolve_hardware_arch("wasm:simd128")     # WasmArchSpec -> ("-msimd128",)
sm90 = resolve_cuda_arch("sm_90a")               # CudaArchSpec (supports("wgmma") == True)
assert isinstance(host, CpuArchSpec) and isinstance(wasm, WasmArchSpec)
assert sm90.supports("wgmma") and not resolve_cuda_arch("sm_100a").supports("wgmma")
assert "fa2_mma_sync" and callable(get_cuda_emitter("fa2_mma_sync", arch="sm_80"))
# Use register_cuda_arch / register_cuda_emitter / register_hardware_profile
# (or temporary_* variants) to add new SKUs, custom emitters, and roofline profiles.
assert "generic_gpu" in HARDWARE_PROFILES and temporary_cuda_arch and temporary_cuda_emitter and temporary_hardware_profile
```

---

## Fast Zero-Copy CUDA Interop & Compile-Time ISL Codegen

- **Native narrow floats:** `CudaKernel` accepts `bfloat16`, `float8_e4m3fn`,
  and `float8_e5m2` directly via DLPack / `__cuda_array_interface__` (PyTorch,
  JAX, `ml_dtypes`) with zero copies or integer bit-casts.
- **Direct stream handles:** `stream=` accepts `None`, `cuda.core.Stream`,
  `torch.cuda.Stream`, CuPy `Stream` (`.ptr`), raw `CUstream` ints, or any
  `__cuda_stream__` object.
- **CUDA-Graph-safe launches:** Call `prepared = kernel.prepare_launch(...)`
  (or `CompiledCudaKernel.prepare()`) once before capture, then
  `kernel.launch_raw(prepared, stream=s)` inside capture for zero module loads,
  zero ISL calls, and zero layout overhead.
- **Compile-time ISL bytecode codegen (`loopty.backends.isl_codegen`):**
  `compile_isl_set_predicate` and `compile_launch_shape` lower ISL assumptions
  and launch bounds once at build time into Python bytecode + `.to_c_expr()`
  C99 predicates (zero runtime `islpy` even on unseen dynamic sizes). See
  [CUDA: Calling a kernel](cuda.md#calling-a-kernel).

---

## Unified Single-Toggle Diagnostics (`loopty.diagnostics`)

Precedence: **explicit `diagnostics=` kwarg > `with loopty.diagnostics.enable(...)` > env vars** (`LOOPTY_DIAGNOSTICS=off|perf|debug|full`, `LOOPTY_TELEMETRY=1`, `LOOPTY_DEBUG=1`, `LOOPTY_SANITIZE=1`).
`"off"` adds zero flags and zero call-timing overhead; diagnostic builds are
isolated in disk cache. See [CPU builds & SIMD](host.md#unified-single-toggle-diagnostics-looptydiagnostics)
and [Soundness, precision & numerics](verification-and-numerics.md#5-unified-single-toggle-diagnostics-provenance-looptydiagnostics).

```python
import json
import numpy as np
import loopty.diagnostics
from loopty import Arr, Fin, Real, Schedule, dims, kernel

(n,) = dims("n")

@kernel
def inc(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        y[i] = x[i] + 1.0

with loopty.diagnostics.enable("perf"):
    fn = Schedule(inc, target="c").compile_c()
    x, y = np.ones(16), np.zeros(16)
    fn(x, y)

assert "Loopty Diagnostics:" in fn.diagnostics.summary()
assert json.loads(fn.diagnostics.to_json())["telemetry"]["calls"] == 1
```

---

## Verified LLM Inference Primitives (`loopty.stdlib.llm`)

Shape- and dtype-polymorphic (`DType("T", default=Real, kind="floating")`),
`0 REFUTED` ISL obligations, `0` `lint_numerics` cancellation findings, lazy
imports, with checked CPU/Wasm/OpenCL/CUDA schedule factories (see
[Numerical methods catalogue](methods.md#verified-llm-inference-primitives-looptystdlibllm)):

| Kernel | What it computes | Schedule factory |
| --- | --- | --- |
| `rms_norm` / `fused_residual_rms_norm` | Row-wise RMSNorm (and fused residual add + RMSNorm) | `schedule_rms_norm` |
| `rope_apply` | Interleaved rotary positional embedding by `pos_ids[t]` | `schedule_rope_apply` |
| `swiglu` | Fused gated MLP `silu(gate) * up` | `schedule_swiglu` |
| `paged_gqa_decode` | Single-token GQA decode over paged KV cache (2-pass max-subtracted softmax) | `schedule_paged_gqa_decode` |
| `moe_grouped_gemm` | Routed MoE projection indexed by `expert_ids[t]` | `schedule_moe_grouped_gemm` |
| `splitk_gemv` | Decode batched GEMV with optional `tile_k` split | `schedule_splitk_gemv` |

Additional verified stdlib modules (`0 REFUTED`, `0` cancellation findings, lazy imports; see [Numerical methods catalogue](methods.md#verified-batched-linear-algebra-looptystdliblinalg-and-sort-csr-looptystdlibsort_csr)):

- **`loopty.stdlib.linalg`**: batched small-block `batched_gemm`, `batched_matvec`, `batched_cholesky`, `batched_trsm_lower`/`upper`, `batched_cholesky_solve`, `batched_lu_nopivot`, `batched_lu_solve`, `batched_qr_mgs`, `batched_qr_solve`, `schedule_batched_*`, and `batched_linalg_bundle`.
- **`loopty.stdlib.sort_csr`** (and **`loopty.pipeline.cost_partition`**): parallel stream compaction (`compact_indices`, `compact`), CSR binning (`csr_bin`), stable radix key-value sort (`radix_sort_pairs` for `uint32`/`uint64`/`int32`/`int64`), compiled cost-balanced partitioning (`partition_by_cost`, `run_cost_balanced`), and `StageBundle` builders (`compact_bundle`, `csr_bin_bundle`, `radix_sort_bundle`). Use `Schedule.parallel(..., schedule="dynamic"|"guided", chunk_size=...)` for checked OpenMP runtime scheduling (see [CPU builds & SIMD](host.md#openmp-runtime-schedules-cost-balanced-chunking)).

---

## Evidence Labels at a Glance

Loopty attaches explicit, honest evidence labels to transforms and artifacts so
human authors and coding agents always know what was proved versus measured:

| Evidence Label | Meaning |
| --- | --- |
| `Lean-proved` | Machine-checked by Lean 4 across all symbolic problem sizes (including compiler-generated SHA-256 `LeanProofWitness` contracts). |
| `ISL-decided` | Polyhedral bounds, domains, or schedule dependences discharged by `IslOracle` (0 `REFUTED` under `lanky`'s absorbing-`REFUTED` lattice). |
| `readback-checked` | Generated C99 source parsed back and checked against the IR/schedule contract. |
| `structural-checked` | LIR AST invariants (`verify_lir`, effect/disjointness analysis) verified statically. |
| `fp_relaxed` | Opt-in floating-point relaxation active (e.g. scoped MXCSR FTZ+DAZ via `Schedule.with_ftz()` or `c_ftz_daz`). |
| `external-ffi-unverified` | Typed `@loopty.foreign` call: Loopty verifies call-site contract/layout/aliasing checks, not the foreign library body. |
| `external-c-unverified` | External C source bundled via `AOTExternalCModule` and explicitly tagged in `manifest.json`. |
