# Verified Migration (`loopty.migrate`)

`loopty.migrate` lifts legacy numerical kernels from **Loopy**, **OpenCL C**, **CUDA C**, **NumPy**, **SciPy**, **JAX**, **Numba**, **Cython**, and **Julia** into clean, typed Loopty `@kernel` + `Schedule` pairs — and verifies every migration with a **zero-trust `MigrationCertificate`** before a reviewer ever reads a line of generated code.

All lifters use zero new required dependencies (pure Python stdlib + Loopty's existing stack) and stay strictly lazy-imported.

## Supported Frontends

| Legacy ecosystem | Python API | CLI (`--kind`) | Highlights |
| --- | --- | --- | --- |
| **Loopy** | `from_loopy(tunit)` | `loopy` (`.py`) | Strips `g.*`/`l.*`/`unr`/`vec` & `AddressSpace.LOCAL` into `Schedule`; **symbolic ISL + algebraic equivalence proof** |
| **OpenCL C** | `from_opencl(src)` | `opencl` (`.cl`) | Parses `get_global_id(0/1)`, 2D linearized `i * stride + j`, inner `for` reductions; **live PyOpenCL differential parity** |
| **CUDA C** | `from_cuda(src)` | `cuda` (`.cu`) | Parses `blockIdx.* * blockDim.* + threadIdx.*`, 2D grids, reductions; detects `__shared__`, `__syncthreads`, warp shuffles, atomics |
| **NumPy** | `from_numpy(fn_or_src)` | `numpy` (`.py`) | Lifts `np.einsum`, `@`/`matmul`/`outer`, axis `sum`/`max`/`min`/`mean`, ufuncs, `np.where`, 1D/2D slice stencils (`Fin[n + 2]`) |
| **SciPy** | `from_scipy(fn_or_src)` | `scipy` (`.py`) | Lifts `scipy.special` (`expit`, `erf`, `erfc`, `jv`, `yv`, `softmax`) and vectorized numerical kernels |
| **JAX** | `from_jax(fn_or_src)` | `jax` (`.py`) | Strips `@jax.jit`, lifts `jnp.einsum`, `jnp.where`, `jnp.sum`/`max`/`min`, fused row softmax (no `jax` install required) |
| **Numba** | `from_numba(fn_or_src)` | `numba` (`.py`) | Strips `@njit`/`@cuda.jit`, lifts `prange` -> `Schedule.parallel(...)`, `cuda.grid(1/2)` -> OpenCL GPU `Schedule` |
| **Cython** | `from_cython(src)` | `cython` (`.pyx`) | Strips `cdef`/`cpdef`, typed memoryviews (`double[:, ::1]`), `with nogil:`, `prange` into clean typed Loopty |
| **Julia** | `from_julia(src)` | `julia` (`.jl`) | Strips `@inbounds`/`@simd`/`@threads`, converts 1-based `1:size(A, 1)` loops, dotted broadcasts (`.=`, `.*`), and `CUDA.jl` |

## Zero-Trust Verification Gates

`verify_migration(legacy, draft)` runs four independent gates and returns a `MigrationCertificate` with `.to_markdown()` and `.to_json()`:

1. **Formal obligations (`IslOracle`)**: checks all kernel and schedule typing obligations (`in-bounds`, `disjoint-writes`, `ordering`, `bijective`, `monotone`, `buildable`) and requires **0 `REFUTED`**.
2. **Symbolic equivalence (Loopy IR)**: lowers the candidate `@kernel` to Loopy, aligns ISL domains and reduction domains over symbolic parameters, and proves algebraic equality (`"proved"`) — or flags definite mismatches (`"failed"`).
3. **Exhaustive differential parity**: tests boundary, odd/non-multiple, and aligned shapes (`0, 1, 7, 15, 17, 31, 32, 33, 64`) against the legacy Loopy kernel, live compiled `.cl` program, Python/NumPy callable, or Julia runtime, reporting `max_abs_err`, `max_rel_err`, IEEE-754 `max_ulp_err`, and an exact `failure_witness` on any mismatch.
4. **Static GPU cost model**: runs `analyze_schedule(sched, device="generic_gpu")` for OpenCL schedules, reporting work-group size, occupancy, `__local`/`__private` bytes, estimated registers, barriers, LOC delta, and optional measured speedup (`benchmark=True`).

## Quick Examples

### 1. OpenCL C -> Verified Loopty (with Live PyOpenCL Parity)

```python
from loopty.migrate import from_opencl, verify_migration

cl_gemm = """
__kernel void cl_gemm(
    __global const double *A,
    __global const double *B,
    __global double *C,
    const int M, const int N, const int K
) {
    int row = get_global_id(1);
    int col = get_global_id(0);
    if (row < M && col < N) {
        double sum = 0.0;
        for (int k = 0; k < K; ++k) {
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}
"""

draft = from_opencl(cl_gemm)
cert = verify_migration(cl_gemm, draft, source_kind="opencl")
assert cert.passed
print(cert.to_markdown())
```

Verbatim `MigrationCertificate.to_markdown()` output (live OpenCL execution on Intel UHD Graphics 620):

```markdown
## Loopty Migration Certificate: `cl_gemm` (PASS)

- **Source kind**: `opencl`
- **Overall verdict**: **PASS**
- **Code size**: 18 legacy LOC -> 20 Loopty LOC (+2)

### Verification Summary

| Gate | Status | Detail |
| --- | --- | --- |
| Formal obligations | **PASS** | 18 decided, 0 tested, 0 assumed, 0 refuted, 0 open (18 total) |
| Symbolic equivalence | **DIFFERENTIAL ONLY** | Symbolic proof applies to Loopy IR; opencl legacy source verified via formal obligations + differential testing. |
| Differential parity | **PASS (8 cases)** | max_abs=0.0, max_rel=0.0, max_ulp=0 |
| Static cost model | **PASS** | wg=256, occ=100.0%, local=0B, private=0B, est_regs=20, barriers=0 |
```

### 2. NumPy / SciPy / JAX -> Verified Loopty

Pass a live Python function directly to both `from_numpy(...)` and `verify_migration(...)`:

```python
import numpy as np
from loopty.migrate import from_numpy, verify_migration

def stencil_2d(u):
    return 0.25 * (u[:-2, 1:-1] + u[2:, 1:-1] + u[1:-1, :-2] + u[1:-1, 2:])

draft = from_numpy(stencil_2d)
# Emits: u: Arr[Fin[n + 2], Fin[m + 2], Real], out: Arr[Fin[n], Fin[m], Real]
# Every halo read is proved in-bounds by ISL with zero runtime checks!
cert = verify_migration(stencil_2d, draft)
assert cert.passed and cert.max_abs_err == 0.0
```

### 3. Numba, Cython, and Julia

```python
from loopty.migrate import from_cython, from_julia, from_numba, verify_migration

# Numba @njit + prange -> Schedule.parallel(...)
draft_nb = from_numba(numba_matvec_src)

# Cython .pyx typed memoryviews + nogil + prange -> typed @kernel + Schedule.parallel(...)
draft_cy = from_cython(cython_pyx_src)

# Julia 1-based loops + @inbounds @simd -> 0-based @kernel + Schedule.simd(...)
draft_jl = from_julia(julia_src)
```

> [!NOTE]
> Julia arrays use **column-major** storage while Loopty and NumPy default to **row-major** order. When lifting multi-dimensional Julia kernels, `from_julia` records an explicit layout reminder in `draft.warnings` so callers can verify buffer order or attach a Loopty `layout`.

## CLI Usage (`loopty migrate`)

`loopty migrate` auto-detects `.cl`, `.cu`, `.pyx`, `.jl`, and `.py` (inspecting imports/decorators to distinguish Loopy, Numba, JAX, SciPy, and NumPy):

```bash
# Lift and verify an OpenCL kernel, writing generated Python + PR review card
loopty migrate kernel.cl --verify --output kernel_loopty.py --report cert.md --json cert.json

# Lift a Cython or Julia file
loopty migrate kernel.pyx --output kernel_loopty.py
loopty migrate kernel.jl --output kernel_loopty.py

# Explicitly select frontend kind
loopty migrate legacy_np.py --kind numpy --verify --report cert.md
```
