# Compiler Hints & Empirical Quirk Benchmarks

Loopty separates **mathematical specification** (`@kernel`) and **polyhedral /
memory scheduling** (`Schedule`) from **opt-in backend compiler hints**
(`CompilerQuirkSpec` / `Schedule.with_compiler_hint(...)`).

Hints are strictly opt-in, target-checked, provenance-tagged, and paired with an
interleaved ABBA microbenchmark & parity harness (`loopty.perf.quirks`) so you
measure real speedups on your actual compiler (`gcc`, `clang`, `nvcc`/`ptxas`)
instead of relying on folklore.

## Attaching Hints to a `Schedule`

Attach one or more built-in or custom `CompilerQuirkSpec` hints via
`Schedule.with_compiler_hint(...)` (immutable; returns a new `Schedule`):

```python
import numpy as np
import loopty
from loopty import Arr, Fin, Real, Schedule, dims, kernel
from loopty.perf.quirks import (
    c_ivdep_pragma,
    c_restrict_aligned,
    cuda_launch_bounds,
    cuda_restrict_ptrs,
    ptxas_cutlass_symbol,
)

(n,) = dims("n")

@kernel
def axpy(a: Real, x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        y[i] = a * x[i] + y[i]

# Host CPU (GCC / Clang): alignment fast-path + inner-loop vectorization hint
cpu_sched = (
    Schedule(axpy, target="c")
    .with_compiler_hint(c_ivdep_pragma, c_restrict_aligned(64))
)
fn = cpu_sched.compile("c", verify_readback="strict")
print(fn.evidence)  # includes 'quirk:c:pragma:c_ivdep_pragma', ...

# CUDA (nvcc / ptxas): symbol-naming, launch-bounds, and __restrict__ pointers
cuda_sched = (
    Schedule(axpy, target="cuda:sm_80")
    .with_compiler_hint(
        ptxas_cutlass_symbol,
        cuda_launch_bounds(256, 2),
        cuda_restrict_ptrs,
    )
)
print(loopty.emit_code(cuda_sched))
```

Registered hints may also be referenced by name string:

```python
cpu_sched = Schedule(axpy, target="c").with_compiler_hint(
    "c_ivdep_pragma", "c_funroll_loops"
)
```

## Built-in Hints (`loopty.ir.compiler_hints` & `loopty.perf.quirks`)

| Hint | Target | Category | Semantics | Effect |
| --- | --- | --- | --- | --- |
| `c_ivdep_pragma` | `c` | `pragma` | `exact` | Annotates inner C99 loops with `#pragma GCC ivdep` / `#pragma clang loop vectorize(enable)` |
| `c_restrict_aligned(align=64)` | `c` | `pragma` | `exact` | Emits a runtime-checked `__builtin_assume_aligned(ptr, align)` fast path with unaligned fallback |
| `c_funroll_loops` | `c` | `compiler_flag` | `exact` | Appends `-funroll-loops` to host C99 compiler flags |
| `c_no_trapping_math` | `c` | `compiler_flag` | `exact` | Appends `-fno-trapping-math -fno-math-errno` to aid math-loop vectorization |
| `c_ftz_daz` | `c` | `fp_env` | `fp_relaxed` | Scoped x86 MXCSR FTZ+DAZ subnormal flushing with restore on exit (requires `allow_fp_relaxed=True`) |
| `ptxas_cutlass_symbol` | `cuda` | `symbol_naming` | `exact` | Prefixes CUDA `__global__` symbol with `cutlass_` for `ptxas` heuristic A/B testing |
| `cuda_launch_bounds(max_threads, min_blocks)` | `cuda` | `launch_bounds` | `exact` | Injects or overrides `__launch_bounds__(max_threads[, min_blocks])` on `__global__` |
| `ptxas_maxrregcount(n)` | `cuda` | `compiler_flag` | `exact` | Passes `-maxrregcount=n` to `nvcc`/`ptxas` |
| `cuda_restrict_ptrs` | `cuda` | `pragma` | `exact` | Qualifies CUDA `__global__` pointer parameters with `__restrict__` |
| `cuda_fast_math_safe` | `cuda` | `compiler_flag` | `exact` | Passes `--extra-device-vectorization -ftz=false -prec-div=true -prec-sqrt=true` |
| `cuda_use_fast_math` | `cuda` | `fp_env` | `fp_relaxed` | Passes `-use_fast_math` to `nvcc` (requires `allow_fp_relaxed=True`) |

## Safety & Honest Provenance

- **Target validation**: attaching a `cuda` hint to a `c` schedule (or vice
  versa) raises `ValueError` immediately.
- **Exact by default**: hints with `semantics="fp_relaxed"` (such as
  `c_ftz_daz` or `cuda_use_fast_math`) are refused unless you explicitly pass
  `allow_fp_relaxed=True`.
- **Provenance tracking**: compiled kernels record every active hint's
  `provenance_tag` in `.evidence` and include it in disk-cache keys.

## Evidence-Gated ABBA Microbenchmark Harness

Before keeping a compiler hint in production, measure it with
`loopty.perf.quirks.benchmark_quirks(...)`:

```python
from loopty.perf.quirks import benchmark_quirks

report = benchmark_quirks(
    Schedule(axpy, target="c"),
    {"a": 2.5, "x": x, "y": y},
    min_speedup=1.03,
    capture_asm=True,
)
print(report.summary())

# Apply the winning parity-checked hint (no-op if none beat min_speedup):
tuned = report.apply_best(Schedule(axpy, target="c"))
```

Every trial checks strict numerical parity (`rtol`/`atol` plus exact `NaN`/`Inf`
positions) against the un-hinted baseline and uses interleaved ABBA timing to
cancel host frequency drift. On CUDA, `disassemble_cuobjdump_sass` and
`diff_cuobjdump_sass` inspect SASS differences directly.
