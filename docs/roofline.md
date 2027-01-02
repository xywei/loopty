# Roofline, profiler, autotune & performance contracts

Loopty pairs static polyhedral analysis with empirical hardware calibration so
you can reason about performance ceilings offline in CI and verify real
speedups on target hardware without leaving Python.

## 3-layer hardware-pipe roofline & Little's Law

`analyze_roofline` (or `sched.roofline(...)`) evaluates a `@kernel`,
`Schedule`, `Compiled`, or `LaunchPlan` at concrete symbolic `shapes` and
decomposes performance into three explicit layers:

1. **Algorithmic layer (`AlgorithmicLayer`):** Minimum FLOPs, compulsory global
   memory traffic, and algorithmic arithmetic intensity (`FLOP/B`) computed via
   ISL set cardinalities.
2. **ISA pipe layer (`ISAPipeLayer`):** Compares the pipe emitted by your
   schedule (scalar FP32/FP64, SIMD, integer widening dot / `dp4a`, or tensor
   core) against the fastest eligible pipe on the hardware profile, surfacing
   any pipe gap explicitly.
3. **Scheduled layer (`ScheduledLayer`) & Little's Law (`LittlesLawAnalysis`):**
   Accounts for tile reuse, redundant global traffic, dynamic barrier overhead,
   and in-flight bytes required to saturate DRAM latency
   (`bandwidth_delay_product_bytes`).

```python
import numpy as np
from loopty import Arr, Schedule, dims, kernel, reduce_sum

M, K, N = dims("M K N")

@kernel
def gemm(A: Arr[M, K, np.float32], B: Arr[K, N, np.float32], C: Arr[M, N, np.float32]):
    for m, n in C.dom:
        C[m, n] = reduce_sum(A[m, k] * B[k, n] for k in A.dom[m])

sched = Schedule(gemm, target="c").tile(gemm.m, gemm.n, 16, 16)
report = sched.roofline(profile="cpu", shapes={"M": 512, "N": 512, "K": 512})
print(report.summary())
```

Built-in `HardwareProfile` presets: `"hopper_gpu"`, `"generic_gpu"`, `"cpu"`,
`"avx512_cpu"`, `"wasm_relaxed_simd"`, and `"wasm_simd128"`. You can also pass
a custom `HardwareProfile` or a `loopty.perf.cost_model.DeviceProfile`.

## Polyhedral optimization discovery

`suggest_optimizations` (or `sched.suggest_optimizations(...)`) inspects the
polyhedral IR and schedule history to surface concrete, ranked
`OptimizationOpportunity` recommendations:

- Contraction pipe upgrades (tensor cores / 2D local tiling / `dot_isa`),
- Split-K parallel reduction when grid parallelism is too low to fill the GPU,
- Intermediate HBM kernel fusion across pipeline stages, and
- ISL reuse-volume tiling for invariant array axes.

```python
for opp in sched.suggest_optimizations(profile="generic_gpu", shapes={"M": 512, "N": 512, "K": 512}):
    print(f"[{opp.kind}] {opp.title}: {opp.rationale}")
```

## Declarative performance contracts in CI

Turn performance invariants into deterministic unit tests that run offline on
any CPU CI runner using `loopty.verify.contracts`:

```python
from loopty.verify.contracts import (
    assert_max_barriers,
    assert_min_roofline_fraction,
    assert_tiled,
    assert_vector_width,
    assert_zero_spills,
)

report = sched.enforce_contracts(
    [
        assert_tiled(gemm.m, min_factor=16),
        assert_zero_spills(max_private_bytes=256),
        assert_max_barriers(max_dynamic_barriers=2),
        assert_min_roofline_fraction(0.02, profile="cpu", shapes={"M": 512, "N": 512, "K": 512}),
    ]
)
```

Available contract constructors:

| Constructor | Checks |
| --- | --- |
| `assert_tiled(axis, min_factor)` | Axis was tiled/split by at least `min_factor`. |
| `assert_vector_width(min_bits, ask_compiler=False)` | Active SIMD/vector load width meets `min_bits`. With `ask_compiler=True`, every main innermost loop of the compiled C uses registers this wide. |
| `assert_isa(isa, ask_compiler=False)` | Emitted code or schedule targets the required ISA pipe. With `ask_compiler=True`, the compiled C has instructions of `"avx2"` or `"avx512"` in its loops. |
| `assert_no_gathers()` | No innermost loop of the compiled C collects its numbers one by one. |
| `assert_no_math_calls()` | No innermost loop of the compiled C calls the math library, for one number or for a vector. |
| `assert_zero_spills(max_private_bytes=..., ask_compiler=False)` | The estimated registers fit in a GPU thread, and private arrays stay within budget. `ask_compiler=True` compiles the kernel and reads the spills that `ptxas` or `clang` reports instead of the estimate. For C it reads the machine code of the innermost loops. |
| `assert_max_barriers(max_dynamic_barriers=...)` | Dynamic barrier count stays within budget. |
| `assert_min_roofline_fraction(min_fraction, ...)` | Achieved roofline fraction meets `min_fraction`. |

Use `check_contracts` / `sched.check_contracts` to inspect `ContractReport`
violations without raising, or `enforce_contracts` / `sched.enforce_contracts`
to raise `PerformanceContractError` on any violation. A contract that could not be
checked is in `report.not_checked`. It does not pass, and `enforce_contracts` raises.

## Reading the compiled C

`inspect` of a compiled kernel says what the C compiler made of its innermost loops:

```python
from loopty import Schedule
from loopty.perf.tools import inspect
from loopty.verify.contracts import (
    assert_no_gathers, assert_no_math_calls, assert_vector_width, assert_zero_spills,
)

fast = Schedule(k, target="c").compile_c()
print(inspect(fast))
```

```text
MachineCodeReport(calls_exp): gcc 16.2.0, vectors of up to 512 bits
  Innermost loop at line 8 of the C: no vectors, 7 instructions
    `y[i] = exp(-x[i])` (planted.py:24)
  Findings (1):
    - `y[i] = exp(-x[i])` (planted.py:24), line 8 of the C, calls exp of the math library
      for one number at a time. Write a polynomial for the interval that occurs. ...
```

`inspect(fast).clean` is true only if everything was read and nothing was found. In a
test, name what must not come back:

```python
Schedule(k, target="c").enforce_contracts([
    assert_no_gathers(),
    assert_no_math_calls(),
    assert_zero_spills(ask_compiler=True),
    assert_vector_width(256, ask_compiler=True),
])
```

The report looks for gathers and scatters, calls, vectors on the stack, loops without
vectors, and values that a loop computes again in each turn.

- **What is read.** `objdump` prints the library that the calls of `fast` run. The
  compiler runs once more with the same flags and `-g1`, for the line of the C behind
  each instruction. If the two builds differ in an instruction, the report is
  `not checked`.
- **How loops are found.** A loop is a cycle of jumps, and an innermost one has no
  smaller cycle in it. If the compiler unrolled a short inner loop, its lines are read in
  the loop around it. Of several copies of a loop the widest is read, so the scalar rest
  of a vector loop is no finding, and neither is what stands before the loop.
- **Values computed again** come from Loopty's own kernel: calls, and factors of a
  product. A call is reported only if the machine code still makes it.

It needs gcc or clang, `objdump` or `llvm-objdump`, and x86-64 code in an ELF file.
Anything else is `not checked`. It cannot tell:

- how long a loop runs, or which of several copies runs;
- whether numbers on the stack are spills. It sees the stack pointer, and a scratch array
  looks the same. It counts instructions, not bytes;
- which array a pointer belongs to, if the C has no index array at that line;
- anything about a loop that the compiler unrolled completely, with no loop around it.

## Self-calibrating empirical profiler & compiler feedback

`loopty.perf.profiler` measures your active machine's real ceilings directly — no
hardcoded datasheet numbers required:

- **`calibrate_device(target="c"|"opencl"|"cuda")`:** Runs fast (< 1 s)
  microbenchmarks measuring sustained STREAM DRAM bandwidth (GB/s), L1
  bandwidth, FP32 SIMD/FMA throughput (GFLOP/s), and launch/sync overhead
  (µs), caching results by neutral hardware fingerprint in
  `~/.cache/loopty/profiles/`.
- **`profile_kernel` / `sched.profile(...)`:** Times a schedule or compiled
  callable (median/p10/p90 ms), computes achieved GB/s and GFLOP/s against the
  calibrated device, and supports optional `dtype_ablation_fn` to distinguish
  latency/barrier/issue-bound kernels (invariant to dtype width) from true
  bandwidth-bound or compute-bound kernels.
- **`inspect_compiler_feedback`:** Invokes `nvcc -Xptxas -v` (`parse_ptxas_output`)
  or `clang -Rpass=loop-vectorize -Rpass-missed=regalloc` (`parse_clang_rpass`) to
  extract register counts, spills, shared-memory usage, and vectorized vs
  missed-vectorization loops. `feedback.zero_spills` is `True`, `False`, or `None`
  where there is no report, and `feedback.failure` then says why: no compiler on
  `PATH`, or a compiler that refused the source.

```python
from loopty.perf.profiler import calibrate_device, inspect_compiler_feedback

dev = calibrate_device("c")
print(dev.summary())

prof = sched.profile(inputs, device_profile=dev, collect_compiler_feedback=True)
print(prof.summary())

fb = inspect_compiler_feedback(sched, target="c")
print(fb.summary())
```

## Cost-model-pruned verified autotuning

`loopty.perf.autotune` searches a discrete `AutotuneSpace` without compiling
illegal or low-scoring schedules:

1. **Static rejection & pruning (zero compiles):** Builds every candidate,
   rejects any `IllegalCast` or `UnbuildableSchedule` statically, ranks
   survivors via `loopty.perf.cost_model.analyze_schedule`, and retains only the
   top `top_k`.
2. **Live timing with early stopping:** Compiles and profiles only the top
   `top_k` candidates against `CalibratedDevice`, stopping early once
   `stop_roofline_fraction` is reached or marginal gain plateaus below
   `min_improvement`.

```python
from loopty.perf.autotune import AutotuneSpace, autotune

space = AutotuneSpace(tile=(8, 16, 32), simd=(False, True))
result = autotune(
    gemm,
    inputs,
    space=space,
    target="c",
    top_k=4,
    stop_roofline_fraction=0.75,
)
print(result.summary())
```

The ranking and the timings only choose among schedules the checker accepted, so
a bad cost model costs speed and nothing else. If the builder makes its own
kernels, pass `baseline_schedule=`: a candidate of another kernel is then
refused. With `verify_parity=True` the outputs on `inputs` are compared instead,
which is a test and no proof.

For persistent per-device caching and OpenCL parity workflows in the tooling
layer, see also `loopty.perf.tools.tune` in [Canonical recipes](idioms.md).
