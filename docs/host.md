# Understand a CPU build

A CPU can perform the same operation on several values in one instruction.
These parallel positions are **vector lanes**. A compiler chooses whether
to use them, even after you establish that iterations can run independently.

For explicit loads, arithmetic and stores on contiguous arrays, try the
[host vector adapter](host-vectors.md).

## Ask the compiler about a batch

Think of each column as one ray. At each sample along the rays, scale
all the columns. The last index varies fastest in a C-contiguous array.
This puts adjacent rays next to each other in memory.

Save the blocks in order and run the file in a [development environment](setup.md)
with GCC or Clang.

```python
from __future__ import annotations
import numpy as np
from lanky.prelude import Real
from loopty import Arr, Fin, Schedule, kernel
from loopty.verify.artifact import vectorization_report

@kernel
def scale(x: Arr[Fin[n], Fin[r], Real],
          weight: Arr[Fin[n], Real],
          y: Arr[Fin[n], Fin[r], Real]):
    for i, j in y.dom:
        y[i, j] = weight[i] * x[i, j] + 1.0

s = Schedule(scale).simd(scale.j).with_host_isa(contract=False)
args = dict(x=np.ones((8, 128)), weight=np.arange(8.0), y=np.empty((8, 128)))
report = vectorization_report(s, args)
for line, text in enumerate(report.source.splitlines(), 1):
    print(line, text)
print(report)
```

Match the line numbers in `kernel.c` to the numbered source. Check which
loop a remark refers to. A compiler can reject the outer loop and still use
vectors on the inner loop. A message about a complicated access pattern is
a reason to inspect strides, indirect indices and branches. Try interchanging
two independent loops and compare the reports.

The report makes a checked call on private copies and rebuilds the same
source with diagnostic flags. Inspect `report.compiler` and `report.flags`.
Remarks describe the compiler's attempts. Check assembly and timings
separately. A silent compiler leaves the question open.

## Flags every C build has

Every C build of loopty, WebAssembly included, has `-fwrapv`, so signed
integers wrap round as numpy's do, and `-fno-math-errno`, so a math call such
as `sinh` or `sqrt` sets no `errno`. The second lets the compiler make a call
whose inputs do not change in a loop once before the loop, and make `sqrt` a
vector instruction. Neither changes a value. Both are in
`loopty.backends.toolchain.C_FLAGS`, part of the build command and of the
build cache's key. `with_host_isa()` adds `-march=native`,
`-fno-trapping-math` and the contraction choice below.

## Modular hardware architecture registry (`loopty.backends.hw_arch`)

`loopty.backends.hw_arch` provides a declarative, extensible hardware registry
with a uniform `HardwareSpec` protocol across CPU ISAs (`CpuArchSpec`),
WebAssembly targets (`WasmArchSpec`), CUDA SMs (`CudaArchSpec`, adapted
automatically), and custom accelerators (`CustomHardwareSpec`). Importing it
pulls in zero heavy compiler dependencies.

- **Built-in CPU specs (`CpuArchSpec`):** `x86_64_baseline`, `x86_64_v2`,
  `x86_64_avx2`, `x86_64_avx512`, `x86_64_avx512_bf16`, `x86_64_amx`,
  `aarch64_neon`, `aarch64_neon_fp16`, `aarch64_sve`, `aarch64_apple_m`, and
  `riscv64_rvv`.
- **Built-in WebAssembly specs (`WasmArchSpec`):** `wasm32_mvp`,
  `wasm32_simd128`, and `wasm32_relaxed_simd`.
- **Detection, resolution & extension:** Call `detect_cpu_arch()` for safe
  host CPU classification (reads `/proc/cpuinfo` / Darwin `sysctl` and never
  raises), `resolve_hardware_arch(name)` for uniform lookup across backends
  (`"native"`, `"cpu:avx512"`, `"wasm:simd128"`, `"cuda:sm_90a"`, or aliases),
  and `register_cpu_arch` / `register_wasm_arch` / `register_hardware_arch`
  (or `temporary_*` context managers) to add custom ISAs or SKUs without editing
  backend internals.

```python
from loopty.backends.hw_arch import (
    CpuArchSpec,
    HardwareSpec,
    WasmArchSpec,
    detect_cpu_arch,
    resolve_hardware_arch,
    temporary_cpu_arch,
)

host = detect_cpu_arch()
assert isinstance(host, HardwareSpec) and host.backend == "cpu"

avx2 = resolve_hardware_arch("cpu:avx2")
assert avx2.supports("fma") and "-mavx2" in avx2.compiler_flags("gcc")

wasm = resolve_hardware_arch("wasm:simd128")
assert isinstance(wasm, WasmArchSpec) and "-msimd128" in wasm.compiler_flags("clang")

cuda_spec = resolve_hardware_arch("cuda:sm_90a")
assert cuda_spec.backend == "cuda" and cuda_spec.supports("wgmma")

# Register a custom CPU ISA extension declaratively
custom_cpu = CpuArchSpec(
    arch="x86_64_avx10",
    family="x86_64",
    vector_width_bytes=64,
    capabilities=frozenset({"avx2", "fma", "avx512f", "avx10_1"}),
    gcc_flags=("-mavx10.1-512",),
)
with temporary_cpu_arch(custom_cpu):
    assert resolve_hardware_arch("x86_64_avx10").supports("avx10_1")
```

## Unified single-toggle diagnostics (`loopty.diagnostics`)

Flip one toggle—via compile kwarg, context manager, or environment variable—to
configure compiler debug symbols, GCC/Clang vectorization remarks, kept `.c`
source files, ASan/UBSan instrumentation, provenance metadata, and per-call
latency telemetry (`min` / `median` / `p95`) uniformly across `Schedule.compile`,
`Schedule.compile_c`, and `StageBundle.compile`:

| Toggle / Env Var | Effect | Overhead |
| --- | --- | --- |
| `diagnostics="off"` *(default)* | Release build: zero added flags, zero source-keep I/O, zero call timing | Zero |
| `diagnostics="perf"` / `LOOPTY_TELEMETRY=1` | Keeps `-O3`, adds line tables (`-g1` / `-gline-tables-only`) + vectorization remarks, records per-call latency | Compile remarks + `perf_counter` per call |
| `diagnostics="debug"` / `LOOPTY_DEBUG=1` | Emits `-g -Og` symbols and preserves generated `.c` source on disk (`source_path`) | Debug optimization level |
| `diagnostics="full"` (`LOOPTY_TELEMETRY=1` + `LOOPTY_DEBUG=1`) | `-g` + `-O3` + vectorization remarks + kept `.c` source + per-call latency | Remarks + kept source + timing |
| `LOOPTY_SANITIZE=1` / `enable(..., sanitize=True)` | Adds `-fsanitize=address,undefined -fno-sanitize-recover=undefined`; fail-closed preload check if `libasan` is absent | Sanitizer runtime |

Precedence is strictly **explicit `diagnostics=` kwarg > `with loopty.diagnostics.enable(...)` > `LOOPTY_DIAGNOSTICS` / `LOOPTY_TELEMETRY` / `LOOPTY_DEBUG` / `LOOPTY_SANITIZE`**.
Diagnostic builds are isolated in the disk cache from release builds so enabling
`"debug"` or `"perf"` never contaminates release `.so` artifacts.

```python
import json
import numpy as np
import loopty.diagnostics
from loopty import Arr, Fin, Real, Schedule, dims, kernel

(n,) = dims("n")

@kernel
def saxpy_diag(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        y[i] = 2.0 * x[i] + 1.0

fn = Schedule(saxpy_diag, target="c").compile_c(diagnostics="perf")
x = np.ones(64, dtype=np.float64)
y = np.zeros_like(x)
fn(x, y)
print(fn.diagnostics.summary())
payload = json.loads(fn.diagnostics.to_json())
assert payload["mode"] == "perf" and payload["telemetry"]["calls"] == 1

with loopty.diagnostics.enable("debug"):
    dbg = Schedule(saxpy_diag, target="c").compile_c()
    assert dbg.diagnostics.mode == "debug"
    assert dbg.diagnostics.source_path is not None and dbg.diagnostics.source_path.is_file()
```

## Known faults of compilers and drivers

loopty tries each compiler before the first build with it, and avoids the faults it knows.
`loopty doctor` shows the result, and `sched.cross_check()` compares one kernel on every
compiler and device here: [when a compiler is wrong](compiler-faults.md).

## Keep rounding separate from instruction selection

With `contract=False` the multiply rounds before the add. With
`contract=True` a compiler can use one fused instruction and round once.
The answers can differ when large values nearly cancel. The default
`with_host_isa()` follows the output types for compatibility. Exact outputs
prohibit contraction. Disabling contraction alone cannot guarantee identical
results across math libraries or reduction orders.

## See how many digits rounding costs

`check_rounding` runs the compiled kernel, then the same formulas in 40-digit arithmetic, and reports the entry where the two are furthest apart. It needs mpmath: `pip install 'loopty[precision]'`.

```python
from __future__ import annotations
import numpy as np
from loopty import Arr, Fin, Real, dims, kernel
from loopty.perf.tools import check_rounding

n, = dims("n")

@kernel
def shifted(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in x.dom:
        y[i] = (x[i] + 1.0) - 1.0

report = check_rounding(shifted, dict(x=np.array([0.5, 1e-9]), y=np.zeros(2)))
print(report)                  # shifted: 8.3e-08 relative, in y[1]
print(float(report.worst))
print(report.errors["y"])      # the relative error of every entry
```

Pass a schedule to check the code it compiles to. The input arrays are taken as exact, and a number in the source such as `0.1` is read as it is written. Python computes a constant such as `1 / 3` before Loopty sees it, so it is read as the 16-digit number Python made. The report covers rounding only: a series cut off too early gives the same answer in both runs.

High precision runs in Python, so choose small sizes. Three thousand statement instances took about a second on an older server. The kernel itself still refuses extended-precision arrays.

## Check once, start fast in every later process

Tracing a kernel and proving its schedule can take seconds, which a script
that computes one small table pays each time it runs. `Kernel.compile_c`
keeps the result on disk. Give it the schedule as a function:

```python
fast = scale.compile_c(lambda s: s.simd(scale.j))
fast(**args)
print(fast.startup)
```

The first process checks and compiles. A later process that asks for the same
kernel and the same schedule loads the compiled kernel, and neither traces nor
checks again. `fast.startup` says which of the two happened, and why. Warnings of
the check are shown by the process that checks.

The kernel is checked again whenever something it was made from changes:

- its source, or a function it calls, in this module or another;
- a constant, an array or a type it reads, by value;
- the function that makes the schedule, with the lambdas inside it;
- the build options, a `LOOPTY_*` setting, the compiler or the processor;
- the version of loopty, of islpy, or of another package the check runs.

Some things cannot be read for their content: a module passed around as a
whole, an instance of your own class, a value from the environment or from a
file. A kernel or a schedule that uses one is checked in every process, and
`fast.startup` names it. Usually the fix is to put the number the kernel needs
in a plain variable. A damaged file in the cache counts as no file.

`loopty cache stats` shows what is kept and `loopty cache clear` removes it.
The files are in `$XDG_CACHE_HOME/loopty`, or where `LOOPTY_CACHE_DIR` says.

## `Fin.loop(w)` vs `Fin[w]` on concrete integer bounds

In `@kernel` bodies, iterating `for lane in Fin[16]:` with a concrete Python
`int` unrolls the loop body 16 times at trace time (emitting a
`PerformanceWarning` when the unroll inflates the IR). Use **`Fin.loop(w)`**
for concrete-integer loops so Loopty keeps a single compact, vectorizable IR
loop; reserve `Fin[n]` for symbolic `Dim` bounds and array annotations, and
`Fin.unrolled(w)` only for tiny counts where the body needs the loop index as a
Python `int`:

```python
import numpy as np
from loopty import Arr, Fin, Real, Schedule, dims, kernel

(n,) = dims("n")


@kernel
def scale_lanes(x: Arr[Fin[n], Fin[8], Real], y: Arr[Fin[n], Fin[8], Real]):
    for i in Fin[n]:
        for lane in Fin.loop(8):  # compact IR loop, not 8x trace unroll
            y[i, lane] = 2.0 * x[i, lane]


fn = Schedule(scale_lanes, target="c").compile_c()
x = np.ones((16, 8), dtype=np.float64)
y = np.zeros_like(x)
fn(x, y)
assert np.all(y == 2.0)
```

## Subnormal stalls (`Schedule.with_ftz`) & OpenMP thread control

- **Scoped FTZ+DAZ (`Schedule.with_ftz("on" | "auto")`)**: Decaying iterative
  solvers or exponentials can hit IEEE-754 subnormals, causing 10–100x x86
  microcode assists. `Schedule(k, target="c").with_ftz("on")` (or `"auto"`)
  enables MXCSR flush-to-zero and denormals-are-zero strictly for the duration
  of the kernel call, restores MXCSR on exit, and records the `"fp_relaxed"`
  evidence label.
- **Scoped OpenMP thread count (`loopty.runtime.set_num_threads`)**: Control
  OpenMP concurrency without oversubscribing BLAS libraries by wrapping calls
  in `with loopty.runtime.set_num_threads(n):` (or `loopty.runtime.num_threads(n)`),
  and pin `OPENBLAS_NUM_THREADS=1` / `MKL_NUM_THREADS=1` when calling BLAS from
  parallel regions:

```python
import numpy as np
import loopty.runtime
from loopty import Arr, Fin, Real, Schedule, dims, kernel

(n,) = dims("n")


@kernel
def damp(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        y[i] = 0.5 * x[i]


fn = Schedule(damp, target="c").with_ftz("auto").compile_c()
x = np.ones(64, dtype=np.float64)
y = np.zeros_like(x)
with loopty.runtime.set_num_threads(2):
    fn(x, y)
np.testing.assert_allclose(y, 0.5)
```

## Compile many kernels in one build (`StageBundle` & `compile_c_bundle`)

For multi-stage pipelines compiled in a single `cc` invocation into one cached
`.so` (with shared arena workspaces, `PrecisionBudget` propagation, and
cancellation linting), prefer [`StageBundle`](aot.md#single-cc-multi-stage-c99-compilation-stagebundle-looptystage).
For compiling independent Loopy-backend schedules with per-kernel compiler
flags in one link step, `compile_c_bundle` takes schedules and gives back a
handle for each, by the name of its kernel:

```python
from loopty import compile_c_bundle, reduce_sum

@kernel
def total(y: Arr[Fin[n], Fin[r], Real], sums: Arr[Fin[n], Real]):
    for i in sums.dom:
        sums[i] = reduce_sum(y[i, j] for j in y.dom[i])

fast = compile_c_bundle([Schedule(scale), Schedule(total)])
fast["scale"](**args)
fast["total"](y=args["y"], sums=np.empty(8))
```

Name them yourself with a dictionary, `compile_c_bundle({"wide": s, "plain":
Schedule(scale)})`. You need this for two schedules of one kernel.

A handle is what `compile_c()` returns, with the same code, flags and checks. Each
kernel is compiled as its own file with its own flags, several at a time, and one
library is linked from all of them. So `-ffast-math` or `-march=native` of one kernel
does not reach another. The library is kept on disk. If you change one kernel,
all of them are compiled again.

What this saves is waiting for the compiler. The checks still run one after another,
and in every process. If a kernel does not compile, the error names it and gives the
compiler's message, and nothing is kept.

## Bind the buffers once

For many small calls, Python argument processing can cost more than the
arithmetic. `prepare` checks the arguments **and runs the first call**.
Then refill data in place and reuse the zero-argument callable.

```python
run = s.compiled()
step = run.prepare(**args)
for value in (2., 3., 4.):
    args["x"].fill(value)
    step()
    np.testing.assert_array_equal(
        args["y"], args["weight"][:, None] * args["x"] + 1
    )
```

Keep the same arrays, shapes, strides and dtypes. Index arrays, counts
and offsets used for validation must keep their values. Rebinding the
dictionary to another array leaves the prepared call using the old buffer.
Prepare again when bindings change. Use an ordinary checked call when safety
depends on changing data. See [device calls](device-runs.md) for GPU arrays.

A `compile_c` kernel has the same in `bind`, which does not run the kernel:
`step = fast.bind(x=x, y=y)`. It keeps the addresses of the arrays, so each has to
be of the type the kernel reads and contiguous. An array that a plain call would
convert, such as an `int64` one for a `float64` argument, is refused by name.

## Measure one cost at a time

The [host suite](../benchmarks/README.md#host-workloads-and-call-overhead)
compares two paths through the same compiled kernel. Use `args19` and
`args50` to vary argument count while keeping the vector length fixed.
The work inside the kernel also grows with the number of inputs. Compare
the two call paths **within each case** to isolate the effect of binding.
For a long sequence of unrolled statements, use `cold_schedule` to separate
schedule construction from compilation and first execution.

| Question | Evidence |
| --- | --- |
| Did the schedule preserve dependencies? | [Schedule inspector](inspect.md) |
| Did a compiler try to vectorize this loop? | Compiler remarks for this build |
| Did the measured result match the reference? | Maximum absolute error and tolerances |
| Is one call path faster here? | Warm samples, repeated with another seed |
| Will a GPU block fit? | [Resource limits and device attributes](resources.md) |

## The cost of checking a pointer

Each prepared call checks that its arrays still have the expected shape,
strides, dtype, write permission and address. A buffer can move even if it
later returns to the same shape. For writable C-contiguous arrays the guard
can briefly borrow a single byte through the buffer protocol to read the
address. Other arrays keep the NumPy address lookup.

| Arguments including output | NumPy lookup (A) | Buffer lookup (B) |
| ---: | ---: | ---: |
| 19 | 41.87 µs | 23.89 µs |
| 50 | 107.12 µs | 60.58 µs |

These are full warm prepared calls on one CPU. Each input contains 64
doubles. Both versions produced identical C source per case and matched
NumPy exactly. The check still scales with argument count.

Repeat on [the baseline](https://github.com/xywei/loopty/tree/6c2c184)
and this change with Python 3.13, NumPy 2.5.5 and Loopy 2025.2.

```bash
python -m benchmarks.host_suite --native --n 64 --seed 91 \
    --cases args19 args50 --rounds 13 --batch-size 30
```

Run in order ABBA for seed 91 and BAAB for seed 92. Each cell is the
median of the four [process medians](device-runs/prepared.csv) for one
guard. The measurements exclude compilation and preparation.

## OpenMP runtime schedules & cost-balanced chunking

Ragged and variable-cost workloads (CSR rows with skewed degrees, adaptive tree
leaves, variable-length sequences) suffer severe thread imbalance under static
OpenMP partitioning. Loopty provides two complementary, soundness-checked tools:

1. **Checked OpenMP runtime schedules (`schedule="static" | "dynamic" | "guided"`,
   `chunk_size`):** Pass `schedule=` and optional `chunk_size=` directly to
   `Schedule.parallel(...)` / `Schedule.parallelize(...)` (for polyhedral
   `@kernel`s, keeping full ISL loop-carried dependence checks) or to
   `LIRSchedule.parallelize_disjoint(...)` / `schedule_dynamic(...)` (for
   non-polyhedral `@kernel(non_polyhedral=True)` loops, keeping structural
   disjointness / contract verification):

```python
import numpy as np
from loopty import Arr, Fin, Real, Schedule, dims, kernel

(n,) = dims("n")

@kernel
def scale(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        y[i] = 2.0 * x[i] + 1.0

fn = (
    Schedule(scale, target="c")
    .parallel(scale.i, schedule="guided", chunk_size=16)
    .compile("c")
)
```

2. **Compiled cost-balanced partitioning (`loopty.pipeline.cost_partition`,
   also re-exported from `loopty.pipeline` and `loopty.stdlib.sort_csr`):**
   `partition_by_cost(costs, n_chunks=...)` (or `max_cost_per_chunk=...`) uses
   compiled Loopty prefix-sum and binary-search kernels (`cost_prefix_sum`,
   `cost_search_boundaries`, `cost_greedy_boundaries`) with zero per-item Python
   loops to partition `[0, N)` into verified disjoint `[start, end)` chunks
   (`CostPartition` carrying a `lanky.ledger.Fact` proof of exact disjoint cover
   and cost conservation). Use `part.offsets_array()` to drive a single compiled
   OpenMP chunk loop with static scheduling and near-`1.0` load balance, or use
   `run_cost_balanced(fn, costs, n_chunks=..., workers=...)` for multi-threaded
   execution of GIL-releasing Loopty C99 kernels:

```python
import numpy as np
from loopty.pipeline.cost_partition import partition_by_cost, run_cost_balanced

row_costs = np.array([2048, 2048, 4, 4, 4, 4, 2048, 2048], dtype=np.int64)
part = partition_by_cost(row_costs, n_chunks=4)
assert part.imbalance_ratio < 1.05
offsets = part.offsets_array()  # contiguous int64 [0, end_0, ..., N]

run = run_cost_balanced(lambda s, e: int(row_costs[s:e].sum()), row_costs, n_chunks=4, workers=4)
assert sum(run.results) == int(row_costs.sum())
```

## Local arrays and stack-size protection

Prefer `work = local(Fin[m], Fin[n + D + 2], Real)` for kernel-local arrays.
Top-level `local(...)`, `Arr.zeros(...)`, and body-level `name: Arr[...]`
arrays are promoted off the C stack into reusable host scratch buffers.
Loop-scoped `local(...)` and `scratch(...)` arrays that exceed
`LOOPTY_MAX_STACK_BYTES` (default 256 KiB)—individually or cumulatively—are
automatically promoted to heap storage on sequential loops, or emit
`StackLimitWarning` when thread-private to an OpenMP-parallel loop.

For zero-error `ruff`, `basedpyright`, and `mypy` checking of kernel files,
combine `local(...)` with `typing.Annotated[Arr, Fin[n], Fin[2], Real]` and
`dims(...)` (see [Local arrays & static typing](typing.md)).
