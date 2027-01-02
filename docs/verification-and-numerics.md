# Soundness, precision budgets & numerical lint

Loopty pairs polyhedral and Lean verification with call-time bounds gates,
cross-stage precision-budget propagation, compile-time cancellation linting,
and multi-backend differential testing. Every guarantee carries an explicit
evidence label so proved facts, checked invariants, and tested results are
never conflated.

## 1. Soundness-by-Construction (`CheckedCallGate` & `lanky >= 0.18`)

- **Unified `CheckedCallGate` (`loopty.backends._checked_call_gate`)**:
  Loopy C, LIR C, `StageBundle`, and `AOTLibrary` handles all route through
  one pre-call soundness gate. Before native code executes, it verifies array
  shapes, dtypes, writability, aliasing, `.assume(...)` size conditions, typed
  index-array bounds (`Fin[m]`, `Distinct[Fin[m]]`), and any undecided indirect
  or guarded subscript bounds. Parameter assumptions and symbolic launch/shape
  expressions are lowered once at build time via `loopty.backends.isl_codegen`
  (`compile_isl_set_predicate` -> Python bytecode + `.to_c_expr()` C99),
  eliminating runtime `islpy` calls even on unseen dynamic sizes.
- **Vectorized multi-D & ragged `RuntimeBoundsChecker`**:
  When an `in-bounds` fact depends on runtime index arrays (for example
  `x[col[r, j]]` or multi-dimensional / ragged indirect accesses),
  `RuntimeBoundsChecker` runs a vectorized NumPy pre-check (and emits
  freestanding C99 `<name>_loopty_bounds_check(...)` entry checks for AOT
  builds) rather than skipping validation or checking element-by-element in
  Python.
- **Absorbing-`REFUTED` proof lattice (`lanky >= 0.18.0`)**:
  `lanky.proof_ir.lattice` makes `REFUTED` absorbing. A refuted obligation can
  never be upgraded by a downstream pass, silently ignored by `compile_c()`,
  or masked by a waiver (`waive(...)`).
- **Compiler-generated SHA-256 `LeanProofWitness` tokens**:
  For non-affine `LIRSchedule.parallelize_disjoint(...)` contracts,
  `DisjointWriteContract.from_lean_witness(...)` accepts only sealed,
  compiler-generated `LeanProofWitness` capability tokens bound to the SHA-256
  digest of the compiler's own disjoint-write obligation — arbitrary
  user-authored disjointness goals are rejected. See
  [LIR & Loopy outlining](lir-and-loopy-outlining.md) and
  [Lean checks](lean-checks.md).
- **Semantic `RankInvarianceObligation` for MPI**:
  `distribute_mpi` verifies reduction-operator homomorphism and shift/rank
  invariance semantically via `lanky`'s `RankInvarianceObligation`, rejecting
  non-homomorphic floor/mod or chained reductions before code generation.

## 2. Cross-stage `PrecisionBudget` propagation

This budget is for a whole bundle. A single kernel can state its own tolerance, and what is
right at a tie: [Say how close is close enough](tolerance.md).

A pipeline whose downstream stage runs in `fp32` or `fp64` can still violate
its accuracy target if an upstream buffer was quantized to `fp16` (`u_16 = 2^-11`)
or amplified by a large condition number. `PrecisionBudget` and
`propagate_precision_budget` track each array's effective rounding floor across
every stage boundary in a `StageBundle` or `Schedule` chain, and fail closed
with `PrecisionBudgetError` when the propagated floor exceeds `target_tol`.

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
    propagate_precision_budget,
    reduce_sum,
)

m, n = dims("m n")


@kernel
def unpack(leaf_density: Arr[Fin[n], Real], tmp: Arr[Fin[n], Real]):
    for i in Fin[n]:
        tmp[i] = leaf_density[i] * 1.0


@kernel
def evaluate(
    mat: Arr[Fin[m], Fin[n], Real],
    tmp: Arr[Fin[n], Real],
    potential: Arr[Fin[m], Real],
):
    for i in Fin[m]:
        potential[i] = reduce_sum(mat[i, j] * tmp[j] for j in Fin[n])


s_unpack = Schedule(unpack).precision(
    {"leaf_density": "fp16", "tmp": "fp32"}, strict=False
)
s_eval = Schedule(evaluate).precision("fp32", strict=False)

bundle = StageBundle(
    {"unpack": s_unpack, "eval": s_eval},
    name="precision_budget_demo",
    target_tol=1e-5,
)

# Inspect without raising (strict=False), or let bundle.compile() raise PrecisionBudgetError:
report = propagate_precision_budget(bundle, target_tol=1e-5, strict=False)
assert not report.passed
assert report.array_floors["potential"].origin_array == "leaf_density"
assert report.array_floors["potential"].origin_fmt == "fp16"

try:
    bundle.compile()
except PrecisionBudgetError as err:
    print(err.array_name, err.target_tol)
```

Key capabilities:

- **Explicit stage flows & condition amplification**: Pass
  `StageBundle(...).with_precision_budget(target_tol=..., input_formats=..., flows=[("stage_a.dst", "stage_b.x_in")], cond_factors=..., certs=...)`
  to propagate rounding floors across renamed buffers and wire in
  `lanky.proof_ir.ErrorBudgetCert` truncation bounds or
  `lanky.diagnose.CondBoundCert` condition estimates.
- **Preserved on `.so` disk-cache hits**: `CompiledStageBundle.precision_report`,
  `.precision_floor`, and `.stage_precision_report(name)` are always populated,
  including when the shared library is loaded from disk cache.

## 3. Compile-time catastrophic-cancellation lint (`lint_numerics`)

`loopty.lint_numerics(...)`, `Schedule.check_cancellation()`, and
`StageBundle.lint_numerics()` (or opt-in `StageBundle(..., check_cancellation=True)`)
inspect both Term IR and LIR expressions for classic catastrophic-cancellation
patterns before compilation:

| Rule | Pattern flagged | Suggested stable form |
| --- | --- | --- |
| `expanded_squared_distance` | `\|u\|^2 - 2*(u·y) + \|y\|^2` (1D/ND, temp-split, or `reduce_sum`) | `reduce_sum((u - y) ** 2)` |
| `one_minus_cos` | `1 - cos(x)` | `2 * sin(x / 2) ** 2` |
| `exp_minus_one` | `exp(x) - 1` | `expm1(x)` |
| `log_one_plus` | `log(1 + x)` | `log1p(x)` |
| `sqrt_difference` / `sqrt_rationalize` | `sqrt(a) - sqrt(b)` / `sqrt(x + h) - sqrt(x)` | Rationalized quotient |
| `cosh_minus_one` | `cosh(x) - 1` | `2 * sinh(x / 2) ** 2` |
| `log_add_exp` / `softplus` | `log(exp(a) + exp(b))`, `log(1 + exp(x))` | Max-shifted log-sum-exp / `log1p(exp(-abs(x))) + max(x, 0)` |
| `naive_quadratic` | `(-b ± sqrt(b**2 - 4*a*c)) / (2*a)` | Citardauq / sign-stabilized root |

```python
from loopty import Arr, Fin, Real, Schedule, dims, kernel, lint_numerics
from loopty.math import cos, exp

(n,) = dims("n")


@kernel
def fragile(
    x: Arr[Fin[n], Real],
    a: Arr[Fin[n], Real],
    b: Arr[Fin[n], Real],
):
    for i in Fin[n]:
        a[i] = 1.0 - cos(x[i])
        b[i] = exp(x[i]) - 1.0


report = Schedule(fragile).check_cancellation()
assert not report.passed
rules = {f.rule for f in report.findings}
assert {"one_minus_cos", "exp_minus_one"} <= rules

# Or lint a @kernel, Schedule, LIRKernel, or StageBundle directly:
direct = lint_numerics(fragile)
for finding in direct.findings:
    print(finding.rule, "->", finding.suggestion)
```

Pass `strict=True` (or `verify_numerics(...)`) to raise `NumericLintError` on
any finding.

## 4. Multi-backend differential & sanitizer oracle (`loopty.testing`)

For testing kernels across every lowering path and catching undefined behavior
or uninitialized writes in emitted C99, `loopty.testing` provides:

- **`check_backends_agree(kernel_or_sched, inputs, *, backends=..., sentinel_outputs=True, ubsan=False, rtol=..., atol=...)`**:
  Verifies semantic agreement across Python/NumPy, `ir.interpret`, Loopy C
  (`compile()`), LIR C (`compile(backend="lir")`), `optimize_lir().compile()`,
  and `aot_native`. By default `sentinel_outputs=True` fills all-zero output
  buffers with deterministic non-zero canary values to catch uninitialized
  reads, clobbered `+=` accumulations, or untouched-element corruption. Passing
  `ubsan=True` runs emitted C99 under `-fsanitize=undefined,address
  -fno-sanitize-recover=undefined` with exact-byte heap allocations.
- **`check_mpi_sentinel_agreement(...)`**: Compares serial vs multi-rank
  `distribute_mpi` loopback starting from identical non-zero sentinel output
  buffers.

## 5. Unified single-toggle diagnostics & provenance (`loopty.diagnostics`)

`loopty.diagnostics` unifies build diagnostics, compiler vectorization/`ptxas`
feedback, provenance metadata (`evidence_tier`, `precision_floor`,
`numeric_lint_count`), kept generated `.c` sources, ASan/UBSan flags, and
per-call latency telemetry (`min` / `median` / `p95`) behind one toggle:

- **Explicit kwarg:** `Schedule.compile(..., diagnostics="perf"|"debug"|"full")`,
  `Schedule.compile_c(diagnostics=...)`, or `StageBundle.compile(diagnostics=...)`.
- **Scoped context manager:** `with loopty.diagnostics.enable("perf" | "debug" | "full", sanitize=False): ...`.
- **Environment variables:** `LOOPTY_DIAGNOSTICS=off|perf|debug|full`,
  `LOOPTY_TELEMETRY=1`, `LOOPTY_DEBUG=1`, `LOOPTY_SANITIZE=1`.
- **Precedence & hygiene:** Explicit kwarg > context manager > env var.
  `"off"` (the default) adds zero compiler flags, zero source-keeping I/O, and
  zero call-timing overhead; diagnostic builds are cache-key isolated from
  release builds, and `LOOPTY_SANITIZE=1` checks `libasan` preload safety
  before `dlopen` (`ensure_sanitizer_loadable`).
- **Inspecting handles:** Every compiled handle exposes
  `handle.diagnostics.summary()` (concise human-readable report) and
  `handle.diagnostics.to_json()` (structured JSON for CI/telemetry pipelines).

```python
import json
import numpy as np
import loopty.diagnostics
from loopty import Arr, Fin, Real, Schedule, dims, kernel

(n,) = dims("n")

@kernel
def scale_checked(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        y[i] = 3.0 * x[i]

with loopty.diagnostics.enable("full"):
    fn = Schedule(scale_checked, target="c").compile_c()
    x = np.ones(32, dtype=np.float64)
    y = np.zeros_like(x)
    fn(x, y)

report_text = fn.diagnostics.summary()
report_data = json.loads(fn.diagnostics.to_json())
assert report_data["mode"] == "full"
assert report_data["telemetry"]["calls"] == 1
assert report_data["source_path"] is not None
```

## What a call has to keep

A fact about a kernel holds for the calls that keep the kernel's conditions: what you
`require` or `assume` of the sizes, the range of an index array, and written arrays that
share no storage with another one. `assumptions_of` lists them and says who checks each.

```python
import numpy as np
from loopty import Arr, Fin, Real, Schedule, assumptions_of, dims, kernel

n, m = dims("n m")


@kernel
def gather(idx: Arr[Fin[n], Fin[m]], x: Arr[Fin[m], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        y[i] = x[idx[i]]


s = Schedule(gather, target="opencl").assume(gather.m >= 8)
needs = assumptions_of(s)
print(needs)
```

```text
gather, called from Python:
  checked   m >= 8  (isl: the check lets nothing else through)
  checked   every idx[...] is in 0 <= v < m  (tested)
  checked   y shares no storage with another argument  (tested)
```

| Word | Meaning |
| --- | --- |
| `checked` | Each call is refused if it breaks this. The message gives the condition and the value. |
| `proved` | It holds for every call. In a pipeline isl often proves the condition of a stage from the sizes of the pipeline. |
| `promised` | Nobody checks it. It is up to you. |

The note in brackets says why the check is enough. For a condition on sizes isl compares
the check with the condition. A check that lets too much through is an error. Checks of
values and storage are tested with calls that break them.

What is checked depends on how you call the kernel:

| `assumptions_of(s, entry=...)` | Sizes | Index values | Shared storage |
| --- | --- | --- | --- |
| `"python"`: `compile_c()`, `compile_wasm()`, a loaded library | checked | checked | checked |
| `"c"`: `<name>__loopty_entry_check` of a library, and its `<name>_loopty_bounds_check` if it has one | checked | checked | checked |
| `"cuda"`: the driver of a pipeline | checked | promised | promised |
| `"js"`: the `.mjs` module beside a `.wasm` file | promised | promised | arrays are copied in |

`compile_c()` of one kernel checks an index array the first time you pass it. If you
change its values later, build with `checking_once=False` to check every call.

In a pipeline an array that one stage writes and another uses as an index is `promised`,
and so are ragged rows. So is a stage that gets one array twice and writes it. The ranges that you give to `precision(bounds=...)` or
`@kernel(bounds=...)` are always `promised`.

`needs.check(...)` runs these checks on one call, for arrays in host memory. Use it
before code that checks nothing itself. It also checks the ranges of `bounds=`. It does
not check facts that you waived, and in a pipeline it reads only the arrays of the call,
not those that a stage writes.

```python
idx = np.array([7, 8], dtype=np.int32)
try:
    needs.check(idx=idx, x=np.arange(8.0), y=np.zeros(2))
except ValueError as refused:
    print(refused)  # names idx and the value 8
```

If you proved the conditions yourself, leave the checks out with
`compile_c(check_contract=False)` or `compile_wasm(check_contract=False)`. A call that
breaks one can then read or write outside your arrays. The list still says `checked`,
because it describes the calls with checks.

See also [The verdict of a build](verdict.md),
[Can your claim fail?](teeth.md), [Lean checks](lean-checks.md), [The Lean checker](lean-meaning.md),
[Transform contracts](contracts.md), [CPU builds & SIMD](host.md), and
[AOT libraries & peer backends](aot.md).
