---
name: loopty-contributor
description: >-
  Turn downstream Loopty friction into high-signal upstream bug reports,
  minimal reproducers, or checked Loopty PRs via the reflect -> isolate ->
  decide -> implement -> verify -> PR loop. Use whenever a user or coding agent
  using Loopty hits engineering-imposed kernel-boundary splintering or cloning,
  an unexpected NonPolyhedralError or ISL refusal (IllegalCast, FusionError,
  IllegalStreaming, StaleRegionError, PrecisionBudgetError), a performance
  cliff or high Python call/launch overhead, a backend codegen/bounds/readback/
  soundness bug, an awkward workaround or private import (loopty._*), or a
  repeated pattern forcing raw C/ctypes glue (AOTExternalCModule / ctypes /
  ThreadPoolExecutor).
---

# Loopty Contributor Playbook

Turn downstream friction into permanent compiler improvements instead of local workarounds. Follow the **reflect -> isolate -> decide -> implement -> verify -> PR** loop below, and use [checklist.md](./checklist.md) for copy-paste PR / `gh issue create` templates and pre-merge gates.

## When to Trigger

Activate this skill immediately when using Loopty in a downstream codebase and you hit any of:

- **Engineering-imposed kernel-boundary splintering**: Loopty forces you to split 1 natural mathematical operation into tiny `<= 20 LOC` `zero`/`copy`/`pack`/`unpack`/`scale` splinter kernels, duplicate a kernel for `_cpu`/`_gpu`/`_tiled`/`_tail`/`_batch`/`_even`/`_odd`/`_fp16`/`_box_scale`, drop to `ctypes.CDLL` / `ThreadPoolExecutor` (instead of `@loopty.foreign` + `LIRSchedule`), or bail into `AOTExternalCModule` for a domain-agnostic pattern (e.g., `Const[...]` specialization, automatic `tile(tail=...)`, `batch`/`vmap`, epilogue/view fusion, `local_scratch`, short-circuit `if`, `Real|Complex` LIR). **Do not normalize this clutter downstream — treat it as a Loopty DevEx defect.**
- **Unexpected refusal**: `NonPolyhedralError`, `IllegalCast`, `FusionError`, `IllegalStreaming`, `StaleRegionError`, `PrecisionBudgetError`, or an unexplained `UndecidedFact` on valid math.
- **Soundness or codegen bug**: wrong numerical results vs. native NumPy, out-of-bounds access, aliasing/lifetime leak, C99/GPU/Wasm compile failure, or `verify_readback="strict"` mismatch.
- **Performance cliff**: high per-call Python/dispatch overhead, missed vectorization/tiling/fusion, cold-compile explosion from micro-kernel fragmentation, or unexpected register spills.
- **Workaround smell**: importing private internals (`loopty._*`), hand-tiling inside `@kernel`, copy-pasting kernels, or repeatedly dropping down to raw C (`AOTExternalCModule` / `ctypes`) for a general pattern.

---

## Step 1 — Friction Triage & "Does This Belong in Loopty?" Decision Gate

Before editing code or filing an issue, verify the gap is not already covered by an existing Loopty feature (`loopty skill`, `Schedule` presets, `.bind()` / `.replace()` for hot calls, `LIRSchedule` region passes, `@loopty.foreign` / `LIRForeignCall` for external C/Fortran libraries, or `loopty.derive`). Then classify the friction strictly:

| Friction Category | Examples | Decision | Action |
| --- | --- | --- | --- |
| **Engineering-imposed kernel-boundary splintering** | Forced to split 1 mathematical operator into `<= 20 LOC` `pack`/`zero`/`copy`/`scale` splinter kernels, clone `_cpu`/`_gpu`/`_tiled`/`_tail`/`_batch`/`_even`/`_odd`/`_fp16`/`_box_scale` variants, drop to `ctypes.CDLL` / `ThreadPoolExecutor`, or bail into `AOTExternalCModule` for a domain-agnostic pattern (`Const[...]` specialization, `tile(tail=...)`, `batch`/`vmap`, epilogue/view fusion, `local_scratch`, short-circuit `if`, `Real\|Complex` LIR) | **Top-priority Loopty DevEx defect** | **Do not normalize the clutter downstream.** Extract a `< 40`-line minimal reproducer and file or contribute the missing upstream primitive so the natural boundary stays intact. |
| **Soundness, codegen, bounds, or readback bug** | Wrong compiled output vs. NumPy, missed alias/bounds check, `LIRTarget`, `LIRForeignCall`, or `CallPlan` crash, false `read_back` rejection | **Always fix upstream in Loopty first** | Never work around downstream, never swallow `IllegalCast`/`UndecidedFact`, never disable `verify_readback`. |
| **Missing general compiler primitive** | Reusable loop/LIR transform, tag, intrinsic, `LIRSchedule` pass, generic `Real`/`Complex` lowering, `@loopty.foreign`/`CallPlan`/`loopty.aot` capability | **Belongs in Loopty** (if domain-agnostic & clean) | Implement as a checked primitive over `@kernel` / `Schedule` / `loopty.aot` with explicit obligations (`0 refuted`). |
| **Domain-specific algorithm or physics** | Application PDE/FMM/BIE/ML model logic, custom pointer trees, problem-specific heuristics | **Stays downstream** | Keep Loopty small and sharp. Extract *only* the domain-agnostic compiler primitive if one is genuinely missing. |
| **Symbolic math, rewrite, or proof-obligation gap** | Algebraic/cancellation identity, E-graph rule, interval/float-format/conditioning enclosure, error-budget certificate, Lean 4 proof | **Escalate to `lanky`** (`xywei/lanky`) | Facts and mathematical proofs belong in `lanky`; loop transforms and lowering belong in `loopty`. (`lanky` never imports `loopty`.) |

**Hard stop rule:** Do not add domain physics, unverified C-string templates, or heuristic band-aids to Loopty — and do not accept splintered micro-kernels or target-cloned copies downstream when a domain-agnostic compiler primitive is missing. If an invariant resists, pause and open a crisp issue/RFC instead of bypassing the checker.

**Anti-creep & compile-time-first rule:** Never fix a compiler bug by adding runtime value-guessing sentinels (e.g., bit-flipped buffers that collide with valid values like `-1`), per-call Python/ISL/NumPy re-evaluators, or ad-hoc per-case `if`-chains. Push checks to **compile-time ISL/IR/C99 codegen** (`isl_codegen`, compiled C99 bounds/entry checks, exact IR written slices, single `np.result_type` promotion table). If a checking/patching layer grows past ~1,200 LOC or takes 3+ consecutive fixes for the same mechanism, stop patching and redesign it cleanly at the compiler layer.

---

## Step 2 — Minimal Reproducer Extraction

Strip **every** downstream dependency, private repo name, data file, and domain identifier down to a `< 40`-line self-contained script using only `loopty` and `numpy`:

```python
import numpy as np
import loopty
from lanky.ledger import Status
from loopty import Arr, Fin, IslOracle, Schedule, dims, facts_for, kernel

(n,) = dims("n")

@kernel
def repro(x: Arr[Fin[n], np.float64], y: Arr[Fin[n], np.float64]):
    for i in y.dom:
        y[i] = 2.0 * x[i] + 1.0

facts = facts_for(repro.term, IslOracle())
refuted = [f for f in facts if f.status is Status.REFUTED]
print("loopty:", loopty.__version__, "refuted:", len(refuted))

sched = Schedule(repro, target="c")  # add the failing transform / preset here
fn = sched.compile("c", verify_readback="strict")

x = np.linspace(-1.0, 1.0, 17, dtype=np.float64)  # include odd tails & size == 0
y_ref = np.full_like(x, np.nan)
y_got = np.full_like(x, np.nan)
repro(x, y_ref)
fn(x, y_got)
print("max_abs_err:", float(np.max(np.abs(y_got - y_ref))))
```

Capture and record:
1. Exact **expected** vs. **observed** behavior (exception + counterexample/witness, wrong value, or before/after timings).
2. Edge-case coverage: `size == 0`, odd non-multiple tails, `NaN`-filled outputs (proves total writes), and non-contiguous/aliased views when relevant.
3. Diagnostic snapshot when debugging codegen or refusals: `loopty.__version__`, `sched.emit_c()`, `decided_facts(repro.term)`, or `sched.roofline(...)`.

---

## Step 3 — Loopty Architecture Map (`v0.22+` Reality)

Locate the exact layer before writing code. Do not guess based on pre-`v0.19` layouts.

- **`v0.22` Core Subsystems Quick-Ref**: `loopty.diagnostics` (single-toggle CPU/CUDA debug symbols, compiler/`ptxas` feedback & zero-overhead-when-off telemetry), `loopty.testing.check_backends_agree` (cross-backend parity + ASan/UBSan checks), `StageBundle` `PrecisionBudget` / `loopty.lint_numerics` (precision-floor & cancellation auditing), modular `CudaArchSpec` / `CpuArchSpec` / `WasmArchSpec` registries (`backends/cuda/arch.py`, `backends/hw_arch.py`), `loopty.stdlib.llm` (LLM kernels & schedules), and compile-time `loopty.backends.isl_codegen` (ISL/shape bytecode lowering).

### Compilation & Dispatch Layers

```text
@kernel (polyhedral default)                 @kernel(non_polyhedral=True)       @loopty.foreign (ir/foreign.py)
   │                                            │                                  │
   ▼                                            ▼                                  ▼
Term (loopty.ir.term)                        LIR (loopty.ir.lir: LIRWhile,      ForeignFunc contract
   │                                           LIRKernelCall, LIRForeignCall,      │ (reads/writes/in_out,
   ▼                                           CSR/ragged, LIRIf, LIRAlloc)        │  C/F layout, thread_safe)
Schedule (ISL / IslOracle / Lean L2)            │                                  │
   │                                            ▼                                  │
   ▼                                         LIRSchedule (loopty.ir.lir_schedule:  │
loopy (hard dep — ALL affine pieces)           stage_gather, fission, chunk_ragged,│
   │                                           hoist_invariant, parallelize_disjoint)
   ▼                                            │                                  │
LIRTarget(loopy.CTarget)                     loopy_outline -> affine islands       │
   │  (src/loopty/backends/lir_target/)        + whole-stage inner contracts       │
   ▼                                            ▼                                  ▼
   └────────────────────┬───────────────────────┴── backends/foreign_ffi.py ───────┘
                        ▼
   Disk-cached C99 (c_cache) + L3 C99 readback (verify_readback="strict")
   + Unified CallPlan / BoundCallPlan (.bind() / .replace() + compiled entry checks)
   + Self-contained native / Wasm builds (loopty.aot)
```

### Hard Invariants (Enforced in CI)

1. **Strict downward import DAG** (`tests/test_import_layering.py` & `tests/test_package_boundary.py`):
   - `ir (L0, incl. ir/foreign.py) <- verify (L1) <- schedule / derive (L2) <- backends (L3, incl. backends/foreign_ffi.py) <- pipeline / perf / migrate / runtime / stdlib / methods / cli (L4)`.
   - **Zero new upward edges** (eager or function-local) — never append to `LEGACY_UPWARD_EDGES`.
   - **Zero `loopy` imports** inside `ir/lir*`, `ir/foreign.py`, `ir/traits.py`, `ir/visitor.py`, or `verify/c_readback*`.
   - `loopty.stdlib` may import **only public** (non-underscore) core symbols.
   - `import loopty` and `loopty.skill_path()` stay lazy with zero heavy runtime imports (`numpy`, `loopy`, `islpy`, `lanky`, `pyopencl`).
2. **Monolith cap** (`tests/test_monolith_ratchet.py`):
   - **`0` monoliths remain** (`MAX_REMAINING_LARGE_FILES = 0`): keep every module across `src/loopty/` strictly **`< 1,500 LOC`**.
3. **Honest evidence labels (never blanket "verified")**:
   - **Lean-proved**: machine-checked in Lean 4 for all symbolic sizes.
   - **ISL-decided**: symbolically decided by ISL (bijections, dependences, affine bounds).
   - **structural-checked**: statically checked by `verify_lir()` and LIR effect/dependence/injectivity analysis.
   - **Lanky-contract**: backed by a non-refuted `lanky` `Fact`/`Claim`/`Theorem` (`DisjointWriteContract`).
   - **readback-checked**: emitted C99 independently parsed by L3 readback and matched to `Term`/`Schedule`/`LIRKernel`.
   - **numerically tested**: executed on concrete inputs against native NumPy within an explicit tolerance.
   - **external-ffi-unverified** / **external-c-unverified**: invokes an external C/Fortran symbol via `@loopty.foreign` (`LIRForeignCall`) or bundles external C via `AOTExternalCModule` (entry shapes/layouts/aliasing checked; foreign body itself is unverified).
   - **waived** / **0 refuted**: explicit recorded `waive_reason`, or zero refuted obligations under `IslOracle()`.

---

## Step 4 — Implement, Verify & Contribute Back

### Path A: Implement & Open a PR

1. **Isolated git worktree off `origin/main`** (never edit the main checkout directly):
   ```sh
   git fetch origin
   git worktree add -b fix/<short-slug> ../loopty-wt-<short-slug> origin/main
   ```
2. **Root-cause fix**: fix the underlying IR, obligation, schedule, lowering, or `CallPlan` invariant — never add a fragile heuristic or silence a check.
3. **Add targeted tests**:
   - Turn the `< 40`-line reproducer into a focused `tests/test_*.py` regression test (including edge cases: `0`-size, odd tails, `NaN`-filled outputs).
   - Check native NumPy parity (`loopty.perf.tools.check_against_native`), `verify_readback="strict"`, and `0 refuted` obligations.
   - If adding a backend template or specialized lowering, gate it with `verify_template_domain_contract`.
4. **Run the mandatory local gates**:
   ```sh
   uv run pytest <targeted_tests> \
     tests/test_import_layering.py \
     tests/test_package_boundary.py \
     tests/test_monolith_ratchet.py
   uv run ruff check
   typos
   ```
5. **Open a high-signal PR** using the PR template in [checklist.md](./checklist.md) (reproducer, root cause, exact evidence labels, before/after numbers, zero downstream/private identifiers).

### Path B: Fast "File a Crisp Issue Instead"

When you are deep in downstream work and do not have time to implement the upstream fix right now:

1. Extract and run the `< 40`-line self-contained reproducer from Step 2.
2. Scrub **all** downstream project names, private paths, hostnames, and proprietary formulas.
3. Draft or file the issue with `gh issue create --repo xywei/loopty` using the ready-to-use template in [checklist.md](./checklist.md).

Even a 30-line reproducer issue with exact `loopty.__version__`, obligation verdict, and expected vs. observed output is immediately actionable upstream.
