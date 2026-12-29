---
name: loopty-contributor
description: >-
  Turn downstream Loopty friction into high-signal upstream bug reports,
  minimal reproducers, or checked Loopty PRs via the reflect -> isolate ->
  decide -> implement -> verify -> PR loop. Use whenever a user or coding agent
  using Loopty hits an unexpected NonPolyhedralError or ISL refusal
  (IllegalCast, FusionError, IllegalStreaming, StaleRegionError,
  PrecisionBudgetError), a performance cliff or high Python call/launch
  overhead, a backend codegen/bounds/readback/soundness bug, an awkward
  workaround or private import (loopty._*), or a repeated pattern forcing raw C
  glue (AOTExternalCModule / ctypes).
---

# Loopty Contributor Playbook

Turn downstream friction into permanent compiler improvements instead of local workarounds. Follow the **reflect -> isolate -> decide -> implement -> verify -> PR** loop below, and use [checklist.md](./checklist.md) for copy-paste PR / `gh issue create` templates and pre-merge gates.

## When to Trigger

Activate this skill immediately when using Loopty in a downstream codebase and you hit any of:

- **Unexpected refusal**: `NonPolyhedralError`, `IllegalCast`, `FusionError`, `IllegalStreaming`, `StaleRegionError`, `PrecisionBudgetError`, or an unexplained `UndecidedFact` on valid math.
- **Soundness or codegen bug**: wrong numerical results vs. native NumPy, out-of-bounds access, aliasing/lifetime leak, C99/GPU/Wasm compile failure, or `verify_readback="strict"` mismatch.
- **Performance cliff**: high per-call Python/dispatch overhead, missed vectorization/tiling/fusion, cold-compile explosion from micro-kernel fragmentation, or unexpected register spills.
- **Workaround smell**: importing private internals (`loopty._*`), hand-tiling inside `@kernel`, copy-pasting kernels, or repeatedly dropping down to raw C (`AOTExternalCModule` / `ctypes`) for a general pattern.

---

## Step 1 — Friction Triage & "Does This Belong in Loopty?" Decision Gate

Before editing code or filing an issue, verify the gap is not already covered by an existing Loopty feature (`loopty skill`, `Schedule` presets, `.bind()` / `.replace()` for hot calls, `LIRSchedule` region passes, or `loopty.derive`). Then classify the friction strictly:

| Friction Category | Examples | Decision | Action |
| --- | --- | --- | --- |
| **Soundness, codegen, bounds, or readback bug** | Wrong compiled output vs. NumPy, missed alias/bounds check, `LIRTarget` or `CallPlan` crash, false `read_back` rejection | **Always fix upstream in Loopty first** | Never work around downstream, never swallow `IllegalCast`/`UndecidedFact`, never disable `verify_readback`. |
| **Missing general compiler primitive** | Reusable loop/LIR transform, tag, intrinsic, `LIRSchedule` pass, generic `Real`/`Complex` lowering, `CallPlan`/`loopty.aot` capability | **Belongs in Loopty** (if domain-agnostic & clean) | Implement as a checked primitive over `@kernel` / `Schedule` / `loopty.aot` with explicit obligations (`0 refuted`). |
| **Domain-specific algorithm or physics** | Application PDE/FMM/BIE/ML model logic, custom pointer trees, problem-specific heuristics | **Stays downstream** | Keep Loopty small and sharp. Extract *only* the domain-agnostic compiler primitive if one is genuinely missing. |
| **Symbolic math, rewrite, or proof-obligation gap** | Algebraic/cancellation identity, E-graph rule, interval/float-format/conditioning enclosure, error-budget certificate, Lean 4 proof | **Escalate to `lanky`** (`xywei/lanky`) | Facts and mathematical proofs belong in `lanky`; loop transforms and lowering belong in `loopty`. (`lanky` never imports `loopty`.) |

**Hard stop rule:** Do not add domain physics, unverified C-string templates, or heuristic band-aids to Loopty. If an invariant resists, pause and open a crisp issue/RFC instead of bypassing the checker.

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

## Step 3 — Loopty Architecture Map (`v0.19+` Reality)

Locate the exact layer before writing code. Do not guess based on pre-`v0.19` layouts.

### Compilation & Dispatch Layers

```text
@kernel (polyhedral default)                 @kernel(non_polyhedral=True)
   │                                            │
   ▼                                            ▼
Term (loopty.ir.term)                        LIR (loopty.ir.lir: LIRWhile, LIRKernelCall,
   │                                              CSR/ragged, dynamic LIRIf, LIRAlloc)
   ▼                                            │
Schedule (ISL / IslOracle / Lean L2)            ▼
   │                                         LIRSchedule (loopty.ir.lir_schedule:
   ▼                                           stage_gather, fission, chunk_ragged,
loopy (hard dep — ALL affine pieces)           hoist_invariant, parallelize_disjoint)
   │                                            │
   ▼                                            ▼
LIRTarget(loopy.CTarget)                     loopy_outline -> affine islands via loopy
   │  (src/loopty/backends/lir_target/)        + whole-stage LIRKernelCall inner contracts
   ▼                                            │
   └────────────────────┬───────────────────────┘
                        ▼
   Disk-cached C99 (c_cache) + L3 C99 readback (verify_readback="strict")
   + Unified CallPlan / BoundCallPlan (.bind() / .replace() + compiled entry checks)
   + Self-contained native / Wasm builds (loopty.aot)
```

### Hard Invariants (Enforced in CI)

1. **Strict downward import DAG** (`tests/test_import_layering.py` & `tests/test_package_boundary.py`):
   - `ir (L0) <- verify (L1) <- schedule / derive (L2) <- backends (L3) <- pipeline / perf / migrate / runtime / stdlib / methods / cli (L4)`.
   - **Zero new upward edges** (eager or function-local) — never append to `LEGACY_UPWARD_EDGES`.
   - **Zero `loopy` imports** inside `ir/lir*`, `ir/traits.py`, `ir/visitor.py`, or `verify/c_readback*`.
   - `loopty.stdlib` may import **only public** (non-underscore) core symbols.
   - `import loopty` and `loopty.skill_path()` stay lazy with zero heavy runtime imports (`numpy`, `loopy`, `islpy`, `lanky`, `pyopencl`).
2. **Monolith cap** (`tests/test_monolith_ratchet.py`):
   - Keep every new module and every file in decomposed subpackages **strictly `< 1,500 LOC`**, and never increase `MAX_REMAINING_LARGE_FILES`.
3. **Honest evidence labels (never blanket "verified")**:
   - **Lean-proved**: machine-checked in Lean 4 for all symbolic sizes.
   - **ISL-decided**: symbolically decided by ISL (bijections, dependences, affine bounds).
   - **structural-checked**: statically checked by `verify_lir()` and LIR effect/dependence/injectivity analysis.
   - **Lanky-contract**: backed by a non-refuted `lanky` `Fact`/`Claim`/`Theorem` (`DisjointWriteContract`).
   - **readback-checked**: emitted C99 independently parsed by L3 readback and matched to `Term`/`Schedule`/`LIRKernel`.
   - **numerically tested**: executed on concrete inputs against native NumPy within an explicit tolerance.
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
