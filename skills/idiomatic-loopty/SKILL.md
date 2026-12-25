---
name: idiomatic-loopty
description: Write, verify, schedule, profile, and compile idiomatic Loopty kernels and pipelines. Use whenever asked to use Loopty to make code faster, accelerate, optimize, speed up, or port Python, NumPy, C, CUDA, OpenCL, or WebAssembly code, or when authoring @kernel/@program code, composing Schedule/Pipeline transforms, diagnosing ISL refusals, tuning rooflines, enforcing performance contracts, or deciding whether a pattern needs a new Loopty primitive.
---

# Idiomatic Loopty

Follow [The Zen of Loopty](./zen.md) ([online](https://xywei.github.io/loopty/zen.html)). Write a small symbolic
`@kernel`, run it on NumPy, put every machine decision into checked `Schedule` /
`Pipeline` transforms, and compile. Use `loopty.derive` where a better formula helps.
Verify against both `IslOracle` and native NumPy, and never paste hand-written
C glue around a missing compiler primitive.

## 1. What goes where

Know which layer owns each concern before writing a single line:

```text
@kernel (runs on NumPy)  ──▶  Schedule / Pipeline (checked by isl)  ──▶  compiled
    └──▶  loopty.derive (a better formula, as a new @kernel)  ──▶  Schedule / Pipeline
```

**Facts go to Lanky, methods go to Loopty.** A fact is a statement about numbers or
functions, such as "a softmax stays the same when you subtract one number from all
scores". State it as a `@claim` in [Lanky](https://github.com/xywei/lanky), which Loopty
uses and which never imports Loopty. A method uses facts to turn a kernel into a faster or
more accurate one, such as a walk over the scores block by block with a running maximum.
Put it in `loopty.derive`, or in a `Schedule` step. Do not add a new general fact to
`loopty.stdlib`; the few that are there are older. A claim about one example stays beside
that example. A label never says more than was checked: a formula that nothing checked is
`assumed`.

| Scope | Mathematical specification | Mathematical derivation (`loopty.derive`) | Checked execution & memory plan |
| --- | --- | --- | --- |
| **Single kernel** | `@kernel` — declarative index-space math over `Arr[Fin[...], T]` or `dim_generic` (`Axes[dim]`, `nd_domain`, `tensor_apply`); runs natively on NumPy as the reference oracle | `derive(knl)` — **verbs** (`evaluate`, `recurrence`, `stabilize`, `approximate`, `factor`, `accelerate`, `reduce_domain`, `solve_structured`, `integrate` / `parallelize_math`) + pipeable `rules` (`\|`) + `clifford` across 3 soundness tiers (`EXACT`, `ACCURACY_RESCUE`, `BOUNDED_APPROX`) | `Schedule` — polyhedral loop transforms, `ring_buffer`, storage contraction, precision/quantization, SIMD/GPU/Wasm mapping, guarded dispatch, `compile_c()` |
| **Multi-kernel** | `@program` — typed call graph composing multiple `@kernel`s | Compose derived kernels with `.explain()` / `.audit()`, which say what is proved, tested or assumed | `Pipeline` — auto-inferred internal buffers, liveness-colored arena, ISL demand slicing, single zero-glue C/OpenCL/CUDA/Wasm binary |

`src/loopty/` is organized into **9 acyclic packages** (`ir` → `verify` → `backends` → `schedule` → `derive` / `pipeline` → `perf` → `migrate` / `stdlib`), with minimal root entrypoints (`__init__.py`, `cli.py`, `math.py`, `plugin.py`):

- **`loopty.ir`** — `kernel`, `term`, `arr`, `domain`, `idx`, `dim_generic`, `layout`, `specialize`, `trace`, `xp`
- **`loopty.verify`** — `isl_bridge`, `isl_quota`, `oracle`, `obligations`, `typing`, `precision`, `roundoff`, `contracts`, `proof_gate`, `tcb_gate`, `tactic_strategies`, `refusal`
- **`loopty.backends`** — `lower`, `compiled`, `executor`, `native_c`, `disk_cache`, `build_cache`, `fast_math`, `dot_isa`, `cuda/`, `wasm/`
- **`loopty.schedule`** — `Schedule`, `ring_buffer`, `pack`, `batch_lift`, `guards`, `fusion`, `precompute`, `quantize`, `streaming`, `waterfall`
- **`loopty.derive`** — `derive`, `Derivation`, `SoundnessTier`, `rules`, `recurrence`, `accuracy`, `approx`, `pde_recurrence`, `predicates`, `series`, `spectral`, `structured`, `dynamics`, `tricks`, `clifford`
- **`loopty.pipeline`** — `Pipeline`, `Stage`, `LoopStage`, `arena`, `slicing`, `native_drivers`, `blocks`, `launches`, `out_of_core`, `effects`, `execution`, `transfers`
- **`loopty.perf`** — `roofline`, `cost_model`, `autotile`, `autotune`, `evolve`, `budget`, `profiler`, `tools/` (`inspect`, `bench`, `tune`, `trace_launches`, `check_against_native`)
- **`loopty.migrate`** — C / Python / Julia / Loopy lifters
- **`loopty.stdlib`** — Reusable standard library kernels, ML layers, devices, identities, recipes

Rules of thumb:
- Put **what** to compute in `@kernel` / `@program` (parameterize by `dim` with `loopty.ir.dim_generic` whenever writing 1D/2D/3D algorithms).
- Put **mathematical reformulations** (recurrences, Clenshaw, Horner/Estrin, EFTs/Shewchuk, minimax, Ozaki, PDE Taylor, Clifford `Cl(p, q, r)`) in `loopty.derive`.
- Put **how** and **where** to run it in `Schedule` / `Pipeline` (including `Schedule.ring_buffer` to compact recurrence history into shift registers and `Schedule.compile_c()` for zero-copy host C).
- Keep `@kernel` parameter lists **I/O-only**; declare kernel-local arrays in
  the body (`tmp: Arr[Fin[...], T]`) or per-iteration temporaries with
  `scratch(...)`.

## 2. The 5-Step Idiomatic Workflow

Execute these five steps in order. Do not skip directly from writing a kernel
to hand-tuning or benchmarking.

### Step 1 — Write a minimal, textbook `@kernel`
- Declare symbolic dimensions with `dims("M K N")`, generic element types with
  `DType("T", default=Real, kind="floating")` (or `Real` directly), and
  compile-time flags with `Const[bool]`. Keep mathematical literals plain
  (`0.5`, `1.0`) rather than hardcoding `np.float32(...)` casts.
- For 1D/2D/3D numerical algorithms, use `loopty.ir.dim_generic` (`Axes`,
  `nd_domain`, `tensor_apply`, `hypercube_butterfly`, `MultiIndex`) instead of
  duplicating 2D/3D kernels or hardcoding 3D-only cross products.
- Use typed index spaces (`Fin[n]`, `Ragged("csr")`, `Where[...]`,
  `Distinct[Fin[m]]`) and generator reductions (`reduce_sum`, `reduce_max`,
  `reduce_min`, `argmin`, `argmax`).
- Declare kernel-local temporaries inside the body as `buf: Arr[...]` (never as
  caller parameters or deprecated `Scratch[...]`).
- Do **not** tile, pack, unroll, hardcode dimensions (like `DIM = 384`), or
  compute manual flat strides inside `@kernel`.

### Step 2 — Verify natively on NumPy & discharge `IslOracle()`
- Call the `@kernel` directly on small rectangular and edge-case NumPy inputs
  (including `size == 0`, odd tails, negative values, and `NaN`-filled outputs
  to prove every output cell is written) and check against an independent NumPy
  expression.
- Run `facts = decided_facts(knl.term)` and assert **0 `Status.REFUTED`**.
- For kernels with residual non-Presburger claims, run `lanky check <file.py>`.
- Fix any refuted bound or domain guard *now*, before touching a schedule.

### Step 3 — Calibrate hardware & model the whole solver
- Never tune blind against datasheet guesses. Calibrate the active host once:
  ```sh
  loopty calibrate --target c --suite full --save hw.json
  ```
  or in Python: `dev = loopty.perf.profiler.calibrate_device("c")`.
- Model all solver stages together with
  `loopty.perf.roofline.analyze_solver_roofline([SolverStage(...), ...], profile=dev)`
  to get the Amdahl stage breakdown, DRAM/compute ceilings, ISA pipe gaps, and
  launch-overhead share.
- Inspect `sched.roofline(profile=dev, shapes=...)` and
  `sched.suggest_optimizations(profile=dev, shapes=...)` on the dominant stage
  first.

### Step 4 — Derive math (`loopty.derive`) & transform via checked `Schedule` / `Pipeline` passes
- Apply mathematical derivations via the **verbs** on `derive(knl)`
  (`.evaluate`, `.recurrence`, `.stabilize`, `.approximate`, `.factor`,
  `.accelerate`, `.reduce_domain`, `.solve_structured`, `.integrate`,
  `.parallelize_math`; plus shortcuts `.clenshaw`, `.horner`, `.to_recurrence`)
  or pipeable rules (`derive(knl) | rules.clenshaw(...) | rules.compensated_sum(...)`).
- `exp`, `cos` or `sin` in a hot loop: `derive(knl).approximate("exp", 1e-12, domain=(lo, hi))`
  replaces each call by a polynomial, with the approximation and the rounding bounded apart.
  Outside of `domain` the result is NaN.
- Inspect `d.explain()`: it says for each step whether its numbers are decided, tested or
  assumed. `d.audit()` refuses a refuted fact and passes the others; read
  `d.audit().all_proved` for the weakest link. Hand off via `d.schedule(target=...)`.
- For geometric algebra in any dimension, use `loopty.derive.clifford`
  (`CliffordAlgebra(p, q, r)`, `derive_clifford_kernel`).
- Apply checked single-kernel transformations on `Schedule`:
  `.ring_buffer`, `.batch`, `.split_complex`, `.fold_symmetric`, `.tile`, `.split`,
  `.interchange`, `.fuse`, `.contract`, `.cache_local`, `.running`,
  `.split_reduce`, `.vectorize`, `.unroll`, `.parallel_for`, `.parallel_reduce`,
  `.precision`, `.quantize`, `.tile_waterfall`, `.specialize_when`, `.compile_c`.
- Write a recurrence over an array that keeps every value, upward or with
  `for k in reversed(c.dom)`, start values in front of the loop. `.ring_buffer(k.b, k.k)`
  keeps the last few in registers. Then `.simd` the lane loops and read the assembly.
  `loopty.derive.downward_start(step, last=p, tol=..., bound=..., x=(lo, hi))` finds
  where a downward (Miller) loop has to start. Do not guess that index.
- Refine `Real`-polymorphic kernels and pipelines via checked
  `sched.precision("fp16", accum="fp32", bounds=..., tol=...)` or
  `pipe.precision("auto", tol=1e-5, bounds=...)` and inspect
  `sched.precision_report()` / `pipe.precision_report()` / `trace_precision(...)`.
- For a CPU kernel used by short processes, compile with
  `k.compile_c(lambda s: s.contract(...))`: the first process checks, later ones
  load the result in milliseconds. `fast.startup` names anything that prevents it.
- Fuse producer–consumer kernels with `fuse_kernels` / `fuse_chain` instead of
  copy-pasting bodies.
- Wire multi-stage flows in `Pipeline` (auto-inferred internal buffers,
  `arena_plan().verify_disjoint()`, `prune_dead_slices(...)`, `fit_budget(...)`,
  `compile_c(...)`, `compile_opencl(queue, ...)`, `emit_cuda_driver(...)`,
  `compile_wasm(...)`).
- For systematic search, enumerate legal moves with `loopty.perf.evolve.legal_moves`
  or run cost-model-pruned `loopty.perf.autotune.autotune`.
- When ISL raises `IllegalCast`, `FusionError`, or `IllegalStreaming`, **read
  the counterexample witness** and fix the schedule or algorithm — never catch
  and ignore it.

### Step 5 — Inspect generated code, check parity & enforce CI contracts
- Inspect emitted code and compiler diagnostics: `emit_code(sched)`,
  `loopty.perf.tools.inspect(sched)`, and
  `loopty.perf.profiler.inspect_compiler_feedback(sched)`.
- For C, `print(inspect(sched.compile_c()))` reads the machine code of the innermost
  loops: gathers, calls, vectors on the stack, loops without vectors, and values computed
  again in each turn. Pin it with `assert_no_gathers()`, `assert_no_math_calls()` and
  `assert_zero_spills(ask_compiler=True)`. `not checked` does not pass.
- Verify compiled output matches native Python:
  `loopty.perf.tools.check_against_native(...)` or
  `loopty.perf.evolve.verify_parity(...)`.
- Measure real hardware throughput with `sched.profile(inputs, device_profile=dev)`
  and compare against the calibrated roofline ceiling.
- Pin structural invariants in offline CI tests using `sched.enforce_contracts([...])`
  (`loopty.verify.contracts`: `assert_tiled`, `assert_vector_width`, `assert_isa`,
  `assert_zero_spills`, `assert_max_barriers`, `assert_min_roofline_fraction`) and
  `loopty.perf.tools.assert_perf_budget(...)`.
- Gate every specialized backend ISA lowering template with
  `loopty.verify.tcb_gate.verify_template_domain_contract(...)`.

## 3. Hard Anti-Pattern Red-Flag Checklist

Stop immediately if you see yourself (or generated code) doing any of these:

- [ ] **Hand-tiling inside `@kernel` bodies** (e.g., `for mb in Fin[M // 16]: for mi in Fin[16]:`) → Write the untiled domain and call `Schedule.tile` / `.split` / `.tile_waterfall`.
- [ ] **Copy-pasting a kernel to bolt on an epilogue** (bias, residual, activation, post-scale) → Keep small kernels and call `fuse_kernels` / `fuse_chain`.
- [ ] **Hardcoding concrete dimensions (`DIM = 384`) or manual flat strides (`i * stride + j`)** → Parameterize with `dims(...)` and typed multi-axis `Arr[Fin[m], Fin[n], T]`; specialize via `Schedule.specialize` or `Schedule.specialize_when`.
- [ ] **Writing `entry_glue` C strings or custom C wrapper loops** → Wire stages in `Pipeline` and lower via `compile_pipeline`, `emit_pipeline_c`, `Pipeline.compile_c`, or `Pipeline.compile_wasm`.
- [ ] **Bypassing `IslOracle`, swallowing `IllegalCast`, or skipping `tcb_gate`** → Never silence the checker; discharge `0 REFUTED` and enforce `verify_template_domain_contract` on every specialized template.
- [ ] **Using deprecated `Scratch[...]` parameters or manual `ScratchBuffer` declarations** → Use body-level `x: Arr[...]` inside `@kernel` and auto-inferred internal buffers in `Pipeline`.
- [ ] **Micro-tuning one loop without calibration or an Amdahl solver breakdown** → Run `loopty calibrate` + `analyze_solver_roofline` first so effort targets the real bottleneck.
- [ ] **Ad-hoc manual slicing of a multi-stage pipeline** (e.g., forking an encoder for `[CLS]`-only) → Call `Pipeline.prune_dead_slices(...)` and let ISL prove what is dead.
- [ ] **Guessing precision, hardcoding `np.float32(...)` in math specs, or guessing out-of-core chunk sizes** → Write `@kernel` specs over `Real` / `DType("T", default=Real, kind="floating")`, lower with checked `Schedule.precision(...)` / `Pipeline.precision(...)` (refusing overflow and narrow-accumulator drift), and verify chunk partitions / VRAM budgets with `loopty.pipeline.out_of_core`.

## 4. When a primitive is missing

> **If an optimization or lowering cannot be expressed cleanly as a checked
> transform over a simple mathematical `@kernel`, STOP.**

Do **not** work around a compiler gap by hand-rolling tiled/packed/unrolled
kernel code, pasting raw C glue, or disabling verification checks. Instead:

1. Identify the exact missing capability (a derivation verb/rule, schedule cast,
   layout bijection, fusion pattern, pipeline pass, guard combinator, or ISA
   dot/tensor lowering).
2. Propose or implement it as a reusable, checked Loopty primitive with:
   - explicit ISL / `lanky` obligations (`0 REFUTED`),
   - default-deny `tcb_gate` verification if it adds a backend template, and
   - unit + parity tests.
3. Express the workload cleanly on top of the new primitive.

Every workaround hacks one script; every checked primitive improves the entire
compiler.

## 5. Modern Loopty API Quick Reference

| Area | Key APIs | Purpose |
| --- | --- | --- |
| **Core IR & dim-generic (`loopty`, `loopty.ir`)** | `@kernel`, `@program`, `Arr`, `Fin`, `dims`, `DType`, `Const`, `Ragged("fam")`, `Where`, `Distinct`, `name: Arr[...]` (body local), `scratch(...)`, `reduce_sum`/`max`/`min`, `argmin`/`argmax`; `loopty.ir.dim_generic` (`Axes`, `nd_domain`, `tensor_apply`, `hypercube_butterfly`, `MultiIndex`) | Symbolic I/O-only & 1D/2D/3D dimension-generic math specs with native NumPy reference execution |
| **Derivations (`loopty.derive`)** | `derive`, `Derivation`, `SoundnessTier`, `rules` (`\|` pipe composition), `.evaluate`, `.recurrence`, `.stabilize`, `.approximate`, `.factor`, `.accelerate`, `.reduce_domain`, `.solve_structured`, `.integrate`, `.parallelize_math`, `.explain`, `.audit`, `.schedule`, `PDEOperator`, `CliffordAlgebra`, `derive_clifford_kernel` | Mathematical derivations across 3 soundness tiers (`EXACT`, `ACCURACY_RESCUE`, `BOUNDED_APPROX`) + Clifford algebra |
| **Scheduling (`loopty.schedule`)** | `Schedule`, `.ring_buffer`, `.batch`, `.split_complex`, `.fold_symmetric`, `.tile`, `.split`, `.interchange`, `.fuse`, `.contract`, `.cache_local`, `.running`, `.split_reduce`, `.vectorize`, `.unroll`, `.on_groups`, `.on_items`, `.parallel_for`, `.parallel_reduce`, `.precision`, `.quantize`, `.tile_waterfall`, `.specialize_when`, `.compile_c`, `.launch`; `loopty.schedule.guards` | Polyhedral, storage, & algebraic checked transforms (`ring_buffer` shift registers / modulo scratch, batch lifting, complex SoA, symmetric folding), guarded dispatch, zero-copy native C |
| **Pipelines (`loopty.pipeline`)** | `Pipeline`, `Stage`, `LoopStage`, `pipeline_from_program`, `.precision(...)`, `.arena_plan()`, `.prune_dead_slices(...)`, `.fit_budget(...)`, `.compile_c(...)`, `.compile_opencl(...)`, `.emit_cuda_driver(...)`, `.compile_wasm(...)`, `fuse_kernels`, `fuse_chain`; `loopty.pipeline.blocks`, `loopty.pipeline.out_of_core` | Auto-inferred intermediate buffers, graph-colored zero-alloc C/OpenCL/CUDA/Wasm arenas, ISL demand slicing, checked out-of-core chunking |
| **Verification (`loopty.verify`)** | `IslOracle`, `facts_for`, `isl_bridge`, `isl_quota`; `precision` (`PrecisionReport`, `trace_precision`, `PrecisionBudgetError`), `contracts` (`assert_tiled`, `assert_vector_width`, `assert_zero_spills`, `assert_max_barriers`, `assert_min_roofline_fraction`), `tcb_gate` (`verify_template_domain_contract`) | ISL bridge/quota/oracle, precision bounds, offline CI performance contracts, default-deny TCB gates |
| **Backends (`loopty.backends`)** | `emit_code`, `native_c`, `compiled`, `disk_cache`, `build_cache`, `cuda/`, `wasm/` (`compile_wasm`, `compile_wasm_module`, `emit_wasm_c`) | Lowering, native host C runtime, OpenCL, CUDA, freestanding WebAssembly Relaxed SIMD, persistent caches |
| **Performance & Tools (`loopty.perf`)** | `roofline` (`analyze_roofline`, `analyze_solver_roofline`, `SolverStage`), `profiler` (`calibrate_device`, `inspect_compiler_feedback`, CLI `loopty calibrate`), `evolve` (`legal_moves`, `diff_roofline`, `verify_parity`), `autotile`, `autotune`, `budget`, `tools` (`inspect`, `check_against_native`, `analyze_schedule`, `assert_perf_budget`, `bench`, `tune`, `trace_launches`) | 3-layer & whole-solver Amdahl roofline, neutral hardware calibration, evolution, benchmarking, autotuning, inspection |
