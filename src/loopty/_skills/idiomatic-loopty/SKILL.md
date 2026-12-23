---
name: idiomatic-loopty
description: Write, verify, schedule, profile, and compile idiomatic Loopty kernels and pipelines. Use whenever asked to use Loopty to make code faster, accelerate, optimize, speed up, or port Python, NumPy, C, CUDA, OpenCL, or WebAssembly code, or when authoring @kernel/@program code, composing Schedule/Pipeline transforms, diagnosing ISL refusals, tuning rooflines, enforcing performance contracts, or deciding whether a pattern needs a new Loopty primitive.
---

# Idiomatic Loopty

Follow [The Zen of Loopty](./zen.md) ([online](https://xywei.github.io/loopty/zen.html)). Keep mathematical specifications
minimal and symbolic, push every machine decision into checked `Schedule` /
`Pipeline` transforms, verify against both `IslOracle` and native NumPy, and
never paste hand-written C glue around a missing compiler primitive.

## 1. The 3-Layer Architecture Map

Know which layer owns each concern before writing a single line:

```text
Textbook @kernel  ──▶  loopty.derive (math + proofs)  ──▶  Schedule / Pipeline (hardware + ISL)  ──▶  Compiled
```

| Scope | Mathematical specification | Mathematical derivation (`loopty.derive`) | Checked execution & memory plan |
| --- | --- | --- | --- |
| **Single kernel** | `@kernel` — declarative index-space math over `Arr[Fin[...], T]`; runs natively on NumPy as the reference oracle | `derive(knl)` — verified math rewrites (`to_recurrence`, `clenshaw`, `horner`, `estrin`, `paterson_stockmeyer`, `split_complex`, `fold_symmetric`) with CAS/Lean proofs & stability guards | `Schedule` — polyhedral loop transforms, `ring_buffer`, storage contraction, quantization, SIMD/GPU/Wasm mapping, guarded dispatch |
| **Multi-kernel** | `@program` — typed call graph composing multiple `@kernel`s | Compose derived kernels with tracked `SoundnessTier` (`EXACT`, `ACCURACY_RESCUE`, `BOUNDED_APPROX`) | `Pipeline` — auto-inferred internal buffers, liveness-colored arena, ISL demand slicing, single zero-glue C/Wasm binary |

Rules of thumb:
- Put **what** to compute in `@kernel` / `@program`.
- Put **verified mathematical reformulations** (recurrences, Clenshaw, Horner/Estrin, Miller backward stabilization) in `loopty.derive`.
- Put **how** and **where** to run it in `Schedule` / `Pipeline` (including `Schedule.ring_buffer` to compact recurrence history into shift registers or modulo scratch).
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
- Run `facts = facts_for(knl.term, IslOracle())` and assert **0 `Status.REFUTED`**.
- For kernels with residual non-Presburger claims, run `lanky check <file.py>`.
- Fix any refuted bound or domain guard *now*, before touching a schedule.

### Step 3 — Calibrate hardware & model the whole solver
- Never tune blind against datasheet guesses. Calibrate the active host once:
  ```sh
  loopty calibrate --target c --suite full --save hw.json
  ```
  or in Python: `dev = loopty.profiler.calibrate_device("c")`.
- Model all solver stages together with `analyze_solver_roofline([SolverStage(...), ...], profile=dev)`
  to get the Amdahl stage breakdown, DRAM/compute ceilings, ISA pipe gaps, and
  launch-overhead share.
- Inspect `sched.roofline(profile=dev, shapes=...)` and
  `sched.suggest_optimizations(profile=dev, shapes=...)` on the dominant stage
  first.

### Step 4 — Derive math (`loopty.derive`) & transform via checked `Schedule` / `Pipeline` passes
- Apply verified mathematical derivations via `derive(knl)`:
  `.to_recurrence`, `.clenshaw`, `.horner`, `.estrin`, `.paterson_stockmeyer`,
  `.split_complex`, `.fold_symmetric`, then hand off to hardware scheduling via
  `.schedule(target=...)` (preserving all proof obligations and `0 REFUTED`).
- Apply checked single-kernel transformations on `Schedule`:
  `.ring_buffer`, `.batch`, `.split_complex`, `.fold_symmetric`, `.tile`, `.split`,
  `.interchange`, `.fuse`, `.contract`, `.cache_local`, `.running`,
  `.split_reduce`, `.vectorize`, `.unroll`, `.parallel_for`, `.parallel_reduce`,
  `.precision`, `.quantize`, `.tile_waterfall`, `.specialize_when`.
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
- For systematic search, enumerate legal moves with `loopty.evolve.legal_moves`
  or run cost-model-pruned `loopty.autotune.autotune`.
- When ISL raises `IllegalCast`, `FusionError`, or `IllegalStreaming`, **read
  the counterexample witness** and fix the schedule or algorithm — never catch
  and ignore it.

### Step 5 — Inspect generated code, check parity & enforce CI contracts
- Inspect emitted code and compiler diagnostics: `emit_code(sched)`,
  `loopty.tools.inspect(sched)`, and `inspect_compiler_feedback(sched)`.
- Verify compiled output matches native Python: `check_against_native(...)` or
  `loopty.evolve.verify_parity(...)`.
- Measure real hardware throughput with `sched.profile(inputs, device_profile=dev)`
  and compare against the calibrated roofline ceiling.
- Pin structural invariants in offline CI tests using `sched.enforce_contracts([...])`
  (`assert_tiled`, `assert_vector_width`, `assert_isa`, `assert_zero_spills`,
  `assert_max_barriers`, `assert_min_roofline_fraction`) and
  `loopty.tools.assert_perf_budget(...)`.
- Gate every specialized backend ISA lowering template with
  `loopty.tcb_gate.verify_template_domain_contract(...)`.

## 3. Hard Anti-Pattern Red-Flag Checklist

Stop immediately if you see yourself (or generated code) doing any of these:

- [ ] **Hand-tiling inside `@kernel` bodies** (e.g., `for mb in Fin[M // 16]: for mi in Fin[16]:`) → Write the untiled domain and call `Schedule.tile` / `.split` / `.tile_waterfall`.
- [ ] **Copy-pasting a kernel to bolt on an epilogue** (bias, residual, activation, post-scale) → Keep small kernels and call `fuse_kernels` / `fuse_chain`.
- [ ] **Hardcoding concrete dimensions (`DIM = 384`) or manual flat strides (`i * stride + j`)** → Parameterize with `dims(...)` and typed multi-axis `Arr[Fin[m], Fin[n], T]`; specialize via `Schedule.specialize` or `Schedule.specialize_when`.
- [ ] **Writing `entry_glue` C strings or custom C wrapper loops** → Wire stages in `Pipeline` and lower via `compile_pipeline`, `emit_pipeline_c`, or `Pipeline.compile_wasm`.
- [ ] **Bypassing `IslOracle`, swallowing `IllegalCast`, or skipping `tcb_gate`** → Never silence the checker; discharge `0 REFUTED` and enforce `verify_template_domain_contract` on every specialized template.
- [ ] **Using deprecated `Scratch[...]` parameters or manual `ScratchBuffer` declarations** → Use body-level `x: Arr[...]` inside `@kernel` and auto-inferred internal buffers in `Pipeline`.
- [ ] **Micro-tuning one loop without calibration or an Amdahl solver breakdown** → Run `loopty calibrate` + `analyze_solver_roofline` first so effort targets the real bottleneck.
- [ ] **Ad-hoc manual slicing of a multi-stage pipeline** (e.g., forking an encoder for `[CLS]`-only) → Call `Pipeline.prune_dead_slices(...)` and let ISL prove what is dead.
- [ ] **Guessing precision, hardcoding `np.float32(...)` in math specs, or guessing out-of-core chunk sizes** → Write `@kernel` specs over `Real` / `DType("T", default=Real, kind="floating")`, lower with checked `Schedule.precision(...)` / `Pipeline.precision(...)` (refusing overflow and narrow-accumulator drift), and verify chunk partitions / VRAM budgets with `loopty.out_of_core`.

## 4. The Primitive-Invention Rule

> **If an optimization or lowering cannot be expressed cleanly as a checked
> transform over a simple mathematical `@kernel`, STOP.**

Do **not** work around a compiler gap by hand-rolling tiled/packed/unrolled
kernel code, pasting raw C glue, or disabling verification checks. Instead:

1. Identify the exact missing capability (a schedule cast, layout bijection,
   fusion pattern, pipeline pass, guard combinator, or ISA dot/tensor lowering).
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
| **Core kernel & types** | `@kernel`, `@program`, `Arr`, `Fin`, `dims`, `DType`, `Const`, `Ragged("fam")`, `Where`, `Distinct`, `name: Arr[...]` (body local), `scratch(...)`, `reduce_sum`/`max`/`min`, `argmin`/`argmax` | Symbolic I/O-only math specs with native NumPy reference execution |
| **`loopty.derive`** | `derive`, `Derivation`, `SoundnessTier`, `RecurrenceFamily`, `MonomialPower`, `FourierCosSin`, `ChebyshevT`, `ChebyshevU`, `LegendreP`, `AssocLegendreP`, `SphericalBesselK`, `SphericalBesselI`, `.to_recurrence`, `.clenshaw`, `.horner`, `.estrin`, `.paterson_stockmeyer`, `.schedule` | Checked mathematical derivations (recurrences, Goertzel–Clenshaw, Horner/Estrin/Paterson–Stockmeyer, Miller stabilization) with CAS / `lanky.induction` proofs & stability guards |
| **`Schedule` transforms** | `.ring_buffer`, `.batch`, `.split_complex`, `.fold_symmetric`, `.tile`, `.split`, `.interchange`, `.fuse`, `.contract`, `.cache_local`, `.running`, `.split_reduce`, `.vectorize`, `.unroll`, `.on_groups`, `.on_items`, `.parallel_for`, `.parallel_reduce`, `.precision`, `.precision_report`, `.quantize`, `.tile_waterfall`, `.specialize_when`, `.facts`, `.launch` | Polyhedral, storage, & algebraic checked schedule transforms (ISL-verified ring buffers in shift registers or modulo scratch, batch lifting, real-split complex SoA, symmetric folding), precision refinement, quantization, guarded dispatch |
| **`Pipeline` & fusion** | `Pipeline`, `Stage`, `LoopStage`, `pipeline_from_program`, `.precision(...)`, `.precision_report()`, `.arena_plan()`, `.prune_dead_slices(...)`, `.fit_budget(...)`, `.compile_c(...)`, `.compile_opencl(...)`, `.emit_cuda_driver(...)`, `.compile_wasm(...)`, `compile_pipeline`, `emit_pipeline_c`, `fuse_kernels`, `fuse_chain` | Auto-inferred intermediate buffers, checked multi-stage precision lowering, graph-colored zero-alloc C/OpenCL/CUDA/Wasm arenas, ISL demand slicing, checked fusion |
| **`loopty.roofline`** | `analyze_roofline`, `analyze_solver_roofline`, `SolverStage`, `suggest_optimizations`, `HardwareProfile`, `sched.roofline(...)` | 3-layer roofline (algorithmic, ISA pipe, scheduled/Little's Law) & whole-solver Amdahl modeling |
| **`loopty.profiler`** | `calibrate_device`, `profile_kernel`, `inspect_compiler_feedback`, `sched.profile(...)`, CLI `loopty calibrate` | Neutral cached hardware calibration, empirical roofline timing, `nvcc -Xptxas`/`clang -Rpass` parsing |
| **`loopty.contracts`** | `assert_tiled`, `assert_vector_width`, `assert_isa`, `assert_zero_spills`, `assert_max_barriers`, `assert_min_roofline_fraction`, `enforce_contracts`, `check_contracts` | Deterministic offline CI performance regression gates |
| **`loopty.evolve`** | `legal_moves`, `diff_roofline`, `verify_parity`, `EvolutionLedger`, `WorkloadSuite` | Checked schedule exploration, roofline diffing, parity tracking |
| **`loopty.guards`** | `Divisible`, `RangeBound`, `Eq`, `StrideOne`, `All`, `Any`, `Not`, `specialize_when`, `covers_all`, `disjoint` | Guarded fast-path specialization with verified fallback coverage |
| **`loopty.precision`** | `Schedule.precision`, `Pipeline.precision`, `PrecisionReport`, `StagePrecisionReport`, `PrecisionBudgetError`, `recommend_precision`, `select_minimal_precision`, `check_precision_budget`, `dynamic_range_safe`, `trace_precision`, `gamma_n`, `dot_error_bound` | Checked `Real` → target precision refinement, dynamic-range/accumulator-width verification, & stage-by-stage error-budget attribution |
| **`loopty.out_of_core`** | `partition_chunks`, `verify_partition`, `stream_out_of_core`, `OutOfCoreStream`, `VRAMBudgetExceeded` | ISL-checked chunk/halo partitioning & multi-stream out-of-core execution |
| **`loopty.tcb_gate`** | `verify_template_domain_contract`, `DomainContractCertificate`, `UnsupportedTemplateLowering` | Permanent default-deny exact-ISL domain gate for specialized ISA templates |
| **`loopty.tools`** | `inspect`, `check_against_native`, `analyze_schedule`, `assert_perf_budget`, `bench`, `compare_schedules`, `tune`, `trace_launches` | Offline GPU cost model, parity verification, benchmarking, autotuning, launch tracing |
