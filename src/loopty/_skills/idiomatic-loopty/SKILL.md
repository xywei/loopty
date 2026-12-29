---
name: idiomatic-loopty
description: Write, verify, schedule, profile, and compile idiomatic Loopty kernels using the unified 3-concept workflow (@kernel, Schedule, loopty.aot). Use whenever asked to use Loopty to make code faster, accelerate, optimize, speed up, or port Python, NumPy, C, CUDA, OpenCL, or WebAssembly code, or when authoring @kernel code, composing Schedule transforms and presets, addressing regions, diagnosing ISL refusals, tuning rooflines, enforcing performance contracts, building AOT libraries, or deciding whether a pattern needs a new Loopty primitive.
---

# Idiomatic Loopty

Follow [The Zen of Loopty](./zen.md) ([online](https://xywei.github.io/loopty/zen.html)). Keep mathematical specifications minimal and symbolic in `@kernel`, push every machine decision into checked `Schedule` transforms and presets, build self-contained native or WebAssembly artifacts through `loopty.aot`, and never paste ad-hoc `gcc`/`ctypes` C99 glue around a missing compiler primitive.

## 1. The Unified 3-Concept Architecture

Loopty has **exactly three** user-facing concepts (retired `@program`, top-level `Pipeline`, `Scratch`, `when`, and legacy module aliases are gone):

| Concept | Role | Key Capabilities |
| --- | --- | --- |
| **1. `@kernel`** | **The ONLY math frontend** — declarative index-space math running natively on NumPy as the reference oracle | Safe-by-default polyhedral affine loops & reductions (`Arr`, `Fin`, `dims`, `DType`, `Const`, `Where`, `Distinct`); explicit `@kernel(non_polyhedral=True)` opt-in (`NonPolyhedralError` otherwise) for `while`, indirect/ragged indexing, and non-polyhedral sub-calls; **multi-stage sub-`@kernel` calls** with body-local `tmp: Arr[...]` (or `Arr.zeros_like`), `Ragged("fam")`, `complex64`/`complex128`, explicit math anchors (`with region("...")`, `# @label: ...`) |
| **2. `Schedule`** | **Checked execution, region & memory planner** — polyhedral/algebraic transforms, island shaping, multi-stage arena & precision lowering | Checked presets (`preset="cpu_fast" \| "cpu_ragged_csr" \| "cpu_tensor_sweep" \| "cpu_recurrence" \| "gpu_opencl" \| "gpu_cuda" \| "aot_native" \| "aot_wasm"`), Region Addressing, hierarchical `Region` paths & Lineage DAG (`regions()`, `region(...)`, `show_regions()`, `region_lineage()`, `stage_gather`, `chunk_ragged`, `fission`, `hoist_invariant`, `parallelize_disjoint`, `schedule_dynamic`, `double_buffer`, `overlap_comm`, `split_roles`, `on_region`), multi-stage passes (`arena_plan`, `fuse_stages`, `prune_dead_slices`, `fit_budget`, `precision`, `precision_report`, `audit_conditioning`, `equilibrate_edges`, `propagate_layouts`, `overlap_mpi_halo`), ISL/Lean certificates, **`loopy` + `LIRTarget`** direct `loopy -> LIR` lowering & bidirectional `loopy <-> LIR` composition with whole-stage inner-contract proving, and shared `CallPlan` / `.bind()` across Loopy & LIR host kernels |
| **3. `loopty.aot`** | **Self-contained AOT builder** — zero-Python native & WebAssembly distribution | `build_library` (`.so`/`.dylib`/`.a`/`.h` + SHA-256 `manifest.json` + zero-`malloc` `loopty_arena_t`), `build_binary` (standalone C99 executable), `Schedule.build_aot(...)`, `AOTLibrary.load(verify_sha256=True)` (with strict runtime shape/bounds checking), and `AOTExternalCModule` (bundles external C sources with an explicit `"external-c-unverified"` manifest tag — zero ad-hoc `gcc`/`ctypes`/`0o700` harnesses) |

Rules of thumb:
- Put **what** to compute in `@kernel` (parameterize by `dim` with `loopty.ir.dim_generic` whenever writing 1D/2D/3D algorithms).
- Put **how** and **where** to run it in `Schedule` (starting from checked `preset=...` or explicit transforms).
- Keep `@kernel` parameter lists **I/O-only**; declare kernel-local and inter-stage arrays inside the body (`tmp: Arr[Fin[...], T]`) or via `scratch(...)`.
- Ship compiled native/Wasm bundles exclusively through `loopty.aot` (`Schedule.build_aot`, `build_library`, `build_binary`).

## 2. The 5-Step Idiomatic Workflow

Execute these five steps in order. Do not skip directly from writing a kernel to hand-tuning or benchmarking.

### Step 1 — Write a minimal, textbook `@kernel`
- Declare symbolic dimensions with `dims("M K N")`, generic element types with `DType("T", default=Real, kind="floating")` (or `Real` / `Complex` directly), and compile-time flags with `Const[bool]`. Keep mathematical literals plain (`0.5`, `1.0`) rather than hardcoding `np.float32(...)` casts.
- Use typed index spaces (`Fin[n]`, `Ragged("csr")`, `Where[...]`, `Distinct[Fin[m]]`) and generator reductions (`reduce_sum`, `reduce_max`, `reduce_min`, `argmin`, `argmax`).
- Express multi-stage workflows by calling sub-`@kernel`s inside a top-level `@kernel` with body-local intermediates (`mid: Arr[Fin[n], T]`) — never duplicate bodies or invent ad-hoc C drivers.
- Plain `@kernel` stays strictly inside the ISL-decidable quasi-affine (Presburger) fragment and raises `NonPolyhedralError` on `while`, indirect data-dependent indexing, or non-polyhedral sub-calls. Opt in explicitly with `@kernel(non_polyhedral=True)` only when non-polyhedral control/indexing is genuinely required (keeping inner affine phases in plain `@kernel` helpers).
- Mark important non-affine/affine phases cleanly with `with region("name"):` and `# @label: anchor_name` (both are zero-overhead no-ops in NumPy and become first-class hierarchical `RegionHandle`s on `Schedule`).
- Do **not** hand-tile, pack, unroll, hardcode concrete dimensions (like `DIM = 384`), or compute manual flat strides inside `@kernel`.

### Step 2 — Verify natively on NumPy & discharge `IslOracle()`
- Call the `@kernel` directly on small rectangular and edge-case NumPy inputs (including `size == 0`, odd tails, negative values, and `NaN`-filled outputs to prove every output cell is written) and compare against an independent NumPy reference.
- Run `facts = facts_for(knl.term, IslOracle())` (or `decided_facts(knl.term)`) and assert **0 `Status.REFUTED`**.
- For kernels with residual non-Presburger claims, run `lanky check <file.py>`.
- Fix any refuted bound or domain guard *now*, before touching a schedule.

### Step 3 — Calibrate hardware & model the whole solver
- Never tune blind against datasheet guesses. Calibrate the active host once:
  ```sh
  loopty calibrate --target c --suite full --save hw.json
  ```
  or in Python: `dev = loopty.perf.profiler.calibrate_device("c")`.
- Model all solver stages together with `analyze_solver_roofline([SolverStage(...), ...], profile=dev)` to get the Amdahl stage breakdown, DRAM/compute ceilings, ISA pipe gaps, and launch-overhead share.
- Inspect `sched.roofline(profile=dev, shapes=...)` and `sched.suggest_optimizations(profile=dev, shapes=...)` on the dominant stage first.

### Step 4 — Transform via checked `Schedule` presets, regions & passes
- Start from a checked preset on `Schedule` or `@kernel.compile`:
  - CPU: `preset="cpu_fast"`, `"cpu_ragged_csr"`, `"cpu_tensor_sweep"`, `"cpu_recurrence"` (affine `Schedule`s lower through hard-dependency `loopy` into disk-cached C99; non-affine enclosing control flow uses `LIR` strictly as the non-polyhedral glue layer above `loopy` below `TermIR` with `loopy_outline` lowering affine regions).
  - GPU: `preset="gpu_opencl"`, `"gpu_cuda"` (lowers via `loopy`).
  - AOT: `preset="aot_native"`, `"aot_wasm"`.
- Apply checked polyhedral & algebraic transforms on `Schedule`:
  `.batch`, `.split_complex`, `.fold_symmetric`, `.ring_buffer`, `.tile`, `.split`, `.interchange`, `.fuse`, `.fuse_stages`, `.contract`, `.cache_local`, `.running`, `.split_reduce`, `.vectorize`, `.unroll`, `.parallel_for`, `.parallel_reduce`, `.precision`, `.quantize`, `.tile_waterfall`, `.specialize_when`.
- For non-affine/ragged/`while` kernels (`@kernel(non_polyhedral=True)`), shape affine islands and multi-layer execution via Region Addressing, hierarchical `Region` paths & Lineage DAG:
  `sched.show_regions()`, `sched.region("outer/inner")`, `sched.stage_gather(...)`, `sched.chunk_ragged(...)`, `sched.fission(..., at="label")`, `sched.hoist_invariant(...)`, `sched.parallelize_disjoint(...)`, `sched.schedule_dynamic(...)`, `sched.double_buffer(...)`, `sched.overlap_comm(...)`, `sched.split_roles(...)`, `sched.on_region("name", lambda s: ...)`, and inspect `sched.region_lineage()`.
- For multi-stage `@kernel`s, use `Schedule` directly for `sched.arena_plan(sizes=...).verify_disjoint()`, `sched.prune_dead_slices(...)`, `sched.fit_budget(...)`, `sched.precision(...)` / `sched.precision_report()`, `sched.audit_conditioning()` / `sched.equilibrate_edges()`, `sched.propagate_layouts()`, `sched.compile_c(...)`, `sched.compile_opencl(queue, ...)`, `sched.emit_cuda_driver(...)`, `sched.compile_wasm(...)`, and `sched.overlap_mpi_halo(...)`.
- For mathematical derivations (recurrences, Clenshaw, Horner, EFTs, minimax, Clifford), use `loopty.derive` (`derive(knl) | rules.clenshaw(...)`, `.audit()`, `.explain()`) before scheduling.
- When ISL raises `IllegalCast`, `FusionError`, `IllegalStreaming`, `StaleRegionError`, or `PrecisionBudgetError`, **read the counterexample/lineage witness** and fix the schedule or algorithm — never catch and ignore it.

### Step 5 — Compile/AOT, inspect generated code, check parity & enforce CI contracts
- Default host compilation lowers affine schedules through hard-dependency `loopy` (and `LIRTarget` for direct `loopy -> LIR` lowering & arbitrary-depth `loopy <-> LIR` composition with whole-stage inner-contract proving) into persistent disk-cached C99 (`sched.compile("c", preset="cpu_fast")`), with strict Term/Schedule-level C99 readback (`verify_readback="strict"`) and shared `CallPlan` validation (bounded LRU layout lookup + freestanding compiled entry checks on every call). For hot repeated calls, bind buffers once via `bound = compiled.bind(*args)` and swap same-layout arrays zero-copy via `bound(rhs=new_rhs)` or `bound.replace(...)` while keeping address-overlap and value checks active.
- For standalone distribution or downstream packages (zero runtime compiler/Python overhead), build via `sched.build_aot(name=..., output_dir=..., target="native" | "wasm")` or `loopty.aot.build_library([sched1, sched2], ...)` / `build_binary(...)` and load with `AOTLibrary.load(path, verify_sha256=True)`. If legacy external C code must be bundled temporarily alongside verified kernels, wrap it in `AOTExternalCModule` so the manifest explicitly records `"external-c-unverified"`.
- Inspect emitted code and diagnostics: `sched.emit_c()`, `emit_code(sched)`, `loopty.perf.tools.inspect(sched)`, and `inspect_compiler_feedback(sched)`.
- Verify compiled output matches native NumPy: `check_against_native(...)` or `loopty.perf.evolve.verify_parity(...)`.
- Measure real hardware throughput with `sched.profile(inputs, device_profile=dev)` and pin structural invariants in offline CI tests using `sched.enforce_contracts([...])` (`assert_tiled`, `assert_vector_width`, `assert_isa`, `assert_zero_spills`, `assert_max_barriers`, `assert_min_roofline_fraction`) and `loopty.verify.tcb_gate.verify_template_domain_contract(...)`.

## 3. Hard Anti-Pattern Red-Flag Checklist

Stop immediately if you see yourself (or generated code) doing any of these:

- [ ] **Rolling raw `gcc` / `clang` subprocesses, `ctypes.CDLL` harnesses, `0o700` temp-dir compilers, or C99 string templates in downstream repos** → Write a `@kernel` and compile via `Schedule.compile("c", preset=...)` or `loopty.aot.build_library` / `build_binary` (or wrap unavoidable legacy C explicitly via `AOTExternalCModule`).
- [ ] **Using retired `@program`, top-level `Pipeline`/`Stage`/`LoopStage`, `Scratch[...]`, `when(...)`, or 0.15 module paths** → Write multi-stage flows as `@kernel` calling sub-`@kernel`s with body-local `tmp: Arr[...]`, schedule with `Schedule`, and branch with plain Python `if`/`elif`/`else`.
- [ ] **Hand-tiling inside `@kernel` bodies** (e.g., `for mb in Fin[M // 16]: for mi in Fin[16]:`) → Write the untiled domain and call `Schedule.tile` / `.split` / `.tile_waterfall` or apply a checked `preset=...`.
- [ ] **Copy-pasting a kernel to bolt on an epilogue** (bias, residual, activation, post-scale) → Keep small `@kernel`s and compose with `fuse_kernels` / `fuse_chain` / `Schedule.fuse_stages`.
- [ ] **Hardcoding concrete dimensions (`DIM = 384`) or manual flat strides (`i * stride + j`)** → Parameterize with `dims(...)` and typed multi-axis `Arr[Fin[m], Fin[n], T]`; specialize via `Schedule.specialize` or `Schedule.specialize_when`.
- [ ] **Writing `entry_glue` C strings or custom C wrapper loops** → Compose stages in a multi-stage `@kernel` and lower via `Schedule.arena_plan()` + `Schedule.compile(...)` / `Schedule.build_aot(...)` / `Schedule.compile_wasm(...)`.
- [ ] **Bypassing `IslOracle`, swallowing `IllegalCast`/`StaleRegionError`, or skipping `tcb_gate`** → Never silence the checker; discharge `0 REFUTED` and enforce `verify_template_domain_contract` on every specialized template.
- [ ] **Micro-tuning one loop without calibration or an Amdahl solver breakdown** → Run `loopty calibrate` + `analyze_solver_roofline` first so effort targets the real bottleneck.
- [ ] **Ad-hoc manual slicing of a multi-stage workflow** (e.g., forking an encoder for `[CLS]`-only) → Call `Schedule.prune_dead_slices(...)` and let ISL prove what is dead.
- [ ] **Guessing precision, hardcoding `np.float32(...)` in math specs, or guessing out-of-core chunk sizes** → Write `@kernel` specs over `Real` / `DType("T", default=Real, kind="floating")`, lower with checked `Schedule.precision(...)`, and verify chunk partitions / VRAM budgets with `loopty.pipeline.out_of_core`.

## 4. The Primitive-Invention Rule

> **If an optimization or lowering cannot be expressed cleanly as a checked
> transform over a simple mathematical `@kernel`, STOP.**

Do **not** work around a compiler gap by hand-rolling tiled/packed/unrolled kernel code, pasting raw `gcc`/`ctypes` C99 string templates, or disabling verification checks. Instead:

1. Identify the exact missing capability (a schedule cast, layout bijection, region-shaping pass, fusion pattern, guard combinator, or ISA/AOT lowering).
2. Propose or implement it as a reusable, checked Loopty primitive with:
   - explicit ISL / `lanky` obligations (`0 REFUTED`),
   - default-deny `tcb_gate` verification if it adds a backend template, and
   - unit + differential NumPy parity tests.
3. Express the workload cleanly on top of the new primitive.

Every workaround hacks one script; every checked primitive improves the entire compiler.

When you hit a Loopty bug, unexpected ISL refusal, performance cliff, missing primitive, or awkward workaround in a downstream project, switch to the companion **`loopty-contributor`** skill (`loopty skill --contributor` or `loopty.skill_path("loopty-contributor")`) to triage, extract a minimal reproducer, and file an issue or upstream PR.

## 5. Modern Loopty API Quick Reference

| Area | Key APIs | Purpose |
| --- | --- | --- |
| **1. Unified `@kernel` & types** | `@kernel`, `@kernel(non_polyhedral=True)`, `NonPolyhedralError`, `Arr`, `Fin`, `dims`, `DType`, `Const`, `Real`, `Complex`, `Ragged("fam")`, `Where`, `Distinct`, `name: Arr[...]` (body local), `scratch(...)`, `region("name")`, `# @label: ...`, `reduce_sum`/`max`/`min`, `argmin`/`argmax`, `while_bounded`, `loopty.ir.dim_generic` | Single I/O-only math frontend (safe-by-default polyhedral, explicit opt-in for `while`/indirect/ragged) with native NumPy reference execution |
| **2. `Schedule` transforms & presets** | `Schedule`, `preset="cpu_fast"\|"cpu_ragged_csr"\|"cpu_tensor_sweep"\|"cpu_recurrence"\|"gpu_opencl"\|"gpu_cuda"\|"aot_native"\|"aot_wasm"`, `.batch`, `.split_complex`, `.fold_symmetric`, `.ring_buffer`, `.tile`, `.split`, `.interchange`, `.fuse`, `.fuse_stages`, `.contract`, `.cache_local`, `.running`, `.split_reduce`, `.vectorize`, `.unroll`, `.on_groups`, `.on_items`, `.parallel_for`, `.parallel_reduce`, `.precision`, `.precision_report`, `.quantize`, `.tile_waterfall`, `.specialize_when`, `.compile`, `.compile_c`, `.bind`, `.replace`, `.compile_opencl`, `.compile_cuda`, `.emit_cuda_driver`, `.compile_wasm`, `.facts`, `.launch`, `LIRTarget` | Checked polyhedral, algebraic, precision, quantization, and multi-target transforms; `loopy` + `LIRTarget` lower affine pieces directly into `LIR` / disk-cached C99 / GPU with shared `CallPlan` / `.bind()` dispatch |
| **2b. Regions, lineage & multi-stage `Schedule`** | `.regions()`, `.region("outer/inner")`, `.show_regions()`, `.region_lineage()`, `.stage_gather(...)`, `.chunk_ragged(...)`, `.fission(...)`, `.hoist_invariant(...)`, `.parallelize_disjoint(...)`, `.schedule_dynamic(...)`, `.double_buffer(...)`, `.overlap_comm(...)`, `.split_roles(...)`, `.on_region(...)`, `.arena_plan(...)`, `.prune_dead_slices(...)`, `.fit_budget(...)`, `.audit_conditioning(...)`, `.equilibrate_edges(...)`, `.propagate_layouts(...)`, `.overlap_mpi_halo(...)`, `fuse_kernels`, `fuse_chain` | Hierarchical region addressing & lineage DAG, multi-layer `LIRSchedule` transforms, `loopy <-> LIR` composition with inner-contract proving, graph-colored zero-`malloc` arenas, ISL demand slicing, budget fitting, and overlapped MPI halo execution |
| **3. `loopty.aot`** | `loopty.aot.build_library`, `loopty.aot.build_binary`, `Schedule.build_aot`, `AOTKernelSpec`, `AOTBuildArtifact`, `AOTBuildManifest`, `AOTLibrary.load`, `AOTArena`, `AOTExternalCModule`, `AOTExternalCFunc` | Self-contained zero-Python `.so`/`.a`/`.h`/binary/Wasm builds with SHA-256 manifests, strict runtime buffer-bounds checking, and explicit `"external-c-unverified"` external C tagging |
| **Derivations (`loopty.derive`)** | `derive`, `rules`, `Derivation`, `.audit()`, `.explain()`, `.schedule()` | Proof-checked algebraic derivations (Clenshaw, Horner, recurrences, EFTs, minimax, Clifford) |
| **Roofline, profiler & contracts (`loopty.perf`, `loopty.verify`)** | `loopty.perf.roofline` (`analyze_roofline`, `analyze_solver_roofline`, `SolverStage`), `loopty.perf.profiler` (`calibrate_device`, `inspect_compiler_feedback`, `loopty calibrate`), `loopty.perf.evolve` (`legal_moves`, `verify_parity`), `loopty.perf.tools` (`inspect`, `check_against_native`, `bench`, `tune`), `loopty.verify.contracts` (`assert_tiled`, `assert_zero_spills`, `assert_max_barriers`, `enforce_contracts`), `loopty.verify.tcb_gate` (`verify_template_domain_contract`), `loopty.pipeline.out_of_core` (`partition_chunks`, `stream_out_of_core`) | Calibrated hardware modeling, empirical profiling, parity checks, deterministic CI contracts, TCB domain gates, and verified out-of-core streaming |
