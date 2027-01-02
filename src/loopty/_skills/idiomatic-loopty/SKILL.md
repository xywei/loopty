---
name: idiomatic-loopty
description: Write, verify, schedule, profile, and compile idiomatic Loopty kernels using the unified 3-concept workflow (@kernel, Schedule, loopty.aot) and typed @loopty.foreign FFI. Use whenever asked to use Loopty to make code faster, accelerate, optimize, speed up, or port Python, NumPy, C, CUDA, OpenCL, or WebAssembly code, or when authoring @kernel code at the mathematically natural kernel boundary, composing Schedule transforms and presets, addressing regions, diagnosing ISL refusals, tuning rooflines, enforcing performance contracts, calling external C/Fortran libraries via @loopty.foreign, building AOT libraries, or deciding whether a pattern needs a new Loopty primitive.
---

# Idiomatic Loopty

Follow [The Zen of Loopty](./zen.md) ([online](https://xywei.github.io/loopty/zen.html)). Author each `@kernel` at its **mathematically natural boundary**, push every machine decision into checked `Schedule` transforms and presets, bind external C/Fortran libraries via typed `@loopty.foreign` (`LIRForeignCall`), build self-contained native or WebAssembly artifacts through `loopty.aot`, and never paste ad-hoc `gcc`/`ctypes` C99 glue around a missing compiler primitive.

## Start here: the check loop

Write the kernel, say what it computes, and let Loopty check both. Save this as `row_offsets.py`:

```python
from __future__ import annotations

import numpy as np

from loopty import Arr, Fin, Nat, Schedule, kernel


@kernel
def row_offsets(count: Arr[Fin[n], Nat], start: Arr[Fin[n + 1], Nat]) -> (
    (start[0] == 0) & all(start[r + 1] == start[r] + count[r] for r in Fin[n])
):
    """Where each row of a sparse matrix starts."""
    start[0] = 0
    for r in count.dom:
        start[r + 1] = start[r] + count[r]


plan = Schedule(row_offsets, target="c").split(row_offsets.r, 4)


def example_inputs():
    return {"count": np.array([3, 0, 2, 5, 1]), "start": np.zeros(6, dtype=np.int64)}
```

The return annotation is the **claim**: what is true of the arrays when the kernel returns. Two commands check the file:

```sh
loopty check row_offsets.py   # does the claim hold, and is the schedule legal?
loopty run row_offsets.py     # compile the schedule and compare it with the NumPy run
```

### Five rules

1. **State the claim first.** Write the `->` line before the body. Without it, `loopty check` only says that the kernel is legal: reads and writes stay in bounds and run in a valid order. A kernel that adds where it should multiply passes. Where a claim is awkward to write, compare the kernel with an independent NumPy expression in a test.
2. **Check after every edit.** Run both commands after each change to the kernel, the claim or the schedule. Change one thing at a time.
3. **Done means both commands exit 0, and you have read the rows.** `loopty check` exits 1 when something is false. It exits 0 when a question is still open. Run `loopty check --table row_offsets.py`: a row that reads `assumed` is a question nobody answered, and a claim that reads `tested` was only tried on a few inputs. `loopty run` exits 0 too when it ran nothing, because the file has no `example_inputs()` or the target is missing here. Look for its row `the scheduled run of ... agrees with the native run`.
4. **Never buy a pass.** Do not weaken or delete the claim, widen a tolerance, or add `.assume(...)`, `waive(...)`, `waive_reason=` or `strict=False` to silence a check. An assumption belongs in the code only if the problem really has it, and then you say so. If a row stays open, stop and report it: which row, what it says, and what you tried.
5. **Show that the claim has teeth.** Break the body on purpose, and check again. With `count[0]` in place of `count[r]`, the check has to exit 1:

   ```text
   row_offsets (start[0] == 0 and (forall r in Fin(n). start[r + 1] == start[r] + count[r])) is false: it breaks at input = example_inputs().
   ```

   Then put the body back. If the broken kernel passes, the claim says too little.

   `loopty check --teeth row_offsets.py` does more of this for you. It changes the kernel in small ways and lists the changes that each claim and each `test_*` function rejects. Read two parts of it: a claim marked `NO TEETH` rejected none of them, and `Blind spots` are wrong kernels that nothing in the file rejects.

### Read a failed check

| What you see | What it means | What to do |
| --- | --- | --- |
| The claim `is false: it breaks at input = ...` | The kernel ran on that input, and the claim did not hold. | Work that input out by hand. Then fix the body, or the claim if it says the wrong thing. |
| `... is in bounds ... is false: ... except [a0=0, a1=0] at [k=0, m=1, n=1]` | At these sizes the kernel touches a cell the array does not have. `a0`, `a1` are its indices. | Fix the loop's range or the array's type. |
| `IllegalCast`, with a `Witness:` line | The schedule step would run two iterations in the wrong order, and here are the two. | Read the `Fix:` line, and change the schedule. On `row_offsets`, `.parallel_for(row_offsets.r)` is refused this way: each row needs the one before it. |
| `assumed`, on *the traced term computes what the body computes* | The body did not run on NumPy, so nothing compared it with what was checked. | Call the kernel on `example_inputs()` to see the error. A common cause is a size from `dims(...)` used as a value in the body. Write `y.dom.size` there. |
| `could not be imported` | The file raised an error, a refused schedule included. | Read the last lines of the message. |

## 1. The Unified 3-Concept Architecture

Loopty has **exactly three** user-facing concepts (retired `@program`, top-level `Pipeline`, `Stage`, `Scratch`, `when`, and legacy module aliases are gone):

| Concept | Role | Key Capabilities |
| --- | --- | --- |
| **1. `@kernel`** *(+ `@loopty.foreign`, `@loopty.stage`)* | **The ONLY math frontend** — declarative index-space math running natively on NumPy as the reference oracle | Safe-by-default polyhedral affine loops & reductions (`Arr`, `Fin`, `MultiFin` / `unroll_dim` / `unroll_sum` / `stencil_offsets` in `loopty.ir.dim_generic` for 1D/2D/3D, `dims`, `DType` incl. `kind="real_or_complex"`, `Const[bool\|int\|str]` with zero-branch elimination & `Term.set_aside`, nullable `Optional[Arr[...]]` / `Arr[...] \| None`, `Where`, `Distinct`, trace-time unbound `Fin[d]` rejection); explicit `@kernel(non_polyhedral=True)` opt-in (`NonPolyhedralError` otherwise) for `while`, `break`/`continue`/early `return`/short-circuit `if` (`LIRBreak`/`LIRContinue`/`LIRReturn`/`LIRIf`), `local_scratch(...)`, generic `Real\|Complex` (`complex64`/`complex128`), `csr_find`/`csr_segment_for`, indirect/ragged indexing, non-polyhedral sub-calls, and typed external C/Fortran FFI (`@loopty.foreign` -> `LIRForeignCall` with declared `reads`/`writes`/`in_out`, C/F layouts, `thread_safe`/`pure`, compiled entry checks, and `"external-ffi-unverified"` provenance); **multi-stage sub-`@kernel` calls** with body-local `tmp: Arr[...]`, `Ragged("fam")`, checked `loopty.linalg` & `loopty.special` primitives, and explicit math anchors (`with region("...")`, `# @label: ...`) |
| **2. `Schedule`** *(+ `StageBundle`)* | **Checked execution, region & memory planner** — polyhedral/algebraic transforms, island shaping, multi-stage arena & precision lowering | Checked presets (`preset="cpu_fast" \| "cpu_ragged_csr" \| "cpu_tensor_sweep" \| "cpu_recurrence" \| "gpu_opencl" \| "gpu_cuda" \| "aot_native" \| "aot_wasm"`), tail-peeling (`tile/split(..., tail="peel"\|"guard")`), RHS batching (`batch(n_rhs, ...)` + `parallelize(...)`), composable `with_epilogue` / `with_prologue` / `scale_output`, scoped `with_ftz("on"\|"off"\|"auto")`, opt-in target-validated `with_compiler_hint(...)` (`CompilerQuirkSpec`), Region Addressing, hierarchical `Region` paths & Lineage DAG (`regions()`, `region(...)`, `show_regions()`, `region_lineage()`, `stage_gather`, `chunk_ragged`, `fission`, `hoist_invariant`, `parallelize_disjoint`, `schedule_dynamic`, `double_buffer`, `overlap_comm`, `split_roles`, `on_region`), multi-stage passes (`arena_plan`, `fuse_stages`, `prune_dead_slices`, `fit_budget`, `precision`, `precision_report`, `audit_conditioning`, `equilibrate_edges`, `propagate_layouts`, `overlap_mpi_halo`), ISL/Lean certificates, **`loopy` + `LIRTarget`** direct `loopy -> LIR` lowering & bidirectional `loopy <-> LIR` composition with whole-stage inner-contract proving, single-`cc` target-polymorphic `StageBundle` (`StageSpec`, `StageBundle.from_specs`, `StageBundle.for_target`, `StageBundle.for_params`, public `.written_names`/`.param_names`/`.contract`) / `@loopty.stage` / `LIRSchedule` / `LIRKernelCall` / `LIRForeignCall` `.so` compilation, `loopty.runtime.set_num_threads`, opt-in parity-gated `loopty.perf.quirks`, and shared `CallPlan` / `.bind()` across Loopy, LIR, StageBundle, and foreign host kernels |
| **3. `loopty.aot`** | **Self-contained AOT builder** — zero-Python native & WebAssembly distribution | `build_library` (`.so`/`.dylib`/`.a`/`.h` + SHA-256 `manifest.json` + zero-`malloc` `loopty_arena_t`), `build_binary` (standalone C99 executable), `Schedule.build_aot(...)`, `AOTLibrary.load(verify_sha256=True)` (with strict runtime shape/bounds checking), and `AOTExternalCModule` (bundles external C sources with an explicit `"external-c-unverified"` manifest tag — callable from `@loopty.foreign` with zero ad-hoc `gcc`/`ctypes`/`0o700` harnesses) |

Rules of thumb:
- Put **what** to compute in `@kernel` (parameterize by `dim` with `loopty.ir.dim_generic` whenever writing 1D/2D/3D algorithms).
- Put **how** and **where** to run it in `Schedule` (starting from checked `preset=...` or explicit transforms).
- Keep `@kernel` parameter lists **I/O-only**; declare kernel-local and inter-stage arrays inside the body (`tmp: Arr[Fin[...], T]`) or via `scratch(...)`.
- Ship compiled native/Wasm bundles exclusively through `loopty.aot` (`Schedule.build_aot`, `build_library`, `build_binary`).

## 2. Author at the Mathematically Natural Kernel Boundary

A `@kernel` boundary should follow **mathematical structure**, never compiler or target plumbing:

- **Mathematically natural boundary**: one coherent PDE, linear-algebra, spectral, or quadrature operator (e.g., a contraction, stencil sweep, translation operator, or multi-stage block with body-local intermediates).
- **Engineering-imposed boundary (anti-pattern)**:
  - Cloning one operator into `_cpu`, `_gpu`, `_tiled`, `_tail`, `_fp16`, `_batch`, `_even`, `_odd`, or `_box_scale` variants.
  - Shattering one natural operator into 8–15 LOC `zero`/`copy`/`pack`/`unpack`/`scale` splinter kernels orchestrated by Python loops.
  - Dropping to `ctypes.CDLL` or Python `ThreadPoolExecutor` around external C/Fortran routines.

Follow three concrete boundary rules:
1. **One mathematical `@kernel`, many `Schedule`s**: write ONE untiled, dimension- and precision-polymorphic (`Real` / `Complex` / `DType(..., kind="real_or_complex")`, `MultiFin` / `unroll_dim` / `unroll_sum` / `stencil_offsets` for 1D/2D/3D) `@kernel`, using `Const[bool | int | str]` and nullable `Optional[Arr[...]]` / `Arr[...] | None` for compile-time flags and optional buffers (dead-branch eliminated in both polyhedral and non-polyhedral LIR; absent optional arrays drop from the C signature and dead-in-`Const`-branch arrays are recorded in `Term.set_aside`). Move tiling, tail peeling, vectorization, batching, epilogues/prologues, complex/symmetry splitting, precision lowering, FTZ, compiler hints, OpenMP, and CPU-vs-GPU targeting into `Schedule` (`.tile(..., tail="peel")`, `.split(..., tail="peel")`, `.tile_waterfall`, `.specialize_when`, `.batch(n_rhs, ...)`, `.parallelize(...)`, `.with_epilogue`, `.with_prologue`, `.scale_output`, `.split_complex`, `.fold_symmetric`, `.precision`, `.with_ftz()`, `.with_compiler_hint(...)`, `.parallel_for`, `preset="cpu_fast" | "gpu_opencl" | "gpu_cuda"`). Never bake `_1d`/`_2d`/`_3d`, `_tiled`, `_tail`, `_cpu`, or `_gpu` into `@kernel` bodies.
2. **Compose sequential stages in one compiled `.so`**: express multi-stage flows as sub-`@kernel` calls inside a top-level `@kernel` (body-local `tmp: Arr[...]`), `@loopty.stage`, target-polymorphic `StageBundle` (`StageSpec`, `StageBundle.from_specs`, `StageBundle.for_target`, `StageBundle.for_params` with canonical shared LRU caching, 1 `cc` invocation, shared `arena_plan()`, `.bind()`, and public `.written_names`/`.param_names`/`.contract`), or `LIRSchedule` / `LIRKernelCall` single-`.so` stages so arena coloring, fusion, and OpenMP loops stay inside native code — never drive micro-kernels from Python loops or hand-roll `@lru_cache` target tables.
3. **Call external C/Fortran libraries via `@loopty.foreign` (`LIRForeignCall`)**: for BLAS/LAPACK (`dgemm_`), FFTW, external `.so` libraries, or `AOTExternalCModule` helpers, declare a typed contract with `@loopty.foreign(symbol=..., library=..., abi="c" | "fortran", reads=..., writes=..., in_out=..., thread_safe=..., pure=...)` and invoke it from `@kernel(non_polyhedral=True)` (or directly via `compile_foreign_func` / `.bind()`). Loopty generates C99 trampolines, compiled shape/contiguity/aliasing entry checks, OpenMP parallelization (`thread_safe=True`), invariant hoisting (`pure=True`), and honest `"external-ffi-unverified"` provenance — replacing hand-written `ctypes.CDLL` and `ThreadPoolExecutor` glue.

If Loopty prevents you from keeping a mathematically natural boundary without splintering or cloning kernels, treat it as an upstream DevEx gap and switch to **`loopty-contributor`** (see Section 5).

## 3. The 5-Step Idiomatic Workflow

Execute these five steps in order. Do not skip directly from writing a kernel to hand-tuning or benchmarking.

### Step 1 — Write a minimal, textbook `@kernel`
- Declare symbolic dimensions with `dims("M K N")` (it returns a tuple, so one name is `(n,) = dims("n")`), generic element types with `DType("T", default=Real, kind="floating")` (or `kind="real_or_complex"` for generic `Real | Complex` / `complex64` / `complex128`), compile-time flags with `Const[bool | int | str]`, and nullable array parameters with `Optional[Arr[...]] = None` / `Arr[...] | None = None` (dead-branch eliminated on `knl.specialize(w=None)` / `w=False` with absent pointers dropped and fail-closed runtime guards; `Term.set_aside` covers dead-in-`Const`-branch arrays). Keep mathematical literals plain (`0.5`, `1.0`) rather than hardcoding `np.float32(...)` casts.
- **Dimension-generic 1D/2D/3D authoring (`loopty.ir.dim_generic`)**: write ONE `@kernel` parameterized by `dim: Const[int]` using `Arr[MultiFin(dim, n), T]`, `MultiFin.loop(dim, arr.shape)` / `MultiFin.of(arr)` (real nested Presburger loops), `unroll_dim` / `unroll_sum` / `unroll_prod` / `unroll_reduce` / `unroll_axes` (dtype-preserving compile-time unrolling), and `stencil_offsets` / `axis_offset` / `nd_shift` / `nd_in_bounds` / `nd_is_interior` (0 `REFUTED` ISL stencil bounds).
- Use typed index spaces (`Fin[n]` — unbound `Fin[d]` bounds are rejected immediately at trace time — `Ragged("csr")`, `Where[...]`, `Distinct[Fin[m]]`) and generator reductions (`reduce_sum`, `reduce_max`, `reduce_min`, `argmin`, `argmax`).
- **Concrete-int loop rule (`Fin[k]` vs `Fin.loop(k)` vs `Fin.unrolled(k)`)**: `Fin[k]` with a concrete Python `int` **unrolls at trace time** (duplicating statements, triggering `PerformanceWarning` on large counts, and risking ISL op-quota blowup). Always use **`Fin.loop(k)`** for fixed-count loops (e.g. SIMD `vec_w=8/16`, fixed-step recurrences) to keep a single compact, vectorizable IR loop; use **`Fin.unrolled(k)`** only for tiny counts where the body needs `i` as a Python `int`; keep `Fin[n]` for symbolic `Dim` bounds.
- Express multi-stage workflows by calling sub-`@kernel`s inside a top-level `@kernel` with body-local intermediates (`mid: Arr[Fin[n], T]`) or `@loopty.stage` / `StageBundle` — never duplicate bodies or invent ad-hoc C drivers.
- Plain `@kernel` stays strictly inside the ISL-decidable quasi-affine (Presburger) fragment and raises `NonPolyhedralError` on `while`, indirect data-dependent indexing, or non-polyhedral sub-calls. Opt in explicitly with `@kernel(non_polyhedral=True)` only when non-polyhedral control/indexing is genuinely required (using `local_scratch(...)` for thread-private stack buffers, `break`/`continue`/early `return`/short-circuit `if` via `LIRBreak`/`LIRContinue`/`LIRReturn`/`LIRIf` with automatic dynamic-buffer cleanup and parallel-loop return rejection, `csr_find`/`csr_segment_for` for CSR lookup, and checked `loopty.linalg` / `loopty.special` primitives, while keeping inner affine phases in plain `@kernel` helpers).
- Mark important non-affine/affine phases cleanly with `with region("name"):` and `# @label: anchor_name` (both are zero-overhead no-ops in NumPy and become first-class hierarchical `RegionHandle`s on `Schedule`).
- Do **not** hand-tile, pack, unroll, hardcode concrete dimensions (like `DIM = 384`), or compute manual flat strides inside `@kernel`.

### Step 2 — Verify natively on NumPy & discharge `IslOracle()`
- Call the `@kernel` directly on small rectangular and edge-case NumPy inputs (including `size == 0`, odd tails, negative values, and `NaN`-filled outputs to prove every output cell is written) and compare against an independent NumPy reference.
- Run `facts = decided_facts(knl.term)` and assert **0 `Status.REFUTED`**. (`facts_for(knl.term)` only states the claims. It decides nothing.)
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
- Start from a checked preset. It is an argument of `compile`, on a `Schedule` or a kernel: `Schedule(knl).compile(preset="cpu_fast")`.
  - CPU: `preset="cpu_fast"`, `"cpu_ragged_csr"`, `"cpu_tensor_sweep"`, `"cpu_recurrence"` (affine `Schedule`s lower through hard-dependency `loopy` into disk-cached C99; non-affine enclosing control flow uses `LIR` strictly as the non-polyhedral glue layer above `loopy` below `TermIR` with `loopy_outline` lowering affine regions).
  - GPU: `preset="gpu_opencl"`, `"gpu_cuda"` (lowers via `loopy`).
  - AOT: `preset="aot_native"`, `"aot_wasm"`.
- Apply checked polyhedral & algebraic transforms on `Schedule`:
  `.batch(n_rhs, ...)` (or `.batch("rhs", K, ...)`), `.parallelize`, `.with_epilogue`, `.with_prologue`, `.scale_output`, `.split_complex`, `.fold_symmetric`, `.ring_buffer`, `.tile(..., tail="peel" | "guard")`, `.split(..., tail="peel" | "guard")`, `.interchange`, `.fuse`, `.fuse_stages`, `.contract`, `.cache_local`, `.running`, `.split_reduce`, `.vectorize`, `.unroll`, `.parallel_for`, `.parallel_reduce`, `.precision`, `.quantize`, `.with_ftz("on" | "off" | "auto")`, `.with_compiler_hint(...)`, `.tile_waterfall`, `.specialize_when`.
- For non-affine/ragged/`while` kernels (`@kernel(non_polyhedral=True)`), shape affine islands and multi-layer execution via Region Addressing, hierarchical `Region` paths & Lineage DAG:
  `sched.show_regions()`, `sched.region("outer/inner")`, `sched.stage_gather(...)`, `sched.chunk_ragged(...)`, `sched.fission(..., at="label")`, `sched.hoist_invariant(...)`, `sched.parallelize_disjoint(...)`, `sched.schedule_dynamic(...)`, `sched.double_buffer(...)`, `sched.overlap_comm(...)`, `sched.split_roles(...)`, `sched.on_region("name", lambda s: ...)`, and inspect `sched.region_lineage()`.
- For multi-stage `@kernel`s or mixed `Schedule` / `LIRSchedule` / `ForeignFunc` / `AOTExternalCModule` stages, use target-polymorphic `StageBundle` (`StageBundle.from_specs`, `StageSpec`, `StageBundle.for_target`, `StageBundle.for_params`, 1 `cc` invocation, shared LRU cache with zero user-array retention, `arena_plan()`, `.bind()`, public `.written_names`/`.param_names`/`.contract`) / `@loopty.stage` or `Schedule` directly for `sched.arena_plan(sizes=...).verify_disjoint()`, `sched.prune_dead_slices(...)`, `sched.fit_budget(...)`, `sched.precision(...)` / `sched.precision_report()`, `sched.audit_conditioning()` / `sched.equilibrate_edges()`, `sched.propagate_layouts()`, `sched.compile_c(...)`, `sched.compile_opencl(queue, ...)`, `sched.emit_cuda_driver(...)`, `sched.compile_wasm(...)`, and `sched.overlap_mpi_halo(...)`. Control OpenMP thread counts at runtime via `loopty.runtime.set_num_threads(n)`.
- For mathematical derivations (recurrences, Clenshaw, Horner, EFTs, minimax, Clifford), use `loopty.derive` (`derive(knl) | rules.clenshaw(...)`, `.audit()`, `.explain()`) before scheduling.
- When ISL raises `IllegalCast`, `FusionError`, `IllegalStreaming`, `StaleRegionError`, or `PrecisionBudgetError`, **read the counterexample/lineage witness** and fix the schedule or algorithm — never catch and ignore it.

### Step 5 — Compile/AOT, inspect generated code, check parity & enforce CI contracts
- Default host compilation lowers affine schedules through hard-dependency `loopy` (and `LIRTarget` for direct `loopy -> LIR` lowering & arbitrary-depth `loopy <-> LIR` composition with whole-stage inner-contract proving) into persistent disk-cached C99 (`sched.compile("c", preset="cpu_fast")`), with strict Term/Schedule-level C99 readback (`verify_readback="strict"`) and shared `CallPlan` validation (bounded LRU layout lookup + freestanding compiled entry checks on every call). For hot repeated calls, bind buffers once via `bound = compiled.bind(*args)` and swap same-layout arrays zero-copy via `bound(rhs=new_rhs)` or `bound.replace(...)` while keeping address-overlap and value checks active.
- For standalone distribution or downstream packages (zero runtime compiler/Python overhead), build via `sched.build_aot(name=..., output_dir=..., target="native" | "wasm")` or `loopty.aot.build_library([sched1, sched2], ...)` / `build_binary(...)` and load with `AOTLibrary.load(path, verify_sha256=True)`. If legacy external C code must be bundled temporarily alongside verified kernels, wrap it in `AOTExternalCModule` so the manifest explicitly records `"external-c-unverified"`.
- Inspect emitted code and diagnostics: `sched.emit_c()`, `emit_code(sched)`, `loopty.perf.tools.inspect(sched)`, and `inspect_compiler_feedback(sched)`.
- Verify compiled output matches native NumPy: `check_against_native(...)` or `loopty.perf.evolve.verify_parity(...)`.
- Measure real hardware throughput with `sched.profile(inputs, device_profile=dev)`, attach opt-in backend hints via `sched.with_compiler_hint(...)` (`CompilerQuirkSpec`, target-validated & provenance-tagged) and evaluate them with `loopty.perf.quirks.benchmark_quirks(...)` / `QuirkReport.apply_best(...)` (parity-gated ABBA harness for e.g. `c_ivdep_pragma`, `c_restrict_aligned`, `c_funroll_loops`, `c_ftz_daz`, `ptxas_cutlass_symbol`, `cuda_launch_bounds`, `cuda_restrict_ptrs`, `ptxas_maxrregcount`), and pin structural invariants in offline CI tests using `sched.enforce_contracts([...])` (`assert_tiled`, `assert_vector_width`, `assert_isa`, `assert_zero_spills`, `assert_max_barriers`, `assert_min_roofline_fraction`) and `loopty.verify.tcb_gate.verify_template_domain_contract(...)`.

## 4. Hard Anti-Pattern Red-Flag Checklist

Stop immediately if you see yourself (or generated code) doing any of these:

- [ ] **Writing `for i in Fin[16]:` (or any non-trivial concrete `int` count)** → `Fin[k]` trace-unrolls concrete ints, bloats IR, and can blow ISL op quota; use **`Fin.loop(k)`** to keep one real IR loop (or **`Fin.unrolled(k)`** for tiny counts explicitly needing a Python `int`).
- [ ] **Cloning one operator for `_1d`/`_2d`/`_3d`/`_cpu`/`_gpu`/`_tiled`/`_tail`/`_fp16`/`_batch`/`_even`/`_odd`/`_box_scale`, or shattering it into 8–15 LOC `zero`/`copy`/`pack`/`unpack` splinter kernels** → Keep ONE mathematically natural `@kernel` using `MultiFin` / `unroll_dim` / `unroll_sum` / `stencil_offsets` (`loopty.ir.dim_generic`) and `Optional[Arr[...]]` / `Arr[...] | None`, move target/tiling/precision/batching/symmetry into `Schedule`, and compose stages into a single `.so` via `StageBundle.from_specs` / `StageBundle.for_params` or multi-stage `@kernel` / `LIRSchedule` / `LIRKernelCall`.
- [ ] **Rolling raw `gcc`/`clang` subprocesses, `ctypes.CDLL` harnesses, `ThreadPoolExecutor` FFI loops, `0o700` temp-dir compilers, or C99 string templates in downstream repos** → Write a `@kernel` compiled via `Schedule` / `loopty.aot`, or bind genuine external C/Fortran libraries (`dgemm_`, LAPACK, external `.so`, `AOTExternalCModule`) with typed `@loopty.foreign` (`LIRForeignCall`).
- [ ] **Using retired `@program`, top-level `Pipeline`/`Stage`/`LoopStage`, `Scratch[...]`, `when(...)`, or 0.15 module paths** → Write multi-stage flows as `@kernel` calling sub-`@kernel`s with body-local `tmp: Arr[...]`, schedule with `Schedule`, and branch with plain Python `if`/`elif`/`else`.
- [ ] **Hand-tiling inside `@kernel` bodies** (e.g., `for mb in Fin[M // 16]: for mi in Fin[16]:`) → Write the untiled domain and call `Schedule.tile` / `.split` / `.tile_waterfall` or apply a checked `preset=...`.
- [ ] **Copy-pasting a kernel to bolt on an epilogue or prologue** (bias, residual, activation, post-scale, fp16 unpack) → Use `Schedule.with_epilogue` / `.with_prologue` / `.scale_output`, or compose small `@kernel`s with `fuse_kernels` / `fuse_chain` / `Schedule.fuse_stages` / `StageBundle`.
- [ ] **Hardcoding concrete dimensions (`DIM = 384`) or manual flat strides (`i * stride + j`)** → Parameterize with `dims(...)` and typed multi-axis `Arr[Fin[m], Fin[n], T]`; specialize via `Schedule.specialize` or `Schedule.specialize_when`.
- [ ] **Writing `entry_glue` C strings or custom C wrapper loops** → Compose stages in a multi-stage `@kernel` and lower via `Schedule.arena_plan()` + `Schedule.compile(...)` / `Schedule.build_aot(...)` / `Schedule.compile_wasm(...)`.
- [ ] **Bypassing `IslOracle`, swallowing `IllegalCast`/`StaleRegionError`, or skipping `tcb_gate`** → Never silence the checker; discharge `0 REFUTED` and enforce `verify_template_domain_contract` on every specialized template.
- [ ] **Micro-tuning one loop without calibration or an Amdahl solver breakdown** → Run `loopty calibrate` + `analyze_solver_roofline` first so effort targets the real bottleneck.
- [ ] **Ad-hoc manual slicing of a multi-stage workflow** (e.g., forking an encoder for `[CLS]`-only) → Call `Schedule.prune_dead_slices(...)` and let ISL prove what is dead.
- [ ] **Guessing precision, hardcoding `np.float32(...)` in math specs, or guessing out-of-core chunk sizes** → Write `@kernel` specs over `Real` / `DType("T", default=Real, kind="floating")`, lower with checked `Schedule.precision(...)` / `PrecisionBudget`, lint cancellation via `loopty.lint_numerics`, and verify chunk partitions / VRAM budgets with `loopty.pipeline.out_of_core`.
- [ ] **Stacking runtime value-guessing sentinels, per-call Python/ISL evaluators, or ad-hoc per-case `if`-guard chains** → Push checks to **compile-time ISL/IR/C99 codegen** (`isl_codegen`, compiled C99 bounds/entry checks, exact IR written slices, single declarative registries). If a patching layer exceeds ~1,200 LOC or accumulates 3+ fixes on the same mechanism, stop patching and redesign it cleanly.

## 5. The Primitive-Invention Rule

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

## 6. Modern Loopty API Quick Reference

| Area | Key APIs | Purpose |
| --- | --- | --- |
| **1. Unified `@kernel` & types** | `@kernel`, `@kernel(non_polyhedral=True)`, `NonPolyhedralError`, `Arr`, `Fin`, `dims`, `DType` (`kind="floating"\|"real_or_complex"`), `Const[bool\|int\|str]`, `Optional[Arr[...]]` / `Arr[...] \| None`, `Term.set_aside`, `Real`, `Complex`, `Ragged("fam")`, `Where`, `Distinct`, `name: Arr[...]` (body local), `scratch(...)`, `local_scratch(...)`, `LIRBreak`/`LIRContinue`/`LIRReturn`/`LIRIf`, `csr_find`/`csr_segment_for`, `region("name")`, `# @label: ...`, `reduce_sum`/`max`/`min`, `argmin`/`argmax`, `while_bounded`, `loopty.ir.dim_generic` (`MultiFin`, `unroll_dim`, `unroll_sum`, `unroll_prod`, `unroll_reduce`, `unroll_axes`, `stencil_offsets`, `axis_offset`, `nd_shift`, `nd_in_bounds`, `nd_is_interior`) | Single I/O-only math frontend (safe-by-default polyhedral, 1D/2D/3D dim-generic helpers, nullable optional arrays with dead-branch elimination, trace-time unbound `Fin[d]` checks, explicit opt-in for `while`/`break`/`continue`/early `return`/short-circuit `if`/`local_scratch`/CSR/indirect/ragged) with native NumPy reference execution |
| **1b. Typed C/Fortran FFI** | `@loopty.foreign(symbol=..., library=..., abi="c"\|"fortran", reads=..., writes=..., in_out=..., thread_safe=..., pure=...)`, `ForeignFunc`, `LIRForeignCall`, `loopty.backends.foreign_ffi.compile_foreign_func` | First-class typed FFI contracts for BLAS/LAPACK, external `.so`s, and `AOTExternalCModule` with C/F contiguity & aliasing entry checks, OpenMP/hoisting legality, `CallPlan`/`.bind()`, and `"external-ffi-unverified"` provenance |
| **1c. Checked scientific math (`loopty.linalg`, `loopty.special`)** | `loopty.linalg` (`small_lu_solve`, `small_inv`, `small_cholesky_solve`, `small_rrqr_id`), `loopty.special` (`barycentric_lagrange_val_deriv`, `piecewise_chebyshev_eval`, `solid_harmonics`, `miller_sph_bessel`, `hankel_01`) | Lazy submodules emitting `verify_lir`-checked LIR ASTs (real & complex, thread-private scratchpads, safe inside `#pragma omp parallel for`) |
| **2. `Schedule` transforms & presets** | `Schedule`, `preset="cpu_fast"\|"cpu_ragged_csr"\|"cpu_tensor_sweep"\|"cpu_recurrence"\|"gpu_opencl"\|"gpu_cuda"\|"aot_native"\|"aot_wasm"`, `.batch(n_rhs, ...)`, `.parallelize`, `.with_epilogue`, `.with_prologue`, `.scale_output`, `.split_complex`, `.fold_symmetric`, `.ring_buffer`, `.tile(..., tail="peel"\|"guard")`, `.split(..., tail="peel"\|"guard")`, `.interchange`, `.fuse`, `.fuse_stages`, `.contract`, `.cache_local`, `.running`, `.split_reduce`, `.vectorize`, `.unroll`, `.on_groups`, `.on_items`, `.parallel_for`, `.parallel_reduce`, `.precision`, `.precision_report`, `.quantize`, `.with_ftz()`, `.with_compiler_hint(...)`, `CompilerQuirkSpec`, `.tile_waterfall`, `.specialize_when`, `.compile`, `.compile_c`, `.bind`, `.replace`, `.compile_opencl`, `.compile_cuda`, `.emit_cuda_driver`, `.compile_wasm`, `.facts`, `.launch`, `LIRTarget` | Checked polyhedral, algebraic, tail-peeling, epilogue/prologue, precision, FTZ, opt-in compiler hints, quantization, and multi-target transforms; `loopy` + `LIRTarget` lower affine pieces directly into `LIR` / disk-cached C99 / GPU with shared `CallPlan` / `.bind()` dispatch |
| **2b. Regions, `StageBundle`, runtime & multi-stage `Schedule`** | `StageBundle`, `StageSpec`, `StageBundle.from_specs`, `StageBundle.for_target`, `StageBundle.for_params`, `@loopty.stage`, `loopty.runtime.set_num_threads` / `get_num_threads` / `openmp_runtime_info`, `.regions()`, `.region("outer/inner")`, `.show_regions()`, `.region_lineage()`, `.stage_gather(...)`, `.chunk_ragged(...)`, `.fission(...)`, `.hoist_invariant(...)`, `.parallelize_disjoint(...)`, `.schedule_dynamic(...)`, `.double_buffer(...)`, `.overlap_comm(...)`, `.split_roles(...)`, `.on_region(...)`, `.arena_plan(...)`, `.prune_dead_slices(...)`, `.fit_budget(...)`, `.audit_conditioning(...)`, `.equilibrate_edges(...)`, `.propagate_layouts(...)`, `.overlap_mpi_halo(...)`, `LIRSchedule`, `LIRKernelCall`, `fuse_kernels`, `fuse_chain` | Single-`cc` target-polymorphic multi-kernel `.so` bundling (`StageBundle`/`StageSpec`/`@stage` with shared LRU cache & public `.written_names`/`.param_names`/`.contract`), runtime OpenMP thread control, hierarchical region addressing & lineage DAG, multi-layer `LIRSchedule` transforms, single-`.so` `LIRKernelCall`/`LIRForeignCall` composition with inner-contract proving, graph-colored zero-`malloc` arenas, ISL demand slicing, budget fitting, and overlapped MPI halo execution |
| **3. `loopty.aot`** | `loopty.aot.build_library`, `loopty.aot.build_binary`, `loopty.aot.wheel` (`build_wheel_aot_artifacts`, `load_wheel_aot_bundle`, `WheelAOTManifest`, `loopty aot-wheel-build`), `loopty.DispatchBundle`, `Schedule.build_aot`, `AOTKernelSpec`, `AOTBuildArtifact`, `AOTBuildManifest`, `AOTLibrary.load`, `AOTArena`, `AOTExternalCModule`, `AOTExternalCFunc` | Self-contained zero-Python `.so`/`.a`/`.h`/binary/Wasm/multi-ISA-wheel builds with SHA-256 manifests, strict runtime buffer-bounds checking, multi-target `DispatchBundle`, and explicit `"external-c-unverified"` external C tagging |
| **Derivations (`loopty.derive`)** | `derive`, `rules`, `Derivation`, `.audit()`, `.explain()`, `.schedule()`, `loopty.derive.accuracy.synthesize_safe_lir_kernel` / `lower_piecewise_safe_to_lir` | Proof-checked algebraic derivations (Clenshaw, Horner, recurrences, EFTs, minimax, Clifford) and `lanky>=0.17` piecewise cancellation synthesis into checked `LIRIf` |
| **Roofline, profiler, quirks & contracts (`loopty.perf`, `loopty.verify`)** | `loopty.perf.roofline` (`analyze_roofline`, `analyze_solver_roofline`, `SolverStage`), `loopty.perf.profiler` (`calibrate_device`, `inspect_compiler_feedback`, `loopty calibrate`), `loopty.perf.quirks` (`ptxas_cutlass_symbol`, `cuda_launch_bounds`, `c_ftz_daz`, `c_funroll_loops`, `benchmark_quirks`), `loopty.perf.evolve` (`legal_moves`, `verify_parity`), `loopty.perf.tools` (`inspect`, `check_against_native`, `bench`, `tune`), `loopty.verify.contracts` (`assert_tiled`, `assert_zero_spills`, `assert_max_barriers`, `enforce_contracts`), `loopty.verify.tcb_gate` (`verify_template_domain_contract`), `loopty.pipeline.out_of_core` (`partition_chunks`, `stream_out_of_core`) | Calibrated hardware modeling, empirical profiling, parity-gated ABBA compiler quirks, parity checks, deterministic CI contracts, TCB domain gates, and verified out-of-core streaming |
| **Diagnostics & cross-backend testing (`loopty.diagnostics`, `loopty.testing`)** | `loopty.diagnostics` (`enable("off"\|"perf"\|"debug"\|"full")`, `DiagnosticsConfig`, `KernelDiagnostics`, `LOOPTY_DIAGNOSTICS`/`LOOPTY_TELEMETRY`/`LOOPTY_DEBUG`/`LOOPTY_SANITIZE`), `loopty.testing` (`check_backends_agree`, `run_c_under_sanitizer`) | Single-toggle CPU/CUDA debug symbols (`-g -Og`/`-g -G`), compiler vectorization/`ptxas` spill feedback, zero-overhead-when-off call telemetry, multi-backend agreement checks, and ASan/UBSan test harnesses |
| **Numerics, arch registries, verified stdlib & codegen (`v0.22–v0.23`)** | `StageBundle(..., precision_budget=PrecisionBudget(...))`, `loopty.lint_numerics`, `CudaArchSpec` / `CpuArchSpec` / `WasmArchSpec` (`loopty.backends.cuda.arch`, `loopty.backends.hw_arch`), `loopty.stdlib.llm` (`rms_norm`, `fused_residual_rms_norm`, `rope_apply`, `swiglu`, `paged_gqa_decode`, `moe_grouped_gemm`, `splitk_gemv`), `loopty.stdlib.linalg` (`batched_gemm`, `batched_cholesky_solve`, `batched_lu_solve`, `batched_qr_solve`, `batched_trsm_lower`, `batched_linalg_bundle`), `loopty.stdlib.sort_csr` (`compact`, `csr_bin`, `radix_sort_pairs`), `loopty.backends.isl_codegen` | Checked precision-floor & cancellation auditing, modular declarative GPU/CPU/Wasm hardware registries, verified LLM, batched linear-algebra, and parallel sort/compaction/CSR stdlib kernels, and zero-ISL compile-time bytecode predicate/shape codegen |
