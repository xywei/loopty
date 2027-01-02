# LIR Non-Polyhedral Glue & Affine Lowering via Loopy

Loopty enforces a strict, three-layer compilation architecture:

- **`Term` (`loopty.ir.term`)** is the mathematical specification frontend
  (`@kernel`), supporting `lanky`, E-graphs, ISL dependence analysis, and Lean 4
  proofs.
- **`LIR` (`loopty.ir.lir`)** is strictly the **non-polyhedral glue layer above
  `loopy` and below `TermIR`**, handling control flow and structure that do not
  fall into polyhedral models (`LIRWhile`, `LIRKernelCall`, ragged/data-dependent
  CSR loops, dynamic branches, explicit `LIRKernel`/`LIRSchedule`, and AOT
  wrapper glue).
- **`loopy` (`LoopyBackend` / `Compiled`)** is a **hard runtime dependency** and
  lowers **all affine pieces** — both standalone affine `Schedule`s (including
  `substitute`, `fuse(..., shift=...)`, `tile`, `split`, `skew`, `window`,
  `expand_reduction`, and CPU/GPU presets) and every `LIRAffineRegion` outlined
  from enclosing non-affine `LIR` via `loopy_outline.py`.

## Architecture overview

```text
           Term (pure math, non-SSA, lanky / E-graph / Lean L2)
                                  │
                         Schedule (S2 / ISL / L2)
                       ┌──────────┴──────────┐
                       │                     │
              Affine Schedule        Non-affine @kernel / LIRSchedule
                       │                     │
                       ▼                     ▼
     loopy (HARD DEPENDENCY —        LIR (strictly non-polyhedral glue
     lowers ALL affine pieces)       above loopy, below TermIR:
       · isl.AstBuild exact guards     LIRWhile · LIRKernelCall · CSR ·
       · substitute / shift-fuse       dynamic LIRIf · LIRAlloc · AOT glue)
       · tile / split / skew / SIMD          │
       · disk-cached C99 (c_cache)           ▼
       · OpenCL / CUDA GPU codegen   Affine-region outliner (loopy_outline):
       · L3 Term-level read_back       find_affine_regions()
                                         -> outline_affine_region()
                                         -> specialize_region_with_loopy()
```

### Core separation of responsibilities

- **`loopy` is a hard dependency and lowers ALL affine pieces.** Every affine
  `Schedule.compile("c")` lowers through `loopy` (`LoopyBackend` /
  `compile_loopy_c_cached` / `Compiled`), using `isl.AstBuild` for exact
  per-statement domain guards, `substitute`, shifted `fuse(..., shift=...)`,
  tiling, vectorization, OpenMP, and OpenCL/CUDA code generation, with
  persistent SHA-256 disk caching (`c_cache`) and Term/Schedule-level L3 C99
  readback (`read_back`).
- **`LIR` (`loopty.ir.lir`) is strictly the non-polyhedral glue layer above
  `loopy` and below `TermIR`.** It models enclosing non-affine control flow that
  cannot be expressed in polyhedral models: data-dependent `LIRWhile` loops
  (with optional `max_iters` trip-count guards), indirect CSR/ragged loops,
  dynamic `LIRIf` branches, scoped allocations (`LIRAlloc`), statement-level
  sub-kernel calls (`LIRKernelCall`), explicit `LIRAffineRegion` markers, and
  self-contained AOT/WASM wrapper glue.
- **`LIRSchedule` (`loopty.ir.lir_schedule`) shapes enclosing non-affine LIR
  into affine islands.** Programs that start with zero affine sub-regions
  (such as indirect CSR SpMM, mixed compute + scatter loops, or iterative
  `LIRWhile` solvers) can apply checked structural transforms
  (`stage_gather`, `fission`, `chunk_ragged`, `hoist_invariant`,
  `parallelize_disjoint`) to isolate named `LIRAffineRegion` islands, then lift
  those islands into Loopty's checked `Schedule` via `on_region()` or lower them
  through `loopy` via `loopy_outline.py` (`specialize_region_with_loopy()`).
- **`loopy_outline.py` bridges non-affine `LIR` glue to `loopy`.** Instead of
  forcing the entire program (`while` convergence loops, octree stack walks, or
  CSR outer loops) into a single polyhedral domain, Loopty scans the enclosing
  `LIRKernel` with `find_affine_regions()`, outlines each maximal quasi-affine
  sub-region into a standalone affine `LIRKernel` invoked via `LIRKernelCall`,
  and lowers **that affine sub-kernel** via `loopy` (`loopy.TranslationUnit`).

## Detecting, outlining, and specializing an affine region

Consider an enclosing non-affine Block-CSR (BSR) or iterative solver kernel:
the outer loop reads indirect CSR offsets (`row_ptr[row]`, `col_idx[p]`) or
iterates until convergence (`LIRWhile`), while the inner computation is a
strictly quasi-affine dense tile contraction.

```python
from loopty.ir.lir import (
    BOOL,
    F64,
    I64,
    AddressSpace,
    LIRAlloc,
    LIRBinary,
    LIRConst,
    LIRFor,
    LIRKernel,
    LIRLet,
    LIRLoad,
    LIRParam,
    LIRStore,
    LIRVar,
)
from loopty.backends.loopy_outline import (
    LoopyBackend,
    execute_hybrid_lir_loopy,
    execute_lir_c,
    find_affine_regions,
    outline_affine_region,
    register_loopy_backend,
    specialize_region_with_loopy,
)
```

1. **Discover affine sub-regions automatically:**
   `candidates = find_affine_regions(kernel)` rejects enclosing `LIRWhile`
   loops, CSR loops with loaded bounds (`row_ptr[row]`), and indirect
   subscripts (`x[col_idx[i]]`), while locating maximal strictly quasi-affine
   inner loop nests (or explicit `LIRAffineRegion` blocks) along with their
   exact live-in inputs, outputs, and scalar parameters.
2. **Outline into a standalone affine `LIRKernel`:**
   `outlined = outline_affine_region(kernel, candidates[0], name="bsr_tile")`
   produces an `OutlinedLIRProgram` whose `host_kernel` replaces the affine
   inner nest with `LIRKernelCall("bsr_tile", ..., is_outlined_region=True)`,
   and whose `regions["bsr_tile"].kernel` is a verified standalone affine
   `LIRKernel`.
3. **Specialize the outlined region with `LoopyBackend`:**
   `spec = specialize_region_with_loopy(outlined.regions["bsr_tile"], transforms=[("split_iname", "bj", 4)], target="c")`
   lowers **only** the outlined affine sub-kernel into a `loopy.TranslationUnit`,
   applies native `loopy` transforms (`split_iname`, `tag_inames`,
   `add_prefetch`, etc.), and emits C99, OpenCL C, or CUDA C source.
4. **Run hybrid LIR + Loopy natively:**
   `execute_hybrid_lir_loopy(outlined, {"bsr_tile": spec}, args)` compiles the
   enclosing non-affine `host_kernel` with `-std=c99 -Wall -Wextra -Werror`
   and links it directly against the `loopy`-generated C99 inner kernel,
   bridging any pruned scalar `ValueArg`s automatically.

## Shaping non-affine LIR with `LIRSchedule`

Many real HPC kernels start with **zero** strictly affine sub-regions because
indirect gathers (`B[col_idx[p], j]`), ragged bounds (`row_ptr[row]..row_ptr[row+1]`),
or indirect scatters (`out[idx[i]] += tmp[i]`) sit directly inside the inner
compute loop. [`LIRSchedule`](../src/loopty/ir/lir_schedule/__init__.py) wraps an
enclosing `LIRKernel` as an immutable, history-recording schedule that enforces
`verify_lir()` after every step and exposes five statically checked
island-shaping transforms:

| Transform | Effect on enclosing `LIRKernel` | Static check / refusal |
| --- | --- | --- |
| `stage_gather(loop, array, into=...)` | Pulls indirect reads `array[idx[k], ...]` into a contiguous scratch buffer before the compute loop, creating a new `LIRAffineRegion`. | Refuses (`LIRTransformError`) if `array` or any index buffer/scalar is mutated inside `loop`. |
| `fission(loop, split_at, names=...)` | Splits a mixed `[affine; non-affine]` loop body into two sequential loops and wraps affine halves in named `LIRAffineRegion`s. | Refuses on lexical def-use crossing, scalar races, backward RAW dependences (`W2 ∩ R1`), WAW output dependences (`W1 ∩ W2`), or loop-carried WAR anti-dependences (`W1 ∩ R2`). |
| `chunk_ragged(loop, chunk_size, region_name=...)` | Strip-mines a ragged loop `for p = start..end` into a fixed-size `chunk_size` inner `LIRAffineRegion` plus a clean ragged epilogue. | Refuses on non-unit step or mutated loop bounds; handles empty rows (`start >= end`) safely. |
| `hoist_invariant(loop, target=...)` | Hoists pure loop-invariant `LIRLet` bindings out of `LIRFor` or `LIRWhile` loops (with an automatic zero-trip guard for loads/divisions). | Refuses if the binding depends on the loop induction variable or any buffer/scalar mutated inside the loop. |
| `parallelize_disjoint(loop, contract=..., waive_reason=...)` | Marks an outer non-affine `LIRFor` `parallel=True`. | Requires an automatic structural injectivity proof (`structural-checked`), a `DisjointWriteContract.from_lean_witness(...)` carrying a sealed compiler-generated SHA-256 `LeanProofWitness` (`Lean-proved`), a `DisjointWriteContract` backed by a `lanky` fact/claim (`Lanky-contract`), or an explicit `waive_reason` (`waived`); refuses uncontracted indirect scatters, arbitrary user-authored disjointness goals, and loop-carried dependences. |

Once a structural transform creates or reshapes an `LIRAffineRegion`,
`LIRSchedule.on_region(name, fn)` lifts it bidirectionally into a real Loopty
`Schedule` (`lift_region_to_schedule`), applies checked polyhedral transforms
(`.tile`, `.split`, `.interchange`, `.vectorize`, `.unroll`, `.cache_private`,
S2 ISL checks, and optional L2 `.certify()`), lowers back via
`lower_schedule_to_lir`, checks effect-boundary preservation, and splices the
optimized region inline (or outlines it as an `LIRKernelCall` when
`outline=True`).

### Worked example: CSR SpMM from 0 affine islands to checked C99

```python
from loopty.ir import DisjointWriteContract, LIRSchedule

# `csr_spmm_kernel` has indirect `b_mat[col_idx[p], j]` inside ragged `p`
# -> starts with 0 affine islands.
sched = LIRSchedule(csr_spmm_kernel)
assert sched.regions() == ()

# 1. Stage the indirect gather into a contiguous scratch buffer,
# 2. Chunk the ragged CSR row into fixed-size 4-wide affine tiles + epilogue,
# 3. Structurally prove outer CSR row writes `y[row, j]` are disjoint,
# 4. Lift the newly created `spmm_chunk4` island into Loopty `Schedule` for
#    ISL-checked unrolling and SIMD vectorization, then run pure-LIR opts.
opt = (
    sched.stage_gather("p", "b_mat", into="b_buf")
    .chunk_ragged("p", 4, region_name="spmm_chunk4")
    .parallelize_disjoint("row")
    .on_region(
        "spmm_chunk4",
        lambda s: s.unroll(s.dp).split(s.j, 4).vectorize(s.j.inner, 4),
        strict_soundness=True,
    )
    .optimize_lir()
)

c_source = opt.emit_c(openmp=True)          # Pure LIR -> C99 (zero loopy)
aot_spec = opt.to_aot_spec()                # Package for AOT .so / binary
outputs = opt.execute(runtime_args)         # Native C99 execution (< 1e-13 vs NumPy)

# Any named island can also be handed directly to the optional LoopyBackend:
outlined, loopy_spec = opt.specialize_region_with_loopy(
    "spmm_chunk4",
    transform_fn=[("split_iname", "j", 4)],
    target="c",
)
```

For non-affine indirect scatters (`out[perm[i]] += scale * x[i]`), automatic
structural disjointness refuses loudly. Supply either a compiler-generated
SHA-256 digest-bound `LeanProofWitness` via
`DisjointWriteContract.from_lean_witness(...)` (certified for Loopty's own
generated disjoint-write obligation, never arbitrary user-authored goals), a
`DisjointWriteContract` backed by a non-refuted `lanky.Fact` / `lanky.Claim`,
or an explicit `waive_reason`:

```python
import lanky

perm_fact = lanky.Fact(
    id="perm_injective",
    kind="disjoint-writes",
    statement="forall i != j, perm[i] != perm[j]",
    status=lanky.Status.ASSUMED,
)
contract = DisjointWriteContract.from_lanky(
    perm_fact, loop_var="i", buffers=("out",)
)
par_scatter = LIRSchedule(scatter_kernel).parallelize_disjoint("i", contract=contract)
assert par_scatter.history[-1].evidence == "Lanky-contract"
```

## Checked LIR building blocks: CSR helpers, `loopty.linalg`, `loopty.special` & FFI

Before writing raw C helpers or falling back to Python loops inside
non-polyhedral code, use Loopty's built-in checked LIR primitives:

- **CSR search & ragged iteration (`csr_find`, `csr_segment_for`)**:
  Use `csr_find(indptr, indices, row, target_col)` for O(log nnz_row) binary
  search on sorted CSR column lists and `csr_segment_for(indptr, row)` for
  ragged CSR segment loops inside `@kernel(non_polyhedral=True)` (and
  `emit_csr_find_stmts` / `emit_csr_segment_for` / `build_csr_find_kernel` in
  `loopty.ir.csr`).
- **Batched small-matrix linear algebra (`loopty.linalg`)**:
  `small_lu_solve`, `small_inv`, `small_cholesky_solve`, and `small_rrqr_id`
  (plus statement emitters `emit_small_lu_factor_stmts`,
  `emit_small_lu_solve_stmts`, `emit_small_cholesky_solve_stmts`) build
  `verify_lir`-checked, thread-private (`AddressSpace.PRIVATE`) C/OpenMP
  kernels for `F32`, `F64`, `C64`, and `C128` without Python/LAPACK overhead
  (best for `k <= ~64`; for larger dense matrices, bind BLAS/LAPACK with
  `@loopty.foreign`).
- **Special functions & recurrences (`loopty.special`)**:
  `solid_harmonics` (`solid_harmonics_regular`, `solid_harmonics_singular`),
  `miller_sph_bessel`, `hankel_01`, `barycentric_lagrange_val_deriv`, and
  `piecewise_chebyshev_eval` emit verified C/OpenMP/GPU/Wasm LIR kernels with
  zero SciPy callbacks at runtime.
- **Typed C & Fortran FFI (`@loopty.foreign` / `LIRForeignCall`)**:
  Bind external C or Fortran symbols with explicit `reads`/`writes`/`in_out`,
  `thread_safe`, and `pure` contracts so `LIRSchedule` can hoist or parallelize
  around FFI calls safely while tagging them `"external-ffi-unverified"`. See
  [AOT libraries, `StageBundle`, wheels & FFI](aot.md#typed-c-fortran-ffi-looptyforeign).

## Early-return lowering in `@kernel(non_polyhedral=True)`

`@kernel(non_polyhedral=True)` supports structured early `return` statements
(lowered to `LIRReturn`) in both value-returning scalar helpers and void
kernels, including exits from inside sequential loops and nested branches:

```python
import numpy as np
from loopty import Arr, Fin, Nat, Real, Schedule, dims, kernel

(n,) = dims("n")


@kernel(non_polyhedral=True)
def classify(v: Real) -> Real:
    if v < -2.0:
        return -10.0
    if v > 5.0:
        return 100.0
    return v * v + 1.0


@kernel(non_polyhedral=True)
def guarded_work(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real], n: Nat):
    buf: Arr[Fin[n], Real]
    if n <= 1:
        if n == 1:
            y[0] = classify(x[0])
        return  # dynamic `buf` is freed cleanly before returning
    for i in range(n):
        buf[i] = classify(x[i])
    for i in range(n):
        y[i] = buf[i] + 1.0


fn = Schedule(guarded_work, target="c").compile("c")
```

Soundness and cleanup invariants enforced by LIR lowering and `verify_lir`:

- **Zero-leak buffer cleanup:** Dynamic body-local heap buffers (`buf: Arr[Fin[n], Real]`)
  are freed automatically before every early `return;` exit path.
- **No early returns inside parallel loops:** `verify_lir` statically rejects
  `LIRReturn` inside an enclosing parallel `LIRFor` loop (preventing invalid
  exits out of OpenMP `#pragma omp parallel for` regions).
- **Direct C emission & `StageBundle` support:** Scalar helpers lower directly
  to C `return expr;` statements (no synthetic `__return__` slot) and compose
  cleanly in `Schedule.compile("c")` and `StageBundle`.

## Registering `LoopyBackend` as a peer in `BackendRegistry`

`LoopyBackend` implements the standard
[`Backend`](../src/loopty/backends/protocol.py) protocol (`LOOPY_CAPS`,
`is_available()`, `specialize_region()`, `compile_schedule()`) and registers
cleanly alongside Loopty's built-in LIR targets (`c`, `c-source`, `opencl`,
`cuda`, `wasm`):

```python
from loopty.backends.protocol import BackendRegistry
from loopty.backends.loopy_outline import LoopyBackend, register_loopy_backend

registry = BackendRegistry()
loopy_backend = register_loopy_backend(registry)
assert "loopy" in registry
assert registry.get("loopy") is loopy_backend
```

`is_available()` checks `importlib.util.find_spec("loopy")` without importing
`loopy`, preserving fast startup and zero-`loopy` isolation on CPU/AOT/WASM
paths.

## Unified `@kernel` Frontend, Region Addressing & Region Lineage DAG

Users never need a separate LIR decorator: `@kernel` is the single unified
frontend, and `LIR` stays strictly internal behind `@kernel` and `Schedule`.

- **Seamless lowering behind `@kernel`:** Pure quasi-affine `@kernel`s continue
  taking the `Term -> Schedule` path with full ISL + Lean L2 checks unchanged.
  `@kernel` bodies using `while` loops, ragged CSR bounds, indirect
  gathers/scatters, `complex64`/`complex128` operations, scalar-carry
  recurrences, or sub-`@kernel` calls lower transparently to internal `LIR` when
  wrapped in `Schedule(knl)` — with zero `loopy` imports.
- **Math-body anchors (both styles):**
  - Scoped Python context manager: `with region("m2l_core"):` (exported from
    `loopty`, zero-overhead no-op during native NumPy execution, preserved in IR
    lowering).
  - Fortran-77–style point anchor via structured comment: `# @label: scatter`
    (parsed via `tokenize.generate_tokens` and attached to the immediately
    following statement/loop; ordinary `# prose comments` without `@label:` are
    strictly ignored).
- **First-class region addressing (three stable modes):**
  1. Explicit anchor (`with region("m2l_core"):`, `# @label: scatter`, or called
     sub-`@kernel` name).
  2. Deterministic auto-derived semantic path (enclosing loops + inner loop(s) +
     written output array, e.g. `"row/p/j:out"`).
  3. Structural selector (`sched.region(writes="out")`, `sched.region(loop="j")`),
     raising `AmbiguousRegionError` if more than one region matches.
- **Region Lineage DAG & stale-handle diagnostics:**
  `sched.regions()`, `sched.show_regions()`, and `sched.region_lineage()` track
  every boundary-changing transform (`stage_gather`: `r -> (r.gather, r.compute)`,
  `chunk_ragged`: `r -> (r.main_tile, r.tail)`, `fission(..., at="scatter")`:
  `r -> (r.0, r.1)`, `fuse`: `(a, b) -> a+b`, `on_region`: `r -> (r,)`) and
  re-classify every piece as `affine (ISL-ready)` vs `non-affine`. Addressing a
  superseded handle raises `StaleRegionError` naming the exact active descendant
  handles and their classifications.
- **Multi-stage `Schedule` capabilities:** On multi-stage `@kernel`s calling
  sub-`@kernel`s with body-local intermediates, `Schedule(knl)` directly exposes
  `.arena_plan(sizes=...)` (liveness-colored zero-`malloc` shared buffer plan),
  `.fuse_stages(...)`, and `.build_aot(name=..., output_dir=..., target="native" | "wasm", external_modules=())`.

## Architecture FAQ

### 1. What is LIR, and how does it relate to `Term`, `Schedule`, and MLIR's `scf`?

`LIR` (Lowered IR, in [`src/loopty/ir/lir/`](../src/loopty/ir/lir/__init__.py)) is
Loopty's structured imperative dialect: frozen dataclasses for typed
parameters, scoped allocations, immutable `LIRLet` bindings, stores, atomics,
barriers, counted `LIRFor` loops, data-dependent `LIRWhile` loops, structured
`LIRIf` branches, `LIRKernelCall`, and `LIRAffineRegion`.

- **`Term` sits above `LIR`:** `Term` is a pure mathematical, non-SSA
  representation of array computations, algebraic identities, and reductions
  suitable for `lanky`, E-graphs, ISL dependence analysis, and Lean 4 proofs.
- **`Schedule` transforms `Term`:** Checked polyhedral and storage schedules
  record proof obligations and lower to `LIR` (or to `loopy`) once those
  obligations pass.
- **`LIR` is `scf`-shaped, not SSA:** Like MLIR's `scf` dialect, `LIR` keeps
  structured control flow (`LIRFor`, `LIRWhile`, `LIRIf`), explicit address
  spaces, and loop annotations (`parallel`, `unroll`, `vector_lanes`) intact
  instead of flattening into an unstructured CFG or SSA phi-webs. That keeps
  both algebraic structure and C99/GPU/WASM emission direct and auditable.

### 2. Why not MLIR?

- **Tiny, Lean-checkable soundness TCB:** Loopty's proof story rests on a
  small, inspectable trusted computing base (S2 `Claim` vs. `DecidedFact`,
  ISL dependence/bijection decisions, L2 Lean 4 certificates, and L3 zero-`loopy`
  C99 readback). Putting a multi-million-line C++ MLIR/LLVM stack inside the
  core TCB would make end-to-end verification and readback far harder to
  audit.
- **Math-first non-SSA `Term`:** Mathematical derivations, E-graph rewrites,
  and Lean 4 equivalence proofs operate naturally on functional array terms
  and monoid reductions rather than SSA def-use chains.
- **Lightweight pure-Python wheel:** Loopty ships as a small Python package
  without gigabyte LLVM/MLIR binary wheels or rapid upstream C++ API churn.
- **Existing compilers already optimize clean register-tiled C99:** Modern
  GCC and Clang reliably lower Loopty's register-accumulated, `__restrict__`
  C99 directly to AVX2/AVX-512 FMA and WASM SIMD128 instructions.
- **Extensible without entering the core TCB:** Because `Backend` is a
  pluggable protocol in [`protocol.py`](../src/loopty/backends/protocol.py),
  an MLIR emitter can always be added as a downstream `Backend` adapter later
  without complicating the core IR or verification layers.

### 3. Why is `loopy` a hard dependency while `LIR` handles non-polyhedral glue?

`loopy` is Loopty's battle-tested polyhedral code generator for **all affine
pieces** (exact `isl.AstBuild` guards, `substitute`, shifted `fuse`, tiling,
prefetching, local/shared memory staging, CPU C99 + OpenMP/SIMD, OpenCL/CUDA
GPU emission, and `sumpy`/`pytential` interoperability). Meanwhile, `LIR` is
strictly the **non-polyhedral glue layer above `loopy` and below `TermIR`**:

- **All affine `Schedule`s lower via `loopy`** (never hand-rolled ad-hoc C
  lowerers), with disk-cached shared libraries (`c_cache`) and strict Term-level
  L3 readback (`read_back`).
- **Non-affine outer algorithms** (`LIRWhile`, CSR/ragged traversals,
  sub-`@kernel` call graphs, adaptive trees, AOT wrapper glue) are expressed
  cleanly in `LIR` instead of fighting polyhedral domain limits.
- **Affine inner regions inside non-affine `LIR`** (`LIRAffineRegion`) are
  outlined and lowered through `loopy` via `loopy_outline.py`.

### 4. Why AOT `.so`, standalone native binaries, and `.wasm` alongside Python?

Python JIT compilation is great for interactive exploration, but production
solvers, benchmarks, and browser/edge deployments often need:

- **0 ms cold startup:** Precompiled `.so` / `.dylib` libraries load directly
  without running Python codegen or invoking a compiler at runtime.
- **Tight, bounded memory:** Ahead-of-time C99 bundles with flat C arena
  workspaces avoid runtime allocator overhead and large JIT memory footprints.
- **Zero runtime toolchain dependencies:** Standalone native binaries and
  `.wasm` modules execute with zero Python interpreter, zero `loopy`, zero
  `islpy`, and zero OpenCL runtime on the target machine.

### 5. What does "checked" or "verified" mean in Loopty?

Loopty avoids vague blanket claims of "verified" and attaches explicit
evidence labels to every check:

| Evidence label | What it guarantees |
| --- | --- |
| **Lean-proved** | Formally machine-checked by Lean 4 across all symbolic problem sizes (L2 schedule/equivalence certificates or Lean-certified `lanky` facts). |
| **ISL-decided** | Decided symbolically by the Integer Set Library (polyhedral bijections, dependence preservation, halo sufficiency, affine bounds). |
| **structural-checked** | Statically checked by `verify_lir()` and LIR effect/dependence/injectivity analysis (zero mutation, no backward/WAW dependences, injective affine write axes). |
| **Lanky-contract** | Justified by an explicit `DisjointWriteContract` backed by a non-refuted `lanky` `Fact`/`Claim`/`Theorem` or structured injectivity/partition contract. |
| **readback-checked** | Emitted C99 source parsed independently by L3 readback and matched against the original `@kernel` `Term` / `Schedule` (or `LIRKernel`) specification. |
| **numerically tested** | Executed on concrete inputs and checked within an explicit floating-point tolerance (e.g. `< 1e-13`) against pure-LIR C99 and NumPy references. |
| **waived** | Explicitly accepted by the caller with a recorded `waive_reason` in `LIRSchedule.history` or the S2 soundness ledger. |
| **0 refuted** | No proof obligation or soundness fact was refuted under the S2 soundness ledger (`Claim` vs. `DecidedFact`). |

Outlining, `LIRSchedule` island shaping, and `LoopyBackend` specialization on a
hybrid program are **structural-checked** by `verify_lir()`,
`is_affine_region()`, and LIR dependence analysis, **ISL-decided** on lifted
`Schedule` regions, and validated end-to-end as **numerically tested**
(`< 1e-13` parity against NumPy).
