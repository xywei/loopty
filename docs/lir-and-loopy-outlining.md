# LIR Superset & Affine-Region Outlining to Loopy

Loopty separates **what to compute** (`Term`), **how to transform it**
(`Schedule`), and **how to emit structured imperative code** (`LIR`). Within
that three-dialect pipeline, `LIR` acts as an `scf`-style structured superset
that expresses both affine loop nests and enclosing non-affine control flow
with **zero** `loopy` imports, while `LoopyBackend` serves as a peer
specialization backend for strictly quasi-affine sub-regions.

## Architecture overview

```text
           Term (pure math, non-SSA, lanky / E-graph / Lean L2)
                                  │
                         Schedule (S2 / ISL / L2)
                                  │
                                  ▼
     LIR (scf-style superset — ZERO loopy imports in src/loopty/ir/lir.py)
       ├── Non-affine outer control flow: LIRWhile, CSR bounds, dynamic LIRIf,
       │   LIRAlloc, LIRKernelCall, LIRAffineRegion
       │
       ├── Pure LIR zero-loopy emitters:
       │     C99 (emit_c) · OpenCL (emit_opencl) · CUDA (emit_cuda)
       │     WebAssembly C99+SIMD128 (emit_wasm_c) · WAT (emit_wasm_wat) · AOT
       │
       └── Affine-region outliner (loopty.backends.loopy_outline, lazy loopy):
             find_affine_regions() -> outline_affine_region()
                                          │
                                          ▼
             LoopyBackend peer (specialize_region_with_loopy):
               loopy.TranslationUnit · split_iname · tag_inames · add_prefetch
               OpenCL / CUDA local-memory staging · sumpy / pytential interop
```

### Core separation of responsibilities

- **`LIR` (`loopty.ir.lir`) is the enclosing superset.** It models counted
  loops (`LIRFor`), data-dependent loops (`LIRWhile` with optional
  `max_iters` trip-count guard), conditionals (`LIRIf`), scoped memory
  allocations (`LIRAlloc`), immutable bindings (`LIRLet`), buffer stores and
  atomics (`LIRStore`, `LIRAtomic`), barriers (`LIRBarrier`), statement-level
  kernel calls (`LIRKernelCall` / `LIRCallStmt`), and explicit affine region
  markers (`LIRAffineRegion`). `src/loopty/ir/lir.py` has **zero** `loopy`
  imports and emits clean C99 directly.
- **`LoopyBackend` (`loopty.backends.loopy_outline`) is a peer backend for
  strictly quasi-affine regions.** Instead of forcing the entire program
  (including `while` convergence loops, octree stack walks, or CSR outer
  loops) into a single polyhedral domain, Loopty scans the enclosing
  `LIRKernel` with `find_affine_regions()`, outlines each maximal quasi-affine
  sub-region into a standalone affine `LIRKernel` invoked via
  `LIRKernelCall`, and translates **only** that sub-kernel into a genuine
  `loopy.TranslationUnit`.
- **Zero `loopy` on pure-LIR paths.** Importing `loopty.ir.lir`,
  `loopty.backends.lir_emitters`, `loopty.backends.protocol`, or even
  `loopty.backends.loopy_outline` never imports `loopy`, `islpy`, or
  `pyopencl`. `loopy` is imported lazily only when
  `lir_to_loopy()`, `specialize_region_with_loopy()`, or
  `LoopyBackend.compile_schedule()` is actually called.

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

## Architecture FAQ

### 1. What is LIR, and how does it relate to `Term`, `Schedule`, and MLIR's `scf`?

`LIR` (Lowered IR, in [`src/loopty/ir/lir.py`](../src/loopty/ir/lir.py)) is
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

### 3. Why keep `loopy` as a peer backend instead of deleting it?

`loopy` excels at polyhedral GPU code generation for strictly affine loop
nests: OpenCL and CUDA code emission, `add_prefetch`, `__local` / `__shared__`
memory staging with automatic barriers, work-group/work-item hardware axis
tagging, and interoperability with the `sumpy` / `pytential` ecosystem.
Keeping `LIR` as the enclosing `scf`-style superset and outlining affine
sub-regions to `LoopyBackend` gives the best of both worlds:

- Pure-LIR CPU C99, AOT, and WebAssembly paths have **zero** `loopy`
  dependency.
- Non-affine outer algorithms (`LIRWhile`, CSR traversals, adaptive trees)
  are expressed natively in `LIR` instead of fighting polyhedral domain
  limits.
- Affine inner compute kernels can still opt into `loopy`'s mature GPU
  transformations and ecosystem interoperability whenever desired.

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
| **Lean-proved** | Formally machine-checked by Lean 4 across all symbolic problem sizes (L2 schedule/equivalence certificates). |
| **ISL-decided** | Decided symbolically by the Integer Set Library (polyhedral bijections, dependence preservation, halo sufficiency, affine bounds). |
| **readback-checked** | Emitted C99 source parsed independently by the zero-`loopy` L3 readback checker and matched structurally against the `LIRKernel` spec. |
| **numerically tested** | Executed on concrete inputs and checked within an explicit floating-point tolerance (e.g. `< 1e-12`) against pure-LIR C99 and NumPy references. |
| **0 refuted** | No proof obligation or soundness fact was refuted under the S2 soundness ledger (`Claim` vs. `DecidedFact`). |

Outlining and `LoopyBackend` specialization on a hybrid program are
structurally verified by `verify_lir()` and `is_affine_region()`, and
validated end-to-end as **numerically tested** (`< 1e-12` parity against
both pure-LIR C99 and NumPy).
