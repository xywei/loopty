# Ahead-of-Time (AOT) libraries, `StageBundle`, wheels & FFI

Loopty can compile one or more checked kernels into a **self-contained native
shared library** (`lib<name>.so` / `.dylib`), **static archive**
(`lib<name>.a`), **standalone native executable**, **multi-ISA Python wheel
bundle** (`loopty.aot.wheel`), or **freestanding WebAssembly bundle**
(`.wasm` / `.wat` / `.wasm.c`) with **zero Python, `loopy`, `islpy`, or OpenCL
runtime dependencies**.

The AOT builder lives in `loopty.backends.aot` and is lazily exposed as
`loopty.aot` (including `loopty.aot.wheel`), alongside top-level `StageBundle`,
`@loopty.stage`, `DispatchBundle`, and `@loopty.foreign`.

## Two peer lowering backends: `lir` and `loopy`

Loopty's `BackendRegistry` (`loopty.backends.protocol`) separates *hardware
compilation targets* (`list_targets()` -> `"c"`, `"c-source"`, `"cuda"`,
`"opencl"`, `"wasm"`) from *peer lowering backends*
(`list_lowering_backends()` -> `"lir"`, `"loopy"`):

| Backend | Registry key | Zero `loopy` | Supports AOT | Strengths |
| --- | --- | --- | --- | --- |
| `LIRBackend` | `"lir"` | Yes | Yes | Zero-`loopy` C99, WebAssembly (`.wasm.c` / `.wat`), self-contained `.so`/`.a`/binary AOT builds, direct OpenCL/CUDA source emission, Proof L3 C99 readback |
| `LoopyBackend` | `"loopy"` | No | No | OpenCL/CUDA GPU transforms, software prefetching, work-group/subgroup schedules, and legacy Loopy ecosystem interoperability |

Inspect and invoke both peer backends from `loopty.backends`:

```python
from loopty.backends import get_lowering_backend, list_lowering_backends

print(list_lowering_backends())  # ('lir', 'loopy')
lir = get_lowering_backend("lir")
loopy_be = get_lowering_backend("loopy")
print(lir.zero_loopy, lir.supports_aot)          # True True
print(loopy_be.zero_loopy, loopy_be.supports_aot)  # False False
```

A checked `Schedule` can lower its polyhedral transforms (`split`, `tile`,
`interchange`, `reorder`, `skew`, `fuse`, `unroll`, `simd`, `parallel`,
`expand_reduction`, `tile_sums`, `cache_private`) to either peer backend:

- Use **`"lir"`** (or `loopty.aot`) for CPU C99, WebAssembly, and zero-runtime
  AOT shared libraries or standalone native binaries.
- Use **`"loopy"`** (see [Loopty ❤️ Loopy](loopy.md) and
  [CUDA & OpenCL reference](gpu.md)) when targeting OpenCL/CUDA GPUs or using
  Loopy's GPU prefetch/local-memory lowering.

## Build a self-contained `.so`, `.a`, and `.h`

`build_library` accepts one or more `Schedule`, `LIRScheduleSpec`,
`LIRKernel`, `@kernel`, `Term`, or `AOTKernelSpec` objects:

```python
from __future__ import annotations
import numpy as np
from loopty import Arr, Fin, Real, Schedule, aot, kernel

@kernel
def saxpy(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real], alpha: Real):
    for i in y.dom:
        y[i] = alpha * x[i] + y[i]

sched = Schedule(saxpy, strict_soundness=True).split(saxpy.i, 8).simd(saxpy.i.inner)
artifact = aot.build_library(
    [sched],
    output_dir="build/saxpy",
    name="saxpy_kernels",
    openmp=True,
    opt_level=3,
    march_native=True,
    arena_bytes=65536,
    verify_readback=True,
    certify=False,
)
artifact.verify_integrity()
```

This emits:

- `saxpy_kernels.h`: self-contained C99 header with `extern "C"` guards,
  exported kernel prototypes, `loopty_arena_t`, and
  `loopty_aot_manifest_json()`.
- `saxpy_kernels.c`: single self-contained C99 translation unit with
  deduplicated helpers and embedded manifest metadata.
- `libsaxpy_kernels.so` (`.dylib` on macOS) and `libsaxpy_kernels.a`: compiled
  native artifacts linked only against libc, libm, and optional OpenMP.
- `manifest.json`: per-kernel verification evidence and SHA-256 digests of
  every emitted file.
- `saxpy_kernels.verdict.json`: what the build assumes, trusts and has checked.
  `loopty verdict` prints it and compares it with an earlier one. See
  [The verdict of a build](verdict.md).

## Load prebuilt libraries with 0 ms cold codegen

Downstream Python packages can ship the prebuilt `.so` and load it through
`AOTLibrary.load()` without importing `loopy`, `islpy`, or invoking any
compiler:

```python
from loopty.backends.aot import AOTLibrary

lib = AOTLibrary.load("build/saxpy/libsaxpy_kernels.so", verify_sha256=True)
x = np.linspace(0.0, 1.0, 64)
y = np.ones(64)
lib.saxpy(x=x, y=y, alpha=2.5)  # scalar dimension n is inferred from x/y
```

Even if `libsaxpy_kernels.so` is copied standalone without `manifest.json`,
`AOTLibrary.load()` reads the library's embedded `loopty_aot_manifest_json()`
C symbol to bind exact `ctypes` argument types.

> **Call-time validation (`CheckedCallGate` vs. direct C / `ctypes`):**
> `AOTKernelHandle` runs Loopty's unified `CheckedCallGate` (array shapes,
> `.assume(...)` size conditions, typed index-array bounds, written arrays that share
> no storage with another argument, and vectorized
> `RuntimeBoundsChecker` checks for undecided indirect/guarded subscripts)
> before entering native code. Direct C or raw `ctypes` callers invoking the
> exported `<name>(...)` symbol **bypass Python checks** and must call the
> freestanding C99 validators `<name>__loopty_entry_check(...)` and
> `<name>_loopty_bounds_check(...)` (declared in `<name>.h` whenever runtime
> bounds checks apply) or validate inputs themselves. The entry check covers the size
> conditions too. It returns 9, and does not accept, if C cannot check one of them.
> [`assumptions_of(schedule, entry="c")`](verification-and-numerics.md#what-a-call-has-to-keep)
> lists what it checks.

## Single-`cc` multi-stage C99 compilation (`StageBundle` & `@loopty.stage`)

When a solver comprises many small kernels, compiling each separately invokes
`cc` per kernel. `StageBundle` (and the `@loopty.stage` decorator) lowers all
stages into **one** C99 translation unit compiled in **one `cc` invocation**
into a disk-cached `.so` with shared arena support, `.bind()` zero-copy
dispatch, and optional compile-time `PrecisionBudget` / cancellation checks:

```python
import numpy as np
from loopty import Arr, Fin, Real, Schedule, StageBundle, dims, kernel

(n,) = dims("n")


@kernel
def shift(x: Arr[Fin[n], Real], tmp: Arr[Fin[n], Real]):
    for i in tmp.dom:
        tmp[i] = x[i] + 1.0


@kernel
def scale(tmp: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
    for i in out.dom:
        out[i] = 2.0 * tmp[i]


bundle = StageBundle(
    {"shift": Schedule(shift, target="c"), "scale": Schedule(scale, target="c")},
    name="shift_scale",
    target_tol=1e-12,
).compile()

assert bundle.cc_invocations <= 1
assert bundle.precision_report is not None and bundle.precision_report.passed

x = np.array([1.0, 2.0, 3.0, 4.0])
tmp = np.zeros_like(x)
out = np.zeros_like(x)
bundle["shift"](x, tmp)
bundle["scale"](tmp, out)
np.testing.assert_allclose(out, 2.0 * (x + 1.0))
```

On `.so` disk-cache hits, `CompiledStageBundle.precision_report`,
`.precision_floor`, and `.stage_precision_report(name)` are still computed and
attached (zero silent fallback). Pass `check_cancellation=True` to run
`lint_numerics` across all stages during compilation (see
[Soundness, precision & numerics](verification-and-numerics.md)).

### Target-polymorphic `StageBundle`: `StageSpec`, `for_target`, and `for_params`

Instead of wrapping `StageBundle` in ad-hoc `@lru_cache` tables and
`if target == "opencl": ... else: ...` branches, declare per-target schedules
once with `StageSpec` and `StageBundle.from_specs(...)`, then retrieve cached
compilations via `.for_target(...)` or flat-keyword `.for_params(...)`:

```python
from __future__ import annotations

import numpy as np
from loopty import (
    Arr,
    Const,
    DType,
    Real,
    StageBundle,
    StageSpec,
    dims,
    kernel,
)
from loopty.ir.dim_generic import MultiFin

(n,) = dims("n")
T = DType("T", default=Real, kind="floating")


@kernel
def nd_scale_opt(
    x: Arr[MultiFin(dim, n), T],
    y: Arr[MultiFin(dim, n), T],
    w: Arr[MultiFin(dim, n), T] | None = None,
    dim: Const[int] = 2,
):
    for idx in MultiFin.loop(dim, x.shape):
        y[idx] = x[idx] * w[idx] if w is not None else x[idx] * 2.0


bundle = StageBundle.from_specs(
    {"scale": StageSpec(nd_scale_opt, schedules={"c": "cpu_fast"})},
    name="poly_scale",
    max_cache_entries=16,
)

# Flat-keyword lazy specialization across DType, Const, and Optional[Arr]:
c_2d = bundle.for_params(T=np.float64, dim=2, w=None)
c_3d = bundle.for_params(T=np.float32, dim=3, w=True, target="c")

# Shares the exact same thread-safe bounded LRU cache with for_target(...):
assert c_2d is bundle.for_target("c", dtype=np.float64, const_args={"dim": 2, "w": None})

# Optional fallback when a GPU target/queue is unavailable:
c_fb = bundle.for_target(
    "opencl",
    dtype=np.float64,
    const_args={"dim": 2, "w": None},
    allow_fallback=True,
    fallback_order=("c",),
)
assert c_fb.target == "c"

# Public read-only handle inspection (zero private _* attribute probing):
h = c_2d["scale"]
assert h.written_names == frozenset({"y"})
assert h.param_names == ("x", "y")
assert h.contract is not None
```

Key properties:

- **Canonical shared LRU cache (zero array retention):** `for_target(...)` and
  `for_params(...)` share one thread-safe bounded LRU cache keyed on
  `(target, dtype, const_args, queue_token, device, compile_options)` with zero
  strong references to user NumPy arrays. Inspect or flush with
  `bundle.cache_stats()` and `bundle.clear_cache(reset_stats=True)`.
- **Public handle metadata:** Compiled stage handles and `NativeCKernel` expose
  read-only `.written_names`, `.param_names`, and `.contract` properties so
  downstream wrappers never reach into private attributes.
- **Seamless `DispatchBundle` interop:** Pass a specialized `StageBundle`
  directly into `DispatchBundle(bundle.specialize(...), targets=("opencl", "c"), stage_name="scale")`.

## Multi-target specialization (`DispatchBundle`)

`DispatchBundle` lazily specializes one generic `@kernel` (with `DType` and
`Const[...]` parameters) or `StageBundle` across `(dtype, *const_args)` and
hardware targets (`("c", "opencl", "cuda", "wasm")`), backing every call with
unified `CallPlan` shape/dtype/aliasing guards, thread-safe compile
deduplication, bounded LRU caching, and zero-allocation `.bind()` / `.replace()`:

```python
import numpy as np
from loopty import Arr, Const, DType, DispatchBundle, Fin, Real, dims, kernel

(n,) = dims("n")
T = DType("T", default=Real, kind="real_or_complex")


@kernel
def axpy_const(x: Arr[Fin[n], T], y: Arr[Fin[n], T], factor: Const[int] = 2):
    for i in Fin[n]:
        y[i] = factor * x[i] + 1.0


dispatch = DispatchBundle(axpy_const, targets=("c",))
x32 = np.array([1.0, 2.0, 3.0], dtype=np.float32)
y32 = np.zeros_like(x32)
dispatch(x32, y32, factor=3)
np.testing.assert_allclose(y32, 3.0 * x32 + 1.0)

# Reusable zero-copy binding in hot loops:
x64 = np.array([1.0, 2.0, 3.0], dtype=np.float64)
y64 = np.zeros_like(x64)
bound = dispatch.bind(x64, y64, factor=4)
bound()
np.testing.assert_allclose(y64, 4.0 * x64 + 1.0)
```

## Packaging multi-ISA AOT wheels (`loopty.aot.wheel`)

Downstream packages can ship pre-compiled multi-ISA shared libraries inside
their Python wheels so `import mypkg` achieves `< 20 ms` cold `dlopen` with
zero compiler invocations at runtime:

- **Define and build multi-ISA artifacts**: Describe one or more `AOTBundle`
  specs and build with `build_wheel_aot_artifacts(...)` (or the CLI
  `loopty aot-wheel-build`), producing ISA-tagged binaries
  (`x86_64_avx512`, `x86_64_avx2`, `aarch64_dotprod`, `aarch64_neon`,
  `generic`) and a SHA-256 `manifest.json`.
- **Integrate with Hatchling or setuptools**: Register `hatch_hook` /
  `make_hatch_build_hook(...)` or `run_build_ext_aot(...)` /
  `make_setuptools_build_ext(...)` in your package build config.
- **Load with CPUID ISA selection and fail-closed SHA-256 checks**:
  `load_wheel_aot_bundle(pkg, bundle_name, fallback_builder=..., verify_sha256=True)`
  selects the best ISA supported by the host CPU via `select_wheel_isa(...)`,
  verifies the `.so` SHA-256 digest before `dlopen` (refusing tampered files
  loudly instead of silently falling back), and invokes `fallback_builder`
  only for editable/source installs without wheel artifacts.

```python
import tempfile
from pathlib import Path
import numpy as np
from loopty import Arr, Fin, Real, Schedule, dims, kernel
from loopty.aot.wheel import (
    AOTBundle,
    build_wheel_aot_artifacts,
    load_wheel_aot_bundle,
)

(n,) = dims("n")


@kernel
def affine(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in Fin[n]:
        y[i] = 2.5 * x[i] + 1.25


with tempfile.TemporaryDirectory() as tmp:
    spec = AOTBundle(
        name="demo_ops",
        kernels={"affine": Schedule(affine)},
        openmp=False,
        verify_readback=True,
    )
    build_wheel_aot_artifacts([spec], Path(tmp), isa_targets=("generic",))
    loaded = load_wheel_aot_bundle(tmp, "demo_ops", verify_sha256=True)
    x = np.array([1.0, 2.0, 4.0])
    y = np.zeros_like(x)
    loaded.affine(x=x, y=y)
    np.testing.assert_allclose(y, 2.5 * x + 1.25)
```

## Typed C & Fortran FFI (`@loopty.foreign`)

Instead of hand-rolling `ctypes.CDLL` wrappers or raw C strings around
BLAS/LAPACK or existing numerical libraries, declare a typed contract with
`@loopty.foreign(...)`:

```python
from loopty import Arr, Fin, Int, Real, dims, foreign

m, n, k = dims("m n k")


@foreign(
    symbol="dgemm",
    library="openblas",
    abi="fortran",
    reads=("a", "b"),
    writes=("c",),
    thread_safe=True,
)
def blas_dgemm(
    m: Int,
    n: Int,
    k: Int,
    a: Arr[Fin[m], Fin[k], Real],
    b: Arr[Fin[k], Fin[n], Real],
    c: Arr[Fin[m], Fin[n], Real],
) -> None: ...
```

Key properties of `@loopty.foreign`:

- **Explicit memory effects & ABI**: `abi="c" | "fortran"` (handling Fortran
  trailing-underscore naming and pass-by-pointer scalars), `reads`, `writes`,
  `in_out`, `thread_safe`, `pure`, and `layout` let `LIRSchedule` reason safely
  about hoisting (`pure=True`) and OpenMP parallelism (`thread_safe=True`).
- **Compiled entry checks & AOT bundling**: Callers get compiled shape, dtype,
  layout, and aliasing validation, and `ForeignFunc` calls inside
  `@kernel(non_polyhedral=True)` / LIR bodies bundle cleanly into `StageBundle`
  and `loopty.aot` artifacts.
- **Honest provenance**: Every foreign call is tagged
  `"external-ffi-unverified"` (Loopty checks the call-site contract, never the
  external library body).

## Build a standalone native executable

`build_binary` links checked kernels with a C99 `main()` driver into a single
native executable (zero Python runtime) and verifies execution:

```python
driver_c = """
#include <stdio.h>
#include "saxpy_cli.h"

int main(void) {
    loopty_arena_t arena;
    loopty_arena_init_static(&arena);
    double *x = (double *)loopty_arena_alloc(&arena, 8 * sizeof(double), 64);
    double *y = (double *)loopty_arena_alloc(&arena, 8 * sizeof(double), 64);
    if (!x || !y) return 1;
    for (int i = 0; i < 8; ++i) { x[i] = (double)i; y[i] = 1.0; }
    saxpy(x, y, 2.0, 8);
    printf("%.1f\\n", y[7]);
    return 0;
}
"""

bin_art = aot.build_binary(
    [sched],
    driver_c,
    output_path="build/saxpy_cli",
    arena_bytes=4096,
    verify_execution=True,
)
```

## Zero-`malloc` fixed-capacity C arena (`loopty_arena_t`)

Every C99 AOT header and translation unit includes a compact fixed-capacity
bump arena with zero `malloc`/`calloc`/`free` calls:

- `loopty_arena_init(&arena, backing_buf, capacity_bytes)` binds a caller-owned
  buffer (or `loopty_arena_init_static(&arena)` binds a static backing buffer
  of `arena_bytes` bytes when `arena_bytes > 0`).
- `loopty_arena_alloc(&arena, bytes, alignment)` returns an aligned pointer or
  `NULL` if the explicit byte cap would be exceeded.
- `loopty_arena_reset`, `loopty_arena_used`, `loopty_arena_remaining`, and
  `loopty_arena_peak` provide O(1) reuse and high-water tracking.

## Self-contained WebAssembly bundles (`target="wasm"`)

Pass `target="wasm"` to `build_library` to emit freestanding `<name>.wasm.c`
(with optional SIMD128 intrinsics and fixed-capacity WASM static arena),
validated `<name>.wat`, and `<name>.wasm` whenever a local wasm32 toolchain
(`clang` + `wasm-ld`, `zig`, `emcc`, or `wat2wasm`) is available.

## Bundling external C99 helpers (`AOTExternalCModule`)

Downstream numerical packages often pair checked Loopty kernels with external
pure-C99 helpers (for example Morton sorting, FFTs, special-function routines,
or BLAS wrappers). Bundle both into **one** `lib<name>.so` / `lib<name>.a` /
standalone binary / `.wasm.c` using `AOTExternalCFunc` and
`AOTExternalCModule`:

```python
from loopty.backends import AOTExternalCFunc, AOTExternalCModule, AOTLibrary, build_library

ext = AOTExternalCModule(
    name="math_helpers",
    c_source="""
void ext_shift_f64(double *buf, double delta, int64_t n) {
    for (int64_t i = 0; i < n; ++i) buf[i] += delta;
}
""",
    functions=(
        AOTExternalCFunc(
            name="ext_shift_f64",
            arg_names=("buf", "delta", "n"),
            arg_dtypes=("float64*", "float64", "int64"),
            restype=None,
        ),
    ),
)

artifact = build_library(
    [sched],
    output_dir="build/mixed",
    name="mixed_solver",
    external_modules=[ext],
)
lib = AOTLibrary.load(artifact.shared_lib_path, verify_sha256=True)
lib.ext_shift_f64(buf, 1.5, len(buf))
```

External C99 functions share the same `<name>.h` header, `loopty_arena_t`, and
`loopty_aot_manifest_json()` symbol, can be invoked from `LIRKernel` bodies via
`LIRKernelCall` / `LIRCall`, and are recorded **strictly separately** from
checked Loopty kernels in `manifest.json` under `external_functions` /
`external_modules` with honest `evidence="external-c-unverified"` and source
SHA-256 digests.

## Native split-register `complex64` / `complex128` in LIR

`LIRArg` (`LIRParam`), `LIRAlloc`, `LIRLoad`, `LIRStore`, `LIRLet`, `LIRConst`,
and arithmetic operations (`+`, `-`, `*`, `/`, unary `-`, `conj`, `real`, `imag`,
`cabs`, `cexp`, `cexp_i`) natively support `dtype="complex64"` and
`dtype="complex128"`.

Across `emit_c`, `emit_wasm_c`, `emit_opencl`, and `emit_cuda`, complex buffers
use standard zero-copy interleaved NumPy layout (`double *z` with
`re = z[2 * i]`, `im = z[2 * i + 1]`) while loop-body arithmetic lowers to
explicit scalar `(re, im)` registers with zero `<complex.h>` dependencies, and
`AOTLibrary.load()` marshals `np.complex64` / `np.complex128` NumPy arrays and
Python `complex` scalars automatically.

## Build-time soundness and honest evidence labels

Every kernel in an AOT build passes through Loopty's zero-`loopy` verification
gates before compilation:

1. **S2 soundness (`check_basis`)**: honors `strict_soundness` and explicit
   `waive(...)` scopes.
2. **ISL `proof_gate`**: refuses any kernel with refuted facts (`0 refuted`).
3. **Optional live L2 Lean (`certify=True`)**: runs `Schedule.certify()` and
   only attaches `"Lean-proved"` when Lean proves every step.
4. **Proof L3 zero-`loopy` C99 readback (`verify_readback=True`)**: parses the
   emitted C99 back independently via `verify_c_readback` and refuses tampered
   or mismatched code. Plain sequential C99 is labelled `"readback-checked"`;
   OpenMP/SIMD pragma-annotated C99 is honestly labelled `"not read back"`
   while its pragma-free sequential C99 projection is checked separately
   (pass `verify_readback="strict"` to require plain C99 readback acceptance).

Evidence labels (`"Lean-proved"`, `"ISL-decided"`, `"readback-checked"`,
`"numerically tested"`, `"0 refuted"`, `"not read back"`) are recorded per
kernel in `manifest.json` and `loopty_aot_manifest_json()` and are never
conflated.

See [examples/aot_self_contained_demo.py](../examples/aot_self_contained_demo.py)
for an end-to-end multi-kernel demo (3D stencil + `4x12` tiled GEMM + 3D P2P)
verifying `< 5 ms` cold load, `< 1e-12` parity vs NumPy, zero Python/Loopy
shared-library dependencies, standalone binary execution, and WASM emission.
