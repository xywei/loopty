# Ahead-of-Time (AOT) libraries, binaries & peer backends

Loopty can compile one or more checked kernels into a **self-contained native
shared library** (`lib<name>.so` / `.dylib`), **static archive**
(`lib<name>.a`), **standalone native executable**, or **freestanding
WebAssembly bundle** (`.wasm` / `.wat` / `.wasm.c`) with **zero Python,
`loopy`, `islpy`, or OpenCL runtime dependencies**.

The builder lives in `loopty.backends.aot` and is lazily exposed as
`loopty.aot` (plus `build_library`, `build_binary`, `AOTKernelSpec`,
`AOTBuildManifest`, `AOTBuildArtifact`, and `AOTLibrary` from `loopty` and
`loopty.backends`).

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

> **Call-time validation (Python vs. direct C / `ctypes`):**
> `AOTKernelHandle` enforces array shapes, `.assume(...)` size conditions,
> typed index-array bounds, and undecided indirect/guarded subscript bounds
> before entering native code. Direct C or raw `ctypes` callers invoking the
> exported `<name>(...)` symbol bypass Python checks and must call the exported
> `<name>__loopty_entry_check(...)` (and, when declared in `<name>.h`,
> `<name>_loopty_bounds_check(...)`) function or validate inputs themselves.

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
