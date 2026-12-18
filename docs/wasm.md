# WebAssembly + SIMD128 (`target="wasm"`)

Loopty compiles checked `@kernel`s and `Schedule`s straight into standalone, freestanding `wasm32` binaries with real **WebAssembly SIMD128 (`v128`)** vector instructions — with zero libc, zero Emscripten glue, and zero runtime overhead.

The same checked schedule that runs on NumPy, C, and OpenCL can be compiled into a single kilobyte-scale `.wasm` binary, inspected at the bytecode level for exact `0xFD` SIMD128 instruction counts, executed live against NumPy in `wasmtime`, `node` (V8), or `bun` (JavaScriptCore), and exported as a zero-dependency ES module (`.mjs`) or ready-to-deploy **Cloudflare Worker** (`.worker.js`).

## Quickstart

```python
from __future__ import annotations
import numpy as np
from loopty import Arr, Fin, Schedule, compile_wasm, kernel
from loopty.executor import emit_code

@kernel
def axpy(
    x: Arr[Fin[n], np.float32],
    y: Arr[Fin[n], np.float32],
    a: np.float32,
    out: Arr[Fin[n], np.float32],
):
    for i in out.dom:
        out[i] = a * x[i] + y[i]

sched = Schedule(axpy, target="wasm").vectorize(axpy.out.i)

# 1. Inspect the freestanding C99 source (no Wasm compiler required):
print(emit_code(sched))

# 2. Compile to a standalone 341-byte Wasm SIMD128 binary:
mod = compile_wasm(sched, simd128=True)
print(mod.size_bytes, mod.simd_opcode_count, mod.simd_opcode_breakdown)

# 3. Execute live in Wasmtime / Node (V8) / Bun with automatic shape inference:
x = np.linspace(-2.0, 2.0, 256, dtype=np.float32)
y = np.linspace(1.0, 3.0, 256, dtype=np.float32)
out = mod.run("axpy", x=x, y=y, a=np.float32(2.5), out=np.zeros_like(x))["out"]
assert np.allclose(out, 2.5 * x + y)

# 4. Save standalone .wasm + Browser/Node .mjs + Cloudflare Worker .worker.js:
mod.save("dist/axpy")
```

For standard Loopty differential testing against the native Python/NumPy specification, `LoopyExecutor(target="wasm").differential(axpy, sched, args)` works out of the box too.

## How freestanding Wasm32 + SIMD128 lowering works

1. **Checked polyhedral schedules first.** `Schedule(k, target="wasm")` reuses Loopty's `isl` dependence checker, `lanky` proof ledger, and C99 lowering (`SourceCTarget`). Any illegal cast, data race, or out-of-bounds access is still refused before code generation.
2. **Freestanding C99 post-processing (`emit_wasm_c` / `emit_code`).** Standard host headers (`<stdlib.h>`, `<stdio.h>`, `<math.h>`, `<omp.h>`) are stripped. Elementary intrinsics (`sqrtf`, `fabsf`, `floorf`, `ceilf`, `rintf`, and `float64` variants) lower to single native Wasm instructions via Clang builtins (`__builtin_sqrtf` → `f32.sqrt` / `f32x4.sqrt`). Transcendentals (`expf`, `logf`, `sinf`, `cosf`, `tanhf`, `powf`, etc.) are emitted selectively as self-contained inline minimax approximations (branchless for `expf` so LLVM vectorizes SwiGLU and Softmax into `f32x4` lanes), verified to `< 1e-6` (f32) and `< 1e-12` (f64) against `libm`.
3. **Aggressive `v128` auto-vectorization.** Pointer parameters carry `__restrict__`, and Loopty's `.vectorize(...)` / `#pragma omp simd` lowers to `#pragma clang loop vectorize(enable)`. Pass `fast_math=True` on `compile_wasm(...)` / `compile_wasm_module(...)` when floating-point reassociation is allowed so LLVM also vectorizes dot-product and RMSNorm reduction loops across 4-wide `f32x4` lanes.
4. **Multi-kernel bundling (`compile_wasm_module`).** Multiple schedules compile into a single `.wasm` module with deduplicated helpers and `__attribute__((export_name(...)))` entrypoints sharing one linear `WebAssembly.Memory` arena.
5. **Bytecode SIMD128 verification (`inspect_wasm_binary`).** Every compiled `WasmModule` decodes its own WebAssembly Code section (`section 10`) instruction-by-instruction and reports the exact count and mnemonic breakdown of real `0xFD` SIMD128 opcodes (`v128.load`, `f32x4.mul`, `f32x4.add`, `i16x8.extend_low_i8x16_s`, etc.) — `0` when compiled with `simd128=False`.

## Toolchains and runtimes

`emit_code(Schedule(k, target="wasm"))` and `emit_wasm_c(...)` need **no external tools**.

To compile `.wasm` binaries, `loopty.wasm` auto-detects toolchains in priority order:

1. `clang` + `wasm-ld` (from `PATH`, `LLVM_PATH`, or `LLVM_BIN`)
2. `zig cc` (`zig` on `PATH` or the PyPI `ziglang` wheel: `pip install "loopty[wasm]"`)
3. `emcc` (`-sSTANDALONE_WASM=1`)

To execute compiled modules from Python (`WasmModule.run`, `WasmModule.benchmark`, `WasmCompiled`, `LoopyExecutor(target="wasm")`), `loopty.wasm` auto-detects runtimes in priority order:

1. `wasmtime` (in-process Python binding, included in `pip install "loopty[wasm]"`)
2. `node` (Node.js V8 with native SIMD128)
3. `bun` (JavaScriptCore with native SIMD128)

## Browser and Cloudflare Worker deployment

`mod.save(out_dir, name="my_kernels")` writes three zero-dependency files:

- `my_kernels.wasm` — standalone stripped WebAssembly binary exporting all kernels, `memory`, and `__heap_base`.
- `my_kernels.mjs` — ES module with a 16-byte-aligned `WasmArena` bump allocator, automatic `memory.grow(...)`, typed-array marshalling (including `BigInt` handling for `int64` scalars), and `instantiate(wasmSource)` / `loadFromUrl(...)`.
- `my_kernels.worker.js` — Cloudflare Worker exposing `GET /health` (binary size, SIMD128 status, `v128` opcode count, kernel list) and `POST /run` (executes any exported kernel over JSON inputs).

## Showcase: 6.77 KB verified Wasm SIMD128 Edge-LLM

[`examples/wasm_edge_llm.py`](../examples/wasm_edge_llm.py) compiles a complete **Llama / SmolLM2-135M / Qwen2.5-compatible Transformer decoder** from ~90 lines of formally verified Loopty `@kernel`s into a **single 6,929-byte (6.77 KB) standalone `.wasm` binary**:

- `rmsnorm` — RMSNorm using native Wasm `f32.sqrt`
- `apply_rope` — NeoX / Llama rotary position embedding (unrolled + vectorized)
- `q8_gemv` — GGML-compatible `Q8_0` 8-bit group-quantized GEMV (32-element blocks)
- `q4_gemv` — GGML-compatible `Q4_0` 4-bit packed GEMV (32-element blocks, `~0.56 B/param`)
- `swiglu_mul` — `SiLU(gate) * up` using branchless vectorized inline `expf`
- `gqa_decode_attention` — Grouped-Query Attention derived to online-softmax FlashAttention via `Schedule.split(...).running(...).offset(..., by=running_max).contract(...)`
- `residual_add` — vectorized residual stream addition

### Live V8 WebAssembly measurements (`node v24.22.3`, `ziglang 0.17.1`)

| Metric | Measured value |
| --- | --- |
| Formal verification ledger (`lanky` / `isl`) | **0 `REFUTED`** (`61 DECIDED`, `53 ASSUMED`, `3 TESTED`) |
| Standalone `.wasm` size (all 7 kernels) | **6,929 B (6.77 KB)** SIMD128 · 4,235 B (4.14 KB) scalar |
| Verified `0xFD` SIMD128 (`v128`) instructions | **351** (`f32x4.add: 57`, `f32x4.mul: 56`, `v128.load: 38`, `f32x4.convert_i32x4_s: 16`, …) |
| Live V8 2-layer `Q4_0` decode parity vs NumPy | **`max_abs_err = 1.49e-6`** (exact argmax token match) |
| **SmolLM2-135M (`Q4_0`, 30L, `9Q/3KV`)** | **3.51 ms/layer** SIMD128 vs 9.94 ms scalar (**2.83× speedup**) → **9.5 tok/s** single-threaded in V8; **96.2 MB** total (**31.8 MB headroom** in a 128 MB Cloudflare Worker) |
| **Stories-15M (`Q8_0`, 6L, `6Q/2KV`)** | **1.03 ms/layer** SIMD128 vs 2.14 ms scalar (**2.07× speedup**) → **161.2 tok/s** single-threaded in V8; **17.3 MB** total (**110.7 MB headroom** in a 128 MB Cloudflare Worker) |

Run the showcase and export a deployable Cloudflare Worker (`wrangler.toml`, `worker.js`, `engine.mjs`, `edge_llm.wasm`):

```sh
python examples/wasm_edge_llm.py
python examples/wasm_edge_llm.py --export-worker /tmp/edge-llm-worker
lanky check examples/wasm_edge_llm.py
```

For GPU backends (OpenCL and CUDA), see [GPU schedules and generated code](gpu.md) and [CUDA](cuda.md).
