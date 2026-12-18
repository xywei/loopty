# WebAssembly + SIMD128 (`target="wasm"`)

Loopty compiles checked `@kernel`s and `Schedule`s straight into standalone, freestanding `wasm32` binaries with real **WebAssembly 2.0 + SIMD128 (`v128`)** vector instructions — with zero libc, zero Emscripten glue, and zero runtime overhead.

The same checked schedule that runs on NumPy, C, and OpenCL compiles into a single kilobyte-scale `.wasm` binary, decodes its own Code section to verify exact `0xFD` SIMD128 opcodes (including `i32x4.dot_i16x8_s`), runs live against NumPy in `wasmtime`, `node` (V8), or `bun` (JavaScriptCore), and exports a zero-dependency ES module (`.mjs`) plus a Cloudflare `workerd` **`CompiledWasm`** Worker bundle (`.worker.js` + `wrangler.toml`).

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

# 2. Compile to a standalone ~340-byte Wasm SIMD128 binary:
mod = compile_wasm(sched, simd128=True)
print(mod.size_bytes, mod.simd_opcode_count, mod.simd_opcode_breakdown)

# 3. Execute live in Wasmtime / Node (V8) / Bun with automatic shape inference:
x = np.linspace(-2.0, 2.0, 256, dtype=np.float32)
y = np.linspace(1.0, 3.0, 256, dtype=np.float32)
out = mod.run("axpy", x=x, y=y, a=np.float32(2.5), out=np.zeros_like(x))["out"]
assert np.allclose(out, 2.5 * x + y)

# 4. Save .wasm + Browser/Node .mjs + Cloudflare workerd .worker.js + wrangler.toml:
mod.save("dist/axpy")
```

For standard Loopty differential testing against the native Python/NumPy specification, `LoopyExecutor(target="wasm").differential(axpy, sched, args)` works out of the box too.

## How freestanding Wasm32 + SIMD128 lowering works

1. **Checked polyhedral schedules first.** `Schedule(k, target="wasm")` reuses Loopty's `isl` dependence checker, `lanky` proof ledger, and C99 lowering (`SourceCTarget`). Any illegal cast, data race, or out-of-bounds access is refused before code generation.
2. **Freestanding C99 post-processing (`emit_wasm_c` / `emit_code`).** Host headers (`<stdlib.h>`, `<stdio.h>`, `<math.h>`, `<omp.h>`) are stripped. Elementary intrinsics (`sqrtf`, `fabsf`, `floorf`, `ceilf`, `rintf`, and `float64` variants) lower directly to single native Wasm instructions (`__builtin_sqrtf` → `f32.sqrt` / `f32x4.sqrt`). Transcendentals (`expf`, `logf`, `sinf`, `cosf`, `tanhf`, `powf`, etc.) are emitted selectively as self-contained inline minimax approximations (branchless for `expf` so LLVM vectorizes SwiGLU and Softmax into `f32x4` lanes), verified to `< 1e-5` (f32) against NumPy.
3. **WebAssembly 2.0 + SIMD128 + exactness-aware math flags.** Compilation enables baseline WebAssembly 2.0 features (`+simd128+nontrapping_fptoint+bulk_memory+sign_ext`). Pointer parameters carry `__restrict__`, and `.vectorize(...)` / `#pragma omp simd` lowers to `#pragma clang loop vectorize(enable)`. When `fast_math=None` (default), Loopty checks every kernel's output exactness via `allows_contraction`: non-exact schedules enable associative FP math (preserving `INFINITY` for `reduce_max`/`running_max`), while `exact` outputs keep strict IEEE rounding (`-fno-fast-math`).
4. **Bit-exact `i32x4.dot_i16x8_s` SIMD128 lowering.** LLVM's wasm32 backend does not reliably auto-match `i32x4.dot_i16x8_s` (8 MACs per instruction) from scalar integer loops. When `simd128=True`, `loopty.wasm` lowers exact 32-element `int8 × int8` and packed 4-bit `uint8 × int8` block dot-product reductions to bit-exact `<wasm_simd128.h>` `wasm_i32x4_dot_i16x8` helpers (leaving `simd128=False` scalar builds untouched).
5. **Bytecode SIMD128 verification (`inspect_wasm_binary`).** Every compiled `WasmModule` decodes its own WebAssembly Code section (`section 10`) instruction-by-instruction and reports the exact count and mnemonic breakdown of real `0xFD` SIMD128 opcodes (`v128.load`, `i32x4.dot_i16x8_s`, `f32x4.mul`, `f32x4.add`, etc.) — `0` when compiled with `simd128=False`.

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

## Browser and Cloudflare `workerd` (`CompiledWasm`) deployment

Cloudflare Workers (`workerd`) forbids dynamic `WebAssembly.compile(bytes)` at runtime and requires static `CompiledWasm` module imports instantiated synchronously via `new WebAssembly.Instance(wasmModule, imports)`.

`mod.save(out_dir, name="my_kernels")` writes four zero-dependency files:

- `my_kernels.wasm` — standalone stripped WebAssembly binary exporting all kernels, `memory`, and `__heap_base`.
- `my_kernels.mjs` — ES module with a 16-byte-aligned `WasmArena` bump allocator, synchronous `instantiateSync(wasmModule)` (for `workerd`), async `instantiate(bytesOrResponse)`, `loadFromUrl(...)`, and `createWorkerHandler(wasmSource)`.
- `my_kernels.worker.js` — authentic Cloudflare `workerd` Worker using static `import wasmModule from "./my_kernels.wasm"` + `createWorkerHandler(wasmModule)` (`GET /health` and `POST /run`).
- `wrangler.toml` — Wrangler config with `[[rules]] type = "CompiledWasm"` for `**/*.wasm`.

## Showcase: 7.53 KB verified Wasm SIMD128 Edge-LLM & Head-to-Head Showdown

[`examples/wasm_edge_llm.py`](../examples/wasm_edge_llm.py) compiles a complete **Llama / SmolLM2-135M / Qwen2.5-compatible Transformer decoder** — `rmsnorm`, `apply_rope`, dynamic `quantize_q8_vec`, Gen-2 multi-row `x`-reuse blocked `q4_q8_gemv` & `q8_q8_gemv` (lowering to **48 native `i32x4.dot_i16x8_s` instructions**), `swiglu_mul`, unit-stride fused `gqa_decode_attention`, and `residual_add` — into a **single 7,715-byte (7.53 KB) standalone `.wasm` binary** with **535 `v128` SIMD128 ops**, **0 `REFUTED` formal verification obligations**, and **`max_abs_err = 4.17e-7`** vs NumPy on live 2-layer `Q4_0 × Q8_0` V8 decoding.

[`examples/bench_wasm_llm.py`](../examples/bench_wasm_llm.py) benchmarks Loopty head-to-head against real **`@wllama/wllama` (`llama.cpp` Wasm)**, **`onnxruntime-web`**, and **Pure JS `TypedArray`** in the **exact same single-threaded Node.js `v24.22.3` V8 runtime** (`ziglang 0.17.1`, `vocab=512` matched across full-stack runs):

### SmolLM2-135M (`Q4_0`, 30 layers, `dim=576`, `hidden=1536`, `9Q/3KV`)

| Engine | `.wasm` Size | Cold Start | RSS (MB) | Layer (ms) | Decode (tok/s) | CF Worker 128 MB |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| **Loopty Gen-2 SIMD128 (`i32x4.dot_i16x8_s`)** | **7.53 KB** | **0.9 ms** | 195.6 *(70.7 MB Wasm)* | **1.51 ms** | **22.1** | **YES** |
| `@wllama/wllama` (`llama.cpp` Wasm) | 9.66 MB | 2031.4 ms | 505.3 | 2.47 ms | 13.5 | NO |
| `onnxruntime-web` (INT8, proj+MLP only) | 14.16 MB | 1138.8 ms | 192.5 | 3.37 ms | 9.9 | NO |
| Loopty Gen-1 SIMD128 (FP32 dequant) | 8.65 KB | 0.8 ms | 195.2 | 3.95 ms | 8.4 | YES |
| Loopty Scalar Wasm (`simd128=False`) | 6.50 KB | 2.6 ms | 193.5 | 10.94 ms | 3.0 | YES |
| Pure JS (`TypedArray`) | 0 B (JS) | 88.8 ms | 136.6 | 17.78 ms | 1.9 | YES |

### Stories-15M (`Q8_0`, 6 layers, `dim=288`, `hidden=768`, `6Q/2KV`)

| Engine | `.wasm` Size | Cold Start | RSS (MB) | Layer (ms) | Decode (tok/s) | CF Worker 128 MB |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| **Loopty Gen-2 SIMD128 (`i32x4.dot_i16x8_s`)** | **7.53 KB** | **1.5 ms** | **75.4** | **0.43 ms** | **389.1** | **YES** |
| Loopty Gen-1 SIMD128 (FP32 dequant) | 8.65 KB | 0.9 ms | 74.7 | 0.77 ms | 216.7 | YES |
| `@wllama/wllama` (`llama.cpp` Wasm) | 9.66 MB | 895.5 ms | 267.4 | 1.07 ms | 155.4 | NO |
| `onnxruntime-web` (INT8, proj+MLP only) | 14.16 MB | 703.4 ms | 155.0 | 1.35 ms | 123.1 | NO |
| Loopty Scalar Wasm (`simd128=False`) | 6.50 KB | 0.8 ms | 74.4 | 1.79 ms | 93.2 | YES |
| Pure JS (`TypedArray`) | 0 B (JS) | 6.5 ms | 73.9 | 7.38 ms | 22.6 | YES |

On **SmolLM2-135M (`Q4_0`)**, Loopty Gen-2 is **1.64× faster than `wllama` (`llama.cpp` Wasm)**, **2.23× faster than `onnxruntime-web` INT8**, **7.25× faster than scalar Wasm**, and **11.8× faster than pure JS** — while shipping a `.wasm` binary **1,313× smaller than `wllama`** and **1,926× smaller than `onnxruntime-web`**, with sub-millisecond cold start (**0.9 ms** vs **2,031 ms**) and **70.7 MB** Wasm linear memory (fitting SmolLM2-135M with full vocab at **96.2 MB** inside a single 128 MB Cloudflare Worker). On **Stories-15M (`Q8_0`)**, Loopty reaches **389.1 tok/s** (**2.50× faster than `wllama`**, **3.16× faster than `onnxruntime-web`**).

Reproduce the showcase, export a deployable Cloudflare Worker, or run the head-to-head showdown:

```sh
python examples/wasm_edge_llm.py
python examples/wasm_edge_llm.py --export-worker /tmp/edge-llm-worker
python examples/bench_wasm_llm.py --deps /tmp/loopty_wasm_bench_deps
lanky check examples/wasm_edge_llm.py
```

For GPU backends (OpenCL and CUDA), see [GPU schedules and generated code](gpu.md) and [CUDA](cuda.md).
