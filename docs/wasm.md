# WebAssembly + SIMD128 & Relaxed SIMD (`target="wasm"`)

Loopty compiles checked `@kernel`s and `Schedule`s straight into standalone, freestanding `wasm32` binaries with real **WebAssembly 2.0 + SIMD128 (`v128`)** and optional **WebAssembly Relaxed SIMD (`relaxed_simd=True`)** vector instructions — with zero libc, zero Emscripten glue, and zero runtime overhead.

The same checked schedule that runs on NumPy, C, and OpenCL compiles into a single kilobyte-scale `.wasm` binary, decodes its own Code section to verify exact `0xFD` SIMD128 and Relaxed SIMD opcodes (`i16x8.relaxed_dot_i8x16_i7x16_s`, `f32x4.relaxed_madd`, `i32x4.dot_i16x8_s`), runs live against NumPy in `wasmtime`, `node` (V8), or `bun` (JavaScriptCore), and exports a zero-dependency ES module (`.mjs`) plus a Cloudflare `workerd` **`CompiledWasm`** Worker bundle (`.worker.js` + `wrangler.toml`).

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
3. **WebAssembly 2.0 + SIMD128 + optional Relaxed SIMD (`relaxed_simd=True`).** Compilation enables baseline WebAssembly 2.0 features (`+simd128+nontrapping_fptoint+bulk_memory+sign_ext`). Setting `relaxed_simd=True` (supported natively in V8 / Node.js, Chrome, and Cloudflare Workers; `False` by default for maximum portability across Safari/Firefox/older engines) adds `+relaxed_simd` (`-mrelaxed-simd`) and hardware FMA contraction (`f32x4.relaxed_madd` → `vfmadd231ps`). Pointer parameters carry `__restrict__`, and `.vectorize(...)` / `#pragma omp simd` lowers to `#pragma clang loop vectorize(enable)`. When `fast_math=None` (default), Loopty checks every kernel's output exactness via `allows_contraction`: non-exact schedules enable associative FP math + FMA contraction (preserving `INFINITY` for `reduce_max`/`running_max`), while `exact` outputs keep strict IEEE rounding (`-fno-fast-math`).
4. **Bit-exact SIMD128 & Relaxed-SIMD quantized block-dot lowering.** LLVM's wasm32 backend does not reliably auto-match integer dot-product instructions from scalar loops. When `simd128=True`, `loopty.wasm` lowers exact 32-element `int8 × int8` and packed 4-bit `uint8 × int8` block reductions — and fuses contiguous 4-row packed tiles into vector-transposed `v128` accumulators:
   - **`relaxed_simd=True`**: Unsigned 4-bit nibbles `w_u4 ∈ [0, 15] ⊂ [0, 127]` lower directly to `i16x8.relaxed_dot_i8x16_i7x16_s` (`vpmaddubsw`) with a 4-row `int16` fold (max `16 × 127 × 15 = 30,480 < 32,767`, mathematically overflow-free!) feeding a **single** `i32x4.extadd_pairwise_i16x8_s` per 4 rows + `f32x4.relaxed_madd`. Signed `int8 × int8` splits `x_q` once per block into disjoint `x_pos = max(x_q, 0)` and `x_neg = max(-x_q, 0)` (`∈ [0, 127]`, exact with zero `int16` overflow!) for `i16x8.relaxed_dot_i8x16_i7x16_s`.
   - **`relaxed_simd=False` (portable baseline)**: Lowers identically verified schedules to `i32x4.dot_i16x8_s` + `v128.load8x8_s` + 4×4 vector transpose.
   - **`simd128=False` (scalar)**: Leaves generated C99 completely untouched.
5. **Bytecode SIMD128 & Relaxed-SIMD verification (`inspect_wasm_binary`).** Every compiled `WasmModule` decodes its own WebAssembly Code section (`section 10`) instruction-by-instruction and reports the exact count and mnemonic breakdown of real `0xFD` SIMD128 & Relaxed-SIMD opcodes (`i16x8.relaxed_dot_i8x16_i7x16_s`, `i32x4.relaxed_dot_i8x16_i7x16_add_s`, `f32x4.relaxed_madd`, `i32x4.dot_i16x8_s`, `v128.load`, etc.) — `0` when compiled with `simd128=False`.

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

## Showcase: 11.31 KB Verified Gen-3 Relaxed-SIMD Edge-LLM & V8 Roofline Showdown

[`examples/wasm_edge_llm.py`](../examples/wasm_edge_llm.py) compiles a complete **Llama / SmolLM2-135M / Qwen2.5-compatible Transformer decoder** — `rmsnorm`, `apply_rope`, fused `quantize_q8_vec_sum` (computing `x_scale`, `x_q`, and per-block `x_sum` in one pass), 8-row packed `q4_q8_gemv_packed` & `q8_q8_gemv_packed` (with fused `QKV`), fused 16-row `q4_q8_gate_up_swiglu` & `q8_q8_gate_up_swiglu`, zero-copy token-major `[seq, n_kv, head_dim]` `gqa_decode_attention_zc`, and `residual_add` — into a **single 11,580-byte (11.31 KB) standalone `.wasm` binary** with **992 `v128` ops** (**144 `i16x8.relaxed_dot_i8x16_i7x16_s`**, **43 `f32x4.relaxed_madd`**, **54 `i32x4.extadd_pairwise_i16x8_s`**), **0 `REFUTED` formal verification obligations** (`187 ASSUMED, 126 DECIDED` across all 16 kernels), and **`max_abs_err = 4.77e-7`** vs NumPy on live 2-layer `Q4_0 × Q8_0` V8 decoding (and **`4.17e-7`** in portable `relaxed_simd=False` mode, **12.59 KB**, 192 `i32x4.dot_i16x8_s` ops).

[`examples/bench_wasm_llm.py`](../examples/bench_wasm_llm.py) benchmarks all Loopty generations head-to-head against real **`@wllama/wllama` (`llama.cpp` Wasm)**, **`onnxruntime-web`**, and **Pure JS `TypedArray`** in the **exact same single-threaded Node.js `v24.22.3` V8 runtime** (Intel Core i7-8650U, AVX2 without AVX-VNNI, `ziglang 0.17.1`, `vocab=512` matched across full-stack runs), alongside a raw V8 `v128.load` memory-bandwidth ceiling microbenchmark (**L3 2 MB = `28.26 GB/s`**, **DRAM 64 MB = `15.23 GB/s`**):

### SmolLM2-135M (`Q4_0`, 30 layers, `dim=576`, `hidden=1536`, `9Q/3KV`, 66.4 MB streamed/tok)

| Engine | `.wasm` Size | Cold Start | RSS (MB) | Layer (ms) | Eff. GB/s | Decode (tok/s) | CF Worker 128 MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Loopty Gen-3 Relaxed-SIMD (packed+fused)** | **11.31 KB** | **2.6 ms** | 194.4 *(70.7 MB Wasm)* | **0.36 ms** | **6.15** | **92.6** | **YES** |
| **Loopty Gen-3 Portable SIMD128 (packed+fused)** | **12.59 KB** | **2.3 ms** | 194.6 | **0.57 ms** | **3.85** | **58.0** | **YES** |
| Loopty Gen-2 SIMD128 (`i32x4.dot_i16x8_s`) | 7.45 KB | 0.6 ms | 196.6 | 0.80 ms | 2.78 | 41.9 | YES |
| `onnxruntime-web` (INT8, proj+MLP only) | 14.16 MB | 403.2 ms | 179.2 | 1.58 ms | 1.40 | 21.1 | NO |
| `@wllama/wllama` (`llama.cpp` Wasm) | 9.66 MB | 1242.3 ms | 470.6 | 1.62 ms | 1.37 | 20.6 | NO |
| Loopty Gen-1 SIMD128 (FP32 dequant) | 19.71 KB | 0.6 ms | 195.0 | 1.92 ms | 1.15 | 17.3 | YES |
| Loopty Scalar Wasm (`simd128=False`) | 18.74 KB | 0.5 ms | 193.3 | 5.17 ms | 0.43 | 6.4 | YES |
| Pure JS (`TypedArray`) | 0 B (JS) | 50.2 ms | 135.3 | 8.18 ms | 0.27 | 4.1 | YES |

### Stories-15M (`Q8_0`, 6 layers, `dim=288`, `hidden=768`, `6Q/2KV`, 5.97 MB L3-resident)

| Engine | `.wasm` Size | Cold Start | RSS (MB) | Layer (ms) | Eff. GB/s | Decode (tok/s) | CF Worker 128 MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Loopty Gen-3 Relaxed-SIMD (packed+fused)** | **11.31 KB** | **0.6 ms** | **75.6** | **0.13 ms** | **7.62** | **1275.2** | **YES** |
| **Loopty Gen-3 Portable SIMD128 (packed+fused)** | **12.59 KB** | **0.7 ms** | **75.1** | **0.16 ms** | **6.24** | **1045.1** | **YES** |
| Loopty Gen-2 SIMD128 (`i32x4.dot_i16x8_s`) | 7.45 KB | 0.5 ms | 75.1 | 0.26 ms | 3.80 | 636.9 | YES |
| Loopty Gen-1 SIMD128 (FP32 dequant) | 19.71 KB | 0.6 ms | 74.7 | 0.38 ms | 2.63 | 440.4 | YES |
| `@wllama/wllama` (`llama.cpp` Wasm) | 9.66 MB | 443.2 ms | 297.6 | 0.53 ms | 1.89 | 316.6 | NO |
| `onnxruntime-web` (INT8, proj+MLP only) | 14.16 MB | 443.2 ms | 164.5 | 0.96 ms | 1.03 | 173.3 | NO |
| Loopty Scalar Wasm (`simd128=False`) | 18.74 KB | 0.6 ms | 74.5 | 1.51 ms | 0.66 | 110.5 | YES |
| Pure JS (`TypedArray`) | 0 B (JS) | 4.9 ms | 73.1 | 2.66 ms | 0.37 | 62.7 | YES |

### Gen-3 Per-Stage Profile & V8 Roofline Analysis (`SmolLM2-135M`, `373.6 µs/layer`)

| Stage | Latency (µs/layer) | Share | Optimization |
| --- | ---: | ---: | --- |
| `gate_up_swiglu` (`2×1536×576` + SiLU) | 174.4 | 46.7% | 16-row `x_q` reuse + inline `f32x4` SwiGLU |
| `down_proj` (`576×1536`) | 79.2 | 21.2% | 8-row packed `i16x8.relaxed_dot` + `extadd_pairwise` |
| `qkv_proj` (`960×576`, fused) | 49.7 | 13.3% | Single fused QKV matvec (1 pass over `x_q`) |
| `o_proj` (`576×576`) | 29.9 | 8.0% | 8-row packed `i16x8.relaxed_dot` + `relaxed_madd` |
| `gqa_decode_attention_zc` | 18.5 | 5.0% | Zero-copy `[seq, n_kv, d]` KV cache + `relaxed_madd` |
| `quantize_q8_vec_sum` (4 calls) | 14.3 | 3.8% | Fused `scale` + `int8` + `x_sum` per 32-el block |
| `rmsnorm` + `kv_write` + `residual` + `rope` | 7.5 | 2.0% | `f32x4` vectorized, zero KV slice copies |

On **SmolLM2-135M (`Q4_0`)**, Loopty Gen-3 Relaxed-SIMD reaches **92.6 tok/s** (**4.50× faster than `wllama`**, **4.39× faster than `onnxruntime-web`**, **2.21× faster than Gen-2**, **14.5× faster than scalar Wasm**, and **22.6× faster than pure JS**) while shipping a `.wasm` binary **875× smaller than `wllama`** and **1,282× smaller than `onnxruntime-web`**, with **40.4% of raw V8 `v128.load` DRAM bandwidth (`6.15 / 15.23 GB/s`)** and **~86% of Kaby Lake's single-core AVX2 `vpmaddubsw` + nibble-unpack port ceiling** (the GEMV stages spend **333.2 µs** of the 373.6 µs layer). Even portable baseline SIMD128 (`relaxed_simd=False`) hits **58.0 tok/s** (**2.82× faster than `wllama`**). On **Stories-15M (`Q8_0`)**, Loopty Gen-3 hits **1,275.2 tok/s** (**4.03× faster than `wllama`**, **7.36× faster than `onnxruntime-web`**).

Reproduce the showcase, export a deployable Cloudflare Worker, or run the head-to-head showdown:

```sh
python examples/wasm_edge_llm.py
python examples/wasm_edge_llm.py --export-worker /tmp/edge-llm-worker
python examples/bench_wasm_llm.py --deps /tmp/loopty_wasm_bench_deps
lanky check examples/wasm_edge_llm.py
```

For GPU backends (OpenCL and CUDA), see [GPU schedules and generated code](gpu.md) and [CUDA](cuda.md).
