# WebAssembly + SIMD128 & Relaxed SIMD (`target="wasm"`)

Loopty compiles checked `@kernel`s and `Schedule`s straight into standalone, freestanding `wasm32` binaries with real **WebAssembly 2.0 + SIMD128 (`v128`)** and optional **WebAssembly Relaxed SIMD (`relaxed_simd=True`)** vector instructions — with zero libc, zero Emscripten glue, and zero runtime overhead.

The same checked schedule that runs on NumPy, C, and OpenCL compiles into a single kilobyte-scale `.wasm` binary, decodes its own Code section to verify exact `0xFD` SIMD128 and Relaxed SIMD opcodes (`i16x8.relaxed_dot_i8x16_i7x16_s`, `f32x4.relaxed_madd`, `i32x4.dot_i16x8_s`), runs live against NumPy in `wasmtime`, `node` (V8), or `bun` (JavaScriptCore), and exports a zero-dependency ES module (`.mjs`) plus a Cloudflare `workerd` **`CompiledWasm`** Worker bundle (`.worker.js` + `wrangler.toml`).

## Quickstart

```python
from __future__ import annotations
import numpy as np
from loopty import Arr, Fin, Schedule, compile_wasm, kernel
from loopty.backends.executor import emit_code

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
3. **WebAssembly 2.0 + SIMD128 + optional Relaxed SIMD (`relaxed_simd=True`).** Compilation enables baseline WebAssembly 2.0 features (`+simd128+nontrapping_fptoint+bulk_memory+sign_ext`). Setting `relaxed_simd=True` (supported natively in V8 / Node.js, Chrome, and Cloudflare Workers; `False` by default for maximum portability across Safari/Firefox/older engines) adds `+relaxed_simd` (`-mrelaxed-simd`) and hardware FMA contraction (`f32x4.relaxed_madd` → `vfmadd231ps`). Pointer parameters carry `__restrict__`, and `.vectorize(...)` / `#pragma omp simd` lowers to `#pragma clang loop vectorize(enable)`. When `fast_math=None` (default), Loopty checks every kernel's output exactness via `allows_contraction`: non-exact schedules enable associative FP math + FMA contraction (preserving `INFINITY` for `reduce_max`/`running_max`), while `exact` outputs keep strict IEEE rounding (`-fno-fast-math`). A kernel from a step that corrects how operations round, such as a compensated sum, keeps it too, and `fast_math=True` is refused for it.
4. **Bit-exact SIMD128 & Relaxed-SIMD quantized block-dot lowering.** LLVM's wasm32 backend does not reliably auto-match integer dot-product instructions from scalar loops. When `simd128=True`, `loopty.backends.wasm` lowers exact 32-element `int8 × int8` and 32/64-element packed 4-bit `uint8 × int8` block reductions — and fuses contiguous 4-row packed tiles into vector-transposed `v128` accumulators:
   - **`relaxed_simd=True`**: Unsigned 4-bit nibbles `w_u4 ∈ [0, 15] ⊂ [0, 127]` lower in `relaxed_dot_mode="auto"` (default) to `i16x8.relaxed_dot_i8x16_i7x16_s` (`0x112`, `vpmaddubsw`) with an overflow-free 4-row `int16` fold (`16 × 127 × 15 = 30,480 < 32,767`) feeding a single `i32x4.extadd_pairwise_i16x8_s` for 32-element blocks, and to `i32x4.relaxed_dot_i8x16_i7x16_add_s` (`0x113`, `vpdpbusd`) accumulating 4 × 16-byte chunks directly into one `i32x4` for 64-element blocks (plus `f32x4.relaxed_madd`; pass `relaxed_dot_mode="i32x4"` or `"i16x8"` to override). Signed `int8 × int8` lowers to `v128.load8x8_s + i32x4.dot_i16x8_s + f32x4.relaxed_madd`, empirically **2.0× faster** on production Cloudflare edge CPUs than sign-splitting.
   - **`relaxed_simd=False` (portable baseline)**: Lowers identically verified schedules to `i32x4.dot_i16x8_s` + `v128.load8x8_s` + 4×4 vector transpose.
   - **`simd128=False` (scalar)**: Leaves generated C99 completely untouched.
5. **Multi-kernel in-Wasm pipeline glue (`entry_glue`).** Pass `entry_glue="<freestanding C>"` to `compile_wasm`, `compile_wasm_module`, or `emit_wasm_c` to export a single-call in-Wasm pipeline (e.g., an entire multi-layer Transformer token step or Batch-4 prefill) that directly invokes the bundled Loopty-verified kernels inside Wasm without host↔Wasm trampoline crossings. Bundled kernels are automatically tagged `noinline` when `entry_glue` is present, shrinking `.wasm` code size by ~1.5× and accelerating V8 TurboFan tier-up.
6. **Bytecode SIMD128 & Relaxed-SIMD verification (`inspect_wasm_binary`).** Every compiled `WasmModule` decodes its own WebAssembly Code section (`section 10`) instruction-by-instruction and reports the exact count and mnemonic breakdown of real `0xFD` SIMD128 & Relaxed-SIMD opcodes (`i16x8.relaxed_dot_i8x16_i7x16_s`, `i32x4.relaxed_dot_i8x16_i7x16_add_s`, `f32x4.relaxed_madd`, `i32x4.dot_i16x8_s`, `v128.load`, etc.) — `0` when compiled with `simd128=False`.

## Toolchains and runtimes

`emit_code(Schedule(k, target="wasm"))` and `emit_wasm_c(...)` need **no external tools**.

To compile `.wasm` binaries, `loopty.backends.wasm` auto-detects toolchains in priority order:

1. `clang` + `wasm-ld` (from `PATH`, `LLVM_PATH`, or `LLVM_BIN`)
2. `zig cc` (`zig` on `PATH` or the PyPI `ziglang` wheel: `pip install "loopty[wasm]"`)
3. `emcc` (`-sSTANDALONE_WASM=1`)

To execute compiled modules from Python (`WasmModule.run`, `WasmModule.benchmark`, `WasmCompiled`, `LoopyExecutor(target="wasm")`), `loopty.backends.wasm` auto-detects runtimes in priority order:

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

## Live Cloudflare Workers Free Plan & 5-Engine Real-Pretrained-Weights Showdown (Gen-4 / Gen-5)

Gen-4 and Gen-5 extend [`examples/wasm_edge_llm.py`](../examples/wasm_edge_llm.py) across **34 formally verified Loopty `@kernel`s (`496 ASSUMED, 376 DECIDED, 0 REFUTED`)**:

- **Fused `rmsnorm_quantize_q8` & `res_rmsnorm_quantize_q8`**: Contracts the normalized activation block onto the stack (`norm_blk[32]`), fusing every `residual_add + rmsnorm + quantize_q8_vec_sum` pass into a single kernel with zero intermediate `xn` buffer.
- **Unified 4-row packed layout (`[m4, nb, 4, blk]`)**: Eliminates x86 `xmm` register spills on `Q8_0` (`v128.load8x8_s + i32x4.dot_i16x8_s + f32x4.relaxed_madd`, **2.0× faster on live Cloudflare edge** than Gen-3 sign-splitting) and shares the exact same weight buffer between single-token decode and **Batch-4 Prefill GEMMs** (`q4_q8_gemm_b4`, `q8_q8_gemm_b4`, `q4_q8_gate_up_swiglu_b4`, `q8_q8_gate_up_swiglu_b4`) with zero duplicate weights.
- **Single-call in-Wasm pipeline (`entry_glue`)**: `decode_token_q4`, `decode_token_q8`, `prefill_b4_q4`, and `prefill_b4_q8` execute all 30 layers + LM head + argmax in **one** Wasm call (`32.21 KB` raw / **`9.52 KB` gzipped** for full Gen-4 Q4+Q8 decode+prefill; `21.16 KB` raw / **`7.25 KB` gzipped** for Gen-5 Group-64 `Q4_0_64` with 240 `0x113` `i32x4.relaxed_dot_i8x16_i7x16_add_s` ops).
- **Live Cloudflare Edge numerical parity (`workerd`, `CompiledWasm`, `relaxed_simd_supported: true`)**: **`max_abs_err = 3.58e-7`** vs local NumPy on 2-layer `Q4_0 × Q8_0`, with **`0.00e+00`** bit-for-bit difference between sequential `decode_token_q4` and `prefill_b4_q4`!

### Real Pretrained `Stories-15M` (`stories15M.bin`, `Q8_0`, 6L, `6Q/6KV`, 32K vocab)

Quantizing Karpathy's real pretrained `stories15M.bin` weights (`dim=288, hidden=768, 6L, 6Q/6KV, vocab=32000`), Loopty Gen-4 sequential decode and Batch-4 prefill + decode produce the **exact token-for-token English story** matching the FP32 reference, `llama2.c`, and HuggingFace Candle:

> `"Once upon a time, there was a little girl named Lily. She loved to play outside in the sunshine. One day, she saw a big, red ball in the sky. It"`

| Engine | `.wasm` Raw | `.wasm` Gzip | Node v24 V8 (`32K` vocab) | Live CF Workers Free Plan (`6L, 6Q/6KV`, `wrangler tail` `cpuTime`) | CF Free Plan (`3 MB` gz, `128 MB`, `10 ms` CPU) |
| --- | ---: | ---: | ---: | ---: | :---: |
| **Loopty Gen-4 Relaxed (in-Wasm + 4-row)** | **32.21 KB** | **9.52 KB** | **470.1 tok/s** *(1,054.9 prefill)* | **2,400.0 tok/s** *(2,666.7–2,909.1 prefill)* | **PASS** |
| **Loopty Gen-3 Portable (`i32x4.dot`)** | **14.59 KB** | **4.62 KB** | **329.4 tok/s** | **1,538.5 tok/s** (`13 ms` / 20 tok) | **PASS** |
| Loopty Gen-3 Relaxed (split-sign Q8) | 13.28 KB | 4.42 KB | 395.9 tok/s | 1,250.0 tok/s (`16 ms` / 20 tok) | PASS |
| `llama2.c` (`runq.c` Wasm SIMD128) | 12.83 KB | 3.63 KB | 121.8 tok/s | 533.3 tok/s (`15 ms` / 8 tok) | PASS |
| HuggingFace `Candle` (Rust Wasm `+simd128`) | 1.37 MB | 294.2 KB | 145.4 tok/s | 500.0 tok/s (`8 ms` / 4 tok) | PASS *(93 MB for 15M; OOM on 135M)* |
| `@wllama/wllama` (`llama.cpp` Wasm) | 9.66 MB | 2.84 MB | 98.7 tok/s | Blocked | **FAIL** *(dynamic compile / >128 MB RSS)* |
| `onnxruntime-web` (INT8 Wasm) | 14.16 MB | 3.62 MB | 55.6 tok/s | Blocked | **FAIL** *(>3 MB gz / dynamic compile / >128 MB)* |

### Live Cloudflare Workers Edge Roofline & Gen-3 → Gen-4/5 Progression

Measured live on production Cloudflare Workers Free Plan (`wrangler tail --format json` server-side `cpuTime`, warm `cache_hit: true`, static `CompiledWasm` upload **`18.71 KiB` gzipped**, `1 ms` isolate startup). Raw edge `v128.load` memory-bandwidth ceiling on the exact same isolate: **L3 (2 MB) = `53.69 GB/s`** (`5 ms` / `268.4 MB`), **DRAM (60 MB) = `29.86 GB/s`** (`8 ms` / `238.9 MB`):

| Model & Mode (Live Cloudflare Workers Free Plan) | Wasm Mem | `cpuTime` | Throughput | Eff. GB/s | % of Live Edge DRAM Ceiling |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw `v128.load` DRAM Roofline (`238.9 MB`) | 72.4 MB | 8 ms | — | **29.86 GB/s** | 100.0% |
| **SmolLM2-135M (`Q4_0 B=32`, 30L) — Gen-4 Decode (`0x112`)** | **72.4 MB** | **7 ms** | **142.9 tok/s** | **10.17 GB/s** *(12.44 pure GEMV)* | **34.1%** *(41.7% pure GEMV)* |
| **SmolLM2-135M (`Q4_0 B=32`, 30L) — Gen-4 Batch-4 Prefill** | **72.4 MB** | **18 ms / 4 tok** | **222.2 tok/s** | **3.95 GB/s** *(4× weight reuse)* | 1.56× decode tok/s |
| **SmolLM2-135M (`Q4_0_64 B=64`, 30L) — Gen-5 Decode (`0x113`)** | **66.5 MB** | **8 ms** | **125.0 tok/s** | **8.31 GB/s** | 27.8% *(9% smaller weights)* |
| SmolLM2-135M (`Q4_0 B=32`, 30L) — Gen-3 Portable (`i32x4.dot`) | 72.4 MB | 12 ms | 83.3 tok/s | 5.93 GB/s | 19.9% *(exceeds 10 ms Free cap)* |
| **Stories-15M (`Q8_0`, 6L `6Q/6KV`) — Gen-4 Decode (`0x112`+`dot16`)** | **19.1 MB** | **10 ms / 24 tok** | **2,400.0 tok/s** | **14.3 GB/s** | **47.9%** *(1.92× Gen-3 Relaxed)* |
| **Stories-15M (`Q8_0`, 6L `6Q/6KV`) — Gen-4 Batch-4 Prefill** | **19.1 MB** | **9 ms / 24 tok** | **2,666.7 tok/s** *(2,909 @ 32t)* | **—** | 1.11–1.21× decode tok/s |
| **Stories-15M (`Q8_0`, 6L `6Q/6KV`) — Gen-4 Combined E2E (`12P + 8G`)** | **19.1 MB** | **8 ms / 20 tok** | **2,500.0 tok/s** | **—** | **100% inside 10 ms Free cap!** |

### Headline: The "10 ms Cloudflare Workers Free Plan Single-Request Budget"

Every row below is verified LIVE on Cloudflare Workers Free Plan (`HTTP 200`, `outcome: "ok"`, official `wrangler tail` `cpuTime <= 10 ms`, `≤ 128 MB` RAM, `≤ 3 MB` gzipped upload, zero paid add-ons):

| Engine | `Stories-15M` Max Decode / `10 ms` Free Req | `Stories-15M` Max Batch-4 Prefill / `10 ms` Free Req | `Stories-15M` Combined E2E (`P` prefill + `G` gen) / `10 ms` Free Req | `SmolLM2-135M` (`30L, 72 MB`) / `10 ms` Free Req |
| --- | ---: | ---: | ---: | :---: |
| **Loopty Gen-4 Relaxed (9.5 KB gz)** | **24 tokens** (`10 ms`) | **24 tokens** (`9 ms`) | **12 prefill + 8 gen = 20 toks** (`8 ms`) | **1 full 30L token (`7 ms` CPU!)** |
| Loopty Gen-3 Portable (4.6 KB gz) | 15 tokens *(extrap. from `13 ms`/20t)* | — | — | 0 *(12 ms > 10 ms cap)* |
| `llama2.c` Wasm SIMD128 (3.6 KB gz) | 5 tokens *(from `15 ms`/8t)* | 5 tokens | — | 0 *(>10 ms CPU)* |
| HuggingFace `Candle` Rust Wasm (294 KB gz) | 5 tokens *(from `8 ms`/4t)* | 5 tokens | — | **OOM** *(93 MB for 15M → >128 MB)* |
| `@wllama/wllama` (2.84 MB gz) | **0 (blocked)** | **0 (blocked)** | **0 (blocked)** | **0 (blocked)** |
| `onnxruntime-web` (3.62 MB gz) | **0 (blocked)** | **0 (blocked)** | **0 (blocked)** | **0 (blocked)** |

## Showcase: 18.1 KB Verified `all-MiniLM-L6-v2` Embeddings & Jev-API Decision Worker

[`examples/wasm_jev_decision.py`](../examples/wasm_jev_decision.py) compiles a complete **22.7M-parameter BERT / `all-MiniLM-L6-v2` semantic embedding encoder** (6 layers, `dim=384, hidden=1536, 12 heads, head_dim=32`, Post-LN LayerNorm, fused `res_layernorm_quantize_q8` & `gelu_quantize_q8`, L1-weight-tiled Batch-4 `q4_q8_gemm_b4_bias` / `q8_q8_gemm_b4_bias`, bidirectional multi-head self-attention `bidirectional_mha`, `mean_pool_l2norm`) plus a **typed Jev-API decision scoring head** (`jev_score_head`: calibrated `noul` binary probability, `choice` softmax over criteria, and `score` ordered rubric expectation) from **9 formally verified Loopty `@kernel`s (`179 ASSUMED, 28 DECIDED, 0 REFUTED`)** into **ONE `18,559`-byte (`18.12 KB` raw / `6.24 KB` gzipped) standalone `.wasm` binary** (`1,316` `v128` ops).

Verified on **real pretrained `sentence-transformers/all-MiniLM-L6-v2` weights**:

- **Embedding fidelity vs FP32 reference**: **`cosine = 0.99956`** (`min = 0.99949`) in `Q8_0` (`24.8 MB` weights / `27.3 MB` Wasm mem) and **`cosine = 0.9589`** in `Q4_0` (`19.8 MB` weights / `22.2 MB` Wasm mem).
- **Live Jev-API `/decide` on `"Help! My payouts have been failing for 3 days."`** (`Q8_0`):
  - `is_urgent` (`noul`): **`true`** (`probability = 0.8281`)
  - `department` (`choice`): **`"billing"`** (`0.8973` vs `technical: 0.0878`, `sales: 0.0149`)
  - `severity` (`score`): **`"high"`** (`expected_score = 0.9682`, `probabilities = [0.0131, 0.0376, 0.9494]`)

### Head-to-Head vs `onnxruntime-web` (`Xenova/all-MiniLM-L6-v2` INT8) & Live Cloudflare Workers Free Plan

| Engine | `.wasm` Gzip | Cold Start | RSS / Wasm Mem | Node v24 V8 (`T=16 / 32 / 64`) | Live CF Workers Free Plan (`wrangler tail` `cpuTime`) | CF Free Plan (`≤ 10 ms` CPU, `≤ 128 MB`) |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| **Loopty `all-MiniLM-L6-v2` (`Q4_0`)** | **6.24 KB** | **0.82 ms** | **100.1 MB** *(23.9 MB Wasm)* | **10.55 / 24.25 / 50.68 ms** | **`/embed` `T=16`: `7 ms` \| `/decide` `T=16`: `7 ms`** | **PASS (`≤ 10 ms`!)** |
| **Loopty `all-MiniLM-L6-v2` (`Q8_0`, `0.9996` cos)** | **6.24 KB** | **0.46 ms** | **110.5 MB** *(28.9 MB Wasm)* | **14.96 / 30.37 / 88.63 ms** | **`/embed` `T=12`: `8 ms` \| `/decide` `T=12`: `9 ms`** *(T=16: 13–14 ms)* | **PASS (`≤ 10 ms`!)** |
| `onnxruntime-web` (`all-MiniLM-L6-v2` INT8) | 3.62 MB | 726.3 ms | 388.1 MB | 22.22 / 34.74 / 67.17 ms | Blocked | **FAIL** *(>3 MB gz, dynamic compile, 388 MB RSS)* |

With a **`9.46 KiB` gzipped** total Cloudflare Worker upload (`28.24 KiB` raw), Loopty executes a complete 6-layer `all-MiniLM-L6-v2` embedding **plus** typed Jev-API `noul`/`choice`/`score` decision in **`7 ms` CPU (`Q4_0`, `T=16`)** or **`9 ms` CPU (`Q8_0`, `T=12`, `0.9996` cosine)** inside a single **Cloudflare Workers Free Plan** HTTP request — with **zero Workers AI neuron charges** and **zero GPU hop**.

## Showcase: 26.5 KB Verified 12-Layer FinBERT (`9mark9/finbert-minilm-sentiment`) in `≤ 10 ms`

[`examples/wasm_finbert_worker.py`](../examples/wasm_finbert_worker.py) pushes twice as deep — compiling a full **33.4M-parameter, 12-layer BERT sequence classifier** (`9mark9/finbert-minilm-sentiment`: `MiniLM-L12-H384`, 97.9% Financial PhraseBank accuracy, `dim=384, hidden=1536, 12 heads, head_dim=32`, Post-LN LayerNorm, GELU, `[CLS]` pooler + `tanh` + 3-class sentiment head) from **11 formally verified Loopty `@kernel`s (`241 ASSUMED, 38 DECIDED, 0 REFUTED`)** into **ONE `27,103`-byte (`26.47 KiB` raw / `8.61 KiB` gzipped) standalone `.wasm` binary** (`2,006` `v128` ops).

Three general-purpose, zero-accuracy-loss optimizations bring full 12-layer FinBERT inside Cloudflare Workers' **10 ms Free Plan CPU cap**:

1. **Auto-fused register-tiled single-weight-pass GEMM** (`loopty_wasm_dot4_u4_i8_32_kbatch` / `loopty_wasm_dot4_i8_32_kbatch` in `loopty.backends.wasm`): hoists 4-row weight loads and nibble unpacking across the inner token loop (`8`-token register tiles + single-pass hoisted loop for `9 <= T <= 15`), eliminating redundant weight passes and token padding.
2. **Exact `[CLS]`-only Layer 12** (`cls_only_mha` + single-token `gemv_r4_bias`): `BertForSequenceClassification` only consumes token `0` (`[CLS]`) after Layer 12, cutting >75% of Layer 12 FLOPs with **`0.00e+00`** live V8 logit difference (`3.33e-16` in FP32).
3. **Exact dynamic sequence length**: scores exact headline WordPiece length `T` without fixed `T=16` padding.

Verified on **real pretrained `9mark9/finbert-minilm-sentiment` weights** across 15 live financial news headlines (with market impact score `round(100 * (P(positive) - P(negative)))`):

- **`Q8_0` fidelity vs FP32**: **`15/15 (100.0%)`** class agreement, max probability diff **`0.0047`** (`35.85 MB` weights / `37.19 MB` Wasm memory).
- **`Q4_0` fidelity vs FP32**: **`13/15 (86.7%)`** class agreement (the 2 flips are borderline neutral/sentiment scores `-5` vs `-3` and `+15` vs `+11`), max probability diff **`0.0934`** (`25.72 MB` weights / `27.06 MB` Wasm memory).
- **Live headline examples (`Q8_0` / `Q4_0`)**:
  - `"NVIDIA beats Q4 revenue expectations by 18% and raises full-year guidance sharply."` → **`positive` (`+53` / `+47`)**
  - `"Regional bank warns of surging commercial real estate defaults and slashes dividend."` → **`negative` (`-42` / `-35`)**
  - `"US Stocks Surge for Third Day as Confidence in AI Trade Returns"` → **`positive` (`+51` / `+47`)**

### Head-to-Head vs `onnxruntime-web` (12L `MiniLM-L12-H384`) & Live Cloudflare Workers Free Plan

| Engine (`12L, dim=384, hidden=1536`, 33.4M) | `.wasm` Gzip | Cold Start | RAM / Wasm Mem | Node v24 V8 (`T=8 / 12 / 16 / 20`) | Live CF Workers Free Plan (`wrangler tail` `cpuTime`, warm) | CF Free Plan (`≤ 10 ms` CPU, `≤ 128 MB`) |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| **Loopty Gen-4 FinBERT (`Q4_0`, kbatch + `[CLS]`-L12)** | **8.61 KiB** | **~1.5 ms** | **27.1 MB Wasm** | **9.51 / 14.30 / 20.43 / 24.50 ms** | **`T=8`: `9 ms` (`6 ms` marginal) \| `T=12`: `10 ms`** *(T=16: `16 ms`)* | **PASS (`≤ 10 ms`!)** |
| **Loopty Gen-4 FinBERT (`Q8_0`, 100% FP32 agree)** | **8.61 KiB** | **~1.5 ms** | **37.2 MB Wasm** | **17.02 / 22.11 / 28.00 / 37.83 ms** | **`T=8`: `10 ms`** *(T=12: `15 ms`)* | **PASS (`≤ 10 ms`!)** |
| Loopty Old Batch-4 Full 12L (`Q4_0`) | 6.24 KiB | ~1.0 ms | 27.1 MB Wasm | 13.09 / 16.40 / 23.19 / 29.21 ms | — | — |
| `onnxruntime-web` (INT8 Wasm, GEMM-only lower bound) | 3.62 MB | 623.2 ms | 376.2 MB RSS | 18.23 / 23.29 / 30.33 / 41.28 ms | Blocked | **FAIL** *(>3 MB gz, dynamic compile, 376 MB RSS)* |
| `onnxruntime-web` (FP32 Wasm, GEMM-only lower bound) | 3.62 MB | 712.2 ms | 474.8 MB RSS | 24.90 / 37.92 / 44.23 / 57.70 ms | Blocked | **FAIL** *(>3 MB gz, dynamic compile, 475 MB RSS)* |

Reproduce the showcases, export a deployable Cloudflare Worker, or run the head-to-head showdown:

```sh
python examples/wasm_edge_llm.py
python examples/wasm_edge_llm.py --export-worker /tmp/edge-llm-worker
python examples/wasm_jev_decision.py
python examples/wasm_finbert_worker.py
python examples/bench_wasm_llm.py --deps /tmp/loopty_wasm_bench_deps
lanky check examples/wasm_edge_llm.py examples/wasm_jev_decision.py examples/wasm_finbert_worker.py
```

For a step-by-step walkthrough building a zero-glue WebAssembly Relaxed-SIMD transformer classifier—and the full 6-layer `MiniLM-L6` FinBERT edge case study in [TapePulse](https://github.com/xywei/tape-pulse)—see [Step 7. Compiling a transformer classifier to WebAssembly](step-7.md).

For GPU backends (OpenCL and CUDA), see [GPU schedules and generated code](gpu.md) and [CUDA](cuda.md).
