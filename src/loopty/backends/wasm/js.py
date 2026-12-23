"""Node/Bun JS execution bridge and ES module / Cloudflare Worker emitters."""

from __future__ import annotations

import json
import subprocess
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from loopty.backends.hooks import (
    DTYPE_TO_JS_TYPED_ARRAY,
    align_up,  # noqa: F401
)

_DTYPE_TO_JS_TYPED_ARRAY = DTYPE_TO_JS_TYPED_ARRAY

_NODE_RUNNER_SCRIPT = r"""
const fs = require("fs");
const meta = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const wasmBytes = fs.readFileSync(meta.wasmPath);
const inBuf = fs.readFileSync(meta.inPath);
(async () => {
  const { instance } = await WebAssembly.instantiate(wasmBytes, {});
  const exports = instance.exports, memory = exports.memory, fn = exports[meta.kernel];
  if (typeof fn !== "function") throw new Error("Missing Wasm export: " + meta.kernel);
  const align16 = (x) => (x + 15) & ~15;
  let cursor = align16(exports.__heap_base ? Number(exports.__heap_base.value) : 65536);
  const ptrMap = {}, callArgs = [];
  for (const p of meta.params) {
    if (p.isPointer) {
      const ptr = cursor; cursor = align16(cursor + Math.max(p.nbytes, 16));
      ptrMap[p.name] = { ptr, nbytes: p.nbytes }; callArgs.push(ptr);
    } else callArgs.push(p.wasmType === "i64" ? BigInt(p.value) : Number(p.value));
  }
  const curBytes = memory.buffer.byteLength;
  if (cursor > curBytes) memory.grow(Math.ceil((cursor - curBytes) / 65536));
  const memU8 = new Uint8Array(memory.buffer);
  for (const p of meta.params) {
    if (p.isPointer && p.nbytes > 0)
      memU8.set(inBuf.subarray(p.inOffset, p.inOffset + p.nbytes), ptrMap[p.name].ptr);
  }
  const warmup = meta.warmup || 0, iters = meta.iters || 1;
  for (let w = 0; w < warmup; w++) fn(...callArgs);
  const t0 = process.hrtime.bigint();
  for (let it = 0; it < iters; it++) fn(...callArgs);
  const meanMs = Number(process.hrtime.bigint() - t0) / 1e6 / iters;
  const outView = new Uint8Array(memory.buffer), outChunks = [];
  for (const name of meta.outputs) {
    const info = ptrMap[name];
    outChunks.push(Buffer.from(outView.subarray(info.ptr, info.ptr + info.nbytes)));
  }
  fs.writeFileSync(meta.outPath, Buffer.concat(outChunks));
  process.stdout.write(JSON.stringify({ meanMs }));
})().catch((err) => {
  process.stderr.write(String(err && err.stack || err) + "\n");
  process.exit(1);
});
"""


def _run_js_runner_script(
    runtime_bin: str,
    script: str,
    meta: Mapping[str, Any],
    *,
    tmp_dir: Path,
    error_label: str = "WebAssembly execution",
) -> str:
    """Write ``runner.cjs`` + ``meta.json`` in ``tmp_dir``, run, and return stdout."""
    runner_path, meta_path = tmp_dir / "runner.cjs", tmp_dir / "meta.json"
    runner_path.write_text(script, encoding="utf-8")
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    proc = subprocess.run(
        [runtime_bin, str(runner_path), str(meta_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"{error_label} via {runtime_bin!r} failed:\n{proc.stderr}")
    return proc.stdout


def _run_with_js_runtime(
    runtime_bin: str,
    mod: Any,
    sig: Any,
    bound: Mapping[str, Any],
    *,
    warmup: int = 0,
    iters: int = 1,
) -> tuple[dict[str, np.ndarray], float]:
    wasm_path = mod._ensure_wasm_file()
    with tempfile.TemporaryDirectory(prefix="loopty_wasm_run_") as tmpdir:
        tmp = Path(tmpdir)
        in_path, out_path = tmp / "in.bin", tmp / "out.bin"
        in_chunks: list[bytes] = []
        in_offset = 0
        param_meta: list[dict[str, Any]] = []
        out_shapes: dict[str, tuple[tuple[int, ...], np.dtype, int]] = {}
        for p in sig.params:
            if p.is_pointer:
                arr: np.ndarray = bound[p.name]
                raw = arr.tobytes(order="C")
                param_meta.append(
                    {
                        "name": p.name,
                        "isPointer": True,
                        "wasmType": "i32",
                        "nbytes": len(raw),
                        "inOffset": in_offset,
                    }
                )
                in_chunks.append(raw)
                in_offset += len(raw)
                if p.name in sig.outputs:
                    out_shapes[p.name] = (arr.shape, arr.dtype, len(raw))
            else:
                val = bound[p.name]
                param_meta.append(
                    {
                        "name": p.name,
                        "isPointer": False,
                        "wasmType": p.wasm_type,
                        "value": str(val) if p.wasm_type == "i64" else val,
                    }
                )
        in_path.write_bytes(b"".join(in_chunks))
        stdout = _run_js_runner_script(
            runtime_bin,
            _NODE_RUNNER_SCRIPT,
            {
                "wasmPath": str(wasm_path),
                "inPath": str(in_path),
                "outPath": str(out_path),
                "kernel": sig.name,
                "params": param_meta,
                "outputs": list(sig.outputs),
                "warmup": warmup,
                "iters": iters,
            },
            tmp_dir=tmp,
        )
        out_bytes = out_path.read_bytes()
        outputs: dict[str, np.ndarray] = {}
        pos = 0
        for name in sig.outputs:
            shape, dt, nbytes = out_shapes[name]
            outputs[name] = (
                np.frombuffer(out_bytes[pos : pos + nbytes], dtype=dt)
                .reshape(shape)
                .copy()
            )
            pos += nbytes
        return outputs, float(json.loads(stdout.strip())["meanMs"])


def _js_array_ctor(dtype: np.dtype) -> str:
    return _DTYPE_TO_JS_TYPED_ARRAY.get(dtype.name, "Uint8Array")


def _generate_mjs(mod: Any, *, wasm_filename: str = "kernel.wasm") -> str:
    """Emit a self-contained ES module for Browser, Node.js, and Bun."""
    sig_meta = {
        name: {
            "params": [
                {
                    "name": p.name,
                    "dtype": p.dtype.name,
                    "arrayType": _js_array_ctor(p.dtype),
                    "bytesPerElement": int(p.dtype.itemsize),
                    "isPointer": p.is_pointer,
                    "isOutput": p.is_output,
                    "isTemporary": p.is_temporary,
                    "wasmType": p.wasm_type,
                }
                for p in sig.params
            ],
            "outputs": list(sig.outputs),
        }
        for name, sig in mod.exports.items()
    }
    def _wrapper(name: str, sig: Any) -> str:
        args = ", ".join(p.name for p in sig.params)
        calls = ", ".join(
            f"BigInt({p.name})"
            if (not p.is_pointer and p.wasm_type == "i64")
            else p.name
            for p in sig.params
        )
        return f"    {name}({args}) {{ return exports.{name}({calls}); }},"

    wrappers_block = "\n".join(_wrapper(n, s) for n, s in mod.exports.items())
    simd_flag = str(mod.simd128).lower()
    return f"""\
// Auto-generated by loopty.backends.wasm
// SIMD128={simd_flag}, {mod.size_bytes} bytes, {mod.simd_opcode_count} v128 ops
// Zero-dependency ES module for Browser, Node.js, Bun, and Cloudflare Workers.

export const KERNEL_METADATA = {json.dumps(sig_meta, indent=2)};

export class WasmArena {{
  constructor(memory, heapBase = 65536) {{
    this.memory = memory;
    this.heapBase = (heapBase + 15) & ~15;
    this.offset = this.heapBase;
  }}
  reset(mark = this.heapBase) {{ this.offset = mark; }}
  mark() {{ return this.offset; }}
  ensureCapacity(endByte) {{
    const cur = this.memory.buffer.byteLength;
    if (endByte > cur) this.memory.grow(Math.ceil((endByte - cur) / 65536));
  }}
  allocBytes(nbytes, align = 16) {{
    const ptr = (this.offset + align - 1) & ~(align - 1);
    const end = ptr + Math.max(nbytes, align);
    this.ensureCapacity(end);
    this.offset = end;
    return ptr;
  }}
  writeTyped(typedArray) {{
    const bytes = new Uint8Array(
      typedArray.buffer, typedArray.byteOffset, typedArray.byteLength);
    const ptr = this.allocBytes(bytes.byteLength, 16);
    new Uint8Array(this.memory.buffer).set(bytes, ptr);
    return ptr;
  }}
  allocTyped(TypedArrayCtor, length) {{
    const nbytes = length * TypedArrayCtor.BYTES_PER_ELEMENT;
    const ptr = this.allocBytes(nbytes, 16);
    new Uint8Array(this.memory.buffer, ptr, nbytes).fill(0);
    return ptr;
  }}
  readTyped(TypedArrayCtor, ptr, length) {{
    return new TypedArrayCtor(this.memory.buffer, ptr, length).slice();
  }}
}}

const TYPED_ARRAY_CTORS = {{
  Float32Array, Float64Array, Int8Array, Uint8Array, Int16Array, Uint16Array,
  Int32Array, Uint32Array, BigInt64Array, BigUint64Array,
}};

function _wrapInstance(instance) {{
  const exports = instance.exports;
  const hb = exports.__heap_base ? Number(exports.__heap_base.value) : 65536;
  const arena = new WasmArena(exports.memory, hb);
  return {{
    instance, exports, memory: exports.memory, arena, metadata: KERNEL_METADATA,
    raw: {{
{wrappers_block}
    }},
    run(kernelName, args) {{
      const meta = KERNEL_METADATA[kernelName];
      if (!meta) throw new Error(`Unknown kernel: ${{kernelName}}`);
      const mark = arena.mark();
      try {{
        const ptrs = {{}}, callArgs = [];
        for (const p of meta.params) {{
          const val = args[p.name];
          if (val === undefined)
            throw new Error(`Missing argument: ${{p.name}}`);
          if (p.isPointer) {{
            const Ctor = TYPED_ARRAY_CTORS[p.arrayType];
            const typed = val instanceof Ctor ? val : new Ctor(val);
            const ptr = arena.writeTyped(typed);
            ptrs[p.name] = {{ ptr, length: typed.length, Ctor }};
            callArgs.push(ptr);
          }} else callArgs.push(p.wasmType === "i64" ? BigInt(val) : Number(val));
        }}
        exports[kernelName](...callArgs);
        const out = {{}};
        for (const outName of meta.outputs) {{
          const info = ptrs[outName];
          out[outName] = arena.readTyped(info.Ctor, info.ptr, info.length);
        }}
        return out;
      }} finally {{ arena.reset(mark); }}
    }},
  }};
}}

export function instantiateSync(wasmModule, imports = {{}}) {{
  if (!(wasmModule instanceof WebAssembly.Module))
    throw new TypeError("instantiateSync requires a WebAssembly.Module");
  return _wrapInstance(new WebAssembly.Instance(wasmModule, imports));
}}

export async function instantiate(wasmSource, imports = {{}}) {{
  if (wasmSource instanceof WebAssembly.Module)
    return instantiateSync(wasmSource, imports);
  if (wasmSource instanceof ArrayBuffer || ArrayBuffer.isView(wasmSource))
    return _wrapInstance((await WebAssembly.instantiate(wasmSource, imports)).instance);
  if (typeof Response !== "undefined" && wasmSource instanceof Response) {{
    const r = await WebAssembly.instantiateStreaming(wasmSource, imports);
    return _wrapInstance(r.instance);
  }}
  throw new TypeError("wasmSource must be WebAssembly.Module, bytes, or Response");
}}

export async function loadFromUrl(
  url = new URL("./{wasm_filename}", import.meta.url)
) {{
  if (typeof process !== "undefined" && process.versions && process.versions.node) {{
    const {{ readFile }} = await import("node:fs/promises");
    return instantiate(await readFile(url));
  }}
  return instantiate(await fetch(url));
}}

export function createWorkerHandler(wasmSource, info = {{}}) {{
  let cachedEngine = null;
  const kernels = Object.keys(KERNEL_METADATA).sort();
  const simd128 = info.simd128 ?? {simd_flag};
  const wasmBytes = info.wasmBytes ?? {mod.size_bytes};
  const simdOpcodeCount = info.simdOpcodeCount ?? {mod.simd_opcode_count};
  async function getEngine(env) {{
    if (!cachedEngine) {{
      const src = (env && env.WASM_MODULE) || wasmSource;
      cachedEngine = src instanceof WebAssembly.Module
        ? instantiateSync(src)
        : (src ? await instantiate(src) : await loadFromUrl());
    }}
    return cachedEngine;
  }}
  return {{
    async fetch(request, env = {{}}, ctx = {{}}) {{
      const url = new URL(request.url);
      if (request.method === "GET" && url.pathname === "/health") {{
        const engine = await getEngine(env);
        return Response.json({{
          status: "ok", simd128, wasmBytes, simdOpcodeCount,
          memoryBytes: engine.memory.buffer.byteLength, kernels,
        }});
      }}
      if (request.method === "POST" && url.pathname === "/run") {{
        const payload = await request.json(), kernelName = payload.kernel;
        if (!KERNEL_METADATA[kernelName])
          return Response.json({{ error: `Unknown kernel '${{kernelName}}'`, kernels }},
                               {{ status: 400 }});
        const engine = await getEngine(env), t0 = performance.now();
        const outputs = engine.run(kernelName, payload.args || {{}});
        const elapsedMs = performance.now() - t0, serialized = {{}};
        for (const [k, arr] of Object.entries(outputs))
          serialized[k] = Array.from(arr, (v) => typeof v === "bigint" ? Number(v) : v);
        return Response.json({{ kernel: kernelName, elapsedMs, outputs: serialized }});
      }}
      return Response.json({{
        service: "loopty-wasm-worker",
        endpoints: ["GET /health", "POST /run"], kernels,
      }});
    }},
  }};
}}
"""


def _generate_worker_js(mod: Any, *, wasm_filename: str = "kernel.wasm") -> str:
    """Emit a Cloudflare ``workerd`` CompiledWasm Worker script."""
    mjs_filename = Path(wasm_filename).with_suffix(".mjs").name
    return (
        "// Auto-generated Cloudflare Worker (workerd CompiledWasm) "
        "by loopty.backends.wasm\n"
        f"// Module: {wasm_filename} ({mod.size_bytes} B, "
        f"SIMD128={str(mod.simd128).lower()}, {mod.simd_opcode_count} v128 ops)\n"
        "// Static CompiledWasm import + sync WebAssembly.Instance (zero eval).\n\n"
        f'import wasmModule from "./{wasm_filename}";\n'
        f'import {{ createWorkerHandler }} from "./{mjs_filename}";\n\n'
        "export default createWorkerHandler(wasmModule);\n"
    )
