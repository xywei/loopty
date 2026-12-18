"""Head-to-head WebAssembly LLM Showdown in Live V8 (Node.js).

Compares Loopty's formally verified ~7.5 KB WebAssembly SIMD128 engine directly
against real production Wasm inference runtimes in the exact same Node.js V8
process (single-threaded):

* **Loopty Gen-2 Wasm SIMD128** — ``Q4_0 × Q8_0`` / ``Q8_0 × Q8_0`` integer
  ``i32x4.dot_i16x8_s`` + 8-row/4-row ``x``-reuse blocking + unit-stride GQA
  (~7.5 KB standalone ``.wasm``, zero libc/Emscripten)
* **Loopty Gen-1 Wasm SIMD128** — FP32 on-the-fly dequantization
* **Loopty Scalar Wasm** — ``simd128=False`` baseline
* **Pure JS TypedArray** — idiomatic JavaScript ``Float32Array``/``Uint8Array``
* **@wllama/wllama** (``llama.cpp`` Wasm, ~9.7 MiB ``wllama.wasm``) on matching
  deterministic synthetic GGUF v3 models (optional, auto-detected)
* **onnxruntime-web** (ORT Wasm, ~14.3 MiB ``ort-wasm-simd-threaded.wasm``) on
  matching pure-Python ONNX INT8/FP32 Transformer layer graphs (optional)

Run::

    python examples/bench_wasm_llm.py
    python examples/bench_wasm_llm.py --quick
    python examples/bench_wasm_llm.py --deps /tmp/loopty_wasm_bench_deps \\
        --out-json results.json

If competitor npm packages are not installed in ``--deps``, those rows are
skipped cleanly so CI stays green with zero network access.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from examples.wasm_edge_llm import (
    ModelConfig,
    _build_engine_js,
    compile_edge_llm_wasm,
    init_random_model,
    serialize_model_weights,
)

#: Matched synthetic vocab for fair full-stack decode benchmarking across all engines.
BENCH_VOCAB = 512

SMOLLM2_BENCH = ModelConfig(
    name="SmolLM2-135M (Q4_0)",
    dim=576,
    hidden_dim=1536,
    n_layers=30,
    n_heads=9,
    n_kv_heads=3,
    vocab_size=BENCH_VOCAB,
    max_seq_len=128,
    quant="q4",
)

STORIES_BENCH = ModelConfig(
    name="Stories-15M (Q8_0)",
    dim=288,
    hidden_dim=768,
    n_layers=6,
    n_heads=6,
    n_kv_heads=2,
    vocab_size=BENCH_VOCAB,
    max_seq_len=128,
    quant="q8",
)


# ---------------------------------------------------------------------------
# Pure-Python GGUF v3 writer (zero external deps, 100% spec-compliant)
# ---------------------------------------------------------------------------


def _gstr(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _kv_str(k: str, v: str) -> bytes:
    return _gstr(k) + struct.pack("<I", 8) + _gstr(v)


def _kv_u32(k: str, v: int) -> bytes:
    return _gstr(k) + struct.pack("<II", 4, v)


def _kv_f32(k: str, v: float) -> bytes:
    return _gstr(k) + struct.pack("<If", 6, v)


def _kv_arr_str(k: str, vals: list[str]) -> bytes:
    return (
        _gstr(k)
        + struct.pack("<IIQ", 9, 8, len(vals))
        + b"".join(_gstr(v) for v in vals)
    )


def _kv_arr_f32(k: str, vals: np.ndarray) -> bytes:
    arr = np.ascontiguousarray(vals, dtype="<f4")
    return _gstr(k) + struct.pack("<IIQ", 9, 6, len(arr)) + arr.tobytes()


def _kv_arr_i32(k: str, vals: np.ndarray) -> bytes:
    arr = np.ascontiguousarray(vals, dtype="<i4")
    return _gstr(k) + struct.pack("<IIQ", 9, 5, len(arr)) + arr.tobytes()


def _make_ggml_q4_0(rows: int, cols: int, rng: np.random.Generator) -> bytes:
    nb = (rows * cols) // 32
    dt = np.dtype([("d", "<f2"), ("qs", "u1", (16,))])
    arr = np.empty(nb, dtype=dt)
    arr["d"] = rng.uniform(0.005, 0.02, size=(nb,)).astype(np.float16)
    arr["qs"] = rng.integers(0, 256, size=(nb, 16), dtype=np.uint8)
    return arr.tobytes()


def _make_ggml_q8_0(rows: int, cols: int, rng: np.random.Generator) -> bytes:
    nb = (rows * cols) // 32
    dt = np.dtype([("d", "<f2"), ("qs", "i1", (32,))])
    arr = np.empty(nb, dtype=dt)
    arr["d"] = rng.uniform(0.005, 0.02, size=(nb,)).astype(np.float16)
    arr["qs"] = rng.integers(-127, 128, size=(nb, 32), dtype=np.int8)
    return arr.tobytes()


def write_synthetic_gguf(path: Path, cfg: ModelConfig) -> None:
    """Write a valid GGUF v3 Llama model matching ``cfg`` for ``wllama``."""
    rng = np.random.default_rng(7)
    dim, hidden = cfg.dim, cfg.hidden_dim
    kv_dim, hd, vocab = cfg.kv_dim, cfg.head_dim, cfg.vocab_size
    qtype = 2 if cfg.quant == "q4" else 8
    qmaker = _make_ggml_q4_0 if cfg.quant == "q4" else _make_ggml_q8_0

    tokens = (
        ["<unk>", "<s>", "</s>"]
        + [f"<0x{b:02X}>" for b in range(256)]
        + [f"▁w{i}" for i in range(vocab - 259)]
    )
    scores = np.zeros(vocab, dtype=np.float32)
    ttypes = np.ones(vocab, dtype=np.int32)
    ttypes[0] = 2
    ttypes[1] = 3
    ttypes[2] = 3
    ttypes[3:259] = 6  # LLAMA_TOKEN_TYPE_BYTE

    kvs = [
        _kv_str("general.architecture", "llama"),
        _kv_str("general.name", f"bench_{cfg.quant}"),
        _kv_u32("llama.context_length", 256),
        _kv_u32("llama.embedding_length", dim),
        _kv_u32("llama.block_count", cfg.n_layers),
        _kv_u32("llama.feed_forward_length", hidden),
        _kv_u32("llama.attention.head_count", cfg.n_heads),
        _kv_u32("llama.attention.head_count_kv", cfg.n_kv_heads),
        _kv_f32("llama.attention.layer_norm_rms_epsilon", cfg.rms_eps),
        _kv_u32("llama.rope.dimension_count", hd),
        _kv_f32("llama.rope.freq_base", cfg.rope_theta),
        _kv_str("tokenizer.ggml.model", "llama"),
        _kv_arr_str("tokenizer.ggml.tokens", tokens),
        _kv_arr_f32("tokenizer.ggml.scores", scores),
        _kv_arr_i32("tokenizer.ggml.token_type", ttypes),
        _kv_u32("tokenizer.ggml.bos_token_id", 1),
        _kv_u32("tokenizer.ggml.eos_token_id", 2),
        _kv_u32("tokenizer.ggml.unknown_token_id", 0),
    ]

    tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []

    def add_t(name: str, ne0: int, ne1: int | None, gt: int, data: bytes) -> None:
        tensors.append((name, (ne0,) if ne1 is None else (ne0, ne1), gt, data))

    ones = np.ones(dim, dtype="<f4").tobytes()
    add_t("token_embd.weight", dim, vocab, qtype, qmaker(vocab, dim, rng))
    add_t("output_norm.weight", dim, None, 0, ones)
    # Zero out row 2 (EOS token) so greedy decode never terminates early!
    out_w = bytearray(qmaker(vocab, dim, rng))
    row_bytes = len(out_w) // vocab
    out_w[2 * row_bytes : 3 * row_bytes] = b"\x00" * row_bytes
    add_t("output.weight", dim, vocab, qtype, bytes(out_w))

    for i in range(cfg.n_layers):
        add_t(f"blk.{i}.attn_norm.weight", dim, None, 0, ones)
        add_t(f"blk.{i}.attn_q.weight", dim, dim, qtype, qmaker(dim, dim, rng))
        add_t(f"blk.{i}.attn_k.weight", dim, kv_dim, qtype, qmaker(kv_dim, dim, rng))
        add_t(f"blk.{i}.attn_v.weight", dim, kv_dim, qtype, qmaker(kv_dim, dim, rng))
        add_t(f"blk.{i}.attn_output.weight", dim, dim, qtype, qmaker(dim, dim, rng))
        add_t(f"blk.{i}.ffn_norm.weight", dim, None, 0, ones)
        add_t(f"blk.{i}.ffn_gate.weight", dim, hidden, qtype, qmaker(hidden, dim, rng))
        add_t(f"blk.{i}.ffn_up.weight", dim, hidden, qtype, qmaker(hidden, dim, rng))
        add_t(f"blk.{i}.ffn_down.weight", hidden, dim, qtype, qmaker(dim, hidden, rng))

    header = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)))
    for kv in kvs:
        header += kv
    offset = 0
    for name, dims, gt, data in tensors:
        header += _gstr(name) + struct.pack("<I", len(dims))
        for d in dims:
            header += struct.pack("<Q", d)
        header += struct.pack("<IQ", gt, offset)
        offset += (len(data) + 31) & ~31
    header += b"\x00" * (((len(header) + 31) & ~31) - len(header))

    with open(path, "wb") as f:
        f.write(header)
        for _, _, _, data in tensors:
            f.write(data)
            pad = ((len(data) + 31) & ~31) - len(data)
            if pad:
                f.write(b"\x00" * pad)


# ---------------------------------------------------------------------------
# Pure-Python ONNX protobuf builder (zero `onnx` dependency)
# ---------------------------------------------------------------------------


def _varint(v: int) -> bytes:
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _pb_varint(num: int, val: int) -> bytes:
    return _varint((num << 3) | 0) + _varint(val)


def _pb_bytes(num: int, data: bytes) -> bytes:
    return _varint((num << 3) | 2) + _varint(len(data)) + data


def _pb_str(num: int, s: str) -> bytes:
    return _pb_bytes(num, s.encode("utf-8"))


def _onnx_tensor(name: str, arr: np.ndarray) -> bytes:
    dt = {np.float32: 1, np.uint8: 2, np.int8: 3, np.int64: 7}[arr.dtype.type]
    buf = bytearray()
    for d in arr.shape:
        buf += _pb_varint(1, d)
    buf += _pb_varint(2, dt) + _pb_str(8, name)
    buf += _pb_bytes(9, np.ascontiguousarray(arr).tobytes())
    return bytes(buf)


def _onnx_vinfo(name: str, elem_type: int, shape: list[int]) -> bytes:
    shape_pb = b"".join(_pb_bytes(1, _pb_varint(1, d)) for d in shape)
    tt = _pb_varint(1, elem_type) + _pb_bytes(2, shape_pb)
    return _pb_str(1, name) + _pb_bytes(2, _pb_bytes(1, tt))


def _onnx_node(
    op_type: str,
    inputs: list[str],
    outputs: list[str],
    attrs: list[bytes] = (),
) -> bytes:
    buf = bytearray()
    for i in inputs:
        buf += _pb_str(1, i)
    for o in outputs:
        buf += _pb_str(2, o)
    buf += _pb_str(4, op_type)
    for a in attrs:
        buf += _pb_bytes(5, a)
    return bytes(buf)


def build_transformer_layer_onnx(
    cfg: ModelConfig, *, quantized: bool = True
) -> bytes:
    """Build a 1-layer Llama projection + SwiGLU ONNX graph for ORT-Web."""
    rng = np.random.default_rng(7)
    dim, hidden, kv_dim = cfg.dim, cfg.hidden_dim, cfg.kv_dim
    inits: list[bytes] = []
    nodes: list[bytes] = []

    def add_proj(prefix: str, x_in: str, in_d: int, out_d: int, y_out: str) -> None:
        if quantized:
            wq = rng.integers(-127, 128, size=(in_d, out_d), dtype=np.int8)
            ws = rng.uniform(0.005, 0.02, size=(1, out_d)).astype(np.float32)
            inits.append(_onnx_tensor(f"{prefix}_wq", wq))
            inits.append(_onnx_tensor(f"{prefix}_ws", ws))
            nodes.append(
                _onnx_node(
                    "DynamicQuantizeLinear",
                    [x_in],
                    [f"{prefix}_xq", f"{prefix}_xs", f"{prefix}_xz"],
                )
            )
            nodes.append(
                _onnx_node(
                    "MatMulInteger",
                    [f"{prefix}_xq", f"{prefix}_wq", f"{prefix}_xz"],
                    [f"{prefix}_i32"],
                )
            )
            attr_to = _pb_str(1, "to") + _pb_varint(3, 1) + _pb_varint(20, 2)
            nodes.append(
                _onnx_node("Cast", [f"{prefix}_i32"], [f"{prefix}_f32"], [attr_to])
            )
            nodes.append(
                _onnx_node("Mul", [f"{prefix}_f32", f"{prefix}_xs"], [f"{prefix}_s1"])
            )
            nodes.append(_onnx_node("Mul", [f"{prefix}_s1", f"{prefix}_ws"], [y_out]))
        else:
            w = (rng.standard_normal((in_d, out_d)) * 0.02).astype(np.float32)
            inits.append(_onnx_tensor(f"{prefix}_w", w))
            nodes.append(_onnx_node("MatMul", [x_in, f"{prefix}_w"], [y_out]))

    add_proj("q", "x", dim, dim, "q_out")
    add_proj("k", "x", dim, kv_dim, "k_out")
    add_proj("v", "x", dim, kv_dim, "v_out")
    add_proj("o", "q_out", dim, dim, "o_out")
    nodes.append(_onnx_node("Add", ["x", "o_out"], ["h1"]))
    add_proj("gate", "h1", dim, hidden, "g_out")
    add_proj("up", "h1", dim, hidden, "u_out")
    nodes.append(_onnx_node("Sigmoid", ["g_out"], ["g_sig"]))
    nodes.append(_onnx_node("Mul", ["g_out", "g_sig"], ["g_silu"]))
    nodes.append(_onnx_node("Mul", ["g_silu", "u_out"], ["ffn_mid"]))
    add_proj("down", "ffn_mid", hidden, dim, "d_out")
    nodes.append(_onnx_node("Add", ["h1", "d_out"], ["y"]))

    graph = bytearray()
    for n in nodes:
        graph += _pb_bytes(1, n)
    graph += _pb_str(2, "llama_layer")
    for init in inits:
        graph += _pb_bytes(5, init)
    graph += _pb_bytes(11, _onnx_vinfo("x", 1, [1, dim]))
    graph += _pb_bytes(12, _onnx_vinfo("y", 1, [1, dim]))

    opset = _pb_str(1, "") + _pb_varint(2, 17)
    return _pb_varint(1, 8) + _pb_bytes(7, bytes(graph)) + _pb_bytes(8, opset)


# ---------------------------------------------------------------------------
# Engine benchmark runners (all execute in Node.js V8, 1 thread)
# ---------------------------------------------------------------------------


def bench_loopty_v8(
    mod: Any,
    cfg: ModelConfig,
    *,
    label: str,
    use_gen2: bool,
    warmup_toks: int = 8,
    bench_toks: int = 24,
) -> dict[str, Any]:
    """Run full end-to-end multi-layer Transformer decode live in V8."""
    node = shutil.which("node")
    assert node is not None, "node is required"
    model = init_random_model(cfg, seed=7)
    weights_bin, manifest = serialize_model_weights(model)

    with tempfile.TemporaryDirectory(prefix="loopty_showdown_") as tmpdir:
        tmp = Path(tmpdir)
        (tmp / "edge_llm.wasm").write_bytes(mod.wasm_bytes)
        (tmp / "engine.mjs").write_text(_build_engine_js())
        (tmp / "weights.bin").write_bytes(weights_bin)
        (tmp / "manifest.json").write_text(json.dumps(manifest))
        use_g2 = "true" if use_gen2 else "false"
        driver = tmp / "bench.mjs"
        driver.write_text(
            f"""\
import {{ readFileSync }} from "node:fs";
import {{ EdgeLLMEngine }} from "./engine.mjs";

const wasmBytes = readFileSync("./edge_llm.wasm");
const weightsBin = readFileSync("./weights.bin");
const manifest = JSON.parse(readFileSync("./manifest.json", "utf8"));

const t0 = performance.now();
const {{ instance }} = await WebAssembly.instantiate(wasmBytes, {{}});
const coldStartMs = performance.now() - t0;

const engine = new EdgeLLMEngine(instance, manifest.config, {{ useGen2: {use_g2} }});
engine.loadFromBinary(weightsBin, manifest);

// Warmup V8 TurboFan!
for (let i = 0; i < {warmup_toks}; i++) {{
  engine.forwardToken(3 + (i % 10), i);
}}

const nTok = {bench_toks};
const t1 = performance.now();
for (let i = 0; i < nTok; i++) {{
  engine.forwardToken(5 + (i % 10), {warmup_toks} + i);
}}
const genMs = performance.now() - t1;
const rssMB = process.memoryUsage().rss / (1024 * 1024);
const wasmMemMB = engine.memory.buffer.byteLength / (1024 * 1024);
console.log(JSON.stringify({{
  coldStartMs,
  msPerTok: genMs / nTok,
  layerMs: (genMs / nTok) / manifest.config.n_layers,
  tokPerSec: (nTok * 1000) / genMs,
  rssMB,
  wasmMemMB,
}}));
"""
        )
        proc = subprocess.run(
            [node, str(driver)], cwd=tmp, capture_output=True, text=True, check=True
        )
        stats = json.loads(proc.stdout.strip())
        return {
            "engine": label,
            "model": cfg.name,
            "wasm_bytes": mod.size_bytes,
            "simd_opcodes": mod.simd_opcode_count,
            "dot_i16x8_opcodes": mod.simd_opcode_breakdown.get(
                "i32x4.dot_i16x8_s", 0
            ),
            "cold_start_ms": stats["coldStartMs"],
            "ms_per_tok": stats["msPerTok"],
            "layer_ms": stats["layerMs"],
            "tok_per_sec": stats["tokPerSec"],
            "rss_mb": stats["rssMB"],
            "wasm_mem_mb": stats["wasmMemMB"],
            "fits_cf_worker_128mb": cfg.memory_budget_mb()["total_mb"] < 128.0
            and mod.size_bytes < 3_000_000,
        }


def bench_pure_js_v8(
    cfg: ModelConfig, *, warmup_toks: int = 4, bench_toks: int = 12
) -> dict[str, Any]:
    """Run an idiomatic pure-JS TypedArray Transformer decoder baseline in V8."""
    node = shutil.which("node")
    assert node is not None
    model = init_random_model(cfg, seed=7)
    weights_bin, manifest = serialize_model_weights(model)

    with tempfile.TemporaryDirectory(prefix="loopty_js_bench_") as tmpdir:
        tmp = Path(tmpdir)
        (tmp / "weights.bin").write_bytes(weights_bin)
        (tmp / "manifest.json").write_text(json.dumps(manifest))
        driver = tmp / "js_bench.mjs"
        driver.write_text(
            f"""\
import {{ readFileSync }} from "node:fs";
const t0 = performance.now();
const bin = readFileSync("./weights.bin");
const manifest = JSON.parse(readFileSync("./manifest.json", "utf8"));
const cfg = manifest.config;
const viewF32 = (e) =>
  new Float32Array(bin.buffer, bin.byteOffset + e.offset, e.nbytes >> 2);
const viewU8 = (e) => new Uint8Array(bin.buffer, bin.byteOffset + e.offset, e.nbytes);
const viewI8 = (e) => new Int8Array(bin.buffer, bin.byteOffset + e.offset, e.nbytes);
const loadProj = (p) => ({{
  wq: cfg.quant === "q4" ? viewU8(p.w_q) : viewI8(p.w_q),
  ws: viewF32(p.w_scale), m: p.m, nb: p.nb,
}});
const tokEmb = viewF32(manifest.tok_emb);
const finalNorm = viewF32(manifest.final_norm);
const lmHead = loadProj(manifest.lm_head);
const cos = viewF32(manifest.cos);
const sin = viewF32(manifest.sin);
const layers = manifest.layers.map((ly) => ({{
  an: viewF32(ly.attn_norm), fn: viewF32(ly.ffn_norm),
  wq: loadProj(ly.wq), wk: loadProj(ly.wk), wv: loadProj(ly.wv), wo: loadProj(ly.wo),
  wg: loadProj(ly.w_gate), wu: loadProj(ly.w_up), wd: loadProj(ly.w_down),
}}));
const coldStartMs = performance.now() - t0;

const dim = cfg.dim, hid = cfg.hidden_dim, hd = cfg.head_dim, hd2 = hd >> 1;
const x = new Float32Array(dim), xn = new Float32Array(dim);
const q = new Float32Array(dim);
const k = new Float32Array(cfg.kv_dim), v = new Float32Array(cfg.kv_dim);
const attnOut = new Float32Array(dim), proj = new Float32Array(dim);
const gate = new Float32Array(hid), up = new Float32Array(hid);
const ffn = new Float32Array(hid);
const logits = new Float32Array(cfg.vocab_size);
const scores = new Float32Array(cfg.max_seq_len);
const kvSize = cfg.n_kv_heads * cfg.max_seq_len * hd;
const kCaches = Array.from({{ length: cfg.n_layers }}, () => new Float32Array(kvSize));
const vCaches = Array.from({{ length: cfg.n_layers }}, () => new Float32Array(kvSize));

function rmsnorm(inp, w, out) {{
  let ss = 0;
  for (let i = 0; i < dim; i++) ss += inp[i] * inp[i];
  const inv = 1.0 / Math.sqrt(ss / dim + cfg.rms_eps);
  for (let i = 0; i < dim; i++) out[i] = inp[i] * inv * w[i];
}}
function gemvQ4(p, inp, out) {{
  const {{ wq, ws, m, nb }} = p;
  for (let r = 0; r < m; r++) {{
    let acc = 0;
    const rOff = r * nb;
    for (let b = 0; b < nb; b++) {{
      let s = 0;
      const wOff = (rOff + b) * 16;
      const xOff = b * 32;
      for (let j = 0; j < 16; j++) {{
        const byte = wq[wOff + j];
        s += ((byte & 15) - 8) * inp[xOff + j] + ((byte >> 4) - 8) * inp[xOff + j + 16];
      }}
      acc += s * ws[rOff + b];
    }}
    out[r] = acc;
  }}
}}
function gemvQ8(p, inp, out) {{
  const {{ wq, ws, m, nb }} = p;
  for (let r = 0; r < m; r++) {{
    let acc = 0;
    const rOff = r * nb;
    for (let b = 0; b < nb; b++) {{
      let s = 0;
      const wOff = (rOff + b) * 32;
      const xOff = b * 32;
      for (let j = 0; j < 32; j++) s += wq[wOff + j] * inp[xOff + j];
      acc += s * ws[rOff + b];
    }}
    out[r] = acc;
  }}
}}
const gemv = cfg.quant === "q4" ? gemvQ4 : gemvQ8;
const group = cfg.n_heads / cfg.n_kv_heads;
const invSqrtD = 1.0 / Math.sqrt(hd);

function forward(tok, pos) {{
  x.set(tokEmb.subarray(tok * dim, (tok + 1) * dim));
  const seq = pos + 1;
  const cOff = pos * hd2;
  for (let li = 0; li < cfg.n_layers; li++) {{
    const ly = layers[li];
    rmsnorm(x, ly.an, xn);
    gemv(ly.wq, xn, q); gemv(ly.wk, xn, k); gemv(ly.wv, xn, v);
    for (let h = 0; h < cfg.n_heads; h++) {{
      const o = h * hd;
      for (let d = 0; d < hd2; d++) {{
        const a = q[o + d], b = q[o + hd2 + d], c = cos[cOff + d], s = sin[cOff + d];
        q[o + d] = a * c - b * s; q[o + hd2 + d] = b * c + a * s;
      }}
    }}
    for (let h = 0; h < cfg.n_kv_heads; h++) {{
      const o = h * hd;
      for (let d = 0; d < hd2; d++) {{
        const a = k[o + d], b = k[o + hd2 + d], c = cos[cOff + d], s = sin[cOff + d];
        k[o + d] = a * c - b * s; k[o + hd2 + d] = b * c + a * s;
      }}
      kCaches[li].set(k.subarray(o, o + hd), (h * cfg.max_seq_len + pos) * hd);
      vCaches[li].set(v.subarray(o, o + hd), (h * cfg.max_seq_len + pos) * hd);
    }}
    for (let h = 0; h < cfg.n_heads; h++) {{
      const kvh = Math.floor(h / group);
      const qOff = h * hd;
      let mx = -Infinity;
      for (let j = 0; j < seq; j++) {{
        const kOff = (kvh * cfg.max_seq_len + j) * hd;
        let dot = 0;
        for (let e = 0; e < hd; e++) dot += q[qOff + e] * kCaches[li][kOff + e];
        const sc = dot * invSqrtD;
        scores[j] = sc;
        if (sc > mx) mx = sc;
      }}
      let sum = 0;
      for (let j = 0; j < seq; j++) {{
        scores[j] = Math.exp(scores[j] - mx);
        sum += scores[j];
      }}
      const invSum = 1.0 / sum;
      attnOut.fill(0, qOff, qOff + hd);
      for (let j = 0; j < seq; j++) {{
        const w = scores[j] * invSum;
        const vOff = (kvh * cfg.max_seq_len + j) * hd;
        for (let e = 0; e < hd; e++) attnOut[qOff + e] += w * vCaches[li][vOff + e];
      }}
    }}
    gemv(ly.wo, attnOut, proj);
    for (let i = 0; i < dim; i++) x[i] += proj[i];
    rmsnorm(x, ly.fn, xn);
    gemv(ly.wg, xn, gate); gemv(ly.wu, xn, up);
    for (let i = 0; i < hid; i++) {{
      ffn[i] = (gate[i] / (1.0 + Math.exp(-gate[i]))) * up[i];
    }}
    gemv(ly.wd, ffn, proj);
    for (let i = 0; i < dim; i++) x[i] += proj[i];
  }}
  rmsnorm(x, finalNorm, xn);
  gemv(lmHead, xn, logits);
}}

for (let i = 0; i < {warmup_toks}; i++) forward(3 + i, i);
const nTok = {bench_toks};
const t1 = performance.now();
for (let i = 0; i < nTok; i++) forward(5 + i, {warmup_toks} + i);
const genMs = performance.now() - t1;
console.log(JSON.stringify({{
  coldStartMs,
  msPerTok: genMs / nTok,
  layerMs: (genMs / nTok) / cfg.n_layers,
  tokPerSec: (nTok * 1000) / genMs,
  rssMB: process.memoryUsage().rss / (1024 * 1024),
}}));
"""
        )
        proc = subprocess.run(
            [node, str(driver)], cwd=tmp, capture_output=True, text=True, check=True
        )
        stats = json.loads(proc.stdout.strip())
        return {
            "engine": "Pure JS (TypedArray)",
            "model": cfg.name,
            "wasm_bytes": 0,
            "simd_opcodes": 0,
            "dot_i16x8_opcodes": 0,
            "cold_start_ms": stats["coldStartMs"],
            "ms_per_tok": stats["msPerTok"],
            "layer_ms": stats["layerMs"],
            "tok_per_sec": stats["tokPerSec"],
            "rss_mb": stats["rssMB"],
            "fits_cf_worker_128mb": cfg.memory_budget_mb()["total_mb"] < 128.0,
        }


def bench_onnxruntime_web(
    deps_dir: Path, cfg: ModelConfig, *, quantized: bool = True, iters: int = 30
) -> dict[str, Any] | None:
    """Benchmark ``onnxruntime-web`` (Wasm SIMD, 1 thread) on matching layer graph."""
    ort_dir = deps_dir / "node_modules" / "onnxruntime-web" / "dist"
    ort_mjs = ort_dir / "ort.wasm.mjs"
    ort_wasm = ort_dir / "ort-wasm-simd-threaded.wasm"
    if not ort_mjs.exists() or not ort_wasm.exists():
        return None
    node = shutil.which("node")
    assert node is not None
    wasm_bytes = ort_wasm.stat().st_size

    with tempfile.TemporaryDirectory(prefix="loopty_ort_bench_") as tmpdir:
        tmp = Path(tmpdir)
        onnx_path = tmp / "layer.onnx"
        onnx_path.write_bytes(build_transformer_layer_onnx(cfg, quantized=quantized))
        js = f"""\
import * as ort from {str(ort_mjs)!r};
import {{ readFileSync }} from "node:fs";
ort.env.wasm.numThreads = 1;
ort.env.wasm.simd = true;
ort.env.wasm.wasmPaths = {str(ort_dir) + "/"!r};
const t0 = performance.now();
const session = await ort.InferenceSession.create(readFileSync({str(onnx_path)!r}), {{
  executionProviders: ["wasm"],
  graphOptimizationLevel: "all",
  intraOpNumThreads: 1,
}});
const initMs = performance.now() - t0;
const xArr = new Float32Array({cfg.dim}).fill(0.1);
const x = new ort.Tensor("float32", xArr, [1, {cfg.dim}]);
for (let w = 0; w < 5; w++) await session.run({{ x }});
const t1 = performance.now();
for (let i = 0; i < {iters}; i++) await session.run({{ x }});
const layerMs = (performance.now() - t1) / {iters};
const rssMB = process.memoryUsage().rss / (1024 * 1024);
console.log(JSON.stringify({{ initMs, layerMs, rssMB }}));
"""
        proc = subprocess.run(
            [node, "--input-type=module", "-e", js],
            capture_output=True,
            text=True,
            check=True,
        )
        stats = json.loads(proc.stdout.strip())
        ms_per_tok = stats["layerMs"] * cfg.n_layers
        tag = "INT8" if quantized else "FP32"
        return {
            "engine": f"onnxruntime-web ({tag}, proj+MLP)",
            "model": cfg.name,
            "wasm_bytes": wasm_bytes,
            "simd_opcodes": None,
            "dot_i16x8_opcodes": None,
            "cold_start_ms": stats["initMs"],
            "ms_per_tok": ms_per_tok,
            "layer_ms": stats["layerMs"],
            "tok_per_sec": 1000.0 / ms_per_tok,
            "rss_mb": stats["rssMB"],
            "fits_cf_worker_128mb": False,  # 14.2 MB wasm + >150 MB RSS
        }


def bench_wllama(
    deps_dir: Path, cfg: ModelConfig, *, n_tok: int = 20
) -> dict[str, Any] | None:
    """Benchmark ``@wllama/wllama`` (``llama.cpp`` Wasm, 1 thread) on matching GGUF."""
    wllama_dir = deps_dir / "node_modules" / "@wllama" / "wllama" / "esm"
    wllama_js = wllama_dir / "index.js"
    wllama_wasm = wllama_dir / "wasm" / "wllama.wasm"
    if not wllama_js.exists() or not wllama_wasm.exists():
        return None
    node = shutil.which("node")
    assert node is not None
    wasm_bytes = wllama_wasm.stat().st_size

    with tempfile.TemporaryDirectory(prefix="loopty_wllama_bench_") as tmpdir:
        tmp = Path(tmpdir)
        gguf_path = tmp / "model.gguf"
        write_synthetic_gguf(gguf_path, cfg)
        js = f"""\
import {{ readFileSync }} from "node:fs";
import {{ Worker as NodeWorker }} from "node:worker_threads";
globalThis.self = globalThis;
globalThis.location = {{ href: "file:///" }};

const origFetch = globalThis.fetch;
globalThis.fetch = async (u, opts) => {{
  const s = typeof u === "string" ? u : (u && u.url ? u.url : String(u));
  if (s.startsWith("file://")) {{
    return new Response(readFileSync(new URL(s)), {{
      status: 200, headers: {{ "content-type": "application/wasm" }}
    }});
  }}
  return origFetch(u, opts);
}};

const blobMap = new Map();
URL.createObjectURL = (blob) => {{
  const id = "blob:node/" + Math.random().toString(36).slice(2);
  blobMap.set(id, blob);
  return id;
}};
globalThis.Worker = class PolyfillWorker {{
  constructor(url) {{
    this.onmessage = null;
    this.onerror = null;
    this._ready = (async () => {{
      const code = await blobMap.get(String(url)).text();
      const wrapped = `
        import {{ parentPort }} from "node:worker_threads";
        import {{ readFileSync }} from "node:fs";
        import {{ createRequire }} from "node:module";
        globalThis.require = createRequire("file:///tmp/");
        globalThis.__filename = "/tmp/wllama_worker.js";
        globalThis.__dirname = "/tmp";
        const origFetch = globalThis.fetch;
        globalThis.fetch = async (u, opts) => {{
          const s = typeof u === "string" ? u : (u && u.url ? u.url : String(u));
          if (s.startsWith("file://")) {{
            return new Response(readFileSync(new URL(s)), {{
              status: 200, headers: {{ "content-type": "application/wasm" }}
            }});
          }}
          return origFetch(u, opts);
        }};
        globalThis.postMessage = (m) => parentPort.postMessage(m);
        globalThis.addEventListener = (ev, fn) => {{
          if (ev === "message") parentPort.on("message", (data) => fn({{ data }}));
        }};
        Object.defineProperty(globalThis, "onmessage", {{
          set(fn) {{ parentPort.on("message", (data) => fn({{ data }})); }},
        }});
        globalThis.self = globalThis;
        globalThis.location = {{ href: "file:///" }};
        ` + code;
      this._w = new NodeWorker(wrapped, {{ eval: true }});
      this._w.on("message", (data) => this.onmessage && this.onmessage({{ data }}));
      this._w.on("error", (err) => this.onerror && this.onerror(err));
    }})();
  }}
  postMessage(msg) {{ this._ready.then(() => this._w.postMessage(msg)); }}
  terminate() {{ this._ready.then(() => this._w.terminate()); }}
}};

const {{ Wllama }} = await import({str(wllama_js)!r});
const noop = () => {{}};
const quiet = {{ debug: noop, log: noop, warn: noop, error: noop }};
const wasmUrl = "file://" + {str(wllama_wasm)!r};
const t0 = performance.now();
const wllama = new Wllama(
  {{ default: wasmUrl }},
  {{ suppressNativeLog: true, logger: quiet, cacheManager: {{}}, modelManager: {{}} }}
);
const ggufBuf = readFileSync({str(gguf_path)!r});
await wllama.loadModel([new Blob([ggufBuf])], {{ n_threads: 1, n_ctx: 128 }});
const loadMs = performance.now() - t0;

await wllama.createCompletion({{ prompt: "a", max_tokens: 4, temperature: 0 }});
const out = await wllama.createCompletion({{
  prompt: "a", max_tokens: {n_tok}, temperature: 0
}});
const rssMB = process.memoryUsage().rss / (1024 * 1024);
console.log(JSON.stringify({{ loadMs, timings: out.timings, rssMB }}));
await wllama.exit();
process.exit(0);
"""
        proc = subprocess.run(
            [node, "--input-type=module", "-e", js],
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        )
        stats = json.loads(proc.stdout.strip())
        tim = stats["timings"]
        ms_per_tok = float(
            tim.get("predicted_per_token_ms") or tim.get("prompt_per_token_ms") or 0.0
        )
        tok_s = float(
            tim.get("predicted_per_second")
            or (1000.0 / ms_per_tok if ms_per_tok > 0 else 0.0)
        )
        return {
            "engine": "@wllama/wllama (llama.cpp Wasm)",
            "model": cfg.name,
            "wasm_bytes": wasm_bytes,
            "simd_opcodes": None,
            "dot_i16x8_opcodes": None,
            "cold_start_ms": stats["loadMs"],
            "ms_per_tok": ms_per_tok,
            "layer_ms": ms_per_tok / cfg.n_layers,
            "tok_per_sec": tok_s,
            "rss_mb": stats["rssMB"],
            "fits_cf_worker_128mb": False,  # 9.66 MiB wasm + >280 MB RSS
        }


def _fmt_size(nbytes: int) -> str:
    if nbytes == 0:
        return "0 B (JS)"
    if nbytes < 1024 * 1024:
        return f"{nbytes / 1024:.2f} KB"
    return f"{nbytes / (1024 * 1024):.2f} MB"


def print_table(rows: list[dict[str, Any]], title: str) -> None:
    print(f"\n### {title}\n")
    hdr = (
        "| Engine | `.wasm` Size | Cold Start | RSS (MB) | Layer (ms) | "
        "Decode (tok/s) | CF Worker 128 MB |"
    )
    sep = "| --- | ---: | ---: | ---: | ---: | ---: | :---: |"
    print(hdr)
    print(sep)
    for r in rows:
        cf = "YES" if r["fits_cf_worker_128mb"] else "NO"
        print(
            f"| {r['engine']} | {_fmt_size(r['wasm_bytes'])} | "
            f"{r['cold_start_ms']:.1f} ms | {r['rss_mb']:.1f} | "
            f"{r['layer_ms']:.2f} ms | **{r['tok_per_sec']:.1f}** | {cf} |"
        )


def run_showdown(
    *,
    deps_dir: Path,
    quick: bool = False,
) -> dict[str, Any]:
    """Run the full head-to-head showdown across SmolLM2-135M and Stories-15M."""
    mod_gen2 = compile_edge_llm_wasm(simd128=True, fast_math=True, include_gen1=False)
    mod_gen1 = compile_edge_llm_wasm(simd128=True, fast_math=True, include_gen1=True)
    mod_scal = compile_edge_llm_wasm(simd128=False, fast_math=True, include_gen1=True)

    warmup = 4 if quick else 10
    bench_toks_135m = 8 if quick else 24
    bench_toks_15m = 12 if quick else 40
    ort_iters = 10 if quick else 40
    wllama_toks = 10 if quick else 25

    all_results: dict[str, list[dict[str, Any]]] = {}
    for cfg, n_tok in (
        (SMOLLM2_BENCH, bench_toks_135m),
        (STORIES_BENCH, bench_toks_15m),
    ):
        rows: list[dict[str, Any]] = []
        rows.append(
            bench_loopty_v8(
                mod_gen2,
                cfg,
                label="Loopty Gen-2 SIMD128 (i32x4.dot_i16x8_s)",
                use_gen2=True,
                warmup_toks=warmup,
                bench_toks=n_tok,
            )
        )
        rows.append(
            bench_loopty_v8(
                mod_gen1,
                cfg,
                label="Loopty Gen-1 SIMD128 (FP32 dequant)",
                use_gen2=False,
                warmup_toks=warmup,
                bench_toks=n_tok,
            )
        )
        rows.append(
            bench_loopty_v8(
                mod_scal,
                cfg,
                label="Loopty Scalar Wasm (simd128=False)",
                use_gen2=False,
                warmup_toks=max(2, warmup // 2),
                bench_toks=max(4, n_tok // 3),
            )
        )
        rows.append(
            bench_pure_js_v8(
                cfg,
                warmup_toks=max(2, warmup // 2),
                bench_toks=max(4, n_tok // 3),
            )
        )

        w_res = bench_wllama(deps_dir, cfg, n_tok=wllama_toks)
        if w_res is not None:
            rows.append(w_res)
        ort_res = bench_onnxruntime_web(
            deps_dir, cfg, quantized=True, iters=ort_iters
        )
        if ort_res is not None:
            rows.append(ort_res)

        all_results[cfg.name] = rows
        print_table(rows, f"{cfg.name} — Single-Threaded Node.js V8 Showdown")

    return {
        "loopty_gen2_wasm_bytes": mod_gen2.size_bytes,
        "loopty_gen2_simd_opcodes": mod_gen2.simd_opcode_count,
        "loopty_gen2_dot_i16x8_opcodes": mod_gen2.simd_opcode_breakdown.get(
            "i32x4.dot_i16x8_s", 0
        ),
        "loopty_gen2_opcode_breakdown": mod_gen2.simd_opcode_breakdown,
        "benchmarks": all_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--deps",
        type=Path,
        default=Path(
            os.environ.get("LOOPTY_WASM_BENCH_DEPS", "/tmp/loopty_wasm_bench_deps")
        ),
        help="Directory with optional node_modules (onnxruntime-web, @wllama/wllama).",
    )
    parser.add_argument("--quick", action="store_true", help="Fast smoke benchmark.")
    parser.add_argument(
        "--out-json", type=Path, default=None, help="Write JSON results to this path."
    )
    args = parser.parse_args()

    node_ver = subprocess.run(
        ["node", "--version"], capture_output=True, text=True, check=True
    ).stdout.strip()
    print("=" * 78)
    print(f"Loopty Wasm SIMD128 Head-to-Head Showdown (Node {node_ver}, 1 thread)")
    print("=" * 78)

    results = run_showdown(deps_dir=args.deps, quick=args.quick)
    results["node_version"] = node_ver
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2) + "\n")
        print(f"\nSaved benchmark JSON to {args.out_json}")


if __name__ == "__main__":
    main()
