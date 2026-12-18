"""Tests for Loopty's WebAssembly + SIMD128 backend, workerd export, and Edge-LLM."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from loopty import (
    Arr,
    Dim,
    Fin,
    Real,
    Schedule,
    Scratch,
    WasmCompiled,
    WasmModule,
    compile_wasm,
    compile_wasm_module,
    dims,
    emit_wasm_c,
    kernel,
    reduce_sum,
)
from loopty.executor import LoopyExecutor, emit_code
from loopty.math import cos, exp, log, sin, sqrt, tanh
from loopty.wasm import (
    detect_wasm_runtime,
    detect_wasm_toolchain,
    inspect_wasm_binary,
)

HAS_TOOLCHAIN = detect_wasm_toolchain() is not None
HAS_RUNTIME = detect_wasm_runtime() is not None
HAS_NODE = shutil.which("node") is not None

N = Dim("N")
M, K, P = dims("M K P")


@kernel
def axpy(
    x: Arr[N, np.float32],
    y: Arr[N, np.float32],
    a: np.float32,
    out: Arr[N, np.float32],
):
    for i in out.dom:
        out[i] = a * x[i] + y[i]


@kernel
def exact_scale(
    x: Arr[N, Real.exact],
    out: Arr[N, Real.exact],
):
    for i in out.dom:
        out[i] = x[i] * 2.0 + 1.0


@kernel
def gemm(
    A: Arr[M, K, np.float32],
    B: Arr[K, P, np.float32],
    C: Arr[M, P, np.float32],
):
    for m, p in C.dom:
        C[m, p] = reduce_sum(A[m, k] * B[k, p] for k in A.dom[m])


@kernel
def rmsnorm_k(
    x: Arr[N, np.float32],
    w: Arr[N, np.float32],
    inv_n: np.float32,
    eps: np.float32,
    scale: Scratch[Fin[1], np.float32],
    out: Arr[N, np.float32],
):
    for k in scale.dom:
        scale[k] = np.float32(1.0) / sqrt(
            reduce_sum(x[j] * x[j] for j in x.dom) * inv_n + eps
        )
    for i in out.dom:
        out[i] = x[i] * scale[0] * w[i]


@kernel
def math_ops(
    x: Arr[N, np.float32],
    out_exp: Arr[N, np.float32],
    out_trig: Arr[N, np.float32],
    out_log: Arr[N, np.float32],
    out_tanh: Arr[N, np.float32],
):
    for i in out_exp.dom:
        out_exp[i] = exp(x[i])
        out_trig[i] = sin(x[i]) + cos(x[i])
        out_log[i] = log(x[i] + np.float32(4.0))
        out_tanh[i] = tanh(x[i])


@kernel
def swiglu_k(
    gate: Arr[N, np.float32],
    up: Arr[N, np.float32],
    out: Arr[N, np.float32],
):
    for i in out.dom:
        out[i] = (gate[i] / (np.float32(1.0) + exp(-gate[i]))) * up[i]


# ---------------------------------------------------------------------------
# 1. Zero-toolchain freestanding C emission tests
# ---------------------------------------------------------------------------


def test_emit_wasm_c_and_emit_code_freestanding() -> None:
    sched = Schedule(axpy, target="wasm").vectorize(axpy.out.i)
    c1 = emit_code(sched)
    c2 = emit_wasm_c(sched)
    assert c1 == c2
    assert "#include <math.h>" not in c1
    assert "#include <stdlib.h>" not in c1
    assert "#include <omp.h>" not in c1
    assert "#pragma omp" not in c1
    assert "#pragma clang loop vectorize(enable)" in c1
    assert '__attribute__((export_name("axpy")))' in c1
    assert "__restrict__" in c1
    assert "static inline float expf(" not in c1
    assert "static inline float sinf(" not in c1


def test_emit_wasm_c_selective_math_helpers() -> None:
    c_rms = emit_code(Schedule(rmsnorm_k, target="wasm"))
    assert "static inline float sqrtf(float x) { return __builtin_sqrtf(x); }" in c_rms
    assert "static inline float expf(" not in c_rms

    c_swi = emit_code(Schedule(swiglu_k, target="wasm").vectorize(swiglu_k.out.i))
    assert "static inline float expf(" in c_swi
    assert "static inline float sinf(" not in c_swi


def test_emit_wasm_c_multi_kernel_bundle_deduplicates_helpers() -> None:
    bundled = emit_wasm_c(
        [
            Schedule(axpy, target="wasm").vectorize(axpy.out.i),
            Schedule(rmsnorm_k, target="wasm").vectorize(rmsnorm_k.out.i),
            Schedule(swiglu_k, target="wasm").vectorize(swiglu_k.out.i),
        ]
    )
    assert bundled.count('__attribute__((export_name("axpy")))') == 1
    assert bundled.count('__attribute__((export_name("rmsnorm_k")))') == 1
    assert bundled.count('__attribute__((export_name("swiglu_k")))') == 1
    assert bundled.count("static inline float expf(") == 1
    assert bundled.count("static inline float sqrtf(") == 1


def test_with_host_isa_rejected_on_wasm() -> None:
    sched = Schedule(axpy, target="wasm")
    with pytest.raises(ValueError, match="host build"):
        sched.with_host_isa()


# ---------------------------------------------------------------------------
# 2. Live .wasm compilation, exactness-aware fast_math & SIMD128 bytecode checks
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_TOOLCHAIN, reason="No wasm32 C toolchain installed")
def test_compile_simd128_vs_scalar_and_exactness_fast_math() -> None:
    sched = Schedule(axpy, target="wasm").vectorize(axpy.out.i)
    m_simd = compile_wasm(sched, simd128=True)
    m_scalar = compile_wasm(sched, simd128=False)
    m_exact = compile_wasm(Schedule(exact_scale, target="wasm"), simd128=True)

    assert isinstance(m_simd, WasmModule)
    assert m_simd.wasm_bytes[:4] == b"\x00asm"
    assert m_simd.simd128 is True
    assert m_simd.fast_math is True
    assert m_simd.simd_opcode_count > 0
    assert "v128.load" in m_simd.simd_opcode_breakdown
    assert "f32x4.add" in m_simd.simd_opcode_breakdown

    # Real.exact forbids fast_math when fast_math=None (default)
    assert m_exact.fast_math is False

    assert m_scalar.simd128 is False
    assert m_scalar.simd_opcode_count == 0
    assert m_scalar.simd_opcode_breakdown == {}

    info = inspect_wasm_binary(m_simd.wasm_bytes)
    assert "axpy" in info["exports"]
    assert "__heap_base" in info["exports"]
    assert info["simd_opcode_count"] == m_simd.simd_opcode_count


@pytest.mark.skipif(
    not (HAS_TOOLCHAIN and HAS_RUNTIME),
    reason="Requires wasm32 toolchain and Wasm runtime (wasmtime/node/bun)",
)
def test_live_axpy_compiled_and_loopy_executor_differential() -> None:
    sched = Schedule(axpy, target="wasm").vectorize(axpy.out.i)
    rng = np.random.default_rng(0)
    x = rng.standard_normal(257).astype(np.float32)
    y = rng.standard_normal(257).astype(np.float32)
    a = np.float32(2.75)
    ref = a * x + y

    fn = WasmCompiled(sched, simd128=True)
    out = np.zeros_like(x)
    res = fn(x=x, y=y, a=a, out=out)
    np.testing.assert_allclose(res["out"], ref, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(out, ref, rtol=1e-6, atol=1e-6)

    fact = LoopyExecutor(target="wasm").differential(
        axpy, sched, {"x": x, "y": y, "a": a, "out": np.zeros_like(x)}
    )
    assert str(fact.status.value).upper() == "TESTED"


@pytest.mark.skipif(
    not (HAS_TOOLCHAIN and HAS_RUNTIME),
    reason="Requires wasm32 toolchain and Wasm runtime",
)
def test_live_2d_gemm_parity() -> None:
    sched = Schedule(gemm, target="wasm")
    mod = compile_wasm(sched, simd128=True, fast_math=True)
    assert mod.simd_opcode_count > 0

    rng = np.random.default_rng(1)
    A = rng.standard_normal((24, 32)).astype(np.float32)
    B = rng.standard_normal((32, 20)).astype(np.float32)
    C = np.zeros((24, 20), dtype=np.float32)
    res = mod.run("gemm", A=A, B=B, C=C)
    np.testing.assert_allclose(res["C"], A @ B, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(
    not (HAS_TOOLCHAIN and HAS_RUNTIME),
    reason="Requires wasm32 toolchain and Wasm runtime",
)
def test_live_rmsnorm_swiglu_and_freestanding_math_parity() -> None:
    mod = compile_wasm_module(
        [
            Schedule(rmsnorm_k, target="wasm").vectorize(rmsnorm_k.out.i),
            Schedule(swiglu_k, target="wasm").vectorize(swiglu_k.out.i),
            Schedule(math_ops, target="wasm").vectorize(math_ops.out_exp.i),
        ],
        simd128=True,
        fast_math=True,
    )
    assert mod.simd_opcode_count > 0

    rng = np.random.default_rng(2)
    x = np.linspace(-3.0, 3.0, 128, dtype=np.float32)
    w = (1.0 + 0.2 * rng.standard_normal(128)).astype(np.float32)
    out_rms = mod.run(
        "rmsnorm_k",
        x=x,
        w=w,
        inv_n=np.float32(1.0 / 128),
        eps=np.float32(1e-5),
        out=np.zeros(128, dtype=np.float32),
    )["out"]
    ref_rms = x * w / np.sqrt(np.mean(x * x) + np.float32(1e-5))
    np.testing.assert_allclose(out_rms, ref_rms, rtol=1e-5, atol=1e-5)

    up = rng.standard_normal(128).astype(np.float32)
    out_swi = mod.run("swiglu_k", gate=x, up=up, out=np.zeros(128, dtype=np.float32))[
        "out"
    ]
    ref_swi = (x / (np.float32(1.0) + np.exp(-x))) * up
    np.testing.assert_allclose(out_swi, ref_swi, rtol=1e-5, atol=1e-5)

    res_math = mod.run(
        "math_ops",
        x=x,
        out_exp=np.zeros(128, dtype=np.float32),
        out_trig=np.zeros(128, dtype=np.float32),
        out_log=np.zeros(128, dtype=np.float32),
        out_tanh=np.zeros(128, dtype=np.float32),
    )
    np.testing.assert_allclose(res_math["out_exp"], np.exp(x), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        res_math["out_trig"], np.sin(x) + np.cos(x), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        res_math["out_log"], np.log(x + np.float32(4.0)), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(res_math["out_tanh"], np.tanh(x), rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(
    not (HAS_TOOLCHAIN and HAS_NODE),
    reason="Requires wasm32 toolchain and Node.js",
)
def test_save_workerd_compiled_wasm_and_mjs_live_in_node(tmp_path: Path) -> None:
    sched = Schedule(axpy, target="wasm").vectorize(axpy.out.i)
    mod = compile_wasm(sched, simd128=True)
    files = mod.save(tmp_path, name="axpy_mod")
    assert files["wasm"].exists()
    assert files["mjs"].exists()
    assert files["worker"].exists()
    assert files["wrangler"].exists()

    # Verify Cloudflare workerd CompiledWasm static import & wrangler rule
    worker_src = files["worker"].read_text()
    assert 'import wasmModule from "./axpy_mod.wasm";' in worker_src
    assert "createWorkerHandler(wasmModule)" in worker_src
    wrangler_src = files["wrangler"].read_text()
    assert 'type = "CompiledWasm"' in wrangler_src

    # Test synchronous CompiledWasm WebAssembly.Module instantiation path in Node V8
    script = f"""
import {{ readFileSync }} from "node:fs";
import {{
  loadFromUrl,
  instantiateSync,
  createWorkerHandler,
}} from {str(files["mjs"])!r};

const eng = await loadFromUrl();
const out = eng.run("axpy", {{
  N: 4, x: [1, 2, 3, 4], y: [10, 20, 30, 40], a: 2.0, out: [0, 0, 0, 0],
}});

// Simulate Cloudflare workerd CompiledWasm (precompiled WebAssembly.Module)
const compiled = new WebAssembly.Module(readFileSync({str(files["wasm"])!r}));
const syncEng = instantiateSync(compiled);
const syncOut = syncEng.run("axpy", {{
  N: 4, x: [1, 2, 3, 4], y: [10, 20, 30, 40], a: 2.0, out: [0, 0, 0, 0],
}});

const worker = createWorkerHandler(compiled);
const hResp = await worker.fetch(new Request("http://edge.local/health"));
const health = await hResp.json();
const rResp = await worker.fetch(new Request("http://edge.local/run", {{
  method: "POST",
  headers: {{ "content-type": "application/json" }},
  body: JSON.stringify({{
    kernel: "axpy",
    args: {{ N: 4, x: [1, 2, 3, 4], y: [10, 20, 30, 40], a: 2.0, out: [0, 0, 0, 0] }},
  }}),
}}));
const runRes = await rResp.json();
console.log(JSON.stringify({{
  mjsOut: Array.from(out.out),
  syncOut: Array.from(syncOut.out),
  health,
  runRes,
}}));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout.strip())
    assert data["mjsOut"] == [12, 24, 36, 48]
    assert data["syncOut"] == [12, 24, 36, 48]
    assert data["health"]["status"] == "ok"
    assert data["health"]["simd128"] is True
    assert data["health"]["simdOpcodeCount"] > 0
    assert data["runRes"]["outputs"]["out"] == [12, 24, 36, 48]


# ---------------------------------------------------------------------------
# 3. End-to-end Gen-2 i32x4.dot_i16x8_s Edge-LLM + workerd + Showdown tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (HAS_TOOLCHAIN and HAS_NODE),
    reason="Requires wasm32 toolchain and Node.js",
)
def test_edge_llm_gen2_i32x4_dot_and_full_transformer_worker(tmp_path: Path) -> None:
    from examples import wasm_edge_llm as llm

    # 1. Zero REFUTED obligations across all 10 kernels & schedules
    v_counts = llm.verification_summary()
    assert v_counts.get("REFUTED", 0) == 0
    assert v_counts.get("DECIDED", 0) > 0

    # 2. Gen-2 standalone .wasm binary < 15 KB with real i32x4.dot_i16x8_s ops!
    mod_gen2 = llm.compile_edge_llm_wasm(
        simd128=True, fast_math=True, include_gen1=False
    )
    assert mod_gen2.size_bytes < 15_000
    assert mod_gen2.simd_opcode_count > 300
    assert mod_gen2.simd_opcode_breakdown.get("i32x4.dot_i16x8_s", 0) >= 32
    assert {
        "rmsnorm",
        "apply_rope",
        "quantize_q8_vec",
        "q8_q8_gemv",
        "q4_q8_gemv",
        "swiglu_mul",
        "gqa_decode_attention",
        "residual_add",
    } <= set(mod_gen2.exports)

    # 3. Verify quantize_q8_vec, q4_q8_gemv, q8_q8_gemv individually vs NumPy
    rng = np.random.default_rng(9)
    w_fp = rng.standard_normal((64, 96)).astype(np.float32) * 0.2
    x = rng.standard_normal(96).astype(np.float32)
    x_blk = x.reshape(3, 32)

    q_res = mod_gen2.run(
        "quantize_q8_vec",
        x=x_blk,
        x_scale=np.zeros(3, dtype=np.float32),
        x_q=np.zeros((3, 32), dtype=np.int8),
    )
    ref_xq, ref_xs = llm.quantize_vec_q8_0(x)
    np.testing.assert_allclose(q_res["x_scale"], ref_xs, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(q_res["x_q"], ref_xq)

    wq4, ws4 = llm.quantize_q4_0(w_fp)
    out4 = mod_gen2.run(
        "q4_q8_gemv",
        w_q4=wq4,
        w_scale=ws4,
        x_q=ref_xq,
        x_scale=ref_xs,
        out=np.zeros(64, dtype=np.float32),
    )["out"]
    ref4 = llm._np_qgemv(
        {"w_q": wq4, "w_scale": ws4}, x, "q4", quantize_act=True
    )
    np.testing.assert_allclose(out4, ref4, rtol=1e-4, atol=1e-4)

    wq8, ws8 = llm.quantize_q8_0(w_fp)
    out8 = mod_gen2.run(
        "q8_q8_gemv",
        w_q=wq8,
        w_scale=ws8,
        x_q=ref_xq,
        x_scale=ref_xs,
        out=np.zeros(64, dtype=np.float32),
    )["out"]
    ref8 = llm._np_qgemv(
        {"w_q": wq8, "w_scale": ws8}, x, "q8", quantize_act=True
    )
    np.testing.assert_allclose(out8, ref8, rtol=1e-4, atol=1e-4)

    # 4. Full 2-layer Gen-2 Q4_0xQ8_0 Transformer decode in live V8 vs NumPy
    model = llm.init_random_model(llm.LIVE_TEST_MODEL, seed=7)
    tokens = [3, 17, 42, 7]
    ref_logits = llm.forward_numpy(model, tokens, quantize_act=True)
    wasm_logits, _ms = llm.forward_wasm_v8(mod_gen2, model, tokens, use_gen2=True)
    np.testing.assert_allclose(wasm_logits, ref_logits, rtol=1e-4, atol=1e-4)
    assert int(np.argmax(wasm_logits)) == int(np.argmax(ref_logits))

    # 5. Exported Cloudflare workerd CompiledWasm Worker bundle runs live in V8
    bundle = llm.export_cloudflare_worker(tmp_path, mod_gen2, model=model)
    assert 'import wasmModule from "./edge_llm.wasm";' in bundle["worker"].read_text()
    assert 'type = "CompiledWasm"' in bundle["wrangler"].read_text()

    script = f"""
import {{ readFileSync }} from "node:fs";
import {{ createEdgeLLMWorker }} from {str(bundle["engine"])!r};
const compiled = new WebAssembly.Module(readFileSync({str(bundle["wasm"])!r}));
const worker = createEdgeLLMWorker(compiled, {{
  wasmBytes: {mod_gen2.size_bytes},
  simd128: true,
  simdOpcodeCount: {mod_gen2.simd_opcode_count},
  dotI16x8Count: {mod_gen2.simd_opcode_breakdown.get("i32x4.dot_i16x8_s", 0)},
}});
const h = await (await worker.fetch(new Request("http://edge.local/health"))).json();
const env = {{
  WEIGHTS_BIN: readFileSync({str(bundle["weights"])!r}),
  MANIFEST: JSON.parse(readFileSync({str(bundle["manifest"])!r}, "utf8")),
}};
const f = await (await worker.fetch(
  new Request("http://edge.local/forward", {{
    method: "POST",
    headers: {{ "content-type": "application/json" }},
    body: JSON.stringify({{ tokens: {json.dumps(tokens)} }}),
  }}),
  env
)).json();
console.log(JSON.stringify({{ h, f }}));
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=True,
    )
    res = json.loads(proc.stdout.strip())
    assert res["h"]["status"] == "ok"
    assert res["h"]["simd128"] is True
    assert res["h"]["dotI16x8Count"] >= 32
    assert res["f"]["tokensProcessed"] == len(tokens)
    assert res["f"]["nextToken"] == int(np.argmax(ref_logits))


@pytest.mark.skipif(
    not (HAS_TOOLCHAIN and HAS_NODE),
    reason="Requires wasm32 toolchain and Node.js",
)
def test_bench_wasm_llm_graceful_without_npm_deps(tmp_path: Path) -> None:
    """Showdown harness runs cleanly and skips missing npm competitors."""
    from examples import bench_wasm_llm as bench

    out_json = tmp_path / "showdown.json"
    res = bench.run_showdown(deps_dir=tmp_path / "no_deps", quick=True)
    out_json.write_text(json.dumps(res))
    assert res["loopty_gen2_wasm_bytes"] < 15_000
    assert res["loopty_gen2_dot_i16x8_opcodes"] >= 32
    smol_rows = res["benchmarks"]["SmolLM2-135M (Q4_0)"]
    by_engine = {r["engine"]: r for r in smol_rows}
    gen2_tps = by_engine["Loopty Gen-2 SIMD128 (i32x4.dot_i16x8_s)"]["tok_per_sec"]
    scal_tps = by_engine["Loopty Scalar Wasm (simd128=False)"]["tok_per_sec"]
    js_tps = by_engine["Pure JS (TypedArray)"]["tok_per_sec"]
    assert gen2_tps > scal_tps * 2.0
    assert gen2_tps > js_tps * 3.0
