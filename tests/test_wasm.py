# ruff: noqa: F821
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
    WasmCompiled,
    WasmModule,
    compile_wasm,
    compile_wasm_module,
    dims,
    emit_wasm_c,
    kernel,
    reduce_sum,
)
from loopty.backends import wasm as wasm_backend
from loopty.backends.executor import LoopyExecutor, emit_code
from loopty.backends.wasm import (
    WasmToolchain,
    detect_wasm_runtime,
    detect_wasm_toolchain,
    inspect_wasm_binary,
)
from loopty.math import cos, exp, log, sin, sqrt, tanh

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
    out: Arr[N, np.float32],
):
    scale: Arr[Fin[1], np.float32]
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


def test_relaxed_simd_requires_simd128() -> None:
    sched = Schedule(axpy, target="wasm")
    with pytest.raises(ValueError, match="relaxed_simd=True requires simd128=True"):
        emit_wasm_c(sched, simd128=False, relaxed_simd=True)
    with pytest.raises(ValueError, match="relaxed_simd=True requires simd128=True"):
        compile_wasm(sched, simd128=False, relaxed_simd=True)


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


@kernel
def tanh_only(x: Arr[N, np.float32], out: Arr[N, np.float32]):
    for i in out.dom:
        out[i] = tanh(x[i])


@kernel
def gelu_only(x: Arr[N, np.float32], out: Arr[N, np.float32]):
    for i in out.dom:
        out[i] = (
            np.float32(0.5)
            * x[i]
            * (
                np.float32(1.0)
                + tanh(
                    np.float32(0.7978845608)
                    * (x[i] + np.float32(0.044715) * x[i] * x[i] * x[i])
                )
            )
        )


@pytest.mark.skipif(
    not (HAS_TOOLCHAIN and HAS_RUNTIME),
    reason="Requires wasm32 toolchain and Wasm runtime",
)
@pytest.mark.parametrize("which", [tanh_only, gelu_only], ids=["tanh", "gelu"])
def test_a_vectorized_loop_may_become_a_call(which) -> None:
    """The pragma of the loop goes with the loop: clang refuses it before a call."""
    sched = Schedule(which, target="wasm").vectorize(which.out.i)
    source = emit_wasm_c(sched, fast_math=True)
    helper = f"loopty_wasm_pade_{which.__name__.removesuffix('_only')}_vec("
    assert helper in source[source.index("export_name") :]
    x = np.linspace(-4, 4, 67, dtype=np.float32)
    mod = compile_wasm(sched, fast_math=True)
    got = mod.run(which.__name__, x=x, out=np.zeros_like(x))["out"]
    want = np.tanh(x)
    if which is gelu_only:
        want = 0.5 * x * (1 + np.tanh(0.7978845608 * (x + 0.044715 * x**3)))
    np.testing.assert_allclose(got, want, atol=2e-3)


def _toolchains() -> list[WasmToolchain]:
    """The toolchain loopty would choose, and zig where that is another one."""
    found = detect_wasm_toolchain()
    zig = wasm_backend._find_zig_binary()
    both = [found, WasmToolchain(kind="zig", compiler=zig) if zig else None]
    return list(dict.fromkeys(tc for tc in both if tc is not None))


@kernel
def gemv_f32(
    w: Arr[M, N, np.float32], x: Arr[N, np.float32], out: Arr[M, np.float32]
):
    for i in out.dom:
        out[i] = reduce_sum(w[i, j] * x[j] for j in x.dom)


@kernel
def gemv_f64(
    w: Arr[M, N, np.float64], x: Arr[N, np.float64], out: Arr[M, np.float64]
):
    for i in out.dom:
        out[i] = reduce_sum(w[i, j] * x[j] for j in x.dom)


@kernel
def take_f32(y: Arr[N, np.float32], w: Arr[N, np.float32], x: Arr[N, np.float32]):
    for i in y.dom:
        y[i] = y[i] - w[i] * x[i]


@kernel
def take_f64(y: Arr[N, np.float64], w: Arr[N, np.float64], x: Arr[N, np.float64]):
    for i in y.dom:
        y[i] = y[i] - w[i] * x[i]


@pytest.mark.skipif(
    not (HAS_TOOLCHAIN and HAS_RUNTIME),
    reason="Requires wasm32 toolchain and Wasm runtime",
)
@pytest.mark.parametrize("toolchain", _toolchains(), ids=lambda tc: tc.kind)
@pytest.mark.parametrize("opt_level", [2, 3])
def test_a_relaxed_module_adds_the_product_to_the_sum(
    toolchain: WasmToolchain, opt_level: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """clang 21 contracts ``acc + x * w`` to ``acc * x + w``; the numbers are whole,
    so that every order of the sum has to give the same value."""
    monkeypatch.setattr(wasm_backend, "detect_wasm_toolchain", lambda: toolchain)
    mod = compile_wasm(
        [gemv_f32, gemv_f64, take_f32, take_f64],
        relaxed_simd=True,
        fast_math=True,
        opt_level=opt_level,
    )
    assert mod.toolchain == toolchain.kind
    rng = np.random.default_rng(3)
    for n in (*range(1, 20), 64, 67):  # whole vectors, unrolled ones, and tails
        for bits, dtype in (("f32", np.float32), ("f64", np.float64)):
            w = rng.integers(-9, 10, (3, n)).astype(dtype)
            x, y = rng.integers(-9, 10, (2, n)).astype(dtype)
            got = mod.run(f"gemv_{bits}", w=w, x=x, out=np.zeros(3, dtype))["out"]
            np.testing.assert_array_equal(got, w @ x, err_msg=f"gemv_{bits}, n = {n}")
            got = mod.run(f"take_{bits}", y=y.copy(), w=w[0], x=x)["y"]
            np.testing.assert_array_equal(
                got, y - w[0] * x, err_msg=f"take_{bits}, n = {n}"
            )


@pytest.mark.skipif(not HAS_TOOLCHAIN, reason="No wasm32 C toolchain installed")
@pytest.mark.parametrize("wrongly", [False, True])
def test_contraction_is_off_only_where_the_compiler_gets_it_wrong(
    wrongly: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    flags = ("-ffp-contract=off",) if wrongly else ()
    monkeypatch.setattr(wasm_backend, "_contraction_flags", lambda tc: flags)
    monkeypatch.setenv("LOOPTY_NO_DISK_CACHE", "1")
    commands, run = [], subprocess.run

    def recorded(command, *args, **kwargs):
        commands.append(command)
        return run(command, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", recorded)
    compile_wasm(gemm, relaxed_simd=True, fast_math=True)
    flags = next(c for c in commands if "-ffast-math" in c)
    assert ("-ffp-contract=off" in flags) == wrongly
    if wrongly:
        assert flags.index("-ffp-contract=off") > flags.index("-ffast-math")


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
def test_edge_llm_gen3_relaxed_and_portable_parity_and_opcodes(tmp_path: Path) -> None:
    """Gen-3 Relaxed-SIMD and Portable SIMD128 packed+fused kernels & V8 decode."""
    from examples import wasm_edge_llm as llm

    mod_rel = llm.compile_edge_llm_wasm(
        mode="gen3", simd128=True, relaxed_simd=True, fast_math=True
    )
    mod_por = llm.compile_edge_llm_wasm(
        mode="gen3", simd128=True, relaxed_simd=False, fast_math=True
    )

    assert mod_rel.relaxed_simd is True
    assert mod_por.relaxed_simd is False
    assert mod_rel.size_bytes < 15_000
    assert mod_por.size_bytes < 16_000

    # Bytecode-verify real Relaxed SIMD opcodes vs portable baseline
    bd_rel = mod_rel.simd_opcode_breakdown
    bd_por = mod_por.simd_opcode_breakdown
    assert bd_rel.get("i16x8.relaxed_dot_i8x16_i7x16_s", 0) >= 48
    assert bd_rel.get("i32x4.dot_i16x8_s", 0) >= 64
    assert bd_rel.get("f32x4.relaxed_madd", 0) >= 12
    assert bd_rel.get("i32x4.extadd_pairwise_i16x8_s", 0) >= 6
    assert bd_por.get("i16x8.relaxed_dot_i8x16_i7x16_s", 0) == 0
    assert bd_por.get("f32x4.relaxed_madd", 0) == 0
    assert bd_por.get("i32x4.dot_i16x8_s", 0) >= 64

    # Verify individual Gen-3 kernels (quantize_q8_vec_sum, packed GEMVs, fused MLP)
    rng = np.random.default_rng(17)
    w_fp = rng.standard_normal((64, 96)).astype(np.float32) * 0.2
    w_fp2 = rng.standard_normal((64, 96)).astype(np.float32) * 0.2
    x = rng.standard_normal(96).astype(np.float32)
    x_blk = x.reshape(3, 32)

    q_res = mod_rel.run("quantize_q8_vec_sum", x=x_blk)
    ref_xq, ref_xs = llm.quantize_vec_q8_0(x)
    ref_xsum = ref_xq.astype(np.int32).sum(axis=-1)
    np.testing.assert_allclose(q_res["x_scale"], ref_xs, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(q_res["x_q"], ref_xq)
    np.testing.assert_array_equal(q_res["x_sum"], ref_xsum)

    wq4, ws4 = llm.quantize_q4_0(w_fp)
    wq4_u, ws4_u = llm.quantize_q4_0(w_fp2)
    p4 = llm.pack_proj_8row({"w_q": wq4, "w_scale": ws4})
    gu4 = llm.pack_gate_up_8row(
        {"w_q": wq4, "w_scale": ws4}, {"w_q": wq4_u, "w_scale": ws4_u}
    )
    ref4 = llm._np_qgemv({"w_q": wq4, "w_scale": ws4}, x, "q4", quantize_act=True)
    ref4_u = llm._np_qgemv({"w_q": wq4_u, "w_scale": ws4_u}, x, "q4", quantize_act=True)
    ref_gu4 = (ref4 / (np.float32(1.0) + np.exp(-ref4))) * ref4_u

    wq8, ws8 = llm.quantize_q8_0(w_fp)
    wq8_u, ws8_u = llm.quantize_q8_0(w_fp2)
    p8 = llm.pack_proj_8row({"w_q": wq8, "w_scale": ws8})
    gu8 = llm.pack_gate_up_8row(
        {"w_q": wq8, "w_scale": ws8}, {"w_q": wq8_u, "w_scale": ws8_u}
    )
    ref8 = llm._np_qgemv({"w_q": wq8, "w_scale": ws8}, x, "q8", quantize_act=True)
    ref8_u = llm._np_qgemv({"w_q": wq8_u, "w_scale": ws8_u}, x, "q8", quantize_act=True)
    ref_gu8 = (ref8 / (np.float32(1.0) + np.exp(-ref8))) * ref8_u

    for mod in (mod_rel, mod_por):
        o4 = mod.run(
            "q4_q8_gemv_packed",
            w_q4=p4["w_q"],
            w_scale=p4["w_scale"],
            x_q=ref_xq,
            x_scale=ref_xs,
            x_sum=ref_xsum,
        )["out"].reshape(-1)
        np.testing.assert_allclose(o4, ref4, rtol=1e-4, atol=1e-4)

        o8 = mod.run(
            "q8_q8_gemv_packed",
            w_q=p8["w_q"],
            w_scale=p8["w_scale"],
            x_q=ref_xq,
            x_scale=ref_xs,
        )["out"].reshape(-1)
        np.testing.assert_allclose(o8, ref8, rtol=1e-4, atol=1e-4)

        ogu4 = mod.run(
            "q4_q8_gate_up_swiglu",
            w_gu=gu4["w_q"],
            s_gu=gu4["w_scale"],
            x_q=ref_xq,
            x_scale=ref_xs,
            x_sum=ref_xsum,
        )["out"].reshape(-1)
        np.testing.assert_allclose(ogu4, ref_gu4, rtol=1e-4, atol=1e-4)

        ogu8 = mod.run(
            "q8_q8_gate_up_swiglu",
            w_gu=gu8["w_q"],
            s_gu=gu8["w_scale"],
            x_q=ref_xq,
            x_scale=ref_xs,
        )["out"].reshape(-1)
        np.testing.assert_allclose(ogu8, ref_gu8, rtol=1e-4, atol=1e-4)

    # Full 2-layer Gen-3 Q4_0xQ8_0 Transformer decode in live V8 (both modes!)
    model = llm.init_random_model(llm.LIVE_TEST_MODEL, seed=7)
    tokens = [3, 17, 42, 7]
    ref_logits = llm.forward_numpy(model, tokens, quantize_act=True)
    for mod in (mod_rel, mod_por):
        logits, _ms = llm.forward_wasm_v8(mod, model, tokens, use_gen3=True)
        np.testing.assert_allclose(logits, ref_logits, rtol=1e-4, atol=1e-4)
        assert int(np.argmax(logits)) == int(np.argmax(ref_logits))

    # Also verify Q8_0 multi-layer decode parity in Gen-3
    q8_cfg = llm.ModelConfig(
        name="Tiny-Q8-2L",
        dim=192,
        hidden_dim=512,
        n_layers=2,
        n_heads=6,
        n_kv_heads=2,
        vocab_size=256,
        max_seq_len=32,
        quant="q8",
    )
    model_q8 = llm.init_random_model(q8_cfg, seed=11)
    ref_q8 = llm.forward_numpy(model_q8, tokens, quantize_act=True)
    logits_q8, _ms = llm.forward_wasm_v8(mod_rel, model_q8, tokens, use_gen3=True)
    np.testing.assert_allclose(logits_q8, ref_q8, rtol=1e-4, atol=1e-4)
    assert int(np.argmax(logits_q8)) == int(np.argmax(ref_q8))

    # Exported Gen-3 Cloudflare workerd bundle runs live in Node V8
    bundle = llm.export_cloudflare_worker(
        tmp_path / "gen3_worker", mod_rel, model=model
    )
    assert "relaxedSimd" in bundle["worker"].read_text()
    script = f"""
import {{ readFileSync }} from "node:fs";
import {{ createEdgeLLMWorker }} from {str(bundle["engine"])!r};
const compiled = new WebAssembly.Module(readFileSync({str(bundle["wasm"])!r}));
const worker = createEdgeLLMWorker(compiled, {{
  wasmBytes: {mod_rel.size_bytes},
  simd128: true,
  relaxedSimd: true,
  simdOpcodeCount: {mod_rel.simd_opcode_count},
  relaxedDotCount: {bd_rel.get("i16x8.relaxed_dot_i8x16_i7x16_s", 0)},
  relaxedMaddCount: {bd_rel.get("f32x4.relaxed_madd", 0)},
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
    assert res["h"]["relaxedSimd"] is True
    assert res["h"]["relaxedDotCount"] >= 48
    assert res["h"]["relaxedMaddCount"] >= 12
    assert res["f"]["nextToken"] == int(np.argmax(ref_logits))


@pytest.mark.skipif(
    not (HAS_TOOLCHAIN and HAS_NODE),
    reason="Requires wasm32 toolchain and Node.js",
)
def test_bench_wasm_llm_graceful_without_npm_deps(tmp_path: Path) -> None:
    """Runs without the npm competitors, each module with its own kind of vectors."""
    from examples import bench_wasm_llm as bench

    out_json = tmp_path / "showdown.json"
    res = bench.run_showdown(deps_dir=tmp_path / "no_deps", quick=True)
    out_json.write_text(json.dumps(res))
    assert res["loopty_gen3_relaxed_wasm_bytes"] < 15_000
    assert res["loopty_gen3_relaxed_dot_opcodes"] >= 48
    assert res["loopty_gen3_relaxed_madd_opcodes"] >= 12
    assert res["loopty_gen2_wasm_bytes"] < 15_000
    assert res["loopty_gen2_dot_i16x8_opcodes"] >= 32
    smol_rows = res["benchmarks"]["SmolLM2-135M (Q4_0)"]
    by_engine = {r["engine"]: r for r in smol_rows}
    assert all(row["tok_per_sec"] > 0 for row in smol_rows)  # printed, not judged

    # What makes one faster than the next is in the modules, on any machine: products
    # of 16 bytes at once and fused additions, then of 8 int16, then no vectors.
    kinds = ("relaxed_dot_opcodes", "relaxed_madd_opcodes", "dot_i16x8_opcodes")
    relaxed, portable, second, scalar = (
        [by_engine[f"Loopty {name}"][kind] > 0 for kind in kinds]
        for name in (
            "Gen-3 Relaxed-SIMD (packed+fused)",
            "Gen-3 Portable SIMD128 (packed+fused)",
            "Gen-2 SIMD128 (i32x4.dot_i16x8_s)",
            "Scalar Wasm (simd128=False)",
        )
    )
    assert relaxed[:2] == [True, True]
    assert portable == second == [False, False, True]
    assert scalar == [False, False, False]
    assert by_engine["Loopty Scalar Wasm (simd128=False)"]["simd_opcodes"] == 0
    assert "Pure JS (TypedArray)" in by_engine


@pytest.mark.skipif(
    not (HAS_TOOLCHAIN and HAS_NODE),
    reason="Requires wasm32 toolchain and Node.js",
)
def test_wasm_gen45_relaxed_dot_i32_entry_glue_and_prefill(tmp_path: Path) -> None:
    """Gen-4/5: 0x113 relaxed_dot_add, entry_glue, fused RMSNorm+Quant, B=4 prefill."""
    from examples import wasm_edge_llm as llm

    from loopty.backends.wasm import compile_wasm, emit_wasm_c, inspect_wasm_binary

    # 1. Verify relaxed_dot_mode="i32x4" emits 0x113 for 32-element Q4 blocks
    mod_i32 = compile_wasm(
        llm.q4_q8_gemv_packed_r4_schedule,
        simd128=True,
        relaxed_simd=True,
        relaxed_dot_mode="i32x4",
        fast_math=True,
    )
    bd_i32 = mod_i32.simd_opcode_breakdown
    assert bd_i32.get("i32x4.relaxed_dot_i8x16_i7x16_add_s", 0) >= 8
    assert bd_i32.get("f32x4.relaxed_madd", 0) >= 1

    # 2. Verify Gen-4 (B=32, 0x112 + dot16 + entry_glue) and Gen-5 (B=64, 0x113)
    mod4 = llm.compile_edge_llm_wasm(
        mode="gen4", simd128=True, relaxed_simd=True, fast_math=True
    )
    mod5 = llm.compile_edge_llm_wasm(
        mode="gen5", simd128=True, relaxed_simd=True, fast_math=True
    )
    assert mod4.size_bytes < (40_000 if mod4.toolchain == "zig" else 50_000)
    assert mod5.size_bytes < (28_000 if mod5.toolchain == "zig" else 32_000)
    info4 = inspect_wasm_binary(mod4.wasm_bytes)
    info5 = inspect_wasm_binary(mod5.wasm_bytes)
    for fn in ("decode_token_q4", "decode_token_q8", "prefill_b4_q4", "prefill_b4_q8"):
        assert fn in info4["exports"]
    for fn in ("decode_token_q4_g64", "prefill_b4_q4_g64"):
        assert fn in info5["exports"]
    assert mod4.simd_opcode_breakdown.get("i16x8.relaxed_dot_i8x16_i7x16_s", 0) >= 64
    assert mod4.simd_opcode_breakdown.get("i32x4.dot_i16x8_s", 0) >= 128
    assert (
        mod5.simd_opcode_breakdown.get("i32x4.relaxed_dot_i8x16_i7x16_add_s", 0) >= 64
    )

    # Check emit_wasm_c with custom entry_glue (zero compiler required)
    glue_fn = (
        '__attribute__((export_name("custom_entry"))) void custom_entry(void) {}'
    )
    glue_c = emit_wasm_c(llm.residual_add_schedule, entry_glue=glue_fn)
    assert 'export_name("custom_entry")' in glue_c

    # 3. Numerical parity for fused rmsnorm_quantize_q8, res_rmsnorm_quantize_q8,
    #    q4_q8_gemm_b4 (Batch-4 Prefill), q8_q8_gemm_b4, and q4_q8_gemv_g64_r4
    rng = np.random.default_rng(23)
    nb, dim = 4, 128
    x = rng.standard_normal(dim).astype(np.float32)
    delta = rng.standard_normal(dim).astype(np.float32) * 0.25
    w_rms = (1.0 + 0.05 * rng.standard_normal(dim)).astype(np.float32)
    eps = np.float32(1e-5)
    inv_n = np.float32(1.0 / dim)

    rq = mod4.run(
        "rmsnorm_quantize_q8",
        x=x.reshape(nb, 32),
        weight=w_rms.reshape(nb, 32),
        inv_n=inv_n,
        eps=eps,
    )
    ref_xn = llm._np_rmsnorm(x, w_rms, float(eps))
    ref_xq, ref_xs = llm.quantize_vec_q8_0(ref_xn)
    np.testing.assert_allclose(rq["x_scale"], ref_xs, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(rq["x_q"], ref_xq)
    np.testing.assert_array_equal(rq["x_sum"], ref_xq.astype(np.int32).sum(axis=-1))

    rrq = mod4.run(
        "res_rmsnorm_quantize_q8",
        x=x.reshape(nb, 32),
        delta=delta.reshape(nb, 32),
        weight=w_rms.reshape(nb, 32),
        inv_n=inv_n,
        eps=eps,
    )
    ref_xout = (x + delta).astype(np.float32)
    ref_xn2 = llm._np_rmsnorm(ref_xout, w_rms, float(eps))
    ref_xq2, ref_xs2 = llm.quantize_vec_q8_0(ref_xn2)
    np.testing.assert_allclose(rrq["x_out"].reshape(-1), ref_xout, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(rrq["x_scale"], ref_xs2, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(rrq["x_q"], ref_xq2)

    # Batch-4 Q4_0 and Q8_0 Prefill GEMM parity vs NumPy
    m_rows = 32
    w_fp = rng.standard_normal((m_rows, dim)).astype(np.float32) * 0.2
    x4 = rng.standard_normal((4, dim)).astype(np.float32)
    xq4_list, xs4_list, xsum4_list = [], [], []
    for p in range(4):
        qp, sp = llm.quantize_vec_q8_0(x4[p])
        xq4_list.append(qp)
        xs4_list.append(sp)
        xsum4_list.append(qp.astype(np.int32).sum(axis=-1))
    xq_b4 = np.ascontiguousarray(np.stack(xq4_list, axis=1))
    xs_b4 = np.ascontiguousarray(np.stack(xs4_list, axis=1))
    xsum_b4 = np.ascontiguousarray(np.stack(xsum4_list, axis=1))

    wq4, ws4 = llm.quantize_q4_0(w_fp)
    wq4_r4 = np.ascontiguousarray(
        wq4.reshape(m_rows // 4, 4, nb, 16).transpose(0, 2, 1, 3)
    )
    ws4_r4 = np.ascontiguousarray(ws4.reshape(m_rows // 4, 4, nb).transpose(0, 2, 1))
    out_b4_q4 = mod4.run(
        "q4_q8_gemm_b4",
        w_q4=wq4_r4,
        w_scale=ws4_r4,
        x_q=xq_b4,
        x_scale=xs_b4,
        x_sum=xsum_b4,
    )["out"].reshape(4, m_rows)
    for p in range(4):
        ref_p = llm._np_qgemv(
            {"w_q": wq4, "w_scale": ws4}, x4[p], "q4", quantize_act=True
        )
        np.testing.assert_allclose(out_b4_q4[p], ref_p, rtol=1e-4, atol=1e-4)

    # Also verify relaxed_dot_mode="i32x4" (0x113) exact parity on 32-element blocks
    out_i32 = mod_i32.run(
        "q4_q8_gemv_packed_r4",
        w_q4=wq4_r4,
        w_scale=ws4_r4,
        x_q=xq4_list[0],
        x_scale=xs4_list[0],
        x_sum=xsum4_list[0],
    )["out"].reshape(m_rows)
    np.testing.assert_allclose(out_i32, out_b4_q4[0], rtol=1e-5, atol=1e-5)

    # Batch-4 Q8_0 Prefill GEMM parity vs NumPy
    wq8, ws8 = llm.quantize_q8_0(w_fp)
    wq8_r4 = np.ascontiguousarray(
        wq8.reshape(m_rows // 4, 4, nb, 32).transpose(0, 2, 1, 3)
    )
    ws8_r4 = np.ascontiguousarray(ws8.reshape(m_rows // 4, 4, nb).transpose(0, 2, 1))
    out_b4_q8 = mod4.run(
        "q8_q8_gemm_b4",
        w_q=wq8_r4,
        w_scale=ws8_r4,
        x_q=xq_b4,
        x_scale=xs_b4,
    )["out"].reshape(4, m_rows)
    for p in range(4):
        ref_p = llm._np_qgemv(
            {"w_q": wq8, "w_scale": ws8}, x4[p], "q8", quantize_act=True
        )
        np.testing.assert_allclose(out_b4_q8[p], ref_p, rtol=1e-4, atol=1e-4)

    # Gen-5 Group-64 (0x113) parity vs NumPy
    nb64 = dim // 64
    w_blks = w_fp.reshape(m_rows, nb64, 64)
    w_sc64 = np.maximum(
        np.max(np.abs(w_blks), axis=-1) / np.float32(7.0), np.float32(1e-30)
    ).astype(np.float32)
    q_s64 = np.clip(np.round(w_blks / w_sc64[:, :, None]), -8, 7).astype(np.int32)
    q_u64 = (q_s64 + 8).astype(np.uint8)
    wq64 = np.ascontiguousarray(q_u64[:, :, :32] | (q_u64[:, :, 32:] << np.uint8(4)))
    wq64_r4 = np.ascontiguousarray(
        wq64.reshape(m_rows // 4, 4, nb64, 32).transpose(0, 2, 1, 3)
    )
    ws64_r4 = np.ascontiguousarray(
        w_sc64.reshape(m_rows // 4, 4, nb64).transpose(0, 2, 1)
    )
    x_blks64 = x.reshape(nb64, 64)
    xs64 = np.maximum(
        np.max(np.abs(x_blks64), axis=-1) / np.float32(127.0), np.float32(1e-30)
    ).astype(np.float32)
    xq64 = np.rint(x_blks64 / xs64[:, None]).astype(np.int8)
    xsum64 = xq64.astype(np.int32).sum(axis=-1)
    out_g64 = mod5.run(
        "q4_q8_gemv_g64_r4",
        w_q4=wq64_r4,
        w_scale=ws64_r4,
        x_q=xq64,
        x_scale=xs64,
        x_sum=xsum64,
    )["out"].reshape(m_rows)
    dots64 = np.sum(q_s64 * xq64[None, :, :].astype(np.int32), axis=-1)
    ref_g64 = np.sum(w_sc64 * xs64[None, :] * dots64, axis=-1).astype(np.float32)
    np.testing.assert_allclose(out_g64, ref_g64, rtol=1e-4, atol=1e-4)


def test_wasm_dot_idioms_handle_mid_expression_lane_var_and_unsimplified_products():
    """Dot/4-row fusion handles loopy-main index ordering and products (#849)."""
    from loopty.backends.wasm.simd128 import _index_offset, _lower_dot_idioms_core

    # loopy main emits ``128 * b + j + 32`` (with ``+ j`` before the trailing offset)
    # and unsimplified products like ``4 * m4 * 2`` and ``16 * 3``.
    assert _index_offset("4 * m4 * 2 + 4 * t", "4 * m4 * 2 + 4 * t + 3") == 3
    assert _index_offset("64 * nb * t + 64 * b", "64 * nb * t + 64 * b + 16 * 3") == 48

    snippet = (
        "    acc_j = 0;\n"
        "    for (int32_t j = 0; j <= 31; ++j)\n"
        "      acc_j = acc_j + (0 + w_q[128 * nb * t + 128 * b + j + 32]) * "
        "(0 + x_q[128 * b + j + 32]);\n"
        "    acc_k = 0;\n"
        "    for (int32_t k = 0; k <= 15; ++k)\n"
        "      acc_k = acc_k + ((0 + (uint8_t) (w_q4[64 * nb * t + 64 * b + k + 16]"
        " & 15)) * (0 + x_q[128 * b + k + 32]) + (0 + loopty_rshift_uint8("
        "w_q4[64 * nb * t + 64 * b + k + 16], 4)) * "
        "(0 + x_q[128 * b + k + 48]));\n"
    )
    lowered = _lower_dot_idioms_core(snippet)
    assert "loopty_wasm_dot_i8_32(" in lowered
    assert "loopty_wasm_dot_u4_i8_32(" in lowered
    assert "for (int32_t j" not in lowered
    assert "for (int32_t k" not in lowered
