# ruff: noqa: F821
"""Tests for loopty.math.cast, W7A8 k_tile=16 Wasm lowering, and Wasm SIMD epilogues."""

from __future__ import annotations

import shutil

import numpy as np
import pytest
from lanky.ledger import Status

from loopty import (
    Arr,
    Fin,
    IslOracle,
    Schedule,
    Where,
    dims,
    facts_for,
    fuse_kernels,
    kernel,
    reduce_max,
    reduce_sum,
)
from loopty.backends.executor import LoopyExecutor, emit_code
from loopty.backends.wasm import (
    compile_wasm_module,
    detect_wasm_toolchain,
    emit_wasm_c,
    inspect_wasm_binary,
    postprocess_wasm_c,
)
from loopty.ir.trace import TraceError
from loopty.math import cast, fmax, fmin, rint, tanh
from loopty.schedule.quantize import (
    BlockQuant,
    QuantizedSchedule,
    pack_w7a8_r4k16,
    unpack_w7a8_r4k16,
)
from loopty.verify.tcb_gate import UnsupportedTemplateLowering

HAS_TOOLCHAIN = detect_wasm_toolchain() is not None
HAS_NODE = shutil.which("node") is not None


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf)))


def _ref_quant_row_i8(
    x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    amax = np.max(np.abs(x), axis=-1)
    sc = np.maximum(amax / np.float32(127.0), np.float32(1e-30)).astype(np.float32)
    inv = (np.float32(1.0) / sc).astype(np.float32)
    xq = np.rint(
        np.clip(x * inv[:, None], np.float32(-127.0), np.float32(127.0))
    ).astype(np.int8)
    xsum = xq.astype(np.int32).sum(axis=-1, dtype=np.int32)
    return xq, sc, xsum


def _ref_gelu(x: np.ndarray) -> np.ndarray:
    inner = np.float32(0.7978845608) * (x + np.float32(0.044715) * x * x * x)
    return (np.float32(0.5) * x * (np.float32(1.0) + np.tanh(inner))).astype(
        np.float32
    )


def _discharge_all(term) -> list:
    oracle = IslOracle()
    out = []
    for fact in facts_for(term):
        if fact.status is Status.ASSUMED and oracle.can_establish(fact):
            fact = oracle.establish(fact)
        out.append(fact)
    return out


# {{{ 1. First-class loopty.math.cast(expr, dtype)


def test_cast_native_python_all_dtypes_and_errors() -> None:
    assert cast(np.float32(-127.0), np.int8) == np.int8(-127)
    assert type(cast(np.float32(-127.0), np.int8)) is np.int8
    assert cast(np.float32(3.7), np.int32) == np.int32(3)
    assert cast(np.int32(200), np.uint8) == np.uint8(200)
    assert cast(np.uint8(200), np.int32) == np.int32(200)
    assert cast(np.int8(-5), np.int32) == np.int32(-5)
    assert cast(np.int8(-5), np.float32) == np.float32(-5.0)
    assert cast(np.float32(1.5), np.float64) == np.float64(1.5)
    assert cast(np.float64(1.25), "float32") == np.float32(1.25)
    assert cast(7, int) == np.int64(7)
    assert cast(7, float) == np.float64(7.0)
    assert cast(0, bool) == np.bool_(False)
    assert cast(200, np.int8) == np.int8(-56)

    with pytest.raises(TypeError, match="takes one value"):
        cast(np.array([1.0, 2.0], dtype=np.float32), np.int8)
    with pytest.raises(TypeError, match="complex"):
        cast(1.0 + 2.0j, np.float32)
    with pytest.raises(TypeError, match="does not support target dtype"):
        cast(1.0, np.float16)


def test_cast_trace_refuses_complex_to_real() -> None:
    (n,) = dims("n")

    @kernel
    def _bad_complex_cast(
        z: Arr[Fin[n], np.complex64],
        out: Arr[Fin[n], np.float32],
    ):
        for i in out.dom:
            out[i] = cast(z[i], np.float32)

    with pytest.raises(TraceError, match="cannot cast complex operand"):
        _ = _bad_complex_cast.term


def test_cast_ir_codegen_c_and_live_v8_wasm() -> None:
    (n,) = dims("n")

    @kernel
    def cast_showcase(
        a_i8: Arr[Fin[n], np.int8],
        b_u8: Arr[Fin[n], np.uint8],
        c_f32: Arr[Fin[n], np.float32],
        d_f64: Arr[Fin[n], np.float64],
        out_i8: Arr[Fin[n], np.int8],
        out_u8: Arr[Fin[n], np.uint8],
        out_i32: Arr[Fin[n], np.int32],
        out_f32: Arr[Fin[n], np.float32],
        out_f64: Arr[Fin[n], np.float64],
        out_dot: Arr[Fin[1], np.int32],
    ):
        for i in out_i32.dom:
            out_i8[i] = cast(rint(c_f32[i]), np.int8)
            out_u8[i] = cast(cast(a_i8[i], np.int32) + np.int32(128), np.uint8)
            out_i32[i] = (
                cast(a_i8[i], np.int32)
                + cast(b_u8[i], np.int32)
                + cast(i, np.int32)
            )
            out_f32[i] = cast(d_f64[i], np.float32) + cast(a_i8[i], np.float32)
            out_f64[i] = cast(c_f32[i], np.float64) + cast(b_u8[i], np.float64)
        out_dot[0] = reduce_sum(
            cast(a_i8[j], np.int32) * cast(b_u8[j], np.int32) for j in a_i8.dom
        )

    facts = _discharge_all(cast_showcase.term)
    refuted = [f for f in facts if f.status is Status.REFUTED]
    assert not refuted, [str(f) for f in refuted]

    c_src = emit_code(cast_showcase)
    assert "(int8_t)" in c_src
    assert "(uint8_t)" in c_src
    assert "(int32_t)" in c_src
    assert "(float)" in c_src
    assert "(double)" in c_src

    rng = np.random.default_rng(42)
    n_val = 23
    a_i8 = rng.integers(-100, 100, size=n_val, dtype=np.int8)
    b_u8 = rng.integers(0, 200, size=n_val, dtype=np.uint8)
    c_f32 = rng.uniform(-100.0, 100.0, size=n_val).astype(np.float32)
    d_f64 = rng.uniform(-50.0, 50.0, size=n_val).astype(np.float64)

    def _zeros():
        return {
            "out_i8": np.zeros(n_val, dtype=np.int8),
            "out_u8": np.zeros(n_val, dtype=np.uint8),
            "out_i32": np.zeros(n_val, dtype=np.int32),
            "out_f32": np.zeros(n_val, dtype=np.float32),
            "out_f64": np.zeros(n_val, dtype=np.float64),
            "out_dot": np.zeros(1, dtype=np.int32),
        }

    # Native Python execution
    py_out = _zeros()
    cast_showcase(a_i8, b_u8, c_f32, d_f64, **py_out)

    # Compiled C execution
    c_out = _zeros()
    LoopyExecutor(target="c").run(
        cast_showcase, a_i8=a_i8, b_u8=b_u8, c_f32=c_f32, d_f64=d_f64, **c_out
    )

    for key in py_out:
        np.testing.assert_array_equal(c_out[key], py_out[key])

    # Check against direct NumPy reference
    np.testing.assert_array_equal(py_out["out_i8"], np.rint(c_f32).astype(np.int8))
    np.testing.assert_array_equal(
        py_out["out_u8"], (a_i8.astype(np.int32) + 128).astype(np.uint8)
    )
    np.testing.assert_array_equal(
        py_out["out_i32"],
        a_i8.astype(np.int32)
        + b_u8.astype(np.int32)
        + np.arange(n_val, dtype=np.int32),
    )
    np.testing.assert_array_equal(
        py_out["out_dot"],
        np.array(
            [(a_i8.astype(np.int32) * b_u8.astype(np.int32)).sum()], dtype=np.int32
        ),
    )

    # Live Node V8 WebAssembly execution
    if HAS_TOOLCHAIN and HAS_NODE:
        mod = compile_wasm_module(
            cast_showcase, entry_glue="", simd128=True, relaxed_simd=True
        )
        got = mod.run(
            "cast_showcase",
            runtime="node",
            a_i8=a_i8,
            b_u8=b_u8,
            c_f32=c_f32,
            d_f64=d_f64,
        )
        for key in py_out:
            np.testing.assert_array_equal(got[key], py_out[key])


# }}}


# {{{ 2. End-to-end Schedule(linear, target="wasm").quantize("w", "W7A8", k_tile=16)


def test_quantize_w7a8_k16_refuses_masked_where_linear() -> None:
    nt, k, m = dims("nt k m")

    @kernel
    def masked_linear(
        x: Arr[Fin[nt], Fin[k], np.float32],
        w: Arr[Fin[m], Fin[k], np.float32],
        out: Arr[Where[p : Fin[nt], o : Fin[m], p <= o], np.float32],
    ):
        for p, o in out.dom:
            out[p, o] = reduce_sum(x[p, j] * w[o, j] for j in x.dom[p])

    with pytest.raises(UnsupportedTemplateLowering, match="quantize:W7A8"):
        Schedule(masked_linear, target="wasm").quantize("w", "W7A8", k_tile=16)


def test_quantize_w7a8_k16_ir_facts_codegen_and_c_parity() -> None:
    nt, k, m = dims("nt k m")

    @kernel
    def linear_bias(
        x: Arr[Fin[nt], Fin[k], np.float32],
        w: Arr[Fin[m], Fin[k], np.float32],
        b: Arr[Fin[m], np.float32],
        out: Arr[Fin[nt], Fin[m], np.float32],
    ):
        for p, o in out.dom:
            out[p, o] = b[o] + reduce_sum(x[p, j] * w[o, j] for j in x.dom[p])

    @kernel
    def linear_nobias(
        x: Arr[Fin[nt], Fin[k], np.float32],
        w: Arr[Fin[m], Fin[k], np.float32],
        out: Arr[Fin[nt], Fin[m], np.float32],
    ):
        for p, o in out.dom:
            out[p, o] = reduce_sum(x[p, j] * w[o, j] for j in x.dom[p])

    @kernel
    def linear_gemv(
        x: Arr[Fin[k], np.float32],
        w: Arr[Fin[m], Fin[k], np.float32],
        b: Arr[Fin[m], np.float32],
        out: Arr[Fin[m], np.float32],
    ):
        for o in out.dom:
            out[o] = b[o] + reduce_sum(x[j] * w[o, j] for j in x.dom)

    q_bias = Schedule(linear_bias, target="wasm").quantize("w", "W7A8", k_tile=16)
    assert isinstance(q_bias, QuantizedSchedule)
    assert q_bias.scheme == BlockQuant.W7A8
    assert q_bias.k_tile == 16
    assert "cast(w_u7[" in q_bias.source
    assert "cast(x_q[" in q_bias.source
    assert q_bias.equivalence_fact is not None
    assert q_bias.equivalence_fact.status is Status.DECIDED
    assert q_bias.equivalence_fact.kind == "quant-equivalence"
    assert all(f.status is not Status.REFUTED for f in q_bias.facts())

    c_rel = q_bias.emit_code(simd128=True, relaxed_simd=True)
    assert "loopty_wasm_w7a8_gemm_4x2_r4k16(" in c_rel
    assert "wasm_i32x4_relaxed_dot_i8x16_i7x16_add" in c_rel
    assert "wasm_f32x4_relaxed_madd" in c_rel

    c_port = q_bias.emit_code(simd128=True, relaxed_simd=False)
    assert "loopty_wasm_w7a8_gemm_4x2_r4k16(" in c_port
    assert "wasm_i32x4_dot_i16x8" in c_port
    assert "wasm_i32x4_relaxed_dot_" not in c_port

    q_nobias = Schedule(linear_nobias, target="wasm").quantize("w", "W7A8", k_tile=16)
    c_nb = q_nobias.emit_code(simd128=True, relaxed_simd=True)
    assert "loopty_wasm_w7a8_gemm_4x2_r4k16(" in c_nb
    assert "(float const *)0" in c_nb

    q_gemv = Schedule(linear_gemv, target="wasm").quantize("w", "W7A8", k_tile=16)
    c_gv = q_gemv.emit_code(simd128=True, relaxed_simd=True)
    assert "loopty_wasm_w7a8_gemm_4x2_r4k16(" in c_gv

    rng = np.random.default_rng(707)
    w_fp32 = rng.standard_normal((24, 64)).astype(np.float32) * 0.4
    b_fp32 = rng.standard_normal(24).astype(np.float32) * 0.1
    x_fp32 = rng.standard_normal((5, 64)).astype(np.float32)

    packed = q_bias.pack_weights(w_fp32)
    w_u7_ref, w_sc_ref = pack_w7a8_r4k16(w_fp32)
    np.testing.assert_array_equal(packed.w_q, w_u7_ref)
    np.testing.assert_array_equal(packed.w_scale, w_sc_ref)

    y_py = q_bias.run(packed, x_fp32, bias=b_fp32, executor="native")
    y_c = q_bias.run(packed, x_fp32, bias=b_fp32, executor="c")
    np.testing.assert_array_equal(y_c, y_py)
    assert _cosine(y_c, x_fp32 @ w_fp32.T + b_fp32[None, :]) > 0.998

    # 1D GEMV parity
    gv_py = q_gemv.run(packed, x_fp32[0], bias=b_fp32, executor="native")
    gv_c = q_gemv.run(packed, x_fp32[0], bias=b_fp32, executor="c")
    np.testing.assert_array_equal(gv_c, gv_py)
    assert _cosine(gv_c, x_fp32[0] @ w_fp32.T + b_fp32) > 0.998


@pytest.mark.skipif(
    not (HAS_TOOLCHAIN and HAS_NODE),
    reason="Requires wasm32 C toolchain and Node.js",
)
@pytest.mark.parametrize("relaxed_simd", [True, False])
def test_quantize_w7a8_k16_end_to_end_live_v8_and_0x113_opcodes(
    relaxed_simd: bool,
) -> None:
    nt, k, m = dims("nt k m")

    @kernel
    def linear(
        x: Arr[Fin[nt], Fin[k], np.float32],
        w: Arr[Fin[m], Fin[k], np.float32],
        b: Arr[Fin[m], np.float32],
        out: Arr[Fin[nt], Fin[m], np.float32],
    ):
        for p, o in out.dom:
            out[p, o] = b[o] + reduce_sum(x[p, j] * w[o, j] for j in x.dom[p])

    @kernel
    def linear_plain(
        x: Arr[Fin[nt], Fin[k], np.float32],
        w: Arr[Fin[m], Fin[k], np.float32],
        out: Arr[Fin[nt], Fin[m], np.float32],
    ):
        for p, o in out.dom:
            out[p, o] = reduce_sum(x[p, j] * w[o, j] for j in x.dom[p])

    sched_b = Schedule(linear, target="wasm").quantize("w", "W7A8", k_tile=16)
    sched_nb = Schedule(linear_plain, target="wasm").quantize("w", "W7A8", k_tile=16)

    mod = compile_wasm_module(
        {"linear_w7a8": sched_b, "linear_plain_w7a8": sched_nb},
        entry_glue="",
        simd128=True,
        relaxed_simd=relaxed_simd,
        fast_math=True,
    )
    info = inspect_wasm_binary(mod.wasm_bytes)
    bd = info["simd_opcode_breakdown"]
    if relaxed_simd:
        assert bd.get("i32x4.relaxed_dot_i8x16_i7x16_add_s", 0) >= 8
        assert bd.get("f32x4.relaxed_madd", 0) >= 2
    else:
        assert bd.get("i32x4.dot_i16x8_s", 0) >= 8
        assert bd.get("i32x4.relaxed_dot_i8x16_i7x16_add_s", 0) == 0

    rng = np.random.default_rng(1337)
    m_val, k_val = 32, 64
    w_fp32 = rng.standard_normal((m_val, k_val)).astype(np.float32) * 0.4
    b_fp32 = rng.standard_normal(m_val).astype(np.float32) * 0.1
    packed = sched_b.pack_weights(w_fp32)
    w_deq = unpack_w7a8_r4k16(packed.w_q, packed.w_scale)
    b_tiled = b_fp32.reshape(m_val // 4, 4)

    for nt_val in (1, 5, 8):
        x_fp32 = rng.standard_normal((nt_val, k_val)).astype(np.float32)
        qact = sched_b.quantize_activations(x_fp32)
        x_deq = (
            qact.x_q.reshape(nt_val, k_val).astype(np.float32) * qact.x_scale[:, None]
        )

        got_b = mod.run(
            "linear_w7a8",
            runtime="node",
            w_u7=packed.w_q,
            w_scale=packed.w_scale,
            b=b_tiled,
            x_q=qact.x_q,
            x_scale=qact.x_scale,
            x_sum=qact.sum_x_i32,
        )["out"]
        ref_b = (x_deq @ w_deq.T + b_fp32[None, :]).reshape(nt_val, m_val // 4, 4)
        np.testing.assert_allclose(got_b, ref_b, rtol=1e-5, atol=1e-5)
        assert _cosine(got_b, x_fp32 @ w_fp32.T + b_fp32[None, :]) > 0.998

        got_nb = mod.run(
            "linear_plain_w7a8",
            runtime="node",
            w_u7=packed.w_q,
            w_scale=packed.w_scale,
            x_q=qact.x_q,
            x_scale=qact.x_scale,
            x_sum=qact.sum_x_i32,
        )["out"]
        ref_nb = (x_deq @ w_deq.T).reshape(nt_val, m_val // 4, 4)
        np.testing.assert_allclose(got_nb, ref_nb, rtol=1e-5, atol=1e-5)


# }}}


# {{{ 3. General IR-driven Wasm SIMD epilogue & fast_math Padé-tanh vectorization


@pytest.mark.skipif(
    not (HAS_TOOLCHAIN and HAS_NODE),
    reason="Requires wasm32 C toolchain and Node.js",
)
def test_fused_gelu_quant_row_live_v8_pade_and_narrowing() -> None:
    (nt,) = dims("nt")

    @kernel
    def gelu_stage(
        x: Arr[Fin[nt], Fin[64], np.float32],
        y: Arr[Fin[nt], Fin[64], np.float32],
    ):
        for p, j in y.dom:
            v = x[p, j]
            y[p, j] = (
                np.float32(0.5)
                * v
                * (
                    np.float32(1.0)
                    + tanh(
                        np.float32(0.7978845608)
                        * (v + np.float32(0.044715) * v * v * v)
                    )
                )
            )

    @kernel
    def quant_stage(
        y: Arr[Fin[nt], Fin[64], np.float32],
        xq: Arr[Fin[nt], Fin[64], np.int8],
        xs: Arr[Fin[nt], np.float32],
        xsum: Arr[Fin[nt], np.int32],
    ):
        inv_s: Arr[Fin[nt], np.float32]
        for p in xs.dom:
            amax = reduce_max(fmax(y[p, j1], -y[p, j1]) for j1 in y.dom[p])
            xs[p] = fmax(amax / np.float32(127.0), np.float32(1e-30))
            inv_s[p] = np.float32(1.0) / xs[p]
            for j2 in y.dom[p]:
                xq[p, j2] = cast(
                    rint(
                        fmin(
                            fmax(y[p, j2] * inv_s[p], np.float32(-127.0)),
                            np.float32(127.0),
                        )
                    ),
                    np.int8,
                )
            xsum[p] = reduce_sum(cast(xq[p, j3], np.int32) for j3 in y.dom[p])

    fused = fuse_kernels(gelu_stage, quant_stage, buffer="y")
    c_src = emit_wasm_c(fused, simd128=True, relaxed_simd=True, fast_math=True)
    assert "loopty_wasm_gelu_quant_row_fast(" in c_src
    assert "loopty_wasm_pade_tanh_f32x4(" in c_src
    assert "tanhf(" not in c_src

    mod = compile_wasm_module(
        fused, entry_glue="", simd128=True, relaxed_simd=True, fast_math=True
    )
    bd = inspect_wasm_binary(mod.wasm_bytes)["simd_opcode_breakdown"]
    assert bd.get("f32x4.relaxed_madd", 0) > 0
    assert bd.get("f32x4.nearest", 0) > 0
    assert bd.get("i32x4.trunc_sat_f32x4_s", 0) > 0
    assert bd.get("i16x8.narrow_i32x4_s", 0) > 0
    assert bd.get("i8x16.narrow_i16x8_s", 0) > 0

    rng = np.random.default_rng(99)
    x = rng.standard_normal((7, 64)).astype(np.float32) * 2.0
    got = mod.run(fused.kernel.term.name, runtime="node", x=x)
    ref_xq, ref_xs, _ref_xsum = _ref_quant_row_i8(_ref_gelu(x))
    np.testing.assert_allclose(got["xs"], ref_xs, rtol=1e-5, atol=1e-6)
    assert (
        int(np.max(np.abs(got["xq"].astype(np.int32) - ref_xq.astype(np.int32)))) <= 1
    )
    np.testing.assert_array_equal(
        got["xsum"], got["xq"].astype(np.int32).sum(axis=-1, dtype=np.int32)
    )


@pytest.mark.skipif(
    not (HAS_TOOLCHAIN and HAS_NODE),
    reason="Requires wasm32 C toolchain and Node.js",
)
def test_cast_based_quant_row_and_general_pade_tanh_live_v8() -> None:
    nt, d, n = dims("nt d n")

    # Custom row-quantization using first-class cast(...) and fmax(v, -v)
    @kernel
    def custom_cast_quant_row(
        src: Arr[Fin[nt], Fin[d], np.float32],
        q_out: Arr[Fin[nt], Fin[d], np.int8],
        sc_out: Arr[Fin[nt], np.float32],
        sum_out: Arr[Fin[nt], np.int32],
    ):
        row_max: Arr[Fin[nt], np.float32]
        inv_scale: Arr[Fin[nt], np.float32]
        for row in sc_out.dom:
            row_max[row] = np.float32(0.0)
            for col1 in src.dom[row]:
                row_max[row] = fmax(
                    row_max[row], fmax(src[row, col1], -src[row, col1])
                )
            sc_out[row] = fmax(row_max[row] / np.float32(127.0), np.float32(1e-30))
            inv_scale[row] = np.float32(1.0) / sc_out[row]
            for col2 in q_out.dom[row]:
                q_out[row, col2] = cast(
                    rint(
                        fmin(
                            fmax(src[row, col2] * inv_scale[row], np.float32(-127.0)),
                            np.float32(127.0),
                        )
                    ),
                    np.int8,
                )
            sum_out[row] = reduce_sum(
                cast(q_out[row, col3], np.int32) for col3 in q_out.dom[row]
            )

    # Arbitrary expression containing tanh(...) under fast_math=True
    @kernel
    def affine_tanh(
        x: Arr[Fin[n], np.float32],
        out: Arr[Fin[n], np.float32],
    ):
        for idx in out.dom:
            out[idx] = (
                np.float32(1.5)
                * tanh(np.float32(0.8) * x[idx] + np.float32(0.2))
                - np.float32(0.1)
            )

    c_qr = emit_wasm_c(custom_cast_quant_row, simd128=True, relaxed_simd=True)
    assert "loopty_wasm_quant_row_i8(" in c_qr

    c_th = emit_wasm_c(affine_tanh, simd128=True, relaxed_simd=True, fast_math=True)
    assert "loopty_wasm_pade_tanh_scalar(" in c_th
    assert "tanhf(" not in c_th

    mod = compile_wasm_module(
        {"qrow": custom_cast_quant_row, "affine_tanh": affine_tanh},
        entry_glue="",
        simd128=True,
        relaxed_simd=True,
        fast_math=True,
    )
    bd = inspect_wasm_binary(mod.wasm_bytes)["simd_opcode_breakdown"]
    assert bd.get("i8x16.narrow_i16x8_s", 0) > 0
    assert bd.get("f32x4.relaxed_madd", 0) > 0
    assert bd.get("f32x4.div", 0) > 0

    rng = np.random.default_rng(2027)
    x_row = rng.standard_normal((5, 50)).astype(np.float32) * 3.0
    got_q = mod.run("qrow", runtime="node", src=x_row)
    xq_ref, xs_ref, xsum_ref = _ref_quant_row_i8(x_row)
    np.testing.assert_allclose(got_q["sc_out"], xs_ref, rtol=1e-6, atol=1e-7)
    np.testing.assert_array_equal(got_q["q_out"], xq_ref)
    np.testing.assert_array_equal(got_q["sum_out"], xsum_ref)

    x_vec = rng.uniform(-6.0, 6.0, size=67).astype(np.float32)
    got_th = mod.run("affine_tanh", runtime="node", x=x_vec)["out"]
    ref_th = (
        np.float32(1.5) * np.tanh(np.float32(0.8) * x_vec + np.float32(0.2))
        - np.float32(0.1)
    ).astype(np.float32)
    np.testing.assert_allclose(got_th, ref_th, rtol=1e-5, atol=1e-5)

    # TCB gate still refuses masked Where affine_tanh
    @kernel
    def masked_affine_tanh(
        x: Arr[Where[i : Fin[n], i % 2 == 0], np.float32],
        out: Arr[Fin[n], np.float32],
    ):
        for i in x.dom:
            out[i] = np.float32(1.5) * tanh(np.float32(0.8) * x[i])

    synthetic_c = (
        "void masked_affine_tanh(int32_t const n, float const *x, float *out)\n"
        "{\n"
        "  for (int64_t i = 0; i <= -1 + n; ++i)\n"
        "    out[i] = 1.5f * tanhf(0.8f * x[i]);\n"
        "}\n"
    )
    with pytest.raises(UnsupportedTemplateLowering, match="wasm_simd_pade_tanh"):
        postprocess_wasm_c(
            synthetic_c,
            term=masked_affine_tanh.term,
            simd128=True,
            relaxed_simd=True,
            fast_math=True,
        )


# }}}
