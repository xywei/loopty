# ruff: noqa: F821
"""Tests for zero-glue Wasm Relaxed-SIMD W7A8, fused epilogues, MHA & top-K pruning."""

from __future__ import annotations

import inspect
import shutil
import subprocess
import sys
import warnings

import numpy as np
import pytest
from lanky.ledger import Status

from loopty import (
    Arr,
    Fin,
    Schedule,
    Where,
    decided_facts,
    dims,
    kernel,
    reduce_sum,
)
from loopty.backends.wasm import (
    compile_wasm,
    compile_wasm_module,
    detect_wasm_toolchain,
    emit_wasm_c,
    inspect_wasm_binary,
    postprocess_wasm_c,
)
from loopty.math import abs as l_abs
from loopty.math import fmax, fmin, rint, tanh
from loopty.pipeline.blocks import (
    compact_rows_by_mask,
    embedding_lookup_i8_layernorm_quant,
    gelu_quant_row,
    layernorm_quant_block,
    layernorm_quant_row,
    mha_with_importance,
    pack_w7a8_r4k16,
    quant_row_i8,
    residual_layernorm_quant_row,
    select_top_k_mask,
    top_k_compact_rows,
    unpack_w7a8_r4k16,
    w7a8_gemm,
    w7a8_linear,
    w7a8_linear_block,
)
from loopty.schedule.quantize import BlockQuant
from loopty.verify.tcb_gate import UnsupportedTemplateLowering

HAS_TOOLCHAIN = detect_wasm_toolchain() is not None
HAS_NODE = shutil.which("node") is not None

ALL_ZERO_GLUE_KERNELS = (
    w7a8_gemm,
    w7a8_linear,
    quant_row_i8,
    layernorm_quant_row,
    residual_layernorm_quant_row,
    gelu_quant_row,
    embedding_lookup_i8_layernorm_quant,
    mha_with_importance,
    select_top_k_mask,
    compact_rows_by_mask,
    top_k_compact_rows,
)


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


def _ref_layernorm(
    x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-5
) -> np.ndarray:
    mu = x.mean(axis=-1, keepdims=True)
    var = ((x - mu) ** 2).mean(axis=-1, keepdims=True)
    return ((x - mu) / np.sqrt(var + np.float32(eps))) * w + b


def _ref_gelu(x: np.ndarray) -> np.ndarray:
    inner = np.float32(0.7978845608) * (
        x + np.float32(0.044715) * x * x * x
    )
    return (np.float32(0.5) * x * (np.float32(1.0) + np.tanh(inner))).astype(
        np.float32
    )


def _ref_mha_with_importance(
    qkv: np.ndarray, inv_sqrt_d: float
) -> tuple[np.ndarray, np.ndarray]:
    seq, _three, nh, hd = qkv.shape
    q = qkv[:, 0].transpose(1, 0, 2)  # [nh, seq, hd]
    k = qkv[:, 1].transpose(1, 0, 2)
    v = qkv[:, 2].transpose(1, 0, 2)
    scores = np.einsum("hid,hjd->hij", q, k) * np.float32(inv_sqrt_d)
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    exps = np.exp(scores)
    probs = exps / np.sum(exps, axis=-1, keepdims=True)
    out = np.einsum("hij,hjd->ihd", probs, v).astype(np.float32)
    tok_imp = probs.sum(axis=(0, 1)).astype(np.float32)
    return out, tok_imp


def _ref_top_k_indices(tok_imp: np.ndarray, keep_k: int) -> np.ndarray:
    seq = len(tok_imp)
    keep = np.zeros(seq, dtype=bool)
    keep[0] = True
    for _ in range(1, min(keep_k, seq)):
        best = -1
        best_v = -np.inf
        for i in range(1, seq):
            if not keep[i] and tok_imp[i] > best_v:
                best_v = float(tok_imp[i])
                best = i
        if best >= 0:
            keep[best] = True
    return np.flatnonzero(keep)


# {{{ 1. Lazy import & formal verification (0 REFUTED under IslOracle)


def test_blocks_lazy_import_keeps_heavy_deps_out() -> None:
    """Importing loopty.pipeline.blocks and pack_w7a8_r4k16 does not load
    loopy/islpy/lanky."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, loopty.pipeline.blocks; "
                "from loopty.pipeline.blocks import pack_w7a8_r4k16; "
                "bad = [m for m in ('loopy', 'islpy', 'pyopencl', 'lanky') "
                "if m in sys.modules]; "
                "assert not bad, bad"
            ),
        ],
        check=True,
    )


def test_blocks_zero_deprecation_warnings_and_clean_io_signatures() -> None:
    """Import loopty.pipeline.blocks and build all 11 kernels with 0
    DeprecationWarnings."""
    # Cold-interpreter check: `import loopty.pipeline.blocks` + building & tracing all
    # 11
    # zero-glue kernels under -Werror::DeprecationWarning.
    subprocess.run(
        [
            sys.executable,
            "-Werror::DeprecationWarning",
            "-c",
            (
                "import loopty.pipeline.blocks as b; "
                "knls = b._wasm_zero_glue_kernels(); "
                "assert len(knls) == 11, len(knls); "
                "[k.term for k in knls.values()]"
            ),
        ],
        check=True,
    )

    # In-process check under warnings.simplefilter("error", DeprecationWarning)
    # plus verification that body locals are excluded from public signatures.
    import loopty.pipeline.blocks as blocks

    blocks._wasm_zero_glue_kernels.cache_clear()
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        knls = blocks._wasm_zero_glue_kernels()
        assert len(knls) == 11
        for name, knl in knls.items():
            sig_params = list(inspect.signature(knl).parameters)
            term = knl.term
            assert sig_params == list(dict(term.params)), (name, sig_params)
            for local_name in dict(term.temporaries):
                assert local_name not in sig_params, (name, local_name, sig_params)


@pytest.mark.parametrize(
    "knl", ALL_ZERO_GLUE_KERNELS, ids=lambda k: k.term.name
)
def test_zero_glue_kernel_verifies_zero_refuted(knl) -> None:
    """Every new kernel in loopty.pipeline.blocks discharges with 0 REFUTED."""
    facts = decided_facts(knl.term)
    refuted = [f for f in facts if f.status is Status.REFUTED]
    assert not refuted, [str(f) for f in refuted]
    assert len(facts) >= 1


def test_pack_unpack_w7a8_r4k16_roundtrip_and_shifted_identity() -> None:
    import loopty.schedule.quantize as qmod

    assert pack_w7a8_r4k16 is qmod.pack_w7a8_r4k16
    assert unpack_w7a8_r4k16 is qmod.unpack_w7a8_r4k16

    rng = np.random.default_rng(123)
    w = rng.standard_normal((24, 64)).astype(np.float32)
    w_u7, w_scale = pack_w7a8_r4k16(w)
    assert w_u7.dtype == np.uint8
    assert w_u7.shape == (6, 4, 4, 16)
    assert w_scale.dtype == np.float32
    assert w_scale.shape == (6, 4)
    assert int(w_u7.min()) >= 0
    assert int(w_u7.max()) <= 127

    w_deq = unpack_w7a8_r4k16(w_u7, w_scale)
    assert w_deq.shape == w.shape
    assert float(np.max(np.abs(w - w_deq))) <= float(np.max(w_scale)) * 0.5 + 1e-6

    # Unified quantize.pack_weights(..., "W7A8", k_tile=16) matches bit-for-bit
    pw_k16 = qmod.pack_weights(w, "W7A8", k_tile=16)
    np.testing.assert_array_equal(pw_k16.w_q, w_u7)
    np.testing.assert_array_equal(pw_k16.w_scale, w_scale)
    np.testing.assert_array_equal(pw_k16.dequantize(), w_deq)

    x = rng.standard_normal((5, 64)).astype(np.float32)
    xq, _xs, xsum = _ref_quant_row_i8(x)
    w_u7_2d = w_u7.transpose(0, 2, 1, 3).reshape(24, 64).astype(np.int32)
    w_s7_2d = w_u7_2d - 64
    dot_u7 = xq.astype(np.int32) @ w_u7_2d.T
    dot_s7 = xq.astype(np.int32) @ w_s7_2d.T
    np.testing.assert_array_equal(dot_u7 - 64 * xsum[:, None], dot_s7)

    with pytest.raises(ValueError, match="divisible by 4"):
        pack_w7a8_r4k16(np.zeros((6, 16), dtype=np.float32))
    with pytest.raises(ValueError, match="divisible by 16"):
        pack_w7a8_r4k16(np.zeros((4, 12), dtype=np.float32))


def test_block_builders_w7a8_and_layernorm_quant() -> None:
    s_bias = w7a8_linear_block(
        "qkv",
        w_u7="w",
        w_scale="ws",
        bias="b",
        x_q="xq",
        x_scale="xs",
        x_sum="xsum",
        out="qkv_out",
    )
    assert len(s_bias) == 1 and s_bias[0].schedule.term.name == "w7a8_gemm"

    s_nobias = w7a8_linear_block(
        "proj",
        w_u7="w",
        w_scale="ws",
        x_q="xq",
        x_scale="xs",
        x_sum="xsum",
        out="proj_out",
    )
    assert len(s_nobias) == 1 and s_nobias[0].schedule.term.name == "w7a8_linear"

    s_ln = layernorm_quant_block(
        "emb_ln",
        x="h",
        weight="g",
        bias="b",
        y_out="y",
        x_q="xq",
        x_scale="xs",
        x_sum="xsum",
        d_model=64,
    )
    assert len(s_ln) == 1 and s_ln[0].schedule.term.name == "layernorm_quant_row"

    s_rln = layernorm_quant_block(
        "post_ln",
        x="h",
        residual="res",
        weight="g",
        bias="b",
        y_out="y",
        x_q="xq",
        x_scale="xs",
        x_sum="xsum",
        d_model=64,
    )
    assert (
        len(s_rln) == 1
        and s_rln[0].schedule.term.name == "residual_layernorm_quant_row"
    )


# }}}


# {{{ 2. Wasm C99 SIMD128 / Relaxed-SIMD lowering & fast_math Padé emission


def test_wasm_c_emission_w7a8_epilogues_and_fast_math() -> None:
    # W7A8 Relaxed-SIMD emits 0x113 dot + f32x4.relaxed_madd + hsum4
    c_w7_rel = emit_wasm_c(w7a8_gemm, simd128=True, relaxed_simd=True)
    assert "loopty_wasm_w7a8_gemm_4x2_r4k16(" in c_w7_rel
    assert "wasm_i32x4_relaxed_dot_i8x16_i7x16_add" in c_w7_rel
    assert "wasm_f32x4_relaxed_madd" in c_w7_rel
    assert "loopty_wasm_hsum4_i32x4" in c_w7_rel

    # Portable SIMD128 fallback (relaxed_simd=False)
    c_w7_port = emit_wasm_c(w7a8_gemm, simd128=True, relaxed_simd=False)
    assert "loopty_wasm_w7a8_gemm_4x2_r4k16(" in c_w7_port
    assert "wasm_i32x4_dot_i16x8" in c_w7_port
    assert "wasm_i32x4_relaxed_dot_" not in c_w7_port
    assert "wasm_f32x4_relaxed_madd" not in c_w7_port

    # Scalar fallback (simd128=False)
    c_w7_scalar = emit_wasm_c(w7a8_gemm, simd128=False)
    assert "loopty_wasm_w7a8_gemm" not in c_w7_scalar

    # Bias-free w7a8_linear lowers cleanly too
    c_w7_lin = emit_wasm_c(w7a8_linear, simd128=True, relaxed_simd=True)
    assert "loopty_wasm_w7a8_gemm_4x2_r4k16(" in c_w7_lin
    assert "(float const *)0" in c_w7_lin

    # Schedule.quantize(..., scheme="W7A8") targeting wasm lowers to 4x2 0x113
    m, k, nt = dims("m k nt")

    @kernel
    def _fp32_gemm(
        W: Arr[Fin[m], Fin[k], np.float32],
        X: Arr[Fin[nt], Fin[k], np.float32],
        bias: Arr[Fin[m], np.float32],
        Y: Arr[Fin[nt], Fin[m], np.float32],
    ):
        for t, r in Y.dom:
            Y[t, r] = bias[r] + reduce_sum(W[r, j] * X[t, j] for j in X.dom[t])

    q_w7 = Schedule(_fp32_gemm, target="wasm").quantize("W", BlockQuant.W7A8)
    assert q_w7.scheme == BlockQuant.W7A8
    assert q_w7.error_bound_fact.provenance["scheme"] == "W7A8"
    c_qw7 = q_w7.emit_code(simd128=True, relaxed_simd=True)
    assert "loopty_wasm_w7a8_gemm_4x2_r4k(" in c_qw7
    assert "wasm_i32x4_relaxed_dot_i8x16_i7x16_add" in c_qw7

    # Fused epilogues
    c_qrow = emit_wasm_c(quant_row_i8, simd128=True, relaxed_simd=True)
    assert "loopty_wasm_quant_row_i8(" in c_qrow
    assert "wasm_f32x4_nearest" in c_qrow
    assert "wasm_i32x4_trunc_sat_f32x4" in c_qrow
    assert "wasm_i16x8_narrow_i32x4" in c_qrow
    assert "wasm_i8x16_narrow_i16x8" in c_qrow

    c_ln = emit_wasm_c(layernorm_quant_row, simd128=True, relaxed_simd=True)
    assert "loopty_wasm_layernorm_quant_row(" in c_ln

    c_rln = emit_wasm_c(
        residual_layernorm_quant_row, simd128=True, relaxed_simd=True
    )
    assert "loopty_wasm_layernorm_quant_row(" in c_rln

    c_emb = emit_wasm_c(
        embedding_lookup_i8_layernorm_quant, simd128=True, relaxed_simd=True
    )
    assert "loopty_wasm_embedding_i8_layernorm_quant_row(" in c_emb

    # Padé-GELU under fast_math=True vs exact tanhf under fast_math=False
    c_gelu_fast = emit_wasm_c(
        gelu_quant_row, simd128=True, relaxed_simd=True, fast_math=True
    )
    assert "loopty_wasm_gelu_quant_row_fast(" in c_gelu_fast
    assert "loopty_wasm_pade_gelu_f32x4(" in c_gelu_fast
    assert "loopty_wasm_pade_tanh_f32x4(" in c_gelu_fast
    assert "tanhf(" not in c_gelu_fast

    c_gelu_exact = emit_wasm_c(
        gelu_quant_row, simd128=True, relaxed_simd=True, fast_math=False
    )
    assert "loopty_wasm_gelu_quant_row_exact(" in c_gelu_exact
    assert "loopty_wasm_pade_gelu_f32x4(" not in c_gelu_exact
    assert "tanhf(" in c_gelu_exact


# }}}


# {{{ 3. TCB domain-contract gate refusal on masked/guarded inputs


def test_tcb_gate_refuses_masked_w7a8_and_epilogue_templates() -> None:
    """TCB gate refuses masked Where / guarded inputs to W7A8 and epilogue templates."""
    m4, nk, nt, k = dims("m4 nk nt k")

    @kernel
    def _masked_where_w7a8(
        w_u7: Arr[Fin[m4], Fin[nk], Fin[4], Fin[16], np.uint8],
        w_scale: Arr[Fin[m4], Fin[4], np.float32],
        bias: Arr[Fin[m4], Fin[4], np.float32],
        x_q: Arr[Fin[nt], Fin[nk], Fin[16], np.int8],
        x_scale: Arr[Fin[nt], np.float32],
        x_sum: Arr[Fin[nt], np.int32],
        out: Arr[
            Where[p : Fin[nt], t : Fin[m4], r : Fin[4], p <= t], np.float32
        ],
    ):
        for p, t, r in out.dom:
            out[p, t, r] = bias[t, r] + (
                w_scale[t, r]
                * x_scale[p]
                * (
                    reduce_sum(
                        (np.int32(0) + w_u7[t, kb, r, j])
                        * (np.int32(0) + x_q[p, kb, j])
                        for kb in w_u7.dom[t]
                        for j in w_u7.dom[t, kb, r]
                    )
                    - np.int32(64) * x_sum[p]
                )
            )

    @kernel
    def _guarded_w7a8(
        w_u7: Arr[Fin[m4], Fin[nk], Fin[4], Fin[16], np.uint8],
        w_scale: Arr[Fin[m4], Fin[4], np.float32],
        bias: Arr[Fin[m4], Fin[4], np.float32],
        x_q: Arr[Fin[nt], Fin[nk], Fin[16], np.int8],
        x_scale: Arr[Fin[nt], np.float32],
        x_sum: Arr[Fin[nt], np.int32],
        out: Arr[Fin[nt], Fin[m4], Fin[4], np.float32],
    ):
        for t in w_scale.dom:
            for p in x_scale.dom:
                if p != t:
                    for r in w_scale.dom[t]:
                        out[p, t, r] = bias[t, r] + (
                            w_scale[t, r]
                            * x_scale[p]
                            * (
                                reduce_sum(
                                    (np.int32(0) + w_u7[t, kb, r, j])
                                    * (np.int32(0) + x_q[p, kb, j])
                                    for kb in w_u7.dom[t]
                                    for j in w_u7.dom[t, kb, r]
                                )
                                - np.int32(64) * x_sum[p]
                            )
                        )

    @kernel
    def _masked_where_quant_row(
        x: Arr[Where[p : Fin[nt], j : Fin[k], p % 2 == 0], np.float32],
        x_q: Arr[Fin[nt], Fin[k], np.int8],
        x_scale: Arr[Fin[nt], np.float32],
        x_sum: Arr[Fin[nt], np.int32],
    ):
        amax: Arr[Fin[nt], np.float32]
        inv_s: Arr[Fin[nt], np.float32]
        for p in x_scale.dom:
            amax[p] = np.float32(0.0)
            for j1 in x.dom[p]:
                amax[p] = fmax(amax[p], l_abs(x[p, j1]))
            x_scale[p] = fmax(amax[p] / np.float32(127.0), np.float32(1e-30))
            inv_s[p] = np.float32(1.0) / x_scale[p]
            for j2 in x.dom[p]:
                x_q[p, j2] = np.int8(0) + rint(
                    fmin(
                        fmax(x[p, j2] * inv_s[p], np.float32(-127.0)),
                        np.float32(127.0),
                    )
                )
            x_sum[p] = reduce_sum(np.int32(0) + x_q[p, j3] for j3 in x.dom[p])

    @kernel
    def _masked_tanh_vec(
        x: Arr[Where[i : Fin[k], i % 2 == 0], np.float32],
        out: Arr[Fin[k], np.float32],
    ):
        for i in x.dom:
            out[i] = tanh(x[i])

    # Guarded W7A8 kernel never silently emits unmasked W7A8 template
    c_guard = emit_wasm_c(_guarded_w7a8, simd128=True, relaxed_simd=True)
    assert "loopty_wasm_w7a8_gemm" not in c_guard
    assert "p != t" in c_guard

    # Masked Where W7A8 kernel never silently emits unmasked W7A8 template
    c_where = emit_wasm_c(_masked_where_w7a8, simd128=True, relaxed_simd=True)
    assert "loopty_wasm_w7a8_gemm" not in c_where

    # Direct postprocess_wasm_c with dense C body + masked term MUST raise!
    dense_w7_c = emit_wasm_c(w7a8_gemm, simd128=False)
    with pytest.raises(UnsupportedTemplateLowering) as exc_w7:
        postprocess_wasm_c(
            dense_w7_c,
            term=_masked_where_w7a8.term,
            simd128=True,
            relaxed_simd=True,
        )
    assert "wasm_w7a8_gemm" in str(exc_w7.value)

    with pytest.raises(UnsupportedTemplateLowering) as exc_w7g:
        postprocess_wasm_c(
            dense_w7_c,
            term=_guarded_w7a8.term,
            simd128=True,
            relaxed_simd=True,
        )
    assert "wasm_w7a8_gemm" in str(exc_w7g.value)

    dense_qrow_c = emit_wasm_c(quant_row_i8, simd128=False)
    with pytest.raises(UnsupportedTemplateLowering) as exc_qr:
        postprocess_wasm_c(
            dense_qrow_c,
            term=_masked_where_quant_row.term,
            simd128=True,
            relaxed_simd=True,
        )
    assert "wasm_simd_quant_row_i8" in str(exc_qr.value)

    dense_ln_c = emit_wasm_c(layernorm_quant_row, simd128=False)
    with pytest.raises(UnsupportedTemplateLowering) as exc_ln:
        postprocess_wasm_c(
            dense_ln_c,
            term=_masked_where_quant_row.term,
            simd128=True,
            relaxed_simd=True,
        )
    assert "wasm_simd_layernorm_quant_row" in str(exc_ln.value)

    dense_gelu_c = emit_wasm_c(gelu_quant_row, simd128=False)
    with pytest.raises(UnsupportedTemplateLowering) as exc_gq:
        postprocess_wasm_c(
            dense_gelu_c,
            term=_masked_where_quant_row.term,
            simd128=True,
            relaxed_simd=True,
            fast_math=True,
        )
    assert "wasm_simd_gelu_quant_row" in str(exc_gq.value)

    synthetic_tanh_c = (
        "void masked_tanh(int32_t const k, float const *x, float *out)\n"
        "{\n"
        "  for (int64_t i = 0; i <= -1 + k; ++i)\n"
        "    out[i] = tanhf(x[i]);\n"
        "}\n"
    )
    with pytest.raises(UnsupportedTemplateLowering) as exc_th:
        postprocess_wasm_c(
            synthetic_tanh_c,
            term=_masked_tanh_vec.term,
            simd128=True,
            relaxed_simd=True,
            fast_math=True,
        )
    assert "wasm_simd_pade_tanh" in str(exc_th.value)


# }}}


# {{{ 4. Live Node V8 execution, FP32 NumPy parity & opcode verification


@pytest.mark.skipif(
    not (HAS_TOOLCHAIN and HAS_NODE),
    reason="Requires wasm32 C toolchain and Node.js",
)
@pytest.mark.parametrize("relaxed_simd", [True, False])
def test_zero_glue_wasm_module_live_v8_parity_and_opcodes(
    relaxed_simd: bool,
) -> None:
    """Compile all 11 kernels with ZERO entry_glue and check live V8 parity/opcodes."""
    mod = compile_wasm_module(
        {knl.term.name: knl for knl in ALL_ZERO_GLUE_KERNELS},
        entry_glue="",
        simd128=True,
        relaxed_simd=relaxed_simd,
        fast_math=True,
    )
    info = inspect_wasm_binary(mod.wasm_bytes)
    for knl in ALL_ZERO_GLUE_KERNELS:
        assert knl.term.name in info["exports"]

    bd = info["simd_opcode_breakdown"]
    assert bd.get("f32x4.abs", 0) > 0
    assert bd.get("f32x4.nearest", 0) > 0
    assert bd.get("i32x4.trunc_sat_f32x4_s", 0) > 0
    assert bd.get("i16x8.narrow_i32x4_s", 0) > 0
    assert bd.get("i8x16.narrow_i16x8_s", 0) > 0
    if relaxed_simd:
        assert bd.get("i32x4.relaxed_dot_i8x16_i7x16_add_s", 0) >= 16
        assert bd.get("f32x4.relaxed_madd", 0) >= 16
        assert bd.get("f32x4.relaxed_max", 0) > 0
        assert bd.get("f32x4.relaxed_min", 0) > 0
    else:
        assert bd.get("i32x4.dot_i16x8_s", 0) >= 8
        assert bd.get("i32x4.relaxed_dot_i8x16_i7x16_add_s", 0) == 0

    rng = np.random.default_rng(2026)

    # 1. quant_row_i8 (both multiple-of-16 and non-multiple-of-16 K, odd nt)
    for nt, k in ((5, 64), (3, 19)):
        x = rng.standard_normal((nt, k)).astype(np.float32) * 2.5
        got = mod.run("quant_row_i8", runtime="node", x=x)
        xq_ref, xs_ref, xsum_ref = _ref_quant_row_i8(x)
        np.testing.assert_allclose(got["x_scale"], xs_ref, rtol=1e-6, atol=1e-7)
        np.testing.assert_array_equal(got["x_q"], xq_ref)
        np.testing.assert_array_equal(got["x_sum"], xsum_ref)

    # 2. w7a8_gemm & w7a8_linear across tail-only (nt=1), odd (nt=5), even (nt=8)
    m, k = 32, 64
    w_fp32 = rng.standard_normal((m, k)).astype(np.float32) * 0.4
    w_u7, w_scale = pack_w7a8_r4k16(w_fp32)
    bias = rng.standard_normal((m // 4, 4)).astype(np.float32) * 0.1
    w_deq = unpack_w7a8_r4k16(w_u7, w_scale)

    for nt in (1, 5, 8):
        x_fp32 = rng.standard_normal((nt, k)).astype(np.float32)
        xq, xs, xsum = _ref_quant_row_i8(x_fp32)
        xq_3d = xq.reshape(nt, k // 16, 16)
        x_deq = xq.astype(np.float32) * xs[:, None]

        got_gemm = mod.run(
            "w7a8_gemm",
            runtime="node",
            w_u7=w_u7,
            w_scale=w_scale,
            bias=bias,
            x_q=xq_3d,
            x_scale=xs,
            x_sum=xsum,
        )["out"]
        ref_deq = (x_deq @ w_deq.T + bias.reshape(1, m)).reshape(nt, m // 4, 4)
        np.testing.assert_allclose(got_gemm, ref_deq, rtol=1e-5, atol=1e-5)
        ref_fp32 = (x_fp32 @ w_fp32.T + bias.reshape(1, m)).reshape(nt, m // 4, 4)
        assert _cosine(got_gemm, ref_fp32) > 0.998

        got_lin = mod.run(
            "w7a8_linear",
            runtime="node",
            w_u7=w_u7,
            w_scale=w_scale,
            x_q=xq_3d,
            x_scale=xs,
            x_sum=xsum,
        )["out"]
        ref_lin = (x_deq @ w_deq.T).reshape(nt, m // 4, 4)
        np.testing.assert_allclose(got_lin, ref_lin, rtol=1e-5, atol=1e-5)

    # 3. layernorm_quant_row & residual_layernorm_quant_row
    nt, d = 5, 48
    x_ln = rng.standard_normal((nt, d)).astype(np.float32)
    res_ln = rng.standard_normal((nt, d)).astype(np.float32) * 0.5
    ln_w = rng.uniform(0.5, 1.5, size=d).astype(np.float32)
    ln_b = rng.standard_normal(d).astype(np.float32) * 0.1
    eps = np.float32(1e-5)
    inv_d = np.float32(1.0 / d)

    got_ln = mod.run(
        "layernorm_quant_row",
        runtime="node",
        x=x_ln,
        weight=ln_w,
        bias=ln_b,
        inv_d=inv_d,
        eps=eps,
    )
    ref_ln_y = _ref_layernorm(x_ln, ln_w, ln_b, eps=float(eps))
    ref_ln_xq, ref_ln_xs, ref_ln_xsum = _ref_quant_row_i8(ref_ln_y)
    np.testing.assert_allclose(got_ln["y_out"], ref_ln_y, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(got_ln["x_scale"], ref_ln_xs, rtol=1e-5, atol=1e-6)
    assert (
        int(np.max(np.abs(got_ln["x_q"].astype(np.int32) - ref_ln_xq.astype(np.int32))))
        <= 1
    )
    np.testing.assert_array_equal(
        got_ln["x_sum"], got_ln["x_q"].astype(np.int32).sum(axis=-1)
    )

    got_rln = mod.run(
        "residual_layernorm_quant_row",
        runtime="node",
        x=x_ln,
        residual=res_ln,
        weight=ln_w,
        bias=ln_b,
        inv_d=inv_d,
        eps=eps,
    )
    ref_rln_y = _ref_layernorm(x_ln + res_ln, ln_w, ln_b, eps=float(eps))
    np.testing.assert_allclose(got_rln["y_out"], ref_rln_y, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(
        got_rln["x_sum"], got_rln["x_q"].astype(np.int32).sum(axis=-1)
    )

    # 4. gelu_quant_row (vectorized Padé v128 under fast_math=True)
    x_g = rng.standard_normal((5, 50)).astype(np.float32) * 2.0
    got_g = mod.run("gelu_quant_row", runtime="node", x=x_g)
    ref_g_y = _ref_gelu(x_g)
    ref_g_xq, ref_g_xs, _ref_g_xsum = _ref_quant_row_i8(ref_g_y)
    np.testing.assert_allclose(got_g["x_scale"], ref_g_xs, rtol=1e-5, atol=1e-6)
    assert (
        int(np.max(np.abs(got_g["x_q"].astype(np.int32) - ref_g_xq.astype(np.int32))))
        <= 1
    )
    np.testing.assert_array_equal(
        got_g["x_sum"], got_g["x_q"].astype(np.int32).sum(axis=-1)
    )

    # 5. embedding_lookup_i8_layernorm_quant
    vocab, seq_e, dim_e = 64, 6, 36
    tok_ids = np.array([1, 7, 19, 0, 42, 63], dtype=np.int32)
    we_q = rng.integers(-127, 128, size=(vocab, dim_e), dtype=np.int8)
    we_s = rng.uniform(0.01, 0.05, size=vocab).astype(np.float32)
    pos_emb = rng.standard_normal((seq_e, dim_e)).astype(np.float32) * 0.2
    tt_emb = rng.standard_normal(dim_e).astype(np.float32) * 0.1
    eln_w = rng.uniform(0.7, 1.3, size=dim_e).astype(np.float32)
    eln_b = rng.standard_normal(dim_e).astype(np.float32) * 0.05

    got_emb = mod.run(
        "embedding_lookup_i8_layernorm_quant",
        runtime="node",
        token_ids=tok_ids,
        we_q=we_q,
        we_scale=we_s,
        pos_emb=pos_emb,
        tok_type_emb=tt_emb,
        ln_w=eln_w,
        ln_b=eln_b,
        inv_d=np.float32(1.0 / dim_e),
        eps=eps,
    )
    emb_raw = (
        we_q[tok_ids].astype(np.float32) * we_s[tok_ids, None]
        + pos_emb
        + tt_emb[None, :]
    )
    ref_emb_y = _ref_layernorm(emb_raw, eln_w, eln_b, eps=float(eps))
    np.testing.assert_allclose(got_emb["y_out"], ref_emb_y, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(
        got_emb["x_sum"], got_emb["x_q"].astype(np.int32).sum(axis=-1)
    )

    # 6. mha_with_importance
    seq_a, nh, hd = 9, 4, 16
    qkv = rng.standard_normal((seq_a, 3, nh, hd)).astype(np.float32) * 0.5
    inv_sd = np.float32(1.0 / np.sqrt(float(hd)))
    got_mha = mod.run(
        "mha_with_importance", runtime="node", qkv=qkv, inv_sqrt_d=inv_sd
    )
    ref_mha_out, ref_tok_imp = _ref_mha_with_importance(qkv, float(inv_sd))
    np.testing.assert_allclose(got_mha["out"], ref_mha_out, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(
        got_mha["tok_imp"], ref_tok_imp, rtol=1e-5, atol=1e-5
    )
    assert float(got_mha["tok_imp"].sum()) == pytest.approx(nh * seq_a, rel=1e-5)

    # 7. select_top_k_mask, compact_rows_by_mask, top_k_compact_rows
    seq_p, dim_p = 11, 24
    h_in = rng.standard_normal((seq_p, dim_p)).astype(np.float32)
    # Deliberately give token 0 ([CLS]) the lowest importance + include exact ties
    imp = np.array(
        [0.001, 0.4, 0.9, 0.2, 0.8, 0.1, 0.9, 0.3, 0.7, 0.4, 0.6],
        dtype=np.float32,
    )
    for keep_k in (1, 5, seq_p):
        expected_idx = _ref_top_k_indices(imp, keep_k)
        assert expected_idx[0] == 0
        assert len(expected_idx) == keep_k
        assert np.all(np.diff(expected_idx) > 0)

        got_mask = mod.run(
            "select_top_k_mask",
            runtime="node",
            tok_imp=imp,
            keep_k=np.int32(keep_k),
        )["keep_mask"]
        expected_mask = np.zeros(seq_p, dtype=np.int32)
        expected_mask[expected_idx] = 1
        np.testing.assert_array_equal(got_mask, expected_mask)

        h_out_buf = np.zeros((keep_k, dim_p), dtype=np.float32)
        got_cmp = mod.run(
            "compact_rows_by_mask",
            runtime="node",
            h_in=h_in,
            keep_mask=got_mask,
            h_out=h_out_buf,
        )["h_out"]
        np.testing.assert_array_equal(got_cmp, h_in[expected_idx])

        h_out_fused = np.zeros((keep_k, dim_p), dtype=np.float32)
        got_fused = mod.run(
            "top_k_compact_rows",
            runtime="node",
            h_in=h_in,
            tok_imp=imp,
            h_out=h_out_fused,
        )["h_out"]
        np.testing.assert_array_equal(got_fused, h_in[expected_idx])


@pytest.mark.skipif(
    not (HAS_TOOLCHAIN and HAS_NODE),
    reason="Requires wasm32 C toolchain and Node.js",
)
def test_schedule_quantize_w7a8_wasm_live_v8_parity_and_0x113() -> None:
    """Schedule.quantize(..., 'W7A8') on target='wasm' emits 0x113 and matches NumPy."""
    m, k, nt = dims("m k nt")

    @kernel
    def _linear_b(
        W: Arr[Fin[m], Fin[k], np.float32],
        X: Arr[Fin[nt], Fin[k], np.float32],
        bias: Arr[Fin[m], np.float32],
        Y: Arr[Fin[nt], Fin[m], np.float32],
    ):
        for t, r in Y.dom:
            Y[t, r] = bias[r] + reduce_sum(W[r, j] * X[t, j] for j in X.dom[t])

    q_sched = Schedule(_linear_b, target="wasm").quantize("W", BlockQuant.W7A8)
    mod = compile_wasm(
        q_sched.schedule,
        simd128=True,
        relaxed_simd=True,
        fast_math=True,
    )
    bd = mod.simd_opcode_breakdown
    assert bd.get("i32x4.relaxed_dot_i8x16_i7x16_add_s", 0) >= 8
    assert bd.get("f32x4.relaxed_madd", 0) >= 2

    rng = np.random.default_rng(77)
    # Test both exact multiple of 16 and non-multiple of 16 (scalar K tail!)
    for kv in (64, 37):
        w = rng.standard_normal((24, kv)).astype(np.float32) * 0.5
        x = rng.standard_normal((5, kv)).astype(np.float32)
        b = rng.standard_normal(24).astype(np.float32) * 0.1
        pw = q_sched.pack_weights(w)
        qa = q_sched.quantize_activations(x)
        got = mod.run(
            q_sched.schedule.term.name,
            runtime="node",
            w_u7=pw.w_q,
            w_scale=pw.w_scale,
            bias=b.reshape(6, 4),
            x_q=qa.x_q,
            x_scale=qa.x_scale,
            sum_x_i32=qa.sum_x_i32,
        )["Y"].reshape(5, 24)
        ref_deq = qa.dequantize() @ pw.dequantize().T + b[None, :]
        np.testing.assert_allclose(got, ref_deq, rtol=1e-5, atol=1e-5)
        assert _cosine(got, x @ w.T + b[None, :]) > 0.998


def test_structured_wasm_lowering_recognition_and_schedule_metadata() -> None:
    """Wasm SIMD epilogue/GELU lowering is decided on the Loopty Term (#921)."""
    from loopty.backends.wasm import recognize_wasm_lowering
    from loopty.pipeline.blocks import (
        embedding_lookup_i8_layernorm_quant,
        gelu_quant_row,
        layernorm_quant_row,
        quant_row_i8,
        residual_layernorm_quant_row,
    )

    expected = [
        (
            quant_row_i8,
            False,
            "wasm_simd_quant_row_i8",
            "loopty_wasm_quant_row_i8",
        ),
        (
            gelu_quant_row,
            False,
            "wasm_simd_gelu_quant_row",
            "loopty_wasm_gelu_quant_row_exact",
        ),
        (
            gelu_quant_row,
            True,
            "wasm_simd_gelu_quant_row",
            "loopty_wasm_gelu_quant_row_fast",
        ),
        (
            layernorm_quant_row,
            False,
            "wasm_simd_layernorm_quant_row",
            "loopty_wasm_layernorm_quant_row",
        ),
        (
            residual_layernorm_quant_row,
            False,
            "wasm_simd_layernorm_quant_row",
            "loopty_wasm_layernorm_quant_row",
        ),
        (
            embedding_lookup_i8_layernorm_quant,
            False,
            "wasm_simd_embedding_layernorm_quant",
            "loopty_wasm_embedding_i8_layernorm_quant_row",
        ),
    ]
    for knl, fast_math, want_kind, want_helper in expected:
        match = recognize_wasm_lowering(knl, simd128=True, fast_math=fast_math)
        assert match is not None, knl.name
        assert match.kind == want_kind
        assert match.helper == want_helper
        # Schedule exposes the structured lowering decision before C emission.
        sched = Schedule(knl, target="wasm")
        if not fast_math:
            assert sched.wasm_lowering is not None
            assert sched.wasm_lowering.kind == want_kind
            assert sched.wasm_lowering.helper == want_helper

    # Non-wasm schedules report None.
    assert Schedule(quant_row_i8, target="c").wasm_lowering is None


def test_structured_wasm_lowering_invariant_to_operand_order_and_casts() -> None:
    """Reordered commutative operands and cast() wrappers still hit SIMD (#921)."""
    from loopty.backends.wasm import recognize_wasm_lowering
    from loopty.math import cast

    nt, k = dims("nt k")

    @kernel
    def _reordered_gelu(
        x: Arr[Fin[k], np.float32],
        out: Arr[Fin[k], np.float32],
    ):
        for i in out.dom:
            out[i] = (
                (
                    tanh(
                        (
                            (x[i] * x[i] * x[i]) * np.float32(0.044715)
                            + cast(x[i], np.float32)
                        )
                        * np.float32(0.7978845608)
                    )
                    + np.float32(1.0)
                )
                * x[i]
                * np.float32(0.5)
            )

    @kernel
    def _reordered_quant_row(
        x: Arr[Fin[nt], Fin[k], np.float32],
        x_q: Arr[Fin[nt], Fin[k], np.int8],
        x_scale: Arr[Fin[nt], np.float32],
        x_sum: Arr[Fin[nt], np.int32],
    ):
        amax: Arr[Fin[nt], np.float32]
        inv_s: Arr[Fin[nt], np.float32]
        for p in x_scale.dom:
            amax[p] = np.float32(0.0)
            for j1 in x.dom[p]:
                amax[p] = fmax(l_abs(x[p, j1]), amax[p])
            x_scale[p] = fmax(np.float32(1e-30), amax[p] / np.float32(127.0))
            inv_s[p] = np.float32(1.0) / x_scale[p]
            for j2 in x.dom[p]:
                x_q[p, j2] = cast(
                    rint(
                        fmax(
                            np.float32(-127.0),
                            fmin(
                                np.float32(127.0),
                                inv_s[p] * x[p, j2],
                            ),
                        )
                    ),
                    np.int8,
                )
            x_sum[p] = reduce_sum(cast(x_q[p, j3], np.int32) for j3 in x.dom[p])

    m_gelu = recognize_wasm_lowering(_reordered_gelu, simd128=True, fast_math=True)
    assert m_gelu is not None
    assert m_gelu.kind == "wasm_simd_pade_gelu"
    c_gelu = emit_wasm_c(_reordered_gelu, simd128=True, fast_math=True)
    assert "loopty_wasm_pade_gelu_vec(" in c_gelu

    m_qrow = recognize_wasm_lowering(_reordered_quant_row, simd128=True)
    assert m_qrow is not None
    assert m_qrow.kind == "wasm_simd_quant_row_i8"
    c_qrow = emit_wasm_c(_reordered_quant_row, simd128=True)
    assert "loopty_wasm_quant_row_i8(" in c_qrow


# }}}
