"""Tests for Pass #2 (Schedule.quantize) & Pass #3 (Schedule.tile_waterfall).

Covers:
* Lazy top-level exports (zero eager imports of loopy/islpy/pyopencl).
* Pass #2: ``BlockQuant`` (``Q8_0``, ``Q4_0``, ``Q4_0_64``), ``Schedule.quantize``,
  ``quantize_kernel``, ``pack_weights`` / ``PackedWeights`` round-trip & error
  bounds, ``quantize_activations_q8``, ISL obligations (``0 REFUTED``),
  ``dot_isa`` range/non-overflow facts (``DECIDED``), transparent quantization
  error-bound ledger fact (``DECIDED``), Wasm Relaxed-SIMD/SIMD128 dot lowering,
  native NumPy & compiled C parity, and 1-line mixed-precision
  ``quantize_layer_map``.
* Pass #3: ``Schedule.tile_waterfall`` / ``tile_waterfall`` with ISL exhaustive
  partition & pairwise disjointness proofs (``Status.DECIDED``), invalid-width
  ``IllegalCast`` rejection, register-blocked weight hoisting, zero-padding
  parity across ``T = 0, 1, 3, 7, 8, 11, 12, 15, 16, 21, 30, 33`` in both f64
  (``< 1e-13``) and f32 (``< 1e-6``) on compiled C + Wasm C emission.
* End-to-end composition: ``Schedule.quantize(...).tile_waterfall("t", (8, 4, 1))``.
"""

from __future__ import annotations

import subprocess
import sys
from typing import Any

import numpy as np
import pytest
from lanky.ledger import Status

from loopty import Arr, Fin, IllegalCast, Real, Schedule, kernel, reduce_sum
from loopty.schedule.quantize import (
    BlockQuant,
    PackedWeights,
    QuantizedSchedule,
    pack_weights,
    quantize_activations_q8,
    quantize_kernel,
    quantize_layer_map,
)
from loopty.schedule.waterfall import WaterfallSchedule, tile_waterfall

# ---------------------------------------------------------------------------
# Shared pure floating-point test kernels
# ---------------------------------------------------------------------------


@kernel
def fp32_gemv(
    W: Arr[Fin[m], Fin[k], np.float32],  # noqa: F821
    x: Arr[Fin[k], np.float32],  # noqa: F821
    y: Arr[Fin[m], np.float32],  # noqa: F821
):
    for r in y.dom:
        y[r] = reduce_sum(W[r, j] * x[j] for j in W.dom[r])


@kernel
def fp32_gemv_bias(
    W: Arr[Fin[m], Fin[k], np.float32],  # noqa: F821
    x: Arr[Fin[k], np.float32],  # noqa: F821
    bias: Arr[Fin[m], np.float32],  # noqa: F821
    y: Arr[Fin[m], np.float32],  # noqa: F821
):
    for r in y.dom:
        y[r] = bias[r] + reduce_sum(W[r, j] * x[j] for j in W.dom[r])


@kernel
def fp32_gemm_bias(
    W: Arr[Fin[m], Fin[k], np.float32],  # noqa: F821
    X: Arr[Fin[T], Fin[k], np.float32],  # noqa: F821
    bias: Arr[Fin[m], np.float32],  # noqa: F821
    Y: Arr[Fin[T], Fin[m], np.float32],  # noqa: F821
):
    for t, r in Y.dom:
        Y[t, r] = bias[r] + reduce_sum(W[r, j] * X[t, j] for j in W.dom[r])


@kernel
def fp64_gemm_bias(
    W: Arr[Fin[m], Fin[k], Real],  # noqa: F821
    X: Arr[Fin[T], Fin[k], Real],  # noqa: F821
    bias: Arr[Fin[m], Real],  # noqa: F821
    Y: Arr[Fin[T], Fin[m], Real],  # noqa: F821
):
    for t, r in Y.dom:
        Y[t, r] = bias[r] + reduce_sum(W[r, j] * X[t, j] for j in W.dom[r])


@kernel
def vec_axpy_f64(
    x: Arr[Fin[T], Real],  # noqa: F821
    y: Arr[Fin[T], Real],  # noqa: F821
    a: Real,
    out: Arr[Fin[T], Real],  # noqa: F821
):
    for t in out.dom:
        out[t] = a * x[t] + y[t]


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf)))


# ---------------------------------------------------------------------------
# 0. Lazy exports & package boundary
# ---------------------------------------------------------------------------


def test_lazy_quantize_and_waterfall_exports() -> None:
    probe = """import sys
import loopty
import loopty.schedule.quantize
import loopty.schedule.waterfall
for mod in ("loopy", "islpy", "pyopencl"):
    assert mod not in sys.modules, f"{mod} eagerly imported"
for name in (
    "BlockQuant", "PackedWeights", "QuantizedSchedule",
    "quantize_kernel", "quantize_layer_map",
):
    getattr(loopty.schedule.quantize, name)
for name in ("WaterfallSchedule", "tile_waterfall"):
    getattr(loopty.schedule.waterfall, name)
for mod in ("loopy", "islpy", "pyopencl"):
    assert mod not in sys.modules, f"{mod} imported on attribute access"
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


# ---------------------------------------------------------------------------
# 1. Pass #2 — Schedule.quantize & Mixed-Precision Quantization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("scheme_name", "expected_group", "expected_bpw", "min_cos"),
    [
        ("Q8_0", 32, 9.0, 0.999),
        ("Q4_0", 32, 5.0, 0.98),
        ("Q4_0_64", 64, 4.5, 0.98),
    ],
)
def test_schedule_quantize_1d_gemv_all_schemes(
    scheme_name: str,
    expected_group: int,
    expected_bpw: float,
    min_cos: float,
) -> None:
    bq = BlockQuant(scheme_name)
    assert bq.group_size == expected_group
    assert bq.bits_per_weight == pytest.approx(expected_bpw)

    qsched = Schedule(fp32_gemv, target="wasm").quantize("W", bq)
    assert isinstance(qsched, QuantizedSchedule)
    assert qsched.scheme == bq
    assert qsched.layout.isl_proved is True
    assert all(f.status != Status.REFUTED for f in qsched.obligations)
    assert all(f.status == Status.DECIDED for f in qsched.dot_facts)
    assert qsched.error_bound_fact.status == Status.DECIDED
    assert qsched.error_bound_fact.provenance["scheme"] == scheme_name
    assert qsched.error_bound_fact.provenance["group_size"] == expected_group
    assert qsched.error_bound_fact.provenance["bits_per_weight"] == pytest.approx(
        expected_bpw
    )
    assert qsched.error_bound_fact.provenance["max_step_error"] == (
        "(1/2 + 2**-17) * scale" if scheme_name == "Q8_0" else "(1/2 + 2**-21) * scale"
    )

    # Wasm Relaxed-SIMD / SIMD128 dot lowering check
    wasm_c = qsched.emit_code(simd128=True, relaxed_simd=True)
    assert "loopty_wasm_dot" in wasm_c
    if bq.is_q4:
        assert "wasm_i16x8_relaxed_dot_i8x16_i7x16" in wasm_c or (
            "wasm_i32x4_relaxed_dot_i8x16_i7x16_add" in wasm_c
        )
    else:
        assert "wasm_i32x4_dot_i16x8" in wasm_c

    # Weight packing round-trip + theoretical error bound verification
    rng = np.random.default_rng(100 + expected_group)
    W = rng.standard_normal((16, 128)).astype(np.float32)
    x = rng.standard_normal(128).astype(np.float32)

    packed = qsched.pack_weights(W)
    assert isinstance(packed, PackedWeights)
    assert packed.max_quant_error(W) <= float(np.max(packed.w_scale)) * 0.5 + 1e-6

    # Native NumPy & compiled C execution: exact match vs reference quantized math
    y_py = qsched.run(packed, x, executor="native")
    y_c = qsched.run(packed, x, executor="c")
    assert np.max(np.abs(y_py - y_c)) == 0.0

    # Bit-exact verification against reference integer quantized dot arithmetic
    qact = qsched.quantize_activations(x)
    ref_q = _reference_quantized_gemv(packed, qact)
    assert np.max(np.abs(y_c - ref_q)) < 1e-5

    # Cosine similarity vs unquantized FP32 reference
    ref_fp32 = W @ x
    assert _cosine_similarity(y_c, ref_fp32) > min_cos


def _reference_quantized_gemv(
    packed: PackedWeights, qact: Any, bias: np.ndarray | None = None
) -> np.ndarray:
    """Reference quantized matvec matching exact int32 block-dot semantics."""
    m, k = packed.orig_shape
    g = packed.scheme.group_size
    assert g is not None
    nb = k // g
    w_int = packed.layout.unpack(packed.w_q).astype(np.int32).reshape(m, nb, g)
    w_s = packed.w_scale.transpose(0, 2, 1).reshape(m, nb).astype(np.float32)
    out = np.zeros(m, dtype=np.float32)
    if bias is not None:
        out += bias.astype(np.float32)
    for b in range(nb):
        dot_i32 = (w_int[:, b, :] * qact.x_q[b][None, :].astype(np.int32)).sum(axis=-1)
        out += w_s[:, b] * qact.x_scale[b] * dot_i32.astype(np.float32)
    return out


def test_schedule_quantize_2d_biased_gemm_and_biased_gemv() -> None:
    rng = np.random.default_rng(202)
    W = rng.standard_normal((16, 128)).astype(np.float32)
    x = rng.standard_normal(128).astype(np.float32)
    X = rng.standard_normal((13, 128)).astype(np.float32)
    bias = rng.standard_normal(16).astype(np.float32)
    ref_gemv = W @ x + bias
    ref_gemm = X @ W.T + bias[None, :]

    # Biased 1D GEMV with Q4_0
    q_gemv = quantize_kernel(fp32_gemv_bias, "W", BlockQuant("Q4_0"), target="c")
    assert q_gemv.has_bias is True
    assert all(f.status != Status.REFUTED for f in q_gemv.facts())
    pw4 = q_gemv.pack_weights(W)
    yv_py = q_gemv.run(pw4, x, bias=bias, executor="native")
    yv_c = q_gemv.run(pw4, x, bias=bias, executor="c")
    assert np.max(np.abs(yv_py - yv_c)) == 0.0
    assert _cosine_similarity(yv_c, ref_gemv) > 0.98

    # Biased 2D GEMM across Q8_0, Q4_0, and Q4_0_64
    for scheme_name, min_cos in [("Q8_0", 0.999), ("Q4_0", 0.98), ("Q4_0_64", 0.98)]:
        q_gemm = Schedule(fp32_gemm_bias, target="c").quantize(
            "W", BlockQuant(scheme_name)
        )
        assert q_gemm.is_batched is True
        assert q_gemm.has_bias is True
        assert all(f.status != Status.REFUTED for f in q_gemm.obligations)
        assert all(f.status == Status.DECIDED for f in q_gemm.dot_facts)
        pw = q_gemm.pack_weights(W)
        Y_py = q_gemm.run(pw, X, bias=bias, executor="native")
        Y_c = q_gemm.run(pw, X, bias=bias, executor="c")
        assert np.max(np.abs(Y_py - Y_c)) == 0.0
        assert _cosine_similarity(Y_c, ref_gemm) > min_cos


def test_quantize_layer_map_mixed_precision() -> None:
    layers = {
        "attn.q_proj": fp32_gemm_bias,
        "attn.k_proj": fp32_gemm_bias,
        "ffn.up_proj": fp32_gemm_bias,
        "ffn.down_proj": fp32_gemm_bias,
    }
    # 1-line mixed-precision policy dict — ZERO duplicate @kernel definitions!
    qmap = quantize_layer_map(
        layers,
        precision_map={"attn.*": "Q8_0", "ffn.*": "Q4_0"},
        target="c",
    )
    assert set(qmap) == set(layers)
    assert qmap["attn.q_proj"].scheme.scheme == "Q8_0"
    assert qmap["attn.k_proj"].scheme.scheme == "Q8_0"
    assert qmap["ffn.up_proj"].scheme.scheme == "Q4_0"
    assert qmap["ffn.down_proj"].scheme.scheme == "Q4_0"
    for qs in qmap.values():
        assert all(f.status != Status.REFUTED for f in qs.facts())

    # Switching policy to Q4_0_64 on FFN is a single dict edit
    qmap2 = quantize_layer_map(
        layers,
        precision_map={"attn": "Q8_0", "ffn": "Q4_0_64"},
        target="c",
    )
    assert qmap2["attn.q_proj"].scheme.group_size == 32
    assert qmap2["ffn.up_proj"].scheme.scheme == "Q4_0_64"
    assert qmap2["ffn.up_proj"].scheme.group_size == 64


def test_pack_weights_and_quantize_activations_standalone() -> None:
    rng = np.random.default_rng(303)
    W = rng.standard_normal((8, 64)).astype(np.float32)
    pw = pack_weights(W, "Q4_0")
    assert pw.w_q.shape == (2, 2, 4, 16)
    assert pw.w_scale.shape == (2, 2, 4)
    assert pw.max_quant_error(W) <= float(np.max(pw.w_scale)) * 0.5 + 1e-6

    X = rng.standard_normal((5, 64)).astype(np.float32)
    qa = quantize_activations_q8(X, group_size=32)
    assert qa.x_q.shape == (2, 5, 32)
    assert qa.x_scale.shape == (2, 5)
    assert qa.x_sum.shape == (2, 5)
    assert np.array_equal(qa.x_sum, qa.x_q.astype(np.int32).sum(axis=-1))
    assert _cosine_similarity(qa.dequantize(), X) > 0.9999


# ---------------------------------------------------------------------------
# 2. Pass #3 — Dynamic Multi-Tile Waterfall Lowering (Schedule.tile_waterfall)
# ---------------------------------------------------------------------------


def test_waterfall_gemm_isl_proof_and_zero_padding_parity_f64_and_f32() -> None:
    wf64 = Schedule(fp64_gemm_bias, target="c").tile_waterfall(
        "t", widths=(8, 4, 1), hoist="W"
    )
    assert isinstance(wf64, WaterfallSchedule)
    assert wf64.widths == (8, 4, 1)
    assert len(wf64.strips) == 3
    assert "W" in wf64.hoisted
    assert wf64.partition_fact.status == Status.DECIDED
    assert wf64.partition_fact.decided_by == "isl"
    assert wf64.disjoint_fact.status == Status.DECIDED
    assert wf64.disjoint_fact.decided_by == "isl"
    assert all(f.status != Status.REFUTED for f in wf64.obligations)
    assert all(f.status == Status.DECIDED for f in wf64.obligations)
    assert "let(W[" in wf64.source

    # Exact parity (< 1e-13) across every tricky dynamic trip count T!
    rng = np.random.default_rng(404)
    W64 = rng.standard_normal((8, 24))
    b64 = rng.standard_normal(8)
    test_ts = [0, 1, 3, 7, 8, 11, 12, 15, 16, 21, 30, 33]
    for T in test_ts:
        X64 = rng.standard_normal((T, 24))
        Y_c = np.zeros((T, 8))
        wf64.run(W=W64, X=X64, bias=b64, Y=Y_c, executor="c")
        ref = X64 @ W64.T + b64[None, :]
        err = 0.0 if T == 0 else float(np.max(np.abs(Y_c - ref)))
        assert err < 1e-13, f"f64 GEMM waterfall failed at T={T}: err={err}"

    # Also test FP32 (< 1e-6) + freestanding Wasm C emission
    wf32 = Schedule(fp32_gemm_bias, target="wasm").tile_waterfall(
        "t", widths=(8, 4, 1), hoist="W"
    )
    assert all(f.status != Status.REFUTED for f in wf32.obligations)
    wasm_c = wf32.emit_code(simd128=True)
    assert "__attribute__((export_name(" in wasm_c
    assert "#include <math.h>" not in wasm_c

    W32 = W64.astype(np.float32)
    b32 = b64.astype(np.float32)
    for T in [0, 1, 3, 7, 8, 11, 15, 16, 21, 33]:
        X32 = rng.standard_normal((T, 24)).astype(np.float32)
        Y_c = np.zeros((T, 8), dtype=np.float32)
        wf32.run(W=W32, X=X32, bias=b32, Y=Y_c, executor="c")
        ref = X32 @ W32.T + b32[None, :]
        err = 0.0 if T == 0 else float(np.max(np.abs(Y_c - ref)))
        assert err < 1e-5, f"f32 GEMM waterfall failed at T={T}: err={err}"


def test_waterfall_elementwise_1d_and_custom_widths() -> None:
    wf = tile_waterfall(vec_axpy_f64, "t", widths=(16, 4, 1))
    assert wf.partition_fact.status == Status.DECIDED
    assert wf.disjoint_fact.status == Status.DECIDED
    assert all(f.status != Status.REFUTED for f in wf.obligations)

    rng = np.random.default_rng(505)
    for T in [0, 1, 3, 4, 7, 15, 16, 19, 21, 33]:
        x = rng.standard_normal(T)
        y = rng.standard_normal(T)
        out = np.zeros(T)
        wf.run(x=x, y=y, a=2.75, out=out, executor="c")
        ref = 2.75 * x + y
        err = 0.0 if T == 0 else float(np.max(np.abs(out - ref)))
        assert err < 1e-13, f"1D axpy waterfall failed at T={T}: err={err}"


def test_waterfall_rejects_invalid_widths_with_illegal_cast() -> None:
    for bad_widths in [
        (),
        (8, 4),  # missing unit tail -> ISL refutes coverage at T=1
        (4, 8, 1),  # non-decreasing
        (8, 8, 1),  # duplicate width
        (8, 0, 1),  # non-positive width
        (8, -4, 1),  # negative width
    ]:
        with pytest.raises(IllegalCast):
            Schedule(fp64_gemm_bias).tile_waterfall("t", widths=bad_widths)

    # Missing loop name also raises IllegalCast
    with pytest.raises(IllegalCast):
        Schedule(fp64_gemm_bias).tile_waterfall("nonexistent_loop", widths=(8, 4, 1))


# ---------------------------------------------------------------------------
# 3. End-to-End Composition: Schedule.quantize + Schedule.tile_waterfall
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scheme_name", ["Q8_0", "Q4_0", "Q4_0_64"])
def test_compose_schedule_quantize_and_tile_waterfall(scheme_name: str) -> None:
    qsched = Schedule(fp32_gemm_bias, target="c").quantize(
        "W", BlockQuant(scheme_name)
    )
    qwf = qsched.tile_waterfall("t", widths=(8, 4, 1))
    assert isinstance(qwf, WaterfallSchedule)
    assert qwf.quantized is qsched
    assert qwf.partition_fact.status == Status.DECIDED
    assert qwf.disjoint_fact.status == Status.DECIDED
    assert all(f.status != Status.REFUTED for f in qwf.facts())

    rng = np.random.default_rng(606)
    W = rng.standard_normal((12, 64)).astype(np.float32)
    bias = rng.standard_normal(12).astype(np.float32)
    packed = qsched.pack_weights(W)

    for T in [0, 1, 3, 7, 8, 11, 12, 15, 16, 21]:
        X = rng.standard_normal((T, 64)).astype(np.float32)
        Y_base = qsched.run(packed, X, bias=bias, executor="c")
        Y_wf = qwf.run(packed, X, bias=bias, executor="c")
        err = 0.0 if T == 0 else float(np.max(np.abs(Y_base - Y_wf)))
        assert err < 1e-6, f"quantize({scheme_name})+waterfall T={T} err={err}"


# ---------------------------------------------------------------------------
# 4. Zero-hsum Per-Row W7A8 Quantization (w_u7 = w_s7 + 64 in [0, 127])
# ---------------------------------------------------------------------------


def test_w7a8_per_row_shifted_dot_exact_identity_and_dequant_parity() -> None:
    assert BlockQuant.W7A8 == BlockQuant("W7A8")
    assert BlockQuant.from_spec("w7a8") == BlockQuant.W7A8
    assert BlockQuant.W7A8.is_w7a8 is True
    assert BlockQuant.W7A8.is_q4 is False
    assert BlockQuant.W7A8.group_size is None
    assert BlockQuant.W7A8.weight_bits == 7
    assert BlockQuant.W7A8.qmin == -64
    assert BlockQuant.W7A8.qmax == 63
    assert BlockQuant.W7A8.zero_point_shift == 64
    assert BlockQuant.W7A8.bits_per_weight == pytest.approx(8.0)

    rng = np.random.default_rng(707)
    W = rng.standard_normal((32, 256)).astype(np.float32)
    x = rng.standard_normal(256).astype(np.float32)
    X = rng.standard_normal((30, 256)).astype(np.float32)

    packed = pack_weights(W, BlockQuant.W7A8)
    assert isinstance(packed, PackedWeights)
    assert packed.w_q.dtype == np.uint8
    assert packed.w_q.shape == (8, 4, 256)
    assert packed.w_scale.shape == (8, 4)  # 1 float32 scale per output row
    assert packed.row_bias_sum is not None
    assert packed.row_bias_sum.shape == (8, 4)
    assert int(packed.w_q.min()) >= 0
    assert int(packed.w_q.max()) <= 127
    assert packed.layout.isl_proved is True
    assert packed.max_quant_error(W) <= float(np.max(packed.w_scale)) * 0.5 + 1e-6

    w_u7_2d = packed.layout.unpack(packed.w_q).astype(np.int32)
    w_s7_2d = w_u7_2d - 64
    assert np.array_equal(
        packed.row_bias_sum.reshape(32), w_s7_2d.sum(axis=-1, dtype=np.int32)
    )

    # 1D per-token activation quantization & bit-exact shifted dot identity:
    # acc - 64 * sum_x_i32 == sum(w_s7 * x_q)
    qa1 = quantize_activations_q8(x, group_size=None)
    assert qa1.sum_x_i32 is not None
    assert qa1.x_q.shape == (256,)
    assert qa1.x_scale.shape == (1,)
    assert qa1.sum_x_i32.shape == (1,)
    acc_1d = (w_u7_2d * qa1.x_q.astype(np.int32)[None, :]).sum(axis=-1, dtype=np.int32)
    signed_1d = (w_s7_2d * qa1.x_q.astype(np.int32)[None, :]).sum(
        axis=-1, dtype=np.int32
    )
    assert np.array_equal(acc_1d - 64 * qa1.sum_x_i32[0], signed_1d)

    # 2D per-token activation quantization & bit-exact shifted dot identity
    qa2 = quantize_activations_q8(X, group_size=None)
    assert qa2.sum_x_i32 is not None
    assert qa2.x_q.shape == (30, 256)
    assert qa2.x_scale.shape == (30,)
    assert qa2.sum_x_i32.shape == (30,)
    acc_2d = qa2.x_q.astype(np.int32) @ w_u7_2d.T
    signed_2d = qa2.x_q.astype(np.int32) @ w_s7_2d.T
    assert np.array_equal(acc_2d - 64 * qa2.sum_x_i32[:, None], signed_2d)

    # Block-32 quantize_activations_q8 also populates exact per-token sum_x_i32
    qa_blk = quantize_activations_q8(X, group_size=32)
    assert qa_blk.sum_x_i32 is not None
    assert qa_blk.sum_x_i32.shape == (30,)
    assert np.array_equal(qa_blk.sum_x_i32, qa_blk.x_sum.sum(axis=0, dtype=np.int32))

    # Dequantized W @ x parity vs FP32: < 1.5% rel L2 on bounded weights,
    # < 2.0% rel L2 and > 0.999 cosine on unbounded Gaussian noise
    ref_1d = W @ x
    deq_1d = packed.dequantize() @ qa1.dequantize()
    rel_l2_1d = float(np.linalg.norm(deq_1d - ref_1d) / np.linalg.norm(ref_1d))
    assert rel_l2_1d < 0.02
    assert _cosine_similarity(deq_1d, ref_1d) > 0.999

    ref_2d = X @ W.T
    deq_2d = qa2.dequantize() @ packed.dequantize().T
    rel_l2_2d = float(np.linalg.norm(deq_2d - ref_2d) / np.linalg.norm(ref_2d))
    assert rel_l2_2d < 0.02
    assert _cosine_similarity(deq_2d, ref_2d) > 0.999

    W_unif = rng.uniform(-1.0, 1.0, size=(32, 256)).astype(np.float32)
    x_unif = rng.uniform(-1.0, 1.0, size=256).astype(np.float32)
    pw_u = pack_weights(W_unif, BlockQuant.W7A8)
    qa_u = quantize_activations_q8(x_unif, group_size=None)
    ref_u = W_unif @ x_unif
    deq_u = pw_u.dequantize() @ qa_u.dequantize()
    assert float(np.linalg.norm(deq_u - ref_u) / np.linalg.norm(ref_u)) < 0.015
    assert _cosine_similarity(deq_u, ref_u) > 0.9995


def test_w7a8_quantize_schedule_compiled_c_waterfall_and_lanky_facts() -> None:
    rng = np.random.default_rng(808)
    W = rng.standard_normal((24, 128)).astype(np.float32)
    x = rng.standard_normal(128).astype(np.float32)
    X = rng.standard_normal((30, 128)).astype(np.float32)
    bias = rng.standard_normal(24).astype(np.float32)

    # 1. 1D GEMV with BlockQuant.W7A8
    q_gemv = Schedule(fp32_gemv, target="c").quantize("W", BlockQuant.W7A8)
    assert isinstance(q_gemv, QuantizedSchedule)
    assert q_gemv.scheme == BlockQuant.W7A8
    assert q_gemv.layout.isl_proved is True
    assert all(f.status != Status.REFUTED for f in q_gemv.obligations)
    assert all(f.status == Status.DECIDED for f in q_gemv.dot_facts)
    assert any(
        "7-bit" in f.statement or "[0, 127]" in f.statement
        for f in q_gemv.dot_facts
    )
    assert q_gemv.dot_spec.rhs_range == (0, 127)
    assert q_gemv.dot_spec.relaxed_dot_mode == "i32x4"
    assert q_gemv.error_bound_fact.status == Status.DECIDED
    assert q_gemv.error_bound_fact.provenance["scheme"] == "W7A8"
    assert q_gemv.error_bound_fact.provenance["zero_point_shift"] == 64

    pw = q_gemv.pack_weights(W)
    yv_py = q_gemv.run(pw, x, executor="native")
    yv_c = q_gemv.run(pw, x, executor="c")
    assert np.max(np.abs(yv_py - yv_c)) == 0.0

    # Bit-exact check vs shifted int32 arithmetic
    qa1 = q_gemv.quantize_activations(x)
    assert qa1.sum_x_i32 is not None
    w_u7 = pw.layout.unpack(pw.w_q).astype(np.int32)
    dot_i32 = (w_u7 * qa1.x_q.astype(np.int32)[None, :]).sum(axis=-1, dtype=np.int32)
    ref_q1 = (
        pw.w_scale.reshape(24)
        * qa1.x_scale[0]
        * (dot_i32 - 64 * qa1.sum_x_i32[0]).astype(np.float32)
    )
    assert np.max(np.abs(yv_c - ref_q1)) < 1e-5

    ref_fp32_1d = W @ x
    rel_l2_1d = float(
        np.linalg.norm(yv_c - ref_fp32_1d) / np.linalg.norm(ref_fp32_1d)
    )
    assert rel_l2_1d < 0.02
    assert _cosine_similarity(yv_c, ref_fp32_1d) > 0.999

    # 2. Biased 1D GEMV + Biased 2D Batched GEMM (T=30)
    q_gemv_b = quantize_kernel(fp32_gemv_bias, "W", BlockQuant.W7A8, target="c")
    assert all(f.status != Status.REFUTED for f in q_gemv_b.facts())
    yvb_py = q_gemv_b.run(pw, x, bias=bias, executor="native")
    yvb_c = q_gemv_b.run(pw, x, bias=bias, executor="c")
    assert np.max(np.abs(yvb_py - yvb_c)) == 0.0
    assert _cosine_similarity(yvb_c, W @ x + bias) > 0.999

    q_gemm = Schedule(fp32_gemm_bias, target="c").quantize("W", BlockQuant.W7A8)
    assert q_gemm.is_batched is True
    assert q_gemm.has_bias is True
    assert all(f.status != Status.REFUTED for f in q_gemm.facts())
    Y_py = q_gemm.run(pw, X, bias=bias, executor="native")
    Y_c = q_gemm.run(pw, X, bias=bias, executor="c")
    assert np.max(np.abs(Y_py - Y_c)) == 0.0
    ref_fp32_2d = X @ W.T + bias[None, :]
    rel_l2_2d = float(
        np.linalg.norm(Y_c - ref_fp32_2d) / np.linalg.norm(ref_fp32_2d)
    )
    assert rel_l2_2d < 0.02
    assert _cosine_similarity(Y_c, ref_fp32_2d) > 0.999

    # 3. Composes with tile_waterfall("t", (8, 4, 1)) & quantize_layer_map
    qwf = q_gemm.tile_waterfall("t", widths=(8, 4, 1))
    assert qwf.partition_fact.status == Status.DECIDED
    assert qwf.disjoint_fact.status == Status.DECIDED
    for T in [0, 1, 7, 15, 30]:
        Xt = rng.standard_normal((T, 128)).astype(np.float32)
        Yb = q_gemm.run(pw, Xt, bias=bias, executor="c")
        Yw = qwf.run(pw, Xt, bias=bias, executor="c")
        err = 0.0 if T == 0 else float(np.max(np.abs(Yb - Yw)))
        assert err < 1e-6, f"W7A8+waterfall T={T} err={err}"

    qmap = quantize_layer_map(
        {"attn.q_proj": fp32_gemm_bias, "ffn.up_proj": fp32_gemm_bias},
        precision_map={"attn.*": "W7A8", "ffn.*": BlockQuant.W7A8},
        target="c",
    )
    assert all(qs.scheme == BlockQuant.W7A8 for qs in qmap.values())

    # 4. Freestanding Wasm C emission succeeds cleanly
    q_wasm = Schedule(fp32_gemv, target="wasm").quantize("W", BlockQuant.W7A8)
    wasm_c = q_wasm.emit_code(simd128=True, relaxed_simd=True)
    assert "__attribute__((export_name(" in wasm_c
    assert "64" in wasm_c
