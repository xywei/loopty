# ruff: noqa: F821
"""Tests for native host C AVX-512 BF16, AVX-512 VNNI, AVX2 & ARM64 SDOT lowerings."""

from __future__ import annotations

import platform
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
from lanky.ledger import Status

from loopty import (
    Arr,
    DType,
    Fin,
    PrecisionBudgetError,
    Real,
    Schedule,
    dims,
    emit_code,
    kernel,
    reduce_sum,
)
from loopty.backends.c_isa_simd import (
    CCompiledBF16Linear,
    CCompiledQuantized,
    HostCIsa,
    PackedBF16Weights,
    c_isa_compile_flags,
    decode_bf16_u16,
    encode_bf16_u16,
    pack_bf16_weights,
    preferred_c_bf16_isa,
    preferred_c_vnni_isa,
)
from loopty.math import where
from loopty.pipeline.arena import _find_c_compiler
from loopty.stdlib import ml
from loopty.verify.precision import _round_bf16_f32

_IS_X86_64 = platform.machine().lower() in ("x86_64", "amd64")

_m, _k, _n = dims("m k n")
_T = DType("T", default=Real, kind="floating")


@kernel
def _gemm_nt(
    A: Arr[Fin[_m], Fin[_k], _T],
    B: Arr[Fin[_k], Fin[_n], _T],
    C: Arr[Fin[_m], Fin[_n], _T],
):
    for i, j in C.dom:
        C[i, j] = reduce_sum(A[i, t] * B[t, j] for t in A.dom[i])


@kernel
def _gemv_real(
    W: Arr[Fin[_m], Fin[_k], _T],
    x: Arr[Fin[_k], _T],
    y: Arr[Fin[_m], _T],
):
    for r in y.dom:
        y[r] = reduce_sum(W[r, j] * x[j] for j in W.dom[r])


@kernel
def _gemv_bias_real(
    W: Arr[Fin[_m], Fin[_k], _T],
    x: Arr[Fin[_k], _T],
    bias: Arr[Fin[_m], _T],
    y: Arr[Fin[_m], _T],
):
    for r in y.dom:
        y[r] = bias[r] + reduce_sum(W[r, j] * x[j] for j in W.dom[r])


@kernel
def _guarded_linear(
    x: Arr[Fin[_m], Fin[_k], _T],
    w: Arr[Fin[_n], Fin[_k], _T],
    out: Arr[Fin[_m], Fin[_n], _T],
):
    for p, o in out.dom:
        out[p, o] = reduce_sum(
            where(j <= p, x[p, j] * w[o, j], 0.0) for j in w.dom[o]
        )


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom == 0.0:
        return 1.0
    return float(np.dot(af, bf) / denom)


def _compile_asm(c_source: str, isa_flags: list[str]) -> str:
    cc = _find_c_compiler()
    with tempfile.TemporaryDirectory(prefix="loopty_asm_") as td:
        src = Path(td) / "kernel.c"
        asm = Path(td) / "kernel.s"
        src.write_text(c_source, encoding="utf-8")
        cmd = [cc, "-O3", *isa_flags, "-S", str(src), "-o", str(asm)]
        done = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if done.returncode != 0:
            pytest.skip(f"compiler {cc} does not accept {isa_flags}: {done.stderr}")
        return asm.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Lazy import hygiene & Host ISA detection
# ---------------------------------------------------------------------------


def test_c_isa_simd_lazy_import_and_host_isa_detection() -> None:
    probe = """import sys
import loopty
import loopty.backends.c_isa_simd as m
for mod in ("loopy", "islpy", "pyopencl"):
    assert mod not in sys.modules, f"{mod} eagerly imported"
isa = m.detect_host_c_isa()
assert isinstance(isa.arch, str) and isa.arch
assert m.preferred_c_bf16_isa(isa) in ("avx512_bf16", "arm_bf16", "portable")
vnni_opts = ("avx512_vnni", "avx_vnni", "avx2", "arm_sdot", "portable")
assert m.preferred_c_vnni_isa(isa) in vnni_opts
"""
    subprocess.run([sys.executable, "-c", probe], check=True)

    # Synthetic ISA dispatch logic checks across x86 AVX-512, AVX2, ARM64, portable
    z5 = HostCIsa(arch="x86_64", avx512f=True, avx512bf16=True, avx512vnni=True)
    assert preferred_c_bf16_isa(z5) == "avx512_bf16"
    assert preferred_c_vnni_isa(z5) == "avx512_vnni"

    arm = HostCIsa(arch="aarch64", arm_neon=True, arm_dotprod=True, arm_bf16=True)
    assert preferred_c_bf16_isa(arm) == "arm_bf16"
    assert preferred_c_vnni_isa(arm) == "arm_sdot"

    avx2 = HostCIsa(arch="x86_64", avx2=True, fma=True)
    assert preferred_c_bf16_isa(avx2) == "portable"
    assert preferred_c_vnni_isa(avx2) == "avx2"

    port = HostCIsa(arch="riscv64")
    assert preferred_c_bf16_isa(port) == "portable"
    assert preferred_c_vnni_isa(port) == "portable"

    f_nat = c_isa_compile_flags(native=True, openmp=True)
    assert "-march=native" in f_nat and "-fopenmp" in f_nat
    f_port = c_isa_compile_flags(native=False, openmp=False, fp_contract_off=True)
    assert "-march=native" not in f_port and "-fopenmp" not in f_port
    assert "-ffp-contract=off" in f_port


# ---------------------------------------------------------------------------
# 2. BF16 encoding & ISL-proved bijective pair-blocked weight packing
# ---------------------------------------------------------------------------


def test_bf16_rne_codec_and_isl_verified_weight_packing() -> None:
    rng = np.random.default_rng(17)
    vals = np.concatenate(
        [
            rng.standard_normal(512).astype(np.float32),
            np.array(
                [0.0, -0.0, 1.0, -1.0, 1.00390625, 1.0078125, np.inf, -np.inf, np.nan],
                dtype=np.float32,
            ),
        ]
    )
    u16 = encode_bf16_u16(vals)
    dec = decode_bf16_u16(u16)
    ref = _round_bf16_f32(vals)
    finite = np.isfinite(vals)
    assert np.array_equal(dec[finite].view(np.uint32), ref[finite].view(np.uint32))
    assert np.isnan(dec[-1]) and np.isposinf(dec[-3]) and np.isneginf(dec[-2])

    for shape in [(32, 64), (37, 19), (1, 1), (64, 33)]:
        W = rng.standard_normal(shape).astype(np.float32)
        pw = pack_bf16_weights(W)
        assert isinstance(pw, PackedBF16Weights)
        assert pw.layout.isl_proved is True
        assert all(f.status is not Status.REFUTED for f in pw.layout.facts)
        np.testing.assert_array_equal(pw.dequantize(), _round_bf16_f32(W))

        pw_t = pack_bf16_weights(W, transposed=True)
        assert pw_t.layout.isl_proved is True
        np.testing.assert_array_equal(pw_t.dequantize(), _round_bf16_f32(W))


# ---------------------------------------------------------------------------
# 3. Native-C AVX-512 BF16 (vdpbf16ps) + Portable Fallback Lowering
# ---------------------------------------------------------------------------


def test_c_bf16_linear_codegen_verification_and_asm() -> None:
    bnds = {"x": (-4.0, 4.0), "w": (-4.0, 4.0), "b": (-1.0, 1.0)}
    sched = Schedule(ml.linear, target="c").precision(
        "bf16", accum="fp32", bounds=bnds, tol=5e-2, reduction_len=128
    )
    rep = sched.precision_report()
    assert rep.passed is True
    assert rep.storage_fmt == "bf16"
    assert rep.accum_fmt == "fp32"
    assert all(f.status is not Status.REFUTED for f in sched.facts())

    # Precision contract still refuses impossible tolerances
    with pytest.raises(PrecisionBudgetError):
        Schedule(ml.linear, target="c").precision(
            "bf16", accum="fp32", bounds=bnds, tol=1e-6, reduction_len=128
        )

    code = emit_code(sched)
    assert "#if defined(__AVX512BF16__) && defined(__AVX512F__)" in code
    assert "_mm512_dpbf16_ps" in code
    assert "_mm512_cvtne2ps_pbh" in code
    assert "loopty_bf16_to_f32" in code

    if _IS_X86_64:
        asm = _compile_asm(
            code,
            ["-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512bf16"],
        )
        assert "vdpbf16ps" in asm
        assert "vcvtne2ps2bf16" in asm


_BF16_LINEAR_SHAPES = (
    (0, 16, 32),
    (1, 17, 33),
    (7, 19, 37),
    (16, 64, 64),
    (35, 130, 67),
)


def test_c_bf16_linear_native_and_portable_parity() -> None:
    # 1. Mixed BF16 inputs/weights + FP32 output (compiled once for all shapes)
    sched_f32out = Schedule(ml.linear, target="c").precision(
        {"x": "bf16", "w": "bf16", "b": "fp32", "out": "fp32"},
        accum="fp32",
        bounds={"x": (-4.0, 4.0), "w": (-4.0, 4.0), "b": (-1.0, 1.0)},
        tol=0.1,
        reduction_len=130,
    )
    compiled = sched_f32out.compiled()
    assert isinstance(compiled.c_bf16, CCompiledBF16Linear)

    # Forced portable fallback build (no AVX-512 BF16)
    port_flags = ("-mno-avx512bf16", "-mno-avx512f") if _IS_X86_64 else ()
    fn_port = compiled.compile_c(native=False, openmp=True, extra_flags=port_flags)

    # 2. Uniform BF16 storage + FP32 accumulation (compiled once for all shapes)
    sched_u = Schedule(ml.linear, target="c").precision(
        "bf16",
        accum="fp32",
        bounds={"x": (-4.0, 4.0), "w": (-4.0, 4.0), "b": (-1.0, 1.0)},
        tol=0.1,
        reduction_len=130,
    )
    compiled_u = sched_u.compiled()

    for nt, k, m in _BF16_LINEAR_SHAPES:
        rng = np.random.default_rng(1000 + nt * 7 + k * 3 + m)
        x = (rng.standard_normal((nt, k)) * 0.5).astype(np.float32)
        w = (rng.standard_normal((m, k)) * 0.5).astype(np.float32)
        b = (rng.standard_normal((m,)) * 0.1).astype(np.float32)

        # Exact BF16-inputs + FP32-accumulation reference
        x_bf = _round_bf16_f32(x)
        w_bf = _round_bf16_f32(w)
        ref_fp32_out = x_bf @ w_bf.T + b[None, :]
        ref_bf16_out = _round_bf16_f32(ref_fp32_out)

        # Native build
        out_nat = np.full((nt, m), np.nan, dtype=np.float32)
        compiled(x=x, w=w, b=b, out=out_nat)
        assert np.all(np.isfinite(out_nat))

        out_port = np.full((nt, m), np.nan, dtype=np.float32)
        fn_port(x=x, w=w, b=b, out=out_port)
        assert np.all(np.isfinite(out_port))

        # Pre-packed BF16 weights + uint16 BF16 activations (zero conversion path)
        w_packed = compiled.c_bf16.pack_weights(w)
        x_u16 = compiled.c_bf16.encode_activations(x)
        out_pk = np.full((nt, m), np.nan, dtype=np.float32)
        compiled.c_bf16.run_packed(x_u16, w_packed, bias=b, out=out_pk)
        assert np.all(np.isfinite(out_pk))

        if nt > 0:
            np.testing.assert_allclose(out_nat, ref_fp32_out, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(out_port, ref_fp32_out, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(out_pk, ref_fp32_out, rtol=1e-4, atol=1e-4)
            assert _cos_sim(out_nat, x @ w.T + b[None, :]) > 0.999

        out_u = np.full((nt, m), np.nan, dtype=np.float32)
        compiled_u(x=x, w=w, b=b, out=out_u)
        assert np.all(np.isfinite(out_u))
        if nt > 0:
            np.testing.assert_allclose(out_u, ref_bf16_out, rtol=2e-2, atol=2e-2)


def test_c_bf16_transposed_gemm_gemv_and_tcb_gate_refusal() -> None:
    rng = np.random.default_rng(77)
    # Transposed GEMM C[i, j] = sum_t A[i, t] * B[t, j]
    A = (rng.standard_normal((19, 35)) * 0.5).astype(np.float32)
    B = (rng.standard_normal((35, 41)) * 0.5).astype(np.float32)
    C = np.full((19, 41), np.nan, dtype=np.float32)
    s_gemm = Schedule(_gemm_nt, target="c").precision(
        {"A": "bf16", "B": "bf16", "C": "fp32"},
        accum="fp32",
        bounds=(-4.0, 4.0),
        tol=0.1,
        reduction_len=35,
    )
    assert s_gemm._c_bf16_lowering is not None
    assert s_gemm._c_bf16_lowering.weight_transposed is True
    s_gemm.compiled()(A=A, B=B, C=C)
    ref = _round_bf16_f32(A) @ _round_bf16_f32(B)
    np.testing.assert_allclose(C, ref, rtol=1e-4, atol=1e-4)

    # 1D GEMV with BF16
    W = (rng.standard_normal((37, 29)) * 0.5).astype(np.float32)
    x = (rng.standard_normal((29,)) * 0.5).astype(np.float32)
    y = np.full((37,), np.nan, dtype=np.float32)
    s_gv = Schedule(_gemv_real, target="c").precision(
        {"W": "bf16", "x": "bf16", "y": "fp32"},
        accum="fp32",
        bounds=(-4.0, 4.0),
        tol=0.1,
        reduction_len=29,
    )
    assert s_gv._c_bf16_lowering is not None
    s_gv.compiled()(W=W, x=x, y=y)
    np.testing.assert_allclose(
        y, _round_bf16_f32(W) @ _round_bf16_f32(x), rtol=1e-4, atol=1e-4
    )

    # Guarded/masked linear kernel is REFUSED by TCB gate -> falls back cleanly
    s_guard = Schedule(_guarded_linear, target="c").precision(
        "bf16", accum="fp32", bounds=(-2.0, 2.0), tol=0.2, reduction_len=8
    )
    assert s_guard._c_bf16_lowering is None


# ---------------------------------------------------------------------------
# 4. Native-C AVX-512 VNNI (vpdpbusd), ARM64 SDOT (vdotq_s32), AVX2 & Fallback
# ---------------------------------------------------------------------------


def test_c_w7a8_and_q8_0_codegen_and_avx512_vnni_asm() -> None:
    q_w7_k16 = Schedule(ml.linear, target="c").quantize("w", "W7A8", k_tile=16)
    assert all(f.status is not Status.REFUTED for f in q_w7_k16.facts())
    assert q_w7_k16.layout.isl_proved is True

    code_k16 = q_w7_k16.emit_code()
    assert code_k16 == emit_code(q_w7_k16)
    assert "#if defined(__AVX512VNNI__) && defined(__AVX512F__)" in code_k16
    assert "_mm512_dpbusd_epi32" in code_k16
    assert "#elif defined(__ARM_FEATURE_DOTPROD)" in code_k16
    assert "vdotq_s32" in code_k16
    assert "#elif defined(__AVX2__)" in code_k16
    assert "64 * x_sum" in code_k16

    q_w7_r4k = Schedule(ml.linear, target="c").quantize("w", "W7A8")
    code_r4k = q_w7_r4k.emit_code()
    assert "_mm512_dpbusd_epi32" in code_r4k
    assert "vdotq_s32" in code_r4k

    q_q8 = Schedule(ml.linear, target="c").quantize("w", "Q8_0")
    code_q8 = q_q8.emit_code()
    assert "_mm512_dpbusd_epi32" in code_q8
    assert "vdotq_s32" in code_q8

    if _IS_X86_64:
        vnni_flags = ["-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512vnni"]
        for src in (code_k16, code_r4k, code_q8):
            asm = _compile_asm(src, vnni_flags)
            assert "vpdpbusd" in asm


_W7A8_K16_SHAPES = (
    (0, 16, 64),
    (1, 16, 64),
    (5, 20, 64),
    (6, 16, 128),
    (13, 28, 96),
    (51, 36, 128),
)


def test_c_w7a8_k16_bit_exact_parity_native_avx2_and_portable() -> None:
    qsched = Schedule(ml.linear, target="c").quantize("w", "W7A8", k_tile=16)
    assert all(f.status is not Status.REFUTED for f in qsched.facts())

    c_nat = qsched.compile_c(native=True, openmp=True)
    assert isinstance(c_nat, CCompiledQuantized)
    port_flags = (
        ("-mno-avx512vnni", "-mno-avx512f", "-mno-avx2") if _IS_X86_64 else ()
    )
    c_port = qsched.compile_c(native=False, openmp=True, extra_flags=port_flags)

    for nt, m, k in _W7A8_K16_SHAPES:
        rng = np.random.default_rng(2000 + nt * 11 + m * 5 + k)
        W = rng.standard_normal((m, k)).astype(np.float32)
        X = rng.standard_normal((nt, k)).astype(np.float32)
        bias = rng.standard_normal(m).astype(np.float32)

        packed = qsched.pack_weights(W)
        assert packed.layout.isl_proved is True
        qact = qsched.quantize_activations(X)

        y_native = qsched.run(packed, qact, bias=bias, executor="native")
        y_c = qsched.run(packed, qact, bias=bias, executor="c")
        assert y_c.shape == (nt, m)
        if nt == 0:
            continue
        assert float(np.max(np.abs(y_c - y_native))) == 0.0

        # Compiled callable direct invocation + portable scalar fallback (no SIMD)
        y_nat2 = c_nat(packed, qact, bias=bias)
        assert float(np.max(np.abs(y_nat2 - y_native))) == 0.0

        y_port = c_port(packed, qact, bias=bias)
        assert float(np.max(np.abs(y_port - y_native))) == 0.0

        # Verify cosine similarity against FP32 ground truth
        ref_fp32 = X @ W.T + bias[None, :]
        assert _cos_sim(y_c, ref_fp32) > 0.999


def test_c_w7a8_r4k_odd_k_gemv_and_q8_0_bit_exact_parity() -> None:
    rng = np.random.default_rng(3030)
    # 1. W7A8 k_tile=None with non-multiple-of-64 K (tests SIMD + scalar tail!)
    W = rng.standard_normal((24, 137)).astype(np.float32)
    X = rng.standard_normal((9, 137)).astype(np.float32)
    x1 = rng.standard_normal(137).astype(np.float32)
    bias = rng.standard_normal(24).astype(np.float32)

    q_bat = Schedule(ml.linear, target="c").quantize("w", "W7A8")
    pw = q_bat.pack_weights(W)
    y_py = q_bat.run(pw, X, bias=bias, executor="native")
    y_c = q_bat.run(pw, X, bias=bias, executor="c")
    assert float(np.max(np.abs(y_c - y_py))) == 0.0
    assert _cos_sim(y_c, X @ W.T + bias[None, :]) > 0.999

    # 2. 1D biased GEMV with W7A8 k_tile=16 and k_tile=None
    W16 = rng.standard_normal((20, 128)).astype(np.float32)
    x16 = rng.standard_normal(128).astype(np.float32)
    b16 = rng.standard_normal(20).astype(np.float32)
    q_gv16 = Schedule(_gemv_bias_real, target="c").quantize("W", "W7A8", k_tile=16)
    pw16 = q_gv16.pack_weights(W16)
    assert float(
        np.max(
            np.abs(
                q_gv16.run(pw16, x16, bias=b16, executor="c")
                - q_gv16.run(pw16, x16, bias=b16, executor="native")
            )
        )
    ) == 0.0

    q_gv = Schedule(_gemv_real, target="c").quantize("W", "W7A8")
    assert float(
        np.max(
            np.abs(
                q_gv.run(pw, x1, executor="c")
                - q_gv.run(pw, x1, executor="native")
            )
        )
    ) == 0.0

    # 3. Q8_0 batched GEMM + 1D GEMV native vs portable bit-exact parity
    q8 = Schedule(ml.linear, target="c").quantize("w", "Q8_0")
    pw8 = q8.pack_weights(W16)
    X16 = rng.standard_normal((11, 128)).astype(np.float32)
    qa8 = q8.quantize_activations(X16)
    y8_py = q8.run(pw8, qa8, bias=b16, executor="native")
    y8_c = q8.run(pw8, qa8, bias=b16, executor="c")
    assert float(np.max(np.abs(y8_c - y8_py))) == 0.0

    port_flags = (
        ("-mno-avx512vnni", "-mno-avx512f", "-mno-avx2") if _IS_X86_64 else ()
    )
    y8_port = q8.compile_c(native=False, extra_flags=port_flags)(pw8, qa8, bias=b16)
    assert float(np.max(np.abs(y8_port - y8_py))) == 0.0
    assert _cos_sim(y8_c, X16 @ W16.T + b16[None, :]) > 0.999


# ---------------------------------------------------------------------------
# Rounding to bfloat16
# ---------------------------------------------------------------------------


def _bf16_exactly(x: np.ndarray) -> np.ndarray:
    """The nearest bfloat16 numbers of float64 ones, ties to even, by search."""
    every = np.arange(0x7F80, dtype=np.uint32)
    size = (every << 16).view(np.float32).astype(np.float64)
    above = np.clip(np.searchsorted(size, np.abs(x)), 1, size.size - 1)
    low, high = np.abs(x) - size[above - 1], size[above] - np.abs(x)
    up = (high < low) | ((high == low) & (above % 2 == 0))
    return np.where(up, above, above - 1) | (np.signbit(x) * 0x8000)


def test_float64_is_rounded_to_bf16_once() -> None:
    rng = np.random.default_rng(5)
    bits = rng.integers(1, 0x7F00, 400, dtype=np.uint32) << 16
    low = bits.view(np.float32).astype(np.float64)
    high = (bits + 0x10000).view(np.float32).astype(np.float64)
    tie = (low + high) / 2  # and its two neighbours, which float32 cannot tell from it
    tried = np.concatenate(
        [tie, tie * (1 + 2.0**-40), tie * (1 - 2.0**-40), [0.0, 1e-60]]
    )
    tried = np.concatenate([tried, -tried])
    want = _bf16_exactly(tried)
    np.testing.assert_array_equal(encode_bf16_u16(tried), want)
    np.testing.assert_array_equal(
        _round_bf16_f32(tried).view(np.uint32), want.astype(np.uint32) << 16
    )
    assert encode_bf16_u16(np.array([1e300]))[0] == 0x7F80


def test_the_avx512_rounding_to_bf16_is_the_scalar_one(tmp_path) -> None:
    """Also for subnormal numbers, which VCVTNEPS2BF16 takes for zero."""
    from loopty.backends import c_isa_simd

    helpers = c_isa_simd._C_BF16_COMMON_HELPERS
    assert "_mm512_cvtneps_pbh" not in helpers
    if not c_isa_simd.detect_host_c_isa().avx512bf16:
        pytest.skip("this CPU has no AVX512_BF16")
    source = helpers + """
#include <stdio.h>
int main(void) {
  /* every upper half, with lower halves around a tie */
  uint32_t const low[8] = {0, 1, 0x7fff, 0x8000, 0x8001, 0xffff, 0x4000, 0xc000};
  for (uint32_t h = 0; h < 0x10000; h += 2) {
    float x[16], y[16];
    for (int i = 0; i < 16; ++i) {
      uint32_t u = ((h + i / 8) << 16) | low[i % 8];
      memcpy(x + i, &u, 4);
    }
    _mm512_storeu_ps(y, loopty_round_m512_bf16(_mm512_loadu_ps(x)));
    for (int i = 0; i < 16; ++i) {
      float const want = loopty_round_f32_bf16(x[i]);
      if (memcmp(&want, y + i, 4)) {
        printf("%a: %a, not %a\\n", x[i], want, y[i]);
        return 1;
      }
    }
  }
  return 0;
}
"""
    (tmp_path / "bf16.c").write_text(source, encoding="utf-8")
    flags = ["-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512bf16"]
    command = [_find_c_compiler(), "-O2", *flags, "bf16.c", "-o", "bf16"]
    built = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    if built.returncode:
        pytest.skip(f"this compiler does not build AVX512_BF16: {built.stderr}")
    ran = subprocess.run([tmp_path / "bf16"], capture_output=True, text=True)
    assert ran.returncode == 0, ran.stdout
