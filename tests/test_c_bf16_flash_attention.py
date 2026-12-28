# ruff: noqa: F821
"""Tests for fused native-C AVX-512 BF16 FlashAttention-2 (+ AVX2 & portable)."""

from __future__ import annotations

import functools
import platform
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np
import pytest

from loopty import Arr, Fin, Schedule, Where, kernel, reduce_sum
from loopty.backends.c_isa_simd import (
    CBF16FlashAttentionConfig,
    CCompiledBF16FlashAttention,
    compile_c_bf16_flash_attention,
    decode_bf16_u16,
    emit_c_bf16_flash_attention_source,
    encode_bf16_u16,
)
from loopty.math import exp
from loopty.pipeline.arena import _find_c_compiler
from loopty.verify.tcb_gate import UnsupportedTemplateLowering

_IS_X86_64 = platform.machine().lower() in ("x86_64", "amd64")


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom == 0.0:
        return 1.0 if float(np.linalg.norm(af - bf)) == 0.0 else 0.0
    return float(np.dot(af, bf) / denom)


def _fp64_attention_ref(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    scale: float | None = None,
    is_causal: bool = False,
    window_size: int | tuple[int, int] | None = None,
) -> np.ndarray:
    """Exact FP64 NumPy reference attention for [B, H, N, D] / [B, H_kv, M, D]."""
    q64 = (
        decode_bf16_u16(q).astype(np.float64)
        if q.dtype == np.uint16
        else q.astype(np.float64)
    )
    k64 = (
        decode_bf16_u16(k).astype(np.float64)
        if k.dtype == np.uint16
        else k.astype(np.float64)
    )
    v64 = (
        decode_bf16_u16(v).astype(np.float64)
        if v.dtype == np.uint16
        else v.astype(np.float64)
    )
    b, h, n, d = q64.shape
    _, h_kv, m, _ = k64.shape
    group = h // h_kv
    eff_scale = (1.0 / np.sqrt(float(d))) if scale is None else float(scale)

    k_rep = np.repeat(k64, group, axis=1)
    v_rep = np.repeat(v64, group, axis=1)
    scores = np.einsum("bhnd,bhmd->bhnm", q64, k_rep) * eff_scale

    if m == 0:
        return np.zeros((b, h, n, d), dtype=np.float64)

    qi = np.arange(n)[:, None]
    kj = np.arange(m)[None, :]
    valid = np.ones((n, m), dtype=bool)
    if window_size is not None:
        if isinstance(window_size, int):
            valid &= (kj <= qi) & (kj > qi - window_size)
        else:
            left, right = window_size
            if left >= 0:
                valid &= kj >= qi - left
            if is_causal:
                right = 0 if right < 0 else min(right, 0)
            if right >= 0:
                valid &= kj <= qi + right
    elif is_causal:
        valid &= kj <= qi

    masked = np.where(valid[None, None, :, :], scores, -np.inf)
    row_has_valid = np.any(valid, axis=-1)
    row_max = np.where(
        row_has_valid[None, None, :, None],
        np.max(masked, axis=-1, keepdims=True),
        0.0,
    )
    exps = np.where(valid[None, None, :, :], np.exp(masked - row_max), 0.0)
    denom = np.sum(exps, axis=-1, keepdims=True)
    probs = np.where(denom > 0.0, exps / np.where(denom > 0.0, denom, 1.0), 0.0)
    return np.einsum("bhnm,bhmd->bhnd", probs, v_rep)


def _compile_asm(c_source: str, isa_flags: list[str]) -> str:
    cc = _find_c_compiler()
    with tempfile.TemporaryDirectory(prefix="loopty_fa_asm_") as td:
        src = Path(td) / "fa.c"
        asm = Path(td) / "fa.s"
        src.write_text(c_source, encoding="utf-8")
        cmd = [cc, "-O3", *isa_flags, "-S", str(src), "-o", str(asm)]
        done = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if done.returncode != 0:
            pytest.skip(f"compiler {cc} does not accept {isa_flags}: {done.stderr}")
        return asm.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Lazy-import hygiene & AVX-512 BF16 assembly verification
# ---------------------------------------------------------------------------


def test_bf16_flash_attention_lazy_import_and_avx512_asm() -> None:
    probe = """import sys
import loopty
import loopty.backends.c_isa_simd as m
for mod in ("loopy", "islpy", "pyopencl"):
    assert mod not in sys.modules, f"{mod} eagerly imported"
assert hasattr(m, "compile_c_bf16_flash_attention")
assert hasattr(m, "emit_c_bf16_flash_attention_source")
assert hasattr(m, "CCompiledBF16FlashAttention")
"""
    subprocess.run([sys.executable, "-c", probe], check=True)

    src = emit_c_bf16_flash_attention_source()
    assert "#if defined(__AVX512BF16__) && defined(__AVX512F__)" in src
    assert "_mm512_dpbf16_ps" in src
    assert "_mm512_cvtne2ps_pbh" in src
    assert "_mm512_scalef_ps" in src
    assert "_mm512_roundscale_ps" in src
    assert "#elif defined(__AVX2__) && defined(__FMA__)" in src

    if _IS_X86_64:
        asm = _compile_asm(
            src,
            ["-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512bf16"],
        )
        assert "vdpbf16ps" in asm
        assert "vcvtne2ps2bf16" in asm
        assert "vscalefps" in asm
        assert "vrndscaleps" in asm
        assert "vpermi2w" in asm
        # Zero scalar libm expf/exp2f calls in vectorized AVX-512 softmax
        assert "call\texpf" not in asm
        assert "call\texp2f" not in asm


# ---------------------------------------------------------------------------
# 2. Dense, causal, GQA, sliding-window, tail shapes & cross-ISA parity
# ---------------------------------------------------------------------------


@functools.cache
def _cached_fa(
    *,
    is_causal: bool = False,
    window_size: int | tuple[int, int] | None = None,
    native: bool = True,
    openmp: bool = True,
    extra_flags: tuple[str, ...] = (),
) -> CCompiledBF16FlashAttention:
    return compile_c_bf16_flash_attention(
        is_causal=is_causal,
        window_size=window_size,
        native=native,
        openmp=openmp,
        extra_flags=extra_flags,
    )


_FA_PARITY_GROUPS = [
    (
        "dense",
        False,
        None,
        [
            ("dense_64", (2, 4, 64, 64), 4, 64),
            ("dense_128", (1, 4, 96, 128), 4, 96),
            ("gqa_dense", (2, 8, 80, 64), 2, 80),
            ("tail_n17_m35_d64", (2, 4, 17, 64), 4, 35),
            ("tail_d48", (1, 4, 41, 48), 4, 67),
        ],
    ),
    (
        "causal",
        True,
        None,
        [
            ("causal_64", (2, 4, 96, 64), 4, 96),
            ("causal_128", (1, 2, 128, 128), 2, 128),
            ("gqa_causal", (2, 8, 96, 128), 2, 96),
            ("tail_n17_m35_d128_causal", (2, 4, 17, 128), 4, 35),
        ],
    ),
    (
        "sliding_win_64",
        True,
        64,
        [("sliding_win_64", (2, 4, 140, 64), 4, 140)],
    ),
    (
        "sliding_win_13_gqa",
        False,
        13,
        [("sliding_win_13_gqa", (1, 8, 75, 64), 2, 75)],
    ),
    (
        "symmetric_win",
        False,
        (12, 12),
        [("symmetric_win", (1, 4, 70, 64), 4, 70)],
    ),
    (
        "tail_odd_d33_gqa",
        True,
        20,
        [("tail_odd_d33_gqa", (1, 6, 39, 33), 2, 71)],
    ),
]


@pytest.mark.parametrize(
    ("group_name", "is_causal", "window_size", "cases"),
    _FA_PARITY_GROUPS,
    ids=[g[0] for g in _FA_PARITY_GROUPS],
)
def test_bf16_flash_attention_accuracy_and_portable_parity(
    group_name: str,
    is_causal: bool,
    window_size: int | tuple[int, int] | None,
    cases: list[tuple[str, tuple[int, int, int, int], int, int]],
) -> None:
    fa_nat = _cached_fa(
        is_causal=is_causal, window_size=window_size, native=True, openmp=True
    )
    assert isinstance(fa_nat, CCompiledBF16FlashAttention)
    assert isinstance(fa_nat.config, CBF16FlashAttentionConfig)

    port_flags = (
        ("-mno-avx512bf16", "-mno-avx512f", "-mno-avx2", "-mno-fma")
        if _IS_X86_64
        else ()
    )
    fa_port = _cached_fa(
        is_causal=is_causal,
        window_size=window_size,
        native=False,
        openmp=True,
        extra_flags=port_flags,
    )
    assert fa_port.isa_label == "portable"

    for name, shape_q, h_kv, m in cases:
        b, h, n, d = shape_q
        rng = np.random.default_rng(zlib.crc32(name.encode("utf-8")) & 0x7FFFFFFF)
        q_f32 = (rng.standard_normal((b, h, n, d)) * 0.7).astype(np.float32)
        k_f32 = (rng.standard_normal((b, h_kv, m, d)) * 0.7).astype(np.float32)
        v_f32 = (rng.standard_normal((b, h_kv, m, d)) * 0.7).astype(np.float32)
        q_u16 = encode_bf16_u16(q_f32)
        k_u16 = encode_bf16_u16(k_f32)
        v_u16 = encode_bf16_u16(v_f32)

        ref_fp64 = _fp64_attention_ref(
            q_u16, k_u16, v_u16, is_causal=is_causal, window_size=window_size
        )
        ref_fp64_unrounded = _fp64_attention_ref(
            q_f32, k_f32, v_f32, is_causal=is_causal, window_size=window_size
        )

        out_nat = fa_nat(q_u16, k_u16, v_u16)
        out_port = fa_port(q_u16, k_u16, v_u16)
        assert out_nat.dtype == np.float32
        assert out_nat.shape == (b, h, n, d)
        assert np.all(np.isfinite(out_nat))
        assert np.all(np.isfinite(out_port))

        # Accuracy vs FP64 reference (both BF16-encoded and original FP32 inputs)
        max_err_bf16_ref = float(
            np.max(np.abs(out_nat.astype(np.float64) - ref_fp64))
        )
        cos_bf16_ref = _cos_sim(out_nat, ref_fp64)
        cos_f32_ref = _cos_sim(out_nat, ref_fp64_unrounded)
        assert max_err_bf16_ref < 3e-3, f"{name}: max_err={max_err_bf16_ref}"
        assert cos_bf16_ref > 0.9999, f"{name}: cos_sim={cos_bf16_ref}"
        assert cos_f32_ref > 0.9999, f"{name}: cos_sim_unrounded={cos_f32_ref}"

        # Native (AVX-512 BF16 or AVX2) vs portable C99 strict parity (< 1e-4)
        parity_err = float(np.max(np.abs(out_nat - out_port)))
        assert parity_err < 1e-4, f"{name}: native vs portable diff={parity_err}"


# ---------------------------------------------------------------------------
# 3. Output dtypes (FP32 & BF16), FP32 auto-encode, 3D unbatched & edge shapes
# ---------------------------------------------------------------------------


def test_bf16_flash_attention_io_modes_and_edge_cases() -> None:
    rng = np.random.default_rng(42)
    q = (rng.standard_normal((2, 4, 37, 64)) * 0.5).astype(np.float32)
    k = (rng.standard_normal((2, 2, 51, 64)) * 0.5).astype(np.float32)
    v = (rng.standard_normal((2, 2, 51, 64)) * 0.5).astype(np.float32)

    fa = _cached_fa()

    # FP32 inputs auto-encoded in C should match pre-encoded uint16 inputs bit-for-bit
    q_u16 = fa.encode_bf16(q)
    k_u16 = fa.encode_bf16(k)
    v_u16 = fa.encode_bf16(v)
    np.testing.assert_array_equal(q_u16, encode_bf16_u16(q))

    o_from_f32 = fa(q, k, v, is_causal=True)
    o_from_u16 = fa(q_u16, k_u16, v_u16, is_causal=True)
    np.testing.assert_array_equal(o_from_f32, o_from_u16)

    # BF16 uint16 output mode
    o_bf16 = fa(q_u16, k_u16, v_u16, is_causal=True, out_dtype="bf16")
    assert o_bf16.dtype == np.uint16
    assert o_bf16.shape == q.shape
    np.testing.assert_array_equal(o_bf16, encode_bf16_u16(o_from_u16))

    # 3D unbatched [H, N, D] convenience
    o_3d = fa(q_u16[0], k_u16[0], v_u16[0], is_causal=True)
    assert o_3d.shape == q_u16[0].shape
    np.testing.assert_array_equal(o_3d, o_from_u16[0])

    # Pre-allocated output buffer
    out_buf = np.full(q.shape, np.nan, dtype=np.float32)
    ret = fa(q_u16, k_u16, v_u16, is_causal=True, out=out_buf)
    assert ret is out_buf
    np.testing.assert_array_equal(out_buf, o_from_u16)

    # Empty sequence lengths
    o_empty_n = fa(
        np.empty((1, 2, 0, 64), dtype=np.uint16),
        k_u16[:1, :2],
        v_u16[:1, :2],
    )
    assert o_empty_n.shape == (1, 2, 0, 64)

    o_empty_m = fa(
        q_u16[:1, :2, :8],
        np.empty((1, 2, 0, 64), dtype=np.uint16),
        np.empty((1, 2, 0, 64), dtype=np.uint16),
    )
    assert o_empty_m.shape == (1, 2, 8, 64)
    np.testing.assert_array_equal(o_empty_m, 0.0)


# ---------------------------------------------------------------------------
# 4. Extreme logits numerical stability (no NaN / Inf overflow)
# ---------------------------------------------------------------------------


def test_bf16_flash_attention_extreme_logits_stability() -> None:
    rng = np.random.default_rng(999)
    b, h, n, m, d = 1, 4, 48, 80, 64
    v_u16 = encode_bf16_u16(
        (rng.standard_normal((b, h, m, d)) * 0.5).astype(np.float32)
    )

    fa = _cached_fa()
    for mag in (20.0, 100.0):
        q_u16 = encode_bf16_u16(
            (rng.standard_normal((b, h, n, d)) * mag).astype(np.float32)
        )
        k_u16 = encode_bf16_u16(
            (rng.standard_normal((b, h, m, d)) * mag).astype(np.float32)
        )
        for is_causal in (False, True):
            out = fa(q_u16, k_u16, v_u16, is_causal=is_causal)
            ref = _fp64_attention_ref(q_u16, k_u16, v_u16, is_causal=is_causal)
            assert np.all(np.isfinite(out)), (
                f"NaN/Inf for mag={mag}, causal={is_causal}"
            )
            assert _cos_sim(out, ref) > 0.9999
            assert float(np.max(np.abs(out.astype(np.float64) - ref))) < 3e-3

    # Custom window that leaves some rows completely unmasked and some rows empty
    q_u16 = encode_bf16_u16(rng.standard_normal((1, 2, 32, 64)).astype(np.float32))
    k_u16 = encode_bf16_u16(rng.standard_normal((1, 2, 16, 64)).astype(np.float32))
    v2_u16 = encode_bf16_u16(rng.standard_normal((1, 2, 16, 64)).astype(np.float32))
    out_win = fa(q_u16, k_u16, v2_u16, window_size=4)
    ref_win = _fp64_attention_ref(q_u16, k_u16, v2_u16, window_size=4)
    assert np.all(np.isfinite(out_win))
    # Rows i >= 19 have i - 4 + 1 = 16 >= M, so zero valid keys -> exact 0.0
    np.testing.assert_array_equal(out_win[:, :, 19:, :], 0.0)
    assert float(np.max(np.abs(out_win.astype(np.float64) - ref_win))) < 3e-3


# ---------------------------------------------------------------------------
# 5. Stdlib high-level entrypoints + composable Schedule TCB dispatch
# ---------------------------------------------------------------------------


def test_bf16_flash_attention_schedule_tcb_dispatch() -> None:
    """Composable Loopty Schedule -> verified TCB domain contract dispatch."""
    rng = np.random.default_rng(2026)
    q = encode_bf16_u16((rng.standard_normal((1, 4, 40, 64)) * 0.5).astype(np.float32))
    k = encode_bf16_u16((rng.standard_normal((1, 2, 40, 64)) * 0.5).astype(np.float32))
    v = encode_bf16_u16((rng.standard_normal((1, 2, 40, 64)) * 0.5).astype(np.float32))
    ref = _fp64_attention_ref(q, k, v, is_causal=True)

    @kernel
    def causal_attn(
        q_a: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], np.float32],
        k_a: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], np.float32],
        v_a: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], np.float32],
        scale: np.float32,
        o: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], np.float32],
    ):
        s: Arr[
            Where[b : Fin[nb], h : Fin[nh], i : Fin[n], j : Fin[n], j <= i],
            np.float32,
        ]
        for b, h, i, j in s.dom:
            s[b, h, i, j] = scale * reduce_sum(
                q_a[b, h, i, e] * k_a[b, h, j, e] for e in q_a.dom[b, h, i]
            )
        for b, h, i, e in o.dom:
            o[b, h, i, e] = reduce_sum(
                exp(s[b, h, i, j]) * v_a[b, h, j, e] for j in s.dom[b, h, i]
            ) / reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i])

    sched = Schedule(causal_attn, target="c")
    compiled = compile_c_bf16_flash_attention(schedule=sched)
    assert compiled.is_causal is True
    assert compiled.certificate is not None
    assert compiled.certificate.matched_mask == "causal"
    out_sched = compiled(q, k, v)
    assert _cos_sim(out_sched, ref) > 0.9999
    assert float(np.max(np.abs(out_sched.astype(np.float64) - ref))) < 3e-3

    # Constant V invariance (exact partition of unity from BF16-consistent l_row)
    v_const = encode_bf16_u16(np.full((1, 2, 40, 64), 1.25, dtype=np.float32))
    out_const = compiled(q, k, v_const)
    np.testing.assert_allclose(out_const, 1.25, rtol=1e-5, atol=1e-5)

    # Non-standard mask domain is refused by TCB gate
    @kernel
    def strange_mask_attn(
        q_a: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], np.float32],
        k_a: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], np.float32],
        o: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], np.float32],
    ):
        s: Arr[
            Where[b : Fin[nb], h : Fin[nh], i : Fin[n], j : Fin[n], j % 2 == 0],
            np.float32,
        ]
        for b, h, i, j in s.dom:
            s[b, h, i, j] = reduce_sum(
                q_a[b, h, i, e] * k_a[b, h, j, e] for e in q_a.dom[b, h, i]
            )
        for b, h, i, e in o.dom:
            o[b, h, i, e] = reduce_sum(s[b, h, i, j] for j in s.dom[b, h, i])

    with pytest.raises(UnsupportedTemplateLowering):
        compile_c_bf16_flash_attention(kernel=strange_mask_attn)


def test_bf16_flash_attention_sliding_window_infers_window_size() -> None:
    """Regression test for #959: sliding-window kernel without explicit window_size."""
    from loopty import Dim

    rng = np.random.default_rng(2028)
    win = 8
    q = encode_bf16_u16((rng.standard_normal((1, 2, 24, 64)) * 0.5).astype(np.float32))
    k = encode_bf16_u16((rng.standard_normal((1, 2, 24, 64)) * 0.5).astype(np.float32))
    v = encode_bf16_u16((rng.standard_normal((1, 2, 24, 64)) * 0.5).astype(np.float32))
    ref = _fp64_attention_ref(q, k, v, is_causal=True, window_size=win)

    @kernel
    def sw_attn(
        q_a: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], np.float32],
        k_a: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], np.float32],
        v_a: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], np.float32],
        scale: np.float32,
        o: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], np.float32],
    ):
        s: Arr[
            Where[
                b : Fin[nb],
                h : Fin[nh],
                i : Fin[n],
                j : Fin[n],
                i - 8 < j,
                j <= i,
            ],
            np.float32,
        ]
        for b, h, i, j in s.dom:
            s[b, h, i, j] = scale * reduce_sum(
                q_a[b, h, i, e] * k_a[b, h, j, e] for e in q_a.dom[b, h, i]
            )
        for b, h, i, e in o.dom:
            o[b, h, i, e] = reduce_sum(
                exp(s[b, h, i, j]) * v_a[b, h, j, e] for j in s.dom[b, h, i]
            ) / reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i])

    compiled = compile_c_bf16_flash_attention(kernel=sw_attn)
    assert compiled.is_causal is True
    assert compiled.window_size == win
    assert compiled.certificate is not None
    assert compiled.certificate.matched_mask == "sliding_window"
    assert compiled.certificate.mask_params["window"] == win
    assert compiled.certificate.body_verified is True
    out = compiled(q, k, v)
    assert _cos_sim(out, ref) > 0.9999
    assert float(np.max(np.abs(out.astype(np.float64) - ref))) < 3e-3

    # Symbolic window without explicit window_size refuses clearly (no AttributeError).
    w_sym = Dim("W")

    @kernel
    def sym_sw_attn(
        q_a: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], np.float32],
        k_a: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], np.float32],
        v_a: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], np.float32],
        scale: np.float32,
        o: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], np.float32],
    ):
        s: Arr[
            Where[
                b : Fin[nb],
                h : Fin[nh],
                i : Fin[n],
                j : Fin[n],
                i - w_sym < j,
                j <= i,
            ],
            np.float32,
        ]
        for b, h, i, j in s.dom:
            s[b, h, i, j] = scale * reduce_sum(
                q_a[b, h, i, e] * k_a[b, h, j, e] for e in q_a.dom[b, h, i]
            )
        for b, h, i, e in o.dom:
            o[b, h, i, e] = reduce_sum(
                exp(s[b, h, i, j]) * v_a[b, h, j, e] for j in s.dom[b, h, i]
            ) / reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i])

    with pytest.raises(UnsupportedTemplateLowering, match="window_size"):
        compile_c_bf16_flash_attention(kernel=sym_sw_attn)


def test_bf16_flash_attention_refuses_non_attention_matching_loops() -> None:
    """#960: matching loop shape with non-attention arithmetic must be refused."""
    from loopty.verify.tcb_gate import verify_template_domain_contract

    @kernel
    def quantized_dot(
        a: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], np.int8],
        b_arr: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], np.int8],
        out: Arr[Fin[nb], Fin[nh], Fin[n], Fin[n], np.int32],
    ):
        for b, h, i, j in out.dom:
            out[b, h, i, j] = reduce_sum(
                a[b, h, i, e] * b_arr[b, h, j, e] for e in a.dom[b, h, i]
            )

    # Domain-only gate honestly reports body_verified=False.
    dom_cert = verify_template_domain_contract(
        quantized_dot,
        template_name="domain_only_check",
        supported_masks=("dense",),
    )
    assert dom_cert.body_verified is False
    assert dom_cert.details["checked_scope"] == "domain_only"

    # FlashAttention template gate refuses non-attention arithmetic!
    with pytest.raises(UnsupportedTemplateLowering, match="flash_attention"):
        compile_c_bf16_flash_attention(kernel=quantized_dot)

    with pytest.raises(UnsupportedTemplateLowering, match="flash_attention"):
        verify_template_domain_contract(
            quantized_dot,
            template_name="attn_strict",
            supported_masks=("dense",),
            template_kind="flash_attention",
        )


def test_stdlib_attention_bf16_entrypoints() -> None:
    try:
        from loopty.stdlib.attention import (
            compile_c_bf16_flash_attention as stdlib_compile,
        )
        from loopty.stdlib.attention import (
            flash_attention_bf16_c,
        )
    except ImportError:
        pytest.skip("lanky lacks one_more_block needed by loopty.stdlib.attention")

    rng = np.random.default_rng(2027)
    q = encode_bf16_u16((rng.standard_normal((1, 4, 40, 64)) * 0.5).astype(np.float32))
    k = encode_bf16_u16((rng.standard_normal((1, 2, 40, 64)) * 0.5).astype(np.float32))
    v = encode_bf16_u16((rng.standard_normal((1, 2, 40, 64)) * 0.5).astype(np.float32))

    out_direct = flash_attention_bf16_c(q, k, v, is_causal=True)
    ref = _fp64_attention_ref(q, k, v, is_causal=True)
    assert _cos_sim(out_direct, ref) > 0.9999
    assert float(np.max(np.abs(out_direct.astype(np.float64) - ref))) < 3e-3
    out_compiled = stdlib_compile(is_causal=True)(q, k, v)
    np.testing.assert_array_equal(out_compiled, out_direct)
