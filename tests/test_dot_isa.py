"""Tests for ISA-aware widening dot-product IR detection, proofs, and lowering."""

from __future__ import annotations

import ctypes
import shutil
import subprocess
import sys
import time

import numpy as np
import pytest
from lanky.ledger import Status

from loopty import Arr, Dim, Fin, IllegalCast, Int4, Schedule, UInt4, kernel, reduce_sum
from loopty.backends.dot_isa import (
    DetectedDot,
    DotSpec,
    WideningDotLowering,
    check_dot_obligations,
    detect_widening_dots,
    emit_isa_dot_helper,
    lower_widening_dot,
    range_for_type,
)
from loopty.math import bit_and, rshift

M = Dim("M")
NB = Dim("NB")


# {{{ Test kernels (IR-level widening dots)


@kernel
def _q8_dot_32(
    a: Arr[M, Fin[32], np.int8],
    b: Arr[Fin[32], np.int8],
    out: Arr[M, np.int32],
):
    for i in out.dom:
        out[i] = reduce_sum(
            (np.int32(0) + a[i, k]) * (np.int32(0) + b[k]) for k in b.dom
        )


@kernel
def _q4_u4_dot_32(
    wq: Arr[M, Fin[16], np.uint8],
    xq: Arr[Fin[32], np.int8],
    out: Arr[M, np.int32],
):
    for i in out.dom:
        out[i] = reduce_sum(
            (np.int32(0) + bit_and(wq[i, k], np.uint8(15))) * (np.int32(0) + xq[k])
            + (np.int32(0) + rshift(wq[i, k], np.uint8(4)))
            * (np.int32(0) + xq[k + 16])
            for k in wq.dom[i]
        )


@kernel
def _q4_u4_dot_64(
    wq: Arr[M, Fin[32], np.uint8],
    xq: Arr[Fin[64], np.int8],
    out: Arr[M, np.int32],
):
    for i in out.dom:
        out[i] = reduce_sum(
            (np.int32(0) + bit_and(wq[i, k], np.uint8(15))) * (np.int32(0) + xq[k])
            + (np.int32(0) + rshift(wq[i, k], np.uint8(4)))
            * (np.int32(0) + xq[k + 32])
            for k in wq.dom[i]
        )


@kernel
def _q4_s4_dot_32(
    wq: Arr[M, Fin[16], np.uint8],
    xq: Arr[Fin[32], np.int8],
    out: Arr[M, np.int32],
):
    for i in out.dom:
        out[i] = reduce_sum(
            (np.int16(-8) + bit_and(wq[i, k], np.uint8(15))) * (np.int16(0) + xq[k])
            + (np.int16(-8) + rshift(wq[i, k], np.uint8(4)))
            * (np.int16(0) + xq[k + 16])
            for k in wq.dom[i]
        )


@kernel
def _fin16_dot_32(
    a: Arr[M, Fin[32], np.int8],
    b: Arr[Fin[32], Fin[16]],
    out: Arr[M, np.int32],
):
    for i in out.dom:
        out[i] = reduce_sum((np.int32(0) + a[i, k]) * b[k] for k in b.dom)


@kernel
def _batched_dot4_q4(
    wq: Arr[M, NB, Fin[4], Fin[16], np.uint8],
    xq: Arr[NB, Fin[32], np.int8],
    out: Arr[M, Fin[4], np.int32],
):
    for t, r in out.dom:
        out[t, r] = np.int32(0)
    for t, b, r in wq.dom:
        out[t, r] += reduce_sum(
            (np.int32(0) + bit_and(wq[t, b, r, j], np.uint8(15)))
            * (np.int32(0) + xq[b, j])
            + (np.int32(0) + rshift(wq[t, b, r, j], np.uint8(4)))
            * (np.int32(0) + xq[b, j + 16])
            for j in wq.dom[t, b, r]
        )


# }}}


# {{{ 1. Lazy top-level exports & type-range inference


def test_lazy_dot_isa_exports() -> None:
    import loopty.backends.dot_isa as dot_isa

    assert dot_isa.DotSpec is DotSpec
    assert dot_isa.DetectedDot is DetectedDot
    assert dot_isa.WideningDotLowering is WideningDotLowering
    assert dot_isa.check_dot_obligations is check_dot_obligations
    assert dot_isa.detect_widening_dots is detect_widening_dots
    assert dot_isa.emit_isa_dot_helper is emit_isa_dot_helper
    assert dot_isa.lower_widening_dot is lower_widening_dot

    probe = """import sys
import loopty
import loopty.backends.dot_isa
for name in (
    'DotSpec', 'DetectedDot', 'WideningDotLowering',
    'check_dot_obligations', 'detect_widening_dots',
    'emit_isa_dot_helper', 'lower_widening_dot',
):
    getattr(loopty.backends.dot_isa, name)
bad = [m for m in ('loopy', 'islpy', 'pyopencl') if m in sys.modules]
assert not bad, bad
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


def test_range_for_type_and_from_types() -> None:
    assert range_for_type(UInt4) == (0, 15)
    assert range_for_type(Int4) == (-8, 7)
    assert range_for_type(Fin[16]) == (0, 15)
    assert range_for_type(Fin[8]) == (0, 7)
    assert range_for_type(np.int8) == (-128, 127)
    assert range_for_type(np.uint8) == (0, 255)
    assert range_for_type((-127, 127)) == (-127, 127)

    spec = DotSpec.from_types(np.int8, UInt4, block_len=32, isa="wasm_relaxed_simd")
    assert spec.lhs_range == (-128, 127)
    assert spec.rhs_range == (0, 15)
    assert spec.block_len == 32
    assert spec.isa == "wasm_relaxed_simd"


# }}}


# {{{ 2. Formal range & non-overflow obligation proofs (positive + negative)


def test_obligations_decided_for_uint4_x_int8_b32_and_b64() -> None:
    # B=32 single-row & 4-row fold on Wasm Relaxed-SIMD (i16x8 intermediate)
    spec_b32 = DotSpec(
        lhs_range=(-127, 127),
        rhs_range=(0, 15),
        block_len=32,
        acc_bits=32,
        isa="wasm_relaxed_simd",
    )
    facts_32 = check_dot_obligations(spec_b32)
    assert len(facts_32) == 3
    assert all(f.status is Status.DECIDED for f in facts_32)
    by_ob = {f.provenance["obligation"]: f for f in facts_32}
    assert by_ob["u7_rhs_range"].status is Status.DECIDED
    assert by_ob["i16_no_overflow"].provenance["max_pair_sum"] == 4 * 127 * 15
    assert by_ob["acc_i32_no_overflow"].provenance["max_abs_sum"] == 32 * 127 * 15

    # 4-row fold: 16 * 127 * 15 = 30,480 <= 32,767 -> DECIDED!
    spec_b32_r4 = DotSpec(
        lhs_range=(-127, 127),
        rhs_range=(0, 15),
        block_len=32,
        acc_bits=32,
        isa="wasm_relaxed_simd",
        batch_rows=4,
    )
    facts_r4 = check_dot_obligations(spec_b32_r4)
    assert all(f.status is Status.DECIDED for f in facts_r4)
    i16_fact = next(
        f for f in facts_r4 if f.provenance["obligation"] == "i16_no_overflow"
    )
    assert i16_fact.provenance["max_pair_sum"] == 30480

    # B=64 on Wasm Relaxed-SIMD selects i32x4.relaxed_dot_add (direct int32 acc)
    spec_b64 = DotSpec.from_types(
        np.int8, UInt4, block_len=64, acc_bits=32, isa="wasm_relaxed_simd"
    )
    assert spec_b64.effective_relaxed_mode() == "i32x4"
    facts_64 = check_dot_obligations(spec_b64)
    assert all(f.status is Status.DECIDED for f in facts_64)

    # All other ISAs pass UInt4 x Int8 cleanly
    for isa in (
        "wasm_simd128",
        "x86_avx2",
        "x86_avx_vnni",
        "x86_avx512_vnni",
        "arm_neon",
        "cuda_dp4a",
    ):
        spec = DotSpec.from_types(np.int8, Fin[16], block_len=32, isa=isa)
        facts = check_dot_obligations(spec)
        assert all(f.status is Status.DECIDED for f in facts), isa


def test_obligations_refuted_with_exact_counterexample_witnesses() -> None:
    # 1. Signed rhs [-128, 127] on wasm_relaxed_simd & x86_avx_vnni -> witness rhs=-1
    for isa in ("wasm_relaxed_simd", "x86_avx_vnni", "x86_avx512_vnni"):
        spec_signed = DotSpec(
            lhs_range=(-128, 127),
            rhs_range=(-128, 127),
            block_len=32,
            acc_bits=32,
            isa=isa,
        )
        facts = check_dot_obligations(spec_signed)
        u7_fact = next(
            f for f in facts if f.provenance["obligation"] == "u7_rhs_range"
        )
        assert u7_fact.status is Status.REFUTED
        assert u7_fact.provenance["witness"] == {"rhs": -1}
        with pytest.raises(ValueError, match="refuted"):
            emit_isa_dot_helper(spec_signed, verify=True)

    # 2. Unsigned rhs > 127 on wasm_relaxed_simd -> witness rhs=128
    spec_u8 = DotSpec((-128, 127), (0, 255), block_len=32, isa="wasm_relaxed_simd")
    u7_fact = next(
        f
        for f in check_dot_obligations(spec_u8)
        if f.provenance["obligation"] == "u7_rhs_range"
    )
    assert u7_fact.status is Status.REFUTED
    assert u7_fact.provenance["witness"] == {"rhs": 128}

    # 3. Intermediate int16 overflow on Wasm i16x8 relaxed dot -> witness a=127, b=127
    spec_i16_ovf = DotSpec(
        lhs_range=(-128, 127),
        rhs_range=(0, 127),
        block_len=32,
        acc_bits=32,
        isa="wasm_relaxed_simd",
    )
    facts_ovf = check_dot_obligations(spec_i16_ovf)
    by_ob = {f.provenance["obligation"]: f for f in facts_ovf}
    assert by_ob["u7_rhs_range"].status is Status.DECIDED
    assert by_ob["i16_no_overflow"].status is Status.REFUTED
    assert by_ob["i16_no_overflow"].provenance["witness"]["a"] == 127
    assert by_ob["i16_no_overflow"].provenance["witness"]["b"] == 127

    # Also refuted on signed int8 x int8 with i16x8 mode (a=127, b=127)
    spec_s8_i16 = DotSpec(
        lhs_range=(-128, 127),
        rhs_range=(-128, 127),
        block_len=32,
        acc_bits=32,
        isa="wasm_relaxed_simd",
    )
    i16_s8 = next(
        f
        for f in check_dot_obligations(spec_s8_i16)
        if f.provenance["obligation"] == "i16_no_overflow"
    )
    assert i16_s8.status is Status.REFUTED
    assert i16_s8.provenance["witness"]["a"] == 127
    assert i16_s8.provenance["witness"]["b"] == 127

    # 4. AVX2 vpmaddubsw int16 overflow for int8 x uint8 [0, 255]
    spec_avx2_ovf = DotSpec((-128, 127), (0, 255), block_len=32, isa="x86_avx2")
    i16_avx2 = next(
        f
        for f in check_dot_obligations(spec_avx2_ovf)
        if f.provenance["obligation"] == "i16_no_overflow"
    )
    assert i16_avx2.status is Status.REFUTED
    assert i16_avx2.provenance["witness"]["a"] == 127
    assert i16_avx2.provenance["witness"]["b"] == 255

    # 5. Accumulator overflow when acc_bits=16 is too narrow for B=32 UInt4 x Int8
    spec_acc_ovf = DotSpec(
        (-128, 127), (0, 15), block_len=32, acc_bits=16, isa="wasm_simd128"
    )
    acc_fact = next(
        f
        for f in check_dot_obligations(spec_acc_ovf)
        if f.provenance["obligation"] == "acc_i16_no_overflow"
    )
    assert acc_fact.status is Status.REFUTED
    assert abs(acc_fact.provenance["witness"]["sum"]) > 32767


# }}}


# {{{ 3. IR-level detection on real Loopty kernels & Schedule.vectorize(pattern=...)


def test_detect_widening_dots_on_loopty_kernels() -> None:
    # 1. q8_dot (int8 x int8, B=32)
    d_q8 = detect_widening_dots(_q8_dot_32, isa="wasm_simd128")
    assert len(d_q8) == 1
    assert d_q8[0].spec.block_len == 32
    assert d_q8[0].spec.lhs_range == (-128, 127)
    assert d_q8[0].spec.rhs_range == (-128, 127)
    assert d_q8[0].spec.packed_nibble is False

    # 2. q4_dot (UInt4 split-half nibbles, B=32 & B=64)
    d_q4_32 = detect_widening_dots(_q4_u4_dot_32, isa="wasm_relaxed_simd")
    assert len(d_q4_32) == 1
    assert d_q4_32[0].spec.block_len == 32
    assert d_q4_32[0].spec.lhs_range == (-128, 127)
    assert d_q4_32[0].spec.rhs_range == (0, 15)
    assert d_q4_32[0].spec.packed_nibble is True
    assert d_q4_32[0].spec.nibble_bias == 0

    d_q4_64 = detect_widening_dots(_q4_u4_dot_64, isa="wasm_relaxed_simd")
    assert len(d_q4_64) == 1
    assert d_q4_64[0].spec.block_len == 64
    assert d_q4_64[0].spec.rhs_range == (0, 15)
    assert d_q4_64[0].spec.packed_nibble is True

    # 3. q4_s4_dot (signed Int4 [-8, 7] bias=-8, B=32)
    d_s4 = detect_widening_dots(_q4_s4_dot_32, isa="wasm_simd128")
    assert len(d_s4) == 1
    assert d_s4[0].spec.block_len == 32
    assert d_s4[0].spec.rhs_range == (-8, 7)
    assert d_s4[0].spec.nibble_bias == -8

    # 4. Fin[16] x int8 direct dot
    d_fin = detect_widening_dots(_fin16_dot_32, isa="x86_avx_vnni")
    assert len(d_fin) == 1
    assert d_fin[0].spec.lhs_range == (-128, 127)
    assert d_fin[0].spec.rhs_range == (0, 15)
    assert d_fin[0].spec.packed_nibble is False

    # 5. Batched 4-row packed dot4
    d_b4 = detect_widening_dots(_batched_dot4_q4, isa="wasm_relaxed_simd")
    assert len(d_b4) == 1
    assert d_b4[0].spec.block_len == 32
    assert d_b4[0].spec.batch_rows == 4
    assert d_b4[0].batch_iname is not None and d_b4[0].batch_iname.startswith("r")
    assert all(f.status is Status.DECIDED for f in check_dot_obligations(d_b4[0].spec))


def test_schedule_vectorize_pattern_verifies_obligations() -> None:
    # Verified UInt4 dot accepts pattern="wasm_relaxed_simd" and "widening_dot"
    s_ok = Schedule(_q4_u4_dot_32, target="wasm").vectorize(
        _q4_u4_dot_32.k, pattern="wasm_relaxed_simd"
    )
    assert s_ok.buildable[0]

    s_ok_c = Schedule(_q8_dot_32, target="c").vectorize(
        _q8_dot_32.k, pattern="widening_dot"
    )
    assert s_ok_c.buildable[0]

    # Signed int8 x int8 refuses wasm_relaxed_simd with IllegalCast + witness rhs=-1
    with pytest.raises(IllegalCast) as exc_info:
        Schedule(_q8_dot_32, target="wasm").vectorize(
            _q8_dot_32.k, pattern="wasm_relaxed_simd"
        )
    assert exc_info.value.witness == {"rhs": -1}


# }}}


# {{{ 4. Multi-ISA codegen across all 5 ISA targets


def test_multi_isa_codegen_across_all_targets() -> None:
    # 1. wasm_simd128
    low_w128 = lower_widening_dot(_q4_u4_dot_32, isa="wasm_simd128")
    assert low_w128.verified is True
    assert "#include <wasm_simd128.h>" in low_w128.helper_code
    assert "wasm_i32x4_dot_i16x8(" in low_w128.helper_code

    # 2. wasm_relaxed_simd (B=32 -> i16x8.relaxed_dot, B=64 -> i32x4.relaxed_dot_add)
    low_rel32 = lower_widening_dot(_q4_u4_dot_32, isa="wasm_relaxed_simd")
    assert low_rel32.verified is True
    assert "wasm_i16x8_relaxed_dot_i8x16_i7x16(" in low_rel32.helper_code

    low_rel64 = lower_widening_dot(_q4_u4_dot_64, isa="wasm_relaxed_simd")
    assert low_rel64.verified is True
    assert "wasm_i32x4_relaxed_dot_i8x16_i7x16_add(" in low_rel64.helper_code

    # 3. x86_avx2, x86_avx_vnni, x86_avx512_vnni
    low_avx2 = lower_widening_dot(_q4_u4_dot_32, isa="x86_avx2")
    assert low_avx2.verified is True
    assert "#include <immintrin.h>" in low_avx2.helper_code
    assert "_mm256_maddubs_epi16(" in low_avx2.helper_code
    assert "_mm256_madd_epi16(" in low_avx2.helper_code

    low_vnni = lower_widening_dot(_q4_u4_dot_32, isa="x86_avx_vnni")
    assert low_vnni.verified is True
    assert "_mm256_dpbusd_epi32(" in low_vnni.helper_code
    assert "_mm256_maddubs_epi16(" in low_vnni.helper_code  # portable fallback

    low_512 = lower_widening_dot(_q4_u4_dot_64, isa="x86_avx512_vnni")
    assert low_512.verified is True
    assert "_mm512_dpbusd_epi32(" in low_512.helper_code

    # 4. arm_neon (signed vdotq_s32 + unsigned vdotq_u32)
    low_neon = lower_widening_dot(_q4_u4_dot_32, isa="arm_neon")
    assert low_neon.verified is True
    assert "#include <arm_neon.h>" in low_neon.helper_code
    assert "vdotq_s32(" in low_neon.helper_code
    assert "__ARM_FEATURE_DOTPROD" in low_neon.helper_code

    code_neon_u = emit_isa_dot_helper(
        DotSpec((0, 15), (0, 15), block_len=32, isa="arm_neon")
    )
    assert "vdotq_u32(" in code_neon_u

    # 5. cuda_dp4a
    low_dp4a = lower_widening_dot(_q4_u4_dot_32, isa="cuda_dp4a")
    assert low_dp4a.verified is True
    assert "__dp4a(" in low_dp4a.helper_code
    assert "__device__ __forceinline__" in low_dp4a.helper_code


# }}}


# {{{ 5. Live compiled C AVX2 execution on host: bit-exact parity + speedup


def _host_has_avx2() -> bool:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("flags"):
                    return "avx2" in line.split()
    except OSError:
        return False
    return False


@pytest.mark.skipif(not _host_has_avx2(), reason="host CPU lacks AVX2")
def test_live_avx2_execution_bit_exact_and_faster_than_scalar(tmp_path) -> None:
    compiler = shutil.which("gcc") or shutil.which("clang")
    if compiler is None:  # pragma: no cover
        pytest.skip("no C compiler available")

    # Lower all 4 dot patterns via lower_widening_dot (proving obligations!)
    low_q4_32 = lower_widening_dot(_q4_u4_dot_32, isa="x86_avx2", include_headers=False)
    low_q4_64 = lower_widening_dot(_q4_u4_dot_64, isa="x86_avx2", include_headers=False)
    low_s4_32 = lower_widening_dot(_q4_s4_dot_32, isa="x86_avx2", include_headers=False)
    low_q8_32 = lower_widening_dot(_q8_dot_32, isa="x86_avx2", include_headers=False)
    low_vnni = lower_widening_dot(
        _q4_u4_dot_32, isa="x86_avx_vnni", include_headers=False
    )

    h_q4_32 = low_q4_32.helper_names[0]
    h_q4_64 = low_q4_64.helper_names[0]
    h_s4_32 = low_s4_32.helper_names[0]
    h_q8_32 = low_q8_32.helper_names[0]
    h_vnni = low_vnni.helper_names[0]

    # Deduplicate loopty_avx2_hsum_epi32 across helpers
    def _strip_hsum(src: str) -> str:
        marker = "static inline int32_t loopty_avx2_hsum_epi32("
        idx = src.find(marker)
        if idx < 0:
            return src
        end = src.find("\n}", idx)
        return src[:idx] + src[end + 2 :]

    c_avx2 = f"""
#include <stdint.h>
#include <immintrin.h>

{low_q4_32.helper_code}
{_strip_hsum(low_q4_64.helper_code)}
{_strip_hsum(low_s4_32.helper_code)}
{_strip_hsum(low_q8_32.helper_code)}
{_strip_hsum(low_vnni.helper_code)}

void run_q4_u4_32(int32_t m, int32_t nb, const uint8_t *wq, const int8_t *xq,
                  int32_t *out) {{
  for (int32_t i = 0; i < m; ++i) {{
    int32_t s = 0;
    for (int32_t b = 0; b < nb; ++b) {{
      s += {h_q4_32}(wq + ((int64_t)i * nb + b) * 16, xq + (int64_t)b * 32);
    }}
    out[i] = s;
  }}
}}

void run_q4_u4_64(int32_t m, int32_t nb, const uint8_t *wq, const int8_t *xq,
                  int32_t *out) {{
  for (int32_t i = 0; i < m; ++i) {{
    int32_t s = 0;
    for (int32_t b = 0; b < nb; ++b) {{
      s += {h_q4_64}(wq + ((int64_t)i * nb + b) * 32, xq + (int64_t)b * 64);
    }}
    out[i] = s;
  }}
}}

void run_q4_s4_32(int32_t m, int32_t nb, const uint8_t *wq, const int8_t *xq,
                  int32_t *out) {{
  for (int32_t i = 0; i < m; ++i) {{
    int32_t s = 0;
    for (int32_t b = 0; b < nb; ++b) {{
      s += {h_s4_32}(wq + ((int64_t)i * nb + b) * 16, xq + (int64_t)b * 32);
    }}
    out[i] = s;
  }}
}}

void run_q8_32(int32_t m, int32_t nb, const int8_t *a, const int8_t *b,
               int32_t *out) {{
  for (int32_t i = 0; i < m; ++i) {{
    int32_t s = 0;
    for (int32_t blk = 0; blk < nb; ++blk) {{
      s += {h_q8_32}(a + ((int64_t)i * nb + blk) * 32, b + (int64_t)blk * 32);
    }}
    out[i] = s;
  }}
}}

void run_vnni_fallback_32(int32_t m, int32_t nb, const uint8_t *wq, const int8_t *xq,
                          int32_t *out) {{
  for (int32_t i = 0; i < m; ++i) {{
    int32_t s = 0;
    for (int32_t b = 0; b < nb; ++b) {{
      s += {h_vnni}(wq + ((int64_t)i * nb + b) * 16, xq + (int64_t)b * 32);
    }}
    out[i] = s;
  }}
}}
"""

    c_scalar = """
#include <stdint.h>
void run_q4_u4_32_scalar(int32_t m, int32_t nb, const uint8_t *wq, const int8_t *xq,
                         int32_t *out) {
  for (int32_t i = 0; i < m; ++i) {
    int32_t s = 0;
    for (int32_t b = 0; b < nb; ++b) {
      const uint8_t *wp = wq + ((int64_t)i * nb + b) * 16;
      const int8_t *xp = xq + (int64_t)b * 32;
      for (int32_t k = 0; k < 16; ++k) {
        s += (int32_t)(wp[k] & 0x0f) * (int32_t)xp[k]
           + (int32_t)(wp[k] >> 4) * (int32_t)xp[k + 16];
      }
    }
    out[i] = s;
  }
}
"""

    avx_src = tmp_path / "dot_avx2.c"
    avx_so = tmp_path / "dot_avx2.so"
    sca_src = tmp_path / "dot_scalar.c"
    sca_so = tmp_path / "dot_scalar.so"
    avx_src.write_text(c_avx2, encoding="utf-8")
    sca_src.write_text(c_scalar, encoding="utf-8")

    r1 = subprocess.run(
        [
            compiler,
            "-O3",
            "-mavx2",
            "-shared",
            "-fPIC",
            "-o",
            str(avx_so),
            str(avx_src),
        ],
        capture_output=True,
        text=True,
    )
    assert r1.returncode == 0, r1.stderr
    r2 = subprocess.run(
        [
            compiler,
            "-O2",
            "-fno-tree-vectorize",
            "-shared",
            "-fPIC",
            "-o",
            str(sca_so),
            str(sca_src),
        ],
        capture_output=True,
        text=True,
    )
    assert r2.returncode == 0, r2.stderr

    lib_avx = ctypes.CDLL(str(avx_so))
    lib_sca = ctypes.CDLL(str(sca_so))
    u8p = ctypes.POINTER(ctypes.c_uint8)
    i8p = ctypes.POINTER(ctypes.c_int8)
    i32p = ctypes.POINTER(ctypes.c_int32)

    for name in (
        "run_q4_u4_32",
        "run_q4_u4_64",
        "run_q4_s4_32",
        "run_vnni_fallback_32",
    ):
        fn = getattr(lib_avx, name)
        fn.argtypes = [ctypes.c_int32, ctypes.c_int32, u8p, i8p, i32p]
        fn.restype = None
    lib_avx.run_q8_32.argtypes = [ctypes.c_int32, ctypes.c_int32, i8p, i8p, i32p]
    lib_avx.run_q8_32.restype = None
    lib_sca.run_q4_u4_32_scalar.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        u8p,
        i8p,
        i32p,
    ]
    lib_sca.run_q4_u4_32_scalar.restype = None

    rng = np.random.default_rng(2026)
    m, nb32 = 512, 32  # 512 x 1024
    # Include worst-case extremal values (-128, 127, 0, 15) in row 0 & 1!
    u4_vals = rng.integers(0, 16, size=(m, nb32 * 32), dtype=np.uint8)
    u4_vals[0, :] = 15
    u4_vals[1, :] = 0
    wq32 = UInt4.pack(u4_vals, mode="split_half", block_size=32)
    xq = rng.integers(-128, 128, size=(nb32 * 32,), dtype=np.int8)
    xq[:32] = -128
    xq[32:64] = 127

    ref_u4 = (u4_vals.astype(np.int32) @ xq.astype(np.int32)).astype(np.int32)

    # 1. Bit-exact parity for Q4_U4 B=32 (AVX2 + VNNI fallback)
    out_avx = np.zeros(m, dtype=np.int32)
    lib_avx.run_q4_u4_32(
        m,
        nb32,
        wq32.ctypes.data_as(u8p),
        xq.ctypes.data_as(i8p),
        out_avx.ctypes.data_as(i32p),
    )
    np.testing.assert_array_equal(out_avx, ref_u4)

    out_vnni = np.zeros(m, dtype=np.int32)
    lib_avx.run_vnni_fallback_32(
        m,
        nb32,
        wq32.ctypes.data_as(u8p),
        xq.ctypes.data_as(i8p),
        out_vnni.ctypes.data_as(i32p),
    )
    np.testing.assert_array_equal(out_vnni, ref_u4)

    # 2. Bit-exact parity for Q4_U4 B=64
    wq64 = UInt4.pack(u4_vals, mode="split_half", block_size=64)
    out_64 = np.zeros(m, dtype=np.int32)
    lib_avx.run_q4_u4_64(
        m,
        nb32 // 2,
        wq64.ctypes.data_as(u8p),
        xq.ctypes.data_as(i8p),
        out_64.ctypes.data_as(i32p),
    )
    np.testing.assert_array_equal(out_64, ref_u4)

    # 3. Bit-exact parity for Q4_S4 (Int4 [-8, 7]) B=32
    s4_vals = (u4_vals.astype(np.int32) - 8).astype(np.int8)
    wq_s4 = Int4.pack(s4_vals, mode="split_half", block_size=32)
    ref_s4 = (s4_vals.astype(np.int32) @ xq.astype(np.int32)).astype(np.int32)
    out_s4 = np.zeros(m, dtype=np.int32)
    lib_avx.run_q4_s4_32(
        m,
        nb32,
        wq_s4.ctypes.data_as(u8p),
        xq.ctypes.data_as(i8p),
        out_s4.ctypes.data_as(i32p),
    )
    np.testing.assert_array_equal(out_s4, ref_s4)

    # 4. Bit-exact parity for Q8_0 (Int8 x Int8) B=32 (including -128 * -128!)
    a8 = rng.integers(-128, 128, size=(m, nb32 * 32), dtype=np.int8)
    a8[0, :] = -128
    a8[1, :] = 127
    ref_q8 = (a8.astype(np.int32) @ xq.astype(np.int32)).astype(np.int32)
    out_q8 = np.zeros(m, dtype=np.int32)
    lib_avx.run_q8_32(
        m,
        nb32,
        a8.ctypes.data_as(i8p),
        xq.ctypes.data_as(i8p),
        out_q8.ctypes.data_as(i32p),
    )
    np.testing.assert_array_equal(out_q8, ref_q8)

    # 5. Measurable speedup of AVX2 vs scalar C
    out_sca = np.zeros(m, dtype=np.int32)
    lib_sca.run_q4_u4_32_scalar(
        m,
        nb32,
        wq32.ctypes.data_as(u8p),
        xq.ctypes.data_as(i8p),
        out_sca.ctypes.data_as(i32p),
    )
    np.testing.assert_array_equal(out_sca, ref_u4)

    iters = 40
    t0 = time.perf_counter()
    for _ in range(iters):
        lib_sca.run_q4_u4_32_scalar(
            m,
            nb32,
            wq32.ctypes.data_as(u8p),
            xq.ctypes.data_as(i8p),
            out_sca.ctypes.data_as(i32p),
        )
    dt_sca = time.perf_counter() - t0

    t0 = time.perf_counter()
    for _ in range(iters):
        lib_avx.run_q4_u4_32(
            m,
            nb32,
            wq32.ctypes.data_as(u8p),
            xq.ctypes.data_as(i8p),
            out_avx.ctypes.data_as(i32p),
        )
    dt_avx = time.perf_counter() - t0

    assert dt_avx < dt_sca, f"expected AVX2 ({dt_avx:.4f}s) < scalar ({dt_sca:.4f}s)"


# }}}
