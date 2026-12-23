# ruff: noqa: F821
"""Comprehensive tests for the permanent TCB default-deny domain-contract gate.

Covers:
1. Zero heavy top-level imports in :mod:`loopty.verify.tcb_gate` (lazy-import friendly).
2. Exact ISL set equality classification of ``"dense"``, ``"causal"``, and
   ``"sliding_window"`` (constant and symbolic window widths) — never loose
   regex or name matching.
3. Strict default-deny refusal (:class:`UnsupportedTemplateLowering`) on
   unrecognized ``Where`` constraints (``j % 2 == 0``, ``j >= i``, ``i != j``,
   ``i + j < n``, ``i == j``, ``j < i``, sub-box ``Where``), ragged ``Sigma``
   and data-dependent ragged ``Fin[cnt]`` domains, piecewise ``Union`` domains,
   and statement/reduction ``if`` guards, with exact template name, statement
   name, and offending ISL constraint in the diagnostics.
4. Mandatory negative-mask and positive-parity tests on EVERY gated backend
   ISA template:
   - ``dot_isa`` (``detect_widening_dots`` & ``lower_widening_dot`` across
     ``cuda_dp4a``, ``wasm_relaxed_simd``, ``x86_avx2``);
   - ``wasm`` (Wasm SIMD128 ``dot`` and ``kbatch`` matmul/dot template emission);
   - ``mma_tile`` (both FP16/BF16 WMMA ``16x16x16`` and FP64 DMMA ``8x8x4``).
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from loopty import (
    Arr,
    Dim,
    Fin,
    Schedule,
    Scratch,
    Sigma,
    Where,
    emit_code,
    emit_wasm_c,
    kernel,
    reduce_sum,
)
from loopty.backends.cuda.dmma import fp64_dmma_gemm_schedule
from loopty.backends.dot_isa import detect_widening_dots, lower_widening_dot
from loopty.backends.wasm import postprocess_wasm_c
from loopty.math import bit_and, exp, rshift
from loopty.verify.tcb_gate import (
    DomainContractCertificate,
    UnsupportedTemplateLowering,
    verify_template_domain_contract,
)

M = Dim("M")
NB = Dim("NB")
W_SYM = Dim("W")
GROUP = 2
WINDOW = 6


# {{{ Test kernels: canonical masks & negative masks


@kernel
def _dense_attn(
    q: Arr[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[d], np.float32],
    k: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float32],
    v: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float32],
    s: Scratch[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[n], np.float32],
    o: Arr[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[d], np.float32],
):
    for b, h, i, j in s.dom:
        s[b, h, i, j] = reduce_sum(
            q[b, h, i, e] * k[b, h // GROUP, j, e] for e in q.dom[b, h, i]
        )
    for b, h, i, e in o.dom:
        o[b, h, i, e] = reduce_sum(
            exp(s[b, h, i, j]) * v[b, h // GROUP, j, e] for j in s.dom[b, h, i]
        )


@kernel
def _causal_attn(
    q: Arr[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[d], np.float32],
    k: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float32],
    v: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float32],
    s: Scratch[
        Where[b : Fin[nb], h : Fin[GROUP * nkv], i : Fin[n], j : Fin[n], j <= i],
        np.float32,
    ],
    o: Arr[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[d], np.float32],
):
    for b, h, i, j in s.dom:
        s[b, h, i, j] = reduce_sum(
            q[b, h, i, e] * k[b, h // GROUP, j, e] for e in q.dom[b, h, i]
        )
    for b, h, i, e in o.dom:
        o[b, h, i, e] = reduce_sum(
            exp(s[b, h, i, j]) * v[b, h // GROUP, j, e] for j in s.dom[b, h, i]
        )


@kernel
def _sliding_window_attn(
    q: Arr[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[d], np.float32],
    k: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float32],
    v: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float32],
    s: Scratch[
        Where[
            b : Fin[nb],
            h : Fin[GROUP * nkv],
            i : Fin[n],
            j : Fin[n],
            i - WINDOW < j,
            j <= i,
        ],
        np.float32,
    ],
    o: Arr[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[d], np.float32],
):
    for b, h, i, j in s.dom:
        s[b, h, i, j] = reduce_sum(
            q[b, h, i, e] * k[b, h // GROUP, j, e] for e in q.dom[b, h, i]
        )
    for b, h, i, e in o.dom:
        o[b, h, i, e] = reduce_sum(
            exp(s[b, h, i, j]) * v[b, h // GROUP, j, e] for j in s.dom[b, h, i]
        )


@kernel
def _sliding_window_symbolic(
    a: Arr[Where[i : Fin[n], j : Fin[n], i - W_SYM < j, j <= i], np.float32],
    out: Arr[Fin[n], np.float32],
):
    for i in out.dom:
        out[i] = reduce_sum(a[i, j] for j in a.dom[i])


@kernel
def _redundant_dense_where(
    a: Arr[Where[i : Fin[n], j : Fin[n], j >= 0], np.float32],
    out: Arr[Fin[n], np.float32],
):
    for i in out.dom:
        out[i] = reduce_sum(a[i, j] for j in a.dom[i])


@kernel
def _sigma_causal(
    a: Arr[Sigma[i : Fin[n], Fin[i + 1]], np.float32],
    out: Arr[Fin[n], np.float32],
):
    for i in out.dom:
        out[i] = reduce_sum(a[i, j] for j in a.dom[i])


@kernel
def _sigma_noncanonical_ragged(
    a: Arr[Sigma[i : Fin[n], Fin[2 * i + 1]], np.float32],
    out: Arr[Fin[n], np.float32],
):
    for i in out.dom:
        out[i] = reduce_sum(a[i, j] for j in a.dom[i])


@kernel
def _data_ragged_cnt(
    cnt: Arr[Fin[n], Fin[m]],
    val: Arr[Fin[n], Fin[cnt], np.float32],
    out: Arr[Fin[n], np.float32],
):
    for i in out.dom:
        out[i] = reduce_sum(val[i, j] for j in val.dom[i])


@kernel
def _where_even(
    a: Arr[Where[i : Fin[n], j : Fin[n], j % 2 == 0], np.float32],
    out: Arr[Fin[n], np.float32],
):
    for i in out.dom:
        out[i] = reduce_sum(a[i, j] for j in a.dom[i])


@kernel
def _where_upper_tri(
    a: Arr[Where[i : Fin[n], j : Fin[n], j >= i], np.float32],
    out: Arr[Fin[n], np.float32],
):
    for i in out.dom:
        out[i] = reduce_sum(a[i, j] for j in a.dom[i])


@kernel
def _where_antidiag(
    a: Arr[Where[i : Fin[n], j : Fin[n], i + j < n], np.float32],
    out: Arr[Fin[n], np.float32],
):
    for i in out.dom:
        out[i] = reduce_sum(a[i, j] for j in a.dom[i])


@kernel
def _where_diagonal(
    a: Arr[Where[i : Fin[n], j : Fin[n], i == j], np.float32],
    out: Arr[Fin[n], np.float32],
):
    for i in out.dom:
        out[i] = reduce_sum(a[i, j] for j in a.dom[i])


@kernel
def _where_strict_lower(
    a: Arr[Where[i : Fin[n], j : Fin[n], j < i], np.float32],
    out: Arr[Fin[n], np.float32],
):
    for i in out.dom:
        out[i] = reduce_sum(a[i, j] for j in a.dom[i])


@kernel
def _where_subbox(
    a: Arr[Where[i : Fin[16], j : Fin[16], j < 8], np.float32],
    out: Arr[Fin[16], np.float32],
):
    for i in out.dom:
        out[i] = reduce_sum(a[i, j] for j in a.dom[i])


@kernel
def _guard_neq(
    a: Arr[Fin[n], Fin[n], np.float32],
    b: Arr[Fin[n], Fin[n], np.float32],
):
    for i, j in b.dom:
        if i != j:
            b[i, j] = a[i, j]


@kernel
def _red_guard_neq(
    a: Arr[Fin[n], Fin[n], np.float32],
    out: Arr[Fin[n], np.float32],
):
    for i in out.dom:
        out[i] = reduce_sum(a[i, j] for j in a.dom[i] if i != j)


@kernel
def _guard_causal(
    a: Arr[Fin[n], Fin[n], np.float32],
    b: Arr[Fin[n], Fin[n], np.float32],
):
    for i, j in b.dom:
        if j <= i:
            b[i, j] = a[i, j]


@kernel
def _guard_even(
    a: Arr[Fin[n], Fin[n], np.float32],
    b: Arr[Fin[n], Fin[n], np.float32],
):
    for i, j in b.dom:
        if j % 2 == 0:
            b[i, j] = a[i, j]


# }}}


# {{{ 1. Lazy import invariant


def test_tcb_gate_zero_heavy_top_level_imports() -> None:
    """Importing loopty.verify.tcb_gate must never pull in islpy/loopy/pyopencl/numpy.
    """
    probe = """import sys
import loopty.verify.tcb_gate as tg
assert hasattr(tg, "UnsupportedTemplateLowering")
assert hasattr(tg, "DomainContractCertificate")
assert hasattr(tg, "verify_template_domain_contract")
bad = [m for m in ("islpy", "loopy", "pyopencl", "numpy", "lanky") if m in sys.modules]
assert not bad, bad
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


# }}}


# {{{ 2. Exact ISL mask classification (dense / causal / sliding_window)


def test_exact_isl_classification_dense_causal_sliding_window() -> None:
    # Dense box (including semantically equivalent redundant Where[j >= 0])
    cert_dense = verify_template_domain_contract(
        _dense_attn,
        template_name="attn_template",
        supported_masks=("dense",),
    )
    assert isinstance(cert_dense, DomainContractCertificate)
    assert cert_dense.verified is True
    assert cert_dense.template_name == "attn_template"
    assert cert_dense.matched_mask == "dense"
    assert cert_dense.checked_stmts == ("S0", "S1")

    cert_equiv = verify_template_domain_contract(
        _redundant_dense_where,
        template_name="dense_box",
        supported_masks=("dense",),
    )
    assert cert_equiv.verified is True
    assert cert_equiv.matched_mask == "dense"

    # Dense kernel refused when template supports ONLY causal
    with pytest.raises(UnsupportedTemplateLowering) as exc_d:
        verify_template_domain_contract(
            _dense_attn,
            template_name="causal_only",
            supported_masks=("causal",),
        )
    assert "causal_only" in str(exc_d.value)

    # Causal attention (Where j <= i) & Sigma[i: Fin[n], Fin[i + 1]]
    cert_causal = verify_template_domain_contract(
        _causal_attn,
        template_name="flash_attn",
        supported_masks=("dense", "causal"),
        reduction_axes=("j",),
    )
    assert cert_causal.verified is True
    assert cert_causal.matched_mask == "causal"
    assert cert_causal.checked_stmts == ("S0", "S1")

    cert_sigma_causal = verify_template_domain_contract(
        _sigma_causal,
        template_name="causal_reduce",
        supported_masks=("causal",),
        reduction_axes=("j",),
    )
    assert cert_sigma_causal.verified is True
    assert cert_sigma_causal.matched_mask == "causal"

    # Causal refused when template only supports dense
    with pytest.raises(UnsupportedTemplateLowering) as exc_c:
        verify_template_domain_contract(
            _causal_attn,
            template_name="dense_only",
            supported_masks=("dense",),
        )
    assert exc_c.value.template_name == "dense_only"
    assert "dense_only" in str(exc_c.value)
    assert "S0" in str(exc_c.value)

    # Sigma[i, Fin[i + 1]] refused when dense is required
    with pytest.raises(UnsupportedTemplateLowering):
        verify_template_domain_contract(
            _sigma_causal,
            template_name="dense_only",
            supported_masks=("dense",),
        )

    # Sliding window (constant W=6 and symbolic W)
    cert_sw = verify_template_domain_contract(
        _sliding_window_attn,
        template_name="flash_attn_sw",
        supported_masks=("dense", "causal", "sliding_window"),
        reduction_axes=("j",),
    )
    assert cert_sw.verified is True
    assert cert_sw.matched_mask == "sliding_window"
    assert cert_sw.details["mask_meta"]["window"] == WINDOW

    cert_sw_sym = verify_template_domain_contract(
        _sliding_window_symbolic,
        template_name="flash_attn_sw_sym",
        supported_masks=("sliding_window",),
        reduction_axes=("j",),
    )
    assert cert_sw_sym.verified is True
    assert cert_sw_sym.matched_mask == "sliding_window"
    assert cert_sw_sym.details["mask_meta"]["window"] == "W"

    # Sliding window refused when template only supports dense + causal
    with pytest.raises(UnsupportedTemplateLowering) as exc_sw:
        verify_template_domain_contract(
            _sliding_window_attn,
            template_name="causal_attn",
            supported_masks=("dense", "causal"),
        )
    assert "causal_attn" in str(exc_sw.value)
    assert "sliding_window" in str(exc_sw.value)


# }}}


# {{{ 3. Default-deny refusal of unrecognized Where masks, ragged Sigma, and guards


@pytest.mark.parametrize(
    "bad_kernel,label",
    [
        (_where_even, "j % 2 == 0"),
        (_where_upper_tri, "j >= i"),
        (_where_antidiag, "i + j < n"),
        (_where_diagonal, "i == j"),
        (_where_strict_lower, "j < i"),
        (_where_subbox, "sub-box j < 8"),
        (_sigma_noncanonical_ragged, "Sigma[i, 2*i+1]"),
        (_data_ragged_cnt, "data-dependent ragged Fin[cnt]"),
        (_guard_neq, "if i != j"),
        (_red_guard_neq, "reduction if i != j"),
        (_guard_even, "if j % 2 == 0"),
        (_guard_causal, "if j <= i (allow_guards=False)"),
    ],
)
def test_default_deny_refuses_unrecognized_masks_and_guards(
    bad_kernel, label: str
) -> None:
    """Unrecognized Where constraints, ragged bounds, and guards must fail loudly."""
    with pytest.raises(UnsupportedTemplateLowering) as exc_info:
        verify_template_domain_contract(
            bad_kernel,
            template_name="strict_template",
            supported_masks=("dense", "causal", "sliding_window"),
            allow_guards=False,
        )
    err = exc_info.value
    msg = str(err)
    assert err.template_name == "strict_template", label
    assert "strict_template" in msg, label
    assert err.stmt_id, f"missing stmt_id for {label}: {msg}"
    assert err.constraint, f"missing offending ISL/guard constraint for {label}: {msg}"


def test_allow_guards_semantics() -> None:
    # Affine causal guard allowed ONLY when allow_guards=True and causal supported
    cert = verify_template_domain_contract(
        _guard_causal,
        template_name="guarded_causal",
        supported_masks=("causal",),
        allow_guards=True,
    )
    assert cert.verified is True
    assert cert.matched_mask == "causal"

    # Unnarrowed guard (i != j) STILL refused even when allow_guards=True
    with pytest.raises(UnsupportedTemplateLowering):
        verify_template_domain_contract(
            _guard_neq,
            template_name="guarded_any",
            supported_masks=("dense", "causal", "sliding_window"),
            allow_guards=True,
        )
    with pytest.raises(UnsupportedTemplateLowering):
        verify_template_domain_contract(
            _red_guard_neq,
            template_name="guarded_any",
            supported_masks=("dense", "causal", "sliding_window"),
            allow_guards=True,
        )

    # Non-canonical affine guard (j % 2 == 0) STILL refused even when allow_guards=True
    with pytest.raises(UnsupportedTemplateLowering):
        verify_template_domain_contract(
            _guard_even,
            template_name="guarded_any",
            supported_masks=("dense", "causal", "sliding_window"),
            allow_guards=True,
        )


# }}}


# {{{ 4. Backend template gate #1: dot_isa (dp4a / relaxed_dot / AVX2)


@kernel
def _dot_dense_q8(
    a: Arr[M, Fin[32], np.int8],
    b: Arr[Fin[32], np.int8],
    out: Arr[M, np.int32],
):
    for i in out.dom:
        out[i] = reduce_sum(
            (np.int32(0) + a[i, k]) * (np.int32(0) + b[k]) for k in b.dom
        )


@kernel
def _dot_dense_q4(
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
def _dot_masked_even_k(
    a: Arr[Where[i : Fin[M], k : Fin[32], k % 2 == 0], np.int8],
    b: Arr[Fin[32], np.int8],
    out: Arr[M, np.int32],
):
    for i in out.dom:
        out[i] = reduce_sum(
            (np.int32(0) + a[i, k]) * (np.int32(0) + b[k]) for k in a.dom[i]
        )


@kernel
def _dot_masked_red_if(
    a: Arr[M, Fin[32], np.int8],
    b: Arr[Fin[32], np.int8],
    out: Arr[M, np.int32],
):
    for i in out.dom:
        out[i] = reduce_sum(
            (np.int32(0) + a[i, k]) * (np.int32(0) + b[k])
            for k in b.dom
            if k % 2 == 0
        )


@kernel
def _dot_guarded_stmt(
    a: Arr[M, Fin[32], np.int8],
    b: Arr[Fin[32], np.int8],
    out: Arr[M, np.int32],
):
    for i in out.dom:
        if i % 2 == 0:
            out[i] = reduce_sum(
                (np.int32(0) + a[i, k]) * (np.int32(0) + b[k]) for k in b.dom
            )


@kernel
def _dot_masked_outer_causal(
    a: Arr[Where[i : Fin[M], b : Fin[NB], k : Fin[32], b <= i], np.int8],
    x: Arr[Fin[NB], Fin[32], np.int8],
    out: Arr[M, np.int32],
):
    for i in out.dom:
        out[i] = np.int32(0)
        for b in a.dom[i]:
            out[i] += reduce_sum(
                (np.int32(0) + a[i, b, k]) * (np.int32(0) + x[b, k])
                for k in a.dom[i, b]
            )


def test_dot_isa_gate_positive_and_negative_masks() -> None:
    """dot_isa lowers dense dots cleanly and refuses masked/guarded dots loudly."""
    # Positive: dense kernels pass across cuda_dp4a, x86_avx2, wasm_relaxed_simd
    low_dp4a = lower_widening_dot(_dot_dense_q8, isa="cuda_dp4a")
    assert low_dp4a.verified is True
    assert "__dp4a(" in low_dp4a.helper_code

    low_avx2 = lower_widening_dot(_dot_dense_q8, isa="x86_avx2")
    assert low_avx2.verified is True
    assert "_mm256_madd_epi16(" in low_avx2.helper_code

    low_rel = lower_widening_dot(_dot_dense_q4, isa="wasm_relaxed_simd")
    assert low_rel.verified is True
    assert "wasm_i16x8_relaxed_dot_i8x16_i7x16(" in low_rel.helper_code

    # Negative: every masked/guarded dot kernel is refused on every ISA,
    # even with verify=False (permanent TCB gate cannot be bypassed!).
    for bad in (
        _dot_masked_even_k,
        _dot_masked_red_if,
        _dot_guarded_stmt,
        _dot_masked_outer_causal,
    ):
        for isa in ("cuda_dp4a", "x86_avx2", "wasm_relaxed_simd"):
            with pytest.raises(UnsupportedTemplateLowering) as exc_l:
                lower_widening_dot(bad, isa=isa, verify=False)
            assert f"dot_isa:{isa}" in str(exc_l.value)

            with pytest.raises(UnsupportedTemplateLowering) as exc_d:
                detect_widening_dots(bad, isa=isa)
            assert f"dot_isa:{isa}" in str(exc_d.value)

    # Schedule.vectorize(..., pattern="widening_dot") also refuses masked dot
    with pytest.raises(UnsupportedTemplateLowering):
        Schedule(_dot_masked_even_k, target="c").vectorize(
            _dot_masked_even_k.k, pattern="widening_dot"
        )


# }}}


# {{{ 5. Backend template gate #2: wasm (SIMD dot & kbatch matmul)


@kernel
def _wasm_q8_dot_dense(
    a: Arr[M, NB, Fin[32], np.int8],
    x: Arr[NB, Fin[32], np.int8],
    out: Arr[M, np.int32],
):
    for i in out.dom:
        out[i] = np.int32(0)
        for b in x.dom:
            out[i] += reduce_sum(
                (np.int32(0) + a[i, b, k]) * (np.int32(0) + x[b, k])
                for k in x.dom[b]
            )


@kernel
def _wasm_q8_kbatch_dense(
    w_q: Arr[Fin[m4], Fin[nb], Fin[4], Fin[32], np.int8],
    w_scale: Arr[Fin[m4], Fin[nb], Fin[4], np.float32],
    x_q: Arr[Fin[nb], Fin[nt], Fin[32], np.int8],
    x_scale: Arr[Fin[nb], Fin[nt], np.float32],
    out: Arr[Fin[m4], Fin[nt], Fin[4], np.float32],
):
    for t0, p0, r0 in out.dom:
        out[t0, p0, r0] = np.float32(0.0)
    for t in w_scale.dom:
        for b in w_scale.dom[t]:
            for p in x_scale.dom[b]:
                for r in w_scale.dom[t, b]:
                    out[t, p, r] += (
                        w_scale[t, b, r]
                        * x_scale[b, p]
                        * reduce_sum(
                            (np.int32(0) + w_q[t, b, r, j])
                            * (np.int32(0) + x_q[b, p, j])
                            for j in w_q.dom[t, b, r]
                        )
                    )


@kernel
def _wasm_q8_kbatch_masked_where(
    w_q: Arr[Fin[m4], Fin[nb], Fin[4], Fin[32], np.int8],
    w_scale: Arr[Where[t : Fin[m4], b : Fin[nb], r : Fin[4], b <= t], np.float32],
    x_q: Arr[Fin[nb], Fin[nt], Fin[32], np.int8],
    x_scale: Arr[Fin[nb], Fin[nt], np.float32],
    out: Arr[Fin[m4], Fin[nt], Fin[4], np.float32],
):
    for t0, p0, r0 in out.dom:
        out[t0, p0, r0] = np.float32(0.0)
    for t in w_scale.dom:
        for b in w_scale.dom[t]:
            for p in x_scale.dom[b]:
                for r in w_scale.dom[t, b]:
                    out[t, p, r] += (
                        w_scale[t, b, r]
                        * x_scale[b, p]
                        * reduce_sum(
                            (np.int32(0) + w_q[t, b, r, j])
                            * (np.int32(0) + x_q[b, p, j])
                            for j in w_q.dom[t, b, r]
                        )
                    )


@kernel
def _wasm_q8_kbatch_masked_even_t(
    w_q: Arr[Fin[m4], Fin[nb], Fin[4], Fin[32], np.int8],
    w_scale: Arr[Where[t : Fin[m4], b : Fin[nb], r : Fin[4], t % 2 == 0], np.float32],
    x_q: Arr[Fin[nb], Fin[nt], Fin[32], np.int8],
    x_scale: Arr[Fin[nb], Fin[nt], np.float32],
    out: Arr[Fin[m4], Fin[nt], Fin[4], np.float32],
):
    for t0, p0, r0 in out.dom:
        out[t0, p0, r0] = np.float32(0.0)
    for t in w_scale.dom:
        for b in w_scale.dom[t]:
            for p in x_scale.dom[b]:
                for r in w_scale.dom[t, b]:
                    out[t, p, r] += (
                        w_scale[t, b, r]
                        * x_scale[b, p]
                        * reduce_sum(
                            (np.int32(0) + w_q[t, b, r, j])
                            * (np.int32(0) + x_q[b, p, j])
                            for j in w_q.dom[t, b, r]
                        )
                    )


@kernel
def _wasm_q8_kbatch_guarded_neq(
    w_q: Arr[Fin[m4], Fin[nb], Fin[4], Fin[32], np.int8],
    w_scale: Arr[Fin[m4], Fin[nb], Fin[4], np.float32],
    x_q: Arr[Fin[nb], Fin[nt], Fin[32], np.int8],
    x_scale: Arr[Fin[nb], Fin[nt], np.float32],
    out: Arr[Fin[m4], Fin[nt], Fin[4], np.float32],
):
    for t0, p0, r0 in out.dom:
        out[t0, p0, r0] = np.float32(0.0)
    for t in w_scale.dom:
        for b in w_scale.dom[t]:
            if b != t:
                for p in x_scale.dom[b]:
                    for r in w_scale.dom[t, b]:
                        out[t, p, r] += (
                            w_scale[t, b, r]
                            * x_scale[b, p]
                            * reduce_sum(
                                (np.int32(0) + w_q[t, b, r, j])
                                * (np.int32(0) + x_q[b, p, j])
                                for j in w_q.dom[t, b, r]
                            )
                        )


@kernel
def _wasm_q8_kbatch_guarded_even(
    w_q: Arr[Fin[m4], Fin[nb], Fin[4], Fin[32], np.int8],
    w_scale: Arr[Fin[m4], Fin[nb], Fin[4], np.float32],
    x_q: Arr[Fin[nb], Fin[nt], Fin[32], np.int8],
    x_scale: Arr[Fin[nb], Fin[nt], np.float32],
    out: Arr[Fin[m4], Fin[nt], Fin[4], np.float32],
):
    for t0, p0, r0 in out.dom:
        out[t0, p0, r0] = np.float32(0.0)
    for t in w_scale.dom:
        for b in w_scale.dom[t]:
            if b % 2 == 0:
                for p in x_scale.dom[b]:
                    for r in w_scale.dom[t, b]:
                        out[t, p, r] += (
                            w_scale[t, b, r]
                            * x_scale[b, p]
                            * reduce_sum(
                                (np.int32(0) + w_q[t, b, r, j])
                                * (np.int32(0) + x_q[b, p, j])
                                for j in w_q.dom[t, b, r]
                            )
                        )


@kernel
def _wasm_scalar_masked_copy(
    a: Arr[Where[i : Fin[n], j : Fin[n], j <= i], np.float32],
    out: Arr[Fin[n], np.float32],
):
    for i in out.dom:
        out[i] = reduce_sum(a[i, j] for j in a.dom[i])


def test_wasm_simd_dot_and_kbatch_gate_positive_and_negative_masks() -> None:
    """Wasm SIMD dot/kbatch accepts dense kernels and refuses Where/guarded ones."""
    # Positive 1: dense 32-el Q8 dot emits loopty_wasm_dot_i8_32
    c_dot = emit_wasm_c(_wasm_q8_dot_dense, simd128=True)
    assert "loopty_wasm_dot_i8_32(" in c_dot

    # Positive 2: dense 4-row batched Q8 GEMM emits kbatch template
    sched_kbatch = Schedule(_wasm_q8_kbatch_dense, target="wasm").unroll(
        _wasm_q8_kbatch_dense.r
    )
    c_kbatch = emit_wasm_c(sched_kbatch, simd128=True)
    assert "loopty_wasm_dot4_i8_32_kbatch(" in c_kbatch

    # Negative 1: Where-masked outer causal dot refuses dense Wasm SIMD dot template
    with pytest.raises(UnsupportedTemplateLowering) as exc_dot:
        emit_wasm_c(_dot_masked_outer_causal, simd128=True)
    assert "wasm_simd_dot" in str(exc_dot.value)

    # Negative 2: Where-masked kbatch kernels refused loudly (both raw & unrolled)
    with pytest.raises(UnsupportedTemplateLowering) as exc_kb:
        emit_wasm_c(_wasm_q8_kbatch_masked_where, simd128=True)
    assert "wasm_" in str(exc_kb.value)

    sched_masked_where = Schedule(
        _wasm_q8_kbatch_masked_where, target="wasm"
    ).unroll(_wasm_q8_kbatch_masked_where.r)
    with pytest.raises(UnsupportedTemplateLowering) as exc_kb_u:
        emit_wasm_c(sched_masked_where, simd128=True)
    assert "wasm_" in str(exc_kb_u.value)

    sched_masked_even = Schedule(
        _wasm_q8_kbatch_masked_even_t, target="wasm"
    ).unroll(_wasm_q8_kbatch_masked_even_t.r)
    with pytest.raises(UnsupportedTemplateLowering) as exc_kb_e:
        emit_wasm_c(sched_masked_even, simd128=True)
    assert "wasm_kbatch" in str(exc_kb_e.value)

    # Negative 3: Guarded kbatch kernels never emit unmasked dense SIMD templates
    c_guarded_neq = emit_wasm_c(_wasm_q8_kbatch_guarded_neq, simd128=True)
    assert "loopty_wasm_dot" not in c_guarded_neq
    assert "b != t" in c_guarded_neq

    c_guarded_even = emit_wasm_c(_wasm_q8_kbatch_guarded_even, simd128=True)
    assert "loopty_wasm_dot" not in c_guarded_even
    assert "b % 2 == 0" in c_guarded_even

    # Negative 4: Direct postprocess_wasm_c with kbatch body + masked term
    synthetic_kbatch_c = (
        "void masked_kbatch("
        "int8_t const *__restrict__ w_q, "
        "float const *__restrict__ w_scale, "
        "int8_t const *__restrict__ x_q, "
        "float const *__restrict__ x_scale, "
        "float *__restrict__ out, "
        "int32_t nb, int32_t nt)\n"
        "{\n"
        "  for (int32_t b = 0; b <= -1 + nb; ++b)\n"
        "    loopty_wasm_dot4_i8_32_batch("
        "&(w_q[128 * b]), &(w_scale[4 * b]), &(x_q[32 * nt * b]), "
        "&(x_scale[nt * b]), &(out[0]), (int32_t)(nt));\n"
        "}\n"
    )
    with pytest.raises(UnsupportedTemplateLowering) as exc_pp:
        postprocess_wasm_c(
            synthetic_kbatch_c,
            term=_wasm_q8_kbatch_masked_where.term,
            simd128=True,
        )
    assert "wasm_kbatch" in str(exc_pp.value)

    # General non-template masked Wasm kernel still emits valid masked C cleanly
    c_general = emit_wasm_c(_wasm_scalar_masked_copy, simd128=True)
    assert "loopty_wasm_dot" not in c_general
    assert "void _wasm_scalar_masked_copy(" in c_general


# }}}


# {{{ 6. Backend template gate #3: mma_tile (FP16/BF16 WMMA & FP64 DMMA)


@kernel
def _gemm_f16_dense(
    a: Arr[Fin[m], Fin[k], np.float16],
    b: Arr[Fin[k], Fin[n], np.float16],
    c: Arr[Fin[m], Fin[n], np.float32],
):
    for i, j in c.dom:
        c[i, j] = reduce_sum(a[i, r] * b[r, j] for r in a.dom[i])


@kernel
def _gemm_f16_masked_causal(
    a: Arr[Fin[m], Fin[k], np.float16],
    b: Arr[Fin[k], Fin[n], np.float16],
    c: Arr[Where[i : Fin[m], j : Fin[n], j <= i], np.float32],
):
    for i, j in c.dom:
        c[i, j] = reduce_sum(a[i, r] * b[r, j] for r in a.dom[i])


@kernel
def _gemm_f16_masked_even(
    a: Arr[Fin[m], Fin[k], np.float16],
    b: Arr[Fin[k], Fin[n], np.float16],
    c: Arr[Where[i : Fin[m], j : Fin[n], j % 2 == 0], np.float32],
):
    for i, j in c.dom:
        c[i, j] = reduce_sum(a[i, r] * b[r, j] for r in a.dom[i])


@kernel
def _gemm_f16_masked_red_even(
    a: Arr[Fin[m], Fin[k], np.float16],
    b: Arr[Fin[k], Fin[n], np.float16],
    c: Arr[Fin[m], Fin[n], np.float32],
):
    for i, j in c.dom:
        c[i, j] = reduce_sum(
            a[i, r] * b[r, j] for r in a.dom[i] if r % 2 == 0
        )


@kernel
def _gemm_f16_guarded_neq(
    a: Arr[Fin[m], Fin[k], np.float16],
    b: Arr[Fin[k], Fin[n], np.float16],
    c: Arr[Fin[m], Fin[n], np.float32],
):
    for i, j in c.dom:
        if i != j:
            c[i, j] = reduce_sum(a[i, r] * b[r, j] for r in a.dom[i])


@kernel
def _gemm_f64_dense(
    a: Arr[Fin[m], Fin[k], np.float64],
    b: Arr[Fin[k], Fin[n], np.float64],
    c: Arr[Fin[m], Fin[n], np.float64],
):
    for i, j in c.dom:
        c[i, j] = reduce_sum(a[i, r] * b[r, j] for r in a.dom[i])


@kernel
def _gemm_f64_masked_causal(
    a: Arr[Fin[m], Fin[k], np.float64],
    b: Arr[Fin[k], Fin[n], np.float64],
    c: Arr[Where[i : Fin[m], j : Fin[n], j <= i], np.float64],
):
    for i, j in c.dom:
        c[i, j] = reduce_sum(a[i, r] * b[r, j] for r in a.dom[i])


@kernel
def _gemm_f64_masked_even(
    a: Arr[Fin[m], Fin[k], np.float64],
    b: Arr[Fin[k], Fin[n], np.float64],
    c: Arr[Where[i : Fin[m], j : Fin[n], j % 2 == 0], np.float64],
):
    for i, j in c.dom:
        c[i, j] = reduce_sum(a[i, r] * b[r, j] for r in a.dom[i])


@kernel
def _gemm_f64_sigma(
    a: Arr[Fin[m], Fin[k], np.float64],
    b: Arr[Fin[k], Fin[m], np.float64],
    c: Arr[Sigma[i : Fin[m], Fin[i + 1]], np.float64],
):
    for i, j in c.dom:
        c[i, j] = reduce_sum(a[i, r] * b[r, j] for r in a.dom[i])


@kernel
def _batched_gemm_f64_masked(
    a: Arr[Fin[nb], Fin[m], Fin[k], np.float64],
    b: Arr[Fin[nb], Fin[k], Fin[n], np.float64],
    c: Arr[Where[bx : Fin[nb], i : Fin[m], j : Fin[n], j <= i], np.float64],
):
    for bx, i, j in c.dom:
        c[bx, i, j] = reduce_sum(a[bx, i, r] * b[bx, r, j] for r in a.dom[bx, i])


def test_mma_tile_fp16_wmma_gate_positive_and_negative_masks() -> None:
    """FP16/BF16 WMMA accepts dense GEMM and refuses Where/guarded contractions."""
    # Positive: dense FP16 & BF16 WMMA pass cleanly
    sched_f16 = (
        Schedule(_gemm_f16_dense, target="cuda:sm_80")
        .assume(_gemm_f16_dense.m % 16 == 0)
        .assume(_gemm_f16_dense.n % 16 == 0)
        .assume(_gemm_f16_dense.k % 16 == 0)
        .mma_tile(_gemm_f16_dense.c, m=16, n=16, k=16, dtype="float16")
    )
    assert sched_f16.buildable[0], sched_f16.buildable[1]
    assert "wmma::mma_sync" in emit_code(sched_f16)

    sched_bf16 = (
        Schedule(_gemm_f16_dense, target="cuda:sm_80")
        .assume(_gemm_f16_dense.m % 16 == 0)
        .assume(_gemm_f16_dense.n % 16 == 0)
        .assume(_gemm_f16_dense.k % 16 == 0)
        .mma_tile(_gemm_f16_dense.c, m=16, n=16, k=16, dtype="bfloat16")
    )
    assert sched_bf16.buildable[0], sched_bf16.buildable[1]

    # Negative: every masked/guarded FP16 contraction raises UnsupportedTemplateLowering
    for bad_knl in (
        _gemm_f16_masked_causal,
        _gemm_f16_masked_even,
        _gemm_f16_masked_red_even,
        _gemm_f16_guarded_neq,
    ):
        with pytest.raises(UnsupportedTemplateLowering) as exc_info:
            (
                Schedule(bad_knl, target="cuda:sm_80")
                .assume(bad_knl.m % 16 == 0)
                .assume(bad_knl.n % 16 == 0)
                .assume(bad_knl.k % 16 == 0)
                .mma_tile(bad_knl.c, m=16, n=16, k=16, dtype="float16")
            )
        assert "mma_tile:float16_16x16x16" in str(exc_info.value)


def test_mma_tile_fp64_dmma_gate_positive_and_negative_masks() -> None:
    """FP64 DMMA accepts dense 2D/3D GEMM and refuses Where/Sigma contractions."""
    # Positive: dense FP64 DMMA passes cleanly
    sched_f64 = (
        Schedule(_gemm_f64_dense, target="cuda:sm_90a")
        .assume(_gemm_f64_dense.m % 8 == 0)
        .assume(_gemm_f64_dense.n % 8 == 0)
        .assume(_gemm_f64_dense.k % 4 == 0)
        .mma_tile(_gemm_f64_dense.c, dtype=np.float64)
    )
    assert sched_f64.buildable[0], sched_f64.buildable[1]
    assert "wmma::fragment<wmma::matrix_a, 8, 8, 4, double" in emit_code(sched_f64)

    # Negative 1: Where causal, Where parity, batched Where causal
    for bad_knl in (
        _gemm_f64_masked_causal,
        _gemm_f64_masked_even,
        _batched_gemm_f64_masked,
    ):
        with pytest.raises(UnsupportedTemplateLowering) as exc_info:
            (
                Schedule(bad_knl, target="cuda:sm_90a")
                .assume(bad_knl.m % 8 == 0)
                .assume(bad_knl.n % 8 == 0)
                .assume(bad_knl.k % 4 == 0)
                .mma_tile(bad_knl.c, dtype=np.float64)
            )
        assert "mma_tile:float64_8x8x4" in str(exc_info.value)

    # Negative 2: Sigma lower-triangle FP64 GEMM
    with pytest.raises(UnsupportedTemplateLowering) as exc_sig:
        (
            Schedule(_gemm_f64_sigma, target="cuda:sm_90a")
            .assume(_gemm_f64_sigma.m % 8 == 0)
            .assume(_gemm_f64_sigma.k % 4 == 0)
            .mma_tile(_gemm_f64_sigma.c, dtype=np.float64)
        )
    assert "mma_tile:float64_8x8x4" in str(exc_sig.value)

    # Negative 3: fp64_dmma_gemm_schedule helper also refuses masked GEMM loudly
    with pytest.raises(UnsupportedTemplateLowering):
        fp64_dmma_gemm_schedule(_gemm_f64_masked_causal, arch="sm_90a")


# }}}
