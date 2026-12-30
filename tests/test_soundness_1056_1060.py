# SPDX-License-Identifier: MIT
# ruff: noqa: F821
"""Regression tests for soundness issues #1056 and #1060."""

from __future__ import annotations

import numpy as np
import pytest

from loopty import (
    Arr,
    Complex,
    Fin,
    Real,
    Schedule,
    StageBundle,
    Where,
    dims,
    kernel,
    reduce_max,
    reduce_sum,
)
from loopty.backends.c_isa_simd import (
    compile_c_bf16_flash_attention,
    decode_bf16_u16,
    encode_bf16_u16,
)
from loopty.backends.c_isa_simd.ozaki_gemm import detect_c_ozaki_fp64_gemm
from loopty.ir.lir import (
    F64,
    I64,
    LIRBinary,
    LIRConst,
    LIRFor,
    LIRKernel,
    LIRLoad,
    LIRParam,
    LIRStore,
    LIRVar,
    emit_c,
)
from loopty.ir.lir._c_ident import build_lir_c_ident_map
from loopty.math import exp, exp2, sqrt
from loopty.verify.tcb_gate import (
    UnsupportedTemplateLowering,
    verify_template_domain_contract,
)

nb, nh, n, d = dims("nb nh n d")
F32 = np.float32


# ---------------------------------------------------------------------------
# Issue #1056: compile_c_bf16_flash_attention strict body verification
# ---------------------------------------------------------------------------


def _make_signed_attention(sign: int | float):
    @kernel
    def attn(
        q: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
        k: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
        v: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
        scale: F32,
        o: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
    ):
        s: Arr[Fin[nb], Fin[nh], Fin[n], Fin[n], F32]
        for b, h, i, j in s.dom:
            s[b, h, i, j] = (
                sign
                * scale
                * reduce_sum(q[b, h, i, e] * k[b, h, j, e] for e in q.dom[b, h, i])
            )
        for b, h, i, e in o.dom:
            o[b, h, i, e] = reduce_sum(
                exp(s[b, h, i, j]) * v[b, h, j, e] for j in s.dom[b, h, i]
            ) / reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i])

    return attn


def test_1056_verbatim_repro_accepts_plus_one_and_refuses_minus_one() -> None:
    """Verbatim #1056 reproducer: sign=+1 verified accurately, sign=-1 refused."""
    rng = np.random.default_rng(3)
    q, k, v = (
        decode_bf16_u16(
            encode_bf16_u16(rng.standard_normal((1, 2, 12, 16)).astype(F32))
        )
        for _ in range(3)
    )
    s = np.einsum("bhie,bhje->bhij", q, k) / np.sqrt(16)
    w = np.exp(s)
    want = np.einsum("bhij,bhje->bhie", w / w.sum(-1, keepdims=True), v)

    f_pos = compile_c_bf16_flash_attention(schedule=Schedule(_make_signed_attention(1)))
    assert f_pos.certificate is not None
    assert f_pos.certificate.body_verified is True
    got = f_pos(*(encode_bf16_u16(a) for a in (q, k, v)))
    assert float(np.abs(got - want).max()) < 5e-3

    # sign=-1 MUST be refused — never accepted with body_verified=True!
    with pytest.raises(UnsupportedTemplateLowering, match="flash_attention"):
        compile_c_bf16_flash_attention(schedule=Schedule(_make_signed_attention(-1)))


def test_1056_refuses_mutated_attention_formulas() -> None:
    """Refuse modified scale, scores squared, outer terms, missing exp, wrong axes."""
    # 1. Scores times 3
    with pytest.raises(UnsupportedTemplateLowering):
        compile_c_bf16_flash_attention(schedule=Schedule(_make_signed_attention(3)))

    # 2. Scores squared
    @kernel
    def attn_scores_sq(
        q: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
        k: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
        v: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
        scale: F32,
        o: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
    ):
        s: Arr[Fin[nb], Fin[nh], Fin[n], Fin[n], F32]
        for b, h, i, j in s.dom:
            s[b, h, i, j] = (
                scale
                * reduce_sum(q[b, h, i, e] * k[b, h, j, e] for e in q.dom[b, h, i])
            ) ** 2
        for b, h, i, e in o.dom:
            o[b, h, i, e] = reduce_sum(
                exp(s[b, h, i, j]) * v[b, h, j, e] for j in s.dom[b, h, i]
            ) / reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i])

    # 3. Outer affine transform: 1 + 2 * out
    @kernel
    def attn_affine_out(
        q: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
        k: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
        v: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
        scale: F32,
        o: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
    ):
        s: Arr[Fin[nb], Fin[nh], Fin[n], Fin[n], F32]
        for b, h, i, j in s.dom:
            s[b, h, i, j] = scale * reduce_sum(
                q[b, h, i, e] * k[b, h, j, e] for e in q.dom[b, h, i]
            )
        for b, h, i, e in o.dom:
            o[b, h, i, e] = 1.0 + 2.0 * (
                reduce_sum(exp(s[b, h, i, j]) * v[b, h, j, e] for j in s.dom[b, h, i])
                / reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i])
            )

    # 4. Missing exp
    @kernel
    def attn_no_exp(
        q: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
        k: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
        v: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
        scale: F32,
        o: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
    ):
        s: Arr[Fin[nb], Fin[nh], Fin[n], Fin[n], F32]
        for b, h, i, j in s.dom:
            s[b, h, i, j] = scale * reduce_sum(
                q[b, h, i, e] * k[b, h, j, e] for e in q.dom[b, h, i]
            )
        for b, h, i, e in o.dom:
            o[b, h, i, e] = reduce_sum(
                s[b, h, i, j] * v[b, h, j, e] for j in s.dom[b, h, i]
            ) / reduce_sum(s[b, h, i, j] for j in s.dom[b, h, i])

    # 5. exp2 instead of natural exp
    @kernel
    def attn_exp2(
        q: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
        k: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
        v: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
        scale: F32,
        o: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
    ):
        s: Arr[Fin[nb], Fin[nh], Fin[n], Fin[n], F32]
        for b, h, i, j in s.dom:
            s[b, h, i, j] = scale * reduce_sum(
                q[b, h, i, e] * k[b, h, j, e] for e in q.dom[b, h, i]
            )
        for b, h, i, e in o.dom:
            o[b, h, i, e] = reduce_sum(
                exp2(s[b, h, i, j]) * v[b, h, j, e] for j in s.dom[b, h, i]
            ) / reduce_sum(exp2(s[b, h, i, j]) for j in s.dom[b, h, i])

    # 6. Extra term in denominator (+ 1.0)
    @kernel
    def attn_extra_den(
        q: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
        k: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
        v: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
        scale: F32,
        o: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
    ):
        s: Arr[Fin[nb], Fin[nh], Fin[n], Fin[n], F32]
        for b, h, i, j in s.dom:
            s[b, h, i, j] = scale * reduce_sum(
                q[b, h, i, e] * k[b, h, j, e] for e in q.dom[b, h, i]
            )
        for b, h, i, e in o.dom:
            o[b, h, i, e] = reduce_sum(
                exp(s[b, h, i, j]) * v[b, h, j, e] for j in s.dom[b, h, i]
            ) / (1.0 + reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i]))

    # 7. Missing scale (unscaled Q @ K^T)
    @kernel
    def attn_unscaled(
        q: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
        k: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
        v: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
        o: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
    ):
        s: Arr[Fin[nb], Fin[nh], Fin[n], Fin[n], F32]
        for b, h, i, j in s.dom:
            s[b, h, i, j] = reduce_sum(
                q[b, h, i, e] * k[b, h, j, e] for e in q.dom[b, h, i]
            )
        for b, h, i, e in o.dom:
            o[b, h, i, e] = reduce_sum(
                exp(s[b, h, i, j]) * v[b, h, j, e] for j in s.dom[b, h, i]
            ) / reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i])

    # 8. Extra term in scores (+ 1.0)
    @kernel
    def attn_score_bias(
        q: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
        k: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
        v: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
        scale: F32,
        o: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
    ):
        s: Arr[Fin[nb], Fin[nh], Fin[n], Fin[n], F32]
        for b, h, i, j in s.dom:
            s[b, h, i, j] = (
                scale
                * reduce_sum(q[b, h, i, e] * k[b, h, j, e] for e in q.dom[b, h, i])
                + 1.0
            )
        for b, h, i, e in o.dom:
            o[b, h, i, e] = reduce_sum(
                exp(s[b, h, i, j]) * v[b, h, j, e] for j in s.dom[b, h, i]
            ) / reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i])

    # 9. Swapped (k, q, v) parameter order
    @kernel
    def attn_swapped_qk(
        k: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
        q: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
        v: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
        scale: F32,
        o: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
    ):
        s: Arr[Fin[nb], Fin[nh], Fin[n], Fin[n], F32]
        for b, h, i, j in s.dom:
            s[b, h, i, j] = scale * reduce_sum(
                q[b, h, i, e] * k[b, h, j, e] for e in q.dom[b, h, i]
            )
        for b, h, i, e in o.dom:
            o[b, h, i, e] = reduce_sum(
                exp(s[b, h, i, j]) * v[b, h, j, e] for j in s.dom[b, h, i]
            ) / reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i])

    # 10. Wrong max-shift sign: exp(s + m)
    @kernel
    def attn_bad_max_shift(
        q: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
        k: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
        v: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
        scale: F32,
        o: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
    ):
        s: Arr[Fin[nb], Fin[nh], Fin[n], Fin[n], F32]
        m: Arr[Fin[nb], Fin[nh], Fin[n], F32]
        for b, h, i, j in s.dom:
            s[b, h, i, j] = scale * reduce_sum(
                q[b, h, i, e] * k[b, h, j, e] for e in q.dom[b, h, i]
            )
        for b, h, i in m.dom:
            m[b, h, i] = reduce_max(s[b, h, i, j] for j in s.dom[b, h, i])
        for b, h, i, e in o.dom:
            o[b, h, i, e] = reduce_sum(
                exp(s[b, h, i, j] + m[b, h, i]) * v[b, h, j, e] for j in s.dom[b, h, i]
            ) / reduce_sum(exp(s[b, h, i, j] + m[b, h, i]) for j in s.dom[b, h, i])

    # 11. Transposed score read s[b, h, j, i]
    @kernel
    def attn_transposed_s(
        q: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
        k: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
        v: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
        scale: F32,
        o: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
    ):
        s: Arr[Fin[nb], Fin[nh], Fin[n], Fin[n], F32]
        for b, h, i, j in s.dom:
            s[b, h, i, j] = scale * reduce_sum(
                q[b, h, i, e] * k[b, h, j, e] for e in q.dom[b, h, i]
            )
        for b, h, i, e in o.dom:
            o[b, h, i, e] = reduce_sum(
                exp(s[b, h, j, i]) * v[b, h, j, e] for j in s.dom[b, h, i]
            ) / reduce_sum(exp(s[b, h, j, i]) for j in s.dom[b, h, i])

    # 12. += accumulation on output instead of =
    @kernel
    def attn_accum_out(
        q: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
        k: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
        v: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
        scale: F32,
        o: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
    ):
        s: Arr[Fin[nb], Fin[nh], Fin[n], Fin[n], F32]
        for b, h, i, j in s.dom:
            s[b, h, i, j] = scale * reduce_sum(
                q[b, h, i, e] * k[b, h, j, e] for e in q.dom[b, h, i]
            )
        for b, h, i, e in o.dom:
            o[b, h, i, e] += reduce_sum(
                exp(s[b, h, i, j]) * v[b, h, j, e] for j in s.dom[b, h, i]
            ) / reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i])

    bad_kernels = [
        attn_scores_sq,
        attn_affine_out,
        attn_no_exp,
        attn_exp2,
        attn_extra_den,
        attn_unscaled,
        attn_score_bias,
        attn_swapped_qk,
        attn_bad_max_shift,
        attn_transposed_s,
        attn_accum_out,
    ]
    for bad in bad_kernels:
        with pytest.raises(UnsupportedTemplateLowering, match="flash_attention"):
            verify_template_domain_contract(
                bad,
                template_name="strict_fa",
                supported_masks=("dense", "causal", "sliding_window"),
                template_kind="flash_attention",
            )


def test_1056_accepts_canonical_equivalent_attention_forms() -> None:
    """Legitimate max-stabilized, 1/sqrt(d), and materialized-weight forms pass."""

    @kernel
    def attn_max_shifted_sqrt(
        q: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
        k: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
        v: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
        o: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
    ):
        s: Arr[Where[b : Fin[nb], h : Fin[nh], i : Fin[n], j : Fin[n], j <= i], F32]
        m: Arr[Fin[nb], Fin[nh], Fin[n], F32]
        for b, h, i, j in s.dom:
            s[b, h, i, j] = reduce_sum(
                q[b, h, i, e] * k[b, h, j, e] for e in q.dom[b, h, i]
            ) / sqrt(d)
        for b, h, i in m.dom:
            m[b, h, i] = reduce_max(s[b, h, i, j] for j in s.dom[b, h, i])
        for b, h, i, e in o.dom:
            o[b, h, i, e] = reduce_sum(
                exp(s[b, h, i, j] - m[b, h, i]) * v[b, h, j, e] for j in s.dom[b, h, i]
            ) / reduce_sum(exp(s[b, h, i, j] - m[b, h, i]) for j in s.dom[b, h, i])

    @kernel
    def attn_materialized_p(
        q: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
        k: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
        v: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
        scale: F32,
        o: Arr[Fin[nb], Fin[nh], Fin[n], Fin[d], F32],
    ):
        s: Arr[Fin[nb], Fin[nh], Fin[n], Fin[n], F32]
        w: Arr[Fin[nb], Fin[nh], Fin[n], Fin[n], F32]
        denom: Arr[Fin[nb], Fin[nh], Fin[n], F32]
        p: Arr[Fin[nb], Fin[nh], Fin[n], Fin[n], F32]
        for b, h, i, j in s.dom:
            s[b, h, i, j] = scale * reduce_sum(
                q[b, h, i, e] * k[b, h, j, e] for e in q.dom[b, h, i]
            )
        for b, h, i, j in w.dom:
            w[b, h, i, j] = exp(s[b, h, i, j])
        for b, h, i in denom.dom:
            denom[b, h, i] = reduce_sum(w[b, h, i, j] for j in w.dom[b, h, i])
        for b, h, i, j in p.dom:
            p[b, h, i, j] = w[b, h, i, j] / denom[b, h, i]
        for b, h, i, e in o.dom:
            o[b, h, i, e] = reduce_sum(
                p[b, h, i, j] * v[b, h, j, e] for j in p.dom[b, h, i]
            )

    c1 = verify_template_domain_contract(
        attn_max_shifted_sqrt,
        template_name="fa_causal_stable",
        supported_masks=("dense", "causal", "sliding_window"),
        template_kind="flash_attention",
    )
    assert c1.body_verified is True
    assert c1.matched_mask == "causal"
    assert c1.details["body"]["max_shifted"] is True

    c2 = verify_template_domain_contract(
        attn_materialized_p,
        template_name="fa_mat_p",
        supported_masks=("dense",),
        template_kind="flash_attention",
    )
    assert c2.body_verified is True
    assert c2.matched_mask == "dense"


def test_1056_sibling_ozaki_gemm_refuses_accumulating_store() -> None:
    """Sibling c_isa_simd matcher: Ozaki GEMM must refuse += accumulation."""
    m_d, k_d, n_d = dims("m_d k_d n_d")

    @kernel
    def gemm_accum(
        a: Arr[Fin[m_d], Fin[k_d], np.float64],
        b: Arr[Fin[k_d], Fin[n_d], np.float64],
        c: Arr[Fin[m_d], Fin[n_d], np.float64],
    ):
        for i, j in c.dom:
            c[i, j] += reduce_sum(a[i, k] * b[k, j] for k in a.dom[i])

    assert detect_c_ozaki_fp64_gemm(gemm_accum.term) is None


# ---------------------------------------------------------------------------
# Issue #1060: C99 reserved-keyword identifier sanitization across all builds
# ---------------------------------------------------------------------------


_ALL_BUILDS = {
    "compiled()": lambda s: s.compiled(),
    "compile()": lambda s: s.compile(),
    "compile_c()": lambda s: s.compile_c(),
    'compile_c(backend="lir")': lambda s: s.compile_c(backend="lir"),
    'compile(backend="lir")': lambda s: s.compile(backend="lir"),
    "optimize_lir().compile()": lambda s: s.optimize_lir().compile(),
    "StageBundle": lambda s: StageBundle({"k": s}).compile()["k"],
}


def test_1060_verbatim_repro_all_builds() -> None:
    """Verbatim #1060 reproducer succeeds on all 5+ builds with [2., 2., 2.]."""
    (n_k,) = dims("n_k")

    @kernel
    def scale(double: Arr[Fin[n_k], Real], y: Arr[Fin[n_k], Real]):
        for i in y.dom:
            y[i] = 2 * double[i]

    for bname, build in _ALL_BUILDS.items():
        fn = build(Schedule(scale))
        y_kw = np.zeros(3)
        fn(double=np.ones(3), y=y_kw)
        np.testing.assert_allclose(y_kw, [2.0, 2.0, 2.0], err_msg=f"{bname} kwarg")

        y_pos = np.zeros(3)
        fn(np.array([1.5, 2.5, 3.5]), y_pos)
        np.testing.assert_allclose(y_pos, [3.0, 5.0, 7.0], err_msg=f"{bname} pos")


@pytest.mark.parametrize(
    "kw_name",
    [
        "double",
        "float",
        "int",
        "restrict",
        "register",
        "default",
        "static",
        "const",
        "case",
    ],
)
def test_1060_c99_keyword_array_param_all_builds(kw_name: str) -> None:
    """Every common C99 reserved keyword works as an array parameter name."""
    (n_kw,) = dims("n_kw")
    src = (
        f"@kernel\n"
        f"def k_{kw_name}({kw_name}: Arr[Fin[n_kw], Real], y: Arr[Fin[n_kw], Real]):\n"
        f"    for i in y.dom:\n"
        f"        y[i] = 2.0 * {kw_name}[i]\n"
    )
    ns: dict[str, object] = {
        "kernel": kernel,
        "Arr": Arr,
        "Fin": Fin,
        "Real": Real,
        "n_kw": n_kw,
    }
    exec(src, ns)  # noqa: S102
    knl = ns[f"k_{kw_name}"]

    for bname, build in (
        ("compile()", lambda s: s.compile()),
        ("compile_c()", lambda s: s.compile_c()),
        ('compile(backend="lir")', lambda s: s.compile(backend="lir")),
        ("optimize_lir().compile()", lambda s: s.optimize_lir().compile()),
    ):
        fn = build(Schedule(knl))
        y = np.zeros(4)
        fn(**{kw_name: np.array([1.0, 2.0, 3.0, 4.0]), "y": y})
        np.testing.assert_allclose(
            y, [2.0, 4.0, 6.0, 8.0], err_msg=f"{kw_name}/{bname}"
        )


def test_1060_collision_free_double_and_double_underscore_and_v_double() -> None:
    """`double`, `double_`, and `v_double` in the same kernel never collide."""
    (n_c,) = dims("n_c")

    @kernel
    def collide(
        double: Arr[Fin[n_c], Real],
        double_: Arr[Fin[n_c], Real],
        v_double: Arr[Fin[n_c], Real],
        y: Arr[Fin[n_c], Real],
    ):
        for i in y.dom:
            y[i] = 2.0 * double[i] + 3.0 * double_[i] + 5.0 * v_double[i]

    a = np.array([1.0, 2.0, 3.0])
    b = np.array([10.0, 20.0, 30.0])
    c = np.array([100.0, 200.0, 300.0])
    want = 2.0 * a + 3.0 * b + 5.0 * c

    for bname, build in _ALL_BUILDS.items():
        fn = build(Schedule(collide))
        y = np.zeros(3)
        fn(double=a, double_=b, v_double=c, y=y)
        np.testing.assert_allclose(y, want, err_msg=bname)


def test_1060_keyword_scalars_loops_dims_temps_strided_bind_and_complex() -> None:
    """C99 keywords as scalars, loop vars, Dim sizes, temps, strided, bind, complex."""
    (int_dim,) = dims("int")

    @kernel
    def mixed_kw(
        double: Arr[Fin[int_dim], Real],
        float: Real,
        y: Arr[Fin[int_dim], Real],
    ):
        static: Arr[Fin[int_dim], Real]
        for default in static.dom:
            static[default] = double[default] + 1.0
        for register in y.dom:
            y[register] = float * static[register]

    x = np.array([1.0, 2.0, 3.0, 4.0])
    want = 3.0 * (x + 1.0)
    for bname, build in (
        ("compiled()", lambda s: s.compiled()),
        ("compile()", lambda s: s.compile()),
        ("compile_c()", lambda s: s.compile_c()),
        ('compile(backend="lir")', lambda s: s.compile(backend="lir")),
        ("optimize_lir().compile()", lambda s: s.optimize_lir().compile()),
    ):
        fn = build(Schedule(mixed_kw))
        y = np.zeros(4)
        fn(double=x, float=3.0, y=y)
        np.testing.assert_allclose(y, want, err_msg=bname)

    # Strided + bind with C99 keyword parameter in compile_c()
    (n_s,) = dims("n_s")

    @kernel
    def scale_s(double: Arr[Fin[n_s], Real], y: Arr[Fin[n_s], Real]):
        for i in y.dom:
            y[i] = 2.0 * double[i]

    fn_strided = Schedule(scale_s).compile_c(strided=True)
    big_x = np.arange(8, dtype=np.float64)
    y_s = np.zeros(4, dtype=np.float64)
    fn_strided(double=big_x[::2], y=y_s)
    np.testing.assert_allclose(y_s, 2.0 * big_x[::2])

    bound = Schedule(scale_s).compile_c().bind(double=x, y=np.zeros(4))
    out_b = np.zeros(4)
    bound(y=out_b)
    np.testing.assert_allclose(out_b, 2.0 * x)

    # Complex scalar named `double` exercises complex ABI shim + LIR split-register
    @kernel
    def cpx_kw(
        double: Complex,
        x_in: Arr[Fin[n_s], Complex],
        y: Arr[Fin[n_s], Complex],
    ):
        for i in y.dom:
            y[i] = double * x_in[i]

    xc = np.array([1.0 + 2.0j, -3.0 + 0.5j], dtype=np.complex128)
    zc = 2.0 - 1.0j
    for bname, build in (
        ("compile_c()", lambda s: s.compile_c()),
        ('compile(backend="lir")', lambda s: s.compile(backend="lir")),
    ):
        yc = np.zeros(2, dtype=np.complex128)
        build(Schedule(cpx_kw))(double=zc, x_in=xc, y=yc)
        np.testing.assert_allclose(yc, zc * xc, err_msg=bname)


def test_1060_lir_direct_return_keyword_ident_sanitization() -> None:
    """LIR C99 emitter sanitizes C keywords like `return` and `case` cleanly."""
    knl = LIRKernel(
        name="lir_kw_direct",
        params=(
            LIRParam("return", F64, shape=(LIRVar("int", I64),), readonly=True),
            LIRParam("case", F64, shape=(LIRVar("int", I64),), readonly=False),
            LIRParam("int", I64, shape=(), readonly=True),
        ),
        body=(
            LIRFor(
                var="default",
                start=LIRConst(0, I64),
                stop=LIRVar("int", I64),
                step=LIRConst(1, I64),
                body=(
                    LIRStore(
                        buffer="case",
                        indices=(LIRVar("default", I64),),
                        value=LIRBinary(
                            "*",
                            LIRConst(2.0, F64),
                            LIRLoad("return", (LIRVar("default", I64),), F64),
                            F64,
                        ),
                    ),
                ),
            ),
        ),
    )
    imap = build_lir_c_ident_map(knl)
    assert set(imap.keys()) == {"return", "case", "int", "default"}
    assert len(set(imap.values())) == 4
    c_src = emit_c(knl)
    assert "v_return" in c_src
    assert "v_case" in c_src
    assert "v_int" in c_src
    assert "v_default" in c_src
