"""Tests for ``loopty.stdlib.ml`` composable elemental ML/tensor primitives.

Verifies:
- Zero heavy top-level imports on ``import loopty.stdlib.ml`` (lazy hygiene).
- Zero ``DeprecationWarning``s and body-local ``Arr[...]`` declarations only.
- ``0 REFUTED`` obligations under ``IslOracle()`` on every single kernel.
- Native Python execution AND compiled C execution parity (``atol=1e-5``)
  against independent NumPy references across multiple distinct shapes
  (proving zero hardcoded dimensions).
- Multi-target compilation (C, Wasm, OpenCL) and schedule/quantize composition
  (``Schedule(linear).quantize("w", "W7A8")``, ``schedule_mha(...)``,
  ``Pipeline`` stage composition).
"""

from __future__ import annotations

import inspect
import os
import subprocess
import sys

import numpy as np
import pytest

from loopty import IslOracle, Schedule, facts_for
from loopty.backends.executor import emit_code
from loopty.backends.wasm import emit_wasm_c
from loopty.pipeline import Pipeline, Stage
from loopty.stdlib import ml

ALL_ML_KERNELS = (
    "linear",
    "embedding_lookup_i8",
    "layernorm",
    "residual_layernorm",
    "gelu",
    "quant_row_i8",
    "multi_head_attention",
    "multi_head_attention_with_importance",
    "top_k_mask",
    "compact_rows",
    "top_k_compact_rows",
    "pooler_tanh_classifier",
)


def _subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    parts = [p for p in sys.path if p]
    if existing:
        parts.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


def _compile_c(knl_or_sched):
    sched = (
        knl_or_sched
        if isinstance(knl_or_sched, Schedule)
        else Schedule(knl_or_sched, target="c")
    )
    ok, reason = sched.buildable
    assert ok, f"Schedule for {sched.source} not buildable: {reason}"
    return sched.compiled()


# ---------------------------------------------------------------------------
# 1. Import hygiene, deprecation-freedom, and body-local Arr[...] checks
# ---------------------------------------------------------------------------


def test_lazy_import_hygiene():
    """Importing ``loopty.stdlib.ml`` must not load heavy scientific deps."""
    code = (
        "import sys\n"
        "import loopty.stdlib.ml as ml\n"
        "heavy = ('numpy', 'loopy', 'islpy', 'pyopencl', 'lanky')\n"
        "loaded = [m for m in heavy if m in sys.modules]\n"
        "assert not loaded, f'Unexpected heavy top-level imports: {loaded}'\n"
        "assert 'linear' in dir(ml)\n"
        "assert 'schedule_mha' in ml.__all__\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=_subprocess_env(),
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_zero_deprecation_warnings_on_import_and_trace():
    """Accessing and tracing every kernel in stdlib.ml emits 0 DeprecationWarnings."""
    code = (
        "import loopty.stdlib.ml as ml\n"
        "for name in ml.__all__:\n"
        "    obj = getattr(ml, name)\n"
        "    if name == 'schedule_mha':\n"
        "        continue\n"
        "    _ = obj.term\n"
    )
    proc = subprocess.run(
        [sys.executable, "-W", "error::DeprecationWarning", "-c", code],
        capture_output=True,
        text=True,
        env=_subprocess_env(),
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_unknown_attribute_raises_attribute_error():
    with pytest.raises(AttributeError):
        _ = ml.nonexistent_kernel_xyz


@pytest.mark.parametrize("name", ALL_ML_KERNELS)
def test_body_local_temporaries_not_in_signature(name: str):
    """Every kernel uses body-local ``Arr[...]`` only (zero ``Scratch`` params)."""
    knl = getattr(ml, name)
    sig_params = set(inspect.signature(knl.fn).parameters)
    assert set(knl.scratch) == set(knl.local_types)
    for local_name in knl.scratch:
        assert local_name not in sig_params
    for param_name, ann in knl.annotations.items():
        assert "Scratch" not in str(ann), f"{name}.{param_name} uses deprecated Scratch"


# ---------------------------------------------------------------------------
# 2. Formal verification: IslOracle() discharge — 0 REFUTED on every kernel
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ALL_ML_KERNELS)
def test_isl_oracle_zero_refuted(name: str):
    knl = getattr(ml, name)
    facts = facts_for(knl.term, IslOracle())
    assert len(facts) > 0, f"{name} produced no formal facts"
    refuted = [f for f in facts if f.status.name == "REFUTED"]
    assert not refuted, f"{name} had REFUTED obligations: {refuted}"


# ---------------------------------------------------------------------------
# 3. Multi-shape native Python & compiled C parity against NumPy references
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("nt,k,m", [(3, 5, 4), (7, 13, 9)])
def test_linear_parity(nt: int, k: int, m: int):
    rng = np.random.default_rng(100 + nt * 17 + k)
    x = rng.standard_normal((nt, k)).astype(np.float32)
    w = rng.standard_normal((m, k)).astype(np.float32)
    b = rng.standard_normal((m,)).astype(np.float32)
    ref = x @ w.T + b[None, :]

    out_py = np.zeros((nt, m), dtype=np.float32)
    ml.linear(x, w, b, out_py)
    np.testing.assert_allclose(out_py, ref, atol=1e-5, rtol=1e-5)

    out_c = np.zeros((nt, m), dtype=np.float32)
    _compile_c(ml.linear)(x=x, w=w, b=b, out=out_c)
    np.testing.assert_allclose(out_c, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("nt,vocab,d", [(4, 17, 6), (9, 31, 11)])
def test_embedding_lookup_i8_parity(nt: int, vocab: int, d: int):
    rng = np.random.default_rng(200 + nt * 13 + d)
    token_ids = rng.integers(0, vocab, size=(nt,), dtype=np.int32)
    we_q = rng.integers(-127, 128, size=(vocab, d), dtype=np.int8)
    we_scale = rng.uniform(0.01, 0.25, size=(vocab,)).astype(np.float32)
    pos_emb = rng.standard_normal((nt, d)).astype(np.float32)
    tok_type_emb = rng.standard_normal((d,)).astype(np.float32)

    ref = (
        we_q[token_ids].astype(np.float32) * we_scale[token_ids, None]
        + pos_emb
        + tok_type_emb[None, :]
    )

    out_py = np.zeros((nt, d), dtype=np.float32)
    ml.embedding_lookup_i8(token_ids, we_q, we_scale, pos_emb, tok_type_emb, out_py)
    np.testing.assert_allclose(out_py, ref, atol=1e-5, rtol=1e-5)

    out_c = np.zeros((nt, d), dtype=np.float32)
    _compile_c(ml.embedding_lookup_i8)(
        token_ids=token_ids,
        we_q=we_q,
        we_scale=we_scale,
        pos_emb=pos_emb,
        tok_type_emb=tok_type_emb,
        out=out_c,
    )
    np.testing.assert_allclose(out_c, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("nt,d", [(3, 5), (7, 13)])
def test_layernorm_and_residual_layernorm_parity(nt: int, d: int):
    rng = np.random.default_rng(300 + nt * 11 + d)
    x = rng.standard_normal((nt, d)).astype(np.float32)
    residual = rng.standard_normal((nt, d)).astype(np.float32)
    weight = rng.standard_normal((d,)).astype(np.float32)
    bias = rng.standard_normal((d,)).astype(np.float32)
    inv_d = np.float32(1.0 / d)
    eps = np.float32(1e-5)

    def _ref_ln(inp: np.ndarray) -> np.ndarray:
        mu = inp.mean(axis=-1, keepdims=True)
        var = ((inp - mu) ** 2).mean(axis=-1, keepdims=True)
        return (inp - mu) / np.sqrt(var + eps) * weight[None, :] + bias[None, :]

    # Plain LayerNorm
    ref_ln = _ref_ln(x)
    out_py = np.zeros_like(x)
    ml.layernorm(x, weight, bias, inv_d, eps, out_py)
    np.testing.assert_allclose(out_py, ref_ln, atol=1e-5, rtol=1e-5)

    out_c = np.zeros_like(x)
    _compile_c(ml.layernorm)(
        x=x, weight=weight, bias=bias, inv_d=inv_d, eps=eps, out=out_c
    )
    np.testing.assert_allclose(out_c, ref_ln, atol=1e-5, rtol=1e-5)

    # Post-LN Residual + LayerNorm
    ref_res = _ref_ln(x + residual)
    out_rpy = np.zeros_like(x)
    ml.residual_layernorm(x, residual, weight, bias, inv_d, eps, out_rpy)
    np.testing.assert_allclose(out_rpy, ref_res, atol=1e-5, rtol=1e-5)

    out_rc = np.zeros_like(x)
    _compile_c(ml.residual_layernorm)(
        x=x,
        residual=residual,
        weight=weight,
        bias=bias,
        inv_d=inv_d,
        eps=eps,
        out=out_rc,
    )
    np.testing.assert_allclose(out_rc, ref_res, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("nt,k", [(3, 5), (7, 11)])
def test_gelu_parity(nt: int, k: int):
    rng = np.random.default_rng(400 + nt * 7 + k)
    x = rng.uniform(-4.0, 4.0, size=(nt, k)).astype(np.float32)
    ref = (
        0.5
        * x
        * (
            1.0
            + np.tanh(np.float32(0.7978845608) * (x + np.float32(0.044715) * (x**3)))
        )
    ).astype(np.float32)

    out_py = np.zeros_like(x)
    ml.gelu(x, out_py)
    np.testing.assert_allclose(out_py, ref, atol=1e-5, rtol=1e-5)

    out_c = np.zeros_like(x)
    _compile_c(ml.gelu)(x=x, out=out_c)
    np.testing.assert_allclose(out_c, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("nt,k", [(3, 5), (7, 13)])
def test_quant_row_i8_parity(nt: int, k: int):
    rng = np.random.default_rng(500 + nt * 19 + k)
    x = rng.standard_normal((nt, k)).astype(np.float32)
    # Include an all-zero row to verify the 1e-30 scale floor does not divide by zero.
    x[0, :] = np.float32(0.0)

    amax = np.max(np.abs(x), axis=-1)
    ref_scale = np.maximum(amax / np.float32(127.0), np.float32(1e-30)).astype(
        np.float32
    )
    ref_q = np.rint(
        np.clip(x / ref_scale[:, None], np.float32(-127.0), np.float32(127.0))
    ).astype(np.int8)
    ref_sum = ref_q.astype(np.int32).sum(axis=-1)

    xq_py = np.zeros((nt, k), dtype=np.int8)
    xs_py = np.zeros((nt,), dtype=np.float32)
    xsum_py = np.zeros((nt,), dtype=np.int32)
    ml.quant_row_i8(x, xq_py, xs_py, xsum_py)
    np.testing.assert_allclose(xs_py, ref_scale, atol=1e-5, rtol=1e-5)
    np.testing.assert_array_equal(xq_py, ref_q)
    np.testing.assert_array_equal(xsum_py, ref_sum)

    xq_c = np.zeros((nt, k), dtype=np.int8)
    xs_c = np.zeros((nt,), dtype=np.float32)
    xsum_c = np.zeros((nt,), dtype=np.int32)
    _compile_c(ml.quant_row_i8)(x=x, x_q=xq_c, x_scale=xs_c, x_sum=xsum_c)
    np.testing.assert_allclose(xs_c, ref_scale, atol=1e-5, rtol=1e-5)
    np.testing.assert_array_equal(xq_c, ref_q)
    np.testing.assert_array_equal(xsum_c, ref_sum)


def _ref_mha(
    q: np.ndarray, k: np.ndarray, v: np.ndarray, inv_sqrt_d: np.float32
) -> tuple[np.ndarray, np.ndarray]:
    # q, k, v: [seq, nh, hd]
    scores = np.einsum("ihd,jhd->hij", q, k) * inv_sqrt_d
    scores = scores - scores.max(axis=-1, keepdims=True)
    exps = np.exp(scores)
    probs = exps / exps.sum(axis=-1, keepdims=True)
    out = np.einsum("hij,jhd->ihd", probs, v).astype(np.float32)
    tok_imp = probs.sum(axis=(0, 1)).astype(np.float32)
    return out, tok_imp


@pytest.mark.parametrize("seq,nh,hd", [(4, 2, 6), (7, 3, 8)])
def test_multi_head_attention_parity_and_schedule_mha(seq: int, nh: int, hd: int):
    rng = np.random.default_rng(600 + seq * 23 + nh * 5 + hd)
    q = rng.standard_normal((seq, nh, hd)).astype(np.float32)
    k = rng.standard_normal((seq, nh, hd)).astype(np.float32)
    v = rng.standard_normal((seq, nh, hd)).astype(np.float32)
    inv_sqrt_d = np.float32(1.0 / np.sqrt(hd))
    ref_out, ref_imp = _ref_mha(q, k, v, inv_sqrt_d)

    # 1. multi_head_attention: native Python, unscheduled C, scheduled C
    out_py = np.zeros_like(q)
    ml.multi_head_attention(q, k, v, inv_sqrt_d, out_py)
    np.testing.assert_allclose(out_py, ref_out, atol=1e-5, rtol=1e-5)

    out_c = np.zeros_like(q)
    _compile_c(ml.multi_head_attention)(
        q=q, k=k, v=v, inv_sqrt_d=inv_sqrt_d, out=out_c
    )
    np.testing.assert_allclose(out_c, ref_out, atol=1e-5, rtol=1e-5)

    out_sched = np.zeros_like(q)
    _compile_c(ml.schedule_mha(ml.multi_head_attention, target="c"))(
        q=q, k=k, v=v, inv_sqrt_d=inv_sqrt_d, out=out_sched
    )
    np.testing.assert_allclose(out_sched, ref_out, atol=1e-5, rtol=1e-5)

    # 2. multi_head_attention_with_importance: native Python, unscheduled C, scheduled C
    out2_py = np.zeros_like(q)
    imp_py = np.zeros((seq,), dtype=np.float32)
    ml.multi_head_attention_with_importance(q, k, v, inv_sqrt_d, out2_py, imp_py)
    np.testing.assert_allclose(out2_py, ref_out, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(imp_py, ref_imp, atol=1e-5, rtol=1e-5)

    out2_c = np.zeros_like(q)
    imp_c = np.zeros((seq,), dtype=np.float32)
    _compile_c(ml.multi_head_attention_with_importance)(
        q=q, k=k, v=v, inv_sqrt_d=inv_sqrt_d, out=out2_c, tok_imp=imp_c
    )
    np.testing.assert_allclose(out2_c, ref_out, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(imp_c, ref_imp, atol=1e-5, rtol=1e-5)

    out2_sched = np.zeros_like(q)
    imp_sched = np.zeros((seq,), dtype=np.float32)
    _compile_c(ml.schedule_mha(ml.multi_head_attention_with_importance, target="c"))(
        q=q, k=k, v=v, inv_sqrt_d=inv_sqrt_d, out=out2_sched, tok_imp=imp_sched
    )
    np.testing.assert_allclose(out2_sched, ref_out, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(imp_sched, ref_imp, atol=1e-5, rtol=1e-5)


def _ref_top_k_mask(scores: np.ndarray, keep_k: int) -> np.ndarray:
    seq = scores.shape[0]
    mask = np.zeros((seq,), dtype=np.int32)
    mask[0] = 1
    # Deterministic tie-breaking: higher score first, then smaller index.
    ranked = sorted(range(1, seq), key=lambda i: (-float(scores[i]), i))
    for idx in ranked[: max(keep_k - 1, 0)]:
        mask[idx] = 1
    return mask


@pytest.mark.parametrize("seq,d,keep_k", [(5, 4, 3), (9, 7, 4)])
def test_top_k_mask_compact_rows_and_fused_parity(seq: int, d: int, keep_k: int):
    rng = np.random.default_rng(700 + seq * 13 + d)
    x_in = rng.standard_normal((seq, d)).astype(np.float32)
    scores = rng.standard_normal((seq,)).astype(np.float32)
    # Give row 0 the strictly lowest score and force a tie on rows 1 & 2.
    scores[0] = np.float32(-100.0)
    scores[1] = np.float32(5.0)
    scores[2] = np.float32(5.0)

    ref_mask = _ref_top_k_mask(scores, keep_k)
    ref_out = x_in[ref_mask.astype(bool)]
    assert ref_mask[0] == 1
    assert int(ref_mask.sum()) == keep_k
    assert ref_out.shape == (keep_k, d)

    # top_k_mask: Python + C
    mask_py = np.zeros((seq,), dtype=np.int32)
    ml.top_k_mask(scores, np.int32(keep_k), mask_py)
    np.testing.assert_array_equal(mask_py, ref_mask)

    mask_c = np.zeros((seq,), dtype=np.int32)
    _compile_c(ml.top_k_mask)(
        scores=scores, keep_k=np.int32(keep_k), keep_mask=mask_c
    )
    np.testing.assert_array_equal(mask_c, ref_mask)

    # compact_rows: Python + C
    out_py = np.zeros((keep_k, d), dtype=np.float32)
    ml.compact_rows(x_in, ref_mask, out_py)
    np.testing.assert_allclose(out_py, ref_out, atol=1e-5, rtol=1e-5)

    out_c = np.zeros((keep_k, d), dtype=np.float32)
    _compile_c(ml.compact_rows)(x_in=x_in, keep_mask=ref_mask, x_out=out_c)
    np.testing.assert_allclose(out_c, ref_out, atol=1e-5, rtol=1e-5)

    # top_k_compact_rows: Python + C (matches two-stage composition)
    fused_py = np.zeros((keep_k, d), dtype=np.float32)
    ml.top_k_compact_rows(x_in, scores, fused_py)
    np.testing.assert_allclose(fused_py, ref_out, atol=1e-5, rtol=1e-5)

    fused_c = np.zeros((keep_k, d), dtype=np.float32)
    _compile_c(ml.top_k_compact_rows)(x_in=x_in, scores=scores, x_out=fused_c)
    np.testing.assert_allclose(fused_c, ref_out, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("d,nc", [(5, 3), (11, 6)])
def test_pooler_tanh_classifier_parity(d: int, nc: int):
    rng = np.random.default_rng(800 + d * 17 + nc)
    pool_pre = rng.standard_normal((d,)).astype(np.float32)
    cls_w = rng.standard_normal((nc, d)).astype(np.float32)
    cls_b = rng.standard_normal((nc,)).astype(np.float32) + np.float32(25.0)

    pooled = np.tanh(pool_pre)
    ref_logits = (cls_w @ pooled + cls_b).astype(np.float32)
    shifted = ref_logits - ref_logits.max()
    exps = np.exp(shifted)
    ref_probs = (exps / exps.sum()).astype(np.float32)

    logits_py = np.zeros((nc,), dtype=np.float32)
    probs_py = np.zeros((nc,), dtype=np.float32)
    ml.pooler_tanh_classifier(pool_pre, cls_w, cls_b, logits_py, probs_py)
    np.testing.assert_allclose(logits_py, ref_logits, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(probs_py, ref_probs, atol=1e-5, rtol=1e-5)

    logits_c = np.zeros((nc,), dtype=np.float32)
    probs_c = np.zeros((nc,), dtype=np.float32)
    _compile_c(ml.pooler_tanh_classifier)(
        pool_pre=pool_pre,
        cls_w=cls_w,
        cls_b=cls_b,
        logits=logits_c,
        probs=probs_c,
    )
    np.testing.assert_allclose(logits_c, ref_logits, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(probs_c, ref_probs, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 4. Multi-target lowering (Wasm & OpenCL) and transform composition
# ---------------------------------------------------------------------------


def test_linear_quantize_w7a8_wasm_emission():
    qsched = Schedule(ml.linear, target="wasm").quantize("w", "W7A8")
    assert qsched.schedule.buildable == (True, "")
    assert not [f for f in qsched.obligations if f.status.name == "REFUTED"]
    code = emit_wasm_c(qsched.schedule)
    assert "void linear_w7a8(" in code


@pytest.mark.parametrize(
    "knl_name",
    ["multi_head_attention", "multi_head_attention_with_importance"],
)
@pytest.mark.parametrize("target", ["wasm", "opencl"])
def test_schedule_mha_wasm_and_opencl_emission(knl_name: str, target: str):
    knl = getattr(ml, knl_name)
    sched = ml.schedule_mha(knl, target=target)
    ok, reason = sched.buildable
    assert ok, f"schedule_mha({knl_name}, {target}) not buildable: {reason}"
    if target == "wasm":
        code = emit_wasm_c(sched)
        assert f"void {knl_name}(" in code
    else:
        code = emit_code(sched)
        assert knl_name in code


def test_schedule_mha_default_and_positional_target():
    sched_default = ml.schedule_mha()
    assert sched_default.buildable == (True, "")
    sched_pos = ml.schedule_mha(ml.multi_head_attention, "wasm")
    assert sched_pos.buildable == (True, "")


def test_pipeline_composition_and_wasm_emission():
    """Elemental ML primitives compose cleanly into a multi-stage Pipeline."""
    pipe = Pipeline(
        "embed_ln_gelu_quant",
        [
            Stage(
                Schedule(ml.embedding_lookup_i8, target="wasm"),
                args={
                    "token_ids": "token_ids",
                    "we_q": "we_q",
                    "we_scale": "we_scale",
                    "pos_emb": "pos_emb",
                    "tok_type_emb": "tok_type_emb",
                    "out": "emb_out",
                },
                name="embed",
            ),
            Stage(
                Schedule(ml.layernorm, target="wasm"),
                args={
                    "x": "emb_out",
                    "weight": "ln_w",
                    "bias": "ln_b",
                    "inv_d": "inv_d",
                    "eps": "eps",
                    "out": "ln_out",
                },
                name="ln",
            ),
            Stage(
                Schedule(ml.gelu, target="wasm"),
                args={"x": "ln_out", "out": "gelu_out"},
                name="gelu",
            ),
            Stage(
                Schedule(ml.quant_row_i8, target="wasm"),
                args={
                    "x": "gelu_out",
                    "x_q": "x_q",
                    "x_scale": "x_scale",
                    "x_sum": "x_sum",
                },
                name="quant",
            ),
        ],
    )
    assert pipe.stage_count == 4
    assert {"emb_out", "ln_out", "gelu_out"}.issubset(pipe.internal_buffers)
    for stage in pipe.stages:
        code = emit_wasm_c(stage.schedule)
        assert "void " in code
