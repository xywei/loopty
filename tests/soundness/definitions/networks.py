"""The layers of a network by numpy in double precision, one row at a time."""

from __future__ import annotations

import numpy as np

from loopty.pipeline import blocks
from loopty.stdlib import ml
from soundness.library import close, defines, run

LAYERS = blocks._block_kernels()
#: Rows and columns, with none, one, two and more of either.
SHAPES = ((0, 3), (3, 0), (1, 1), (2, 2), (5, 7))
FEW = ((0, 3), (1, 1), (2, 2), (5, 7))


def _some(*shape: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(sum(shape) + 100 * seed)
    return rng.uniform(-2, 2, shape).astype(np.float32)


def _near(got, want) -> None:
    close(got, want, 3e-6)


def _none(*shape: int, dtype=np.float32) -> np.ndarray:
    return np.zeros(shape, dtype)


# {{{ projections and sums


@defines("blocks.linear_2d", "blocks.linear_bias_2d", "ml.linear")
def projections() -> None:
    for rows, k in SHAPES:
        for m in (0, 1, 4):
            x, w, b = _some(rows, k), _some(m, k, seed=1), _some(m)
            want = np.array([[np.dot(r.astype(float), c) for c in w] for r in x])
            want = want.reshape(rows, m)
            out = _none(rows, m)
            _near(run(LAYERS["linear_2d"], x=x, w=w, out=out)["out"], want)
            _near(run(LAYERS["linear_bias_2d"], x=x, w=w, bias=b, out=out)["out"],
                  want + b)
            _near(run(ml.linear, x=x, w=w, b=b, out=out)["out"], want + b)


@defines("blocks.copy_2d", "blocks.residual_add_2d", "blocks.sv_matmul_2d",
         "blocks.qk_scores_2d")
def plain_sums() -> None:
    for t, d in SHAPES:
        a, b, p = _some(t, d), _some(t, d, seed=1), _some(t, t, seed=2)
        close(run(LAYERS["copy_2d"], src=a, dst=_none(t, d))["dst"], a, 0)
        _near(run(LAYERS["residual_add_2d"], a=a, b=b, out=_none(t, d))["out"],
              np.add(a, b, dtype=float))
        _near(run(LAYERS["sv_matmul_2d"], probs=p, v=a, out=_none(t, d))["out"],
              np.dot(p.astype(float), a))
        _near(run(LAYERS["qk_scores_2d"], q=a, k=b, inv_sqrt_d=np.float32(0.25),
                  scores=_none(t, t))["scores"], np.dot(a.astype(float), b.T) / 4)


# }}}


# {{{ rows to mean 0 and size 1


def _normal(x, weight, bias, eps):
    x = x.astype(float)
    rest = x - (np.sum(x, axis=1, keepdims=True) / max(x.shape[1], 1))
    size = np.sum(rest * rest, axis=1, keepdims=True) / max(x.shape[1], 1)
    return weight * rest / np.sqrt(size + eps) + bias


@defines("blocks.layernorm_2d", "blocks.residual_layernorm_2d", "ml.layernorm",
         "ml.residual_layernorm", "blocks.rmsnorm_2d", "blocks.residual_rmsnorm_2d")
def norms() -> None:
    eps = np.float32(1e-3)
    for t, d in FEW:
        x, more, w, b = _some(t, d), _some(t, d, seed=1), _some(d), _some(d, seed=2)
        given = {"inv_d": np.float32(1 / d), "eps": eps, "out": _none(t, d)}
        both = np.add(x, more, dtype=float)
        _near(run(LAYERS["layernorm_2d"], x=x, gamma=w, beta=b, **given)["out"],
              _normal(x, w, b, eps))
        _near(run(ml.layernorm, x=x, weight=w, bias=b, **given)["out"],
              _normal(x, w, b, eps))
        _near(run(LAYERS["residual_layernorm_2d"], x=x, residual=more, gamma=w, beta=b,
                  **given)["out"], _normal(both, w, b, eps))
        _near(run(ml.residual_layernorm, x=x, residual=more, weight=w, bias=b,
                  **given)["out"], _normal(both, w, b, eps))
        for y, got in (
            (x, run(LAYERS["rmsnorm_2d"], x=x, gamma=w, **given)),
            (both, run(LAYERS["residual_rmsnorm_2d"], x=x, residual=more, gamma=w,
                       **given)),
        ):
            size = np.linalg.norm(y.astype(float), axis=1, keepdims=True) ** 2 / d
            _near(got["out"], w * y / np.sqrt(size + eps))


# }}}


# {{{ activations


def _gate(u):
    """``(1 + tanh u) / 2``."""
    return 1 / (1 + np.exp(-2 * u))


def _gelu(x):
    x = x.astype(float)
    return x * _gate(np.sqrt(2 / np.pi) * (x + 0.044715 * x**3))


@defines("blocks.gelu_2d", "blocks.silu_2d", "blocks.swiglu_2d", "ml.gelu")
def activations() -> None:
    for t, d in SHAPES:
        x, up = 3 * _some(t, d), _some(t, d, seed=1)
        out = _none(t, d)
        _near(run(LAYERS["gelu_2d"], x=x, out=out)["out"], _gelu(x))
        _near(run(ml.gelu, x=x, out=out)["out"], _gelu(x))
        silu = x * _gate(x.astype(float) / 2)
        _near(run(LAYERS["silu_2d"], x=x, out=out)["out"], silu)
        _near(run(LAYERS["swiglu_2d"], gate=x, up=up, out=out)["out"], silu * up)


def _softmax(scores):
    """Weights in the ratios ``exp(a - b)`` that sum to one."""
    scores = np.asarray(scores, float)
    return np.array([
        [1 / np.sum(np.exp(row - own)) for own in row] for row in scores
    ]).reshape(scores.shape)


@defines("blocks.softmax_2d", "ml.pooler_tanh_classifier")
def weights() -> None:
    for t in (0, 1, 2, 6):
        scores = 40 * _some(t, t)
        got = run(LAYERS["softmax_2d"], scores=scores, probs=_none(t, t))["probs"]
        _near(got, _softmax(scores))
        for classes in (1, 2, 5):
            pre, w, b = _some(t), 9 * _some(classes, t), _some(classes)
            got = run(ml.pooler_tanh_classifier, pool_pre=pre, cls_w=w, cls_b=b,
                      logits=_none(classes), probs=_none(classes))
            logits = w.astype(float) @ (2 * _gate(pre.astype(float)) - 1) + b
            _near(got["logits"], logits)
            _near(got["probs"], _softmax([logits])[0])


def _attended(q, k, v, scale):
    """The output, and the weight each token gets."""
    seq, heads, _width = q.shape
    out, mass = np.zeros(v.shape), np.zeros(seq)
    for h in range(heads):
        p = _softmax(np.dot(q[:, h].astype(float), k[:, h].T) * scale)
        out[:, h] = p @ v[:, h]
        mass += p.sum(axis=0)
    return out, mass


@defines("blocks.mha_with_importance", "ml.multi_head_attention",
         "ml.multi_head_attention_with_importance")
def attention() -> None:
    for seq, heads, width in ((0, 2, 3), (1, 1, 1), (2, 1, 2), (4, 2, 3)):
        q, k, v = (_some(seq, heads, width, seed=s) for s in range(3))
        out, mass = _attended(q, k, v, 0.5)
        given = {"inv_sqrt_d": np.float32(0.5), "out": _none(seq, heads, width)}
        for got in (
            run(blocks.mha_with_importance, qkv=np.stack([q, k, v], axis=1),
                tok_imp=_none(seq), **given),
            run(ml.multi_head_attention_with_importance, q=q, k=k, v=v,
                tok_imp=_none(seq), **given),
        ):
            _near(got["out"], out)
            _near(got["tok_imp"], mass)
        _near(run(ml.multi_head_attention, q=q, k=k, v=v, **given)["out"], out)


# }}}


# {{{ eight bits


def _is_quantized(got, x) -> None:
    """The nearest whole multiples of a scale that takes the largest to 127."""
    rows, _width = x.shape
    q, scale = got["x_q"].astype(int), got["x_scale"].astype(float)
    for row in range(rows):
        largest = np.max(np.abs(x[row]), initial=0)
        assert abs(scale[row] - largest / 127) <= 1e-5 * largest + 1e-30
        assert np.all(np.abs(q[row] * scale[row] - x[row]) <= 0.501 * scale[row])
        assert got["x_sum"][row] == sum(map(int, q[row]))


def _codes(rows: int, width: int) -> dict:
    return {"x_q": _none(rows, width, dtype=np.int8), "x_scale": _none(rows),
            "x_sum": _none(rows, dtype=np.int32)}


@defines("blocks.quant_row_i8", "ml.quant_row_i8", "blocks.gelu_quant_row")
def rows_in_eight_bits() -> None:
    for t, k in SHAPES:
        x = _some(t, k)
        x[1:2] = 0
        _is_quantized(run(blocks.quant_row_i8, x=x, **_codes(t, k)), x)
        _is_quantized(run(ml.quant_row_i8, x=x, **_codes(t, k)), x)
        _is_quantized(run(blocks.gelu_quant_row, x=x, **_codes(t, k)), _gelu(x))


@defines("blocks.layernorm_quant_row", "blocks.residual_layernorm_quant_row",
         "blocks.embedding_lookup_i8_layernorm_quant", "ml.embedding_lookup_i8")
def fused_rows() -> None:
    eps = np.float32(1e-3)
    for t, d in FEW:
        x, more, w, b = _some(t, d), _some(t, d, seed=1), _some(d), _some(d, seed=2)
        given = {"inv_d": np.float32(1 / d), "eps": eps, "y_out": _none(t, d),
                 **_codes(t, d)}
        rng = np.random.default_rng(t)
        tokens, scale = rng.integers(0, 6, t), _some(6)
        words = rng.integers(-127, 128, (6, d)).astype(np.int8)
        place = {"token_ids": tokens, "we_q": words, "we_scale": scale, "pos_emb": x,
                 "tok_type_emb": b}
        read = x + b + np.array(
            [words[k] * float(scale[k]) for k in tokens]).reshape(t, d)
        _near(run(ml.embedding_lookup_i8, **place, out=_none(t, d))["out"], read)
        for y, got in (
            (x, run(blocks.layernorm_quant_row, x=x, weight=w, bias=b, **given)),
            (np.add(x, more, dtype=float), run(
                blocks.residual_layernorm_quant_row, x=x, residual=more, weight=w,
                bias=b, **given)),
            (read, run(blocks.embedding_lookup_i8_layernorm_quant, **place, ln_w=w,
                       ln_b=b, **given)),
        ):
            _near(got["y_out"], _normal(y, w, b, eps))
            _is_quantized(got, got["y_out"])


@defines("blocks.w7a8_gemm", "blocks.w7a8_linear")
def seven_by_eight_bits() -> None:
    for quads, blocks16, t in ((0, 1, 2), (1, 1, 0), (1, 1, 1), (2, 3, 4)):
        rng = np.random.default_rng(t)
        whole = rng.integers(-64, 64, (4 * quads, 16 * blocks16))
        scale, b = _some(quads, 4), _some(quads, 4, seed=1)
        x = rng.integers(-127, 128, (t, 16 * blocks16))
        given = {
            "w_u7": (whole + 64).astype(np.uint8)
            .reshape(quads, 4, blocks16, 16).transpose(0, 2, 1, 3).copy(),
            "w_scale": scale, "x_q": x.astype(np.int8).reshape(t, blocks16, 16),
            "x_scale": _some(t), "x_sum": x.sum(axis=1).astype(np.int32),
            "out": _none(t, quads, 4),
        }
        want = (x @ whole.T).reshape(t, quads, 4) * scale.astype(float)
        want = want * given["x_scale"][:, None, None]
        _near(run(blocks.w7a8_linear, **given)["out"], want)
        _near(run(blocks.w7a8_gemm, bias=b, **given)["out"], want + b)


# }}}


# {{{ the best rows


@defines("blocks.select_top_k_mask", "ml.top_k_mask", "blocks.compact_rows_by_mask",
         "ml.compact_rows", "blocks.top_k_compact_rows", "ml.top_k_compact_rows")
def best_rows() -> None:
    for seq in (0, 1, 2, 7):
        scores = np.random.default_rng(seq).integers(0, 4, seq).astype(np.float32)
        x = _some(seq, 3)
        for keep in {1, min(2, seq), seq, seq // 2 + 1} - {0}:
            # the first one, and of the rest the best, the earlier of two equal ones
            ranked = sorted(range(1, seq), key=lambda i: (-scores[i], i))
            chosen = sorted([0, *ranked[: keep - 1]][:seq])
            mask = np.isin(np.arange(seq), chosen).astype(np.int32)
            want = np.zeros((keep, 3))
            want[: len(chosen)] = x[chosen]
            given = {"keep_k": np.int32(keep), "keep_mask": _none(seq, dtype=np.int32)}
            out = _none(keep, 3)
            for got in (run(blocks.select_top_k_mask, tok_imp=scores, **given),
                        run(ml.top_k_mask, scores=scores, **given)):
                close(got["keep_mask"], mask)
            for got in (
                run(blocks.compact_rows_by_mask, h_in=x, keep_mask=mask, h_out=out),
                run(blocks.top_k_compact_rows, h_in=x, tok_imp=scores, h_out=out),
            ):
                close(got["h_out"], want, 0)
            for got in (run(ml.compact_rows, x_in=x, keep_mask=mask, x_out=out),
                        run(ml.top_k_compact_rows, x_in=x, scores=scores, x_out=out)):
                close(got["x_out"], want, 0)


# }}}
