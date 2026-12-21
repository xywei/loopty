# ruff: noqa: F821
"""Textbook, shape-polymorphic elemental ML/tensor computation primitives.

Every kernel in this module is a short (5–20 line), immediately auditable math
specification with:

- Zero hardcoded model dimensions (no fixed hidden sizes, head counts, or
  sequence lengths — every shape axis is a symbolic ``Dim``).
- Body-local ``name: Arr[...]`` temporaries only (zero deprecated
  ``Scratch[...]`` parameters and zero ``DeprecationWarning``s).
- ``0 REFUTED`` obligations under :class:`~loopty.oracle.IslOracle`.
- Dual execution: runs natively in Python on NumPy arrays AND compiles cleanly
  through :class:`~loopty.schedule.Schedule` to C, WebAssembly, and OpenCL.
- Composable with Loopty transforms: ``Schedule(linear).quantize("w", "W7A8")``,
  :func:`~loopty.fusion.fuse_kernels`, :meth:`~loopty.pipeline.Pipeline.fuse_stages`,
  and :func:`schedule_mha` (``.fuse(...) + .contract(...) + .vectorize(...)``).

Zero top-level imports of ``numpy``, ``loopy``, ``islpy``, ``pyopencl``, or
``lanky`` — kernels are constructed lazily on first attribute access.
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    compact_rows: Any
    embedding_lookup_i8: Any
    gelu: Any
    layernorm: Any
    linear: Any
    multi_head_attention: Any
    multi_head_attention_with_importance: Any
    pooler_tanh_classifier: Any
    quant_row_i8: Any
    residual_layernorm: Any
    top_k_compact_rows: Any
    top_k_mask: Any

_LAZY_ML_KERNELS: frozenset[str] = frozenset(
    {
        "compact_rows",
        "embedding_lookup_i8",
        "gelu",
        "layernorm",
        "linear",
        "multi_head_attention",
        "multi_head_attention_with_importance",
        "pooler_tanh_classifier",
        "quant_row_i8",
        "residual_layernorm",
        "top_k_compact_rows",
        "top_k_mask",
    }
)

__all__ = [
    "compact_rows",
    "embedding_lookup_i8",
    "gelu",
    "layernorm",
    "linear",
    "multi_head_attention",
    "multi_head_attention_with_importance",
    "pooler_tanh_classifier",
    "quant_row_i8",
    "residual_layernorm",
    "schedule_mha",
    "top_k_compact_rows",
    "top_k_mask",
]


@lru_cache(maxsize=1)
def _ml_kernels() -> dict[str, Any]:
    """Lazily define and cache the elemental ML/tensor ``@kernel`` specs."""
    import numpy as np

    from loopty import Arr, Fin, dims, kernel, reduce_max, reduce_sum
    from loopty.math import abs as l_abs
    from loopty.math import exp, fmax, fmin, rint, sqrt, tanh, where

    nt, m, k, d, vocab, seq, nh, hd, keep_k, nc = dims(
        "nt m k d vocab seq nh hd keep_k nc"
    )

    @kernel
    def linear(
        x: Arr[Fin[nt], Fin[k], np.float32],
        w: Arr[Fin[m], Fin[k], np.float32],
        b: Arr[Fin[m], np.float32],
        out: Arr[Fin[nt], Fin[m], np.float32],
    ):
        """FP32 linear projection ``out[p, o] = b[o] + sum_j x[p, j] * w[o, j]``."""
        for p, o in out.dom:
            out[p, o] = b[o] + reduce_sum(x[p, j] * w[o, j] for j in w.dom[o])

    @kernel
    def embedding_lookup_i8(
        token_ids: Arr[Fin[nt], Fin[vocab]],
        we_q: Arr[Fin[vocab], Fin[d], np.int8],
        we_scale: Arr[Fin[vocab], np.float32],
        pos_emb: Arr[Fin[nt], Fin[d], np.float32],
        tok_type_emb: Arr[Fin[d], np.float32],
        out: Arr[Fin[nt], Fin[d], np.float32],
    ):
        """Dequantized int8 embedding gather + positional and token-type sum."""
        for p, i in out.dom:
            out[p, i] = (
                (np.float32(0.0) + we_q[token_ids[p], i]) * we_scale[token_ids[p]]
                + pos_emb[p, i]
                + tok_type_emb[i]
            )

    @kernel
    def layernorm(
        x: Arr[Fin[nt], Fin[d], np.float32],
        weight: Arr[Fin[d], np.float32],
        bias: Arr[Fin[d], np.float32],
        inv_d: np.float32,
        eps: np.float32,
        out: Arr[Fin[nt], Fin[d], np.float32],
    ):
        """Row-wise LayerNorm with affine ``weight`` and ``bias``."""
        mu: Arr[Fin[nt], np.float32]
        inv_std: Arr[Fin[nt], np.float32]
        for p in out.dom:
            mu[p] = reduce_sum(x[p, i1] for i1 in x.dom[p]) * inv_d
            inv_std[p] = np.float32(1.0) / sqrt(
                reduce_sum((x[p, i2] - mu[p]) * (x[p, i2] - mu[p]) for i2 in x.dom[p])
                * inv_d
                + eps
            )
            for i3 in out.dom[p]:
                out[p, i3] = (x[p, i3] - mu[p]) * inv_std[p] * weight[i3] + bias[i3]

    @kernel
    def residual_layernorm(
        x: Arr[Fin[nt], Fin[d], np.float32],
        residual: Arr[Fin[nt], Fin[d], np.float32],
        weight: Arr[Fin[d], np.float32],
        bias: Arr[Fin[d], np.float32],
        inv_d: np.float32,
        eps: np.float32,
        out: Arr[Fin[nt], Fin[d], np.float32],
    ):
        """Post-LN residual addition ``x + residual`` followed by row-wise LayerNorm."""
        buf: Arr[Fin[nt], Fin[d], np.float32]
        mu: Arr[Fin[nt], np.float32]
        inv_std: Arr[Fin[nt], np.float32]
        for p in out.dom:
            for i0 in buf.dom[p]:
                buf[p, i0] = x[p, i0] + residual[p, i0]
            mu[p] = reduce_sum(buf[p, i1] for i1 in buf.dom[p]) * inv_d
            inv_std[p] = np.float32(1.0) / sqrt(
                reduce_sum(
                    (buf[p, i2] - mu[p]) * (buf[p, i2] - mu[p]) for i2 in buf.dom[p]
                )
                * inv_d
                + eps
            )
            for i3 in out.dom[p]:
                out[p, i3] = (
                    (buf[p, i3] - mu[p]) * inv_std[p] * weight[i3] + bias[i3]
                )

    @kernel
    def gelu(
        x: Arr[Fin[nt], Fin[k], np.float32],
        out: Arr[Fin[nt], Fin[k], np.float32],
    ):
        """Elementwise tanh-approximation GELU activation."""
        for p, j in out.dom:
            out[p, j] = (
                np.float32(0.5)
                * x[p, j]
                * (
                    np.float32(1.0)
                    + tanh(
                        np.float32(0.7978845608)
                        * (x[p, j] + np.float32(0.044715) * x[p, j] * x[p, j] * x[p, j])
                    )
                )
            )

    @kernel
    def quant_row_i8(
        x: Arr[Fin[nt], Fin[k], np.float32],
        x_q: Arr[Fin[nt], Fin[k], np.int8],
        x_scale: Arr[Fin[nt], np.float32],
        x_sum: Arr[Fin[nt], np.int32],
    ):
        """Per-row dynamic symmetric int8 quantization + exact int32 row sum."""
        amax: Arr[Fin[nt], np.float32]
        inv_s: Arr[Fin[nt], np.float32]
        for p in x_scale.dom:
            amax[p] = np.float32(0.0)
            for j1 in x.dom[p]:
                amax[p] = fmax(amax[p], l_abs(x[p, j1]))
            x_scale[p] = fmax(amax[p] / np.float32(127.0), np.float32(1e-30))
            inv_s[p] = np.float32(1.0) / x_scale[p]
            for j2 in x_q.dom[p]:
                x_q[p, j2] = np.int8(0) + rint(
                    fmin(
                        fmax(x[p, j2] * inv_s[p], np.float32(-127.0)),
                        np.float32(127.0),
                    )
                )
            x_sum[p] = reduce_sum(np.int32(0) + x_q[p, j3] for j3 in x_q.dom[p])

    @kernel
    def multi_head_attention(
        q: Arr[Fin[seq], Fin[nh], Fin[hd], np.float32],
        k: Arr[Fin[seq], Fin[nh], Fin[hd], np.float32],
        v: Arr[Fin[seq], Fin[nh], Fin[hd], np.float32],
        inv_sqrt_d: np.float32,
        out: Arr[Fin[seq], Fin[nh], Fin[hd], np.float32],
    ):
        """Shape-polymorphic 3D ``[seq, nh, hd]`` multi-head self-attention."""
        scores: Arr[Fin[nh], Fin[seq], Fin[seq], np.float32]
        m_buf: Arr[Fin[nh], Fin[seq], np.float32]
        exps: Arr[Fin[nh], Fin[seq], Fin[seq], np.float32]
        inv_l: Arr[Fin[nh], Fin[seq], np.float32]
        probs: Arr[Fin[nh], Fin[seq], Fin[seq], np.float32]
        for h1, i1, j1 in scores.dom:
            scores[h1, i1, j1] = inv_sqrt_d * reduce_sum(
                q[i1, h1, e1] * k[j1, h1, e1] for e1 in q.dom[i1, h1]
            )
        for h2 in m_buf.dom:
            for i2 in m_buf.dom[h2]:
                m_buf[h2, i2] = reduce_max(
                    scores[h2, i2, j2] for j2 in scores.dom[h2, i2]
                )
                for j3 in exps.dom[h2, i2]:
                    exps[h2, i2, j3] = exp(scores[h2, i2, j3] - m_buf[h2, i2])
                inv_l[h2, i2] = np.float32(1.0) / reduce_sum(
                    exps[h2, i2, j4] for j4 in exps.dom[h2, i2]
                )
                for j5 in probs.dom[h2, i2]:
                    probs[h2, i2, j5] = exps[h2, i2, j5] * inv_l[h2, i2]
        for h3 in m_buf.dom:
            for i3 in m_buf.dom[h3]:
                for e3 in out.dom[i3, h3]:
                    out[i3, h3, e3] = reduce_sum(
                        probs[h3, i3, j6] * v[j6, h3, e3]
                        for j6 in probs.dom[h3, i3]
                    )

    @kernel
    def multi_head_attention_with_importance(
        q: Arr[Fin[seq], Fin[nh], Fin[hd], np.float32],
        k: Arr[Fin[seq], Fin[nh], Fin[hd], np.float32],
        v: Arr[Fin[seq], Fin[nh], Fin[hd], np.float32],
        inv_sqrt_d: np.float32,
        out: Arr[Fin[seq], Fin[nh], Fin[hd], np.float32],
        tok_imp: Arr[Fin[seq], np.float32],
    ):
        """3D ``[seq, nh, hd]`` multi-head attention with per-key ``tok_imp``."""
        scores: Arr[Fin[nh], Fin[seq], Fin[seq], np.float32]
        m_buf: Arr[Fin[nh], Fin[seq], np.float32]
        exps: Arr[Fin[nh], Fin[seq], Fin[seq], np.float32]
        inv_l: Arr[Fin[nh], Fin[seq], np.float32]
        probs: Arr[Fin[nh], Fin[seq], Fin[seq], np.float32]
        for h1, i1, j1 in scores.dom:
            scores[h1, i1, j1] = inv_sqrt_d * reduce_sum(
                q[i1, h1, e1] * k[j1, h1, e1] for e1 in q.dom[i1, h1]
            )
        for h2 in m_buf.dom:
            for i2 in m_buf.dom[h2]:
                m_buf[h2, i2] = reduce_max(
                    scores[h2, i2, j2] for j2 in scores.dom[h2, i2]
                )
                for j3 in exps.dom[h2, i2]:
                    exps[h2, i2, j3] = exp(scores[h2, i2, j3] - m_buf[h2, i2])
                inv_l[h2, i2] = np.float32(1.0) / reduce_sum(
                    exps[h2, i2, j4] for j4 in exps.dom[h2, i2]
                )
                for j5 in probs.dom[h2, i2]:
                    probs[h2, i2, j5] = exps[h2, i2, j5] * inv_l[h2, i2]
        for h3 in m_buf.dom:
            for i3 in m_buf.dom[h3]:
                for e3 in out.dom[i3, h3]:
                    out[i3, h3, e3] = reduce_sum(
                        probs[h3, i3, j6] * v[j6, h3, e3]
                        for j6 in probs.dom[h3, i3]
                    )
        for j7 in tok_imp.dom:
            tok_imp[j7] = reduce_sum(
                probs[h4, i4, j7] for h4 in probs.dom for i4 in probs.dom[h4]
            )

    @kernel
    def top_k_mask(
        scores: Arr[Fin[seq], np.float32],
        keep_k: np.int32,
        keep_mask: Arr[Fin[seq], np.int32],
    ):
        """Deterministic mask keeping row ``0`` + top ``keep_k - 1`` scored rows."""
        for i in keep_mask.dom:
            better = reduce_sum(
                where(
                    j > np.int32(0),
                    where(
                        scores[j] > scores[i],
                        np.int32(1),
                        where(
                            scores[j] == scores[i],
                            where(j < i, np.int32(1), np.int32(0)),
                            np.int32(0),
                        ),
                    ),
                    np.int32(0),
                )
                for j in scores.dom
            )
            keep_mask[i] = where(
                i == np.int32(0),
                np.int32(1),
                where(better < keep_k - np.int32(1), np.int32(1), np.int32(0)),
            )

    @kernel
    def compact_rows(
        x_in: Arr[Fin[seq], Fin[d], np.float32],
        keep_mask: Arr[Fin[seq], np.int32],
        x_out: Arr[Fin[keep_k], Fin[d], np.float32],
    ):
        """Compact masked rows of ``x_in`` into ``x_out`` preserving ascending order."""
        dst_pos: Arr[Fin[seq], np.int32]
        for i in dst_pos.dom:
            dst_pos[i] = reduce_sum(
                where(j < i, keep_mask[j], np.int32(0)) for j in keep_mask.dom
            )
        for dst, c in x_out.dom:
            x_out[dst, c] = reduce_sum(
                where(
                    keep_mask[i] != np.int32(0),
                    where(dst_pos[i] == dst, x_in[i, c], np.float32(0.0)),
                    np.float32(0.0),
                )
                for i in x_in.dom
            )

    @kernel
    def top_k_compact_rows(
        x_in: Arr[Fin[seq], Fin[d], np.float32],
        scores: Arr[Fin[seq], np.float32],
        x_out: Arr[Fin[keep_k], Fin[d], np.float32],
    ):
        """Keep row ``0`` + top ``keep_k - 1`` scored rows in ascending row order."""
        keep_mask: Arr[Fin[seq], np.int32]
        dst_pos: Arr[Fin[seq], np.int32]
        for i in keep_mask.dom:
            better = reduce_sum(
                where(
                    j > np.int32(0),
                    where(
                        scores[j] > scores[i],
                        np.int32(1),
                        where(
                            scores[j] == scores[i],
                            where(j < i, np.int32(1), np.int32(0)),
                            np.int32(0),
                        ),
                    ),
                    np.int32(0),
                )
                for j in scores.dom
            )
            keep_mask[i] = where(
                i == np.int32(0),
                np.int32(1),
                where(
                    better < x_out.dom.size - np.int32(1),
                    np.int32(1),
                    np.int32(0),
                ),
            )
        for i in dst_pos.dom:
            dst_pos[i] = reduce_sum(
                where(j < i, keep_mask[j], np.int32(0)) for j in keep_mask.dom
            )
        for dst, c in x_out.dom:
            x_out[dst, c] = reduce_sum(
                where(
                    keep_mask[i] != np.int32(0),
                    where(dst_pos[i] == dst, x_in[i, c], np.float32(0.0)),
                    np.float32(0.0),
                )
                for i in x_in.dom
            )

    @kernel
    def pooler_tanh_classifier(
        pool_pre: Arr[Fin[d], np.float32],
        cls_w: Arr[Fin[nc], Fin[d], np.float32],
        cls_b: Arr[Fin[nc], np.float32],
        logits: Arr[Fin[nc], np.float32],
        probs: Arr[Fin[nc], np.float32],
    ):
        """Tanh pooler + linear classification head + numerically stable softmax."""
        pooled: Arr[Fin[d], np.float32]
        exps: Arr[Fin[nc], np.float32]
        for j in pooled.dom:
            pooled[j] = tanh(pool_pre[j])
        for c in logits.dom:
            logits[c] = cls_b[c] + reduce_sum(
                pooled[j] * cls_w[c, j] for j in cls_w.dom[c]
            )
        m_val = reduce_max(logits[c1] for c1 in logits.dom)
        for c2 in exps.dom:
            exps[c2] = exp(logits[c2] - m_val)
        inv_l = np.float32(1.0) / reduce_sum(exps[c3] for c3 in exps.dom)
        for c4 in probs.dom:
            probs[c4] = exps[c4] * inv_l

    return {
        "compact_rows": compact_rows,
        "embedding_lookup_i8": embedding_lookup_i8,
        "gelu": gelu,
        "layernorm": layernorm,
        "linear": linear,
        "multi_head_attention": multi_head_attention,
        "multi_head_attention_with_importance": multi_head_attention_with_importance,
        "pooler_tanh_classifier": pooler_tanh_classifier,
        "quant_row_i8": quant_row_i8,
        "residual_layernorm": residual_layernorm,
        "top_k_compact_rows": top_k_compact_rows,
        "top_k_mask": top_k_mask,
    }


def schedule_mha(
    kernel: Any = None,
    target: str = "wasm",
    *,
    vector_width: int | None = None,
) -> Any:
    """Build a checked fused + storage-contracted + vectorized MHA ``Schedule``.

    Fuses the ``Q·K^T`` score dot-product, row-wise softmax, and ``P·V``
    accumulation along ``(head, query_row)`` so ``scores``, ``m_buf``,
    ``exps``, ``inv_l`` (and ``probs`` when ``tok_imp`` is absent) contract
    from ``O(nh * seq^2)`` to ``O(seq)`` / scalar windows via ISL-verified
    :meth:`~loopty.schedule.Schedule.contract`, then vectorizes an inner loop
    (``e3`` on CPU/Wasm targets; ``j5`` on OpenCL so no reduction encloses a
    ``vec`` loop).
    """
    from loopty import Schedule

    knl = _ml_kernels()["multi_head_attention"] if kernel is None else kernel
    sched = (
        Schedule(knl, target=target)
        .fuse(knl.i1, knl.i2, knl.i3)
        .contract(knl.scores)
        .contract(knl.m_buf)
        .contract(knl.exps)
        .contract(knl.inv_l)
    )
    param_names = {name for name, _ in knl.term.params}
    if "tok_imp" not in param_names:
        sched = sched.contract(knl.probs)
    if target == "opencl":
        return sched.vectorize(knl.j5, 4 if vector_width is None else vector_width)
    return sched.vectorize(knl.e3, vector_width)


def __getattr__(name: str) -> Any:
    if name in _LAZY_ML_KERNELS:
        return _ml_kernels()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
