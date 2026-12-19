"""Composable, verified Pipeline block builders (Pass #5).

Provides orthogonal building blocks that compose cleanly into multi-layer
:class:`~loopty.pipeline.Pipeline` graphs and work seamlessly with
:meth:`~loopty.pipeline.Pipeline.prune_dead_slices`,
:meth:`~loopty.pipeline.Pipeline.fit_budget`,
:meth:`~loopty.pipeline.Pipeline.plan_arena`, and
:func:`~loopty.pipeline.compile_pipeline`:

- :func:`linear_block` — dense 2D projection ``[T, D_in] @ [D_out, D_in]^T [+ bias]``
- :func:`residual_norm_block` — LayerNorm or RMSNorm with optional fused residual add
- :func:`mlp_block` — 2-layer feed-forward block (GELU/SiLU, optional SwiGLU)
- :func:`attention_block` — scaled dot-product self-attention (Q/K/V/O + softmax)
- :func:`encoder_stack` — complete multi-layer Transformer encoder ``Pipeline``

Zero top-level imports of ``loopy``, ``islpy``, ``pyopencl``, or ``lanky``.
"""

import math
from functools import lru_cache
from typing import Any

__all__ = [
    "attention_block",
    "encoder_stack",
    "linear_block",
    "mlp_block",
    "residual_norm_block",
]


@lru_cache(maxsize=1)
def _block_kernels() -> dict[str, Any]:
    """Lazily define and cache the reusable Loopty block kernels."""
    import numpy as np
    from lanky.terms import dims

    from loopty.arr import Arr
    from loopty.kernel import kernel
    from loopty.math import exp, sqrt, tanh
    from loopty.reduction import reduce_max, reduce_sum

    T, D, D_in, D_out = dims("T D D_in D_out")

    @kernel
    def linear_2d(
        x: Arr[T, D_in, np.float32],
        w: Arr[D_out, D_in, np.float32],
        out: Arr[T, D_out, np.float32],
    ):
        for t, o in out.dom:
            out[t, o] = reduce_sum(x[t, k] * w[o, k] for k in x.dom[t])

    @kernel
    def linear_bias_2d(
        x: Arr[T, D_in, np.float32],
        w: Arr[D_out, D_in, np.float32],
        bias: Arr[D_out, np.float32],
        out: Arr[T, D_out, np.float32],
    ):
        for t, o in out.dom:
            out[t, o] = bias[o] + reduce_sum(x[t, k] * w[o, k] for k in x.dom[t])

    @kernel
    def copy_2d(
        src: Arr[T, D, np.float32],
        dst: Arr[T, D, np.float32],
    ):
        for t, d in dst.dom:
            dst[t, d] = src[t, d]

    @kernel
    def residual_add_2d(
        a: Arr[T, D, np.float32],
        b: Arr[T, D, np.float32],
        out: Arr[T, D, np.float32],
    ):
        for t, d in out.dom:
            out[t, d] = a[t, d] + b[t, d]

    @kernel
    def layernorm_2d(
        x: Arr[T, D, np.float32],
        gamma: Arr[D, np.float32],
        beta: Arr[D, np.float32],
        inv_d: np.float32,
        eps: np.float32,
        out: Arr[T, D, np.float32],
    ):
        for t in out.dom:
            mean = reduce_sum(x[t, k1] for k1 in x.dom[t]) * inv_d
            var = (
                reduce_sum(
                    (x[t, k2] - mean) * (x[t, k2] - mean) for k2 in x.dom[t]
                )
                * inv_d
            )
            inv_std = np.float32(1.0) / sqrt(var + eps)
            for d in out.dom[t]:
                out[t, d] = (x[t, d] - mean) * inv_std * gamma[d] + beta[d]

    @kernel
    def residual_layernorm_2d(
        x: Arr[T, D, np.float32],
        residual: Arr[T, D, np.float32],
        gamma: Arr[D, np.float32],
        beta: Arr[D, np.float32],
        inv_d: np.float32,
        eps: np.float32,
        out: Arr[T, D, np.float32],
    ):
        for t in out.dom:
            mean = reduce_sum(x[t, k1] + residual[t, k1] for k1 in x.dom[t]) * inv_d
            var = (
                reduce_sum(
                    ((x[t, k2] + residual[t, k2]) - mean)
                    * ((x[t, k2] + residual[t, k2]) - mean)
                    for k2 in x.dom[t]
                )
                * inv_d
            )
            inv_std = np.float32(1.0) / sqrt(var + eps)
            for d in out.dom[t]:
                out[t, d] = (
                    ((x[t, d] + residual[t, d]) - mean) * inv_std * gamma[d] + beta[d]
                )

    @kernel
    def rmsnorm_2d(
        x: Arr[T, D, np.float32],
        gamma: Arr[D, np.float32],
        inv_d: np.float32,
        eps: np.float32,
        out: Arr[T, D, np.float32],
    ):
        for t in out.dom:
            ms = reduce_sum(x[t, k1] * x[t, k1] for k1 in x.dom[t]) * inv_d
            inv_rms = np.float32(1.0) / sqrt(ms + eps)
            for d in out.dom[t]:
                out[t, d] = x[t, d] * inv_rms * gamma[d]

    @kernel
    def residual_rmsnorm_2d(
        x: Arr[T, D, np.float32],
        residual: Arr[T, D, np.float32],
        gamma: Arr[D, np.float32],
        inv_d: np.float32,
        eps: np.float32,
        out: Arr[T, D, np.float32],
    ):
        for t in out.dom:
            ms = (
                reduce_sum(
                    (x[t, k1] + residual[t, k1]) * (x[t, k1] + residual[t, k1])
                    for k1 in x.dom[t]
                )
                * inv_d
            )
            inv_rms = np.float32(1.0) / sqrt(ms + eps)
            for d in out.dom[t]:
                out[t, d] = (x[t, d] + residual[t, d]) * inv_rms * gamma[d]

    @kernel
    def gelu_2d(
        x: Arr[T, D, np.float32],
        out: Arr[T, D, np.float32],
    ):
        for t, d in out.dom:
            out[t, d] = (
                np.float32(0.5)
                * x[t, d]
                * (
                    np.float32(1.0)
                    + tanh(
                        np.float32(0.79788456)
                        * (x[t, d] + np.float32(0.044715) * x[t, d] * x[t, d] * x[t, d])
                    )
                )
            )

    @kernel
    def silu_2d(
        x: Arr[T, D, np.float32],
        out: Arr[T, D, np.float32],
    ):
        for t, d in out.dom:
            out[t, d] = x[t, d] / (np.float32(1.0) + exp(-x[t, d]))

    @kernel
    def swiglu_2d(
        gate: Arr[T, D, np.float32],
        up: Arr[T, D, np.float32],
        out: Arr[T, D, np.float32],
    ):
        for t, d in out.dom:
            out[t, d] = (gate[t, d] / (np.float32(1.0) + exp(-gate[t, d]))) * up[t, d]

    @kernel
    def qk_scores_2d(
        q: Arr[T, D, np.float32],
        k: Arr[T, D, np.float32],
        inv_sqrt_d: np.float32,
        scores: Arr[T, T, np.float32],
    ):
        for t, s in scores.dom:
            scores[t, s] = (
                reduce_sum(q[t, d] * k[s, d] for d in q.dom[t]) * inv_sqrt_d
            )

    @kernel
    def softmax_2d(
        scores: Arr[T, T, np.float32],
        probs: Arr[T, T, np.float32],
    ):
        for t in probs.dom:
            mval = reduce_max(scores[t, s1] for s1 in scores.dom[t])
            denom = reduce_sum(exp(scores[t, s2] - mval) for s2 in scores.dom[t])
            for s in probs.dom[t]:
                probs[t, s] = exp(scores[t, s] - mval) / denom

    @kernel
    def sv_matmul_2d(
        probs: Arr[T, T, np.float32],
        v: Arr[T, D, np.float32],
        out: Arr[T, D, np.float32],
    ):
        for t, d in out.dom:
            out[t, d] = reduce_sum(probs[t, s] * v[s, d] for s in probs.dom[t])

    return {
        "linear_2d": linear_2d,
        "linear_bias_2d": linear_bias_2d,
        "copy_2d": copy_2d,
        "residual_add_2d": residual_add_2d,
        "layernorm_2d": layernorm_2d,
        "residual_layernorm_2d": residual_layernorm_2d,
        "rmsnorm_2d": rmsnorm_2d,
        "residual_rmsnorm_2d": residual_rmsnorm_2d,
        "gelu_2d": gelu_2d,
        "silu_2d": silu_2d,
        "swiglu_2d": swiglu_2d,
        "qk_scores_2d": qk_scores_2d,
        "softmax_2d": softmax_2d,
        "sv_matmul_2d": sv_matmul_2d,
    }


def _maybe_slice(buf: str, layer_var: str | None, stride: str | int | None) -> Any:
    from loopty.pipeline import SliceRef

    if layer_var is None or stride is None:
        return buf
    return SliceRef(buf, f"{layer_var} * ({stride})")


def linear_block(
    name: str,
    *,
    x: str,
    w: str,
    out: str,
    bias: str | None = None,
    layer_var: str | None = None,
    w_stride: str | int | None = None,
    bias_stride: str | int | None = None,
) -> list[Any]:
    """Build a dense linear projection stage ``out[t, o] = x[t] @ w[o]^T [+ bias]``."""
    from loopty.pipeline import Stage

    knls = _block_kernels()
    w_ref = _maybe_slice(w, layer_var, w_stride)
    if bias is not None:
        b_ref = _maybe_slice(bias, layer_var, bias_stride)
        return [
            Stage(
                knls["linear_bias_2d"],
                args={"x": x, "w": w_ref, "bias": b_ref, "out": out},
                name=name,
            )
        ]
    return [
        Stage(
            knls["linear_2d"],
            args={"x": x, "w": w_ref, "out": out},
            name=name,
        )
    ]


def residual_norm_block(
    name: str,
    *,
    x: str,
    out: str,
    gamma: str,
    beta: str | None = None,
    residual: str | None = None,
    norm: str = "layernorm",
    d_model: int | None = None,
    inv_d: float | str | None = None,
    eps: float = 1e-5,
    layer_var: str | None = None,
    norm_stride: str | int | None = None,
) -> list[Any]:
    """Build a LayerNorm or RMSNorm stage with optional fused residual add."""
    from loopty.pipeline import Stage

    norm_key = norm.strip().lower()
    if norm_key not in ("layernorm", "rmsnorm"):
        raise ValueError(
            f"norm must be 'layernorm' or 'rmsnorm', got {norm!r}"
        )
    if inv_d is None:
        if d_model is None or d_model <= 0:
            raise ValueError("residual_norm_block requires positive d_model or inv_d")
        inv_d_val: float | str = 1.0 / float(d_model)
    else:
        inv_d_val = inv_d

    knls = _block_kernels()
    g_ref = _maybe_slice(gamma, layer_var, norm_stride)

    if norm_key == "layernorm":
        if beta is None:
            raise ValueError("layernorm requires beta buffer name")
        b_ref = _maybe_slice(beta, layer_var, norm_stride)
        if residual is not None:
            return [
                Stage(
                    knls["residual_layernorm_2d"],
                    args={
                        "x": x,
                        "residual": residual,
                        "gamma": g_ref,
                        "beta": b_ref,
                        "inv_d": inv_d_val,
                        "eps": float(eps),
                        "out": out,
                    },
                    name=name,
                )
            ]
        return [
            Stage(
                knls["layernorm_2d"],
                args={
                    "x": x,
                    "gamma": g_ref,
                    "beta": b_ref,
                    "inv_d": inv_d_val,
                    "eps": float(eps),
                    "out": out,
                },
                name=name,
            )
        ]

    # RMSNorm
    if residual is not None:
        return [
            Stage(
                knls["residual_rmsnorm_2d"],
                args={
                    "x": x,
                    "residual": residual,
                    "gamma": g_ref,
                    "inv_d": inv_d_val,
                    "eps": float(eps),
                    "out": out,
                },
                name=name,
            )
        ]
    return [
        Stage(
            knls["rmsnorm_2d"],
            args={
                "x": x,
                "gamma": g_ref,
                "inv_d": inv_d_val,
                "eps": float(eps),
                "out": out,
            },
            name=name,
        )
    ]


def mlp_block(
    name: str,
    *,
    x: str,
    w_up: str,
    w_down: str,
    out: str,
    scratch_hid: str,
    scratch_act: str | None = None,
    b_up: str | None = None,
    b_down: str | None = None,
    activation: str = "gelu",
    w_gate: str | None = None,
    b_gate: str | None = None,
    scratch_gate: str | None = None,
    layer_var: str | None = None,
    up_stride: str | int | None = None,
    down_stride: str | int | None = None,
    up_bias_stride: str | int | None = None,
    down_bias_stride: str | int | None = None,
) -> list[Any]:
    """Build a feed-forward MLP block (up-proj -> GELU/SiLU/SwiGLU -> down-proj)."""
    from loopty.pipeline import Stage

    act_key = activation.strip().lower()
    if act_key not in ("gelu", "silu"):
        raise ValueError(
            f"activation must be 'gelu' or 'silu', got {activation!r}"
        )
    knls = _block_kernels()
    act_out = scratch_act or scratch_hid
    stages: list[Any] = []

    stages.extend(
        linear_block(
            f"{name}_up",
            x=x,
            w=w_up,
            out=scratch_hid,
            bias=b_up,
            layer_var=layer_var,
            w_stride=up_stride,
            bias_stride=up_bias_stride,
        )
    )
    if w_gate is not None:
        gate_buf = scratch_gate or f"{name}_gate_buf"
        stages.extend(
            linear_block(
                f"{name}_gate",
                x=x,
                w=w_gate,
                out=gate_buf,
                bias=b_gate,
                layer_var=layer_var,
                w_stride=up_stride,
                bias_stride=up_bias_stride,
            )
        )
        stages.append(
            Stage(
                knls["swiglu_2d"],
                args={"gate": gate_buf, "up": scratch_hid, "out": act_out},
                name=f"{name}_swiglu",
            )
        )
    else:
        act_knl = knls["gelu_2d"] if act_key == "gelu" else knls["silu_2d"]
        stages.append(
            Stage(
                act_knl,
                args={"x": scratch_hid, "out": act_out},
                name=f"{name}_{act_key}",
            )
        )

    stages.extend(
        linear_block(
            f"{name}_down",
            x=act_out,
            w=w_down,
            out=out,
            bias=b_down,
            layer_var=layer_var,
            w_stride=down_stride,
            bias_stride=down_bias_stride,
        )
    )
    return stages


def attention_block(
    name: str,
    *,
    x: str,
    w_q: str,
    w_k: str,
    w_v: str,
    w_o: str,
    out: str,
    scratch_q: str,
    scratch_k: str,
    scratch_v: str,
    scratch_scores: str,
    scratch_probs: str,
    scratch_attn: str,
    inv_sqrt_d: float | str,
    b_q: str | None = None,
    b_k: str | None = None,
    b_v: str | None = None,
    b_o: str | None = None,
    layer_var: str | None = None,
    proj_stride: str | int | None = None,
    bias_stride: str | int | None = None,
) -> list[Any]:
    """Build scaled dot-product self-attention (Q/K/V, scores, softmax, SV, O)."""
    from loopty.pipeline import Stage

    knls = _block_kernels()
    stages: list[Any] = []
    stages.extend(
        linear_block(
            f"{name}_q_proj",
            x=x,
            w=w_q,
            out=scratch_q,
            bias=b_q,
            layer_var=layer_var,
            w_stride=proj_stride,
            bias_stride=bias_stride,
        )
    )
    stages.extend(
        linear_block(
            f"{name}_k_proj",
            x=x,
            w=w_k,
            out=scratch_k,
            bias=b_k,
            layer_var=layer_var,
            w_stride=proj_stride,
            bias_stride=bias_stride,
        )
    )
    stages.extend(
        linear_block(
            f"{name}_v_proj",
            x=x,
            w=w_v,
            out=scratch_v,
            bias=b_v,
            layer_var=layer_var,
            w_stride=proj_stride,
            bias_stride=bias_stride,
        )
    )
    stages.append(
        Stage(
            knls["qk_scores_2d"],
            args={
                "q": scratch_q,
                "k": scratch_k,
                "inv_sqrt_d": inv_sqrt_d,
                "scores": scratch_scores,
            },
            name=f"{name}_qk_scores",
        )
    )
    stages.append(
        Stage(
            knls["softmax_2d"],
            args={"scores": scratch_scores, "probs": scratch_probs},
            name=f"{name}_softmax",
        )
    )
    stages.append(
        Stage(
            knls["sv_matmul_2d"],
            args={"probs": scratch_probs, "v": scratch_v, "out": scratch_attn},
            name=f"{name}_sv_proj",
        )
    )
    stages.extend(
        linear_block(
            f"{name}_o_proj",
            x=scratch_attn,
            w=w_o,
            out=out,
            bias=b_o,
            layer_var=layer_var,
            w_stride=proj_stride,
            bias_stride=bias_stride,
        )
    )
    return stages


def encoder_stack(
    name: str,
    *,
    n_layers: int | str,
    d_model: int,
    d_ff: int,
    seq_len: int | None = None,
    norm: str = "layernorm",
    activation: str = "gelu",
    pre_norm: bool = True,
    eps: float = 1e-5,
    alignment: int = 64,
) -> Any:
    """Assemble a verified multi-layer Transformer encoder ``Pipeline``.

    Supports interchangeable ``norm`` (``"layernorm"`` | ``"rmsnorm"``),
    ``activation`` (``"gelu"`` | ``"silu"``), and ``pre_norm`` (``True`` |
    ``False``). The resulting ``Pipeline`` composes orthogonally with
    :meth:`~loopty.pipeline.Pipeline.prune_dead_slices`,
    :meth:`~loopty.pipeline.Pipeline.fit_budget`, and
    :func:`~loopty.pipeline.compile_pipeline`.
    """
    import numpy as np

    from loopty.pipeline import BufferSpec, LoopStage, Pipeline, ScratchBuffer, Stage

    if d_model <= 0 or d_ff <= 0:
        raise ValueError(f"d_model and d_ff must be positive, got ({d_model}, {d_ff})")
    if isinstance(n_layers, int) and n_layers <= 0:
        raise ValueError(f"n_layers must be positive, got {n_layers}")

    norm_key = norm.strip().lower()
    if norm_key not in ("layernorm", "rmsnorm"):
        raise ValueError(f"norm must be 'layernorm' or 'rmsnorm', got {norm!r}")

    knls = _block_kernels()
    inv_sqrt_d = 1.0 / math.sqrt(float(d_model))
    proj_stride = d_model * d_model
    up_stride = d_ff * d_model
    down_stride = d_model * d_ff
    norm_stride = d_model

    # Build one Transformer layer inside LoopStage(var="layer", count=n_layers)
    layer_stages: list[Any] = []
    beta1 = "ln1_b" if norm_key == "layernorm" else None
    beta2 = "ln2_b" if norm_key == "layernorm" else None

    if pre_norm:
        layer_stages.extend(
            residual_norm_block(
                "attn_norm",
                x="cur",
                out="norm_buf",
                gamma="ln1_g",
                beta=beta1,
                norm=norm_key,
                d_model=d_model,
                eps=eps,
                layer_var="layer",
                norm_stride=norm_stride,
            )
        )
        layer_stages.extend(
            attention_block(
                "attn",
                x="norm_buf",
                w_q="w_q",
                w_k="w_k",
                w_v="w_v",
                w_o="w_o",
                out="attn_out",
                scratch_q="q_buf",
                scratch_k="k_buf",
                scratch_v="v_buf",
                scratch_scores="scores_buf",
                scratch_probs="probs_buf",
                scratch_attn="sv_buf",
                inv_sqrt_d=inv_sqrt_d,
                layer_var="layer",
                proj_stride=proj_stride,
            )
        )
        layer_stages.append(
            Stage(
                knls["residual_add_2d"],
                args={"a": "cur", "b": "attn_out", "out": "mid_buf"},
                name="attn_residual",
            )
        )
        layer_stages.extend(
            residual_norm_block(
                "ffn_norm",
                x="mid_buf",
                out="norm2_buf",
                gamma="ln2_g",
                beta=beta2,
                norm=norm_key,
                d_model=d_model,
                eps=eps,
                layer_var="layer",
                norm_stride=norm_stride,
            )
        )
        layer_stages.extend(
            mlp_block(
                "ffn",
                x="norm2_buf",
                w_up="w_up",
                w_down="w_down",
                out="ffn_out",
                scratch_hid="ffn_hid",
                scratch_act="ffn_act",
                activation=activation,
                layer_var="layer",
                up_stride=up_stride,
                down_stride=down_stride,
            )
        )
        layer_stages.append(
            Stage(
                knls["residual_add_2d"],
                args={"a": "mid_buf", "b": "ffn_out", "out": "cur"},
                name="ffn_residual",
            )
        )
    else:
        # Post-norm (BERT / FinBERT style): Attn -> Add&Norm -> FFN -> Add&Norm
        layer_stages.extend(
            attention_block(
                "attn",
                x="cur",
                w_q="w_q",
                w_k="w_k",
                w_v="w_v",
                w_o="w_o",
                out="attn_out",
                scratch_q="q_buf",
                scratch_k="k_buf",
                scratch_v="v_buf",
                scratch_scores="scores_buf",
                scratch_probs="probs_buf",
                scratch_attn="sv_buf",
                inv_sqrt_d=inv_sqrt_d,
                layer_var="layer",
                proj_stride=proj_stride,
            )
        )
        layer_stages.extend(
            residual_norm_block(
                "attn_add_norm",
                x="attn_out",
                residual="cur",
                out="mid_buf",
                gamma="ln1_g",
                beta=beta1,
                norm=norm_key,
                d_model=d_model,
                eps=eps,
                layer_var="layer",
                norm_stride=norm_stride,
            )
        )
        layer_stages.extend(
            mlp_block(
                "ffn",
                x="mid_buf",
                w_up="w_up",
                w_down="w_down",
                out="ffn_out",
                scratch_hid="ffn_hid",
                scratch_act="ffn_act",
                activation=activation,
                layer_var="layer",
                up_stride=up_stride,
                down_stride=down_stride,
            )
        )
        layer_stages.extend(
            residual_norm_block(
                "ffn_add_norm",
                x="ffn_out",
                residual="mid_buf",
                out="cur",
                gamma="ln2_g",
                beta=beta2,
                norm=norm_key,
                d_model=d_model,
                eps=eps,
                layer_var="layer",
                norm_stride=norm_stride,
            )
        )

    stages = [
        Stage(knls["copy_2d"], args={"src": "H_in", "dst": "cur"}, name="embed_copy"),
        LoopStage("layer", n_layers, layer_stages, name="encoder_layers"),
        Stage(knls["copy_2d"], args={"src": "cur", "dst": "H_out"}, name="out_copy"),
    ]

    l_dim = n_layers
    t_dim: Any = "T"
    inputs: dict[str, BufferSpec] = {
        "H_in": BufferSpec("H_in", shape=(t_dim, d_model), dtype=np.float32),
        "w_q": BufferSpec("w_q", shape=(l_dim, d_model, d_model), dtype=np.float32),
        "w_k": BufferSpec("w_k", shape=(l_dim, d_model, d_model), dtype=np.float32),
        "w_v": BufferSpec("w_v", shape=(l_dim, d_model, d_model), dtype=np.float32),
        "w_o": BufferSpec("w_o", shape=(l_dim, d_model, d_model), dtype=np.float32),
        "w_up": BufferSpec("w_up", shape=(l_dim, d_ff, d_model), dtype=np.float32),
        "w_down": BufferSpec("w_down", shape=(l_dim, d_model, d_ff), dtype=np.float32),
        "ln1_g": BufferSpec("ln1_g", shape=(l_dim, d_model), dtype=np.float32),
        "ln2_g": BufferSpec("ln2_g", shape=(l_dim, d_model), dtype=np.float32),
    }
    if norm_key == "layernorm":
        inputs["ln1_b"] = BufferSpec("ln1_b", shape=(l_dim, d_model), dtype=np.float32)
        inputs["ln2_b"] = BufferSpec("ln2_b", shape=(l_dim, d_model), dtype=np.float32)

    outputs = {
        "H_out": BufferSpec("H_out", shape=(t_dim, d_model), dtype=np.float32),
    }

    scratch: dict[str, ScratchBuffer] = {
        "cur": ScratchBuffer("cur", shape=(t_dim, d_model), dtype=np.float32),
        "mid_buf": ScratchBuffer("mid_buf", shape=(t_dim, d_model), dtype=np.float32),
        "q_buf": ScratchBuffer("q_buf", shape=(t_dim, d_model), dtype=np.float32),
        "k_buf": ScratchBuffer("k_buf", shape=(t_dim, d_model), dtype=np.float32),
        "v_buf": ScratchBuffer("v_buf", shape=(t_dim, d_model), dtype=np.float32),
        "scores_buf": ScratchBuffer(
            "scores_buf", shape=(t_dim, t_dim), dtype=np.float32
        ),
        "probs_buf": ScratchBuffer(
            "probs_buf", shape=(t_dim, t_dim), dtype=np.float32
        ),
        "sv_buf": ScratchBuffer("sv_buf", shape=(t_dim, d_model), dtype=np.float32),
        "attn_out": ScratchBuffer("attn_out", shape=(t_dim, d_model), dtype=np.float32),
        "ffn_hid": ScratchBuffer("ffn_hid", shape=(t_dim, d_ff), dtype=np.float32),
        "ffn_act": ScratchBuffer("ffn_act", shape=(t_dim, d_ff), dtype=np.float32),
        "ffn_out": ScratchBuffer("ffn_out", shape=(t_dim, d_model), dtype=np.float32),
    }
    if pre_norm:
        scratch["norm_buf"] = ScratchBuffer(
            "norm_buf", shape=(t_dim, d_model), dtype=np.float32
        )
        scratch["norm2_buf"] = ScratchBuffer(
            "norm2_buf", shape=(t_dim, d_model), dtype=np.float32
        )

    hints: dict[str, int] = {"D": d_model}
    if seq_len is not None:
        hints["T"] = int(seq_len)
    if isinstance(n_layers, int):
        hints["n_layers"] = int(n_layers)

    return Pipeline(
        name,
        stages,
        inputs=inputs,
        outputs=outputs,
        scratch=scratch,
        alignment=alignment,
        size_hints=hints,
    )
