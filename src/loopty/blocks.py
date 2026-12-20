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
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    compact_rows_by_mask: Any
    embedding_lookup_i8_layernorm_quant: Any
    gelu_quant_row: Any
    layernorm_quant_row: Any
    mha_with_importance: Any
    quant_row_i8: Any
    residual_layernorm_quant_row: Any
    select_top_k_mask: Any
    top_k_compact_rows: Any
    w7a8_gemm: Any
    w7a8_linear: Any

__all__ = [
    "attention_block",
    "compact_rows_by_mask",
    "embedding_lookup_i8_layernorm_quant",
    "encoder_stack",
    "gelu_quant_row",
    "layernorm_quant_block",
    "layernorm_quant_row",
    "linear_block",
    "mha_with_importance",
    "mlp_block",
    "pack_w7a8_r4k16",
    "quant_row_i8",
    "residual_layernorm_quant_row",
    "residual_norm_block",
    "select_top_k_mask",
    "top_k_compact_rows",
    "unpack_w7a8_r4k16",
    "w7a8_gemm",
    "w7a8_linear",
    "w7a8_linear_block",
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


# ---------------------------------------------------------------------------
# Zero-glue W7A8, fused row-quantizing epilogues, MHA-importance & top-K
# ---------------------------------------------------------------------------

_LAZY_ZERO_GLUE_KERNELS: frozenset[str] = frozenset(
    {
        "w7a8_gemm",
        "w7a8_linear",
        "quant_row_i8",
        "layernorm_quant_row",
        "residual_layernorm_quant_row",
        "gelu_quant_row",
        "embedding_lookup_i8_layernorm_quant",
        "mha_with_importance",
        "select_top_k_mask",
        "compact_rows_by_mask",
        "top_k_compact_rows",
    }
)


def pack_w7a8_r4k16(w_fp32: Any) -> tuple[Any, Any]:
    """Quantize and pack a 2D FP32 weight matrix ``(M, K)`` for W7A8 Relaxed-SIMD.

    Uses per-row symmetric 7-bit quantization ``w_s7 in [-64, 63]`` stored
    shifted as unsigned 7-bit ``w_u7 = w_s7 + 64 in [0, 127]`` in cache-line
    packed layout ``[M // 4, K // 16, 4, 16]`` (64 bytes per K-chunk = 1 cache
    line), paired with ``w_scale[M // 4, 4]`` (float32).

    Returns ``(w_u7, w_scale)``.
    """
    import numpy as np

    arr = np.asarray(w_fp32, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"pack_w7a8_r4k16 expects a 2D array, got shape {arr.shape}")
    m, k = arr.shape
    if m <= 0 or m % 4 != 0 or k <= 0 or k % 16 != 0:
        raise ValueError(
            f"pack_w7a8_r4k16 requires M > 0 divisible by 4 and K > 0 divisible by 16, "
            f"got shape {arr.shape}"
        )
    m4 = m // 4
    nk = k // 16
    max_abs = np.max(np.abs(arr), axis=-1)
    scales = np.maximum(max_abs / np.float32(63.0), np.float32(1e-30)).astype(
        np.float32
    )
    w_s7 = np.clip(np.rint(arr / scales[:, None]), -64.0, 63.0).astype(np.int16)
    w_u7_2d = (w_s7 + np.int16(64)).astype(np.uint8)
    w_u7 = np.ascontiguousarray(
        w_u7_2d.reshape(m4, 4, nk, 16).transpose(0, 2, 1, 3), dtype=np.uint8
    )
    w_scale = np.ascontiguousarray(scales.reshape(m4, 4), dtype=np.float32)
    return w_u7, w_scale


def unpack_w7a8_r4k16(w_u7: Any, w_scale: Any) -> Any:
    """Dequantize cache-line packed W7A8 ``(w_u7, w_scale)`` back to 2D FP32."""
    import numpy as np

    q = np.asarray(w_u7, dtype=np.uint8)
    s = np.asarray(w_scale, dtype=np.float32)
    if q.ndim != 4 or q.shape[2] != 4 or q.shape[3] != 16:
        raise ValueError(f"expected w_u7 shape (m4, nk, 4, 16), got {q.shape}")
    m4, nk, _, _ = q.shape
    if s.shape != (m4, 4):
        raise ValueError(f"expected w_scale shape {(m4, 4)}, got {s.shape}")
    w_s7 = q.transpose(0, 2, 1, 3).reshape(m4 * 4, nk * 16).astype(np.int32) - 64
    return (w_s7.astype(np.float32) * s.reshape(m4 * 4, 1)).astype(np.float32)


@lru_cache(maxsize=1)
def _wasm_zero_glue_kernels() -> dict[str, Any]:
    """Lazily define and cache verified zero-glue W7A8 / epilogue / pruning kernels."""
    import numpy as np
    from lanky.terms import dims

    from loopty.arr import Arr, Scratch
    from loopty.idx import Fin
    from loopty.kernel import kernel
    from loopty.math import abs as l_abs
    from loopty.math import exp, fmax, fmin, rint, sqrt, tanh, where
    from loopty.reduction import reduce_max, reduce_sum

    m4, nk, nt, k, d, vocab, seq, nh, hd, keep_k = dims(
        "m4 nk nt k d vocab seq nh hd keep_k"
    )

    @kernel
    def w7a8_gemm(
        w_u7: Arr[Fin[m4], Fin[nk], Fin[4], Fin[16], np.uint8],
        w_scale: Arr[Fin[m4], Fin[4], np.float32],
        bias: Arr[Fin[m4], Fin[4], np.float32],
        x_q: Arr[Fin[nt], Fin[nk], Fin[16], np.int8],
        x_scale: Arr[Fin[nt], np.float32],
        x_sum: Arr[Fin[nt], np.int32],
        out: Arr[Fin[nt], Fin[m4], Fin[4], np.float32],
    ):
        """Zero-hsum W7A8 shifted-7-bit GEMM with fused bias.

        Weights ``w_u7`` are stored shifted as ``w_s7 + 64 in [0, 127]`` in
        cache-line-packed ``[m4, nk, 4, 16]`` layout. Computes exact
        ``bias + w_scale * x_scale * (sum_k x_q * w_u7 - 64 * x_sum)``.
        """
        for t in w_scale.dom:
            for p in x_scale.dom:
                for r in w_scale.dom[t]:
                    out[p, t, r] = bias[t, r] + (
                        w_scale[t, r]
                        * x_scale[p]
                        * (
                            reduce_sum(
                                (np.int32(0) + w_u7[t, kb, r, j])
                                * (np.int32(0) + x_q[p, kb, j])
                                for kb in w_u7.dom[t]
                                for j in w_u7.dom[t, kb, r]
                            )
                            - np.int32(64) * x_sum[p]
                        )
                    )

    @kernel
    def w7a8_linear(
        w_u7: Arr[Fin[m4], Fin[nk], Fin[4], Fin[16], np.uint8],
        w_scale: Arr[Fin[m4], Fin[4], np.float32],
        x_q: Arr[Fin[nt], Fin[nk], Fin[16], np.int8],
        x_scale: Arr[Fin[nt], np.float32],
        x_sum: Arr[Fin[nt], np.int32],
        out: Arr[Fin[nt], Fin[m4], Fin[4], np.float32],
    ):
        """Zero-hsum W7A8 shifted-7-bit linear projection (no bias)."""
        for t in w_scale.dom:
            for p in x_scale.dom:
                for r in w_scale.dom[t]:
                    out[p, t, r] = (
                        w_scale[t, r]
                        * x_scale[p]
                        * (
                            reduce_sum(
                                (np.int32(0) + w_u7[t, kb, r, j])
                                * (np.int32(0) + x_q[p, kb, j])
                                for kb in w_u7.dom[t]
                                for j in w_u7.dom[t, kb, r]
                            )
                            - np.int32(64) * x_sum[p]
                        )
                    )

    @kernel
    def quant_row_i8(
        x: Arr[Fin[nt], Fin[k], np.float32],
        amax: Scratch[Fin[nt], np.float32],
        inv_s: Scratch[Fin[nt], np.float32],
        x_q: Arr[Fin[nt], Fin[k], np.int8],
        x_scale: Arr[Fin[nt], np.float32],
        x_sum: Arr[Fin[nt], np.int32],
    ):
        """Per-row dynamic symmetric int8 quantization + int32 row sum."""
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
    def layernorm_quant_row(
        x: Arr[Fin[nt], Fin[d], np.float32],
        weight: Arr[Fin[d], np.float32],
        bias: Arr[Fin[d], np.float32],
        inv_d: np.float32,
        eps: np.float32,
        mu: Scratch[Fin[nt], np.float32],
        inv_std: Scratch[Fin[nt], np.float32],
        amax: Scratch[Fin[nt], np.float32],
        inv_s: Scratch[Fin[nt], np.float32],
        y_out: Arr[Fin[nt], Fin[d], np.float32],
        x_q: Arr[Fin[nt], Fin[d], np.int8],
        x_scale: Arr[Fin[nt], np.float32],
        x_sum: Arr[Fin[nt], np.int32],
    ):
        """Fused LayerNorm + per-row symmetric int8 quantization + int32 sum."""
        for p in y_out.dom:
            mu[p] = reduce_sum(x[p, i1] for i1 in x.dom[p]) * inv_d
            inv_std[p] = np.float32(1.0) / sqrt(
                reduce_sum(
                    (x[p, i2] - mu[p]) * (x[p, i2] - mu[p]) for i2 in x.dom[p]
                )
                * inv_d
                + eps
            )
            amax[p] = np.float32(0.0)
            for i3 in y_out.dom[p]:
                y_out[p, i3] = (
                    (x[p, i3] - mu[p]) * inv_std[p] * weight[i3] + bias[i3]
                )
                amax[p] = fmax(amax[p], l_abs(y_out[p, i3]))
            x_scale[p] = fmax(amax[p] / np.float32(127.0), np.float32(1e-30))
            inv_s[p] = np.float32(1.0) / x_scale[p]
            for i4 in x_q.dom[p]:
                x_q[p, i4] = np.int8(0) + rint(
                    fmin(
                        fmax(y_out[p, i4] * inv_s[p], np.float32(-127.0)),
                        np.float32(127.0),
                    )
                )
            x_sum[p] = reduce_sum(np.int32(0) + x_q[p, i5] for i5 in x_q.dom[p])

    @kernel
    def residual_layernorm_quant_row(
        x: Arr[Fin[nt], Fin[d], np.float32],
        residual: Arr[Fin[nt], Fin[d], np.float32],
        weight: Arr[Fin[d], np.float32],
        bias: Arr[Fin[d], np.float32],
        inv_d: np.float32,
        eps: np.float32,
        res_buf: Scratch[Fin[nt], Fin[d], np.float32],
        mu: Scratch[Fin[nt], np.float32],
        inv_std: Scratch[Fin[nt], np.float32],
        amax: Scratch[Fin[nt], np.float32],
        inv_s: Scratch[Fin[nt], np.float32],
        y_out: Arr[Fin[nt], Fin[d], np.float32],
        x_q: Arr[Fin[nt], Fin[d], np.int8],
        x_scale: Arr[Fin[nt], np.float32],
        x_sum: Arr[Fin[nt], np.int32],
    ):
        """Fused Residual Add + LayerNorm + per-row int8 quantization + int32 sum."""
        for p in y_out.dom:
            for i0 in res_buf.dom[p]:
                res_buf[p, i0] = x[p, i0] + residual[p, i0]
            mu[p] = reduce_sum(res_buf[p, i1] for i1 in res_buf.dom[p]) * inv_d
            inv_std[p] = np.float32(1.0) / sqrt(
                reduce_sum(
                    (res_buf[p, i2] - mu[p]) * (res_buf[p, i2] - mu[p])
                    for i2 in res_buf.dom[p]
                )
                * inv_d
                + eps
            )
            amax[p] = np.float32(0.0)
            for i3 in y_out.dom[p]:
                y_out[p, i3] = (
                    (res_buf[p, i3] - mu[p]) * inv_std[p] * weight[i3] + bias[i3]
                )
                amax[p] = fmax(amax[p], l_abs(y_out[p, i3]))
            x_scale[p] = fmax(amax[p] / np.float32(127.0), np.float32(1e-30))
            inv_s[p] = np.float32(1.0) / x_scale[p]
            for i4 in x_q.dom[p]:
                x_q[p, i4] = np.int8(0) + rint(
                    fmin(
                        fmax(y_out[p, i4] * inv_s[p], np.float32(-127.0)),
                        np.float32(127.0),
                    )
                )
            x_sum[p] = reduce_sum(np.int32(0) + x_q[p, i5] for i5 in x_q.dom[p])

    @kernel
    def gelu_quant_row(
        x: Arr[Fin[nt], Fin[k], np.float32],
        tmp: Scratch[Fin[nt], Fin[k], np.float32],
        amax: Scratch[Fin[nt], np.float32],
        inv_s: Scratch[Fin[nt], np.float32],
        x_q: Arr[Fin[nt], Fin[k], np.int8],
        x_scale: Arr[Fin[nt], np.float32],
        x_sum: Arr[Fin[nt], np.int32],
    ):
        """Fused tanh-GELU + per-row symmetric int8 quantization + int32 sum."""
        for p in x_scale.dom:
            amax[p] = np.float32(0.0)
            for j0 in tmp.dom[p]:
                tmp[p, j0] = (
                    np.float32(0.5)
                    * x[p, j0]
                    * (
                        np.float32(1.0)
                        + tanh(
                            np.float32(0.7978845608)
                            * (
                                x[p, j0]
                                + np.float32(0.044715)
                                * x[p, j0]
                                * x[p, j0]
                                * x[p, j0]
                            )
                        )
                    )
                )
                amax[p] = fmax(amax[p], l_abs(tmp[p, j0]))
            x_scale[p] = fmax(amax[p] / np.float32(127.0), np.float32(1e-30))
            inv_s[p] = np.float32(1.0) / x_scale[p]
            for j2 in x_q.dom[p]:
                x_q[p, j2] = np.int8(0) + rint(
                    fmin(
                        fmax(tmp[p, j2] * inv_s[p], np.float32(-127.0)),
                        np.float32(127.0),
                    )
                )
            x_sum[p] = reduce_sum(np.int32(0) + x_q[p, j3] for j3 in x_q.dom[p])

    @kernel
    def embedding_lookup_i8_layernorm_quant(
        token_ids: Arr[Fin[nt], Fin[vocab]],
        we_q: Arr[Fin[vocab], Fin[d], np.int8],
        we_scale: Arr[Fin[vocab], np.float32],
        pos_emb: Arr[Fin[nt], Fin[d], np.float32],
        tok_type_emb: Arr[Fin[d], np.float32],
        ln_w: Arr[Fin[d], np.float32],
        ln_b: Arr[Fin[d], np.float32],
        inv_d: np.float32,
        eps: np.float32,
        emb_tmp: Scratch[Fin[nt], Fin[d], np.float32],
        mu: Scratch[Fin[nt], np.float32],
        inv_std: Scratch[Fin[nt], np.float32],
        amax: Scratch[Fin[nt], np.float32],
        inv_s: Scratch[Fin[nt], np.float32],
        y_out: Arr[Fin[nt], Fin[d], np.float32],
        x_q: Arr[Fin[nt], Fin[d], np.int8],
        x_scale: Arr[Fin[nt], np.float32],
        x_sum: Arr[Fin[nt], np.int32],
    ):
        """Fused int8 embedding gather + pos/token-type add + LayerNorm + int8 quant."""
        for p in y_out.dom:
            for i0 in emb_tmp.dom[p]:
                emb_tmp[p, i0] = (
                    (np.float32(0.0) + we_q[token_ids[p], i0])
                    * we_scale[token_ids[p]]
                    + pos_emb[p, i0]
                    + tok_type_emb[i0]
                )
            mu[p] = reduce_sum(emb_tmp[p, i1] for i1 in emb_tmp.dom[p]) * inv_d
            inv_std[p] = np.float32(1.0) / sqrt(
                reduce_sum(
                    (emb_tmp[p, i2] - mu[p]) * (emb_tmp[p, i2] - mu[p])
                    for i2 in emb_tmp.dom[p]
                )
                * inv_d
                + eps
            )
            amax[p] = np.float32(0.0)
            for i3 in y_out.dom[p]:
                y_out[p, i3] = (
                    (emb_tmp[p, i3] - mu[p]) * inv_std[p] * ln_w[i3] + ln_b[i3]
                )
                amax[p] = fmax(amax[p], l_abs(y_out[p, i3]))
            x_scale[p] = fmax(amax[p] / np.float32(127.0), np.float32(1e-30))
            inv_s[p] = np.float32(1.0) / x_scale[p]
            for i4 in x_q.dom[p]:
                x_q[p, i4] = np.int8(0) + rint(
                    fmin(
                        fmax(y_out[p, i4] * inv_s[p], np.float32(-127.0)),
                        np.float32(127.0),
                    )
                )
            x_sum[p] = reduce_sum(np.int32(0) + x_q[p, i5] for i5 in x_q.dom[p])

    @kernel
    def mha_with_importance(
        qkv: Arr[Fin[seq], Fin[3], Fin[nh], Fin[hd], np.float32],
        inv_sqrt_d: np.float32,
        scores: Scratch[Fin[nh], Fin[seq], Fin[seq], np.float32],
        m_buf: Scratch[Fin[nh], Fin[seq], np.float32],
        inv_l: Scratch[Fin[nh], Fin[seq], np.float32],
        probs: Scratch[Fin[nh], Fin[seq], Fin[seq], np.float32],
        out: Arr[Fin[seq], Fin[nh], Fin[hd], np.float32],
        tok_imp: Arr[Fin[seq], np.float32],
    ):
        """Bidirectional MHA returning context ``out`` and token mass ``tok_imp``."""
        for h, i, j in scores.dom:
            scores[h, i, j] = inv_sqrt_d * reduce_sum(
                qkv[i, 0, h, e] * qkv[j, 1, h, e] for e in qkv.dom[i, 0, h]
            )
        for h in m_buf.dom:
            for i in m_buf.dom[h]:
                m_buf[h, i] = reduce_max(scores[h, i, j1] for j1 in scores.dom[h, i])
                for j2 in probs.dom[h, i]:
                    probs[h, i, j2] = exp(scores[h, i, j2] - m_buf[h, i])
                inv_l[h, i] = np.float32(1.0) / reduce_sum(
                    probs[h, i, j3] for j3 in probs.dom[h, i]
                )
                for j4 in probs.dom[h, i]:
                    probs[h, i, j4] = probs[h, i, j4] * inv_l[h, i]
        for i, h, e in out.dom:
            out[i, h, e] = reduce_sum(
                probs[h, i, j] * qkv[j, 2, h, e] for j in probs.dom[h, i]
            )
        for j in tok_imp.dom:
            tok_imp[j] = reduce_sum(
                probs[h, i, j] for h in probs.dom for i in probs.dom[h]
            )

    @kernel
    def select_top_k_mask(
        tok_imp: Arr[Fin[seq], np.float32],
        keep_k: np.int32,
        keep_mask: Arr[Fin[seq], np.int32],
    ):
        """Deterministic mask keeping ``[CLS]`` (0) + top ``keep_k - 1`` tokens."""
        for i in keep_mask.dom:
            better = reduce_sum(
                where(
                    j > np.int32(0),
                    where(
                        tok_imp[j] > tok_imp[i],
                        np.int32(1),
                        where(
                            tok_imp[j] == tok_imp[i],
                            where(j < i, np.int32(1), np.int32(0)),
                            np.int32(0),
                        ),
                    ),
                    np.int32(0),
                )
                for j in tok_imp.dom
            )
            keep_mask[i] = where(
                i == np.int32(0),
                np.int32(1),
                where(better < keep_k - np.int32(1), np.int32(1), np.int32(0)),
            )

    @kernel
    def compact_rows_by_mask(
        h_in: Arr[Fin[seq], Fin[d], np.float32],
        keep_mask: Arr[Fin[seq], np.int32],
        dst_pos: Scratch[Fin[seq], np.int32],
        h_out: Arr[Fin[keep_k], Fin[d], np.float32],
    ):
        """Compact masked rows of ``h_in`` into ``h_out`` preserving ascending order."""
        for i in dst_pos.dom:
            dst_pos[i] = reduce_sum(
                where(j < i, keep_mask[j], np.int32(0)) for j in keep_mask.dom
            )
        for dst, c in h_out.dom:
            h_out[dst, c] = reduce_sum(
                where(
                    keep_mask[i] != np.int32(0),
                    where(dst_pos[i] == dst, h_in[i, c], np.float32(0.0)),
                    np.float32(0.0),
                )
                for i in h_in.dom
            )

    @kernel
    def top_k_compact_rows(
        h_in: Arr[Fin[seq], Fin[d], np.float32],
        tok_imp: Arr[Fin[seq], np.float32],
        keep_mask: Scratch[Fin[seq], np.int32],
        dst_pos: Scratch[Fin[seq], np.int32],
        h_out: Arr[Fin[keep_k], Fin[d], np.float32],
    ):
        """Preserve token 0 (``[CLS]``) + top ``keep_k - 1`` rows in ascending order."""
        for i in keep_mask.dom:
            better = reduce_sum(
                where(
                    j > np.int32(0),
                    where(
                        tok_imp[j] > tok_imp[i],
                        np.int32(1),
                        where(
                            tok_imp[j] == tok_imp[i],
                            where(j < i, np.int32(1), np.int32(0)),
                            np.int32(0),
                        ),
                    ),
                    np.int32(0),
                )
                for j in tok_imp.dom
            )
            keep_mask[i] = where(
                i == np.int32(0),
                np.int32(1),
                where(
                    better < h_out.dom.size - np.int32(1),
                    np.int32(1),
                    np.int32(0),
                ),
            )
        for i in dst_pos.dom:
            dst_pos[i] = reduce_sum(
                where(j < i, keep_mask[j], np.int32(0)) for j in keep_mask.dom
            )
        for dst, c in h_out.dom:
            h_out[dst, c] = reduce_sum(
                where(
                    keep_mask[i] != np.int32(0),
                    where(dst_pos[i] == dst, h_in[i, c], np.float32(0.0)),
                    np.float32(0.0),
                )
                for i in h_in.dom
            )

    return {
        "w7a8_gemm": w7a8_gemm,
        "w7a8_linear": w7a8_linear,
        "quant_row_i8": quant_row_i8,
        "layernorm_quant_row": layernorm_quant_row,
        "residual_layernorm_quant_row": residual_layernorm_quant_row,
        "gelu_quant_row": gelu_quant_row,
        "embedding_lookup_i8_layernorm_quant": embedding_lookup_i8_layernorm_quant,
        "mha_with_importance": mha_with_importance,
        "select_top_k_mask": select_top_k_mask,
        "compact_rows_by_mask": compact_rows_by_mask,
        "top_k_compact_rows": top_k_compact_rows,
    }


def w7a8_linear_block(
    name: str,
    *,
    w_u7: str,
    w_scale: str,
    x_q: str,
    x_scale: str,
    x_sum: str,
    out: str,
    bias: str | None = None,
    layer_var: str | None = None,
    w_stride: str | int | None = None,
    scale_stride: str | int | None = None,
    bias_stride: str | int | None = None,
) -> list[Any]:
    """Build a cache-line-packed W7A8 linear projection stage."""
    from loopty.pipeline import Stage

    knls = _wasm_zero_glue_kernels()
    wu7_ref = _maybe_slice(w_u7, layer_var, w_stride)
    ws_ref = _maybe_slice(w_scale, layer_var, scale_stride)
    if bias is not None:
        b_ref = _maybe_slice(bias, layer_var, bias_stride)
        return [
            Stage(
                knls["w7a8_gemm"],
                args={
                    "w_u7": wu7_ref,
                    "w_scale": ws_ref,
                    "bias": b_ref,
                    "x_q": x_q,
                    "x_scale": x_scale,
                    "x_sum": x_sum,
                    "out": out,
                },
                name=name,
            )
        ]
    return [
        Stage(
            knls["w7a8_linear"],
            args={
                "w_u7": wu7_ref,
                "w_scale": ws_ref,
                "x_q": x_q,
                "x_scale": x_scale,
                "x_sum": x_sum,
                "out": out,
            },
            name=name,
        )
    ]


def layernorm_quant_block(
    name: str,
    *,
    x: str,
    weight: str,
    bias: str,
    y_out: str,
    x_q: str,
    x_scale: str,
    x_sum: str,
    residual: str | None = None,
    d_model: int | None = None,
    inv_d: float | str | None = None,
    eps: float = 1e-5,
    layer_var: str | None = None,
    norm_stride: str | int | None = None,
) -> list[Any]:
    """Build a fused LayerNorm (+ optional residual add) + per-row int8 quant stage."""
    from loopty.pipeline import Stage

    if inv_d is None:
        if d_model is None or d_model <= 0:
            raise ValueError("layernorm_quant_block requires positive d_model or inv_d")
        inv_d_val: float | str = 1.0 / float(d_model)
    else:
        inv_d_val = inv_d

    knls = _wasm_zero_glue_kernels()
    w_ref = _maybe_slice(weight, layer_var, norm_stride)
    b_ref = _maybe_slice(bias, layer_var, norm_stride)
    if residual is not None:
        return [
            Stage(
                knls["residual_layernorm_quant_row"],
                args={
                    "x": x,
                    "residual": residual,
                    "weight": w_ref,
                    "bias": b_ref,
                    "inv_d": inv_d_val,
                    "eps": float(eps),
                    "y_out": y_out,
                    "x_q": x_q,
                    "x_scale": x_scale,
                    "x_sum": x_sum,
                },
                name=name,
            )
        ]
    return [
        Stage(
            knls["layernorm_quant_row"],
            args={
                "x": x,
                "weight": w_ref,
                "bias": b_ref,
                "inv_d": inv_d_val,
                "eps": float(eps),
                "y_out": y_out,
                "x_q": x_q,
                "x_scale": x_scale,
                "x_sum": x_sum,
            },
            name=name,
        )
    ]


def __getattr__(name: str) -> Any:
    if name in _LAZY_ZERO_GLUE_KERNELS:
        return _wasm_zero_glue_kernels()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
