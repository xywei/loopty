# ruff: noqa: F821
"""Tests for structured TensorViews, Pipeline.fuse_stages, and pruned Wasm."""

from __future__ import annotations

import numpy as np
import pytest
from lanky.ledger import Status

from loopty import (
    Arr,
    Dim,
    Fin,
    Pipeline,
    dims,
    kernel,
    reduce_max,
    reduce_sum,
)
from loopty.backends.wasm import detect_wasm_runtime, detect_wasm_toolchain
from loopty.math import abs as l_abs
from loopty.math import exp as l_exp
from loopty.math import fmax as l_fmax
from loopty.math import fmin as l_fmin
from loopty.math import rint as l_rint
from loopty.math import sqrt as l_sqrt
from loopty.math import tanh as l_tanh
from loopty.pipeline import (
    BufferSpec,
    IndexView,
    LoopStage,
    ReshapeView,
    Stage,
    SubView,
    TensorView,
    compile_pipeline,
    emit_pipeline_c,
)
from loopty.schedule.fusion import FusionError
from loopty.verify.oracle import IslOracle
from loopty.verify.typing import facts_for

HAS_WASM_TOOLCHAIN = detect_wasm_toolchain() is not None
HAS_WASM_RUNTIME = detect_wasm_runtime() is not None

T, D, D2, FF, NH, HD, K = dims("T D D2 FF NH HD K")
L = Dim("L")


# ---------------------------------------------------------------------------
# Reusable shape-polymorphic @kernels
# ---------------------------------------------------------------------------


@kernel
def linear_add_bias(
    x: Arr[T, D, np.float32],
    w: Arr[D2, D, np.float32],
    b: Arr[D2, np.float32],
    out: Arr[T, D2, np.float32],
):
    for t, o in out.dom:
        out[t, o] = b[o] + reduce_sum(x[t, d] * w[o, d] for d in x.dom[t])


@kernel
def linear_nobias(
    x: Arr[T, D, np.float32],
    w: Arr[D2, D, np.float32],
    out: Arr[T, D2, np.float32],
):
    for t, o in out.dom:
        out[t, o] = reduce_sum(x[t, d] * w[o, d] for d in x.dom[t])


@kernel
def residual_add_bias_proj(
    x: Arr[T, D, np.float32],
    w: Arr[D, D, np.float32],
    b: Arr[D, np.float32],
    out: Arr[T, D, np.float32],
):
    for t, o in out.dom:
        out[t, o] = x[t, o] + b[o] + reduce_sum(x[t, d] * w[o, d] for d in x.dom[t])


@kernel
def copy_2d(
    src: Arr[T, D, np.float32],
    dst: Arr[T, D, np.float32],
):
    for t, d in dst.dom:
        dst[t, d] = src[t, d]


@kernel
def head_qkv_mix(
    qkv: Arr[Fin[T], Fin[3], Fin[NH], Fin[HD], np.float32],
    out: Arr[Fin[T], Fin[NH], Fin[HD], np.float32],
):
    for t, h, d in out.dom:
        out[t, h, d] = (
            qkv[t, 0, h, d] * np.float32(0.5)
            + qkv[t, 1, h, d] * np.float32(0.25)
            + qkv[t, 2, h, d]
        )


@kernel
def add_2d(
    a: Arr[T, D, np.float32],
    b: Arr[T, D, np.float32],
    out: Arr[T, D, np.float32],
):
    for t, d in out.dom:
        out[t, d] = a[t, d] + b[t, d]


@kernel
def gelu_2d(
    x: Arr[T, D, np.float32],
    y: Arr[T, D, np.float32],
):
    for p, j in y.dom:
        y[p, j] = (
            np.float32(0.5)
            * x[p, j]
            * (
                np.float32(1.0)
                + l_tanh(
                    np.float32(0.79788456)
                    * (x[p, j] + np.float32(0.044715) * x[p, j] * x[p, j] * x[p, j])
                )
            )
        )


@kernel
def layernorm_2d(
    x: Arr[T, D, np.float32],
    gamma: Arr[D, np.float32],
    beta: Arr[D, np.float32],
    inv_d: np.float32,
    eps: np.float32,
    y: Arr[T, D, np.float32],
):
    mu: Arr[Fin[T], np.float32]
    inv_std: Arr[Fin[T], np.float32]
    for p in mu.dom:
        mu[p] = reduce_sum(x[p, j] for j in x.dom[p]) * inv_d
    for p in inv_std.dom:
        inv_std[p] = np.float32(1.0) / l_sqrt(
            reduce_sum((x[p, j] - mu[p]) * (x[p, j] - mu[p]) for j in x.dom[p])
            * inv_d
            + eps
        )
    for p, j in y.dom:
        y[p, j] = (x[p, j] - mu[p]) * inv_std[p] * gamma[j] + beta[j]


@kernel
def quant_row_i8(
    x: Arr[T, D, np.float32],
    q: Arr[T, D, np.int8],
    scale: Arr[T, np.float32],
):
    for p in scale.dom:
        if x.dom[p].size > 0:
            scale[p] = (
                l_fmax(
                    reduce_max(l_abs(x[p, j1]) for j1 in x.dom[p]),
                    np.float32(1e-8),
                )
                / np.float32(127.0)
            )
    for p, j in q.dom:
        q[p, j] = np.int8(0) + l_rint(
            l_fmin(
                l_fmax(x[p, j] / scale[p], np.float32(-127.0)),
                np.float32(127.0),
            )
        )


@kernel
def scale_shift_2d(
    x: Arr[T, D, np.float32],
    gain: np.float32,
    bias: np.float32,
    y: Arr[T, D, np.float32],
):
    for t, d in y.dom:
        y[t, d] = x[t, d] * gain + bias


@kernel
def mha_3d(
    q: Arr[Fin[T], Fin[NH], Fin[HD], np.float32],
    k: Arr[Fin[T], Fin[NH], Fin[HD], np.float32],
    v: Arr[Fin[T], Fin[NH], Fin[HD], np.float32],
    scale: np.float32,
    out: Arr[Fin[T], Fin[NH], Fin[HD], np.float32],
):
    scores: Arr[Fin[T], Fin[NH], Fin[T], np.float32]
    mmax: Arr[Fin[T], Fin[NH], np.float32]
    exps: Arr[Fin[T], Fin[NH], Fin[T], np.float32]
    esum: Arr[Fin[T], Fin[NH], np.float32]
    for i, h, j in scores.dom:
        scores[i, h, j] = (
            reduce_sum(q[i, h, d] * k[j, h, d] for d in q.dom[i, h]) * scale
        )
    for i, h in mmax.dom:
        if scores.dom[i, h].size > 0:
            mmax[i, h] = reduce_max(scores[i, h, j] for j in scores.dom[i, h])
    for i, h, j in exps.dom:
        exps[i, h, j] = l_exp(scores[i, h, j] - mmax[i, h])
    for i, h in esum.dom:
        esum[i, h] = reduce_sum(exps[i, h, j] for j in exps.dom[i, h])
    for i, h, d in out.dom:
        out[i, h, d] = (
            reduce_sum(exps[i, h, j] * v[j, h, d] for j in exps.dom[i, h])
            / esum[i, h]
        )


@kernel
def res_layernorm_2d(
    x: Arr[T, D, np.float32],
    delta: Arr[T, D, np.float32],
    gamma: Arr[D, np.float32],
    beta: Arr[D, np.float32],
    inv_d: np.float32,
    eps: np.float32,
    y: Arr[T, D, np.float32],
):
    s: Arr[Fin[T], Fin[D], np.float32]
    mu: Arr[Fin[T], np.float32]
    inv_std: Arr[Fin[T], np.float32]
    for t, d in s.dom:
        s[t, d] = x[t, d] + delta[t, d]
    for t in mu.dom:
        mu[t] = reduce_sum(s[t, d] for d in s.dom[t]) * inv_d
    for t in inv_std.dom:
        inv_std[t] = np.float32(1.0) / l_sqrt(
            reduce_sum((s[t, d] - mu[t]) * (s[t, d] - mu[t]) for d in s.dom[t])
            * inv_d
            + eps
        )
    for t, d in y.dom:
        y[t, d] = (s[t, d] - mu[t]) * inv_std[t] * gamma[d] + beta[d]


@kernel
def ffn_up_gelu(
    x: Arr[T, D, np.float32],
    w: Arr[FF, D, np.float32],
    out: Arr[T, FF, np.float32],
):
    pre: Arr[Fin[T], Fin[FF], np.float32]
    for t, f in pre.dom:
        pre[t, f] = reduce_sum(x[t, d] * w[f, d] for d in x.dom[t])
    for t, f in out.dom:
        out[t, f] = (
            np.float32(0.5)
            * pre[t, f]
            * (
                np.float32(1.0)
                + l_tanh(
                    np.float32(0.79788456)
                    * (
                        pre[t, f]
                        + np.float32(0.044715) * pre[t, f] * pre[t, f] * pre[t, f]
                    )
                )
            )
        )


# ---------------------------------------------------------------------------
# 1. Zero-copy structured TensorViews (IndexView, ReshapeView, SubView)
# ---------------------------------------------------------------------------


def test_index_view_in_loop_stage_c_and_wasm() -> None:
    """IndexView indexes stacked layer weights with zero manual stride math."""
    n_layers, seq, dim = 3, 4, 8
    pipe = Pipeline(
        "stacked_res",
        [
            Stage(copy_2d, args={"src": "x", "dst": "cur"}, name="init"),
            LoopStage(
                "l",
                n_layers,
                [
                    Stage(
                        residual_add_bias_proj,
                        args={
                            "x": "cur",
                            "w": IndexView("w_stack", "l"),
                            "b": IndexView("b_stack", "l"),
                            "out": "nxt",
                        },
                        name="layer_step",
                    ),
                    Stage(copy_2d, args={"src": "nxt", "dst": "cur"}, name="wb"),
                ],
                name="layers",
            ),
            Stage(copy_2d, args={"src": "cur", "dst": "out"}, name="finish"),
        ],
        inputs={
            "x": BufferSpec(shape=(seq, dim), dtype=np.float32),
            "w_stack": BufferSpec(shape=(n_layers, dim, dim), dtype=np.float32),
            "b_stack": BufferSpec(shape=(n_layers, dim), dtype=np.float32),
        },
        outputs={"out": BufferSpec(shape=(seq, dim), dtype=np.float32)},
        size_hints={"T": seq, "D": dim},
    )

    assert isinstance(IndexView("w_stack", "l"), TensorView)
    plan = pipe.plan_arena()
    assert plan.verify_disjoint()

    wlayout = pipe.wasm_arena_layout()
    assert wlayout.verify()
    assert {"w_stack", "b_stack"} <= set(wlayout.weight_table_names)

    rng = np.random.default_rng(7)
    x = rng.standard_normal((seq, dim)).astype(np.float32)
    w_stack = (rng.standard_normal((n_layers, dim, dim)) * 0.2).astype(np.float32)
    b_stack = (rng.standard_normal((n_layers, dim)) * 0.1).astype(np.float32)

    ref = x.copy()
    for layer in range(n_layers):
        ref = ref + b_stack[layer] + ref @ w_stack[layer].T

    # Live compiled host C parity
    compiled = compile_pipeline(pipe)
    out_c = np.zeros_like(x)
    compiled(x=x, w_stack=w_stack, b_stack=b_stack, out=out_c, T=seq, D=dim)
    np.testing.assert_allclose(out_c, ref, atol=1e-5, rtol=1e-5)

    # Live Node V8 Wasm parity (both arena ABI with/without weight_table & explicit ABI)
    if HAS_WASM_TOOLCHAIN and HAS_WASM_RUNTIME:
        wmod_arena = pipe.compile_wasm(weight_table_arg=True)
        res_arena = wmod_arena.run(
            x=x, w_stack=w_stack, b_stack=b_stack, T=seq, D=dim, use_weight_table=False
        )
        np.testing.assert_allclose(res_arena["out"], ref, atol=1e-5, rtol=1e-5)

        res_wt = wmod_arena.run(
            x=x, w_stack=w_stack, b_stack=b_stack, T=seq, D=dim, use_weight_table=True
        )
        np.testing.assert_allclose(res_wt["out"], ref, atol=1e-5, rtol=1e-5)

        wmod_explicit = pipe.compile_wasm(weight_table_arg=False)
        res_exp = wmod_explicit.run(
            x=x, w_stack=w_stack, b_stack=b_stack, T=seq, D=dim
        )
        np.testing.assert_allclose(res_exp["out"], ref, atol=1e-5, rtol=1e-5)


def test_index_view_flat_stages_rolled_wasm() -> None:
    """Flat repeated stages using concrete IndexView compile and roll cleanly."""
    seq, dim = 4, 4
    pipe = Pipeline(
        "flat_indexed",
        [
            Stage(
                residual_add_bias_proj,
                args={
                    "x": "x",
                    "w": IndexView("w_stack", 0),
                    "b": IndexView("b_stack", 0),
                    "out": "h",
                },
                name="s0",
            ),
            Stage(
                residual_add_bias_proj,
                args={
                    "x": "h",
                    "w": IndexView("w_stack", 1),
                    "b": IndexView("b_stack", 1),
                    "out": "out",
                },
                name="s1",
            ),
        ],
        inputs={
            "x": BufferSpec(shape=(seq, dim), dtype=np.float32),
            "w_stack": BufferSpec(shape=(2, dim, dim), dtype=np.float32),
            "b_stack": BufferSpec(shape=(2, dim), dtype=np.float32),
        },
        outputs={"out": BufferSpec(shape=(seq, dim), dtype=np.float32)},
        size_hints={"T": seq, "D": dim},
    )

    rng = np.random.default_rng(11)
    x = rng.standard_normal((seq, dim)).astype(np.float32)
    w_stack = (rng.standard_normal((2, dim, dim)) * 0.25).astype(np.float32)
    b_stack = (rng.standard_normal((2, dim)) * 0.1).astype(np.float32)
    h = x + b_stack[0] + x @ w_stack[0].T
    ref = h + b_stack[1] + h @ w_stack[1].T

    compiled = compile_pipeline(pipe)
    out_c = np.zeros_like(x)
    compiled(x=x, w_stack=w_stack, b_stack=b_stack, out=out_c, T=seq, D=dim)
    np.testing.assert_allclose(out_c, ref, atol=1e-5, rtol=1e-5)

    if HAS_WASM_TOOLCHAIN and HAS_WASM_RUNTIME:
        wmod = pipe.compile_wasm(deduplicate_layers=True)
        res = wmod.run(x=x, w_stack=w_stack, b_stack=b_stack, T=seq, D=dim)
        np.testing.assert_allclose(res["out"], ref, atol=1e-5, rtol=1e-5)


def test_reshape_view_qkv_and_heads_c_and_wasm() -> None:
    """ReshapeView reinterprets [T, 3*D] -> [T, 3, NH, HD] -> [T, D] zero-copy."""
    seq, nh, hd = 5, 2, 4
    dim = nh * hd
    pipe = Pipeline(
        "qkv_reshape",
        [
            Stage(
                linear_nobias,
                args={"x": "x", "w": "w_qkv", "out": "qkv_flat"},
                name="qkv_proj",
            ),
            Stage(
                head_qkv_mix,
                args={
                    "qkv": ReshapeView("qkv_flat", (seq, 3, nh, hd)),
                    "out": ReshapeView("out", (seq, nh, hd)),
                },
                name="mix_heads",
            ),
        ],
        inputs={
            "x": BufferSpec(shape=(seq, dim), dtype=np.float32),
            "w_qkv": BufferSpec(shape=(3 * dim, dim), dtype=np.float32),
        },
        outputs={"out": BufferSpec(shape=(seq, dim), dtype=np.float32)},
        buffers={"qkv_flat": BufferSpec(shape=(seq, 3 * dim), dtype=np.float32)},
        size_hints={"T": seq, "D": dim, "D2": 3 * dim, "NH": nh, "HD": hd},
    )

    assert isinstance(ReshapeView("qkv_flat", (seq, 3, nh, hd)), TensorView)
    c_src = emit_pipeline_c(pipe)
    assert "qkv_flat" in c_src

    rng = np.random.default_rng(19)
    x = rng.standard_normal((seq, dim)).astype(np.float32)
    w_qkv = (rng.standard_normal((3 * dim, dim)) * 0.3).astype(np.float32)
    qkv = (x @ w_qkv.T).reshape(seq, 3, nh, hd)
    ref = (qkv[:, 0] * 0.5 + qkv[:, 1] * 0.25 + qkv[:, 2]).reshape(seq, dim)

    compiled = compile_pipeline(pipe)
    out_c = np.zeros((seq, dim), dtype=np.float32)
    compiled(x=x, w_qkv=w_qkv, out=out_c, T=seq, D=dim, D2=3 * dim, NH=nh, HD=hd)
    np.testing.assert_allclose(out_c, ref, atol=1e-5, rtol=1e-5)

    if HAS_WASM_TOOLCHAIN and HAS_WASM_RUNTIME:
        wmod = pipe.compile_wasm()
        res = wmod.run(
            x=x, w_qkv=w_qkv, T=seq, D=dim, D2=3 * dim, NH=nh, HD=hd
        )
        np.testing.assert_allclose(res["out"], ref, atol=1e-5, rtol=1e-5)


def test_subview_concrete_and_symbolic_c_and_wasm() -> None:
    """SubView supports zero-copy concrete & symbolic offsets with bounds checks."""
    seq, dim = 4, 6
    pipe = Pipeline(
        "subview_add",
        [
            Stage(
                add_2d,
                args={
                    "a": SubView("packed", 0, (seq, dim)),
                    "b": SubView("packed", "T * D", (seq, dim)),
                    "out": "out",
                },
                name="add_halves",
            ),
        ],
        inputs={"packed": BufferSpec(shape=(2 * seq, dim), dtype=np.float32)},
        outputs={"out": BufferSpec(shape=(seq, dim), dtype=np.float32)},
        size_hints={"T": seq, "D": dim},
    )

    assert isinstance(SubView("packed", "T * D", (seq, dim)), TensorView)
    assert pipe.plan_arena().verify_disjoint()

    rng = np.random.default_rng(23)
    packed = rng.standard_normal((2 * seq, dim)).astype(np.float32)
    ref = packed[:seq] + packed[seq:]

    compiled = compile_pipeline(pipe)
    out_c = np.zeros((seq, dim), dtype=np.float32)
    compiled(packed=packed, out=out_c, T=seq, D=dim)
    np.testing.assert_allclose(out_c, ref, atol=1e-5, rtol=1e-5)

    if HAS_WASM_TOOLCHAIN and HAS_WASM_RUNTIME:
        wmod = pipe.compile_wasm()
        res = wmod.run(packed=packed, T=seq, D=dim)
        np.testing.assert_allclose(res["out"], ref, atol=1e-5, rtol=1e-5)


def test_view_compile_time_bounds_and_conservation_refusals() -> None:
    """Invalid IndexView / ReshapeView / SubView are refused at compile time."""
    with pytest.raises(ValueError, match="non-negative"):
        IndexView("w", -1)

    with pytest.raises(ValueError, match="non-negative"):
        SubView("buf", -4)

    # IndexView out-of-bounds concrete index (caught at Pipeline construction!)
    with pytest.raises(ValueError, match="out of bounds"):
        Pipeline(
            "bad_idx",
            [
                Stage(
                    linear_nobias,
                    args={"x": "x", "w": IndexView("w_stack", 2), "out": "out"},
                )
            ],
            inputs={
                "x": BufferSpec(shape=(4, 4), dtype=np.float32),
                "w_stack": BufferSpec(shape=(2, 4, 4), dtype=np.float32),
            },
            outputs={"out": BufferSpec(shape=(4, 4), dtype=np.float32)},
            size_hints={"T": 4, "D": 4, "D2": 4},
        )

    # IndexView out-of-bounds symbolic leading dim (caught at plan_arena / wasm!)
    sym_idx = Pipeline(
        "sym_idx",
        [
            Stage(
                linear_nobias,
                args={"x": "x", "w": IndexView("w_stack", 2), "out": "out"},
            )
        ],
        inputs={
            "x": BufferSpec(shape=(T, D), dtype=np.float32),
            "w_stack": BufferSpec(shape=(L, D2, D), dtype=np.float32),
        },
        outputs={"out": BufferSpec(shape=(T, D2), dtype=np.float32)},
    )
    with pytest.raises(ValueError, match="out of bounds"):
        sym_idx.plan_arena(sizes={"L": 2, "T": 4, "D": 4, "D2": 4})
    with pytest.raises(ValueError, match="out of bounds"):
        sym_idx.wasm_arena_layout(shape_hints={"L": 2, "T": 4, "D": 4, "D2": 4})

    # IndexView loop count exceeding leading axis
    with pytest.raises(ValueError, match="exceeds leading axis"):
        Pipeline(
            "bad_loop_idx",
            [
                LoopStage(
                    "l",
                    3,
                    [
                        Stage(
                            linear_nobias,
                            args={
                                "x": "x",
                                "w": IndexView("w_stack", "l"),
                                "out": "out",
                            },
                        )
                    ],
                )
            ],
            inputs={
                "x": BufferSpec(shape=(4, 4), dtype=np.float32),
                "w_stack": BufferSpec(shape=(2, 4, 4), dtype=np.float32),
            },
            outputs={"out": BufferSpec(shape=(4, 4), dtype=np.float32)},
            size_hints={"T": 4, "D": 4, "D2": 4},
        )

    # ReshapeView element count mismatch
    with pytest.raises(ValueError, match="elements, expected"):
        Pipeline(
            "bad_reshape",
            [
                Stage(
                    head_qkv_mix,
                    args={
                        "qkv": ReshapeView("qkv_flat", (4, 3, 2, 4)),
                        "out": ReshapeView("out", (4, 2, 4)),
                    },
                )
            ],
            inputs={"qkv_flat": BufferSpec(shape=(4, 20), dtype=np.float32)},
            outputs={"out": BufferSpec(shape=(4, 8), dtype=np.float32)},
            size_hints={"T": 4, "NH": 2, "HD": 4},
        )

    # SubView out-of-bounds offset + numel > buf_numel
    with pytest.raises(ValueError, match="exceeding buffer size"):
        Pipeline(
            "bad_sub",
            [
                Stage(
                    add_2d,
                    args={
                        "a": SubView("packed", 0, (4, 6)),
                        "b": SubView("packed", 30, (4, 6)),
                        "out": "out",
                    },
                )
            ],
            inputs={"packed": BufferSpec(shape=(8, 6), dtype=np.float32)},
            outputs={"out": BufferSpec(shape=(4, 6), dtype=np.float32)},
            size_hints={"T": 4, "D": 6},
        )

    # Symbolic SubView out-of-bounds caught at plan_arena & wasm_arena_layout
    sym_sub = Pipeline(
        "sym_sub",
        [
            Stage(
                add_2d,
                args={
                    "a": SubView("packed", 0, (T, D)),
                    "b": SubView("packed", 30, (T, D)),
                    "out": "out",
                },
            )
        ],
        inputs={"packed": BufferSpec(shape=(8, D), dtype=np.float32)},
        outputs={"out": BufferSpec(shape=(T, D), dtype=np.float32)},
    )
    with pytest.raises(ValueError, match="exceeding buffer size"):
        sym_sub.plan_arena(sizes={"T": 4, "D": 6})
    with pytest.raises(ValueError, match="exceeding buffer size"):
        sym_sub.wasm_arena_layout(shape_hints={"T": 4, "D": 6})


# ---------------------------------------------------------------------------
# 2. Composable Pipeline.fuse_stages(...)
# ---------------------------------------------------------------------------


def test_fuse_stages_gelu_and_quant_row_i8_c_and_wasm() -> None:
    """Fuse textbook gelu + quant_row_i8 in Pipeline: 0 REFUTED & zero scratch."""
    seq, dim = 6, 16
    pipe = Pipeline(
        "gelu_quant",
        [
            Stage(gelu_2d, args={"x": "x", "y": "act"}, name="gelu"),
            Stage(
                quant_row_i8,
                args={"x": "act", "q": "q", "scale": "scale"},
                name="quant",
            ),
        ],
        inputs={"x": BufferSpec(shape=(seq, dim), dtype=np.float32)},
        outputs={
            "q": BufferSpec(shape=(seq, dim), dtype=np.int8),
            "scale": BufferSpec(shape=(seq,), dtype=np.float32),
        },
        size_hints={"T": seq, "D": dim},
    )

    unfused_plan = pipe.plan_arena()
    unfused_wlayout = pipe.wasm_arena_layout()
    assert "act" in pipe.internal_buffers
    assert unfused_plan.arena_bytes >= seq * dim * 4

    fused = pipe.fuse_stages("gelu", "quant", name="gelu_quant_fused")
    assert len(fused.stages) == 1
    assert "act" not in fused.internal_buffers

    oracle = IslOracle()
    fused_facts = [
        (oracle.establish(f) or f)
        for f in facts_for(fused.stages[0].schedule.term)
    ]
    assert fused_facts
    assert all(f.status is Status.DECIDED for f in fused_facts)
    assert not any(f.status is Status.REFUTED for f in fused_facts)

    fused_plan = fused.plan_arena()
    fused_wlayout = fused.wasm_arena_layout()
    assert fused_plan.arena_bytes == 0
    assert fused_plan.arena_bytes < unfused_plan.arena_bytes
    assert fused_wlayout.scratch_bytes < unfused_wlayout.scratch_bytes

    rng = np.random.default_rng(41)
    x = rng.standard_normal((seq, dim)).astype(np.float32)

    c_unfused = compile_pipeline(pipe)
    q_ref = np.zeros((seq, dim), dtype=np.int8)
    s_ref = np.zeros((seq,), dtype=np.float32)
    c_unfused(x=x, q=q_ref, scale=s_ref, T=seq, D=dim)

    c_fused = compile_pipeline(fused)
    q_c = np.zeros((seq, dim), dtype=np.int8)
    s_c = np.zeros((seq,), dtype=np.float32)
    c_fused(x=x, q=q_c, scale=s_c, T=seq, D=dim)
    np.testing.assert_allclose(s_c, s_ref, atol=1e-6, rtol=1e-5)
    np.testing.assert_array_equal(q_c, q_ref)

    if HAS_WASM_TOOLCHAIN and HAS_WASM_RUNTIME:
        w_unfused = pipe.compile_wasm()
        w_fused = fused.compile_wasm()
        r_ref = w_unfused.run(x=x, T=seq, D=dim)
        r_fused = w_fused.run(x=x, T=seq, D=dim)
        np.testing.assert_allclose(r_fused["scale"], r_ref["scale"], atol=1e-5)
        np.testing.assert_array_equal(r_fused["q"], r_ref["q"])


def test_fuse_stages_layernorm_and_quant_row_i8_c_and_wasm() -> None:
    """Fuse layernorm + quant_row_i8: contracts [T, D] intermediate & passes V8."""
    seq, dim = 6, 16
    pipe = Pipeline(
        "ln_quant",
        [
            Stage(
                layernorm_2d,
                args={
                    "x": "x",
                    "gamma": "gamma",
                    "beta": "beta",
                    "inv_d": np.float32(1.0 / dim),
                    "eps": np.float32(1e-5),
                    "y": "norm",
                },
                name="ln",
            ),
            Stage(
                quant_row_i8,
                args={"x": "norm", "q": "q", "scale": "scale"},
                name="quant",
            ),
        ],
        inputs={
            "x": BufferSpec(shape=(seq, dim), dtype=np.float32),
            "gamma": BufferSpec(shape=(dim,), dtype=np.float32),
            "beta": BufferSpec(shape=(dim,), dtype=np.float32),
        },
        outputs={
            "q": BufferSpec(shape=(seq, dim), dtype=np.int8),
            "scale": BufferSpec(shape=(seq,), dtype=np.float32),
        },
        size_hints={"T": seq, "D": dim},
    )

    unfused_plan = pipe.plan_arena()
    unfused_wlayout = pipe.wasm_arena_layout()
    assert "norm" in pipe.internal_buffers

    fused = pipe.fuse_stages("ln", "quant", name="ln_quant_fused")
    assert len(fused.stages) == 1
    assert "norm" not in fused.internal_buffers

    oracle = IslOracle()
    fused_facts = [
        (oracle.establish(f) or f)
        for f in facts_for(fused.stages[0].schedule.term)
    ]
    assert fused_facts
    assert all(f.status is Status.DECIDED for f in fused_facts)
    assert not any(f.status is Status.REFUTED for f in fused_facts)

    # Pipeline arena drops to 0 and Wasm scratch drops from [T,D]+2*[T] to 2*[T]
    fused_plan = fused.plan_arena()
    fused_wlayout = fused.wasm_arena_layout()
    assert fused_plan.arena_bytes == 0
    assert fused_plan.arena_bytes < unfused_plan.arena_bytes
    assert fused_wlayout.scratch_bytes < unfused_wlayout.scratch_bytes

    rng = np.random.default_rng(43)
    x = rng.standard_normal((seq, dim)).astype(np.float32)
    gamma = (rng.standard_normal((dim,)) * 0.2 + 1.0).astype(np.float32)
    beta = (rng.standard_normal((dim,)) * 0.1).astype(np.float32)

    c_unfused = compile_pipeline(pipe)
    q_ref = np.zeros((seq, dim), dtype=np.int8)
    s_ref = np.zeros((seq,), dtype=np.float32)
    c_unfused(x=x, gamma=gamma, beta=beta, q=q_ref, scale=s_ref, T=seq, D=dim)

    c_fused = compile_pipeline(fused)
    q_c = np.zeros((seq, dim), dtype=np.int8)
    s_c = np.zeros((seq,), dtype=np.float32)
    c_fused(x=x, gamma=gamma, beta=beta, q=q_c, scale=s_c, T=seq, D=dim)
    np.testing.assert_allclose(s_c, s_ref, atol=1e-6, rtol=1e-5)
    np.testing.assert_array_equal(q_c, q_ref)

    if HAS_WASM_TOOLCHAIN and HAS_WASM_RUNTIME:
        w_unfused = pipe.compile_wasm()
        w_fused = fused.compile_wasm()
        r_ref = w_unfused.run(x=x, gamma=gamma, beta=beta, T=seq, D=dim)
        r_fused = w_fused.run(x=x, gamma=gamma, beta=beta, T=seq, D=dim)
        np.testing.assert_allclose(r_fused["scale"], r_ref["scale"], atol=1e-5)
        np.testing.assert_array_equal(r_fused["q"], r_ref["q"])


def test_fuse_stages_chain_loop_nocontract_and_refusal() -> None:
    """Chained fusion, LoopStage fusion, contract_intermediates=False, & refusal."""
    seq, dim = 4, 8
    rng = np.random.default_rng(59)
    x = rng.standard_normal((seq, dim)).astype(np.float32)

    # 1. Sequence form fusing 3 adjacent stages into 1
    chain_pipe = Pipeline(
        "three_stage",
        [
            Stage(
                scale_shift_2d,
                args={
                    "x": "x",
                    "gain": np.float32(1.5),
                    "bias": np.float32(0.1),
                    "y": "h1",
                },
                name="s1",
            ),
            Stage(gelu_2d, args={"x": "h1", "y": "h2"}, name="s2"),
            Stage(
                scale_shift_2d,
                args={
                    "x": "h2",
                    "gain": np.float32(0.5),
                    "bias": np.float32(-0.2),
                    "y": "out",
                },
                name="s3",
            ),
        ],
        inputs={"x": BufferSpec(shape=(seq, dim), dtype=np.float32)},
        outputs={"out": BufferSpec(shape=(seq, dim), dtype=np.float32)},
        size_hints={"T": seq, "D": dim},
    )
    fused_chain = chain_pipe.fuse_stages(["s1", "s2", "s3"], name="s123")
    assert len(fused_chain.stages) == 1
    assert fused_chain.internal_buffers == ()
    assert fused_chain.plan_arena().arena_bytes == 0

    out_ref = np.zeros_like(x)
    compile_pipeline(chain_pipe)(x=x, out=out_ref, T=seq, D=dim)
    out_fused = np.zeros_like(x)
    compile_pipeline(fused_chain)(x=x, out=out_fused, T=seq, D=dim)
    np.testing.assert_allclose(out_fused, out_ref, atol=1e-5, rtol=1e-5)

    # 2. contract_intermediates=False preserves body-level Arr[...] local temp
    no_contract = chain_pipe.fuse_stages(
        "s1", "s2", contract_intermediates=False, name="s12_local"
    )
    assert "h1" not in no_contract.internal_buffers
    out_nc = np.zeros_like(x)
    compile_pipeline(no_contract)(x=x, out=out_nc, T=seq, D=dim)
    np.testing.assert_allclose(out_nc, out_ref, atol=1e-5, rtol=1e-5)

    # 3. Fusing two adjacent stages INSIDE a LoopStage
    loop_pipe = Pipeline(
        "loop_fuse",
        [
            Stage(copy_2d, args={"src": "x", "dst": "cur"}, name="init"),
            LoopStage(
                "l",
                2,
                [
                    Stage(
                        scale_shift_2d,
                        args={
                            "x": "cur",
                            "gain": np.float32(0.8),
                            "bias": np.float32(0.05),
                            "y": "tmp",
                        },
                        name="pre",
                    ),
                    Stage(gelu_2d, args={"x": "tmp", "y": "nxt"}, name="act"),
                    Stage(copy_2d, args={"src": "nxt", "dst": "cur"}, name="wb"),
                ],
                name="body",
            ),
            Stage(copy_2d, args={"src": "cur", "dst": "out"}, name="finish"),
        ],
        inputs={"x": BufferSpec(shape=(seq, dim), dtype=np.float32)},
        outputs={"out": BufferSpec(shape=(seq, dim), dtype=np.float32)},
        size_hints={"T": seq, "D": dim},
    )
    fused_loop = loop_pipe.fuse_stages("pre", "act")
    assert "tmp" not in fused_loop.internal_buffers
    ref_lp = np.zeros_like(x)
    compile_pipeline(loop_pipe)(x=x, out=ref_lp, T=seq, D=dim)
    got_lp = np.zeros_like(x)
    compile_pipeline(fused_loop)(x=x, out=got_lp, T=seq, D=dim)
    np.testing.assert_allclose(got_lp, ref_lp, atol=1e-5, rtol=1e-5)

    # 4. Refusal when intermediate has an extra downstream consumer
    shared_mid = Pipeline(
        "shared_mid",
        [
            Stage(gelu_2d, args={"x": "x", "y": "mid"}, name="p"),
            Stage(
                scale_shift_2d,
                args={
                    "x": "mid",
                    "gain": np.float32(2.0),
                    "bias": np.float32(0.0),
                    "y": "h",
                },
                name="c1",
            ),
            Stage(add_2d, args={"a": "mid", "b": "h", "out": "out"}, name="c2"),
        ],
        inputs={"x": BufferSpec(shape=(seq, dim), dtype=np.float32)},
        outputs={"out": BufferSpec(shape=(seq, dim), dtype=np.float32)},
        size_hints={"T": seq, "D": dim},
    )
    with pytest.raises(FusionError, match="also used by"):
        shared_mid.fuse_stages("p", "c1")


# ---------------------------------------------------------------------------
# 3. Direct end-to-end pruned_pipe.compile_wasm(...) on multi-layer encoder
# ---------------------------------------------------------------------------


def test_prune_dead_slices_direct_compile_wasm_multilayer_mha_ffn() -> None:
    """Multi-layer MHA+FFN encoder: prune_dead_slices -> direct compile_wasm.

    Uses IndexView for stacked layer weights and ReshapeView for [T, D] <->
    [T, NH, HD] in a single shape-polymorphic ``mha_3d`` stage — zero
    hand-written ``cls_only_mha``, zero ``take_cls_row``, zero manual stride
    arithmetic!
    """
    n_layers = 2
    seq, nh, hd, ff = 6, 2, 4, 12
    dim = nh * hd
    attn_scale = np.float32(1.0 / np.sqrt(hd))
    inv_d = np.float32(1.0 / dim)
    eps = np.float32(1e-5)

    pipe = Pipeline(
        "mini_encoder",
        [
            Stage(copy_2d, args={"src": "x", "dst": "cur"}, name="init"),
            LoopStage(
                "l",
                n_layers,
                [
                    Stage(
                        linear_nobias,
                        args={"x": "cur", "w": IndexView("wq", "l"), "out": "q"},
                        name="q_proj",
                    ),
                    Stage(
                        linear_nobias,
                        args={"x": "cur", "w": IndexView("wk", "l"), "out": "k"},
                        name="k_proj",
                    ),
                    Stage(
                        linear_nobias,
                        args={"x": "cur", "w": IndexView("wv", "l"), "out": "v"},
                        name="v_proj",
                    ),
                    Stage(
                        mha_3d,
                        args={
                            "q": ReshapeView("q", (seq, nh, hd)),
                            "k": ReshapeView("k", (seq, nh, hd)),
                            "v": ReshapeView("v", (seq, nh, hd)),
                            "scale": attn_scale,
                            "out": ReshapeView("attn", (seq, nh, hd)),
                        },
                        name="mha",
                    ),
                    Stage(
                        linear_nobias,
                        args={"x": "attn", "w": IndexView("wo", "l"), "out": "proj"},
                        name="o_proj",
                    ),
                    Stage(
                        res_layernorm_2d,
                        args={
                            "x": "cur",
                            "delta": "proj",
                            "gamma": IndexView("ln1_g", "l"),
                            "beta": IndexView("ln1_b", "l"),
                            "inv_d": inv_d,
                            "eps": eps,
                            "y": "h1",
                        },
                        name="res_ln1",
                    ),
                    Stage(
                        ffn_up_gelu,
                        args={"x": "h1", "w": IndexView("w1", "l"), "out": "ff_h"},
                        name="ffn_up",
                    ),
                    Stage(
                        linear_nobias,
                        args={"x": "ff_h", "w": IndexView("w2", "l"), "out": "ff_out"},
                        name="ffn_down",
                    ),
                    Stage(
                        res_layernorm_2d,
                        args={
                            "x": "h1",
                            "delta": "ff_out",
                            "gamma": IndexView("ln2_g", "l"),
                            "beta": IndexView("ln2_b", "l"),
                            "inv_d": inv_d,
                            "eps": eps,
                            "y": "cur_next",
                        },
                        name="res_ln2",
                    ),
                    Stage(copy_2d, args={"src": "cur_next", "dst": "cur"}, name="wb"),
                ],
                name="encoder_layers",
            ),
            Stage(
                linear_nobias,
                args={"x": "cur", "w": "w_head", "out": "out"},
                name="head_proj",
            ),
        ],
        inputs={
            "x": BufferSpec(shape=(seq, dim), dtype=np.float32),
            "wq": BufferSpec(shape=(n_layers, dim, dim), dtype=np.float32),
            "wk": BufferSpec(shape=(n_layers, dim, dim), dtype=np.float32),
            "wv": BufferSpec(shape=(n_layers, dim, dim), dtype=np.float32),
            "wo": BufferSpec(shape=(n_layers, dim, dim), dtype=np.float32),
            "ln1_g": BufferSpec(shape=(n_layers, dim), dtype=np.float32),
            "ln1_b": BufferSpec(shape=(n_layers, dim), dtype=np.float32),
            "w1": BufferSpec(shape=(n_layers, ff, dim), dtype=np.float32),
            "w2": BufferSpec(shape=(n_layers, dim, ff), dtype=np.float32),
            "ln2_g": BufferSpec(shape=(n_layers, dim), dtype=np.float32),
            "ln2_b": BufferSpec(shape=(n_layers, dim), dtype=np.float32),
            "w_head": BufferSpec(shape=(dim, dim), dtype=np.float32),
        },
        outputs={"out": BufferSpec(shape=(seq, dim), dtype=np.float32)},
        buffers={
            "cur": BufferSpec(shape=(seq, dim), dtype=np.float32),
            "cur_next": BufferSpec(shape=(seq, dim), dtype=np.float32),
            "q": BufferSpec(shape=(seq, dim), dtype=np.float32),
            "k": BufferSpec(shape=(seq, dim), dtype=np.float32),
            "v": BufferSpec(shape=(seq, dim), dtype=np.float32),
            "attn": BufferSpec(shape=(seq, dim), dtype=np.float32),
            "proj": BufferSpec(shape=(seq, dim), dtype=np.float32),
            "h1": BufferSpec(shape=(seq, dim), dtype=np.float32),
            "ff_h": BufferSpec(shape=(seq, ff), dtype=np.float32),
            "ff_out": BufferSpec(shape=(seq, dim), dtype=np.float32),
        },
        size_hints={"T": seq, "D": dim, "D2": dim, "FF": ff, "NH": nh, "HD": hd},
    )

    pruned, report = pipe.prune_dead_slices({"out": {0: (0, 1)}})
    assert report.verified
    assert "encoder_layers" in report.peeled_loops
    # In the peeled final layer, Q, MHA, O, LN1, FFN, LN2, WB, and Head are
    # narrowed to [CLS] row 0 while K and V remain full-sequence!
    for stage_name in (
        "q_proj",
        "mha",
        "o_proj",
        "res_ln1",
        "ffn_up",
        "ffn_down",
        "res_ln2",
        "wb",
        "head_proj",
    ):
        assert stage_name in report.pruned_stages, (
            f"expected {stage_name!r} to be pruned, got {report.pruned_stages}"
        )
    assert "k_proj" in report.preserved_stages
    assert "v_proj" in report.preserved_stages
    assert report.flop_reduction_ratio > 0.15

    rng = np.random.default_rng(101)
    weights_and_x = {
        "x": rng.standard_normal((seq, dim)).astype(np.float32),
        "wq": (rng.standard_normal((n_layers, dim, dim)) * 0.25).astype(np.float32),
        "wk": (rng.standard_normal((n_layers, dim, dim)) * 0.25).astype(np.float32),
        "wv": (rng.standard_normal((n_layers, dim, dim)) * 0.25).astype(np.float32),
        "wo": (rng.standard_normal((n_layers, dim, dim)) * 0.25).astype(np.float32),
        "ln1_g": (rng.standard_normal((n_layers, dim)) * 0.1 + 1.0).astype(np.float32),
        "ln1_b": (rng.standard_normal((n_layers, dim)) * 0.05).astype(np.float32),
        "w1": (rng.standard_normal((n_layers, ff, dim)) * 0.25).astype(np.float32),
        "w2": (rng.standard_normal((n_layers, dim, ff)) * 0.25).astype(np.float32),
        "ln2_g": (rng.standard_normal((n_layers, dim)) * 0.1 + 1.0).astype(np.float32),
        "ln2_b": (rng.standard_normal((n_layers, dim)) * 0.05).astype(np.float32),
        "w_head": (rng.standard_normal((dim, dim)) * 0.25).astype(np.float32),
    }

    # Compiled C parity on [CLS] row 0
    c_full = compile_pipeline(pipe)
    c_pruned = compile_pipeline(pruned)
    full_c_out = np.zeros((seq, dim), dtype=np.float32)
    pruned_c_out = np.zeros((seq, dim), dtype=np.float32)
    all_dims = {"T": seq, "D": dim, "D2": dim, "FF": ff, "NH": nh, "HD": hd}
    size_kwargs = {k: v for k, v in all_dims.items() if k in pipe.size_params}
    c_full(**weights_and_x, out=full_c_out, **size_kwargs)
    c_pruned(**weights_and_x, out=pruned_c_out, **size_kwargs)
    np.testing.assert_allclose(pruned_c_out[0], full_c_out[0], atol=1e-5, rtol=1e-5)

    # Direct pruned.compile_wasm(...) -> live Node V8 Wasm parity on [CLS] row 0!
    if HAS_WASM_TOOLCHAIN and HAS_WASM_RUNTIME:
        w_full = pipe.compile_wasm(
            simd128=True, relaxed_simd=True, fast_math=True
        )
        w_pruned = pruned.compile_wasm(
            simd128=True, relaxed_simd=True, fast_math=True
        )
        assert w_pruned.verify_layout()
        res_full = w_full.run(**weights_and_x, **size_kwargs)
        res_pruned = w_pruned.run(**weights_and_x, **size_kwargs)
        max_diff = float(np.max(np.abs(res_pruned["out"][0] - res_full["out"][0])))
        assert max_diff < 1e-5, f"[CLS] row 0 Wasm diff {max_diff} >= 1e-5"
        np.testing.assert_allclose(
            res_pruned["out"][0], full_c_out[0], atol=1e-5, rtol=1e-5
        )
