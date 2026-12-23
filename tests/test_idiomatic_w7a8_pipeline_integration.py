"""Regression tests for idiomatic W7A8 + Pipeline fusion/slicing/Wasm integration."""

from __future__ import annotations

import numpy as np
import pytest

from loopty import Schedule
from loopty.backends.wasm import (
    _expr_contains_tanh,
    detect_wasm_toolchain,
    emit_wasm_c,
    inspect_wasm_binary,
)
from loopty.pipeline import (
    BufferSpec,
    IndexView,
    LoopStage,
    Pipeline,
    ReshapeView,
    Stage,
    SubView,
)
from loopty.stdlib import ml


def test_expr_contains_tanh_handles_numpy_scalars_without_cycle() -> None:
    """_expr_contains_tanh must terminate immediately on np.generic scalars."""
    assert _expr_contains_tanh(np.int8(0)) is False
    assert _expr_contains_tanh(np.int32(64)) is False
    assert _expr_contains_tanh(np.float32(1.5)) is False
    # Also verify ml.quant_row_i8 emits Wasm C cleanly (contains np.int8(0) + rint)
    c_src = emit_wasm_c(Schedule(ml.quant_row_i8, target="wasm"))
    assert "void quant_row_i8" in c_src


def test_quant_row_i8_has_zero_refuted_obligations() -> None:
    """Accumulate statements like fmax in ml.quant_row_i8 verify with 0 REFUTED."""
    from lanky.ledger import Status

    sched = Schedule(ml.quant_row_i8, target="wasm")
    refuted = [f for f in sched.facts() if f.status is Status.REFUTED]
    assert refuted == []


def test_stage_unwraps_quantized_schedule_and_cls_slice_lowers_to_0x113() -> None:
    """Stage accepts QuantizedSchedule and ISL-sliced [CLS] linear emits W7A8 4x2."""
    lin_q = Schedule(ml.linear, target="wasm").quantize("w", "W7A8", k_tile=16)
    cls_s = Schedule(ml.pooler_tanh_classifier, target="wasm")

    pipe = Pipeline(
        "cls_linear_slice",
        [
            Stage(
                lin_q,
                name="pooler",
                args={
                    "w_u7": "pool_u7",
                    "w_scale": "pool_s",
                    "b": "pool_b",
                    "x_q": ReshapeView("x_q", ("K", 1, 16)),
                    "x_scale": "x_s",
                    "x_sum": "x_sum",
                    "out": ReshapeView("pool_pre", ("K", 4, 4)),
                },
            ),
            Stage(
                cls_s,
                name="classifier",
                args={
                    "pool_pre": IndexView("pool_pre", 0),
                    "cls_w": "cls_w",
                    "cls_b": "cls_b",
                    "logits": "logits",
                    "probs": "probs",
                },
            ),
        ],
        inputs={
            "x_q": BufferSpec(np.int8, ("K", 16)),
            "x_s": BufferSpec(np.float32, ("K",)),
            "x_sum": BufferSpec(np.int32, ("K",)),
            "pool_u7": BufferSpec(np.uint8, (4, 1, 4, 16)),
            "pool_s": BufferSpec(np.float32, (4, 4)),
            "pool_b": BufferSpec(np.float32, (4, 4)),
            "cls_w": BufferSpec(np.float32, (3, 16)),
            "cls_b": BufferSpec(np.float32, (3,)),
        },
        outputs={
            "logits": BufferSpec(np.float32, (3,)),
            "probs": BufferSpec(np.float32, (3,)),
        },
        buffers={"pool_pre": BufferSpec(np.float32, ("K", 16))},
        size_hints={"K": 8},
    )

    pruned, rep = pipe.prune_dead_slices({"probs": {0: (0, 3)}})
    assert rep.verified
    assert "pooler" in rep.pruned_stages
    assert rep.stage_reductions["pooler"] == pytest.approx(7.0 / 8.0)

    pooler_stage = pruned._flat_stages[0]
    c_src = emit_wasm_c(
        pooler_stage.stage.schedule, simd128=True, relaxed_simd=True
    )
    assert "loopty_wasm_w7a8_gemm_4x2_r4k16" in c_src
    assert ", 1," in c_src


def test_fuse_stages_keep_intermediates_and_intra_stage_slicing() -> None:
    """keep_intermediates=True fuses multi-output residual stream and slices soundly."""
    from lanky.ledger import Status

    lin_q = Schedule(ml.linear, target="wasm").quantize("w", "W7A8", k_tile=16)
    rln_w = Schedule(ml.residual_layernorm, target="wasm")
    qrow_w = Schedule(ml.quant_row_i8, target="wasm")
    cls_w = Schedule(ml.pooler_tanh_classifier, target="wasm")

    pipe = Pipeline(
        "rln_q_slice",
        [
            Stage(
                rln_w,
                name="rln",
                args={
                    "x": "h_in",
                    "residual": "res_in",
                    "weight": "ln_g",
                    "bias": "ln_b",
                    "inv_d": np.float32(1.0 / 16.0),
                    "eps": np.float32(1e-12),
                    "out": "h_out",
                },
            ),
            Stage(
                qrow_w,
                name="qrln",
                args={
                    "x": "h_out",
                    "x_q": "x_q",
                    "x_scale": "x_s",
                    "x_sum": "x_sum",
                },
            ),
            Stage(
                lin_q,
                name="pooler",
                args={
                    "w_u7": "pool_u7",
                    "w_scale": "pool_s",
                    "b": "pool_b",
                    "x_q": ReshapeView("x_q", ("K", 1, 16)),
                    "x_scale": "x_s",
                    "x_sum": "x_sum",
                    "out": ReshapeView("pool_pre", ("K", 4, 4)),
                },
            ),
            Stage(
                cls_w,
                name="classifier",
                args={
                    "pool_pre": IndexView("pool_pre", 0),
                    "cls_w": "cls_w",
                    "cls_b": "cls_b",
                    "logits": "logits",
                    "probs": "probs",
                },
            ),
        ],
        inputs={
            "h_in": BufferSpec(np.float32, ("K", 16)),
            "res_in": BufferSpec(np.float32, ("K", 16)),
            "ln_g": BufferSpec(np.float32, (16,)),
            "ln_b": BufferSpec(np.float32, (16,)),
            "pool_u7": BufferSpec(np.uint8, (4, 1, 4, 16)),
            "pool_s": BufferSpec(np.float32, (4, 4)),
            "pool_b": BufferSpec(np.float32, (4, 4)),
            "cls_w": BufferSpec(np.float32, (3, 16)),
            "cls_b": BufferSpec(np.float32, (3,)),
        },
        outputs={
            "h_out": BufferSpec(np.float32, ("K", 16)),
            "logits": BufferSpec(np.float32, (3,)),
            "probs": BufferSpec(np.float32, (3,)),
        },
        buffers={"pool_pre": BufferSpec(np.float32, ("K", 16))},
        size_hints={"K": 8},
    )

    fused = pipe.fuse_stages(
        ["rln", "qrln"],
        name="rln_q",
        keep_intermediates=True,
        contract_intermediates=False,
    )
    assert len(fused._flat_stages) == 3

    # Also test intra-stage parameter slicing when h_out is NOT an output
    pipe_internal = Pipeline(
        "rln_q_internal_slice",
        pipe.stages,
        inputs=pipe._input_specs,
        outputs={
            "logits": BufferSpec(np.float32, (3,)),
            "probs": BufferSpec(np.float32, (3,)),
        },
        buffers={
            "h_out": BufferSpec(np.float32, ("K", 16)),
            "pool_pre": BufferSpec(np.float32, ("K", 16)),
        },
        size_hints={"K": 8},
    )
    fused_int = pipe_internal.fuse_stages(
        ["rln", "qrln"],
        name="rln_q",
        keep_intermediates=True,
        contract_intermediates=False,
    )
    pruned, rep = fused_int.prune_dead_slices({"probs": {0: (0, 3)}})
    assert rep.verified
    assert "rln_q" in rep.pruned_stages
    # Every statement inside rln_q must stay non-empty (row 0 only), NOT false!
    rln_q_term = pruned._flat_stages[0].term
    for stmt in rln_q_term.stmts:
        assert not stmt.domain.is_empty(), (
            f"statement {stmt.assignee.array} was wrongly pruned to empty!"
        )
    refuted = [
        f
        for f in pruned._flat_stages[0].stage.schedule.facts()
        if f.status is Status.REFUTED
    ]
    assert refuted == []


@pytest.mark.skipif(
    detect_wasm_toolchain() is None, reason="Wasm C toolchain not available"
)
def test_idiomatic_2layer_encoder_peels_and_compiles_wasm_0x113() -> None:
    """Compact 2-layer stdlib.ml encoder compiles with 0 REFUTED and 0x113 opcodes."""
    from lanky.ledger import Status

    d, f_dim, nh, hd, nc = 16, 32, 2, 8, 3
    d4, f4, dk, fk = d // 4, f_dim // 4, d // 16, f_dim // 16
    def _w(k: object) -> Schedule:
        return Schedule(k, target="wasm")

    lin_q = _w(ml.linear).quantize("w", "W7A8", k_tile=16)
    mha_s = ml.schedule_mha(ml.multi_head_attention, target="wasm")
    qrow_w, rln_w, gelu_w = _w(ml.quant_row_i8), _w(ml.residual_layernorm), _w(ml.gelu)

    layer_stages = [
        Stage(
            lin_q,
            name="q_proj",
            args={
                "w_u7": IndexView("wq_u7", "l"),
                "w_scale": IndexView("wq_s", "l"),
                "b": IndexView("wq_b", "l"),
                "x_q": ReshapeView("x_q", ("T", dk, 16)),
                "x_scale": "x_s",
                "x_sum": "x_sum",
                "out": ReshapeView("q_flat", ("T", d4, 4)),
            },
        ),
        Stage(
            lin_q,
            name="k_proj",
            args={
                "w_u7": IndexView("wk_u7", "l"),
                "w_scale": IndexView("wk_s", "l"),
                "b": IndexView("wk_b", "l"),
                "x_q": ReshapeView("x_q", ("T", dk, 16)),
                "x_scale": "x_s",
                "x_sum": "x_sum",
                "out": ReshapeView("k_flat", ("T", d4, 4)),
            },
        ),
        Stage(
            lin_q,
            name="v_proj",
            args={
                "w_u7": IndexView("wv_u7", "l"),
                "w_scale": IndexView("wv_s", "l"),
                "b": IndexView("wv_b", "l"),
                "x_q": ReshapeView("x_q", ("T", dk, 16)),
                "x_scale": "x_s",
                "x_sum": "x_sum",
                "out": ReshapeView("v_flat", ("T", d4, 4)),
            },
        ),
        Stage(
            mha_s,
            name="mha",
            args={
                "q": ReshapeView("q_flat", ("T", nh, hd)),
                "k": ReshapeView("k_flat", ("T", nh, hd)),
                "v": ReshapeView("v_flat", ("T", nh, hd)),
                "inv_sqrt_d": np.float32(1.0 / np.sqrt(hd)),
                "out": "attn_3d",
            },
        ),
        Stage(
            qrow_w,
            name="qattn",
            args={
                "x": ReshapeView("attn_3d", ("T", d)),
                "x_q": "a_q",
                "x_scale": "a_s",
                "x_sum": "a_sum",
            },
        ),
        Stage(
            lin_q,
            name="o_proj",
            args={
                "w_u7": IndexView("wo_u7", "l"),
                "w_scale": IndexView("wo_s", "l"),
                "b": IndexView("wo_b", "l"),
                "x_q": ReshapeView("a_q", ("T", dk, 16)),
                "x_scale": "a_s",
                "x_sum": "a_sum",
                "out": ReshapeView("o_out", ("T", d4, 4)),
            },
        ),
        Stage(
            rln_w,
            name="rln1",
            args={
                "x": "h_cur",
                "residual": ReshapeView("o_out", ("T", d)),
                "weight": IndexView("ln1_g", "l"),
                "bias": IndexView("ln1_b", "l"),
                "inv_d": np.float32(1.0 / d),
                "eps": np.float32(1e-12),
                "out": "h_mid",
            },
        ),
        Stage(
            qrow_w,
            name="qrln1",
            args={
                "x": "h_mid",
                "x_q": "x_q",
                "x_scale": "x_s",
                "x_sum": "x_sum",
            },
        ),
        Stage(
            lin_q,
            name="fc1",
            args={
                "w_u7": IndexView("w1_u7", "l"),
                "w_scale": IndexView("w1_s", "l"),
                "b": IndexView("w1_b", "l"),
                "x_q": ReshapeView("x_q", ("T", dk, 16)),
                "x_scale": "x_s",
                "x_sum": "x_sum",
                "out": ReshapeView("ffn_h", ("T", f4, 4)),
            },
        ),
        Stage(
            gelu_w,
            name="gelu",
            args={"x": ReshapeView("ffn_h", ("T", f_dim)), "out": "ffn_act"},
        ),
        Stage(
            qrow_w,
            name="qffn",
            args={
                "x": "ffn_act",
                "x_q": "ffn_q",
                "x_scale": "ffn_s",
                "x_sum": "ffn_sum",
            },
        ),
        Stage(
            lin_q,
            name="fc2",
            args={
                "w_u7": IndexView("w2_u7", "l"),
                "w_scale": IndexView("w2_s", "l"),
                "b": IndexView("w2_b", "l"),
                "x_q": ReshapeView("ffn_q", ("T", fk, 16)),
                "x_scale": "ffn_s",
                "x_sum": "ffn_sum",
                "out": ReshapeView("ffn_out", ("T", d4, 4)),
            },
        ),
        Stage(
            rln_w,
            name="rln2",
            args={
                "x": "h_mid",
                "residual": ReshapeView("ffn_out", ("T", d)),
                "weight": IndexView("ln2_g", "l"),
                "bias": IndexView("ln2_b", "l"),
                "inv_d": np.float32(1.0 / d),
                "eps": np.float32(1e-12),
                "out": "h_cur",
            },
        ),
        Stage(
            qrow_w,
            name="qrln2",
            args={
                "x": "h_cur",
                "x_q": "x_q",
                "x_scale": "x_s",
                "x_sum": "x_sum",
            },
        ),
    ]

    pipe = Pipeline(
        "mini_encoder",
        [
            Stage(
                _w(ml.embedding_lookup_i8),
                name="emb",
                args={
                    "token_ids": "token_ids",
                    "we_q": "emb_w_q",
                    "we_scale": "emb_w_s",
                    "pos_emb": SubView("pos_w", 0, ("T", d)),
                    "tok_type_emb": "emb_type0",
                    "out": "emb_raw",
                },
            ),
            Stage(
                _w(ml.layernorm),
                name="emb_ln",
                args={
                    "x": "emb_raw",
                    "weight": "emb_ln_g",
                    "bias": "emb_ln_b",
                    "inv_d": np.float32(1.0 / d),
                    "eps": np.float32(1e-12),
                    "out": "h_cur",
                },
            ),
            Stage(
                qrow_w,
                name="emb_q",
                args={"x": "h_cur", "x_q": "x_q", "x_scale": "x_s", "x_sum": "x_sum"},
            ),
            LoopStage("l", 2, layer_stages, name="encoder_layers"),
            Stage(
                _w(ml.pooler_tanh_classifier),
                name="classifier",
                args={
                    "pool_pre": IndexView("h_cur", 0),
                    "cls_w": "cls_w",
                    "cls_b": "cls_b",
                    "logits": "logits",
                    "probs": "probs",
                },
            ),
        ],
        inputs={
            "token_ids": BufferSpec(np.int32, ("T",)),
            "emb_w_q": BufferSpec(np.int8, (64, d)),
            "emb_w_s": BufferSpec(np.float32, (64,)),
            "pos_w": BufferSpec(np.float32, (16, d)),
            "emb_type0": BufferSpec(np.float32, (d,)),
            "emb_ln_g": BufferSpec(np.float32, (d,)),
            "emb_ln_b": BufferSpec(np.float32, (d,)),
            "wq_u7": BufferSpec(np.uint8, (2, d4, dk, 4, 16)),
            "wq_s": BufferSpec(np.float32, (2, d4, 4)),
            "wq_b": BufferSpec(np.float32, (2, d4, 4)),
            "wk_u7": BufferSpec(np.uint8, (2, d4, dk, 4, 16)),
            "wk_s": BufferSpec(np.float32, (2, d4, 4)),
            "wk_b": BufferSpec(np.float32, (2, d4, 4)),
            "wv_u7": BufferSpec(np.uint8, (2, d4, dk, 4, 16)),
            "wv_s": BufferSpec(np.float32, (2, d4, 4)),
            "wv_b": BufferSpec(np.float32, (2, d4, 4)),
            "wo_u7": BufferSpec(np.uint8, (2, d4, dk, 4, 16)),
            "wo_s": BufferSpec(np.float32, (2, d4, 4)),
            "wo_b": BufferSpec(np.float32, (2, d4, 4)),
            "ln1_g": BufferSpec(np.float32, (2, d)),
            "ln1_b": BufferSpec(np.float32, (2, d)),
            "w1_u7": BufferSpec(np.uint8, (2, f4, dk, 4, 16)),
            "w1_s": BufferSpec(np.float32, (2, f4, 4)),
            "w1_b": BufferSpec(np.float32, (2, f4, 4)),
            "w2_u7": BufferSpec(np.uint8, (2, d4, fk, 4, 16)),
            "w2_s": BufferSpec(np.float32, (2, d4, 4)),
            "w2_b": BufferSpec(np.float32, (2, d4, 4)),
            "ln2_g": BufferSpec(np.float32, (2, d)),
            "ln2_b": BufferSpec(np.float32, (2, d)),
            "cls_w": BufferSpec(np.float32, (nc, d)),
            "cls_b": BufferSpec(np.float32, (nc,)),
        },
        outputs={
            "logits": BufferSpec(np.float32, (nc,)),
            "probs": BufferSpec(np.float32, (nc,)),
        },
        size_hints={"T": 8},
    )

    fused = (
        pipe.fuse_stages(
            ["emb", "emb_ln", "emb_q"],
            name="emb_ln_q",
            keep_intermediates=True,
            contract_intermediates=False,
        )
        .fuse_stages(["gelu", "qffn"], name="gelu_q", contract_intermediates=False)
        .fuse_stages(
            ["rln1", "qrln1"],
            name="rln1_q",
            keep_intermediates=True,
            contract_intermediates=False,
        )
        .fuse_stages(
            ["rln2", "qrln2"],
            name="rln2_q",
            keep_intermediates=True,
            contract_intermediates=False,
        )
    )
    pruned, rep = fused.prune_dead_slices({"probs": {0: (0, nc)}})
    assert rep.verified
    assert "encoder_layers" in rep.peeled_loops
    # k_proj and v_proj on peeled final layer must stay full-sequence!
    assert "k_proj" not in rep.pruned_stages
    assert "v_proj" not in rep.pruned_stages
    assert "q_proj" in rep.pruned_stages
    assert "mha" in rep.pruned_stages

    wmod = pruned.compile_wasm(
        entry_name="mini_enc_infer",
        simd128=True,
        relaxed_simd=True,
        fast_math=True,
        weight_table_arg=True,
        deduplicate_layers=True,
    )
    info = inspect_wasm_binary(wmod.wasm_bytes)
    bd = info["simd_opcode_breakdown"]
    assert bd.get("i32x4.relaxed_dot_i8x16_i7x16_add_s", 0) > 0
    for sc in wmod.unique_schedules.values():
        assert all(f.status is not Status.REFUTED for f in sc.facts())
