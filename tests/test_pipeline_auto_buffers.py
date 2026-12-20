"""Tests for auto-inferred Pipeline buffers, unified BufferSpec, and deprecation."""

from __future__ import annotations

import shutil
import warnings

import numpy as np
import pytest

from loopty import (
    Arr,
    Dim,
    Pipeline,
    Schedule,
    Stage,
    compile_pipeline,
    dims,
    emit_pipeline_c,
    encoder_stack,
    kernel,
    pipeline_from_program,
    program,
    reduce_sum,
)
from loopty.pipeline import (
    BufferSpec,
    ScratchBuffer,
    emit_wasm_pipeline_driver,
    plan_wasm_arena,
)
from loopty.wasm import detect_wasm_toolchain

HAS_TOOLCHAIN = detect_wasm_toolchain() is not None
HAS_NODE = shutil.which("node") is not None

N, M = dims("N M")
T, D, D_OUT = dims("T D D_OUT")
K = Dim("K")


# ---------------------------------------------------------------------------
# Test kernels
# ---------------------------------------------------------------------------


@kernel
def _scale_f32(
    x: Arr[N, np.float32],
    alpha: np.float32,
    out: Arr[N, np.float32],
):
    for i in out.dom:
        out[i] = x[i] * alpha


@kernel
def _add_bias_f32(
    x: Arr[M, np.float32],
    bias: Arr[M, np.float32],
    out: Arr[M, np.float32],
):
    for i in out.dom:
        out[i] = x[i] + bias[i]


@kernel
def _relu_f32(
    x: Arr[N, np.float32],
    out: Arr[N, np.float32],
):
    for i in out.dom:
        out[i] = x[i] if x[i] > np.float32(0.0) else np.float32(0.0)


@kernel
def _scale_shift_f32(
    x: Arr[N, np.float32],
    out: Arr[N, np.float32],
):
    for i in out.dom:
        out[i] = x[i] * np.float32(0.5) + np.float32(1.0)


@kernel
def _scale_f64(
    x: Arr[N, np.float64],
    out: Arr[N, np.float64],
):
    for i in out.dom:
        out[i] = x[i] * np.float64(2.0)


@kernel
def _copy_2d_f32(
    src: Arr[T, D, np.float32],
    dst: Arr[T, D, np.float32],
):
    for t, d in dst.dom:
        dst[t, d] = src[t, d]


@kernel
def _proj_2d_f32(
    x: Arr[T, D, np.float32],
    w: Arr[D_OUT, D, np.float32],
    out: Arr[T, D_OUT, np.float32],
):
    for t, o in out.dom:
        out[t, o] = reduce_sum(x[t, k] * w[o, k] for k in x.dom[t])


@kernel
def _fixed_8_f32(
    x: Arr[8, np.float32],
    out: Arr[8, np.float32],
):
    for i in out.dom:
        out[i] = x[i] + np.float32(1.0)


@kernel
def _fixed_16_f32(
    x: Arr[16, np.float32],
    out: Arr[16, np.float32],
):
    for i in out.dom:
        out[i] = x[i] * np.float32(2.0)


@kernel
def _accum_into_f32(
    x: Arr[N, np.float32],
    buf: Arr[N, np.float32],
):
    for i in buf.dom:
        buf[i] = buf[i] + x[i]


# ---------------------------------------------------------------------------
# 1. Auto-inferred internal buffers: shapes, dtypes, coloring, C & Wasm parity
# ---------------------------------------------------------------------------


def test_auto_inferred_multistage_pipeline_c_and_arena_reuse() -> None:
    """Zero-scratch Pipeline infers internal buffers and reuses arena slots."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        warnings.filterwarnings(
            "ignore", category=DeprecationWarning, module=r"^loopy\."
        )

        # Notice _add_bias_f32 uses symbolic dim M while the others use N:
        # Pipeline unifies M -> N automatically and infers t1, t2, t3!
        pipe = Pipeline(
            "auto_four_stage",
            [
                Stage(
                    _scale_f32,
                    args={"x": "x", "alpha": "alpha", "out": "t1"},
                    name="scale",
                ),
                Stage(
                    _add_bias_f32,
                    args={"x": "t1", "bias": "bias", "out": "t2"},
                    name="add_bias",
                ),
                Stage(_relu_f32, args={"x": "t2", "out": "t3"}, name="relu"),
                Stage(
                    _scale_shift_f32,
                    args={"x": "t3", "out": "out"},
                    name="finish",
                ),
            ],
            inputs={
                "x": BufferSpec("x", shape=("N",), dtype=np.float32),
                "bias": BufferSpec("bias", shape=("N",), dtype=np.float32),
                "alpha": BufferSpec("alpha", dtype=np.float32, is_scalar=True),
            },
            outputs={"out": BufferSpec("out", shape=("N",), dtype=np.float32)},
            size_hints={"N": 64},
        )

        assert pipe.internal_buffers == ("t1", "t2", "t3")
        assert pipe.scratch_buffers == ("t1", "t2", "t3")
        assert pipe.size_params == ("N",)

        specs = pipe.buffer_specs
        for name in ("t1", "t2", "t3"):
            assert isinstance(specs[name], BufferSpec)
            assert specs[name].dtype == np.dtype(np.float32)
            assert len(specs[name].shape) == 1

        # Liveness-colored host arena plan: 3 x 256 B -> 2 x 256 B = 512 B!
        plan = pipe.plan_arena()
        assert plan.verify_disjoint() is True
        assert plan.liveness == {"t1": (0, 1), "t2": (1, 2), "t3": (2, 3)}
        assert plan.naive_scratch_bytes == 768
        assert plan.arena_bytes == 512
        assert plan.offsets["t1"] == plan.offsets["t3"]
        assert plan.offsets["t1"] != plan.offsets["t2"]
        for name in ("t1", "t2", "t3"):
            assert plan.allocations[name].shape == (64,)
            assert plan.allocations[name].dtype == np.dtype(np.float32)

        # Wasm linear-memory arena plan reuses the exact same liveness coloring
        wlayout = plan_wasm_arena(pipe, shape_hints={"N": 64}, alignment=16)
        assert wlayout.verify() is True
        assert wlayout.scratch_bytes < wlayout.naive_scratch_bytes
        assert wlayout.offset_of("t1") == wlayout.offset_of("t3")
        assert wlayout.offset_of("t1") != wlayout.offset_of("t2")

        # Live compiled C execution parity
        compiled = compile_pipeline(pipe, target="c")
        rng = np.random.default_rng(7)
        x = rng.standard_normal(64).astype(np.float32)
        bias = rng.standard_normal(64).astype(np.float32)
        alpha = np.float32(1.75)
        out = np.zeros(64, dtype=np.float32)
        compiled(x=x, bias=bias, alpha=float(alpha), out=out)

        expected = (
            np.maximum(x * alpha + bias, np.float32(0.0)) * np.float32(0.5)
            + np.float32(1.0)
        )
        np.testing.assert_allclose(out, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(
    not (HAS_TOOLCHAIN and HAS_NODE),
    reason="Requires wasm32 toolchain and Node.js V8 runtime",
)
def test_auto_inferred_pipeline_compile_wasm_live_node_v8_parity() -> None:
    """Zero-scratch Pipeline compiles via pipe.compile_wasm() and runs live in V8."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        warnings.filterwarnings(
            "ignore", category=DeprecationWarning, module=r"^loopy\."
        )

        pipe = Pipeline(
            "auto_wasm_pipe",
            [
                Stage(
                    Schedule(_scale_f32, target="wasm").vectorize(_scale_f32.out.i),
                    args={"x": "x", "alpha": "alpha", "out": "t1"},
                    name="scale",
                ),
                Stage(
                    Schedule(_add_bias_f32, target="wasm").vectorize(
                        _add_bias_f32.out.i
                    ),
                    args={"x": "t1", "bias": "bias", "out": "t2"},
                    name="add_bias",
                ),
                Stage(
                    Schedule(_relu_f32, target="wasm").vectorize(_relu_f32.out.i),
                    args={"x": "t2", "out": "t3"},
                    name="relu",
                ),
                Stage(
                    Schedule(_scale_shift_f32, target="wasm").vectorize(
                        _scale_shift_f32.out.i
                    ),
                    args={"x": "t3", "out": "out"},
                    name="finish",
                ),
            ],
            inputs={
                "x": BufferSpec("x", shape=("N",), dtype=np.float32),
                "bias": BufferSpec("bias", shape=("N",), dtype=np.float32),
                "alpha": BufferSpec("alpha", dtype=np.float32, is_scalar=True),
            },
            outputs={"out": BufferSpec("out", shape=("N",), dtype=np.float32)},
        )

        n = 32
        mod = pipe.compile_wasm(
            entry_name="run_auto_pipe",
            shape_hints={"N": n},
            simd128=True,
            relaxed_simd=True,
        )
        assert mod.verify_layout() is True
        assert mod.arena_layout.scratch_bytes < mod.arena_layout.naive_scratch_bytes

        rng = np.random.default_rng(19)
        x = rng.standard_normal(n).astype(np.float32)
        bias = rng.standard_normal(n).astype(np.float32)
        alpha = np.float32(2.25)
        expected = (
            np.maximum(x * alpha + bias, np.float32(0.0)) * np.float32(0.5)
            + np.float32(1.0)
        )

        res = mod.run(
            runtime="node",
            use_weight_table=True,
            x=x,
            bias=bias,
            alpha=float(alpha),
            N=n,
        )
        np.testing.assert_allclose(res["out"], expected, rtol=1e-5, atol=1e-5)


def test_auto_inferred_2d_projection_chain_propagates_concrete_dims() -> None:
    """Fixed-point unification infers 2D internal shapes across rank/dim changes."""
    pipe = Pipeline(
        "proj_chain",
        [
            Stage(_proj_2d_f32, args={"x": "H_in", "w": "W1", "out": "mid"}, name="p1"),
            Stage(_copy_2d_f32, args={"src": "mid", "dst": "mid2"}, name="cp"),
            Stage(
                _proj_2d_f32, args={"x": "mid2", "w": "W2", "out": "H_out"}, name="p2"
            ),
        ],
        inputs={
            "H_in": BufferSpec("H_in", shape=("T", 8), dtype=np.float32),
            "W1": BufferSpec("W1", shape=(16, 8), dtype=np.float32),
            "W2": BufferSpec("W2", shape=(4, 16), dtype=np.float32),
        },
        outputs={"H_out": BufferSpec("H_out", shape=("T", 4), dtype=np.float32)},
        size_hints={"T": 5},
    )

    assert pipe.internal_buffers == ("mid", "mid2")
    assert pipe.size_params == ("T",)
    plan = pipe.plan_arena()
    assert plan.allocations["mid"].shape == (5, 16)
    assert plan.allocations["mid2"].shape == (5, 16)
    assert plan.allocations["mid"].dtype == np.dtype(np.float32)

    rng = np.random.default_rng(3)
    h_in = rng.standard_normal((5, 8)).astype(np.float32)
    w1 = rng.standard_normal((16, 8)).astype(np.float32)
    w2 = rng.standard_normal((4, 16)).astype(np.float32)
    out = np.zeros((5, 4), dtype=np.float32)
    compile_pipeline(pipe, target="c")(H_in=h_in, W1=w1, W2=w2, H_out=out)
    np.testing.assert_allclose(out, (h_in @ w1.T) @ w2.T, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# 2. Zero DeprecationWarnings across encoder_stack + slicing + budget + Wasm
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pre_norm", [False, True])
def test_encoder_stack_full_workflow_zero_deprecation_warnings(pre_norm: bool) -> None:
    """encoder_stack + slicing + fit_budget + wasm emit 0 DeprecationWarnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        warnings.filterwarnings(
            "ignore", category=DeprecationWarning, module=r"^loopy\."
        )

        enc = encoder_stack(
            f"clean_enc_{int(pre_norm)}",
            n_layers=2,
            d_model=8,
            d_ff=16,
            seq_len=6,
            norm="layernorm",
            activation="gelu",
            pre_norm=pre_norm,
        )

        # Verify all internal buffers were auto-inferred with exact shapes
        expected_internal = {
            "cur",
            "mid_buf",
            "q_buf",
            "k_buf",
            "v_buf",
            "scores_buf",
            "probs_buf",
            "sv_buf",
            "attn_out",
            "ffn_hid",
            "ffn_act",
            "ffn_out",
        }
        if pre_norm:
            expected_internal |= {"norm_buf", "norm2_buf"}
        assert set(enc.internal_buffers) == expected_internal
        assert enc.size_params == ("T",)

        plan = enc.plan_arena()
        assert plan.verify_disjoint() is True
        assert plan.arena_bytes < plan.naive_scratch_bytes
        assert plan.allocations["cur"].shape == (6, 8)
        assert plan.allocations["scores_buf"].shape == (6, 6)
        assert plan.allocations["ffn_hid"].shape == (6, 16)
        assert plan.allocations["ffn_act"].shape == (6, 16)
        assert plan.allocations["ffn_out"].shape == (6, 8)

        pruned, report = enc.prune_dead_slices({"H_out": {"t": 0}})
        assert report.verified is True
        assert "encoder_layers" in report.peeled_loops

        budget_plan = enc.fit_budget(
            max_ms=50.0,
            max_mem_mb=128.0,
            device="wasm_relaxed_simd",
            output_demand={"H_out": {"t": 0}},
        )
        assert budget_plan.fits is True

        _uniq_full, _driver_full, wlayout_full = emit_wasm_pipeline_driver(
            enc, entry_name="run_clean_enc_full"
        )
        assert wlayout_full.verify() is True
        assert wlayout_full.scratch_bytes < wlayout_full.naive_scratch_bytes

        _uniq, _driver_c, wlayout = emit_wasm_pipeline_driver(
            pruned, entry_name="run_clean_enc"
        )
        assert wlayout.verify() is True

        if HAS_TOOLCHAIN and HAS_NODE and not pre_norm:
            mod = enc.compile_wasm(entry_name="run_clean_enc_wasm")
            assert mod.verify_layout() is True


def test_pipeline_from_program_emits_zero_deprecation_warnings() -> None:
    """pipeline_from_program uses unified BufferSpec with zero DeprecationWarnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        warnings.filterwarnings(
            "ignore", category=DeprecationWarning, module=r"^loopy\."
        )

        @program
        def two_step(x, b, out):
            tmp = Arr.zeros_like(x)
            _scale_f32(x, np.float32(2.0), tmp)
            _add_bias_f32(tmp, b, out)

        pipe = pipeline_from_program(two_step, size_hints={"N": 16})
        assert len(pipe.internal_buffers) == 1
        out = np.zeros(16, dtype=np.float32)
        x = np.arange(16, dtype=np.float32)
        b = np.ones(16, dtype=np.float32)
        compile_pipeline(pipe, target="c")(x=x, b=b, out=out)
        np.testing.assert_allclose(out, 2.0 * x + b, rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# 3. Unified BufferSpec explicit overrides via buffers=
# ---------------------------------------------------------------------------


def test_buffers_explicit_override_alignment_nbytes_and_zero_init() -> None:
    """buffers={'tmp': BufferSpec(...)} overrides alignment, nbytes, and zero_init."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        warnings.filterwarnings(
            "ignore", category=DeprecationWarning, module=r"^loopy\."
        )

        pipe = Pipeline(
            "explicit_buf_override",
            [
                Stage(
                    _scale_f32,
                    args={"x": "x", "alpha": "alpha", "out": "t1"},
                    name="s0",
                ),
                Stage(
                    _accum_into_f32,
                    args={"x": "t1", "buf": "acc"},
                    name="s1",
                ),
                Stage(
                    _relu_f32,
                    args={"x": "acc", "out": "out"},
                    name="s2",
                ),
            ],
            inputs={
                "x": BufferSpec("x", shape=("N",), dtype=np.float32),
                "alpha": BufferSpec("alpha", dtype=np.float32, is_scalar=True),
            },
            outputs={"out": BufferSpec("out", shape=("N",), dtype=np.float32)},
            buffers={
                "t1": BufferSpec("t1", nbytes=256),
                "acc": BufferSpec(alignment=128, zero_init=True),
            },
            size_hints={"N": 16},
        )

        # Shape and dtype of `acc` inferred automatically while keeping overrides
        assert pipe._scratch_specs["acc"].alignment == 128
        assert pipe._scratch_specs["acc"].zero_init is True
        assert pipe._scratch_specs["acc"].dtype == np.dtype(np.float32)
        assert pipe._scratch_specs["t1"].nbytes == 256

        # Host arena honors 128-byte alignment for `acc` even when base alignment is 64
        plan = pipe.plan_arena(alignment=64)
        assert plan.verify_disjoint() is True
        assert plan.allocations["t1"].nbytes == 256
        assert plan.allocations["acc"].offset % 128 == 0

        # Wasm arena also honors 128-byte alignment for `acc`
        wlayout = plan_wasm_arena(pipe, shape_hints={"N": 16}, alignment=16)
        assert wlayout.verify() is True
        assert wlayout.offset_of("acc") % 128 == 0
        assert wlayout.slot_of("t1").nbytes == 256

        # Emitted C includes zero-init for `acc` and executes cleanly with dirty arena
        c_src = emit_pipeline_c(pipe, target="c")
        assert "_zi_acc" in c_src
        compiled = compile_pipeline(pipe, target="c")
        dirty_arena = np.full(max(plan.arena_bytes, 1024), 0x7F, dtype=np.uint8)
        x = np.linspace(-2.0, 3.0, 16, dtype=np.float32)
        out = np.zeros(16, dtype=np.float32)
        compiled.run(arena=dirty_arena, x=x, alpha=2.0, out=out)
        np.testing.assert_allclose(
            out, np.maximum(x * np.float32(2.0), np.float32(0.0)), rtol=1e-6
        )


def test_buffers_shorthand_forms_and_validation() -> None:
    """buffers= accepts int nbytes, (shape, dtype) tuples, and bare dtypes."""
    pipe = Pipeline(
        "shorthand_buffers",
        [
            Stage(_scale_f32, args={"x": "x", "alpha": 2.0, "out": "t1"}),
            Stage(_relu_f32, args={"x": "t1", "out": "t2"}),
            Stage(_scale_shift_f32, args={"x": "t2", "out": "out"}),
        ],
        inputs={"x": BufferSpec("x", shape=(8,), dtype=np.float32)},
        outputs={"out": BufferSpec("out", shape=(8,), dtype=np.float32)},
        buffers={
            "t1": 128,
            "t2": ((8,), np.float32),
        },
    )
    plan = pipe.plan_arena()
    assert plan.allocations["t1"].nbytes == 128
    assert plan.allocations["t2"].nbytes == 32

    # Rejects overlap between buffers= and inputs=/outputs=
    with pytest.raises(ValueError, match="already declared in inputs=/outputs="):
        Pipeline(
            "bad_overlap_io",
            [Stage(_relu_f32, args={"x": "x", "out": "out"})],
            inputs={"x": BufferSpec("x", shape=(8,), dtype=np.float32)},
            outputs={"out": BufferSpec("out", shape=(8,), dtype=np.float32)},
            buffers={"x": BufferSpec("x", alignment=128)},
        )

    # Rejects invalid BufferSpec alignment / nbytes
    with pytest.raises(ValueError, match="power of two"):
        BufferSpec("tmp", alignment=12)
    with pytest.raises(ValueError, match="non-negative"):
        BufferSpec("tmp", nbytes=-4)


# ---------------------------------------------------------------------------
# 4. Incompatibility detection: dtype / rank / shape mismatches
# ---------------------------------------------------------------------------


def test_dtype_mismatch_across_stages_raises_clear_error() -> None:
    """Two stages disagreeing on an internal buffer's dtype raise ValueError."""
    with pytest.raises(ValueError, match=r"dtype mismatch.*'tmp'"):
        Pipeline(
            "bad_dtype",
            [
                Stage(
                    _scale_f32,
                    args={"x": "x", "alpha": 1.0, "out": "tmp"},
                    name="producer_f32",
                ),
                Stage(
                    _scale_f64,
                    args={"x": "tmp", "out": "out"},
                    name="consumer_f64",
                ),
            ],
            inputs={"x": BufferSpec("x", shape=("N",), dtype=np.float32)},
            outputs={"out": BufferSpec("out", shape=("N",), dtype=np.float64)},
        )


def test_rank_mismatch_across_stages_raises_clear_error() -> None:
    """Two stages disagreeing on an internal buffer's rank raise ValueError."""
    with pytest.raises(ValueError, match=r"incompatible shape rank.*'tmp'"):
        Pipeline(
            "bad_rank",
            [
                Stage(
                    _scale_f32,
                    args={"x": "x", "alpha": 1.0, "out": "tmp"},
                    name="prod_1d",
                ),
                Stage(
                    _copy_2d_f32,
                    args={"src": "tmp", "dst": "out"},
                    name="cons_2d",
                ),
            ],
            inputs={"x": BufferSpec("x", shape=("N",), dtype=np.float32)},
            outputs={"out": BufferSpec("out", shape=("T", "D"), dtype=np.float32)},
        )


def test_concrete_shape_mismatch_across_stages_raises_clear_error() -> None:
    """Two stages disagreeing on concrete extents for an internal buffer raise."""
    with pytest.raises(ValueError, match=r"incompatible shape.*'tmp'"):
        Pipeline(
            "bad_extent",
            [
                Stage(
                    _fixed_8_f32,
                    args={"x": "x", "out": "tmp"},
                    name="prod_8",
                ),
                Stage(
                    _fixed_16_f32,
                    args={"x": "tmp", "out": "out"},
                    name="cons_16",
                ),
            ],
            inputs={"x": BufferSpec("x", shape=(8,), dtype=np.float32)},
            outputs={"out": BufferSpec("out", shape=(16,), dtype=np.float32)},
        )


# ---------------------------------------------------------------------------
# 5. Deprecation of ScratchBuffer & Pipeline(..., scratch=...) with compat
# ---------------------------------------------------------------------------


def test_scratch_buffer_and_pipeline_scratch_emit_deprecation_and_still_work() -> None:
    """ScratchBuffer and scratch= warn with DeprecationWarning and stay working."""
    with pytest.warns(
        DeprecationWarning,
        match=r"ScratchBuffer.*Pipeline\(\.\.\., scratch=\.\.\.\).*deprecated",
    ):
        sb = ScratchBuffer("t1", shape=("N",), dtype=np.float32, alignment=64)

    assert sb.name == "t1"
    assert sb.shape == ("N",)
    assert sb.dtype is np.float32
    assert sb.alignment == 64

    with pytest.warns(
        DeprecationWarning,
        match=r"ScratchBuffer.*Pipeline\(\.\.\., scratch=\.\.\.\).*deprecated",
    ):
        pipe = Pipeline(
            "legacy_scratch_pipe",
            [
                Stage(_scale_f32, args={"x": "x", "alpha": "alpha", "out": "t1"}),
                Stage(_relu_f32, args={"x": "t1", "out": "out"}),
            ],
            inputs={
                "x": BufferSpec("x", shape=("N",), dtype=np.float32),
                "alpha": BufferSpec("alpha", dtype=np.float32, is_scalar=True),
            },
            outputs={"out": BufferSpec("out", shape=("N",), dtype=np.float32)},
            scratch={"t1": sb},
            size_hints={"N": 16},
        )

    plan = pipe.plan_arena()
    assert plan.verify_disjoint() is True
    assert plan.allocations["t1"].shape == (16,)

    x = np.linspace(-3.0, 3.0, 16, dtype=np.float32)
    out = np.zeros(16, dtype=np.float32)
    compile_pipeline(pipe, target="c")(x=x, alpha=1.5, out=out)
    np.testing.assert_allclose(
        out, np.maximum(x * np.float32(1.5), np.float32(0.0)), rtol=1e-6
    )

    # Passing empty scratch=() emits NO DeprecationWarning
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        Pipeline(
            "empty_scratch_ok",
            [Stage(_relu_f32, args={"x": "x", "out": "out"})],
            inputs={"x": BufferSpec("x", shape=(8,), dtype=np.float32)},
            outputs={"out": BufferSpec("out", shape=(8,), dtype=np.float32)},
            scratch=(),
        )
