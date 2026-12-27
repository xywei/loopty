# ruff: noqa: F821
"""Comprehensive tests for Proposals #2, #5, and #6.

* Proposal #2: Whole-pipeline single-entrypoint lowering + liveness-colored arena
  (``Pipeline``, ``Stage``, ``LoopStage``, ``emit_pipeline_c``, ``compile_pipeline``,
  ``pipeline_from_program``).
* Proposal #5: Checked producer-consumer kernel fusion with formal ISL gate
  (``fuse_kernels``, ``fuse_chain``, ``FusedKernelResult``, ``FusionError``).
* Proposal #6: Declarative layout repacking & bounded sub-byte types
  (``UInt4``, ``Int4``, ``LayoutTransform``, ``RowBlockLayout``, ``TilePackLayout``,
  ``QuantBlockLayout``).
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
from lanky.ledger import Status

from loopty import (
    Arr,
    Fin,
    FusedKernelResult,
    FusionError,
    IllegalCast,
    Int4,
    LayoutTransform,
    QuantBlockLayout,
    Real,
    RowBlockLayout,
    Schedule,
    TilePackLayout,
    UInt4,
    emit_wasm_c,
    fuse_chain,
    fuse_kernels,
    kernel,
    reduce_sum,
)
from loopty.backends.executor import LoopyExecutor
from loopty.backends.wasm import detect_wasm_runtime, detect_wasm_toolchain
from loopty.ir.layout import LayoutError
from loopty.math import exp, sqrt
from loopty.pipeline import SliceRef
from loopty.pipeline.arena import (
    LoopStage,
    Pipeline,
    Stage,
    compile_pipeline,
    emit_pipeline_c,
    pipeline_from_program,
)

HAS_WASM = detect_wasm_toolchain() is not None and detect_wasm_runtime() is not None


# ---------------------------------------------------------------------------
# Shared test kernels
# ---------------------------------------------------------------------------


@kernel
def k_scale(x: Arr[Fin[n], Real], a: Real, out: Arr[Fin[n], Real]):  # noqa: F821
    for i in out.dom:
        out[i] = a * x[i]


@kernel
def k_add(
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
    out: Arr[Fin[n], Real],  # noqa: F821
):
    for i in out.dom:
        out[i] = x[i] + y[i]


@kernel
def k_relu(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):  # noqa: F821
    for i in out.dom:
        out[i] = x[i] if x[i] > 0.0 else 0.0


@kernel
def k_dot(
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
    out: Arr[Fin[1], Real],
):
    for k in out.dom:
        out[k] = reduce_sum(x[i] * y[i] for i in x.dom)


@kernel
def k_copy(src: Arr[Fin[n], Real], dst: Arr[Fin[n], Real]):  # noqa: F821
    for i in dst.dom:
        dst[i] = src[i]


@kernel
def k_affine_step(
    x: Arr[Fin[n], Real],  # noqa: F821
    w: Arr[Fin[n], Real],  # noqa: F821
    b: Arr[Fin[n], Real],  # noqa: F821
    out: Arr[Fin[n], Real],  # noqa: F821
):
    for i in out.dom:
        out[i] = x[i] * w[i] + b[i]


# ---------------------------------------------------------------------------
# 0. Lazy top-level export & package-boundary check
# ---------------------------------------------------------------------------


def test_lazy_exports_do_not_import_heavy_backends() -> None:
    probe = """import sys
import loopty
for mod in ("loopy", "islpy", "pyopencl"):
    assert mod not in sys.modules, f"{mod} eagerly imported"
required = {
    "Pipeline", "Stage", "emit_pipeline_c", "compile_pipeline",
    "fuse_kernels", "fuse_chain", "FusedKernelResult",
    "UInt4", "Int4", "RowBlockLayout", "LayoutTransform",
}
assert required <= set(loopty.__all__), required - set(loopty.__all__)
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


# ---------------------------------------------------------------------------
# 1. Proposal #2 — Whole-Pipeline Lowering & Liveness-Colored Scratch Arena
# ---------------------------------------------------------------------------


def test_pipeline_4_stage_arena_coloring_and_single_entrypoint_c() -> None:
    pipe = Pipeline(
        "scale_add_relu_dot",
        [
            Stage(k_scale, args={"x": "x", "a": "a", "out": "t1"}),
            Stage(k_add, args={"x": "t1", "y": "b", "out": "t2"}),
            Stage(k_relu, args={"x": "t2", "out": "t3"}),
            Stage(k_dot, args={"x": "t3", "y": "w", "out": "out"}),
        ],
        inputs=["x", "a", "b", "w"],
        outputs=["out"],
        alignment=64,
        size_hints={"n": 128},
    )

    plan = pipe.plan_arena()
    assert plan.liveness == {"t1": (0, 1), "t2": (1, 2), "t3": (2, 3)}
    assert plan.verify_disjoint() is True
    # 3 intermediates of 1024 B each -> naive 3072 B, liveness-colored 2048 B!
    assert plan.naive_scratch_bytes == 3072
    assert plan.arena_bytes == 2048
    assert plan.arena_bytes < plan.naive_scratch_bytes
    assert plan.offsets["t1"] == plan.offsets["t3"]  # non-overlapping reuse!
    assert plan.offsets["t1"] != plan.offsets["t2"]
    assert all(off % 64 == 0 for off in plan.offsets.values())

    # Also verify 16-byte SIMD128 alignment
    plan16 = pipe.plan_arena(sizes={"n": 5}, alignment=16)
    assert plan16.verify_disjoint() is True
    assert all(off % 16 == 0 for off in plan16.offsets.values())
    assert plan16.arena_bytes < plan16.naive_scratch_bytes

    # Check emitted C99 has static inline stages & single entrypoint
    c_src = emit_pipeline_c(pipe, target="c")
    assert c_src.count("static inline void __loopty_stage_") == 4
    assert "void scale_add_relu_dot(" in c_src
    assert "uint8_t *__restrict__ arena" in c_src

    # Check emitted Wasm C99 is freestanding with ONE export
    wasm_c = emit_pipeline_c(pipe, target="wasm")
    assert "#include <math.h>" not in wasm_c
    assert "#include <stdlib.h>" not in wasm_c
    assert "#include <omp.h>" not in wasm_c
    assert wasm_c.count("__attribute__((export_name(") == 1
    assert '__attribute__((export_name("scale_add_relu_dot")))' in wasm_c
    assert wasm_c.count("static inline void __loopty_stage_") == 4

    # Live compiled C execution: ONE entrypoint call, exact parity < 1e-13!
    compiled = compile_pipeline(pipe, target="c")
    rng = np.random.default_rng(101)
    x = rng.standard_normal(128)
    b = rng.standard_normal(128)
    w = rng.standard_normal(128)
    a = 1.875
    out = np.zeros(1)

    assert compiled.invocation_count == 0
    compiled(x=x, a=a, b=b, w=w, out=out)
    assert compiled.invocation_count == 1  # zero intermediate host round-trips!

    # Stage-by-stage NumPy reference
    t1_ref = np.zeros(128)
    t2_ref = np.zeros(128)
    t3_ref = np.zeros(128)
    out_ref = np.zeros(1)
    k_scale(x, a, t1_ref)
    k_add(t1_ref, b, t2_ref)
    k_relu(t2_ref, t3_ref)
    k_dot(t3_ref, w, out_ref)
    assert np.max(np.abs(out - out_ref)) < 1e-13


def test_pipeline_symbolic_sizes_and_multi_layer_loop_stage() -> None:
    # Multi-layer loop executed entirely inside ONE C entrypoint!
    pipe = Pipeline(
        "multi_layer_mlp",
        [
            Stage(k_copy, args={"src": "x", "dst": "cur"}),
            LoopStage(
                var="layer",
                count="n_layers",
                stages=[
                    Stage(
                        k_affine_step,
                        args={
                            "x": "cur",
                            "w": SliceRef("weights", "layer * n"),
                            "b": SliceRef("biases", "layer * n"),
                            "out": "tmp",
                        },
                    ),
                    Stage(k_relu, args={"x": "tmp", "out": "cur"}),
                ],
            ),
            Stage(k_copy, args={"src": "cur", "dst": "out"}),
        ],
        inputs=["x", "weights", "biases"],
        outputs=["out"],
    )

    c_src = emit_pipeline_c(pipe, target="c")
    assert "for (int64_t layer = 0; layer < n_layers; ++layer)" in c_src
    # k_copy is used twice -> deduplicated to ONE static inline definition!
    assert c_src.count("static inline void __loopty_stage_") == 3

    compiled = compile_pipeline(pipe, target="c")
    rng = np.random.default_rng(202)
    # Run the SAME compiled binary at two different sizes & layer counts
    for n, n_layers in [(32, 3), (96, 5)]:
        x = rng.standard_normal(n)
        weights = rng.standard_normal(n_layers * n)
        biases = rng.standard_normal(n_layers * n)
        out = np.zeros(n)

        before = compiled.invocation_count
        compiled(x=x, weights=weights, biases=biases, out=out, n=n, n_layers=n_layers)
        assert compiled.invocation_count == before + 1

        # Stage-by-stage Python reference
        cur = x.copy()
        for layer in range(n_layers):
            sl = slice(layer * n, (layer + 1) * n)
            cur = np.maximum(cur * weights[sl] + biases[sl], 0.0)
        assert np.max(np.abs(out - cur)) < 1e-13


def test_pipeline_from_program_matches_native() -> None:
    @kernel
    def four_step(x, b, w, out):
        t1 = Arr.zeros_like(x)
        t2 = Arr.zeros_like(x)
        t3 = Arr.zeros_like(x)
        k_scale(x, 1.5, t1)
        k_add(t1, b, t2)
        k_relu(t2, t3)
        k_dot(t3, w, out)

    pipe = pipeline_from_program(four_step, size_hints={"n": 64})
    plan = pipe.plan_arena()
    assert plan.verify_disjoint() is True
    assert plan.arena_bytes < plan.naive_scratch_bytes

    compiled = compile_pipeline(pipe, target="c")
    rng = np.random.default_rng(303)
    x = rng.standard_normal(64)
    b = rng.standard_normal(64)
    w = rng.standard_normal(64)
    out_py = np.zeros(1)
    four_step(x, b, w, out_py)
    out_c = np.zeros(1)
    compiled(x=x, b=b, w=w, out=out_c)
    assert np.max(np.abs(out_c - out_py)) < 1e-13


@pytest.mark.skipif(not HAS_WASM, reason="Requires wasm32 toolchain and runtime")
def test_pipeline_live_wasm_execution() -> None:
    pipe = Pipeline(
        "wasm_chain",
        [
            Stage(k_scale, args={"x": "x", "a": "a", "out": "t1"}),
            Stage(k_add, args={"x": "t1", "y": "b", "out": "out"}),
        ],
        inputs=["x", "a", "b"],
        outputs=["out"],
        size_hints={"n": 32},
    )
    compiled = compile_pipeline(pipe, target="wasm")
    rng = np.random.default_rng(404)
    x = rng.standard_normal(32)
    b = rng.standard_normal(32)
    out = np.zeros(32)
    compiled(x=x, a=2.5, b=b, out=out)
    assert np.max(np.abs(out - (2.5 * x + b))) < 1e-13


# ---------------------------------------------------------------------------
# 2. Proposal #5 — Checked Producer-Consumer Kernel Fusion
# ---------------------------------------------------------------------------


def test_fuse_elementwise_add_scale_f64_and_f32() -> None:
    @kernel
    def add_buf(
        x: Arr[Fin[n], Real],  # noqa: F821
        y: Arr[Fin[n], Real],  # noqa: F821
        buf: Arr[Fin[n], Real],  # noqa: F821
    ):
        for i in buf.dom:
            buf[i] = x[i] + y[i]

    @kernel
    def scale_buf(
        buf: Arr[Fin[n], Real],  # noqa: F821
        a: Real,
        out: Arr[Fin[n], Real],  # noqa: F821
    ):
        for i in out.dom:
            out[i] = a * buf[i]

    res = fuse_kernels(add_buf, scale_buf, buffer="buf")
    assert isinstance(res, FusedKernelResult)
    assert res.isl_proved is True
    assert res.eliminated_buffer == "buf"
    assert res.fusion_fact is not None
    assert res.fusion_fact.status == Status.DECIDED
    assert res.fusion_fact.decided_by == "isl"
    assert all(f.status != Status.REFUTED for f in res.obligations)
    assert "buf" not in {name for name, _ in res.kernel.term.params}

    rng = np.random.default_rng(11)
    x = rng.standard_normal(64)
    y = rng.standard_normal(64)
    out_py = np.zeros(64)
    out_c = np.zeros(64)
    res.kernel(x, y, 3.25, out_py)
    LoopyExecutor().run(res.kernel, x=x, y=y, a=3.25, out=out_c)
    ref = 3.25 * (x + y)
    assert np.max(np.abs(out_py - ref)) < 1e-13
    assert np.max(np.abs(out_c - ref)) < 1e-13

    # Also verify float32 fusion (< 1e-6)
    @kernel
    def add_f32(
        x: Arr[Fin[n], np.float32],  # noqa: F821
        y: Arr[Fin[n], np.float32],  # noqa: F821
        buf: Arr[Fin[n], np.float32],  # noqa: F821
    ):
        for i in buf.dom:
            buf[i] = x[i] + y[i]

    @kernel
    def scale_f32(
        buf: Arr[Fin[n], np.float32],  # noqa: F821
        a: np.float32,
        out: Arr[Fin[n], np.float32],  # noqa: F821
    ):
        for i in out.dom:
            out[i] = a * buf[i]

    res32 = fuse_kernels(add_f32, scale_f32, buffer="buf")
    assert res32.isl_proved is True
    assert all(f.status != Status.REFUTED for f in res32.obligations)
    xf = rng.standard_normal(64).astype(np.float32)
    yf = rng.standard_normal(64).astype(np.float32)
    af = np.float32(1.75)
    of_py = np.zeros(64, dtype=np.float32)
    of_c = np.zeros(64, dtype=np.float32)
    res32.kernel(xf, yf, af, of_py)
    LoopyExecutor().run(res32.kernel, x=xf, y=yf, a=af, out=of_c)
    ref32 = af * (xf + yf)
    assert np.max(np.abs(of_py - ref32)) < 1e-6
    assert np.max(np.abs(of_c - ref32)) < 1e-6


def test_fuse_reduction_to_elementwise_gemv_bias_silu() -> None:
    @kernel
    def gemv(
        W: Arr[Fin[m], Fin[k], Real],  # noqa: F821
        x: Arr[Fin[k], Real],  # noqa: F821
        buf: Arr[Fin[m], Real],  # noqa: F821
    ):
        for i in buf.dom:
            buf[i] = reduce_sum(W[i, j] * x[j] for j in W.dom[i])

    @kernel
    def bias_silu(
        buf: Arr[Fin[m], Real],  # noqa: F821
        bias: Arr[Fin[m], Real],  # noqa: F821
        out: Arr[Fin[m], Real],  # noqa: F821
    ):
        for i in out.dom:
            out[i] = (buf[i] + bias[i]) / (1.0 + exp(-(buf[i] + bias[i])))

    res = fuse_kernels(gemv, bias_silu, buffer="buf", name="gemv_bias_silu")
    assert res.isl_proved is True
    assert res.eliminated_buffer == "buf"
    assert "let(reduce_sum" in res.source
    assert "buf" not in {name for name, _ in res.kernel.term.params}
    assert all(f.status != Status.REFUTED for f in res.obligations)

    # First-class @kernel: Schedule + Wasm C emission work out of the box!
    sched = Schedule(res.kernel, target="wasm")
    wasm_c = emit_wasm_c(sched)
    assert '__attribute__((export_name("gemv_bias_silu")))' in wasm_c

    rng = np.random.default_rng(22)
    W = rng.standard_normal((16, 32))
    x = rng.standard_normal(32)
    bias = rng.standard_normal(16)
    out_py = np.zeros(16)
    out_c = np.zeros(16)
    res.kernel(W, x, bias, out_py)
    LoopyExecutor().run(res.kernel, W=W, x=x, bias=bias, out=out_c)
    v = W @ x + bias
    ref = v / (1.0 + np.exp(-v))
    assert np.max(np.abs(out_py - ref)) < 1e-13
    assert np.max(np.abs(out_c - ref)) < 1e-13


def test_fuse_elementwise_to_reduction_residual_rmsnorm_and_chain() -> None:
    @kernel
    def residual(
        x: Arr[Fin[n], Real],  # noqa: F821
        r: Arr[Fin[n], Real],  # noqa: F821
        h: Arr[Fin[n], Real],  # noqa: F821
    ):
        for i in h.dom:
            h[i] = x[i] + r[i]

    @kernel
    def gain(
        h: Arr[Fin[n], Real],  # noqa: F821
        alpha: Real,
        g: Arr[Fin[n], Real],  # noqa: F821
    ):
        for i in g.dom:
            g[i] = alpha * h[i]

    @kernel
    def rmsnorm(
        g: Arr[Fin[n], Real],  # noqa: F821
        w: Arr[Fin[n], Real],  # noqa: F821
        inv_n: Real,
        eps: Real,
        out: Arr[Fin[n], Real],  # noqa: F821
    ):
        scale: Arr[Fin[1], Real]
        for k in scale.dom:
            scale[k] = 1.0 / sqrt(
                reduce_sum(g[j] * g[j] for j in g.dom) * inv_n + eps
            )
        for i in out.dom:
            out[i] = g[i] * scale[0] * w[i]

    # 3-stage chain fusion: residual -> gain -> rmsnorm eliminates BOTH h and g!
    chained = fuse_chain(
        [residual, gain, rmsnorm],
        buffers=["h", "g"],
        name="res_gain_rmsnorm",
    )
    assert chained.isl_proved is True
    assert chained.eliminated_buffers == ("h", "g")
    assert "Scratch[" not in chained.source
    assert "scale: Arr[" in chained.source
    param_names = {name for name, _ in chained.kernel.term.params}
    assert "h" not in param_names
    assert "g" not in param_names
    assert all(f.status != Status.REFUTED for f in chained.obligations)

    rng = np.random.default_rng(33)
    n = 48
    x = rng.standard_normal(n)
    r = rng.standard_normal(n)
    w = rng.standard_normal(n)
    alpha = 0.75
    eps = 1e-5
    out_py = np.zeros(n)
    out_c = np.zeros(n)
    chained.kernel(x, r, alpha, w, 1.0 / n, eps, out_py)
    LoopyExecutor().run(
        chained.kernel,
        x=x,
        r=r,
        alpha=alpha,
        w=w,
        inv_n=1.0 / n,
        eps=eps,
        out=out_c,
    )
    gv = alpha * (x + r)
    ref = gv * (1.0 / np.sqrt(np.mean(gv * gv) + eps)) * w
    assert np.max(np.abs(out_py - ref)) < 1e-13
    assert np.max(np.abs(out_c - ref)) < 1e-13


def test_fuse_rejects_mismatched_domain_and_clobber_with_isl_witness() -> None:
    @kernel
    def prod_n(
        x: Arr[Fin[n], Real],  # noqa: F821
        buf: Arr[Fin[n], Real],  # noqa: F821
    ):
        for i in buf.dom:
            buf[i] = x[i] + 1.0

    # Negative 1: consumer reads n + 1 while producer writes n
    @kernel
    def cons_n_plus_1(
        buf: Arr[Fin[n + 1], Real],  # noqa: F821
        out: Arr[Fin[n + 1], Real],  # noqa: F821
    ):
        for i in out.dom:
            out[i] = 2.0 * buf[i]

    with pytest.raises((FusionError, IllegalCast)) as exc_info:
        fuse_kernels(prod_n, cons_n_plus_1, buffer="buf")
    err = exc_info.value
    assert isinstance(err, FusionError)
    assert err.witness is not None
    assert "cell" in err.witness
    assert "params" in err.witness

    # Negative 2: consumer reads partial producer (missing boundary cell)
    @kernel
    def prod_interior(
        x: Arr[Fin[n], Real],  # noqa: F821
        buf: Arr[Fin[n], Real],  # noqa: F821
    ):
        for i in buf.dom:
            if i + 1 < buf.dom.size:
                buf[i] = x[i] * 2.0

    @kernel
    def cons_full(
        buf: Arr[Fin[n], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ):
        for i in out.dom:
            out[i] = buf[i] + 3.0

    with pytest.raises(FusionError) as exc_info2:
        fuse_kernels(prod_interior, cons_full, buffer="buf")
    assert exc_info2.value.witness is not None
    assert exc_info2.value.witness["params"]["n"] >= 1

    # Negative 3: cross-iteration WAR -> RAW clobber on producer's input x
    @kernel
    def cons_clobber_x(
        buf: Arr[Fin[n], Real],  # noqa: F821
        x: Arr[Fin[n], Real],  # noqa: F821
    ):
        for i in x.dom:
            if i > 0:
                x[i] = buf[i - 1] + 1.0

    with pytest.raises(FusionError) as exc_info3:
        fuse_kernels(prod_n, cons_clobber_x, buffer="buf")
    assert exc_info3.value.witness is not None
    assert exc_info3.value.witness["array"] == "x"


def test_fuse_kernels_emits_body_local_arr_instead_of_scratch() -> None:
    """Fused kernels with local temporaries emit body-level `Arr[...]` cleanly."""
    import warnings

    @kernel
    def prod(
        x: Arr[Fin[n], Real],  # noqa: F821
        buf: Arr[Fin[n], Real],  # noqa: F821
    ):
        for i in buf.dom:
            buf[i] = x[i] * 2.0

    @kernel
    def cons_with_local(
        buf: Arr[Fin[n], Real],  # noqa: F821
        out: Arr[Fin[n], Real],  # noqa: F821
    ):
        tmp: Arr[Fin[n], Real]  # noqa: F821
        for i in tmp.dom:  # noqa: F821
            tmp[i] = buf[i] + 1.0  # noqa: F821
        for i in out.dom:
            out[i] = tmp[i] * 3.0  # noqa: F821

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        fused = fuse_kernels(prod, cons_with_local, buffer="buf", name="fused_local")

    assert "Scratch[" not in fused.source
    assert "tmp: Arr[" in fused.source
    x = np.linspace(-2.0, 3.0, 12, dtype=np.float64)
    out = np.zeros_like(x)
    fused.kernel(x, out)
    np.testing.assert_allclose(out, (x * 2.0 + 1.0) * 3.0, rtol=1e-12)


# ---------------------------------------------------------------------------
# 3. Proposal #6 — Declarative Layout Repacking & Sub-Byte UInt4/Int4 Types
# ---------------------------------------------------------------------------


def test_uint4_and_int4_pack_unpack_roundtrip_and_bounds() -> None:
    assert UInt4.bits == 4
    assert UInt4.min_val == 0 and UInt4.max_val == 15
    assert UInt4.bound == 16 and UInt4.bias == 0
    assert UInt4.fin_type.bound == 16

    assert Int4.bits == 4
    assert Int4.min_val == -8 and Int4.max_val == 7
    assert Int4.bound == 16 and Int4.bias == 8
    assert Int4.fin_type.bound == 16

    rng = np.random.default_rng(55)
    # Test both 1D and 2D arrays in both nibble and split_half (32-block) modes
    for shape in [(64,), (12, 96)]:
        u_arr = rng.integers(0, 16, size=shape, dtype=np.uint8)
        s_arr = rng.integers(-8, 8, size=shape, dtype=np.int8)
        for mode in ("nibble", "split_half"):
            up = UInt4.pack(u_arr, mode=mode)
            assert up.dtype == np.uint8
            assert up.shape == (*shape[:-1], shape[-1] // 2)
            assert np.array_equal(UInt4.unpack(up, mode=mode), u_arr)

            sp = Int4.pack(s_arr, mode=mode)
            assert sp.dtype == np.uint8
            assert sp.shape == (*shape[:-1], shape[-1] // 2)
            unpacked_s = Int4.unpack(sp, mode=mode)
            assert unpacked_s.dtype == np.int8
            assert np.array_equal(unpacked_s, s_arr)

    # Verify exact split_half bit layout on a 32-element block
    block = np.arange(32, dtype=np.uint8) % 16
    packed_block = UInt4.pack(block, mode="split_half", block_size=32)
    assert packed_block.shape == (16,)
    for j in range(16):
        assert (packed_block[j] & 0x0F) == block[j]
        assert ((packed_block[j] >> 4) & 0x0F) == block[j + 16]

    # Out-of-range rejection
    with pytest.raises(ValueError, match="\\[0, 15\\]"):
        UInt4.pack(np.array([0, 16], dtype=np.int32))
    with pytest.raises(ValueError, match="\\[0, 15\\]"):
        UInt4.pack(np.array([-1, 4], dtype=np.int32))
    with pytest.raises(ValueError, match="\\[-8, 7\\]"):
        Int4.pack(np.array([-9, 0], dtype=np.int32))
    with pytest.raises(ValueError, match="\\[-8, 7\\]"):
        Int4.pack(np.array([0, 8], dtype=np.int32))


def test_row_block_layout_isl_bijectivity_and_remapped_gemv() -> None:
    for order in ("rt_kb_ri_ki", "rt_kb_ki_ri"):
        lay = RowBlockLayout(tile_r=4, block_k=32, order=order)
        assert lay.isl_proved is True
        assert lay.fact.status == Status.DECIDED
        assert lay.fact.decided_by == "isl"

        @kernel
        def gemv(
            W: Arr[Fin[m], Fin[k], Real],  # noqa: F821
            x: Arr[Fin[k], Real],  # noqa: F821
            y: Arr[Fin[m], Real],  # noqa: F821
        ):
            for i in y.dom:
                y[i] = reduce_sum(W[i, j] * x[j] for j in W.dom[i])

        gemv_packed = lay.remap_kernel(gemv, "W")
        assert gemv_packed.isl_proved is True
        assert all(f.status != Status.REFUTED for f in gemv_packed.layout_obligations)
        assert all(f.status == Status.DECIDED for f in gemv_packed.layout_obligations)

        rng = np.random.default_rng(77)
        W = rng.standard_normal((16, 64))
        x = rng.standard_normal(64)
        W_packed = lay.pack(W)
        assert W_packed.shape == lay.packed_shape((16, 64))
        assert np.array_equal(lay.unpack(W_packed), W)

        y_orig = np.zeros(16)
        gemv(W, x, y_orig)
        y_py = np.zeros(16)
        gemv_packed(W_packed, x, y_py)
        y_c = np.zeros(16)
        LoopyExecutor().run(gemv_packed, W=W_packed, x=x, y=y_c)

        assert np.max(np.abs(y_py - y_orig)) < 1e-13
        assert np.max(np.abs(y_c - y_orig)) < 1e-13

    # TilePackLayout check
    tile_lay = TilePackLayout(tile_r=4, tile_c=8)
    assert tile_lay.isl_proved is True
    A = np.arange(16 * 24, dtype=np.float64).reshape(16, 24)
    assert np.array_equal(tile_lay.unpack(tile_lay.pack(A)), A)


def test_a_remapped_kernel_keeps_dependent_statements_in_one_loop() -> None:
    """Each statement had a loop of its own, which gave 4, 4, 4, 4."""

    @kernel
    def carried(
        a: Arr[Fin[n], Fin[m], Real],  # noqa: F821
        z: Arr[Fin[n + 1], Real],  # noqa: F821
        y: Arr[Fin[n], Real],  # noqa: F821
    ):
        for i in y.dom:
            y[i] = reduce_sum(a[i, j] for j in a.dom[i]) + z[i]
            z[i + 1] = 2 * y[i]

    layout = RowBlockLayout(tile_r=2, block_k=2)
    packed = layout.remap_kernel(carried, "a")
    a, z, y = layout.pack(np.ones((4, 4))), np.zeros(5), np.zeros(4)
    packed(a, z, y)
    np.testing.assert_array_equal(y, [4, 12, 28, 60])
    assert packed.layout_source.count("for i in") == 1


@pytest.mark.parametrize("etype", [Int4, UInt4])
def test_a_read_of_half_a_byte_leaves_one_statement(etype: type) -> None:
    """The choice between the halves cut the statement in two, and its loop."""

    @kernel
    def unpack(
        weights: Arr[Fin[rows], Fin[columns], np.int8],  # noqa: F821
        y: Arr[Fin[rows], Fin[columns], Real],  # noqa: F821
    ):
        for i, j in y.dom:
            y[i, j] = weights[i, j]

    layout = QuantBlockLayout(4, 32, element_type=etype)
    weights = np.arange(etype.min_val, etype.max_val + 1).repeat(8).reshape(4, 32)
    packed, y = layout.remap_kernel(unpack, "weights"), np.zeros((4, 32))
    packed(layout.pack(weights.astype(np.int8)), y)
    np.testing.assert_array_equal(y, weights)
    assert len(packed.term.stmts) == 1


def test_a_layout_with_two_values_in_a_byte_is_not_stored_into() -> None:
    @kernel
    def fill(
        weights: Arr[Fin[rows], Fin[columns], np.int8],  # noqa: F821
    ):
        for i in weights.dom:
            for j in weights.dom[i]:
                weights[i, j] = 1

    with pytest.raises(LayoutError, match="holds two values of weights in one byte"):
        QuantBlockLayout(4, 32).remap_kernel(fill, "weights")


@kernel
def _plus_one(
    x: Arr[Fin[n], Real],  # noqa: F821
    buf: Arr[Fin[n], Real],  # noqa: F821
):
    for i in buf.dom:
        buf[i] = x[i] + 1


@pytest.mark.parametrize("contract", [True, False])
def test_a_fused_kernel_keeps_dependent_statements_in_one_loop(contract: bool) -> None:
    @kernel
    def carried(
        buf: Arr[Fin[n], Real],  # noqa: F821
        z: Arr[Fin[n + 1], Real],  # noqa: F821
        y: Arr[Fin[n], Real],  # noqa: F821
    ):
        for i in y.dom:
            y[i] = buf[i] + z[i]
            z[i + 1] = 2 * y[i]

    fused = fuse_kernels(
        _plus_one, carried, buffer="buf", contract_intermediate=contract
    )
    z, y = np.zeros(5), np.zeros(4)
    fused.kernel(x=np.zeros(4), z=z, y=y)
    np.testing.assert_array_equal(y, [1, 3, 7, 15])


def test_fusion_refuses_what_the_consumer_overwrote_first() -> None:
    """The producer was written out behind the statement that cleared its input."""

    @kernel
    def clear_then_read(
        buf: Arr[Fin[n], Real],  # noqa: F821
        x: Arr[Fin[n], Real],  # noqa: F821
        y: Arr[Fin[n], Real],  # noqa: F821
    ):
        for i in x.dom:
            x[i] = 0 * y[i]
        for i in y.dom:
            y[i] = buf[i]

    with pytest.raises(FusionError, match=r"reads x\[0\], overwritten by") as refused:
        fuse_kernels(_plus_one, clear_then_read, buffer="buf")
    assert "contract_intermediate=False" in str(refused.value)
    kept = fuse_kernels(
        _plus_one, clear_then_read, buffer="buf", contract_intermediate=False
    )
    x, y = np.arange(3.0), np.zeros(3)
    kept.kernel(x=x, y=y)
    np.testing.assert_array_equal(y, [1, 2, 3])


def test_fusion_refuses_a_value_that_may_not_be_stored() -> None:
    @kernel
    def large_only(
        x: Arr[Fin[n], Real],  # noqa: F821
        buf: Arr[Fin[n], Real],  # noqa: F821
    ):
        for i in buf.dom:
            if x[i] > 2:
                buf[i] = x[i]

    @kernel
    def copy(
        buf: Arr[Fin[n], Real],  # noqa: F821
        y: Arr[Fin[n], Real],  # noqa: F821
    ):
        for i in y.dom:
            y[i] = buf[i]

    @kernel
    def where_large(
        buf: Arr[Fin[n], Real],  # noqa: F821
        y: Arr[Fin[n], Real],  # noqa: F821
    ):
        for i in y.dom:
            if buf[i] > 2:
                y[i] = 1

    with pytest.raises(FusionError, match="stores buf only where"):
        fuse_kernels(large_only, copy, buffer="buf")
    with pytest.raises(FusionError, match="reads buf in the condition"):
        fuse_kernels(_plus_one, where_large, buffer="buf")


def test_layout_transform_rejects_non_bijective_maps() -> None:
    # Non-injective (colliding) layout
    with pytest.raises(IllegalCast, match="not injective"):
        LayoutTransform(
            "colliding",
            "[m_t, k_b] -> { [r, k] -> [floor(r / 4), floor(k / 32)] : "
            "m_t >= 0 and k_b >= 0 and 0 <= r < 4 * m_t and 0 <= k < 32 * k_b }",
            "[m_t, k_b] -> { [rt, kb] : m_t >= 0 and k_b >= 0 and "
            "0 <= rt < m_t and 0 <= kb < k_b }",
        )

    # Non-surjective layout (leaves holes in packed buffer)
    with pytest.raises(IllegalCast, match="not surjective"):
        LayoutTransform(
            "sparse_holes",
            "[n] -> { [i] -> [2 * i] : n >= 0 and 0 <= i < n }",
            "[n] -> { [p] : n >= 0 and 0 <= p < 2 * n }",
        )


def test_quant_block_layout_end_to_end_int4_and_uint4() -> None:
    @kernel
    def qgemv(
        W: Arr[Fin[m], Fin[k], np.int8],  # noqa: F821
        x: Arr[Fin[k], Real],  # noqa: F821
        y: Arr[Fin[m], Real],  # noqa: F821
    ):
        for i in y.dom:
            y[i] = reduce_sum(W[i, j] * x[j] for j in W.dom[i])

    rng = np.random.default_rng(88)
    for etype, mode in [(Int4, "split_half"), (UInt4, "nibble")]:
        qlay = QuantBlockLayout(
            tile_r=4, block_k=32, element_type=etype, pack_mode=mode
        )
        assert qlay.isl_proved is True
        k_packed = qlay.remap_kernel(qgemv, "W")
        assert all(f.status != Status.REFUTED for f in k_packed.layout_obligations)

        W_raw = rng.integers(
            etype.min_val, etype.max_val + 1, size=(12, 64), dtype=np.int8
        )
        x = rng.standard_normal(64)
        W_packed = qlay.pack(W_raw)
        assert W_packed.shape == (3, 2, 4, 16)
        assert W_packed.dtype == np.uint8
        assert np.array_equal(qlay.unpack(W_packed), W_raw)

        y_py = np.zeros(12)
        k_packed(W_packed, x, y_py)
        y_c = np.zeros(12)
        LoopyExecutor().run(k_packed, W=W_packed, x=x, y=y_c)
        ref = W_raw.astype(np.float64) @ x
        assert np.max(np.abs(y_py - ref)) < 1e-12
        assert np.max(np.abs(y_c - ref)) < 1e-12
