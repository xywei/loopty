# ruff: noqa: F821
"""Tests for Schedule.batch, split_complex, fold_symmetric, and native drivers."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
from lanky.ledger import Status

from loopty import (
    Arr,
    Complex,
    Fin,
    Schedule,
    decided_facts,
    dims,
    emit_code,
    kernel,
    reduce_sum,
)
from loopty.pipeline import (
    BufferSpec,
    CompiledCPipeline,
    CudaPipelineDriver,
    IndexView,
    ReshapeView,
    SubView,
)
from loopty.pipeline.arena import LoopStage, Pipeline, Stage
from loopty.schedule import IllegalCast
from loopty.schedule.algebraic import join_complex_outputs, split_complex_args

M, N, K, D = dims("M N K D")
M0, M1, N0, N1 = dims("M0 M1 N0 N1")


def _get_opencl_queue():
    """Return a PyOpenCL CommandQueue (preferring PoCL/CPU) or None if unavailable."""
    try:
        import pyopencl as cl
    except ImportError:
        return None
    try:
        platforms = cl.get_platforms()
    except Exception:  # noqa: BLE001
        return None
    if not platforms:
        return None
    dev = None
    for plat in platforms:
        if "Portable" in plat.name or "CPU" in plat.name:
            devs = plat.get_devices()
            if devs:
                dev = devs[0]
                break
    if dev is None:
        for plat in platforms:
            devs = plat.get_devices()
            if devs:
                dev = devs[0]
                break
    if dev is None:
        return None
    ctx = cl.Context([dev])
    return cl.CommandQueue(ctx)


def _assert_zero_refuted(sched_or_term) -> None:
    if hasattr(sched_or_term, "facts"):
        facts = sched_or_term.facts()
        refuted = [f for f in facts if f.status == Status.REFUTED]
        assert not refuted, refuted
        term = sched_or_term.term
    else:
        term = sched_or_term
    checked = decided_facts(term)
    refuted_isl = [f for f in checked if f.status == Status.REFUTED]
    assert not refuted_isl, refuted_isl


def _make_centrosymmetric(rng: np.random.Generator, m: int, n: int) -> np.ndarray:
    b = rng.standard_normal((m, n))
    return 0.5 * (b + b[::-1, ::-1])


def _make_anticentrosymmetric(rng: np.random.Generator, m: int, n: int) -> np.ndarray:
    b = rng.standard_normal((m, n))
    return 0.5 * (b - b[::-1, ::-1])


# ---------------------------------------------------------------------------
# Reusable test @kernels
# ---------------------------------------------------------------------------


@kernel
def matvec_f64(
    A: Arr[Fin[M], Fin[N], np.float64],
    x: Arr[Fin[N], np.float64],
    y: Arr[Fin[M], np.float64],
):
    for i in y.dom:
        y[i] = reduce_sum(A[i, j] * x[j] for j in A.dom[i])


@kernel
def matvec_f32(
    A: Arr[Fin[M], Fin[N], np.float32],
    x: Arr[Fin[N], np.float32],
    y: Arr[Fin[M], np.float32],
):
    for i in y.dom:
        y[i] = reduce_sum(A[i, j] * x[j] for j in A.dom[i])


@kernel
def matvec_with_local_f64(
    A: Arr[Fin[M], Fin[N], np.float64],
    x: Arr[Fin[N], np.float64],
    y: Arr[Fin[M], np.float64],
):
    tmp: Arr[Fin[M], np.float64]
    for i in tmp.dom:
        tmp[i] = reduce_sum(A[i, j] * x[j] for j in A.dom[i])
    for i in y.dom:
        y[i] = tmp[i] * 2.0


@kernel
def cmatvec_c128(
    A: Arr[Fin[M], Fin[N], np.complex128],
    x: Arr[Fin[N], np.complex128],
    y: Arr[Fin[M], np.complex128],
):
    for i in y.dom:
        y[i] = reduce_sum(A[i, j] * x[j] for j in A.dom[i])


@kernel
def cmatvec_sym_complex(
    A: Arr[Fin[M], Fin[N], Complex],
    x: Arr[Fin[N], Complex],
    y: Arr[Fin[M], Complex],
):
    for i in y.dom:
        y[i] = reduce_sum(A[i, j] * x[j] for j in A.dom[i])


@kernel
def complex_ops_c64(
    a: Arr[Fin[N], np.complex64],
    b: Arr[Fin[N], np.complex64],
    alpha: np.complex64,
    out: Arr[Fin[N], np.complex64],
):
    for i in out.dom:
        out[i] = alpha * a[i] * b[i] + a[i] - b[i]


@kernel
def contract2d_f64(
    A0: Arr[Fin[M0], Fin[N0], np.float64],
    A1: Arr[Fin[M1], Fin[N1], np.float64],
    x: Arr[Fin[N0], Fin[N1], np.float64],
    y: Arr[Fin[M0], Fin[M1], np.float64],
):
    for k0, k1 in y.dom:
        y[k0, k1] = reduce_sum(
            A0[k0, j0] * A1[k1, j1] * x[j0, j1]
            for j0 in A0.dom[k0]
            for j1 in A1.dom[k1]
        )


@kernel
def contract3d_fixed_f64(
    A0: Arr[Fin[4], Fin[6], np.float64],
    A1: Arr[Fin[6], Fin[4], np.float64],
    A2: Arr[Fin[4], Fin[4], np.float64],
    x: Arr[Fin[6], Fin[4], Fin[4], np.float64],
    y: Arr[Fin[4], Fin[6], Fin[4], np.float64],
):
    for k0, k1, k2 in y.dom:
        y[k0, k1, k2] = reduce_sum(
            A0[k0, j0] * A1[k1, j1] * A2[k2, j2] * x[j0, j1, j2]
            for j0 in A0.dom[k0]
            for j1 in A1.dom[k1]
            for j2 in A2.dom[k2]
        )


@kernel
def add_one_f32(x: Arr[Fin[N], np.float32], y: Arr[Fin[N], np.float32]):
    for i in y.dom:
        y[i] = x[i] + np.float32(1.0)


@kernel
def mul_two_f32(x: Arr[Fin[N], np.float32], y: Arr[Fin[N], np.float32]):
    for i in y.dom:
        y[i] = x[i] * np.float32(2.0)


@kernel
def row_add_bias_f32(
    x: Arr[Fin[M], Fin[N], np.float32],
    b: Arr[Fin[N], np.float32],
    y: Arr[Fin[M], Fin[N], np.float32],
):
    for i, j in y.dom:
        y[i, j] = x[i, j] + b[j]


@kernel
def gather_scale_f32(
    src: Arr[Fin[N], np.float32],
    idx: Arr[Fin[M], Fin[N]],
    out: Arr[Fin[M], np.float32],
):
    for i in out.dom:
        out[i] = src[idx[i]] * np.float32(3.0)


# ---------------------------------------------------------------------------
# 0. Strict zero-heavy-import lazy boundary
# ---------------------------------------------------------------------------


def test_new_modules_preserve_lazy_import_boundary() -> None:
    from pathlib import Path

    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    probe = f"""import sys
sys.path.insert(0, {src_dir!r})
import loopty.schedule.batch_lift
import loopty.schedule.algebraic
import loopty.pipeline.native_drivers
heavy = ('loopy', 'islpy', 'numpy', 'pyopencl', 'lanky')
loaded = [m for m in heavy if m in sys.modules]
assert not loaded, f"unexpected eager imports: {{loaded}}"
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


# ---------------------------------------------------------------------------
# 1. Schedule.batch & Kernel.batch
# ---------------------------------------------------------------------------


def test_batch_matvec_to_register_tiled_gemm_fp64_trailing() -> None:
    """MATVEC -> register-tiled GEMM with zero duplicated @kernel code."""
    s_batch = Schedule(matvec_f64, target="c").batch("rhs", K, layout="trailing")
    assert s_batch._batch_meta.shared_arrays == frozenset({"A"})
    assert s_batch._batch_meta.batched_arrays == frozenset({"x", "y"})

    # Compose with .tile(), .split(), and .vectorize() on the lifted schedule!
    s_tiled = s_batch.tile(matvec_f64.i, s_batch.loops.rhs, 4, 4).vectorize(
        s_batch.loops.rhs.inner
    )
    _assert_zero_refuted(s_tiled)
    assert any(
        f.kind == "batch-lift" and f.status == Status.DECIDED for f in s_tiled.facts()
    )

    rng = np.random.default_rng(42)
    A = rng.standard_normal((16, 12))
    X = rng.standard_normal((12, 8))
    Y_batched = np.zeros((16, 8))
    s_tiled.compiled()(A=A, x=X, y=Y_batched)

    # Exact parity against looping over K single-RHS calls
    Y_ref = np.zeros((16, 8))
    single_comp = Schedule(matvec_f64, target="c").compiled()
    for rhs in range(8):
        yr = np.zeros(16)
        single_comp(A=A, x=np.ascontiguousarray(X[:, rhs]), y=yr)
        Y_ref[:, rhs] = yr

    max_err = float(np.max(np.abs(Y_batched - Y_ref)))
    assert max_err < 1e-13, f"FP64 batched MATVEC parity failed: {max_err}"


def test_batch_matvec_fp32_leading_and_kernel_batch_native() -> None:
    """Kernel.batch with layout='leading' runs natively and compiles with parity."""
    batched_k = matvec_f32.batch("rhs", K, layout="leading")
    assert batched_k.shared_arrays == frozenset({"A"})
    _assert_zero_refuted(batched_k.term)

    sched = Schedule(batched_k, target="c").split(batched_k.rhs, 4)
    _assert_zero_refuted(sched)

    rng = np.random.default_rng(7)
    A = rng.standard_normal((10, 14)).astype(np.float32)
    X = rng.standard_normal((8, 14)).astype(np.float32)
    Y_comp = np.zeros((8, 10), dtype=np.float32)
    Y_native = np.zeros((8, 10), dtype=np.float32)

    sched.compiled()(A=A, x=X, y=Y_comp)
    batched_k(A=A, x=X, y=Y_native)

    Y_ref = np.stack([A @ X[k] for k in range(8)], axis=0)
    assert float(np.max(np.abs(Y_comp - Y_ref))) < 1e-5
    assert float(np.max(np.abs(Y_native - Y_ref))) < 1e-5


def test_batch_opencl_mapping_and_body_local_temporary() -> None:
    """Batching composes with .on_groups()/.on_items() and lifts local temporaries."""
    s_ocl = Schedule(matvec_f64, target="opencl").batch("rhs", K, layout="trailing")
    s_ocl = s_ocl.on_groups(matvec_f64.i).on_items(s_ocl.loops.rhs)
    _assert_zero_refuted(s_ocl)
    s_ocl.require_buildable()

    s_loc = Schedule(matvec_with_local_f64, target="c").batch("rhs", K)
    _assert_zero_refuted(s_loc)
    rng = np.random.default_rng(11)
    A = rng.standard_normal((8, 6))
    X = rng.standard_normal((6, 5))
    Y = np.zeros((8, 5))
    s_loc.compiled()(A=A, x=X, y=Y)
    assert float(np.max(np.abs(Y - 2.0 * (A @ X)))) < 1e-13


def test_batch_2d_contraction_and_refusals() -> None:
    """Separable 2D contraction auto-shares both matrices; sharing output is refused."""
    s_c2 = Schedule(contract2d_f64, target="c").batch("rhs", K, layout="trailing")
    assert s_c2._batch_meta.shared_arrays == frozenset({"A0", "A1"})
    assert s_c2._batch_meta.batched_arrays == frozenset({"x", "y"})
    _assert_zero_refuted(s_c2)

    rng = np.random.default_rng(13)
    A0 = rng.standard_normal((4, 5))
    A1 = rng.standard_normal((3, 6))
    X = rng.standard_normal((5, 6, 4))
    Y = np.zeros((4, 3, 4))
    s_c2.compiled()(A0=A0, A1=A1, x=X, y=Y)
    Y_ref = np.einsum("ia,jb,abk->ijk", A0, A1, X)
    assert float(np.max(np.abs(Y - Y_ref))) < 1e-13

    with pytest.raises(IllegalCast, match="written"):
        Schedule(matvec_f64, target="c").batch("rhs", K, shared_arrays=("A", "y"))

    with pytest.raises(IllegalCast, match="before loop transforms"):
        Schedule(matvec_f64, target="c").split(matvec_f64.i, 4).batch("rhs", K)


# ---------------------------------------------------------------------------
# 2. Schedule.split_complex()
# ---------------------------------------------------------------------------


def test_split_complex_c128_and_symbolic_complex_parity() -> None:
    """split_complex lowers np.complex128 and Complex into pure real SoA SIMD code."""
    rng = np.random.default_rng(21)
    A = rng.standard_normal((12, 10)) + 1j * rng.standard_normal((12, 10))
    x = rng.standard_normal(10) + 1j * rng.standard_normal(10)
    ref = A @ x

    for knl in (cmatvec_c128, cmatvec_sym_complex):
        s_sc = Schedule(knl, target="c").split_complex()
        _assert_zero_refuted(s_sc)
        assert any(
            f.kind == "split-complex" and f.status == Status.TESTED
            for f in s_sc.facts()
        )
        # Composes with .split() + .vectorize() on the real-split schedule!
        s_vec = s_sc.split(knl.i, 4).vectorize(knl.i.inner)
        _assert_zero_refuted(s_vec)
        code = emit_code(s_vec)
        assert "#include <complex.h>" not in code
        assert "double complex" not in code
        assert "float complex" not in code

        y = np.zeros(12, dtype=np.complex128)
        kw = split_complex_args({"A": A, "x": x, "y": y}, s_sc._split_complex_meta)
        s_vec.compiled()(**kw)
        y_out = join_complex_outputs(kw, s_sc._split_complex_meta)["y"]
        assert float(np.max(np.abs(y_out - ref))) < 1e-13


def test_split_complex_c64_arithmetic_and_real_refusal() -> None:
    """np.complex64 complex scalar+array arithmetic matches NumPy to FP32 tolerance."""
    s_sc = Schedule(complex_ops_c64, target="c").split_complex()
    _assert_zero_refuted(s_sc)

    rng = np.random.default_rng(22)
    a = (rng.standard_normal(32) + 1j * rng.standard_normal(32)).astype(np.complex64)
    b = (rng.standard_normal(32) + 1j * rng.standard_normal(32)).astype(np.complex64)
    alpha = np.complex64(0.75 - 1.25j)
    out = np.zeros(32, dtype=np.complex64)
    kw = split_complex_args(
        {"a": a, "b": b, "alpha": alpha, "out": out}, s_sc._split_complex_meta
    )
    s_sc.compiled()(**kw)
    res = join_complex_outputs(kw, s_sc._split_complex_meta)["out"]
    ref = (alpha * a * b + a - b).astype(np.complex64)
    assert float(np.max(np.abs(res - ref))) < 1e-5

    with pytest.raises(IllegalCast, match="no complex"):
        Schedule(matvec_f64, target="c").split_complex()


# ---------------------------------------------------------------------------
# 3. Schedule.fold_symmetric()
# ---------------------------------------------------------------------------


def test_fold_symmetric_1d_even_odd_and_parities() -> None:
    """1D centrosymmetric, anticentrosymmetric, even, odd, and alternating folding."""
    rng = np.random.default_rng(31)

    # Centrosymmetric (even_odd) across all 4 even/odd (M, N) parities
    m0 = _make_centrosymmetric(rng, 8, 10)
    s_fold = Schedule(matvec_f64, target="c").fold_symmetric(
        matvec_f64.j, parity="even_odd", matrix=m0
    )
    _assert_zero_refuted(s_fold)
    assert s_fold._symmetric_fold_meta.theoretical_flop_reduction == 2.0
    known = {f.kind: f.status for f in s_fold.facts()}
    assert known["fold-symmetric-cells"] is Status.DECIDED
    assert known["fold-symmetric"] is Status.TESTED
    comp = s_fold.compiled()
    for mm, nn in [(8, 10), (7, 9), (8, 9), (7, 10)]:
        mc = _make_centrosymmetric(rng, mm, nn)
        xv = rng.standard_normal(nn)
        yv = np.zeros(mm)
        comp(A=mc, x=xv, y=yv)
        assert float(np.max(np.abs(yv - mc @ xv))) < 1e-13

    # Anticentrosymmetric (spectral differentiation matrix: D[::-1, ::-1] == -D)
    d_anti = _make_anticentrosymmetric(rng, 8, 8)
    s_anti = Schedule(matvec_f64, target="c").fold_symmetric(
        matvec_f64.j, parity="anti_even_odd", matrix=d_anti
    )
    _assert_zero_refuted(s_anti)
    xv = rng.standard_normal(8)
    yv = np.zeros(8)
    s_anti.compiled()(A=d_anti, x=xv, y=yv)
    assert float(np.max(np.abs(yv - d_anti @ xv))) < 1e-13

    # Pure even, pure odd, and alternating column parities
    base = rng.standard_normal((7, 9))
    m_even = 0.5 * (base + base[:, ::-1])
    m_odd = 0.5 * (base - base[:, ::-1])
    signs = ((-1.0) ** np.arange(7))[:, None]
    m_alt = 0.5 * (base + signs * base[:, ::-1])
    for parity, mat in (("even", m_even), ("odd", m_odd), ("alternating", m_alt)):
        s_p = Schedule(matvec_f64, target="c").fold_symmetric(
            matvec_f64.j, parity=parity, matrix=mat
        )
        _assert_zero_refuted(s_p)
        xv9 = rng.standard_normal(9)
        yv7 = np.zeros(7)
        s_p.compiled()(A=mat, x=xv9, y=yv7)
        assert float(np.max(np.abs(yv7 - mat @ xv9))) < 1e-13


def test_fold_symmetric_2d_4x_and_3d_8x_and_refusals() -> None:
    """Chained fold_symmetric achieves 4x in 2D and 8x in 3D, refusing asymmetry."""
    rng = np.random.default_rng(32)

    # 2D: 4x FLOP reduction
    c0 = _make_centrosymmetric(rng, 6, 8)
    c1 = _make_centrosymmetric(rng, 8, 6)
    s_2d = (
        Schedule(contract2d_f64, target="c")
        .fold_symmetric("j0", matrix=c0)
        .fold_symmetric("j1", matrix=c1)
    )
    _assert_zero_refuted(s_2d)
    assert s_2d._symmetric_fold_meta.theoretical_flop_reduction == 4.0
    x2 = rng.standard_normal((8, 6))
    y2 = np.zeros((6, 8))
    s_2d.compiled()(A0=c0, A1=c1, x=x2, y=y2)
    ref2 = np.einsum("ij,kl,jl->ik", c0, c1, x2)
    assert float(np.max(np.abs(y2 - ref2))) < 1e-13

    # 3D: 8x FLOP reduction
    d0 = _make_centrosymmetric(rng, 4, 6)
    d1 = _make_centrosymmetric(rng, 6, 4)
    d2 = _make_centrosymmetric(rng, 4, 4)
    s_3d = (
        Schedule(contract3d_fixed_f64, target="c")
        .fold_symmetric("j0", matrix=d0)
        .fold_symmetric("j1", matrix=d1)
        .fold_symmetric("j2", matrix=d2)
    )
    _assert_zero_refuted(s_3d)
    assert s_3d._symmetric_fold_meta.theoretical_flop_reduction == 8.0
    x3 = rng.standard_normal((6, 4, 4))
    y3 = np.zeros((4, 6, 4))
    s_3d.compiled()(A0=d0, A1=d1, A2=d2, x=x3, y=y3)
    ref3 = np.einsum("ia,jb,kc,abc->ijk", d0, d1, d2, x3)
    assert float(np.max(np.abs(y3 - ref3))) < 1e-13

    # Non-symmetric matrix MUST be refused at schedule time AND runtime!
    bad = rng.standard_normal((8, 10))
    with pytest.raises(IllegalCast, match="not 'even_odd'-symmetric"):
        Schedule(matvec_f64, target="c").fold_symmetric(matvec_f64.j, matrix=bad)

    s_rt = Schedule(matvec_f64, target="c").fold_symmetric(matvec_f64.j)
    with pytest.raises(IllegalCast, match="not 'even_odd'-symmetric"):
        s_rt.compiled()(A=bad, x=rng.standard_normal(10), y=np.zeros(8))


# ---------------------------------------------------------------------------
# 4. Pipeline.compile_c(), Pipeline.compile_opencl(), and emit_cuda_driver()
# ---------------------------------------------------------------------------


def _make_chain_pipeline(n: int = 64) -> Pipeline:
    return Pipeline(
        "chain4_parity",
        [
            Stage(add_one_f32, args={"x": "x", "y": "t1"}, name="s0"),
            Stage(mul_two_f32, args={"x": "t1", "y": "t2"}, name="s1"),
            Stage(add_one_f32, args={"x": "t2", "y": "t3"}, name="s2"),
            Stage(mul_two_f32, args={"x": "t3", "y": "out"}, name="s3"),
        ],
        inputs={"x": BufferSpec("x", shape=("N",), dtype=np.float32)},
        outputs={"out": BufferSpec("out", shape=("N",), dtype=np.float32)},
        size_hints={"N": n},
    )


def _make_loop_view_pipeline(n_layers: int = 3, m: int = 4, n: int = 8) -> Pipeline:
    return Pipeline(
        "loop_views_parity",
        [
            Stage(
                add_one_f32,
                args={
                    "x": ReshapeView("x", (m * n,)),
                    "y": ReshapeView("cur", (m * n,)),
                },
                name="init_add",
            ),
            LoopStage(
                "layer",
                "L",
                [
                    Stage(
                        row_add_bias_f32,
                        args={
                            "x": "cur",
                            "b": IndexView("biases", "layer"),
                            "y": "tmp",
                        },
                        name="add_bias",
                    ),
                    Stage(
                        mul_two_f32,
                        args={
                            "x": SubView("tmp", 0, (m * n,)),
                            "y": SubView("cur", 0, (m * n,)),
                        },
                        name="scale_cur",
                    ),
                ],
                name="layers",
            ),
            Stage(
                add_one_f32,
                args={
                    "x": ReshapeView("cur", (m * n,)),
                    "y": ReshapeView("out", (m * n,)),
                },
                name="final_add",
            ),
        ],
        inputs={
            "x": BufferSpec("x", shape=(m, n), dtype=np.float32),
            "biases": BufferSpec("biases", shape=(n_layers, n), dtype=np.float32),
        },
        outputs={"out": BufferSpec("out", shape=(m, n), dtype=np.float32)},
        buffers={
            "cur": BufferSpec("cur", shape=(m, n), dtype=np.float32),
            "tmp": BufferSpec("tmp", shape=(m, n), dtype=np.float32),
        },
        size_hints={"L": n_layers, "M": m, "N": n},
    )


def test_pipeline_compile_c_arena_reuse_zero_alloc_and_views() -> None:
    """Pipeline.compile_c reuses colored arena with 1 allocation and full parity."""
    rng = np.random.default_rng(41)
    pipe = _make_chain_pipeline(64)
    pc = pipe.compile_c()
    assert isinstance(pc, CompiledCPipeline)
    assert pc.arena_bytes < pc.naive_scratch_bytes
    assert pc.arena_plan is not None and pc.arena_plan.verify_disjoint()
    assert pc.arena_alloc_count == 1

    x = rng.standard_normal(64).astype(np.float32)
    ref = (((x + 1.0) * 2.0 + 1.0) * 2.0).astype(np.float32)
    for _ in range(5):
        out = pc.run(x=x)["out"]
        assert float(np.max(np.abs(out - ref))) < 1e-6
    assert pc.arena_alloc_count == 1
    assert pc.invocation_count == 5

    # LoopStage + IndexView + ReshapeView + SubView parity
    lp_pipe = _make_loop_view_pipeline(n_layers=3, m=4, n=8)
    lpc = lp_pipe.compile_c()
    x2 = rng.standard_normal((4, 8)).astype(np.float32)
    biases = rng.standard_normal((3, 8)).astype(np.float32)
    out2 = lpc.run(x=x2, biases=biases)["out"]

    cur = x2 + np.float32(1.0)
    for li in range(3):
        cur = (cur + biases[li]) * np.float32(2.0)
    ref2 = cur + np.float32(1.0)
    assert float(np.max(np.abs(out2 - ref2))) < 1e-5
    assert lpc.arena_alloc_count == 1

    # fuse_stages + compile_c parity
    fused_pipe = pipe.fuse_stages("s0", "s1")
    fpc = fused_pipe.compile_c()
    assert float(np.max(np.abs(fpc.run(x=x)["out"] - ref))) < 1e-6


def test_pipeline_compile_opencl_arena_reuse_checking_once_and_views() -> None:
    """Pipeline.compile_opencl runs single-arena zero-alloc with checking_once."""
    q = _get_opencl_queue()
    if q is None:
        pytest.skip("PyOpenCL or OpenCL device unavailable in this environment")
    import pyopencl.array as cla

    rng = np.random.default_rng(42)
    pipe = _make_chain_pipeline(64)
    pcl = pipe.compile_opencl(q)
    assert pcl.arena_bytes < pcl.naive_scratch_bytes
    assert pcl.arena_plan is not None and pcl.arena_plan.verify_disjoint()
    assert pcl.arena_alloc_count == 1
    assert pcl.unique_stage_count == 2  # 4 stages deduplicated to 2 kernels

    x = rng.standard_normal(64).astype(np.float32)
    ref = (((x + 1.0) * 2.0 + 1.0) * 2.0).astype(np.float32)

    # Host-array calls reuse the single device arena across invocations
    for _ in range(4):
        out = pcl.run(x=x)["out"]
        assert float(np.max(np.abs(out - ref))) < 1e-6
    assert pcl.arena_alloc_count == 1

    # Device-resident zero-alloc execution
    x_d = cla.to_device(q, x)
    out_d = cla.zeros(q, (64,), np.float32)
    res_d = pcl.run(x=x_d, out=out_d)
    assert res_d["out"] is out_d
    assert float(np.max(np.abs(out_d.get() - ref))) < 1e-6
    assert pcl.arena_alloc_count == 1

    # LoopStage + IndexView + ReshapeView + SubView on OpenCL
    lp_pipe = _make_loop_view_pipeline(n_layers=3, m=4, n=8)
    lp_cl = lp_pipe.compile_opencl(q)
    x2 = rng.standard_normal((4, 8)).astype(np.float32)
    biases = rng.standard_normal((3, 8)).astype(np.float32)
    out2 = lp_cl.run(x=x2, biases=biases)["out"]
    cur = x2 + np.float32(1.0)
    for li in range(3):
        cur = (cur + biases[li]) * np.float32(2.0)
    ref2 = cur + np.float32(1.0)
    assert float(np.max(np.abs(out2 - ref2))) < 1e-5
    assert lp_cl.arena_alloc_count == 1

    # Automatic checking_once on static index array pipeline
    idx_pipe = Pipeline(
        "gather_chain",
        [
            Stage(
                gather_scale_f32,
                args={"src": "src", "idx": "idx", "out": "t1"},
                name="g0",
            ),
            Stage(add_one_f32, args={"x": "t1", "y": "out"}, name="a1"),
        ],
        inputs={
            "src": BufferSpec("src", shape=("N",), dtype=np.float32),
            "idx": BufferSpec("idx", shape=("M",), dtype=np.int64),
        },
        outputs={"out": BufferSpec("out", shape=("M",), dtype=np.float32)},
        size_hints={"N": 16, "M": 12},
    )
    idx_cl = idx_pipe.compile_opencl(q)
    assert "idx" in idx_cl.checking_once_params
    src = rng.standard_normal(16).astype(np.float32)
    idx = rng.integers(0, 16, size=12, dtype=np.int64)
    out_idx = idx_cl.run(src=src, idx=idx)["out"]
    assert float(np.max(np.abs(out_idx - (src[idx] * 3.0 + 1.0)))) < 1e-5


def test_pipeline_emit_cuda_driver_parity(tmp_path) -> None:
    """Pipeline.emit_cuda_driver emits a liveness-colored .cu driver."""
    pipe = _make_chain_pipeline(64)
    drv = pipe.emit_cuda_driver(arch="sm_80")
    assert isinstance(drv, CudaPipelineDriver)
    assert drv.arch == "sm_80"
    assert drv.arena_bytes is not None and drv.naive_scratch_bytes is not None
    assert drv.arena_bytes < drv.naive_scratch_bytes
    assert len(drv.stage_kernels) == 2  # 4 stages deduplicated to 2 __global__ kernels
    assert 'extern "C" void chain4_parity(' in drv.cuda_source
    assert "cudaStream_t stream" in drv.cuda_source
    assert "reinterpret_cast<float *>(arena +" in drv.cuda_source
    assert "<<<dim3(" in drv.cuda_source

    saved = drv.save(tmp_path)
    assert saved.is_file() and saved.suffix == ".cu"

    # LoopStage + IndexView CUDA driver emission
    lp_drv = _make_loop_view_pipeline(n_layers=3, m=4, n=8).compile_cuda(arch="sm_90a")
    assert "for (int64_t layer = 0; layer < L; ++layer)" in lp_drv.cuda_source
    assert "biases + (((layer) * 8))" in lp_drv.cuda_source
