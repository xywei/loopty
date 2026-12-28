"""Tests for Roofline v2 accuracy fixes, warp-tail waste, and whole-solver Amdahl."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

from loopty import (
    Arr,
    Const,
    DType,
    Fin,
    Schedule,
    emit_code,
    kernel,
    reduce_sum,
    scratch,
)
from loopty.perf.cost_model import DeviceProfile, analyze_schedule
from loopty.perf.roofline import (
    HARDWARE_PROFILES,
    SolverRooflineReport,
    SolverStage,
    analyze_roofline,
    analyze_solver_roofline,
    resolve_hardware_profile,
    suggest_optimizations,
)
from loopty.verify.contracts import (
    PerformanceContractError,
    assert_min_roofline_fraction,
    check_contracts,
    enforce_contracts,
)

F = DType("F", default=np.float64)


# {{{ Test kernels


@kernel
def _gemm_typed(
    A: Arr[Fin[M], Fin[K], F],  # noqa: F821
    B: Arr[Fin[K], Fin[N], F],  # noqa: F821
    C: Arr[Fin[M], Fin[N], F],  # noqa: F821
):
    for i in C.dom:
        for j in C.dom[i]:
            C[i, j] = reduce_sum(A[i, k] * B[k, j] for k in A.dom[i])


@kernel(non_polyhedral=True)
def _scratch_indirect_gather(
    src: Arr[Fin[n_boxes], Fin[n_q], np.float64],  # noqa: F821
    sbox_idx: Arr[Fin[n_pairs], np.int32],  # noqa: F821
    mat: Arr[Fin[n_q], Fin[n_q], np.float64],  # noqa: F821
    dst: Arr[Fin[n_pairs], Fin[n_q], np.float64],  # noqa: F821
):
    for p in sbox_idx.dom:
        for q in mat.dom:
            acc = scratch((1,), dtype=np.float64)
            acc[0] = 0.0
            for r in mat.dom[q]:
                acc[0] = acc[0] + mat[q, r] * src[sbox_idx[p], r]
            dst[p, q] = acc[0]


@kernel
def _scratch_select_reduction(
    a: Arr[Fin[n], Fin[k], np.float64],  # noqa: F821
    mask: Arr[Fin[n], Fin[k], np.int32],  # noqa: F821
    x: Arr[Fin[k], np.float64],  # noqa: F821
    y: Arr[Fin[n], np.float64],  # noqa: F821
):
    for i in y.dom:
        acc = scratch((1,), dtype=np.float64)
        acc[0] = 0.0
        for r in a.dom[i]:
            acc[0] = (acc[0] + a[i, r] * x[r]) if mask[i, r] != 0 else acc[0]
        y[i] = acc[0]


@kernel
def _scratch_no_large_reduction(
    src: Arr[Fin[n_boxes], Fin[n_q], np.float64],  # noqa: F821
    op: Arr[Fin[n_q], Fin[n_q], np.float64],  # noqa: F821
    out: Arr[Fin[n_boxes], Fin[n_q], np.float64],  # noqa: F821
):
    # Small reduction axis r (extent 8), large parallel output axis b (extent 16),
    # and medium output axis q (extent 32): split_k must NEVER target b or q!
    for b in out.dom:
        for q in out.dom[b]:
            acc = scratch((1,), dtype=np.float64)
            acc[0] = 0.0
            for r in op.dom[q]:
                acc[0] = acc[0] + op[q, r] * src[b, r]
            out[b, q] = acc[0]


@kernel(non_polyhedral=True)
def _small_table_lookup(
    src: Arr[Fin[n_boxes], Fin[n_q], np.float64],  # noqa: F821
    tiny_weights: Arr[Fin[n_q], np.float64],  # noqa: F821
    idx_table: Arr[Fin[n_boxes], np.int32],  # noqa: F821
    out: Arr[Fin[n_boxes], Fin[n_q], np.float64],  # noqa: F821
):
    for b in out.dom:
        for q in out.dom[b]:
            out[b, q] = src[idx_table[b], q] * tiny_weights[q]


@kernel
def _reg_unrolled_box_contraction(
    src: Arr[Fin[nb], Fin[4], Fin[k], np.float64],  # noqa: F821
    op: Arr[Fin[k], Fin[n], np.float64],  # noqa: F821
    out: Arr[Fin[nb], Fin[4], Fin[n], np.float64],  # noqa: F821
):
    for b in out.dom:
        for r in out.dom[b]:
            for j in out.dom[b, r]:
                out[b, r, j] = reduce_sum(
                    src[b, r, t] * op[t, j] for t in src.dom[b, r]
                )


@kernel
def _wg_sized_map(
    x: Arr[Fin[nb], Fin[WG], np.float64],  # noqa: F821
    y: Arr[Fin[nb], Fin[WG], np.float64],  # noqa: F821
    WG: Const[int] = 256,
):
    for b in y.dom:
        for j in y.dom[b]:
            y[b, j] = 2.0 * x[b, j] + 1.0


@kernel
def _small_level_kernel(
    x: Arr[Fin[N], np.float64],  # noqa: F821
    y: Arr[Fin[N], np.float64],  # noqa: F821
):
    for i in y.dom:
        y[i] = x[i] * 1.5 + 0.25


# }}}


# {{{ 1. Lazy export hygiene


def test_lazy_import_hygiene_for_solver_roofline() -> None:
    """New solver roofline exports must not eagerly import loopy/islpy/pyopencl."""
    probe = """import sys
import loopty
import loopty.perf.roofline
for name in ('SolverStage', 'SolverRooflineReport', 'analyze_solver_roofline'):
    assert name in loopty.perf.roofline.__all__, name
    getattr(loopty.perf.roofline, name)
bad = [m for m in ('loopy', 'islpy', 'pyopencl') if m in sys.modules]
assert not bad, bad
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


# }}}


# {{{ 2. Dtype- & target-aware pipe filtering + contracts


def test_opencl_fp64_and_fp32_never_recommend_fp16_mma_tile() -> None:
    shapes = {"M": 512, "N": 512, "K": 512}

    # OpenCL FP64 contraction -> stays on scalar_fp64, NEVER recommends FP16 mma_tile!
    spec_f64 = _gemm_typed.specialize(F=np.float64)
    sched_ocl_f64 = (
        Schedule(spec_f64, target="opencl")
        .on_groups(spec_f64.i)
        .split(spec_f64.j, 64)
        .on_items(spec_f64.j.inner)
    )
    rep_ocl_f64 = analyze_roofline(sched_ocl_f64, profile="hopper_gpu", shapes=shapes)
    assert rep_ocl_f64.isa_pipe_ceiling.emitted_pipe == "scalar_fp64"
    assert rep_ocl_f64.isa_pipe_ceiling.best_eligible_pipe == "scalar_fp64"
    assert rep_ocl_f64.isa_pipe_ceiling.pipe_gap_ratio == pytest.approx(1.0)
    assert rep_ocl_f64.isa_pipe_ceiling.warning is None

    opps_ocl_f64 = suggest_optimizations(
        sched_ocl_f64, profile="hopper_gpu", shapes=shapes
    )
    assert not any("mma_tile" in o.suggested_api for o in opps_ocl_f64)
    assert not any(o.kind == "contraction_pipe" for o in opps_ocl_f64)

    # OpenCL FP32 contraction -> stays on scalar_fp32, NEVER recommends FP16 mma_tile!
    spec_f32 = _gemm_typed.specialize(F=np.float32)
    sched_ocl_f32 = (
        Schedule(spec_f32, target="opencl")
        .on_groups(spec_f32.i)
        .split(spec_f32.j, 64)
        .on_items(spec_f32.j.inner)
    )
    rep_ocl_f32 = analyze_roofline(sched_ocl_f32, profile="hopper_gpu", shapes=shapes)
    assert rep_ocl_f32.isa_pipe_ceiling.emitted_pipe == "scalar_fp32"
    assert rep_ocl_f32.isa_pipe_ceiling.best_eligible_pipe == "scalar_fp32"
    assert rep_ocl_f32.isa_pipe_ceiling.pipe_gap_ratio == pytest.approx(1.0)

    opps_ocl_f32 = suggest_optimizations(
        sched_ocl_f32, profile="hopper_gpu", shapes=shapes
    )
    assert not any("mma_tile" in o.suggested_api for o in opps_ocl_f32)
    assert not any(o.kind == "contraction_pipe" for o in opps_ocl_f32)

    # Explicit opt-in with allow_mixed_precision=True exposes FP16 Tensor Core gap
    opps_opt_in = suggest_optimizations(
        sched_ocl_f32,
        profile="hopper_gpu",
        shapes=shapes,
        allow_mixed_precision=True,
    )
    assert any(
        o.kind == "contraction_pipe" and "mma_tile" in o.suggested_api
        for o in opps_opt_in
    )


def test_cuda_fp64_recommends_dmma_and_cuda_fp16_recommends_wmma() -> None:
    shapes = {"M": 512, "N": 512, "K": 512}

    # CUDA FP64 GEMM -> recommends FP64 DMMA (8x8x4, ~2x), NOT FP16 WMMA (29.1x)!
    spec_f64 = _gemm_typed.specialize(F=np.float64)
    sched_cuda_f64 = (
        Schedule(spec_f64, target="cuda:sm_90a")
        .on_groups(spec_f64.i)
        .split(spec_f64.j, 64)
        .on_items(spec_f64.j.inner)
    )
    rep_cuda_f64 = analyze_roofline(
        sched_cuda_f64, profile="hopper_gpu", shapes=shapes
    )
    assert rep_cuda_f64.isa_pipe_ceiling.emitted_pipe == "scalar_fp64"
    assert rep_cuda_f64.isa_pipe_ceiling.best_eligible_pipe == "tensor_fp64"
    assert 1.5 <= rep_cuda_f64.isa_pipe_ceiling.pipe_gap_ratio <= 2.5

    opps_cuda_f64 = suggest_optimizations(
        sched_cuda_f64, profile="hopper_gpu", shapes=shapes
    )
    pipe_f64 = [o for o in opps_cuda_f64 if o.kind == "contraction_pipe"]
    assert len(pipe_f64) == 1
    assert "dtype=np.float64" in pipe_f64[0].suggested_api
    assert "m=8, n=8, k=4" in pipe_f64[0].suggested_api
    assert pipe_f64[0].estimated_speedup <= 2.5

    # CUDA FP16 GEMM -> recommends FP16 WMMA (16x16x16, ~14.8x)
    spec_f16 = _gemm_typed.specialize(F=np.float16)
    sched_cuda_f16 = (
        Schedule(spec_f16, target="cuda:sm_90a")
        .on_groups(spec_f16.i)
        .split(spec_f16.j, 64)
        .on_items(spec_f16.j.inner)
    )
    rep_cuda_f16 = analyze_roofline(
        sched_cuda_f16, profile="hopper_gpu", shapes=shapes
    )
    assert rep_cuda_f16.isa_pipe_ceiling.best_eligible_pipe == "tensor_fp16"
    assert rep_cuda_f16.isa_pipe_ceiling.pipe_gap_ratio >= 10.0

    opps_cuda_f16 = suggest_optimizations(
        sched_cuda_f16, profile="hopper_gpu", shapes=shapes
    )
    # The step refuses it: a tile adds in float32, and C is float16
    assert not any("mma_tile" in o.suggested_api for o in opps_cuda_f16)


@kernel
def _half(
    A: Arr[Fin[M], Fin[K], np.float16],  # noqa: F821
    B: Arr[Fin[K], Fin[N], np.float16],  # noqa: F821
    C: Arr[Fin[M], Fin[N], np.float32],  # noqa: F821
):
    for i, j in C.dom:
        C[i, j] = reduce_sum(A[i, k] * B[k, j] for k in A.dom[i])


@kernel
def _half_transposed(
    A: Arr[Fin[M], Fin[K], np.float16],  # noqa: F821
    B: Arr[Fin[N], Fin[K], np.float16],  # noqa: F821
    C: Arr[Fin[M], Fin[N], np.float32],  # noqa: F821
):
    for i, j in C.dom:
        C[i, j] = reduce_sum(A[i, k] * B[j, k] for k in A.dom[i])


@kernel
def _half_and_more(
    A: Arr[Fin[M], Fin[K], np.float16],  # noqa: F821
    B: Arr[Fin[K], Fin[N], np.float16],  # noqa: F821
    C: Arr[Fin[M], Fin[N], np.float32],  # noqa: F821
    D: Arr[Fin[M], np.float32],  # noqa: F821
):
    for i, j in C.dom:
        C[i, j] = reduce_sum(A[i, k] * B[k, j] for k in A.dom[i])
    for i in D.dom:
        D[i] = 1.0


def _tile_advice(given, **shapes) -> list[str]:
    opps = suggest_optimizations(given, profile="hopper_gpu", shapes=shapes)
    return [o.suggested_api for o in opps if "mma_tile" in o.suggested_api]


@pytest.mark.parametrize("knl", [_half, _half_transposed], ids=lambda k: k.__name__)
def test_the_advice_of_mma_tile_can_be_run(knl) -> None:
    sizes = {"M": 512, "N": 512, "K": 512}
    fresh = Schedule(knl, target="cuda:sm_90a")
    (advice,) = _tile_advice(fresh, **sizes)
    assert advice.startswith("sched.assume(")
    names = {"sched": fresh, "kernel": knl, "np": np, "Schedule": Schedule}
    assert "wmma" in emit_code(eval(advice, names))
    # the tiles replace what another step made, so the advice starts again
    split = fresh.split(knl.C.i, 32)
    (advice,) = _tile_advice(split, **sizes)
    assert advice.startswith("Schedule(kernel, target='cuda:sm_90a').assume(")
    assert "wmma" in emit_code(eval(advice, names | {"sched": split}))


def test_mma_tile_is_not_advised_where_it_refuses_the_kernel() -> None:
    more = Schedule(_half_and_more, target="cuda:sm_90a")
    assert not _tile_advice(more, M=512, N=512, K=512)
    # a tile of 16 does not divide 500
    assert not _tile_advice(Schedule(_half, target="cuda:sm_90a"), M=500, N=512, K=512)


def test_assert_min_roofline_fraction_uses_dtype_target_eligible_pipe() -> None:
    """OpenCL FP32 best_pipe must compare against FP32 FMA, not FP16 Tensor Core."""
    spec_f32 = _gemm_typed.specialize(F=np.float32)
    sched_tiled = (
        Schedule(spec_f32, target="opencl")
        .split(spec_f32.i, 32)
        .split(spec_f32.j, 32)
        .on_groups(spec_f32.i.outer, axis=0)
        .on_groups(spec_f32.j.outer, axis=1)
        .on_items(spec_f32.j.inner, axis=0)
        .unroll(spec_f32.i.inner)
    )
    shapes = {"M": 1024, "N": 1024, "K": 1024}

    rep_native = analyze_roofline(sched_tiled, profile="hopper_gpu", shapes=shapes)
    assert rep_native.isa_pipe_ceiling.best_eligible_pipe == "scalar_fp32"
    assert rep_native.roofline_fraction == pytest.approx(
        rep_native.scheduled_ceiling.emitted_roofline_fraction
    )

    # Against native FP32 pipe, tiled OpenCL GEMM achieves much higher roofline
    # than against cross-precision FP16 Tensor Cores!
    rep_mp = analyze_roofline(
        sched_tiled,
        profile="hopper_gpu",
        shapes=shapes,
        allow_mixed_precision=True,
    )
    assert rep_mp.isa_pipe_ceiling.best_eligible_pipe == "tensor_fp16"
    assert rep_native.roofline_fraction > rep_mp.roofline_fraction * 5.0

    # Contract check with default against="best_pipe" uses native FP32 pipe
    chk_native = check_contracts(
        sched_tiled,
        [
            assert_min_roofline_fraction(
                rep_mp.roofline_fraction * 2.0,
                profile="hopper_gpu",
                shapes=shapes,
                against="best_pipe",
            )
        ],
    )
    assert chk_native.passed

    # Explicit allow_mixed_precision=True fails the same threshold vs FP16 TC
    with pytest.raises(PerformanceContractError, match="tensor_fp16"):
        enforce_contracts(
            sched_tiled,
            [
                assert_min_roofline_fraction(
                    rep_mp.roofline_fraction * 2.0,
                    profile="hopper_gpu",
                    shapes=shapes,
                    against="best_pipe",
                    allow_mixed_precision=True,
                )
            ],
        )


def test_split_k_strictly_reduction_axes_never_parallel_outputs() -> None:
    """Split-K must never recommend splitting parallel output axes enclosing scratch."""
    # Grid has only 16 WGs (< 2 * 132 SMs), parallel output axis b has extent 16,
    # q has extent 32, and reduction axis r has extent 8 (< min_k=64).
    # Previously, scratch accumulation caused Split-K to misidentify parallel axes
    # b/q as reduction axes!
    sched = (
        Schedule(_scratch_no_large_reduction, target="opencl")
        .on_groups(_scratch_no_large_reduction.b)
        .on_items(_scratch_no_large_reduction.q)
    )
    opps_small_r = suggest_optimizations(
        sched,
        profile="hopper_gpu",
        shapes={"n_boxes": 16, "n_q": 8},
    )
    assert not any(o.kind == "split_k" for o in opps_small_r)

    # Even with large parallel output axis n_boxes=1024 (when split to 16 WGs) and
    # small reduction r=16, Split-K must NOT suggest parallel axes b or q!
    sched_big_out = (
        Schedule(_scratch_no_large_reduction, target="opencl")
        .split(_scratch_no_large_reduction.b, 64)
        .on_groups(_scratch_no_large_reduction.b.outer)
        .on_items(_scratch_no_large_reduction.q)
    )
    opps_big_out = suggest_optimizations(
        sched_big_out,
        profile="hopper_gpu",
        shapes={"n_boxes": 1024, "n_q": 16},
    )
    for o in opps_big_out:
        if o.kind == "split_k":
            assert o.metadata["axis"] not in ("b", "b_outer", "b_inner", "q")

    # When true reduction axis r IS large (extent=512) and grid is small (16 WGs),
    # Split-K MUST target 'r' specifically!
    opps_big_r = suggest_optimizations(
        sched,
        profile="hopper_gpu",
        shapes={"n_boxes": 16, "n_q": 512},
    )
    sk_opps = [o for o in opps_big_r if o.kind == "split_k"]
    assert len(sk_opps) == 1
    assert sk_opps[0].metadata["axis"] == "r"


def test_reuse_tiling_skips_int32_index_arrays_and_small_tables() -> None:
    """reuse_tiling must skip int32/int64 indirect index arrays and tiny tables."""
    # Case 1: indirect gather with int32 sbox_idx (never suggest caching sbox_idx)
    sched_gather = (
        Schedule(_scratch_indirect_gather, target="opencl")
        .on_groups(_scratch_indirect_gather.p)
        .on_items(_scratch_indirect_gather.q)
    )
    opps_gather = suggest_optimizations(
        sched_gather,
        profile="hopper_gpu",
        shapes={"n_boxes": 256, "n_pairs": 4096, "n_q": 64},
    )
    for o in opps_gather:
        if o.kind == "reuse_tiling":
            assert o.metadata["array"] != "sbox_idx"

    # Case 2: tiny lookup table (64 * 8 = 512 B < 4 KiB) + int32 idx_table
    sched_small = (
        Schedule(_small_table_lookup, target="opencl")
        .on_groups(_small_table_lookup.b)
        .on_items(_small_table_lookup.q)
    )
    opps_small = suggest_optimizations(
        sched_small,
        profile="hopper_gpu",
        shapes={"n_boxes": 1024, "n_q": 64},
    )
    assert not any(o.kind == "reuse_tiling" for o in opps_small)

    # Case 3: unbound defaulted dims must not produce bogus reuse_tiling
    opps_defaulted = suggest_optimizations(sched_gather, profile="hopper_gpu")
    assert not any(o.kind == "reuse_tiling" for o in opps_defaulted)


# }}}


# {{{ 3. Unified bandwidth profiles, unrolled register ILP, indirect-gather & FLOPs


def test_unified_hopper_and_h200_bandwidth_constants() -> None:
    """roofline, cost_model, budget, and profiler must share one preset table."""
    from loopty.perf.budget import ROOFLINE_PROFILES
    from loopty.perf.profiler import _measurement_from_hardware_profile

    for preset, expected_bw in (
        ("hopper_gpu", 3350.0),
        ("h200_sxm", 4800.0),
        ("full_fp64_141g_gpu", 3030.0),
        ("generic_gpu", 1500.0),
        ("cpu", 60.0),
        ("wasm_simd128", 29.9),
        ("wasm_relaxed_simd", 29.9),
    ):
        hw = HARDWARE_PROFILES[preset]
        dp = DeviceProfile.preset(preset)
        br = ROOFLINE_PROFILES[preset]
        pm = _measurement_from_hardware_profile(preset)
        assert hw.peak_bw_gb_s == pytest.approx(expected_bw)
        assert dp.bandwidth_gb_s == pytest.approx(expected_bw)
        assert br.dram_bw_gb_s == pytest.approx(expected_bw)
        assert pm.dram_bw_gbs == pytest.approx(expected_bw)
        assert dp.peak_fp64_gflops == pytest.approx(hw.scalar_fp64_gflops)
        assert dp.peak_fp32_gflops == pytest.approx(hw.simd_fp32_gflops)
        assert br.peak_gflops == pytest.approx(hw.simd_fp32_gflops)
        assert br.stage_launch_us == pytest.approx(hw.launch_latency_us)
        assert resolve_hardware_profile(dp).peak_bw_gb_s == pytest.approx(expected_bw)


def test_unrolled_register_ilp_sensitivity_in_littles_law() -> None:
    """Register-unrolled 1-WG-per-box contractions get ILP > 1 and real speedup."""
    shapes = {"nb": 32, "k": 128, "n": 64}
    sched_base = (
        Schedule(_reg_unrolled_box_contraction, target="opencl")
        .on_groups(_reg_unrolled_box_contraction.b)
        .on_items(_reg_unrolled_box_contraction.j)
    )
    sched_unr = sched_base.unroll(_reg_unrolled_box_contraction.r)

    rep_base = analyze_roofline(sched_base, profile="hopper_gpu", shapes=shapes)
    rep_unr = analyze_roofline(sched_unr, profile="hopper_gpu", shapes=shapes)

    assert rep_base.littles_law.ilp == pytest.approx(1.0)
    assert rep_unr.littles_law.ilp == pytest.approx(4.0)
    assert (
        rep_unr.littles_law.bytes_in_flight
        > rep_base.littles_law.bytes_in_flight * 3.5
    )
    assert (
        rep_unr.scheduled_ceiling.scheduled_global_bytes
        < rep_base.scheduled_ceiling.scheduled_global_bytes
    )
    speedup = (
        rep_base.scheduled_ceiling.estimated_time_us
        / rep_unr.scheduled_ceiling.estimated_time_us
    )
    assert speedup > 2.0


def test_indirect_gather_traffic_and_nonzero_scratch_reduction_flops() -> None:
    """Indirect gathers scale scheduled bytes with pair accesses; scratch FLOPs > 0."""
    shapes = {"n_boxes": 256, "n_pairs": 4096, "n_q": 64}
    sched_gather = (
        Schedule(_scratch_indirect_gather, target="opencl")
        .on_groups(_scratch_indirect_gather.p)
        .on_items(_scratch_indirect_gather.q)
    )
    rep = analyze_roofline(sched_gather, profile="hopper_gpu", shapes=shapes)
    cm = analyze_schedule(sched_gather, device="hopper_gpu", shape_hints=shapes)

    # Exact FLOPs: 4096 pairs * 64 q * 64 r * 2 FLOPs (mul + add) = 33,554,432
    expected_flops = 2.0 * 4096 * 64 * 64
    assert rep.algorithmic_min.flops == pytest.approx(expected_flops)
    assert cm.estimated_flops_per_wg == pytest.approx(2.0 * 64 * 64)

    # Compulsory src is only 256 * 64 * 8 = 131 KiB, but 4096 WGs gather scattered
    # rows -> 4096 * 64 * 8 = 2.0 MiB for src alone!
    assert rep.scheduled_ceiling.scheduled_global_bytes > (
        rep.algorithmic_min.compulsory_bytes + 1_500_000.0
    )
    assert (
        rep.scheduled_ceiling.scheduled_arithmetic_intensity
        < rep.algorithmic_min.arithmetic_intensity
    )

    # Conditional Select scratch reduction must NEVER return FLOPs = 0!
    sched_sel = Schedule(_scratch_select_reduction, target="opencl").on_groups(
        _scratch_select_reduction.i
    )
    sel_shapes = {"n": 64, "k": 32}
    rep_sel = analyze_roofline(sched_sel, profile="hopper_gpu", shapes=sel_shapes)
    cm_sel = analyze_schedule(sched_sel, device="hopper_gpu", shape_hints=sel_shapes)
    assert cm_sel.estimated_flops_per_wg is not None
    assert cm_sel.estimated_flops_per_wg > 0.0
    assert rep_sel.algorithmic_min.flops == pytest.approx(2.0 * 64 * 32)


# }}}


# {{{ 4. Warp-tail lane waste metric


def test_warp_tail_waste_metric_and_warnings_on_cost_model_and_roofline() -> None:
    """Verify warp_tail_waste_pct & WARP_TAIL_WASTE severity for WG=36,132,273,256."""
    cases = [
        # (wg_size, expected_waste_pct, expect_warning, expected_severity)
        (36, 43.75, True, "high"),      # 2 warps (64 lanes), 28 wasted -> 43.75%
        (132, 17.5, True, "medium"),    # 5 warps (160 lanes), 28 wasted -> 17.5%
        (273, 100.0 * 15 / 288, False, None),  # 9 warps (288 lanes), 5.21% < 10%
        (256, 0.0, False, None),        # 8 warps (256 lanes), 0.0%
    ]
    for wg, exp_waste, expect_warn, exp_sev in cases:
        spec = _wg_sized_map.specialize(WG=wg)
        sched = (
            Schedule(spec, target="opencl")
            .on_groups(spec.b)
            .on_items(spec.j)
        )
        cm = analyze_schedule(sched, device="hopper_gpu", shape_hints={"nb": 256})
        rf = analyze_roofline(sched, profile="hopper_gpu", shapes={"nb": 256})

        assert cm.wg_size == wg
        assert cm.warp_tail_waste_pct == pytest.approx(exp_waste, rel=1e-4)
        assert rf.warp_tail_waste_pct == pytest.approx(exp_waste, rel=1e-4)

        tail_warns = [w for w in cm.warnings if w.code == "WARP_TAIL_WASTE"]
        if expect_warn:
            assert len(tail_warns) == 1, f"expected WARP_TAIL_WASTE for WG={wg}"
            assert tail_warns[0].severity == exp_sev
            assert any("WARP_TAIL_WASTE" in n for n in rf.notes)
            assert f"{exp_waste:.1f}%" in rf.summary()
        else:
            assert tail_warns == [], f"unexpected WARP_TAIL_WASTE for WG={wg}"
            assert not any("WARP_TAIL_WASTE" in n for n in rf.notes)


# }}}


# {{{ 5. Whole-solver / multi-kernel Amdahl roofline


def test_analyze_solver_roofline_amdahl_and_launch_overhead() -> None:
    """Solver roofline flags both heavy compute/mem stages and 200+ launch stages."""
    # Stage 1: heavy compute/memory FMM contraction (1 launch, big work)
    spec_gemm = _gemm_typed.specialize(F=np.float64)
    sched_heavy = (
        Schedule(spec_gemm, target="opencl")
        .on_groups(spec_gemm.i)
        .split(spec_gemm.j, 64)
        .on_items(spec_gemm.j.inner)
    )

    # Stage 2: 214 tiny per-level launches (launch-overhead dominated!)
    sched_tiny = (
        Schedule(_small_level_kernel, target="opencl")
        .split(_small_level_kernel.i, 64)
        .on_groups(_small_level_kernel.i.outer)
        .on_items(_small_level_kernel.i.inner)
    )

    # Stage 3: modest single-launch clean stage
    spec_clean = _wg_sized_map.specialize(WG=256)
    sched_clean = (
        Schedule(spec_clean, target="opencl")
        .on_groups(spec_clean.b)
        .on_items(spec_clean.j)
    )

    stages = [
        SolverStage(
            name="m2l_contraction",
            schedule=sched_heavy,
            shapes={"M": 2048, "N": 2048, "K": 1024},
            n_launches=1,
        ),
        SolverStage(
            name="level_m2m_small",
            schedule=sched_tiny,
            shapes={"N": 2048},
            n_launches=214,
        ),
        SolverStage(
            name="direct_scale",
            schedule=sched_clean,
            shapes={"nb": 16384},
            n_launches=1,
        ),
    ]

    rep = analyze_solver_roofline(
        stages,
        target="opencl",
        profile="hopper_gpu",
        launch_overhead_us=5.0,
    )
    assert isinstance(rep, SolverRooflineReport)
    assert rep.total_launches == 216
    assert rep.total_time_us == pytest.approx(
        rep.total_kernel_time_us + rep.total_launch_overhead_us
    )
    # Exact Amdahl fractions sum to 100.0%
    assert sum(s.amdahl_fraction_pct for s in rep.stages) == pytest.approx(100.0)

    by_name = {s.name: s for s in rep.stages}
    # 214-launch stage MUST be flagged as launch-overhead dominated (>50% launch!)
    tiny_st = by_name["level_m2m_small"]
    assert tiny_st.launch_dominated is True
    assert tiny_st.launch_overhead_pct > 50.0
    assert tiny_st.total_launch_overhead_us == pytest.approx(214 * 5.0)
    assert tiny_st.bottleneck == "launch_overhead"
    assert "level_m2m_small" in rep.launch_dominated_stages

    # Heavy stage is NOT launch-dominated and has significant Amdahl share
    heavy_st = by_name["m2l_contraction"]
    assert heavy_st.launch_dominated is False
    assert heavy_st.amdahl_fraction_pct > 25.0

    # Top-2 ranked optimization targets must be the heavy stage and the 214-launch stage
    top2_names = {s.name for s in rep.optimization_ranking[:2]}
    assert top2_names == {"m2l_contraction", "level_m2m_small"}
    assert rep.optimization_ranking[0].projected_solver_speedup >= (
        rep.optimization_ranking[1].projected_solver_speedup
    )
    assert rep.projected_combined_speedup > 1.5

    # Summary Markdown table & neutral JSON-serializable dict
    md = rep.summary()
    assert "### SolverRooflineReport" in md
    assert "| Stage | Launches |" in md
    assert "m2l_contraction" in md
    assert "level_m2m_small" in md
    assert "[LAUNCH-DOM]" in md
    assert "Top Whole-Solver Optimization Targets" in md

    d = rep.to_dict()
    encoded = json.dumps(d)
    assert isinstance(encoded, str)
    assert d["profile"] == "hopper_gpu"
    assert d["total_launches"] == 216
    assert d["launch_dominated_stages"] == ["level_m2m_small"]
    assert len(d["stages"]) == 3
    assert len(d["optimization_ranking"]) == 3


def test_analyze_solver_roofline_input_validation() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        analyze_solver_roofline([])
    with pytest.raises(ValueError, match="n_launches"):
        SolverStage(name="bad", schedule=None, n_launches=-1)
    with pytest.raises(ValueError, match="weight"):
        SolverStage(name="bad", schedule=None, weight=-0.5)


# }}}
