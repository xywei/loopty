"""Tests for 3-layer roofline, Little's Law, polyhedral discovery, and contracts."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from loopty import (
    Arr,
    Const,
    DType,
    Fin,
    Real,
    Schedule,
    emit_code,
    kernel,
    reduce_sum,
    scratch,
)
from loopty.perf.roofline import (
    HARDWARE_PROFILES,
    LittlesLawAnalysis,
    OptimizationOpportunity,
    RooflineReport,
    analyze_roofline,
    resolve_hardware_profile,
    suggest_optimizations,
)
from loopty.pipeline.arena import Pipeline, Stage
from loopty.verify.contracts import (
    ContractReport,
    ContractViolation,
    PerformanceContract,
    PerformanceContractError,
    assert_isa,
    assert_max_barriers,
    assert_min_roofline_fraction,
    assert_tiled,
    assert_vector_width,
    assert_zero_spills,
    check_contracts,
    enforce_contracts,
)

F32 = DType("F32", default=np.float32)
I8 = DType("I8", default=np.int8)
I32 = DType("I32", default=np.int32)


# {{{ Test kernels


@kernel
def _gemm_f32(
    A: Arr[Fin[M], Fin[K], F32],  # noqa: F821
    B: Arr[Fin[K], Fin[N], F32],  # noqa: F821
    C: Arr[Fin[M], Fin[N], F32],  # noqa: F821
):
    for i in C.dom:
        for j in C.dom[i]:
            C[i, j] = reduce_sum(A[i, k] * B[k, j] for k in A.dom[i])


@kernel
def _symbolic_krem_kernel(
    A: Arr[Fin[M], Fin[n_krem], F32],  # noqa: F821
    x: Arr[Fin[n_krem], F32],  # noqa: F821
    y: Arr[Fin[M], F32],  # noqa: F821
):
    for i in y.dom:
        y[i] = reduce_sum(A[i, k] * x[k] for k in A.dom[i])


@kernel
def _decode_attn_reduce(
    K: Arr[Fin[B], Fin[H], Fin[N_kv], Fin[D], F32],  # noqa: F821
    V: Arr[Fin[B], Fin[H], Fin[N_kv], Fin[D], F32],  # noqa: F821
    out: Arr[Fin[B], Fin[H], Fin[D], F32],  # noqa: F821
):
    for b in out.dom:
        for h in out.dom[b]:
            for d in out.dom[b, h]:
                out[b, h, d] = reduce_sum(
                    K[b, h, t, d] * V[b, h, t, d] for t in K.dom[b, h]
                )


@kernel
def _int8_dot_kernel(
    A: Arr[Fin[M], Fin[K], I8],  # noqa: F821
    B: Arr[Fin[N], Fin[K], I8],  # noqa: F821
    C: Arr[Fin[M], Fin[N], I32],  # noqa: F821
):
    for i in C.dom:
        for j in C.dom[i]:
            C[i, j] = reduce_sum(A[i, k] * B[j, k] for k in A.dom[i])


@kernel
def _axpy_f32(
    x: Arr[Fin[N], F32],  # noqa: F821
    y: Arr[Fin[N], F32],  # noqa: F821
):
    for i in y.dom:
        y[i] = 2.0 * x[i] + y[i]


@kernel
def _stage_expand(
    x: Arr[Fin[N], Fin[D], Real],  # noqa: F821
    tmp: Arr[Fin[N], Fin[E], Real],  # noqa: F821
):
    for i in tmp.dom:
        for j in tmp.dom[i]:
            tmp[i, j] = x[i, j % x.dom[i].size] * 2.0 + 1.0


@kernel
def _stage_act(
    tmp: Arr[Fin[N], Fin[E], Real],  # noqa: F821
    tmp2: Arr[Fin[N], Fin[E], Real],  # noqa: F821
):
    for i in tmp2.dom:
        for j in tmp2.dom[i]:
            tmp2[i, j] = tmp[i, j] * tmp[i, j] + 0.5


@kernel
def _stage_project(
    tmp2: Arr[Fin[N], Fin[E], Real],  # noqa: F821
    out: Arr[Fin[N], Fin[D], Real],  # noqa: F821
):
    for i in out.dom:
        for j in out.dom[i]:
            out[i, j] = tmp2[i, j] + tmp2[i, j + out.dom[i].size]


@kernel
def _loop_barriers(
    src: Arr[Fin[nb], Fin[32], Fin[64], Real],  # noqa: F821
    out: Arr[Fin[nb], Fin[32], Real],  # noqa: F821
):
    for b in out.dom:
        for k in out.dom[b]:
            out[b, k] = reduce_sum(src[b, k, j] for j in src.dom[b, k])


@kernel
def _heavy_private(
    src: Arr[Fin[N], Fin[M], Real],  # noqa: F821
    out: Arr[Fin[N], Fin[M], Real],  # noqa: F821
    M: Const[int] = 64,
):
    for i in out.dom:
        buf = scratch((M,), dtype=Real)
        for j in buf.dom:
            buf[j] = src[i, j] * 2.0
        for j in out.dom[i]:
            out[i, j] = buf[j] + 1.0


# }}}


# {{{ 1. Lazy import hygiene & hardware profiles


def test_lazy_import_hygiene_for_roofline_and_contracts() -> None:
    """Importing roofline and contracts submodules imports no loopy/islpy/pyopencl."""
    probe = """import sys
import loopty
import loopty.verify.contracts
import loopty.perf.roofline
for name in (
    'RooflineReport', 'LittlesLawAnalysis', 'OptimizationOpportunity',
    'analyze_roofline', 'suggest_optimizations',
):
    assert name in loopty.perf.roofline.__all__, name
    getattr(loopty.perf.roofline, name)
for name in (
    'PerformanceContract', 'PerformanceContractError', 'ContractReport',
    'ContractViolation', 'check_contracts', 'enforce_contracts',
    'assert_tiled', 'assert_vector_width', 'assert_isa',
    'assert_zero_spills', 'assert_max_barriers', 'assert_min_roofline_fraction',
):
    assert name in loopty.verify.contracts.__all__, name
    getattr(loopty.verify.contracts, name)
bad = [m for m in ('loopy', 'islpy', 'pyopencl') if m in sys.modules]
assert not bad, bad
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


def test_hardware_profiles_and_bdp() -> None:
    expected = {
        "hopper_gpu",
        "generic_gpu",
        "cpu",
        "avx512_cpu",
        "wasm_relaxed_simd",
        "wasm_simd128",
    }
    assert expected <= set(HARDWARE_PROFILES)

    hopper = resolve_hardware_profile("hopper_gpu")
    # 3350 GB/s * 600 ns ≈ 2.01 MB bandwidth-delay product
    assert 1.8e6 <= hopper.bandwidth_delay_product_bytes <= 2.5e6
    assert hopper.num_sms == 132
    assert hopper.supports_tensor_core is True

    with pytest.raises(ValueError, match="unknown hardware profile"):
        resolve_hardware_profile("quantum_asic")


# }}}


# {{{ 2. Upgrade #1: Symbolic shapes & 3-layer hardware-pipe roofline


def test_symbolic_krem_evaluates_cleanly_never_ai_none() -> None:
    spec = _symbolic_krem_kernel.specialize(F32=np.float32)
    sched = (
        Schedule(spec, target="opencl")
        .split(spec.i, 64)
        .on_groups(spec.i.outer)
        .on_items(spec.i.inner)
    )

    # Explicit symbolic shapes (including n_krem!)
    rep = analyze_roofline(
        sched, profile="hopper_gpu", shapes={"M": 1024, "n_krem": 12}
    )
    assert isinstance(rep, RooflineReport)
    assert rep.resolved_shapes["M"] == 1024
    assert rep.resolved_shapes["n_krem"] == 12
    assert rep.defaulted_shapes == ()
    assert rep.algorithmic_min.flops == pytest.approx(2.0 * 1024 * 12)
    # Compulsory: A(1024*12*4) + x(12*4) + y(1024*4)
    expected_bytes = 4.0 * (1024 * 12 + 12 + 1024)
    assert rep.algorithmic_min.compulsory_bytes == pytest.approx(expected_bytes)
    assert rep.arithmetic_intensity > 0.0
    assert rep.arithmetic_intensity == pytest.approx(
        (2.0 * 1024 * 12) / expected_bytes
    )

    # Even without shapes={}, symbolic n_krem MUST NOT collapse to AI = None!
    rep_def = analyze_roofline(sched, profile="hopper_gpu")
    assert rep_def.arithmetic_intensity is not None
    assert rep_def.arithmetic_intensity > 0.0
    assert "n_krem" in rep_def.defaulted_shapes


def test_scalar_matmul_flagged_for_tensor_core_and_summary() -> None:
    spec = _gemm_f32.specialize(F32=np.float32)
    sched = (
        Schedule(spec, target="opencl")
        .on_groups(spec.i)
        .split(spec.j, 64)
        .on_items(spec.j.inner)
    )
    shapes = {"M": 1024, "N": 1024, "K": 1024}

    # Default OpenCL FP32 stays on native FP32 FMA (never compares against FP16 TC)
    rep_native = analyze_roofline(sched, profile="hopper_gpu", shapes=shapes)
    assert rep_native.isa_pipe_ceiling.emitted_pipe == "scalar_fp32"
    assert rep_native.isa_pipe_ceiling.best_eligible_pipe == "scalar_fp32"
    assert rep_native.isa_pipe_ceiling.pipe_gap_ratio == pytest.approx(1.0)

    # Explicit mixed-precision opt-in (or CUDA FP16) compares against FP16 Tensor Core
    rep = analyze_roofline(
        sched,
        profile="hopper_gpu",
        shapes=shapes,
        allow_mixed_precision=True,
    )

    # Layer 1: exact algorithmic 2*M*N*K FLOPs and compulsory 4*(MK+KN+MN) bytes
    assert rep.algorithmic_min.flops == pytest.approx(2.0 * 1024**3)
    assert rep.algorithmic_min.compulsory_bytes == pytest.approx(
        3.0 * 4.0 * (1024**2)
    )
    assert rep.algorithmic_min.arithmetic_intensity == pytest.approx(
        (2.0 * 1024**3) / (12.0 * 1024**2)
    )

    # Layer 2: scalar FP32 vs Tensor Core FP16 pipe gap (~14.8x on Hopper)
    assert rep.isa_pipe_ceiling.emitted_pipe == "scalar_fp32"
    assert rep.isa_pipe_ceiling.best_eligible_pipe == "tensor_fp16"
    assert rep.isa_pipe_ceiling.pipe_gap_ratio >= 10.0
    assert rep.isa_pipe_ceiling.warning is not None
    assert "Tensor Core" in rep.isa_pipe_ceiling.warning

    # Layer 3: untiled global traffic > compulsory bytes
    assert rep.scheduled_ceiling.scheduled_global_bytes > (
        rep.algorithmic_min.compulsory_bytes
    )
    assert 0.0 < rep.roofline_fraction < 0.25

    md = rep.summary()
    assert "### RooflineReport:" in md
    assert "1. Algorithmic Min" in md
    assert "2. ISA Pipe" in md
    assert "3. Scheduled Ceiling" in md
    assert "Little's-Law" in md
    assert "Tensor Core" in md


def test_int8_contraction_flagged_for_dot_isa_on_wasm_relaxed() -> None:
    spec = _int8_dot_kernel.specialize(I8=np.int8, I32=np.int32)
    sched = Schedule(spec, target="c")
    shapes = {"M": 256, "N": 256, "K": 256}

    rep = analyze_roofline(sched, profile="wasm_relaxed_simd", shapes=shapes)
    assert rep.isa_pipe_ceiling.best_eligible_pipe == "wasm_relaxed_dot"
    assert rep.isa_pipe_ceiling.pipe_gap_ratio >= 5.0
    assert rep.isa_pipe_ceiling.warning is not None

    # Passing emitted code with relaxed_dot closes the pipe gap!
    rep_dot = analyze_roofline(
        sched,
        profile="wasm_relaxed_simd",
        shapes=shapes,
        code="v128_t acc = wasm_i32x4_relaxed_dot_i8x16_i7x16_add(a, b, acc);",
    )
    assert rep_dot.isa_pipe_ceiling.emitted_pipe == "wasm_relaxed_dot"
    assert rep_dot.isa_pipe_ceiling.pipe_gap_ratio == pytest.approx(1.0)


# }}}


# {{{ 3. Upgrade #2 & #4: Decode Split-K Little's Law + suggest_optimizations


def test_decode_split_k_littles_law_and_opportunity_discovery() -> None:
    spec = _decode_attn_reduce.specialize(F32=np.float32)
    # 1 WG per (b, h) -> only 1 * 32 = 32 workgroups on 132-SM Hopper GPU!
    sched_decode = (
        Schedule(spec, target="opencl")
        .on_groups(spec.b, axis=1)
        .on_groups(spec.h, axis=0)
        .on_items(spec.d)
    )
    shapes = {"B": 1, "H": 32, "N_kv": 16384, "D": 64}

    rep = analyze_roofline(sched_decode, profile="hopper_gpu", shapes=shapes)
    ll = rep.littles_law
    assert isinstance(ll, LittlesLawAnalysis)
    assert ll.grid_workgroups == 32
    assert ll.active_sms == 32
    assert ll.bytes_in_flight < ll.bandwidth_delay_product_bytes
    assert ll.littles_law_utilization < 0.25
    assert ll.latency_limited_gb_s < rep.profile.peak_bw_gb_s * 0.25
    assert ll.regime == "latency_bound"
    assert "underfilled grid" in ll.diagnosis

    # suggest_optimizations must recommend Split-K along reduction axis 't'!
    opps = suggest_optimizations(
        sched_decode, profile="hopper_gpu", shapes=shapes
    )
    assert all(isinstance(o, OptimizationOpportunity) for o in opps)
    split_k_opps = [o for o in opps if o.kind == "split_k"]
    assert len(split_k_opps) == 1
    sk = split_k_opps[0]
    assert sk.metadata["axis"] == "t"
    assert sk.metadata["extent"] == 16384
    assert sk.metadata["recommended_splits"] >= 4
    assert sk.estimated_speedup >= 2.0
    assert "launch_plan" in sk.suggested_api


def test_suggest_optimizations_contraction_and_reuse_tiling() -> None:
    spec = _gemm_f32.specialize(F32=np.float32)
    sched_untiled = Schedule(spec, target="cuda")
    shapes = {"M": 512, "N": 512, "K": 512}

    # Opting into mixed precision discovers FP16 Tensor Core contraction opportunity
    opps = suggest_optimizations(
        sched_untiled,
        profile="hopper_gpu",
        shapes=shapes,
        allow_mixed_precision=True,
    )
    kinds = {o.kind for o in opps}
    assert "contraction_pipe" in kinds
    assert "reuse_tiling" in kinds

    pipe_opp = next(o for o in opps if o.kind == "contraction_pipe")
    assert pipe_opp.estimated_speedup >= 10.0
    assert "mma_tile" in pipe_opp.suggested_api

    reuse_opp = next(o for o in opps if o.kind == "reuse_tiling")
    assert reuse_opp.metadata["reuse_ratio"] >= 64.0
    assert "split(" in reuse_opp.suggested_api

    # Once both output axes are split/tiled, reuse_tiling opportunity disappears
    sched_tiled = (
        Schedule(spec, target="cuda")
        .split(spec.i, 32)
        .split(spec.j, 32)
    )
    opps_tiled = suggest_optimizations(
        sched_tiled,
        profile="hopper_gpu",
        shapes=shapes,
        allow_mixed_precision=True,
    )
    assert not any(
        o.kind == "reuse_tiling" and o.metadata["axis"] in ("i", "j")
        for o in opps_tiled
    )


def test_suggest_optimizations_pipeline_intermediate_fusion() -> None:
    # Pipeline: x(N, D=64) -> tmp(N, E=512) -> tmp2(N, E=512) -> out(N, D=64)
    # Intermediate HBM traffic on tmp + tmp2 is 16x larger than external I/O!
    pipe = Pipeline(
        "mlp_like",
        [
            Stage(_stage_expand, {"x": "x", "tmp": "tmp"}, name="expand"),
            Stage(_stage_act, {"tmp": "tmp", "tmp2": "tmp2"}, name="act"),
            Stage(_stage_project, {"tmp2": "tmp2", "out": "out"}, name="proj"),
        ],
        inputs=("x",),
        outputs=("out",),
        size_hints={"N": 256, "D": 64, "E": 512},
    )

    opps = suggest_optimizations(pipe, profile="hopper_gpu")
    fusion_opps = [o for o in opps if o.kind == "kernel_fusion"]
    assert len(fusion_opps) == 1
    fopp = fusion_opps[0]
    assert fopp.estimated_speedup > 4.0
    assert "tmp" in fopp.metadata["buffers"]
    assert "tmp2" in fopp.metadata["buffers"]
    assert "fuse_kernels" in fopp.suggested_api


# }}}


# {{{ 4. Upgrade #5: Verified Performance Contracts


def test_assert_tiled_catches_untiled_and_silent_noop_and_passes_tiled() -> None:
    spec = _axpy_f32.specialize(F32=np.float32)
    sched_untiled = Schedule(spec, target="c")

    # 1. Untiled schedule raises PerformanceContractError with concrete witness!
    with pytest.raises(PerformanceContractError) as exc_info:
        enforce_contracts(sched_untiled, [assert_tiled("i", 4)])
    err = exc_info.value
    assert isinstance(err.report, ContractReport)
    assert not err.report.passed
    assert len(err.violations) == 1
    assert isinstance(err.violations[0], ContractViolation)
    assert err.violations[0].kind == "tiled"
    assert "not tiled" in err.violations[0].witness

    # 2. Genuinely tiled B_r=4 schedule passes both IR and real emitted C code!
    sched_tiled = Schedule(spec, target="c").split(spec.i, 4)
    real_c_code = emit_code(sched_tiled)
    rep_ok = enforce_contracts(
        sched_tiled,
        [assert_tiled("i", 4)],
        code=real_c_code,
    )
    assert rep_ok.passed is True
    assert bool(rep_ok) is True
    assert rep_ok.details["tiled"]["i"] >= 4

    # 3. Silent no-op fallback in emitted code (plain `++i` loop) is caught even
    # if the schedule had a split step!
    silent_fallback_code = """
    void _axpy_f32(int N, const float *x, float *y) {
        for (int i = 0; i < N; ++i) {
            y[i] = 2.0f * x[i] + y[i];
        }
    }
    """
    with pytest.raises(PerformanceContractError) as fb_exc:
        enforce_contracts(
            sched_tiled,
            [assert_tiled("i", 4)],
            code=silent_fallback_code,
        )
    witness_msg = fb_exc.value.violations[0].witness
    assert "fell back to un-tiled unit-stride loop" in witness_msg


def test_vector_width_isa_spills_barriers_and_roofline_contracts() -> None:
    # --- Vector width & ISA ---
    spec_ax = _axpy_f32.specialize(F32=np.float32)
    sched_scalar = Schedule(spec_ax, target="c")
    rep_fail_vec = check_contracts(
        sched_scalar,
        [assert_vector_width(128), assert_isa("omp_simd"), assert_isa("wmma")],
        profile="cpu",
    )
    assert not rep_fail_vec.passed
    assert len(rep_fail_vec.violations) == 3

    sched_simd = Schedule(spec_ax, target="c").simd(spec_ax.i)
    rep_ok_simd = enforce_contracts(
        sched_simd,
        [assert_vector_width(128), assert_isa("omp_simd")],
        profile="cpu",
    )
    assert rep_ok_simd.passed

    # ISA confirmation via emitted code (relaxed_dot, dp4a, avx2, wmma, shfl_xor)
    for isa_name, snippet in (
        ("wmma", "nvcuda::wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);"),
        ("relaxed_dot", "wasm_i32x4_relaxed_dot_i8x16_i7x16_add(a, b, acc);"),
        ("dp4a", "acc = __dp4a(a4, b4, acc);"),
        ("avx2", "__m256 v = _mm256_fmadd_ps(a, b, c);"),
        ("shfl_xor", "val += __shfl_xor_sync(0xffffffff, val, 16);"),
    ):
        r = enforce_contracts(
            sched_scalar,
            [assert_isa(isa_name)],
            code=snippet,
        )
        assert r.passed

    # --- Zero spills ---
    spec_priv = _heavy_private.specialize(M=64)  # 64 * 8 = 512 B private
    sched_priv = (
        Schedule(spec_priv, target="opencl")
        .split(spec_priv.i, 64)
        .on_groups(spec_priv.i.outer)
        .on_items(spec_priv.i.inner)
    )
    with pytest.raises(PerformanceContractError, match="zero_spills"):
        enforce_contracts(
            sched_priv,
            [assert_zero_spills(max_private_bytes=256)],
            profile="generic_gpu",
        )

    # Also catches backend compiler_stats spill stores even on a clean schedule!
    sched_clean = (
        Schedule(spec_ax, target="opencl")
        .split(spec_ax.i, 64)
        .on_groups(spec_ax.i.outer)
        .on_items(spec_ax.i.inner)
    )
    assert enforce_contracts(
        sched_clean, [assert_zero_spills(256)], profile="generic_gpu"
    ).passed
    with pytest.raises(PerformanceContractError, match="spill_stores=4"):
        enforce_contracts(
            sched_clean,
            [assert_zero_spills(256)],
            profile="generic_gpu",
            compiler_stats={"spill_stores": 4, "lmem_bytes": 128},
        )

    # --- Max dynamic barriers ---
    sched_bar = (
        Schedule(_loop_barriers, target="opencl")
        .on_groups(_loop_barriers.b)
        .parallel_reduce(_loop_barriers.j, width=64)
    )
    # 32 sequential k iterations * 7 barriers = 224 dynamic barriers!
    with pytest.raises(PerformanceContractError, match="dynamic_barriers"):
        enforce_contracts(
            sched_bar,
            [assert_max_barriers(16)],
            profile="hopper_gpu",
            shapes={"nb": 128},
        )
    assert enforce_contracts(
        sched_clean,
        [assert_max_barriers(0)],
        profile="hopper_gpu",
        shapes={"N": 65536},
    ).passed

    # --- Min roofline fraction ---
    spec_gemm = _gemm_f32.specialize(F32=np.float32)
    sched_gemm = (
        Schedule(spec_gemm, target="cuda")
        .on_groups(spec_gemm.i)
        .split(spec_gemm.j, 64)
        .on_items(spec_gemm.j.inner)
    )
    # Scalar FP32 GEMM achieves < 10% of Hopper Tensor Core roofline when opted in
    with pytest.raises(PerformanceContractError, match="min_roofline_fraction"):
        enforce_contracts(
            sched_gemm,
            [
                assert_min_roofline_fraction(
                    0.50,
                    profile="hopper_gpu",
                    shapes={"M": 1024, "N": 1024, "K": 1024},
                    allow_mixed_precision=True,
                )
            ],
        )

    # Large coalesced memory-bound axpy with high grid saturation passes!
    sched_large_axpy = (
        Schedule(spec_ax, target="opencl")
        .split(spec_ax.i, 256)
        .on_groups(spec_ax.i.outer)
        .on_items(spec_ax.i.inner)
    )
    rep_roof = enforce_contracts(
        sched_large_axpy,
        [
            assert_min_roofline_fraction(
                0.25,
                profile="hopper_gpu",
                shapes={"N": 16_777_216},
            )
        ],
        code="float4 vx = vload4(0, x);",
    )
    assert rep_roof.passed


def test_custom_performance_contract_predicate() -> None:
    spec = _axpy_f32.specialize(F32=np.float32)
    sched = Schedule(spec, target="c")

    custom = PerformanceContract(
        kind="custom",
        name="custom_check",
        predicate=lambda s, **kw: ContractViolation(
            contract_name="custom_check",
            kind="custom",
            expected="ok",
            actual="nope",
            witness="synthetic custom witness",
        ),
    )
    rep = check_contracts(sched, [custom], profile="cpu")
    assert not rep.passed
    assert "synthetic custom witness" in rep.summary()


def test_schedule_convenience_methods_end_to_end() -> None:
    """Verify all 5 Schedule.* Roofline Navigator convenience forwarders."""
    from loopty.perf.profiler import CalibratedDevice, ProfileReport

    spec_gemm = _gemm_f32.specialize(F32=np.float16)
    sched_gemm = (
        Schedule(spec_gemm, target="cuda")
        .on_groups(spec_gemm.i)
        .split(spec_gemm.j, 64)
        .on_items(spec_gemm.j.inner)
    )
    shapes = {"M": 512, "N": 512, "K": 512}

    # 1. Schedule.roofline(...)
    rf = sched_gemm.roofline("hopper_gpu", shapes=shapes)
    assert isinstance(rf, RooflineReport)
    assert rf.isa_pipe_ceiling.best_eligible_pipe == "tensor_fp16"

    # 2. Schedule.suggest_optimizations(...)
    opps = sched_gemm.suggest_optimizations("hopper_gpu", shapes=shapes)
    assert any(o.kind == "reuse_tiling" for o in opps)
    assert opps == suggest_optimizations(sched_gemm, "hopper_gpu", shapes=shapes)

    # 3 & 4. Schedule.check_contracts(...) & Schedule.enforce_contracts(...)
    spec_ax = _axpy_f32.specialize(F32=np.float32)
    sched_c_tiled = (
        Schedule(spec_ax, target="c")
        .split(spec_ax.i, 4)
        .simd(spec_ax.i.inner)
    )
    chk = sched_c_tiled.check_contracts(
        [assert_tiled("i", 4), assert_vector_width(128)],
        profile="cpu",
    )
    assert isinstance(chk, ContractReport)
    assert chk.passed is True

    enforced = sched_c_tiled.enforce_contracts(
        [assert_tiled("i", 4)],
        profile="cpu",
    )
    assert enforced.passed is True

    sched_c_plain = Schedule(spec_ax, target="c")
    with pytest.raises(PerformanceContractError):
        sched_c_plain.enforce_contracts([assert_tiled("i", 4)], profile="cpu")

    # 5. Schedule.profile(...)
    n = 1024
    x = np.ones(n, dtype=np.float32)
    y = np.zeros(n, dtype=np.float32)
    cal = CalibratedDevice(
        target="c",
        fingerprint="test-fp",
        device_label="synthetic_cpu",
        dram_bw_gbs=50.0,
        l1_bw_gbs=200.0,
        compute_gflops=100.0,
        launch_overhead_us=1.0,
        calibrated_at=0.0,
    )
    prof = sched_c_tiled.profile(
        {"x": x, "y": y},
        device_profile=cal,
        flops=2.0 * n,
        bytes_moved=12.0 * n,
        warmup=1,
        repeats=3,
    )
    assert isinstance(prof, ProfileReport)
    assert prof.median_ms >= 0.0
    assert prof.achieved_gbs is not None and prof.achieved_gbs > 0.0


# }}}
