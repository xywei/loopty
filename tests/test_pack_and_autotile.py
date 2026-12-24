# ruff: noqa: F821
"""Tests for checked BLIS panel packing and CalibratedDevice auto_tile."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
from lanky.ledger import Status

from loopty import (
    Arr,
    DType,
    Fin,
    IllegalCast,
    Real,
    Schedule,
    auto_tile,
    dims,
    emit_code,
    kernel,
    reduce_sum,
)
from loopty.perf.autotile import TilePlan, derive_tile_plan
from loopty.perf.evolve import legal_moves
from loopty.perf.profiler import CalibratedDevice
from loopty.schedule.guards import All, Divisible
from loopty.schedule.pack import verify_packing_map, verify_panel_packing_isl

m_d, k_d, n_d = dims("m k n")
T_f = DType("T", default=Real, kind="floating")


@kernel
def _gemm(
    A: Arr[Fin[m_d], Fin[k_d], T_f],
    B: Arr[Fin[k_d], Fin[n_d], T_f],
    C: Arr[Fin[m_d], Fin[n_d], T_f],
):
    for i, j in C.dom:
        C[i, j] = reduce_sum(A[i, t] * B[t, j] for t in A.dom[i])


@kernel
def _gemm_bt(
    A: Arr[Fin[m_d], Fin[k_d], np.float32],
    B: Arr[Fin[n_d], Fin[k_d], np.float32],
    C: Arr[Fin[m_d], Fin[n_d], np.float32],
):
    for i, j in C.dom:
        C[i, j] = reduce_sum(A[i, t] * B[j, t] for t in A.dom[i])


@kernel
def _exact_gemm(
    A: Arr[Fin[m_d], Fin[k_d], Real.exact],
    B: Arr[Fin[k_d], Fin[n_d], Real.exact],
    C: Arr[Fin[m_d], Fin[n_d], Real.exact],
):
    for i, j in C.dom:
        C[i, j] = reduce_sum(A[i, t] * B[t, j] for t in A.dom[i])


@kernel
def _vec_scale(
    x: Arr[Fin[n_d], np.float32],
    y: Arr[Fin[n_d], np.float32],
):
    for i in y.dom:
        y[i] = x[i] * 2.5 + 1.0


def _mock_avx512_device() -> CalibratedDevice:
    return CalibratedDevice(
        target="c",
        fingerprint="mock-avx512-64c",
        device_label="64-core-avx512-cpu-32t",
        dram_bw_gbs=240.0,
        l1_bw_gbs=2400.0,
        compute_gflops=5600.0,
        launch_overhead_us=0.5,
        calibrated_at=0.0,
        fp64_gflops=2800.0,
        fp32_gflops=5600.0,
        l2_bw_gbs=1200.0,
        l1_size_bytes=48 * 1024,
        l2_size_bytes=1024 * 1024,
        detected_l3_mib=256.0,
        simd_width_bits=512,
        compute_units=32,
    )


def _mock_avx2_device() -> CalibratedDevice:
    return CalibratedDevice(
        target="c",
        fingerprint="mock-avx2-16c",
        device_label="16-core-avx2-cpu",
        dram_bw_gbs=65.0,
        l1_bw_gbs=800.0,
        compute_gflops=1024.0,
        launch_overhead_us=0.5,
        calibrated_at=0.0,
        fp64_gflops=512.0,
        fp32_gflops=1024.0,
        l1_size_bytes=32 * 1024,
        l2_size_bytes=256 * 1024,
        detected_l3_mib=16.0,
        simd_width_bits=256,
        compute_units=16,
    )


def _mock_neon_device() -> CalibratedDevice:
    return CalibratedDevice(
        target="c",
        fingerprint="mock-neon-8c",
        device_label="8-core-arm-neon-cpu",
        dram_bw_gbs=100.0,
        l1_bw_gbs=600.0,
        compute_gflops=400.0,
        launch_overhead_us=0.5,
        calibrated_at=0.0,
        fp64_gflops=200.0,
        fp32_gflops=400.0,
        l1_size_bytes=64 * 1024,
        l2_size_bytes=512 * 1024,
        detected_l3_mib=16.0,
        simd_width_bits=128,
        compute_units=8,
    )


def _mock_gpu_device() -> CalibratedDevice:
    return CalibratedDevice(
        target="cuda",
        fingerprint="mock-gpu-132sm",
        device_label="mock-hopper-gpu-132cu",
        dram_bw_gbs=3350.0,
        l1_bw_gbs=18000.0,
        compute_gflops=67000.0,
        launch_overhead_us=6.0,
        calibrated_at=0.0,
        fp64_gflops=34000.0,
        fp32_gflops=67000.0,
        local_mem_bytes=96 * 1024,
        warp_size=32,
        max_work_group_size=1024,
        compute_units=132,
    )


# {{{ 1. ISL bijection & bounds verification + refusals


def test_isl_panel_packing_proofs_and_refusals() -> None:
    """ISL proves valid BLIS packing bijections and refuses colliding/OOB maps."""
    proof_b = verify_panel_packing_isl(
        "gemm",
        "B",
        macro_tile=(256, 1024),
        strip_axis=1,
        strip_width=32,
        elem_bytes=4,
        align=64,
    )
    assert len(proof_b.facts) == 3
    assert all(
        f.status is Status.DECIDED and f.decided_by == "isl" for f in proof_b.facts
    )
    assert {f.kind for f in proof_b.facts} == {
        "pack-bijection",
        "pack-bounds",
        "pack-tail-zero",
    }

    proof_a = verify_panel_packing_isl(
        "gemm",
        "A",
        macro_tile=(552, 256),
        strip_axis=0,
        strip_width=12,
        elem_bytes=4,
        align=64,
    )
    assert all(f.status is Status.DECIDED for f in proof_a.facts)

    # Non-bijective (colliding) map: two distinct j collide onto same slot mod 4
    with pytest.raises(IllegalCast, match="not bijective"):
        verify_packing_map(
            "{ [k, j] -> [k, slot] : 0 <= k < 4 and 0 <= j < 8 and "
            "exists q : slot = j - 4 * q and 0 <= slot < 4 }"
        )

    # Non-single-valued map: one index maps to two target slots
    with pytest.raises(IllegalCast, match="not single-valued"):
        verify_packing_map("{ [k] -> [s] : 0 <= k < 4 and k <= s <= k + 1 }")

    # Out-of-bounds buffer capacity
    with pytest.raises(IllegalCast, match="exceeds allocated capacity"):
        verify_panel_packing_isl(
            "gemm",
            "B",
            macro_tile=(64, 128),
            strip_axis=1,
            strip_width=32,
            elem_bytes=4,
            buffer_capacity_elems=64 * 64,  # half the needed 64 * 128!
        )


def test_schedule_pack_refuses_illegal_specs() -> None:
    """Schedule.pack() refuses outputs, bad scopes, non-divisible tiles, exact."""
    g32 = _gemm[np.float32]
    base = Schedule(g32, target="c")

    # Output array C cannot be packed
    with pytest.raises(IllegalCast, match="written output"):
        base.pack(g32.C, tile=(64, 64))

    # Non-positive tile
    with pytest.raises(IllegalCast, match="positive integer"):
        base.pack(g32.B, tile=(0, 32))

    # Non-divisible macro-tile vs micro-strip
    with pytest.raises(IllegalCast, match="positive multiple"):
        base.pack(g32.B, tile=(64, 50), micro_tile=(12, 32))

    # Invalid alignment (not power of two)
    with pytest.raises(IllegalCast, match="power of two"):
        base.pack(g32.B, tile=(64, 64), align=48)

    # Unknown scope loop
    with pytest.raises(IllegalCast, match="not an active loop"):
        base.pack(g32.B, tile=(64, 64), scope="nonexistent_loop")

    # Invalid OpenMP schedule clause
    with pytest.raises(IllegalCast, match="omp_schedule"):
        base.pack(g32.B, tile=(64, 64), omp_schedule="bogus")

    # Exact kernel refuses K-blocked reassociative BLIS packing
    with pytest.raises(IllegalCast, match="exact"):
        Schedule(_exact_gemm, target="c").pack(_exact_gemm.B, tile=(64, 64))


# }}}


# {{{ 2. BLIS panel packing execution, codegen & NaN-poisoned parity


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_blis_packed_gemm_parity_and_codegen(dtype: type) -> None:
    """Checked BLIS .pack(B).pack(A) emits aligned C99 and passes NaN parity."""
    gk = _gemm[dtype]
    nr = 32 if dtype is np.float32 else 16
    mr = 12
    sched = (
        Schedule(gk, target="c")
        .pack(
            gk.B,
            tile=(64, nr * 4),
            micro_tile=(mr, nr),
            align=64,
            k_unroll=4,
            prefetch=True,
            omp_schedule="static",
        )
        .pack(
            gk.A,
            tile=(mr * 4, 64),
            micro_tile=(mr, nr),
            align=64,
            k_unroll=4,
            prefetch=True,
            omp_schedule="static",
        )
        .with_host_isa()
    )

    facts = sched.facts()
    assert all(f.status is not Status.REFUTED for f in facts)
    pack_kinds = {f.kind for f in facts}
    assert {"pack-bijection", "pack-bounds", "pack-tail-zero"} <= pack_kinds

    code = emit_code(sched)
    assert "omp parallel" in code
    assert "schedule(static)" in code
    assert "__builtin_prefetch" in code
    assert "vector_size(" in code
    assert "LT_ASSUME_ALIGNED" in code

    compiled = sched.compiled()
    rng = np.random.default_rng(42)
    rtol = 1e-4 if dtype is np.float32 else 1e-12
    atol = 1e-4 if dtype is np.float32 else 1e-12
    for M, K, N in (
        (1, 1, 1),
        (11, 9, 13),
        (17, 25, 31),
        (64, 72, 80),
        (130, 140, 150),
        (0, 16, 16),
        (16, 0, 16),
    ):
        A = rng.standard_normal((M, K)).astype(dtype)
        B = rng.standard_normal((K, N)).astype(dtype)
        C = np.full((M, N), np.nan, dtype=dtype)
        compiled(A=A, B=B, C=C)
        assert np.all(np.isfinite(C)), f"NaN left in output for shape {(M, K, N)}"
        np.testing.assert_allclose(C, A @ B, rtol=rtol, atol=atol)


def test_blis_pack_single_operand_and_transposed_b() -> None:
    """Packing B-only, A-only, and transposed B[j, k] all pass NaN-poisoned parity."""
    g32 = _gemm[np.float32]
    rng = np.random.default_rng(99)
    A = rng.standard_normal((43, 37)).astype(np.float32)
    B = rng.standard_normal((37, 51)).astype(np.float32)
    ref = A @ B

    # B-only pack
    s_b = Schedule(g32, target="c").pack(g32.B, tile=(32, 64), micro_tile=(12, 32))
    assert all(f.status is not Status.REFUTED for f in s_b.facts())
    c_b = np.full((43, 51), np.nan, dtype=np.float32)
    s_b.compiled()(A=A, B=B, C=c_b)
    np.testing.assert_allclose(c_b, ref, rtol=1e-4, atol=1e-4)

    # A-only pack
    s_a = Schedule(g32, target="c").pack(g32.A, tile=(48, 32), micro_tile=(12, 32))
    assert all(f.status is not Status.REFUTED for f in s_a.facts())
    c_a = np.full((43, 51), np.nan, dtype=np.float32)
    s_a.compiled()(A=A, B=B, C=c_a)
    np.testing.assert_allclose(c_a, ref, rtol=1e-4, atol=1e-4)

    # Transposed B: C[i, j] = sum_t A[i, t] * B[j, t]
    Bt = np.ascontiguousarray(B.T)
    s_bt = (
        Schedule(_gemm_bt, target="c")
        .pack(_gemm_bt.B, tile=(32, 64), micro_tile=(12, 32))
        .pack(_gemm_bt.A, tile=(48, 32), micro_tile=(12, 32))
    )
    assert all(f.status is not Status.REFUTED for f in s_bt.facts())
    c_bt = np.full((43, 51), np.nan, dtype=np.float32)
    s_bt.compiled()(A=A, B=Bt, C=c_bt)
    np.testing.assert_allclose(c_bt, ref, rtol=1e-4, atol=1e-4)


def test_packed_schedule_inside_fast_path_dispatch() -> None:
    """BLIS packed schedules compose cleanly inside DispatchSchedule.compile_c()."""
    g32 = _gemm[np.float32]
    disp = Schedule(g32, target="c").fast_path(
        All(Divisible("m", 12), Divisible("n", 32)),
        lambda b: b.auto_tile(_mock_avx512_device()),
        fallback_transform=lambda b: b.parallel(g32.C.i).with_host_isa(),
    )
    assert all(f.status is not Status.REFUTED for f in disp.facts())
    c_disp = disp.compile_c()
    rng = np.random.default_rng(7)
    for M, K, N in ((24, 32, 64), (13, 19, 17)):
        A = rng.standard_normal((M, K)).astype(np.float32)
        B = rng.standard_normal((K, N)).astype(np.float32)
        C = np.full((M, N), np.nan, dtype=np.float32)
        c_disp(A=A, B=B, C=C)
        assert np.all(np.isfinite(C))
        np.testing.assert_allclose(C, A @ B, rtol=1e-4, atol=1e-4)


# }}}


# {{{ 3. CalibratedDevice-driven derive_tile_plan & auto_tile


def test_derive_tile_plan_across_architectures() -> None:
    """derive_tile_plan derives textbook BLIS register & cache tiles for every ISA."""
    # AVX-512 32 ZMMs: 12x32 FP32, 12x16 FP64; cache footprints fit L1/L2/L3!
    avx512 = _mock_avx512_device()
    p512_f32 = derive_tile_plan(avx512, dtype=np.float32)
    assert isinstance(p512_f32, TilePlan)
    assert (p512_f32.mr, p512_f32.nr) == (12, 32)
    assert p512_f32.simd_width_bits == 512
    assert p512_f32.n_vec_regs == 32
    assert p512_f32.accum_vec_regs <= 28
    assert p512_f32.b_micro_bytes <= avx512.l1_size_bytes
    assert p512_f32.a_macro_bytes <= avx512.l2_size_bytes
    assert p512_f32.b_macro_bytes <= int(avx512.detected_l3_mib * 1024 * 1024)
    assert p512_f32.mc % p512_f32.mr == 0
    assert p512_f32.nc % p512_f32.nr == 0

    p512_f64 = derive_tile_plan(avx512, dtype=np.float64)
    assert (p512_f64.mr, p512_f64.nr) == (12, 16)
    assert p512_f64.b_micro_bytes <= avx512.l1_size_bytes
    assert p512_f64.a_macro_bytes <= avx512.l2_size_bytes

    # AVX2 16 YMMs: 6x16 FP32, 6x8 FP64
    avx2 = _mock_avx2_device()
    p256_f32 = derive_tile_plan(avx2, dtype=np.float32)
    assert (p256_f32.mr, p256_f32.nr) == (6, 16)
    assert p256_f32.b_micro_bytes <= avx2.l1_size_bytes
    assert p256_f32.a_macro_bytes <= avx2.l2_size_bytes

    p256_f64 = derive_tile_plan(avx2, dtype=np.float64)
    assert (p256_f64.mr, p256_f64.nr) == (6, 8)

    # ARM NEON 32 V-regs: 8x12 FP32
    neon = _mock_neon_device()
    p_neon = derive_tile_plan(neon, dtype=np.float32)
    assert (p_neon.mr, p_neon.nr) == (8, 12)
    assert p_neon.n_vec_regs == 32

    # GPU CalibratedDevice -> shared-memory-aware work-group tiles
    gpu = _mock_gpu_device()
    p_gpu = derive_tile_plan(gpu, dtype=np.float32, target="cuda")
    assert p_gpu.wg_m == 16 and p_gpu.wg_n == 16
    assert (p_gpu.mc * p_gpu.kc + p_gpu.kc * p_gpu.nc) * 4 <= gpu.local_mem_bytes


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_a_kernel_over_a_type_variable_runs_after_pack(dtype: type) -> None:
    """The call takes the steps again for its type, each with its line (#923)."""

    @kernel
    def diagonal(b: Arr[Fin[n_d], Fin[n_d], T_f], y: Arr[Fin[n_d], T_f]):
        for i in y.dom:
            y[i] = b[i, i]

    packed = Schedule(diagonal, target="c").pack(
        diagonal.b, tile=(4, 4), micro_tile=(2, 2)
    ).compiled()
    rng = np.random.default_rng(923)
    for n in (0, 1, 5):
        b, y = rng.normal(size=(n, n)).astype(dtype), np.zeros(n, dtype)
        packed(b=b, y=y)
        np.testing.assert_array_equal(y, np.diagonal(b))

    A, B = (rng.normal(size=(9, 9)).astype(dtype) for _ in range(2))
    C = np.zeros((9, 9), dtype)
    schedule = Schedule(_gemm, target="c").pack(
        _gemm.B, tile=(8, 8), micro_tile=(4, 8), simd_width_bits=128, parallel=False
    )
    schedule.compiled()(A=A, B=B, C=C)
    np.testing.assert_allclose(C, A @ B, rtol=1e-5 if dtype == np.float32 else 1e-13)
    (spec,) = schedule.specialize({"T": dtype}).pack_specs
    assert (spec.simd_width_bits, spec.parallel) == (128, False)


def test_auto_tile_gemm_and_general_kernels() -> None:
    """Schedule.auto_tile(device) works for GEMM and non-GEMM kernels with 0 REFUTED."""
    avx512 = _mock_avx512_device()
    g32 = _gemm[np.float32]

    # Top-level lazy function and Schedule method produce equivalent tiled schedules
    s1 = auto_tile(Schedule(g32, target="c"), avx512)
    s2 = Schedule(g32, target="c").auto_tile(avx512)
    assert s1.tile_plan == s2.tile_plan
    assert s1.tile_plan.mr == 12 and s1.tile_plan.nr == 32
    assert len(s1.pack_specs) == 2
    assert all(f.status is not Status.REFUTED for f in s1.facts())

    rng = np.random.default_rng(123)
    A = rng.standard_normal((77, 65)).astype(np.float32)
    B = rng.standard_normal((65, 99)).astype(np.float32)
    C = np.full((77, 99), np.nan, dtype=np.float32)
    s2.compiled()(A=A, B=B, C=C)
    assert np.all(np.isfinite(C))
    np.testing.assert_allclose(C, A @ B, rtol=1e-4, atol=1e-4)

    # Non-GEMM kernel auto_tile
    sv = Schedule(_vec_scale, target="c").auto_tile(avx512)
    assert sv.tile_plan is not None
    assert all(f.status is not Status.REFUTED for f in sv.facts())
    x = rng.standard_normal(137).astype(np.float32)
    y = np.full_like(x, np.nan)
    sv.compiled()(x=x, y=y)
    np.testing.assert_allclose(y, x * 2.5 + 1.0, rtol=1e-6, atol=1e-6)


# }}}


# {{{ 4. evolve.legal_moves(device=...) + lazy import boundary


def test_evolve_legal_moves_guided_by_calibrated_device() -> None:
    """legal_moves(..., device=cal) seeds autotile and micro-tile moves."""
    avx512 = _mock_avx512_device()
    g32 = _gemm[np.float32]
    base = Schedule(g32, target="c")

    moves = legal_moves(base, target="cpu", include_guarded=False, device=avx512)
    assert moves, "expected legal moves"
    assert moves[0].category == "autotile"
    assert "12x32" in moves[0].name

    # Applying the top autotile move yields a verified BLIS schedule
    applied = moves[0].apply(base)
    assert all(f.status is not Status.REFUTED for f in applied.facts())
    assert applied.tile_plan is not None
    assert (applied.tile_plan.mr, applied.tile_plan.nr) == (12, 32)

    # Also proposes hardware-optimal 2D micro-tile (12, 32)
    hw_tile_moves = [m for m in moves if "12x32" in m.name and m.category == "tiling"]
    assert hw_tile_moves, "expected hardware-derived 12x32 2D tile move"
    tiled = hw_tile_moves[0].apply(base)
    assert all(f.status is not Status.REFUTED for f in tiled.facts())


def test_autotile_preserves_lazy_import_boundary() -> None:
    """Importing loopty.perf.autotile and auto_tile skips loopy/islpy/pyopencl."""
    probe = """
import sys
import loopty
from loopty import auto_tile
from loopty.perf.autotile import derive_tile_plan, TilePlan
bad = [m for m in ('loopy', 'islpy', 'pyopencl') if m in sys.modules]
assert not bad, bad
plan = derive_tile_plan('avx512_cpu')
assert plan.mr == 12 and plan.nr == 32
bad2 = [m for m in ('loopy', 'islpy', 'pyopencl') if m in sys.modules]
assert not bad2, bad2
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


# }}}
