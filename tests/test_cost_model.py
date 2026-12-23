"""Tests for static analytical cost/occupancy model, warnings, and ranking."""

from __future__ import annotations

import functools
import warnings
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
from lanky.prelude import Real

from loopty import (
    Arr,
    Const,
    Fin,
    PerformanceWarning,
    Ragged,
    Schedule,
    kernel,
    reduce_sum,
    scratch,
)
from loopty.backends.compiled import Compiled
from loopty.perf.cost_model import (
    PERF_WARNINGS_ENV,
    emit_perf_warnings_for_kernel,
)
from loopty.perf.tools import (
    CostModelReport,
    DeviceProfile,
    PerfDiagnostic,
    analyze_schedule,
    assert_perf_budget,
    clear_tune_cache,
    inspect,
    rank_schedules,
    tune,
)


@dataclass(frozen=True)
class _MockCLDevice:
    name: str
    type: int
    local_mem_size: int
    max_work_group_size: int
    max_compute_units: int
    vendor: str = "MockVendor"
    version: str = "OpenCL 3.0"
    driver_version: str = "1.0"
    preferred_work_group_size_multiple: int = 32


class _MockCLContext:
    def __init__(self, device: _MockCLDevice) -> None:
        self.devices = [device]


class _MockCLQueue:
    def __init__(self, device: _MockCLDevice) -> None:
        self.device = device
        self.context = _MockCLContext(device)


# {{{ Synthetic kernels modelling real Volumential & GPU schedule patterns


@kernel
def _axpy(
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = 2.0 * x[i] + y[i]


@kernel
def _mat_scale_2d(
    A: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    B: Arr[Fin[n], Fin[m], Real],  # noqa: F821
):
    for i in B.dom:
        for j in B.dom[i]:
            B[i, j] = 2.0 * A[i, j] + 1.0


@kernel
def _matvec_t(
    A: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[m], Real],  # noqa: F821
):
    for j in y.dom:
        y[j] = reduce_sum(A[i, j] * x[i] for i in x.dom)


# Regression model (a): 1-WG-per-box / per-item private-scratch list1 kernel
@kernel
def _list1_high_private(
    src: Arr[Fin[n_sboxes], Fin[n_q], Real],  # noqa: F821
    K: Arr[Fin[n_q], Fin[n_q], Real],  # noqa: F821
    col: Arr[Fin[n_tboxes], Ragged, Fin[n_sboxes]],  # noqa: F821
    out: Arr[Fin[n_tboxes], Fin[n_q], Real],  # noqa: F821
    n_q: Const[int] = 64,
):
    for ti in out.dom:
        y_t = scratch((n_q,), dtype=Real)
        for p in col.dom[ti]:
            x_s = scratch((n_q,), dtype=Real)
            for s in x_s.dom:
                x_s[s] = src[col[ti, p], s]
            for q in y_t.dom:
                y_t[q] += reduce_sum(K[q, s] * x_s[s] for s in x_s.dom)
        for q in out.dom[ti]:
            out[ti, q] = y_t[q]


# Clean flat CSR alternative: 1 work-item per target DOF, coalesced across q
@kernel
def _list1_flat_csr(
    src: Arr[Fin[n_sboxes], Fin[n_q], Real],  # noqa: F821
    K: Arr[Fin[n_q], Fin[n_q], Real],  # noqa: F821
    col: Arr[Fin[n_tboxes], Ragged, Fin[n_sboxes]],  # noqa: F821
    out: Arr[Fin[n_tboxes], Fin[n_q], Real],  # noqa: F821
    n_q: Const[int] = 64,
):
    for ti in out.dom:
        for q in out.dom[ti]:
            out[ti, q] = reduce_sum(
                K[s, q] * src[col[ti, p], s]
                for p in col.dom[ti]
                for s in src.dom[0]
            )


# Regression model (b): bloated __local shrinking contraction (3D DMK signature)
@kernel
def _local_contraction(
    src: Arr[Fin[nb], Fin[m], Real],  # noqa: F821
    out: Arr[Fin[nb], Fin[m], Real],  # noqa: F821
    m: Const[int] = 4096,
):
    for b in out.dom:
        buf = scratch((m,), dtype=Real, memory="local")
        for j in buf.dom:
            buf[j] = src[b, j] * 2.0
        for j in out.dom[b]:
            out[b, j] = buf[j] + 1.0


# Kernel with barriers inside an inner sequential loop
@kernel
def _loop_barriers_kernel(
    src: Arr[Fin[nb], Fin[32], Fin[64], Real],  # noqa: F821
    out: Arr[Fin[nb], Fin[32], Real],  # noqa: F821
):
    for b in out.dom:
        for k in out.dom[b]:
            out[b, k] = reduce_sum(src[b, k, j] for j in src.dom[b, k])


@kernel
def _row_reduce(
    x: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = reduce_sum(x[i, j] for j in x.dom[i])


@kernel
def _vec_c_tune(
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
    out: Arr[Fin[n], Real],  # noqa: F821
):
    for i in out.dom:
        out[i] = 2.0 * x[i] + y[i]


# }}}


# {{{ 1. Device profiles & exports


def test_device_profiles_and_exports() -> None:
    import loopty.backends.compiled
    import loopty.backends.device_contract
    import loopty.perf.cost_model

    assert loopty.PerformanceWarning is PerformanceWarning
    assert loopty.perf.tools.PerformanceWarning is PerformanceWarning
    assert loopty.backends.compiled.PerformanceWarning is PerformanceWarning
    assert loopty.backends.device_contract.PerformanceWarning is PerformanceWarning
    assert loopty.perf.cost_model.PerformanceWarning is PerformanceWarning

    gpu = DeviceProfile.preset("generic_gpu")
    assert gpu.kind == "gpu"
    assert gpu.local_mem_bytes == 48 * 1024
    assert gpu.registers_per_sm == 65536
    assert gpu.max_threads_per_sm == 2048
    assert gpu.warp_size == 32
    assert gpu.bandwidth_gb_s == pytest.approx(1500.0)
    assert gpu.peak_fp64_gflops == pytest.approx(10000.0)

    hopper = DeviceProfile.preset("hopper_gpu")
    assert hopper.kind == "gpu"
    assert hopper.local_mem_bytes == 228 * 1024
    assert hopper.bandwidth_gb_s == pytest.approx(3350.0)

    h200 = DeviceProfile.preset("h200_sxm")
    assert h200.kind == "gpu"
    assert h200.local_mem_bytes == 228 * 1024
    assert h200.bandwidth_gb_s == pytest.approx(4800.0)

    cpu = DeviceProfile.preset("generic_cpu")
    assert cpu.kind == "cpu"

    with pytest.raises(ValueError, match="unknown DeviceProfile preset"):
        DeviceProfile.preset("quantum_tpu")

    mock_gpu = _MockCLDevice(
        name="Mock GPU 96K",
        type=4,  # CL_DEVICE_TYPE_GPU
        local_mem_size=98304,
        max_work_group_size=1024,
        max_compute_units=80,
        preferred_work_group_size_multiple=64,
    )
    prof_gpu = DeviceProfile.from_opencl_device(mock_gpu)
    assert prof_gpu.name == "Mock GPU 96K"
    assert prof_gpu.kind == "gpu"
    assert prof_gpu.local_mem_bytes == 98304
    assert prof_gpu.max_wg_size == 1024
    assert prof_gpu.compute_units == 80
    assert prof_gpu.warp_size == 64

    # Queue and Context unwrap cleanly too.
    assert DeviceProfile.from_opencl_device(_MockCLQueue(mock_gpu)) == prof_gpu
    assert DeviceProfile.from_opencl_device(_MockCLContext(mock_gpu)) == prof_gpu

    mock_cpu = _MockCLDevice(
        name="PoCL CPU",
        type=2,  # CL_DEVICE_TYPE_CPU
        local_mem_size=32768,
        max_work_group_size=4096,
        max_compute_units=16,
    )
    prof_cpu = DeviceProfile.from_opencl_device(mock_cpu)
    assert prof_cpu.kind == "cpu"
    assert prof_cpu.compute_units == 16


# }}}


# {{{ 2. Real Volumential regression (a): REGISTER_SPILL_RISK vs flat CSR


def test_register_spill_risk_and_ranking_vs_flat_csr() -> None:
    spec_heavy = _list1_high_private.specialize(n_q=64)
    sched_heavy = (
        Schedule(spec_heavy, target="opencl")
        .split(spec_heavy.ti, 64)
        .on_groups(spec_heavy.ti.outer)
        .on_items(spec_heavy.ti.inner)
    )

    spec_flat = _list1_flat_csr.specialize(n_q=64)
    sched_flat = (
        Schedule(spec_flat, target="opencl")
        .on_groups(spec_flat.ti)
        .on_items(spec_flat.q)
    )

    rep_heavy = analyze_schedule(sched_heavy, device="generic_gpu")
    assert isinstance(rep_heavy, CostModelReport)
    assert rep_heavy.buildable is True
    assert rep_heavy.private_mem_bytes == 2 * 64 * 8  # y_t[64] + x_s[64] = 1024 B
    assert rep_heavy.estimated_registers_per_item > 128
    assert "REGISTER_SPILL_RISK" in rep_heavy.warning_codes()
    spill_diag = next(
        w for w in rep_heavy.warnings if w.code == "REGISTER_SPILL_RISK"
    )
    assert isinstance(spill_diag, PerfDiagnostic)
    assert spill_diag.severity == "high"

    rep_flat = analyze_schedule(sched_flat, device="generic_gpu")
    assert rep_flat.buildable is True
    assert rep_flat.wg_size == 64
    assert rep_flat.private_mem_bytes <= 16
    assert rep_flat.estimated_registers_per_item <= 64
    assert "REGISTER_SPILL_RISK" not in rep_flat.warning_codes()
    assert rep_flat.coalesced_global_writes >= 1
    assert rep_flat.strided_global_writes == 0

    ranked = rank_schedules(
        {
            "high_private_box": sched_heavy,
            "flat_csr": sched_flat,
        },
        device="generic_gpu",
    )
    assert ranked[0][0] == "flat_csr"
    assert ranked[1][0] == "high_private_box"
    assert ranked[0][1].score > ranked[1][1].score * 2.0


# }}}


# {{{ 3. Real Volumential regression (b): LOW_OCCUPANCY_LOCAL_MEM


def test_bloated_local_mem_triggers_low_occupancy_and_device_sensitivity() -> None:
    spec_bloated = _local_contraction.specialize(m=4096)  # 4096 * 8 = 32768 B
    sched_bloated = (
        Schedule(spec_bloated, target="opencl")
        .on_groups(spec_bloated.b)
        .split(spec_bloated.j[0], 64)
        .split(spec_bloated.j[1], 64)
        .on_items(spec_bloated.j[0].inner, spec_bloated.j[1].inner)
    )

    spec_compact = _local_contraction.specialize(m=64)  # 64 * 8 = 512 B
    sched_compact = (
        Schedule(spec_compact, target="opencl")
        .on_groups(spec_compact.b)
        .on_items(spec_compact.j[0], spec_compact.j[1])
    )

    rep_bloated = analyze_schedule(sched_bloated, device="generic_gpu")
    assert rep_bloated.wg_size == 64
    assert rep_bloated.local_mem_bytes == 32768
    assert rep_bloated.estimated_wgs_per_sm == 1  # 49152 // 32768 == 1
    assert rep_bloated.estimated_occupancy_pct is not None
    assert rep_bloated.estimated_occupancy_pct < 25.0
    assert "LOW_OCCUPANCY_LOCAL_MEM" in rep_bloated.warning_codes()
    loc_diag = next(
        w for w in rep_bloated.warnings if w.code == "LOW_OCCUPANCY_LOCAL_MEM"
    )
    assert loc_diag.severity == "high"

    # On Hopper (228 KiB SRAM), the exact same 32 KiB tile fits 7 WGs/SM!
    rep_hopper = analyze_schedule(sched_bloated, device="hopper_gpu")
    assert rep_hopper.estimated_wgs_per_sm == 7

    rep_compact = analyze_schedule(sched_compact, device="generic_gpu")
    assert rep_compact.local_mem_bytes == 512
    assert rep_compact.estimated_occupancy_pct == pytest.approx(100.0)
    assert "LOW_OCCUPANCY_LOCAL_MEM" not in rep_compact.warning_codes()

    ranked = rank_schedules(
        [("bloated_local", sched_bloated), ("compact_local", sched_compact)],
        device="generic_gpu",
    )
    assert ranked[0][0] == "compact_local"
    assert ranked[0][1].score > ranked[1][1].score


# }}}


# {{{ 4. Coalescing: UNCOALESCED_GLOBAL_ACCESS


def test_transposed_l0_triggers_uncoalesced_global_access() -> None:
    # Coalesced: l.0 on j (innermost dimension of row-major A[i, j], B[i, j])
    sched_coal = (
        Schedule(_mat_scale_2d, target="opencl")
        .on_groups(_mat_scale_2d.i)
        .split(_mat_scale_2d.j, 64)
        .on_items(_mat_scale_2d.j.inner)
    )
    # Transposed / strided: l.0 on i (outer dimension of row-major A[i, j], B[i, j])
    sched_strided = (
        Schedule(_mat_scale_2d, target="opencl")
        .split(_mat_scale_2d.i, 64)
        .on_groups(_mat_scale_2d.i.outer)
        .on_items(_mat_scale_2d.i.inner)
    )

    rep_coal = analyze_schedule(sched_coal, device="generic_gpu")
    assert rep_coal.coalesced_global_reads == 1
    assert rep_coal.strided_global_reads == 0
    assert rep_coal.coalesced_global_writes == 1
    assert rep_coal.strided_global_writes == 0
    assert "UNCOALESCED_GLOBAL_ACCESS" not in rep_coal.warning_codes()

    rep_strided = analyze_schedule(sched_strided, device="generic_gpu")
    assert rep_strided.strided_global_reads == 1
    assert rep_strided.strided_global_writes == 1
    assert rep_strided.coalesced_global_reads == 0
    assert rep_strided.coalesced_global_writes == 0
    assert "UNCOALESCED_GLOBAL_ACCESS" in rep_strided.warning_codes()
    diag = next(
        w for w in rep_strided.warnings if w.code == "UNCOALESCED_GLOBAL_ACCESS"
    )
    assert diag.severity == "high"

    ranked = rank_schedules(
        {"strided": sched_strided, "coalesced": sched_coal},
        device="generic_gpu",
    )
    assert ranked[0][0] == "coalesced"
    assert ranked[0][1].score > ranked[1][1].score * 2.0


# }}}


# {{{ 5. Small work-group & Excessive barriers & Unbuildable schedules


def test_small_work_group_on_gpu_vs_cpu() -> None:
    sched_small = (
        Schedule(_axpy, target="opencl")
        .split(_axpy.i, 8)
        .on_groups(_axpy.i.outer)
        .on_items(_axpy.i.inner)
    )
    sched_good = (
        Schedule(_axpy, target="opencl")
        .split(_axpy.i, 64)
        .on_groups(_axpy.i.outer)
        .on_items(_axpy.i.inner)
    )
    sched_g_only = Schedule(_axpy, target="opencl").on_groups(_axpy.i)

    rep_small = analyze_schedule(sched_small, device="generic_gpu")
    assert rep_small.wg_size == 8
    assert "SMALL_WORK_GROUP" in rep_small.warning_codes()
    assert rep_small.estimated_occupancy_pct is not None
    assert rep_small.estimated_occupancy_pct < 20.0

    rep_g_only = analyze_schedule(sched_g_only, device="generic_gpu")
    assert rep_g_only.wg_size == 1
    assert "SMALL_WORK_GROUP" in rep_g_only.warning_codes()

    rep_good = analyze_schedule(sched_good, device="generic_gpu")
    assert rep_good.wg_size == 64
    assert rep_good.estimated_occupancy_pct == pytest.approx(100.0)
    assert "SMALL_WORK_GROUP" not in rep_good.warning_codes()
    assert rep_good.warnings == ()

    # CPU device does NOT emit GPU SMALL_WORK_GROUP warning.
    rep_cpu = analyze_schedule(sched_small, device="generic_cpu")
    assert "SMALL_WORK_GROUP" not in rep_cpu.warning_codes()

    ranked = rank_schedules(
        [("wg1", sched_g_only), ("wg8", sched_small), ("wg64", sched_good)],
        device="generic_gpu",
    )
    assert [name for name, _ in ranked] == ["wg64", "wg8", "wg1"]


def test_excessive_barriers_in_inner_loop_vs_parallel_reduce() -> None:
    sched_loop_bar = (
        Schedule(_loop_barriers_kernel, target="opencl")
        .on_groups(_loop_barriers_kernel.b)
        .parallel_reduce(_loop_barriers_kernel.j, width=64)
    )
    rep_bar = analyze_schedule(sched_loop_bar, device="generic_gpu")
    assert rep_bar.barrier_count >= 6
    assert "EXCESSIVE_BARRIERS" in rep_bar.warning_codes()

    # Outer tree reduction (barriers outside sequential loops) is not penalized
    # as EXCESSIVE_BARRIERS.
    sched_pr = (
        Schedule(_row_reduce, target="opencl")
        .on_groups(_row_reduce.i)
        .parallel_reduce(_row_reduce.j, width=64)
    )
    rep_pr = analyze_schedule(sched_pr, device="generic_gpu")
    assert rep_pr.barrier_count >= 6
    assert "EXCESSIVE_BARRIERS" not in rep_pr.warning_codes()


def test_roofline_metrics_and_shape_hints() -> None:
    sched_axpy = (
        Schedule(_axpy, target="opencl")
        .split(_axpy.i, 64)
        .on_groups(_axpy.i.outer)
        .on_items(_axpy.i.inner)
    )
    rep = analyze_schedule(sched_axpy, device="generic_gpu")
    assert rep.estimated_flops_per_wg == pytest.approx(128.0)
    assert rep.estimated_global_bytes_per_wg == pytest.approx(1536.0)
    assert rep.arithmetic_intensity == pytest.approx(128.0 / 1536.0)

    sched_mv = (
        Schedule(_matvec_t, target="opencl")
        .split(_matvec_t.j, 64)
        .on_groups(_matvec_t.j.outer)
        .on_items(_matvec_t.j.inner)
    )
    rep_sym = analyze_schedule(sched_mv, device="generic_gpu")
    assert rep_sym.estimated_flops_per_wg is None  # n is symbolic

    rep_hint = analyze_schedule(
        sched_mv, device="generic_gpu", shape_hints={"n": 128, "m": 128}
    )
    assert rep_hint.estimated_flops_per_wg == pytest.approx(64 * 128 * 2.0)
    assert rep_hint.estimated_global_bytes_per_wg is not None
    assert rep_hint.estimated_global_bytes_per_wg > 0
    assert rep_hint.arithmetic_intensity is not None
    assert rep_hint.arithmetic_intensity > 0


def test_rank_schedules_puts_unbuildable_last() -> None:
    sched_good = (
        Schedule(_axpy, target="opencl")
        .split(_axpy.i, 64)
        .on_groups(_axpy.i.outer)
        .on_items(_axpy.i.inner)
    )
    sched_small = (
        Schedule(_axpy, target="opencl")
        .split(_axpy.i, 8)
        .on_groups(_axpy.i.outer)
        .on_items(_axpy.i.inner)
    )
    # Build an explicitly unbuildable schedule (symbolic local scratchpad row)
    from test_movement import scale as mv_scale

    s_unbuildable = Schedule(mv_scale, target="opencl")
    plan = s_unbuildable.storage(
        s_unbuildable.part(mv_scale.y.read(mv_scale.x), over=(mv_scale.i, mv_scale.t))
    )
    src = plan.stage(name="input", memory="global")
    plan.stage(name="cache", source=src, memory="local", at=(mv_scale.i,))
    sched_unbuildable = s_unbuildable.materialize(plan)
    assert not sched_unbuildable.buildable[0]

    ranked = rank_schedules(
        {
            "unbuildable": sched_unbuildable,
            "broken_obj": object(),
            "wg8": sched_small,
            "wg64": sched_good,
        },
        device="generic_gpu",
    )
    assert [name for name, _ in ranked[:2]] == ["wg64", "wg8"]
    assert all(not rep.buildable for _, rep in ranked[2:])
    assert all(rep.score == float("-inf") for _, rep in ranked[2:])
    assert all(
        "UNBUILDABLE_SCHEDULE" in rep.warning_codes() for _, rep in ranked[2:]
    )


# }}}


# {{{ 6. assert_perf_budget


def test_assert_perf_budget_passes_and_fails_clearly() -> None:
    sched_clean = (
        Schedule(_axpy, target="opencl")
        .split(_axpy.i, 64)
        .on_groups(_axpy.i.outer)
        .on_items(_axpy.i.inner)
    )
    rep = assert_perf_budget(
        sched_clean,
        max_local_bytes=0,
        max_private_bytes=64,
        min_occupancy_pct=75.0,
        max_strided_reads=0,
        max_strided_writes=0,
        allow_warnings=False,
        device="generic_gpu",
    )
    assert isinstance(rep, CostModelReport)
    assert rep.estimated_occupancy_pct == pytest.approx(100.0)

    # Violating private memory & occupancy & strided reads
    spec_heavy = _list1_high_private.specialize(n_q=64)
    sched_heavy = (
        Schedule(spec_heavy, target="opencl")
        .split(spec_heavy.ti, 64)
        .on_groups(spec_heavy.ti.outer)
        .on_items(spec_heavy.ti.inner)
    )
    with pytest.raises(AssertionError) as exc_info:
        assert_perf_budget(
            sched_heavy,
            max_private_bytes=256,
            allow_warnings=False,
            device="generic_gpu",
        )
    msg = str(exc_info.value)
    assert "__private memory" in msg
    assert "REGISTER_SPILL_RISK" in msg

    sched_strided = (
        Schedule(_mat_scale_2d, target="opencl")
        .split(_mat_scale_2d.i, 64)
        .on_groups(_mat_scale_2d.i.outer)
        .on_items(_mat_scale_2d.i.inner)
    )
    with pytest.raises(AssertionError, match="strided global reads"):
        assert_perf_budget(
            sched_strided,
            max_strided_reads=0,
            device="generic_gpu",
        )


# }}}


# {{{ 7. Automatic compiler PerformanceWarnings & LOOPTY_NO_PERF_WARNINGS=1


def test_compiler_perf_warnings_and_suppression(monkeypatch) -> None:
    monkeypatch.delenv(PERF_WARNINGS_ENV, raising=False)

    sched_small = (
        Schedule(_axpy, target="opencl")
        .split(_axpy.i, 8)
        .on_groups(_axpy.i.outer)
        .on_items(_axpy.i.inner)
    )
    sched_clean = (
        Schedule(_axpy, target="opencl")
        .split(_axpy.i, 64)
        .on_groups(_axpy.i.outer)
        .on_items(_axpy.i.inner)
    )

    mock_gpu = _MockCLDevice(
        name="MockGPU",
        type=4,
        local_mem_size=49152,
        max_work_group_size=1024,
        max_compute_units=64,
    )
    mock_cpu = _MockCLDevice(
        name="MockCPU",
        type=2,
        local_mem_size=32768,
        max_work_group_size=1024,
        max_compute_units=8,
    )

    # Emits PerformanceWarning for high-severity GPU cliff
    with pytest.warns(PerformanceWarning, match="SMALL_WORK_GROUP"):
        emit_perf_warnings_for_kernel(
            sched_small.kernel,
            target="opencl",
            device=mock_gpu,
            kernel_name="_axpy",
        )

    # Clean GPU schedule emits zero warnings
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always", PerformanceWarning)
        emit_perf_warnings_for_kernel(
            sched_clean.kernel,
            target="opencl",
            device=mock_gpu,
            kernel_name="_axpy",
        )
    assert not [w for w in rec if issubclass(w.category, PerformanceWarning)]

    # CPU OpenCL device emits zero GPU-cliff warnings
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always", PerformanceWarning)
        emit_perf_warnings_for_kernel(
            sched_small.kernel,
            target="opencl",
            device=mock_cpu,
            kernel_name="_axpy",
        )
    assert not [w for w in rec if issubclass(w.category, PerformanceWarning)]

    # LOOPTY_NO_PERF_WARNINGS=1 suppresses warnings completely
    monkeypatch.setenv(PERF_WARNINGS_ENV, "1")
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always", PerformanceWarning)
        emit_perf_warnings_for_kernel(
            sched_small.kernel,
            target="opencl",
            device=mock_gpu,
            kernel_name="_axpy",
        )
    assert not [w for w in rec if issubclass(w.category, PerformanceWarning)]


def test_compiled_init_emits_perf_warning_once_per_core(monkeypatch) -> None:
    """Compiled.__init__ warns once on fresh OpenCL GPU core, never on cache hit."""
    monkeypatch.delenv(PERF_WARNINGS_ENV, raising=False)
    mock_gpu = _MockCLDevice(
        name="MockGPU-Compiled",
        type=4,
        local_mem_size=49152,
        max_work_group_size=1024,
        max_compute_units=64,
    )
    mock_queue = _MockCLQueue(mock_gpu)

    sched_strided = (
        Schedule(_mat_scale_2d, target="opencl")
        .split(_mat_scale_2d.i, 64)
        .on_groups(_mat_scale_2d.i.outer)
        .on_items(_mat_scale_2d.i.inner)
    )

    # Patch Compiled._build and kernel.executor so Compiled.__init__ runs the
    # full core-creation & context-cache path without needing a physical GPU.
    fake_executor = SimpleNamespace()
    monkeypatch.setattr(Compiled, "_build", lambda self, ex: None)

    import loopty.backends.executor as exec_mod
    import loopty.backends.lower as lower_mod

    monkeypatch.setattr(lower_mod, "require_pyopencl", lambda knl: None)

    def _patched_for_device(knl, lowering, device):
        class _KernelProxy:
            def __getattr__(self, name):
                return getattr(knl, name)

            def executor(self, ctx):
                return fake_executor

        return _KernelProxy()

    monkeypatch.setattr(exec_mod, "for_device", _patched_for_device)

    # First compile on mock_queue -> fresh_core=True -> emits PerformanceWarning!
    with pytest.warns(PerformanceWarning, match="UNCOALESCED_GLOBAL_ACCESS"):
        Compiled(sched_strided, mock_queue)

    # Second compile on the SAME context -> cache hit -> NO warning!
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always", PerformanceWarning)
        Compiled(sched_strided, mock_queue)
    assert not [w for w in rec if issubclass(w.category, PerformanceWarning)]

    # Fresh context with LOOPTY_NO_PERF_WARNINGS=1 -> suppressed!
    monkeypatch.setenv(PERF_WARNINGS_ENV, "1")
    fresh_queue = _MockCLQueue(mock_gpu)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always", PerformanceWarning)
        Compiled(sched_strided, fresh_queue)
    assert not [w for w in rec if issubclass(w.category, PerformanceWarning)]


# }}}


# {{{ 8. Integration with loopty.perf.tools.inspect & loopty.perf.tools.tune


def test_inspect_includes_cost_model_and_formatted_summary() -> None:
    sched_strided = (
        Schedule(_mat_scale_2d, target="opencl")
        .split(_mat_scale_2d.i, 64)
        .on_groups(_mat_scale_2d.i.outer)
        .on_items(_mat_scale_2d.i.inner)
    )
    rep = inspect(sched_strided)
    assert rep.cost_model is not None
    assert isinstance(rep.cost_model, CostModelReport)
    assert rep.cost_model.wg_size == 64
    assert rep.cost_model.strided_global_reads == 1
    assert "UNCOALESCED_GLOBAL_ACCESS" in rep.cost_model.warning_codes()
    assert rep.local_mem_bytes == rep.cost_model.local_mem_bytes
    assert rep.private_mem_bytes == rep.cost_model.private_mem_bytes

    text = str(rep)
    assert "Cost model (" in text
    assert "Global coalescing:" in text
    assert "UNCOALESCED_GLOBAL_ACCESS" in text


def test_tune_cost_model_preranking_and_top_k_pruning() -> None:
    clear_tune_cache()
    rng = np.random.default_rng(42)
    x = rng.standard_normal(512)
    y = rng.standard_normal(512)
    out = np.zeros(512)

    base = Schedule(_vec_c_tune, target="c")

    def factory(s: Schedule, tile: int) -> Schedule:
        return s.split(_vec_c_tune.i, tile)

    res = tune(
        functools.partial(factory, base),
        {"x": x, "y": y, "out": out},
        candidates={"tile": [8, 16, 32, 64]},
        warmup=0,
        repeat=2,
        use_cache=False,
        use_cost_model=True,
        top_k=2,
    )
    ok_entries = [e for e in res.entries if e.status == "ok"]
    pruned_entries = [e for e in res.entries if e.status == "pruned"]
    assert len(ok_entries) == 2
    assert len(pruned_entries) == 2
    assert all(e.predicted_score is not None for e in res.entries)
    assert all(e.median_ms is None for e in pruned_entries)
    assert res.best_ms is not None

    # Disabling cost model with top_k=2 takes first 2 candidates cleanly.
    res_no_cm = tune(
        functools.partial(factory, base),
        {"x": x, "y": y, "out": out},
        candidates={"tile": [8, 16, 32, 64]},
        warmup=0,
        repeat=2,
        use_cache=False,
        use_cost_model=False,
        top_k=2,
    )
    ok_tiles = [e.params["tile"] for e in res_no_cm.entries if e.status == "ok"]
    assert ok_tiles == [8, 16]
    assert all(e.predicted_score is None for e in res_no_cm.entries)

    with pytest.raises(ValueError, match="top_k"):
        tune(
            functools.partial(factory, base),
            {"x": x, "y": y, "out": out},
            candidates={"tile": [8, 16]},
            top_k=0,
            use_cache=False,
        )


# }}}
