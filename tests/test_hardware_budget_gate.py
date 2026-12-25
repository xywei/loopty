"""Tests for #861: register-spill, SMEM, L2 budget gate & ping-pong aliasing."""

from __future__ import annotations

import numpy as np
import pytest
from lanky.prelude import Complex, Real

from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.perf.budget import (
    HardwareBudgetReport,
    HardwareBudgetViolation,
    PingPongLocalPlan,
    assert_hardware_budget,
    plan_ping_pong_local,
    suggest_l2_stripe_tile,
)


@kernel
def fp64_outer_product(
    a: Arr[Fin[n], Fin[k], Real],  # noqa: F821
    b: Arr[Fin[m], Fin[k], Real],  # noqa: F821
    c: Arr[Fin[n], Fin[m], Real],  # noqa: F821
):
    for i in c.dom:
        for j in c.dom[i]:
            c[i, j] = reduce_sum(a[i, r] * b[j, r] for r in a.dom[i])


@kernel
def complex_rotation_table(
    x: Arr[Fin[n], Fin[p], Complex],  # noqa: F821
    rot: Arr[Fin[p], Fin[p], Real],  # noqa: F821
    y: Arr[Fin[n], Fin[p], Complex],  # noqa: F821
):
    for i in y.dom:
        for j in y.dom[i]:
            y[i, j] = reduce_sum(rot[j, k] * x[i, k] for k in x.dom[i])


@kernel
def simple_axpy(
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
    out: Arr[Fin[n], Real],  # noqa: F821
):
    for i in out.dom:
        out[i] = 2.0 * x[i] + y[i]


def test_hardware_budget_gate_catches_fp64_spill_and_passes_down_tiled() -> None:
    # Over-tiled FP64 outer product (unrolled 8x8 -> high FP64 register footprint)
    over_tiled = (
        Schedule(fp64_outer_product, target="opencl")
        .split(fp64_outer_product.i, 8)
        .split(fp64_outer_product.j, 8)
        .on_groups(fp64_outer_product.i.outer)
        .on_items(fp64_outer_product.j.outer)
        .unroll(fp64_outer_product.i.inner)
        .unroll(fp64_outer_product.j.inner)
    )
    with pytest.raises(HardwareBudgetViolation, match="max_regs=48") as exc_info:
        assert_hardware_budget(
            over_tiled,
            target="sm_90a",
            max_regs=48,
            max_smem_kb=48.0,
            shape_hints={"n": 256, "m": 256, "k": 64},
        )
    assert isinstance(exc_info.value, AssertionError)
    assert not exc_info.value.report.fits
    assert exc_info.value.report.est_regs > 48
    assert "VIOLATION" in exc_info.value.report.summary()

    # Lean schedule stays comfortably inside register and SMEM budgets
    lean = (
        Schedule(simple_axpy, target="opencl")
        .split(simple_axpy.i, 64)
        .on_groups(simple_axpy.i.outer)
        .on_items(simple_axpy.i.inner)
    )
    report = assert_hardware_budget(
        lean,
        target="sm_90a",
        max_regs=96,
        max_smem_kb=48.0,
        min_occupancy_pct=25.0,
        shape_hints={"n": 4096},
    )
    assert isinstance(report, HardwareBudgetReport)
    assert report.fits
    assert report.est_regs <= 96
    assert report.smem_kb <= 48.0
    assert "PASS" in report.summary()


def test_hardware_budget_gate_checks_smem_and_cpu_l2_working_set() -> None:
    # 1. CPU L2 working set: p=300 rotation table (300*300*8 = 703 KiB) > 512 KiB L2
    cpu_sched = Schedule(complex_rotation_table, target="c")
    with pytest.raises(HardwareBudgetViolation, match="max_l2_kb=512.00 KiB") as exc:
        assert_hardware_budget(
            cpu_sched,
            target="avx512_cpu",
            max_l2_kb=512.0,
            shape_hints={"n": 8, "p": 300},
        )
    assert exc.value.report.est_l2_kb is not None
    assert exc.value.report.est_l2_kb > 512.0

    # Smaller working set (p=32) fits comfortably in 512 KiB L2
    ok = assert_hardware_budget(
        cpu_sched,
        target="avx512_cpu",
        max_l2_kb=512.0,
        shape_hints={"n": 8, "p": 32},
    )
    assert ok.fits
    assert ok.est_l2_kb is not None and ok.est_l2_kb < 512.0

    # Missing shape_hints when max_l2_kb is requested fails loudly
    with pytest.raises(HardwareBudgetViolation, match="shape_hints"):
        assert_hardware_budget(cpu_sched, target="avx512_cpu", max_l2_kb=512.0)

    # L2 stripe tile suggestion
    assert suggest_l2_stripe_tile(660.0, max_l2_kb=512.0, current_tile=8) == 4
    assert suggest_l2_stripe_tile(200.0, max_l2_kb=512.0, current_tile=8) == 8


def test_ping_pong_local_aliasing_and_fallback() -> None:
    # Cyclic 8->4->2->1 M2M/L2L reduction stages at p=18 (n_deg=361 complex128 = 16 B)
    # Stage shapes: (361, 4), (361, 2), (361, 1) -> max stage = 361 * 4 * 16 = 23,104 B
    # Two aliased slots = 46,208 B = 45.125 KiB <= 48 KiB!
    stages_p18 = [(361, 4), (361, 2), (361, 1)]
    plan_ok = plan_ping_pong_local(stages_p18, np.complex128, max_smem_kb=48.0)
    assert isinstance(plan_ok, PingPongLocalPlan)
    assert plan_ok.fits_local
    assert plan_ok.dispatch_mode == "local_ping_pong"
    assert plan_ok.stage_slots == (0, 1, 0)
    assert plan_ok.total_smem_kb <= 48.0
    assert plan_ok.require_local() is plan_ok
    assert "local_ping_pong" in plan_ok.summary()

    # Larger order p=24 (n_deg=625): 2 slots * (625 * 4 * 16) = 80,000 B > 48 KiB
    stages_p24 = [(625, 4), (625, 2), (625, 1)]
    plan_big = plan_ping_pong_local(stages_p24, np.complex128, max_smem_kb=48.0)
    assert not plan_big.fits_local
    assert plan_big.dispatch_mode == "global_fallback"
    assert plan_big.savings_ratio > 1.0
    with pytest.raises(HardwareBudgetViolation, match="global_fallback"):
        plan_big.require_local()

    # Bank-conflict padding increases slot size cleanly
    plan_pad = plan_ping_pong_local(
        [(64, 8), (64, 4), (64, 2)], np.float64, max_smem_kb=48.0, pad_inner=1
    )
    assert plan_pad.padded_shapes[0] == (64, 9)
    assert plan_pad.fits_local


def test_hardware_budget_exports_in_perf_tools() -> None:
    import loopty.perf.tools as tools

    assert tools.assert_hardware_budget is assert_hardware_budget
    assert tools.plan_ping_pong_local is plan_ping_pong_local
    assert tools.HardwareBudgetViolation is HardwareBudgetViolation
    assert tools.suggest_l2_stripe_tile is suggest_l2_stripe_tile
