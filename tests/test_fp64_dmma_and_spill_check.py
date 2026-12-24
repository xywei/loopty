# ruff: noqa: F821
"""Tests for Wave-8b: FP64 Tensor-Core DMMA (8x8x4) & dynamic-register-spill detector.

Covers:
1. Checked FP64 Tensor-Core ``Schedule.mma_tile(..., dtype=np.float64)``
   (``dmma.sync.aligned.m8n8k4``, ``8x8x4`` ``double`` on ``sm_80+`` / ``sm_90a``):
   - Emits ``wmma::fragment<..., 8, 8, 4, double>``, ``wmma::mma_sync``,
     ``cp.async.cg.shared.global`` double buffering, 16B-aligned bank-conflict-free
     shared padding, and ``_loopty_ldg_d2`` (128-bit ``double2`` loads) with
     ``0 REFUTED`` obligations.
   - Reusable ``fp64_dmma_gemm_schedule`` for dense 2D and batched 3D FP64 GEMMs
     (both batched-B and Volumential-style shared-operator B).
   - Static refusals (pre-Ampere ``sm_70``, wrong tile shape, wrong accumulator
     dtype, missing divisibility, ``Real.exact``).
   - Zero-copy ``np.float64`` marshaling in ``CudaKernel.pack``.
2. Static dynamic-private-array register spill detector:
   - ``cost_model.analyze_schedule`` emits high-severity
     ``kind="dynamic_private_array_index"`` on an un-unrolled ``double acc[16]``
     register tile (even when ``128 B <= 256 B``!), and emits 0 warnings once
     the indexing loops are unrolled.
   - ``enforce_contracts([assert_zero_spills()])`` raises
     ``PerformanceContractError`` before unrolling and passes after unrolling.
"""

from __future__ import annotations

import subprocess
import sys
from collections import Counter

import numpy as np
import pytest

from loopty import (
    Arr,
    Const,
    Fin,
    IllegalCast,
    Real,
    Schedule,
    emit_code,
    kernel,
    reduce_sum,
    scratch,
)
from loopty.backends.cuda.dmma import fp64_dmma_gemm_schedule
from loopty.perf.cost_model import analyze_schedule
from loopty.verify.contracts import (
    PerformanceContractError,
    assert_isa,
    assert_zero_spills,
    enforce_contracts,
)


@kernel
def _gemm_f64(
    a: Arr[Fin[m], Fin[k], np.float64],
    b: Arr[Fin[k], Fin[n], np.float64],
    c: Arr[Fin[m], Fin[n], np.float64],
):
    for i, j in c.dom:
        c[i, j] = reduce_sum(a[i, r] * b[r, j] for r in a.dom[i])


@kernel
def _gemm_f64_nt(
    a: Arr[Fin[m], Fin[k], np.float64],
    b: Arr[Fin[n], Fin[k], np.float64],
    c: Arr[Fin[m], Fin[n], np.float64],
):
    for i, j in c.dom:
        c[i, j] = reduce_sum(a[i, r] * b[j, r] for r in a.dom[i])


@kernel
def _batched_gemm_f64_shared_op(
    a: Arr[Fin[nb], Fin[m], Fin[k], np.float64],
    op: Arr[Fin[k], Fin[n], np.float64],
    c: Arr[Fin[nb], Fin[m], Fin[n], np.float64],
):
    for bx, i, j in c.dom:
        c[bx, i, j] = reduce_sum(a[bx, i, r] * op[r, j] for r in a.dom[bx, i])


@kernel
def _batched_gemm_f64_both(
    a: Arr[Fin[nb], Fin[m], Fin[k], np.float64],
    b: Arr[Fin[nb], Fin[k], Fin[n], np.float64],
    c: Arr[Fin[nb], Fin[m], Fin[n], np.float64],
):
    for bx, i, j in c.dom:
        c[bx, i, j] = reduce_sum(a[bx, i, r] * b[bx, r, j] for r in a.dom[bx, i])


@kernel
def _gemm_f64_exact(
    a: Arr[Fin[m], Fin[k], Real.exact],
    b: Arr[Fin[k], Fin[n], Real.exact],
    c: Arr[Fin[m], Fin[n], Real.exact],
):
    for i, j in c.dom:
        c[i, j] = reduce_sum(a[i, r] * b[r, j] for r in a.dom[i])


@kernel
def _gemm_f64_f32acc(
    a: Arr[Fin[m], Fin[k], np.float64],
    b: Arr[Fin[k], Fin[n], np.float64],
    c: Arr[Fin[m], Fin[n], np.float32],
):
    for i, j in c.dom:
        c[i, j] = reduce_sum(a[i, r] * b[r, j] for r in a.dom[i])


@kernel
def _reg_tile_acc16(
    a: Arr[Fin[nb], Fin[4], Fin[k], np.float64],
    b: Arr[Fin[nb], Fin[k], Fin[4], np.float64],
    out: Arr[Fin[nb], Fin[4], Fin[4], np.float64],
    R: Const[int] = 4,
    C: Const[int] = 4,
):
    for bx in out.dom:
        acc = scratch((R, C), dtype=np.float64)
        for rc in acc.dom:
            for cc in acc.dom[rc]:
                acc[rc, cc] = reduce_sum(
                    a[bx, rc, t] * b[bx, t, cc] for t in a.dom[bx, rc]
                )
        for rc in out.dom[bx]:
            for cc in out.dom[bx, rc]:
                out[bx, rc, cc] = acc[rc, cc]


def _refuted_count(sched: Schedule) -> int:
    return Counter(f.status.value for f in sched.facts()).get("refuted", 0)


# {{{ 1. FP64 Tensor-Core DMMA (8x8x4 double)


def test_fp64_dmma_2d_dense_and_trans_b_codegen():
    """FP64 8x8x4 DMMA emits valid Hopper CUDA C with cp.async, double2, 0 REFUTED."""
    # Direct Schedule.mma_tile(..., dtype=np.float64) defaults to 8x8x4!
    sched = (
        Schedule(_gemm_f64, target="cuda:sm_90a")
        .assume(_gemm_f64.m % 8 == 0)
        .assume(_gemm_f64.n % 8 == 0)
        .assume(_gemm_f64.k % 4 == 0)
        .mma_tile(_gemm_f64.c, dtype=np.float64)
    )
    assert sched.buildable[0], sched.buildable[1]
    assert _refuted_count(sched) == 0
    wmma_facts = [f for f in sched.facts() if f.kind == "wmma-contract"]
    assert wmma_facts and all(f.status.value == "decided" for f in wmma_facts)
    assert "8x8x4 (float64->float64 on sm_90a)" in wmma_facts[0].statement

    code = emit_code(sched)
    assert "#include <mma.h>" in code
    assert "#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)" in code
    assert "wmma::fragment<wmma::matrix_a, 8, 8, 4, double, wmma::row_major>" in code
    assert (
        "wmma::fragment<wmma::matrix_b, 8, 8, 4, double, nvcuda::wmma::row_major>"
        in code
    )
    assert "wmma::fragment<wmma::accumulator, 8, 8, 4, double>" in code
    assert "wmma::load_matrix_sync" in code
    assert "wmma::mma_sync" in code
    assert "wmma::store_matrix_sync" in code
    assert "cp.async.cg.shared.global" in code
    assert "cp.async.commit_group" in code
    assert "cp.async.wait_group" in code
    assert "_loopty_ldg_d2" in code
    assert "reinterpret_cast<const double2 *>" in code
    assert "__shared__ double a_smem[2][8][6];" in code
    assert "__shared__ double b_smem[2][4][10];" in code

    # Performance contracts: DMMA ISA present and zero spills!
    report = enforce_contracts(
        sched,
        [assert_isa("dmma"), assert_zero_spills()],
        profile="hopper_gpu",
        code=code,
    )
    assert report.passed

    # Reusable helper + trans_b=True
    sched_nt = fp64_dmma_gemm_schedule(_gemm_f64_nt, trans_b=True, arch="sm_90a")
    assert sched_nt.buildable[0], sched_nt.buildable[1]
    assert _refuted_count(sched_nt) == 0
    code_nt = emit_code(sched_nt)
    assert (
        "wmma::fragment<wmma::matrix_b, 8, 8, 4, double, nvcuda::wmma::col_major>"
        in code_nt
    )
    assert "__shared__ double b_smem[2][8][6];" in code_nt


def test_fp64_dmma_batched_gemm_and_shared_operator():
    """fp64_dmma_gemm_schedule lowers 3D batched & Volumential shared-op GEMMs."""
    s_shared = fp64_dmma_gemm_schedule(
        _batched_gemm_f64_shared_op, arch="sm_90a"
    )
    assert s_shared.buildable[0], s_shared.buildable[1]
    assert _refuted_count(s_shared) == 0
    code_shared = emit_code(s_shared)
    assert "blockIdx.z" in code_shared  # batch mapped to g.2
    assert "wmma::mma_sync" in code_shared
    assert "_loopty_wmma_f64_nn_8x8x4_kloop(" in code_shared

    s_both = fp64_dmma_gemm_schedule(_batched_gemm_f64_both, arch="sm_80")
    assert s_both.buildable[0], s_both.buildable[1]
    assert _refuted_count(s_both) == 0
    code_both = emit_code(s_both)
    assert "blockIdx.z" in code_both
    assert "wmma::mma_sync" in code_both


def test_fp64_dmma_contract_refusals_and_cuda_executor_pack():
    """FP64 DMMA refuses invalid SM/shape/acc/divisibility and packs float64."""
    from loopty.backends.cuda.executor import (
        ArrayView,
        CudaKernel,
        _arguments,
        _signature,
    )
    from loopty.verify.isl_reading import declining

    # Pre-Ampere sm_70 lacks FP64 DMMA
    with pytest.raises(ValueError, match="sm_80"):
        fp64_dmma_gemm_schedule(_gemm_f64, arch="sm_70")

    # Wrong tile shape (16x16x16) for float64
    with pytest.raises(ValueError, match="8x8x4"):
        (
            Schedule(_gemm_f64, target="cuda:sm_90a")
            .assume(_gemm_f64.m % 16 == 0)
            .assume(_gemm_f64.n % 16 == 0)
            .assume(_gemm_f64.k % 16 == 0)
            .mma_tile(_gemm_f64.c, m=16, n=16, k=16, dtype=np.float64)
        )

    # Wrong accumulator dtype (float32 instead of float64)
    with pytest.raises(ValueError, match="float64"):
        (
            Schedule(_gemm_f64_f32acc, target="cuda:sm_90a")
            .assume(_gemm_f64_f32acc.m % 8 == 0)
            .assume(_gemm_f64_f32acc.n % 8 == 0)
            .assume(_gemm_f64_f32acc.k % 4 == 0)
            .mma_tile(_gemm_f64_f32acc.c, m=8, n=8, k=4, dtype=np.float64)
        )

    # Missing divisibility assumption
    with pytest.raises(IllegalCast):
        Schedule(_gemm_f64, target="cuda:sm_90a").mma_tile(
            _gemm_f64.c, dtype=np.float64
        )

    # Exact floating-point reduction refused
    with pytest.raises(IllegalCast):
        (
            Schedule(_gemm_f64_exact, target="cuda:sm_90a")
            .assume(_gemm_f64_exact.m % 8 == 0)
            .assume(_gemm_f64_exact.n % 8 == 0)
            .assume(_gemm_f64_exact.k % 4 == 0)
            .mma_tile(_gemm_f64_exact.c, dtype=np.float64)
        )

    # Verify zero-copy float64 marshaling in CudaKernel.pack
    sched = fp64_dmma_gemm_schedule(_gemm_f64, arch="sm_90a")
    t_unit = sched._code
    ck = object.__new__(CudaKernel)
    ck.t_unit = t_unit
    ck.name = t_unit.default_entrypoint.name
    ck.arguments = _arguments(t_unit.default_entrypoint)
    with declining():
        ck.signature = _signature(t_unit, ck.name, ck.arguments)

    views = {
        "a": ArrayView(0x1000, (64, 32), (32, 1), 8, "f", True, 0),
        "b": ArrayView(0x2000, (32, 64), (64, 1), 8, "f", True, 0),
        "c": ArrayView(0x3000, (64, 64), (64, 1), 8, "f", False, 0),
    }
    packed = ck.pack(views, {}, device=0)
    assert packed.sizes == {"m": 64, "k": 32, "n": 64}
    by_name = dict(zip(ck.signature, packed.values, strict=True))
    assert by_name["a"] == np.uint64(0x1000)
    assert by_name["b"] == np.uint64(0x2000)
    assert by_name["c"] == np.uint64(0x3000)


# }}}


# {{{ 2. Static dynamic-private-array register spill detector


def test_dynamic_private_array_index_spill_warning_and_unroll_fix():
    """Un-unrolled double acc[16] triggers dynamic_private_array_index."""
    spec = _reg_tile_acc16.specialize(R=4, C=4)

    # Un-unrolled: acc[rc, cc] (16 * 8 = 128 B <= 256 B!) is indexed by
    # non-unrolled loops rc and cc -> silent local stack spill on every FMA!
    sched_spill = (
        Schedule(spec, target="cuda:sm_90a")
        .split(spec.bx, 32)
        .on_groups(spec.bx.outer)
        .on_items(spec.bx.inner)
    )
    assert sched_spill.buildable[0], sched_spill.buildable[1]
    cm_spill = analyze_schedule(sched_spill, device="hopper_gpu")
    assert cm_spill.private_mem_bytes == 128  # <= 256 B, so byte check alone misses it!
    dyn_warns = [
        w for w in cm_spill.warnings if w.kind == "dynamic_private_array_index"
    ]
    assert len(dyn_warns) == 1
    assert dyn_warns[0].severity == "high"
    assert dyn_warns[0].code == "DYNAMIC_PRIVATE_ARRAY_INDEX"
    assert "acc" in dyn_warns[0].summary
    assert ".unroll" in dyn_warns[0].suggestion

    # assert_zero_spills() MUST fail loudly at compile time!
    with pytest.raises(PerformanceContractError, match="dynamic_private_array_index"):
        enforce_contracts(
            sched_spill,
            [assert_zero_spills(max_private_bytes=256)],
            profile="hopper_gpu",
        )

    # Unroll both indexing loops (acc fill and out store) -> 0 spill warnings!
    sched_clean = (
        sched_spill.unroll(spec.acc.rc)
        .unroll(spec.acc.cc)
        .unroll(spec.out.rc)
        .unroll(spec.out.cc)
    )
    assert sched_clean.buildable[0], sched_clean.buildable[1]
    cm_clean = analyze_schedule(sched_clean, device="hopper_gpu")
    dyn_warns_clean = [
        w for w in cm_clean.warnings if w.kind == "dynamic_private_array_index"
    ]
    assert dyn_warns_clean == []

    # assert_zero_spills() now passes cleanly!
    rep = enforce_contracts(
        sched_clean,
        [assert_zero_spills(max_private_bytes=256)],
        profile="hopper_gpu",
    )
    assert rep.passed


def test_lazy_export_fp64_dmma_no_eager_loopy():
    """Importing fp64_dmma_gemm_schedule from loopty.backends.cuda.dmma loads no
    loopy/islpy."""
    probe = """import sys
import loopty
from loopty.backends.cuda.dmma import fp64_dmma_gemm_schedule
assert callable(fp64_dmma_gemm_schedule)
bad = [m for m in ('loopy', 'islpy', 'pyopencl') if m in sys.modules]
assert not bad, bad
"""
    subprocess.run([sys.executable, "-c", probe], check=True)


# }}}
