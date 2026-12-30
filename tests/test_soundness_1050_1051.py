# ruff: noqa: F821
"""Regression tests for soundness issues xywei/loopty#1050 and xywei/loopty#1051.

- #1050: ``LIRSchedule.fission`` must refuse loop-carried WAR anti-dependences
  (``W1 ∩ R2`` across iterations), and ``LIRSchedule.fuse`` (including after
  ``Schedule.optimize_lir()``) must enforce full RAW / WAR / WAW legality checks
  rather than silently changing results.
- #1051: ``Schedule.distribute_mpi`` (and ``mpi_nd`` / ``verify_mpi_partition``)
  must refuse kernels whose values, non-distributed subscripts, guards, or
  reduction domains depend on the global coordinate or global extent of a
  divided axis (so multi-rank runs never silently disagree with 1-rank runs).
"""

from __future__ import annotations

import numpy as np
import pytest
from lanky.ledger import Status

from loopty import Arr, Fin, Real, Schedule, dims, kernel, reduce_sum
from loopty.ir.lir import (
    F64,
    I64,
    AddressSpace,
    LIRAlloc,
    LIRBinary,
    LIRConst,
    LIRFor,
    LIRKernel,
    LIRLet,
    LIRLoad,
    LIRParam,
    LIRStore,
    LIRVar,
)
from loopty.ir.lir_schedule import LIRSchedule, LIRTransformError
from loopty.pipeline.mpi import (
    MPIPartitionError,
    compute_halo_regions,
    verify_mpi_partition,
)
from loopty.pipeline.mpi_nd import CartesianProcessGrid, DomainDecompositionND
from loopty.schedule.helpers import IllegalCast
from loopty.verify.mpi_halo import check_mpi_halo_soundness

n, m, nx, ny = dims("n m nx ny")


# ===========================================================================
# Part 1: xywei/loopty#1050 — fission & fuse-after-optimize_lir soundness
# ===========================================================================


@kernel
def _repro_1050_one_loop(
    x: Arr[Fin[n], Real],
    a: Arr[Fin[n], Real],
    y: Arr[Fin[n], Real],
):
    for i in x.dom:
        a[i] = 10 * x[i]
        if i + 1 < x.dom.size:
            y[i] = a[i + 1]


@kernel
def _repro_1050_read_then_write(
    x: Arr[Fin[6], Real],
    a: Arr[Fin[7], Real],
    y: Arr[Fin[6], Real],
):
    for i in x.dom:
        y[i] = a[i]
    for j in x.dom:
        a[j + 1] = 10 * x[j]


@kernel
def _repro_1050_write_twice(
    x: Arr[Fin[6], Real],
    a: Arr[Fin[7], Real],
):
    for i in x.dom:
        a[i] = x[i]
    for j in x.dom:
        a[j + 1] = 100 * x[j]


@kernel
def _shifted_raw_two_loops(
    x: Arr[Fin[6], Real],
    a: Arr[Fin[7], Real],
    y: Arr[Fin[6], Real],
):
    for i in x.dom:
        a[i] = 10 * x[i]
    for j in x.dom:
        y[j] = a[j + 1]


@kernel
def _backward_war_two_loops(
    x: Arr[Fin[6], Real],
    a: Arr[Fin[7], Real],
    y: Arr[Fin[6], Real],
):
    for i in x.dom:
        y[i] = a[i]
    for j in x.dom:
        a[j + 1] = 10 * x[j]


@kernel
def _reversed_index_one_loop(
    x: Arr[Fin[n], Real],
    a: Arr[Fin[n], Real],
    y: Arr[Fin[n], Real],
):
    for i in x.dom:
        a[i] = 10 * x[i]
        y[i] = a[n - 1 - i]


@kernel
def _valid_pointwise_fission(
    x: Arr[Fin[n], Real],
    a: Arr[Fin[n], Real],
    y: Arr[Fin[n], Real],
):
    for i in x.dom:
        a[i] = 10 * x[i]
        y[i] = a[i] + 1.0


@kernel
def _valid_forward_raw_fission(
    x: Arr[Fin[n], Real],
    a: Arr[Fin[n], Real],
    y: Arr[Fin[n], Real],
):
    for i in x.dom:
        a[i] = 10 * x[i]
        if i > 0:
            y[i] = a[i - 1]


@kernel
def _valid_pointwise_fuse(
    x: Arr[Fin[6], Real],
    a: Arr[Fin[6], Real],
    y: Arr[Fin[6], Real],
):
    for i in x.dom:
        a[i] = 10 * x[i]
    for j in x.dom:
        y[j] = a[j] + 1.0


@kernel
def _valid_forward_raw_fuse(
    x: Arr[Fin[6], Real],
    a: Arr[Fin[7], Real],
    y: Arr[Fin[6], Real],
):
    for i in x.dom:
        a[i + 1] = 10 * x[i]
    for j in x.dom:
        y[j] = a[j]


@kernel
def _valid_same_index_war_fuse(
    x: Arr[Fin[6], Real],
    a: Arr[Fin[6], Real],
    y: Arr[Fin[6], Real],
):
    for i in x.dom:
        y[i] = a[i]
    for j in x.dom:
        a[j] = 10 * x[j]


@kernel
def _valid_same_index_waw_fuse(
    x: Arr[Fin[6], Real],
    a: Arr[Fin[6], Real],
):
    for i in x.dom:
        a[i] = x[i]
    for j in x.dom:
        a[j] = 100 * x[j]


def test_1050_fission_refuses_carried_war_reproducer() -> None:
    """Exact #1050 reproducer: fission refuses carried WAR (W1 ∩ R2 across iters)."""
    with pytest.raises(LIRTransformError, match=r"anti \(WAR\).*'a'"):
        Schedule(_repro_1050_one_loop).fission("i", 1)

    with pytest.raises(LIRTransformError, match=r"anti \(WAR\).*'a'"):
        Schedule(_repro_1050_one_loop).optimize_lir().fission("i", 1)


def test_1050_fuse_after_optimize_lir_refuses_war_and_waw_reproducers() -> None:
    """Exact #1050 reproducers: fuse after optimize_lir refuses WAR and WAW."""
    # Plain Schedule.fuse refuses both with IllegalCast.
    with pytest.raises(IllegalCast):
        Schedule(_repro_1050_read_then_write).fuse(
            _repro_1050_read_then_write.i, _repro_1050_read_then_write.j
        )
    with pytest.raises(IllegalCast):
        Schedule(_repro_1050_write_twice).fuse(
            _repro_1050_write_twice.i, _repro_1050_write_twice.j
        )

    # After optimize_lir(), LIRSchedule.fuse must ALSO refuse both!
    with pytest.raises(LIRTransformError, match=r"anti \(WAR\).*'a'"):
        Schedule(_repro_1050_read_then_write).optimize_lir().fuse("i", "j")

    with pytest.raises(LIRTransformError, match=r"output \(WAW\).*'a'"):
        Schedule(_repro_1050_write_twice).optimize_lir().fuse("i", "j")


def test_1050_additional_unsafe_fission_and_fuse_patterns_refused() -> None:
    """Additional RAW/WAR/WAW, indirect, let-aliased, compound, and scalar cases."""
    # Shifted RAW across two loops after optimize_lir
    with pytest.raises(LIRTransformError, match=r"true \(RAW\).*'a'"):
        Schedule(_shifted_raw_two_loops).optimize_lir().fuse("i", "j")

    # Backward WAR (loop 1 reads a[i-1], loop 2 writes a[j]) after optimize_lir
    with pytest.raises(LIRTransformError, match=r"anti \(WAR\).*'a'"):
        Schedule(_backward_war_two_loops).optimize_lir().fuse("i", "j")

    # Reversed index (a[i] vs a[n - 1 - i]) in fission
    with pytest.raises(LIRTransformError, match=r"anti \(WAR\).*'a'"):
        Schedule(_reversed_index_one_loop).fission("i", 1)

    # LIRLet-aliased shifted read in fission: t = i + 1; y[i] = a[t]
    nv = LIRVar("n", I64)
    iv = LIRVar("i", I64)
    let_knl = LIRKernel(
        name="let_war_fission",
        params=(
            LIRParam("x", F64, shape=(nv,), readonly=True),
            LIRParam("a", F64, shape=(nv,)),
            LIRParam("y", F64, shape=(nv,)),
            LIRParam("n", I64),
        ),
        body=(
            LIRFor(
                var="i",
                start=0,
                stop=LIRBinary("-", nv, LIRConst(1, I64), I64),
                step=1,
                body=(
                    LIRStore("a", (iv,), LIRLoad("x", (iv,), F64)),
                    LIRLet("t", LIRBinary("+", iv, LIRConst(1, I64), I64), I64),
                    LIRStore("y", (iv,), LIRLoad("a", (LIRVar("t", I64),), F64)),
                ),
            ),
        ),
    )
    with pytest.raises(LIRTransformError, match=r"anti \(WAR\).*'a'"):
        LIRSchedule(let_knl).fission("i", 1)

    # Indirect read of mutated buffer in fission: a[i] = x[i]; y[i] = a[idx[i]]
    ind_knl = LIRKernel(
        name="indirect_war_fission",
        params=(
            LIRParam("x", F64, shape=(nv,), readonly=True),
            LIRParam("idx", I64, shape=(nv,), readonly=True),
            LIRParam("a", F64, shape=(nv,)),
            LIRParam("y", F64, shape=(nv,)),
            LIRParam("n", I64),
        ),
        body=(
            LIRFor(
                var="i",
                start=0,
                stop=nv,
                step=1,
                body=(
                    LIRStore("a", (iv,), LIRLoad("x", (iv,), F64)),
                    LIRStore(
                        "y",
                        (iv,),
                        LIRLoad("a", (LIRLoad("idx", (iv,), I64),), F64),
                    ),
                ),
            ),
        ),
    )
    with pytest.raises(LIRTransformError, match=r"anti \(WAR\).*'a'"):
        LIRSchedule(ind_knl).fission("i", 1)

    # Compound-update WAW/WAR across fused loops: a[i] += x[i]; a[j+1] += 2*x[j]
    jv = LIRVar("j", I64)
    compound_knl = LIRKernel(
        name="compound_waw_fuse",
        params=(
            LIRParam("x", F64, shape=(LIRConst(6, I64),), readonly=True),
            LIRParam("a", F64, shape=(LIRConst(7, I64),)),
        ),
        body=(
            LIRFor(
                var="i",
                start=0,
                stop=6,
                step=1,
                body=(LIRStore("a", (iv,), LIRLoad("x", (iv,), F64), op="+"),),
            ),
            LIRFor(
                var="j",
                start=0,
                stop=6,
                step=1,
                body=(
                    LIRStore(
                        "a",
                        (LIRBinary("+", jv, LIRConst(1, I64), I64),),
                        LIRLoad("x", (jv,), F64),
                        op="+",
                    ),
                ),
            ),
        ),
    )
    with pytest.raises(LIRTransformError, match=r"(WAW|WAR|RAW).*'a'"):
        LIRSchedule(compound_knl).fuse("i", "j")

    # Outer scalar carried across two fused loops must be refused.
    scalar_knl = LIRKernel(
        name="scalar_dep_fuse",
        params=(
            LIRParam("x", F64, shape=(LIRConst(6, I64),), readonly=True),
            LIRParam("y", F64, shape=(LIRConst(6, I64),)),
        ),
        body=(
            LIRAlloc("acc", F64, shape=(), init=LIRConst(0.0, F64)),
            LIRFor(
                var="i",
                start=0,
                stop=6,
                step=1,
                body=(
                    LIRStore(
                        "acc",
                        (),
                        LIRLoad("x", (iv,), F64),
                        address_space=AddressSpace.PRIVATE,
                        op="+",
                    ),
                ),
            ),
            LIRFor(
                var="j",
                start=0,
                stop=6,
                step=1,
                body=(LIRStore("y", (jv,), LIRVar("acc", F64)),),
            ),
        ),
    )
    with pytest.raises(LIRTransformError, match="scalar allocation"):
        LIRSchedule(scalar_knl).fuse("i", "j")


def test_1050_valid_fission_and_fuse_accepted_and_match_native() -> None:
    """Valid fission and fuse-after-optimize_lir compile and match native exactly."""
    x = np.arange(1.0, 7.0)

    # 1. Valid pointwise fission
    a_ref, y_ref = np.arange(6.0), np.zeros(6)
    _valid_pointwise_fission(x=x, a=a_ref, y=y_ref)
    a_c, y_c = np.arange(6.0), np.zeros(6)
    Schedule(_valid_pointwise_fission).fission("i", 1).compile()(x=x, a=a_c, y=y_c)
    np.testing.assert_allclose(a_c, a_ref, atol=1e-13, rtol=0.0)
    np.testing.assert_allclose(y_c, y_ref, atol=1e-13, rtol=0.0)

    # 2. Valid forward-RAW fission (a[i] written, then y[i] reads a[i - 1])
    a_ref, y_ref = np.arange(6.0), np.zeros(6)
    _valid_forward_raw_fission(x=x, a=a_ref, y=y_ref)
    a_c, y_c = np.arange(6.0), np.zeros(6)
    Schedule(_valid_forward_raw_fission).fission("i", 1).compile()(x=x, a=a_c, y=y_c)
    np.testing.assert_allclose(a_c, a_ref, atol=1e-13, rtol=0.0)
    np.testing.assert_allclose(y_c, y_ref, atol=1e-13, rtol=0.0)

    # 3. Valid pointwise fuse after optimize_lir
    a_ref, y_ref = np.arange(6.0), np.zeros(6)
    _valid_pointwise_fuse(x=x, a=a_ref, y=y_ref)
    a_c, y_c = np.arange(6.0), np.zeros(6)
    Schedule(_valid_pointwise_fuse).optimize_lir().fuse("i", "j").compile()(
        x=x, a=a_c, y=y_c
    )
    np.testing.assert_allclose(a_c, a_ref, atol=1e-13, rtol=0.0)
    np.testing.assert_allclose(y_c, y_ref, atol=1e-13, rtol=0.0)

    # 4. Valid forward-RAW fuse after optimize_lir (a[i+1] written, then a[j] read)
    a_ref, y_ref = np.arange(7.0), np.zeros(6)
    _valid_forward_raw_fuse(x=x, a=a_ref, y=y_ref)
    a_c, y_c = np.arange(7.0), np.zeros(6)
    Schedule(_valid_forward_raw_fuse).optimize_lir().fuse("i", "j").compile()(
        x=x, a=a_c, y=y_c
    )
    np.testing.assert_allclose(a_c, a_ref, atol=1e-13, rtol=0.0)
    np.testing.assert_allclose(y_c, y_ref, atol=1e-13, rtol=0.0)

    # 5. Valid same-index WAR fuse after optimize_lir
    a_ref, y_ref = np.arange(6.0), np.zeros(6)
    _valid_same_index_war_fuse(x=x, a=a_ref, y=y_ref)
    a_c, y_c = np.arange(6.0), np.zeros(6)
    Schedule(_valid_same_index_war_fuse).optimize_lir().fuse("i", "j").compile()(
        x=x, a=a_c, y=y_c
    )
    np.testing.assert_allclose(a_c, a_ref, atol=1e-13, rtol=0.0)
    np.testing.assert_allclose(y_c, y_ref, atol=1e-13, rtol=0.0)

    # 6. Valid same-index WAW fuse after optimize_lir
    a_ref = np.arange(6.0)
    _valid_same_index_waw_fuse(x=x, a=a_ref)
    a_c = np.arange(6.0)
    Schedule(_valid_same_index_waw_fuse).optimize_lir().fuse("i", "j").compile()(
        x=x, a=a_c
    )
    np.testing.assert_allclose(a_c, a_ref, atol=1e-13, rtol=0.0)


# ===========================================================================
# Part 2: xywei/loopty#1051 — distribute_mpi index / size / guard soundness
# ===========================================================================


@kernel
def _repro_1051_by_index(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        y[i] = x[i] * i


@kernel
def _repro_1051_by_size(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        y[i] = x[i] / y.dom.size


@kernel
def _repro_1051_by_guard(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        if i >= 1:
            y[i] = x[i] + 1.0
        else:
            y[i] = 0.0


@kernel
def _guard_absolute_index(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        if i == 3:
            y[i] = 0.0
        else:
            y[i] = x[i]


@kernel
def _guard_parity(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        if i % 2 == 0:
            y[i] = x[i]
        else:
            y[i] = -x[i]


@kernel
def _guard_half_size(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        if 2 * i < n:
            y[i] = x[i]
        else:
            y[i] = 0.0


@kernel
def _replicated_table_by_index(
    x: Arr[Fin[n], Real],
    table: Arr[Fin[m], Real],
    y: Arr[Fin[n], Real],
):
    for i in y.dom:
        if i < m:
            y[i] = x[i] + table[i]
        else:
            y[i] = x[i]


@kernel
def _2d_use_axis1_index(
    x: Arr[Fin[nx], Fin[ny], Real],
    y: Arr[Fin[nx], Fin[ny], Real],
):
    for i, j in y.dom:
        y[i, j] = x[i, j] * j


@kernel
def _2d_div_axis1_size(
    x: Arr[Fin[nx], Fin[ny], Real],
    y: Arr[Fin[nx], Fin[ny], Real],
):
    for i, j in y.dom:
        y[i, j] = x[i, j] / ny


@kernel
def _2d_diagonal_sub(
    x: Arr[Fin[nx], Fin[ny], Real],
    y: Arr[Fin[nx], Fin[ny], Real],
):
    for i, j in y.dom:
        if i < ny:
            y[i, j] = x[i, i]
        else:
            y[i, j] = x[i, j]


@kernel
def _reduce_by_index(a: Arr[Fin[n], Real], out: Arr[Fin[1], Real]):
    out[0] = reduce_sum(a[i] * i for i in a.dom)


@kernel
def _reduce_by_size(a: Arr[Fin[n], Real], out: Arr[Fin[1], Real]):
    out[0] = reduce_sum(a[i] / n for i in a.dom)


@kernel
def _inner_reduce_over_divided_size(
    x: Arr[Fin[n], Real],
    y: Arr[Fin[n], Real],
):
    for i in y.dom:
        y[i] = x[i] + reduce_sum(1.0 for j in x.dom)


@kernel
def _data_guard_uses_index(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        if x[i] > i:
            y[i] = x[i]
        else:
            y[i] = 0.0


@kernel
def _data_guard_shift_invariant(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        if x[i] > 0.0:
            y[i] = x[i]
        else:
            y[i] = 0.0


@pytest.mark.parametrize("halo", [0, (1, 1), (2, 2)])
@pytest.mark.parametrize("periodic", [False, True])
def test_1051_by_index_and_by_size_refused_for_any_halo(
    halo: int | tuple[int, int],
    periodic: bool,
) -> None:
    """Exact #1051 reproducers: by_index and by_size are REFUTED, never DECIDED."""
    s_idx = Schedule(_repro_1051_by_index)
    with pytest.raises(MPIPartitionError, match="loop index `i`"):
        s_idx.distribute_mpi(axis=0, halo=halo, periodic=periodic)

    res_idx = check_mpi_halo_soundness(
        s_idx, axes=(0,), halos=((0, 0),), periodics=(periodic,), owner="test"
    )
    assert res_idx is not None
    assert res_idx.is_refuted
    assert res_idx.primary_fact.status == Status.REFUTED

    s_sz = Schedule(_repro_1051_by_size)
    with pytest.raises(MPIPartitionError, match="extent `n`"):
        s_sz.distribute_mpi(axis=0, halo=halo, periodic=periodic)

    res_sz = check_mpi_halo_soundness(
        s_sz, axes=(0,), halos=((0, 0),), periodics=(periodic,), owner="test"
    )
    assert res_sz is not None
    assert res_sz.is_refuted
    assert res_sz.primary_fact.status == Status.REFUTED

    # Direct verify_mpi_partition(..., schedule=...) must also refuse both.
    part = compute_halo_regions(8, 2, halo=halo, periodic=periodic)
    with pytest.raises(MPIPartitionError, match="shift/size-invariant"):
        verify_mpi_partition(part, schedule=s_idx)
    with pytest.raises(MPIPartitionError, match="shift/size-invariant"):
        verify_mpi_partition(part, schedule=s_sz)


def test_1051_guards_reductions_and_subscripts_refused_when_non_shift_invariant() -> (
    None
):
    """Guards, non-distributed subscripts, and reductions breaking shift invariance."""
    # Guard `i >= 1` is unsafe for halo=(0, 0) (non-periodic and periodic).
    with pytest.raises(MPIPartitionError, match="not shift-invariant"):
        Schedule(_repro_1051_by_guard).distribute_mpi(axis=0, halo=0)
    with pytest.raises(MPIPartitionError, match="not shift-invariant"):
        Schedule(_repro_1051_by_guard).distribute_mpi(axis=0, halo=0, periodic=True)

    # Interior absolute index / parity / size-dependent guards are always unsafe.
    for knl in (_guard_absolute_index, _guard_parity, _guard_half_size):
        with pytest.raises(MPIPartitionError, match="not shift-invariant"):
            Schedule(knl).distribute_mpi(axis=0, halo=(1, 1))

    # Replicated array indexed by divided iname
    with pytest.raises(MPIPartitionError, match="loop index `i`|not shift-invariant"):
        Schedule(_replicated_table_by_index).distribute_mpi(
            axis=0, halo=0, distributed_inputs=("x",)
        )

    # Non-divided axis indexed by divided iname (x[i, i] with axis=0 split)
    with pytest.raises(MPIPartitionError, match="loop index `i`|not shift-invariant"):
        Schedule(_2d_diagonal_sub).distribute_mpi(axis=0, halo=0)

    # Distributed reductions using divided index or divided extent as value
    with pytest.raises(MPIPartitionError, match="loop index `i`"):
        Schedule(_reduce_by_index).distribute_mpi(axis=0, halo=0, reduce_op="sum")
    with pytest.raises(MPIPartitionError, match="extent `n`"):
        Schedule(_reduce_by_size).distribute_mpi(axis=0, halo=0, reduce_op="sum")

    # Inner non-distributed reduction iterating over divided size `n`
    with pytest.raises(MPIPartitionError, match="reduction domain"):
        Schedule(_inner_reduce_over_divided_size).distribute_mpi(axis=0, halo=0)

    # Data-dependent guard comparing x[i] against divided loop index `i`
    with pytest.raises(MPIPartitionError, match="loop index `i`"):
        Schedule(_data_guard_uses_index).distribute_mpi(axis=0, halo=0)

    # 2D kernel using j (axis 1): refused on axis=1 and on 2x2 N-D decomposition!
    s2 = Schedule(_2d_use_axis1_index)
    with pytest.raises(MPIPartitionError, match="loop index `j`"):
        s2.distribute_mpi(axis=1, halo=0)
    decomp_2x2 = DomainDecompositionND((8, 8), CartesianProcessGrid((2, 2)), halo=0)
    with pytest.raises(MPIPartitionError, match="loop index `j`"):
        decomp_2x2.verify_partition_nd(schedule=s2)


def test_1051_shift_invariant_kernels_accepted_and_rank_invariant() -> None:
    """Valid shift-invariant kernels are DECIDED and bit-exact on 1/2/4 ranks."""
    # 1. `if i >= 1:` IS shift-invariant with halo=(1, 0) (non-periodic)!
    d_guard = Schedule(_repro_1051_by_guard).distribute_mpi(
        axis=0, halo=(1, 0), backend="native_c"
    )
    assert d_guard.halo_fact.status == Status.DECIDED
    x8 = np.arange(1.0, 9.0)
    ref_guard, _ = d_guard.run_global_loopback(
        1, inputs={"x": x8}, outputs={"y": np.zeros(8)}
    )
    for ranks in (2, 4):
        got, _ = d_guard.run_global_loopback(
            ranks, inputs={"x": x8}, outputs={"y": np.zeros(8)}
        )
        np.testing.assert_array_equal(got["y"], ref_guard["y"])

    # 2. Pure data-dependent branch (`if x[i] > 0.0`) is shift-invariant for halo=0!
    d_data = Schedule(_data_guard_shift_invariant).distribute_mpi(
        axis=0, halo=0, backend="native_c"
    )
    assert d_data.halo_fact.status == Status.DECIDED
    x_mix = np.array([-3.0, 2.0, -1.0, 4.0, 5.0, -2.0, 0.0, 7.0])
    ref_data, _ = d_data.run_global_loopback(
        1, inputs={"x": x_mix}, outputs={"y": np.zeros(8)}
    )
    for ranks in (2, 4):
        got, _ = d_data.run_global_loopback(
            ranks, inputs={"x": x_mix}, outputs={"y": np.zeros(8)}
        )
        np.testing.assert_array_equal(got["y"], ref_data["y"])

    # 3. 2D kernel using UNDIVIDED axis index `j` or UNDIVIDED extent `ny` on axis=0!
    x2 = np.arange(1.0, 33.0).reshape(8, 4)
    for knl in (_2d_use_axis1_index, _2d_div_axis1_size):
        d2 = Schedule(knl).distribute_mpi(axis=0, halo=0, backend="native_c")
        assert d2.halo_fact.status == Status.DECIDED
        ref2, _ = d2.run_global_loopback(
            1, inputs={"x": x2}, outputs={"y": np.zeros((8, 4))}
        )
        for ranks in (2, 4):
            got2, _ = d2.run_global_loopback(
                ranks, inputs={"x": x2}, outputs={"y": np.zeros((8, 4))}
            )
            np.testing.assert_array_equal(got2["y"], ref2["y"])
