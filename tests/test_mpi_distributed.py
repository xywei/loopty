"""Tests for ``loopty.pipeline.mpi`` and ``Schedule.distribute_mpi``."""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from lanky.ledger import Status

from loopty import (
    Arr,
    Fin,
    Nat,
    Pipeline,
    Ragged,
    Real,
    Rows,
    Schedule,
    Stage,
    dims,
    kernel,
    reduce_sum,
)
from loopty.pipeline.mpi import (
    CSRHaloPlan,
    DistributedMPISchedule,
    DomainPartition,
    IndexRange,
    LoopbackMPIComm,
    MPI4PyComm,
    MPICommError,
    MPIPartitionError,
    MPIRunStats,
    RankSubdomain,
    allreduce_mpi,
    auto_comm,
    compute_csr_halo_plan,
    compute_halo_regions,
    compute_rank_partition,
    emit_mpi_halo_driver_c,
    halo_exchange_csr,
    is_mpi4py_available,
    verify_csr_halo_plan,
    verify_mpi_partition,
)

# {{{ Unchanged @kernel math specs (zero MPI code inside any @kernel!)


@kernel
def stencil_1d_3pt(
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    """Clamped 1D 3-point stencil."""
    nx = x.dom.size
    for i in y.dom:
        im1 = i - 1 if i > 0 else 0
        ip1 = i + 1 if i + 1 < nx else nx - 1
        if (im1 >= 0) & (im1 < nx) & (ip1 >= 0) & (ip1 < nx):
            y[i] = 0.25 * x[im1] + 0.5 * x[i] + 0.25 * x[ip1]


@kernel
def stencil_1d_5pt(
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    """Clamped 1D 5-point stencil (halo=(2, 2))."""
    nx = x.dom.size
    for i in y.dom:
        im2 = i - 2 if i >= 2 else 0
        im1 = i - 1 if i >= 1 else 0
        ip1 = i + 1 if i + 1 < nx else nx - 1
        ip2 = i + 2 if i + 2 < nx else nx - 1
        if (
            (im2 >= 0)
            & (im2 < nx)
            & (im1 >= 0)
            & (im1 < nx)
            & (ip1 >= 0)
            & (ip1 < nx)
            & (ip2 >= 0)
            & (ip2 < nx)
        ):
            y[i] = (
                0.0625 * x[im2]
                + 0.25 * x[im1]
                + 0.375 * x[i]
                + 0.25 * x[ip1]
                + 0.0625 * x[ip2]
            )


@kernel
def stencil_1d_periodic(
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    """Periodic 1D 3-point stencil."""
    nx = x.dom.size
    for i in y.dom:
        im1 = i - 1 if i > 0 else nx - 1
        ip1 = i + 1 if i + 1 < nx else 0
        if (im1 >= 0) & (im1 < nx) & (ip1 >= 0) & (ip1 < nx):
            y[i] = 0.2 * x[im1] + 0.6 * x[i] + 0.2 * x[ip1]


@kernel
def stencil_1d_asym_weighted(
    x: Arr[Fin[n], Real],  # noqa: F821
    coeff: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    """Asymmetric stencil (halo=(1, 2)) with pointwise non-halo coefficient."""
    nx = x.dom.size
    for i in y.dom:
        im1 = i - 1 if i > 0 else 0
        ip1 = i + 1 if i + 1 < nx else nx - 1
        ip2 = i + 2 if i + 2 < nx else nx - 1
        if (
            (im1 >= 0)
            & (im1 < nx)
            & (ip1 >= 0)
            & (ip1 < nx)
            & (ip2 >= 0)
            & (ip2 < nx)
        ):
            y[i] = coeff[i] * (
                0.15 * x[im1] + 0.5 * x[i] + 0.25 * x[ip1] + 0.1 * x[ip2]
            )


@kernel
def stencil_1d_offset(
    x: Arr[Fin[n_in], Real],  # noqa: F821
    y: Arr[Fin[n_out], Real],  # noqa: F821
    left_halo: Nat,
):
    """Explicit halo-offset 3-point stencil (zero redundant margin work)."""
    nx = x.dom.size
    for j in y.dom:
        k_raw = j + left_halo
        k = k_raw if k_raw < nx else nx - 1
        km1 = k - 1 if k > 0 else 0
        kp1 = k + 1 if k + 1 < nx else nx - 1
        if (km1 >= 0) & (km1 < nx) & (k >= 0) & (k < nx) & (kp1 >= 0) & (kp1 < nx):
            y[j] = 0.25 * x[km1] + 0.5 * x[k] + 0.25 * x[kp1]


nx, ny, nz = dims("nx ny nz")


@kernel
def stencil_2d_5pt(
    u: Arr[Fin[nx], Fin[ny], Real],
    out: Arr[Fin[nx], Fin[ny], Real],
):
    """Clamped 2D 5-point Laplacian-like stencil."""
    for i, j in out.dom:
        im1 = i - 1 if i > 0 else 0
        ip1 = i + 1 if i + 1 < nx else nx - 1
        jm1 = j - 1 if j > 0 else 0
        jp1 = j + 1 if j + 1 < ny else ny - 1
        if (
            (im1 >= 0)
            & (im1 < nx)
            & (ip1 >= 0)
            & (ip1 < nx)
            & (jm1 >= 0)
            & (jm1 < ny)
            & (jp1 >= 0)
            & (jp1 < ny)
        ):
            out[i, j] = (
                0.5 * u[i, j]
                + 0.125 * (u[im1, j] + u[ip1, j] + u[i, jm1] + u[i, jp1])
            )


@kernel
def stencil_3d_7pt(
    u: Arr[Fin[nx], Fin[ny], Fin[nz], Real],
    out: Arr[Fin[nx], Fin[ny], Fin[nz], Real],
):
    """Clamped 3D 7-point stencil."""
    for i, j, k in out.dom:
        im1 = i - 1 if i > 0 else 0
        ip1 = i + 1 if i + 1 < nx else nx - 1
        jm1 = j - 1 if j > 0 else 0
        jp1 = j + 1 if j + 1 < ny else ny - 1
        km1 = k - 1 if k > 0 else 0
        kp1 = k + 1 if k + 1 < nz else nz - 1
        if (
            (im1 >= 0)
            & (im1 < nx)
            & (ip1 >= 0)
            & (ip1 < nx)
            & (jm1 >= 0)
            & (jm1 < ny)
            & (jp1 >= 0)
            & (jp1 < ny)
            & (km1 >= 0)
            & (km1 < nz)
            & (kp1 >= 0)
            & (kp1 < nz)
        ):
            out[i, j, k] = 0.4 * u[i, j, k] + 0.1 * (
                u[im1, j, k]
                + u[ip1, j, k]
                + u[i, jm1, k]
                + u[i, jp1, k]
                + u[i, j, km1]
                + u[i, j, kp1]
            )


@kernel
def dot_reduce_kernel(
    a: Arr[Fin[n], Real],  # noqa: F821
    b: Arr[Fin[n], Real],  # noqa: F821
    out: Arr[Fin[1], Real],
):
    """Unchanged dot product kernel for distributed allreduce."""
    out[0] = reduce_sum(a[i] * b[i] for i in a.dom)


@kernel
def fmm_csr_m2l_collar(
    weights: Arr[Fin[n_rows], Ragged("csr"), Real],  # noqa: F821
    cols: Arr[Fin[n_rows], Ragged("csr"), Fin[n_src]],  # noqa: F821
    src_multipoles: Arr[Fin[n_src], Fin[nc], Real],  # noqa: F821
    dst_locals: Arr[Fin[n_rows], Fin[nc], Real],  # noqa: F821
):
    """Unchanged FMM-style Ragged CSR interaction kernel over multipole vectors."""
    for t, c in dst_locals.dom:
        dst_locals[t, c] = reduce_sum(
            weights[t, j] * src_multipoles[cols[t, j], c] for j in weights.dom[t]
        )


@kernel
def scale_1d(
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
    alpha: Real,
):
    """Simple pointwise stage for multi-stage Pipeline MPI overlap."""
    for i in y.dom:
        y[i] = alpha * x[i]


# }}}


# {{{ 1. Lazy import & package boundary discipline


def test_importing_mpi_module_is_strictly_lazy() -> None:
    """``import loopty.pipeline.mpi`` imports zero heavy compiler/MPI modules."""
    probe = (
        "import sys\n"
        "import loopty\n"
        "import loopty.pipeline.mpi\n"
        "heavy = ('loopy', 'islpy', 'pyopencl', 'lanky', 'numpy', "
        "'mpi4py', 'cupy', 'cuda')\n"
        "loaded = [m for m in heavy if m in sys.modules]\n"
        "assert not loaded, loaded\n"
    )
    subprocess.run([sys.executable, "-c", probe], check=True)


# }}}


# {{{ 2. Static domain/halo partitioner & ISL verification


@pytest.mark.parametrize("use_isl", [True, False])
@pytest.mark.parametrize("comm_size", [1, 2, 3, 4, 7, 8])
@pytest.mark.parametrize("periodic", [False, True])
def test_compute_halo_regions_all_rank_counts_and_tiny_sub_halo(
    use_isl: bool, comm_size: int, periodic: bool
) -> None:
    """Exact bijective partition, overlap safety & ghost completeness across P."""
    for total_size, halo in [
        (37, (1, 1)),
        (10, (2, 2)),  # tiny sub-halo ranks when comm_size=7, 8!
        (19, (1, 3)),  # asymmetric halo
        (5, (1, 1)),   # P > N empty trailing ranks when comm_size=7, 8!
    ]:
        part = compute_halo_regions(
            total_size,
            comm_size,
            halo=halo,
            periodic=periodic,
            use_isl=use_isl,
        )
        assert isinstance(part, DomainPartition)
        assert len(part) == comm_size
        assert part.total_size == total_size
        assert part.fact.kind == "mpi-domain-partition"
        assert part.fact.status == Status.DECIDED
        assert part.verifier == ("isl" if use_isl else "interval_arithmetic")
        assert part.fact.provenance["disjoint"] is True
        assert part.fact.provenance["full_coverage"] is True
        assert part.fact.provenance["interior_overlap_safe"] is True
        assert part.fact.provenance["boundary_ghost_complete"] is True
        assert sum(s.owned_len for s in part) == total_size


def test_custom_morton_rank_splits_and_100b_dof_isl() -> None:
    """Custom uneven Morton splits & 100B+ DOF scale prove DECIDED in ISL."""
    splits_pts = [0, 11, 29, 31, 64]
    part_pts = compute_halo_regions(64, 4, halo=(2, 2), rank_splits=splits_pts)
    assert part_pts.owned_ranges() == ((0, 11), (11, 29), (29, 31), (31, 64))
    assert part_pts.for_rank(2).interior.is_empty  # width 2 < 2 + 2
    assert part_pts.fact.status == Status.DECIDED
    assert part_pts.verifier == "isl"

    splits_pairs = [(0, 11), (11, 29), (29, 31), (31, 64)]
    part_pairs = compute_halo_regions(64, 4, halo=(2, 2), rank_splits=splits_pairs)
    assert part_pairs.owned_ranges() == part_pts.owned_ranges()

    # 100 billion DOFs across 64 ranks — verified symbolically in ISL!
    n_huge = 100_000_000_000
    part_huge = compute_halo_regions(n_huge, 64, halo=(4, 4), use_isl=True)
    assert part_huge.fact.status == Status.DECIDED
    assert part_huge.verifier == "isl"
    assert part_huge.fact.provenance["total_size"] == n_huge


@pytest.mark.parametrize("use_isl", [True, False])
def test_verify_mpi_partition_rejects_malformed_and_unsafe_overlap(
    use_isl: bool,
) -> None:
    """Reject overlap, gaps, unsafe interior, and missing ghosts."""
    # 1. Overlapping owned ranges
    with pytest.raises(MPIPartitionError, match="overlapping owned"):
        compute_halo_regions(
            20, 2, halo=1, rank_splits=[(0, 12), (10, 20)], use_isl=use_isl
        )

    # 2. Uncovered gap
    with pytest.raises(MPIPartitionError, match="do not cover"):
        compute_halo_regions(
            20, 2, halo=1, rank_splits=[(0, 9), (11, 20)], use_isl=use_isl
        )

    # 3. Unsafe interior extending into remote ghost dependency
    valid = compute_halo_regions(20, 2, halo=(1, 1), use_isl=use_isl)
    r0, r1 = valid[0], valid[1]
    bad_r0 = RankSubdomain(
        rank=0,
        comm_size=2,
        owned=r0.owned,
        interior=IndexRange(0, 10),  # index 9 reads index 10 on rank 1!
        boundary_ranges=(),
        read_window=r0.read_window,
        left_ghost_len=r0.left_ghost_len,
        right_ghost_len=r0.right_ghost_len,
        sends=r0.sends,
        recvs=r0.recvs,
    )
    with pytest.raises(MPIPartitionError, match="remote ghost"):
        verify_mpi_partition((bad_r0, r1), total_size=20, halo=(1, 1), use_isl=use_isl)

    # 4. Missing received ghost on boundary (also unmatched send!)
    bad_r0_no_recv = RankSubdomain(
        rank=0,
        comm_size=2,
        owned=r0.owned,
        interior=r0.interior,
        boundary_ranges=r0.boundary_ranges,
        read_window=r0.read_window,
        left_ghost_len=r0.left_ghost_len,
        right_ghost_len=0,
        sends=r0.sends,
        recvs=(),
    )
    bad_r1_no_send = RankSubdomain(
        rank=1,
        comm_size=2,
        owned=r1.owned,
        interior=r1.interior,
        boundary_ranges=r1.boundary_ranges,
        read_window=r1.read_window,
        left_ghost_len=r1.left_ghost_len,
        right_ghost_len=r1.right_ghost_len,
        sends=(),
        recvs=r1.recvs,
    )
    with pytest.raises(MPIPartitionError, match="ghost"):
        verify_mpi_partition(
            (bad_r0_no_recv, bad_r1_no_send),
            total_size=20,
            halo=(1, 1),
            use_isl=use_isl,
        )


def test_verify_mpi_partition_checks_schedule_isl_facts_zero_refuted() -> None:
    """``DistributedMPISchedule.verify`` proves partition + 0 REFUTED kernel facts."""
    dsched = Schedule(stencil_1d_3pt).distribute_mpi(axis=0, halo=(1, 1))
    fact = dsched.verify(total_size=64, comm_size=4, verify_kernel_facts=True)
    assert fact.status == Status.DECIDED
    assert fact.decided_by == "isl"
    assert fact.provenance["kernel_facts_refuted"] == 0
    assert fact.provenance["kernel_facts_decided"] > 0


# }}}


# {{{ 3. 1D / 2D / 3D unchanged @kernel Native-C parity across P = 1, 2, 3, 4, 7, 8


@pytest.mark.parametrize("comm_size", [1, 2, 3, 4, 7, 8])
def test_stencil_1d_3pt_bit_exact_parity_native_c(comm_size: int) -> None:
    """Unchanged 1D 3-pt stencil matches single-rank execution bit-exact."""
    rng = np.random.default_rng(101)
    sched = Schedule(stencil_1d_3pt)
    ref_c = sched.compile_c()
    dsched = sched.distribute_mpi(axis=0, halo=(1, 1), backend="native_c")

    for n in [37, 10, 5]:  # non-divisible, tiny, and P > N!
        x = rng.standard_normal(n)
        y_ref = np.full(n, np.nan)
        ref_c(x=x, y=y_ref)

        out, stats = dsched.run_global_loopback(comm_size, inputs={"x": x})
        np.testing.assert_array_equal(out["y"], y_ref)
        assert len(stats) == comm_size
        assert all(st.partition_fact.status == Status.DECIDED for st in stats)


@pytest.mark.parametrize("comm_size", [1, 2, 3, 4, 7, 8])
def test_stencil_1d_5pt_tiny_sub_halo_bit_exact(comm_size: int) -> None:
    """1D 5-pt stencil (halo=(2, 2)) including multi-hop tiny sub-halo ranks."""
    rng = np.random.default_rng(202)
    sched = Schedule(stencil_1d_5pt)
    ref_c = sched.compile_c()
    dsched = sched.distribute_mpi(axis=0, halo=(2, 2), backend="native_c")

    for n in [41, 10]:
        x = rng.standard_normal(n)
        y_ref = np.full(n, np.nan)
        ref_c(x=x, y=y_ref)

        out, _stats = dsched.run_global_loopback(comm_size, inputs={"x": x})
        np.testing.assert_array_equal(out["y"], y_ref)


@pytest.mark.parametrize("comm_size", [1, 2, 3, 4, 7, 8])
def test_stencil_1d_periodic_bit_exact(comm_size: int) -> None:
    """Periodic 1D 3-pt stencil matches single-rank execution bit-exact."""
    rng = np.random.default_rng(303)
    sched = Schedule(stencil_1d_periodic)
    ref_c = sched.compile_c()
    dsched = sched.distribute_mpi(
        axis=0, halo=(1, 1), periodic=True, backend="native_c"
    )

    for n in [35, 9]:
        x = rng.standard_normal(n)
        y_ref = np.full(n, np.nan)
        ref_c(x=x, y=y_ref)

        out, _stats = dsched.run_global_loopback(comm_size, inputs={"x": x})
        np.testing.assert_array_equal(out["y"], y_ref)


@pytest.mark.parametrize("comm_size", [1, 2, 4, 7])
def test_stencil_1d_asymmetric_halo_selective_halo_inputs(comm_size: int) -> None:
    """Asymmetric halo=(1, 2) exchanges only ``x``, not pointwise ``coeff``."""
    rng = np.random.default_rng(404)
    n = 39
    x = rng.standard_normal(n)
    coeff = rng.standard_normal(n)
    sched = Schedule(stencil_1d_asym_weighted)
    ref_c = sched.compile_c()
    y_ref = np.full(n, np.nan)
    ref_c(x=x, coeff=coeff, y=y_ref)

    dsched = sched.distribute_mpi(
        axis=0,
        halo=(1, 2),
        distributed_inputs=("x", "coeff"),
        halo_inputs=("x",),
        backend="native_c",
    )
    out, stats = dsched.run_global_loopback(
        comm_size, inputs={"x": x, "coeff": coeff}
    )
    np.testing.assert_array_equal(out["y"], y_ref)
    if comm_size > 1:
        # Total bytes received across all ranks equals sum of ghost elements * 8 bytes
        # (only x is exchanged, NOT coeff).
        part = dsched.partition(n, comm_size)
        expected_recv = sum(
            (s.left_ghost_len + s.right_ghost_len) * 8 for s in part
        )
        assert sum(st.bytes_recv for st in stats) == expected_recv
        assert sum(st.bytes_sent for st in stats) == expected_recv


@pytest.mark.parametrize("comm_size", [1, 2, 4, 7])
def test_stencil_1d_explicit_halo_offset_kernel(comm_size: int) -> None:
    """Explicit ``halo_offset_arg='left_halo'`` avoids redundant margin work."""
    rng = np.random.default_rng(505)
    n = 43
    x = rng.standard_normal(n)
    sched = Schedule(stencil_1d_offset)
    ref_c = sched.compile_c()
    y_ref = np.full(n, np.nan)
    ref_c(x=x, y=y_ref, left_halo=0)

    dsched = sched.distribute_mpi(
        axis=0,
        halo=(1, 1),
        halo_offset_arg="left_halo",
        backend="native_c",
    )
    out, _stats = dsched.run_global_loopback(comm_size, inputs={"x": x})
    np.testing.assert_array_equal(out["y"], y_ref)


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("comm_size", [1, 2, 3, 4, 7])
def test_stencil_2d_5pt_any_axis_bit_exact(axis: int, comm_size: int) -> None:
    """Unchanged 2D 5-pt stencil along axis=0 or axis=1 matches bit-exact."""
    rng = np.random.default_rng(606 + axis)
    u = rng.standard_normal((23, 19))
    sched = Schedule(stencil_2d_5pt)
    ref_c = sched.compile_c()
    out_ref = np.full_like(u, np.nan)
    ref_c(u=u, out=out_ref)

    dsched = sched.distribute_mpi(axis=axis, halo=(1, 1), backend="native_c")
    out, _stats = dsched.run_global_loopback(comm_size, inputs={"u": u})
    np.testing.assert_array_equal(out["out"], out_ref)


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("comm_size", [1, 2, 3, 4])
def test_stencil_3d_7pt_any_axis_bit_exact(axis: int, comm_size: int) -> None:
    """Unchanged 3D 7-pt stencil partitioned along axis=0, 1, or 2 matches bit-exact."""
    rng = np.random.default_rng(707 + axis)
    u = rng.standard_normal((11, 9, 13))
    sched = Schedule(stencil_3d_7pt)
    ref_c = sched.compile_c()
    out_ref = np.full_like(u, np.nan)
    ref_c(u=u, out=out_ref)

    dsched = sched.distribute_mpi(axis=axis, halo=(1, 1), backend="native_c")
    out, _stats = dsched.run_global_loopback(comm_size, inputs={"u": u})
    np.testing.assert_array_equal(out["out"], out_ref)


@pytest.mark.parametrize("comm_size", [1, 2, 4])
def test_pipeline_overlap_mpi_halo_multi_stage(comm_size: int) -> None:
    """``Pipeline.overlap_mpi_halo`` distributes a 2-stage compiled C pipeline."""
    rng = np.random.default_rng(808)
    n = 48
    x = rng.standard_normal(n)
    pipe = Pipeline(
        "smooth_and_scale",
        [
            Stage(stencil_1d_3pt, {"x": "x", "y": "mid"}, name="smooth"),
            Stage(scale_1d, {"x": "mid", "y": "out", "alpha": "alpha"}, name="scale"),
        ],
        inputs=["x", "alpha"],
        outputs=["out"],
    )
    compiled_ref = pipe.compile_c()
    out_ref = np.full(n, np.nan)
    compiled_ref(x=x, out=out_ref, alpha=2.5)

    dpipe = pipe.overlap_mpi_halo(
        axis=0,
        halo=(1, 1),
        distributed_inputs=("x",),
        halo_inputs=("x",),
        distributed_outputs=("out",),
    )
    out, _stats = dpipe.run_global_loopback(
        comm_size,
        inputs={"x": x},
        outputs={"out": np.empty(n, dtype=np.float64)},
        fixed_kwargs={"alpha": 2.5},
    )
    np.testing.assert_array_equal(out["out"], out_ref)


# }}}


# {{{ 4. Irregular CSR FMM List-2 Morton collar halo exchange


def _build_fmm_morton_collar_csr(
    n_boxes: int, seed: int = 1234
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic FMM List-2 Morton-ordered CSR interaction graph.

    Mixes strictly local Morton neighbors (producing true interior boxes) with
    non-contiguous cross-rank collar boxes (simulating 3D Morton jumps!).
    """
    rng = np.random.default_rng(seed)
    row_ptr = [0]
    col_idx: list[int] = []
    weights: list[float] = []
    for t in range(n_boxes):
        # Local neighbors along Morton curve
        nbrs = {t}
        for delta in (-2, -1, 1, 2):
            if 0 <= t + delta < n_boxes:
                nbrs.add(t + delta)
        # Every 3rd box also has long-range Morton-collar List-2 interactions
        if t % 3 == 0:
            for jump in (-13, 11, 23):
                s = (t + jump) % n_boxes
                nbrs.add(s)
        for s in sorted(nbrs):
            col_idx.append(s)
            weights.append(float(rng.standard_normal()))
        row_ptr.append(len(col_idx))
    return (
        np.asarray(row_ptr, dtype=np.int32),
        np.asarray(col_idx, dtype=np.int32),
        np.asarray(weights, dtype=np.float64),
    )


@pytest.mark.parametrize("use_isl", [True, False])
@pytest.mark.parametrize("comm_size", [1, 2, 3, 4, 7, 8])
def test_fmm_csr_morton_collar_plan_exchange_and_overlapped_kernel(
    use_isl: bool, comm_size: int
) -> None:
    """Irregular FMM List-2 Morton collar: ISL proof + Native-C overlapped parity."""
    n_boxes = 53
    n_coeffs = 6
    row_ptr, col_idx, weights = _build_fmm_morton_collar_csr(n_boxes)
    rng = np.random.default_rng(909)
    src_global = rng.standard_normal((n_boxes, n_coeffs))

    plan = compute_csr_halo_plan(
        n_boxes, comm_size, row_ptr, col_idx, use_isl=use_isl
    )
    assert isinstance(plan, CSRHaloPlan)
    assert plan.fact.kind == "mpi-csr-halo-partition"
    assert plan.fact.status == Status.DECIDED
    assert plan.verifier == ("isl" if use_isl else "interval_arithmetic")
    assert plan.fact.provenance["interior_overlap_safe"] is True
    assert plan.fact.provenance["boundary_ghost_complete"] is True

    # 1. Verify standalone halo_exchange_csr delivers exact remote multipoles.
    def _check_exchange(comm: LoopbackMPIComm) -> None:
        rh = plan.for_rank(comm.rank)
        local_src = src_global[rh.owned.start : rh.owned.end].copy()
        ext, b_sent, b_recv = halo_exchange_csr(comm, local_src, rh)
        assert ext.shape == (rh.extended_len, n_coeffs)
        np.testing.assert_array_equal(ext[: rh.owned_len], local_src)
        for g_idx, slot in rh.ghost_slot_map.items():
            np.testing.assert_array_equal(ext[slot], src_global[g_idx])
        assert b_recv == rh.n_ghosts * n_coeffs * 8
        assert b_sent >= 0

    LoopbackMPIComm.run_world(comm_size, _check_exchange)

    # 2. Verify unchanged Native-C FMM CSR M2L kernel via 3-stage overlapped run_csr.
    sched = Schedule(fmm_csr_m2l_collar)
    ref_c = sched.compile_c()
    dst_ref = np.full((n_boxes, n_coeffs), np.nan)
    ref_c(
        weights=Rows(weights, offsets=row_ptr),
        cols=Rows(col_idx, offsets=row_ptr),
        src_multipoles=src_global,
        dst_locals=dst_ref,
    )

    dsched = sched.distribute_mpi(axis=0, backend="native_c")
    dsched.compiled()

    def _run_rank_csr(comm: LoopbackMPIComm) -> tuple[np.ndarray, MPIRunStats]:
        rh = plan.for_rank(comm.rank)
        local_src = np.ascontiguousarray(src_global[rh.owned.start : rh.owned.end])
        local_dst = np.full((rh.owned_len, n_coeffs), np.nan)
        return dsched.run_csr(
            comm,
            plan=plan,
            source_local=local_src,
            output_local=local_dst,
            edge_arrays={"weights": weights},
            col_idx_arg="cols",
            source_arg="src_multipoles",
            output_arg="dst_locals",
            overlap=True,
        )

    per_rank = LoopbackMPIComm.run_world(comm_size, _run_rank_csr)
    dst_dist = np.concatenate([arr for arr, _ in per_rank if arr.shape[0] > 0], axis=0)
    np.testing.assert_allclose(dst_dist, dst_ref, rtol=0.0, atol=1e-14)


def test_verify_csr_halo_plan_rejects_remote_leak_in_interior() -> None:
    """Tampering an interior row to include a remote neighbor fails ISL check."""
    row_ptr, col_idx, _ = _build_fmm_morton_collar_csr(24)
    plan = compute_csr_halo_plan(24, 2, row_ptr, col_idx, use_isl=True)
    r0, r1 = plan.ranks
    assert r0.boundary_rows, "expected at least one boundary row on rank 0"
    leaked_row = r0.boundary_rows[0]
    from loopty.pipeline.mpi import CSRRankHalo

    bad_r0 = CSRRankHalo(
        rank=r0.rank,
        comm_size=r0.comm_size,
        owned=r0.owned,
        interior_rows=(*r0.interior_rows, leaked_row),
        boundary_rows=tuple(b for b in r0.boundary_rows if b != leaked_row),
        ghost_global_indices=r0.ghost_global_indices,
        ghost_slot_map=r0.ghost_slot_map,
        sends=r0.sends,
        recvs=r0.recvs,
        interior_row_ptr=r0.interior_row_ptr,
        interior_col_idx=r0.interior_col_idx,
        interior_edge_indices=r0.interior_edge_indices,
        boundary_row_ptr=r0.boundary_row_ptr,
        boundary_col_idx=r0.boundary_col_idx,
        boundary_edge_indices=r0.boundary_edge_indices,
    )
    with pytest.raises(MPIPartitionError, match="remote ghost"):
        verify_csr_halo_plan(
            plan.partition, (bad_r0, r1), row_ptr.tolist(), col_idx.tolist()
        )


# }}}


# {{{ 5. Collective reductions (allreduce_mpi + Schedule.distribute_mpi(reduce_op=...))


@pytest.mark.parametrize("comm_size", [1, 2, 4, 8])
@pytest.mark.parametrize("op", ["sum", "max", "min", "prod"])
def test_allreduce_mpi_scalars_and_arrays(comm_size: int, op: str) -> None:
    """``allreduce_mpi`` matches NumPy reductions across all ranks."""
    vals = [float(r + 1.5) for r in range(comm_size)]
    arrs = [np.array([r + 1.0, (r + 1.0) * 2.0]) for r in range(comm_size)]
    ref_fn = {"sum": np.sum, "max": np.max, "min": np.min, "prod": np.prod}[op]
    expected_scalar = float(ref_fn(vals))
    expected_arr = ref_fn(np.stack(arrs, axis=0), axis=0)

    def _worker(comm: LoopbackMPIComm) -> tuple[float, np.ndarray]:
        s = allreduce_mpi(comm, vals[comm.rank], op=op)
        a = allreduce_mpi(comm, arrs[comm.rank], op=op)
        return float(s), a

    res = LoopbackMPIComm.run_world(comm_size, _worker)
    for s, a in res:
        np.testing.assert_allclose(s, expected_scalar, rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(a, expected_arr, rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize("comm_size", [1, 2, 3, 4, 7, 8])
def test_distributed_dot_product_allreduce_parity(comm_size: int) -> None:
    """Unchanged dot-product ``@kernel`` distributed with ``reduce_op='sum'``."""
    rng = np.random.default_rng(1010)
    sched = Schedule(dot_reduce_kernel)
    ref_c = sched.compile_c()
    dsched = sched.distribute_mpi(
        axis=0, halo=(0, 0), reduce_op="sum", backend="native_c"
    )

    for n in [67, 5]:  # includes P > N with empty trailing ranks!
        a = rng.standard_normal(n)
        b = rng.standard_normal(n)
        out_ref = np.zeros(1, dtype=np.float64)
        ref_c(a=a, b=b, out=out_ref)

        out, stats = dsched.run_global_loopback(
            comm_size,
            inputs={"a": a, "b": b},
            outputs={"out": np.empty(1, dtype=np.float64)},
        )
        np.testing.assert_allclose(out["out"], out_ref, rtol=1e-13, atol=1e-13)
        assert len(stats) == comm_size


# }}}


# {{{ 6. Latency-hiding overlap & telemetry verification


def test_overlapped_pipeline_hides_simulated_wire_latency() -> None:
    """3-stage overlap hides wire flight behind interior compute & reports telemetry."""
    n = 128
    comm_size = 4
    rng = np.random.default_rng(1111)
    x = rng.standard_normal(n)

    def timed_stencil(*, x: np.ndarray, y: np.ndarray) -> None:
        # Spend proportional work so interior (~28 elems) takes ~16ms while
        # boundary (~2 elems) takes ~1ms, making overlap directly observable.
        time.sleep(0.00055 * x.shape[0])
        left = np.empty_like(x)
        left[0] = x[0]
        left[1:] = x[:-1]
        right = np.empty_like(x)
        right[-1] = x[-1]
        right[:-1] = x[1:]
        y[:] = 0.25 * left + 0.5 * x + 0.25 * right

    dsched = DistributedMPISchedule(
        timed_stencil, axis=0, halo=(1, 1), backend="native"
    )
    out_overlap, stats_overlap = dsched.run_global_loopback(
        comm_size,
        inputs={"x": x},
        outputs={"y": np.empty_like(x)},
        simulated_latency_s=0.014,
        overlap=True,
    )
    out_serial, stats_serial = dsched.run_global_loopback(
        comm_size,
        inputs={"x": x},
        outputs={"y": np.empty_like(x)},
        simulated_latency_s=0.014,
        overlap=False,
    )

    # Bit-exact parity between overlapped and non-overlapped schedules.
    np.testing.assert_array_equal(out_overlap["y"], out_serial["y"])

    # Verify all telemetry fields are populated and sane.
    mean_overlap_ratio = float(np.mean([s.overlap_ratio for s in stats_overlap]))
    mean_wait_overlap = float(np.mean([s.t_wait for s in stats_overlap]))
    mean_wait_serial = float(np.mean([s.t_wait for s in stats_serial]))

    assert mean_overlap_ratio > 0.45, (
        f"expected strong overlap, got {mean_overlap_ratio}"
    )
    assert mean_wait_overlap < mean_wait_serial * 0.6
    assert all(s.overlap_ratio == 0.0 for s in stats_serial)
    for st in stats_overlap:
        assert st.t_pack >= 0.0
        assert st.t_comm_post >= 0.0
        assert st.t_interior_comp > 0.0
        assert st.t_wait >= 0.0
        assert st.t_boundary_comp > 0.0
        assert 0.0 <= st.overlap_ratio <= 1.0
        assert st.bytes_sent > 0
        assert st.bytes_recv > 0


# }}}


# {{{ 7. Standalone C99 + MPI driver codegen & syntax compilation check


def test_emit_mpi_halo_driver_c_compiles_cleanly_c99(tmp_path: Path) -> None:
    """Emitted C99+MPI drivers (regular, allreduce, CSR) compile with 0 warnings."""
    dsched = Schedule(stencil_1d_3pt).distribute_mpi(axis=0, halo=(1, 1))
    src_reg = dsched.emit_c_driver(dtype="double", embed_kernel=True)
    src_red = emit_mpi_halo_driver_c(
        Schedule(stencil_1d_3pt),
        halo=(1, 2),
        periodic=True,
        reduce_op="sum",
        dtype="double",
    )
    src_csr = emit_mpi_halo_driver_c(
        Schedule(fmm_csr_m2l_collar),
        dtype="double",
        irregular_csr=True,
    )

    for code in (src_reg, src_red):
        assert "#include <mpi.h>" in code
        assert "MPI_Irecv(" in code
        assert "MPI_Isend(" in code
        assert "MPI_Waitall(" in code
    assert "MPI_Allreduce(" in src_red
    assert "MPI_Ineighbor_alltoallv(" in src_csr
    assert "MPI_Wait(" in src_csr

    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        pytest.skip("no C compiler available for syntax verification")

    # Minimal MPI stub header proving emitted C99 drivers pass -Wall -Wextra.
    stub_dir = tmp_path / "mpi_stub"
    stub_dir.mkdir()
    (stub_dir / "mpi.h").write_text(
        """#ifndef STUB_MPI_H
#define STUB_MPI_H
typedef int MPI_Comm;
typedef int MPI_Datatype;
typedef int MPI_Op;
typedef int MPI_Request;
typedef int MPI_Status;
#define MPI_DOUBLE 1
#define MPI_FLOAT 2
#define MPI_INT32_T 3
#define MPI_INT64_T 4
#define MPI_SUM 1
#define MPI_MAX 2
#define MPI_MIN 3
#define MPI_PROD 4
#define MPI_SUCCESS 0
#define MPI_ERR_NO_MEM 12
#define MPI_PROC_NULL (-1)
#define MPI_REQUEST_NULL 0
#define MPI_STATUS_IGNORE ((MPI_Status *)0)
#define MPI_STATUSES_IGNORE ((MPI_Status *)0)
int MPI_Comm_rank(MPI_Comm comm, int *rank);
int MPI_Comm_size(MPI_Comm comm, int *size);
int MPI_Irecv(void *buf, int count, MPI_Datatype dt, int src,
              int tag, MPI_Comm comm, MPI_Request *req);
int MPI_Isend(const void *buf, int count, MPI_Datatype dt, int dst,
              int tag, MPI_Comm comm, MPI_Request *req);
int MPI_Wait(MPI_Request *req, MPI_Status *status);
int MPI_Waitall(int count, MPI_Request reqs[], MPI_Status statuses[]);
int MPI_Allreduce(const void *sendbuf, void *recvbuf, int count,
                  MPI_Datatype dt, MPI_Op op, MPI_Comm comm);
int MPI_Ineighbor_alltoallv(const void *sendbuf, const int sendcounts[],
                            const int sdispls[], MPI_Datatype sendtype,
                            void *recvbuf, const int recvcounts[],
                            const int rdispls[], MPI_Datatype recvtype,
                            MPI_Comm comm, MPI_Request *req);
#endif
""",
        encoding="utf-8",
    )

    for idx, src in enumerate((src_reg, src_red, src_csr)):
        c_file = tmp_path / f"driver_{idx}.c"
        c_file.write_text(src, encoding="utf-8")
        proc = subprocess.run(
            [
                cc,
                "-std=c99",
                "-Wall",
                "-Wextra",
                "-fsyntax-only",
                f"-I{stub_dir}",
                str(c_file),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"driver_{idx}.c failed:\n{proc.stderr}"


# }}}


# {{{ 8. Communicator backend selection & optional real mpi4py multi-rank test


def test_auto_comm_and_backend_guards() -> None:
    """``auto_comm`` falls back cleanly when mpi4py is absent and rejects bad ops."""
    if not is_mpi4py_available():
        comm = auto_comm()
        assert isinstance(comm, LoopbackMPIComm)
        assert comm.rank == 0 and comm.size == 1
        with pytest.raises(MPICommError, match="mpi4py"):
            MPI4PyComm()

    # Pass-through adapter identity
    lb = LoopbackMPIComm(rank=0, size=1)
    assert auto_comm(lb) is lb
    assert compute_rank_partition(10, 3) == (
        IndexRange(0, 4),
        IndexRange(4, 7),
        IndexRange(7, 10),
    )
    with pytest.raises(ValueError, match="unsupported MPI reduction op"):
        allreduce_mpi(lb, 1.0, op="bogus")


def test_real_mpi4py_mpirun_parity_if_installed(tmp_path: Path) -> None:
    """If ``mpi4py`` and ``mpirun``/``mpiexec`` are installed, run real 4-rank MPI."""
    launcher = shutil.which("mpiexec") or shutil.which("mpirun")
    if not is_mpi4py_available() or launcher is None:
        pytest.skip("mpi4py and mpiexec/mpirun not both available locally")

    script = tmp_path / "mpi4py_parity.py"
    script.write_text(
        """from __future__ import annotations
import numpy as np
from loopty import Arr, Fin, Real, Schedule, kernel
from loopty.pipeline.mpi import MPI4PyComm

@kernel
def s1d(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    nx = x.dom.size
    for i in y.dom:
        im1 = i - 1 if i > 0 else 0
        ip1 = i + 1 if i + 1 < nx else nx - 1
        if (im1 >= 0) & (im1 < nx) & (ip1 >= 0) & (ip1 < nx):
            y[i] = 0.25 * x[im1] + 0.5 * x[i] + 0.25 * x[ip1]

comm = MPI4PyComm()
n = 41
x_global = np.linspace(-2.0, 3.0, n)
sched = Schedule(s1d)
ref = np.empty_like(x_global)
sched.compile_c()(x=x_global, y=ref)

dsched = sched.distribute_mpi(axis=0, halo=(1, 1))
part = dsched.partition(n, comm.size)
sub = part.for_rank(comm.rank)
out, stats = dsched.run(
    comm,
    inputs={"x": x_global[sub.owned.start:sub.owned.end].copy()},
    total_size=n,
)
np.testing.assert_array_equal(out["y"], ref[sub.owned.start:sub.owned.end])
""",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [launcher, "-n", "4", sys.executable, str(script)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"mpi4py 4-rank parity failed:\n{proc.stderr}"


# }}}
