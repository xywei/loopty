"""Tests for ``loopty.pipeline.mpi_nd``: 2D/3D Cartesian MPI, halos & collectives."""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from lanky.ledger import Status

from loopty import Arr, Fin, Real, Schedule, dims, kernel, reduce_sum
from loopty.pipeline.mpi import MPICommError, MPIPartitionError
from loopty.pipeline.mpi_nd import (
    BoxND,
    CartesianProcessGrid,
    DistributedReduction,
    DomainDecompositionND,
    HaloExchangeND,
    InProcessMPIComm,
    MPIRunStatsND,
    RankSubdomainND,
    allgather_nd,
    allreduce_nd,
    emit_mpi_nd_halo_driver_c,
    overlap_nd_halo,
    verify_partition_nd,
)

nx, ny, nz = dims("nx ny nz")


# {{{ Unchanged @kernel math specs (zero MPI code inside any @kernel!)


@kernel
def stencil_1d_3pt(
    x: Arr[Fin[nx], Real],
    y: Arr[Fin[nx], Real],
):
    """Clamped 1D 3-point stencil."""
    for i in y.dom:
        im1 = i - 1 if i > 0 else 0
        ip1 = i + 1 if i + 1 < nx else nx - 1
        if (im1 >= 0) & (im1 < nx) & (ip1 >= 0) & (ip1 < nx):
            y[i] = 0.25 * x[im1] + 0.5 * x[i] + 0.25 * x[ip1]


@kernel
def stencil_2d_5pt(
    u: Arr[Fin[nx], Fin[ny], Real],
    out: Arr[Fin[nx], Fin[ny], Real],
):
    """Clamped 2D 5-point stencil."""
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
            out[i, j] = 0.5 * u[i, j] + 0.125 * (
                u[im1, j] + u[ip1, j] + u[i, jm1] + u[i, jp1]
            )


@kernel
def stencil_2d_5pt_periodic(
    u: Arr[Fin[nx], Fin[ny], Real],
    out: Arr[Fin[nx], Fin[ny], Real],
):
    """Periodic 2D 5-point stencil."""
    for i, j in out.dom:
        im1 = i - 1 if i > 0 else nx - 1
        ip1 = i + 1 if i + 1 < nx else 0
        jm1 = j - 1 if j > 0 else ny - 1
        jp1 = j + 1 if j + 1 < ny else 0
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
            out[i, j] = 0.4 * u[i, j] + 0.15 * (
                u[im1, j] + u[ip1, j] + u[i, jm1] + u[i, jp1]
            )


@kernel
def stencil_2d_9pt(
    u: Arr[Fin[nx], Fin[ny], Real],
    out: Arr[Fin[nx], Fin[ny], Real],
):
    """Clamped 2D 9-point box stencil (requires face + corner halos)."""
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
                0.4 * u[i, j]
                + 0.1 * (u[im1, j] + u[ip1, j] + u[i, jm1] + u[i, jp1])
                + 0.05 * (u[im1, jm1] + u[im1, jp1] + u[ip1, jm1] + u[ip1, jp1])
            )


@kernel
def stencil_3d_7pt(
    u: Arr[Fin[nx], Fin[ny], Fin[nz], Real],
    out: Arr[Fin[nx], Fin[ny], Fin[nz], Real],
):
    """3D 7-point stencil with Dirichlet boundary (2 trace paths; fast ISL)."""
    for i, j, k in out.dom:
        if (
            (i > 0)
            & (i + 1 < nx)
            & (j > 0)
            & (j + 1 < ny)
            & (k > 0)
            & (k + 1 < nz)
        ):
            out[i, j, k] = 0.4 * u[i, j, k] + 0.1 * (
                u[i - 1, j, k]
                + u[i + 1, j, k]
                + u[i, j - 1, k]
                + u[i, j + 1, k]
                + u[i, j, k - 1]
                + u[i, j, k + 1]
            )
        else:
            out[i, j, k] = u[i, j, k]


@kernel
def dot_2d_reduce(
    a: Arr[Fin[nx], Fin[ny], Real],
    b: Arr[Fin[nx], Fin[ny], Real],
    out: Arr[Fin[1], Real],
):
    """Unchanged 2D dot-product kernel for distributed allreduce."""
    out[0] = reduce_sum(a[i, j] * b[i, j] for i in Fin[nx] for j in Fin[ny])


# }}}


# {{{ 1. Lazy import discipline & thin re-exports


def test_importing_mpi_nd_is_strictly_lazy() -> None:
    """``import loopty.pipeline.mpi_nd`` loads zero heavy compiler/MPI modules."""
    probe = (
        "import sys\n"
        "import loopty\n"
        "import loopty.pipeline.mpi_nd\n"
        "from loopty.pipeline.mpi import CartesianProcessGrid, DistributedReduction\n"
        "assert CartesianProcessGrid is loopty.pipeline.mpi_nd.CartesianProcessGrid\n"
        "assert DistributedReduction is loopty.pipeline.mpi_nd.DistributedReduction\n"
        "heavy = ('loopy', 'islpy', 'pyopencl', 'lanky', 'numpy', "
        "'mpi4py', 'cupy', 'cuda')\n"
        "loaded = [m for m in heavy if m in sys.modules]\n"
        "assert not loaded, loaded\n"
    )
    subprocess.run([sys.executable, "-c", probe], check=True)


# }}}


# {{{ 2. CartesianProcessGrid topology tests


def test_cartesian_process_grid_2d_and_3d_neighbors_and_boundaries() -> None:
    """Bijective rank/coords, neighbor/shift lookup, and clamped/periodic boundaries."""
    g2 = CartesianProcessGrid((2, 3), periodic=(False, True))
    assert g2.ndim == 2
    assert g2.size == 6
    assert g2.all_coords() == (
        (0, 0),
        (0, 1),
        (0, 2),
        (1, 0),
        (1, 1),
        (1, 2),
    )
    for r in range(g2.size):
        assert g2.rank(g2.coords(r)) == r

    # Rank 0 = (0, 0): axis 0 clamped at lo, axis 1 periodic wraps to (0, 2) = rank 2
    assert g2.neighbor(0, 0, -1) is None
    assert g2.neighbor(0, 0, +1) == 3
    assert g2.neighbor(0, 1, -1) == 2
    assert g2.neighbor(0, 1, +1) == 1
    assert g2.shift(0, 1, 1) == (2, 1)
    assert g2.is_boundary(0, 0) == (True, False)
    assert g2.is_boundary(0, 1) == (False, False)
    assert g2.boundary_flags(5) == ((False, True), (False, False))
    assert g2.neighbor_offset(0, (1, -1)) == 5  # (1, 2)
    assert g2.neighbor_offset(0, (-1, 1)) is None

    # 3D grid (2, 2, 2) fully periodic
    g3 = CartesianProcessGrid((2, 2, 2), periodic=True)
    assert g3.size == 8
    assert g3.coords(7) == (1, 1, 1)
    assert g3.neighbor_offset(0, (-1, -1, -1)) == 7
    assert g3.boundary_flags(0) == ((False, False), (False, False), (False, False))

    # Balanced factorization matching MPI_Dims_create
    assert CartesianProcessGrid.from_comm_size(12, 2).dims == (4, 3)
    assert CartesianProcessGrid.from_comm_size(8, 3).dims == (2, 2, 2)
    assert CartesianProcessGrid.from_comm_size(7, 2).dims == (7, 1)

    box = BoxND.from_bounds((1, 2), (4, 6))
    assert box.shape == (3, 4) and box.volume == 12
    assert box.contains_point((2, 3)) and not box.contains_point((4, 3))
    assert box.shifted((1, -1)).starts == (2, 1)

    with pytest.raises(IndexError):
        g2.coords(6)
    with pytest.raises(IndexError):
        g2.rank((2, 0))
    with pytest.raises(ValueError):
        CartesianProcessGrid(())


# }}}


# {{{ 3. DomainDecompositionND & ISL verify_partition_nd proofs + planted bugs


@pytest.mark.parametrize("use_isl", [True, False])
@pytest.mark.parametrize("include_corners", [False, True])
@pytest.mark.parametrize("periodic", [False, True])
def test_domain_decomposition_nd_1d_2d_3d_verified(
    use_isl: bool, include_corners: bool, periodic: bool
) -> None:
    """ISL & box verifiers certify 1D/2D/3D grids, odd shapes, and tiny bricks."""
    cases = [
        ((29,), (4,), 1),
        ((17, 23), (2, 2), 1),
        ((19, 13), (3, 2), ((1, 2), (2, 1))),
        ((5, 5), (2, 2), 2),  # tiny sub-halo bricks!
        ((11, 13, 15), (2, 2, 2), 1),
        ((3, 4), (4, 2), 1),  # empty trailing ranks!
    ]
    for shape, dims_grid, halo in cases:
        grid = CartesianProcessGrid(dims_grid, periodic=periodic)
        decomp = DomainDecompositionND(
            shape,
            grid,
            halo=halo,
            include_corners=include_corners,
            use_isl=use_isl,
        )
        assert decomp.fact.kind == "mpi-nd-domain-partition"
        assert decomp.fact.status == Status.DECIDED
        assert decomp.verifier == ("isl" if use_isl else "box_arithmetic")
        assert decomp.fact.provenance["disjoint"] is True
        assert decomp.fact.provenance["full_coverage"] is True
        assert decomp.fact.provenance["interior_overlap_safe"] is True
        assert decomp.fact.provenance["boundary_ghost_complete"] is True
        assert len(decomp) == grid.size
        assert sum(s.owned_volume for s in decomp) == int(np.prod(shape))
        # Spot-check owner_of covers corners
        assert 0 <= decomp.owner_of((0,) * len(shape)) < grid.size
        assert 0 <= decomp.owner_of(tuple(n - 1 for n in shape)) < grid.size


def test_verify_partition_nd_refuses_planted_bugs() -> None:
    """ISL ``verify_partition_nd`` refuses overlaps, gaps, leaks, and missing ghosts."""
    grid = CartesianProcessGrid((2, 2), periodic=False)
    decomp = DomainDecompositionND(
        (16, 16), grid, halo=1, include_corners=True, use_isl=True
    )

    # 1. Overlapping owned boxes
    with pytest.raises(MPIPartitionError, match="overlapping"):
        DomainDecompositionND(
            (16, 16),
            grid,
            halo=1,
            axis_splits=[[(0, 9), (7, 16)], [(0, 8), (8, 16)]],
        )

    # 2. Uncovered gap
    with pytest.raises(MPIPartitionError, match="uncovered"):
        DomainDecompositionND(
            (16, 16),
            grid,
            halo=1,
            axis_splits=[[(0, 7), (9, 16)], [(0, 8), (8, 16)]],
        )

    # 3. Interior box leaking a remote ghost dependency
    s0, s1, s2, s3 = decomp.subdomains
    bad_interior = RankSubdomainND(
        rank=s0.rank,
        coords=s0.coords,
        grid=s0.grid,
        owned=s0.owned,
        interior=s0.owned,  # claims entire owned box is interior despite remote edges!
        boundary_boxes=(),
        halo_lo=s0.halo_lo,
        halo_hi=s0.halo_hi,
        sends=s0.sends,
        recvs=s0.recvs,
    )
    with pytest.raises(MPIPartitionError, match="remote ghost"):
        verify_partition_nd(
            (bad_interior, s1, s2, s3),
            global_shape=(16, 16),
            grid=grid,
            halo=1,
            include_corners=True,
            use_isl=True,
        )

    # 4. Dropped corner recv on include_corners=True box stencil
    face_only_recvs = tuple(rec for rec in s0.recvs if rec.kind != "corner")
    dropped_tags = {rec.tag for rec in s0.recvs if rec.kind == "corner"}
    s3_trimmed = RankSubdomainND(
        rank=s3.rank,
        coords=s3.coords,
        grid=s3.grid,
        owned=s3.owned,
        interior=s3.interior,
        boundary_boxes=s3.boundary_boxes,
        halo_lo=s3.halo_lo,
        halo_hi=s3.halo_hi,
        sends=tuple(
            tr
            for tr in s3.sends
            if not (tr.peer_rank == 0 and tr.tag in dropped_tags)
        ),
        recvs=s3.recvs,
    )
    s0_no_corner = RankSubdomainND(
        rank=s0.rank,
        coords=s0.coords,
        grid=s0.grid,
        owned=s0.owned,
        interior=s0.interior,
        boundary_boxes=s0.boundary_boxes,
        halo_lo=s0.halo_lo,
        halo_hi=s0.halo_hi,
        sends=s0.sends,
        recvs=face_only_recvs,
    )
    with pytest.raises(MPIPartitionError, match="unreceived ghost"):
        verify_partition_nd(
            (s0_no_corner, s1, s2, s3_trimmed),
            global_shape=(16, 16),
            grid=grid,
            halo=1,
            include_corners=True,
            use_isl=True,
        )

    # 5. Schedule kernel ISL verification hook
    fact_with_sched = decomp.verify_partition_nd(schedule=Schedule(stencil_2d_5pt))
    assert fact_with_sched.status == Status.DECIDED
    assert fact_with_sched.provenance["kernel_facts_refuted"] == 0


# }}}


# {{{ 4. Multi-axis stencil parity (1D, 2D 5-pt/9-pt, 3D 7-pt/27-pt)


@pytest.mark.parametrize("grid_dims", [(1, 1), (2, 2), (3, 2), (2, 1)])
@pytest.mark.parametrize("periodic", [False, True])
def test_2d_5pt_stencil_exact_parity_across_grids(
    grid_dims: tuple[int, int], periodic: bool
) -> None:
    """Unchanged 2D 5-point ``@kernel`` matches serial C across 2D rank grids."""
    rng = np.random.default_rng(2026)
    shape = (17, 23)  # non-divisible on both axes!
    u = rng.standard_normal(shape)

    knl = stencil_2d_5pt_periodic if periodic else stencil_2d_5pt
    sched = Schedule(knl)
    ref = np.empty_like(u)
    sched.compile_c()(u=u, out=ref)

    grid = CartesianProcessGrid(grid_dims, periodic=periodic)
    decomp = DomainDecompositionND(shape, grid, halo=1, include_corners=False)
    exchanger = HaloExchangeND(decomp)

    out_ov, stats_ov = exchanger.run_global_loopback(
        sched, inputs={"u": u}, overlap=True
    )
    out_ser, _ = exchanger.run_global_loopback(
        sched, inputs={"u": u}, overlap=False
    )

    np.testing.assert_allclose(out_ov["out"], ref, rtol=0.0, atol=1e-15)
    np.testing.assert_array_equal(out_ov["out"], out_ser["out"])
    assert len(stats_ov) == grid.size
    if grid.size > 1:
        assert sum(s.bytes_sent for s in stats_ov) > 0
        assert sum(s.n_face_transfers for s in stats_ov) > 0
        assert all(s.n_corner_transfers == 0 for s in stats_ov)


@pytest.mark.parametrize("periodic", [False, True])
def test_2d_9pt_box_stencil_face_and_corner_parity(periodic: bool) -> None:
    """2D 9-point box stencil with ``include_corners=True`` exchanges corners."""
    rng = np.random.default_rng(2027)
    shape = (19, 15)
    u = rng.standard_normal(shape)

    if not periodic:
        sched = Schedule(stencil_2d_9pt)
        ref = np.empty_like(u)
        sched.compile_c()(u=u, out=ref)
    else:
        # Independent periodic NumPy 9-point reference
        def _ref_periodic(arr: np.ndarray) -> np.ndarray:
            return (
                0.4 * arr
                + 0.1
                * (
                    np.roll(arr, 1, axis=0)
                    + np.roll(arr, -1, axis=0)
                    + np.roll(arr, 1, axis=1)
                    + np.roll(arr, -1, axis=1)
                )
                + 0.05
                * (
                    np.roll(np.roll(arr, 1, axis=0), 1, axis=1)
                    + np.roll(np.roll(arr, 1, axis=0), -1, axis=1)
                    + np.roll(np.roll(arr, -1, axis=0), 1, axis=1)
                    + np.roll(np.roll(arr, -1, axis=0), -1, axis=1)
                )
            )

        ref = _ref_periodic(u)
        # Note: clamped kernel evaluated on periodic-padded window computes the exact
        # periodic stencil at every owned point because pad_lo == pad_hi == 1!
        sched = Schedule(stencil_2d_9pt)

    grid = CartesianProcessGrid((2, 2), periodic=periodic)
    decomp = DomainDecompositionND(shape, grid, halo=1, include_corners=True)
    exchanger = HaloExchangeND(decomp)
    out, stats = exchanger.run_global_loopback(sched, inputs={"u": u}, overlap=True)

    np.testing.assert_allclose(out["out"], ref, rtol=0.0, atol=1e-14)
    assert sum(s.n_face_transfers for s in stats) > 0
    assert sum(s.n_corner_transfers for s in stats) > 0


@pytest.mark.parametrize("grid_dims", [(2, 2, 2), (2, 2, 1)])
@pytest.mark.parametrize("periodic", [False, True])
def test_3d_7pt_stencil_exact_parity_8_ranks(
    grid_dims: tuple[int, int, int], periodic: bool
) -> None:
    """Unchanged 3D 7-point ``@kernel`` matches serial reference on 2x2x2 (8 ranks)."""
    rng = np.random.default_rng(3030)
    shape = (11, 13, 15)  # odd non-divisible 3D shape!
    u = rng.standard_normal(shape)

    sched = Schedule(stencil_3d_7pt)
    if not periodic:
        ref = np.empty_like(u)
        sched.compile_c()(u=u, out=ref)
    else:
        ref = 0.4 * u + 0.1 * (
            np.roll(u, 1, axis=0)
            + np.roll(u, -1, axis=0)
            + np.roll(u, 1, axis=1)
            + np.roll(u, -1, axis=1)
            + np.roll(u, 1, axis=2)
            + np.roll(u, -1, axis=2)
        )

    grid = CartesianProcessGrid(grid_dims, periodic=periodic)
    decomp = DomainDecompositionND(shape, grid, halo=1, include_corners=False)
    exchanger = HaloExchangeND(decomp)
    out, stats = exchanger.run_global_loopback(sched, inputs={"u": u}, overlap=True)

    np.testing.assert_allclose(out["out"], ref, rtol=0.0, atol=1e-14)
    assert len(stats) == grid.size
    assert sum(s.n_face_transfers for s in stats) > 0


def test_3d_27pt_box_stencil_faces_edges_corners_parity() -> None:
    """3D 27-point Moore stencil verifies simultaneous face + edge + corner exchange."""
    rng = np.random.default_rng(3031)
    shape = (9, 10, 11)
    u = rng.standard_normal(shape)

    def stencil_3d_27pt_native(*, u: np.ndarray, out: np.ndarray) -> None:
        pad = np.pad(u, 1, mode="edge")
        acc = np.zeros_like(u)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                for dk in (-1, 0, 1):
                    w = 0.5 if (di == 0 and dj == 0 and dk == 0) else (0.5 / 26.0)
                    acc += w * pad[
                        1 + di : 1 + di + u.shape[0],
                        1 + dj : 1 + dj + u.shape[1],
                        1 + dk : 1 + dk + u.shape[2],
                    ]
        out[:] = acc

    ref = np.empty_like(u)
    stencil_3d_27pt_native(u=u, out=ref)

    grid = CartesianProcessGrid((2, 2, 2), periodic=False)
    decomp = DomainDecompositionND(shape, grid, halo=1, include_corners=True)
    exchanger = HaloExchangeND(decomp)
    out, stats = exchanger.run_global_loopback(
        stencil_3d_27pt_native,
        inputs={"u": u},
        outputs={"out": np.empty_like(u)},
        backend="native",
        overlap=True,
    )

    np.testing.assert_allclose(out["out"], ref, rtol=0.0, atol=1e-14)
    # On 2x2x2 clamped, every rank has 3 face + 3 edge + 1 corner = 7 neighbors!
    for st in stats:
        assert st.n_face_transfers == 3
        assert st.n_edge_transfers == 3
        assert st.n_corner_transfers == 1


def test_1d_grid_and_convenience_overlap_nd_halo() -> None:
    """``overlap_nd_halo`` convenience wrapper works seamlessly on 1D grids too."""
    rng = np.random.default_rng(1010)
    x = rng.standard_normal(37)
    sched = Schedule(stencil_1d_3pt)
    ref = np.empty_like(x)
    sched.compile_c()(x=x, y=ref)

    grid = CartesianProcessGrid((4,), periodic=False)
    decomp = DomainDecompositionND((37,), grid, halo=1)

    def _worker(comm: InProcessMPIComm) -> tuple[np.ndarray, MPIRunStatsND]:
        sub = decomp.for_rank(comm.rank)
        out, st = overlap_nd_halo(
            comm,
            decomp,
            sched,
            inputs={"x": x[sub.owned.slices].copy()},
            overlap=True,
        )
        return out["y"], st

    per_rank = InProcessMPIComm.run_world(4, _worker)
    full = np.concatenate([arr for arr, _ in per_rank], axis=0)
    np.testing.assert_allclose(full, ref, rtol=0.0, atol=1e-15)


# }}}


# {{{ 5. DistributedReduction collectives (allreduce, allgather, dot, norm2, max_abs)


@pytest.mark.parametrize("comm_size", [1, 2, 4, 8])
@pytest.mark.parametrize("op", ["sum", "max", "min", "prod"])
def test_distributed_reduction_allreduce_and_allgather(
    comm_size: int, op: str
) -> None:
    """``DistributedReduction`` matches NumPy across all ops, scalars, and arrays."""
    scalars = [float(r + 1.25) for r in range(comm_size)]
    arrays = [
        np.array([[r + 1.0, -(r + 0.5)], [2.0 * r + 0.25, 3.0]], dtype=np.float64)
        for r in range(comm_size)
    ]
    ref_fn = {"sum": np.sum, "max": np.max, "min": np.min, "prod": np.prod}[op]
    exp_scalar = float(ref_fn(scalars))
    exp_array = ref_fn(np.stack(arrays, axis=0), axis=0)

    red = DistributedReduction(op=op, kind="allreduce", verify_shapes=True)
    gath = DistributedReduction(kind="allgather", verify_shapes=True)

    def _worker(
        comm: InProcessMPIComm,
    ) -> tuple[float, np.ndarray, list[float], np.ndarray]:
        s = float(red(comm, scalars[comm.rank]))
        a = red.execute(comm, arrays[comm.rank])
        g = gath.execute(comm, scalars[comm.rank])
        cat = DistributedReduction.allgather_concat(
            comm, np.array([comm.rank, comm.rank + 10], dtype=np.int64)
        )
        return s, a, g, cat

    results = InProcessMPIComm.run_world(comm_size, _worker)
    exp_cat = np.concatenate(
        [np.array([r, r + 10], dtype=np.int64) for r in range(comm_size)]
    )
    for s, a, g, cat in results:
        np.testing.assert_allclose(s, exp_scalar, rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(a, exp_array, rtol=1e-14, atol=1e-14)
        assert g == scalars
        np.testing.assert_array_equal(cat, exp_cat)


def test_distributed_dot_norm2_max_abs_and_2d_kernel_allreduce() -> None:
    """Global dot/norm/max_abs & 2D ``@kernel`` allreduce match serial references."""
    rng = np.random.default_rng(5050)
    shape = (23, 19)
    a = rng.standard_normal(shape)
    b = rng.standard_normal(shape)

    grid = CartesianProcessGrid((2, 2))
    decomp = DomainDecompositionND(shape, grid, halo=0)

    def _worker(comm: InProcessMPIComm) -> tuple[float, float, float]:
        sub = decomp.for_rank(comm.rank)
        al = a[sub.owned.slices].copy()
        bl = b[sub.owned.slices].copy()
        return (
            DistributedReduction.dot(comm, al, bl),
            DistributedReduction.norm2(comm, al),
            DistributedReduction.max_abs(comm, al),
        )

    per_rank = InProcessMPIComm.run_world(grid.size, _worker)
    ref_dot = float(np.sum(a * b))
    ref_norm = float(np.linalg.norm(a))
    ref_max = float(np.max(np.abs(a)))
    for d_val, n_val, m_val in per_rank:
        np.testing.assert_allclose(d_val, ref_dot, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(n_val, ref_norm, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(m_val, ref_max, rtol=1e-14, atol=1e-14)

    # Unchanged 2D dot-product @kernel via HaloExchangeND + reduce_op="sum"
    sched = Schedule(dot_2d_reduce)
    out_ref = np.zeros(1, dtype=np.float64)
    sched.compile_c()(a=a, b=b, out=out_ref)

    exchanger = HaloExchangeND(decomp)
    out_dist, _ = exchanger.run_global_loopback(
        sched,
        inputs={"a": a, "b": b},
        outputs={"out": np.empty(1, dtype=np.float64)},
        reduce_op="sum",
    )
    np.testing.assert_allclose(out_dist["out"], out_ref, rtol=1e-13, atol=1e-13)


def test_distributed_reduction_rejects_shape_mismatch_and_bad_args() -> None:
    """``verify_shapes=True`` catches cross-rank shape mismatches cleanly."""
    red = DistributedReduction(op="sum", verify_shapes=True)

    def _bad_worker(comm: InProcessMPIComm) -> np.ndarray:
        arr = np.ones((2,) if comm.rank == 0 else (3,), dtype=np.float64)
        return red.execute(comm, arr)

    with pytest.raises(MPICommError, match="shape/dtype mismatch"):
        InProcessMPIComm.run_world(2, _bad_worker)

    with pytest.raises(ValueError, match="unsupported collective kind"):
        DistributedReduction(kind="bogus")
    with pytest.raises(ValueError, match="unsupported MPI reduction op"):
        allreduce_nd(InProcessMPIComm(0, 1), 1.0, op="median")
    assert allgather_nd(InProcessMPIComm(0, 1), 42) == [42]


# }}}


# {{{ 6. Interior / boundary overlap verification under simulated wire latency


def test_2d_overlap_hides_simulated_wire_latency() -> None:
    """2D multi-axis overlap hides wire flight behind interior brick compute."""
    shape = (32, 32)
    rng = np.random.default_rng(6060)
    u = rng.standard_normal(shape)

    def timed_2d_stencil(*, u: np.ndarray, out: np.ndarray) -> None:
        # Proportional sleep so interior (15x15=225) takes ~18ms while each thin
        # boundary slab (~16 elements) takes ~1.3ms.
        time.sleep(0.00008 * u.size)
        pad = np.pad(u, 1, mode="edge")
        out[:] = 0.5 * u + 0.125 * (
            pad[:-2, 1:-1] + pad[2:, 1:-1] + pad[1:-1, :-2] + pad[1:-1, 2:]
        )

    grid = CartesianProcessGrid((2, 2), periodic=False)
    decomp = DomainDecompositionND(shape, grid, halo=1, include_corners=False)
    exchanger = HaloExchangeND(decomp)

    out_ov, stats_ov = exchanger.run_global_loopback(
        timed_2d_stencil,
        inputs={"u": u},
        outputs={"out": np.empty_like(u)},
        backend="native",
        simulated_latency_s=0.015,
        overlap=True,
    )
    out_ser, stats_ser = exchanger.run_global_loopback(
        timed_2d_stencil,
        inputs={"u": u},
        outputs={"out": np.empty_like(u)},
        backend="native",
        simulated_latency_s=0.015,
        overlap=False,
    )

    np.testing.assert_array_equal(out_ov["out"], out_ser["out"])
    mean_ratio = float(np.mean([s.overlap_ratio for s in stats_ov]))
    mean_wait_ov = float(np.mean([s.t_wait for s in stats_ov]))
    mean_wait_ser = float(np.mean([s.t_wait for s in stats_ser]))

    assert mean_ratio > 0.45, f"expected strong 2D overlap, got {mean_ratio}"
    assert mean_wait_ov < mean_wait_ser * 0.6
    assert all(s.overlap_ratio == 0.0 for s in stats_ser)
    for st in stats_ov:
        assert st.grid_dims == (2, 2)
        assert st.t_interior_comp > 0.0
        assert st.t_boundary_comp > 0.0
        assert st.bytes_sent > 0 and st.bytes_recv > 0
        assert st.n_face_transfers == 2


# }}}


# {{{ 7. C99 + MPI 2D/3D Cartesian driver codegen & syntax compilation check


def test_emit_mpi_nd_halo_driver_c_compiles_cleanly_c99(tmp_path: Path) -> None:
    """Emitted 2D & 3D C99+MPI Cartesian drivers compile cleanly under -Wall -Wextra."""
    src_2d = emit_mpi_nd_halo_driver_c(
        Schedule(stencil_2d_5pt),
        ndim=2,
        halo=1,
        periodic=False,
        dtype="double",
        embed_kernel=True,
    )
    src_2d_red = emit_mpi_nd_halo_driver_c(
        Schedule(stencil_2d_5pt_periodic),
        ndim=2,
        halo=((1, 2), (2, 1)),
        periodic=(True, False),
        reduce_op="sum",
        dtype="double",
    )
    src_3d_red = emit_mpi_nd_halo_driver_c(
        Schedule(stencil_3d_7pt),
        ndim=3,
        halo=1,
        periodic=True,
        reduce_op="max",
        dtype="float",
    )

    for code in (src_2d, src_2d_red, src_3d_red):
        assert "#include <mpi.h>" in code
        assert "MPI_Cart_create(" in code
        assert "MPI_Cart_shift(" in code
        assert "MPI_Irecv(" in code
        assert "MPI_Isend(" in code
        assert "MPI_Waitall(" in code
    assert "MPI_Allreduce(" in src_2d_red
    assert "MPI_Allreduce(" in src_3d_red
    assert "MPI_MAX" in src_3d_red

    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        pytest.skip("no C compiler available for syntax check")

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
#define MPI_COMM_NULL 0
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
#define MPI_STATUSES_IGNORE ((MPI_Status *)0)
int MPI_Cart_create(MPI_Comm comm_old, int ndims, const int dims[],
                    const int periods[], int reorder, MPI_Comm *comm_cart);
int MPI_Cart_shift(MPI_Comm comm, int direction, int disp,
                   int *rank_source, int *rank_dest);
int MPI_Comm_free(MPI_Comm *comm);
int MPI_Irecv(void *buf, int count, MPI_Datatype dt, int src,
              int tag, MPI_Comm comm, MPI_Request *req);
int MPI_Isend(const void *buf, int count, MPI_Datatype dt, int dst,
              int tag, MPI_Comm comm, MPI_Request *req);
int MPI_Waitall(int count, MPI_Request reqs[], MPI_Status statuses[]);
int MPI_Allreduce(const void *sendbuf, void *recvbuf, int count,
                  MPI_Datatype dt, MPI_Op op, MPI_Comm comm);
#endif
""",
        encoding="utf-8",
    )

    for idx, src in enumerate((src_2d, src_2d_red, src_3d_red)):
        c_file = tmp_path / f"cart_driver_{idx}.c"
        c_file.write_text(src, encoding="utf-8")
        proc = subprocess.run(
            [
                cc,
                "-std=c99",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fsyntax-only",
                f"-I{stub_dir}",
                str(c_file),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"cart_driver_{idx}.c failed:\n{proc.stderr}"


# }}}
