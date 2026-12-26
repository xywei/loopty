"""Multi-dimensional (2D/3D/N-D) MPI domain decomposition, halo exchange & collectives.

Phase 2 sibling module to :mod:`loopty.pipeline.mpi`. Provides:

- :class:`CartesianProcessGrid`: 1D/2D/3D/$N$-D Cartesian rank topology with
  neighbor lookup, shift queries, physical boundary flags, and per-axis
  periodicity.
- :class:`DomainDecompositionND` and :func:`verify_partition_nd`: block/brick
  decomposition of an $N$-D domain across a :class:`CartesianProcessGrid` with
  exact ISL-verified proofs of disjointness, full coverage, interior/boundary
  overlap safety, and face/edge/corner ghost completeness.
- :class:`HaloExchangeND` and :func:`overlap_nd_halo`: non-blocking multi-axis
  face/edge/corner halo exchange (``irecv``/``isend``/``waitall``) with
  3-stage interior/boundary latency-hiding overlap over unchanged Loopty
  ``@kernel`` / ``Schedule`` definitions.
- :class:`DistributedReduction`: verified ``allreduce`` (``sum``, ``max``,
  ``min``, ``prod``) and ``allgather`` collectives over any
  :class:`~loopty.pipeline.mpi.MPICommAdapter` (working identically on
  :class:`InProcessMPIComm` and :class:`MPI4PyCommAdapter`).
- :func:`emit_mpi_nd_halo_driver_c`: standalone C99 + ``<mpi.h>`` 2D/3D
  Cartesian halo exchange and ``MPI_Allreduce`` driver emitter.

Strictly lazy: importing :mod:`loopty.pipeline.mpi_nd` imports zero heavy
dependencies (no ``loopy``, ``islpy``, ``pyopencl``, ``lanky``, ``numpy``,
``mpi4py``, ``cupy``, or ``cuda``).
"""

from __future__ import annotations

import itertools
import math
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, overload

from loopty.pipeline.mpi import (
    IndexRange,
    LoopbackMPIComm,
    MPI4PyComm,
    MPICommAdapter,
    MPICommError,
    MPIPartitionError,
    MPIRequest,
    _c_mpi_datatype,
    _c_mpi_reduce_op,
    _compile_runner,
    _compute_overlap_ratio,
    _find_owner_runs,
    _find_owner_runs_contiguous,
    _infer_output_names,
    _invoke_runner,
    _normalize_halo,
    _normalize_reduce_op,
    _reduction_identity,
    _require_int,
    auto_comm,
    compute_rank_partition,
)

if TYPE_CHECKING:
    import numpy as np

#: Convenient alias for zero-dependency in-process multi-rank testing.
InProcessMPIComm = LoopbackMPIComm
#: Convenient alias for the real ``mpi4py`` communicator adapter.
MPI4PyCommAdapter = MPI4PyComm

__all__ = [
    "BoxND",
    "CartesianProcessGrid",
    "DistributedReduction",
    "DomainDecompositionND",
    "HaloExchangeND",
    "HaloTransferND",
    "InProcessMPIComm",
    "LocalCopyND",
    "MPI4PyCommAdapter",
    "MPIRunStatsND",
    "PendingHaloExchangeND",
    "RankSubdomainND",
    "allgather_nd",
    "allreduce_nd",
    "emit_mpi_nd_halo_driver_c",
    "overlap_nd_halo",
    "verify_partition_nd",
]


# {{{ Normalization & Internal Helpers


def _normalize_shape(shape: Sequence[int], name: str = "shape") -> tuple[int, ...]:
    if isinstance(shape, (str, bytes)) or not isinstance(shape, Sequence):
        raise TypeError(f"{name} must be a sequence of integers")
    if len(shape) == 0:
        raise ValueError(f"{name} must be non-empty")
    return tuple(
        _require_int(v, f"{name}[{i}]", minimum=0) for i, v in enumerate(shape)
    )


def _normalize_dims(dims: Sequence[int], name: str = "dims") -> tuple[int, ...]:
    if isinstance(dims, (str, bytes)) or not isinstance(dims, Sequence):
        raise TypeError(f"{name} must be a sequence of positive integers")
    if len(dims) == 0:
        raise ValueError(f"{name} must be non-empty")
    return tuple(_require_int(v, f"{name}[{i}]", minimum=1) for i, v in enumerate(dims))


def _normalize_periodic(
    periodic: bool | Sequence[bool], ndim: int
) -> tuple[bool, ...]:
    if isinstance(periodic, bool):
        return (periodic,) * ndim
    if isinstance(periodic, (str, bytes)) or not isinstance(periodic, Sequence):
        raise TypeError("periodic must be a bool or a sequence of bools")
    if len(periodic) != ndim:
        raise ValueError(
            f"periodic length ({len(periodic)}) must match ndim ({ndim})"
        )
    return tuple(bool(p) for p in periodic)


def _normalize_halo_nd(
    halo: int | tuple[int, int] | Sequence[int | tuple[int, int]],
    ndim: int,
) -> tuple[tuple[int, int], ...]:
    """Normalize per-axis halos into ``((lo_0, hi_0), ..., (lo_{D-1}, hi_{D-1}))``."""
    if isinstance(halo, bool):
        raise TypeError("halo must be an integer or sequence, not bool")
    if isinstance(halo, int):
        h = _require_int(halo, "halo", minimum=0)
        return ((h, h),) * ndim
    if isinstance(halo, (str, bytes)) or not isinstance(halo, Sequence):
        raise TypeError(f"unsupported halo specification: {type(halo).__name__}")
    items = list(halo)
    if len(items) != ndim:
        raise ValueError(
            f"halo sequence length ({len(items)}) must match ndim ({ndim}); "
            "pass an int for uniform halo or a sequence of length ndim"
        )
    out: list[tuple[int, int]] = []
    for ax, item in enumerate(items):
        if isinstance(item, (tuple, list)):
            out.append(_normalize_halo(tuple(item)))
        else:
            h = _require_int(item, f"halo[{ax}]", minimum=0)
            out.append((h, h))
    return tuple(out)


def _direction_id(direction: tuple[int, ...]) -> int:
    """Bijective integer code for a direction vector in ``{-1, 0, +1}^D``."""
    code = 0
    stride = 1
    for d in direction:
        code += (d + 1) * stride
        stride *= 3
    return code


def _transfer_kind(direction: tuple[int, ...]) -> str:
    """Classify a non-zero offset as ``'face'``, ``'edge'``, or ``'corner'``."""
    nz = sum(1 for d in direction if d != 0)
    ndim = len(direction)
    if nz <= 1:
        return "face"
    if nz == ndim:
        return "corner"
    return "edge"


def _make_nd_tag(
    tag_base: int, direction: tuple[int, ...], seq: int, *, input_idx: int = 0
) -> int:
    """Deterministic collision-free MPI tag for ``(input_idx, direction, seq)``."""
    ndim = len(direction)
    dir_span = (3**ndim) * 32
    return int(tag_base + input_idx * dir_span + _direction_id(direction) * 32 + seq)


# }}}


# {{{ Core N-D Geometry & Process Grid Data Structures


@dataclass(frozen=True)
class BoxND:
    """Half-open $N$-D Cartesian box ``[lo_0, hi_0) x ... x [lo_{D-1}, hi_{D-1})``."""

    ranges: tuple[IndexRange, ...]

    def __post_init__(self) -> None:
        if not self.ranges:
            raise ValueError("BoxND requires at least one IndexRange")
        for i, rng in enumerate(self.ranges):
            if not isinstance(rng, IndexRange):
                raise TypeError(
                    f"BoxND.ranges[{i}] must be IndexRange, got {type(rng).__name__}"
                )

    @classmethod
    def from_bounds(cls, starts: Sequence[int], ends: Sequence[int]) -> BoxND:
        if len(starts) != len(ends) or len(starts) == 0:
            raise ValueError("starts and ends must have the same non-zero length")
        return cls(tuple(IndexRange(s, e) for s, e in zip(starts, ends, strict=True)))

    @classmethod
    def empty(cls, ndim: int, origin: Sequence[int] | None = None) -> BoxND:
        pts = (0,) * ndim if origin is None else tuple(origin)
        return cls(tuple(IndexRange(p, p) for p in pts))

    @property
    def ndim(self) -> int:
        return len(self.ranges)

    @property
    def starts(self) -> tuple[int, ...]:
        return tuple(r.start for r in self.ranges)

    @property
    def ends(self) -> tuple[int, ...]:
        return tuple(r.end for r in self.ranges)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(r.length for r in self.ranges)

    @property
    def volume(self) -> int:
        return math.prod(r.length for r in self.ranges)

    @property
    def is_empty(self) -> bool:
        return any(r.is_empty for r in self.ranges)

    @property
    def slices(self) -> tuple[slice, ...]:
        return tuple(r.slice for r in self.ranges)

    def contains_point(self, point: Sequence[int]) -> bool:
        if len(point) != self.ndim:
            raise ValueError(
                f"point dimension ({len(point)}) != BoxND ndim ({self.ndim})"
            )
        return all(
            rng.start <= pt < rng.end
            for rng, pt in zip(self.ranges, point, strict=True)
        )

    def shifted(self, offsets: Sequence[int]) -> BoxND:
        if len(offsets) != self.ndim:
            raise ValueError(
                f"offsets length ({len(offsets)}) != BoxND ndim ({self.ndim})"
            )
        return BoxND(
            tuple(
                IndexRange(r.start + off, r.end + off)
                for r, off in zip(self.ranges, offsets, strict=True)
            )
        )


@dataclass(frozen=True)
class CartesianProcessGrid:
    """Multi-dimensional (1D/2D/3D/$N$-D) Cartesian MPI process topology.

    Linearizes Cartesian coordinates ``(c_0, ..., c_{D-1})`` in row-major
    (C) order: ``rank = sum(c_k * prod_{m > k} dims[m])``.
    """

    dims: tuple[int, ...]
    periodic: tuple[bool, ...] = ()

    def __init__(
        self,
        dims: Sequence[int],
        *,
        periodic: bool | Sequence[bool] = False,
    ) -> None:
        norm_dims = _normalize_dims(dims, "dims")
        norm_per = _normalize_periodic(periodic, len(norm_dims))
        object.__setattr__(self, "dims", norm_dims)
        object.__setattr__(self, "periodic", norm_per)

    @classmethod
    def from_comm_size(
        cls,
        comm_size: int,
        ndim: int,
        *,
        periodic: bool | Sequence[bool] = False,
    ) -> CartesianProcessGrid:
        """Create a balanced ``ndim``-D process grid matching ``MPI_Dims_create``."""
        p = _require_int(comm_size, "comm_size", minimum=1)
        d = _require_int(ndim, "ndim", minimum=1)
        factors: list[int] = []
        rem = p
        f = 2
        while f * f <= rem:
            while rem % f == 0:
                factors.append(f)
                rem //= f
            f += 1
        if rem > 1:
            factors.append(rem)
        dims = [1] * d
        # Assign largest prime factors greedily to the currently smallest axis.
        for pf in reversed(factors):
            idx = min(range(d), key=lambda k: dims[k])
            dims[idx] *= pf
        dims.sort(reverse=True)
        return cls(tuple(dims), periodic=periodic)

    @property
    def ndim(self) -> int:
        return len(self.dims)

    @property
    def size(self) -> int:
        return math.prod(self.dims)

    def coords(self, rank: int) -> tuple[int, ...]:
        """Convert linear rank ``r in [0, size)`` to Cartesian coordinates."""
        r = _require_int(rank, "rank", minimum=0)
        if r >= self.size:
            raise IndexError(f"rank {r} out of range [0, {self.size})")
        out = [0] * self.ndim
        rem = r
        for ax in range(self.ndim - 1, -1, -1):
            rem, out[ax] = divmod(rem, self.dims[ax])
        return tuple(out)

    def rank(self, coords: Sequence[int]) -> int:
        """Convert Cartesian coordinates to linear rank (wrapping periodic axes)."""
        if len(coords) != self.ndim:
            raise ValueError(
                f"coords length ({len(coords)}) must match grid ndim ({self.ndim})"
            )
        r = 0
        for ax, raw in enumerate(coords):
            c = _require_int(raw, f"coords[{ax}]")
            dim = self.dims[ax]
            if self.periodic[ax]:
                c = c % dim
            elif c < 0 or c >= dim:
                raise IndexError(
                    f"coord {c} out of range [0, {dim}) on non-periodic axis {ax}"
                )
            r = r * dim + c
        return r

    def neighbor(self, rank: int, axis: int, delta: int) -> int | None:
        """Return neighbor rank at ``coords(rank)[axis] + delta``, or ``None``."""
        ax = _require_int(axis, "axis", minimum=0)
        if ax >= self.ndim:
            raise IndexError(f"axis {ax} out of range [0, {self.ndim})")
        step = _require_int(delta, "delta")
        c = list(self.coords(rank))
        target = c[ax] + step
        dim = self.dims[ax]
        if self.periodic[ax]:
            c[ax] = target % dim
            return self.rank(c)
        if target < 0 or target >= dim:
            return None
        c[ax] = target
        return self.rank(c)

    def neighbor_offset(self, rank: int, offsets: Sequence[int]) -> int | None:
        """Return multi-axis neighbor at ``coords(rank) + offsets``, or ``None``."""
        if len(offsets) != self.ndim:
            raise ValueError(
                f"offsets length ({len(offsets)}) must match grid ndim ({self.ndim})"
            )
        c = list(self.coords(rank))
        for ax, raw in enumerate(offsets):
            step = _require_int(raw, f"offsets[{ax}]")
            target = c[ax] + step
            dim = self.dims[ax]
            if self.periodic[ax]:
                c[ax] = target % dim
            elif 0 <= target < dim:
                c[ax] = target
            else:
                return None
        return self.rank(c)

    def shift(
        self, rank: int, axis: int, disp: int = 1
    ) -> tuple[int | None, int | None]:
        """Return ``(lo_neighbor, hi_neighbor)`` matching ``MPI_Cart_shift``."""
        d = _require_int(disp, "disp")
        return (self.neighbor(rank, axis, -d), self.neighbor(rank, axis, d))

    def is_boundary(self, rank: int, axis: int) -> tuple[bool, bool]:
        """Return ``(at_lo_physical_boundary, at_hi_physical_boundary)`` on ``axis``."""
        ax = _require_int(axis, "axis", minimum=0)
        if ax >= self.ndim:
            raise IndexError(f"axis {ax} out of range [0, {self.ndim})")
        c = self.coords(rank)[ax]
        if self.periodic[ax]:
            return (False, False)
        return (c == 0, c == self.dims[ax] - 1)

    def boundary_flags(self, rank: int) -> tuple[tuple[bool, bool], ...]:
        """Return physical ``(lo_boundary, hi_boundary)`` flags for every axis."""
        return tuple(self.is_boundary(rank, ax) for ax in range(self.ndim))

    def has_neighbor(self, rank: int, axis: int, delta: int) -> bool:
        return self.neighbor(rank, axis, delta) is not None

    def all_coords(self) -> tuple[tuple[int, ...], ...]:
        return tuple(self.coords(r) for r in range(self.size))


@dataclass(frozen=True)
class HaloTransferND:
    """Single peer-to-peer $N$-D halo transfer (face, edge, or corner box)."""

    peer_rank: int
    direction: tuple[int, ...]
    kind: str
    global_box: BoxND
    local_box: BoxND
    tag: int

    def __post_init__(self) -> None:
        _require_int(self.peer_rank, "peer_rank", minimum=0)
        _require_int(self.tag, "tag", minimum=0)
        if self.global_box.shape != self.local_box.shape:
            raise ValueError(
                f"HaloTransferND shape mismatch: global={self.global_box.shape} "
                f"vs local={self.local_box.shape}"
            )


@dataclass(frozen=True)
class LocalCopyND:
    """Local periodic wrap copy when a rank is its own periodic neighbor."""

    direction: tuple[int, ...]
    kind: str
    global_box: BoxND
    src_local_box: BoxND
    dst_ext_box: BoxND

    def __post_init__(self) -> None:
        if (
            self.global_box.shape != self.src_local_box.shape
            or self.global_box.shape != self.dst_ext_box.shape
        ):
            raise ValueError("LocalCopyND box shapes must all match")


@dataclass(frozen=True)
class RankSubdomainND:
    """Exact static $N$-D decomposition, interior/boundary split & halo plan."""

    rank: int
    coords: tuple[int, ...]
    grid: CartesianProcessGrid
    owned: BoxND
    interior: BoxND
    boundary_boxes: tuple[BoxND, ...]
    halo_lo: tuple[int, ...]
    halo_hi: tuple[int, ...]
    sends: tuple[HaloTransferND, ...]
    recvs: tuple[HaloTransferND, ...]
    local_copies: tuple[LocalCopyND, ...] = ()

    @property
    def ndim(self) -> int:
        return self.owned.ndim

    @property
    def owned_shape(self) -> tuple[int, ...]:
        return self.owned.shape

    @property
    def owned_offset(self) -> tuple[int, ...]:
        return self.halo_lo

    @property
    def extended_shape(self) -> tuple[int, ...]:
        return tuple(
            s + lo + hi
            for s, lo, hi in zip(
                self.owned.shape, self.halo_lo, self.halo_hi, strict=True
            )
        )

    @property
    def owned_volume(self) -> int:
        return self.owned.volume

    @property
    def interior_volume(self) -> int:
        return self.interior.volume

    @property
    def boundary_volume(self) -> int:
        return sum(b.volume for b in self.boundary_boxes)

    @property
    def ghost_volume(self) -> int:
        return sum(r.global_box.volume for r in self.recvs) + sum(
            lc.global_box.volume for lc in self.local_copies
        )

    @property
    def has_interior(self) -> bool:
        return not self.interior.is_empty

    @property
    def has_boundary(self) -> bool:
        return any(not b.is_empty for b in self.boundary_boxes)


@dataclass(frozen=True)
class MPIRunStatsND:
    """Multi-axis latency-hiding telemetry collected from one $N$-D rank run."""

    t_pack: float
    t_comm_post: float
    t_interior_comp: float
    t_wait: float
    t_boundary_comp: float
    overlap_ratio: float
    bytes_sent: int
    bytes_recv: int
    t_unpack: float = 0.0
    t_allreduce: float = 0.0
    t_total: float = 0.0
    rank: int = 0
    coords: tuple[int, ...] = ()
    grid_dims: tuple[int, ...] = ()
    comm_size: int = 1
    interior_elements: int = 0
    boundary_elements: int = 0
    ghost_elements: int = 0
    n_face_transfers: int = 0
    n_edge_transfers: int = 0
    n_corner_transfers: int = 0
    partition_fact: Any = None


# }}}


# {{{ Static N-D Domain Decomposition & ISL Verification


def _peel_boundary_boxes(owned: BoxND, interior: BoxND) -> tuple[BoxND, ...]:
    """Decompose ``owned \\ interior`` into pairwise-disjoint axis-aligned boxes."""
    if owned.is_empty:
        return ()
    if interior.is_empty:
        return (owned,)

    lo = list(owned.starts)
    hi = list(owned.ends)
    ilo = list(interior.starts)
    ihi = list(interior.ends)
    ndim = owned.ndim

    cur_lo = list(lo)
    cur_hi = list(hi)
    boxes: list[BoxND] = []
    for ax in range(ndim):
        if cur_lo[ax] < ilo[ax]:
            b_lo = list(cur_lo)
            b_hi = list(cur_hi)
            b_hi[ax] = ilo[ax]
            boxes.append(BoxND.from_bounds(b_lo, b_hi))
        if ihi[ax] < cur_hi[ax]:
            b_lo = list(cur_lo)
            b_hi = list(cur_hi)
            b_lo[ax] = ihi[ax]
            boxes.append(BoxND.from_bounds(b_lo, b_hi))
        cur_lo[ax] = ilo[ax]
        cur_hi[ax] = ihi[ax]
    return tuple(boxes)


def _axis_ghost_segments(
    n: int,
    coord: int,
    p_axis: int,
    owned_ranges: tuple[IndexRange, ...],
    h_lo: int,
    h_hi: int,
    periodic: bool,
) -> tuple[
    int,
    int,
    list[tuple[int, int, int, int]],
    list[tuple[int, int, int, int]],
]:
    """Compute 1D left/right ghost runs ``(owner_coord, g_lo, g_hi, ext_start)``."""
    rng = owned_ranges[coord]
    lo, hi = rng.start, rng.end
    if rng.is_empty or n == 0:
        return 0, 0, [], []

    if not periodic:
        r_lo = max(0, lo - h_lo)
        r_hi = min(n, hi + h_hi)
        l_ghost = lo - r_lo
        r_ghost = r_hi - hi
        left_raw = _find_owner_runs_contiguous(r_lo, lo, owned_ranges)
        right_raw = _find_owner_runs_contiguous(hi, r_hi, owned_ranges)
    else:
        l_ghost = h_lo
        r_ghost = h_hi
        if h_lo > 0:
            if lo >= h_lo:
                left_raw = _find_owner_runs_contiguous(lo - h_lo, lo, owned_ranges)
            else:
                left_indices = [(lo - h_lo + k) % n for k in range(h_lo)]
                left_raw = _find_owner_runs(left_indices, owned_ranges)
        else:
            left_raw = []
        if h_hi > 0:
            if hi + h_hi <= n:
                right_raw = _find_owner_runs_contiguous(hi, hi + h_hi, owned_ranges)
            else:
                right_indices = [(hi + k) % n for k in range(h_hi)]
                right_raw = _find_owner_runs(right_indices, owned_ranges)
        else:
            right_raw = []

    # Map ghost offsets to extended-axis coordinates:
    # left ghosts occupy [0, l_ghost), owned occupies [l_ghost, l_ghost + width),
    # right ghosts occupy [l_ghost + width, l_ghost + width + r_ghost).
    left_segs = [(own_c, g0, g1, g_off) for own_c, g0, g1, g_off in left_raw]
    right_base = l_ghost + rng.length
    right_segs = [
        (own_c, g0, g1, right_base + g_off) for own_c, g0, g1, g_off in right_raw
    ]
    return l_ghost, r_ghost, left_segs, right_segs


def _isl_box_set(isl: Any, box: BoxND) -> Any:
    ndim = box.ndim
    vars_str = ", ".join(f"x{d}" for d in range(ndim))
    if box.is_empty:
        return isl.Set(f"{{ [{vars_str}] : 1 = 0 }}")
    conds = " and ".join(
        f"{r.start} <= x{d} < {r.end}" for d, r in enumerate(box.ranges)
    )
    return isl.Set(f"{{ [{vars_str}] : {conds} }}")


def _isl_sample_point_nd(isl: Any, isl_set: Any, ndim: int) -> tuple[int, ...]:
    pt = isl_set.sample_point()
    return tuple(
        int(pt.get_coordinate_val(isl.dim_type.set, d).to_python())
        for d in range(ndim)
    )


def _isl_axis_read_cond(
    ax: int, n_d: int, h_lo: int, h_hi: int, periodic: bool
) -> str:
    iv = f"i{ax}"
    jv = f"j{ax}"
    if not periodic:
        return f"({iv} - {h_lo} <= {jv} <= {iv} + {h_hi})"
    terms = [f"({iv} - {h_lo} <= {jv} <= {iv} + {h_hi})"]
    max_wraps = (max(h_lo, h_hi) // max(1, n_d)) + 1
    for k in range(1, max_wraps + 1):
        shift = k * n_d
        terms.append(f"({iv} - {h_lo} + {shift} <= {jv} <= {iv} + {h_hi} + {shift})")
        terms.append(f"({iv} - {h_lo} - {shift} <= {jv} <= {iv} + {h_hi} - {shift})")
    return "(" + " or ".join(terms) + ")"


def _isl_build_read_relation_nd(
    isl: Any,
    global_shape: tuple[int, ...],
    halo: tuple[tuple[int, int], ...],
    periodic: tuple[bool, ...],
    include_corners: bool,
) -> Any:
    ndim = len(global_shape)
    i_vars = ", ".join(f"i{d}" for d in range(ndim))
    j_vars = ", ".join(f"j{d}" for d in range(ndim))
    dom_cond = " and ".join(
        f"0 <= i{d} < {n} and 0 <= j{d} < {n}" for d, n in enumerate(global_shape)
    )
    if include_corners:
        axis_conds = " and ".join(
            _isl_axis_read_cond(d, global_shape[d], halo[d][0], halo[d][1], periodic[d])
            for d in range(ndim)
        )
        return isl.Map(
            f"{{ [{i_vars}] -> [{j_vars}] : {dom_cond} and {axis_conds} }}"
        )

    # Star / cross stencil: union of 1-axis moves along each axis d.
    acc = isl.Map(f"{{ [{i_vars}] -> [{j_vars}] : 1 = 0 }}")
    for ax in range(ndim):
        eq_other = [f"j{k} = i{k}" for k in range(ndim) if k != ax]
        move_ax = _isl_axis_read_cond(
            ax, global_shape[ax], halo[ax][0], halo[ax][1], periodic[ax]
        )
        pieces = [dom_cond, move_ax, *eq_other]
        m = isl.Map(f"{{ [{i_vars}] -> [{j_vars}] : {' and '.join(pieces)} }}")
        acc = acc.union(m)
    return acc.coalesce()


def _verify_partition_nd_isl(
    subdomains: tuple[RankSubdomainND, ...],
    global_shape: tuple[int, ...],
    grid: CartesianProcessGrid,
    halo: tuple[tuple[int, int], ...],
    include_corners: bool,
) -> None:
    import islpy as isl

    ndim = len(global_shape)
    p = grid.size
    if len(subdomains) != p:
        raise MPIPartitionError(
            f"expected {p} rank subdomains for grid {grid.dims}, got {len(subdomains)}"
        )

    if any(n == 0 for n in global_shape):
        for s in subdomains:
            if not s.owned.is_empty:
                raise MPIPartitionError(
                    f"rank {s.rank}: non-empty owned box {s.owned} for empty domain "
                    f"{global_shape}"
                )
        return

    vars_str = ", ".join(f"x{d}" for d in range(ndim))
    dom_cond = " and ".join(f"0 <= x{d} < {n}" for d, n in enumerate(global_shape))
    domain = isl.Set(f"{{ [{vars_str}] : {dom_cond} }}")
    covered = isl.Set.empty(domain.space)
    owned_sets: list[Any] = []

    # 1. Exact disjointness & full coverage of [0, N_0) x ... x [0, N_{D-1})
    for expected_rank, s in enumerate(subdomains):
        if s.rank != expected_rank:
            raise MPIPartitionError(
                f"subdomains[{expected_rank}] has rank {s.rank}, "
                f"expected {expected_rank}"
            )
        if s.owned.ndim != ndim:
            raise MPIPartitionError(
                f"rank {s.rank}: owned box ndim {s.owned.ndim} != domain ndim {ndim}"
            )
        r_set = _isl_box_set(isl, s.owned)
        if not r_set.is_subset(domain):
            witness = _isl_sample_point_nd(isl, r_set.subtract(domain), ndim)
            raise MPIPartitionError(
                f"rank {s.rank}: owned box exceeds domain {global_shape} at "
                f"witness {witness}"
            )
        overlap = covered.intersect(r_set)
        if not overlap.is_empty():
            witness = _isl_sample_point_nd(isl, overlap, ndim)
            raise MPIPartitionError(
                f"rank {s.rank}: overlapping N-D owned boxes at witness {witness}"
            )
        covered = covered.union(r_set).coalesce()
        owned_sets.append(r_set)

    if not covered.is_equal(domain):
        witness = _isl_sample_point_nd(isl, domain.subtract(covered), ndim)
        raise MPIPartitionError(
            f"N-D rank partition does not cover {global_shape}: "
            f"uncovered witness {witness}"
        )

    read_rel = _isl_build_read_relation_nd(
        isl, global_shape, halo, grid.periodic, include_corners
    )

    # Send lookup table for 1-to-1 peer send/recv symmetry
    send_table: dict[tuple[int, int, int], BoxND] = {}
    for s in subdomains:
        for tr in s.sends:
            key = (s.rank, tr.peer_rank, tr.tag)
            if key in send_table:
                raise MPIPartitionError(
                    f"duplicate N-D send key (src={s.rank}, dst={tr.peer_rank}, "
                    f"tag={tr.tag})"
                )
            send_set = _isl_box_set(isl, tr.global_box)
            if not send_set.is_subset(owned_sets[s.rank]):
                witness = _isl_sample_point_nd(
                    isl, send_set.subtract(owned_sets[s.rank]), ndim
                )
                raise MPIPartitionError(
                    f"rank {s.rank}: send to rank {tr.peer_rank} reads non-owned "
                    f"coordinate witness {witness}"
                )
            send_table[key] = tr.global_box

    matched_sends: set[tuple[int, int, int]] = set()

    for s in subdomains:
        r = s.rank
        owned_r = owned_sets[r]

        # 2. Interior & boundary boxes disjointly partition owned_r
        int_r = _isl_box_set(isl, s.interior)
        bnd_r = isl.Set.empty(domain.space)
        for b in s.boundary_boxes:
            if b.is_empty:
                continue
            b_set = _isl_box_set(isl, b)
            if not bnd_r.intersect(b_set).is_empty():
                witness = _isl_sample_point_nd(isl, bnd_r.intersect(b_set), ndim)
                raise MPIPartitionError(
                    f"rank {r}: overlapping N-D boundary boxes at witness {witness}"
                )
            bnd_r = bnd_r.union(b_set).coalesce()

        int_bnd_ov = int_r.intersect(bnd_r)
        if not int_bnd_ov.is_empty():
            witness = _isl_sample_point_nd(isl, int_bnd_ov, ndim)
            raise MPIPartitionError(
                f"rank {r}: N-D interior and boundary overlap at witness {witness}"
            )
        union_ib = int_r.union(bnd_r).coalesce()
        if not union_ib.is_equal(owned_r):
            diff = owned_r.subtract(union_ib).union(union_ib.subtract(owned_r))
            witness = _isl_sample_point_nd(isl, diff, ndim)
            raise MPIPartitionError(
                f"rank {r}: N-D interior U boundary != owned at witness {witness}"
            )

        # 3. Interior overlap safety: reads(interior_r) subset of owned_r
        if not int_r.is_empty():
            int_reads = int_r.apply(read_rel)
            remote_dep = int_reads.subtract(owned_r)
            if not remote_dep.is_empty():
                witness = _isl_sample_point_nd(isl, remote_dep, ndim)
                raise MPIPartitionError(
                    f"rank {r}: N-D interior element depends on remote ghost "
                    f"coordinate witness {witness} (unsafe to overlap with Isend/Irecv)"
                )

        # 4. Received ghosts subset of peer owned & match sends 1-to-1
        ghost_r = isl.Set.empty(domain.space)
        for rec in s.recvs:
            if rec.peer_rank < 0 or rec.peer_rank >= p:
                raise MPIPartitionError(
                    f"rank {r}: recv from invalid peer rank {rec.peer_rank}"
                )
            rec_set = _isl_box_set(isl, rec.global_box)
            if not rec_set.is_subset(owned_sets[rec.peer_rank]):
                witness = _isl_sample_point_nd(
                    isl, rec_set.subtract(owned_sets[rec.peer_rank]), ndim
                )
                raise MPIPartitionError(
                    f"rank {r}: recv ghost witness {witness} is not owned by "
                    f"peer rank {rec.peer_rank}"
                )
            key = (rec.peer_rank, r, rec.tag)
            expected_box = send_table.get(key)
            if expected_box != rec.global_box:
                raise MPIPartitionError(
                    f"rank {r}: unmatched N-D recv from rank {rec.peer_rank} "
                    f"(tag={rec.tag}, box={rec.global_box}, send={expected_box})"
                )
            matched_sends.add(key)
            ghost_r = ghost_r.union(rec_set).coalesce()

        for lc in s.local_copies:
            lc_set = _isl_box_set(isl, lc.global_box)
            if not lc_set.is_subset(owned_r):
                witness = _isl_sample_point_nd(isl, lc_set.subtract(owned_r), ndim)
                raise MPIPartitionError(
                    f"rank {r}: local periodic copy reads non-owned witness {witness}"
                )
            ghost_r = ghost_r.union(lc_set).coalesce()

        # 5. Boundary read completeness: reads(boundary_r) subset of (owned_r U ghost_r)
        if not bnd_r.is_empty():
            available_r = owned_r.union(ghost_r).coalesce()
            bnd_reads = bnd_r.apply(read_rel)
            missing = bnd_reads.subtract(available_r)
            if not missing.is_empty():
                witness = _isl_sample_point_nd(isl, missing, ndim)
                raise MPIPartitionError(
                    f"rank {r}: N-D boundary read requires unreceived ghost "
                    f"coordinate witness {witness}"
                )

    unmatched = set(send_table) - matched_sends
    if unmatched:
        src_r, dst_r, tag = sorted(unmatched)[0]
        raise MPIPartitionError(
            f"unmatched N-D send from rank {src_r} to rank {dst_r} (tag={tag})"
        )


def _boxes_overlap(a: BoxND, b: BoxND) -> bool:
    if a.is_empty or b.is_empty:
        return False
    return all(
        ra.start < rb.end and rb.start < ra.end
        for ra, rb in zip(a.ranges, b.ranges, strict=True)
    )


def _verify_partition_nd_box_fallback(
    subdomains: tuple[RankSubdomainND, ...],
    global_shape: tuple[int, ...],
    grid: CartesianProcessGrid,
    halo: tuple[tuple[int, int], ...],
    include_corners: bool,
) -> None:
    """Exact box-arithmetic fallback verifier when ``use_isl=False`` or ISL absent."""
    ndim = len(global_shape)
    p = grid.size
    if len(subdomains) != p:
        raise MPIPartitionError(
            f"expected {p} rank subdomains for grid {grid.dims}, got {len(subdomains)}"
        )
    total_vol = math.prod(global_shape)
    if total_vol == 0:
        for s in subdomains:
            if not s.owned.is_empty:
                raise MPIPartitionError(
                    f"rank {s.rank}: non-empty owned box for empty domain"
                )
        return

    # 1. Bounds, pairwise disjointness, and exact volume sum
    sum_vol = 0
    for i, s in enumerate(subdomains):
        if s.rank != i:
            raise MPIPartitionError(f"subdomains[{i}] has rank {s.rank}")
        for d, rng in enumerate(s.owned.ranges):
            if rng.end > global_shape[d]:
                raise MPIPartitionError(
                    f"rank {s.rank}: owned range {rng} exceeds axis {d} size "
                    f"{global_shape[d]}"
                )
        for j in range(i):
            if _boxes_overlap(s.owned, subdomains[j].owned):
                raise MPIPartitionError(
                    f"rank {s.rank}: owned box overlaps rank {j}"
                )
        sum_vol += s.owned.volume
    if sum_vol != total_vol:
        raise MPIPartitionError(
            f"N-D owned volume {sum_vol} != domain volume {total_vol}"
        )

    # Send/recv table
    send_table: dict[tuple[int, int, int], BoxND] = {}
    for s in subdomains:
        for tr in s.sends:
            for d, (g_rng, o_rng) in enumerate(
                zip(tr.global_box.ranges, s.owned.ranges, strict=True)
            ):
                if g_rng.start < o_rng.start or g_rng.end > o_rng.end:
                    raise MPIPartitionError(
                        f"rank {s.rank}: send box outside owned on axis {d}"
                    )
            send_table[(s.rank, tr.peer_rank, tr.tag)] = tr.global_box

    matched: set[tuple[int, int, int]] = set()
    for s in subdomains:
        pieces = ([s.interior] if not s.interior.is_empty else []) + [
            b for b in s.boundary_boxes if not b.is_empty
        ]
        for idx_a in range(len(pieces)):
            for d, (pr, orng) in enumerate(
                zip(pieces[idx_a].ranges, s.owned.ranges, strict=True)
            ):
                if pr.start < orng.start or pr.end > orng.end:
                    raise MPIPartitionError(
                        f"rank {s.rank}: interior/boundary piece outside owned "
                        f"on axis {d}"
                    )
            for idx_b in range(idx_a):
                if _boxes_overlap(pieces[idx_a], pieces[idx_b]):
                    raise MPIPartitionError(
                        f"rank {s.rank}: overlapping interior/boundary pieces"
                    )
        if sum(b.volume for b in pieces) != s.owned.volume:
            raise MPIPartitionError(
                f"rank {s.rank}: interior U boundary volume != owned volume"
            )

        # Interior read safety
        if not s.interior.is_empty:
            for d in range(ndim):
                h_lo, h_hi = halo[d]
                n_d = global_shape[d]
                ilo, ihi = s.interior.ranges[d].start, s.interior.ranges[d].end
                olo, ohi = s.owned.ranges[d].start, s.owned.ranges[d].end
                if not grid.periodic[d] or grid.dims[d] == 1:
                    if (
                        max(0, ilo - h_lo) < olo
                        or min(n_d - 1, ihi - 1 + h_hi) >= ohi
                    ):
                        raise MPIPartitionError(
                            f"rank {s.rank}: interior depends on remote ghost "
                            f"on axis {d}"
                        )
                else:
                    if ilo - h_lo < olo or ihi - 1 + h_hi >= ohi:
                        raise MPIPartitionError(
                            f"rank {s.rank}: periodic interior depends on remote ghost "
                            f"on axis {d}"
                        )

        avail_boxes: list[BoxND] = [s.owned] if not s.owned.is_empty else []
        for rec in s.recvs:
            key = (rec.peer_rank, s.rank, rec.tag)
            if send_table.get(key) != rec.global_box:
                raise MPIPartitionError(
                    f"rank {s.rank}: unmatched recv from rank {rec.peer_rank} "
                    f"(tag={rec.tag})"
                )
            matched.add(key)
            avail_boxes.append(rec.global_box)
        for lc in s.local_copies:
            avail_boxes.append(lc.global_box)

        # Verify corner/face samples of boundary boxes lie in available boxes
        def _pt_avail(pt: tuple[int, ...]) -> bool:
            return any(b.contains_point(pt) for b in avail_boxes)

        for bnd in s.boundary_boxes:
            if bnd.is_empty:
                continue
            # Check extreme points of every boundary box under stencil offsets
            extreme_axes = [
                sorted({r.start, r.end - 1}) for r in bnd.ranges
            ]
            for pt in itertools.product(*extreme_axes):
                if include_corners:
                    offsets_iter = itertools.product(
                        *((-halo[d][0], 0, halo[d][1]) for d in range(ndim))
                    )
                else:
                    offsets_list: list[tuple[int, ...]] = [(0,) * ndim]
                    for d in range(ndim):
                        for delta in (-halo[d][0], halo[d][1]):
                            off = [0] * ndim
                            off[d] = delta
                            offsets_list.append(tuple(off))
                    offsets_iter = iter(offsets_list)
                for off in offsets_iter:
                    nb: list[int] = []
                    for d in range(ndim):
                        raw = pt[d] + off[d]
                        if grid.periodic[d]:
                            nb.append(raw % global_shape[d])
                        else:
                            nb.append(max(0, min(global_shape[d] - 1, raw)))
                    nb_pt = tuple(nb)
                    if not _pt_avail(nb_pt):
                        raise MPIPartitionError(
                            f"rank {s.rank}: boundary read requires unreceived ghost "
                            f"coordinate {nb_pt}"
                        )

    if set(send_table) - matched:
        raise MPIPartitionError("unmatched N-D send descriptor")


@dataclass(frozen=True)
class _LocalNDFact:
    """Minimal fallback ledger record used only when ``lanky`` is absent."""

    id: str
    kind: str
    statement: str
    term: Any
    status: str
    decided_by: str
    provenance: dict[str, Any]
    owner: str


def _make_nd_partition_fact(
    *,
    owner: str,
    detail: str,
    statement: str,
    decided_by: str,
    provenance: dict[str, Any],
    status: Any = None,
    rests_on: tuple[str, ...] = (),
) -> Any:
    try:
        from lanky.ledger import Fact, Status, fact_id

        from loopty.verify.decided import as_decided
    except ImportError:
        return _LocalNDFact(
            id=f"mpi-nd-domain-partition:{owner}:{detail}",
            kind="mpi-nd-domain-partition",
            statement=statement,
            term=None,
            status="DECIDED" if status is None else str(status),
            decided_by=decided_by,
            provenance=provenance,
            owner=owner,
        )
    return as_decided(
        Fact(
            id=fact_id("mpi-nd-domain-partition", owner, detail=detail),
            kind="mpi-nd-domain-partition",
            statement=statement,
            term=None,
            status=Status.DECIDED if status is None else status,
            decided_by=decided_by,
            provenance=provenance,
            owner=owner,
            rests_on=rests_on,
        )
    )


def verify_partition_nd(
    decomposition: DomainDecompositionND | Sequence[RankSubdomainND],
    global_shape: Sequence[int] | None = None,
    grid: CartesianProcessGrid | None = None,
    *,
    halo: int | tuple[int, int] | Sequence[int | tuple[int, int]] | None = None,
    include_corners: bool | None = None,
    owner: str = "mpi_nd_partition",
    use_isl: bool = True,
    schedule: Any = None,
    distributed_inputs: Sequence[str] | None = None,
    halo_inputs: Sequence[str] | None = None,
    distributed_outputs: Sequence[str] | None = None,
    reduce_op: str | None = None,
) -> Any:
    """Statically verify an $N$-D MPI brick partition with ISL.

    Proves:
      1. Rank $N$-D owned boxes are pairwise disjoint and exactly cover
         ``[0, N_0) x ... x [0, N_{D-1})``.
      2. Each rank's ``interior`` and ``boundary_boxes`` disjointly partition
         its ``owned`` brick.
      3. Every interior coordinate's $N$-D stencil reads lie strictly inside
         local ``owned`` (proving safe concurrent overlap with non-blocking
         multi-axis ``isend``/``irecv``).
      4. Every boundary coordinate's $N$-D stencil reads lie inside
         ``owned U received_ghosts U local_periodic_copies``.
      5. All face/edge/corner sends and receives respect peer ownership and
         match 1-to-1 by ``(src, dst, tag, global_box)``.
      6. If ``schedule`` is supplied, also runs ``decided_facts(term)`` (0
         ``Status.REFUTED``) AND verifies kernel reads, corner reads, and
         loop-carried dependences along every split axis via
         :func:`loopty.verify.mpi_halo.check_mpi_halo_soundness`.

    Returns a :class:`~loopty.verify.decided.DecidedFact` (subclass of
    ``lanky.ledger.Fact``) of kind ``'mpi-nd-domain-partition'`` with
    ``status == Status.DECIDED`` when proved (or when ``schedule`` is omitted),
    or ``status == Status.ASSUMED`` (``outcome == Outcome.UNDECIDED``,
    ``cause == Cause.NOT_AFFINE``) when a kernel subscript along a split axis
    is non-affine.
    """
    if isinstance(decomposition, DomainDecompositionND):
        subdomains = decomposition.subdomains
        g_shape = (
            decomposition.global_shape
            if global_shape is None
            else _normalize_shape(global_shape, "global_shape")
        )
        p_grid = decomposition.grid if grid is None else grid
        h_nd = (
            decomposition.halo
            if halo is None
            else _normalize_halo_nd(halo, len(g_shape))
        )
        inc_corners = (
            decomposition.include_corners
            if include_corners is None
            else bool(include_corners)
        )
    else:
        subdomains = tuple(decomposition)
        if global_shape is None or grid is None:
            raise ValueError(
                "global_shape and grid are required when verifying raw "
                "RankSubdomainND sequences"
            )
        g_shape = _normalize_shape(global_shape, "global_shape")
        p_grid = grid
        h_nd = (
            ((0, 0),) * len(g_shape)
            if halo is None
            else _normalize_halo_nd(halo, len(g_shape))
        )
        inc_corners = False if include_corners is None else bool(include_corners)

    if len(g_shape) != p_grid.ndim:
        raise ValueError(
            f"global_shape ndim ({len(g_shape)}) != grid ndim ({p_grid.ndim})"
        )

    used_isl = False
    if use_isl:
        try:
            import islpy  # noqa: F401
        except ImportError:
            used_isl = False
        else:
            used_isl = True

    (_verify_partition_nd_isl if used_isl else _verify_partition_nd_box_fallback)(
        subdomains, g_shape, p_grid, h_nd, inc_corners
    )

    kernel_refuted = 0
    kernel_decided = 0
    halo_res = None
    fact_status: Any = None
    fact_rests_on: tuple[str, ...] = ()
    extra_prov: dict[str, Any] = {}
    if schedule is not None:
        from lanky.ledger import Status

        from loopty.verify.decided import CAUSE, Cause
        from loopty.verify.mpi_halo import check_mpi_halo_soundness
        from loopty.verify.typing import decided_facts

        term = getattr(schedule, "_term", getattr(schedule, "term", schedule))
        k_facts = decided_facts(term)
        refuted = [f for f in k_facts if f.status == Status.REFUTED]
        kernel_refuted = len(refuted)
        kernel_decided = sum(1 for f in k_facts if f.status == Status.DECIDED)
        if refuted:
            msgs = "; ".join(f.statement for f in refuted[:3])
            raise MPIPartitionError(
                f"schedule kernel has {kernel_refuted} REFUTED ISL fact(s): {msgs}"
            )

        split_axes = tuple(d for d in range(len(g_shape)) if p_grid.dims[d] > 1)
        kname = getattr(term, "name", None)
        halo_owner = f"mpi_nd:{kname}" if kname else owner
        halo_res = check_mpi_halo_soundness(
            schedule,
            axes=split_axes,
            halos=tuple(h_nd[d] for d in split_axes),
            periodics=tuple(p_grid.periodic[d] for d in split_axes),
            owner=halo_owner,
            distributed_inputs=distributed_inputs,
            halo_inputs=halo_inputs,
            distributed_outputs=distributed_outputs,
            reduce_op=reduce_op,
            include_corners=inc_corners,
        )
        if halo_res is not None:
            if halo_res.is_refuted:
                raise MPIPartitionError(halo_res.refusal_message())
            if halo_res.is_undecided:
                fact_status = Status.ASSUMED
                fact_rests_on = (halo_res.primary_fact.id,)
                extra_prov.update(
                    {
                        CAUSE: Cause.NOT_AFFINE.value,
                        "reason": halo_res.primary_fact.provenance.get("reason", ""),
                        "halo_sufficiency": "assumed",
                        "halo_fact_id": halo_res.primary_fact.id,
                        "carried_dependence": False,
                        "non_affine_reads": halo_res.primary_fact.provenance.get(
                            "non_affine_reads", ()
                        ),
                    }
                )
            else:
                fact_status = Status.DECIDED
                fact_rests_on = (halo_res.primary_fact.id,)
                extra_prov.update(
                    {
                        "halo_sufficiency": "proved",
                        "halo_fact_id": halo_res.primary_fact.id,
                        "required_halos": halo_res.required_halos,
                        "carried_dependence": False,
                    }
                )

    verifier = "isl" if used_isl else "box_arithmetic"
    is_assumed = halo_res is not None and halo_res.is_undecided
    stmt_text = (
        f"{owner}: {p_grid.size} ranks on grid {p_grid.dims} bijectively "
        f"partition {g_shape} with halo {h_nd} assumed sufficient "
        "(non-affine kernel subscript)"
        if is_assumed
        else (
            f"{owner}: {p_grid.size} ranks on grid {p_grid.dims} bijectively "
            f"partition {g_shape} with verified N-D overlap safety and ghost coverage"
        )
    )
    return _make_nd_partition_fact(
        owner=owner,
        detail=(
            f"shape={g_shape}:grid={p_grid.dims}:halo={h_nd}:"
            f"per={tuple(int(x) for x in p_grid.periodic)}:corners={int(inc_corners)}"
        ),
        statement=stmt_text,
        decided_by="" if is_assumed else verifier,
        status=fact_status,
        rests_on=fact_rests_on,
        provenance={
            "global_shape": g_shape,
            "grid_dims": p_grid.dims,
            "periodic": p_grid.periodic,
            "halo": h_nd,
            "include_corners": inc_corners,
            "comm_size": p_grid.size,
            "verifier": verifier,
            "disjoint": True,
            "full_coverage": True,
            "interior_overlap_safe": True,
            "boundary_ghost_complete": True,
            "kernel_facts_decided": kernel_decided,
            "kernel_facts_refuted": kernel_refuted,
            **extra_prov,
        },
    )


class DomainDecompositionND(Sequence[RankSubdomainND]):
    """ISL-verified $N$-D block/brick partition across a :class:`CartesianProcessGrid`.

    Constructs exact per-rank owned boxes, strictly-local interiors, disjoint
    boundary slabs, and non-blocking multi-axis face/edge/corner halo
    descriptors, then verifies the complete $N$-D decomposition via
    :func:`verify_partition_nd`.
    """

    def __init__(
        self,
        global_shape: Sequence[int],
        grid: CartesianProcessGrid | Sequence[int],
        *,
        halo: int | tuple[int, int] | Sequence[int | tuple[int, int]] = 0,
        periodic: bool | Sequence[bool] | None = None,
        include_corners: bool = False,
        axis_splits: Sequence[Sequence[tuple[int, int]] | Sequence[int] | None]
        | None = None,
        tag_base: int = 4000,
        owner: str = "mpi_nd_partition",
        use_isl: bool = True,
    ) -> None:
        g_shape = _normalize_shape(global_shape, "global_shape")
        ndim = len(g_shape)
        if isinstance(grid, CartesianProcessGrid):
            if periodic is not None:
                p_grid = CartesianProcessGrid(grid.dims, periodic=periodic)
            else:
                p_grid = grid
        else:
            p_grid = CartesianProcessGrid(
                grid, periodic=False if periodic is None else periodic
            )
        if p_grid.ndim != ndim:
            raise ValueError(
                f"global_shape ndim ({ndim}) must match grid ndim ({p_grid.ndim})"
            )

        h_nd = _normalize_halo_nd(halo, ndim)
        inc_corners = bool(include_corners)
        t_base = _require_int(tag_base, "tag_base", minimum=0)

        if axis_splits is not None and len(axis_splits) != ndim:
            raise ValueError(
                f"axis_splits length ({len(axis_splits)}) must match ndim ({ndim})"
            )

        # Build 1D owned partitions per axis
        axis_owned: list[tuple[IndexRange, ...]] = []
        for ax in range(ndim):
            splits = None if axis_splits is None else axis_splits[ax]
            axis_owned.append(
                compute_rank_partition(g_shape[ax], p_grid.dims[ax], rank_splits=splits)
            )

        p = p_grid.size
        sends_per_rank: list[list[HaloTransferND]] = [[] for _ in range(p)]
        recvs_per_rank: list[list[HaloTransferND]] = [[] for _ in range(p)]
        local_copies_per_rank: list[list[LocalCopyND]] = [[] for _ in range(p)]
        owned_boxes: list[BoxND] = []
        interior_boxes: list[BoxND] = []
        boundary_lists: list[tuple[BoxND, ...]] = []
        halo_lo_all: list[tuple[int, ...]] = []
        halo_hi_all: list[tuple[int, ...]] = []

        # Precompute per-axis ghost segments for every axis coordinate
        axis_ghost_info: list[
            list[
                tuple[
                    int,
                    int,
                    list[tuple[int, int, int, int]],
                    list[tuple[int, int, int, int]],
                ]
            ]
        ] = []
        for ax in range(ndim):
            per_coord = [
                _axis_ghost_segments(
                    g_shape[ax],
                    c,
                    p_grid.dims[ax],
                    axis_owned[ax],
                    h_nd[ax][0],
                    h_nd[ax][1],
                    p_grid.periodic[ax],
                )
                for c in range(p_grid.dims[ax])
            ]
            axis_ghost_info.append(per_coord)

        for r in range(p):
            rc = p_grid.coords(r)
            own_box = BoxND(tuple(axis_owned[ax][rc[ax]] for ax in range(ndim)))
            owned_boxes.append(own_box)

            if own_box.is_empty:
                halo_lo_all.append((0,) * ndim)
                halo_hi_all.append((0,) * ndim)
                interior_boxes.append(BoxND.empty(ndim, own_box.starts))
                boundary_lists.append(())
                continue

            h_lo_r: list[int] = []
            h_hi_r: list[int] = []
            # Per-axis choices: list of (dir_step, owner_coord, g_lo, g_hi, ext_start)
            per_axis_choices: list[list[tuple[int, int, int, int, int]]] = []

            for ax in range(ndim):
                l_g, r_g, l_segs, r_segs = axis_ghost_info[ax][rc[ax]]
                h_lo_r.append(l_g)
                h_hi_r.append(r_g)
                own_rng = axis_owned[ax][rc[ax]]
                choices: list[tuple[int, int, int, int, int]] = [
                    (0, rc[ax], own_rng.start, own_rng.end, l_g)
                ]
                for own_c, g0, g1, ext_s in l_segs:
                    choices.append((-1, own_c, g0, g1, ext_s))
                for own_c, g0, g1, ext_s in r_segs:
                    choices.append((+1, own_c, g0, g1, ext_s))
                per_axis_choices.append(choices)

            halo_lo_all.append(tuple(h_lo_r))
            halo_hi_all.append(tuple(h_hi_r))

            # Track per-direction sequence counter for unique tags on multi-hop runs
            dir_seq_counter: dict[tuple[int, ...], int] = {}

            for combo in itertools.product(*per_axis_choices):
                direction = tuple(item[0] for item in combo)
                nz = sum(1 for d in direction if d != 0)
                if nz == 0:
                    continue
                if not inc_corners and nz > 1:
                    continue

                src_coords = tuple(item[1] for item in combo)
                src_rank = p_grid.rank(src_coords)
                g_box = BoxND(
                    tuple(IndexRange(item[2], item[3]) for item in combo)
                )
                ext_box = BoxND(
                    tuple(
                        IndexRange(item[4], item[4] + (item[3] - item[2]))
                        for item in combo
                    )
                )
                src_owned_ranges = tuple(
                    axis_owned[ax][src_coords[ax]] for ax in range(ndim)
                )
                src_local_box = BoxND(
                    tuple(
                        IndexRange(
                            item[2] - src_owned_ranges[ax].start,
                            item[3] - src_owned_ranges[ax].start,
                        )
                        for ax, item in enumerate(combo)
                    )
                )
                kind = _transfer_kind(direction)

                if src_rank == r:
                    local_copies_per_rank[r].append(
                        LocalCopyND(
                            direction=direction,
                            kind=kind,
                            global_box=g_box,
                            src_local_box=src_local_box,
                            dst_ext_box=ext_box,
                        )
                    )
                else:
                    seq = dir_seq_counter.get(direction, 0)
                    dir_seq_counter[direction] = seq + 1
                    tag = _make_nd_tag(t_base, direction, seq)
                    recvs_per_rank[r].append(
                        HaloTransferND(
                            peer_rank=src_rank,
                            direction=direction,
                            kind=kind,
                            global_box=g_box,
                            local_box=ext_box,
                            tag=tag,
                        )
                    )
                    sends_per_rank[src_rank].append(
                        HaloTransferND(
                            peer_rank=r,
                            direction=direction,
                            kind=kind,
                            global_box=g_box,
                            local_box=src_local_box,
                            tag=tag,
                        )
                    )

            # Strictly local interior box: any axis with remote ghosts trims by halo;
            # axes with physical boundary or dims[ax] == 1 (local periodic wrap only)
            # have zero remote dependency along that axis!
            int_ranges: list[IndexRange] = []
            interior_valid = True
            for ax in range(ndim):
                lo, hi = own_box.ranges[ax].start, own_box.ranges[ax].end
                has_remote_lo = h_lo_r[ax] > 0 and p_grid.dims[ax] > 1
                has_remote_hi = h_hi_r[ax] > 0 and p_grid.dims[ax] > 1
                ilo = lo + (h_nd[ax][0] if has_remote_lo else 0)
                ihi = hi - (h_nd[ax][1] if has_remote_hi else 0)
                if ilo < ihi:
                    int_ranges.append(IndexRange(ilo, ihi))
                else:
                    interior_valid = False
                    break

            if interior_valid:
                int_box = BoxND(tuple(int_ranges))
            else:
                int_box = BoxND.empty(ndim, own_box.starts)

            interior_boxes.append(int_box)
            boundary_lists.append(_peel_boundary_boxes(own_box, int_box))

        subdomains = tuple(
            RankSubdomainND(
                rank=r,
                coords=p_grid.coords(r),
                grid=p_grid,
                owned=owned_boxes[r],
                interior=interior_boxes[r],
                boundary_boxes=boundary_lists[r],
                halo_lo=halo_lo_all[r],
                halo_hi=halo_hi_all[r],
                sends=tuple(sends_per_rank[r]),
                recvs=tuple(recvs_per_rank[r]),
                local_copies=tuple(local_copies_per_rank[r]),
            )
            for r in range(p)
        )

        self._global_shape = g_shape
        self._grid = p_grid
        self._halo = h_nd
        self._include_corners = inc_corners
        self._tag_base = t_base
        self._owner = owner
        self._use_isl = bool(use_isl)
        self._subdomains = subdomains
        self._fact = verify_partition_nd(
            self, owner=owner, use_isl=self._use_isl
        )

    @property
    def global_shape(self) -> tuple[int, ...]:
        return self._global_shape

    @property
    def ndim(self) -> int:
        return len(self._global_shape)

    @property
    def grid(self) -> CartesianProcessGrid:
        return self._grid

    @property
    def comm_size(self) -> int:
        return self._grid.size

    @property
    def halo(self) -> tuple[tuple[int, int], ...]:
        return self._halo

    @property
    def periodic(self) -> tuple[bool, ...]:
        return self._grid.periodic

    @property
    def include_corners(self) -> bool:
        return self._include_corners

    @property
    def subdomains(self) -> tuple[RankSubdomainND, ...]:
        return self._subdomains

    @property
    def fact(self) -> Any:
        return self._fact

    @property
    def verifier(self) -> str:
        prov = getattr(self._fact, "provenance", {})
        return str(prov.get("verifier", getattr(self._fact, "decided_by", "unknown")))

    @overload
    def __getitem__(self, index: int) -> RankSubdomainND: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[RankSubdomainND, ...]: ...

    def __getitem__(
        self, index: int | slice
    ) -> RankSubdomainND | tuple[RankSubdomainND, ...]:
        return self._subdomains[index]

    def __len__(self) -> int:
        return len(self._subdomains)

    def for_rank(self, rank: int) -> RankSubdomainND:
        r = _require_int(rank, "rank", minimum=0)
        if r >= self.comm_size:
            raise IndexError(f"rank {r} out of range [0, {self.comm_size})")
        return self._subdomains[r]

    def for_coords(self, coords: Sequence[int]) -> RankSubdomainND:
        return self._subdomains[self._grid.rank(coords)]

    def owner_of(self, global_coords: Sequence[int]) -> int:
        if len(global_coords) != self.ndim:
            raise ValueError(
                f"global_coords length ({len(global_coords)}) != ndim ({self.ndim})"
            )
        pt = tuple(
            _require_int(c, f"global_coords[{d}]", minimum=0)
            for d, c in enumerate(global_coords)
        )
        for d, (c, n) in enumerate(zip(pt, self._global_shape, strict=True)):
            if c >= n:
                raise IndexError(
                    f"global_coords[{d}]={c} out of domain [0, {n})"
                )
        for sub in self._subdomains:
            if sub.owned.contains_point(pt):
                return sub.rank
        raise MPIPartitionError(f"coordinate {pt} is not owned by any rank")

    def verify_partition_nd(
        self,
        *,
        use_isl: bool | None = None,
        schedule: Any = None,
        distributed_inputs: Sequence[str] | None = None,
        halo_inputs: Sequence[str] | None = None,
        distributed_outputs: Sequence[str] | None = None,
        reduce_op: str | None = None,
    ) -> Any:
        """Re-verify this $N$-D decomposition (and optionally a Loopty ``Schedule``)."""
        return verify_partition_nd(
            self,
            owner=self._owner,
            use_isl=self._use_isl if use_isl is None else bool(use_isl),
            schedule=schedule,
            distributed_inputs=distributed_inputs,
            halo_inputs=halo_inputs,
            distributed_outputs=distributed_outputs,
            reduce_op=reduce_op,
        )


# }}}


# {{{ DistributedReduction: Verified Collectives (allreduce & allgather)


class DistributedReduction:
    """Verified distributed collective step (``allreduce`` / ``allgather``).

    Works identically over :class:`InProcessMPIComm` (``LoopbackMPIComm``) for
    deterministic unit/CI testing and :class:`MPI4PyCommAdapter`
    (``MPI4PyComm``) for live multi-node execution.
    """

    def __init__(
        self,
        op: str = "sum",
        *,
        kind: str = "allreduce",
        verify_shapes: bool = False,
    ) -> None:
        norm_kind = kind.strip().lower()
        if norm_kind not in ("allreduce", "allgather"):
            raise ValueError(
                f"unsupported collective kind {kind!r}; expected 'allreduce' or "
                "'allgather'"
            )
        self._kind = norm_kind
        self._op = (
            _normalize_reduce_op(op) if norm_kind == "allreduce" else "gather"
        )
        self._verify_shapes = bool(verify_shapes)

    @property
    def kind(self) -> str:
        return self._kind

    @property
    def op(self) -> str:
        return self._op

    @property
    def verify_shapes(self) -> bool:
        return self._verify_shapes

    def _check_consistent_metadata(self, comm: MPICommAdapter, data: Any) -> None:
        import numpy as np

        if isinstance(data, np.ndarray):
            meta = ("ndarray", tuple(int(s) for s in data.shape), str(data.dtype))
        else:
            meta = ("scalar", (), type(data).__name__)
        all_meta = comm.allgather(meta)
        ref = all_meta[0]
        for r, m in enumerate(all_meta[1:], start=1):
            if m != ref:
                raise MPICommError(
                    f"DistributedReduction({self._kind}, op={self._op!r}) shape/dtype "
                    f"mismatch across ranks: rank 0 has {ref}, rank {r} has {m}"
                )

    def execute(self, comm: Any, data: Any) -> Any:
        """Execute the configured collective across all ranks in ``comm``."""
        adapter = auto_comm(comm)
        if self._verify_shapes:
            self._check_consistent_metadata(adapter, data)
        if self._kind == "allreduce":
            return adapter.allreduce(data, op=self._op)
        return adapter.allgather(data)

    def __call__(self, comm: Any, data: Any) -> Any:
        return self.execute(comm, data)

    @staticmethod
    def allreduce(
        comm: Any,
        data: Any,
        *,
        op: str = "sum",
        verify_shapes: bool = False,
    ) -> Any:
        """Execute a verified ``allreduce`` (``sum``, ``max``, ``min``, ``prod``)."""
        return DistributedReduction(
            op=op, kind="allreduce", verify_shapes=verify_shapes
        ).execute(comm, data)

    @staticmethod
    def allgather(
        comm: Any,
        data: Any,
        *,
        verify_shapes: bool = False,
    ) -> list[Any]:
        """Execute a verified ``allgather`` across all ranks."""
        return DistributedReduction(
            kind="allgather", verify_shapes=verify_shapes
        ).execute(comm, data)

    @staticmethod
    def allgather_concat(
        comm: Any,
        data: np.ndarray,
        *,
        axis: int = 0,
    ) -> np.ndarray:
        """Allgather local NumPy arrays and concatenate them along ``axis``."""
        import numpy as np

        adapter = auto_comm(comm)
        parts = [np.asarray(p) for p in adapter.allgather(np.ascontiguousarray(data))]
        non_empty = [p for p in parts if p.shape[axis] > 0]
        return np.concatenate(non_empty, axis=axis) if non_empty else parts[0].copy()

    @staticmethod
    def dot(comm: Any, a_local: np.ndarray, b_local: np.ndarray) -> float:
        """Compute exact distributed global dot product ``sum_r (a_r . b_r)``."""
        import numpy as np

        a = np.asarray(a_local)
        b = np.asarray(b_local)
        if a.shape != b.shape:
            raise ValueError(f"dot input shape mismatch: {a.shape} vs {b.shape}")
        local_sum = float(np.sum(a * b, dtype=np.float64)) if a.size > 0 else 0.0
        return float(allreduce_nd(comm, local_sum, op="sum"))

    @staticmethod
    def norm2(comm: Any, x_local: np.ndarray) -> float:
        """Compute distributed Euclidean L2 norm via ``allreduce('sum')``."""
        return math.sqrt(max(0.0, DistributedReduction.dot(comm, x_local, x_local)))

    @staticmethod
    def max_abs(comm: Any, x_local: np.ndarray) -> float:
        """Compute distributed infinity norm via ``allreduce('max')``."""
        import numpy as np

        x = np.asarray(x_local)
        local_max = float(np.max(np.abs(x))) if x.size > 0 else 0.0
        return float(allreduce_nd(comm, local_max, op="max"))


def allreduce_nd(
    comm: Any,
    data: Any,
    *,
    op: str = "sum",
    verify_shapes: bool = False,
) -> Any:
    """Verified ``allreduce`` collective over any :class:`MPICommAdapter`."""
    return DistributedReduction.allreduce(
        comm, data, op=op, verify_shapes=verify_shapes
    )


def allgather_nd(
    comm: Any,
    data: Any,
    *,
    verify_shapes: bool = False,
) -> list[Any]:
    """Verified ``allgather`` collective over any :class:`MPICommAdapter`."""
    return DistributedReduction.allgather(comm, data, verify_shapes=verify_shapes)


# }}}


# {{{ HaloExchangeND & Multi-Axis Overlapped Execution


@dataclass
class PendingHaloExchangeND:
    """In-flight non-blocking multi-axis halo exchange handle."""

    rank: int
    extended: np.ndarray
    recv_entries: list[tuple[HaloTransferND, np.ndarray]]
    requests: list[MPIRequest]
    bytes_sent: int
    bytes_recv: int
    t_pack: float
    t_comm_post: float
    n_face_transfers: int
    n_edge_transfers: int
    n_corner_transfers: int


def _pad_non_halo_nd_window(
    local_arr: np.ndarray,
    loc_starts: tuple[int, ...],
    loc_ends: tuple[int, ...],
    pad_lo: tuple[int, ...],
    pad_hi: tuple[int, ...],
) -> np.ndarray:
    """Construct an $N$-D padded window for distributed non-halo inputs."""
    import numpy as np

    ndim = len(loc_starts)
    core_slices = tuple(
        slice(s, e) for s, e in zip(loc_starts, loc_ends, strict=True)
    )
    core = local_arr[core_slices]
    if all(p == 0 for p in pad_lo) and all(p == 0 for p in pad_hi):
        return np.ascontiguousarray(core)
    tail = local_arr.shape[ndim:]
    win_shape = tuple(
        (e - s) + plo + phi
        for s, e, plo, phi in zip(loc_starts, loc_ends, pad_lo, pad_hi, strict=True)
    ) + tail
    buf = np.zeros(win_shape, dtype=local_arr.dtype)
    dst_slices = tuple(
        slice(plo, plo + (e - s))
        for s, e, plo in zip(loc_starts, loc_ends, pad_lo, strict=True)
    )
    buf[dst_slices] = core
    return buf


class HaloExchangeND:
    """Non-blocking multi-axis face/edge/corner halo exchange and overlap driver.

    Schedules:
      1. Pack multi-axis face/edge/corner send buffers and post non-blocking
         ``irecv`` / ``isend`` (plus zero-comm local periodic copies when
         ``grid.dims[ax] == 1``).
      2. Execute unchanged Loopty kernels on the rank's strictly local
         ``interior`` brick concurrently while halo transfers are in flight.
      3. ``waitall`` + unpack received ghost faces/edges/corners + execute
         the same unchanged kernel on all disjoint ``boundary_boxes``.
      4. Optional :class:`DistributedReduction` ``allreduce`` on outputs.
    """

    def __init__(
        self,
        decomposition: DomainDecompositionND,
        *,
        tag_base: int = 4000,
    ) -> None:
        if not isinstance(decomposition, DomainDecompositionND):
            raise TypeError(
                "HaloExchangeND requires a DomainDecompositionND instance"
            )
        self._decomp = decomposition
        self._tag_base = _require_int(tag_base, "tag_base", minimum=0)
        self._compile_lock = threading.Lock()
        self._runner_cache: dict[tuple[int, str], Callable[..., Any]] = {}

    @property
    def decomposition(self) -> DomainDecompositionND:
        return self._decomp

    def start(
        self,
        comm: Any,
        local_data: np.ndarray,
        *,
        input_idx: int = 0,
        tag_base: int | None = None,
    ) -> PendingHaloExchangeND:
        """Stage 1: allocate extended brick, copy owned/local wraps, post MPI."""
        import numpy as np

        adapter = auto_comm(comm)
        sub = self._decomp.for_rank(adapter.rank)
        ndim = self._decomp.ndim
        arr = np.asarray(local_data)
        if arr.ndim < ndim or arr.shape[:ndim] != sub.owned_shape:
            raise ValueError(
                f"rank {adapter.rank}: local_data leading shape "
                f"{arr.shape[:ndim]} != owned_shape {sub.owned_shape}"
            )

        tail_shape = arr.shape[ndim:]
        ext = np.empty(sub.extended_shape + tail_shape, dtype=arr.dtype)

        t_pack0 = time.perf_counter()
        if not sub.owned.is_empty:
            owned_dst = tuple(
                slice(off, off + width)
                for off, width in zip(sub.owned_offset, sub.owned_shape, strict=True)
            )
            ext[owned_dst] = arr
            # Populate local periodic wraps immediately (zero MPI dependency).
            for lc in sub.local_copies:
                ext[lc.dst_ext_box.slices] = arr[lc.src_local_box.slices]

        resolved_base = (
            self._tag_base
            if tag_base is None
            else _require_int(tag_base, "tag_base", minimum=0)
        )
        base_shift = resolved_base - self._decomp._tag_base
        input_stride = input_idx * (3**ndim) * 32

        send_entries: list[tuple[int, int, np.ndarray]] = []
        recv_entries: list[tuple[HaloTransferND, np.ndarray]] = []
        bytes_sent = 0
        bytes_recv = 0
        n_face = 0
        n_edge = 0
        n_corner = 0

        for tr in sub.sends:
            slab = np.ascontiguousarray(arr[tr.local_box.slices])
            send_entries.append(
                (tr.peer_rank, tr.tag + base_shift + input_stride, slab)
            )
            bytes_sent += slab.nbytes

        for tr in sub.recvs:
            rbuf = np.empty(tr.local_box.shape + tail_shape, dtype=arr.dtype)
            recv_entries.append((tr, rbuf))
            bytes_recv += rbuf.nbytes
            if tr.kind == "face":
                n_face += 1
            elif tr.kind == "edge":
                n_edge += 1
            else:
                n_corner += 1
        t_pack = time.perf_counter() - t_pack0

        t_post0 = time.perf_counter()
        reqs: list[MPIRequest] = []
        # Post receives before sends for deadlock-free multi-axis MPI exchange.
        for tr, rbuf in recv_entries:
            tag = tr.tag + base_shift + input_stride
            reqs.append(adapter.irecv(rbuf, source=tr.peer_rank, tag=tag))
        for dst_rank, tag, slab in send_entries:
            reqs.append(adapter.isend(slab, dest=dst_rank, tag=tag))
        t_post = time.perf_counter() - t_post0

        return PendingHaloExchangeND(
            rank=adapter.rank,
            extended=ext,
            recv_entries=recv_entries,
            requests=reqs,
            bytes_sent=bytes_sent,
            bytes_recv=bytes_recv,
            t_pack=t_pack,
            t_comm_post=t_post,
            n_face_transfers=n_face,
            n_edge_transfers=n_edge,
            n_corner_transfers=n_corner,
        )

    def finish(
        self, comm: Any, pending: PendingHaloExchangeND
    ) -> tuple[np.ndarray, float, float]:
        """Stage 3a: ``waitall`` and unpack received faces/edges/corners."""
        adapter = auto_comm(comm)
        t_wait0 = time.perf_counter()
        adapter.waitall(pending.requests)
        t_wait = time.perf_counter() - t_wait0

        t_unp0 = time.perf_counter()
        for tr, rbuf in pending.recv_entries:
            pending.extended[tr.local_box.slices] = rbuf
        t_unpack = time.perf_counter() - t_unp0
        return pending.extended, t_wait, t_unpack

    def exchange(
        self,
        comm: Any,
        local_data: np.ndarray,
        *,
        tag_base: int | None = None,
    ) -> tuple[np.ndarray, int, int]:
        """Run a non-blocking $N$-D halo exchange and return ``(ext, sent, recv)``."""
        pending = self.start(comm, local_data, tag_base=tag_base)
        ext, _tw, _tu = self.finish(comm, pending)
        return ext, pending.bytes_sent, pending.bytes_recv

    def _get_runner(
        self,
        schedule: Any,
        backend: str,
        compile_kwargs: Mapping[str, Any] | None,
    ) -> Callable[..., Any]:
        key = (id(schedule), backend)
        cached = self._runner_cache.get(key)
        if cached is not None:
            return cached
        with self._compile_lock:
            cached = self._runner_cache.get(key)
            if cached is None:
                cached = _compile_runner(schedule, backend, compile_kwargs)
                self._runner_cache[key] = cached
        return cached

    def _check_schedule_halo(
        self,
        schedule: Any,
        *,
        distributed_inputs: Sequence[str] | None = None,
        halo_inputs: Sequence[str] | None = None,
        distributed_outputs: Sequence[str] | None = None,
        reduce_op: str | None = None,
        strict_soundness: bool | None = None,
    ) -> Any:
        if not (
            getattr(schedule, "_term", None) is not None
            or getattr(schedule, "term", None) is not None
            or hasattr(schedule, "trace")
        ):
            return None
        from loopty.verify.mpi_halo import (
            check_mpi_halo_soundness,
            enforce_mpi_halo_basis,
        )

        decomp = self._decomp
        split_axes = tuple(
            d for d in range(decomp.ndim) if decomp.grid.dims[d] > 1
        )
        h_nd = decomp.halo
        term = getattr(schedule, "_term", getattr(schedule, "term", None))
        kname = getattr(term, "name", None)
        owner = f"mpi_nd:{kname}" if kname else "mpi_nd_partition"
        res = check_mpi_halo_soundness(
            schedule,
            axes=split_axes,
            halos=tuple(h_nd[d] for d in split_axes),
            periodics=tuple(decomp.grid.periodic[d] for d in split_axes),
            owner=owner,
            distributed_inputs=distributed_inputs,
            halo_inputs=halo_inputs,
            distributed_outputs=distributed_outputs,
            reduce_op=reduce_op,
            include_corners=decomp.include_corners,
        )
        enforce_mpi_halo_basis(
            res,
            schedule=schedule,
            strict_soundness=strict_soundness,
            error_cls=MPIPartitionError,
        )
        return res

    def overlap_nd_halo(
        self,
        comm: Any,
        schedule: Any,
        *,
        inputs: Mapping[str, Any],
        outputs: Mapping[str, np.ndarray] | None = None,
        distributed_inputs: Sequence[str] | None = None,
        halo_inputs: Sequence[str] | None = None,
        distributed_outputs: Sequence[str] | None = None,
        fixed_kwargs: Mapping[str, Any] | None = None,
        reduce_op: str | None = None,
        backend: str = "native_c",
        compile_kwargs: Mapping[str, Any] | None = None,
        overlap: bool = True,
        tag_base: int | None = None,
        strict_soundness: bool | None = None,
        _halo_checked: bool = False,
    ) -> tuple[dict[str, np.ndarray], MPIRunStatsND]:
        """Run 3-stage overlapped multi-axis halo + interior/boundary compute."""
        import numpy as np

        norm_reduce = _normalize_reduce_op(reduce_op) if reduce_op is not None else None
        if not _halo_checked:
            self._check_schedule_halo(
                schedule,
                distributed_inputs=distributed_inputs,
                halo_inputs=halo_inputs,
                distributed_outputs=distributed_outputs,
                reduce_op=norm_reduce,
                strict_soundness=strict_soundness,
            )
        t_total0 = time.perf_counter()
        adapter = auto_comm(comm)
        decomp = self._decomp
        ndim = decomp.ndim
        g_shape = decomp.global_shape
        h_nd = decomp.halo
        sub = decomp.for_rank(adapter.rank)
        fixed = dict(fixed_kwargs or {})
        runner = self._get_runner(schedule, backend, compile_kwargs)

        # Classify distributed vs passthrough inputs.
        dist_in_names: list[str] = []
        passthrough_in: dict[str, Any] = dict(fixed)
        for name, val in inputs.items():
            is_arr = isinstance(val, np.ndarray) and val.ndim >= ndim
            if distributed_inputs is not None:
                is_dist = name in distributed_inputs
            else:
                is_dist = is_arr and val.shape[:ndim] == sub.owned_shape
            if is_dist:
                if not is_arr or val.shape[:ndim] != sub.owned_shape:
                    raise ValueError(
                        f"rank {adapter.rank}: distributed input {name!r} has "
                        f"leading shape {getattr(val, 'shape', None)}, "
                        f"expected {sub.owned_shape}"
                    )
                dist_in_names.append(name)
            else:
                passthrough_in[name] = val

        has_any_halo = any(lo > 0 or hi > 0 for lo, hi in h_nd)
        if halo_inputs is not None:
            halo_in_set = set(halo_inputs)
        elif has_any_halo:
            halo_in_set = set(dist_in_names)
        else:
            halo_in_set = set()

        # Prepare local output buffers.
        out_dict: dict[str, np.ndarray] = {}
        if outputs is not None:
            for oname, oarr in outputs.items():
                out_dict[oname] = oarr
        else:
            inferred = _infer_output_names(schedule, set(inputs), set(fixed))
            if not inferred:
                raise ValueError(
                    "could not infer output names; pass outputs={name: array}"
                )
            ref_in = (
                inputs[dist_in_names[0]]
                if dist_in_names
                else next(iter(inputs.values()))
            )
            for oname in inferred:
                out_dict[oname] = np.empty_like(ref_in)

        dist_out_names = (
            list(distributed_outputs)
            if distributed_outputs is not None
            else (
                []
                if norm_reduce is not None
                else [
                    oname
                    for oname, oarr in out_dict.items()
                    if oarr.ndim >= ndim and oarr.shape[:ndim] == sub.owned_shape
                ]
            )
        )

        # Empty-owned rank fast path (still participates in collectives!).
        if sub.owned.is_empty:
            t_allreduce = 0.0
            if norm_reduce is not None:
                t_ar0 = time.perf_counter()
                red = DistributedReduction(op=norm_reduce)
                for _oname, oarr in out_dict.items():
                    ident = np.full_like(
                        oarr, _reduction_identity(norm_reduce, oarr.dtype)
                    )
                    np.copyto(oarr, red.execute(adapter, ident))
                t_allreduce = time.perf_counter() - t_ar0
            return out_dict, MPIRunStatsND(
                t_pack=0.0,
                t_comm_post=0.0,
                t_interior_comp=0.0,
                t_wait=0.0,
                t_boundary_comp=0.0,
                overlap_ratio=0.0,
                bytes_sent=0,
                bytes_recv=0,
                t_unpack=0.0,
                t_allreduce=t_allreduce,
                t_total=time.perf_counter() - t_total0,
                rank=adapter.rank,
                coords=sub.coords,
                grid_dims=decomp.grid.dims,
                comm_size=adapter.size,
                interior_elements=0,
                boundary_elements=0,
                ghost_elements=0,
                partition_fact=decomp.fact,
            )

        # Stage 1: Post non-blocking multi-axis halo exchanges for all halo inputs.
        pending_map: dict[str, PendingHaloExchangeND] = {}
        t_pack = 0.0
        t_comm_post = 0.0
        bytes_sent = 0
        bytes_recv = 0
        n_face = 0
        n_edge = 0
        n_corner = 0
        for idx, name in enumerate(sorted(halo_in_set)):
            pend = self.start(
                adapter, inputs[name], input_idx=idx, tag_base=tag_base
            )
            pending_map[name] = pend
            t_pack += pend.t_pack
            t_comm_post += pend.t_comm_post
            bytes_sent += pend.bytes_sent
            bytes_recv += pend.bytes_recv
            n_face += pend.n_face_transfers
            n_edge += pend.n_edge_transfers
            n_corner += pend.n_corner_transfers

        def _exec_subbox(box: BoxND, *, use_ghosts: bool) -> None:
            if box.is_empty:
                return
            loc_starts = tuple(
                r.start - o.start
                for r, o in zip(box.ranges, sub.owned.ranges, strict=True)
            )
            loc_ends = tuple(
                r.end - o.start
                for r, o in zip(box.ranges, sub.owned.ranges, strict=True)
            )
            sub_shape = box.shape

            pad_lo_list: list[int] = []
            pad_hi_list: list[int] = []
            for ax in range(ndim):
                h_lo, h_hi = h_nd[ax]
                if decomp.periodic[ax]:
                    pad_lo_list.append(h_lo)
                    pad_hi_list.append(h_hi)
                else:
                    pad_lo_list.append(min(h_lo, box.ranges[ax].start))
                    pad_hi_list.append(min(h_hi, g_shape[ax] - box.ranges[ax].end))
            pad_lo = tuple(pad_lo_list)
            pad_hi = tuple(pad_hi_list)
            win_shape = tuple(
                s + plo + phi
                for s, plo, phi in zip(sub_shape, pad_lo, pad_hi, strict=True)
            )

            call_kw: dict[str, Any] = dict(passthrough_in)
            for name in dist_in_names:
                local_arr = inputs[name]
                if name in pending_map:
                    ext_arr = pending_map[name].extended
                    ext_slices: list[slice] = []
                    for ax in range(ndim):
                        es = sub.owned_offset[ax] + loc_starts[ax] - pad_lo[ax]
                        ee = sub.owned_offset[ax] + loc_ends[ax] + pad_hi[ax]
                        if not use_ghosts and decomp.grid.dims[ax] > 1:
                            # Runtime mirror of static ISL interior overlap proof:
                            # never touch remote ghost cells before waitall!
                            assert (
                                es >= sub.owned_offset[ax]
                                and ee <= sub.owned_offset[ax] + sub.owned_shape[ax]
                            ), (
                                f"rank {adapter.rank}: interior window [{es}, {ee}) "
                                f"on axis {ax} touched remote ghost outside "
                                f"[{sub.owned_offset[ax]}, "
                                f"{sub.owned_offset[ax] + sub.owned_shape[ax]})"
                            )
                        ext_slices.append(slice(es, ee))
                    call_kw[name] = np.ascontiguousarray(ext_arr[tuple(ext_slices)])
                else:
                    call_kw[name] = _pad_non_halo_nd_window(
                        local_arr, loc_starts, loc_ends, pad_lo, pad_hi
                    )

            scratch_outs: list[tuple[str, np.ndarray]] = []
            no_pad = all(p == 0 for p in pad_lo) and all(p == 0 for p in pad_hi)
            dst_slices = tuple(
                slice(s, e) for s, e in zip(loc_starts, loc_ends, strict=True)
            )
            for oname, oarr in out_dict.items():
                if oname in dist_out_names:
                    tail = oarr.shape[ndim:]
                    if no_pad:
                        view = oarr[dst_slices]
                        if view.flags.c_contiguous:
                            call_kw[oname] = view
                        else:
                            tmp = np.empty_like(view, order="C")
                            call_kw[oname] = tmp
                            scratch_outs.append((oname, tmp))
                    else:
                        tmp = np.empty(win_shape + tail, dtype=oarr.dtype)
                        call_kw[oname] = tmp
                        scratch_outs.append((oname, tmp))
                else:
                    call_kw[oname] = oarr

            _invoke_runner(runner, call_kw)

            extract_slices = tuple(
                slice(plo, plo + s)
                for plo, s in zip(pad_lo, sub_shape, strict=True)
            )
            for oname, tmp in scratch_outs:
                oarr = out_dict[oname]
                if no_pad:
                    oarr[dst_slices] = tmp
                else:
                    oarr[dst_slices] = tmp[extract_slices]

        # Stage 2: Strictly local interior compute concurrently with in-flight halos!
        if overlap and sub.has_interior and norm_reduce is None:
            t_int0 = time.perf_counter()
            _exec_subbox(sub.interior, use_ghosts=False)
            t_interior_comp = time.perf_counter() - t_int0
        else:
            t_interior_comp = 0.0

        # Stage 3: Waitall + unpack ghosts + execute disjoint boundary slabs!
        all_reqs: list[MPIRequest] = []
        for pend in pending_map.values():
            all_reqs.extend(pend.requests)
        t_wait0 = time.perf_counter()
        adapter.waitall(all_reqs)
        t_wait = time.perf_counter() - t_wait0

        t_unp0 = time.perf_counter()
        for pend in pending_map.values():
            for tr, rbuf in pend.recv_entries:
                pend.extended[tr.local_box.slices] = rbuf
        t_unpack = time.perf_counter() - t_unp0

        t_bnd0 = time.perf_counter()
        if overlap and norm_reduce is None:
            for bnd_box in sub.boundary_boxes:
                _exec_subbox(bnd_box, use_ghosts=True)
        else:
            _exec_subbox(sub.owned, use_ghosts=True)
        t_boundary_comp = time.perf_counter() - t_bnd0

        # Stage 4: Optional collective allreduce over DistributedReduction.
        t_allreduce = 0.0
        if norm_reduce is not None:
            t_ar0 = time.perf_counter()
            red = DistributedReduction(op=norm_reduce)
            for _oname, oarr in out_dict.items():
                np.copyto(oarr, red.execute(adapter, oarr))
            t_allreduce = time.perf_counter() - t_ar0

        t_total = time.perf_counter() - t_total0
        stats = MPIRunStatsND(
            t_pack=t_pack,
            t_comm_post=t_comm_post,
            t_interior_comp=t_interior_comp,
            t_wait=t_wait,
            t_boundary_comp=t_boundary_comp,
            overlap_ratio=_compute_overlap_ratio(
                t_interior_comp, t_wait, bytes_sent, bytes_recv
            ),
            bytes_sent=bytes_sent,
            bytes_recv=bytes_recv,
            t_unpack=t_unpack,
            t_allreduce=t_allreduce,
            t_total=t_total,
            rank=adapter.rank,
            coords=sub.coords,
            grid_dims=decomp.grid.dims,
            comm_size=adapter.size,
            interior_elements=(
                sub.interior_volume if (overlap and norm_reduce is None) else 0
            ),
            boundary_elements=(
                sub.boundary_volume
                if (overlap and norm_reduce is None)
                else sub.owned_volume
            ),
            ghost_elements=sub.ghost_volume,
            n_face_transfers=n_face,
            n_edge_transfers=n_edge,
            n_corner_transfers=n_corner,
            partition_fact=decomp.fact,
        )
        return out_dict, stats

    def run_global_loopback(
        self,
        schedule: Any,
        *,
        inputs: Mapping[str, Any],
        outputs: Mapping[str, np.ndarray] | None = None,
        distributed_inputs: Sequence[str] | None = None,
        halo_inputs: Sequence[str] | None = None,
        distributed_outputs: Sequence[str] | None = None,
        fixed_kwargs: Mapping[str, Any] | None = None,
        reduce_op: str | None = None,
        backend: str = "native_c",
        compile_kwargs: Mapping[str, Any] | None = None,
        simulated_latency_s: float = 0.0,
        overlap: bool = True,
        strict_soundness: bool | None = None,
    ) -> tuple[dict[str, np.ndarray], list[MPIRunStatsND]]:
        """Scatter global $N$-D arrays across ``InProcessMPIComm``, run, and gather."""
        import numpy as np

        decomp = self._decomp
        ndim = decomp.ndim
        g_shape = decomp.global_shape
        norm_reduce = _normalize_reduce_op(reduce_op) if reduce_op is not None else None

        # Verify halo sufficiency & carried-dependence freedom once on main thread.
        self._check_schedule_halo(
            schedule,
            distributed_inputs=distributed_inputs,
            halo_inputs=halo_inputs,
            distributed_outputs=distributed_outputs,
            reduce_op=norm_reduce,
            strict_soundness=strict_soundness,
        )

        # Pre-compile once before launching rank threads.
        self._get_runner(schedule, backend, compile_kwargs)

        dist_in_set = (
            set(distributed_inputs)
            if distributed_inputs is not None
            else {
                k
                for k, v in inputs.items()
                if isinstance(v, np.ndarray)
                and v.ndim >= ndim
                and v.shape[:ndim] == g_shape
            }
        )

        def _rank_entry(
            comm: InProcessMPIComm,
        ) -> tuple[dict[str, np.ndarray], MPIRunStatsND]:
            sub = decomp.for_rank(comm.rank)
            local_inputs: dict[str, Any] = {}
            for k, v in inputs.items():
                if k in dist_in_set:
                    local_inputs[k] = np.ascontiguousarray(v[sub.owned.slices])
                else:
                    local_inputs[k] = v

            local_outputs: dict[str, np.ndarray] | None = None
            if outputs is not None:
                local_outputs = {}
                for oname, oarr in outputs.items():
                    if reduce_op is not None:
                        local_outputs[oname] = np.empty_like(oarr)
                    else:
                        local_shape = sub.owned_shape + oarr.shape[ndim:]
                        local_outputs[oname] = np.empty(local_shape, dtype=oarr.dtype)

            return self.overlap_nd_halo(
                comm,
                schedule,
                inputs=local_inputs,
                outputs=local_outputs,
                distributed_inputs=distributed_inputs,
                halo_inputs=halo_inputs,
                distributed_outputs=distributed_outputs,
                fixed_kwargs=fixed_kwargs,
                reduce_op=reduce_op,
                backend=backend,
                compile_kwargs=compile_kwargs,
                overlap=overlap,
                _halo_checked=True,
            )

        per_rank = InProcessMPIComm.run_world(
            decomp.comm_size,
            _rank_entry,
            simulated_latency_s=simulated_latency_s,
        )
        stats_list = [st for _, st in per_rank]
        out_names = list(per_rank[0][0].keys())
        gathered: dict[str, np.ndarray] = {}

        for oname in out_names:
            if reduce_op is not None:
                res = per_rank[0][0][oname].copy()
                if outputs is not None and oname in outputs:
                    np.copyto(outputs[oname], res)
                    gathered[oname] = outputs[oname]
                else:
                    gathered[oname] = res
            else:
                sample = per_rank[0][0][oname]
                tail = sample.shape[ndim:]
                full = (
                    outputs[oname]
                    if (outputs is not None and oname in outputs)
                    else np.empty(g_shape + tail, dtype=sample.dtype)
                )
                for r in range(decomp.comm_size):
                    sub = decomp.for_rank(r)
                    if not sub.owned.is_empty:
                        full[sub.owned.slices] = per_rank[r][0][oname]
                gathered[oname] = full

        return gathered, stats_list


def overlap_nd_halo(
    comm: Any,
    decomposition: DomainDecompositionND,
    schedule: Any,
    *,
    inputs: Mapping[str, Any],
    outputs: Mapping[str, np.ndarray] | None = None,
    distributed_inputs: Sequence[str] | None = None,
    halo_inputs: Sequence[str] | None = None,
    distributed_outputs: Sequence[str] | None = None,
    fixed_kwargs: Mapping[str, Any] | None = None,
    reduce_op: str | None = None,
    backend: str = "native_c",
    compile_kwargs: Mapping[str, Any] | None = None,
    overlap: bool = True,
    tag_base: int = 4000,
    strict_soundness: bool | None = None,
) -> tuple[dict[str, np.ndarray], MPIRunStatsND]:
    """Convenience wrapper for :meth:`HaloExchangeND.overlap_nd_halo`."""
    exchanger = HaloExchangeND(decomposition, tag_base=tag_base)
    return exchanger.overlap_nd_halo(
        comm,
        schedule,
        inputs=inputs,
        outputs=outputs,
        distributed_inputs=distributed_inputs,
        halo_inputs=halo_inputs,
        distributed_outputs=distributed_outputs,
        fixed_kwargs=fixed_kwargs,
        reduce_op=reduce_op,
        backend=backend,
        compile_kwargs=compile_kwargs,
        overlap=overlap,
        strict_soundness=strict_soundness,
    )


# }}}


# {{{ Standalone C99 + MPI 2D/3D Cartesian Halo & Allreduce Driver Codegen


def _c_reduce_identity_expr(op: str, dtype: str) -> str:
    key = _normalize_reduce_op(op)
    if key == "sum":
        return "0"
    if key == "prod":
        return "1"
    if key == "max":
        return {
            "double": "(-DBL_MAX)",
            "float": "(-FLT_MAX)",
            "int32_t": "INT32_MIN",
            "int64_t": "INT64_MIN",
        }[dtype]
    return {
        "double": "DBL_MAX",
        "float": "FLT_MAX",
        "int32_t": "INT32_MAX",
        "int64_t": "INT64_MAX",
    }[dtype]


def _c_reduce_combine(op: str, acc: str, val: str) -> str:
    key = _normalize_reduce_op(op)
    if key == "sum":
        return f"{acc} += {val};"
    if key == "prod":
        return f"{acc} *= {val};"
    if key == "max":
        return f"if ({val} > {acc}) {{ {acc} = {val}; }}"
    return f"if ({val} < {acc}) {{ {acc} = {val}; }}"


def emit_mpi_nd_halo_driver_c(
    schedule: Any = None,
    *,
    ndim: int = 2,
    halo: int | tuple[int, int] | Sequence[int | tuple[int, int]] = 1,
    periodic: bool | Sequence[bool] = False,
    reduce_op: str | None = None,
    kernel_name: str | None = None,
    dtype: str = "double",
    embed_kernel: bool = False,
) -> str:
    """Emit a standalone C99 + ``<mpi.h>`` 2D or 3D Cartesian halo + allreduce driver.

    Uses ``MPI_Cart_create`` / ``MPI_Cart_shift`` for the process grid,
    packs strided face halos into contiguous buffers, posts non-blocking
    ``MPI_Irecv`` / ``MPI_Isend``, executes the strictly-local interior brick
    while messages are in flight, calls ``MPI_Waitall``, unpacks received
    halos, executes the boundary slabs, and optionally runs ``MPI_Allreduce``.
    """
    d = _require_int(ndim, "ndim", minimum=2)
    if d not in (2, 3):
        raise ValueError(f"emit_mpi_nd_halo_driver_c supports ndim=2 or 3, got {d}")
    h_nd = _normalize_halo_nd(halo, d)
    per_nd = _normalize_periodic(periodic, d)
    mpi_dt = _c_mpi_datatype(dtype)

    resolved_name = kernel_name
    if resolved_name is None and schedule is not None:
        term = getattr(schedule, "_term", None)
        resolved_name = getattr(term, "name", None)
    if not resolved_name:
        resolved_name = f"loopty_stencil_{d}d"

    embedded_block = ""
    if embed_kernel and schedule is not None:
        from loopty.backends.executor import emit_code

        embedded_block = (
            "\n/* --- Embedded Loopty C kernel --- */\n"
            f"{emit_code(schedule)}\n"
            "/* --- End embedded Loopty C kernel --- */\n"
        )

    need_limits = reduce_op in ("max", "min")
    header = [
        "/* Generated by loopty.pipeline.mpi_nd.emit_mpi_nd_halo_driver_c.",
        f" * {d}D Cartesian overlapped MPI halo driver:",
        " *   MPI_Cart_shift -> Irecv/Isend || Interior -> Waitall -> Boundary.",
        " */",
        "#include <mpi.h>",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "#include <stdlib.h>",
        "#include <string.h>",
    ]
    if need_limits:
        header.append("#include <float.h>")
    if embedded_block:
        header.append(embedded_block)

    if d == 2:
        return _emit_cartesian_2d_c(
            header, resolved_name, dtype, mpi_dt, h_nd, per_nd, reduce_op
        )
    return _emit_cartesian_3d_c(
        header, resolved_name, dtype, mpi_dt, h_nd, per_nd, reduce_op
    )


def _emit_cartesian_2d_c(
    header: list[str],
    name: str,
    dtype: str,
    mpi_dt: str,
    h_nd: tuple[tuple[int, int], ...],
    per_nd: tuple[bool, ...],
    reduce_op: str | None,
) -> str:
    (hx_lo, hx_hi), (hy_lo, hy_hi) = h_nd
    px_per, py_per = int(per_nd[0]), int(per_nd[1])

    red_arg = f",\n    {dtype} *global_reduced" if reduce_op is not None else ""
    red_block = ""
    if reduce_op is not None:
        c_op = _c_mpi_reduce_op(reduce_op)
        ident = _c_reduce_identity_expr(reduce_op, dtype)
        comb = _c_reduce_combine(reduce_op, "local_acc", "out_local[idx]")
        red_block = (
            f"\n    /* Stage 4: Collective MPI_Allreduce ({reduce_op}) */\n"
            "    if (global_reduced != NULL) {\n"
            f"        {dtype} local_acc = {ident};\n"
            "        for (int64_t idx = 0; idx < nx * ny; ++idx) {\n"
            f"            {comb}\n"
            "        }\n"
            f"        MPI_Allreduce(&local_acc, global_reduced, 1, {mpi_dt},\n"
            f"                      {c_op}, cart_comm);\n"
            "    }"
        )

    body = [
        "",
        "typedef void (*loopty_stencil_2d_fn)(",
        f"    const {dtype} *in_win,",
        f"    {dtype} *out_win,",
        "    int64_t win_x,",
        "    int64_t win_y",
        ");",
        "",
        f"int loopty_mpi_cart2d_{name}_overlapped(",
        "    MPI_Comm base_comm,",
        "    int px,",
        "    int py,",
        "    loopty_stencil_2d_fn kernel,",
        f"    const {dtype} *in_local,",
        f"    {dtype} *out_local,",
        "    int64_t nx,",
        f"    int64_t ny{red_arg}",
        ") {",
        "    int dims[2] = {px, py};",
        f"    int periods[2] = {{{px_per}, {py_per}}};",
        "    MPI_Comm cart_comm = MPI_COMM_NULL;",
        "    MPI_Cart_create(base_comm, 2, dims, periods, 0, &cart_comm);",
        "    if (cart_comm == MPI_COMM_NULL) { return MPI_SUCCESS; }",
        "    if (nx <= 0 || ny <= 0) {",
        "        MPI_Comm_free(&cart_comm);",
        "        return MPI_SUCCESS;",
        "    }",
        "    int nbr_xm = MPI_PROC_NULL, nbr_xp = MPI_PROC_NULL;",
        "    int nbr_ym = MPI_PROC_NULL, nbr_yp = MPI_PROC_NULL;",
        "    MPI_Cart_shift(cart_comm, 0, 1, &nbr_xm, &nbr_xp);",
        "    MPI_Cart_shift(cart_comm, 1, 1, &nbr_ym, &nbr_yp);",
        f"    const int64_t hx_lo = {hx_lo}, hx_hi = {hx_hi};",
        f"    const int64_t hy_lo = {hy_lo}, hy_hi = {hy_hi};",
        "    const int64_t gx_lo = (nbr_xm != MPI_PROC_NULL && px > 1) ? hx_lo : 0;",
        "    const int64_t gx_hi = (nbr_xp != MPI_PROC_NULL && px > 1) ? hx_hi : 0;",
        "    const int64_t gy_lo = (nbr_ym != MPI_PROC_NULL && py > 1) ? hy_lo : 0;",
        "    const int64_t gy_hi = (nbr_yp != MPI_PROC_NULL && py > 1) ? hy_hi : 0;",
        "    const int64_t ext_x = gx_lo + nx + gx_hi;",
        "    const int64_t ext_y = gy_lo + ny + gy_hi;",
        "",
        f"    {dtype} *ext = ({dtype} *)malloc("
        f"(size_t)(ext_x * ext_y) * sizeof({dtype}));",
        f"    {dtype} *tmp = ({dtype} *)malloc("
        f"(size_t)(ext_x * ext_y) * sizeof({dtype}));",
        f"    {dtype} *r_xm = ({dtype} *)malloc("
        f"(size_t)((gx_lo > 0 ? gx_lo : 1) * ny) * sizeof({dtype}));",
        f"    {dtype} *r_xp = ({dtype} *)malloc("
        f"(size_t)((gx_hi > 0 ? gx_hi : 1) * ny) * sizeof({dtype}));",
        f"    {dtype} *s_ym = ({dtype} *)malloc("
        f"(size_t)(nx * (hy_hi > 0 ? hy_hi : 1)) * sizeof({dtype}));",
        f"    {dtype} *s_yp = ({dtype} *)malloc("
        f"(size_t)(nx * (hy_lo > 0 ? hy_lo : 1)) * sizeof({dtype}));",
        f"    {dtype} *r_ym = ({dtype} *)malloc("
        f"(size_t)(nx * (gy_lo > 0 ? gy_lo : 1)) * sizeof({dtype}));",
        f"    {dtype} *r_yp = ({dtype} *)malloc("
        f"(size_t)(nx * (gy_hi > 0 ? gy_hi : 1)) * sizeof({dtype}));",
        "    if (!ext || !tmp || !r_xm || !r_xp || !s_ym || !s_yp"
        " || !r_ym || !r_yp) {",
        "        free(ext); free(tmp); free(r_xm); free(r_xp);",
        "        free(s_ym); free(s_yp); free(r_ym); free(r_yp);",
        "        MPI_Comm_free(&cart_comm);",
        "        return MPI_ERR_NO_MEM;",
        "    }",
        "    for (int64_t i = 0; i < nx; ++i) {",
        "        memcpy(ext + (size_t)((gx_lo + i) * ext_y + gy_lo),",
        f"               in_local + (size_t)(i * ny), (size_t)ny * sizeof({dtype}));",
        "    }",
        "",
        "    /* Stage 1: Pack Y-face columns & post 2D face Irecv/Isend */",
        "    MPI_Request reqs[8];",
        "    int n_reqs = 0;",
        "    if (gx_lo > 0) {",
        f"        MPI_Irecv(r_xm, (int)(gx_lo * ny), {mpi_dt},",
        "                  nbr_xm, 4001, cart_comm, &reqs[n_reqs++]);",
        "    }",
        "    if (gx_hi > 0) {",
        f"        MPI_Irecv(r_xp, (int)(gx_hi * ny), {mpi_dt},",
        "                  nbr_xp, 4002, cart_comm, &reqs[n_reqs++]);",
        "    }",
        "    if (gy_lo > 0) {",
        f"        MPI_Irecv(r_ym, (int)(nx * gy_lo), {mpi_dt},",
        "                  nbr_ym, 4003, cart_comm, &reqs[n_reqs++]);",
        "    }",
        "    if (gy_hi > 0) {",
        f"        MPI_Irecv(r_yp, (int)(nx * gy_hi), {mpi_dt},",
        "                  nbr_yp, 4004, cart_comm, &reqs[n_reqs++]);",
        "    }",
        "    if (nbr_xm != MPI_PROC_NULL && px > 1 && hx_hi > 0 && nx >= hx_hi) {",
        f"        MPI_Isend(in_local, (int)(hx_hi * ny), {mpi_dt},",
        "                  nbr_xm, 4002, cart_comm, &reqs[n_reqs++]);",
        "    }",
        "    if (nbr_xp != MPI_PROC_NULL && px > 1 && hx_lo > 0 && nx >= hx_lo) {",
        f"        MPI_Isend(in_local + (size_t)((nx - hx_lo) * ny),"
        f" (int)(hx_lo * ny), {mpi_dt},",
        "                  nbr_xp, 4001, cart_comm, &reqs[n_reqs++]);",
        "    }",
        "    if (nbr_ym != MPI_PROC_NULL && py > 1 && hy_hi > 0 && ny >= hy_hi) {",
        "        for (int64_t i = 0; i < nx; ++i) {",
        "            memcpy(s_ym + (size_t)(i * hy_hi),",
        f"                   in_local + (size_t)(i * ny),"
        f" (size_t)hy_hi * sizeof({dtype}));",
        "        }",
        f"        MPI_Isend(s_ym, (int)(nx * hy_hi), {mpi_dt},",
        "                  nbr_ym, 4004, cart_comm, &reqs[n_reqs++]);",
        "    }",
        "    if (nbr_yp != MPI_PROC_NULL && py > 1 && hy_lo > 0 && ny >= hy_lo) {",
        "        for (int64_t i = 0; i < nx; ++i) {",
        "            memcpy(s_yp + (size_t)(i * hy_lo),",
        "                   in_local + (size_t)(i * ny + (ny - hy_lo)),",
        f"                   (size_t)hy_lo * sizeof({dtype}));",
        "        }",
        f"        MPI_Isend(s_yp, (int)(nx * hy_lo), {mpi_dt},",
        "                  nbr_yp, 4003, cart_comm, &reqs[n_reqs++]);",
        "    }",
        "",
        "    /* Stage 2: Strictly local interior brick concurrently with in-flight */",
        "    const int64_t ix0 = gx_lo > 0 ? hx_lo : 0;",
        "    const int64_t ix1 = nx - (gx_hi > 0 ? hx_hi : 0);",
        "    const int64_t iy0 = gy_lo > 0 ? hy_lo : 0;",
        "    const int64_t iy1 = ny - (gy_hi > 0 ? hy_hi : 0);",
        "    if (ix0 < ix1 && iy0 < iy1) {",
        "        kernel(in_local, tmp, nx, ny);",
        "        for (int64_t i = ix0; i < ix1; ++i) {",
        "            memcpy(out_local + (size_t)(i * ny + iy0),",
        "                   tmp + (size_t)(i * ny + iy0),",
        f"                   (size_t)(iy1 - iy0) * sizeof({dtype}));",
        "        }",
        "    }",
        "",
        "    /* Stage 3: MPI_Waitall, unpack X/Y faces, and compute boundary slabs */",
        "    if (n_reqs > 0) { MPI_Waitall(n_reqs, reqs, MPI_STATUSES_IGNORE); }",
        "    if (gx_lo > 0) {",
        "        for (int64_t i = 0; i < gx_lo; ++i) {",
        "            memcpy(ext + (size_t)(i * ext_y + gy_lo),",
        f"                   r_xm + (size_t)(i * ny), (size_t)ny * sizeof({dtype}));",
        "        }",
        "    }",
        "    if (gx_hi > 0) {",
        "        for (int64_t i = 0; i < gx_hi; ++i) {",
        "            memcpy(ext + (size_t)((gx_lo + nx + i) * ext_y + gy_lo),",
        f"                   r_xp + (size_t)(i * ny), (size_t)ny * sizeof({dtype}));",
        "        }",
        "    }",
        "    if (gy_lo > 0) {",
        "        for (int64_t i = 0; i < nx; ++i) {",
        "            memcpy(ext + (size_t)((gx_lo + i) * ext_y),",
        f"                   r_ym + (size_t)(i * gy_lo),"
        f" (size_t)gy_lo * sizeof({dtype}));",
        "        }",
        "    }",
        "    if (gy_hi > 0) {",
        "        for (int64_t i = 0; i < nx; ++i) {",
        "            memcpy(ext + (size_t)((gx_lo + i) * ext_y + gy_lo + ny),",
        f"                   r_yp + (size_t)(i * gy_hi),"
        f" (size_t)gy_hi * sizeof({dtype}));",
        "        }",
        "    }",
        "    kernel(ext, tmp, ext_x, ext_y);",
        "    for (int64_t i = 0; i < nx; ++i) {",
        "        for (int64_t j = 0; j < ny; ++j) {",
        "            if (i < ix0 || i >= ix1 || j < iy0 || j >= iy1) {",
        "                out_local[i * ny + j] =",
        "                    tmp[(gx_lo + i) * ext_y + (gy_lo + j)];",
        "            }",
        "        }",
        "    }",
        red_block,
        "    free(r_yp); free(r_ym); free(s_yp); free(s_ym);",
        "    free(r_xp); free(r_xm); free(tmp); free(ext);",
        "    MPI_Comm_free(&cart_comm);",
        "    return MPI_SUCCESS;",
        "}",
    ]
    return "\n".join(header + body) + "\n"


def _emit_cartesian_3d_c(
    header: list[str],
    name: str,
    dtype: str,
    mpi_dt: str,
    h_nd: tuple[tuple[int, int], ...],
    per_nd: tuple[bool, ...],
    reduce_op: str | None,
) -> str:
    (hx_lo, hx_hi), (hy_lo, hy_hi), (hz_lo, hz_hi) = h_nd
    px_per, py_per, pz_per = int(per_nd[0]), int(per_nd[1]), int(per_nd[2])

    red_arg = f",\n    {dtype} *global_reduced" if reduce_op is not None else ""
    red_block = ""
    if reduce_op is not None:
        c_op = _c_mpi_reduce_op(reduce_op)
        ident = _c_reduce_identity_expr(reduce_op, dtype)
        comb = _c_reduce_combine(reduce_op, "local_acc", "out_local[idx]")
        red_block = (
            f"\n    /* Stage 4: Collective MPI_Allreduce ({reduce_op}) */\n"
            "    if (global_reduced != NULL) {\n"
            f"        {dtype} local_acc = {ident};\n"
            "        for (int64_t idx = 0; idx < nx * ny * nz; ++idx) {\n"
            f"            {comb}\n"
            "        }\n"
            f"        MPI_Allreduce(&local_acc, global_reduced, 1, {mpi_dt},\n"
            f"                      {c_op}, cart_comm);\n"
            "    }"
        )

    body = [
        "",
        "typedef void (*loopty_stencil_3d_fn)(",
        f"    const {dtype} *in_win,",
        f"    {dtype} *out_win,",
        "    int64_t win_x,",
        "    int64_t win_y,",
        "    int64_t win_z",
        ");",
        "",
        f"int loopty_mpi_cart3d_{name}_overlapped(",
        "    MPI_Comm base_comm,",
        "    int px,",
        "    int py,",
        "    int pz,",
        "    loopty_stencil_3d_fn kernel,",
        f"    const {dtype} *in_local,",
        f"    {dtype} *out_local,",
        "    int64_t nx,",
        "    int64_t ny,",
        f"    int64_t nz{red_arg}",
        ") {",
        "    int dims[3] = {px, py, pz};",
        f"    int periods[3] = {{{px_per}, {py_per}, {pz_per}}};",
        "    MPI_Comm cart_comm = MPI_COMM_NULL;",
        "    MPI_Cart_create(base_comm, 3, dims, periods, 0, &cart_comm);",
        "    if (cart_comm == MPI_COMM_NULL) { return MPI_SUCCESS; }",
        "    if (nx <= 0 || ny <= 0 || nz <= 0) {",
        "        MPI_Comm_free(&cart_comm);",
        "        return MPI_SUCCESS;",
        "    }",
        "    int nxm = MPI_PROC_NULL, nxp = MPI_PROC_NULL;",
        "    int nym = MPI_PROC_NULL, nyp = MPI_PROC_NULL;",
        "    int nzm = MPI_PROC_NULL, nzp = MPI_PROC_NULL;",
        "    MPI_Cart_shift(cart_comm, 0, 1, &nxm, &nxp);",
        "    MPI_Cart_shift(cart_comm, 1, 1, &nym, &nyp);",
        "    MPI_Cart_shift(cart_comm, 2, 1, &nzm, &nzp);",
        f"    const int64_t hx_lo = {hx_lo}, hx_hi = {hx_hi};",
        f"    const int64_t hy_lo = {hy_lo}, hy_hi = {hy_hi};",
        f"    const int64_t hz_lo = {hz_lo}, hz_hi = {hz_hi};",
        "    const int64_t gx_lo = (nxm != MPI_PROC_NULL && px > 1) ? hx_lo : 0;",
        "    const int64_t gx_hi = (nxp != MPI_PROC_NULL && px > 1) ? hx_hi : 0;",
        "    const int64_t gy_lo = (nym != MPI_PROC_NULL && py > 1) ? hy_lo : 0;",
        "    const int64_t gy_hi = (nyp != MPI_PROC_NULL && py > 1) ? hy_hi : 0;",
        "    const int64_t gz_lo = (nzm != MPI_PROC_NULL && pz > 1) ? hz_lo : 0;",
        "    const int64_t gz_hi = (nzp != MPI_PROC_NULL && pz > 1) ? hz_hi : 0;",
        "    const int64_t ext_x = gx_lo + nx + gx_hi;",
        "    const int64_t ext_y = gy_lo + ny + gy_hi;",
        "    const int64_t ext_z = gz_lo + nz + gz_hi;",
        "",
        f"    {dtype} *ext = ({dtype} *)malloc("
        f"(size_t)(ext_x * ext_y * ext_z) * sizeof({dtype}));",
        f"    {dtype} *tmp = ({dtype} *)malloc("
        f"(size_t)(ext_x * ext_y * ext_z) * sizeof({dtype}));",
        f"    {dtype} *s_xm = ({dtype} *)malloc("
        f"(size_t)((hx_hi > 0 ? hx_hi : 1) * ny * nz) * sizeof({dtype}));",
        f"    {dtype} *s_xp = ({dtype} *)malloc("
        f"(size_t)((hx_lo > 0 ? hx_lo : 1) * ny * nz) * sizeof({dtype}));",
        f"    {dtype} *r_xm = ({dtype} *)malloc("
        f"(size_t)((gx_lo > 0 ? gx_lo : 1) * ny * nz) * sizeof({dtype}));",
        f"    {dtype} *r_xp = ({dtype} *)malloc("
        f"(size_t)((gx_hi > 0 ? gx_hi : 1) * ny * nz) * sizeof({dtype}));",
        f"    {dtype} *s_ym = ({dtype} *)malloc("
        f"(size_t)(nx * (hy_hi > 0 ? hy_hi : 1) * nz) * sizeof({dtype}));",
        f"    {dtype} *s_yp = ({dtype} *)malloc("
        f"(size_t)(nx * (hy_lo > 0 ? hy_lo : 1) * nz) * sizeof({dtype}));",
        f"    {dtype} *r_ym = ({dtype} *)malloc("
        f"(size_t)(nx * (gy_lo > 0 ? gy_lo : 1) * nz) * sizeof({dtype}));",
        f"    {dtype} *r_yp = ({dtype} *)malloc("
        f"(size_t)(nx * (gy_hi > 0 ? gy_hi : 1) * nz) * sizeof({dtype}));",
        f"    {dtype} *s_zm = ({dtype} *)malloc("
        f"(size_t)(nx * ny * (hz_hi > 0 ? hz_hi : 1)) * sizeof({dtype}));",
        f"    {dtype} *s_zp = ({dtype} *)malloc("
        f"(size_t)(nx * ny * (hz_lo > 0 ? hz_lo : 1)) * sizeof({dtype}));",
        f"    {dtype} *r_zm = ({dtype} *)malloc("
        f"(size_t)(nx * ny * (gz_lo > 0 ? gz_lo : 1)) * sizeof({dtype}));",
        f"    {dtype} *r_zp = ({dtype} *)malloc("
        f"(size_t)(nx * ny * (gz_hi > 0 ? gz_hi : 1)) * sizeof({dtype}));",
        "    if (!ext || !tmp || !s_xm || !s_xp || !r_xm || !r_xp"
        " || !s_ym || !s_yp || !r_ym || !r_yp || !s_zm || !s_zp"
        " || !r_zm || !r_zp) {",
        "        free(ext); free(tmp); free(s_xm); free(s_xp);",
        "        free(r_xm); free(r_xp); free(s_ym); free(s_yp);",
        "        free(r_ym); free(r_yp); free(s_zm); free(s_zp);",
        "        free(r_zm); free(r_zp);",
        "        MPI_Comm_free(&cart_comm); return MPI_ERR_NO_MEM;",
        "    }",
        "    for (int64_t i = 0; i < nx; ++i) {",
        "        for (int64_t j = 0; j < ny; ++j) {",
        "            memcpy(",
        "                ext + (size_t)(((gx_lo + i) * ext_y"
        " + (gy_lo + j)) * ext_z + gz_lo),",
        "                in_local + (size_t)((i * ny + j) * nz),",
        f"                (size_t)nz * sizeof({dtype})",
        "            );",
        "        }",
        "    }",
        "",
        "    /* Stage 1: Pack 3D face buffers & post non-blocking Irecv/Isend */",
        "    MPI_Request reqs[12];",
        "    int n_reqs = 0;",
        "    if (gx_lo > 0) {",
        f"        MPI_Irecv(r_xm, (int)(gx_lo * ny * nz), {mpi_dt},",
        "                  nxm, 5001, cart_comm, &reqs[n_reqs++]);",
        "    }",
        "    if (gx_hi > 0) {",
        f"        MPI_Irecv(r_xp, (int)(gx_hi * ny * nz), {mpi_dt},",
        "                  nxp, 5002, cart_comm, &reqs[n_reqs++]);",
        "    }",
        "    if (gy_lo > 0) {",
        f"        MPI_Irecv(r_ym, (int)(nx * gy_lo * nz), {mpi_dt},",
        "                  nym, 5003, cart_comm, &reqs[n_reqs++]);",
        "    }",
        "    if (gy_hi > 0) {",
        f"        MPI_Irecv(r_yp, (int)(nx * gy_hi * nz), {mpi_dt},",
        "                  nyp, 5004, cart_comm, &reqs[n_reqs++]);",
        "    }",
        "    if (gz_lo > 0) {",
        f"        MPI_Irecv(r_zm, (int)(nx * ny * gz_lo), {mpi_dt},",
        "                  nzm, 5005, cart_comm, &reqs[n_reqs++]);",
        "    }",
        "    if (gz_hi > 0) {",
        f"        MPI_Irecv(r_zp, (int)(nx * ny * gz_hi), {mpi_dt},",
        "                  nzp, 5006, cart_comm, &reqs[n_reqs++]);",
        "    }",
        "    if (nxm != MPI_PROC_NULL && px > 1 && hx_hi > 0 && nx >= hx_hi) {",
        f"        memcpy(s_xm, in_local,"
        f" (size_t)(hx_hi * ny * nz) * sizeof({dtype}));",
        f"        MPI_Isend(s_xm, (int)(hx_hi * ny * nz), {mpi_dt},",
        "                  nxm, 5002, cart_comm, &reqs[n_reqs++]);",
        "    }",
        "    if (nxp != MPI_PROC_NULL && px > 1 && hx_lo > 0 && nx >= hx_lo) {",
        "        memcpy(s_xp, in_local + (size_t)((nx - hx_lo) * ny * nz),",
        f"               (size_t)(hx_lo * ny * nz) * sizeof({dtype}));",
        f"        MPI_Isend(s_xp, (int)(hx_lo * ny * nz), {mpi_dt},",
        "                  nxp, 5001, cart_comm, &reqs[n_reqs++]);",
        "    }",
        "    if (nym != MPI_PROC_NULL && py > 1 && hy_hi > 0 && ny >= hy_hi) {",
        "        for (int64_t i = 0; i < nx; ++i) {",
        "            memcpy(s_ym + (size_t)(i * hy_hi * nz),",
        "                   in_local + (size_t)(i * ny * nz),",
        f"                   (size_t)(hy_hi * nz) * sizeof({dtype}));",
        "        }",
        f"        MPI_Isend(s_ym, (int)(nx * hy_hi * nz), {mpi_dt},",
        "                  nym, 5004, cart_comm, &reqs[n_reqs++]);",
        "    }",
        "    if (nyp != MPI_PROC_NULL && py > 1 && hy_lo > 0 && ny >= hy_lo) {",
        "        for (int64_t i = 0; i < nx; ++i) {",
        "            memcpy(s_yp + (size_t)(i * hy_lo * nz),",
        "                   in_local + (size_t)((i * ny + (ny - hy_lo)) * nz),",
        f"                   (size_t)(hy_lo * nz) * sizeof({dtype}));",
        "        }",
        f"        MPI_Isend(s_yp, (int)(nx * hy_lo * nz), {mpi_dt},",
        "                  nyp, 5003, cart_comm, &reqs[n_reqs++]);",
        "    }",
        "    if (nzm != MPI_PROC_NULL && pz > 1 && hz_hi > 0 && nz >= hz_hi) {",
        "        for (int64_t i = 0; i < nx; ++i) {",
        "            for (int64_t j = 0; j < ny; ++j) {",
        "                memcpy(s_zm + (size_t)((i * ny + j) * hz_hi),",
        "                       in_local + (size_t)((i * ny + j) * nz),",
        f"                       (size_t)hz_hi * sizeof({dtype}));",
        "            }",
        "        }",
        f"        MPI_Isend(s_zm, (int)(nx * ny * hz_hi), {mpi_dt},",
        "                  nzm, 5006, cart_comm, &reqs[n_reqs++]);",
        "    }",
        "    if (nzp != MPI_PROC_NULL && pz > 1 && hz_lo > 0 && nz >= hz_lo) {",
        "        for (int64_t i = 0; i < nx; ++i) {",
        "            for (int64_t j = 0; j < ny; ++j) {",
        "                memcpy(s_zp + (size_t)((i * ny + j) * hz_lo),",
        "                       in_local + (size_t)((i * ny + j) * nz"
        " + (nz - hz_lo)),",
        f"                       (size_t)hz_lo * sizeof({dtype}));",
        "            }",
        "        }",
        f"        MPI_Isend(s_zp, (int)(nx * ny * hz_lo), {mpi_dt},",
        "                  nzp, 5005, cart_comm, &reqs[n_reqs++]);",
        "    }",
        "",
        "    /* Stage 2: Strictly local 3D interior brick while MPI is in flight */",
        "    const int64_t ix0 = gx_lo > 0 ? hx_lo : 0;",
        "    const int64_t ix1 = nx - (gx_hi > 0 ? hx_hi : 0);",
        "    const int64_t iy0 = gy_lo > 0 ? hy_lo : 0;",
        "    const int64_t iy1 = ny - (gy_hi > 0 ? hy_hi : 0);",
        "    const int64_t iz0 = gz_lo > 0 ? hz_lo : 0;",
        "    const int64_t iz1 = nz - (gz_hi > 0 ? hz_hi : 0);",
        "    if (ix0 < ix1 && iy0 < iy1 && iz0 < iz1) {",
        "        kernel(in_local, tmp, nx, ny, nz);",
        "        for (int64_t i = ix0; i < ix1; ++i) {",
        "            for (int64_t j = iy0; j < iy1; ++j) {",
        "                memcpy(out_local + (size_t)((i * ny + j) * nz + iz0),",
        "                       tmp + (size_t)((i * ny + j) * nz + iz0),",
        f"                       (size_t)(iz1 - iz0) * sizeof({dtype}));",
        "            }",
        "        }",
        "    }",
        "",
        "    /* Stage 3: MPI_Waitall, unpack 3D faces, and compute boundaries */",
        "    if (n_reqs > 0) { MPI_Waitall(n_reqs, reqs, MPI_STATUSES_IGNORE); }",
        "    if (gx_lo > 0) {",
        "        for (int64_t i = 0; i < gx_lo; ++i) {",
        "            for (int64_t j = 0; j < ny; ++j) {",
        "                memcpy(",
        "                    ext + (size_t)((i * ext_y + (gy_lo + j))"
        " * ext_z + gz_lo),",
        "                    r_xm + (size_t)((i * ny + j) * nz),",
        f"                    (size_t)nz * sizeof({dtype})",
        "                );",
        "            }",
        "        }",
        "    }",
        "    if (gx_hi > 0) {",
        "        for (int64_t i = 0; i < gx_hi; ++i) {",
        "            for (int64_t j = 0; j < ny; ++j) {",
        "                memcpy(",
        "                    ext + (size_t)(((gx_lo + nx + i) * ext_y"
        " + (gy_lo + j)) * ext_z + gz_lo),",
        "                    r_xp + (size_t)((i * ny + j) * nz),",
        f"                    (size_t)nz * sizeof({dtype})",
        "                );",
        "            }",
        "        }",
        "    }",
        "    if (gy_lo > 0) {",
        "        for (int64_t i = 0; i < nx; ++i) {",
        "            for (int64_t j = 0; j < gy_lo; ++j) {",
        "                memcpy(",
        "                    ext + (size_t)(((gx_lo + i) * ext_y + j)"
        " * ext_z + gz_lo),",
        "                    r_ym + (size_t)((i * gy_lo + j) * nz),",
        f"                    (size_t)nz * sizeof({dtype})",
        "                );",
        "            }",
        "        }",
        "    }",
        "    if (gy_hi > 0) {",
        "        for (int64_t i = 0; i < nx; ++i) {",
        "            for (int64_t j = 0; j < gy_hi; ++j) {",
        "                memcpy(",
        "                    ext + (size_t)(((gx_lo + i) * ext_y"
        " + (gy_lo + ny + j)) * ext_z + gz_lo),",
        "                    r_yp + (size_t)((i * gy_hi + j) * nz),",
        f"                    (size_t)nz * sizeof({dtype})",
        "                );",
        "            }",
        "        }",
        "    }",
        "    if (gz_lo > 0) {",
        "        for (int64_t i = 0; i < nx; ++i) {",
        "            for (int64_t j = 0; j < ny; ++j) {",
        "                memcpy(",
        "                    ext + (size_t)(((gx_lo + i) * ext_y"
        " + (gy_lo + j)) * ext_z),",
        "                    r_zm + (size_t)((i * ny + j) * gz_lo),",
        f"                    (size_t)gz_lo * sizeof({dtype})",
        "                );",
        "            }",
        "        }",
        "    }",
        "    if (gz_hi > 0) {",
        "        for (int64_t i = 0; i < nx; ++i) {",
        "            for (int64_t j = 0; j < ny; ++j) {",
        "                memcpy(",
        "                    ext + (size_t)(((gx_lo + i) * ext_y"
        " + (gy_lo + j)) * ext_z + (gz_lo + nz)),",
        "                    r_zp + (size_t)((i * ny + j) * gz_hi),",
        f"                    (size_t)gz_hi * sizeof({dtype})",
        "                );",
        "            }",
        "        }",
        "    }",
        "    kernel(ext, tmp, ext_x, ext_y, ext_z);",
        "    for (int64_t i = 0; i < nx; ++i) {",
        "        for (int64_t j = 0; j < ny; ++j) {",
        "            for (int64_t k = 0; k < nz; ++k) {",
        "                if (i < ix0 || i >= ix1 || j < iy0"
        " || j >= iy1 || k < iz0 || k >= iz1) {",
        "                    out_local[(i * ny + j) * nz + k] =",
        "                        tmp[((gx_lo + i) * ext_y"
        " + (gy_lo + j)) * ext_z + (gz_lo + k)];",
        "                }",
        "            }",
        "        }",
        "    }",
        red_block,
        "    free(r_zp); free(r_zm); free(s_zp); free(s_zm);",
        "    free(r_yp); free(r_ym); free(s_yp); free(s_ym);",
        "    free(r_xp); free(r_xm); free(s_xp); free(s_xm);",
        "    free(tmp); free(ext);",
        "    MPI_Comm_free(&cart_comm);",
        "    return MPI_SUCCESS;",
        "}",
    ]
    return "\n".join(header + body) + "\n"


# }}}
