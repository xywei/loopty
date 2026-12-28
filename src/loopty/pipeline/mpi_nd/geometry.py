"""N-D geometry, normalization helpers, and Cartesian process grid."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from loopty.pipeline.mpi import (
    IndexRange,
    _normalize_halo,
    _require_int,
)

if TYPE_CHECKING:
    pass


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

