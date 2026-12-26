"""Multi-node MPI domain decomposition, halo exchange, and overlap runtime.

Schedules multi-rank MPI domain decomposition, non-blocking ghost/halo
communication (both regular 1D/2D/3D Cartesian slabs and irregular CSR
Morton/tree collars), and collective reductions over unchanged Loopty
``@kernel`` / ``Schedule`` definitions — with ISL statically verifying
bijective rank ownership, safe interior/communication overlap, and
complete boundary ghost coverage.

Imports no ``loopy``, ``islpy``, ``pyopencl``, ``lanky``, ``mpi4py``,
``cuda``, ``cupy``, or ``numpy`` at module import time so ``import loopty``
and ``import loopty.pipeline.mpi`` remain strictly lazy.
"""

from __future__ import annotations

import abc
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeVar, overload

if TYPE_CHECKING:
    import numpy as np

__all__ = [
    "CSRHaloPlan",
    "CSRNeighborExchange",
    "CSRRankHalo",
    "DistributedMPISchedule",
    "DomainPartition",
    "GhostExchange",
    "IndexRange",
    "LoopbackFabric",
    "LoopbackMPIComm",
    "MPI4PyComm",
    "MPICommAdapter",
    "MPICommError",
    "MPIPartitionError",
    "MPIRequest",
    "MPIRunStats",
    "RankSubdomain",
    "RecvDescriptor",
    "SendDescriptor",
    "allreduce_mpi",
    "auto_comm",
    "compute_csr_halo_plan",
    "compute_halo_regions",
    "compute_rank_partition",
    "emit_mpi_halo_driver_c",
    "halo_exchange_csr",
    "is_mpi4py_available",
    "verify_csr_halo_plan",
    "verify_mpi_partition",
]

_T = TypeVar("_T")

_REDUCE_OPS = frozenset({"sum", "max", "min", "prod"})


def _require_int(value: Any, name: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _normalize_halo(halo: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(halo, tuple):
        if len(halo) != 2:
            raise ValueError(f"halo tuple must have length 2, got {len(halo)}")
        return (
            _require_int(halo[0], "halo[0]", minimum=0),
            _require_int(halo[1], "halo[1]", minimum=0),
        )
    h = _require_int(halo, "halo", minimum=0)
    return (h, h)


def _normalize_reduce_op(op: str) -> str:
    if not isinstance(op, str):
        raise TypeError(f"reduce op must be a string, got {type(op).__name__}")
    key = op.strip().lower()
    if key not in _REDUCE_OPS:
        raise ValueError(
            f"unsupported MPI reduction op {op!r}; expected one of "
            f"{sorted(_REDUCE_OPS)}"
        )
    return key


def _make_halo_tag(side: str, seq: int) -> int:
    """Deterministic unique MPI tag for ``(side, sequence_index)``."""
    side_id = 0 if side == "left" else 1
    return 1000 + side_id * 100_000 + seq


# {{{ Exceptions


class MPIPartitionError(ValueError):
    """Raised when MPI domain, interior/boundary, or halo verification fails."""


class MPICommError(RuntimeError):
    """Raised on MPI communicator, backend, or collective protocol errors."""


# }}}


# {{{ Core Domain, Halo, CSR, and Telemetry Data Structures


@dataclass(frozen=True)
class IndexRange:
    """Half-open 1D index interval ``[start, end)``."""

    start: int
    end: int

    def __post_init__(self) -> None:
        s = _require_int(self.start, "start", minimum=0)
        e = _require_int(self.end, "end", minimum=0)
        if s > e:
            raise ValueError(f"inverted IndexRange [{s}, {e})")
        object.__setattr__(self, "start", s)
        object.__setattr__(self, "end", e)

    @property
    def length(self) -> int:
        return self.end - self.start

    @property
    def is_empty(self) -> bool:
        return self.start == self.end

    @property
    def slice(self) -> slice:
        return slice(self.start, self.end)


@dataclass(frozen=True)
class SendDescriptor:
    """Contiguous slice of local owned data sent to ``dst_rank``."""

    dst_rank: int
    global_range: IndexRange
    local_range: IndexRange
    tag: int
    side: str

    def __post_init__(self) -> None:
        _require_int(self.dst_rank, "dst_rank", minimum=0)
        _require_int(self.tag, "tag", minimum=0)
        if self.global_range.length != self.local_range.length:
            raise ValueError(
                f"send range length mismatch: global={self.global_range.length} "
                f"vs local={self.local_range.length}"
            )


@dataclass(frozen=True)
class RecvDescriptor:
    """Contiguous ghost slice received from ``src_rank``."""

    src_rank: int
    global_range: IndexRange
    ghost_offset: int
    tag: int
    side: str

    def __post_init__(self) -> None:
        _require_int(self.src_rank, "src_rank", minimum=0)
        _require_int(self.ghost_offset, "ghost_offset", minimum=0)
        _require_int(self.tag, "tag", minimum=0)


@dataclass(frozen=True)
class GhostExchange:
    """Peer-level summary of regular ghost sends/recvs for inspection."""

    peer_rank: int
    send_ranges: tuple[IndexRange, ...]
    recv_ranges: tuple[IndexRange, ...]
    tags_send: tuple[int, ...]
    tags_recv: tuple[int, ...]


@dataclass(frozen=True)
class RankSubdomain:
    """Exact static domain decomposition and halo plan for one MPI rank."""

    rank: int
    comm_size: int
    owned: IndexRange
    interior: IndexRange
    boundary_ranges: tuple[IndexRange, ...]
    read_window: IndexRange
    left_ghost_len: int
    right_ghost_len: int
    sends: tuple[SendDescriptor, ...]
    recvs: tuple[RecvDescriptor, ...]

    @property
    def owned_len(self) -> int:
        return self.owned.length

    @property
    def interior_len(self) -> int:
        return self.interior.length

    @property
    def boundary_len(self) -> int:
        return sum(r.length for r in self.boundary_ranges)

    @property
    def extended_len(self) -> int:
        return self.left_ghost_len + self.owned.length + self.right_ghost_len

    @property
    def owned_offset(self) -> int:
        return self.left_ghost_len

    @property
    def has_interior(self) -> bool:
        return not self.interior.is_empty

    @property
    def has_boundary(self) -> bool:
        return any(not r.is_empty for r in self.boundary_ranges)

    @property
    def ghost_exchanges(self) -> tuple[GhostExchange, ...]:
        """Group sends and recvs by peer rank for inspection."""
        peers = sorted(
            {s.dst_rank for s in self.sends} | {r.src_rank for r in self.recvs}
        )
        out: list[GhostExchange] = []
        for peer in peers:
            p_sends = [s for s in self.sends if s.dst_rank == peer]
            p_recvs = [r for r in self.recvs if r.src_rank == peer]
            out.append(
                GhostExchange(
                    peer_rank=peer,
                    send_ranges=tuple(s.global_range for s in p_sends),
                    recv_ranges=tuple(r.global_range for r in p_recvs),
                    tags_send=tuple(s.tag for s in p_sends),
                    tags_recv=tuple(r.tag for r in p_recvs),
                )
            )
        return tuple(out)


@dataclass(frozen=True)
class DomainPartition(Sequence[RankSubdomain]):
    """Verified multi-rank domain & halo partition paired with its ISL ``fact``."""

    total_size: int
    comm_size: int
    axis: int
    halo: tuple[int, int]
    periodic: bool
    subdomains: tuple[RankSubdomain, ...]
    fact: Any

    @overload
    def __getitem__(self, index: int) -> RankSubdomain: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[RankSubdomain, ...]: ...

    def __getitem__(
        self, index: int | slice
    ) -> RankSubdomain | tuple[RankSubdomain, ...]:
        return self.subdomains[index]

    def __len__(self) -> int:
        return len(self.subdomains)

    @property
    def verifier(self) -> str:
        prov = getattr(self.fact, "provenance", {})
        return str(prov.get("verifier", getattr(self.fact, "decided_by", "unknown")))

    def for_rank(self, rank: int) -> RankSubdomain:
        r = _require_int(rank, "rank", minimum=0)
        if r >= self.comm_size:
            raise IndexError(f"rank {r} out of range [0, {self.comm_size})")
        return self.subdomains[r]

    def owner_of(self, global_index: int) -> int:
        idx = _require_int(global_index, "global_index", minimum=0)
        if idx >= self.total_size:
            raise IndexError(
                f"global_index {idx} out of domain [0, {self.total_size})"
            )
        for sub in self.subdomains:
            if sub.owned.start <= idx < sub.owned.end:
                return sub.rank
        raise MPIPartitionError(
            f"global_index {idx} is not owned by any rank in [0, {self.comm_size})"
        )

    def owned_ranges(self) -> tuple[tuple[int, int], ...]:
        return tuple((s.owned.start, s.owned.end) for s in self.subdomains)


@dataclass(frozen=True)
class CSRNeighborExchange:
    """Irregular CSR neighbor send/recv index mapping for one peer rank."""

    peer_rank: int
    send_global_indices: tuple[int, ...] = ()
    send_local_indices: tuple[int, ...] = ()
    recv_global_indices: tuple[int, ...] = ()
    recv_ghost_slots: tuple[int, ...] = ()
    tag: int = 0


@dataclass(frozen=True)
class CSRRankHalo:
    """Exact irregular CSR halo & interior/boundary row split for one rank."""

    rank: int
    comm_size: int
    owned: IndexRange
    interior_rows: tuple[int, ...]
    boundary_rows: tuple[int, ...]
    ghost_global_indices: tuple[int, ...]
    ghost_slot_map: Mapping[int, int]
    sends: tuple[CSRNeighborExchange, ...]
    recvs: tuple[CSRNeighborExchange, ...]
    # Compact local CSR partitions for overlapped execution:
    # Column indices are remapped into [0, owned_len + len(ghost_global_indices)).
    interior_row_ptr: tuple[int, ...]
    interior_col_idx: tuple[int, ...]
    interior_edge_indices: tuple[int, ...]
    boundary_row_ptr: tuple[int, ...]
    boundary_col_idx: tuple[int, ...]
    boundary_edge_indices: tuple[int, ...]

    @property
    def owned_len(self) -> int:
        return self.owned.length

    @property
    def n_ghosts(self) -> int:
        return len(self.ghost_global_indices)

    @property
    def extended_len(self) -> int:
        return self.owned.length + len(self.ghost_global_indices)


@dataclass(frozen=True)
class CSRHaloPlan:
    """Verified multi-rank irregular CSR halo plan (e.g. FMM List-1/List-2 collars)."""

    partition: DomainPartition
    ranks: tuple[CSRRankHalo, ...]
    fact: Any

    def for_rank(self, rank: int) -> CSRRankHalo:
        r = _require_int(rank, "rank", minimum=0)
        if r >= len(self.ranks):
            raise IndexError(f"rank {r} out of range [0, {len(self.ranks)})")
        return self.ranks[r]

    @property
    def verifier(self) -> str:
        prov = getattr(self.fact, "provenance", {})
        return str(prov.get("verifier", getattr(self.fact, "decided_by", "unknown")))


@dataclass(frozen=True)
class MPIRunStats:
    """Latency-hiding telemetry collected from one distributed rank execution."""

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
    comm_size: int = 1
    interior_elements: int = 0
    boundary_elements: int = 0
    ghost_elements: int = 0
    partition_fact: Any = None


def _compute_overlap_ratio(
    t_interior_comp: float, t_wait: float, bytes_sent: int, bytes_recv: int
) -> float:
    """Fraction of communication flight window hidden behind interior compute."""
    if bytes_sent + bytes_recv <= 0:
        return 0.0
    denom = t_interior_comp + t_wait
    if denom <= 0.0:
        return 0.0
    return min(1.0, max(0.0, t_interior_comp / denom))


# }}}


# {{{ Static Domain & Halo Partitioner + ISL Verification


def compute_rank_partition(
    total_size: int,
    comm_size: int,
    *,
    rank_splits: Sequence[tuple[int, int]] | Sequence[int] | None = None,
) -> tuple[IndexRange, ...]:
    """Partition ``[0, total_size)`` across ``comm_size`` ranks.

    Supports balanced block partitioning (default) or custom ``rank_splits``
    passed either as ``comm_size`` ``(start, end)`` pairs or ``comm_size + 1``
    monotone split boundaries (such as Morton load-balanced chunk offsets).
    """
    n = _require_int(total_size, "total_size", minimum=0)
    p = _require_int(comm_size, "comm_size", minimum=1)

    if rank_splits is None:
        base, rem = divmod(n, p)
        ranges: list[IndexRange] = []
        cursor = 0
        for r in range(p):
            width = base + (1 if r < rem else 0)
            ranges.append(IndexRange(cursor, cursor + width))
            cursor += width
        return tuple(ranges)

    if len(rank_splits) == p and all(
        isinstance(item, tuple | list) for item in rank_splits
    ):
        pair_ranges: list[IndexRange] = []
        for r, item in enumerate(rank_splits):
            assert isinstance(item, tuple | list)
            if len(item) != 2:
                raise TypeError(
                    f"rank_splits[{r}] must be a (start, end) pair, got {item!r}"
                )
            pair_ranges.append(
                IndexRange(
                    _require_int(item[0], f"rank_splits[{r}][0]", minimum=0),
                    _require_int(item[1], f"rank_splits[{r}][1]", minimum=0),
                )
            )
        return tuple(pair_ranges)

    if len(rank_splits) == p + 1 and all(
        not isinstance(item, tuple | list) for item in rank_splits
    ):
        pts = [
            _require_int(pt, f"rank_splits[{i}]", minimum=0)
            for i, pt in enumerate(rank_splits)
        ]
        return tuple(IndexRange(pts[r], pts[r + 1]) for r in range(p))

    raise ValueError(
        f"rank_splits must have length comm_size ({p}) of (start, end) pairs "
        f"or length comm_size + 1 ({p + 1}) of boundary indices, "
        f"got length {len(rank_splits)}"
    )


def _find_owner_runs(
    indices: Sequence[int],
    owned_ranges: tuple[IndexRange, ...],
) -> list[tuple[int, int, int, int]]:
    """Group ``indices`` into contiguous ``(owner_rank, g_start, g_end, offset)`` runs.

    ``offset`` is the starting slot index inside ``indices``.
    """
    if not indices:
        return []

    def _owner(idx: int) -> int:
        for r, rng in enumerate(owned_ranges):
            if rng.start <= idx < rng.end:
                return r
        raise MPIPartitionError(f"ghost index {idx} has no owning rank")

    runs: list[tuple[int, int, int, int]] = []
    cur_owner = _owner(indices[0])
    cur_start = indices[0]
    cur_end = indices[0] + 1
    cur_offset = 0

    for pos in range(1, len(indices)):
        idx = indices[pos]
        own = _owner(idx)
        if own == cur_owner and idx == cur_end:
            cur_end = idx + 1
        else:
            runs.append((cur_owner, cur_start, cur_end, cur_offset))
            cur_owner = own
            cur_start = idx
            cur_end = idx + 1
            cur_offset = pos

    runs.append((cur_owner, cur_start, cur_end, cur_offset))
    return runs


def _find_owner_runs_contiguous(
    start: int,
    end: int,
    owned_ranges: tuple[IndexRange, ...],
) -> list[tuple[int, int, int, int]]:
    """O(comm_size) variant of :func:`_find_owner_runs` for ``[start, end)``."""
    if start >= end:
        return []
    runs: list[tuple[int, int, int, int]] = []
    cursor = start
    offset = 0
    # Scan ordered ranks; supports arbitrary (even permuted) owned_ranges.
    ordered = sorted(
        ((r, rng) for r, rng in enumerate(owned_ranges) if not rng.is_empty),
        key=lambda item: item[1].start,
    )
    for r, rng in ordered:
        if rng.end <= cursor:
            continue
        if rng.start >= end:
            break
        seg_lo = max(cursor, rng.start)
        seg_hi = min(end, rng.end)
        if seg_lo > cursor:
            raise MPIPartitionError(
                f"uncovered ghost index {cursor} in range [{start}, {end})"
            )
        runs.append((r, seg_lo, seg_hi, offset))
        offset += seg_hi - seg_lo
        cursor = seg_hi
        if cursor >= end:
            break
    if cursor < end:
        raise MPIPartitionError(
            f"uncovered ghost index {cursor} in range [{start}, {end})"
        )
    return runs


def compute_halo_regions(
    total_size: int,
    comm_size: int,
    *,
    halo: int | tuple[int, int] = (0, 0),
    axis: int = 0,
    periodic: bool = False,
    rank_splits: Sequence[tuple[int, int]] | Sequence[int] | None = None,
    owner: str = "mpi_partition",
    use_isl: bool = True,
) -> DomainPartition:
    """Compute and ISL-verify exact owned, interior, boundary, and ghost regions.

    Handles arbitrary ``comm_size`` (including non-divisible ``total_size``,
    tiny sub-halo ranks where ``owned_len < halo``, empty trailing ranks when
    ``comm_size > total_size``, and both clamped/non-periodic and periodic
    domains).
    """
    n = _require_int(total_size, "total_size", minimum=0)
    p = _require_int(comm_size, "comm_size", minimum=1)
    ax = _require_int(axis, "axis", minimum=0)
    h_lo, h_hi = _normalize_halo(halo)
    is_periodic = bool(periodic)

    owned_ranges = compute_rank_partition(n, p, rank_splits=rank_splits)

    # First verify the owned partition itself before resolving ghost owners so
    # malformed custom rank_splits raise a clean MPIPartitionError witness.
    _verify_owned_partition_only(owned_ranges, n, use_isl=use_isl)

    sends_per_rank: list[list[SendDescriptor]] = [[] for _ in range(p)]
    recvs_per_rank: list[list[RecvDescriptor]] = [[] for _ in range(p)]
    left_lens = [0] * p
    right_lens = [0] * p
    interiors: list[IndexRange] = []
    boundaries: list[tuple[IndexRange, ...]] = []
    read_windows: list[IndexRange] = []

    for r in range(p):
        rng = owned_ranges[r]
        lo, hi = rng.start, rng.end
        width = rng.length

        if width == 0 or n == 0:
            interiors.append(IndexRange(lo, lo))
            boundaries.append(())
            read_windows.append(IndexRange(lo, lo))
            continue

        # Determine needed left/right ghost runs.
        if p == 1:
            # Single rank owns [0, n); even periodic wraps locally (zero MPI).
            left_runs: list[tuple[int, int, int, int]] = []
            right_runs: list[tuple[int, int, int, int]] = []
            l_ghost = 0
            r_ghost = 0
            read_windows.append(IndexRange(0, n))
        elif not is_periodic:
            r_lo = max(0, lo - h_lo)
            r_hi = min(n, hi + h_hi)
            l_ghost = lo - r_lo
            r_ghost = r_hi - hi
            left_runs = _find_owner_runs_contiguous(r_lo, lo, owned_ranges)
            right_runs = _find_owner_runs_contiguous(hi, r_hi, owned_ranges)
            read_windows.append(IndexRange(r_lo, r_hi))
        else:
            # Periodic with p > 1: wrap indices mod n; support even h > n cleanly.
            l_ghost = h_lo
            r_ghost = h_hi
            if h_lo > 0:
                if lo >= h_lo:
                    left_runs = _find_owner_runs_contiguous(lo - h_lo, lo, owned_ranges)
                else:
                    left_indices = [(lo - h_lo + k) % n for k in range(h_lo)]
                    left_runs = _find_owner_runs(left_indices, owned_ranges)
            else:
                left_runs = []
            if h_hi > 0:
                if hi + h_hi <= n:
                    right_runs = _find_owner_runs_contiguous(
                        hi, hi + h_hi, owned_ranges
                    )
                else:
                    right_indices = [(hi + k) % n for k in range(h_hi)]
                    right_runs = _find_owner_runs(right_indices, owned_ranges)
            else:
                right_runs = []
            read_windows.append(IndexRange(max(0, lo - h_lo), min(n, hi + h_hi)))

        left_lens[r] = l_ghost
        right_lens[r] = r_ghost

        for seq, (src_r, g_lo, g_hi, g_off) in enumerate(left_runs):
            tag = _make_halo_tag("left", seq)
            g_rng = IndexRange(g_lo, g_hi)
            src_owned = owned_ranges[src_r]
            loc_rng = IndexRange(g_lo - src_owned.start, g_hi - src_owned.start)
            recvs_per_rank[r].append(
                RecvDescriptor(
                    src_rank=src_r,
                    global_range=g_rng,
                    ghost_offset=g_off,
                    tag=tag,
                    side="left",
                )
            )
            sends_per_rank[src_r].append(
                SendDescriptor(
                    dst_rank=r,
                    global_range=g_rng,
                    local_range=loc_rng,
                    tag=tag,
                    side="left",
                )
            )

        for seq, (src_r, g_lo, g_hi, g_off) in enumerate(right_runs):
            tag = _make_halo_tag("right", seq)
            g_rng = IndexRange(g_lo, g_hi)
            src_owned = owned_ranges[src_r]
            loc_rng = IndexRange(g_lo - src_owned.start, g_hi - src_owned.start)
            recvs_per_rank[r].append(
                RecvDescriptor(
                    src_rank=src_r,
                    global_range=g_rng,
                    ghost_offset=g_off,
                    tag=tag,
                    side="right",
                )
            )
            sends_per_rank[src_r].append(
                SendDescriptor(
                    dst_rank=r,
                    global_range=g_rng,
                    local_range=loc_rng,
                    tag=tag,
                    side="right",
                )
            )

        # Interior: strictly those owned points whose stencil reads never leave owned.
        # On rank 0 (non-periodic) l_ghost == 0, so [0, hi - r_ghost) is purely local;
        # symmetrically on rank p-1 (non-periodic) r_ghost == 0.
        need_left_margin = h_lo if l_ghost > 0 else 0
        need_right_margin = h_hi if r_ghost > 0 else 0
        int_lo = lo + need_left_margin
        int_hi = hi - need_right_margin

        if int_lo < int_hi:
            interiors.append(IndexRange(int_lo, int_hi))
            bnds: list[IndexRange] = []
            if lo < int_lo:
                bnds.append(IndexRange(lo, int_lo))
            if int_hi < hi:
                bnds.append(IndexRange(int_hi, hi))
            boundaries.append(tuple(bnds))
        else:
            interiors.append(IndexRange(lo, lo))
            boundaries.append((IndexRange(lo, hi),))

    subdomains = tuple(
        RankSubdomain(
            rank=r,
            comm_size=p,
            owned=owned_ranges[r],
            interior=interiors[r],
            boundary_ranges=boundaries[r],
            read_window=read_windows[r],
            left_ghost_len=left_lens[r],
            right_ghost_len=right_lens[r],
            sends=tuple(sends_per_rank[r]),
            recvs=tuple(recvs_per_rank[r]),
        )
        for r in range(p)
    )

    fact = verify_mpi_partition(
        subdomains,
        total_size=n,
        halo=(h_lo, h_hi),
        periodic=is_periodic,
        owner=owner,
        use_isl=use_isl,
    )
    return DomainPartition(
        total_size=n,
        comm_size=p,
        axis=ax,
        halo=(h_lo, h_hi),
        periodic=is_periodic,
        subdomains=subdomains,
        fact=fact,
    )


def _isl_sample_int(isl_set: Any) -> int:
    import islpy as isl

    pt = isl_set.sample_point()
    return int(pt.get_coordinate_val(isl.dim_type.set, 0).to_python())


def _verify_owned_partition_only(
    owned_ranges: tuple[IndexRange, ...],
    total_size: int,
    *,
    use_isl: bool = True,
) -> None:
    """Verify bijective owned coverage of ``[0, total_size)``."""
    if total_size == 0:
        for r, rng in enumerate(owned_ranges):
            if not rng.is_empty or rng.start != 0:
                raise MPIPartitionError(
                    f"rank {r}: non-empty range [{rng.start}, {rng.end}) for "
                    "empty domain [0, 0)"
                )
        return

    can_isl = False
    if use_isl:
        try:
            import islpy as isl
        except ImportError:
            can_isl = False
        else:
            can_isl = True

    if can_isl:
        domain = isl.Set(f"{{ [x] : 0 <= x < {total_size} }}")
        covered = isl.Set.empty(domain.space)
        for r, rng in enumerate(owned_ranges):
            if rng.is_empty:
                if rng.start > total_size:
                    raise MPIPartitionError(
                        f"rank {r}: empty range [{rng.start}, {rng.end}) out of "
                        f"domain [0, {total_size})"
                    )
                continue
            r_set = isl.Set(f"{{ [x] : {rng.start} <= x < {rng.end} }}")
            if not r_set.is_subset(domain):
                extra = r_set.subtract(domain)
                witness = _isl_sample_int(extra)
                raise MPIPartitionError(
                    f"rank {r}: owned range [{rng.start}, {rng.end}) exceeds "
                    f"domain [0, {total_size}) at witness index {witness}"
                )
            overlap = covered.intersect(r_set)
            if not overlap.is_empty():
                witness = _isl_sample_int(overlap)
                raise MPIPartitionError(
                    f"rank {r}: overlapping owned ranges at witness index {witness}"
                )
            covered = covered.union(r_set).coalesce()
        if not covered.is_equal(domain):
            missing = domain.subtract(covered)
            witness = _isl_sample_int(missing)
            raise MPIPartitionError(
                f"rank owned ranges do not cover [0, {total_size}): "
                f"uncovered witness index {witness}"
            )
        return

    # Exact interval fallback
    non_empty = sorted(
        ((r, rng) for r, rng in enumerate(owned_ranges) if not rng.is_empty),
        key=lambda item: (item[1].start, item[1].end, item[0]),
    )
    cursor = 0
    for r, rng in non_empty:
        if rng.start < 0 or rng.end > total_size:
            raise MPIPartitionError(
                f"rank {r}: owned range [{rng.start}, {rng.end}) exceeds "
                f"domain [0, {total_size})"
            )
        if rng.start < cursor:
            raise MPIPartitionError(
                f"rank {r}: overlapping owned ranges at witness index {rng.start}"
            )
        if rng.start > cursor:
            raise MPIPartitionError(
                f"rank owned ranges do not cover [0, {total_size}): "
                f"uncovered witness index {cursor}"
            )
        cursor = rng.end
    if cursor != total_size:
        raise MPIPartitionError(
            f"rank owned ranges do not cover [0, {total_size}): "
            f"uncovered witness index {cursor}"
        )


def _verify_mpi_partition_isl(
    subdomains: tuple[RankSubdomain, ...],
    total_size: int,
    halo: tuple[int, int],
    periodic: bool,
) -> None:
    import islpy as isl

    h_lo, h_hi = halo
    p = len(subdomains)
    _verify_owned_partition_only(
        tuple(s.owned for s in subdomains), total_size, use_isl=True
    )
    if total_size == 0:
        return

    domain = isl.Set(f"{{ [x] : 0 <= x < {total_size} }}")
    owned_sets = [
        (
            isl.Set.empty(domain.space)
            if s.owned.is_empty
            else isl.Set(f"{{ [x] : {s.owned.start} <= x < {s.owned.end} }}")
        )
        for s in subdomains
    ]

    # Exact stencil read relation: i -> j read by output index i.
    if not periodic or p == 1:
        read_rel = isl.Map(
            f"{{ [i] -> [j] : 0 <= i < {total_size} and 0 <= j < {total_size} "
            f"and i - {h_lo} <= j <= i + {h_hi} }}"
        )
    else:
        # Handle arbitrary halo widths (including h >= total_size) via wrapped shifts.
        shift_terms: list[str] = [f"(i - {h_lo} <= j <= i + {h_hi})"]
        max_wraps = (max(h_lo, h_hi) // max(1, total_size)) + 1
        for k in range(1, max_wraps + 1):
            shift = k * total_size
            shift_terms.append(
                f"(i - {h_lo} + {shift} <= j <= i + {h_hi} + {shift})"
            )
            shift_terms.append(
                f"(i - {h_lo} - {shift} <= j <= i + {h_hi} - {shift})"
            )
        cond = " or ".join(shift_terms)
        read_rel = isl.Map(
            f"{{ [i] -> [j] : 0 <= i < {total_size} and 0 <= j < {total_size} "
            f"and ({cond}) }}"
        )

    # Check send/recv symmetry table across all ranks.
    send_table: dict[tuple[int, int, int], tuple[int, int]] = {}
    for s in subdomains:
        for desc in s.sends:
            key = (s.rank, desc.dst_rank, desc.tag)
            if key in send_table:
                raise MPIPartitionError(
                    f"duplicate send descriptor key (src={s.rank}, "
                    f"dst={desc.dst_rank}, tag={desc.tag})"
                )
            send_set = isl.Set(
                f"{{ [x] : {desc.global_range.start} <= x < {desc.global_range.end} }}"
            )
            if not send_set.is_subset(owned_sets[s.rank]):
                witness = _isl_sample_int(send_set.subtract(owned_sets[s.rank]))
                raise MPIPartitionError(
                    f"rank {s.rank}: send to rank {desc.dst_rank} reads non-owned "
                    f"index witness {witness}"
                )
            send_table[key] = (desc.global_range.start, desc.global_range.end)

    matched_sends: set[tuple[int, int, int]] = set()

    for s in subdomains:
        r = s.rank
        owned_r = owned_sets[r]

        # 2. Interior & boundary disjoint exact cover of owned_r
        int_r = (
            isl.Set.empty(domain.space)
            if s.interior.is_empty
            else isl.Set(f"{{ [x] : {s.interior.start} <= x < {s.interior.end} }}")
        )
        bnd_r = isl.Set.empty(domain.space)
        for b in s.boundary_ranges:
            if b.is_empty:
                continue
            b_set = isl.Set(f"{{ [x] : {b.start} <= x < {b.end} }}")
            if not bnd_r.intersect(b_set).is_empty():
                witness = _isl_sample_int(bnd_r.intersect(b_set))
                raise MPIPartitionError(
                    f"rank {r}: overlapping boundary ranges at witness {witness}"
                )
            bnd_r = bnd_r.union(b_set).coalesce()

        int_bnd_overlap = int_r.intersect(bnd_r)
        if not int_bnd_overlap.is_empty():
            witness = _isl_sample_int(int_bnd_overlap)
            raise MPIPartitionError(
                f"rank {r}: interior and boundary overlap at witness {witness}"
            )
        if not int_r.union(bnd_r).coalesce().is_equal(owned_r):
            diff = owned_r.subtract(int_r.union(bnd_r)).union(
                int_r.union(bnd_r).subtract(owned_r)
            )
            witness = _isl_sample_int(diff)
            raise MPIPartitionError(
                f"rank {r}: interior U boundary != owned at witness {witness}"
            )

        # 3. Interior overlap safety: reads(interior_r) subset of owned_r
        if not int_r.is_empty():
            int_reads = int_r.apply(read_rel)
            remote_dep = int_reads.subtract(owned_r)
            if not remote_dep.is_empty():
                witness = _isl_sample_int(remote_dep)
                raise MPIPartitionError(
                    f"rank {r}: interior element depends on remote ghost index "
                    f"witness {witness} (unsafe to overlap with Isend/Irecv)"
                )

        # 4. Received ghosts subset of peer owned & matching sends
        ghost_r = isl.Set.empty(domain.space)
        for rec in s.recvs:
            if rec.src_rank < 0 or rec.src_rank >= p:
                raise MPIPartitionError(
                    f"rank {r}: recv from invalid peer rank {rec.src_rank}"
                )
            rec_set = isl.Set(
                f"{{ [x] : {rec.global_range.start} <= x < {rec.global_range.end} }}"
            )
            if not rec_set.is_subset(owned_sets[rec.src_rank]):
                witness = _isl_sample_int(rec_set.subtract(owned_sets[rec.src_rank]))
                raise MPIPartitionError(
                    f"rank {r}: recv ghost index {witness} is not owned by "
                    f"src_rank {rec.src_rank}"
                )
            key = (rec.src_rank, r, rec.tag)
            expected_range = send_table.get(key)
            if expected_range != (rec.global_range.start, rec.global_range.end):
                raise MPIPartitionError(
                    f"rank {r}: unmatched recv from rank {rec.src_rank} "
                    f"(tag={rec.tag}, range={rec.global_range}, "
                    f"matching send={expected_range})"
                )
            matched_sends.add(key)
            ghost_r = ghost_r.union(rec_set).coalesce()

        # 5. Boundary read completeness: reads(boundary_r) subset of (owned_r U ghost_r)
        if not bnd_r.is_empty():
            available_r = owned_r.union(ghost_r).coalesce()
            bnd_reads = bnd_r.apply(read_rel)
            missing_ghost = bnd_reads.subtract(available_r)
            if not missing_ghost.is_empty():
                witness = _isl_sample_int(missing_ghost)
                raise MPIPartitionError(
                    f"rank {r}: boundary read requires unreceived ghost index "
                    f"witness {witness}"
                )

    unmatched = set(send_table) - matched_sends
    if unmatched:
        src_r, dst_r, tag = sorted(unmatched)[0]
        raise MPIPartitionError(
            f"unmatched send from rank {src_r} to rank {dst_r} (tag={tag})"
        )


def _verify_mpi_partition_interval(
    subdomains: tuple[RankSubdomain, ...],
    total_size: int,
    halo: tuple[int, int],
    periodic: bool,
) -> None:
    h_lo, h_hi = halo
    p = len(subdomains)
    _verify_owned_partition_only(
        tuple(s.owned for s in subdomains), total_size, use_isl=False
    )
    if total_size == 0:
        return

    send_table: dict[tuple[int, int, int], tuple[int, int]] = {}
    for s in subdomains:
        for desc in s.sends:
            key = (s.rank, desc.dst_rank, desc.tag)
            if (
                desc.global_range.start < s.owned.start
                or desc.global_range.end > s.owned.end
            ):
                raise MPIPartitionError(
                    f"rank {s.rank}: send to rank {desc.dst_rank} outside owned"
                )
            send_table[key] = (desc.global_range.start, desc.global_range.end)

    matched_sends: set[tuple[int, int, int]] = set()
    for s in subdomains:
        r = s.rank
        lo, hi = s.owned.start, s.owned.end
        pieces = ([s.interior] if not s.interior.is_empty else []) + [
            b for b in s.boundary_ranges if not b.is_empty
        ]
        pieces.sort(key=lambda rng: (rng.start, rng.end))
        cursor = lo
        for piece in pieces:
            if piece.start != cursor:
                raise MPIPartitionError(
                    f"rank {r}: interior U boundary != owned at witness {cursor}"
                )
            cursor = piece.end
        if cursor != hi:
            raise MPIPartitionError(
                f"rank {r}: interior U boundary != owned at witness {cursor}"
            )

        if not s.interior.is_empty:
            ilo, ihi = s.interior.start, s.interior.end
            if not periodic or p == 1:
                min_read = max(0, ilo - h_lo)
                max_read = min(total_size - 1, ihi - 1 + h_hi)
                if min_read < lo:
                    raise MPIPartitionError(
                        f"rank {r}: interior depends on remote ghost {min_read}"
                    )
                if max_read >= hi:
                    raise MPIPartitionError(
                        f"rank {r}: interior depends on remote ghost {max_read}"
                    )
            else:
                if ilo - h_lo < lo or ihi - 1 + h_hi >= hi:
                    raise MPIPartitionError(
                        f"rank {r}: periodic interior depends on remote ghost"
                    )

        avail_intervals: list[tuple[int, int]] = []
        if not s.owned.is_empty:
            avail_intervals.append((lo, hi))
        for rec in s.recvs:
            key = (rec.src_rank, r, rec.tag)
            if send_table.get(key) != (rec.global_range.start, rec.global_range.end):
                raise MPIPartitionError(
                    f"rank {r}: unmatched recv from rank {rec.src_rank} (tag={rec.tag})"
                )
            matched_sends.add(key)
            avail_intervals.append((rec.global_range.start, rec.global_range.end))

        # Merge available intervals and verify boundary read coverage.
        avail_intervals.sort()
        merged: list[list[int]] = []
        for a, b in avail_intervals:
            if not merged or a > merged[-1][1]:
                merged.append([a, b])
            else:
                merged[-1][1] = max(merged[-1][1], b)

        def _contains_interval(a: int, b: int) -> bool:
            for m0, m1 in merged:
                if m0 <= a and b <= m1:
                    return True
            return False

        for bnd in s.boundary_ranges:
            if bnd.is_empty:
                continue
            if not periodic or p == 1:
                req_lo = max(0, bnd.start - h_lo)
                req_hi = min(total_size, bnd.end + h_hi)
                if not _contains_interval(req_lo, req_hi):
                    raise MPIPartitionError(
                        f"rank {r}: boundary read [{req_lo}, {req_hi}) not covered "
                        "by owned U ghosts"
                    )
            else:
                # Check wrapped needed segments
                raw_lo = bnd.start - h_lo
                raw_hi = bnd.end + h_hi
                if raw_hi - raw_lo >= total_size:
                    if not _contains_interval(0, total_size):
                        raise MPIPartitionError(
                            f"rank {r}: periodic boundary read missing full wrap"
                        )
                else:
                    if raw_lo < 0:
                        if not (
                            _contains_interval(raw_lo + total_size, total_size)
                            and _contains_interval(0, min(total_size, raw_hi))
                        ):
                            raise MPIPartitionError(
                                f"rank {r}: periodic left wrap missing ghost"
                            )
                    if raw_hi > total_size:
                        if not (
                            _contains_interval(max(0, raw_lo), total_size)
                            and _contains_interval(0, raw_hi - total_size)
                        ):
                            raise MPIPartitionError(
                                f"rank {r}: periodic right wrap missing ghost"
                            )
                    if raw_lo >= 0 and raw_hi <= total_size:
                        if not _contains_interval(raw_lo, raw_hi):
                            raise MPIPartitionError(
                                f"rank {r}: periodic boundary read [{raw_lo}, {raw_hi})"
                                " missing ghost"
                            )

    if set(send_table) - matched_sends:
        raise MPIPartitionError("unmatched send descriptor in MPI partition")


@dataclass(frozen=True)
class _LocalPartitionFact:
    """Minimal fallback ledger record used only when ``lanky`` is absent."""

    id: str
    kind: str
    statement: str
    term: Any
    status: str
    decided_by: str
    provenance: dict[str, Any]
    owner: str


def _make_ledger_fact(
    *,
    kind: str,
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
        return _LocalPartitionFact(
            id=f"{kind}:{owner}:{detail}",
            kind=kind,
            statement=statement,
            term=None,
            status="DECIDED" if status is None else str(status),
            decided_by=decided_by,
            provenance=provenance,
            owner=owner,
        )
    return as_decided(
        Fact(
            id=fact_id(kind, owner, detail=detail),
            kind=kind,
            statement=statement,
            term=None,
            status=Status.DECIDED if status is None else status,
            decided_by=decided_by,
            provenance=provenance,
            owner=owner,
            rests_on=rests_on,
        )
    )


def verify_mpi_partition(
    partition: DomainPartition | Sequence[RankSubdomain],
    total_size: int | None = None,
    *,
    axis: int | None = None,
    halo: int | tuple[int, int] | None = None,
    periodic: bool | None = None,
    owner: str = "mpi_partition",
    use_isl: bool = True,
    schedule: Any = None,
    distributed_inputs: Sequence[str] | None = None,
    halo_inputs: Sequence[str] | None = None,
    distributed_outputs: Sequence[str] | None = None,
    halo_offset_arg: str | None = None,
    reduce_op: str | None = None,
) -> Any:
    """Statically verify MPI rank partition, overlap safety, and ghost completeness.

    Checks with ISL (or exact interval arithmetic when ``use_isl=False``) that:
      1. Rank owned ranges bijectively partition ``[0, total_size)``.
      2. Each rank's ``interior`` and ``boundary_ranges`` bijectively partition
         ``owned``.
      3. Every interior element reads strictly from local ``owned`` inputs
         (proving safe concurrent overlap with non-blocking ``Isend``/``Irecv``).
      4. Every boundary element reads strictly within ``owned U received_ghosts``.
      5. All ghost sends/recvs respect peer ownership and match 1-to-1 by tag.
      6. If ``schedule`` is supplied, also runs ``decided_facts(term)`` (0
         ``Status.REFUTED``) AND verifies kernel reads and loop-carried
         dependences along the divided axis via
         :func:`loopty.verify.mpi_halo.check_mpi_halo_soundness`.

    Returns a :class:`~loopty.verify.decided.DecidedFact` (subclass of
    ``lanky.ledger.Fact``) with ``status == Status.DECIDED`` when all kernel
    subscripts along the divided axis are proved within the declared halo (or
    when no ``schedule`` is supplied), or ``status == Status.ASSUMED``
    (``outcome == Outcome.UNDECIDED``, ``cause == Cause.NOT_AFFINE``) when a
    kernel read subscript along the divided axis is non-affine.
    """
    if isinstance(partition, DomainPartition):
        subdomains = partition.subdomains
        n = partition.total_size if total_size is None else total_size
        eff_axis = (
            partition.axis if axis is None else _require_int(axis, "axis", minimum=0)
        )
        h_tuple = partition.halo if halo is None else _normalize_halo(halo)
        is_periodic = partition.periodic if periodic is None else bool(periodic)
    else:
        subdomains = tuple(partition)
        if total_size is None:
            raise ValueError(
                "total_size is required when verifying raw RankSubdomain sequences"
            )
        n = _require_int(total_size, "total_size", minimum=0)
        eff_axis = 0 if axis is None else _require_int(axis, "axis", minimum=0)
        h_tuple = (0, 0) if halo is None else _normalize_halo(halo)
        is_periodic = False if periodic is None else bool(periodic)

    used_isl = False
    if use_isl:
        try:
            import islpy  # noqa: F401
        except ImportError:
            used_isl = False
        else:
            used_isl = True

    (_verify_mpi_partition_isl if used_isl else _verify_mpi_partition_interval)(
        subdomains, n, h_tuple, is_periodic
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

        halo_res = check_mpi_halo_soundness(
            schedule,
            axes=(eff_axis,),
            halos=(h_tuple,),
            periodics=(is_periodic,),
            owner=owner,
            distributed_inputs=distributed_inputs,
            halo_inputs=halo_inputs,
            distributed_outputs=distributed_outputs,
            halo_offset_arg=halo_offset_arg,
            reduce_op=reduce_op,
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
                        "required_halo": halo_res.required_halos[0],
                        "carried_dependence": False,
                    }
                )

    verifier = "isl" if used_isl else "interval_arithmetic"
    is_assumed = halo_res is not None and halo_res.is_undecided
    stmt_text = (
        f"{owner}: {len(subdomains)} MPI rank(s) bijectively partition "
        f"[0, {n}) with halo {h_tuple} along axis {eff_axis} assumed sufficient "
        "(non-affine kernel subscript)"
        if is_assumed
        else (
            f"{owner}: {len(subdomains)} MPI rank(s) bijectively partition "
            f"[0, {n}) with safe interior/comm overlap and complete ghost coverage"
        )
    )
    return _make_ledger_fact(
        kind="mpi-domain-partition",
        owner=owner,
        detail=f"N={n}:P={len(subdomains)}:halo={h_tuple}:per={int(is_periodic)}",
        statement=stmt_text,
        decided_by="" if is_assumed else verifier,
        status=fact_status,
        rests_on=fact_rests_on,
        provenance={
            "total_size": n,
            "comm_size": len(subdomains),
            "axis": eff_axis,
            "halo": h_tuple,
            "periodic": is_periodic,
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


# }}}


# {{{ Irregular CSR Halo Partitioning (FMM List-1 / List-2 Morton Collars)


def compute_csr_halo_plan(
    total_size: int,
    comm_size: int,
    row_ptr: Sequence[int] | Any,
    col_idx: Sequence[int] | Any,
    *,
    rank_splits: Sequence[tuple[int, int]] | Sequence[int] | None = None,
    owner: str = "mpi_csr_halo",
    use_isl: bool = True,
) -> CSRHaloPlan:
    """Build & ISL-verify an irregular CSR halo plan across ``comm_size`` ranks.

    Designed for irregular neighbor lists such as FMM List-1/List-2 Morton
    collars and distributed SpMV. Automatically splits each rank's owned rows
    into:
      - ``interior_rows``: rows whose CSR neighbors lie strictly inside ``owned``
        (safe to compute concurrently with non-blocking ghost communication), and
      - ``boundary_rows``: rows referencing at least one remote ghost column.
    """
    n = _require_int(total_size, "total_size", minimum=0)
    p = _require_int(comm_size, "comm_size", minimum=1)
    rp = [int(v) for v in row_ptr]
    ci = [int(v) for v in col_idx]
    if len(rp) != n + 1:
        raise ValueError(
            f"row_ptr length ({len(rp)}) must equal total_size + 1 ({n + 1})"
        )
    if rp[0] != 0 or rp[-1] != len(ci):
        raise ValueError(
            f"invalid CSR row_ptr endpoints: row_ptr[0]={rp[0]}, "
            f"row_ptr[-1]={rp[-1]}, len(col_idx)={len(ci)}"
        )
    for idx in ci:
        if idx < 0 or idx >= n:
            raise MPIPartitionError(
                f"CSR col_idx {idx} out of global domain [0, {n})"
            )

    base_part = compute_halo_regions(
        n, p, halo=(0, 0), periodic=False, rank_splits=rank_splits,
        owner=f"{owner}_base", use_isl=use_isl,
    )

    # First pass: determine per-rank interior/boundary rows & required remote ghosts.
    interior_rows_all: list[tuple[int, ...]] = []
    boundary_rows_all: list[tuple[int, ...]] = []
    ghosts_by_peer: list[dict[int, list[int]]] = [{} for _ in range(p)]
    ghost_globals_all: list[tuple[int, ...]] = []
    ghost_slot_maps: list[dict[int, int]] = []

    for r in range(p):
        owned = base_part.for_rank(r).owned
        lo, hi = owned.start, owned.end
        int_rows: list[int] = []
        bnd_rows: list[int] = []
        needed_ghosts: set[int] = set()

        for g_row in range(lo, hi):
            e0, e1 = rp[g_row], rp[g_row + 1]
            has_remote = False
            for e in range(e0, e1):
                col = ci[e]
                if col < lo or col >= hi:
                    has_remote = True
                    needed_ghosts.add(col)
            if has_remote:
                bnd_rows.append(g_row - lo)
            else:
                int_rows.append(g_row - lo)

        sorted_ghosts = tuple(sorted(needed_ghosts))
        slot_map = {g: owned.length + slot for slot, g in enumerate(sorted_ghosts)}
        by_peer: dict[int, list[int]] = {}
        for g in sorted_ghosts:
            src_r = base_part.owner_of(g)
            by_peer.setdefault(src_r, []).append(g)

        interior_rows_all.append(tuple(int_rows))
        boundary_rows_all.append(tuple(bnd_rows))
        ghosts_by_peer[r] = by_peer
        ghost_globals_all.append(sorted_ghosts)
        ghost_slot_maps.append(slot_map)

    # Second pass: build symmetric send/recv descriptors & remapped compact CSRs.
    sends_per_rank: list[list[CSRNeighborExchange]] = [[] for _ in range(p)]
    recvs_per_rank: list[list[CSRNeighborExchange]] = [[] for _ in range(p)]

    for dst_r in range(p):
        slot_map = ghost_slot_maps[dst_r]
        for src_r, g_list in sorted(ghosts_by_peer[dst_r].items()):
            tag = 2000 + dst_r
            src_lo = base_part.for_rank(src_r).owned.start
            g_tuple = tuple(g_list)
            sends_per_rank[src_r].append(
                CSRNeighborExchange(
                    peer_rank=dst_r,
                    send_global_indices=g_tuple,
                    send_local_indices=tuple(g - src_lo for g in g_tuple),
                    tag=tag,
                )
            )
            recvs_per_rank[dst_r].append(
                CSRNeighborExchange(
                    peer_rank=src_r,
                    recv_global_indices=g_tuple,
                    recv_ghost_slots=tuple(slot_map[g] for g in g_tuple),
                    tag=tag,
                )
            )

    ranks: list[CSRRankHalo] = []
    for r in range(p):
        owned = base_part.for_rank(r).owned
        lo = owned.start
        slot_map = ghost_slot_maps[r]

        int_rp = [0]
        int_ci: list[int] = []
        int_edges: list[int] = []
        for loc_row in interior_rows_all[r]:
            g_row = lo + loc_row
            for e in range(rp[g_row], rp[g_row + 1]):
                int_ci.append(ci[e] - lo)
                int_edges.append(e)
            int_rp.append(len(int_ci))

        bnd_rp = [0]
        bnd_ci: list[int] = []
        bnd_edges: list[int] = []
        for loc_row in boundary_rows_all[r]:
            g_row = lo + loc_row
            for e in range(rp[g_row], rp[g_row + 1]):
                col = ci[e]
                if owned.start <= col < owned.end:
                    bnd_ci.append(col - lo)
                else:
                    bnd_ci.append(slot_map[col])
                bnd_edges.append(e)
            bnd_rp.append(len(bnd_ci))

        ranks.append(
            CSRRankHalo(
                rank=r,
                comm_size=p,
                owned=owned,
                interior_rows=interior_rows_all[r],
                boundary_rows=boundary_rows_all[r],
                ghost_global_indices=ghost_globals_all[r],
                ghost_slot_map=slot_map,
                sends=tuple(sends_per_rank[r]),
                recvs=tuple(recvs_per_rank[r]),
                interior_row_ptr=tuple(int_rp),
                interior_col_idx=tuple(int_ci),
                interior_edge_indices=tuple(int_edges),
                boundary_row_ptr=tuple(bnd_rp),
                boundary_col_idx=tuple(bnd_ci),
                boundary_edge_indices=tuple(bnd_edges),
            )
        )

    fact = verify_csr_halo_plan(
        base_part, tuple(ranks), rp, ci, owner=owner, use_isl=use_isl
    )
    return CSRHaloPlan(partition=base_part, ranks=tuple(ranks), fact=fact)


def _isl_set_from_ints(space: Any, values: Sequence[int]) -> Any:
    """Build a coalesced ISL 1D set from a sequence of integers (merged into runs)."""
    import islpy as isl

    if not values:
        return isl.Set.empty(space)
    uniq = sorted(set(values))
    acc = isl.Set.empty(space)
    run_lo = uniq[0]
    run_hi = uniq[0] + 1
    for v in uniq[1:]:
        if v == run_hi:
            run_hi = v + 1
        else:
            acc = acc.union(isl.Set(f"{{ [x] : {run_lo} <= x < {run_hi} }}"))
            run_lo = v
            run_hi = v + 1
    acc = acc.union(isl.Set(f"{{ [x] : {run_lo} <= x < {run_hi} }}"))
    return acc.coalesce()


def verify_csr_halo_plan(
    partition: DomainPartition,
    ranks: Sequence[CSRRankHalo],
    row_ptr: Sequence[int],
    col_idx: Sequence[int],
    *,
    owner: str = "mpi_csr_halo",
    use_isl: bool = True,
) -> Any:
    """Verify irregular CSR halo plan with ISL (or exact set fallback)."""
    n = partition.total_size
    p = partition.comm_size
    rank_tuple = tuple(ranks)

    used_isl = False
    if use_isl:
        try:
            import islpy as isl
        except ImportError:
            used_isl = False
        else:
            used_isl = True

    _verify_owned_partition_only(
        tuple(r.owned for r in rank_tuple), n, use_isl=used_isl
    )

    send_lookup: dict[tuple[int, int, int], tuple[int, ...]] = {}
    for rh in rank_tuple:
        for s in rh.sends:
            send_lookup[(rh.rank, s.peer_rank, s.tag)] = s.send_global_indices

    matched: set[tuple[int, int, int]] = set()

    if used_isl and n > 0:
        domain = isl.Set(f"{{ [x] : 0 <= x < {n} }}")
        owned_sets = [
            (
                isl.Set.empty(domain.space)
                if rh.owned.is_empty
                else isl.Set(f"{{ [x] : {rh.owned.start} <= x < {rh.owned.end} }}")
            )
            for rh in rank_tuple
        ]
        for rh in rank_tuple:
            lo = rh.owned.start
            owned_r = owned_sets[rh.rank]
            int_global = [lo + i for i in rh.interior_rows]
            bnd_global = [lo + i for i in rh.boundary_rows]
            int_set = _isl_set_from_ints(domain.space, int_global)
            bnd_set = _isl_set_from_ints(domain.space, bnd_global)
            if not int_set.intersect(bnd_set).is_empty():
                w = _isl_sample_int(int_set.intersect(bnd_set))
                raise MPIPartitionError(
                    f"CSR rank {rh.rank}: interior and boundary share row {w}"
                )
            if not int_set.union(bnd_set).coalesce().is_equal(owned_r):
                raise MPIPartitionError(
                    f"CSR rank {rh.rank}: interior U boundary != owned"
                )

            # Interior reads strictly inside owned_r
            int_cols = [
                col_idx[e]
                for g_row in int_global
                for e in range(row_ptr[g_row], row_ptr[g_row + 1])
            ]
            int_col_set = _isl_set_from_ints(domain.space, int_cols)
            leak = int_col_set.subtract(owned_r)
            if not leak.is_empty():
                w = _isl_sample_int(leak)
                raise MPIPartitionError(
                    f"CSR rank {rh.rank}: interior row reads remote ghost index {w}"
                )

            # Ghost ownership & send/recv symmetry
            ghost_set = isl.Set.empty(domain.space)
            for rec in rh.recvs:
                key = (rec.peer_rank, rh.rank, rec.tag)
                if send_lookup.get(key) != rec.recv_global_indices:
                    raise MPIPartitionError(
                        f"CSR rank {rh.rank}: unmatched recv from rank {rec.peer_rank}"
                    )
                matched.add(key)
                rec_set = _isl_set_from_ints(domain.space, rec.recv_global_indices)
                if not rec_set.is_subset(owned_sets[rec.peer_rank]):
                    w = _isl_sample_int(rec_set.subtract(owned_sets[rec.peer_rank]))
                    raise MPIPartitionError(
                        f"CSR rank {rh.rank}: ghost {w} not owned by "
                        f"rank {rec.peer_rank}"
                    )
                ghost_set = ghost_set.union(rec_set).coalesce()

            # Boundary reads strictly inside owned_r U ghost_r
            bnd_cols = [
                col_idx[e]
                for g_row in bnd_global
                for e in range(row_ptr[g_row], row_ptr[g_row + 1])
            ]
            bnd_col_set = _isl_set_from_ints(domain.space, bnd_cols)
            avail = owned_r.union(ghost_set).coalesce()
            missing = bnd_col_set.subtract(avail)
            if not missing.is_empty():
                w = _isl_sample_int(missing)
                raise MPIPartitionError(
                    f"CSR rank {rh.rank}: boundary row reads unreceived ghost {w}"
                )
    else:
        for rh in rank_tuple:
            lo, hi = rh.owned.start, rh.owned.end
            int_set_py = {lo + i for i in rh.interior_rows}
            bnd_set_py = {lo + i for i in rh.boundary_rows}
            if int_set_py & bnd_set_py:
                raise MPIPartitionError(
                    f"CSR rank {rh.rank}: overlapping interior/boundary rows"
                )
            if (int_set_py | bnd_set_py) != set(range(lo, hi)):
                raise MPIPartitionError(
                    f"CSR rank {rh.rank}: interior U boundary != owned"
                )
            for g_row in int_set_py:
                for e in range(row_ptr[g_row], row_ptr[g_row + 1]):
                    col = col_idx[e]
                    if col < lo or col >= hi:
                        raise MPIPartitionError(
                            f"CSR rank {rh.rank}: interior reads remote ghost {col}"
                        )
            ghosts_py: set[int] = set()
            for rec in rh.recvs:
                key = (rec.peer_rank, rh.rank, rec.tag)
                if send_lookup.get(key) != rec.recv_global_indices:
                    raise MPIPartitionError(
                        f"CSR rank {rh.rank}: unmatched recv from rank {rec.peer_rank}"
                    )
                matched.add(key)
                peer_owned = rank_tuple[rec.peer_rank].owned
                for g in rec.recv_global_indices:
                    if not (peer_owned.start <= g < peer_owned.end):
                        raise MPIPartitionError(
                            f"CSR rank {rh.rank}: ghost {g} not owned by "
                            f"rank {rec.peer_rank}"
                        )
                    ghosts_py.add(g)
            avail_py = set(range(lo, hi)) | ghosts_py
            for g_row in bnd_set_py:
                for e in range(row_ptr[g_row], row_ptr[g_row + 1]):
                    if col_idx[e] not in avail_py:
                        raise MPIPartitionError(
                            f"CSR rank {rh.rank}: boundary reads unreceived "
                            f"ghost {col_idx[e]}"
                        )

    if set(send_lookup) - matched:
        raise MPIPartitionError("CSR halo plan has unmatched send descriptors")

    verifier = "isl" if used_isl else "interval_arithmetic"
    return _make_ledger_fact(
        kind="mpi-csr-halo-partition",
        owner=owner,
        detail=f"N={n}:P={p}",
        statement=(
            f"{owner}: {p} MPI rank(s) have verified irregular CSR halos "
            f"over [0, {n}) with safe interior overlap"
        ),
        decided_by=verifier,
        provenance={
            "total_size": n,
            "comm_size": p,
            "verifier": verifier,
            "disjoint": True,
            "full_coverage": True,
            "interior_overlap_safe": True,
            "boundary_ghost_complete": True,
            "total_ghosts": sum(rh.n_ghosts for rh in rank_tuple),
        },
    )


# }}}


# {{{ Pluggable Communicator Backends: MPICommAdapter, LoopbackMPIComm, MPI4PyComm


class MPIRequest(abc.ABC):
    """Handle for an in-flight non-blocking MPI send or receive."""

    @abc.abstractmethod
    def wait(self) -> None:
        """Block until the associated transfer has completed."""


class MPICommAdapter(abc.ABC):
    """Pluggable communicator interface for Loopty's distributed MPI runtime."""

    @property
    @abc.abstractmethod
    def rank(self) -> int: ...

    @property
    @abc.abstractmethod
    def size(self) -> int: ...

    @abc.abstractmethod
    def isend(self, buf: np.ndarray, dest: int, tag: int = 0) -> MPIRequest: ...

    @abc.abstractmethod
    def irecv(self, buf: np.ndarray, source: int, tag: int = 0) -> MPIRequest: ...

    def waitall(self, requests: Sequence[MPIRequest]) -> None:
        for req in requests:
            req.wait()

    @abc.abstractmethod
    def allreduce(self, data: Any, op: str = "sum") -> Any: ...

    @abc.abstractmethod
    def allgather(self, data: Any) -> list[Any]: ...

    @abc.abstractmethod
    def barrier(self) -> None: ...

    def neighbor_alltoallv(
        self,
        send_map: Mapping[int, np.ndarray],
        recv_map: Mapping[int, np.ndarray],
        *,
        tag_map_send: Mapping[int, int] | None = None,
        tag_map_recv: Mapping[int, int] | None = None,
        tag_base: int = 20_000,
    ) -> list[MPIRequest]:
        """Post non-blocking irregular neighbor all-to-allv exchanges.

        Posts all receives before sends (standard deadlock-free MPI pattern)
        and returns request handles so the caller can overlap interior compute
        before calling :meth:`waitall`.
        """
        reqs: list[MPIRequest] = []
        for peer in sorted(recv_map):
            tag = (
                tag_map_recv[peer]
                if tag_map_recv is not None and peer in tag_map_recv
                else tag_base + self.rank
            )
            reqs.append(self.irecv(recv_map[peer], source=peer, tag=tag))
        for peer in sorted(send_map):
            tag = (
                tag_map_send[peer]
                if tag_map_send is not None and peer in tag_map_send
                else tag_base + peer
            )
            reqs.append(self.isend(send_map[peer], dest=peer, tag=tag))
        return reqs


class _LoopbackSendRequest(MPIRequest):
    __slots__ = ("_done",)

    def __init__(self) -> None:
        self._done = True

    def wait(self) -> None:
        return None


class _LoopbackRecvRequest(MPIRequest):
    __slots__ = ("_fabric", "_source", "_dest", "_tag", "_buf", "_done")

    def __init__(
        self,
        fabric: LoopbackFabric,
        source: int,
        dest: int,
        tag: int,
        buf: np.ndarray,
    ) -> None:
        self._fabric = fabric
        self._source = source
        self._dest = dest
        self._tag = tag
        self._buf = buf
        self._done = False

    def wait(self) -> None:
        if self._done:
            return
        payload, ready_at = self._fabric._pop_message(
            self._source, self._dest, self._tag
        )
        rem = ready_at - time.perf_counter()
        if rem > 0.0:
            time.sleep(rem)
        import numpy as np

        expected_bytes = self._buf.nbytes
        if len(payload) != expected_bytes:
            raise MPICommError(
                f"LoopbackMPIComm recv size mismatch on (src={self._source}, "
                f"dst={self._dest}, tag={self._tag}): got {len(payload)} bytes, "
                f"expected {expected_bytes}"
            )
        if expected_bytes > 0:
            arr = np.frombuffer(payload, dtype=self._buf.dtype).reshape(self._buf.shape)
            np.copyto(self._buf, arr)
        self._done = True


class LoopbackFabric:
    """Thread-safe in-process multi-rank message fabric for deterministic tests."""

    def __init__(self, size: int, *, simulated_latency_s: float = 0.0) -> None:
        self.size = _require_int(size, "size", minimum=1)
        if simulated_latency_s < 0.0:
            raise ValueError("simulated_latency_s must be >= 0.0")
        self.simulated_latency_s = float(simulated_latency_s)
        self._cond = threading.Condition()
        self._mailboxes: dict[tuple[int, int, int], deque[tuple[bytes, float]]] = {}
        self._aborted: BaseException | None = None

        # Collective state (generation-isolated)
        self._barrier_gen = 0
        self._barrier_count = 0
        self._coll_gen = 0
        self._coll_slots: dict[int, Any] = {}
        self._coll_results: dict[int, Any] = {}

    def abort(self, exc: BaseException) -> None:
        with self._cond:
            if self._aborted is None:
                self._aborted = exc
            self._cond.notify_all()

    def _check_aborted_locked(self) -> None:
        if self._aborted is not None:
            raise MPICommError(
                f"LoopbackFabric aborted by peer rank: {self._aborted!r}"
            ) from self._aborted

    def _push_message(self, source: int, dest: int, tag: int, payload: bytes) -> None:
        ready_at = time.perf_counter() + self.simulated_latency_s
        with self._cond:
            self._check_aborted_locked()
            key = (source, dest, tag)
            self._mailboxes.setdefault(key, deque()).append((payload, ready_at))
            self._cond.notify_all()

    def _pop_message(self, source: int, dest: int, tag: int) -> tuple[bytes, float]:
        key = (source, dest, tag)
        with self._cond:
            while True:
                self._check_aborted_locked()
                q = self._mailboxes.get(key)
                if q:
                    return q.popleft()
                self._cond.wait(timeout=0.05)

    def _barrier(self) -> None:
        if self.size == 1:
            return
        with self._cond:
            gen = self._barrier_gen
            self._barrier_count += 1
            if self._barrier_count == self.size:
                self._barrier_count = 0
                self._barrier_gen += 1
                self._cond.notify_all()
                return
            while self._barrier_gen == gen:
                self._check_aborted_locked()
                self._cond.wait(timeout=0.05)

    def _collective(
        self, rank: int, value: Any, combine: Callable[[list[Any]], Any]
    ) -> Any:
        if self.size == 1:
            return combine([value])
        with self._cond:
            gen = self._coll_gen
            self._coll_slots[rank] = value
            if len(self._coll_slots) == self.size:
                ordered = [self._coll_slots[r] for r in range(self.size)]
                self._coll_results[gen] = combine(ordered)
                self._coll_slots.clear()
                self._coll_gen += 1
                self._cond.notify_all()
                return self._coll_results[gen]
            while self._coll_gen == gen:
                self._check_aborted_locked()
                self._cond.wait(timeout=0.05)
            return self._coll_results[gen]


def _reduce_values(values: list[Any], op: str) -> Any:
    import numpy as np

    key = _normalize_reduce_op(op)
    first = values[0]
    is_arr = isinstance(first, np.ndarray)
    arrs = [np.asarray(v) for v in values]
    if key == "sum":
        acc = arrs[0].copy()
        for a in arrs[1:]:
            acc = acc + a
    elif key == "prod":
        acc = arrs[0].copy()
        for a in arrs[1:]:
            acc = acc * a
    elif key == "max":
        acc = arrs[0].copy()
        for a in arrs[1:]:
            acc = np.maximum(acc, a)
    else:  # min
        acc = arrs[0].copy()
        for a in arrs[1:]:
            acc = np.minimum(acc, a)
    if is_arr:
        return acc
    return acc.item()


class LoopbackMPIComm(MPICommAdapter):
    """Zero-dependency deterministic multi-rank MPI communicator simulator.

    Simulates ``P = 1, 2, ..., N`` ranks in-process with real message buffers,
    tag matching, non-blocking ``isend``/``irecv``/``waitall``, collectives,
    and optional simulated wire latency to measure genuine compute/comm overlap.
    """

    def __init__(
        self,
        rank: int = 0,
        size: int = 1,
        fabric: LoopbackFabric | None = None,
        *,
        simulated_latency_s: float = 0.0,
    ) -> None:
        r = _require_int(rank, "rank", minimum=0)
        p = _require_int(size, "size", minimum=1)
        if r >= p:
            raise ValueError(f"rank {r} must be < size {p}")
        self._rank = r
        self._size = p
        self._fabric = (
            fabric
            if fabric is not None
            else LoopbackFabric(p, simulated_latency_s=simulated_latency_s)
        )
        if self._fabric.size != p:
            raise ValueError(
                f"fabric.size ({self._fabric.size}) != comm size ({p})"
            )

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def size(self) -> int:
        return self._size

    @property
    def fabric(self) -> LoopbackFabric:
        return self._fabric

    @classmethod
    def create_world(
        cls, size: int, *, simulated_latency_s: float = 0.0
    ) -> tuple[LoopbackMPIComm, ...]:
        """Create ``size`` peer communicators attached to one shared fabric."""
        fabric = LoopbackFabric(size, simulated_latency_s=simulated_latency_s)
        return tuple(cls(rank=r, size=size, fabric=fabric) for r in range(size))

    @classmethod
    def run_world(
        cls,
        size: int,
        fn: Callable[[LoopbackMPIComm], _T],
        *,
        simulated_latency_s: float = 0.0,
    ) -> list[_T]:
        """Execute ``fn(comm)`` concurrently across ``size`` ranks."""
        comms = cls.create_world(size, simulated_latency_s=simulated_latency_s)
        if size == 1:
            return [fn(comms[0])]

        results: list[Any] = [None] * size
        errors: list[BaseException | None] = [None] * size

        def _worker(r: int) -> None:
            try:
                results[r] = fn(comms[r])
            except BaseException as exc:  # noqa: BLE001
                errors[r] = exc
                comms[r].fabric.abort(exc)

        threads = [
            threading.Thread(target=_worker, args=(r,), name=f"loopty-mpi-rank-{r}")
            for r in range(size)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        for err in errors:
            if err is not None:
                raise err
        return results

    def isend(self, buf: np.ndarray, dest: int, tag: int = 0) -> MPIRequest:
        import numpy as np

        d = _require_int(dest, "dest", minimum=0)
        if d >= self._size:
            raise MPICommError(f"invalid dest rank {d} for comm size {self._size}")
        arr = np.ascontiguousarray(buf)
        self._fabric._push_message(self._rank, d, int(tag), arr.tobytes())
        return _LoopbackSendRequest()

    def irecv(self, buf: np.ndarray, source: int, tag: int = 0) -> MPIRequest:
        s = _require_int(source, "source", minimum=0)
        if s >= self._size:
            raise MPICommError(f"invalid source rank {s} for comm size {self._size}")
        return _LoopbackRecvRequest(self._fabric, s, self._rank, int(tag), buf)

    def allreduce(self, data: Any, op: str = "sum") -> Any:
        import numpy as np

        key = _normalize_reduce_op(op)
        payload = data.copy() if isinstance(data, np.ndarray) else data
        res = self._fabric._collective(
            self._rank, payload, lambda vals: _reduce_values(vals, key)
        )
        return res.copy() if isinstance(res, np.ndarray) else res

    def allgather(self, data: Any) -> list[Any]:
        import numpy as np

        payload = data.copy() if isinstance(data, np.ndarray) else data
        gathered = self._fabric._collective(
            self._rank, payload, lambda vals: list(vals)
        )
        return [x.copy() if isinstance(x, np.ndarray) else x for x in gathered]

    def barrier(self) -> None:
        self._fabric._barrier()


class _MPI4PyRequest(MPIRequest):
    __slots__ = ("_req",)

    def __init__(self, req: Any) -> None:
        self._req = req

    def wait(self) -> None:
        self._req.Wait()


class MPI4PyComm(MPICommAdapter):
    """Real ``mpi4py`` non-blocking communicator backend."""

    def __init__(self, comm: Any = None) -> None:
        try:
            from mpi4py import MPI
        except ImportError as exc:
            raise MPICommError(
                "MPI4PyComm requires mpi4py; install mpi4py or use LoopbackMPIComm"
            ) from exc
        self._mpi = MPI
        self._comm = MPI.COMM_WORLD if comm is None else comm

    @property
    def rank(self) -> int:
        return int(self._comm.Get_rank())

    @property
    def size(self) -> int:
        return int(self._comm.Get_size())

    @property
    def raw(self) -> Any:
        return self._comm

    def isend(self, buf: np.ndarray, dest: int, tag: int = 0) -> MPIRequest:
        import numpy as np

        arr = np.ascontiguousarray(buf)
        return _MPI4PyRequest(self._comm.Isend(arr, dest=int(dest), tag=int(tag)))

    def irecv(self, buf: np.ndarray, source: int, tag: int = 0) -> MPIRequest:
        return _MPI4PyRequest(
            self._comm.Irecv(buf, source=int(source), tag=int(tag))
        )

    def waitall(self, requests: Sequence[MPIRequest]) -> None:
        if not requests:
            return
        raw_reqs = [
            r._req for r in requests if isinstance(r, _MPI4PyRequest)
        ]
        if len(raw_reqs) == len(requests):
            self._mpi.Request.Waitall(raw_reqs)
        else:
            for req in requests:
                req.wait()

    def allreduce(self, data: Any, op: str = "sum") -> Any:
        import numpy as np

        key = _normalize_reduce_op(op)
        mpi_op = {
            "sum": self._mpi.SUM,
            "max": self._mpi.MAX,
            "min": self._mpi.MIN,
            "prod": self._mpi.PROD,
        }[key]
        if isinstance(data, np.ndarray):
            send = np.ascontiguousarray(data)
            recv = np.empty_like(send)
            self._comm.Allreduce(send, recv, op=mpi_op)
            return recv
        return self._comm.allreduce(data, op=mpi_op)

    def allgather(self, data: Any) -> list[Any]:
        return list(self._comm.allgather(data))

    def barrier(self) -> None:
        self._comm.Barrier()


def is_mpi4py_available() -> bool:
    """Return ``True`` if ``mpi4py`` is importable without eagerly loading it."""
    import importlib.util

    return importlib.util.find_spec("mpi4py") is not None


def auto_comm(comm: Any = None) -> MPICommAdapter:
    """Wrap an existing ``MPICommAdapter`` / ``mpi4py`` comm, or pick default."""
    if isinstance(comm, MPICommAdapter):
        return comm
    if comm is not None:
        return MPI4PyComm(comm)
    if is_mpi4py_available():
        return MPI4PyComm()
    return LoopbackMPIComm(rank=0, size=1)


# }}}


# {{{ Collective & Irregular CSR Halo Exchange Primitives


def allreduce_mpi(comm: Any, value: Any, *, op: str = "sum") -> Any:
    """Composable distributed collective reduction across all ranks."""
    adapter = auto_comm(comm)
    return adapter.allreduce(value, op=_normalize_reduce_op(op))


def _post_halo_exchange_csr(
    comm: MPICommAdapter,
    local_data: np.ndarray,
    rank_halo: CSRRankHalo,
    *,
    tag_base: int = 30_000,
) -> tuple[
    np.ndarray,
    dict[int, np.ndarray],
    list[MPIRequest],
    int,
    int,
    float,
    float,
]:
    """Stage 1 of irregular CSR halo exchange: pack & post non-blocking sends/recvs."""
    import numpy as np

    arr = np.ascontiguousarray(local_data)
    if arr.shape[0] != rank_halo.owned_len:
        raise ValueError(
            f"rank {rank_halo.rank}: local_data leading dim {arr.shape[0]} != "
            f"owned_len {rank_halo.owned_len}"
        )

    tail_shape = arr.shape[1:]
    ext = np.empty((rank_halo.extended_len, *tail_shape), dtype=arr.dtype)
    if rank_halo.owned_len > 0:
        ext[: rank_halo.owned_len] = arr

    t_pack0 = time.perf_counter()
    send_map: dict[int, np.ndarray] = {}
    tag_send: dict[int, int] = {}
    bytes_sent = 0
    for s in rank_halo.sends:
        idx = np.asarray(s.send_local_indices, dtype=np.intp)
        buf = np.ascontiguousarray(arr[idx])
        send_map[s.peer_rank] = buf
        tag_send[s.peer_rank] = tag_base + s.tag
        bytes_sent += buf.nbytes

    recv_map: dict[int, np.ndarray] = {}
    tag_recv: dict[int, int] = {}
    bytes_recv = 0
    for rec in rank_halo.recvs:
        buf = np.empty((len(rec.recv_global_indices), *tail_shape), dtype=arr.dtype)
        recv_map[rec.peer_rank] = buf
        tag_recv[rec.peer_rank] = tag_base + rec.tag
        bytes_recv += buf.nbytes
    t_pack = time.perf_counter() - t_pack0

    t_post0 = time.perf_counter()
    reqs = comm.neighbor_alltoallv(
        send_map,
        recv_map,
        tag_map_send=tag_send,
        tag_map_recv=tag_recv,
        tag_base=tag_base,
    )
    t_post = time.perf_counter() - t_post0
    return ext, recv_map, reqs, bytes_sent, bytes_recv, t_pack, t_post


def _complete_halo_exchange_csr(
    comm: MPICommAdapter,
    ext: np.ndarray,
    recv_map: Mapping[int, np.ndarray],
    reqs: Sequence[MPIRequest],
    rank_halo: CSRRankHalo,
) -> tuple[float, float]:
    """Stage 3a of irregular CSR halo exchange: waitall & unpack ghosts."""
    import numpy as np

    t_wait0 = time.perf_counter()
    comm.waitall(reqs)
    t_wait = time.perf_counter() - t_wait0

    t_unp0 = time.perf_counter()
    for rec in rank_halo.recvs:
        slots = np.asarray(rec.recv_ghost_slots, dtype=np.intp)
        ext[slots] = recv_map[rec.peer_rank]
    t_unpack = time.perf_counter() - t_unp0
    return t_wait, t_unpack


def halo_exchange_csr(
    comm: Any,
    local_data: np.ndarray,
    rank_halo: CSRRankHalo,
    *,
    tag_base: int = 30_000,
) -> tuple[np.ndarray, int, int]:
    """Perform an irregular CSR ghost exchange (e.g. FMM List-1/List-2 collar).

    Returns ``(extended_data, bytes_sent, bytes_recv)`` where
    ``extended_data[:owned_len]`` holds local owned data and
    ``extended_data[owned_len:]`` holds received remote ghosts indexed by
    ``rank_halo.ghost_slot_map``.
    """
    adapter = auto_comm(comm)
    ext, recv_map, reqs, b_sent, b_recv, _tp, _tpost = _post_halo_exchange_csr(
        adapter, local_data, rank_halo, tag_base=tag_base
    )
    _complete_halo_exchange_csr(adapter, ext, recv_map, reqs, rank_halo)
    return ext, b_sent, b_recv


# }}}


# {{{ Axis Slicing, Packing, and Unchanged-Kernel Dispatch Helpers


def _axis_slice(ndim: int, axis: int, start: int, end: int) -> tuple[slice, ...]:
    slices = [slice(None)] * ndim
    slices[axis] = slice(start, end)
    return tuple(slices)


def _pad_non_halo_window(
    local_arr: np.ndarray,
    axis: int,
    sub_local_lo: int,
    sub_local_hi: int,
    pad_lo: int,
    pad_hi: int,
) -> np.ndarray:
    """Construct a window of length ``(sub_local_hi - sub_local_lo) + pad_lo + pad_hi``.

    Used for distributed non-halo inputs (e.g. pointwise coefficients) when
    calling an unchanged same-shape kernel on a halo-padded window.
    """
    import numpy as np

    core = local_arr[_axis_slice(local_arr.ndim, axis, sub_local_lo, sub_local_hi)]
    if pad_lo == 0 and pad_hi == 0:
        return np.ascontiguousarray(core)
    out_shape = list(local_arr.shape)
    out_shape[axis] = (sub_local_hi - sub_local_lo) + pad_lo + pad_hi
    buf = np.zeros(out_shape, dtype=local_arr.dtype)
    buf[
        _axis_slice(
            buf.ndim, axis, pad_lo, pad_lo + (sub_local_hi - sub_local_lo)
        )
    ] = core
    return buf


def _reduction_identity(op: str, dtype: Any) -> Any:
    import numpy as np

    dt = np.dtype(dtype)
    key = _normalize_reduce_op(op)
    if key == "sum":
        return dt.type(0)
    if key == "prod":
        return dt.type(1)
    if key == "max":
        if np.issubdtype(dt, np.floating):
            return dt.type(-np.inf)
        return dt.type(np.iinfo(dt).min)
    # min
    if np.issubdtype(dt, np.floating):
        return dt.type(np.inf)
    return dt.type(np.iinfo(dt).max)


def _compile_runner(
    schedule: Any,
    backend: str,
    compile_kwargs: Mapping[str, Any] | None,
) -> Callable[..., Any]:
    if callable(schedule) and not hasattr(schedule, "compile_c"):
        return schedule
    kw = dict(compile_kwargs or {})
    key = backend.strip().lower()
    if key in ("native_c", "c"):
        if hasattr(schedule, "compile_c"):
            return schedule.compile_c(**kw)
        if hasattr(schedule, "compiled"):
            return schedule.compiled(**kw)
    elif key == "compiled":
        return schedule.compiled(**kw)
    elif key == "native":
        src = getattr(schedule, "_first_source", getattr(schedule, "_source", schedule))
        if callable(src):
            return src
    else:
        raise ValueError(
            f"unsupported MPI schedule backend {backend!r}; "
            "expected 'native_c', 'compiled', or 'native'"
        )
    if callable(schedule):
        return schedule
    raise TypeError(f"cannot compile runner from {type(schedule).__name__}")


def _invoke_runner(runner: Any, call_kwargs: Mapping[str, Any]) -> Any:
    if hasattr(runner, "launch") and not callable(runner):
        return runner.launch(None, **call_kwargs)
    return runner(**call_kwargs)


def _infer_output_names(
    schedule: Any,
    input_names: set[str],
    fixed_names: set[str],
) -> tuple[str, ...]:
    term = getattr(schedule, "_term", None)
    if term is None or not hasattr(term, "params"):
        return ()
    out: list[str] = []
    for pname, ptype in term.params:
        if pname in input_names or pname in fixed_names:
            continue
        if hasattr(ptype, "axes"):
            out.append(pname)
    return tuple(out)


# }}}


# {{{ DistributedMPISchedule: Composable Overlapped MPI Transform


class DistributedMPISchedule:
    """Composable MPI distribution & latency-hiding transform over any ``Schedule``.

    Leaves the underlying ``@kernel`` mathematics 100% untouched while
    scheduling:
      1. ISL-verified domain decomposition & halo ownership,
      2. Non-blocking ``isend``/``irecv`` (or irregular CSR ``neighbor_alltoallv``),
      3. Concurrent interior subdomain execution while messages are in flight,
      4. ``waitall`` + ghost unpack + boundary subdomain execution, and
      5. Optional collective ``allreduce_mpi`` for distributed reductions.
    """

    def __init__(
        self,
        schedule: Any,
        *,
        axis: int = 0,
        halo: int | tuple[int, int] = (0, 0),
        periodic: bool = False,
        distributed_inputs: Sequence[str] | None = None,
        halo_inputs: Sequence[str] | None = None,
        distributed_outputs: Sequence[str] | None = None,
        halo_offset_arg: str | None = None,
        reduce_op: str | None = None,
        backend: str = "native_c",
        compile_kwargs: Mapping[str, Any] | None = None,
        use_isl: bool = True,
        strict_soundness: bool | None = None,
    ) -> None:
        self._schedule = schedule
        self._axis = _require_int(axis, "axis", minimum=0)
        self._halo = _normalize_halo(halo)
        self._periodic = bool(periodic)
        self._distributed_inputs = (
            tuple(distributed_inputs) if distributed_inputs is not None else None
        )
        self._halo_inputs = tuple(halo_inputs) if halo_inputs is not None else None
        self._distributed_outputs = (
            tuple(distributed_outputs) if distributed_outputs is not None else None
        )
        self._halo_offset_arg = halo_offset_arg
        self._reduce_op = (
            _normalize_reduce_op(reduce_op) if reduce_op is not None else None
        )
        self._backend = backend
        self._compile_kwargs = dict(compile_kwargs or {})
        self._use_isl = bool(use_isl)
        self._strict_soundness: bool | None = (
            bool(strict_soundness)
            if strict_soundness is not None
            else getattr(schedule, "_strict_soundness", None)
        )
        self._waivers: dict[str, str] = dict(getattr(schedule, "_waivers", None) or {})
        self._compiled_runner: Callable[..., Any] | None = None
        self._compile_lock = threading.Lock()
        self._last_stats: MPIRunStats | None = None
        self._halo_check: Any = None
        if (
            getattr(schedule, "_term", None) is not None
            or getattr(schedule, "term", None) is not None
            or hasattr(schedule, "trace")
        ):
            from loopty.verify.mpi_halo import check_mpi_halo_soundness

            self._halo_check = check_mpi_halo_soundness(
                schedule,
                axes=(self._axis,),
                halos=(self._halo,),
                periodics=(self._periodic,),
                owner=self._owner_name(),
                distributed_inputs=self._distributed_inputs,
                halo_inputs=self._halo_inputs,
                distributed_outputs=self._distributed_outputs,
                halo_offset_arg=self._halo_offset_arg,
                reduce_op=self._reduce_op,
            )
            if self._halo_check is not None and self._halo_check.is_refuted:
                raise MPIPartitionError(self._halo_check.refusal_message())

    @property
    def schedule(self) -> Any:
        return self._schedule

    @property
    def axis(self) -> int:
        return self._axis

    @property
    def halo(self) -> tuple[int, int]:
        return self._halo

    @property
    def periodic(self) -> bool:
        return self._periodic

    @property
    def reduce_op(self) -> str | None:
        return self._reduce_op

    @property
    def last_stats(self) -> MPIRunStats | None:
        return self._last_stats

    @property
    def halo_check(self) -> Any:
        """Static halo-width and carried-dependence analysis result (or ``None``)."""
        return self._halo_check

    @property
    def halo_fact(self) -> Any:
        """The :class:`~loopty.verify.decided.DecidedFact` for halo sufficiency."""
        return (
            self._halo_check.primary_fact if self._halo_check is not None else None
        )

    def _clone_meta(self) -> DistributedMPISchedule:
        out = DistributedMPISchedule.__new__(DistributedMPISchedule)
        out._schedule = self._schedule
        out._axis = self._axis
        out._halo = self._halo
        out._periodic = self._periodic
        out._distributed_inputs = self._distributed_inputs
        out._halo_inputs = self._halo_inputs
        out._distributed_outputs = self._distributed_outputs
        out._halo_offset_arg = self._halo_offset_arg
        out._reduce_op = self._reduce_op
        out._backend = self._backend
        out._compile_kwargs = dict(self._compile_kwargs)
        out._use_isl = self._use_isl
        out._strict_soundness = self._strict_soundness
        out._waivers = dict(self._waivers)
        out._compiled_runner = self._compiled_runner
        out._compile_lock = threading.Lock()
        out._last_stats = None
        out._halo_check = self._halo_check
        return out

    def strict_soundness(self, enabled: bool = True) -> DistributedMPISchedule:
        """Return a copy that refuses (or allows) unwaived undecided halo facts."""
        out = self._clone_meta()
        out._strict_soundness = bool(enabled)
        return out

    def waive(self, name: str, *, reason: str) -> DistributedMPISchedule:
        """Return a copy waiving undecided halo fact ``name`` with ``reason``."""
        from loopty.verify.decided import waive as _validate_waive

        _validate_waive(name, reason=reason)
        out = self._clone_meta()
        out._waivers[name] = reason
        return out

    def _enforce_halo_basis(self, *, strict_soundness: bool | None = None) -> Any:
        if self._halo_check is None:
            return None
        from loopty.verify.mpi_halo import enforce_mpi_halo_basis

        eff_strict = (
            self._strict_soundness
            if strict_soundness is None
            else bool(strict_soundness)
        )
        return enforce_mpi_halo_basis(
            self._halo_check,
            schedule=self._schedule,
            extra_waivers=self._waivers,
            strict_soundness=eff_strict,
            error_cls=MPIPartitionError,
        )

    def _compile_runner_unchecked(self) -> Callable[..., Any]:
        if self._compiled_runner is None:
            with self._compile_lock:
                if self._compiled_runner is None:
                    self._compiled_runner = _compile_runner(
                        self._schedule, self._backend, self._compile_kwargs
                    )
        return self._compiled_runner

    def compiled(
        self, *, strict_soundness: bool | None = None
    ) -> Callable[..., Any]:
        """Compile (once, thread-safely) and return the local kernel runner."""
        self._enforce_halo_basis(strict_soundness=strict_soundness)
        return self._compile_runner_unchecked()

    def partition(
        self,
        total_size: int,
        comm_size: int,
        *,
        rank_splits: Sequence[tuple[int, int]] | Sequence[int] | None = None,
        use_isl: bool | None = None,
    ) -> DomainPartition:
        """Compute and ISL-verify the multi-rank domain & halo partition."""
        return compute_halo_regions(
            total_size,
            comm_size,
            halo=self._halo,
            axis=self._axis,
            periodic=self._periodic,
            rank_splits=rank_splits,
            owner=self._owner_name(),
            use_isl=self._use_isl if use_isl is None else bool(use_isl),
        )

    def verify(
        self,
        total_size: int,
        comm_size: int,
        *,
        rank_splits: Sequence[tuple[int, int]] | Sequence[int] | None = None,
        verify_kernel_facts: bool = True,
        use_isl: bool | None = None,
    ) -> Any:
        """Verify both the MPI partition and (optionally) the kernel's ISL facts."""
        part = self.partition(
            total_size, comm_size, rank_splits=rank_splits, use_isl=use_isl
        )
        return verify_mpi_partition(
            part,
            axis=self._axis,
            owner=self._owner_name(),
            use_isl=self._use_isl if use_isl is None else bool(use_isl),
            schedule=self._schedule if verify_kernel_facts else None,
            distributed_inputs=self._distributed_inputs,
            halo_inputs=self._halo_inputs,
            distributed_outputs=self._distributed_outputs,
            halo_offset_arg=self._halo_offset_arg,
            reduce_op=self._reduce_op,
        )

    def _owner_name(self) -> str:
        term = getattr(self._schedule, "_term", None)
        name = getattr(term, "name", None)
        return f"mpi:{name}" if name else "mpi_schedule"

    def _resolve_total_size(
        self,
        comm: MPICommAdapter,
        inputs: Mapping[str, Any],
        total_size: int | None,
    ) -> int:
        if total_size is not None:
            return _require_int(total_size, "total_size", minimum=0)
        import numpy as np

        local_len: int | None = None
        candidates = (
            self._distributed_inputs
            if self._distributed_inputs is not None
            else tuple(inputs.keys())
        )
        for name in candidates:
            val = inputs.get(name)
            if isinstance(val, np.ndarray) and val.ndim > self._axis:
                local_len = int(val.shape[self._axis])
                break
        if local_len is None:
            raise ValueError(
                "cannot infer total_size from inputs; pass total_size= explicitly"
            )
        return int(comm.allreduce(local_len, op="sum"))

    def run(
        self,
        comm: Any,
        *,
        inputs: Mapping[str, Any],
        outputs: Mapping[str, np.ndarray] | None = None,
        total_size: int | None = None,
        rank_splits: Sequence[tuple[int, int]] | Sequence[int] | None = None,
        fixed_kwargs: Mapping[str, Any] | None = None,
        partition: DomainPartition | None = None,
        overlap: bool = True,
        strict_soundness: bool | None = None,
        _halo_checked: bool = False,
    ) -> tuple[dict[str, np.ndarray], MPIRunStats]:
        """Run the 3-stage overlapped MPI pipeline on ``comm.rank``.

        Stages:
          1. Pack send slabs and post non-blocking ``isend``/``irecv``.
          2. Execute the compiled Loopty kernel on the local interior subdomain
             while ghost transfers are in flight.
          3. ``waitall`` + unpack received ghosts + execute boundary subdomains.
          4. If ``reduce_op`` is configured, execute ``allreduce_mpi`` on outputs.
        """
        import numpy as np

        if not _halo_checked:
            self._enforce_halo_basis(strict_soundness=strict_soundness)
        t_total0 = time.perf_counter()
        adapter = auto_comm(comm)
        fixed = dict(fixed_kwargs or {})

        if partition is None:
            n_global = self._resolve_total_size(adapter, inputs, total_size)
            part = self.partition(n_global, adapter.size, rank_splits=rank_splits)
        else:
            part = partition
            n_global = part.total_size

        sub = part.for_rank(adapter.rank)
        ax = self._axis
        h_lo, h_hi = self._halo
        runner = self._compile_runner_unchecked()

        # Classify distributed vs replicated inputs.
        dist_in_names: list[str] = []
        passthrough_in: dict[str, Any] = dict(fixed)
        for name, val in inputs.items():
            is_arr = isinstance(val, np.ndarray) and val.ndim > ax
            if self._distributed_inputs is not None:
                is_dist = name in self._distributed_inputs
            else:
                is_dist = is_arr and int(val.shape[ax]) == sub.owned_len
            if is_dist:
                if not is_arr or int(val.shape[ax]) != sub.owned_len:
                    raise ValueError(
                        f"rank {adapter.rank}: distributed input {name!r} has "
                        f"axis-{ax} length {getattr(val, 'shape', None)}, "
                        f"expected {sub.owned_len}"
                    )
                dist_in_names.append(name)
            else:
                passthrough_in[name] = val

        if self._halo_inputs is not None:
            halo_in_set = set(self._halo_inputs)
        elif h_lo > 0 or h_hi > 0:
            halo_in_set = set(dist_in_names)
        else:
            halo_in_set = set()

        # Prepare local output buffers.
        out_dict: dict[str, np.ndarray] = {}
        if outputs is not None:
            for oname, oarr in outputs.items():
                out_dict[oname] = oarr
        else:
            inferred = _infer_output_names(
                self._schedule, set(inputs), set(fixed)
            )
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
            list(self._distributed_outputs)
            if self._distributed_outputs is not None
            else (
                []
                if self._reduce_op is not None
                else [
                    oname
                    for oname, oarr in out_dict.items()
                    if oarr.ndim > ax and int(oarr.shape[ax]) == sub.owned_len
                ]
            )
        )

        # Handle empty-owned rank (e.g. comm_size > total_size).
        if sub.owned_len == 0:
            t_allreduce = 0.0
            if self._reduce_op is not None:
                t_ar0 = time.perf_counter()
                for oname, oarr in list(out_dict.items()):
                    ident = np.full_like(
                        oarr, _reduction_identity(self._reduce_op, oarr.dtype)
                    )
                    reduced = allreduce_mpi(adapter, ident, op=self._reduce_op)
                    np.copyto(oarr, reduced)
                t_allreduce = time.perf_counter() - t_ar0
            stats = MPIRunStats(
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
                comm_size=adapter.size,
                interior_elements=0,
                boundary_elements=0,
                ghost_elements=0,
                partition_fact=part.fact,
            )
            self._last_stats = stats
            return out_dict, stats

        # Stage 1: Allocate extended halo buffers, pack send slabs, post Isend/Irecv.
        t_pack0 = time.perf_counter()
        ext_buffers: dict[str, np.ndarray] = {}
        send_entries: list[tuple[int, int, np.ndarray]] = []
        recv_entries: list[tuple[str, RecvDescriptor, int, np.ndarray]] = []
        bytes_sent = 0
        bytes_recv = 0

        for name_idx, name in enumerate(sorted(halo_in_set)):
            local_arr = inputs[name]
            ext_shape = list(local_arr.shape)
            ext_shape[ax] = sub.extended_len
            ext_arr = np.empty(ext_shape, dtype=local_arr.dtype)
            ext_arr[
                _axis_slice(
                    ext_arr.ndim, ax, sub.owned_offset, sub.owned_offset + sub.owned_len
                )
            ] = local_arr
            ext_buffers[name] = ext_arr
            tag_stride = name_idx * 500_000

            for desc in sub.sends:
                slab = np.ascontiguousarray(
                    local_arr[
                        _axis_slice(
                            local_arr.ndim,
                            ax,
                            desc.local_range.start,
                            desc.local_range.end,
                        )
                    ]
                )
                send_entries.append((desc.dst_rank, desc.tag + tag_stride, slab))
                bytes_sent += slab.nbytes

            for rec in sub.recvs:
                r_shape = list(local_arr.shape)
                r_shape[ax] = rec.global_range.length
                rbuf = np.empty(r_shape, dtype=local_arr.dtype)
                recv_entries.append((name, rec, rec.tag + tag_stride, rbuf))
                bytes_recv += rbuf.nbytes
        t_pack = time.perf_counter() - t_pack0

        t_post0 = time.perf_counter()
        reqs: list[MPIRequest] = []
        # Post receives before sends to avoid eager-buffer deadlock on large messages.
        for _name, rec, tag, rbuf in recv_entries:
            reqs.append(adapter.irecv(rbuf, source=rec.src_rank, tag=tag))
        for dst_r, tag, slab in send_entries:
            reqs.append(adapter.isend(slab, dest=dst_r, tag=tag))
        t_comm_post = time.perf_counter() - t_post0

        def _exec_subrange(sub_rng: IndexRange, *, use_ghosts: bool) -> None:
            if sub_rng.is_empty:
                return
            sub_len = sub_rng.length
            loc_lo = sub_rng.start - sub.owned.start
            loc_hi = sub_rng.end - sub.owned.start

            # Determine left/right stencil pad around sub_rng.
            if self._periodic and adapter.size > 1:
                pad_lo = h_lo
                pad_hi = h_hi
            else:
                pad_lo = min(h_lo, sub_rng.start)
                pad_hi = min(h_hi, n_global - sub_rng.end)

            win_len = sub_len + pad_lo + pad_hi
            call_kw: dict[str, Any] = dict(passthrough_in)

            # Bind distributed inputs.
            for name in dist_in_names:
                local_arr = inputs[name]
                if name in ext_buffers:
                    ext_arr = ext_buffers[name]
                    ext_start = sub.owned_offset + loc_lo - pad_lo
                    ext_end = sub.owned_offset + loc_hi + pad_hi
                    if not use_ghosts:
                        # Runtime assertion mirroring the static ISL proof:
                        # interior execution must never touch ghost slots.
                        assert (
                            ext_start >= sub.owned_offset
                            and ext_end <= sub.owned_offset + sub.owned_len
                        ), (
                            f"interior window [{ext_start}, {ext_end}) touched "
                            f"ghost region outside [{sub.owned_offset}, "
                            f"{sub.owned_offset + sub.owned_len})"
                        )
                    win = np.ascontiguousarray(
                        ext_arr[_axis_slice(ext_arr.ndim, ax, ext_start, ext_end)]
                    )
                    call_kw[name] = win
                else:
                    if self._halo_offset_arg is not None:
                        call_kw[name] = np.ascontiguousarray(
                            local_arr[
                                _axis_slice(local_arr.ndim, ax, loc_lo, loc_hi)
                            ]
                        )
                    else:
                        call_kw[name] = _pad_non_halo_window(
                            local_arr, ax, loc_lo, loc_hi, pad_lo, pad_hi
                        )

            if self._halo_offset_arg is not None:
                call_kw[self._halo_offset_arg] = int(pad_lo)

            # Bind outputs (direct when zero-pad & contiguous; scratch otherwise).
            scratch_outs: list[tuple[str, np.ndarray]] = []
            for oname, oarr in out_dict.items():
                if oname in dist_out_names:
                    if self._halo_offset_arg is not None or (
                        pad_lo == 0 and pad_hi == 0
                    ):
                        target_view = oarr[_axis_slice(oarr.ndim, ax, loc_lo, loc_hi)]
                        if target_view.flags.c_contiguous:
                            call_kw[oname] = target_view
                        else:
                            tmp = np.empty_like(target_view, order="C")
                            call_kw[oname] = tmp
                            scratch_outs.append((oname, tmp))
                    else:
                        w_shape = list(oarr.shape)
                        w_shape[ax] = win_len
                        tmp = np.empty(w_shape, dtype=oarr.dtype)
                        call_kw[oname] = tmp
                        scratch_outs.append((oname, tmp))
                else:
                    call_kw[oname] = oarr

            _invoke_runner(runner, call_kw)

            for oname, tmp in scratch_outs:
                oarr = out_dict[oname]
                if self._halo_offset_arg is not None or (pad_lo == 0 and pad_hi == 0):
                    oarr[_axis_slice(oarr.ndim, ax, loc_lo, loc_hi)] = tmp
                else:
                    oarr[_axis_slice(oarr.ndim, ax, loc_lo, loc_hi)] = tmp[
                        _axis_slice(tmp.ndim, ax, pad_lo, pad_lo + sub_len)
                    ]

        # Stage 2: Interior compute concurrently with in-flight MPI messages!
        if overlap and sub.has_interior:
            t_int0 = time.perf_counter()
            _exec_subrange(sub.interior, use_ghosts=False)
            t_interior_comp = time.perf_counter() - t_int0
        else:
            t_interior_comp = 0.0

        # Stage 3: Waitall + unpack received ghosts + boundary compute!
        t_wait0 = time.perf_counter()
        adapter.waitall(reqs)
        t_wait = time.perf_counter() - t_wait0

        t_unp0 = time.perf_counter()
        for name, rec, _tag, rbuf in recv_entries:
            ext_arr = ext_buffers[name]
            if rec.side == "left":
                dst_lo = rec.ghost_offset
            else:
                dst_lo = sub.owned_offset + sub.owned_len + rec.ghost_offset
            dst_hi = dst_lo + rec.global_range.length
            ext_arr[_axis_slice(ext_arr.ndim, ax, dst_lo, dst_hi)] = rbuf
        t_unpack = time.perf_counter() - t_unp0

        t_bnd0 = time.perf_counter()
        if overlap:
            for bnd_rng in sub.boundary_ranges:
                _exec_subrange(bnd_rng, use_ghosts=True)
        else:
            _exec_subrange(sub.owned, use_ghosts=True)
        t_boundary_comp = time.perf_counter() - t_bnd0

        # Stage 4: Optional collective allreduce for distributed reductions.
        t_allreduce = 0.0
        if self._reduce_op is not None:
            t_ar0 = time.perf_counter()
            for oname, oarr in list(out_dict.items()):
                reduced = allreduce_mpi(adapter, oarr, op=self._reduce_op)
                np.copyto(oarr, reduced)
            t_allreduce = time.perf_counter() - t_ar0

        t_total = time.perf_counter() - t_total0
        overlap_ratio = _compute_overlap_ratio(
            t_interior_comp, t_wait, bytes_sent, bytes_recv
        )
        stats = MPIRunStats(
            t_pack=t_pack,
            t_comm_post=t_comm_post,
            t_interior_comp=t_interior_comp,
            t_wait=t_wait,
            t_boundary_comp=t_boundary_comp,
            overlap_ratio=overlap_ratio,
            bytes_sent=bytes_sent,
            bytes_recv=bytes_recv,
            t_unpack=t_unpack,
            t_allreduce=t_allreduce,
            t_total=t_total,
            rank=adapter.rank,
            comm_size=adapter.size,
            interior_elements=sub.interior_len if overlap else 0,
            boundary_elements=sub.boundary_len if overlap else sub.owned_len,
            ghost_elements=sub.left_ghost_len + sub.right_ghost_len,
            partition_fact=part.fact,
        )
        self._last_stats = stats
        return out_dict, stats

    def run_csr(
        self,
        comm: Any,
        *,
        plan: CSRHaloPlan,
        source_local: np.ndarray,
        output_local: np.ndarray,
        edge_arrays: Mapping[str, np.ndarray] | None = None,
        fixed_kwargs: Mapping[str, Any] | None = None,
        row_ptr_arg: str = "row_ptr",
        col_idx_arg: str = "col_idx",
        source_arg: str = "x",
        output_arg: str = "y",
        index_dtype: Any = None,
        ragged: bool | None = None,
        overlap: bool = True,
        tag_base: int = 30_000,
    ) -> tuple[np.ndarray, MPIRunStats]:
        """Run 3-stage overlapped irregular CSR execution (FMM List-1/List-2, SpMV).

        Executes an unchanged Loopty CSR ``@kernel`` (either idiomatic
        ``Ragged("csr")`` via :class:`loopty.Rows` or flat ``row_ptr``/``col_idx``
        arrays) on the rank's strictly local interior rows concurrently with
        non-blocking ``neighbor_alltoallv`` ghost exchange, then completes
        ``waitall``, unpacks ghosts, and runs the same unchanged kernel on
        boundary rows!
        """
        import numpy as np

        t_total0 = time.perf_counter()
        adapter = auto_comm(comm)
        rh = plan.for_rank(adapter.rank)
        runner = self._compile_runner_unchecked()
        idx_dt = np.int32 if index_dtype is None else np.dtype(index_dtype)
        edges = dict(edge_arrays or {})
        fixed = dict(fixed_kwargs or {})

        # Auto-detect whether the target @kernel uses typed Ragged("csr") inputs.
        use_ragged = ragged
        if use_ragged is None:
            term = getattr(self._schedule, "_term", None)
            use_ragged = bool(
                term is not None
                and hasattr(term, "params")
                and any(
                    any(getattr(ptype, "ragged", ()))
                    for _pname, ptype in term.params
                )
            )
        rows_cls = None
        if use_ragged:
            from loopty.backends.compiled import Rows

            rows_cls = Rows

        # Stage 1: Pack & post irregular neighbor ghost exchange.
        ext_src, recv_map, reqs, b_sent, b_recv, t_pack, t_post = (
            _post_halo_exchange_csr(adapter, source_local, rh, tag_base=tag_base)
        )

        def _run_csr_subset(
            rows: tuple[int, ...],
            sub_rp: tuple[int, ...],
            sub_ci: tuple[int, ...],
            sub_edges: tuple[int, ...],
            src_buf: np.ndarray,
        ) -> None:
            if not rows:
                return
            rp_arr = np.asarray(sub_rp, dtype=idx_dt)
            ci_arr = np.asarray(sub_ci, dtype=idx_dt)
            sub_out = np.empty(
                (len(rows), *output_local.shape[1:]), dtype=output_local.dtype
            )
            call_kw: dict[str, Any] = dict(fixed)
            if use_ragged:
                assert rows_cls is not None
                call_kw[col_idx_arg] = rows_cls(ci_arr, offsets=rp_arr)
                if edges:
                    e_idx = np.asarray(sub_edges, dtype=np.intp)
                    for ename, earr in edges.items():
                        call_kw[ename] = rows_cls(
                            np.ascontiguousarray(earr[e_idx]), offsets=rp_arr
                        )
            else:
                call_kw[row_ptr_arg] = rp_arr
                call_kw[col_idx_arg] = ci_arr
                if edges:
                    e_idx = np.asarray(sub_edges, dtype=np.intp)
                    for ename, earr in edges.items():
                        call_kw[ename] = np.ascontiguousarray(earr[e_idx])
            call_kw[source_arg] = src_buf
            call_kw[output_arg] = sub_out
            _invoke_runner(runner, call_kw)
            output_local[np.asarray(rows, dtype=np.intp)] = sub_out

        # Stage 2: Interior CSR rows concurrently with in-flight ghost messages!
        if overlap and rh.interior_rows:
            t_int0 = time.perf_counter()
            _run_csr_subset(
                rh.interior_rows,
                rh.interior_row_ptr,
                rh.interior_col_idx,
                rh.interior_edge_indices,
                np.ascontiguousarray(ext_src[: rh.owned_len]),
            )
            t_interior_comp = time.perf_counter() - t_int0
        else:
            t_interior_comp = 0.0

        # Stage 3: Waitall + unpack ghosts + boundary CSR rows!
        t_wait, t_unpack = _complete_halo_exchange_csr(
            adapter, ext_src, recv_map, reqs, rh
        )

        t_bnd0 = time.perf_counter()
        if not overlap and rh.interior_rows:
            _run_csr_subset(
                rh.interior_rows,
                rh.interior_row_ptr,
                rh.interior_col_idx,
                rh.interior_edge_indices,
                ext_src,
            )
        if rh.boundary_rows:
            _run_csr_subset(
                rh.boundary_rows,
                rh.boundary_row_ptr,
                rh.boundary_col_idx,
                rh.boundary_edge_indices,
                ext_src,
            )
        t_boundary_comp = time.perf_counter() - t_bnd0

        t_total = time.perf_counter() - t_total0
        stats = MPIRunStats(
            t_pack=t_pack,
            t_comm_post=t_post,
            t_interior_comp=t_interior_comp,
            t_wait=t_wait,
            t_boundary_comp=t_boundary_comp,
            overlap_ratio=_compute_overlap_ratio(
                t_interior_comp, t_wait, b_sent, b_recv
            ),
            bytes_sent=b_sent,
            bytes_recv=b_recv,
            t_unpack=t_unpack,
            t_total=t_total,
            rank=adapter.rank,
            comm_size=adapter.size,
            interior_elements=len(rh.interior_rows) if overlap else 0,
            boundary_elements=(
                len(rh.boundary_rows)
                if overlap
                else len(rh.interior_rows) + len(rh.boundary_rows)
            ),
            ghost_elements=rh.n_ghosts,
            partition_fact=plan.fact,
        )
        self._last_stats = stats
        return output_local, stats

    def run_global_loopback(
        self,
        comm_size: int,
        *,
        inputs: Mapping[str, Any],
        outputs: Mapping[str, np.ndarray] | None = None,
        rank_splits: Sequence[tuple[int, int]] | Sequence[int] | None = None,
        fixed_kwargs: Mapping[str, Any] | None = None,
        simulated_latency_s: float = 0.0,
        overlap: bool = True,
        strict_soundness: bool | None = None,
    ) -> tuple[dict[str, np.ndarray], list[MPIRunStats]]:
        """Scatter global arrays, run concurrently on ``LoopbackMPIComm``, and gather.

        Ideal for deterministic multi-rank parity testing against single-rank
        reference runs across arbitrary ``comm_size`` without an external MPI
        launcher.
        """
        import numpy as np

        self._enforce_halo_basis(strict_soundness=strict_soundness)
        ax = self._axis
        candidates = (
            self._distributed_inputs
            if self._distributed_inputs is not None
            else tuple(inputs.keys())
        )
        n_global: int | None = None
        for name in candidates:
            val = inputs.get(name)
            if isinstance(val, np.ndarray) and val.ndim > ax:
                n_global = int(val.shape[ax])
                break
        if n_global is None:
            raise ValueError(
                "cannot infer global axis length from inputs for loopback run"
            )

        part = self.partition(n_global, comm_size, rank_splits=rank_splits)
        # Pre-compile once before spawning threads so all ranks share one binary.
        self._compile_runner_unchecked()

        dist_in_set = (
            set(self._distributed_inputs)
            if self._distributed_inputs is not None
            else {
                k
                for k, v in inputs.items()
                if isinstance(v, np.ndarray)
                and v.ndim > ax
                and int(v.shape[ax]) == n_global
            }
        )

        def _rank_entry(
            comm: LoopbackMPIComm,
        ) -> tuple[dict[str, np.ndarray], MPIRunStats]:
            sub = part.for_rank(comm.rank)
            local_inputs: dict[str, Any] = {}
            for k, v in inputs.items():
                if k in dist_in_set:
                    local_inputs[k] = np.ascontiguousarray(
                        v[_axis_slice(v.ndim, ax, sub.owned.start, sub.owned.end)]
                    )
                else:
                    local_inputs[k] = v

            local_outputs: dict[str, np.ndarray] | None = None
            if outputs is not None:
                local_outputs = {}
                for oname, oarr in outputs.items():
                    if self._reduce_op is not None:
                        local_outputs[oname] = np.empty_like(oarr)
                    else:
                        local_shape = list(oarr.shape)
                        local_shape[ax] = sub.owned_len
                        local_outputs[oname] = np.empty(local_shape, dtype=oarr.dtype)

            return self.run(
                comm,
                inputs=local_inputs,
                outputs=local_outputs,
                total_size=n_global,
                partition=part,
                fixed_kwargs=fixed_kwargs,
                overlap=overlap,
                _halo_checked=True,
            )

        per_rank = LoopbackMPIComm.run_world(
            comm_size, _rank_entry, simulated_latency_s=simulated_latency_s
        )
        stats_list = [st for _, st in per_rank]
        out_names = list(per_rank[0][0].keys())
        gathered: dict[str, np.ndarray] = {}
        for oname in out_names:
            if self._reduce_op is not None:
                # All ranks hold the identical reduced output; copy rank 0's result.
                res = per_rank[0][0][oname].copy()
                if outputs is not None and oname in outputs:
                    np.copyto(outputs[oname], res)
                    gathered[oname] = outputs[oname]
                else:
                    gathered[oname] = res
            else:
                parts = [per_rank[r][0][oname] for r in range(comm_size)]
                non_empty = [arr for arr in parts if arr.shape[ax] > 0]
                cat = (
                    np.concatenate(non_empty, axis=ax)
                    if non_empty
                    else parts[0].copy()
                )
                if outputs is not None and oname in outputs:
                    np.copyto(outputs[oname], cat)
                    gathered[oname] = outputs[oname]
                else:
                    gathered[oname] = cat

        return gathered, stats_list

    def emit_c_driver(
        self,
        *,
        kernel_name: str | None = None,
        dtype: str = "double",
        embed_kernel: bool = False,
        irregular_csr: bool = False,
        strict_soundness: bool | None = None,
    ) -> str:
        """Emit a standalone C99 + MPI 3-stage overlapped driver for this schedule."""
        if not irregular_csr:
            self._enforce_halo_basis(strict_soundness=strict_soundness)
        return emit_mpi_halo_driver_c(
            self._schedule,
            halo=self._halo,
            periodic=self._periodic,
            reduce_op=self._reduce_op,
            kernel_name=kernel_name,
            dtype=dtype,
            embed_kernel=embed_kernel,
            irregular_csr=irregular_csr,
        )


# }}}


# {{{ Standalone C99 + MPI Overlapped Driver Codegen


def _c_mpi_datatype(dtype: str) -> str:
    table = {
        "double": "MPI_DOUBLE",
        "float": "MPI_FLOAT",
        "int32_t": "MPI_INT32_T",
        "int64_t": "MPI_INT64_T",
    }
    if dtype not in table:
        raise ValueError(
            f"unsupported C MPI dtype {dtype!r}; expected one of {sorted(table)}"
        )
    return table[dtype]


def _c_mpi_reduce_op(op: str) -> str:
    return {
        "sum": "MPI_SUM",
        "max": "MPI_MAX",
        "min": "MPI_MIN",
        "prod": "MPI_PROD",
    }[_normalize_reduce_op(op)]


def emit_mpi_halo_driver_c(
    schedule: Any = None,
    *,
    halo: int | tuple[int, int] = (1, 1),
    periodic: bool = False,
    reduce_op: str | None = None,
    kernel_name: str | None = None,
    dtype: str = "double",
    embed_kernel: bool = False,
    irregular_csr: bool = False,
) -> str:
    """Emit a standalone C99 + ``<mpi.h>`` 3-stage overlapped halo driver.

    Generates a self-contained C99 translation unit that pairs Loopty's
    native-C kernels with non-blocking ``MPI_Irecv`` / ``MPI_Isend`` (or
    ``MPI_Neighbor_alltoallv`` for irregular CSR collars), overlapped interior
    compute, ``MPI_Waitall``, boundary compute, and optional ``MPI_Allreduce``.
    """
    h_lo, h_hi = _normalize_halo(halo)
    mpi_dt = _c_mpi_datatype(dtype)

    resolved_name = kernel_name
    if resolved_name is None and schedule is not None:
        term = getattr(schedule, "_term", None)
        resolved_name = getattr(term, "name", None)
    if not resolved_name:
        resolved_name = "loopty_kernel"

    embedded_block = ""
    if embed_kernel and schedule is not None:
        from loopty.backends.executor import emit_code

        embedded_block = (
            "\n/* --- Embedded Loopty C kernel --- */\n"
            f"{emit_code(schedule)}\n"
            "/* --- End embedded Loopty C kernel --- */\n"
        )

    lines: list[str] = [
        "/* Generated by loopty.pipeline.mpi.emit_mpi_halo_driver_c.",
        " * 3-stage overlapped MPI halo driver:",
        " *   Isend/Irecv || Interior -> Waitall -> Boundary.",
        " */",
        "#include <mpi.h>",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "#include <stdlib.h>",
        "#include <string.h>",
    ]
    if embedded_block:
        lines.append(embedded_block)

    if irregular_csr:
        lines.extend(
            [
                "",
                "typedef void (*loopty_csr_kernel_fn)(",
                "    const int32_t *row_ptr,",
                "    const int32_t *col_idx,",
                f"    const {dtype} *src_ext,",
                f"    {dtype} *dst_sub,",
                "    int64_t n_rows",
                ");",
                "",
                f"int loopty_mpi_{resolved_name}_csr_overlapped(",
                "    MPI_Comm graph_comm,",
                "    loopty_csr_kernel_fn kernel,",
                f"    const {dtype} *src_local,",
                "    int64_t n_owned,",
                "    int64_t n_ghosts,",
                "    int64_t row_width,",
                "    const int32_t *send_local_idx,",
                "    const int *send_counts,",
                "    const int *send_displs,",
                "    int total_send,",
                "    const int *recv_counts,",
                "    const int *recv_displs,",
                "    const int32_t *int_row_ptr,",
                "    const int32_t *int_col_idx,",
                "    int64_t n_int_rows,",
                "    const int32_t *bnd_row_ptr,",
                "    const int32_t *bnd_col_idx,",
                "    int64_t n_bnd_rows,",
                f"    {dtype} *dst_int,",
                f"    {dtype} *dst_bnd",
                ") {",
                f"    size_t row_bytes = (size_t)row_width * sizeof({dtype});",
                f"    {dtype} *ext = ({dtype} *)malloc("
                "(size_t)(n_owned + n_ghosts) * row_bytes);",
                f"    {dtype} *send_buf = ({dtype} *)malloc("
                "(size_t)(total_send > 0 ? total_send : 1) * row_bytes);",
                "    if (!ext || !send_buf) {",
                "        free(ext); free(send_buf); return MPI_ERR_NO_MEM;",
                "    }",
                "    if (n_owned > 0) {",
                "        memcpy(ext, src_local, (size_t)n_owned * row_bytes);",
                "    }",
                "    /* Stage 1: Pack send buffer and post I_neighbor_alltoallv */",
                "    for (int i = 0; i < total_send; ++i) {",
                "        int32_t loc = send_local_idx[i];",
                "        memcpy(send_buf + (size_t)i * (size_t)row_width,",
                "               src_local + (size_t)loc * (size_t)row_width,",
                "               row_bytes);",
                "    }",
                "    MPI_Request req = MPI_REQUEST_NULL;",
                "    MPI_Ineighbor_alltoallv(",
                f"        send_buf, send_counts, send_displs, {mpi_dt},",
                "        ext + (size_t)n_owned * (size_t)row_width,",
                f"        recv_counts, recv_displs, {mpi_dt},",
                "        graph_comm, &req",
                "    );",
                "    /* Stage 2: Interior CSR rows concurrently with ghost transit */",
                "    if (n_int_rows > 0) {",
                "        kernel(int_row_ptr, int_col_idx, ext, dst_int, n_int_rows);",
                "    }",
                "    /* Stage 3: Wait for ghosts and execute boundary CSR rows */",
                "    MPI_Wait(&req, MPI_STATUS_IGNORE);",
                "    if (n_bnd_rows > 0) {",
                "        kernel(bnd_row_ptr, bnd_col_idx, ext, dst_bnd, n_bnd_rows);",
                "    }",
                "    free(send_buf);",
                "    free(ext);",
                "    return MPI_SUCCESS;",
                "}",
            ]
        )
        return "\n".join(lines) + "\n"

    per_flag = 1 if periodic else 0
    reduce_block = ""
    if reduce_op is not None:
        c_op = _c_mpi_reduce_op(reduce_op)
        reduce_block = (
            f"\n    /* Stage 4: Collective MPI_Allreduce ({reduce_op}) */\n"
            "    if (global_reduced != NULL) {\n"
            f"        {dtype} local_acc = 0;\n"
            "        for (int64_t i = 0; i < n_owned * row_width; ++i) {\n"
            "            local_acc += out_local[i];\n"
            "        }\n"
            f"        MPI_Allreduce(&local_acc, global_reduced, 1, {mpi_dt},\n"
            f"                      {c_op}, comm);\n"
            "    }"
        )

    lines.extend(
        [
            "",
            "typedef void (*loopty_stencil_kernel_fn)(",
            f"    const {dtype} *in_win,",
            f"    {dtype} *out_win,",
            "    int64_t win_len,",
            "    int64_t row_width",
            ");",
            "",
            f"int loopty_mpi_{resolved_name}_overlapped(",
            "    MPI_Comm comm,",
            "    loopty_stencil_kernel_fn kernel,",
            f"    const {dtype} *in_local,",
            f"    {dtype} *out_local,",
            "    int64_t n_owned,",
            "    int64_t row_width",
            (f",    {dtype} *global_reduced" if reduce_op is not None else ""),
            ") {",
            "    int rank = 0, comm_size = 1;",
            "    MPI_Comm_rank(comm, &rank);",
            "    MPI_Comm_size(comm, &comm_size);",
            f"    const int64_t h_lo = {h_lo};",
            f"    const int64_t h_hi = {h_hi};",
            f"    const int periodic = {per_flag};",
            "    if (n_owned <= 0) { return MPI_SUCCESS; }",
            "",
            "    const int has_left_peer = (comm_size > 1) && (periodic || rank > 0);",
            "    const int has_right_peer =",
            "        (comm_size > 1) && (periodic || rank + 1 < comm_size);",
            "    const int has_left = has_left_peer && (h_lo > 0);",
            "    const int has_right = has_right_peer && (h_hi > 0);",
            "    const int left_peer =",
            "        has_left_peer ? ((rank - 1 + comm_size) % comm_size)",
            "                      : MPI_PROC_NULL;",
            "    const int right_peer =",
            "        has_right_peer ? ((rank + 1) % comm_size) : MPI_PROC_NULL;",
            "    const int64_t left_ghost = has_left ? h_lo : 0;",
            "    const int64_t right_ghost = has_right ? h_hi : 0;",
            "    const int64_t ext_len = left_ghost + n_owned + right_ghost;",
            f"    const size_t row_bytes = (size_t)row_width * sizeof({dtype});",
            "",
            f"    {dtype} *ext_in = ({dtype} *)malloc((size_t)ext_len * row_bytes);",
            f"    {dtype} *tmp_out = ({dtype} *)malloc((size_t)ext_len * row_bytes);",
            "    if (!ext_in || !tmp_out) {",
            "        free(ext_in); free(tmp_out); return MPI_ERR_NO_MEM;",
            "    }",
            "    memcpy(ext_in + (size_t)left_ghost * (size_t)row_width,",
            "           in_local, (size_t)n_owned * row_bytes);",
            "",
            "    /* Stage 1: Post non-blocking MPI_Irecv / MPI_Isend for ghosts */",
            "    MPI_Request reqs[4];",
            "    int n_reqs = 0;",
            "    if (has_left) {",
            "        MPI_Irecv(ext_in, (int)(left_ghost * row_width),",
            f"                  {mpi_dt}, left_peer, 1001, comm, &reqs[n_reqs++]);",
            "    }",
            "    if (has_right) {",
            "        MPI_Irecv(",
            "            ext_in + (size_t)(left_ghost + n_owned) * (size_t)row_width,",
            f"            (int)(right_ghost * row_width), {mpi_dt},",
            "            right_peer, 1002, comm, &reqs[n_reqs++]",
            "        );",
            "    }",
            "    if (has_left_peer && h_hi > 0 && n_owned >= h_hi) {",
            "        MPI_Isend(in_local, (int)(h_hi * row_width),",
            f"                  {mpi_dt}, left_peer, 1002, comm, &reqs[n_reqs++]);",
            "    }",
            "    if (has_right_peer && h_lo > 0 && n_owned >= h_lo) {",
            "        MPI_Isend(",
            "            in_local + (size_t)(n_owned - h_lo) * (size_t)row_width,",
            f"            (int)(h_lo * row_width), {mpi_dt},",
            "            right_peer, 1001, comm, &reqs[n_reqs++]",
            "        );",
            "    }",
            "",
            "    /* Stage 2: Local interior subdomain while MPI is in flight */",
            "    const int64_t int_lo = has_left ? h_lo : 0;",
            "    const int64_t int_hi = n_owned - (has_right ? h_hi : 0);",
            "    if (int_lo < int_hi) {",
            "        kernel(in_local, tmp_out, n_owned, row_width);",
            "        memcpy(out_local + (size_t)int_lo * (size_t)row_width,",
            "               tmp_out + (size_t)int_lo * (size_t)row_width,",
            "               (size_t)(int_hi - int_lo) * row_bytes);",
            "    }",
            "",
            "    /* Stage 3: MPI_Waitall and execute boundary subdomains */",
            "    if (n_reqs > 0) {",
            "        MPI_Waitall(n_reqs, reqs, MPI_STATUSES_IGNORE);",
            "    }",
            "    if (int_lo >= int_hi) {",
            "        kernel(ext_in, tmp_out, ext_len, row_width);",
            "        memcpy(out_local,",
            "               tmp_out + (size_t)left_ghost * (size_t)row_width,",
            "               (size_t)n_owned * row_bytes);",
            "    } else {",
            "        if (int_lo > 0) {",
            "            const int64_t b_win = left_ghost + int_lo + h_hi;",
            "            kernel(ext_in, tmp_out, b_win, row_width);",
            "            memcpy(out_local,",
            "                   tmp_out + (size_t)left_ghost * (size_t)row_width,",
            "                   (size_t)int_lo * row_bytes);",
            "        }",
            "        if (int_hi < n_owned) {",
            "            const int64_t b_len = n_owned - int_hi;",
            "            const int64_t b_start = left_ghost + int_hi - h_lo;",
            "            const int64_t b_win = h_lo + b_len + right_ghost;",
            "            kernel(ext_in + (size_t)b_start * (size_t)row_width,",
            "                   tmp_out, b_win, row_width);",
            "            memcpy(out_local + (size_t)int_hi * (size_t)row_width,",
            "                   tmp_out + (size_t)h_lo * (size_t)row_width,",
            "                   (size_t)b_len * row_bytes);",
            "        }",
            "    }",
            reduce_block,
            "    free(tmp_out);",
            "    free(ext_in);",
            "    return MPI_SUCCESS;",
            "}",
        ]
    )
    # Remove any blank argument line if reduce_op is None.
    text = "\n".join(lines)
    text = text.replace("    int64_t row_width\n\n)", "    int64_t row_width\n)")
    return text + "\n"


# }}}


# {{{ Thin lazy re-exports from sibling module loopty.pipeline.mpi_nd

_MPI_ND_REEXPORTS = frozenset(
    {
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
    }
)


def __getattr__(name: str) -> Any:
    if name in _MPI_ND_REEXPORTS:
        import importlib

        mod = importlib.import_module("loopty.pipeline.mpi_nd")
        value = getattr(mod, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# }}}
