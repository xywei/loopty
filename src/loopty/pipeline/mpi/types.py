"""Core MPI domain, halo, CSR, exception, and telemetry data structures."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar, overload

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


class MPIPartitionError(ValueError):
    """Raised when MPI domain, interior/boundary, or halo verification fails."""


class MPICommError(RuntimeError):
    """Raised on MPI communicator, backend, or collective protocol errors."""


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
