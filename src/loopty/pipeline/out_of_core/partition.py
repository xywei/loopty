"""Checked chunk & halo partitioning (ISL + exact interval fallback) and stats."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any, overload


def _require_int(value: Any, name: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


class VRAMBudgetExceeded(MemoryError, ValueError):
    """Raised when the fixed-VRAM ring arena would exceed ``max_vram_bytes``."""


@dataclass(frozen=True)
class ChunkSpec:
    """Specification for one out-of-core chunk along a 1D/Morton domain."""

    chunk_id: int
    write_start: int
    write_end: int
    read_start: int | None = None
    read_end: int | None = None
    halo_indices: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        cid = _require_int(self.chunk_id, "chunk_id", minimum=0)
        ws = _require_int(self.write_start, "write_start", minimum=0)
        we = _require_int(self.write_end, "write_end", minimum=0)
        rs = ws if self.read_start is None else _require_int(
            self.read_start, "read_start", minimum=0
        )
        re = we if self.read_end is None else _require_int(
            self.read_end, "read_end", minimum=0
        )
        if ws >= we:
            raise ValueError(
                f"chunk {cid}: empty or inverted write range [{ws}, {we})"
            )
        if rs > ws or re < we:
            raise ValueError(
                f"chunk {cid}: read window [{rs}, {re}) must contain "
                f"write range [{ws}, {we})"
            )
        object.__setattr__(self, "chunk_id", cid)
        object.__setattr__(self, "write_start", ws)
        object.__setattr__(self, "write_end", we)
        object.__setattr__(self, "read_start", rs)
        object.__setattr__(self, "read_end", re)
        if self.halo_indices is not None:
            object.__setattr__(
                self,
                "halo_indices",
                tuple(
                    _require_int(idx, f"chunk {cid} halo_indices", minimum=0)
                    for idx in self.halo_indices
                ),
            )

    @property
    def write_slice(self) -> slice:
        return slice(self.write_start, self.write_end)

    @property
    def read_slice(self) -> slice:
        assert self.read_start is not None and self.read_end is not None
        return slice(self.read_start, self.read_end)

    @property
    def write_len(self) -> int:
        return self.write_end - self.write_start

    @property
    def read_len(self) -> int:
        assert self.read_start is not None and self.read_end is not None
        return self.read_end - self.read_start

    @property
    def left_halo(self) -> int:
        assert self.read_start is not None
        return self.write_start - self.read_start

    @property
    def right_halo(self) -> int:
        assert self.read_end is not None
        return self.read_end - self.write_end

    @property
    def write_offset(self) -> int:
        return self.left_halo


@dataclass(frozen=True)
class ChunkPartition(Sequence[ChunkSpec]):
    """Verified chunk partition paired with its ledger proof ``fact``."""

    chunks: tuple[ChunkSpec, ...]
    total_size: int
    fact: Any

    @overload
    def __getitem__(self, index: int) -> ChunkSpec: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[ChunkSpec, ...]: ...

    def __getitem__(self, index: int | slice) -> ChunkSpec | tuple[ChunkSpec, ...]:
        return self.chunks[index]

    def __len__(self) -> int:
        return len(self.chunks)

    def __iter__(self) -> Iterator[ChunkSpec]:
        return iter(self.chunks)

    @property
    def verifier(self) -> str:
        prov = getattr(self.fact, "provenance", {})
        return str(prov.get("verifier", getattr(self.fact, "decided_by", "unknown")))


@dataclass(frozen=True)
class OutOfCoreStats:
    """Roofline latency-hiding telemetry from an out-of-core streaming run."""

    total_h2d_bytes: int
    total_d2h_bytes: int
    peak_vram_bytes: int
    n_chunks: int
    wall_ms: float
    achieved_effective_gbs: float
    overlap_efficiency: float
    ring_depth: int = 3
    backend: str = "cpu"
    h2d_ms: float = 0.0
    compute_ms: float = 0.0
    d2h_ms: float = 0.0
    partition_fact: Any = None


def _compute_overlap_efficiency(
    wall_ms: float, h2d_ms: float, compute_ms: float, d2h_ms: float, ring_depth: int
) -> float:
    if wall_ms <= 0.0 or ring_depth <= 1:
        return 0.0
    serial_ms = h2d_ms + compute_ms + d2h_ms
    hideable_ms = serial_ms - max(h2d_ms, compute_ms, d2h_ms)
    if hideable_ms <= 0.0:
        return 0.0
    return min(1.0, max(0.0, serial_ms - wall_ms) / hideable_ms)


def _compute_effective_gbs(h2d: int, d2h: int, wall_ms: float) -> float:
    total = h2d + d2h
    return 0.0 if (wall_ms <= 0.0 or total <= 0) else total / (wall_ms * 1e6)


# {{{ Checked chunk & halo partitioning (ISL + exact interval fallback)


def _validate_chunk_bounds(chunk: ChunkSpec, total_size: int) -> None:
    rs, re = chunk.read_start, chunk.read_end
    assert rs is not None and re is not None
    if rs < 0 or re > total_size:
        raise ValueError(
            f"chunk {chunk.chunk_id}: read window [{rs}, {re}) exceeds "
            f"domain [0, {total_size})"
        )
    if chunk.halo_indices is not None:
        for idx in chunk.halo_indices:
            if idx < 0 or idx >= total_size:
                raise ValueError(
                    f"chunk {chunk.chunk_id}: halo index {idx} out of "
                    f"domain [0, {total_size})"
                )


def _verify_partition_isl(chunks: tuple[ChunkSpec, ...], total_size: int) -> None:
    import islpy as isl

    if total_size == 0:
        if chunks:
            raise ValueError(
                f"expected 0 chunks for empty domain [0, 0), got {len(chunks)}"
            )
        return

    domain = isl.Set(f"{{ [x] : 0 <= x < {total_size} }}")
    covered = isl.Set.empty(domain.space)
    ordered = sorted(chunks, key=lambda c: (c.write_start, c.write_end, c.chunk_id))

    for chunk in ordered:
        _validate_chunk_bounds(chunk, total_size)
        chunk_set = isl.Set(
            f"{{ [x] : {chunk.write_start} <= x < {chunk.write_end} }}"
        )
        if not chunk_set.is_subset(domain):
            raise ValueError(
                f"chunk {chunk.chunk_id}: write range "
                f"[{chunk.write_start}, {chunk.write_end}) exceeds "
                f"domain [0, {total_size})"
            )
        overlap = covered.intersect(chunk_set)
        if not overlap.is_empty():
            pt = overlap.sample_point()
            witness = int(pt.get_coordinate_val(isl.dim_type.set, 0).to_python())
            other_cid = next(
                (
                    c.chunk_id
                    for c in ordered
                    if c is not chunk and c.write_start <= witness < c.write_end
                ),
                None,
            )
            pair = (
                f"chunks {other_cid} and {chunk.chunk_id}"
                if other_cid is not None
                else f"chunk {chunk.chunk_id}"
            )
            raise ValueError(
                f"overlapping output write ranges between {pair}: "
                f"concurrent D2H write hazard at index {witness}"
            )
        covered = covered.union(chunk_set).coalesce()

    if not covered.is_equal(domain):
        missing = domain.subtract(covered)
        if not missing.is_empty():
            pt = missing.sample_point()
            witness = int(pt.get_coordinate_val(isl.dim_type.set, 0).to_python())
            raise ValueError(
                f"chunk write ranges do not cover [0, {total_size}): "
                f"uncovered index witness {witness}"
            )
        extra = covered.subtract(domain)
        witness = int(
            extra.sample_point().get_coordinate_val(isl.dim_type.set, 0).to_python()
        )
        raise ValueError(
            f"chunk write ranges extend beyond [0, {total_size}): "
            f"out-of-bounds witness {witness}"
        )


def _verify_partition_interval(chunks: tuple[ChunkSpec, ...], total_size: int) -> None:
    if total_size == 0:
        if chunks:
            raise ValueError(
                f"expected 0 chunks for empty domain [0, 0), got {len(chunks)}"
            )
        return
    if not chunks:
        raise ValueError(
            f"chunk write ranges do not cover [0, {total_size}): "
            "uncovered index witness 0"
        )
    ordered = sorted(chunks, key=lambda c: (c.write_start, c.write_end, c.chunk_id))
    cursor, prev_cid = 0, None
    for chunk in ordered:
        _validate_chunk_bounds(chunk, total_size)
        if chunk.write_start < 0 or chunk.write_end > total_size:
            raise ValueError(
                f"chunk {chunk.chunk_id}: write range "
                f"[{chunk.write_start}, {chunk.write_end}) exceeds "
                f"domain [0, {total_size})"
            )
        if chunk.write_start < cursor:
            pair = (
                f"chunks {prev_cid} and {chunk.chunk_id}"
                if prev_cid is not None
                else f"chunk {chunk.chunk_id}"
            )
            raise ValueError(
                f"overlapping output write ranges between {pair}: "
                f"concurrent D2H write hazard at index {chunk.write_start}"
            )
        if chunk.write_start > cursor:
            raise ValueError(
                f"chunk write ranges do not cover [0, {total_size}): "
                f"uncovered index witness {cursor}"
            )
        cursor, prev_cid = chunk.write_end, chunk.chunk_id
    if cursor != total_size:
        raise ValueError(
            f"chunk write ranges do not cover [0, {total_size}): "
            f"uncovered index witness {cursor}"
        )


def verify_partition(
    chunks: Sequence[ChunkSpec],
    total_size: int,
    *,
    owner: str = "out_of_core",
    use_isl: bool = True,
) -> Any:
    """Verify disjointness & full coverage of ``chunks`` over ``[0, total_size)``."""
    from lanky.ledger import Fact, Status, fact_id

    n = _require_int(total_size, "total_size", minimum=0)
    chunk_tuple = tuple(chunks)
    for idx, item in enumerate(chunk_tuple):
        if not isinstance(item, ChunkSpec):
            raise TypeError(
                f"chunks[{idx}] must be a ChunkSpec, got {type(item).__name__}"
            )

    used_isl = False
    if use_isl:
        try:
            import islpy  # noqa: F401
        except ImportError:
            used_isl = False
        else:
            used_isl = True
    (_verify_partition_isl if used_isl else _verify_partition_interval)(chunk_tuple, n)

    verifier = "isl" if used_isl else "interval_arithmetic"
    return Fact(
        id=fact_id(
            "out-of-core-partition", owner, detail=f"N={n}:chunks={len(chunk_tuple)}"
        ),
        kind="out-of-core-partition",
        statement=(
            f"{owner}: {len(chunk_tuple)} chunk write range(s) form an exact "
            f"disjoint partition of [0, {n}) (race-free D2H)"
        ),
        term=None,
        status=Status.DECIDED,
        decided_by=verifier,
        provenance={
            "total_size": n,
            "n_chunks": len(chunk_tuple),
            "verifier": verifier,
            "disjoint": True,
            "full_coverage": True,
            "max_write_len": max((c.write_len for c in chunk_tuple), default=0),
            "max_read_len": max((c.read_len for c in chunk_tuple), default=0),
            "has_halos": any(
                c.left_halo > 0 or c.right_halo > 0 or bool(c.halo_indices)
                for c in chunk_tuple
            ),
        },
        owner=owner,
    )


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


def partition_chunks(
    total_size: int,
    *,
    chunk_size: int | None = None,
    chunk_ranges: Sequence[tuple[int, int]] | None = None,
    halo: int | tuple[int, int] = 0,
    halo_indices: Sequence[Sequence[int]]
    | Callable[[int, int, int], Sequence[int]]
    | None = None,
    max_vram_bytes: int | None = None,
    bytes_per_element: int | None = None,
    input_bytes_per_element: int | None = None,
    output_bytes_per_element: int | None = None,
    ring_depth: int = 3,
    fixed_vram_bytes: int = 0,
    owner: str = "out_of_core",
    use_isl: bool = True,
) -> ChunkPartition:
    """Partition ``[0, total_size)`` into verified disjoint write chunks with halos."""
    n = _require_int(total_size, "total_size", minimum=0)
    left_h, right_h = _normalize_halo(halo)
    depth = _require_int(ring_depth, "ring_depth", minimum=1)
    fixed_bytes = _require_int(fixed_vram_bytes, "fixed_vram_bytes", minimum=0)

    if chunk_size is not None and chunk_ranges is not None:
        raise ValueError("pass either chunk_size or chunk_ranges, not both")

    if n == 0:
        if chunk_ranges:
            raise ValueError(
                f"expected 0 chunk_ranges for empty domain [0, 0), "
                f"got {len(chunk_ranges)}"
            )
        return ChunkPartition(
            chunks=(),
            total_size=0,
            fact=verify_partition((), 0, owner=owner, use_isl=use_isl),
        )

    ranges: list[tuple[int, int]]
    if chunk_ranges is not None:
        ranges = []
        for idx, pair in enumerate(chunk_ranges):
            if not isinstance(pair, tuple | list) or len(pair) != 2:
                raise TypeError(
                    f"chunk_ranges[{idx}] must be a (start, end) pair, got {pair!r}"
                )
            ranges.append(
                (
                    _require_int(pair[0], f"chunk_ranges[{idx}][0]", minimum=0),
                    _require_int(pair[1], f"chunk_ranges[{idx}][1]", minimum=0),
                )
            )
    else:
        if chunk_size is not None:
            resolved_cs = _require_int(chunk_size, "chunk_size", minimum=1)
        elif max_vram_bytes is not None:
            cap = _require_int(max_vram_bytes, "max_vram_bytes", minimum=1)
            in_bpe = (
                _require_int(
                    input_bytes_per_element, "input_bytes_per_element", minimum=0
                )
                if input_bytes_per_element is not None
                else None
            )
            out_bpe = (
                _require_int(
                    output_bytes_per_element, "output_bytes_per_element", minimum=0
                )
                if output_bytes_per_element is not None
                else None
            )
            if in_bpe is None and out_bpe is None:
                if bytes_per_element is None:
                    raise ValueError(
                        "auto-sizing chunks from max_vram_bytes requires "
                        "bytes_per_element (or input/output_bytes_per_element)"
                    )
                in_bpe = _require_int(
                    bytes_per_element, "bytes_per_element", minimum=1
                )
                out_bpe = 0
            else:
                in_bpe, out_bpe = in_bpe or 0, out_bpe or 0
                if in_bpe + out_bpe <= 0:
                    raise ValueError(
                        "input_bytes_per_element + output_bytes_per_element "
                        "must be > 0"
                    )
            slot_budget = (cap - fixed_bytes) // depth
            halo_overhead = (left_h + right_h) * in_bpe
            denom = in_bpe + out_bpe
            if slot_budget <= halo_overhead or (slot_budget - halo_overhead) < denom:
                raise VRAMBudgetExceeded(
                    f"max_vram_bytes={cap} (fixed={fixed_bytes}, "
                    f"ring_depth={depth}, slot_budget={slot_budget}) is too "
                    f"small for even 1 element with halo=({left_h}, {right_h}) "
                    f"and bytes_per_element=({in_bpe} in, {out_bpe} out)"
                )
            resolved_cs = min(n, (slot_budget - halo_overhead) // denom)
        else:
            resolved_cs = n
        ranges = [(s, min(n, s + resolved_cs)) for s in range(0, n, resolved_cs)]

    halo_seq: Sequence[Sequence[int]] | None = None
    halo_fn: Callable[[int, int, int], Sequence[int]] | None = None
    if halo_indices is not None:
        if callable(halo_indices):
            halo_fn = halo_indices
        else:
            halo_seq = halo_indices
            if len(halo_seq) != len(ranges):
                raise ValueError(
                    f"halo_indices length ({len(halo_seq)}) must match "
                    f"number of chunks ({len(ranges)})"
                )

    chunk_tuple = tuple(
        ChunkSpec(
            chunk_id=cid,
            write_start=ws,
            write_end=we,
            read_start=max(0, ws - left_h),
            read_end=min(n, we + right_h),
            halo_indices=(
                tuple(halo_fn(cid, ws, we))
                if halo_fn is not None
                else (tuple(halo_seq[cid]) if halo_seq is not None else None)
            ),
        )
        for cid, (ws, we) in enumerate(ranges)
    )
    return ChunkPartition(
        chunks=chunk_tuple,
        total_size=n,
        fact=verify_partition(chunk_tuple, n, owner=owner, use_isl=use_isl),
    )


# }}}
