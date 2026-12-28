"""Static MPI domain & halo partitioner with ISL and interval verification."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from loopty.pipeline.mpi.types import (
    DomainPartition,
    IndexRange,
    MPIPartitionError,
    RankSubdomain,
    RecvDescriptor,
    SendDescriptor,
    _make_halo_tag,
    _normalize_halo,
    _require_int,
)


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
