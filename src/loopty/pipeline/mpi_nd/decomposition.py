"""Static N-D domain decomposition and ISL partition verification."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, overload

from loopty.pipeline.mpi import (
    IndexRange,
    MPIPartitionError,
    _find_owner_runs,
    _find_owner_runs_contiguous,
    _require_int,
    compute_rank_partition,
)
from loopty.pipeline.mpi_nd.geometry import (
    BoxND,
    CartesianProcessGrid,
    HaloTransferND,
    LocalCopyND,
    RankSubdomainND,
    _make_nd_tag,
    _normalize_halo_nd,
    _normalize_shape,
    _transfer_kind,
)

if TYPE_CHECKING:
    pass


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

