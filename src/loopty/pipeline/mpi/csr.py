"""Irregular CSR halo partitioning and verification (FMM List-1/List-2 collars)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from loopty.pipeline.mpi.partition import (
    _isl_sample_int,
    _make_ledger_fact,
    _verify_owned_partition_only,
    compute_halo_regions,
)
from loopty.pipeline.mpi.types import (
    CSRHaloPlan,
    CSRNeighborExchange,
    CSRRankHalo,
    DomainPartition,
    MPIPartitionError,
    _require_int,
)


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
