"""Multi-axis N-D non-blocking halo exchange and overlapped execution."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from loopty.pipeline.mpi import (
    LoopbackMPIComm as InProcessMPIComm,
)
from loopty.pipeline.mpi import (
    MPIPartitionError,
    MPIRequest,
    _compile_runner,
    _compute_overlap_ratio,
    _infer_output_names,
    _invoke_runner,
    _normalize_reduce_op,
    _reduction_identity,
    _require_int,
    auto_comm,
)
from loopty.pipeline.mpi_nd.collectives import DistributedReduction
from loopty.pipeline.mpi_nd.decomposition import DomainDecompositionND
from loopty.pipeline.mpi_nd.geometry import BoxND, HaloTransferND, MPIRunStatsND

if TYPE_CHECKING:
    import numpy as np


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
                    view = oarr[dst_slices]
                    if no_pad:
                        if view.flags.c_contiguous:
                            call_kw[oname] = view
                        else:
                            tmp = np.ascontiguousarray(view).copy()
                            call_kw[oname] = tmp
                            scratch_outs.append((oname, tmp))
                    else:
                        tmp = np.zeros(win_shape + tail, dtype=oarr.dtype)
                        core_slices = tuple(
                            slice(plo, plo + s)
                            for plo, s in zip(pad_lo, sub_shape, strict=True)
                        )
                        tmp[core_slices] = view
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
                        local_outputs[oname] = oarr.copy()
                    else:
                        local_outputs[oname] = np.ascontiguousarray(
                            oarr[sub.owned.slices]
                        ).copy()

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

