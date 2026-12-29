"""CPU deterministic and OpenCL/CUDA 3-stream async ring execution backends."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Mapping
from typing import TYPE_CHECKING, Any

from .helpers import (
    _dedup_events_local,
    _event_elapsed_ms,
    _normalize_checking_once_local,
    _normalize_wait_for_local,
    _shape_nbytes,
)
from .partition import ChunkPartition, ChunkSpec, OutOfCoreStats

if TYPE_CHECKING:
    import numpy as np


class _OutOfCoreRingMixin:
    """CPU and 3-stream async event-chained device ring execution loops."""

    # {{{ CPU / NumPy deterministic backend

    def _run_cpu(
        self,
        *,
        plan: ChunkPartition,
        inputs: Any,
        input_iter: Iterator[Mapping[str, Any]] | None,
        outputs: Mapping[str, Any] | None,
        halo_inputs: Mapping[str, Any] | None,
        output_specs: Mapping[str, tuple[tuple[int, ...], Any]] | None,
        output_sink: Callable[[ChunkSpec, Mapping[str, np.ndarray]], None] | None,
        base_fixed: dict[str, Any],
        fixed_vram_bytes: int,
        step_fn: Callable[[ChunkSpec], Mapping[str, Any]] | None,
        step_list: list[Mapping[str, Any]] | None,
        zero_outputs: bool,
    ) -> OutOfCoreStats:
        import numpy as np

        in_req, out_req = self._precompute_array_requirements(
            plan, inputs, halo_inputs, outputs, output_specs
        )
        if in_req or out_req:
            self._ensure_cpu_slots(in_req, out_req, fixed_vram_bytes)
        is_c_schedule = (
            getattr(self._runner, "target", None) == "c"
            and hasattr(self._runner, "launch")
            and callable(self._runner.launch)
        )
        total_h2d = total_d2h = 0
        h2d_ms = compute_ms = d2h_ms = 0.0
        t_wall_start = time.perf_counter()

        for c_idx, chunk in enumerate(plan.chunks):
            slot = c_idx % self._ring_depth
            t0 = time.perf_counter()
            streamed_in, passthrough = self._prepare_step_inputs(
                chunk, inputs, input_iter, halo_inputs
            )
            out_meta = self._output_shapes_and_dtypes(chunk, outputs, output_specs)
            lazy_in, lazy_out = self._lazy_slot_reqs(streamed_in, out_meta)
            if lazy_in or lazy_out:
                self._ensure_cpu_slots(lazy_in, lazy_out, fixed_vram_bytes)

            call_kwargs: dict[str, Any] = {**base_fixed, **passthrough}
            for name, host_arr in streamed_in.items():
                nb = host_arr.nbytes
                view = (
                    self._in_slots[name][slot][:nb]
                    .view(host_arr.dtype)
                    .reshape(host_arr.shape)
                )
                if nb > 0:
                    np.copyto(view, host_arr)
                    total_h2d += nb
                call_kwargs[name] = view
            h2d_ms += (time.perf_counter() - t0) * 1e3

            t1 = time.perf_counter()
            out_views: dict[str, np.ndarray] = {}
            for name, (shape, dt) in out_meta.items():
                nb = _shape_nbytes(shape, dt)
                out_view = self._out_slots[name][slot][:nb].view(dt).reshape(shape)
                if zero_outputs and nb > 0:
                    out_view.fill(0)
                out_views[name] = call_kwargs[name] = out_view
            occupied = set(streamed_in) | set(passthrough) | set(out_meta)
            call_kwargs.update(
                self._resolve_step_extra(c_idx, chunk, step_fn, step_list, occupied)
            )
            if is_c_schedule:
                self._runner.launch(None, **call_kwargs)
            else:
                result = self._runner(**call_kwargs)
                if result is not None and out_views:
                    if isinstance(result, Mapping):
                        for oname, oval in result.items():
                            if oname in out_views:
                                np.copyto(out_views[oname], np.asarray(oval))
                    elif len(out_views) == 1:
                        np.copyto(next(iter(out_views.values())), np.asarray(result))
            compute_ms += (time.perf_counter() - t1) * 1e3

            t2 = time.perf_counter()
            sink_payload = {} if output_sink is not None else None
            for name, out_view in out_views.items():
                total_d2h += out_view.nbytes
                if outputs is not None and name in outputs:
                    np.copyto(outputs[name][chunk.write_slice], out_view)
                if sink_payload is not None:
                    sink_payload[name] = out_view.copy()
            if output_sink is not None and sink_payload is not None:
                output_sink(chunk, sink_payload)
            d2h_ms += (time.perf_counter() - t2) * 1e3

        return self._build_stats(
            backend="cpu", plan=plan, total_h2d=total_h2d, total_d2h=total_d2h,
            fixed_vram_bytes=fixed_vram_bytes,
            wall_ms=(time.perf_counter() - t_wall_start) * 1e3,
            h2d_ms=h2d_ms, compute_ms=compute_ms, d2h_ms=d2h_ms,
        )

    # }}}

    # {{{ Unified OpenCL / CUDA 3-stream async event-chained ring backend

    def _run_device_ring(
        self,
        *,
        plan: ChunkPartition,
        inputs: Any,
        input_iter: Iterator[Mapping[str, Any]] | None,
        outputs: Mapping[str, Any] | None,
        halo_inputs: Mapping[str, Any] | None,
        output_specs: Mapping[str, tuple[tuple[int, ...], Any]] | None,
        output_sink: Callable[[ChunkSpec, Mapping[str, np.ndarray]], None] | None,
        base_fixed: dict[str, Any],
        fixed_vram_bytes: int,
        step_fn: Callable[[ChunkSpec], Mapping[str, Any]] | None,
        step_list: list[Mapping[str, Any]] | None,
        zero_outputs: bool,
        wait_for: Any,
        checking_once: Any = None,
        auto_events: bool = True,
    ) -> OutOfCoreStats:
        import numpy as np

        is_cl = self._backend == "opencl"
        once_key: tuple[str, ...] = ()
        init_wait = _normalize_wait_for_local(wait_for)
        if is_cl:
            from loopty.backends.compiled import _collect_arg_events
            from loopty.backends.device_contract import invalidate_checked

            once_key = (
                self._checking_once
                if checking_once is None
                else _normalize_checking_once_local(checking_once)
            )
            if auto_events and base_fixed:
                _collect_arg_events(base_fixed, init_wait)
        init_wait = _dedup_events_local(init_wait)

        def _wait_evs(evs: list[Any]) -> None:
            if not evs:
                return
            if is_cl:
                self._opencl_wait_events(evs)
            else:
                for ev in evs:
                    self._cuda_sync_event(ev)

        def _ensure_slots(ir: Mapping[str, int], orq: Mapping[str, int]) -> None:
            if is_cl:
                self._ensure_opencl_slots(ir, orq, fixed_vram_bytes)
            else:
                self._cuda_ensure_slots(ir, orq, fixed_vram_bytes)

        in_req, out_req = self._precompute_array_requirements(
            plan, inputs, halo_inputs, outputs, output_specs
        )
        if in_req or out_req:
            _ensure_slots(in_req, out_req)
        elif not is_cl:
            self._cuda_init_runtime()

        n_chunks, ring = len(plan.chunks), self._ring_depth
        separate_h2d = is_cl and self._h2d_queue is not self._compute_queue
        separate_d2h = is_cl and self._d2h_queue is not self._compute_queue

        compute_evs: list[Any] = [None] * n_chunks
        slot_h2d_evs: list[list[Any]] = [[] for _ in range(ring)]
        slot_d2h_evs: list[list[Any]] = [[] for _ in range(ring)]
        slot_commits: list[
            tuple[ChunkSpec, list[tuple[str, np.ndarray, np.ndarray | None]]] | None
        ] = [None] * ring
        all_h2d_evs: list[Any] = []
        all_d2h_evs: list[Any] = []
        total_h2d = total_d2h = 0
        host_h2d_ms = host_compute_ms = host_d2h_ms = 0.0

        def _commit_slot(slot_idx: int) -> None:
            _wait_evs(slot_d2h_evs[slot_idx])
            pending = slot_commits[slot_idx]
            if pending is not None:
                p_chunk, items = pending
                sink_map = {} if output_sink is not None else None
                for oname, stage_arr, dst_slice in items:
                    if is_cl and self._pinned:
                        _hb, mapped = self._pinned_out[oname][slot_idx]
                        src_view = (
                            mapped[: stage_arr.nbytes]
                            .view(stage_arr.dtype)
                            .reshape(stage_arr.shape)
                        )
                    else:
                        src_view = stage_arr
                    if dst_slice is not None:
                        np.copyto(dst_slice, src_view)
                    if sink_map is not None:
                        sink_map[oname] = src_view.copy()
                if output_sink is not None and sink_map is not None:
                    output_sink(p_chunk, sink_map)
                slot_commits[slot_idx] = None
            self._in_flight_d2h_refs[slot_idx] = []

        t_wall_start = time.perf_counter()
        for c, chunk in enumerate(plan.chunks):
            s = c % ring

            t_h0 = time.perf_counter()
            streamed_in, passthrough = self._prepare_step_inputs(
                chunk, inputs, input_iter, halo_inputs
            )
            out_meta = self._output_shapes_and_dtypes(chunk, outputs, output_specs)
            lazy_in, lazy_out = self._lazy_slot_reqs(streamed_in, out_meta)
            if lazy_in or lazy_out:
                if is_cl:
                    active_evs = _dedup_events_local(
                        [ev for evs in (*slot_h2d_evs, *slot_d2h_evs) for ev in evs]
                        + [e for e in compute_evs[max(0, c - ring) : c] if e]
                    )
                    _wait_evs(active_evs)
                for prev_c in range(max(0, c - ring), c):
                    r_i = prev_c % ring
                    if not is_cl:
                        _wait_evs(slot_h2d_evs[r_i])
                    if slot_commits[r_i] is not None or slot_d2h_evs[r_i]:
                        _commit_slot(r_i)
                        slot_d2h_evs[r_i] = []
                    slot_h2d_evs[r_i] = []
                    self._in_flight_h2d_refs[r_i] = []
                if not is_cl:
                    _wait_evs(compute_evs[max(0, c - ring) : c])
                _ensure_slots(lazy_in, lazy_out)

            if c >= ring and slot_h2d_evs[s]:
                _wait_evs(slot_h2d_evs[s])
                self._in_flight_h2d_refs[s] = []

            # Stage 1: H2D waits on Compute[c - R]
            h2d_wait: list[Any] = []
            if c >= ring:
                if compute_evs[c - ring] is not None:
                    h2d_wait.append(compute_evs[c - ring])
            elif init_wait:
                h2d_wait.extend(init_wait)
            h2d_wait = _dedup_events_local(h2d_wait)

            step_h2d_evs: list[Any] = []
            step_h2d_refs: list[Any] = []
            call_kwargs: dict[str, Any] = {**base_fixed, **passthrough}
            for arg_name, host_arr in streamed_in.items():
                if host_arr.nbytes > 0:
                    ev = (
                        self._opencl_enqueue_h2d(
                            arg_name, s, host_arr, h2d_wait, slot_h2d_evs[s]
                        )
                        if is_cl
                        else self._cuda_enqueue_h2d(arg_name, s, host_arr, h2d_wait)
                    )
                    if ev is not None:
                        step_h2d_evs.append(ev)
                        if is_cl:
                            all_h2d_evs.append(ev)
                    step_h2d_refs.append(host_arr)
                    total_h2d += host_arr.nbytes
                slot_buf = self._in_slots[arg_name][s]
                dev_view = (
                    self._opencl_make_device_view(
                        slot_buf, host_arr.shape, host_arr.dtype
                    )
                    if is_cl
                    else self._cuda_make_view(slot_buf, host_arr.shape, host_arr.dtype)
                )
                if is_cl and c >= ring and once_key != ():
                    invalidate_checked(dev_view)
                call_kwargs[arg_name] = dev_view

            if separate_h2d and step_h2d_evs and hasattr(self._h2d_queue, "flush"):
                self._h2d_queue.flush()
            self._in_flight_h2d_refs[s] = step_h2d_refs
            slot_h2d_evs[s] = step_h2d_evs
            host_h2d_ms += (time.perf_counter() - t_h0) * 1e3

            # Stage 2: Compute waits on [H2D[c], D2H[c - R], Compute[c - 1]?]
            t_c0 = time.perf_counter()
            compute_wait: list[Any] = list(step_h2d_evs)
            if init_wait and (
                c == 0 or (not self._serialize_compute and not step_h2d_evs)
            ):
                compute_wait.extend(init_wait)
            if c >= ring and slot_d2h_evs[s]:
                compute_wait.extend(slot_d2h_evs[s])
            if self._serialize_compute and c > 0 and compute_evs[c - 1] is not None:
                compute_wait.append(compute_evs[c - 1])

            occupied = set(streamed_in) | set(passthrough) | set(out_meta)
            extra = self._resolve_step_extra(c, chunk, step_fn, step_list, occupied)
            call_kwargs.update(extra)
            if is_cl and auto_events:
                if extra:
                    _collect_arg_events(extra, compute_wait)
                if passthrough:
                    _collect_arg_events(passthrough, compute_wait)
            compute_wait = _dedup_events_local(compute_wait)

            if is_cl:
                fill_evs: list[Any] = []
                for oname, (oshape, odtype) in out_meta.items():
                    oslot_buf = self._out_slots[oname][s]
                    onbytes = _shape_nbytes(oshape, odtype)
                    if zero_outputs and onbytes > 0:
                        fev = self._opencl_enqueue_fill_zero(
                            oslot_buf, onbytes, compute_wait
                        )
                        if fev is not None:
                            fill_evs.append(fev)
                    call_kwargs[oname] = self._opencl_make_device_view(
                        oslot_buf, oshape, odtype
                    )
                if fill_evs:
                    compute_wait = _dedup_events_local(fill_evs)
                launch_kw: dict[str, Any] = {"wait_for": compute_wait or None}
                if self._supports_checking_once and once_key != ():
                    launch_kw["checking_once"] = once_key
                if self._supports_auto_events:
                    launch_kw["auto_events"] = False
                compute_ev = self._runner.launch(
                    self._compute_queue, **launch_kw, **call_kwargs
                )
                if (separate_h2d or separate_d2h) and hasattr(
                    self._compute_queue, "flush"
                ):
                    self._compute_queue.flush()
            else:
                zero_views: list[Any] = []
                for oname, (oshape, odtype) in out_meta.items():
                    oview = self._cuda_make_view(
                        self._out_slots[oname][s], oshape, odtype
                    )
                    if zero_outputs:
                        zero_views.append(oview)
                    call_kwargs[oname] = oview
                compute_ev = self._cuda_launch(call_kwargs, compute_wait, zero_views)
            compute_evs[c] = compute_ev
            host_compute_ms += (time.perf_counter() - t_c0) * 1e3

            # Stage 3: D2H waits on Compute[c]
            t_d0 = time.perf_counter()
            if c >= ring and (slot_commits[s] is not None or slot_d2h_evs[s]):
                _commit_slot(s)
            d2h_wait = [compute_ev] if compute_ev is not None else []
            step_d2h_evs: list[Any] = []
            step_d2h_refs: list[Any] = []
            commit_items: list[tuple[str, np.ndarray, np.ndarray | None]] = []

            for oname, (oshape, odtype) in out_meta.items():
                onbytes = _shape_nbytes(oshape, odtype)
                dst_slice = (
                    outputs[oname][chunk.write_slice]
                    if outputs is not None and oname in outputs
                    else None
                )
                direct_dma = (
                    dst_slice is not None
                    and isinstance(dst_slice, np.ndarray)
                    and dst_slice.flags.c_contiguous
                    and dst_slice.flags.writeable
                    and (not is_cl or not self._pinned)
                    and output_sink is None
                )
                if direct_dma:
                    assert dst_slice is not None
                    dma_dst = dst_slice
                else:
                    dma_dst = np.empty(oshape, dtype=odtype)
                    commit_items.append((oname, dma_dst, dst_slice))
                if onbytes > 0:
                    d2h_ev = (
                        self._opencl_enqueue_d2h(oname, s, dma_dst, d2h_wait)
                        if is_cl
                        else self._cuda_enqueue_d2h(oname, s, dma_dst, d2h_wait)
                    )
                    if d2h_ev is not None:
                        step_d2h_evs.append(d2h_ev)
                        if is_cl:
                            all_d2h_evs.append(d2h_ev)
                    step_d2h_refs.append(dma_dst)
                    total_d2h += onbytes

            if separate_d2h and step_d2h_evs and hasattr(self._d2h_queue, "flush"):
                self._d2h_queue.flush()
            slot_d2h_evs[s] = step_d2h_evs
            self._in_flight_d2h_refs[s] = step_d2h_refs
            slot_commits[s] = (chunk, commit_items) if commit_items else None
            host_d2h_ms += (time.perf_counter() - t_d0) * 1e3

        for c in range(max(0, n_chunks - ring), n_chunks):
            _commit_slot(c % ring)
        if is_cl:
            final_evs = _dedup_events_local(
                [ev for evs in slot_d2h_evs for ev in evs] + [compute_evs[-1]]
            )
            _wait_evs(final_evs)
            self._last_event = all_d2h_evs[-1] if all_d2h_evs else compute_evs[-1]
        else:
            self._cuda_sync_event(compute_evs[-1])
            last_slot_d2h = slot_d2h_evs[(n_chunks - 1) % ring]
            self._last_event = last_slot_d2h[-1] if last_slot_d2h else compute_evs[-1]
        self._in_flight_h2d_refs = [[] for _ in range(ring)]
        self._in_flight_d2h_refs = [[] for _ in range(ring)]

        wall_ms = (time.perf_counter() - t_wall_start) * 1e3
        if is_cl:
            def _prof_sum(evs: list[Any], fallback: float) -> float:
                ts = [t for e in evs if (t := _event_elapsed_ms(e)) is not None]
                return sum(ts) if ts else fallback

            h2d_ms = _prof_sum(all_h2d_evs, host_h2d_ms)
            compute_ms = _prof_sum(compute_evs, host_compute_ms)
            d2h_ms = _prof_sum(all_d2h_evs, host_d2h_ms)
        else:
            h2d_ms, compute_ms, d2h_ms = host_h2d_ms, host_compute_ms, host_d2h_ms

        return self._build_stats(
            backend=self._backend, plan=plan, total_h2d=total_h2d, total_d2h=total_d2h,
            fixed_vram_bytes=fixed_vram_bytes, wall_ms=wall_ms,
            h2d_ms=h2d_ms, compute_ms=compute_ms, d2h_ms=d2h_ms,
        )

    # }}}
