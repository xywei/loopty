"""Unified 3-queue / 3-stream triple-buffered ring engine and convenience entry."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from .backends import _OutOfCoreBackendsMixin
from .helpers import (
    _as_host_contiguous,
    _dedup_events_local,
    _device_nbytes,
    _is_array_like,
    _normalize_backend,
    _normalize_checking_once_local,
    _normalize_wait_for_local,
    _shape_nbytes,
    _spec_tail_nbytes,
    _tail_nbytes,
)
from .partition import (
    ChunkPartition,
    ChunkSpec,
    OutOfCoreStats,
    _compute_effective_gbs,
    _compute_overlap_efficiency,
    _require_int,
    partition_chunks,
    verify_partition,
)
from .ring import _OutOfCoreRingMixin

if TYPE_CHECKING:
    import numpy as np


# {{{ OutOfCoreStream: unified 3-queue / 3-stream triple-buffered ring engine


class OutOfCoreStream(_OutOfCoreBackendsMixin, _OutOfCoreRingMixin):
    """General-purpose 3-queue (``H2D || Compute || D2H``) out-of-core ring engine."""

    def __init__(
        self,
        runner: Any,
        *,
        backend: str | None = None,
        queue: Any = None,
        h2d_queue: Any = None,
        d2h_queue: Any = None,
        device: Any = 0,
        h2d_stream: Any = None,
        compute_stream: Any = None,
        d2h_stream: Any = None,
        ring_depth: int = 3,
        max_vram_bytes: int | None = None,
        pinned: bool = False,
        checking_once: Any = (),
        profile: bool = False,
        serialize_compute: bool = True,
    ) -> None:
        self._ring_depth = _require_int(ring_depth, "ring_depth", minimum=1)
        self._max_vram_bytes = (
            _require_int(max_vram_bytes, "max_vram_bytes", minimum=1)
            if max_vram_bytes is not None
            else None
        )
        self._pinned = bool(pinned)
        self._profile = bool(profile)
        self._serialize_compute = bool(serialize_compute)
        self._checking_once = _normalize_checking_once_local(checking_once)
        self._runner = runner
        self._backend = _normalize_backend(
            backend, runner, queue, h2d_queue, d2h_queue,
            compute_stream, h2d_stream, d2h_stream,
        )

        self._context: Any = None
        self._device: Any = device
        self._compute_queue: Any = None
        self._h2d_queue: Any = None
        self._d2h_queue: Any = None
        self._supports_checking_once = False
        self._supports_auto_events = False
        self._cuda_compute_stream: Any = None
        self._cuda_h2d_stream: Any = None
        self._cuda_d2h_stream: Any = None
        self._cuda_compiled: Any = None

        self._in_slots: dict[str, list[Any]] = {}
        self._in_nbytes: dict[str, int] = {}
        self._out_slots: dict[str, list[Any]] = {}
        self._out_nbytes: dict[str, int] = {}
        self._pinned_in: dict[str, list[tuple[Any, Any]]] = {}
        self._pinned_out: dict[str, list[tuple[Any, Any]]] = {}
        self._in_flight_h2d_refs: list[list[Any]] = [
            [] for _ in range(self._ring_depth)
        ]
        self._in_flight_d2h_refs: list[list[Any]] = [
            [] for _ in range(self._ring_depth)
        ]
        self._last_event: Any = None
        self._last_stats: OutOfCoreStats | None = None
        self._partition_fact: Any = None

        if self._backend == "opencl":
            self._init_opencl(runner, queue, h2d_queue, d2h_queue)
        elif self._backend == "cuda":
            self._init_cuda(runner, device, h2d_stream, compute_stream, d2h_stream)
        else:
            self._init_cpu(runner)


    # Public read-only properties
    backend = property(lambda self: self._backend)
    ring_depth = property(lambda self: self._ring_depth)
    max_vram_bytes = property(lambda self: self._max_vram_bytes)
    pinned = property(lambda self: self._pinned)
    queue = property(lambda self: self._compute_queue)
    compute_queue = property(lambda self: self._compute_queue)
    h2d_queue = property(lambda self: self._h2d_queue)
    d2h_queue = property(lambda self: self._d2h_queue)
    compute_stream = property(lambda self: self._cuda_compute_stream)
    h2d_stream = property(lambda self: self._cuda_h2d_stream)
    d2h_stream = property(lambda self: self._cuda_d2h_stream)
    last_event = property(lambda self: self._last_event)
    last_stats = property(lambda self: self._last_stats)
    partition_fact = property(lambda self: self._partition_fact)

    @property
    def allocated_slot_bytes(self) -> dict[str, int]:
        out = dict(self._in_nbytes)
        for name, nbytes in self._out_nbytes.items():
            out[name] = max(out.get(name, 0), nbytes)
        return out

    @property
    def allocated_vram_bytes(self) -> int:
        return (
            sum(self._in_nbytes.values()) + sum(self._out_nbytes.values())
        ) * self._ring_depth


    # {{{ Plan resolution, step preparation, and stats

    def _resolve_plan(
        self,
        chunks: ChunkPartition | Sequence[ChunkSpec] | None,
        total_size: int | None,
        chunk_size: int | None,
        halo: int | tuple[int, int],
        halo_indices: Any,
        inputs: Any,
        outputs: Mapping[str, Any] | None,
        output_specs: Mapping[str, tuple[tuple[int, ...], Any]] | None,
        fixed_vram_bytes: int,
        verify_chunks: bool,
        use_isl: bool,
        owner: str,
    ) -> ChunkPartition:
        array_inputs = (
            {k: v for k, v in inputs.items() if _is_array_like(v)}
            if isinstance(inputs, Mapping)
            else {}
        )
        array_outputs = (
            {k: v for k, v in outputs.items() if _is_array_like(v)}
            if isinstance(outputs, Mapping)
            else {}
        )
        inferred_n: int | None = (
            chunks.total_size if isinstance(chunks, ChunkPartition) else None
        )
        if total_size is not None:
            n_val = _require_int(total_size, "total_size", minimum=0)
            if inferred_n is not None and inferred_n != n_val:
                raise ValueError(
                    f"total_size ({n_val}) does not match "
                    f"ChunkPartition.total_size ({inferred_n})"
                )
            inferred_n = n_val
        for label, group in (("inputs", array_inputs), ("outputs", array_outputs)):
            for name, arr in group.items():
                if len(arr.shape) < 1:
                    raise ValueError(
                        f"{label}[{name!r}] must be at least 1-D, got shape {arr.shape}"
                    )
                axis0 = int(arr.shape[0])
                if inferred_n is None:
                    inferred_n = axis0
                elif axis0 != inferred_n:
                    raise ValueError(
                        f"{label}[{name!r}] axis-0 length ({axis0}) does not match "
                        f"domain total_size ({inferred_n})"
                    )
        if inferred_n is None and chunks is not None:
            inferred_n = max((c.write_end for c in tuple(chunks)), default=0)
        if inferred_n is None:
            raise ValueError(
                "total_size must be provided when inputs/outputs are not array-backed"
            )
        if isinstance(chunks, ChunkPartition):
            return chunks
        if chunks is not None:
            ct = tuple(chunks)
            fact = (
                verify_partition(ct, inferred_n, owner=owner, use_isl=use_isl)
                if verify_chunks
                else None
            )
            return ChunkPartition(chunks=ct, total_size=inferred_n, fact=fact)

        in_bpe = sum(_tail_nbytes(a.shape, a.dtype) for a in array_inputs.values())
        out_bpe = sum(_tail_nbytes(a.shape, a.dtype) for a in array_outputs.values())
        if output_specs:
            out_bpe += sum(
                _spec_tail_nbytes(ts, dt) for ts, dt in output_specs.values()
            )
        if (
            chunk_size is None
            and self._max_vram_bytes is not None
            and (in_bpe + out_bpe) > 0
        ):
            return partition_chunks(
                inferred_n, halo=halo, halo_indices=halo_indices,
                max_vram_bytes=self._max_vram_bytes, input_bytes_per_element=in_bpe,
                output_bytes_per_element=out_bpe, ring_depth=self._ring_depth,
                fixed_vram_bytes=fixed_vram_bytes, owner=owner, use_isl=use_isl,
            )
        return partition_chunks(
            inferred_n, chunk_size=chunk_size, halo=halo,
            halo_indices=halo_indices, owner=owner, use_isl=use_isl,
        )

    def _prepare_step_inputs(
        self,
        chunk: ChunkSpec,
        inputs: Any,
        input_iter: Iterator[Mapping[str, Any]] | None,
        halo_inputs: Mapping[str, Any] | None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        import numpy as np

        streamed: dict[str, np.ndarray] = {}
        passthrough: dict[str, Any] = {}
        if isinstance(inputs, Mapping):
            for name, val in inputs.items():
                if _is_array_like(val):
                    streamed[name] = _as_host_contiguous(val[chunk.read_slice])
                else:
                    passthrough[name] = val
        elif callable(inputs) or input_iter is not None:
            if callable(inputs):
                loaded = inputs(chunk)
                src_label = f"inputs({chunk.chunk_id})"
            else:
                try:
                    loaded = next(input_iter)  # type: ignore[arg-type]
                except StopIteration as exc:
                    raise ValueError(
                        f"inputs iterator exhausted early at chunk {chunk.chunk_id}"
                    ) from exc
                src_label = f"inputs item {chunk.chunk_id}"
            if not isinstance(loaded, Mapping):
                raise TypeError(
                    f"{src_label} must return a mapping, got {type(loaded).__name__}"
                )
            for name, val in loaded.items():
                if _is_array_like(val):
                    streamed[name] = _as_host_contiguous(val)
                else:
                    passthrough[name] = val

        if halo_inputs is not None:
            idx_arr = (
                np.asarray(chunk.halo_indices, dtype=np.intp)
                if chunk.halo_indices
                else np.empty((0,), dtype=np.intp)
            )
            for hname, harr in halo_inputs.items():
                if hname in streamed or hname in passthrough:
                    raise ValueError(
                        f"chunk {chunk.chunk_id}: argument {hname!r} provided "
                        "in both inputs and halo_inputs"
                    )
                streamed[hname] = (
                    np.empty((0, *harr.shape[1:]), dtype=harr.dtype)
                    if idx_arr.size == 0
                    else _as_host_contiguous(harr[idx_arr])
                )
        return streamed, passthrough

    def _resolve_step_extra(
        self,
        step_idx: int,
        chunk: ChunkSpec,
        step_fn: Callable[[ChunkSpec], Mapping[str, Any]] | None,
        step_list: list[Mapping[str, Any]] | None,
        occupied_names: set[str],
    ) -> dict[str, Any]:
        if step_fn is not None:
            extra, label = step_fn(chunk), f"step_kwargs(chunk {chunk.chunk_id})"
        elif step_list is not None:
            extra, label = step_list[step_idx], f"step_kwargs[{step_idx}]"
        else:
            return {}
        if not isinstance(extra, Mapping):
            raise TypeError(
                f"{label} must return a mapping, got {type(extra).__name__}"
            )
        if overlap := occupied_names.intersection(extra):
            raise ValueError(
                f"chunk {chunk.chunk_id}: argument {sorted(overlap)[0]!r} provided "
                "in both step_kwargs and inputs/outputs"
            )
        return dict(extra)

    def _output_shapes_and_dtypes(
        self,
        chunk: ChunkSpec,
        outputs: Mapping[str, Any] | None,
        output_specs: Mapping[str, tuple[tuple[int, ...], Any]] | None,
    ) -> dict[str, tuple[tuple[int, ...], Any]]:
        import numpy as np

        meta: dict[str, tuple[tuple[int, ...], Any]] = {}
        if outputs is not None:
            for name, arr in outputs.items():
                meta[name] = ((chunk.write_len, *arr.shape[1:]), np.dtype(arr.dtype))
        if output_specs is not None:
            for name, (tail_shape, dt) in output_specs.items():
                if name in meta:
                    raise ValueError(
                        f"argument {name!r} provided in both outputs and output_specs"
                    )
                meta[name] = ((chunk.write_len, *tail_shape), np.dtype(dt))
        return meta

    def _precompute_array_requirements(
        self,
        plan: ChunkPartition,
        inputs: Any,
        halo_inputs: Mapping[str, Any] | None,
        outputs: Mapping[str, Any] | None,
        output_specs: Mapping[str, tuple[tuple[int, ...], Any]] | None,
    ) -> tuple[dict[str, int], dict[str, int]]:
        max_read = max((c.read_len for c in plan.chunks), default=0)
        max_write = max((c.write_len for c in plan.chunks), default=0)
        max_halo = max(
            (len(c.halo_indices) if c.halo_indices else 0 for c in plan.chunks),
            default=0,
        )
        in_req: dict[str, int] = {}
        if isinstance(inputs, Mapping):
            for name, val in inputs.items():
                if _is_array_like(val):
                    in_req[name] = max_read * _tail_nbytes(val.shape, val.dtype)
        if halo_inputs is not None:
            for hname, harr in halo_inputs.items():
                in_req[hname] = max_halo * _tail_nbytes(harr.shape, harr.dtype)
        out_req: dict[str, int] = {}
        if outputs is not None:
            for name, arr in outputs.items():
                out_req[name] = max_write * _tail_nbytes(arr.shape, arr.dtype)
        if output_specs is not None:
            for name, (ts, dt) in output_specs.items():
                out_req[name] = max_write * _spec_tail_nbytes(ts, dt)
        return in_req, out_req

    def _lazy_slot_reqs(
        self,
        streamed_in: Mapping[str, np.ndarray],
        out_meta: Mapping[str, tuple[tuple[int, ...], Any]],
    ) -> tuple[dict[str, int], dict[str, int]]:
        lazy_in = {
            k: arr.nbytes
            for k, arr in streamed_in.items()
            if self._in_nbytes.get(k, -1) < arr.nbytes or k not in self._in_slots
        }
        lazy_out: dict[str, int] = {}
        for k, (sh, dt) in out_meta.items():
            nb = _shape_nbytes(sh, dt)
            if self._out_nbytes.get(k, -1) < nb or k not in self._out_slots:
                lazy_out[k] = nb
        return lazy_in, lazy_out

    def _build_stats(
        self,
        *,
        backend: str,
        plan: ChunkPartition,
        total_h2d: int,
        total_d2h: int,
        fixed_vram_bytes: int,
        wall_ms: float,
        h2d_ms: float,
        compute_ms: float,
        d2h_ms: float,
    ) -> OutOfCoreStats:
        return OutOfCoreStats(
            total_h2d_bytes=total_h2d,
            total_d2h_bytes=total_d2h,
            peak_vram_bytes=self.allocated_vram_bytes + fixed_vram_bytes,
            n_chunks=len(plan.chunks),
            wall_ms=wall_ms,
            achieved_effective_gbs=_compute_effective_gbs(
                total_h2d, total_d2h, wall_ms
            ),
            overlap_efficiency=_compute_overlap_efficiency(
                wall_ms, h2d_ms, compute_ms, d2h_ms, self._ring_depth
            ),
            ring_depth=self._ring_depth,
            backend=backend,
            h2d_ms=h2d_ms,
            compute_ms=compute_ms,
            d2h_ms=d2h_ms,
            partition_fact=plan.fact,
        )

    def run(
        self,
        chunks: ChunkPartition | Sequence[ChunkSpec] | None = None,
        *,
        total_size: int | None = None,
        chunk_size: int | None = None,
        halo: int | tuple[int, int] = 0,
        halo_indices: Sequence[Sequence[int]]
        | Callable[[int, int, int], Sequence[int]]
        | None = None,
        inputs: Mapping[str, Any]
        | Callable[[ChunkSpec], Mapping[str, Any]]
        | Iterable[Mapping[str, Any]]
        | None = None,
        outputs: Mapping[str, Any] | None = None,
        halo_inputs: Mapping[str, Any] | None = None,
        output_specs: Mapping[str, tuple[tuple[int, ...], Any]] | None = None,
        output_sink: Callable[[ChunkSpec, Mapping[str, np.ndarray]], None]
        | None = None,
        fixed_kwargs: Mapping[str, Any] | None = None,
        step_kwargs: Sequence[Mapping[str, Any]]
        | Callable[[ChunkSpec], Mapping[str, Any]]
        | None = None,
        zero_outputs: bool = False,
        wait_for: Any = (),
        checking_once: Any = None,
        auto_events: bool = True,
        verify_chunks: bool = True,
        use_isl: bool = True,
        owner: str = "out_of_core",
    ) -> OutOfCoreStats:
        """Stream all chunks through the 3-stage ring and return stats."""
        base_fixed = dict(fixed_kwargs) if fixed_kwargs is not None else {}
        fixed_vram_bytes = sum(_device_nbytes(v) for v in base_fixed.values())
        plan = self._resolve_plan(
            chunks=chunks, total_size=total_size, chunk_size=chunk_size, halo=halo,
            halo_indices=halo_indices, inputs=inputs, outputs=outputs,
            output_specs=output_specs, fixed_vram_bytes=fixed_vram_bytes,
            verify_chunks=verify_chunks, use_isl=use_isl, owner=owner,
        )
        self._partition_fact = plan.fact
        n_chunks = len(plan.chunks)

        step_list: list[Mapping[str, Any]] | None = None
        step_fn: Callable[[ChunkSpec], Mapping[str, Any]] | None = None
        if step_kwargs is not None:
            if callable(step_kwargs):
                step_fn = step_kwargs
            else:
                step_list = list(step_kwargs)
                if len(step_list) != n_chunks:
                    raise ValueError(
                        f"step_kwargs length ({len(step_list)}) must match "
                        f"number of chunks ({n_chunks})"
                    )
        if output_specs is not None and output_sink is None:
            raise ValueError("output_specs requires an output_sink callback")

        if n_chunks == 0:
            if self._backend == "opencl":
                init_wait = _dedup_events_local(_normalize_wait_for_local(wait_for))
                self._last_event = self._opencl_enqueue_marker(init_wait)
            stats = self._build_stats(
                backend=self._backend, plan=plan, total_h2d=0, total_d2h=0,
                fixed_vram_bytes=fixed_vram_bytes, wall_ms=0.0,
                h2d_ms=0.0, compute_ms=0.0, d2h_ms=0.0,
            )
            self._last_stats = stats
            return stats

        input_iter = (
            iter(inputs)
            if (
                inputs is not None
                and not isinstance(inputs, Mapping)
                and not callable(inputs)
            )
            else None
        )
        common = dict(
            plan=plan, inputs=inputs, input_iter=input_iter, outputs=outputs,
            halo_inputs=halo_inputs, output_specs=output_specs,
            output_sink=output_sink, base_fixed=base_fixed,
            fixed_vram_bytes=fixed_vram_bytes, step_fn=step_fn,
            step_list=step_list, zero_outputs=zero_outputs,
        )
        if self._backend == "cpu":
            stats = self._run_cpu(**common)
        else:
            stats = self._run_device_ring(
                **common,
                wait_for=wait_for,
                checking_once=checking_once,
                auto_events=auto_events,
            )
        self._last_stats = stats
        return stats



def stream_out_of_core(
    runner: Any,
    chunks: ChunkPartition | Sequence[ChunkSpec] | None = None,
    *,
    backend: str | None = None,
    queue: Any = None,
    h2d_queue: Any = None,
    d2h_queue: Any = None,
    device: Any = 0,
    h2d_stream: Any = None,
    compute_stream: Any = None,
    d2h_stream: Any = None,
    ring_depth: int = 3,
    max_vram_bytes: int | None = None,
    pinned: bool = False,
    checking_once: Any = (),
    profile: bool = False,
    serialize_compute: bool = True,
    total_size: int | None = None,
    chunk_size: int | None = None,
    halo: int | tuple[int, int] = 0,
    halo_indices: Sequence[Sequence[int]]
    | Callable[[int, int, int], Sequence[int]]
    | None = None,
    inputs: Mapping[str, Any]
    | Callable[[ChunkSpec], Mapping[str, Any]]
    | Iterable[Mapping[str, Any]]
    | None = None,
    outputs: Mapping[str, Any] | None = None,
    halo_inputs: Mapping[str, Any] | None = None,
    output_specs: Mapping[str, tuple[tuple[int, ...], Any]] | None = None,
    output_sink: Callable[[ChunkSpec, Mapping[str, np.ndarray]], None] | None = None,
    fixed_kwargs: Mapping[str, Any] | None = None,
    step_kwargs: Sequence[Mapping[str, Any]]
    | Callable[[ChunkSpec], Mapping[str, Any]]
    | None = None,
    zero_outputs: bool = False,
    wait_for: Any = (),
    auto_events: bool = True,
    verify_chunks: bool = True,
    use_isl: bool = True,
    owner: str = "out_of_core",
) -> OutOfCoreStats:
    """One-shot convenience wrapper around :class:`OutOfCoreStream`."""
    stream = OutOfCoreStream(
        runner, backend=backend, queue=queue, h2d_queue=h2d_queue,
        d2h_queue=d2h_queue, device=device, h2d_stream=h2d_stream,
        compute_stream=compute_stream, d2h_stream=d2h_stream,
        ring_depth=ring_depth, max_vram_bytes=max_vram_bytes, pinned=pinned,
        checking_once=checking_once, profile=profile,
        serialize_compute=serialize_compute,
    )
    return stream.run(
        chunks, total_size=total_size, chunk_size=chunk_size, halo=halo,
        halo_indices=halo_indices, inputs=inputs, outputs=outputs,
        halo_inputs=halo_inputs, output_specs=output_specs,
        output_sink=output_sink, fixed_kwargs=fixed_kwargs,
        step_kwargs=step_kwargs, zero_outputs=zero_outputs, wait_for=wait_for,
        checking_once=checking_once, auto_events=auto_events,
        verify_chunks=verify_chunks, use_isl=use_isl, owner=owner,
    )
