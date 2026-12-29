"""Double-buffered async OpenCL batch streaming for compiled kernels and plans."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np


def _is_gpu_device(device: Any) -> bool:
    """Return True if ``device`` reports ``CL_DEVICE_TYPE_GPU`` (bit 4)."""
    dev_type = getattr(device, "type", 0) if device is not None else 0
    return isinstance(dev_type, int) and not isinstance(dev_type, bool) and bool(
        dev_type & 4
    )


def _host_array_or_none(value: Any) -> np.ndarray | None:
    """Return a C-contiguous NumPy view if ``value`` is a host array, else ``None``."""
    from loopty.ir.arr import Arr

    if isinstance(value, Arr):
        return np.ascontiguousarray(value.numpy())
    if isinstance(value, np.ndarray):
        return np.ascontiguousarray(value)
    return None


class DoubleBufferedStream:
    """Reusable N-slot double-buffered async H2D streaming OpenCL executor.

    Hides host-to-device copy latency for sequences of large read-only host
    payloads by cycling through ``slots`` (default ``2``) reusable device
    ping-pong buffers per streamed argument on an auxiliary transfer queue
    while overlapping compute on ``queue``.

    Event dependency chaining (for step ``c`` using slot ``s = c % slots``):

    * Step ``c`` H2D copy into slot ``s`` waits on ``compute_ev[c - slots]``
      (preventing overwrite while slot ``s`` is still in flight on ``queue``).
    * Step ``c`` kernel launch on ``queue`` waits on
      ``[h2d_ev[c], compute_ev[c - 1]]`` (preserving in-place accumulation
      order on shared outputs).

    On CPU OpenCL devices (or when ``slots == 1``), reuses ``queue`` directly
    without allocating an auxiliary transfer queue.
    """

    def __init__(
        self,
        sched_or_compiled: Any,
        queue: Any,
        *,
        transfer_queue: Any = None,
        slots: int = 2,
        pinned: bool = False,
        checking_once: Any = (),
    ) -> None:
        import inspect

        from loopty.backends.compiled import _normalize_checking_once

        if not hasattr(sched_or_compiled, "launch") or not callable(
            sched_or_compiled.launch
        ):
            raise TypeError(
                "DoubleBufferedStream expects a Schedule, LaunchPlan, or Compiled "
                "object with a .launch() method, got "
                f"{type(sched_or_compiled).__name__}"
            )
        if not (hasattr(queue, "context") and hasattr(queue, "device")):
            raise TypeError(
                "DoubleBufferedStream expects a pyopencl.CommandQueue, "
                f"got {type(queue).__name__}"
            )
        if type(slots) is not int or slots < 1:
            raise ValueError(f"slots must be a positive integer, got {slots!r}")

        self._runner = sched_or_compiled
        self._queue = queue
        self._context = queue.context
        self._device = queue.device
        self._slots = slots
        self._pinned = bool(pinned)
        self._checking_once = _normalize_checking_once(checking_once)
        self._last_event: Any = None

        if transfer_queue is not None:
            tq_ctx = getattr(transfer_queue, "context", None)
            if tq_ctx is None or tq_ctx != self._context:
                raise TypeError(
                    "transfer_queue must belong to the same OpenCL context as queue"
                )
            self._transfer_queue = transfer_queue
            self._owns_transfer_queue = False
        elif slots > 1 and _is_gpu_device(self._device):
            import pyopencl as cl

            self._transfer_queue = cl.CommandQueue(self._context, device=self._device)
            self._owns_transfer_queue = True
        else:
            self._transfer_queue = queue
            self._owns_transfer_queue = False

        # Detect whether runner.launch accepts checking_once / auto_events.
        try:
            sig = inspect.signature(sched_or_compiled.launch)
            params = sig.parameters
            has_varkw = any(
                p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
            self._supports_checking_once = has_varkw or "checking_once" in params
            self._supports_auto_events = has_varkw or "auto_events" in params
        except (TypeError, ValueError):
            self._supports_checking_once = True
            self._supports_auto_events = True

        # Reusable ping-pong device buffers (cl.Buffer) and optional pinned host maps.
        self._slot_buffers: dict[str, list[Any]] = {}
        self._slot_nbytes: dict[str, int] = {}
        self._pinned_slots: dict[str, list[tuple[Any, np.ndarray]]] = {}
        self._in_flight_host_refs: list[list[Any]] = [[] for _ in range(slots)]

    @property
    def queue(self) -> Any:
        return self._queue

    @property
    def transfer_queue(self) -> Any:
        return self._transfer_queue

    @property
    def slots(self) -> int:
        return self._slots

    @property
    def pinned(self) -> bool:
        return self._pinned

    @property
    def last_event(self) -> Any:
        return self._last_event

    @property
    def allocated_bytes(self) -> dict[str, int]:
        """Per-argument byte capacity of each ping-pong device slot."""
        return dict(self._slot_nbytes)

    def _ensure_slots(self, max_bytes_by_arg: Mapping[str, int]) -> None:
        """Allocate or grow ``slots`` ping-pong buffers for each streamed argument."""
        import pyopencl as cl

        for arg_name, needed in max_bytes_by_arg.items():
            alloc_bytes = max(1, int(needed))
            cur_cap = self._slot_nbytes.get(arg_name, 0)
            if cur_cap >= alloc_bytes and arg_name in self._slot_buffers:
                continue
            self._slot_buffers[arg_name] = [
                cl.Buffer(self._context, cl.mem_flags.READ_ONLY, size=alloc_bytes)
                for _ in range(self._slots)
            ]
            self._slot_nbytes[arg_name] = alloc_bytes
            if self._pinned:
                pinned_list: list[tuple[Any, np.ndarray]] = []
                for _ in range(self._slots):
                    host_buf = cl.Buffer(
                        self._context,
                        cl.mem_flags.READ_ONLY | cl.mem_flags.ALLOC_HOST_PTR,
                        size=alloc_bytes,
                    )
                    mapped, _map_ev = cl.enqueue_map_buffer(
                        self._transfer_queue,
                        host_buf,
                        cl.map_flags.WRITE,
                        0,
                        (alloc_bytes,),
                        np.uint8,
                        is_blocking=True,
                    )
                    pinned_list.append((host_buf, mapped))
                self._pinned_slots[arg_name] = pinned_list

    def _make_device_view(
        self, slot_buf: Any, shape: tuple[int, ...], dtype: np.dtype
    ) -> Any:
        """Wrap ``slot_buf`` as a zero-copy ``pyopencl.array.Array`` view."""
        import pyopencl.array as cla

        return cla.Array(self._queue, shape=shape, dtype=dtype, data=slot_buf)

    def _enqueue_h2d(
        self,
        arg_name: str,
        slot_idx: int,
        host_arr: np.ndarray,
        wait_for: list[Any],
        prev_slot_h2d: list[Any],
    ) -> Any:
        """Enqueue a non-blocking H2D copy into ``(arg_name, slot_idx)``."""
        import pyopencl as cl

        slot_buf = self._slot_buffers[arg_name][slot_idx]
        if self._pinned:
            if prev_slot_h2d:
                cl.wait_for_events(prev_slot_h2d)
            _host_buf, mapped = self._pinned_slots[arg_name][slot_idx]
            nbytes = host_arr.nbytes
            pinned_slice = mapped[:nbytes]
            np.copyto(pinned_slice, host_arr.view(np.uint8).ravel())
            src = pinned_slice
        else:
            src = host_arr.ravel()
        return cl.enqueue_copy(
            self._transfer_queue,
            slot_buf,
            src,
            is_blocking=False,
            wait_for=wait_for or None,
        )

    def _enqueue_marker(self, wait_for: list[Any]) -> Any:
        import pyopencl as cl

        return cl.enqueue_marker(self._queue, wait_for=wait_for or None)

    def run(
        self,
        batches: Sequence[Mapping[str, Any]],
        *,
        fixed_kwargs: Mapping[str, Any] | None = None,
        step_kwargs: Sequence[Mapping[str, Any]]
        | Callable[[int], Mapping[str, Any]]
        | None = None,
        wait_for: Any = (),
        checking_once: Any = None,
        auto_events: bool = True,
    ) -> Any:
        """Stream ``batches`` through the kernel and return the final ``cl.Event``."""
        from loopty.backends.compiled import (
            _collect_arg_events,
            _dedup_events,
            _normalize_checking_once,
            _normalize_wait_for,
        )
        from loopty.backends.device_contract import invalidate_checked

        batch_list = list(batches)
        for idx, batch in enumerate(batch_list):
            if not isinstance(batch, Mapping):
                raise TypeError(
                    f"batches[{idx}] must be a mapping of argument names to arrays, "
                    f"got {type(batch).__name__}"
                )

        step_list: list[Mapping[str, Any]] | None = None
        step_fn: Callable[[int], Mapping[str, Any]] | None = None
        if step_kwargs is not None:
            if callable(step_kwargs):
                step_fn = step_kwargs
            else:
                step_list = list(step_kwargs)
                if len(step_list) != len(batch_list):
                    raise ValueError(
                        f"step_kwargs length ({len(step_list)}) must match "
                        f"batches length ({len(batch_list)})"
                    )

        once_key = (
            self._checking_once
            if checking_once is None
            else _normalize_checking_once(checking_once)
        )
        base_fixed = dict(fixed_kwargs) if fixed_kwargs is not None else {}

        init_wait = _normalize_wait_for(wait_for)
        if auto_events and base_fixed:
            _collect_arg_events(base_fixed, init_wait)
        init_wait = _dedup_events(init_wait)

        n_steps = len(batch_list)
        if n_steps == 0:
            marker = self._enqueue_marker(init_wait)
            self._last_event = marker
            return marker

        # Pre-scan batches to normalize host arrays and compute max byte sizes.
        parsed_steps: list[tuple[dict[str, np.ndarray], dict[str, Any]]] = []
        max_bytes: dict[str, int] = {}
        for batch in batch_list:
            streamed: dict[str, np.ndarray] = {}
            passthrough: dict[str, Any] = {}
            for name, val in batch.items():
                host_arr = _host_array_or_none(val)
                if host_arr is not None:
                    streamed[name] = host_arr
                    prev_max = max_bytes.get(name, 0)
                    if host_arr.nbytes > prev_max:
                        max_bytes[name] = host_arr.nbytes
                else:
                    passthrough[name] = val
            parsed_steps.append((streamed, passthrough))

        if max_bytes:
            self._ensure_slots(max_bytes)

        separate_queues = self._transfer_queue is not self._queue
        compute_evs: list[Any] = [None] * n_steps
        slot_h2d_evs: list[list[Any]] = [[] for _ in range(self._slots)]

        for c, (streamed, passthrough) in enumerate(parsed_steps):
            s = c % self._slots
            extra: Mapping[str, Any] = ()
            if step_fn is not None:
                extra = step_fn(c)
                if not isinstance(extra, Mapping):
                    raise TypeError(
                        f"step_kwargs({c}) must return a mapping, "
                        f"got {type(extra).__name__}"
                    )
            elif step_list is not None:
                extra = step_list[c]
                if not isinstance(extra, Mapping):
                    raise TypeError(
                        f"step_kwargs[{c}] must be a mapping, "
                        f"got {type(extra).__name__}"
                    )
            if extra:
                overlap = set(extra).intersection(streamed) | set(extra).intersection(
                    passthrough
                )
                if overlap:
                    dup = sorted(overlap)[0]
                    raise ValueError(
                        f"step {c}: argument {dup!r} provided in both batches "
                        "and step_kwargs"
                    )

            # H2D copy for slot s waits on compute_evs[c - slots] so we never
            # overwrite a device buffer still in use on the compute queue.
            copy_wait: list[Any] = []
            if c >= self._slots:
                prev_slot_compute = compute_evs[c - self._slots]
                if prev_slot_compute is not None:
                    copy_wait.append(prev_slot_compute)
            elif init_wait:
                copy_wait.extend(init_wait)
            copy_wait = _dedup_events(copy_wait)

            step_h2d: list[Any] = []
            step_host_refs: list[Any] = []
            call_kwargs: dict[str, Any] = dict(base_fixed)
            if extra:
                call_kwargs.update(extra)
            if passthrough:
                call_kwargs.update(passthrough)

            for arg_name, host_arr in streamed.items():
                slot_buf = self._slot_buffers[arg_name][s]
                if host_arr.nbytes > 0:
                    h2d_ev = self._enqueue_h2d(
                        arg_name, s, host_arr, copy_wait, slot_h2d_evs[s]
                    )
                    if h2d_ev is not None:
                        step_h2d.append(h2d_ev)
                    step_host_refs.append(host_arr)
                dev_view = self._make_device_view(
                    slot_buf, host_arr.shape, host_arr.dtype
                )
                if c >= self._slots and once_key != ():
                    invalidate_checked(dev_view)
                call_kwargs[arg_name] = dev_view

            if separate_queues and step_h2d and hasattr(self._transfer_queue, "flush"):
                self._transfer_queue.flush()

            self._in_flight_host_refs[s] = step_host_refs
            slot_h2d_evs[s] = step_h2d

            # Compute for step c waits on [h2d_ev[c], compute_ev[c - 1]]
            # (plus init_wait on c == 0 and any pending step_kwargs events).
            compute_wait: list[Any] = list(step_h2d)
            if c == 0 and init_wait:
                compute_wait.extend(init_wait)
            if c > 0 and compute_evs[c - 1] is not None:
                compute_wait.append(compute_evs[c - 1])
            if auto_events and extra:
                _collect_arg_events(extra, compute_wait)
            if auto_events and passthrough:
                _collect_arg_events(passthrough, compute_wait)
            compute_wait = _dedup_events(compute_wait)

            launch_kw: dict[str, Any] = {"wait_for": compute_wait or None}
            if self._supports_checking_once and once_key != ():
                launch_kw["checking_once"] = once_key
            if self._supports_auto_events:
                # Attach final compute event onto output device arrays on the
                # last step; earlier steps chain explicitly via compute_wait.
                launch_kw["auto_events"] = bool(auto_events and c == n_steps - 1)

            compute_ev = self._runner.launch(self._queue, **launch_kw, **call_kwargs)
            compute_evs[c] = compute_ev

            if separate_queues and hasattr(self._queue, "flush"):
                self._queue.flush()

        self._last_event = compute_evs[-1]
        return compute_evs[-1]


def stream_batches(
    sched_or_compiled: Any,
    queue: Any,
    batches: Sequence[Mapping[str, Any]],
    *,
    transfer_queue: Any = None,
    fixed_kwargs: Mapping[str, Any] | None = None,
    step_kwargs: Sequence[Mapping[str, Any]]
    | Callable[[int], Mapping[str, Any]]
    | None = None,
    checking_once: Any = (),
    wait_for: Any = (),
    slots: int = 2,
    pinned: bool = False,
) -> Any:
    """Execute ``sched_or_compiled`` over ``batches`` with N-slot async H2D streaming.

    Allocates only ``slots`` (default ``2``) reusable ping-pong device buffers
    per streamed host argument (sized to the maximum byte length across
    ``batches``), overlaps non-blocking H2D transfers on ``transfer_queue``
    with compute on ``queue``, chains OpenCL events to prevent slot overwrite
    and preserve in-place accumulation order, and returns the final ``cl.Event``.
    """
    stream = DoubleBufferedStream(
        sched_or_compiled,
        queue,
        transfer_queue=transfer_queue,
        slots=slots,
        pinned=pinned,
        checking_once=checking_once,
    )
    return stream.run(
        batches,
        fixed_kwargs=fixed_kwargs,
        step_kwargs=step_kwargs,
        wait_for=wait_for,
    )
