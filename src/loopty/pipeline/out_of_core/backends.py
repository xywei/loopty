"""Backend initialization, VRAM budget enforcement, slot arena, and device ops."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

from .helpers import _shape_nbytes
from .partition import VRAMBudgetExceeded

if TYPE_CHECKING:
    import numpy as np


class _OutOfCoreBackendsMixin:
    """Backend setup, VRAM budget checks, slot allocation, and OpenCL/CUDA ops."""

    def _init_cpu(self, runner: Any) -> None:
        if not callable(runner) and not (
            hasattr(runner, "launch") and callable(runner.launch)
        ):
            raise TypeError(
                "OutOfCoreStream(backend='cpu') expects a callable, Schedule, "
                f"or Compiled runner, got {type(runner).__name__}"
            )

    def _init_opencl(
        self, runner: Any, queue: Any, h2d_queue: Any, d2h_queue: Any
    ) -> None:
        if not (hasattr(runner, "launch") and callable(runner.launch)):
            raise TypeError(
                "OutOfCoreStream(backend='opencl') expects a Schedule, LaunchPlan, "
                f"or Compiled runner with a .launch() method, got "
                f"{type(runner).__name__}"
            )
        if queue is None:
            raise TypeError(
                "OutOfCoreStream(backend='opencl') requires a pyopencl.CommandQueue "
                "or pyopencl.Context via queue="
            )
        if hasattr(queue, "context") and hasattr(queue, "device"):
            self._compute_queue, self._context, self._device = (
                queue, queue.context, queue.device,
            )
        elif hasattr(queue, "devices"):
            import pyopencl as cl

            self._context, self._device = queue, queue.devices[0]
            props = (
                cl.command_queue_properties.PROFILING_ENABLE if self._profile else 0
            )
            self._compute_queue = cl.CommandQueue(
                self._context, device=self._device, properties=props
            )
        else:
            raise TypeError(
                "OutOfCoreStream(backend='opencl') expects a pyopencl.CommandQueue "
                f"or pyopencl.Context, got {type(queue).__name__}"
            )
        self._h2d_queue = self._resolve_aux_opencl_queue(h2d_queue, "h2d_queue")
        self._d2h_queue = self._resolve_aux_opencl_queue(d2h_queue, "d2h_queue")
        try:
            params = inspect.signature(runner.launch).parameters
            has_varkw = any(
                p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
            self._supports_checking_once = has_varkw or "checking_once" in params
            self._supports_auto_events = has_varkw or "auto_events" in params
        except (TypeError, ValueError):
            self._supports_checking_once = self._supports_auto_events = True

    def _resolve_aux_opencl_queue(self, aux_queue: Any, label: str) -> Any:
        if aux_queue is not None:
            if getattr(aux_queue, "context", None) != self._context:
                raise TypeError(
                    f"{label} must belong to the same OpenCL context as queue"
                )
            return aux_queue
        return (
            self._compute_queue
            if self._ring_depth == 1
            else self._create_opencl_queue()
        )

    def _create_opencl_queue(self) -> Any:
        import pyopencl as cl

        props = cl.command_queue_properties.PROFILING_ENABLE if self._profile else 0
        return cl.CommandQueue(self._context, device=self._device, properties=props)

    def _init_cuda(
        self, runner: Any, device: Any, h2d_s: Any, compute_s: Any, d2h_s: Any
    ) -> None:
        if not callable(runner) and not (
            hasattr(runner, "compiled") and callable(runner.compiled)
        ):
            raise TypeError(
                "OutOfCoreStream(backend='cuda') expects a callable CUDA kernel "
                f"or target='cuda' Schedule, got {type(runner).__name__}"
            )
        self._device = device if isinstance(device, int) else 0
        self._cuda_h2d_stream = h2d_s
        self._cuda_compute_stream = compute_s
        self._cuda_d2h_stream = d2h_s


    # {{{ Budget enforcement & slot arena management

    def _check_vram_budget(
        self,
        in_req: Mapping[str, int],
        out_req: Mapping[str, int],
        fixed_vram_bytes: int,
    ) -> int:
        in_caps = dict(self._in_nbytes)
        for name, needed in in_req.items():
            in_caps[name] = max(in_caps.get(name, 0), max(0, int(needed)))
        out_caps = dict(self._out_nbytes)
        for name, needed in out_req.items():
            out_caps[name] = max(out_caps.get(name, 0), max(0, int(needed)))
        slot_bytes = sum(in_caps.values()) + sum(out_caps.values())
        total_bytes = slot_bytes * self._ring_depth + fixed_vram_bytes
        if self._max_vram_bytes is not None and total_bytes > self._max_vram_bytes:
            raise VRAMBudgetExceeded(
                f"ring arena requires {total_bytes} bytes "
                f"({self._ring_depth} slots x {slot_bytes} bytes/slot + "
                f"{fixed_vram_bytes} fixed bytes), exceeding "
                f"max_vram_bytes={self._max_vram_bytes}"
            )
        return total_bytes

    def _grow_slots(
        self,
        reqs: Mapping[str, int],
        slots: dict[str, list[Any]],
        nbytes_map: dict[str, int],
        alloc_one: Callable[[int], Any],
        on_alloc: Callable[[str, int], None] | None = None,
    ) -> None:
        for name, needed in reqs.items():
            cap = int(needed)
            if nbytes_map.get(name, 0) >= cap and name in slots:
                continue
            alloc = max(1, cap)
            slots[name] = [alloc_one(alloc) for _ in range(self._ring_depth)]
            nbytes_map[name] = cap
            if on_alloc is not None:
                on_alloc(name, alloc)

    def _ensure_cpu_slots(
        self, in_req: Mapping[str, int], out_req: Mapping[str, int], fixed: int
    ) -> None:
        import numpy as np

        self._check_vram_budget(in_req, out_req, fixed)
        alloc = lambda n: np.empty(n, dtype=np.uint8)  # noqa: E731
        self._grow_slots(in_req, self._in_slots, self._in_nbytes, alloc)
        self._grow_slots(out_req, self._out_slots, self._out_nbytes, alloc)

    def _ensure_opencl_slots(
        self, in_req: Mapping[str, int], out_req: Mapping[str, int], fixed: int
    ) -> None:
        import numpy as np
        import pyopencl as cl

        self._check_vram_budget(in_req, out_req, fixed)

        def _alloc_pinned(
            target_dict: dict[str, list[tuple[Any, Any]]],
            flags: int,
            queue: Any,
            map_flag: int,
        ) -> Callable[[str, int], None] | None:
            if not self._pinned:
                return None

            def _cb(name: str, alloc: int) -> None:
                mapped_list: list[tuple[Any, Any]] = []
                for _ in range(self._ring_depth):
                    hb = cl.Buffer(self._context, flags, size=alloc)
                    mapped, _ev = cl.enqueue_map_buffer(
                        queue, hb, map_flag, 0, (alloc,), np.uint8, is_blocking=True
                    )
                    mapped_list.append((hb, mapped))
                target_dict[name] = mapped_list

            return _cb

        self._grow_slots(
            in_req,
            self._in_slots,
            self._in_nbytes,
            lambda n: cl.Buffer(self._context, cl.mem_flags.READ_ONLY, size=n),
            _alloc_pinned(
                self._pinned_in,
                cl.mem_flags.READ_ONLY | cl.mem_flags.ALLOC_HOST_PTR,
                self._h2d_queue,
                cl.map_flags.WRITE,
            ),
        )
        self._grow_slots(
            out_req,
            self._out_slots,
            self._out_nbytes,
            lambda n: cl.Buffer(self._context, cl.mem_flags.READ_WRITE, size=n),
            _alloc_pinned(
                self._pinned_out,
                cl.mem_flags.WRITE_ONLY | cl.mem_flags.ALLOC_HOST_PTR,
                self._d2h_queue,
                cl.map_flags.READ,
            ),
        )

    def _opencl_make_device_view(
        self, slot_buf: Any, shape: tuple[int, ...], dtype: Any
    ) -> Any:
        import pyopencl.array as cla

        return cla.Array(self._compute_queue, shape=shape, dtype=dtype, data=slot_buf)

    def _opencl_enqueue_h2d(
        self,
        arg_name: str,
        slot_idx: int,
        host_arr: np.ndarray,
        wait_for: list[Any],
        prev_slot_h2d: list[Any],
    ) -> Any:
        import numpy as np
        import pyopencl as cl

        slot_buf = self._in_slots[arg_name][slot_idx]
        if self._pinned:
            if prev_slot_h2d:
                self._opencl_wait_events(prev_slot_h2d)
            _hb, mapped = self._pinned_in[arg_name][slot_idx]
            src = mapped[: host_arr.nbytes]
            np.copyto(src, host_arr.view(np.uint8).ravel())
        else:
            src = host_arr.ravel()
        return cl.enqueue_copy(
            self._h2d_queue, slot_buf, src, is_blocking=False, wait_for=wait_for or None
        )

    def _opencl_enqueue_fill_zero(
        self, slot_buf: Any, nbytes: int, wait_for: list[Any]
    ) -> Any:
        import numpy as np
        import pyopencl as cl

        return cl.enqueue_fill_buffer(
            self._compute_queue,
            slot_buf,
            np.uint8(0),
            0,
            nbytes,
            wait_for=wait_for or None,
        )

    def _opencl_enqueue_d2h(
        self,
        arg_name: str,
        slot_idx: int,
        host_dst: np.ndarray,
        wait_for: list[Any],
    ) -> Any:
        import pyopencl as cl

        slot_buf = self._out_slots[arg_name][slot_idx]
        dst = (
            self._pinned_out[arg_name][slot_idx][1][: host_dst.nbytes]
            if self._pinned
            else host_dst.ravel()
        )
        return cl.enqueue_copy(
            self._d2h_queue, dst, slot_buf, is_blocking=False, wait_for=wait_for or None
        )

    def _opencl_wait_events(self, events: list[Any]) -> None:
        if events:
            import pyopencl as cl

            cl.wait_for_events(events)

    def _opencl_enqueue_marker(self, wait_for: list[Any]) -> Any:
        import pyopencl as cl

        return cl.enqueue_marker(self._compute_queue, wait_for=wait_for or None)

    def _cuda_init_runtime(self) -> Any:
        try:
            import cupy as cp
        except ImportError as exc:
            raise ImportError(
                "OutOfCoreStream(backend='cuda') requires CuPy (or custom CUDA "
                "stream hooks) for async 3-stream host<->device ring transfers"
            ) from exc
        cp.cuda.Device(self._device).use()
        if self._cuda_compute_stream is None:
            self._cuda_compute_stream = cp.cuda.Stream(non_blocking=True)
        for attr in ("_cuda_h2d_stream", "_cuda_d2h_stream"):
            if getattr(self, attr) is None:
                setattr(
                    self,
                    attr,
                    self._cuda_compute_stream
                    if self._ring_depth == 1
                    else cp.cuda.Stream(non_blocking=True),
                )
        if self._cuda_compiled is None:
            if (
                hasattr(self._runner, "compiled")
                and callable(self._runner.compiled)
                and getattr(self._runner, "target", None) == "cuda"
            ):
                self._cuda_compiled = self._runner.compiled(self._device)
            else:
                self._cuda_compiled = self._runner
        return cp

    def _cuda_ensure_slots(
        self, in_req: Mapping[str, int], out_req: Mapping[str, int], fixed: int
    ) -> None:
        import numpy as np

        cp = self._cuda_init_runtime()
        self._check_vram_budget(in_req, out_req, fixed)
        alloc = lambda n: cp.empty(n, dtype=np.uint8)  # noqa: E731
        self._grow_slots(in_req, self._in_slots, self._in_nbytes, alloc)
        self._grow_slots(out_req, self._out_slots, self._out_nbytes, alloc)

    def _cuda_make_view(
        self, slot_buf: Any, shape: tuple[int, ...], dtype: Any
    ) -> Any:
        import numpy as np

        dt = np.dtype(dtype)
        return slot_buf[: _shape_nbytes(shape, dt)].view(dt).reshape(shape)

    def _cuda_stream_wait(self, stream: Any, events: list[Any]) -> None:
        for ev in events:
            if ev is not None:
                stream.wait_event(ev)

    def _cuda_record_event(self, stream: Any) -> Any:
        return stream.record()

    def _cuda_sync_event(self, ev: Any) -> None:
        if ev is not None:
            ev.synchronize()

    def _cuda_enqueue_h2d(
        self, arg_name: str, slot_idx: int, host_arr: np.ndarray, wait_for: list[Any]
    ) -> Any:
        self._cuda_stream_wait(self._cuda_h2d_stream, wait_for)
        view = self._cuda_make_view(
            self._in_slots[arg_name][slot_idx], host_arr.shape, host_arr.dtype
        )
        view.set(host_arr, stream=self._cuda_h2d_stream)
        return self._cuda_record_event(self._cuda_h2d_stream)

    def _cuda_launch(
        self, call_kwargs: dict[str, Any], wait_for: list[Any], zero_views: list[Any]
    ) -> Any:
        self._cuda_stream_wait(self._cuda_compute_stream, wait_for)
        with self._cuda_compute_stream:
            for v in zero_views:
                if v.size > 0:
                    v.fill(0)
            self._cuda_compiled(**call_kwargs, stream=self._cuda_compute_stream)
        return self._cuda_record_event(self._cuda_compute_stream)

    def _cuda_enqueue_d2h(
        self, arg_name: str, slot_idx: int, host_dst: np.ndarray, wait_for: list[Any]
    ) -> Any:
        self._cuda_stream_wait(self._cuda_d2h_stream, wait_for)
        view = self._cuda_make_view(
            self._out_slots[arg_name][slot_idx], host_dst.shape, host_dst.dtype
        )
        view.get(stream=self._cuda_d2h_stream, out=host_dst)
        return self._cuda_record_event(self._cuda_d2h_stream)

    # }}}
