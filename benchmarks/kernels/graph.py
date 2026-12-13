"""Capture an already bound, allocation-free CUDA launch for repeated use."""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass
from typing import Any

from . import runtime


@dataclass(frozen=True)
class _Replay:
    cuda: Any
    device: int
    graph: Any
    # Graph nodes keep raw addresses. Keep the original binding (arguments,
    # scratch buffers and loaded kernels) alive for as long as the graph.
    binding: Any
    out: Any

    def __call__(self):
        if self.cuda.runtime.getDevice() != self.device:
            raise ValueError(f"switch back to CUDA device {self.device} before replay")
        self.graph.launch(stream=self.cuda.get_current_stream())
        return self.out


def capture(call, *, out):
    """Warm up and capture a bound CUDA call, returning a zero-argument replay.

    The call must enqueue on CuPy's current stream, retain all buffers, and
    overwrite out without allocations or host transfers. Warmup executes once
    and writes out. The second invocation records the work. Only CUDA work
    replays, so Python side effects run twice at setup and never on replay.

    The returned callable enqueues on the current stream and returns out.
    Keep it and its buffers alive and unchanged until the last launch finishes.
    Order accesses to those buffers across streams as for a regular launch.
    """
    cp = runtime._cupy()
    cuda = cp.cuda
    device = cuda.runtime.getDevice()
    if not isinstance(out, cp.ndarray) or out.device.id != device:
        raise ValueError(f"out must be a CuPy array on active CUDA device {device}")
    caller = cuda.get_current_stream()
    if getattr(cuda.runtime, "is_hip", False) or not hasattr(caller, "begin_capture"):
        raise ValueError("CUDA graph capture requires a CuPy build with CUDA graphs")
    if caller.is_capturing():
        raise ValueError("cannot start a nested CUDA graph capture")

    stream = cuda.Stream(non_blocking=True)
    stream.wait_event(caller.record())
    with stream:
        try:
            call()
        finally:
            # Finish any lazy compilation and queued work, even on a partial
            # warmup failure. No outstanding writes escape to the caller.
            stream.synchronize()
        graph = _capture_warmed(call, stream, cuda)
    return _Replay(cuda, device, graph, call, out)


def _capture_warmed(call, stream, cuda):
    """Record a warmed callable on its current nonblocking stream."""
    try:
        stream.begin_capture()
        try:
            call()
        except BaseException:
            # Even an invalidated capture must be ended. Preserve the
            # original error if cleanup reports invalidation too.
            with suppress(Exception):
                stream.end_capture()
            raise
        graph = stream.end_capture()
    except cuda.runtime.CUDARuntimeError as exc:
        # cudaErrorNotSupported and the stream-capture family in
        # driver_types.h. Execution failures must reach the caller.
        if exc.status == 801 or 900 <= exc.status <= 908:
            raise ValueError(f"CUDA graph capture unavailable: {exc}") from exc
        raise
    return graph
