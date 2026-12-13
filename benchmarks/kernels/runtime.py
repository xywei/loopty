"""Bind extension kernels to dense arrays without implicit copies."""

from __future__ import annotations

import numpy as np


def _cupy():
    try:
        import cupy
    except ImportError as exc:
        raise ImportError(
            "CUDA execution needs CuPy for your CUDA toolkit. "
            "Alternatively use source() and launch for an external launch."
        ) from exc
    return cupy


def prepare(kernel, a, b, *, out, bias=None):
    call, _ = _bind(kernel, a, b, out=out, bias=bias)
    return call


def _bind(kernel, a, b, *, out, bias=None, compiled=None):
    """Expose the destination to downstream passes before the first call."""
    problem = kernel.problem
    gpu = kernel.launch is not None
    xp = _cupy() if gpu else np
    if gpu:
        device = xp.cuda.Device()
        sm = int(device.compute_capability)
        if sm < kernel.schedule.sm:
            raise ValueError(f"device SM{sm} is below requested SM{kernel.schedule.sm}")
    out = _buffers(problem, a, b, out, xp, bias)
    if gpu and kernel.shared_bytes:
        for name, array in (("A", a), ("B", b)):
            if array.data.ptr % 16:
                raise ValueError(
                    f"asynchronous copies need 16-byte alignment for {name}"
                )

    if gpu:
        bindings = {"A": a, "B": b, "bias": bias, "C": out}
        launches = tuple(
            _cuda_call(
                xp,
                stage,
                tuple(bindings[key] for key in stage.arguments),
                compiled=compiled,
            )
            for stage in kernel.cuda_stages()
        )
        if len(launches) == 1:
            return launches[0], out

        def sequence():
            for launch in launches:
                launch()
            return out

        return sequence, out

    if not out.flags.writeable:
        raise ValueError("C must be writable")
    execute = kernel.unit.executor()

    def call():
        execute(A=a, B=b, C=out)
        return out

    return call, out


def _cuda_call(xp, kernel, args, *, compiled=None):
    device = xp.cuda.Device().id
    grid, block = kernel.launch
    raw = xp.RawKernel(kernel.source(), kernel.entrypoint)
    if compiled is not None:
        compiled.append((kernel, raw))
    shared = kernel.shared_bytes
    needs_opt_in = shared > 48 * 1024
    if needs_opt_in:
        limit = xp.cuda.Device().attributes["MaxSharedMemoryPerBlockOptin"]
        if shared > limit:
            raise ValueError(f"need {shared} shared bytes, device allows {limit}")

    def submit():
        nonlocal needs_opt_in
        if xp.cuda.runtime.getDevice() != device:
            raise ValueError(f"switch back to CUDA device {device} before launch")
        # Setting the function attribute can trigger JIT compilation. Keep it
        # inside the first timed invocation and its compiler-error boundary.
        if needs_opt_in:
            raw.max_dynamic_shared_size_bytes = shared
            needs_opt_in = False
        raw((grid,), (block,), args, shared_mem=shared)
        return args[-1]

    return submit


def _buffers(problem, a, b, out, xp, bias=None):
    m, n, k = problem.m, problem.n, problem.k
    left = (k, m) if problem.transpose_a else (m, k)
    right = (n, k) if problem.transpose_b else (k, n)
    inputs = [("A", a, left), ("B", b, right)]
    if problem.epilogue.bias:
        if bias is None:
            raise ValueError(f"epilogue requires bias of length {n}")
        inputs.append(("bias", bias, (n,)))
    elif bias is not None:
        raise ValueError("unexpected bias. Specify Epilogue(bias=True)")
    return _destination(xp, inputs, ("C", out, (m, n)))


def _destination(xp, inputs, output):
    """Check all dense input bindings before allocating the destination."""
    gpu = xp is not np
    if gpu:
        device = xp.cuda.Device()
    spans = []
    for name, x, shape in (*inputs, output):
        if name == output[0] and x is None:
            return xp.empty(shape, dtype=np.float64)
        if not (
            isinstance(x, xp.ndarray)
            and x.shape == shape
            and x.dtype == np.float64
            and x.flags.c_contiguous
        ):
            raise ValueError(
                f"{name} must be aligned C-contiguous float64 {shape} on {xp.__name__}"
            )
        if gpu and x.device.id != device.id:
            raise ValueError(f"{name} must reside on active CUDA device {device.id}")
        ptr, end = _span(x, gpu)
        if ptr % 8:
            raise ValueError(f"{name} needs double alignment")
        if any(start < end and ptr < stop for start, stop in spans):
            raise ValueError("inputs and output must use disjoint buffers")
        spans.append((ptr, end))

    return output[1]


def _span(x, gpu):
    """Half-open address range for an already checked contiguous buffer."""
    start = x.data.ptr if gpu else x.ctypes.data
    return start, start + x.nbytes
