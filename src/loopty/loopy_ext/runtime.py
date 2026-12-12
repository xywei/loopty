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


def prepare(kernel, a, b, *, out):
    problem = kernel.problem
    gpu = kernel.launch is not None
    xp = _cupy() if gpu else np
    if gpu:
        device = xp.cuda.Device()
        sm = int(device.compute_capability)
        if sm < kernel.schedule.sm:
            raise ValueError(f"device SM{sm} is below requested SM{kernel.schedule.sm}")
    out = _buffers(problem, a, b, out, xp)

    if gpu:
        grid, block = kernel.launch
        raw = xp.RawKernel(kernel.source(), "mma_gemm")

        def submit():
            if xp.cuda.runtime.getDevice() != device.id:
                raise ValueError(
                    f"switch back to CUDA device {device.id} before launch"
                )
            raw((grid,), (block,), (a, b, out))
            return out

        return submit

    if not out.flags.writeable:
        raise ValueError("C must be writable")
    execute = kernel.unit.executor()

    def call():
        execute(A=a, B=b, C=out)
        return out

    return call


def _buffers(problem, a, b, out, xp):
    gpu = xp is not np
    if gpu:
        device = xp.cuda.Device()
    m, n, k = problem.m, problem.n, problem.k
    left = (k, m) if problem.transpose_a else (m, k)
    right = (n, k) if problem.transpose_b else (k, n)
    if out is None:
        out = xp.empty((m, n), dtype=np.float64)
    spans = []
    for name, x, shape in (("A", a, left), ("B", b, right), ("C", out, (m, n))):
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
        ptr = x.data.ptr if gpu else x.ctypes.data
        if ptr % 8:
            raise ValueError(f"{name} needs double alignment")
        end = ptr + x.nbytes
        if any(start < end and ptr < stop for start, stop in spans):
            raise ValueError("A, B and C must use disjoint buffers")
        spans.append((ptr, end))

    return out
