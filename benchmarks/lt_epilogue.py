"""Optional FP64 cuBLASLt benchmark. No compiler or CuPy needed on import."""

import ctypes as ct
import math
import os
import subprocess
from functools import cache
from pathlib import Path
from random import Random
from statistics import median
from tempfile import TemporaryDirectory


class LtUnsupported(RuntimeError):
    """The optional toolchain or requested cuBLASLt operation is unavailable."""


@cache
def _library():
    source = Path(__file__).with_name("cublaslt_epilogue.cu")
    with TemporaryDirectory() as folder:
        so = Path(folder) / "lt.so"
        try:
            subprocess.run(
                [
                    os.environ.get("NVCC", "nvcc"),
                    "-x",
                    "c++",
                    "-std=c++17",
                    "-O3",
                    "-shared",
                    "-Xcompiler",
                    "-fPIC",
                    "-cudart=none",
                    source,
                    "-lcublasLt",
                    "-o",
                    so,
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            lib = ct.CDLL(str(so))
        except subprocess.CalledProcessError as exc:
            raise LtUnsupported(f"nvcc failed: {exc.stderr.strip()}") from exc
        except OSError as exc:
            raise LtUnsupported(f"cannot load cuBLASLt binding: {exc}") from exc
    ptr = ct.c_void_p
    lib.lt_prepare.argtypes = [
        ct.POINTER(ptr),
        ct.c_int,
        ct.c_int,
        ct.c_int,
        ptr,
        ptr,
        ptr,
        ptr,
        ct.c_double,
        ct.c_bool,
        ct.c_bool,
        ptr,
        ct.c_size_t,
        ptr,
    ]
    lib.lt_prepare.restype = ct.c_int
    lib.lt_run.argtypes = [ptr, ct.c_int]
    lib.lt_destroy.argtypes = [ptr]
    lib.lt_run.restype = ct.c_int
    lib.lt_destroy.restype = None
    return lib


class _Call:
    def __init__(self, cp, lib, device, stream, buffers):
        self.cp, self.lib = cp, lib
        self.device, self.stream = device, stream
        self.buffers = buffers
        self.handle = ct.c_void_p()

    def __call__(self):
        if not self.handle:
            raise RuntimeError("closed cuBLASLt plan")
        if (
            self.cp.cuda.runtime.getDevice() != self.device
            or self.cp.cuda.get_current_stream().ptr != self.stream.ptr
        ):
            raise RuntimeError("use the original cuBLASLt device and stream")
        status = self.lib.lt_run(self.handle, self.algo_index)
        if status:
            raise RuntimeError(f"cuBLASLt launch failed with status {status}")
        return self.buffers[3]

    def close(self):
        if self.handle:
            with self.cp.cuda.Device(self.device):
                try:
                    self.stream.synchronize()
                finally:
                    self.lib.lt_destroy(self.handle)
                    self.handle = None
                    self.buffers = None

    def __del__(self):
        self.close()


def _select(cp, plans, stream):
    # Alternate modes at each heuristic rank. Unsupported launches do not
    # consume the budget. All plans share the same stream, workspace and D.
    samples = {}
    for index in range(8):
        for plan in plans:
            status = plan.lib.lt_run(plan.handle, index)
            # Some heuristics return INVALID_VALUE for ldc=0 with ReLU
            # even after successful descriptor setup. Skip only that variant.
            if status == 7 and plan.mode == "broadcast-C+relu":
                continue
            if status == 15:  # CUBLAS_STATUS_NOT_SUPPORTED
                continue
            if status:
                raise RuntimeError(f"cuBLASLt {plan.mode} warmup failed: {status}")
            samples[plan, index] = []
            if len(samples) == 8:
                break
        if len(samples) == 8:
            break
    if not samples:
        raise LtUnsupported("no runnable FP64 cuBLASLt bias or broadcast algorithm")

    start, stop = cp.cuda.Event(), cp.cuda.Event()
    order = list(samples)
    rng = Random(0)
    for _ in range(5):
        rng.shuffle(order)
        for plan, index in order:
            plan.algo_index = index
            start.record(stream)
            plan()
            stop.record(stream)
            stop.synchronize()
            samples[plan, index].append(cp.cuda.get_elapsed_time(start, stop))
    winner, rank = min(samples, key=lambda key: median(samples[key]))
    winner.algo_index = rank
    winner.candidates = len(samples)
    winner()  # leave out populated by the selected algorithm
    return winner


def prepare_lt(a, b, bias, out, *, relu: bool, scale: float):
    """Warm up scale * (a @ b) + bias and optional ReLU into out.

    Reuse the returned call on this device and stream with unchanged buffers.
    Select by median of five CUDA event times for up to eight algorithms.
    call.algo_index is the zero-based heuristic rank within call.mode.
    call.candidates counts timed algorithms. call.close() synchronizes.
    """
    import cupy as cp

    device = cp.cuda.runtime.getDevice()
    arrays = a, b, bias, out
    if any(
        not isinstance(x, cp.ndarray)
        or x.dtype != cp.float64
        or not x.flags.c_contiguous
        or x.device.id != device
        for x in arrays
    ):
        raise ValueError("expected contiguous CuPy FP64 arrays on the current device")
    if a.ndim != 2 or b.ndim != 2 or type(relu) is not bool or not math.isfinite(scale):
        raise ValueError("expected matrices, boolean relu and finite scale")
    m, k = a.shape
    n = b.shape[1]
    if (
        not 0 < min(m, n, k)
        or max(m, n, k) >= 2**31
        or b.shape != (k, n)
        or bias.shape != (n,)
        or out.shape != (m, n)
    ):
        raise ValueError("expected A[M,K], B[K,N], bias[N] and out[M,N]")
    if any(cp.may_share_memory(out, x) for x in (a, b, bias)):
        raise ValueError("cuBLASLt output must not overlap inputs")
    lib = _library()
    workspace = cp.empty(32 << 20, dtype=cp.uint8)
    stream = cp.cuda.get_current_stream()
    plans = []
    winner = None
    try:
        for broadcast, mode in ((False, "bias"), (True, "broadcast-C")):
            plan = _Call(cp, lib, device, stream, (*arrays, workspace))
            status = lib.lt_prepare(
                ct.byref(plan.handle),
                m,
                n,
                k,
                *(x.data.ptr for x in arrays),
                scale,
                relu,
                broadcast,
                workspace.data.ptr,
                workspace.nbytes,
                stream.ptr,
            )
            if status == 15:  # CUBLAS_STATUS_NOT_SUPPORTED
                continue
            if status:
                raise RuntimeError(f"cuBLASLt {mode} setup failed with status {status}")
            plan.mode = mode + ("+relu" if relu else "")
            plans.append(plan)
        winner = _select(cp, plans, stream)
        return winner
    finally:
        for plan in plans:
            if plan is not winner:
                plan.close()
