"""Run the emitted Hopper FA3 kernel once, with a time limit.

    python examples/cuda/hopper/run_fa3.py --build-only   # nvcc only, no device
    python examples/cuda/hopper/run_fa3.py --device 0

It needs numpy, nvcc and an ``sm_90a`` device, and no other package. A kernel that
hangs cannot hold the device, for two reasons. Each wait at a barrier has a limit in
clock cycles and stops the kernel with an error. And the run is in a process of its
own, which is killed after ``--seconds``.

The exit code is 0 if every result agrees with numpy, 1 if a number is wrong, 2 if a
run failed and 3 if it was killed.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import sys

import numpy as np

from loopty import Arr, Fin, Where, dims, kernel, reduce_sum
from loopty.backends.cuda.launcher import compile_emitted_cuda
from loopty.backends.cuda.tma_wgmma import emit_fa3_wgmma_cuda
from loopty.math import exp

B, H, N, D = dims("B H N D")

# About one second on a 2 GHz clock. A tile takes microseconds.
WAIT_LIMIT = 2_000_000_000


@kernel
def attention(
    q: Arr[Fin[B], Fin[2 * H], Fin[N], Fin[D], np.float32],
    k: Arr[Fin[B], Fin[H], Fin[N], Fin[D], np.float32],
    v: Arr[Fin[B], Fin[H], Fin[N], Fin[D], np.float32],
    sink: Arr[Fin[2 * H], np.float32],
    scale: np.float32,
    o: Arr[Fin[B], Fin[2 * H], Fin[N], Fin[D], np.float32],
):
    s: Arr[
        Where[b : Fin[B], h : Fin[2 * H], i : Fin[N], j : Fin[N], j <= i],
        np.float32,
    ]
    for b, h, i, j in s.dom:
        s[b, h, i, j] = scale * reduce_sum(
            q[b, h, i, e] * k[b, h // 2, j, e] for e in q.dom[b, h, i])
    for b, h, i, e in o.dom:
        o[b, h, i, e] = reduce_sum(
            exp(s[b, h, i, j]) * v[b, h // 2, j, e] for j in s.dom[b, h, i]
        ) / (exp(sink[h]) + reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i]))


def reference(q, k, v, sink, scale):
    """The same in numpy, in double precision."""
    k, v = (np.repeat(x, 2, axis=1).astype(np.float64) for x in (k, v))
    s = scale * np.einsum("bhid,bhjd->bhij", q.astype(np.float64), k)
    seen = np.arange(k.shape[2])[None, :] <= np.arange(q.shape[2])[:, None]
    p = np.where(seen, np.exp(s), 0.0)
    total = p.sum(-1, keepdims=True) + np.exp(sink)[None, :, None, None]
    return np.einsum("bhij,bhjd->bhid", p / total, v)


class Device:
    """The few driver calls that a run needs."""

    def __init__(self, ordinal: int) -> None:
        self.lib = ctypes.CDLL("libcuda.so.1")
        device, context = ctypes.c_int(), ctypes.c_void_p()
        self("cuInit", 0)
        self("cuDeviceGet", ctypes.byref(device), ordinal)
        self("cuDevicePrimaryCtxRetain", ctypes.byref(context), device)
        self("cuCtxSetCurrent", context)

    def __call__(self, name: str, *args) -> None:
        code = getattr(self.lib, name)(*args)
        if code:
            raise RuntimeError(f"{name} failed with error {code}")

    def put(self, host: np.ndarray) -> DeviceArray:
        address = ctypes.c_uint64()
        self("cuMemAlloc_v2", ctypes.byref(address), ctypes.c_size_t(host.nbytes))
        self("cuMemcpyHtoD_v2", address, host.ctypes.data_as(ctypes.c_void_p),
             ctypes.c_size_t(host.nbytes))
        return DeviceArray(address, host.shape, host.dtype)

    def get(self, there: DeviceArray) -> np.ndarray:
        host = np.empty(there.shape, there.dtype)
        self("cuMemcpyDtoH_v2", host.ctypes.data_as(ctypes.c_void_p), there.address,
             ctypes.c_size_t(host.nbytes))
        return host


class DeviceArray:
    def __init__(self, address, shape, dtype) -> None:
        self.address, self.shape, self.dtype = address, shape, dtype
        self.__cuda_array_interface__ = {
            "data": (address.value, False), "shape": shape, "typestr": dtype.str,
            "strides": None, "version": 3}


def build(warpgroups: int, stages: int):
    emitted = emit_fa3_wgmma_cuda(
        attention, n_consumer_wg=warpgroups, stages=stages, wait_limit=WAIT_LIMIT)
    return compile_emitted_cuda(emitted, compile_now=True)


def run(case: dict, ordinal: int) -> float:
    """The largest error of one run."""
    n, rng = case["n"], np.random.default_rng(0)
    q, k, v = (rng.uniform(-1, 1, (1, heads, n, 64)).astype(np.float16)
               for heads in (2, 1, 1))
    sink, scale = np.array([0.5, -1.0], np.float32), 0.125
    device = Device(ordinal)
    out = device.put(np.full(q.shape, np.nan, np.float32))
    build(case["warpgroups"], case["stages"]).run_attention(
        *(device.put(x) for x in (q, k, v)), out, sink=device.put(sink), scale=scale)
    device("cuCtxSynchronize")
    return float(np.max(np.abs(device.get(out) - reference(q, k, v, sink, scale))))


# One round, a part of a tile, and more rounds than twice the ring.
CASES = [
    {"warpgroups": w, "stages": s, "n": n}
    for w, s in ((1, 2), (2, 2), (2, 3)) for n in (1, 64, 100, 1000)
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--tolerance", type=float, default=5e-3)
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--one", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.one:
        print(run(json.loads(args.one), args.device))
        return 0
    for w, s in dict.fromkeys((c["warpgroups"], c["stages"]) for c in CASES):
        stats = build(w, s).ptxas_stats()
        print(f"built: {w} warpgroups, {s} stages, {stats.registers} registers, "
              f"{stats.spill_stores_bytes + stats.spill_loads_bytes} bytes spilled")
    if args.build_only:
        return 0
    worst = 0
    for case in CASES:
        command = [sys.executable, __file__, "--device", str(args.device), "--one",
                   json.dumps(case)]
        try:
            done = subprocess.run(
                command, capture_output=True, text=True, timeout=args.seconds)
        except subprocess.TimeoutExpired:
            print(f"{case}: killed after {args.seconds} s")
            return 3  # do not send more work to a device that may hang
        if done.returncode:
            print(f"{case}: failed\n{done.stderr[-800:]}")
            return 2
        error = float(done.stdout.split()[-1])
        good = error <= args.tolerance
        worst |= not good
        print(f"{case}: largest error {error:.2e}{'' if good else ', too large'}")
    return worst


if __name__ == "__main__":
    sys.exit(main())
