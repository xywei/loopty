"""Compare register layouts and data movement against resident FP64 matmul."""

from __future__ import annotations

import argparse
import ctypes as ct
import json
from statistics import median
from time import perf_counter

import numpy as np

from benchmarks.kernels import Gemm, Mma, Simd
from benchmarks.kernels.tuning import warm_samples


def _dgemm(path, a, b, out):
    """Bind a single-threaded LP64 CBLAS implementation to our C-order buffers."""
    fn = ct.CDLL(path).cblas_dgemm
    i, d, p = ct.c_int, ct.c_double, ct.c_void_p
    fn.argtypes = [i] * 6 + [d, p, i, p, i, d, p, i]
    fn.restype = None
    m, k = a.shape
    n = b.shape[1]
    args = (
        101,
        111,
        111,
        m,
        n,
        k,
        1.0,
        a.ctypes.data,
        k,
        b.ctypes.data,
        n,
        0.0,
        out.ctypes.data,
        n,
    )

    def call():
        fn(*args)
        return out

    return call


def layouts(sm, *, mode=None, k=None):
    if mode in ("async-panels", "shared-layouts"):
        if sm is None or sm < 90:
            raise ValueError("async panels require SM90 or newer")
        direct = Mma(sm=sm, warps=(2, 2), tiles_m=4, tiles_n=4, instruction="m16n8k8")
        if mode == "async-panels":
            yield direct
        for depth in (8, 16):
            if k is not None and k % depth:
                continue
            if mode == "shared-layouts":
                for padding, swizzle in (
                    ((2, 8), ()),
                    ((2, 4), ()),
                    ((4, 4), ()),
                    ((0, 0), ()),
                    ((0, 4), ("A",)),
                    ((4, 0), ("B",)),
                    ((0, 0), ("A", "B")),
                ):
                    yield direct.stage("A", "B").copy_async(
                        depth=depth, padding=padding, swizzle=swizzle
                    )
                continue
            for stages in (1, 2, 3):
                yield (
                    direct.stage("A", "B")
                    .copy_async(depth=depth)
                    .pipeline(stages=stages)
                )
    elif mode == "wide":
        if sm is None or sm < 90:
            raise ValueError("wide MMA requires SM90 or newer")
        for grid in [(1, 4), (2, 2)]:
            yield Mma(sm=sm, warps=grid, tiles_m=4, tiles_n=4)
            yield Mma(sm=sm, warps=grid, tiles_m=2, tiles_n=4, instruction="m16n8k8")
    elif sm is None:
        for rows, vectors in [(4, 4), (8, 2)]:
            yield Simd(
                rows=rows, width=8, vectors=vectors, native=True, contract=True
            ).packed(block_k=2048)
    else:
        for grid in [(1, 4), (2, 2), (4, 1)]:
            tile = Mma(sm=sm, warps=grid, tiles_m=4, tiles_n=4)
            yield tile
            if grid[1] > 1:
                yield tile.stage("A")
            if grid[0] > 1:
                yield tile.stage("B")
            if grid == (2, 2):
                yield tile.stage("A", "B")


def compare(xp, shape, libs, seed=17, rounds=7, mode=None):
    m, n, k = shape
    gpu = xp is not np
    sm = int(xp.cuda.Device().compute_capability) if gpu else None
    sync = xp.cuda.get_current_stream().synchronize if gpu else lambda: None
    rng = np.random.default_rng(seed)
    x, y = rng.standard_normal((m, k)), rng.standard_normal((k, n))
    ref = x @ y
    probes = rng.standard_normal((n, 2)).astype(np.longdouble)
    np.testing.assert_allclose(ref @ probes, x @ (y @ probes), rtol=1e-10, atol=1e-9)
    a, b = xp.asarray(x), xp.asarray(y)
    out = xp.empty((m, n), dtype=xp.float64)
    calls = {xp.__name__ + ".matmul": lambda: xp.matmul(a, b, out=out)}
    if gpu and libs:
        raise ValueError("CBLAS libraries require CPU buffers")
    for path in libs:
        calls[path.split("/")[-1]] = _dgemm(path, a, b, out)
    problem = Gemm(m, n, k, allow_mma=gpu, allow_fma=not gpu)
    for plan in layouts(sm, mode=mode, k=k):
        calls[str(plan)] = problem.build(plan).prepare(a, b, out=out)
    first, errors = {}, {}
    for name, call in calls.items():
        out.fill(xp.nan)
        sync()
        start = perf_counter()
        call()
        sync()
        first[name] = perf_counter() - start
        host = xp.asnumpy(out) if gpu else out
        np.testing.assert_allclose(host, ref, rtol=1e-12, atol=1e-10)
        errors[name] = float(np.max(np.abs(host - ref)))
    batch = max(1, min(64, (2**29 if gpu else 2**24) // (m * n * k)))
    samples = warm_samples(
        calls, sync, rounds=rounds, batch=batch, seed=seed, clock=perf_counter
    )
    return dict(
        shape=shape,
        seed=seed,
        batch=batch,
        first_s=first,
        abs_errors=errors,
        median_s={key: median(row) for key, row in samples.items()},
        samples_s=samples,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=["cpu", "gpu"])
    parser.add_argument("shapes", nargs="+", help="MxNxK")
    parser.add_argument(
        "--cblas", action="append", default=[], help="LP64 library path"
    )
    parser.add_argument("--seed", type=int, default=17)
    mode = parser.add_mutually_exclusive_group()
    for name in ("wide", "async-panels", "shared-layouts"):
        mode.add_argument("--" + name, action="store_const", const=name, dest="mode")
    args = parser.parse_args()
    if args.target == "gpu":
        import cupy as xp
    else:
        xp = np
    for s in args.shapes:
        shape = tuple(map(int, s.split("x")))
        if len(shape) != 3 or not all(0 < x < 2**31 for x in shape):
            parser.error("expected MxNxK with positive LP64 sizes")
        print(
            json.dumps(
                compare(
                    xp,
                    shape,
                    args.cblas,
                    seed=args.seed,
                    mode=args.mode,
                )
            ),
            flush=True,
        )
