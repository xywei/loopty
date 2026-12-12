"""Compare resident FP64 GEMM calls against NumPy BLAS or CuPy cuBLAS.

Run in a fresh process with one BLAS thread. All candidates reuse allocated
outputs. Times include Python dispatch, with one GPU sync per batch.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from statistics import median

import numpy as np

from loopty.loopy_ext import Gemm, Mma, Refusal, Simd


def proposals(sm):
    if sm is not None:
        for warps in (2, 4, 8):
            for shared in (False, True):
                yield Mma(sm=sm, warps=warps, stage_a=shared)
        for rows, cols in ((2, 2), (4, 2), (2, 4), (4, 4)):
            yield Mma(sm=sm, warps=4, tiles_m=rows, tiles_n=cols)
        return
    for width in (4, 8):
        for pack, block in [(False, None), (True, None), (True, 64), (True, 256)]:
            yield Simd(
                width=width, pack=pack, block_k=block, native=True, contract=True
            )
    yield Simd(width=4, native=True)
    for rows, vectors in ((8, 1), (8, 2), (4, 2), (4, 4)):
        for block in (None, 128):
            yield Simd(
                rows=rows,
                width=8,
                vectors=vectors,
                pack=True,
                block_k=block,
                native=True,
                contract=True,
            )


def frozen(sm, n):
    """One previously selected proposal per shape. No ranking on holdout."""
    if sm is None:
        yield Simd(
            rows=4,
            width=8,
            vectors=4,
            pack=True,
            native=True,
            contract=True,
            block_k=128 if n <= 128 or n > 2048 else None,
        )
    elif n <= 128:
        yield Mma(sm=sm, warps=4, stage_a=True)
    else:
        size = 2 if n <= 512 else 4
        yield Mma(sm=sm, warps=4, tiles_m=size, tiles_n=size)


def compare(xp, n, *, rounds=7, seed=17, holdout=False):
    gpu = xp is not np
    sm = int(xp.cuda.Device().compute_capability) if gpu else None
    sync = xp.cuda.get_current_stream().synchronize if gpu else lambda: None
    rng = np.random.default_rng(seed)
    x, y = (rng.standard_normal((n, n)) for _ in range(2))
    a, b = xp.asarray(x), xp.asarray(y)
    ref = x @ y
    # Independently exercise the CPU reference with two extended-precision
    # projections. No device-host copies enter the timing region.
    probes = rng.standard_normal((n, 2)).astype(np.longdouble)
    np.testing.assert_allclose(ref @ probes, x @ (y @ probes), atol=1e-9, rtol=1e-10)
    out = xp.empty_like(a)
    baseline = "cupy.matmul" if gpu else "numpy.matmul"
    calls = {baseline: lambda: xp.matmul(a, b, out=out)}
    problem = Gemm(n, n, n, allow_fma=True, allow_mma=True)
    refused = {}
    for candidate in problem.explore(frozen(sm, n) if holdout else proposals(sm)):
        label = str(candidate.schedule)
        if isinstance(candidate, Refusal):
            refused[label] = candidate.reason
        else:
            calls[label] = candidate.prepare(a, b)

    first, errors = {}, {}
    sync()
    for label, call in calls.items():
        start = time.perf_counter()
        result = call()
        sync()
        first[label] = time.perf_counter() - start
        host = xp.asnumpy(result) if gpu else result
        error = float(np.max(np.abs(host - ref)) / np.max(np.abs(ref)))
        if not np.isfinite(error) or error > 1e-12:
            raise ValueError(f"{label} relative max error {error}")
        errors[label] = error
        call()
    sync()
    order = list(calls)
    samples = {key: [] for key in calls}
    shuffle = random.Random(seed)
    batch = max(1, min(128, (2**29 if gpu else 2**24) // n**3))
    for _ in range(rounds):
        shuffle.shuffle(order)
        for label in order:
            call = calls[label]
            start = time.perf_counter()
            for _ in range(batch):
                call()
            sync()
            samples[label].append((time.perf_counter() - start) / batch)
    return dict(
        n=n,
        seed=seed,
        holdout=holdout,
        baseline=baseline,
        batch=batch,
        first_s=first,
        errors=errors,
        median_s={key: median(row) for key, row in samples.items()},
        samples_s=samples,
        refused=refused,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=["cpu", "gpu"])
    parser.add_argument("sizes", nargs="+", type=int)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument(
        "--holdout", action="store_true", help="use fixed schedules and a fresh seed"
    )
    args = parser.parse_args()
    if min(args.sizes) < 1 or args.rounds < 1:
        parser.error("sizes and rounds must be positive")
    if args.target == "gpu":
        import cupy as xp
    else:
        xp = np
    for size in args.sizes:
        print(
            json.dumps(
                compare(
                    xp,
                    size,
                    rounds=args.rounds,
                    seed=83 if args.holdout else 17,
                    holdout=args.holdout,
                )
            ),
            flush=True,
        )
