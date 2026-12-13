"""Compare checked FP64 warp sums with resident CuPy reductions."""

import argparse
import json
from statistics import median
from time import perf_counter

import numpy as np

from benchmarks.kernels import WarpSum
from benchmarks.kernels.tuning import warm_samples


def compare(rows, cols, seed):
    import cupy as cp

    kernel = WarpSum(rows, cols, allow_reassociation=True).build()
    x = np.random.default_rng(seed).normal(size=(rows, cols))
    reference = cp.asarray(x.sum(axis=1, dtype=np.longdouble).astype(float))
    a, out = cp.asarray(x), cp.empty(rows, dtype=cp.float64)
    calls = {
        "warp": kernel.prepare(a, out=out),
        "cupy": lambda: cp.sum(a, axis=1, out=out),
    }
    errors = {}
    for name, run in calls.items():
        out.fill(cp.nan)
        run()
        cp.testing.assert_allclose(out, reference, rtol=1e-12, atol=1e-10)
        errors[name] = float(cp.max(cp.abs(out - reference)))
    samples = warm_samples(
        calls,
        cp.cuda.get_current_stream().synchronize,
        rounds=9,
        batch=16,
        seed=seed,
        clock=perf_counter,
    )
    return dict(
        rows=rows,
        cols=cols,
        seed=seed,
        batch=16,
        errors=errors,
        median_s={k: median(v) for k, v in samples.items()},
        samples_s=samples,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", type=int)
    parser.add_argument("cols", type=int, nargs="+")
    parser.add_argument("--seed", type=int, default=31)
    args = parser.parse_args()
    for cols in args.cols:
        print(json.dumps(compare(args.rows, cols, args.seed)), flush=True)
