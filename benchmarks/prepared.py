"""Compare the two checked binding paths using one packed matrix kernel.

From a checkout with the development dependencies installed, extract the
trusted baseline module and pass its path. Loading that file executes Python.

    git show 4329849:src/loopty/compiled.py > /tmp/compiled_before.py
    export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
    taskset -c 0 python -m benchmarks.prepared /tmp/compiled_before.py

Choose a free core. These are warm medians per call, including buffer checks.
"""

import argparse
import runpy
from statistics import median
from time import perf_counter_ns as clock
from unittest.mock import patch

import numpy as np

import loopty.backends.compiled as current
from benchmarks.fixtures.packed_product import packed_product


def compare(baseline):
    print("side build_first_ms before_us after_us numpy_us faster_rounds")
    for n in (8, 16, 32, 64, 96, 128):
        rng = np.random.default_rng(913)
        a, b = rng.normal(size=(2, n, n))
        c = np.empty_like(a)
        expect = a @ b
        start = clock()
        op = packed_product(n, n, n, 6, 4, 2, 128).compiled()
        first = op.prepare(A=a, B=b, C=c)
        compile_ms = (clock() - start) / 1e6
        with (
            patch.object(current, "Prepared", baseline["Prepared"]),
            patch.object(current, "_bind_host", baseline["_bind_host"]),
        ):
            old = op.prepare(A=a, B=b, C=c)
        assert type(old) is baseline["Prepared"] and first._bound and old._bound
        paths = [old, first, lambda: np.matmul(a, b, out=c)]
        for fn in paths:
            c.fill(np.nan)
            fn()
            np.testing.assert_allclose(c, expect, atol=1e-10, rtol=1e-12)
        times = [[], [], []]
        batch = 1000 if n <= 32 else 100
        for trial in range(31):
            for i in rng.permutation(3):
                fn = paths[i]
                start = clock()
                for j in range(batch):
                    fn()
                times[i].append((clock() - start) / batch / 1000)
        print(
            n,
            round(compile_ms, 3),
            *[round(median(ts), 4) for ts in times],
            sum(x < y for x, y in zip(times[1], times[0])),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "baseline", help="trusted Python file containing the previous call binding"
    )
    compare(runpy.run_path(parser.parse_args().baseline))
