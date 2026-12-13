"""Matched-budget comparisons of search with and without equality saturation."""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
from lanky import claim
from lanky.prelude import Real

from benchmarks.experiments.egraphs import RewriteSearch
from benchmarks.experiments.search import search
from loopty import Arr, Fin, kernel, reduce_sum
from loopty.math import exp


@claim
def collect(
    a: Real, b: Real, x: Real
) -> (  # noqa: F821
    a * x + b * x == (a + b) * x  # noqa: F821
):
    """Collect a common right factor."""


@kernel
def outer(
    a: Arr[Fin[n], Real],  # noqa: F821
    b: Arr[Fin[n], Real],  # noqa: F821
    x: Arr[Fin[m], Real],  # noqa: F821
    y: Arr[Fin[n], Fin[m], Real],  # noqa: F821
):
    for i in y.dom:
        for j in y.dom[i]:
            y[i, j] = a[i] * x[j] + b[i] * x[j]


@kernel
def polynomial(
    a: Arr[Fin[n], Real],  # noqa: F821
    b: Arr[Fin[n], Real],  # noqa: F821
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = (a[i] * x[i]) * x[i] + b[i] * x[i]


@kernel
def weighted_rows(
    a: Arr[Fin[m], Real],  # noqa: F821
    b: Arr[Fin[m], Real],  # noqa: F821
    x: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    """Factoring inside the sum exposes weights shared across all rows."""
    for i in y.dom:
        y[i] = reduce_sum(a[j] * x[i, j] + b[j] * x[i, j] for j in x.dom[i])


def _bell(z):
    return exp(-z * z)


@kernel
def gaussian(
    a: Arr[Fin[m], Real],  # noqa: F821
    b: Arr[Fin[m], Real],  # noqa: F821
    idx: Arr[Fin[m], Fin[m]],  # noqa: F821
    x: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    """Each row reuses the same Gaussian factor for two weights per lookup."""
    for i in y.dom:
        y[i] = reduce_sum(
            a[j] * _bell(x[i, idx[j]]) + b[j] * _bell(x[i, idx[j]]) for j in idx.dom
        )


def fixture(fn, n, columns=16):
    rng = np.random.default_rng(17)
    m = n if fn is polynomial else columns
    if fn is weighted_rows or fn is gaussian:
        inputs = dict(
            a=rng.normal(size=m),
            b=rng.normal(size=m),
            x=rng.normal(size=(n, m)),
            y=np.zeros(n),
        )
        if fn is gaussian:
            inputs["idx"] = rng.permutation(m).astype(np.int32)
        return inputs
    return dict(
        a=rng.normal(size=n),
        b=rng.normal(size=n),
        x=rng.normal(size=m),
        y=np.zeros((n, m) if fn is outer else n),
    )


def run(fn, mode, args, *, cache=None, iteration=1):
    transforms = {f"split{k}": lambda s, k=k: s.split(fn.i, k) for k in (4, 8, 16)}
    inputs = fixture(fn, args.rows, args.columns)
    check = fixture(fn, 8, args.columns)
    start = time.perf_counter()
    frontier = search(
        fn,
        inputs=inputs,
        accuracy_inputs=check,
        seed=17,
        rewrite=RewriteSearch(
            fn.y, (collect,), extractor="greedy-dag" if mode == "dag" else "tree"
        )
        if mode in ("tree", "ranked", "dag")
        else None,
        cache=cache,
        platform=args.platform if mode in ("ranked", "existing") else None,
        schedules=transforms if mode != "source" else None,
        precompute=mode != "source",
        budget=args.budget,
    )
    elapsed = time.perf_counter() - start
    print(
        json.dumps(
            dict(
                kernel=fn.__name__,
                mode=mode,
                iteration=iteration,
                rows=args.rows,
                columns=None if fn is polynomial else args.columns,
                seconds=elapsed,
                budget=args.budget,
                best=frontier.best().recipe if frontier.best() else None,
                points=[p.to_json() for p in frontier.points],
                dropped=[d.to_json() for d in frontier.dropped],
                unmeasured=frontier.unmeasured,
            )
        ),
        flush=True,
    )
    if not any(p.baseline for p in frontier.points):
        raise RuntimeError("missing source measurement")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=32768)
    parser.add_argument(
        "--columns",
        type=int,
        default=16,
        help="Column count for outer and row reductions",
    )
    parser.add_argument(
        "--gaussian",
        action="store_true",
        help="Also compare a Gaussian reduction with indirect reads",
    )
    parser.add_argument(
        "--only",
        choices=("weighted_rows", "gaussian"),
        help="Run only this reduction, overriding workload flags",
    )
    parser.add_argument(
        "--dag", action="store_true", help="Also try greedy DAG extraction"
    )
    parser.add_argument(
        "--repeat-search",
        type=int,
        default=1,
        help="Repeat each search with a per-mode cache",
    )
    parser.add_argument("--budget", type=int, default=8)
    parser.add_argument("--platform", help="Measured Loopty platform file")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument(
        "--reduction",
        action="store_true",
        help="Also compare the sum of weighted entries per row",
    )
    args = parser.parse_args()
    if min(args.rows, args.columns, args.budget, args.repeat_search) <= 0:
        parser.error("rows, columns, repeat count and budget must be positive")
    modes = ["source", "existing", "tree"]
    if args.dag:
        modes.append("dag")
    if args.platform:
        modes.append("ranked")
    workloads = [outer, polynomial]
    if args.reduction:
        workloads.append(weighted_rows)
    if args.gaussian:
        workloads.append(gaussian)
    if args.only:
        workloads = [gaussian if args.only == "gaussian" else weighted_rows]
    for fn in workloads:
        for mode in reversed(modes) if args.reverse else modes:
            cache = {} if args.repeat_search > 1 else None
            for iteration in range(1, args.repeat_search + 1):
                run(fn, mode, args, cache=cache, iteration=iteration)
