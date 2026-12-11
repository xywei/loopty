"""Matched-budget comparisons of search with and without equality saturation."""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
from lanky import claim
from lanky.prelude import Real

from loopty import Arr, Fin, kernel
from loopty.egraphs import RewriteSearch
from loopty.search import search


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


def fixture(fn, n):
    rng = np.random.default_rng(17)
    m = 16 if fn is outer else n
    return dict(
        a=rng.normal(size=n),
        b=rng.normal(size=n),
        x=rng.normal(size=m),
        y=np.zeros((n, m) if fn is outer else n),
    )


def run(fn, mode, args):
    transforms = {f"split{k}": lambda s, k=k: s.split(fn.i, k) for k in (4, 8, 16)}
    inputs = fixture(fn, args.rows)
    check = fixture(fn, 8)
    start = time.perf_counter()
    frontier = search(
        fn,
        inputs=inputs,
        accuracy_inputs=check,
        seed=17,
        rewrite=RewriteSearch(fn.y, (collect,)) if mode in ("tree", "ranked") else None,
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
                rows=args.rows,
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
    parser.add_argument("--budget", type=int, default=8)
    parser.add_argument("--platform", help="Measured Loopty platform file")
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    modes = ["source", "existing", "tree"]
    if args.platform:
        modes.append("ranked")
    for fn in (outer, polynomial):
        for mode in reversed(modes) if args.reverse else modes:
            run(fn, mode, args)
