"""Gaussian quadrature on periodic neighboring cells with two source fields.

The same interaction kernel acts on both densities. Compare their direct
sum, a table of interactions by relative offset, the automatically factored
sum, and the factored sum with the same hand-placed table. Each timed call
includes any table fill. Only the table placement is specified by hand.

Run with --device c or set PYOPENCL_CTX and use --device opencl. Timings
are synchronized wall times on resident arrays. Input copies and NumPy
validation stay outside the timer. Neighbor classes are sampled with
replacement, so a source image can contribute more than once. C runs check
the rewrite ledger on a small fixture and all variants against NumPy at
the timed sizes. OpenCL uses separate table kernels and reports no ledger
strength. Its comparison against NumPy covers both stages.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
from lanky import claim
from lanky.prelude import Real

from benchmarks.experiments.egraphs import RewriteSearch, propose
from benchmarks.experiments.search import recipe_of
from benchmarks.experiments.timing import timed
from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.math import exp
from loopty.verify.proof_gate import proof_gate


@claim
def combine(
    g: Real, a: Real, b: Real
) -> (  # noqa: F821
    g * a + g * b == g * (a + b)  # noqa: F821
):
    """Linearity in the two source densities."""


def interaction(d, t, weight):
    return exp(-(d * d) / (4.0 * t)) * weight


def contribution(d, t, weight, u, v):
    g = interaction(d, t, weight)
    return g * u + g * v


@kernel
def pairs(
    u: Arr[Fin[ne], Fin[nq], Fin[nm], Real],  # noqa: F821
    v: Arr[Fin[ne], Fin[nq], Fin[nm], Real],  # noqa: F821
    nbr: Arr[Fin[ne], Fin[nk], Fin[ne]],  # noqa: F821
    cls: Arr[Fin[ne], Fin[nk], Fin[nc]],  # noqa: F821
    off: Arr[Fin[nc], Real],  # noqa: F821
    R: Arr[Fin[nq], Real],  # noqa: F821
    W: Arr[Fin[nq], Real],  # noqa: F821
    t: Real,
    y: Arr[Fin[ne], Fin[nq], Fin[nm], Real],  # noqa: F821
):
    for e in y.dom:
        for q in y.dom[e]:
            for m in y.dom[e, q]:
                y[e, q, m] = reduce_sum(
                    contribution(
                        off[cls[e, k]] + R[q] - R[s],
                        t,
                        W[s],
                        u[nbr[e, k], s, m],
                        v[nbr[e, k], s, m],
                    )
                    for k in nbr.dom[e]
                    for s in W.dom
                )


def fixture(elements=5, neighbors=3, nodes=4, classes=4, columns=2, seed=17):
    rng = np.random.default_rng(seed)
    shape = (elements, nodes, columns)
    nodes_1d, weights = np.polynomial.legendre.leggauss(nodes)
    shifts = np.arange(classes) - classes // 2
    cls = rng.integers(0, classes, (elements, neighbors), dtype=np.int32)
    nbr = (np.arange(elements)[:, None] - shifts[cls]) % elements
    return dict(
        u=rng.normal(size=shape),
        v=rng.normal(size=shape),
        nbr=nbr.astype(np.int32),
        cls=cls,
        off=shifts.astype(np.float64),
        R=nodes_1d / 2,
        W=weights / 2,
        t=0.5,
        y=np.zeros(shape),
    )


def reference(u, v, nbr, cls, off, R, W, t, y):
    """Apply each relative-offset quadrature matrix to its source fields."""
    d = off[:, None, None] + R[None, :, None] - R[None, None, :]
    blocks = np.exp(-d * d / (4 * t)) * W
    out = np.zeros_like(y)
    for k in range(nbr.shape[1]):
        sources = nbr[:, k]
        out += blocks[cls[:, k]] @ (u[sources] + v[sources])
    return out


@kernel
def fill(
    off: Arr[Fin[nc], Real],  # noqa: F821
    R: Arr[Fin[nq], Real],  # noqa: F821
    W: Arr[Fin[nq], Real],  # noqa: F821
    t: Real,
    G: Arr[Fin[nc], Fin[nq], Fin[nq], Real],  # noqa: F821
):
    for c, q, s in G.dom:
        G[c, q, s] = interaction(off[c] + R[q] - R[s], t, W[s])


@kernel
def apply_table(
    u: Arr[Fin[ne], Fin[nq], Fin[nm], Real],  # noqa: F821
    v: Arr[Fin[ne], Fin[nq], Fin[nm], Real],  # noqa: F821
    nbr: Arr[Fin[ne], Fin[nk], Fin[ne]],  # noqa: F821
    cls: Arr[Fin[ne], Fin[nk], Fin[nc]],  # noqa: F821
    G: Arr[Fin[nc], Fin[nq], Fin[nq], Real],  # noqa: F821
    y: Arr[Fin[ne], Fin[nq], Fin[nm], Real],  # noqa: F821
):
    for e, q, m in y.dom:
        y[e, q, m] = reduce_sum(
            G[cls[e, k], q, s] * u[nbr[e, k], s, m]
            + G[cls[e, k], q, s] * v[nbr[e, k], s, m]
            for k in nbr.dom[e]
            for s in G.dom[0, q]
        )


def replay(base):
    rewrite = propose(base, RewriteSearch(base.source.y, (combine,)))
    if rewrite is None:
        raise RuntimeError("no replay for the Gaussian pair sum")
    return rewrite


def schedules(device="c"):
    base = Schedule(pairs, target=device)
    rewrite = replay(base)
    if device == "c":

        def table(s):
            return s.precompute(pairs.y, over=(pairs.cls, pairs.q, pairs.s), name="G")

        return dict(
            source=(base,),
            hand=(table(base),),
            rewrite=(rewrite,),
            joint=(table(rewrite),),
        )

    # A table shared across work groups needs a global hand-off. Fill it
    # on the same in-order queue before applying it, on every invocation.
    def parallel(s):
        e = s.source.e
        return s.split(e, 64).on_groups(e.outer).on_items(e.inner)

    make = Schedule(fill, target=device).on_groups(fill.c)
    apply = Schedule(apply_table, target=device)
    return dict(
        source=(parallel(base),),
        hand=(make, parallel(apply)),
        rewrite=(parallel(rewrite),),
        joint=(make, parallel(replay(apply))),
    )


def _args(s, data):
    return {key: data[key] for key in s.term.param_names}


def _prepare(stages, data, queue):
    steps = [(s.compiled(queue), _args(s, data)) for s in stages]

    def run():
        for compiled, kwargs in steps:
            compiled(**kwargs)
        if queue is not None:
            queue.finish()

    return run


def run(args):
    data = fixture(
        args.elements, args.neighbors, args.nodes, args.classes, args.columns, args.seed
    )
    expected = reference(**data)
    queue = None
    if args.device == "opencl":
        if not os.environ.get("PYOPENCL_CTX"):
            raise ValueError("select one OpenCL device with PYOPENCL_CTX")
        import pyopencl as cl
        import pyopencl.array as cla

        context = cl.create_some_context(interactive=False)
        if len(context.devices) != 1:
            raise ValueError("select exactly one OpenCL device")
        queue = cl.CommandQueue(context)
        data = {
            k: cla.to_device(queue, v) if isinstance(v, np.ndarray) else v
            for k, v in data.items()
        }
        data["G"] = cla.empty(queue, (args.classes, args.nodes, args.nodes), np.float64)
        queue.finish()
    start = time.perf_counter()
    plans = schedules(args.device)
    plan_seconds = time.perf_counter() - start
    calls = {}
    records = {}
    check = fixture()
    baseline = plans["source"][0].example(**check)
    for name, stages in plans.items():
        evidence = None
        if queue is None:
            reason, evidence, _ = proof_gate(
                stages[0].example(**check), baseline.facts(), minimum="tested"
            )
            if reason:
                raise RuntimeError(f"{name}: {reason}")
        data["y"].fill(np.nan)
        if queue is not None:
            queue.finish()
        start = time.perf_counter()
        calls[name] = _prepare(stages, data, queue)
        calls[name]()
        seconds = time.perf_counter() - start
        actual = data["y"] if queue is None else data["y"].get()
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
        records[name] = dict(
            recipes=[recipe_of(s) for s in stages],
            effective_rewrite=evidence,
            first_call_s=seconds,
            max_abs_error=float(np.max(np.abs(actual - expected))),
        )
    if not args.check_only:
        results = timed(calls, repeat=args.repeat, rounds=args.rounds, seed=args.seed)
        for name, result in results.items():
            records[name]["warm_wall"] = result.to_json()
    print(
        json.dumps(
            dict(parameters=vars(args), plan_seconds=plan_seconds, candidates=records)
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["c", "opencl"], default="c")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--seed", type=int, default=17)
    for name, default in dict(
        elements=4096, neighbors=8, nodes=6, classes=4, columns=3, repeat=7, rounds=3
    ).items():
        parser.add_argument(f"--{name}", type=int, default=default)
    options = parser.parse_args()
    if any(type(v) is int and v <= 0 for k, v in vars(options).items() if k != "seed"):
        parser.error("sizes, rounds and repetitions must be positive")
    run(options)
