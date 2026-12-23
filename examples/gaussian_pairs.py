"""Gaussian pair sums: a transcendental factor precomputed, recomputed, or tabulated.

Every element ``e`` interacts with its ``nk`` neighbours ``nbr[e, k]``, and
at each of its ``nq`` nodes ``q`` and for each of ``nm`` right-hand sides
``m`` it sums, over the neighbour's nodes ``s``, a Gaussian of the distance
between the two nodes times a weight and the neighbour's value::

    y[e, q, m] = sum over k, s of  G(d) * W[s] * u[nbr[e, k], s, m]
    d = off[cls[e, k]] + R[q] - R[s],    G(d) = exp(-d * d / (4 t))

In ``pairs`` the offset between an element and its neighbour depends only on
the pair's class, ``cls[e, k]``, one of ``nc``. So the factor ``G(d) *
W[s]`` depends on ``(cls[e, k], q, s)`` only, and a table ``G[c, q, s]``
replaces ``ne * nk * nq * nq * nm`` evaluations of ``exp`` by ``nc * nq *
nq``. In ``pairs_irregular`` each element has coordinates of its own, no
class exists, and the most a table can save is the reuse across the ``nm``
right-hand sides: one table per pair, or per element. Whether reading a
table beats computing ``exp`` again depends on the machine, its ``exp``
against its memory, which is what ``python -m benchmarks.experiments search`` measures.

The kernels are written as the math says them. Where the factor is computed
is a schedule's choice:

``per_class``
    ``precompute(pairs.y, over=(pairs.cls, pairs.q, pairs.s), name="G")``:
    the factor stored once per class and node pair, read through ``cls``.
``recomputed``
    ``per_class.substitute(per_class.G)``: the converse step, which gives the
    kernel as written back.
``tabulated``
    ``tabulate(pairs.y, exp, domain=(-30.0, 0.0), degree=10, panels=64)``:
    ``exp`` read from a piecewise polynomial where its argument is in the
    domain, an approximate step with a sampled error bound.
``per_pair``
    ``precompute(pairs_irregular.y, over=(e, k, q, s), name="H")``: the
    irregular factor stored per pair, reused across the right-hand sides.

Run this file three ways.

``python examples/gaussian_pairs.py``
    Runs both kernels natively, then each schedule compiled, and compares
    each with the native run.

``lanky check examples/gaussian_pairs.py``
    The kernels' obligations, and each step's rows: the equality of each
    precompute, decided by a structural check and proved by Lean with
    Mathlib; the tables' facts; the tabulation's bound, tested.

``loopty run examples/gaussian_pairs.py``
    Compiles every schedule for the C target and compares it with the native
    run.

``python -m benchmarks.experiments search examples/gaussian_pairs.py --kernel pairs``
    Add ``--tabulate exp=-30:0`` to see the tradeoff between time and
    error for precomputes and tabulations. Use a quiet machine as described
    in ``docs/precompute-search.md``.
"""

from __future__ import annotations

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.math import exp

#: Elements, neighbours per element, nodes per element, classes, right-hand
#: sides. Tiny: the point is the ledger and the steps.
ELEMENTS, NEIGHBOURS, NODES, CLASSES, COLUMNS = 6, 3, 4, 2, 2


def gaussian(d: float, t: float) -> float:
    """``exp(-d * d / (4 t))``: numpy's natively, a call of ``exp`` when traced."""
    return exp(-(d * d) / (4.0 * t))


@kernel
def pairs(
    u: Arr[Fin[ne], Fin[nq], Fin[nm], Real],
    nbr: Arr[Fin[ne], Fin[nk], Fin[ne]],
    cls: Arr[Fin[ne], Fin[nk], Fin[nc]],
    off: Arr[Fin[nc], Real],
    R: Arr[Fin[nq], Real],
    W: Arr[Fin[nq], Real],
    t: Real,
    y: Arr[Fin[ne], Fin[nq], Fin[nm], Real],
):
    """The Gaussian pair sum, the offset of a pair given by its class."""
    for e in y.dom:
        for q in y.dom[e]:
            for m in y.dom[e, q]:
                y[e, q, m] = reduce_sum(
                    gaussian(off[cls[e, k]] + R[q] - R[s], t)
                    * W[s]
                    * u[nbr[e, k], s, m]
                    for k in nbr.dom[e]
                    for s in W.dom
                )


@kernel
def pairs_irregular(
    u: Arr[Fin[ne], Fin[nq], Fin[nm], Real],
    nbr: Arr[Fin[ne], Fin[nk], Fin[ne]],
    x: Arr[Fin[ne], Fin[nq], Real],
    W: Arr[Fin[nq], Real],
    t: Real,
    y: Arr[Fin[ne], Fin[nq], Fin[nm], Real],
):
    """The same sum with coordinates of each element's own: no classes."""
    for e in y.dom:
        for q in y.dom[e]:
            for m in y.dom[e, q]:
                y[e, q, m] = reduce_sum(
                    gaussian(x[e, q] - x[nbr[e, k], s], t)
                    * W[s]
                    * u[nbr[e, k], s, m]
                    for k in nbr.dom[e]
                    for s in W.dom
                )


def make_inputs(
    ne: int = ELEMENTS,
    nk: int = NEIGHBOURS,
    nq: int = NODES,
    nc: int = CLASSES,
    nm: int = COLUMNS,
    seed: int = 0,
    irregular: bool = False,
) -> dict:
    """The arguments of ``pairs`` (or of ``pairs_irregular``) at these sizes."""
    rng = np.random.default_rng(seed)
    nodes = np.polynomial.legendre.leggauss(nq)
    data = {
        "u": Arr.from_numpy(rng.standard_normal((ne, nq, nm))),
        "nbr": Arr.from_numpy(rng.integers(0, ne, size=(ne, nk)).astype(np.int64)),
        "W": Arr.from_numpy(np.ascontiguousarray(nodes[1])),
        "t": 0.25,
        "y": Arr.zeros((ne, nq, nm)),
    }
    if irregular:
        # Centers in [-1, 1], as the classes' offsets are: two nodes are then
        # less than 3 apart, the Gaussian's argument stays in [-9, 0], and
        # exp is computed rather than flushed to zero, at any ne.
        centers = rng.uniform(-1.0, 1.0, size=(ne, 1))
        data["x"] = Arr.from_numpy(centers + 0.5 * nodes[0][None, :])
    else:
        classes = rng.integers(0, nc, size=(ne, nk)).astype(np.int64)
        data["cls"] = Arr.from_numpy(classes)
        data["off"] = Arr.from_numpy(np.linspace(-1.0, 1.0, nc))
        data["R"] = Arr.from_numpy(np.ascontiguousarray(0.5 * nodes[0]))
    return data


def irregular_inputs(**sizes: int) -> dict:
    """The arguments of ``pairs_irregular``."""
    return make_inputs(irregular=True, **sizes)


#: The factor stored once per class and node pair.
per_class = (
    Schedule(pairs, target="c")
    .precompute(pairs.y, over=(pairs.cls, pairs.q, pairs.s), name="G")
    .example(**make_inputs())
)

#: The converse step: the factor computed where it is read, the kernel as written.
recomputed = per_class.substitute(per_class.G)

#: exp read from a table of degree 10 on 64 panels of [-30, 0].
tabulated = (
    Schedule(pairs, target="c")
    .tabulate(pairs.y, exp, domain=(-30.0, 0.0), degree=10, panels=64)
    .example(**make_inputs())
)

#: The irregular factor stored per pair, reused across the right-hand sides.
per_pair = (
    Schedule(pairs_irregular, target="c")
    .precompute(
        pairs_irregular.y,
        over=(
            pairs_irregular.e,
            pairs_irregular.k,
            pairs_irregular.q,
            pairs_irregular.s,
        ),
        name="H",
    )
    .example(**irregular_inputs())
)


def example_inputs() -> dict:
    """The inputs ``loopty run`` gives each kernel."""
    return {"pairs": make_inputs(), "pairs_irregular": irregular_inputs()}


def main() -> int:
    """Run both kernels natively, then every schedule compiled, and compare."""
    from loopty.backends.executor import LoopyExecutor, differences

    data = make_inputs()
    pairs(**data)
    first = np.array2string(data["y"].numpy()[0, :, 0], precision=4)
    print(f"pairs: y[0, :, 0] = {first}")
    (table,) = per_class.precomputed
    evaluations = ELEMENTS * NEIGHBOURS * NODES * NODES * COLUMNS
    cells = CLASSES * NODES * NODES
    print(f"per_class: {table.name} has {cells} cells for {evaluations} evaluations")
    executor = LoopyExecutor()
    ok = True
    for name, kernel_, schedule, inputs in (
        ("per_class", pairs, per_class, make_inputs),
        ("recomputed", pairs, recomputed, make_inputs),
        ("tabulated", pairs, tabulated, make_inputs),
        ("per_pair", pairs_irregular, per_pair, irregular_inputs),
    ):
        fact = executor.differential(kernel_, schedule, inputs())
        print(f"{name}:")
        for line in differences(fact):
            print(f"  {line}")
        ok = ok and fact.status.value == "tested"
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
