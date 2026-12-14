"""Step 14. Estimate the price of a production run.

Run python step_14.py with Loopty, Lanky, NumPy and a C compiler.
For the optional proposal generator install egglog==14.0.0 and add --search.
"""

# ruff: noqa: F821
from __future__ import annotations

import argparse

import numpy as np
from lanky import claim
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.proof_gate import proof_gate


# 1. Material and labor are estimated costs per unit. Compare each product
# with several production volumes. Use floating point for planning only.
@kernel
def cost(
    material: Arr[Fin[n], Real],
    labor: Arr[Fin[n], Real],
    units: Arr[Fin[m], Real],
    price: Arr[Fin[n], Fin[m], Real],
):
    for i, j in price.dom:
        price[i, j] = material[i] * units[j] + labor[i] * units[j]


# 2. The distributive law saves one multiplication per output. It also
# makes the unit cost independent of j, so we can store it once per row.
@claim
def factor(a: Real, b: Real, x: Real) -> a * x + b * x == (a + b) * x:
    """Collect a common scale over real numbers."""


def suggest():
    # Optional external search. A leaf stands for one read in this cell.
    # Register a rule, run one bounded round and extract the cheaper tree.
    # Translate only the recognized factorization into a Loopty step.
    from egglog import EGraph, Expr, String, expr_parts, rewrite, var

    class Number(Expr):
        def __init__(self, name: String) -> None: ...
        def __add__(self, other: Number) -> Number: ...
        def __mul__(self, other: Number) -> Number: ...

    a, b, x = (var(k, Number) for k in ("a", "b", "x"))
    left, right, count = map(Number, ("material", "labor", "units"))
    source = left * count + right * count
    graph = EGraph()
    graph.register(source, rewrite(a * x + b * x).to((a + b) * x))
    graph.run(1)
    chosen = graph.extract(source)
    if expr_parts(chosen) != expr_parts((left + right) * count):
        raise ValueError("no recognized cheaper expression")
    print("Proposal", chosen)
    return factor


def plan(rule=factor):
    # 3. Replay the identity against the actual expression, including its
    # indices. The e-graph cannot bypass the schedule checks.
    factored = Schedule(cost).rewrite(cost.price, by=rule)
    rate = cost.price.read(cost.material) + cost.price.read(cost.labor)
    return factored.precompute(rate, over=cost.i, name="rate")


def walkthrough():
    yield plan().explain(of=cost.price, point={"i": 1, "j": 2}, sizes={"n": 2, "m": 3})


def check(search=False):
    base = Schedule(cost)
    candidate = plan(suggest() if search else factor)
    args = dict(
        material=np.array([2.0, 3.0]),
        labor=np.array([1.0, 1.5]),
        units=np.array([10.0, 50.0, 100.0]),
        price=np.empty((2, 3)),
    )
    # 4. Set an explicit minimum for the evidence supporting the rewrite.
    # A passing property test is weaker than a proof over every real input.
    reason, strength, _ = proof_gate(
        candidate.example(**args), base.example(**args).facts(), minimum="tested"
    )
    if reason:
        raise ValueError(reason)
    print("Rewrite evidence", strength)
    routes = [base.compiled(), candidate.compiled()]
    for run in routes:
        args["price"].fill(np.nan)
        run(**args)
        np.testing.assert_array_equal(args["price"], [[30, 150, 300], [45, 225, 450]])
    print(args["price"])

    # 5. A real identity need not preserve finite floating-point values.
    # Each product below is finite, but adding the rates first overflows.
    # An agent must reject this schedule for a contract admitting such data.
    result = []
    for run in routes:
        out = np.empty((1, 1))
        run(
            material=np.array([1e308]),
            labor=np.array([1e308]),
            units=np.array([0.25]),
            price=out,
        )
        result.append(out.item())
    assert np.isfinite(result[0]) and np.isinf(result[1])
    print("Rejected on extreme inputs", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--search", action="store_true")
    check(parser.parse_args().search)
