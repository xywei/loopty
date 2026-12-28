# ruff: noqa: F821
"""stable average · Average measurements without overflowing the weights.

Run python stable_average.py with Loopty, Lanky and NumPy.
Add --compiled for the stable C version and --listing to see its loops.
"""

# ruff: noqa: F821
from __future__ import annotations

import argparse

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel, reduce_sum, running_max
from loopty.math import exp


# 1. A system can be in one of n states, each with a measured value.
# Each row is a different experiment. A low energy makes a state more
# likely. The Boltzmann weights are exp(-energy), with energy already
# divided by thermal energy. Every experiment needs at least one state.
# Scratch names a temporary array that the kernel allocates itself.
@kernel
def average(
    energy: Arr[Fin[m], Fin[n], Real],
    value: Arr[Fin[n], Real],
    mean: Arr[Fin[m], Real],
):
    score: Arr[Fin[m], Fin[n], Real]
    for i, j in score.dom:
        score[i, j] = -energy[i, j]
    for i in mean.dom:
        mean[i] = reduce_sum(
            exp(score[i, j]) * value[j] for j in score.dom[i]
        ) / reduce_sum(exp(score[i, j]) for j in score.dom[i])


# 2. Change how the two sums are computed. Read average.mean.j as
# "the sums over j that contribute to mean". Split them into batches.
# With width 2 and five states we get [0, 1], [2, 3], [4]. Quotient
# and remainder give each state a unique block and place inside it.
#
# Keep two totals as we go. The numerator holds weighted measurements,
# the denominator holds total mass. Without an offset, a score of 800
# would overflow when exponentiated. Subtract the largest score seen
# so far from every score. When the peak moves from p to q, multiply
# both old totals by exp(p-q) before adding the new batch.
#
# Proof: an old weight becomes exp(score-p)*exp(p-q) = exp(score-q).
# Each batch therefore leaves all contributions at one common scale.
# That scale cancels in the ratio. This identity holds over the reals.
def stream(width=2):
    return (
        Schedule(average)
        .split(average.mean.j, width)
        .running(average.mean.j.outer, keep=("weighted", "mass"))
        .offset(average.score, by=running_max, keep="peak")
    )


def compact(width=2):
    # 3. Produce one row of scores and consume it before the next row.
    # The score array now needs only column j. For each running quantity
    # keep slots 0 and 1. Block t reads slot t % 2 and writes the other.
    # The next block reads that newer value. Loopty checks that a later
    # write never destroys a value before its final use.
    p = stream(width).fuse(average.score.i, average.mean.i)
    return (
        p.contract(average.score, lambda i, j: j)
        .contract(p.peak, lambda i, t: t % 2)
        .contract(p.weighted, lambda i, t: t % 2)
        .contract(p.mass, lambda i, t: t % 2)
    )


ENERGY = np.array([[4.0, 3.0, 2.0, 1.0, 0.0], [2.0, 1.0, 0.0, 1.0, 2.0]])
VALUE = np.arange(5.0)


def reference(energy, value):
    # Independent check. Look at the whole row first to find its minimum
    # energy, then normalize. The streaming code discovers peaks as it goes.
    if energy.shape[1] == 0:
        raise ValueError("at least one state is required")
    weights = np.exp(energy.min(axis=1, keepdims=True) - energy)
    return (weights @ value) / weights.sum(axis=1)


def run(*, compiled=False, listing=False):
    mean = np.empty(len(ENERGY))
    data = dict(
        energy=Arr.from_numpy(ENERGY),
        value=Arr.from_numpy(VALUE),
        mean=Arr.from_numpy(mean),
    )
    average(**data)
    expected = reference(ENERGY, VALUE)
    np.testing.assert_allclose(mean, expected, rtol=1e-13)
    print("Mean measurements", mean)
    if not (compiled or listing):
        return
    plan = compact()
    if listing:
        print(plan.listing())
    if compiled:
        # 4. Shift a whole energy scale without changing relative weights.
        # The first raw row would overflow, the second would underflow to
        # all zeros. Evaluate only the rescaled code on these extremes.
        call = plan.compiled()
        for energy in (ENERGY, ENERGY + np.array([[-800.0], [800.0]])):
            mean.fill(np.nan)
            call(energy=energy, value=VALUE, mean=mean)
            np.testing.assert_allclose(mean, expected, rtol=1e-13)
        print("Stable after both energy shifts", mean)
        for fact in plan.example(**data).facts():
            if fact.kind in ("derivation", "rewrite-compared", "no-clobber"):
                print(fact.status.value, fact.statement)


def walkthrough():
    plan = compact()
    for i, j in ((0, 3), (1, 3), (0, 4)):
        yield plan.explain(
            of=average.score, point={"i": i, "j": j}, sizes={"m": 2, "n": 5}
        )


def implementation():
    peaks = np.maximum.accumulate(-ENERGY[0])
    ends = [*peaks[1::2], peaks[-1]]
    return {
        "First row, peak after each pair or tail": ", ".join(str(int(x)) for x in ends),
        "Live state": "Two slots each for peak, weighted sum and mass.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiled", action="store_true")
    parser.add_argument("--listing", action="store_true")
    args = parser.parse_args()
    run(compiled=args.compiled, listing=args.listing)
