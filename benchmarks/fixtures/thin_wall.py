"""thin wall. Run python thin_wall.py with Loopty, Lanky, NumPy and a C compiler."""

# ruff: noqa: F821
from __future__ import annotations

from fractions import Fraction

import numpy as np
from lanky import claim
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.stdlib.execution import evaluate
from loopty.stdlib.observations import ErrorBudget
from loopty.stdlib.transforms import Changed, compose, preserving


# 1. A circular pipe has a metal wall between two radii. Its cross
# section is pi times the difference of the squared radii. Return the
# area divided by pi, in square micrometers.
@kernel
def wall(
    outer: Arr[Fin[n], Real],
    inner: Arr[Fin[n], Real],
    area: Arr[Fin[n], Real],
):
    for i in area.dom:
        area[i] = outer[i] * outer[i] - inner[i] * inner[i]


# 2. Expand the right side. The cross terms cancel over real numbers.
# Subtracting the radii first avoids rounding two large squares before
# the subtraction. This change must still pass a floating-point check.
@claim
def difference(x: Real, y: Real) -> x * x - y * y == (x - y) * (x + y):
    """Difference of squares over the reals."""


def factored(s):
    return s.rewrite(wall.area, by=difference)


def lanes(s):
    # Outputs have independent destinations. The final partial group
    # is legal too. Disable contraction to make rounding reproducible.
    return s.simd(wall.i).with_host_isa(contract=False)


def walkthrough():
    yield lanes(factored(Schedule(wall))).explain(point={"i": 1}, sizes={"n": 3})


def check():
    # 3. Fix a sample and a tolerance before trying a transform. The
    # second pair deliberately stresses cancellation. Use exact fractions
    # for an independent reference, including the original binary inputs.
    outer = np.array([5.0, 2**27 + 1.0, 8.0])
    inner = np.array([3.0, 2**27, 8.0])
    reference = [
        Fraction(x) ** 2 - Fraction(y) ** 2 for x, y in zip(outer, inner, strict=True)
    ]
    budget = ErrorBudget(atol=Fraction(1, 4))

    def sample(s):
        return evaluate(s, outer=outer, inner=inner)

    accurate = budget.against(reference, observe=sample)
    base = Schedule(wall)
    # 4. Just vectorizing is legal, yet misses the application budget.
    # The witness names the first bad value and the exact reference.
    try:
        preserving(lanes, area=accurate)(base)
    except Changed as error:
        witness = error.report.results["area"].witness
        assert witness.at == (1,) and witness.left == 2**28
        print("Rejected", witness)
    else:
        raise AssertionError("expected cancellation in the second pair")

    # 5. Each edit must fit the SAME budget, measured from the reference
    # each time. Comparing only adjacent steps would allow errors to grow.
    plan = compose(
        preserving(factored, area=accurate), preserving(lanes, area=accurate)
    )(base)
    result = sample(plan)
    print("Accepted", result.tolist())
    return result


if __name__ == "__main__":
    check()
