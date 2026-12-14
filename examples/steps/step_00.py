# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["loopty==0.6.0", "lanky==0.6.0"]
# ///
"""Step 00. Save this file and run uv run --script step_00.py.

Or use python step_00.py in an environment with Loopty installed.
The first run needs no compiler. Add --compile to try the native loops.
"""

from __future__ import annotations

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel


# 1. Two days of sales. The shop wants one row per drink.
# Fin[n] describes positions 0 through n-1. Real is a number.
@kernel
def by_drink(
    sales: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    report: Arr[Fin[m], Fin[n], Real],  # noqa: F821
):
    for day, drink in sales.dom:
        report[drink, day] = sales[day, drink]


def run(compile_loops=False):
    sales = np.array([[8.0, 3.0, 9.0], [6.0, 2.0, 7.0]])
    report = np.empty((3, 2))
    by_drink(sales=Arr.from_numpy(sales), report=Arr.from_numpy(report))
    print(report)
    np.testing.assert_array_equal(report, sales.T)
    if compile_loops:
        from loopty.executor import LoopyExecutor

        for route in routes():
            report.fill(np.nan)
            LoopyExecutor().run(route, sales=sales, report=report)
            np.testing.assert_array_equal(report, sales.T)


# 2. Optional. Visit one drink at a time, then try groups of two.
# Swapping the two indices twice gets back to the original position.
# Each sale has a unique destination, so no copy can undo another.
def routes():
    day, drink = by_drink.day, by_drink.drink
    base = Schedule(by_drink)
    columns = base.interchange(drink, day)
    return base, columns, columns.split(drink, 2)


# 3. The last group has only one drink. Follow the 7 in the diagram.
# Dividing drink 2 by two gives group 1, position 0.
def walkthrough():
    for day, drink in ((1, 2), (0, 0), (1, 1)):
        yield routes()[-1].explain(
            point={"day": day, "drink": drink}, sizes={"n": 2, "m": 3}
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compile", action="store_true")
    run(parser.parse_args().compile)
